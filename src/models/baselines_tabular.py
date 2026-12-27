"""Leakage-free B0, B1, B2 (RF/LGBM/XGB), and mandatory B2+ (XGB + causal graph/motifs)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from src.data.preprocess import Regime, apply_visibility_regime
from src.data.splits import load_splits
from src.eval.metrics import (
    compute_auec,
    compute_classification_metrics,
    holm_bonferroni,
    paired_bootstrap_ap_diff,
    select_best_f1_threshold,
)
from src.features.causal_stats import build_causal_provider_features, slice_claims_by_horizon
from src.features.motifs import build_causal_motif_features


def _fit_predict_b0(X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B0: unsupervised volume + reimbursement z-score anomaly scorer (fit on train only)."""
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    z_va = np.mean(np.maximum((X_va - mu) / sd, 0.0), axis=1)
    z_te = np.mean(np.maximum((X_te - mu) / sd, 0.0), axis=1)
    # squash monotonically into (0, 1)
    p_va = 1.0 / (1.0 + np.exp(-z_va))
    p_te = 1.0 / (1.0 + np.exp(-z_te))
    return p_va, p_te


def _make_model(name: str, seed: int, pos_weight: float):
    if name == "B1_LogReg":
        return LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)
    if name == "B2_RF":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=seed,
        )
    if name == "B2_LGBM":
        return lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    if name in ("B2_XGB", "B2plus_XGB_Graph"):
        return xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"Unknown model: {name}")


def run_tabular_benchmark(
    claims: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    horizons_months: list[int],
    regime: Regime = "A",
    seeds: list[int] | None = None,
    include_bene_attributes: bool = True,
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    seeds = seeds or [42, 101, 202, 303, 404]
    claims_r = apply_visibility_regime(claims, regime)
    providers = labels["Provider"].astype(str).tolist()
    y_map = dict(zip(labels["Provider"].astype(str), labels["y"].astype(int)))
    y_all = np.array([y_map[p] for p in providers], dtype=int)
    p_to_idx = {p: i for i, p in enumerate(providers)}

    model_names = ["B0_StatAnomaly", "B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]
    results: dict[str, Any] = {"regime": regime, "include_bene": include_bene_attributes, "horizons": {}}

    for h in horizons_months:
        oof_dir = Path("artifacts/oof")
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / f"tabular_regime_{regime}_h{h}m.npz"
        c_slice = slice_claims_by_horizon(claims_r, horizon_months=h)
        X_tab = build_causal_provider_features(c_slice, bene, providers, include_bene_attributes=include_bene_attributes)
        reimb_totals = X_tab["reimb_sum"].to_numpy(dtype=np.float64) if "reimb_sum" in X_tab.columns else None

        # Out-of-fold seed-averaged probabilities per model (reuse cached OOF if present)
        val_thresholds = {m: [] for m in model_names}
        if oof_path.exists():
            cached = np.load(oof_path, allow_pickle=True)
            seed_avg = {m: cached[m] for m in model_names}
            if "thresholds_json" in cached.files:
                cached_thr = json.loads(str(cached["thresholds_json"]))
                val_thresholds = {m: [cached_thr[m]] for m in model_names}
            else:
                val_thresholds = {m: [0.5] for m in model_names}
            print(f"[regime={regime} h={h}mo] REUSED cached {oof_path}", flush=True)
        else:
            X_motif = build_causal_motif_features(c_slice, providers)
            X_plus = pd.concat([X_tab, X_motif], axis=1).fillna(0.0).astype(np.float32)
            oof_probs = {m: np.zeros((len(seeds), len(providers)), dtype=np.float64) for m in model_names}
            print(f"[regime={regime} h={h}mo] claims={len(c_slice)} X_tab={X_tab.shape} X_plus={X_plus.shape}", flush=True)

            b0_cols = [col for col in ["n_claims", "reimb_mean", "reimb_sum"] if col in X_tab.columns]

            for fold_obj in splits["folds"]:
                tr_idx = np.array([p_to_idx[p] for p in fold_obj["train"]])
                va_idx = np.array([p_to_idx[p] for p in fold_obj["val"]])
                te_idx = np.array([p_to_idx[p] for p in fold_obj["test"]])

                y_tr, y_va = y_all[tr_idx], y_all[va_idx]
                pos_w = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)

                # Scale strictly on training fold only
                scaler_tab = RobustScaler().fit(X_tab.iloc[tr_idx].to_numpy())
                Xt_tr = scaler_tab.transform(X_tab.iloc[tr_idx].to_numpy())
                Xt_va = scaler_tab.transform(X_tab.iloc[va_idx].to_numpy())
                Xt_te = scaler_tab.transform(X_tab.iloc[te_idx].to_numpy())

                scaler_plus = RobustScaler().fit(X_plus.iloc[tr_idx].to_numpy())
                Xp_tr = scaler_plus.transform(X_plus.iloc[tr_idx].to_numpy())
                Xp_va = scaler_plus.transform(X_plus.iloc[va_idx].to_numpy())
                Xp_te = scaler_plus.transform(X_plus.iloc[te_idx].to_numpy())

                # B0 (deterministic)
                p_va_b0, p_te_b0 = _fit_predict_b0(
                    X_tab.iloc[tr_idx][b0_cols].to_numpy(),
                    X_tab.iloc[va_idx][b0_cols].to_numpy(),
                    X_tab.iloc[te_idx][b0_cols].to_numpy(),
                )
                for s_i in range(len(seeds)):
                    oof_probs["B0_StatAnomaly"][s_i, te_idx] = p_te_b0
                val_thresholds["B0_StatAnomaly"].append(select_best_f1_threshold(y_va, p_va_b0))

                for s_i, seed in enumerate(seeds):
                    for m_name in ["B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]:
                        if m_name == "B2plus_XGB_Graph":
                            Xm_tr, Xm_va, Xm_te = Xp_tr, Xp_va, Xp_te
                        else:
                            Xm_tr, Xm_va, Xm_te = Xt_tr, Xt_va, Xt_te
                        clf = _make_model(m_name, seed=seed, pos_weight=pos_w)
                        clf.fit(Xm_tr, y_tr)
                        p_va = clf.predict_proba(Xm_va)[:, 1]
                        p_te = clf.predict_proba(Xm_te)[:, 1]
                        oof_probs[m_name][s_i, te_idx] = p_te
                        val_thresholds[m_name].append(select_best_f1_threshold(y_va, p_va))

            seed_avg = {m: oof_probs[m].mean(axis=0) for m in model_names}
            med_thr = {m: float(np.median(val_thresholds[m])) for m in model_names}
            np.savez_compressed(
                oof_path,
                providers=np.array(providers),
                y=y_all,
                thresholds_json=json.dumps(med_thr),
                **{m: seed_avg[m] for m in model_names},
            )

        h_res: dict[str, Any] = {"models": {}, "paired_vs_B2_XGB": {}}
        for m in model_names:
            thr = float(np.median(val_thresholds[m]))
            metrics = compute_classification_metrics(y_all, seed_avg[m], threshold=thr, reimb_totals=reimb_totals)
            h_res["models"][m] = metrics
        print(f"  AP@{h}mo: " + ", ".join(f"{m}={h_res['models'][m]['pr_auc']:.4f}" for m in model_names), flush=True)

        # Paired bootstrap vs B2_XGB (Holm-Bonferroni adjusted)
        raw_p = {}
        for m in ["B2plus_XGB_Graph", "B2_LGBM", "B2_RF", "B1_LogReg"]:
            boot = paired_bootstrap_ap_diff(y_all, seed_avg[m], seed_avg["B2_XGB"], n_resamples=bootstrap_resamples, seed=42)
            h_res["paired_vs_B2_XGB"][m] = boot
            raw_p[m] = boot["p_value"]
        adj_p = holm_bonferroni(raw_p)
        for m, ap_val in adj_p.items():
            h_res["paired_vs_B2_XGB"][m]["p_holm"] = ap_val

        results["horizons"][str(h)] = h_res

    # Compute AUEC per model across horizons
    results["auec"] = {
        m: compute_auec(horizons_months, [results["horizons"][str(h)]["models"][m]["pr_auc"] for h in horizons_months])
        for m in model_names
    }
    return results


def main(config_path: str = "configs/base.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    pdir = Path(cfg["data"]["processed_dir"])
    adir = Path(cfg["data"]["artifacts_dir"])
    adir.mkdir(parents=True, exist_ok=True)

    claims = pd.read_parquet(pdir / "claims.parquet")
    bene = pd.read_parquet(pdir / "beneficiaries.parquet")
    labels = pd.read_parquet(pdir / "labels.parquet")
    splits = load_splits(Path(cfg["splits"]["splits_path"]))

    res = run_tabular_benchmark(
        claims,
        bene,
        labels,
        splits,
        horizons_months=cfg["temporal"]["horizons_months"],
        regime=cfg["temporal"]["primary_regime"],
        seeds=cfg["seeds_headline"],
        include_bene_attributes=cfg["features"]["include_bene_attributes"],
        bootstrap_resamples=cfg["eval"]["bootstrap_resamples"],
    )
    out_file = adir / f"baselines_tabular_regime_{cfg['temporal']['primary_regime']}.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"Saved tabular baseline results -> {out_file}")


if __name__ == "__main__":
    main()
