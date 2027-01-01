"""Leakage-free B0, B1, B2 (RF/LGBM/XGB), and mandatory B2+ (XGB + causal graph/motifs).

Fixes vs v1:
- Moves motif extraction STRICTLY INSIDE the fold loop with inductive isolation
  (`train` only for train, `train+val` for val, `train+val+test` for test) AND
  cross-provider temporal causality (`vis_dt <= b_key <= t_cut(p)` via
  `build_inductive_causal_motif_features`). Zero transductive or future-edge leakage!
- Fixes `B0_StatAnomaly` tie collapse (signed mean z-score clipped to [-5, 5], no `max(z, 0)`).
- Clips `RobustScaler` output to [-10, 10] for all models (stabilizes `B1_LogReg`).
- Applies Platt scaling (`a*z + b`) fit on validation set for ALL models (`B0–B2+`) so
  Brier/ECE are directly comparable to GNN baselines.
- Supports optional equal inner-validation hyperparameter tuning (`--tune`).
- Invalidates stale cached `.npz` files missing `thresholds_json` or `seed_probs`.
- Saves per-seed probabilities, `seed_ap_mean`/`seed_ap_std`, DeLong ROC tests,
  claim counts, active provider coverage, global & per-horizon Holm-Bonferroni, and provenance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler

from src.data.preprocess import Regime, apply_visibility_regime
from src.data.splits import load_splits
from src.eval.metrics import (
    apply_platt_scaling,
    compute_auec,
    compute_classification_metrics,
    delong_roc_test,
    fit_platt_scaling,
    get_run_provenance,
    holm_bonferroni,
    paired_bootstrap_ap_diff,
    select_best_f1_threshold,
)
from src.features.causal_stats import (
    build_causal_provider_features,
    compute_provider_cutoffs,
    slice_claims_by_horizon,
)
from src.features.motifs import build_inductive_causal_motif_features


def _fit_predict_b0(X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B0: unsupervised volume + reimbursement signed z-score anomaly scorer (no tie collapse)."""
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    z_va = np.clip(np.mean((X_va - mu) / sd, axis=1), -6.0, 6.0)
    z_te = np.clip(np.mean((X_te - mu) / sd, axis=1), -6.0, 6.0)
    return z_va, z_te


def _make_model(name: str, seed: int, pos_weight: float, params: dict[str, Any] | None = None):
    p = dict(params or {})
    if name == "B1_LogReg":
        return LogisticRegression(
            C=float(p.get("C", 0.5)),
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
    if name == "B2_RF":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 300)),
            max_depth=int(p.get("max_depth", 10)),
            min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=seed,
        )
    if name == "B2_LGBM":
        return lgb.LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            num_leaves=int(p.get("num_leaves", 31)),
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    if name in ("B2_XGB", "B2plus_XGB_Graph"):
        return xgb.XGBClassifier(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            max_depth=int(p.get("max_depth", 5)),
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"Unknown model: {name}")


_TUNE_GRIDS: dict[str, list[dict[str, Any]]] = {
    "B1_LogReg": [{"C": 0.05}, {"C": 0.2}, {"C": 0.5}, {"C": 2.0}],
    "B2_RF": [{"max_depth": 8, "min_samples_leaf": 5}, {"max_depth": 12, "min_samples_leaf": 3}, {"max_depth": 16, "min_samples_leaf": 5}],
    "B2_LGBM": [{"num_leaves": 15, "learning_rate": 0.03}, {"num_leaves": 31, "learning_rate": 0.03}, {"num_leaves": 31, "learning_rate": 0.05}],
    "B2_XGB": [{"max_depth": 3, "learning_rate": 0.03}, {"max_depth": 5, "learning_rate": 0.03}, {"max_depth": 6, "learning_rate": 0.05}],
    "B2plus_XGB_Graph": [{"max_depth": 3, "learning_rate": 0.03}, {"max_depth": 5, "learning_rate": 0.03}, {"max_depth": 6, "learning_rate": 0.05}],
}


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
    churn_gap_days: int = 14,
    burst_z_kappa: float = 2.0,
    n_null: int = 4,
    bucket_freq: str = "M",
    k_pcts: tuple[float, ...] = (0.01, 0.05, 0.10),
    k_abs: tuple[int, ...] = (25, 50),
    ece_bins: int = 10,
    tune: bool = False,
    oof_dir: Path = Path("artifacts/oof"),
    config_snapshot: dict | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    seeds = seeds or [42, 101, 202, 303, 404]
    claims_r = apply_visibility_regime(claims, regime)
    providers = labels["Provider"].astype(str).tolist()
    y_map = dict(zip(labels["Provider"].astype(str), labels["y"].astype(int)))
    y_all = np.array([y_map[p] for p in providers], dtype=int)
    p_to_idx = {p: i for i, p in enumerate(providers)}

    model_names = ["B0_StatAnomaly", "B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]
    results: dict[str, Any] = {
        "regime": regime,
        "include_bene": include_bene_attributes,
        "seeds": seeds,
        "calibration": "platt_scaling_val",
        "inductive_motifs": True,
        "tuned": tune,
        "provenance": get_run_provenance(config_snapshot),
        "horizons": {},
    }
    all_raw_p: dict[str, float] = {}
    motif_cache: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {}

    for h in horizons_months:
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / f"tabular_regime_{regime}_h{h}m.npz"
        c_slice = slice_claims_by_horizon(claims_r, horizon_months=h)
        cutoffs = compute_provider_cutoffs(claims_r, horizon_months=h)
        X_tab = build_causal_provider_features(c_slice, bene, providers, include_bene_attributes=include_bene_attributes)
        reimb_totals = X_tab["reimb_sum"].to_numpy(dtype=np.float64) if "reimb_sum" in X_tab.columns else None
        active_providers = int((X_tab["n_claims"] > 0).sum()) if "n_claims" in X_tab.columns else len(providers)

        loaded_cache = False
        val_thresholds = {m: [] for m in model_names}
        seed_probs: dict[str, np.ndarray] = {}
        seed_avg: dict[str, np.ndarray] = {}
        chosen_params: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
        motif_dim = 0

        if use_cache and oof_path.exists():
            cached = np.load(oof_path, allow_pickle=True)
            req_keys = {"thresholds_json", "inductive_motifs_v2"} | {f"{m}_seeds" for m in model_names}
            if req_keys.issubset(set(cached.files)):
                seed_avg = {m: cached[m] for m in model_names}
                seed_probs = {m: cached[f"{m}_seeds"] for m in model_names}
                cached_thr = json.loads(str(cached["thresholds_json"]))
                val_thresholds = {m: [float(cached_thr[m])] for m in model_names}
                loaded_cache = True
                print(f"[regime={regime} h={h}mo] REUSED v2 leak-free cached {oof_path}", flush=True)
            else:
                print(f"[regime={regime} h={h}mo] INVALIDATED stale cache {oof_path} (missing v2 metadata/thresholds)", flush=True)

        if not loaded_cache:
            oof_probs = {m: np.zeros((len(seeds), len(providers)), dtype=np.float64) for m in model_names}
            b0_cols = [col for col in ["n_claims", "reimb_mean", "reimb_sum"] if col in X_tab.columns]
            print(f"[regime={regime} h={h}mo] claims={len(c_slice)} active_provs={active_providers}/{len(providers)} X_tab={X_tab.shape}", flush=True)

            for fold_obj in splits["folds"]:
                tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
                tr_idx = np.array([p_to_idx[p] for p in tr_p])
                va_idx = np.array([p_to_idx[p] for p in va_p])
                te_idx = np.array([p_to_idx[p] for p in te_p])
                y_tr, y_va = y_all[tr_idx], y_all[va_idx]
                pos_w = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)

                f_id = fold_obj["fold"]
                # STRICTLY INDUCTIVE & CROSS-PROVIDER-CAUSAL MOTIFS (cached across horizons per (fold, split, bucket)!)
                m_tr = build_inductive_causal_motif_features(
                    claims_r, tr_p, allowed_context_providers=set(tr_p), provider_cutoffs=cutoffs,
                    churn_gap_days=churn_gap_days, burst_z_kappa=burst_z_kappa, n_null=n_null,
                    bucket_freq=bucket_freq, cache=motif_cache, cache_tag=f"f{f_id}_tr",
                )
                m_va = build_inductive_causal_motif_features(
                    claims_r, va_p, allowed_context_providers=set(tr_p) | set(va_p), provider_cutoffs=cutoffs,
                    churn_gap_days=churn_gap_days, burst_z_kappa=burst_z_kappa, n_null=n_null,
                    bucket_freq=bucket_freq, cache=motif_cache, cache_tag=f"f{f_id}_va",
                )
                m_te = build_inductive_causal_motif_features(
                    claims_r, te_p, allowed_context_providers=set(providers), provider_cutoffs=cutoffs,
                    churn_gap_days=churn_gap_days, burst_z_kappa=burst_z_kappa, n_null=n_null,
                    bucket_freq=bucket_freq, cache=motif_cache, cache_tag="all_te",
                )
                motif_cols = sorted(set(m_tr.columns) | set(m_va.columns) | set(m_te.columns))
                motif_dim = len(motif_cols)

                Xt_tr_raw = X_tab.iloc[tr_idx].to_numpy(dtype=np.float32)
                Xt_va_raw = X_tab.iloc[va_idx].to_numpy(dtype=np.float32)
                Xt_te_raw = X_tab.iloc[te_idx].to_numpy(dtype=np.float32)

                scaler_tab = RobustScaler().fit(Xt_tr_raw)
                Xt_tr = np.clip(scaler_tab.transform(Xt_tr_raw), -10.0, 10.0)
                Xt_va = np.clip(scaler_tab.transform(Xt_va_raw), -10.0, 10.0)
                Xt_te = np.clip(scaler_tab.transform(Xt_te_raw), -10.0, 10.0)

                Xp_tr_raw = np.hstack([Xt_tr_raw, m_tr.reindex(index=tr_p, columns=motif_cols, fill_value=0.0).to_numpy(dtype=np.float32)])
                Xp_va_raw = np.hstack([Xt_va_raw, m_va.reindex(index=va_p, columns=motif_cols, fill_value=0.0).to_numpy(dtype=np.float32)])
                Xp_te_raw = np.hstack([Xt_te_raw, m_te.reindex(index=te_p, columns=motif_cols, fill_value=0.0).to_numpy(dtype=np.float32)])

                scaler_plus = RobustScaler().fit(Xp_tr_raw)
                Xp_tr = np.clip(scaler_plus.transform(Xp_tr_raw), -10.0, 10.0)
                Xp_va = np.clip(scaler_plus.transform(Xp_va_raw), -10.0, 10.0)
                Xp_te = np.clip(scaler_plus.transform(Xp_te_raw), -10.0, 10.0)

                # B0 (deterministic, signed z-score + Platt calibration)
                z_va_b0, z_te_b0 = _fit_predict_b0(
                    X_tab.iloc[tr_idx][b0_cols].to_numpy(dtype=np.float64),
                    X_tab.iloc[va_idx][b0_cols].to_numpy(dtype=np.float64),
                    X_tab.iloc[te_idx][b0_cols].to_numpy(dtype=np.float64),
                )
                platt_b0 = fit_platt_scaling(z_va_b0, y_va, is_logit=True)
                p_va_b0 = apply_platt_scaling(z_va_b0, platt_b0, is_logit=True)
                p_te_b0 = apply_platt_scaling(z_te_b0, platt_b0, is_logit=True)
                for s_i in range(len(seeds)):
                    oof_probs["B0_StatAnomaly"][s_i, te_idx] = p_te_b0
                val_thresholds["B0_StatAnomaly"].append(select_best_f1_threshold(y_va, p_va_b0))

                # Optional inner-validation tuning per model (equal search budget)
                best_hp: dict[str, dict[str, Any]] = {}
                for m_name in ["B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]:
                    if tune:
                        Xm_tr, Xm_va = (Xp_tr, Xp_va) if m_name == "B2plus_XGB_Graph" else (Xt_tr, Xt_va)
                        best_sc, best_cfg = -1.0, {}
                        for cand in _TUNE_GRIDS[m_name]:
                            clf = _make_model(m_name, seed=seeds[0], pos_weight=pos_w, params=cand)
                            clf.fit(Xm_tr, y_tr)
                            pv_raw = clf.predict_proba(Xm_va)[:, 1]
                            sc = float(average_precision_score(y_va, pv_raw))
                            if sc > best_sc:
                                best_sc, best_cfg = sc, cand
                        best_hp[m_name] = best_cfg
                    else:
                        best_hp[m_name] = {}
                    chosen_params[m_name].append(best_hp[m_name])

                for s_i, seed in enumerate(seeds):
                    for m_name in ["B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]:
                        if m_name == "B2plus_XGB_Graph":
                            Xm_tr, Xm_va, Xm_te = Xp_tr, Xp_va, Xp_te
                        else:
                            Xm_tr, Xm_va, Xm_te = Xt_tr, Xt_va, Xt_te
                        clf = _make_model(m_name, seed=seed, pos_weight=pos_w, params=best_hp[m_name])
                        clf.fit(Xm_tr, y_tr)
                        pv_raw = clf.predict_proba(Xm_va)[:, 1]
                        pt_raw = clf.predict_proba(Xm_te)[:, 1]
                        platt_m = fit_platt_scaling(pv_raw, y_va, is_logit=False)
                        p_va = apply_platt_scaling(pv_raw, platt_m, is_logit=False)
                        p_te = apply_platt_scaling(pt_raw, platt_m, is_logit=False)
                        oof_probs[m_name][s_i, te_idx] = p_te
                        val_thresholds[m_name].append(select_best_f1_threshold(y_va, p_va))

            seed_probs = oof_probs
            seed_avg = {m: oof_probs[m].mean(axis=0) for m in model_names}
            med_thr = {m: float(np.median(val_thresholds[m])) for m in model_names}
            np.savez_compressed(
                oof_path,
                providers=np.array(providers),
                y=y_all,
                thresholds_json=json.dumps(med_thr),
                inductive_motifs_v2=np.array(True),
                **{m: seed_avg[m] for m in model_names},
                **{f"{m}_seeds": seed_probs[m] for m in model_names},
            )

        h_res: dict[str, Any] = {
            "claim_count": int(len(c_slice)),
            "active_providers": int(active_providers),
            "n_features_tab": int(X_tab.shape[1]),
            "n_features_motif": int(motif_dim),
            "models": {},
            "paired_vs_B2_XGB": {},
            "delong_vs_B2_XGB": {},
            "tuned_params": chosen_params if tune else {},
        }
        for m in model_names:
            thr = float(np.median(val_thresholds[m]))
            metrics = compute_classification_metrics(
                y_all, seed_avg[m], threshold=thr,
                k_pcts=k_pcts, k_abs=k_abs, reimb_totals=reimb_totals, ece_bins=ece_bins,
            )
            s_aps = [float(average_precision_score(y_all, seed_probs[m][si])) for si in range(seed_probs[m].shape[0])]
            metrics["seed_ap_mean"] = float(np.mean(s_aps))
            metrics["seed_ap_std"] = float(np.std(s_aps, ddof=0))
            h_res["models"][m] = metrics
        print(f"  AP@{h}mo: " + ", ".join(f"{m}={h_res['models'][m]['pr_auc']:.4f}" for m in model_names), flush=True)

        raw_p = {}
        for m in ["B2plus_XGB_Graph", "B2_LGBM", "B2_RF", "B1_LogReg"]:
            boot = paired_bootstrap_ap_diff(y_all, seed_avg[m], seed_avg["B2_XGB"], n_resamples=bootstrap_resamples, seed=42)
            h_res["paired_vs_B2_XGB"][m] = boot
            h_res["delong_vs_B2_XGB"][m] = delong_roc_test(y_all, seed_avg[m], seed_avg["B2_XGB"])
            raw_p[m] = boot["p_value"]
            all_raw_p[f"h{h}m::{m}"] = boot["p_value"]
        adj_p = holm_bonferroni(raw_p)
        for m, ap_val in adj_p.items():
            h_res["paired_vs_B2_XGB"][m]["p_holm"] = ap_val

        results["horizons"][str(h)] = h_res

    # Also store cross-horizon global Holm-Bonferroni adjustment
    global_adj = holm_bonferroni(all_raw_p)
    for key, val in global_adj.items():
        hk, mk = key.split("::")
        results["horizons"][hk[1:-1]]["paired_vs_B2_XGB"][mk]["p_holm_global"] = val

    results["auec"] = {
        m: compute_auec(horizons_months, [results["horizons"][str(h)]["models"][m]["pr_auc"] for h in horizons_months])
        for m in model_names
    }
    results["runtime_sec"] = round(time.time() - t0, 2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--regime", default=None)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--n-null", type=int, default=4)
    parser.add_argument("--bucket-freq", choices=["M", "14D"], default="M")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    pdir = Path(cfg["data"]["processed_dir"])
    adir = Path(cfg["data"]["artifacts_dir"])
    adir.mkdir(parents=True, exist_ok=True)
    regime = args.regime or cfg["temporal"]["primary_regime"]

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
        regime=regime,
        seeds=cfg["seeds_headline"],
        include_bene_attributes=cfg["features"]["include_bene_attributes"],
        bootstrap_resamples=int(cfg["eval"]["bootstrap_resamples"]),
        churn_gap_days=int(cfg["temporal"]["churn_gap_days"]),
        burst_z_kappa=float(cfg["temporal"]["burst_z_kappa"]),
        n_null=int(args.n_null),
        bucket_freq=args.bucket_freq,
        k_pcts=tuple(cfg["eval"]["k_pcts"]),
        k_abs=tuple(cfg["eval"]["k_abs"]),
        ece_bins=int(cfg["eval"]["ece_bins"]),
        tune=args.tune,
        oof_dir=adir / "oof",
        config_snapshot=cfg,
        use_cache=not args.no_cache,
    )
    out_file = adir / f"baselines_tabular_regime_{regime}.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"Saved tabular baseline results -> {out_file}")


if __name__ == "__main__":
    main()
