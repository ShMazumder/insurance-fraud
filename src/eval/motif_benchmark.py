"""Phase 4 Motif-Injection Benchmark Runner (anti-memorization held-out variant split).

Evaluates `B2_XGB` vs `B2plus_XGB_Graph` (and pluggable graph predictions) strictly on
originally unflagged (`PotentialFraud == No`) providers so ambiguous real fraud labels
never contaminate ground-truth coordination evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.data.preprocess import apply_visibility_regime
from src.eval.metrics import get_run_provenance
from src.eval.motif_injector import inject_motifs_into_claims, save_injected_dataset
from src.features.causal_stats import build_causal_provider_features
from src.features.motifs import build_causal_motif_features


def run_motif_benchmark(
    claims: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    train_variants: tuple[str, ...] = ("churn_loop", "phy_triad"),
    test_variants: tuple[str, ...] = ("sync_burst", "template_reuse"),
    n_rings_per_variant: int = 8,
    n_lookalike_rings: int = 12,
    seed: int = 42,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Train on `train_variants` + half of lookalikes/clean; evaluate on held-out `test_variants`."""
    all_vars = tuple(train_variants) + tuple(test_variants)
    inj = inject_motifs_into_claims(
        claims, labels, variants=all_vars,
        n_rings_per_variant=n_rings_per_variant, n_lookalike_rings=n_lookalike_rings, seed=seed,
    )
    if out_dir is not None:
        save_injected_dataset(inj, out_dir)

    claims_r = apply_visibility_regime(inj.claims_injected, "A")
    y_df = inj.y_motif_labels.copy()
    eval_provs = inj.eval_providers
    # Split lookalikes & clean providers deterministically into train vs test; rings by variant!
    rng = np.random.default_rng(seed)
    tr_mask = y_df["variant"].isin(train_variants)
    te_mask = y_df["variant"].isin(test_variants)
    other_idx = y_df.index[~(tr_mask | te_mask)].to_numpy(copy=True)
    rng.shuffle(other_idx)
    half = len(other_idx) // 2
    tr_idx_df = np.concatenate([y_df.index[tr_mask].to_numpy(), other_idx[:half]])
    te_idx_df = np.concatenate([y_df.index[te_mask].to_numpy(), other_idx[half:]])

    tr_provs = sorted(y_df.loc[tr_idx_df, "Provider"].astype(str).tolist())
    te_provs = sorted(y_df.loc[te_idx_df, "Provider"].astype(str).tolist())
    y_map = dict(zip(y_df["Provider"].astype(str), y_df["y_motif"].astype(int)))
    y_tr = np.array([y_map[p] for p in tr_provs], dtype=int)
    y_te = np.array([y_map[p] for p in te_provs], dtype=int)

    # Inductive feature build: train sees train providers only; test sees eval_provs (y==0 real)
    X_tab_tr = build_causal_provider_features(claims_r[claims_r["Provider"].isin(set(tr_provs))], bene, tr_provs)
    X_tab_te = build_causal_provider_features(claims_r[claims_r["Provider"].isin(set(eval_provs))], bene, te_provs)
    M_tr = build_causal_motif_features(claims_r[claims_r["Provider"].isin(set(tr_provs))], tr_provs, n_null=4)
    M_te = build_causal_motif_features(claims_r[claims_r["Provider"].isin(set(eval_provs))], eval_provs, n_null=4).reindex(te_provs).fillna(0.0)

    motif_cols = sorted(set(M_tr.columns) | set(M_te.columns))
    tab_cols = list(X_tab_tr.columns)

    Xt_tr = X_tab_tr.reindex(columns=tab_cols, fill_value=0.0).to_numpy(dtype=np.float32)
    Xt_te = X_tab_te.reindex(columns=tab_cols, fill_value=0.0).to_numpy(dtype=np.float32)
    Xp_tr = np.hstack([Xt_tr, M_tr.reindex(columns=motif_cols, fill_value=0.0).to_numpy(dtype=np.float32)])
    Xp_te = np.hstack([Xt_te, M_te.reindex(columns=motif_cols, fill_value=0.0).to_numpy(dtype=np.float32)])

    pos_w = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1.0)
    results: dict[str, Any] = {
        "train_variants": list(train_variants),
        "test_variants": list(test_variants),
        "n_eval_providers": len(eval_provs),
        "n_train": len(tr_provs),
        "n_train_pos": int(y_tr.sum()),
        "n_test": len(te_provs),
        "n_test_pos": int(y_te.sum()),
        "n_injected_claims": len(inj.injected_claim_ids),
        "n_gt_edges": len(inj.ring_edges_gt),
        "provenance": get_run_provenance(),
        "models": {},
    }
    for name, Xtr, Xte in (("B2_XGB", Xt_tr, Xt_te), ("B2plus_XGB_Graph", Xp_tr, Xp_te)):
        sc = RobustScaler().fit(Xtr)
        clf = xgb.XGBClassifier(
            n_estimators=250, learning_rate=0.04, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w,
            eval_metric="aucpr", random_state=seed, n_jobs=1, verbosity=0,
        )
        clf.fit(np.clip(sc.transform(Xtr), -10.0, 10.0), y_tr)
        prob = clf.predict_proba(np.clip(sc.transform(Xte), -10.0, 10.0))[:, 1]
        results["models"][name] = {
            "pr_auc": float(average_precision_score(y_te, prob)) if len(np.unique(y_te)) > 1 else 0.0,
            "roc_auc": float(roc_auc_score(y_te, prob)) if len(np.unique(y_te)) > 1 else 0.5,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    pdir = Path(cfg["data"]["processed_dir"])
    adir = Path(cfg["data"]["artifacts_dir"])
    claims = pd.read_parquet(pdir / "claims.parquet")
    bene = pd.read_parquet(pdir / "beneficiaries.parquet")
    labels = pd.read_parquet(pdir / "labels.parquet")

    res = run_motif_benchmark(claims, bene, labels, seed=args.seed, out_dir=pdir / "motif_benchmark")
    (adir / "motif_benchmark_results.json").write_text(json.dumps(res, indent=2))
    print("Saved motif benchmark results ->", adir / "motif_benchmark_results.json")
    print(json.dumps(res["models"], indent=2))


if __name__ == "__main__":
    main()
