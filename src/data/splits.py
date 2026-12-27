"""Leakage-free provider-level splits (5-fold stratified on label × volume quartile)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def make_provider_splits(
    claims: pd.DataFrame,
    labels: pd.DataFrame,
    n_folds: int = 5,
    val_frac: float = 0.15,
    volume_bins: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Create inductive 5-fold splits disjoint strictly by `Provider` ID."""
    vol = claims.groupby("Provider", observed=True).size().rename("n_claims")
    df = labels.copy().set_index("Provider").join(vol, how="left")
    df["n_claims"] = df["n_claims"].fillna(0).astype(int)

    # Joint stratification: label × claim-volume quantile (fall back gracefully on small fixtures)
    try:
        q = pd.qcut(df["n_claims"].rank(method="first"), q=volume_bins, labels=False)
    except ValueError:
        q = np.zeros(len(df), dtype=int)
    strata = (df["y"].astype(int) * volume_bins + q.astype(int)).to_numpy()

    # Fallback to label-only stratification if any joint stratum < n_folds
    vals, cnts = np.unique(strata, return_counts=True)
    if (cnts < n_folds).any():
        strata = df["y"].astype(int).to_numpy()

    providers = df.index.astype(str).to_numpy()
    y = df["y"].astype(int).to_numpy()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds: list[dict[str, list[str]]] = []
    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(providers, strata)):
        tv_provs = providers[train_val_idx]
        tv_y = y[train_val_idx]
        tr_provs, va_provs = train_test_split(
            tv_provs,
            test_size=val_frac,
            random_state=seed + fold_idx,
            stratify=tv_y,
        )
        # Disjointness assertions
        s_tr, s_va, s_te = set(tr_provs), set(va_provs), set(providers[test_idx])
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Provider split overlap!"
        folds.append(
            {
                "fold": fold_idx,
                "train": sorted(s_tr),
                "val": sorted(s_va),
                "test": sorted(s_te),
            }
        )

    # Sanity: every provider appears in test exactly once
    all_test = [p for f in folds for p in f["test"]]
    assert len(all_test) == len(set(all_test)) == len(providers), "Incomplete/duplicated test coverage!"

    return {
        "scheme": "stratified_provider_group_kfold",
        "n_folds": n_folds,
        "val_frac": val_frac,
        "volume_bins": volume_bins,
        "seed": seed,
        "n_providers": len(providers),
        "n_positive": int(y.sum()),
        "folds": folds,
    }


def save_splits(splits: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2))


def load_splits(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


if __name__ == "__main__":
    import yaml

    cfg = yaml.safe_load(Path("configs/base.yaml").read_text())
    pdir = Path(cfg["data"]["processed_dir"])
    claims = pd.read_parquet(pdir / "claims.parquet")
    labels = pd.read_parquet(pdir / "labels.parquet")
    splits = make_provider_splits(
        claims,
        labels,
        n_folds=cfg["splits"]["n_folds"],
        val_frac=cfg["splits"]["val_frac"],
        volume_bins=cfg["splits"]["volume_bins"],
        seed=cfg["seed"],
    )
    out_path = Path(cfg["splits"]["splits_path"])
    save_splits(splits, out_path)
    print(f"Locked {splits['n_folds']}-fold provider splits ({splits['n_providers']} providers, {splits['n_positive']} pos) -> {out_path}")
