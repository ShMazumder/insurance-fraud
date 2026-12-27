"""Strictly causal provider-level feature builder (no future edges, no labels)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.preprocess import DIAG_COLS, PROC_COLS


def _shannon_entropy(series: pd.Series) -> float:
    vals = series.dropna()
    if len(vals) == 0:
        return 0.0
    p = vals.value_counts(normalize=True).to_numpy(dtype=np.float64)
    return float(-(p * np.log(p + 1e-12)).sum())


def slice_claims_by_horizon(
    claims_regime: pd.DataFrame,
    horizon_months: int | None = None,
    global_cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Slice claims strictly causally using `vis_dt`.

    - If `horizon_months` is set (online-deployable ΔT): keep claims with
      `vis_dt <= t_0(p) + horizon_months * 30 days` for each provider p.
    - If `global_cutoff` is set (global calendar replay t_cal): keep `vis_dt <= global_cutoff`.
    """
    df = claims_regime.copy()
    if global_cutoff is not None:
        df = df[df["vis_dt"] <= global_cutoff]
    if horizon_months is not None:
        t0 = df.groupby("Provider", observed=True)["vis_dt"].transform("min")
        cutoff = t0 + pd.Timedelta(days=int(horizon_months * 30))
        df = df[df["vis_dt"] <= cutoff]
    return df


def build_causal_provider_features(
    claims_slice: pd.DataFrame,
    bene: pd.DataFrame,
    providers: list[str],
    include_bene_attributes: bool = True,
) -> pd.DataFrame:
    """Build strictly causal tabular provider features from `claims_slice` ONLY.

    Never reads labels, `DOD`, annual totals, or future claims outside `claims_slice`.
    """
    c = claims_slice.copy()
    c = c[c["Provider"].isin(providers)]
    idx = pd.Index(providers, name="Provider")

    if len(c) == 0:
        return pd.DataFrame(index=idx)

    g = c.groupby("Provider", observed=True)
    feat = pd.DataFrame(index=idx)

    feat["n_claims"] = g.size().reindex(idx, fill_value=0).astype(np.float32)
    feat["n_ip"] = g["is_inpatient"].sum().reindex(idx, fill_value=0).astype(np.float32)
    feat["ip_ratio"] = feat["n_ip"] / np.maximum(feat["n_claims"], 1.0)

    for col, prefix in [
        ("reimb_amt", "reimb"),
        ("reimb_log", "reimb_log"),
        ("deductible_amt", "deduct"),
        ("claim_duration_days", "dur"),
        ("los_days", "los"),
        ("n_diag", "ndiag"),
        ("n_proc", "nproc"),
    ]:
        if col in c.columns:
            feat[f"{prefix}_sum"] = g[col].sum().reindex(idx, fill_value=0.0).astype(np.float32)
            feat[f"{prefix}_mean"] = g[col].mean().reindex(idx, fill_value=0.0).astype(np.float32)
            feat[f"{prefix}_std"] = g[col].std().reindex(idx, fill_value=0.0).fillna(0.0).astype(np.float32)
            feat[f"{prefix}_max"] = g[col].max().reindex(idx, fill_value=0.0).astype(np.float32)

    # Distinct entities & missingness / role flags
    feat["n_unique_bene"] = g["BeneID"].nunique().reindex(idx, fill_value=0).astype(np.float32)
    feat["claims_per_bene"] = feat["n_claims"] / np.maximum(feat["n_unique_bene"], 1.0)
    feat["repeat_visit_ratio"] = 1.0 - (feat["n_unique_bene"] / np.maximum(feat["n_claims"], 1.0))

    for pcol in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        if pcol in c.columns:
            feat[f"n_unique_{pcol.lower()}"] = g[pcol].nunique(dropna=True).reindex(idx, fill_value=0).astype(np.float32)
    for flag in ["has_attending", "has_operating", "has_other", "att_eq_op"]:
        if flag in c.columns:
            feat[f"{flag}_rate"] = g[flag].mean().reindex(idx, fill_value=0.0).astype(np.float32)

    # Temporal span & claim velocity (strictly within slice)
    dt_min = g["vis_dt"].min().reindex(idx)
    dt_max = g["vis_dt"].max().reindex(idx)
    span_days = ((dt_max - dt_min).dt.days.clip(lower=0).fillna(0) + 1.0).astype(np.float32)
    feat["active_span_days"] = span_days
    feat["claims_per_30d"] = feat["n_claims"] / (span_days / 30.0)

    # Primary diagnosis & procedure entropy (will naturally be 0 in Regime B where masked)
    d1 = "ClmDiagnosisCode_1"
    p1 = "ClmProcedureCode_1"
    if d1 in c.columns and c[d1].notna().any():
        feat["diag1_nunique"] = g[d1].nunique(dropna=True).reindex(idx, fill_value=0).astype(np.float32)
        feat["diag1_entropy"] = g[d1].agg(_shannon_entropy).reindex(idx, fill_value=0.0).astype(np.float32)
    else:
        feat["diag1_nunique"] = np.float32(0.0)
        feat["diag1_entropy"] = np.float32(0.0)

    if p1 in c.columns and c[p1].notna().any():
        feat["proc1_nunique"] = g[p1].nunique(dropna=True).reindex(idx, fill_value=0).astype(np.float32)
        feat["proc1_entropy"] = g[p1].agg(_shannon_entropy).reindex(idx, fill_value=0.0).astype(np.float32)
    else:
        feat["proc1_nunique"] = np.float32(0.0)
        feat["proc1_entropy"] = np.float32(0.0)

    # Optional beneficiary attributes (toggled in Ablation A9)
    if include_bene_attributes and len(bene) > 0:
        bcols = ["BeneID", "DOB", "Gender", "RenalDiseaseIndicator", "chronic_count"] + [
            col for col in bene.columns if col.startswith("ChronicCond_")
        ]
        bsub = bene[[col for col in bcols if col in bene.columns]]
        cb = c[["Provider", "BeneID", "vis_dt"]].merge(bsub, on="BeneID", how="left")
        cb["age_at_claim"] = ((cb["vis_dt"] - cb["DOB"]).dt.days / 365.25).clip(lower=0, upper=120)
        bg = cb.groupby("Provider", observed=True)
        for col in ["age_at_claim", "Gender", "RenalDiseaseIndicator", "chronic_count"] + [
            x for x in bene.columns if x.startswith("ChronicCond_")
        ]:
            if col in cb.columns:
                feat[f"bene_{col}_mean"] = bg[col].mean().reindex(idx, fill_value=0.0).fillna(0.0).astype(np.float32)

    return feat.fillna(0.0).astype(np.float32)
