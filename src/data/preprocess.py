"""Canonical vertical-union preprocessing with Regime A / A+30d / B masking."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Regime = Literal["A", "A_lag30", "B"]

DIAG_COLS = [f"ClmDiagnosisCode_{i}" for i in range(1, 11)]
PROC_COLS = [f"ClmProcedureCode_{i}" for i in range(1, 7)]
PROHIBITED_BENE_COLS = {
    "DOD",
    "IPAnnualReimbursementAmt",
    "IPAnnualDeductibleAmt",
    "OPAnnualReimbursementAmt",
    "OPAnnualDeductibleAmt",
}


def _standardize_bene_id(df: pd.DataFrame) -> pd.DataFrame:
    if "Bene_ID" in df.columns and "BeneID" not in df.columns:
        df = df.rename(columns={"Bene_ID": "BeneID"})
    if "Country" in df.columns and "County" not in df.columns:
        df = df.rename(columns={"Country": "County"})
    return df


def _clean_id_series(s: pd.Series) -> pd.Series:
    """Normalize blank/whitespace IDs to pd.NA so NULL mega-hubs are never created."""
    out = s.astype("string").str.strip()
    out = out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NULL": pd.NA, "null": pd.NA})
    return out


def _signed_log1p(x: pd.Series) -> pd.Series:
    arr = pd.to_numeric(x, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    return pd.Series(np.sign(arr) * np.log1p(np.abs(arr)), index=x.index, dtype=np.float32)


def load_raw_tables(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(raw_dir / "Train.csv")
    bene = pd.read_csv(raw_dir / "Train_Beneficiarydata.csv")
    ip = pd.read_csv(raw_dir / "Train_Inpatientdata.csv", low_memory=False)
    op = pd.read_csv(raw_dir / "Train_Outpatientdata.csv", low_memory=False)
    return labels, bene, ip, op


def build_canonical_tables(
    labels_raw: pd.DataFrame,
    bene_raw: pd.DataFrame,
    ip_raw: pd.DataFrame,
    op_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly cleaned (claims, beneficiaries, provider_labels) tables.

    Uses vertical concatenation + `is_inpatient` (NEVER horizontal outer merge).
    Drops prohibited beneficiary fields (`DOD`, annual reimbursement/deductible totals).
    """
    labels = labels_raw.copy()
    target_col = "PotentialFraud" if "PotentialFraud" in labels.columns else "Target"
    labels["Provider"] = _clean_id_series(labels["Provider"])
    labels["y"] = labels[target_col].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(np.int8)
    labels = labels[["Provider", "y"]].drop_duplicates(subset=["Provider"]).reset_index(drop=True)

    bene = _standardize_bene_id(bene_raw.copy())
    bene["BeneID"] = _clean_id_series(bene["BeneID"])
    bene = bene.drop(columns=[c for c in bene.columns if c in PROHIBITED_BENE_COLS], errors="ignore")
    bene["DOB"] = pd.to_datetime(bene["DOB"], errors="coerce")

    if "Gender" in bene.columns:
        bene["Gender"] = pd.to_numeric(bene["Gender"], errors="coerce").replace({2: 0}).fillna(-1).astype(np.int8)
    if "RenalDiseaseIndicator" in bene.columns:
        r = bene["RenalDiseaseIndicator"].astype(str).str.strip().str.upper()
        bene["RenalDiseaseIndicator"] = r.isin(["Y", "1", "YES", "TRUE"]).astype(np.int8)

    chronic_cols = sorted(c for c in bene.columns if c.startswith("ChronicCond_"))
    for c in chronic_cols:
        bene[c] = pd.to_numeric(bene[c], errors="coerce").replace({2: 0}).fillna(0).astype(np.int8)
    bene["chronic_count"] = bene[chronic_cols].sum(axis=1).astype(np.int8) if chronic_cols else np.int8(0)
    bene = bene.drop_duplicates(subset=["BeneID"]).reset_index(drop=True)

    ip = _standardize_bene_id(ip_raw.copy())
    op = _standardize_bene_id(op_raw.copy())
    ip["is_inpatient"] = np.int8(1)
    op["is_inpatient"] = np.int8(0)

    # Prefix ClaimID safely without stringifying missing values into "IP_<NA>"
    for prefix, df in (("IP_", ip), ("OP_", op)):
        clean_cid = _clean_id_series(df["ClaimID"])
        if clean_cid.isna().any():
            raise ValueError(f"Missing ClaimID detected in {prefix.rstrip('_')} table ({int(clean_cid.isna().sum())} rows).")
        df["ClaimID"] = prefix + clean_cid.astype(str)

    # Align columns for vertical union
    all_cols = sorted(set(ip.columns) | set(op.columns))
    for df in (ip, op):
        for c in all_cols:
            if c not in df.columns:
                df[c] = pd.NA
    claims = pd.concat([ip[all_cols], op[all_cols]], axis=0, ignore_index=True)
    claims = claims.drop_duplicates().reset_index(drop=True)

    for id_col in ["Provider", "BeneID", "AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        if id_col in claims.columns:
            claims[id_col] = _clean_id_series(claims[id_col])
    for code_col in DIAG_COLS + PROC_COLS + ["ClmAdmitDiagnosisCode", "DiagnosisGroupCode"]:
        if code_col in claims.columns:
            claims[code_col] = _clean_id_series(claims[code_col])

    for dt_col in ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt"]:
        if dt_col in claims.columns:
            claims[dt_col] = pd.to_datetime(claims[dt_col], errors="coerce")
        else:
            claims[dt_col] = pd.NaT

    # Numeric claims fields
    claims["reimb_amt"] = pd.to_numeric(claims["InscClaimAmtReimbursed"], errors="coerce").fillna(0.0).astype(np.float32)
    claims["reimb_log"] = _signed_log1p(claims["reimb_amt"])
    if "DeductibleAmtPaid" in claims.columns:
        claims["deductible_amt"] = pd.to_numeric(claims["DeductibleAmtPaid"], errors="coerce").fillna(0.0).astype(np.float32)
    else:
        claims["deductible_amt"] = np.float32(0.0)

    claims["claim_duration_days"] = (
        (claims["ClaimEndDt"] - claims["ClaimStartDt"]).dt.days.clip(lower=0).fillna(0).astype(np.float32)
    )
    claims["los_days"] = (
        (claims["DischargeDt"] - claims["AdmissionDt"]).dt.days.clip(lower=0).fillna(0).astype(np.float32)
    )

    present_diag = [c for c in DIAG_COLS if c in claims.columns]
    present_proc = [c for c in PROC_COLS if c in claims.columns]
    claims["n_diag"] = claims[present_diag].notna().sum(axis=1).astype(np.int8) if present_diag else np.int8(0)
    claims["n_proc"] = claims[present_proc].notna().sum(axis=1).astype(np.int8) if present_proc else np.int8(0)

    claims["has_attending"] = claims["AttendingPhysician"].notna().astype(np.int8) if "AttendingPhysician" in claims.columns else np.int8(0)
    claims["has_operating"] = claims["OperatingPhysician"].notna().astype(np.int8) if "OperatingPhysician" in claims.columns else np.int8(0)
    claims["has_other"] = claims["OtherPhysician"].notna().astype(np.int8) if "OtherPhysician" in claims.columns else np.int8(0)
    claims["att_eq_op"] = (
        claims["AttendingPhysician"].notna()
        & claims["OperatingPhysician"].notna()
        & (claims["AttendingPhysician"] == claims["OperatingPhysician"])
    ).astype(np.int8)

    # Precompute visibility timestamps for all 3 locked regimes (v2)
    end_of_service = claims[["ClaimEndDt", "DischargeDt"]].max(axis=1)
    end_of_service = end_of_service.fillna(claims["ClaimEndDt"]).fillna(claims["ClaimStartDt"])
    intake_dt = claims["AdmissionDt"].fillna(claims["ClaimStartDt"]).fillna(claims["ClaimEndDt"])

    claims["vis_dt_A"] = end_of_service
    claims["vis_dt_A_lag30"] = end_of_service + pd.Timedelta(days=30)
    claims["vis_dt_B"] = intake_dt

    return claims, bene, labels


def apply_visibility_regime(claims: pd.DataFrame, regime: Regime) -> pd.DataFrame:
    """Return a copy of claims restricted to fields genuinely visible under `regime`.

    - Regime A: End-of-service (`max(ClaimEndDt, DischargeDt)` for IP, `ClaimEndDt` for OP).
    - Regime A_lag30: End-of-service + 30-day adjudication lag sensitivity.
    - Regime B (v2 strict intake-only): Intake date (`AdmissionDt`/`ClaimStartDt`); masks
      ClaimEndDt, DischargeDt, payout, deductible, LOS, ClaimDuration, OperatingPhysician,
      ClmProcedureCode_*, and final ClmDiagnosisCode_* (retains ClmAdmitDiagnosisCode if present).
    """
    out = claims.copy()
    if regime == "A":
        out["vis_dt"] = out["vis_dt_A"]
    elif regime == "A_lag30":
        out["vis_dt"] = out["vis_dt_A_lag30"]
    elif regime == "B":
        out["vis_dt"] = out["vis_dt_B"]
        mask_numeric = ["reimb_amt", "reimb_log", "deductible_amt", "claim_duration_days", "los_days", "n_diag", "n_proc", "has_operating", "att_eq_op"]
        for c in mask_numeric:
            if c in out.columns:
                out[c] = 0.0
        for c in ["ClaimEndDt", "DischargeDt"]:
            if c in out.columns:
                out[c] = pd.NaT
        mask_ids = (
            ["OperatingPhysician", "DiagnosisGroupCode"]
            + [c for c in PROC_COLS if c in out.columns]
            + [c for c in DIAG_COLS if c in out.columns]
        )
        for c in mask_ids:
            if c in out.columns:
                out[c] = pd.NA
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return out


def save_processed(raw_dir: Path, processed_dir: Path) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    labels_raw, bene_raw, ip_raw, op_raw = load_raw_tables(raw_dir)
    claims, bene, labels = build_canonical_tables(labels_raw, bene_raw, ip_raw, op_raw)
    claims.to_parquet(processed_dir / "claims.parquet", index=False)
    bene.to_parquet(processed_dir / "beneficiaries.parquet", index=False)
    labels.to_parquet(processed_dir / "labels.parquet", index=False)
    print(f"Saved canonical tables to {processed_dir}: claims={len(claims)}, bene={len(bene)}, providers={len(labels)}")


if __name__ == "__main__":
    import yaml

    cfg = yaml.safe_load(Path("configs/base.yaml").read_text())
    save_processed(Path(cfg["data"]["raw_dir"]), Path(cfg["data"]["processed_dir"]))
