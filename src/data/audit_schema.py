"""Phase 0 integrity checker & schema audit for Mendeley 10.17632/552r52kmgb.1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_files(raw_dir: Path, expected_files: dict[str, dict[str, Any]]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    all_ok = True
    for fname, spec in expected_files.items():
        path = raw_dir / fname
        if not path.exists():
            results[fname] = {"exists": False, "ok": False}
            all_ok = False
            continue
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        ok = actual_size == spec["size"] and actual_sha == spec["sha256"]
        all_ok &= ok
        results[fname] = {
            "exists": True,
            "ok": ok,
            "size": actual_size,
            "expected_size": spec["size"],
            "sha256": actual_sha,
            "expected_sha256": spec["sha256"],
        }
    def _phys_union(dfs: list[tuple[pd.DataFrame, list[str]]]) -> int:
        all_ids: set[str] = set()
        for df, cols in dfs:
            for c in cols:
                all_ids.update(df[c].dropna().astype(str).unique())
        return len(all_ids)

    admit_diag_stats = {}
    for tag, df in (("ip", ip), ("op", op)):
        if "ClmAdmitDiagnosisCode" in df.columns:
            admit_diag_stats[tag] = {
                "present": True,
                "null_count": int(df["ClmAdmitDiagnosisCode"].isna().sum()),
                "non_null_pct": float(df["ClmAdmitDiagnosisCode"].notna().mean() * 100.0),
            }
        else:
            admit_diag_stats[tag] = {"present": False, "null_count": len(df), "non_null_pct": 0.0}

    return {"all_ok": all_ok, "files": results}


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def audit_tables(raw_dir: Path) -> dict[str, Any]:
    labels = pd.read_csv(raw_dir / "Train.csv")
    bene = pd.read_csv(raw_dir / "Train_Beneficiarydata.csv")
    ip = pd.read_csv(raw_dir / "Train_Inpatientdata.csv", low_memory=False)
    op = pd.read_csv(raw_dir / "Train_Outpatientdata.csv", low_memory=False)

    ip_id = set(ip["ClaimID"].astype(str))
    op_id = set(op["ClaimID"].astype(str))
    claim_id_overlap = len(ip_id & op_id)

    phys_cols_ip = [c for c in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"] if c in ip.columns]
    phys_cols_op = [c for c in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"] if c in op.columns]

    def _phys_stats(df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
        all_ids: set[str] = set()
        missing = {}
        for c in cols:
            s = df[c]
            missing[c] = {"null_count": int(s.isna().sum()), "null_pct": float(s.isna().mean() * 100)}
            all_ids.update(s.dropna().astype(str).unique())
        return {"unique_total": len(all_ids), "missing_by_role": missing}

    def _date_stats(df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for c in cols:
            if c in df.columns:
                dt = pd.to_datetime(df[c], errors="coerce")
                out[c] = {
                    "min": str(dt.min().date()) if dt.notna().any() else None,
                    "max": str(dt.max().date()) if dt.notna().any() else None,
                    "null_count": int(dt.isna().sum()),
                }
        if "ClaimStartDt" in df.columns and "ClaimEndDt" in df.columns:
            cs = pd.to_datetime(df["ClaimStartDt"], errors="coerce")
            ce = pd.to_datetime(df["ClaimEndDt"], errors="coerce")
            out["end_before_start"] = int((ce < cs).sum())
        if "AdmissionDt" in df.columns and "DischargeDt" in df.columns:
            ad = pd.to_datetime(df["AdmissionDt"], errors="coerce")
            dd = pd.to_datetime(df["DischargeDt"], errors="coerce")
            out["discharge_before_admission"] = int((dd < ad).sum())
        return out

    diag_cols = sorted({c for c in list(ip.columns) + list(op.columns) if c.startswith("ClmDiagnosisCode_")})
    proc_cols = sorted({c for c in list(ip.columns) + list(op.columns) if c.startswith("ClmProcedureCode_")})
    diag_vocab = set()
    proc_vocab = set()
    for df in (ip, op):
        for c in diag_cols:
            if c in df.columns:
                diag_vocab.update(df[c].dropna().astype(str).unique())
        for c in proc_cols:
            if c in df.columns:
                proc_vocab.update(df[c].dropna().astype(str).unique())

    target_col = _find_col(labels, ["PotentialFraud", "Target"])
    pos_count = int((labels[target_col].astype(str).str.strip().str.lower().isin(["yes", "1", "true"])).sum()) if target_col else 0
    total_prov = len(labels)

    bene_col = _find_col(bene, ["BeneID", "Bene_ID"])
    chronic_cols = [c for c in bene.columns if c.startswith("ChronicCond_")]
    chronic_vals = {c: sorted(bene[c].dropna().unique().tolist())[:5] for c in chronic_cols}

    def _phys_union(dfs: list[tuple[pd.DataFrame, list[str]]]) -> int:
        all_ids: set[str] = set()
        for df, cols in dfs:
            for c in cols:
                all_ids.update(df[c].dropna().astype(str).unique())
        return len(all_ids)

    admit_diag_stats = {}
    for tag, df in (("ip", ip), ("op", op)):
        if "ClmAdmitDiagnosisCode" in df.columns:
            admit_diag_stats[tag] = {
                "present": True,
                "null_count": int(df["ClmAdmitDiagnosisCode"].isna().sum()),
                "non_null_pct": float(df["ClmAdmitDiagnosisCode"].notna().mean() * 100.0),
            }
        else:
            admit_diag_stats[tag] = {"present": False, "null_count": len(df), "non_null_pct": 0.0}

    return {
        "columns": {
            "Train.csv": list(labels.columns),
            "Train_Beneficiarydata.csv": list(bene.columns),
            "Train_Inpatientdata.csv": list(ip.columns),
            "Train_Outpatientdata.csv": list(op.columns),
        },
        "counts": {
            "providers": total_prov,
            "positive_providers": pos_count,
            "negative_providers": total_prov - pos_count,
            "positive_rate_pct": round(100.0 * pos_count / max(total_prov, 1), 3),
            "beneficiaries": int(bene[bene_col].nunique()) if bene_col else len(bene),
            "bene_rows": len(bene),
            "ip_rows": len(ip),
            "op_rows": len(op),
            "total_claims": len(ip) + len(op),
            "claim_id_overlap_ip_op": claim_id_overlap,
            "ip_exact_dups": int(ip.duplicated().sum()),
            "op_exact_dups": int(op.duplicated().sum()),
            "bene_exact_dups": int(bene.duplicated().sum()),
            "labels_exact_dups": int(labels.duplicated().sum()),
            "unique_diag_codes": len(diag_vocab),
            "unique_proc_codes": len(proc_vocab),
            "unique_physicians_total": _phys_union([(ip, phys_cols_ip), (op, phys_cols_op)]),
            "claim_id_null_ip": int(ip["ClaimID"].isna().sum()),
            "claim_id_null_op": int(op["ClaimID"].isna().sum()),
            "unique_providers_in_claims": len(set(ip["Provider"].astype(str)) | set(op["Provider"].astype(str))),
        },
        "has_admit_diag_code": {
            "ip": "ClmAdmitDiagnosisCode" in ip.columns,
            "op": "ClmAdmitDiagnosisCode" in op.columns,
        },
        "admit_diag_code_stats": admit_diag_stats,
        "has_diag_group_code": {
            "ip": "DiagnosisGroupCode" in ip.columns,
            "op": "DiagnosisGroupCode" in op.columns,
        },
        "physicians": {
            "ip": _phys_stats(ip, phys_cols_ip),
            "op": _phys_stats(op, phys_cols_op),
        },
        "dates": {
            "ip": _date_stats(ip, ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt"]),
            "op": _date_stats(op, ["ClaimStartDt", "ClaimEndDt"]),
        },
        "beneficiary_encodings": {
            "renal_values": sorted(bene["RenalDiseaseIndicator"].dropna().astype(str).unique().tolist())[:10]
            if "RenalDiseaseIndicator" in bene.columns
            else [],
            "gender_values": sorted(bene["Gender"].dropna().unique().tolist())[:10] if "Gender" in bene.columns else [],
            "has_dod": "DOD" in bene.columns,
            "annual_amt_cols": [c for c in bene.columns if "Annual" in c],
            "chronic_cols_sample_values": chronic_vals,
        },
        "reimbursement": {
            "ip_min": float(ip["InscClaimAmtReimbursed"].min()),
            "ip_max": float(ip["InscClaimAmtReimbursed"].max()),
            "ip_neg_count": int((ip["InscClaimAmtReimbursed"] < 0).sum()),
            "op_min": float(op["InscClaimAmtReimbursed"].min()),
            "op_max": float(op["InscClaimAmtReimbursed"].max()),
            "op_neg_count": int((op["InscClaimAmtReimbursed"] < 0).sum()),
        },
        "diag_cols": diag_cols,
        "proc_cols": proc_cols,
    }


def render_markdown_report(hash_report: dict[str, Any], audit: dict[str, Any]) -> str:
    c = audit["counts"]
    lines = [
        "# Verified Data Audit Report (`10.17632/552r52kmgb.1`)",
        "",
        "## 1. SHA-256 Verification",
        "",
        "| File | OK | Size | SHA-256 |",
        "| :--- | :---: | ---: | :--- |",
    ]
    for fn, info in hash_report["files"].items():
        lines.append(f"| `{fn}` | {'YES' if info.get('ok') else 'NO'} | `{info.get('size', '-')}` | `{info.get('sha256', '-')}` |")
    lines += [
        "",
        "## 2. Entity & Table Counts",
        "",
        f"- **Providers:** `{c['providers']}` (`{c['positive_providers']}` positive = `{c['positive_rate_pct']}%`, `{c['negative_providers']}` negative)",
        f"- **Providers appearing in claims:** `{c['unique_providers_in_claims']}`",
        f"- **Beneficiaries:** `{c['beneficiaries']}` unique (`{c['bene_rows']}` rows)",
        f"- **Inpatient claims:** `{c['ip_rows']}` (exact dups: `{c['ip_exact_dups']}`)",
        f"- **Outpatient claims:** `{c['op_rows']}` (exact dups: `{c['op_exact_dups']}`)",
        f"- **ClaimID overlap (IP ∩ OP):** `{c['claim_id_overlap_ip_op']}`",
        f"- **Unique diagnosis codes:** `{c['unique_diag_codes']}` | **Unique procedure codes:** `{c['unique_proc_codes']}` | **Unique physicians (union IP∪OP):** `{c.get('unique_physicians_total', 'N/A')}`",
        f"- **Null ClaimIDs:** IP=`{c.get('claim_id_null_ip', 'N/A')}`, OP=`{c.get('claim_id_null_op', 'N/A')}`",
        f"- **`ClmAdmitDiagnosisCode` present:** IP=`{audit['has_admit_diag_code']['ip']}` (`{audit.get('admit_diag_code_stats', {}).get('ip', {}).get('non_null_pct', 0.0):.2f}%` non-null), OP=`{audit['has_admit_diag_code']['op']}` (`{audit.get('admit_diag_code_stats', {}).get('op', {}).get('non_null_pct', 0.0):.2f}%` non-null)",
        f"- **Beneficiary `DOD` present:** `{audit['beneficiary_encodings']['has_dod']}` | **Annual amt cols:** `{audit['beneficiary_encodings']['annual_amt_cols']}`",
        "",
        "## 3. Date Coverage & Anomalies",
        "",
        "```json",
        json.dumps(audit["dates"], indent=2),
        "```",
        "",
        "## 4. Physician Missingness",
        "",
        "```json",
        json.dumps(audit["physicians"], indent=2),
        "```",
        "",
        "## 5. Reimbursement Checks",
        "",
        "```json",
        json.dumps(audit["reimbursement"], indent=2),
        "```",
    ]
    return "\n".join(lines) + "\n"


def main(config_path: str = "configs/base.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    raw_dir = Path(cfg["data"]["raw_dir"])
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    hash_report = verify_raw_files(raw_dir, cfg["data"]["expected_files"])
    if not hash_report["all_ok"]:
        (reports_dir / "data_hash_check.json").write_text(json.dumps(hash_report, indent=2))
        raise SystemExit(
            f"Raw dataset missing or SHA-256 mismatch in {raw_dir}. "
            "Download the 4 CSVs from https://data.mendeley.com/datasets/552r52kmgb/1 into data/raw/."
        )

    audit = audit_tables(raw_dir)
    payload = {"hashes": hash_report, "audit": audit}
    (reports_dir / "data_audit.json").write_text(json.dumps(payload, indent=2))
    (reports_dir / "DATA_AUDIT.md").write_text(render_markdown_report(hash_report, audit))
    print(f"Audit complete. Saved reports/DATA_AUDIT.md and reports/data_audit.json")


if __name__ == "__main__":
    main()
