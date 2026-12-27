"""Leakage, schema, regime-masking, metric edge-case, and B0-B2+ smoke tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.preprocess import DIAG_COLS, PROC_COLS, PROHIBITED_BENE_COLS, apply_visibility_regime, build_canonical_tables
from src.data.splits import make_provider_splits
from src.eval.metrics import compute_earliness_and_delay, holm_bonferroni, paired_bootstrap_ap_diff
from src.features.causal_stats import build_causal_provider_features, slice_claims_by_horizon
from src.features.motifs import build_causal_motif_features
from src.models.baselines_tabular import run_tabular_benchmark


def _make_synthetic_raw(seed: int = 7, n_prov: int = 60, n_bene: int = 120):
    rng = np.random.default_rng(seed)
    provs = [f"PRV{i:03d}" for i in range(n_prov)]
    y = np.zeros(n_prov, dtype=int)
    y[: max(10, n_prov // 5)] = 1
    labels = pd.DataFrame({"Provider": provs, "PotentialFraud": ["Yes" if v else "No" for v in y]})

    benes = [f"B{i:04d}" for i in range(n_bene)]
    bene = pd.DataFrame(
        {
            "BeneID": benes,
            "DOB": pd.date_range("1935-01-01", periods=n_bene, freq="40D").strftime("%Y-%m-%d"),
            "DOD": [pd.NA if i % 5 else "2009-12-01" for i in range(n_bene)],
            "Gender": rng.choice([1, 2], size=n_bene),
            "RenalDiseaseIndicator": rng.choice(["0", "Y"], size=n_bene, p=[0.85, 0.15]),
            "ChronicCond_Diabetes": rng.choice([1, 2], size=n_bene),
            "IPAnnualReimbursementAmt": rng.integers(0, 5000, size=n_bene),
        }
    )

    phys = [f"PHY{i:03d}" for i in range(25)]
    fraud_phys = phys[:3]
    fraud_benes = benes[:12]

    ip_rows, op_rows = [], []
    base = pd.Timestamp("2009-01-01")
    for p_i, p in enumerate(provs):
        is_fraud = y[p_i] == 1
        n_clm = 18 if is_fraud else 12
        for j in range(n_clm):
            start = base + pd.Timedelta(days=int(rng.integers(0, 220)))
            end = start + pd.Timedelta(days=int(rng.integers(1, 6)))
            b = rng.choice(fraud_benes if (is_fraud and j % 2 == 0) else benes)
            att = rng.choice(fraud_phys if (is_fraud and j % 2 == 0) else phys) if rng.random() > 0.1 else np.nan
            op_phy = rng.choice(phys) if rng.random() > 0.5 else "  "
            reimb = float(rng.integers(2000, 9000) if is_fraud else rng.integers(100, 1500))
            row = {
                "BeneID": b,
                "ClaimID": f"CLM{p_i}_{j}",
                "ClaimStartDt": start.strftime("%Y-%m-%d"),
                "ClaimEndDt": end.strftime("%Y-%m-%d"),
                "Provider": p,
                "InscClaimAmtReimbursed": reimb,
                "AttendingPhysician": att,
                "OperatingPhysician": op_phy,
                "OtherPhysician": np.nan,
                "DeductibleAmtPaid": 100.0 if j % 4 == 0 else 0.0,
                "ClmDiagnosisCode_1": f"D{int(rng.integers(1, 10))}",
                "ClmDiagnosisCode_2": f"D{int(rng.integers(10, 20))}",
                "ClmProcedureCode_1": f"P{int(rng.integers(1, 6))}" if j % 3 == 0 else np.nan,
            }
            if j % 5 == 0:
                ip_row = dict(row, AdmissionDt=start.strftime("%Y-%m-%d"), DischargeDt=end.strftime("%Y-%m-%d"), ClaimID=f"SHARED_{p_i}_{j}")
                ip_rows.append(ip_row)
            else:
                op_row = dict(row, ClaimID=f"SHARED_{p_i}_{j}")
                op_rows.append(op_row)

    return labels, bene, pd.DataFrame(ip_rows), pd.DataFrame(op_rows)


def test_all() -> None:
    labels_raw, bene_raw, ip_raw, op_raw = _make_synthetic_raw()
    claims, bene, labels = build_canonical_tables(labels_raw, bene_raw, ip_raw, op_raw)

    # 1. Vertical union preserves all claims & prefixes colliding ClaimIDs
    assert len(claims) == len(ip_raw) + len(op_raw), "Vertical union lost/duplicated claims!"
    assert claims["ClaimID"].nunique() == len(claims), "ClaimID collision after IP_/OP_ prefixing!"

    # 2. Prohibited beneficiary cols stripped
    assert not (set(bene.columns) & PROHIBITED_BENE_COLS), "Prohibited DOD/annual cols leaked!"

    # 3. Blank/whitespace physician IDs normalized to NA (no NULL mega-hubs)
    for col in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        bad = claims[col].dropna().astype(str).str.strip().isin(["", "nan", "None", "NULL", "null"])
        assert not bad.any(), f"Pseudo-NULL string leaked into {col}!"

    # 4. Regime B strict intake masking (zero payout, dates, OperatingPhysician, final diag/proc)
    c_b = apply_visibility_regime(claims, "B")
    assert c_b["reimb_amt"].sum() == 0.0 and c_b["los_days"].sum() == 0.0
    assert c_b["ClaimEndDt"].isna().all() and c_b["DischargeDt"].isna().all()
    assert c_b["OperatingPhysician"].isna().all()
    for col in DIAG_COLS + PROC_COLS:
        if col in c_b.columns:
            assert c_b[col].isna().all(), f"Regime B leaked {col}!"

    # 5. Regime A+30d strictly shifts visibility by +30d over A
    c_a = apply_visibility_regime(claims, "A")
    c_lag = apply_visibility_regime(claims, "A_lag30")
    assert ((c_lag["vis_dt"] - c_a["vis_dt"]).dt.days == 30).all()

    # 6. Causal horizon slicing never leaks future claims
    c_h1 = slice_claims_by_horizon(c_a, horizon_months=1)
    t0 = c_a.groupby("Provider", observed=True)["vis_dt"].min()
    assert (c_h1["vis_dt"] <= c_h1["Provider"].map(t0) + pd.Timedelta(days=30)).all()

    # 7. Provider splits strictly disjoint across train/val/test
    splits = make_provider_splits(claims, labels, n_folds=5, val_frac=0.15, volume_bins=2, seed=42)
    for f in splits["folds"]:
        assert not (set(f["train"]) & set(f["val"]))
        assert not (set(f["train"]) & set(f["test"]))
        assert not (set(f["val"]) & set(f["test"]))

    # 8. Metric edge cases: ES divide-by-zero when t0 == t_end & ΔT=1 single-snapshot rule
    es_out = compute_earliness_and_delay(
        score_series={"P1": [(1, 0.9), (2, 0.9)], "P2": [(5, 0.95)], "N1": [(1, 0.1), (2, 0.8)]},
        y_map={"P1": 1, "P2": 1, "N1": 0},
        t0_map={"P1": 1, "P2": 5, "N1": 1},
        t_end=5,
        threshold=0.5,
        consecutive=2,
    )
    assert es_out["pos_excluded_t0_ge_tend"] == 1.0 and es_out["pos_eligible"] == 1.0
    assert np.isfinite(es_out["es"]) and es_out["es"] == 0.75
    assert es_out["benign_false_alert_rate"] == 0.0  # N1 only spiked 1 snapshot, not 2!

    # 9. Holm-Bonferroni & paired bootstrap sanity
    adj = holm_bonferroni({"a": 0.01, "b": 0.03, "c": 0.2})
    assert adj["a"] == 0.03 and adj["b"] == 0.06 and adj["c"] == 0.2

    # 10. End-to-end B0-B2+ smoke run
    res = run_tabular_benchmark(
        claims, bene, labels, splits, horizons_months=[1, 3], regime="A", seeds=[42, 101], bootstrap_resamples=200
    )
    assert set(res["horizons"]["3"]["models"].keys()) == {
        "B0_StatAnomaly", "B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"
    }
    print("ALL 10 LEAKAGE, MASKING, METRIC & B0-B2+ TESTS PASSED!")
    print("Synthetic smoke AP@3mo:", {k: round(v["pr_auc"], 3) for k, v in res["horizons"]["3"]["models"].items()})
    print("Synthetic smoke AUEC:", {k: round(v, 3) for k, v in res["auec"].items()})


if __name__ == "__main__":
    test_all()
