"""Table-Level Controlled Motif-Injection Benchmark (v2 locked).

Carries the word "coordinated" rigorously without overclaiming on Data-1:
- Injects synthetic motifs directly into copies of the RAW claim tables BEFORE feature
  engineering, motif extraction, and graph construction, so B2+ and P1 see identical data.
- Dedicated binary label `y_motif ∈ {0, 1}` injected EXCLUSIVELY into originally unflagged
  (`y == 0`) providers.
- Pairs positive rings (`y_motif = 1`) with matched legitimate look-alike clusters (`y_motif = 0`)
  on separate unflagged providers.
- Excludes originally flagged (`y == 1`) providers from motif-injection evaluation so real-label
  ambiguity never contaminates ground truth.
- Supports anti-memorization variant splits (`train_variants` vs held-out `test_variants`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

MotifVariant = Literal["churn_loop", "phy_triad", "sync_burst", "template_reuse", "lookalike_referral"]


@dataclass
class InjectedMotifDataset:
    claims_injected: pd.DataFrame
    y_motif_labels: pd.DataFrame           # columns: [Provider, y_motif, variant, ring_id, onset_dt]
    injected_claim_ids: set[str]           # ground-truth injected claim IDs for explainer edge P/R/IoU
    eval_providers: list[str]              # ONLY originally unflagged providers (real Yes excluded!)
    ring_edges_gt: list[dict[str, str]]    # ground-truth (Provider, EntityType, EntityID, ring_id)


def _base_claim_row(
    template: pd.Series,
    claim_id: str,
    prov: str,
    bene: str,
    att_phy: str,
    op_phy: str | None,
    dt_start: pd.Timestamp,
    duration_days: int,
    reimb: float,
    diag_codes: list[str],
    proc_codes: list[str],
) -> dict:
    row = template.to_dict()
    row["ClaimID"] = claim_id
    row["Provider"] = prov
    row["BeneID"] = bene
    row["AttendingPhysician"] = att_phy
    row["OperatingPhysician"] = op_phy if op_phy is not None else pd.NA
    row["OtherPhysician"] = pd.NA
    row["is_inpatient"] = np.int8(0)
    row["ClaimStartDt"] = dt_start
    row["ClaimEndDt"] = dt_start + pd.Timedelta(days=duration_days)
    row["AdmissionDt"] = pd.NaT
    row["DischargeDt"] = pd.NaT
    row["InscClaimAmtReimbursed"] = float(reimb)
    row["reimb_amt"] = np.float32(reimb)
    row["reimb_log"] = np.float32(np.log1p(max(reimb, 0.0)))
    row["claim_duration_days"] = np.float32(duration_days)
    row["los_days"] = np.float32(0.0)
    row["vis_dt_A"] = row["ClaimEndDt"]
    row["vis_dt_A_lag30"] = row["ClaimEndDt"] + pd.Timedelta(days=30)
    row["vis_dt_B"] = row["ClaimStartDt"]
    row["has_attending"] = np.int8(1)
    row["has_operating"] = np.int8(1 if op_phy is not None else 0)
    row["has_other"] = np.int8(0)
    row["att_eq_op"] = np.int8(1 if (op_phy is not None and op_phy == att_phy) else 0)
    for i in range(1, 11):
        row[f"ClmDiagnosisCode_{i}"] = diag_codes[i - 1] if i <= len(diag_codes) else pd.NA
    for i in range(1, 7):
        row[f"ClmProcedureCode_{i}"] = proc_codes[i - 1] if i <= len(proc_codes) else pd.NA
    row["n_diag"] = np.int8(len(diag_codes))
    row["n_proc"] = np.int8(len(proc_codes))
    return row


def inject_motifs_into_claims(
    claims: pd.DataFrame,
    labels: pd.DataFrame,
    variants: tuple[MotifVariant, ...] = ("churn_loop", "phy_triad", "sync_burst", "template_reuse"),
    n_rings_per_variant: int = 8,
    n_lookalike_rings: int = 12,
    ring_size: int = 3,
    seed: int = 42,
) -> InjectedMotifDataset:
    """Inject controlled coordination motifs + matched look-alike referrals into raw claims."""
    rng = np.random.default_rng(seed)
    unflagged = labels.loc[labels["y"] == 0, "Provider"].astype(str).tolist()
    rng.shuffle(unflagged)

    total_needed = (len(variants) * n_rings_per_variant + n_lookalike_rings) * ring_size
    if total_needed > len(unflagged):
        raise ValueError(f"Need {total_needed} unflagged providers, only {len(unflagged)} available.")

    template = claims.loc[claims["is_inpatient"] == 0].iloc[0]
    benes_pool = claims["BeneID"].dropna().astype(str).unique().tolist()
    phys_pool = claims["AttendingPhysician"].dropna().astype(str).unique().tolist()
    diag_pool = claims["ClmDiagnosisCode_1"].dropna().astype(str).unique().tolist()
    proc_pool = claims["ClmProcedureCode_1"].dropna().astype(str).unique().tolist() if "ClmProcedureCode_1" in claims.columns else []

    new_rows: list[dict] = []
    injected_ids: set[str] = set()
    gt_edges: list[dict[str, str]] = []
    label_rows: dict[str, dict] = {}
    cursor = 0
    ring_counter = 0

    def _take_ring() -> list[str]:
        nonlocal cursor
        grp = unflagged[cursor : cursor + ring_size]
        cursor += ring_size
        return grp

    # Inject positive coordinated motifs
    for var in variants:
        for _ in range(n_rings_per_variant):
            ring_counter += 1
            ring_id = f"RING_{var}_{ring_counter:03d}"
            ring_provs = _take_ring()
            onset = pd.Timestamp("2009-03-01") + pd.Timedelta(days=int(rng.integers(0, 150)))
            shared_benes = rng.choice(benes_pool, size=6, replace=False).tolist()
            shared_phy = f"INJ_PHY_{ring_counter:03d}"
            rare_diags = rng.choice(diag_pool, size=3, replace=False).tolist()
            rare_procs = rng.choice(proc_pool, size=min(2, len(proc_pool)), replace=False).tolist() if proc_pool else []

            for p in ring_provs:
                label_rows[p] = {"Provider": p, "y_motif": 1, "variant": var, "ring_id": ring_id, "onset_dt": str(onset.date())}

            if var == "churn_loop":
                # Rapid B visits P0 -> P1 -> P2 -> P0 with <= 5-day gaps
                for b_i, b in enumerate(shared_benes):
                    for cycle in range(2):
                        for step, p in enumerate(ring_provs):
                            dt = onset + pd.Timedelta(days=b_i * 2 + cycle * 14 + step * 4)
                            cid = f"INJ_{ring_id}_{b_i}_{cycle}_{step}"
                            phy = str(rng.choice(phys_pool))
                            new_rows.append(_base_claim_row(template, cid, p, b, phy, None, dt, 1, 950.0, rare_diags[:1], []))
                            injected_ids.add(cid)
                            gt_edges.append({"Provider": p, "EntityType": "B", "EntityID": b, "ring_id": ring_id})

            elif var == "phy_triad":
                # Shared attending/operating physician across all ring providers + shared patients
                for b_i, b in enumerate(shared_benes[:4]):
                    for p_i, p in enumerate(ring_provs):
                        dt = onset + pd.Timedelta(days=b_i * 5 + p_i * 2)
                        cid = f"INJ_{ring_id}_{b_i}_{p_i}"
                        att = shared_phy if p_i % 2 == 0 else str(rng.choice(phys_pool))
                        op = shared_phy if p_i % 2 == 1 else shared_phy
                        new_rows.append(_base_claim_row(template, cid, p, b, att, op, dt, 2, 1600.0, rare_diags[:2], rare_procs[:1]))
                        injected_ids.add(cid)
                        gt_edges.append({"Provider": p, "EntityType": "Phy", "EntityID": shared_phy, "ring_id": ring_id})
                        gt_edges.append({"Provider": p, "EntityType": "B", "EntityID": b, "ring_id": ring_id})

            elif var == "sync_burst":
                # Synchronized high-reimbursement burst across linked providers within 7 days
                for p_i, p in enumerate(ring_provs):
                    for k in range(6):
                        b = shared_benes[k % len(shared_benes)]
                        dt = onset + pd.Timedelta(days=int(rng.integers(0, 7)))
                        cid = f"INJ_{ring_id}_{p_i}_{k}"
                        new_rows.append(_base_claim_row(template, cid, p, b, shared_phy, None, dt, 1, float(rng.uniform(4500, 8500)), rare_diags, rare_procs))
                        injected_ids.add(cid)
                        gt_edges.append({"Provider": p, "EntityType": "Phy", "EntityID": shared_phy, "ring_id": ring_id})

            elif var == "template_reuse":
                # Identical multi-code template repeated across unrelated beneficiaries
                for p_i, p in enumerate(ring_provs):
                    for k in range(6):
                        b = str(rng.choice(benes_pool))
                        dt = onset + pd.Timedelta(days=k * 6 + p_i)
                        cid = f"INJ_{ring_id}_{p_i}_{k}"
                        new_rows.append(_base_claim_row(template, cid, p, b, str(rng.choice(phys_pool)), None, dt, 1, 1400.0, rare_diags, rare_procs))
                        injected_ids.add(cid)
                        for d in rare_diags:
                            gt_edges.append({"Provider": p, "EntityType": "D", "EntityID": d, "ring_id": ring_id})

    # Inject matched LEGITIMATE LOOK-ALIKE referral networks (y_motif = 0!)
    for lk in range(n_lookalike_rings):
        ring_id = f"LOOKALIKE_{lk:03d}"
        ring_provs = _take_ring()
        onset = pd.Timestamp("2009-03-01") + pd.Timedelta(days=int(rng.integers(0, 150)))
        shared_benes = rng.choice(benes_pool, size=4, replace=False).tolist()
        shared_phy = f"LK_PHY_{lk:03d}"
        for p in ring_provs:
            label_rows[p] = {"Provider": p, "y_motif": 0, "variant": "lookalike_referral", "ring_id": ring_id, "onset_dt": str(onset.date())}
        for b_i, b in enumerate(shared_benes):
            for p_i, p in enumerate(ring_provs):
                # Normal referral spacing (25-40 days apart) & routine reimbursement
                dt = onset + pd.Timedelta(days=b_i * 15 + p_i * 30)
                cid = f"INJ_{ring_id}_{b_i}_{p_i}"
                new_rows.append(_base_claim_row(template, cid, p, b, shared_phy, None, dt, 1, float(rng.uniform(150, 450)), diag_pool[:1], []))
                injected_ids.add(cid)

    # All remaining unflagged providers have y_motif = 0, variant = "clean"
    for p in unflagged[cursor:]:
        label_rows[p] = {"Provider": p, "y_motif": 0, "variant": "clean", "ring_id": "", "onset_dt": ""}

    new_df = pd.DataFrame(new_rows)
    non_empty_cols = [col for col in claims.columns if col in new_df.columns and not new_df[col].isna().all()]
    claims_inj = pd.concat([claims, new_df[non_empty_cols].reindex(columns=claims.columns)], axis=0, ignore_index=True) if len(new_df) else claims.copy()
    y_df = pd.DataFrame(list(label_rows.values())).sort_values("Provider").reset_index(drop=True)
    return InjectedMotifDataset(
        claims_injected=claims_inj,
        y_motif_labels=y_df,
        injected_claim_ids=injected_ids,
        eval_providers=sorted(unflagged),
        ring_edges_gt=gt_edges,
    )
