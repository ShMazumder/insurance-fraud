"""Table-Level Controlled Motif-Injection Benchmark (v2 confounder-free).

Fixes vs v1:
- Eliminates ALL trivial marginal confounders between positive rings (`y_motif = 1`) and
  matched legitimate look-alike clusters (`y_motif = 0`):
    * Real physician IDs sampled from `claims` (NO `INJ_PHY_*` / `LK_PHY_*` prefixes).
    * Identical reimbursement distribution drawn from the real outpatient claim pool
      (NO `$150-$450` vs `$950-$8500` dead giveaway!).
    * Identical diagnosis/procedure code cardinalities (`n_diag`, `n_proc`) sampled from
      the same code pools (NO `diag_pool[:1]` hardcoding!).
    * Identical per-ring claim counts (ONLY temporal/relational coordination differs!).
- Builds synthetic rows cleanly without cloning row 0 of `claims` (`ClmAdmitDiagnosisCode`,
  `DeductibleAmtPaid`, etc. are NOT leaked from a template row).
- Deduplicates `ring_edges_gt` and provides `save_injected_dataset()` persisting all
  ground-truth artifacts (`injected_claim_ids.json`, `ring_edges_gt.parquet`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

MotifVariant = Literal["churn_loop", "phy_triad", "sync_burst", "template_reuse", "lookalike_referral"]


@dataclass
class InjectedMotifDataset:
    claims_injected: pd.DataFrame
    y_motif_labels: pd.DataFrame           # [Provider, y_motif, variant, ring_id, onset_dt]
    injected_claim_ids: set[str]           # ground-truth injected claim IDs
    eval_providers: list[str]              # ONLY originally unflagged (y == 0) providers
    ring_edges_gt: list[dict[str, str]]    # deduplicated (Provider, EntityType, EntityID, ring_id)


def _clean_claim_row(
    columns: list[str],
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
    row: dict = {c: pd.NA for c in columns}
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
    row["DeductibleAmtPaid"] = np.float32(0.0)
    row["ClmAdmitDiagnosisCode"] = pd.NA
    row["DiagnosisGroupCode"] = pd.NA
    row["reimb_amt"] = np.float32(reimb)
    row["reimb_log"] = np.float32(np.log1p(max(reimb, 0.0)))
    row["deductible_amt"] = np.float32(0.0)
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
        col = f"ClmDiagnosisCode_{i}"
        if col in row:
            row[col] = diag_codes[i - 1] if i <= len(diag_codes) else pd.NA
    for i in range(1, 7):
        col = f"ClmProcedureCode_{i}"
        if col in row:
            row[col] = proc_codes[i - 1] if i <= len(proc_codes) else pd.NA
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
    """Inject confounder-matched coordination motifs + legitimate look-alike clusters."""
    rng = np.random.default_rng(seed)
    unflagged = labels.loc[labels["y"] == 0, "Provider"].astype(str).tolist()
    rng.shuffle(unflagged)

    total_needed = (len(variants) * n_rings_per_variant + n_lookalike_rings) * ring_size
    if total_needed > len(unflagged):
        raise ValueError(f"Need {total_needed} unflagged providers, only {len(unflagged)} available.")

    op_claims = claims.loc[claims["is_inpatient"] == 0]
    if len(op_claims) == 0:
        op_claims = claims
    reimb_pool = op_claims["reimb_amt"].dropna().to_numpy(dtype=np.float64)
    reimb_pool = reimb_pool[reimb_pool > 0] if (reimb_pool > 0).any() else np.array([500.0, 1000.0, 1500.0])
    hi_reimb_pool = reimb_pool[reimb_pool >= np.quantile(reimb_pool, 0.75)]
    if len(hi_reimb_pool) == 0:
        hi_reimb_pool = reimb_pool

    benes_pool = claims["BeneID"].dropna().astype(str).unique().tolist()
    phys_pool = claims["AttendingPhysician"].dropna().astype(str).unique().tolist()
    diag_pool = claims["ClmDiagnosisCode_1"].dropna().astype(str).unique().tolist()
    proc_pool = claims["ClmProcedureCode_1"].dropna().astype(str).unique().tolist() if "ClmProcedureCode_1" in claims.columns else []

    if len(phys_pool) == 0 or len(benes_pool) == 0 or len(diag_pool) == 0:
        raise ValueError("Claims table lacks required non-empty BeneID/Physician/Diagnosis pools.")

    n_diag_fixed = min(2, len(diag_pool))
    n_proc_fixed = min(1, len(proc_pool)) if proc_pool else 0
    cols = list(claims.columns)

    new_rows: list[dict] = []
    injected_ids: set[str] = set()
    gt_edge_set: set[tuple[str, str, str, str]] = set()
    label_rows: dict[str, dict] = {}
    cursor = 0
    ring_counter = 0
    phy_cursor = 0
    shuffled_phys = list(phys_pool)
    rng.shuffle(shuffled_phys)

    def _next_real_phy() -> str:
        nonlocal phy_cursor
        p = shuffled_phys[phy_cursor % len(shuffled_phys)]
        phy_cursor += 1
        return str(p)

    def _take_ring() -> list[str]:
        nonlocal cursor
        grp = unflagged[cursor : cursor + ring_size]
        cursor += ring_size
        return grp

    def _sample_codes(k_d: int, k_p: int) -> tuple[list[str], list[str]]:
        dc = rng.choice(diag_pool, size=k_d, replace=(len(diag_pool) < k_d)).tolist()
        pc = rng.choice(proc_pool, size=k_p, replace=(len(proc_pool) < k_p)).tolist() if k_p > 0 else []
        return [str(x) for x in dc], [str(x) for x in pc]

    def _sample_reimb(high: bool = False) -> float:
        pool = hi_reimb_pool if high else reimb_pool
        return float(rng.choice(pool))

    # Inject positive coordinated motifs (matched claims/ring=18, same n_diag, n_proc, real Phys!)
    for var in variants:
        for _ in range(n_rings_per_variant):
            ring_counter += 1
            ring_id = f"RING_{var}_{ring_counter:03d}"
            ring_provs = _take_ring()
            onset = pd.Timestamp("2009-03-01") + pd.Timedelta(days=int(rng.integers(0, 120)))
            shared_benes = rng.choice(benes_pool, size=min(6, len(benes_pool)), replace=(len(benes_pool) < 6)).tolist()
            shared_phy = _next_real_phy()
            tpl_diags, tpl_procs = _sample_codes(n_diag_fixed, n_proc_fixed)

            for p in ring_provs:
                label_rows[p] = {"Provider": p, "y_motif": 1, "variant": var, "ring_id": ring_id, "onset_dt": str(onset.date())}

            if var == "churn_loop":
                # Rapid cyclic B: P0 -> P1 -> P2 -> P0 (<= 4-day hops), 6 claims/provider = 18
                for b_i in range(3):
                    b = str(shared_benes[b_i % len(shared_benes)])
                    for cycle in range(2):
                        for step, p in enumerate(ring_provs):
                            dt = onset + pd.Timedelta(days=b_i * 3 + cycle * 12 + step * 3)
                            cid = f"SYN_{ring_id}_{b_i}_{cycle}_{step}"
                            dc, pc = _sample_codes(n_diag_fixed, n_proc_fixed)
                            new_rows.append(_clean_claim_row(cols, cid, p, b, _next_real_phy(), None, dt, 1, _sample_reimb(), dc, pc))
                            injected_ids.add(cid)
                            gt_edge_set.add((p, "B", b, ring_id))

            elif var == "phy_triad":
                # Tightly synchronized role-swapping shared physician + shared patients, 6 claims/provider = 18
                for k in range(6):
                    b = str(shared_benes[k % len(shared_benes)])
                    for p_i, p in enumerate(ring_provs):
                        dt = onset + pd.Timedelta(days=k * 5 + p_i * 2)
                        cid = f"SYN_{ring_id}_{k}_{p_i}"
                        att = shared_phy if p_i % 2 == 0 else _next_real_phy()
                        op = shared_phy if p_i % 2 == 1 else _next_real_phy()
                        dc, pc = _sample_codes(n_diag_fixed, n_proc_fixed)
                        new_rows.append(_clean_claim_row(cols, cid, p, b, att, op, dt, 1, _sample_reimb(), dc, pc))
                        injected_ids.add(cid)
                        gt_edge_set.add((p, "Phy", shared_phy, ring_id))
                        gt_edge_set.add((p, "B", b, ring_id))

            elif var == "sync_burst":
                # All 3 linked providers emit upper-quartile claims inside a tight 5-day burst (18 total)
                for p_i, p in enumerate(ring_provs):
                    for k in range(6):
                        b = str(shared_benes[k % len(shared_benes)])
                        dt = onset + pd.Timedelta(days=int(rng.integers(0, 5)))
                        cid = f"SYN_{ring_id}_{p_i}_{k}"
                        dc, pc = _sample_codes(n_diag_fixed, n_proc_fixed)
                        new_rows.append(_clean_claim_row(cols, cid, p, b, shared_phy, None, dt, 1, _sample_reimb(high=True), dc, pc))
                        injected_ids.add(cid)
                        gt_edge_set.add((p, "Phy", shared_phy, ring_id))

            elif var == "template_reuse":
                # Identical (diag, proc) template reused across 6 distinct patients per provider (18 total)
                for p_i, p in enumerate(ring_provs):
                    for k in range(6):
                        b = str(rng.choice(benes_pool))
                        dt = onset + pd.Timedelta(days=k * 6 + p_i)
                        cid = f"SYN_{ring_id}_{p_i}_{k}"
                        new_rows.append(_clean_claim_row(cols, cid, p, b, _next_real_phy(), None, dt, 1, _sample_reimb(), tpl_diags, tpl_procs))
                        injected_ids.add(cid)
                        for d in tpl_diags:
                            gt_edge_set.add((p, "D", d, ring_id))

    # Inject MATCHED legitimate look-alike referral networks (y_motif = 0):
    # EXACT same claim count (6/provider = 18), real physicians, same n_diag/n_proc,
    # SAME reimb distribution (incl. matching proportion of upper-quartile rings)!
    for lk in range(n_lookalike_rings):
        ring_id = f"LOOKALIKE_{lk:03d}"
        ring_provs = _take_ring()
        onset = pd.Timestamp("2009-03-01") + pd.Timedelta(days=int(rng.integers(0, 120)))
        shared_benes = rng.choice(benes_pool, size=min(6, len(benes_pool)), replace=(len(benes_pool) < 6)).tolist()
        shared_phy = _next_real_phy()
        use_high = (lk % max(len(variants), 1)) == 0  # match sync_burst reimb quantile fraction!
        for p in ring_provs:
            label_rows[p] = {"Provider": p, "y_motif": 0, "variant": "lookalike_referral", "ring_id": ring_id, "onset_dt": str(onset.date())}
        for k in range(6):
            b = str(shared_benes[k % len(shared_benes)])
            for p_i, p in enumerate(ring_provs):
                # Normal non-burst referral spacing (25-35 days apart, distinct codes per claim)
                dt = onset + pd.Timedelta(days=k * 18 + p_i * 30)
                cid = f"SYN_{ring_id}_{k}_{p_i}"
                dc, pc = _sample_codes(n_diag_fixed, n_proc_fixed)
                new_rows.append(_clean_claim_row(cols, cid, p, b, shared_phy, None, dt, 1, _sample_reimb(high=use_high), dc, pc))
                injected_ids.add(cid)

    for p in unflagged[cursor:]:
        label_rows[p] = {"Provider": p, "y_motif": 0, "variant": "clean", "ring_id": "", "onset_dt": ""}

    new_df = pd.DataFrame(new_rows, columns=cols) if new_rows else pd.DataFrame(columns=cols)
    if len(new_df):
        non_empty = [c for c in cols if not new_df[c].isna().all()]
        claims_inj = pd.concat([claims, new_df[non_empty].reindex(columns=cols)], axis=0, ignore_index=True)
    else:
        claims_inj = claims.copy()
    y_df = pd.DataFrame(list(label_rows.values())).sort_values("Provider").reset_index(drop=True)
    gt_edges = [
        {"Provider": p, "EntityType": et, "EntityID": eid, "ring_id": rid}
        for (p, et, eid, rid) in sorted(gt_edge_set)
    ]
    return InjectedMotifDataset(
        claims_injected=claims_inj,
        y_motif_labels=y_df,
        injected_claim_ids=injected_ids,
        eval_providers=sorted(unflagged),
        ring_edges_gt=gt_edges,
    )


def save_injected_dataset(inj: InjectedMotifDataset, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    inj.claims_injected.to_parquet(out_dir / "claims_motif_injected.parquet", index=False)
    inj.y_motif_labels.to_parquet(out_dir / "labels_motif_injected.parquet", index=False)
    (out_dir / "injected_claim_ids.json").write_text(json.dumps(sorted(inj.injected_claim_ids)))
    pd.DataFrame(inj.ring_edges_gt).to_parquet(out_dir / "ring_edges_gt.parquet", index=False)
    (out_dir / "eval_providers_motif.json").write_text(json.dumps(inj.eval_providers))
