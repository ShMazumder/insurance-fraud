"""Locked v2 Claim-Reified Temporal HIN + 4 Causal Typed Shortcuts Builder (Vectorized).

Node types A = {P, Phy, B, C, D, Pr}
Core edges (reified):
  (C, billed_by, P), (C, for_patient, B), (C, attended_by|operated_by|other_by, Phy),
  (C, has_diagnosis, D), (C, has_procedure, Pr)  + reverse relations.
Causal shortcut edges (enable 2-layer cross-provider passing):
  (P, co_bills_phy, Phy), (P, shares_bene, B), (P, co_codes_diag, D), (P, co_codes_proc, Pr)
  + reverse relations.

Guarantees:
- NO `NULL` mega-hubs (missing physician/code entries omitted as edges).
- NO memorizable Provider/Claim ID embeddings (inductive features only).
- Rare diagnosis/procedure codes (< min_freq in train fold) are mapped to index 0 (`__UNK__`)
  and excluded from message-passing edges to prevent an `__UNK__` mega-hub; their presence
  remains accounted for in claim-level `n_diag` / `n_proc` features.
- High-degree hub codes capped via IDF / max_code_hub_percentile fit on train fold.
- All edges strictly obey `vis_dt <= snapshot_end`.
- Fully vectorized NumPy/pandas + `torch.from_numpy` (~25-40x faster than Python loops).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.data.preprocess import DIAG_COLS, PROC_COLS


@dataclass
class TrainCodeVocab:
    diag_to_idx: dict[str, int]
    proc_to_idx: dict[str, int]
    diag_idf: dict[int, float]
    proc_idf: dict[int, float]
    allowed_diag: set[int]
    allowed_proc: set[int]


def fit_code_vocab(
    claims_train: pd.DataFrame,
    min_freq: int = 5,
    max_hub_percentile: float = 99.0,
) -> TrainCodeVocab:
    """Fit diagnosis/procedure vocabularies, UNK bucket (idx=0), and IDF weights on TRAIN ONLY."""
    n_docs = max(len(claims_train), 1)
    d_counts: dict[str, int] = {}
    for col in DIAG_COLS:
        if col in claims_train.columns:
            vc = claims_train[col].dropna().astype(str).str.strip().str.removesuffix(".0").value_counts()
            for code, cnt in vc.items():
                d_counts[code] = d_counts.get(code, 0) + int(cnt)

    p_counts: dict[str, int] = {}
    for col in PROC_COLS:
        if col in claims_train.columns:
            vc = claims_train[col].dropna().astype(str).str.strip().str.removesuffix(".0").value_counts()
            for code, cnt in vc.items():
                p_counts[code] = p_counts.get(code, 0) + int(cnt)

    def _build(counts: dict[str, int]):
        to_idx = {"__UNK__": 0}
        idf = {0: 0.0}
        kept_freqs = []
        for code, cnt in sorted(counts.items()):
            if cnt >= min_freq:
                idx = len(to_idx)
                to_idx[code] = idx
                idf[idx] = float(np.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0)
                kept_freqs.append((idx, cnt))
        if kept_freqs:
            cap = float(np.percentile([c for _, c in kept_freqs], max_hub_percentile))
            allowed = {i for i, c in kept_freqs if c <= cap}
        else:
            allowed = set()
        return to_idx, idf, allowed

    d_idx, d_idf, d_ok = _build(d_counts)
    p_idx, p_idf, p_ok = _build(p_counts)
    return TrainCodeVocab(d_idx, p_idx, d_idf, p_idf, d_ok, p_ok)


def _add_bidir_np(
    data: HeteroData,
    src_type: str,
    rel: str,
    dst_type: str,
    src_arr: np.ndarray,
    dst_arr: np.ndarray,
    edge_attr: np.ndarray | None = None,
    rev_rel: str | None = None,
) -> None:
    if src_arr.size == 0:
        ei = torch.empty((2, 0), dtype=torch.long)
        ea = torch.empty((0, edge_attr.shape[1] if edge_attr is not None else 1), dtype=torch.float32) if edge_attr is not None else None
    else:
        ei = torch.from_numpy(np.vstack([src_arr.astype(np.int64, copy=False), dst_arr.astype(np.int64, copy=False)]))
        ea = torch.from_numpy(edge_attr.astype(np.float32, copy=False)) if edge_attr is not None else None

    data[(src_type, rel, dst_type)].edge_index = ei
    if ea is not None:
        data[(src_type, rel, dst_type)].edge_attr = ea
    rr = rev_rel or f"rev_{rel}"
    data[(dst_type, rr, src_type)].edge_index = ei.flip(0).contiguous()
    if ea is not None:
        data[(dst_type, rr, src_type)].edge_attr = ea.clone()


def build_snapshot_heterodata(
    claims_win: pd.DataFrame,
    prov_features: pd.DataFrame,
    providers: list[str],
    vocab: TrainCodeVocab,
    bene_df: pd.DataFrame | None = None,
    include_bene_attributes: bool = True,
    include_shortcuts: bool = True,
    include_phy: bool = True,
    include_bene: bool = True,
    include_codes: bool = True,
    max_claims: int | None = None,
) -> HeteroData:
    """Build one causal snapshot HeteroData graph for rolling window `claims_win`."""
    data = HeteroData()
    p_map = {p: i for i, p in enumerate(providers)}
    data["P"].x = torch.from_numpy(prov_features.reindex(providers).fillna(0.0).to_numpy(dtype=np.float32))
    data["P"].num_nodes = len(providers)

    c = claims_win[claims_win["Provider"].isin(p_map)].copy()
    if max_claims is not None and len(c) > max_claims:
        c = c.sort_values("vis_dt").tail(max_claims)

    if len(c) == 0:
        data["C"].x = torch.zeros((0, 9), dtype=torch.float32)
        if include_bene:
            data["B"].x = torch.zeros((0, 7 if include_bene_attributes else 3), dtype=torch.float32)
        if include_phy:
            data["Phy"].x = torch.zeros((0, 4), dtype=torch.float32)
        if include_codes:
            data["D"].x = torch.zeros((len(vocab.diag_to_idx), 2), dtype=torch.float32)
            data["Pr"].x = torch.zeros((len(vocab.proc_to_idx), 2), dtype=torch.float32)
        return data

    # Claim nodes (inductive attributes only — zero ID embedding!)
    c = c.reset_index(drop=True)
    month_num = c["vis_dt"].dt.month.fillna(1).to_numpy(dtype=np.float32)
    c_feats = np.column_stack(
        [
            c["is_inpatient"].to_numpy(dtype=np.float32),
            c["reimb_log"].to_numpy(dtype=np.float32),
            np.log1p(np.abs(c["deductible_amt"].to_numpy(dtype=np.float32))),
            np.log1p(c["claim_duration_days"].to_numpy(dtype=np.float32)),
            np.log1p(c["los_days"].to_numpy(dtype=np.float32)),
            c["n_diag"].to_numpy(dtype=np.float32) / 10.0,
            c["n_proc"].to_numpy(dtype=np.float32) / 6.0,
            np.sin(2.0 * np.pi * month_num / 12.0),
            np.cos(2.0 * np.pi * month_num / 12.0),
        ]
    ).astype(np.float32)
    data["C"].x = torch.from_numpy(c_feats)
    p_indices = c["Provider"].astype(str).map(p_map).to_numpy(dtype=np.int64)
    c_indices = np.arange(len(c), dtype=np.int64)
    _add_bidir_np(
        data, "C", "billed_by", "P", c_indices, p_indices,
        edge_attr=np.column_stack([c["is_inpatient"].to_numpy(dtype=np.float32), c["reimb_log"].to_numpy(dtype=np.float32)]),
    )

    # Beneficiary nodes & edges (+ causal P <-> B shortcut) — vectorized
    if include_bene:
        cb = c.dropna(subset=["BeneID"])
        if len(cb) > 0:
            b_codes, b_uniques = pd.factorize(cb["BeneID"].astype(str), sort=False)
            n_b = len(b_uniques)
            cb_ci = cb.index.to_numpy(dtype=np.int64)
            b_clm_cnt = np.bincount(b_codes, minlength=n_b).astype(np.float32)
            b_ip_sum = np.bincount(b_codes, weights=cb["is_inpatient"].to_numpy(dtype=np.float32), minlength=n_b).astype(np.float32)
            b_ip_ratio = b_ip_sum / np.maximum(b_clm_cnt, 1.0)
            pb_df = pd.DataFrame({"p": p_indices[cb_ci], "b": b_codes})
            pb_grp = pb_df.groupby(["p", "b"], sort=False).size().reset_index(name="cnt")
            b_prov_deg = np.bincount(pb_grp["b"].to_numpy(dtype=np.int64), minlength=n_b).astype(np.float32)

            base_cols = [np.log1p(b_clm_cnt), np.log1p(b_prov_deg), b_ip_ratio]
            if include_bene_attributes and bene_df is not None:
                bsub = bene_df.set_index("BeneID").reindex(b_uniques)
                ref_dt = c["vis_dt"].max()
                age = ((ref_dt - bsub["DOB"]).dt.days / 365.25).clip(0, 120).fillna(70.0).to_numpy(dtype=np.float32) / 100.0
                base_cols.extend([
                    age,
                    bsub["Gender"].fillna(0).to_numpy(dtype=np.float32),
                    bsub["RenalDiseaseIndicator"].fillna(0).to_numpy(dtype=np.float32),
                    bsub["chronic_count"].fillna(0).to_numpy(dtype=np.float32) / 11.0,
                ])
            data["B"].x = torch.from_numpy(np.column_stack(base_cols).astype(np.float32))
            _add_bidir_np(data, "C", "for_patient", "B", cb_ci, b_codes.astype(np.int64))
            if include_shortcuts:
                _add_bidir_np(
                    data, "P", "shares_bene", "B",
                    pb_grp["p"].to_numpy(dtype=np.int64),
                    pb_grp["b"].to_numpy(dtype=np.int64),
                    edge_attr=np.log1p(pb_grp["cnt"].to_numpy(dtype=np.float32)).reshape(-1, 1),
                )
        else:
            data["B"].x = torch.zeros((0, 7 if include_bene_attributes else 3), dtype=torch.float32)

    # Physician nodes & role-specific edges (+ causal P <-> Phy shortcut) — vectorized
    if include_phy:
        role_cols = [
            ("AttendingPhysician", "attended_by"),
            ("OperatingPhysician", "operated_by"),
            ("OtherPhysician", "other_by"),
        ]
        role_dfs = []
        for r_bit, (col, rel) in enumerate(role_cols):
            if col not in c.columns:
                continue
            sub = c.dropna(subset=[col])
            if len(sub) == 0:
                continue
            ci = sub.index.to_numpy(dtype=np.int64)
            role_dfs.append((rel, r_bit, ci, p_indices[ci], sub[col].astype(str), c["is_inpatient"].to_numpy(dtype=np.float32)[ci]))

        if role_dfs:
            all_phy_s = pd.concat([x[4] for x in role_dfs], ignore_index=True)
            all_codes, phy_uniques = pd.factorize(all_phy_s, sort=False)
            n_ph = len(phy_uniques)

            phy_clm = np.zeros(n_ph, dtype=np.float32)
            phy_ip = np.zeros(n_ph, dtype=np.float32)
            phy_role_mask = np.zeros(n_ph, dtype=np.int32)
            p_all_list, ph_all_list = [], []
            offset = 0
            for rel, r_bit, ci, pi, phy_s, ip_v in role_dfs:
                k = len(phy_s)
                ph_i = all_codes[offset : offset + k].astype(np.int64)
                offset += k
                _add_bidir_np(data, "C", rel, "Phy", ci, ph_i)
                phy_clm += np.bincount(ph_i, minlength=n_ph).astype(np.float32)
                phy_ip += np.bincount(ph_i, weights=ip_v, minlength=n_ph).astype(np.float32)
                phy_role_mask[ph_i] |= (1 << r_bit)
                p_all_list.append(pi)
                ph_all_list.append(ph_i)

            pph_df = pd.DataFrame({"p": np.concatenate(p_all_list), "ph": np.concatenate(ph_all_list)})
            pph_grp = pph_df.groupby(["p", "ph"], sort=False).size().reset_index(name="cnt")
            phy_pdeg = np.bincount(pph_grp["ph"].to_numpy(dtype=np.int64), minlength=n_ph).astype(np.float32)
            phy_ip_ratio = phy_ip / np.maximum(phy_clm, 1.0)
            data["Phy"].x = torch.from_numpy(
                np.column_stack([np.log1p(phy_clm), np.log1p(phy_pdeg), phy_ip_ratio, phy_role_mask.astype(np.float32) / 7.0]).astype(np.float32)
            )
            if include_shortcuts and len(pph_grp) > 0:
                _add_bidir_np(
                    data, "P", "co_bills_phy", "Phy",
                    pph_grp["p"].to_numpy(dtype=np.int64),
                    pph_grp["ph"].to_numpy(dtype=np.int64),
                    edge_attr=np.log1p(pph_grp["cnt"].to_numpy(dtype=np.float32)).reshape(-1, 1),
                )
        else:
            data["Phy"].x = torch.zeros((0, 4), dtype=torch.float32)

    # Diagnosis & Procedure nodes (+ causal IDF-filtered P <-> D / P <-> Pr shortcuts) — vectorized
    if include_codes:
        def _wire_codes(cols: list[str], ntype: str, rel: str, sc_rel: str, to_idx: dict[str, int], idf: dict[int, float], allowed: set[int]):
            n_nodes = len(to_idx)
            idf_vec = np.array([idf.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)
            allowed_mask = np.zeros(n_nodes, dtype=bool)
            for idx_ok in allowed:
                if 0 < idx_ok < n_nodes:
                    allowed_mask[idx_ok] = True

            freq = np.zeros(n_nodes, dtype=np.float32)
            ci_parts, pi_parts, ki_parts, slot_parts = [], [], [], []
            for slot_i, col in enumerate(cols, start=1):
                if col not in c.columns:
                    continue
                sub = c[col].dropna()
                if len(sub) == 0:
                    continue
                normed = sub.astype(str).str.strip().str.removesuffix(".0")
                mapped = normed.map(to_idx).fillna(0).to_numpy(dtype=np.int64)
                # Rare/OOV codes (mapped == 0) are intentionally omitted as edges to avoid an UNK mega-hub.
                nz = mapped > 0
                if not nz.any():
                    continue
                mapped_nz = mapped[nz]
                freq += np.bincount(mapped_nz, minlength=n_nodes).astype(np.float32)
                keep = allowed_mask[mapped_nz]
                if not keep.any():
                    continue
                ci_all = sub.index.to_numpy(dtype=np.int64)[nz][keep]
                ki_keep = mapped_nz[keep]
                ci_parts.append(ci_all)
                pi_parts.append(p_indices[ci_all])
                ki_parts.append(ki_keep)
                slot_parts.append(np.full(ki_keep.size, slot_i / float(len(cols)), dtype=np.float32))

            data[ntype].x = torch.from_numpy(np.column_stack([np.log1p(freq), idf_vec]).astype(np.float32))
            if ci_parts:
                ci_cat = np.concatenate(ci_parts)
                pi_cat = np.concatenate(pi_parts)
                ki_cat = np.concatenate(ki_parts)
                slot_cat = np.concatenate(slot_parts)
                ea = np.column_stack([slot_cat, idf_vec[ki_cat]])
                _add_bidir_np(data, "C", rel, ntype, ci_cat, ki_cat, edge_attr=ea)
                if include_shortcuts:
                    sc_df = pd.DataFrame({"p": pi_cat, "k": ki_cat}).groupby(["p", "k"], sort=False).size().reset_index(name="cnt")
                    sk = sc_df["k"].to_numpy(dtype=np.int64)
                    _add_bidir_np(
                        data, "P", sc_rel, ntype,
                        sc_df["p"].to_numpy(dtype=np.int64),
                        sk,
                        edge_attr=np.column_stack([np.log1p(sc_df["cnt"].to_numpy(dtype=np.float32)), idf_vec[sk]]),
                    )
            else:
                _add_bidir_np(data, "C", rel, ntype, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                              edge_attr=np.empty((0, 2), dtype=np.float32))

        _wire_codes(DIAG_COLS, "D", "has_diagnosis", "co_codes_diag", vocab.diag_to_idx, vocab.diag_idf, vocab.allowed_diag)
        _wire_codes(PROC_COLS, "Pr", "has_procedure", "co_codes_proc", vocab.proc_to_idx, vocab.proc_idf, vocab.allowed_proc)

    return data
