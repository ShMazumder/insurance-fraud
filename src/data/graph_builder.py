"""Locked v2 Claim-Reified Temporal HIN + 4 Causal Typed Shortcuts Builder.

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
- Rare diagnosis/procedure codes (< min_freq in train fold) mapped to `UNK`.
- High-degree hub codes capped via IDF / max_code_hub_percentile fit on train fold.
- All edges strictly obey `vis_dt <= snapshot_end`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.data.preprocess import DIAG_COLS, PROC_COLS


def _norm_code(val: str, strip_dot_zero: bool = True) -> str:
    s = str(val).strip()
    if strip_dot_zero and s.endswith(".0"):
        s = s[:-2]
    return s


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
            vc = claims_train[col].dropna().astype(str).map(_norm_code).value_counts()
            for code, cnt in vc.items():
                d_counts[code] = d_counts.get(code, 0) + int(cnt)

    p_counts: dict[str, int] = {}
    for col in PROC_COLS:
        if col in claims_train.columns:
            vc = claims_train[col].dropna().astype(str).map(_norm_code).value_counts()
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


def _add_bidir(
    data: HeteroData,
    src_type: str,
    rel: str,
    dst_type: str,
    src_list: list[int],
    dst_list: list[int],
    edge_attr: list[list[float]] | None = None,
    rev_rel: str | None = None,
) -> None:
    if len(src_list) == 0:
        ei = torch.empty((2, 0), dtype=torch.long)
        ea = torch.empty((0, len(edge_attr[0]) if edge_attr else 1), dtype=torch.float32) if edge_attr is not None else None
    else:
        ei = torch.tensor([src_list, dst_list], dtype=torch.long)
        ea = torch.tensor(edge_attr, dtype=torch.float32) if edge_attr is not None else None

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
    """Build one causal snapshot HeteroData graph for rolling window `claims_win`.

    All provider nodes `providers` are always instantiated in fixed order `0..len(providers)-1`
    so the downstream Provider GRU can align snapshots cleanly across time.
    """
    data = HeteroData()
    p_map = {p: i for i, p in enumerate(providers)}
    data["P"].x = torch.tensor(prov_features.reindex(providers).fillna(0.0).to_numpy(dtype=np.float32), dtype=torch.float32)
    data["P"].num_nodes = len(providers)

    c = claims_win[claims_win["Provider"].isin(p_map)].copy()
    if max_claims is not None and len(c) > max_claims:
        c = c.sort_values("vis_dt").tail(max_claims)

    if len(c) == 0:
        data["C"].x = torch.zeros((0, 9), dtype=torch.float32)
        if include_bene:
            data["B"].x = torch.zeros((0, 3), dtype=torch.float32)
        if include_phy:
            data["Phy"].x = torch.zeros((0, 4), dtype=torch.float32)
        if include_codes:
            data["D"].x = torch.zeros((1, 2), dtype=torch.float32)
            data["Pr"].x = torch.zeros((1, 2), dtype=torch.float32)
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
    )
    data["C"].x = torch.tensor(c_feats, dtype=torch.float32)
    p_indices = c["Provider"].astype(str).map(p_map).to_numpy(dtype=np.int64)
    c_indices = np.arange(len(c), dtype=np.int64)
    _add_bidir(data, "C", "billed_by", "P", c_indices.tolist(), p_indices.tolist(),
               edge_attr=np.column_stack([c["is_inpatient"].to_numpy(np.float32), c["reimb_log"].to_numpy(np.float32)]).tolist())

    # Beneficiary nodes & edges (+ causal P <-> B shortcut)
    if include_bene:
        bene_ids = c["BeneID"].dropna().astype(str).unique().tolist()
        b_map = {b: i for i, b in enumerate(bene_ids)}
        if len(bene_ids) > 0:
            cb = c.dropna(subset=["BeneID"])
            b_prov_deg = cb.groupby("BeneID", observed=True)["Provider"].nunique()
            b_clm_cnt = cb.groupby("BeneID", observed=True).size()
            b_ip_ratio = cb.groupby("BeneID", observed=True)["is_inpatient"].mean()
            base_cols = [
                np.log1p(b_clm_cnt.reindex(bene_ids).fillna(0).to_numpy(np.float32)),
                np.log1p(b_prov_deg.reindex(bene_ids).fillna(0).to_numpy(np.float32)),
                b_ip_ratio.reindex(bene_ids).fillna(0).to_numpy(np.float32),
            ]
            if include_bene_attributes and bene_df is not None:
                bsub = bene_df.set_index("BeneID").reindex(bene_ids)
                ref_dt = c["vis_dt"].max()
                age = ((ref_dt - bsub["DOB"]).dt.days / 365.25).clip(0, 120).fillna(70.0).to_numpy(np.float32) / 100.0
                base_cols.extend([
                    age,
                    bsub["Gender"].fillna(0).to_numpy(np.float32),
                    bsub["RenalDiseaseIndicator"].fillna(0).to_numpy(np.float32),
                    bsub["chronic_count"].fillna(0).to_numpy(np.float32) / 11.0,
                ])
            data["B"].x = torch.tensor(np.column_stack(base_cols), dtype=torch.float32)

            src_c, dst_b = [], []
            for ci, bi in zip(cb.index.to_numpy(), cb["BeneID"].astype(str).map(b_map).to_numpy()):
                src_c.append(int(ci))
                dst_b.append(int(bi))
            _add_bidir(data, "C", "for_patient", "B", src_c, dst_b)

            if include_shortcuts:
                pb = cb.groupby(["Provider", "BeneID"], observed=True).size().reset_index(name="cnt")
                sp = pb["Provider"].astype(str).map(p_map).to_numpy(dtype=np.int64)
                sb = pb["BeneID"].astype(str).map(b_map).to_numpy(dtype=np.int64)
                sw = np.log1p(pb["cnt"].to_numpy(dtype=np.float32)).reshape(-1, 1).tolist()
                _add_bidir(data, "P", "shares_bene", "B", sp.tolist(), sb.tolist(), edge_attr=sw)
        else:
            data["B"].x = torch.zeros((0, 7 if include_bene_attributes else 3), dtype=torch.float32)

    # Physician nodes & role-specific edges (+ causal P <-> Phy shortcut)
    if include_phy:
        role_cols = [
            ("AttendingPhysician", "attended_by"),
            ("OperatingPhysician", "operated_by"),
            ("OtherPhysician", "other_by"),
        ]
        phy_set: set[str] = set()
        for col, _ in role_cols:
            if col in c.columns:
                phy_set.update(c[col].dropna().astype(str).unique())
        phy_ids = sorted(phy_set)
        phy_map = {ph: i for i, ph in enumerate(phy_ids)}

        if len(phy_ids) > 0:
            # Compute causal physician stats within window
            phy_clm = np.zeros(len(phy_ids), dtype=np.float32)
            phy_provs: list[set[str]] = [set() for _ in range(len(phy_ids))]
            phy_ip = np.zeros(len(phy_ids), dtype=np.float32)
            phy_roles = np.zeros(len(phy_ids), dtype=np.float32)
            pb_pairs: dict[tuple[int, int], float] = {}

            for r_bit, (col, rel) in enumerate(role_cols):
                if col not in c.columns:
                    continue
                sub = c.dropna(subset=[col])
                src_c = sub.index.to_numpy(dtype=np.int64).tolist()
                dst_ph = sub[col].astype(str).map(phy_map).to_numpy(dtype=np.int64).tolist()
                _add_bidir(data, "C", rel, "Phy", src_c, dst_ph)
                for p_str, ip_v, ph_i in zip(sub["Provider"].astype(str), sub["is_inpatient"].to_numpy(), dst_ph):
                    phy_clm[ph_i] += 1.0
                    phy_ip[ph_i] += float(ip_v)
                    phy_provs[ph_i].add(p_str)
                    phy_roles[ph_i] = float(int(phy_roles[ph_i]) | (1 << r_bit))
                    key = (p_map[p_str], ph_i)
                    pb_pairs[key] = pb_pairs.get(key, 0.0) + 1.0

            phy_pdeg = np.array([len(s) for s in phy_provs], dtype=np.float32)
            phy_ip_ratio = phy_ip / np.maximum(phy_clm, 1.0)
            data["Phy"].x = torch.tensor(
                np.column_stack([np.log1p(phy_clm), np.log1p(phy_pdeg), phy_ip_ratio, phy_roles / 7.0]),
                dtype=torch.float32,
            )

            if include_shortcuts and pb_pairs:
                sp = [k[0] for k in pb_pairs.keys()]
                sph = [k[1] for k in pb_pairs.keys()]
                sw = [[float(np.log1p(v))] for v in pb_pairs.values()]
                _add_bidir(data, "P", "co_bills_phy", "Phy", sp, sph, edge_attr=sw)
        else:
            data["Phy"].x = torch.zeros((0, 4), dtype=torch.float32)

    # Diagnosis & Procedure nodes (+ causal IDF-filtered P <-> D / P <-> Pr shortcuts)
    if include_codes:
        def _wire_codes(cols: list[str], ntype: str, rel: str, sc_rel: str, to_idx: dict[str, int], idf: dict[int, float], allowed: set[int]):
            n_nodes = len(to_idx)
            freq = np.zeros(n_nodes, dtype=np.float32)
            idf_vec = np.array([idf.get(i, 0.0) for i in range(n_nodes)], dtype=np.float32)
            src_c, dst_k, e_attr = [], [], []
            sc_counts: dict[tuple[int, int], float] = {}
            for slot_i, col in enumerate(cols, start=1):
                if col not in c.columns:
                    continue
                sub = c.dropna(subset=[col])
                if len(sub) == 0:
                    continue
                mapped = sub[col].astype(str).map(lambda x: to_idx.get(_norm_code(x), 0)).to_numpy(dtype=np.int64)
                for ci, pi, ki in zip(sub.index.to_numpy(dtype=np.int64), sub["Provider"].astype(str).map(p_map).to_numpy(dtype=np.int64), mapped):
                    if ki == 0:
                        continue
                    freq[ki] += 1.0
                    if ki in allowed:
                        src_c.append(int(ci))
                        dst_k.append(int(ki))
                        e_attr.append([slot_i / float(len(cols)), float(idf.get(int(ki), 0.0))])
                        sc_counts[(int(pi), int(ki))] = sc_counts.get((int(pi), int(ki)), 0.0) + 1.0
            data[ntype].x = torch.tensor(np.column_stack([np.log1p(freq), idf_vec]), dtype=torch.float32)
            _add_bidir(data, "C", rel, ntype, src_c, dst_k, edge_attr=e_attr if e_attr else [[0.0, 0.0]])
            if include_shortcuts and sc_counts:
                sp = [k[0] for k in sc_counts.keys()]
                sk = [k[1] for k in sc_counts.keys()]
                sw = [[float(np.log1p(v)), float(idf.get(k[1], 0.0))] for k, v in sc_counts.items()]
                _add_bidir(data, "P", sc_rel, ntype, sp, sk, edge_attr=sw)

        _wire_codes(DIAG_COLS, "D", "has_diagnosis", "co_codes_diag", vocab.diag_to_idx, vocab.diag_idf, vocab.allowed_diag)
        _wire_codes(PROC_COLS, "Pr", "has_procedure", "co_codes_proc", vocab.proc_to_idx, vocab.proc_idf, vocab.allowed_proc)

    return data
