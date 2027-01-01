"""Monthly causal snapshot builder for B3-B5 and P1 (E-THGN).

Enforces strict inductive AND temporal causality:
- `allowed_providers` restricts which provider claims enter the graph snapshot
  (train snapshots see `train` providers ONLY; val sees `train+val`; test sees
  `train+val+test` — NEVER feeding val/test labels anywhere).
- `TrainCodeVocab` is fit per snapshot ONLY on `train_providers` with `snap_month <= m`
  (zero future vocabulary/IDF leakage), OR shared safely from a causal training bundle
  whose vocab node table is padded to fixed dimension per snapshot `t`.
- `RobustScaler` is fit PER SNAPSHOT `t` exclusively on `train_providers` at `snap_month <= m`
  (never leaking month-12 scale/IQR statistics into month-0 snapshots).
- Pre-2009 claims are preserved as their own periods by default (`fold_pre_period=False`),
  avoiding silently lumping Nov-Dec 2008 Regime-B claims into `2009-01`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from torch_geometric.data import HeteroData

from src.data.graph_builder import TrainCodeVocab, build_snapshot_heterodata, fit_code_vocab
from src.data.preprocess import Regime, apply_visibility_regime
from src.features.causal_stats import build_causal_provider_features

CANONICAL_NODE_TYPES = ["P", "C", "B", "Phy", "D", "Pr"]


@dataclass
class MonthlySnapshotBundle:
    months: list[pd.Period]                      # sorted snapshot periods
    providers: list[str]                         # aligned row order 0..N_p-1
    graphs: list[HeteroData]                     # length T, each with P.num_nodes == N_p
    x_p_seq: torch.Tensor                        # [N_p, T, F_p] scaled w/ causal train-only scaler_t
    dt_seq: torch.Tensor                         # [N_p, T, 1] months since provider's first active month
    active_seq: torch.Tensor                     # [N_p, T, 1] 1 if provider has >=1 claim in snapshot t
    months_since_t0: np.ndarray                  # [N_p, T] int (0 = first claim month, -1 = not yet seen)
    t0_month_idx: np.ndarray                     # [N_p] int index into `months` of first observed claim
    prov_tab_dim: int
    node_in_dims: dict[str, int]
    edge_attr_dims: dict[tuple[str, str, str], int]
    metadata: tuple[list[str], list[tuple[str, str, str]]]


def assign_snapshot_month(
    vis_dt: pd.Series,
    start_period: pd.Period | None = None,
    fold_pre_period: bool = False,
) -> pd.Series:
    p = vis_dt.dt.to_period("M")
    if fold_pre_period and start_period is not None:
        return p.where(p >= start_period, start_period)
    return p


def get_sorted_months(
    claims_regime: pd.DataFrame,
    start_period: pd.Period | None = None,
    fold_pre_period: bool = False,
) -> list[pd.Period]:
    sm = assign_snapshot_month(claims_regime["vis_dt"], start_period=start_period, fold_pre_period=fold_pre_period)
    return sorted(sm.dropna().unique().tolist())


def _canonical_metadata(
    include_phy: bool,
    include_bene: bool,
    include_codes: bool,
    include_shortcuts: bool,
) -> tuple[list[str], list[tuple[str, str, str]]]:
    ntypes = ["P", "C"]
    etypes = [("C", "billed_by", "P"), ("P", "rev_billed_by", "C")]
    if include_bene:
        ntypes.append("B")
        etypes += [("C", "for_patient", "B"), ("B", "rev_for_patient", "C")]
        if include_shortcuts:
            etypes += [("P", "shares_bene", "B"), ("B", "rev_shares_bene", "P")]
    if include_phy:
        ntypes.append("Phy")
        for rel in ("attended_by", "operated_by", "other_by"):
            etypes += [("C", rel, "Phy"), ("Phy", f"rev_{rel}", "C")]
        if include_shortcuts:
            etypes += [("P", "co_bills_phy", "Phy"), ("Phy", "rev_co_bills_phy", "P")]
    if include_codes:
        ntypes += ["D", "Pr"]
        etypes += [
            ("C", "has_diagnosis", "D"),
            ("D", "rev_has_diagnosis", "C"),
            ("C", "has_procedure", "Pr"),
            ("Pr", "rev_has_procedure", "C"),
        ]
        if include_shortcuts:
            etypes += [
                ("P", "co_codes_diag", "D"),
                ("D", "rev_co_codes_diag", "P"),
                ("P", "co_codes_proc", "Pr"),
                ("Pr", "rev_co_codes_proc", "P"),
            ]
    return ntypes, etypes


def _canonical_edge_attr_dims(
    include_phy: bool,
    include_bene: bool,
    include_codes: bool,
    include_shortcuts: bool,
) -> dict[tuple[str, str, str], int]:
    dims: dict[tuple[str, str, str], int] = {
        ("C", "billed_by", "P"): 2,
        ("P", "rev_billed_by", "C"): 2,
    }
    if include_bene and include_shortcuts:
        dims[("P", "shares_bene", "B")] = 1
        dims[("B", "rev_shares_bene", "P")] = 1
    if include_phy and include_shortcuts:
        dims[("P", "co_bills_phy", "Phy")] = 1
        dims[("Phy", "rev_co_bills_phy", "P")] = 1
    if include_codes:
        for et in [
            ("C", "has_diagnosis", "D"),
            ("D", "rev_has_diagnosis", "C"),
            ("C", "has_procedure", "Pr"),
            ("Pr", "rev_has_procedure", "C"),
        ]:
            dims[et] = 2
        if include_shortcuts:
            for et in [
                ("P", "co_codes_diag", "D"),
                ("D", "rev_co_codes_diag", "P"),
                ("P", "co_codes_proc", "Pr"),
                ("Pr", "rev_co_codes_proc", "P"),
            ]:
                dims[et] = 2
    return dims


def build_monthly_bundle(
    claims_raw: pd.DataFrame,
    bene: pd.DataFrame,
    all_providers: list[str],
    train_providers: list[str],
    allowed_providers: list[str],
    regime: Regime = "A",
    spatial_window_months: int = 3,
    include_bene_attributes: bool = True,
    include_phy: bool = True,
    include_bene: bool = True,
    include_codes: bool = True,
    include_shortcuts: bool = True,
    vocabs: list[TrainCodeVocab] | None = None,
    scalers: list[RobustScaler] | None = None,
    rare_code_min_freq: int = 5,
    max_code_hub_percentile: float = 99.0,
    max_claims_per_window: int | None = None,
    start_period: pd.Period | None = None,
    fold_pre_period: bool = False,
) -> tuple[MonthlySnapshotBundle, list[TrainCodeVocab], list[RobustScaler]]:
    """Construct aligned monthly causal HeteroData snapshots + causally scaled provider tensors.

    Guarantees ZERO future vocabulary/IDF leakage and ZERO future scaler leakage:
    `vocabs[t]` and `scalers[t]` are fit exclusively on `train_providers` with `snap_month <= months[t]`.
    """
    claims_r = apply_visibility_regime(claims_raw, regime)
    claims_r["snap_month"] = assign_snapshot_month(
        claims_r["vis_dt"], start_period=start_period, fold_pre_period=fold_pre_period
    )
    months = sorted(claims_r["snap_month"].dropna().unique().tolist())

    train_set = set(train_providers)
    allowed_set = set(allowed_providers)
    c_train_all = claims_r[claims_r["Provider"].isin(train_set)]
    c_allowed = claims_r[claims_r["Provider"].isin(allowed_set)].copy()

    p_map = {p: i for i, p in enumerate(all_providers)}
    train_indices = [p_map[p] for p in train_providers if p in p_map]
    T = len(months)
    N_p = len(all_providers)

    first_m_map = c_allowed.groupby("Provider", observed=True)["snap_month"].min().to_dict()
    m_to_i = {m: i for i, m in enumerate(months)}
    t0_month_idx = np.full(N_p, -1, dtype=np.int64)
    for p, m in first_m_map.items():
        if p in p_map and m in m_to_i:
            t0_month_idx[p_map[p]] = m_to_i[m]

    raw_x_list: list[pd.DataFrame] = []
    active_mat = np.zeros((N_p, T, 1), dtype=np.float32)
    dt_mat = np.zeros((N_p, T, 1), dtype=np.float32)
    months_since_t0 = np.full((N_p, T), -1, dtype=np.int64)
    win_slices: list[pd.DataFrame] = []

    fit_vocabs = vocabs is None
    fit_scalers = scalers is None
    out_vocabs: list[TrainCodeVocab] = [] if fit_vocabs else list(vocabs)
    out_scalers: list[RobustScaler] = [] if fit_scalers else list(scalers)

    for t_i, m in enumerate(months):
        cum_df = c_allowed[c_allowed["snap_month"] <= m]
        lo_idx = max(0, t_i - spatial_window_months + 1)
        lo_m = months[lo_idx]
        win_df = cum_df[cum_df["snap_month"] >= lo_m]
        win_slices.append(win_df)

        # Strictly causal per-snapshot code vocabulary (train providers & snap_month <= m ONLY!)
        if fit_vocabs:
            tr_cum = c_train_all[c_train_all["snap_month"] <= m]
            out_vocabs.append(
                fit_code_vocab(tr_cum, min_freq=rare_code_min_freq, max_hub_percentile=max_code_hub_percentile)
            )

        act_provs = set(c_allowed.loc[c_allowed["snap_month"] == m, "Provider"].astype(str).unique())
        for p in act_provs:
            if p in p_map:
                active_mat[p_map[p], t_i, 0] = 1.0

        for pi in range(N_p):
            t0 = t0_month_idx[pi]
            if t0 >= 0 and t_i >= t0:
                months_since_t0[pi, t_i] = t_i - t0
                dt_mat[pi, t_i, 0] = float(t_i - t0)

        xp = build_causal_provider_features(
            cum_df, bene, all_providers, include_bene_attributes=include_bene_attributes
        )
        raw_x_list.append(xp)

        # Strictly causal per-snapshot scaler (train providers at snap_month <= m ONLY!)
        if fit_scalers:
            tr_rows = xp.iloc[train_indices].to_numpy(dtype=np.float32) if len(train_indices) else xp.to_numpy(dtype=np.float32)
            out_scalers.append(RobustScaler().fit(tr_rows))

    # Align columns across snapshots in case early snapshot was empty
    ref_cols = max((df.columns for df in raw_x_list), key=len) if raw_x_list else pd.Index([])
    prov_tab_dim = len(ref_cols)
    x_p_arr = np.zeros((N_p, T, prov_tab_dim), dtype=np.float32)
    graphs: list[HeteroData] = []
    for t_i, (xp, win_df) in enumerate(zip(raw_x_list, win_slices)):
        if xp.shape[1] == 0:
            scaled = np.zeros((N_p, prov_tab_dim), dtype=np.float32)
        else:
            xp_aligned = xp.reindex(columns=ref_cols, fill_value=0.0).to_numpy(dtype=np.float32)
            if out_scalers[t_i].n_features_in_ == prov_tab_dim:
                scaled = np.clip(out_scalers[t_i].transform(xp_aligned), -10.0, 10.0).astype(np.float32)
            else:
                scaled = np.clip(xp_aligned, -10.0, 10.0).astype(np.float32)
        x_p_arr[:, t_i, :] = scaled
        scaled_df = pd.DataFrame(scaled, index=all_providers, columns=ref_cols)
        g = build_snapshot_heterodata(
            claims_win=win_df,
            prov_features=scaled_df,
            providers=all_providers,
            vocab=out_vocabs[t_i],
            bene_df=bene,
            include_bene_attributes=include_bene_attributes,
            include_shortcuts=include_shortcuts,
            include_phy=include_phy,
            include_bene=include_bene,
            include_codes=include_codes,
            max_claims=max_claims_per_window,
        )
        graphs.append(g)

    metadata = _canonical_metadata(include_phy, include_bene, include_codes, include_shortcuts)
    edge_attr_dims = _canonical_edge_attr_dims(include_phy, include_bene, include_codes, include_shortcuts)
    node_in_dims = {"P": prov_tab_dim, "C": 9}
    if include_bene:
        node_in_dims["B"] = 7 if include_bene_attributes else 3
    if include_phy:
        node_in_dims["Phy"] = 4
    if include_codes:
        node_in_dims["D"] = 2
        node_in_dims["Pr"] = 2

    bundle = MonthlySnapshotBundle(
        months=months,
        providers=all_providers,
        graphs=graphs,
        x_p_seq=torch.tensor(x_p_arr, dtype=torch.float32),
        dt_seq=torch.tensor(dt_mat, dtype=torch.float32),
        active_seq=torch.tensor(active_mat, dtype=torch.float32),
        months_since_t0=months_since_t0,
        t0_month_idx=t0_month_idx,
        prov_tab_dim=prov_tab_dim,
        node_in_dims=node_in_dims,
        edge_attr_dims=edge_attr_dims,
        metadata=metadata,
    )
    return bundle, out_vocabs, out_scalers


def build_projected_pp_edges(
    claims_df: pd.DataFrame,
    providers: list[str],
    include_phy: bool = True,
    include_bene: bool = True,
    max_entity_degree: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build undirected weighted homogeneous Provider-Provider graph for B3 / B5."""
    p_map = {p: i for i, p in enumerate(providers)}
    weights: dict[tuple[int, int], float] = {}
    cols: list[tuple[str, float]] = []
    if include_bene:
        cols.append(("BeneID", 1.0))
    if include_phy:
        cols.extend([("AttendingPhysician", 2.0), ("OperatingPhysician", 2.0), ("OtherPhysician", 1.5)])

    sub_all = claims_df[claims_df["Provider"].isin(p_map)]
    for col, w_mult in cols:
        if col not in sub_all.columns:
            continue
        sub = sub_all[["Provider", col]].dropna().drop_duplicates()
        deg = sub.groupby(col, observed=True)["Provider"].nunique()
        keep = deg[(deg >= 2) & (deg <= max_entity_degree)].index
        sub = sub[sub[col].isin(keep)]
        for _, grp in sub.groupby(col, observed=True):
            ps = sorted(p_map[str(x)] for x in grp["Provider"].unique())
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    k = (ps[i], ps[j])
                    weights[k] = weights.get(k, 0.0) + w_mult

    if not weights:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1), dtype=torch.float32)

    src, dst, w = [], [], []
    for (u, v), val in weights.items():
        w_log = float(np.log1p(val))
        src.extend([u, v])
        dst.extend([v, u])
        w.extend([w_log, w_log])
    return torch.tensor([src, dst], dtype=torch.long), torch.tensor(w, dtype=torch.float32).unsqueeze(-1)
