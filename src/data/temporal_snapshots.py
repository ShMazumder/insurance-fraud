"""Monthly causal snapshot builder for B3-B5 and P1 (E-THGN).

Enforces strict inductive isolation:
- `allowed_providers` restricts which provider claims enter the graph snapshot
  (e.g., training snapshots contain `train` providers ONLY; val sees `train+val`;
  test sees `train+val+test` — NEVER feeding val/test labels anywhere).
- `RobustScaler` and `TrainCodeVocab` are ALWAYS fit exclusively on `train` providers.
- Folds the single 2008-12 claim under Regime A into snapshot month `2009-01`
  so snapshots form a clean 12-month sequence `t = 0..11`.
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
    months: list[pd.Period]                      # length T (12 for 2009-01..2009-12)
    providers: list[str]                         # aligned row order 0..N_p-1
    graphs: list[HeteroData]                     # length T, each with P.num_nodes == N_p
    x_p_seq: torch.Tensor                        # [N_p, T, F_p] scaled w/ train-only scaler
    dt_seq: torch.Tensor                         # [N_p, T, 1] months since provider's first active month
    active_seq: torch.Tensor                     # [N_p, T, 1] 1 if provider has >=1 claim in snapshot t
    months_since_t0: np.ndarray                  # [N_p, T] int (0 = first claim month, -1 = not yet seen)
    t0_month_idx: np.ndarray                     # [N_p] int index into `months` of first observed claim
    prov_tab_dim: int
    node_in_dims: dict[str, int]
    metadata: tuple[list[str], list[tuple[str, str, str]]]


def assign_snapshot_month(vis_dt: pd.Series, start_period: pd.Period = pd.Period("2009-01", "M")) -> pd.Series:
    p = vis_dt.dt.to_period("M")
    return p.where(p >= start_period, start_period)


def get_sorted_months(claims_regime: pd.DataFrame, start_period: pd.Period = pd.Period("2009-01", "M")) -> list[pd.Period]:
    sm = assign_snapshot_month(claims_regime["vis_dt"], start_period=start_period)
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
    vocab: TrainCodeVocab | None = None,
    scaler: RobustScaler | None = None,
    rare_code_min_freq: int = 5,
    max_code_hub_percentile: float = 99.0,
    max_claims_per_window: int | None = None,
    start_period: pd.Period = pd.Period("2009-01", "M"),
) -> tuple[MonthlySnapshotBundle, TrainCodeVocab, RobustScaler]:
    """Construct aligned monthly causal HeteroData snapshots + scaled provider tensors.

    `allowed_providers` enforces inductive split isolation (e.g., pass `train_providers`
    when building training snapshots so val/test claims never appear during training).
    """
    claims_r = apply_visibility_regime(claims_raw, regime)
    claims_r["snap_month"] = assign_snapshot_month(claims_r["vis_dt"], start_period=start_period)
    months = sorted(claims_r["snap_month"].dropna().unique().tolist())

    # Fit vocab exclusively on train_providers (no future leakage beyond all train months used for vocab)
    train_set = set(train_providers)
    allowed_set = set(allowed_providers)
    if vocab is None:
        vocab = fit_code_vocab(
            claims_r[claims_r["Provider"].isin(train_set)],
            min_freq=rare_code_min_freq,
            max_hub_percentile=max_code_hub_percentile,
        )

    c_allowed = claims_r[claims_r["Provider"].isin(allowed_set)].copy()
    p_map = {p: i for i, p in enumerate(all_providers)}
    T = len(months)
    N_p = len(all_providers)

    # First active month per provider inside allowed claims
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

    for t_i, m in enumerate(months):
        # Cumulative causal history up to month m for provider stats
        cum_df = c_allowed[c_allowed["snap_month"] <= m]
        # Rolling window [m - W + 1, m] for spatial message passing (bounds hub bloat)
        lo_idx = max(0, t_i - spatial_window_months + 1)
        lo_m = months[lo_idx]
        win_df = cum_df[cum_df["snap_month"] >= lo_m]
        win_slices.append(win_df)

        # Active flag strictly for THIS single month m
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

    # Fit RobustScaler ONLY on train providers across all snapshots
    train_indices = [p_map[p] for p in train_providers if p in p_map]
    if scaler is None:
        stacked_tr = np.vstack([xp.iloc[train_indices].to_numpy(dtype=np.float32) for xp in raw_x_list])
        scaler = RobustScaler().fit(stacked_tr)

    prov_tab_dim = raw_x_list[0].shape[1]
    x_p_arr = np.zeros((N_p, T, prov_tab_dim), dtype=np.float32)
    graphs: list[HeteroData] = []
    for t_i, (xp, win_df) in enumerate(zip(raw_x_list, win_slices)):
        scaled = np.clip(scaler.transform(xp.to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
        x_p_arr[:, t_i, :] = scaled
        scaled_df = pd.DataFrame(scaled, index=all_providers, columns=xp.columns)
        g = build_snapshot_heterodata(
            claims_win=win_df,
            prov_features=scaled_df,
            providers=all_providers,
            vocab=vocab,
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
        metadata=metadata,
    )
    return bundle, vocab, scaler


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
