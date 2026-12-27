"""Causal graph centrality & coordination motif features for mandatory B2+ baseline."""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd


def _bipartite_shared_counts(
    df: pd.DataFrame,
    entity_col: str,
    providers: list[str],
    max_entity_degree: int = 50,
) -> tuple[pd.Series, pd.Series, dict[tuple[str, str], int]]:
    """Compute per-provider shared-entity count, neighbor provider count, and pairwise weights.

    Caps mega-hub entities (`nunique(Provider) > max_entity_degree`) to avoid clique blowup.
    """
    sub = df[["Provider", entity_col]].dropna().drop_duplicates()
    sub = sub[sub["Provider"].isin(providers)]
    ent_deg = sub.groupby(entity_col, observed=True)["Provider"].nunique()
    valid_ents = ent_deg[(ent_deg >= 2) & (ent_deg <= max_entity_degree)].index
    sub = sub[sub[entity_col].isin(valid_ents)]

    pair_weights: dict[tuple[str, str], int] = defaultdict(int)
    shared_ents_by_prov: dict[str, int] = defaultdict(int)
    nbrs_by_prov: dict[str, set[str]] = defaultdict(set)

    for _, grp in sub.groupby(entity_col, observed=True):
        ps = sorted(grp["Provider"].astype(str).unique())
        for i in range(len(ps)):
            shared_ents_by_prov[ps[i]] += 1
            for j in range(i + 1, len(ps)):
                pair_weights[(ps[i], ps[j])] += 1
                nbrs_by_prov[ps[i]].add(ps[j])
                nbrs_by_prov[ps[j]].add(ps[i])

    idx = pd.Index(providers, name="Provider")
    s_shared = pd.Series({p: shared_ents_by_prov.get(p, 0) for p in providers}, index=idx, dtype=np.float32)
    s_nbrs = pd.Series({p: len(nbrs_by_prov.get(p, ())) for p in providers}, index=idx, dtype=np.float32)
    return s_shared, s_nbrs, pair_weights


def build_causal_motif_features(
    claims_slice: pd.DataFrame,
    providers: list[str],
    churn_gap_days: int = 14,
    burst_z_kappa: float = 2.0,
) -> pd.DataFrame:
    """Compute strictly causal graph centrality & motif features (no labels!)."""
    idx = pd.Index(providers, name="Provider")
    out = pd.DataFrame(index=idx)
    c = claims_slice[claims_slice["Provider"].isin(providers)].copy()
    if len(c) == 0:
        return out

    # 1. Shared beneficiary & shared physician structural counts
    bene_shared, bene_nbrs, bene_pairs = _bipartite_shared_counts(c, "BeneID", providers, max_entity_degree=40)
    out["shared_bene_count"] = bene_shared
    out["shared_bene_prov_deg"] = bene_nbrs

    phy_pairs_total: dict[tuple[str, str], int] = defaultdict(int)
    for role in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        if role in c.columns and c[role].notna().any():
            ps, pn, pp = _bipartite_shared_counts(c, role, providers, max_entity_degree=40)
            out[f"shared_{role.lower()}_count"] = ps
            out[f"shared_{role.lower()}_prov_deg"] = pn
            for k, v in pp.items():
                phy_pairs_total[k] += v
        else:
            out[f"shared_{role.lower()}_count"] = np.float32(0.0)
            out[f"shared_{role.lower()}_prov_deg"] = np.float32(0.0)

    # 2. Projected Provider-Provider graph centrality (degree, weighted degree, PageRank)
    G = nx.Graph()
    G.add_nodes_from(providers)
    combined_pairs: dict[tuple[str, str], float] = defaultdict(float)
    for k, v in bene_pairs.items():
        combined_pairs[k] += float(v)
    for k, v in phy_pairs_total.items():
        combined_pairs[k] += 2.0 * float(v)  # emphasize shared-physician links
    for (u, v), w in combined_pairs.items():
        G.add_edge(u, v, weight=w)

    out["pp_degree"] = pd.Series(dict(G.degree()), index=idx, dtype=np.float32).reindex(idx, fill_value=0.0)
    out["pp_weighted_degree"] = pd.Series(dict(G.degree(weight="weight")), index=idx, dtype=np.float32).reindex(idx, fill_value=0.0)
    if G.number_of_edges() > 0:
        pr = nx.pagerank(G, weight="weight", max_iter=100)
        clust = nx.clustering(G, weight="weight")
    else:
        pr = {p: 0.0 for p in providers}
        clust = {p: 0.0 for p in providers}
    out["pp_pagerank"] = pd.Series(pr, index=idx, dtype=np.float32).reindex(idx, fill_value=0.0)
    out["pp_clustering"] = pd.Series(clust, index=idx, dtype=np.float32).reindex(idx, fill_value=0.0)

    # 3. Coupled physician-patient triad count (neighbors sharing BOTH a Bene and a Phy)
    both_keys = set(bene_pairs.keys()) & set(phy_pairs_total.keys())
    triad_cnt: dict[str, int] = defaultdict(int)
    for u, v in both_keys:
        triad_cnt[u] += 1
        triad_cnt[v] += 1
    out["coupled_phy_bene_triads"] = pd.Series({p: triad_cnt.get(p, 0) for p in providers}, index=idx, dtype=np.float32)

    # 4. Patient-churning loop proxy: B visits P1 -> P2 -> P1 within <= churn_gap_days each hop
    cb = c[["BeneID", "Provider", "vis_dt"]].dropna().sort_values(["BeneID", "vis_dt"])
    cb["prev_prov"] = cb.groupby("BeneID", observed=True)["Provider"].shift(1)
    cb["prev_dt"] = cb.groupby("BeneID", observed=True)["vis_dt"].shift(1)
    cb["prev2_prov"] = cb.groupby("BeneID", observed=True)["Provider"].shift(2)
    cb["prev2_dt"] = cb.groupby("BeneID", observed=True)["vis_dt"].shift(2)
    hop1_ok = (cb["vis_dt"] - cb["prev_dt"]).dt.days <= churn_gap_days
    hop2_ok = (cb["prev_dt"] - cb["prev2_dt"]).dt.days <= churn_gap_days
    is_churn = (
        cb["prev_prov"].notna()
        & cb["prev2_prov"].notna()
        & (cb["Provider"] != cb["prev_prov"])
        & (cb["Provider"] == cb["prev2_prov"])
        & hop1_ok
        & hop2_ok
    )
    churn_bene = cb.loc[is_churn].groupby("Provider", observed=True)["BeneID"].nunique()
    total_bene = c.groupby("Provider", observed=True)["BeneID"].nunique().clip(lower=1)
    out["churn_loop_bene_share"] = (churn_bene / total_bene).reindex(idx, fill_value=0.0).fillna(0.0).astype(np.float32)
    out["fast_switch_rate"] = (
        cb.loc[(cb["Provider"] != cb["prev_prov"]) & hop1_ok].groupby("Provider", observed=True).size()
        / c.groupby("Provider", observed=True).size().clip(lower=1)
    ).reindex(idx, fill_value=0.0).fillna(0.0).astype(np.float32)

    # 5. Provider-relative billing burst z-score & peer-sync count within each provider's slice
    if "reimb_amt" in c.columns and c["reimb_amt"].abs().sum() > 0:
        c["month"] = c["vis_dt"].dt.to_period("M")
        pm_series = c.groupby(["Provider", "month"], observed=True)["reimb_amt"].mean()
        z_map: dict[str, float] = {}
        last_month_map: dict[str, pd.Period] = {}
        spiking_by_month: dict[pd.Period, set[str]] = defaultdict(set)
        for prov, grp in pm_series.groupby(level=0, observed=True):
            vals = grp.droplevel(0).sort_index()
            p_str = str(prov)
            last_m = vals.index[-1]
            last_month_map[p_str] = last_m
            if len(vals) >= 2:
                hist = vals.iloc[:-1]
                mu = float(hist.mean())
                sd = float(hist.std(ddof=0))
                z = (float(vals.iloc[-1]) - mu) / (sd + 1e-6) if sd > 0 else 0.0
            else:
                z = 0.0
            z_map[p_str] = z
            if z > burst_z_kappa:
                spiking_by_month[last_m].add(p_str)
        out["last_month_reimb_z"] = pd.Series({p: z_map.get(p, 0.0) for p in providers}, index=idx, dtype=np.float32)
        sync_score: dict[str, float] = {}
        for p in providers:
            lm = last_month_map.get(p)
            if lm is None or p not in spiking_by_month.get(lm, set()) or p not in G:
                sync_score[p] = 0.0
            else:
                sync_score[p] = float(sum(1.0 for nbr in G.neighbors(p) if nbr in spiking_by_month[lm]))
        out["sync_burst_peer_count"] = pd.Series(sync_score, index=idx, dtype=np.float32)
    else:
        out["last_month_reimb_z"] = np.float32(0.0)
        out["sync_burst_peer_count"] = np.float32(0.0)

    return out.fillna(0.0).astype(np.float32)
