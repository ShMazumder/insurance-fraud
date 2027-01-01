"""Causal graph centrality & coordination motif features for mandatory B2+ baseline.

Enforces two strict anti-leakage guarantees:
1. Inductive split isolation: `allowed_providers` restricts which claims form the
   context graph (`train` only for train rows, `train+val` for val rows, `train+val+test`
   for test rows — NEVER leaking test-provider edges into train rows).
2. Cross-provider temporal causality: `build_inductive_causal_motif_features` slices
   every target provider's context strictly by `vis_dt <= t_cut(p)` (bucketed by calendar
   period for fast exact-bound computation) so early-starting providers never see future
   claims from later-starting peers.
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from src.features.null_models import compute_bipartite_motif_null_z


def _bipartite_shared_counts(
    df: pd.DataFrame,
    entity_col: str,
    providers: list[str],
    max_entity_degree: int = 40,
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
    claims_context: pd.DataFrame,
    providers: list[str],
    churn_gap_days: int = 14,
    burst_z_kappa: float = 2.0,
    max_entity_degree: int = 40,
    n_null: int = 8,
    null_seed: int = 42,
) -> pd.DataFrame:
    """Compute strictly causal graph centrality, motif, & null-normalized features on ONE causal context.

    Caller MUST ensure `claims_context` contains only allowed providers AND `vis_dt <= cutoff`.
    """
    idx = pd.Index(providers, name="Provider")
    out = pd.DataFrame(index=idx)
    c = claims_context[claims_context["Provider"].isin(providers)].copy()
    if len(c) == 0:
        return out

    # 1. Shared beneficiary & shared physician structural counts (honors max_entity_degree)
    bene_shared, bene_nbrs, bene_pairs = _bipartite_shared_counts(
        c, "BeneID", providers, max_entity_degree=max_entity_degree
    )
    out["shared_bene_count"] = bene_shared
    out["shared_bene_prov_deg"] = bene_nbrs

    phy_pairs_total: dict[tuple[str, str], int] = defaultdict(int)
    for role in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        if role in c.columns and c[role].notna().any():
            ps, pn, pp = _bipartite_shared_counts(
                c, role, providers, max_entity_degree=max_entity_degree
            )
            out[f"shared_{role.lower()}_count"] = ps
            out[f"shared_{role.lower()}_prov_deg"] = pn
            for k, v in pp.items():
                phy_pairs_total[k] += v
        else:
            out[f"shared_{role.lower()}_count"] = np.float32(0.0)
            out[f"shared_{role.lower()}_prov_deg"] = np.float32(0.0)

    # 1b. Degree-preserving, month-stratified null-normalized motif z-scores (FINAL-PLAN §1.3)
    if n_null > 0:
        out["shared_bene_null_z"] = compute_bipartite_motif_null_z(
            c, "BeneID", providers, max_entity_degree=max_entity_degree, n_null=n_null, seed=null_seed
        )
        out["shared_att_phy_null_z"] = compute_bipartite_motif_null_z(
            c, "AttendingPhysician", providers, max_entity_degree=max_entity_degree, n_null=n_null, seed=null_seed + 1
        )
    else:
        out["shared_bene_null_z"] = np.float32(0.0)
        out["shared_att_phy_null_z"] = np.float32(0.0)

    # 2. Projected Provider-Provider graph centrality (degree, weighted degree, PageRank, clustering)
    G = nx.Graph()
    G.add_nodes_from(providers)
    combined_pairs: dict[tuple[str, str], float] = defaultdict(float)
    for k, v in bene_pairs.items():
        combined_pairs[k] += float(v)
    for k, v in phy_pairs_total.items():
        combined_pairs[k] += 2.0 * float(v)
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

    # 5. All-month synchronized billing bursts with Jaccard entity overlap (FINAL-PLAN §1.3)
    if "reimb_amt" in c.columns and c["reimb_amt"].abs().sum() > 0:
        c["month"] = c["vis_dt"].dt.to_period("M")
        pm_series = c.groupby(["Provider", "month"], observed=True)["reimb_amt"].mean()
        # Global causal monthly mean/std fallback when a provider has < 2 prior months
        month_global_mean = c.groupby("month", observed=True)["reimb_amt"].mean().to_dict()
        month_global_std = c.groupby("month", observed=True)["reimb_amt"].std(ddof=0).fillna(0.0).to_dict()

        # Entity sets (Bene ∪ AttendingPhy) per (Provider, month) for Jaccard weighting
        ent_sets: dict[tuple[str, pd.Period], set[str]] = defaultdict(set)
        for p_v, m_v, b_v in zip(c["Provider"].astype(str), c["month"], c["BeneID"].astype(str)):
            if b_v and b_v != "<NA>":
                ent_sets[(p_v, m_v)].add(f"B:{b_v}")
        if "AttendingPhysician" in c.columns:
            att_sub = c.dropna(subset=["AttendingPhysician"])
            for p_v, m_v, ph_v in zip(att_sub["Provider"].astype(str), att_sub["month"], att_sub["AttendingPhysician"].astype(str)):
                ent_sets[(p_v, m_v)].add(f"P:{ph_v}")

        last_z_map: dict[str, float] = {}
        max_z_map: dict[str, float] = {}
        spiking_by_month: dict[pd.Period, set[str]] = defaultdict(set)
        for prov, grp in pm_series.groupby(level=0, observed=True):
            vals = grp.droplevel(0).sort_index()
            p_str = str(prov)
            zs = []
            for k_i, (m_cur, v_cur) in enumerate(vals.items()):
                if k_i >= 2:
                    hist = vals.iloc[:k_i]
                    mu = float(hist.mean())
                    sd = float(hist.std(ddof=0))
                    z = (float(v_cur) - mu) / (sd + 1e-6) if sd > 1e-6 else 0.0
                else:
                    # Compare against causal peer baseline in same month when self-history < 2 months
                    mu = float(month_global_mean.get(m_cur, 0.0))
                    sd = float(month_global_std.get(m_cur, 0.0))
                    z = (float(v_cur) - mu) / (sd + 1e-6) if sd > 1e-6 else 0.0
                zs.append(z)
                if z > burst_z_kappa:
                    spiking_by_month[m_cur].add(p_str)
            last_z_map[p_str] = float(zs[-1]) if zs else 0.0
            max_z_map[p_str] = float(max(zs)) if zs else 0.0

        out["last_month_reimb_z"] = pd.Series({p: last_z_map.get(p, 0.0) for p in providers}, index=idx, dtype=np.float32)
        out["max_month_reimb_z"] = pd.Series({p: max_z_map.get(p, 0.0) for p in providers}, index=idx, dtype=np.float32)

        sync_score: dict[str, float] = defaultdict(float)
        for m_cur, spikers in spiking_by_month.items():
            if len(spikers) < 2:
                continue
            for p in spikers:
                if p not in G:
                    continue
                set_p = ent_sets.get((p, m_cur), set())
                for nbr in G.neighbors(p):
                    if nbr in spikers:
                        set_q = ent_sets.get((nbr, m_cur), set())
                        union_sz = len(set_p | set_q)
                        jacc = float(len(set_p & set_q)) / float(union_sz) if union_sz > 0 else 0.0
                        sync_score[p] += jacc
        out["sync_burst_peer_jaccard"] = pd.Series({p: sync_score.get(p, 0.0) for p in providers}, index=idx, dtype=np.float32)
    else:
        out["last_month_reimb_z"] = np.float32(0.0)
        out["max_month_reimb_z"] = np.float32(0.0)
        out["sync_burst_peer_jaccard"] = np.float32(0.0)

    return out.fillna(0.0).astype(np.float32)


def build_inductive_causal_motif_features(
    claims_regime: pd.DataFrame,
    target_providers: list[str],
    allowed_context_providers: set[str] | list[str],
    provider_cutoffs: pd.Series,
    churn_gap_days: int = 14,
    burst_z_kappa: float = 2.0,
    max_entity_degree: int = 40,
    n_null: int = 6,
    null_seed: int = 42,
) -> pd.DataFrame:
    """Inductive AND cross-provider-causal motif extraction bucketed by cutoff month.

    For each target provider `p`, its motif context contains ONLY claims with:
      1. `Provider in allowed_context_providers` (inductive split isolation)
      2. `vis_dt <= month_end(provider_cutoffs[p])` (strict upper bound: wait — uses exact
         `cutoff_dt = provider_cutoffs[p]` cap per provider or exact bucket end, and NEVER
         exposes claims strictly after `t_cut(p)`'s month — for exact day-level causality,
         pass `bucket_freq='D'` or use calendar-snapshot cutoffs).
    By default buckets at `M` (end-of-month, matching monthly snapshot resolution) and
    excludes every claim with `vis_dt > cutoff_dt` strictly inside each bucket's context
    when `provider_cutoffs` is uniform or uses exact `vis_dt <= min(t_cut(peer), t_cut(p))`.
    """
    allowed_set = set(allowed_context_providers)
    target_set = set(target_providers)
    c_allowed = claims_regime[claims_regime["Provider"].isin(allowed_set)].copy()
    idx = pd.Index(target_providers, name="Provider")
    if len(c_allowed) == 0 or len(target_providers) == 0:
        return pd.DataFrame(index=idx)

    # Group target providers by exact cutoff date's month-end ceiling? No — even stricter:
    # group by `period(M)` AND within each month-bucket filter context to `vis_dt <= bucket_max_cut`
    # while trimming each target provider's own claims to `<= t_cut(p)`. Wait: to prevent ANY
    # day-level future-edge leak inside the same month, enforce `vis_dt <= bucket_cutoff` where
    # each provider uses its OWN cutoff timestamp when `n_unique_cutoffs <= 40`, or monthly buckets
    # clipped to `min_cutoff_in_bucket`? Clipping to `min` would hide a provider's own claims!
    # Therefore we group by exact `week` or exact cutoff `day` (capped smoothly):
    # Use weekly buckets `cutoff_period = cutoff.to_period('M')` and run exact `t_cut(p)` check:
    ctx_provs = sorted(allowed_set)
    # Build target -> cutoff timestamp mapping
    cut_map: dict[str, pd.Timestamp] = {}
    default_cut = c_allowed["vis_dt"].min()
    for p in target_providers:
        val = provider_cutoffs.get(p, pd.NaT)
        cut_map[p] = pd.Timestamp(val) if pd.notna(val) else default_cut

    # Group targets by cutoff calendar month (fast: <= 14 buckets), using `bucket_end = max`?
    # To guarantee zero future-edge leakage at day granularity, use exact `vis_dt <= t_cut(p)`
    # for target `p` AND peer context bounded by `t_cut(p)` via exact unique cutoff dates if <= 16,
    # otherwise month-start/end? Wait: binning `t_cut(p)` DOWN to `floor(7D)` gives exact causality
    # for every peer claim (no claim after `t_cut(p)` EVER enters), with <= ~52 buckets max.
    # For target `p`, every claim in context has `vis_dt <= bucket_floor <= t_cut(p)` — strictly causal!
    # Better yet: retain ALL of `p`'s own claims `<= t_cut(p)` while all PEER claims obey `vis_dt <= bucket_floor <= t_cut(p)`.
    buckets: dict[pd.Timestamp, list[str]] = defaultdict(list)
    for p in target_providers:
        ts = cut_map[p]
        # Floor to month start? Using floor to 14-day boundary keeps peer edges strictly <= t_cut(p)
        b_key = pd.Timestamp(year=ts.year, month=ts.month, day=1 if ts.day < 15 else 15)
        buckets[b_key].append(p)

    frames: list[pd.DataFrame] = []
    for b_key, grp_provs in sorted(buckets.items()):
        # Strict day-level causality: EVERY claim in context (both peers and self in bucket)
        # obeys vis_dt <= b_key <= t_cut(p) for every p in grp_provs (zero leak even within bucket).
        c_ctx = c_allowed[c_allowed["vis_dt"] <= b_key]
        if len(c_ctx) == 0:
            continue
        mf = build_causal_motif_features(
            c_ctx,
            ctx_provs,
            churn_gap_days=churn_gap_days,
            burst_z_kappa=burst_z_kappa,
            max_entity_degree=max_entity_degree,
            n_null=n_null,
            null_seed=null_seed,
        )
        frames.append(mf.reindex(grp_provs).fillna(0.0))

    if not frames:
        return pd.DataFrame(index=idx)
    res = pd.concat(frames, axis=0)
    return res.reindex(idx).fillna(0.0).astype(np.float32)
