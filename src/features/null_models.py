"""Degree-preserving, time-stratified null models for causal motif normalization.

Normalizes raw shared-entity and coordination counts against randomized bipartite
graphs preserving exact provider degree AND entity degree within each time stratum
(month), preventing high-volume providers or common entities from appearing anomalously
"coordinated" by chance alone.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def _bipartite_swap_randomize(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    n_swaps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Double-edge-swap randomization of a simple bipartite edge list (u, v)."""
    u = u_arr.copy()
    v = v_arr.copy()
    m = len(u)
    if m < 2 or n_swaps <= 0:
        return u, v
    edges = set(zip(u.tolist(), v.tolist()))
    for _ in range(n_swaps):
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m))
        if i == j:
            continue
        u1, v1 = int(u[i]), int(v[i])
        u2, v2 = int(u[j]), int(v[j])
        if u1 == u2 or v1 == v2:
            continue
        if (u1, v2) in edges or (u2, v1) in edges:
            continue
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.add((u1, v2))
        edges.add((u2, v1))
        v[i] = v2
        v[j] = v1
    return u, v


def _weighted_shared_partner_counts(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    n_providers: int,
    max_entity_degree: int = 40,
) -> np.ndarray:
    """Count number of shared-entity provider pairs incident to each provider u."""
    by_v: dict[int, list[int]] = defaultdict(list)
    for u, v in zip(u_arr.tolist(), v_arr.tolist()):
        by_v[v].append(u)
    out = np.zeros(n_providers, dtype=np.float32)
    for us in by_v.values():
        k = len(us)
        if 2 <= k <= max_entity_degree:
            add = float(k - 1)
            for u in us:
                out[u] += add
    return out


def compute_bipartite_motif_null_z(
    claims_ctx: pd.DataFrame,
    entity_col: str,
    providers: list[str],
    max_entity_degree: int = 40,
    n_null: int = 4,
    swaps_per_edge: int = 3,
    max_swaps: int = 5000,
    seed: int = 42,
) -> pd.Series:
    """Compute degree-preserving, month-stratified null z-score for shared-entity co-occurrence.

    Preserves each provider's degree and each entity's degree within every calendar month.
    """
    idx = pd.Index(providers, name="Provider")
    if entity_col not in claims_ctx.columns or len(claims_ctx) == 0 or n_null <= 0:
        return pd.Series(0.0, index=idx, dtype=np.float32)

    p_map = {p: i for i, p in enumerate(providers)}
    sub = claims_ctx[["Provider", entity_col, "vis_dt"]].dropna().copy()
    sub = sub[sub["Provider"].isin(p_map)]
    if len(sub) == 0:
        return pd.Series(0.0, index=idx, dtype=np.float32)

    sub["month"] = sub["vis_dt"].dt.to_period("M")
    sub = sub.drop_duplicates(subset=["month", "Provider", entity_col])
    n_p = len(providers)
    obs = np.zeros(n_p, dtype=np.float64)
    null_mat = np.zeros((n_null, n_p), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for _, grp in sub.groupby("month", observed=True):
        if len(grp) < 2:
            continue
        u_arr = grp["Provider"].astype(str).map(p_map).to_numpy(dtype=np.int64)
        v_arr, _ = pd.factorize(grp[entity_col].astype(str), sort=False)
        v_arr = v_arr.astype(np.int64)
        obs += _weighted_shared_partner_counts(u_arr, v_arr, n_p, max_entity_degree=max_entity_degree)

        n_swaps = min(max(len(u_arr) * swaps_per_edge, 10), max_swaps)
        cur_u, cur_v = u_arr, v_arr
        for r in range(n_null):
            cur_u, cur_v = _bipartite_swap_randomize(cur_u, cur_v, n_swaps=n_swaps, rng=rng)
            null_mat[r] += _weighted_shared_partner_counts(cur_u, cur_v, n_p, max_entity_degree=max_entity_degree)

    mu = null_mat.mean(axis=0)
    sd = null_mat.std(axis=0, ddof=0)
    z = np.where(sd > 1e-6, (obs - mu) / (sd + 1e-6), 0.0)
    return pd.Series(z.astype(np.float32), index=idx, dtype=np.float32)
