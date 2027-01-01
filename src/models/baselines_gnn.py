"""Phase 2 GNN baselines (B3: GraphSAGE/GAT, B4: HeteroSAGE/HAN, B5: Temporal Homogeneous).

All models enforce:
- Strict inductive provider isolation (`train` / `train+val` / `train+val+test` graphs).
- Strict cross-provider temporal causality (cutoff-floored peer edges: ZERO future-edge leakage).
- Edge-weight conditioning on `B3_GAT` and `B5_TempHomog` (`GATConv(..., edge_dim=1)`).
- Honest naming: `B4_HeteroSAGE` (relation-specific `HeteroConv(SAGEConv)`, NOT basis-decomposed R-GCN).
- Post-hoc validation Platt scaling (`a*z + b`, fixes focal-loss base-rate shift).
- Gradient clipping (`max_norm=2.0`), NaN-safe checkpointing, per-seed variance logging,
  validation-selected thresholds, working per-horizon `B4` resume, and provenance metadata.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler
from torch_geometric.nn import GATConv, HANConv, HeteroConv, SAGEConv

from src.data.graph_builder import build_snapshot_heterodata, fit_code_vocab
from src.data.preprocess import apply_visibility_regime
from src.data.splits import load_splits
from src.data.temporal_snapshots import _canonical_metadata, assign_snapshot_month, build_projected_pp_edges
from src.eval.metrics import (
    apply_platt_scaling,
    compute_alert_flip_rate,
    compute_auec,
    compute_classification_metrics,
    delong_roc_test,
    fit_platt_scaling,
    get_run_provenance,
    select_best_f1_threshold,
    threshold_at_target_fpr,
)
from src.features.causal_stats import build_causal_provider_features, compute_provider_cutoffs
from src.models.ethgn import FocalLossWithLogits, HarmonicTimeEncoding


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Legacy single-scalar temperature scaling (retained for compatibility)."""
    lt = torch.tensor(logits_val, dtype=torch.float32)
    yt = torch.tensor(y_val, dtype=torch.float32)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.1, 10.0)
        loss = F.binary_cross_entropy_with_logits(lt / temp, yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item())


class StaticHomogGNN(nn.Module):
    """B3: 2-layer GraphSAGE (unweighted mean) or edge-weighted GAT (`edge_dim=1`) over P-P graph."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, arch: str = "sage", dropout: float = 0.25):
        super().__init__()
        self.arch = arch
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        if arch == "sage":
            self.conv1 = SAGEConv(hidden_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        elif arch == "gat":
            self.conv1 = GATConv(hidden_dim, hidden_dim // 4, heads=4, edge_dim=1, dropout=dropout)
            self.conv2 = GATConv(hidden_dim, hidden_dim // 4, heads=4, edge_dim=1, dropout=dropout)
        else:
            raise ValueError(arch)
        self.n1 = nn.LayerNorm(hidden_dim)
        self.n2 = nn.LayerNorm(hidden_dim)
        self.dropout = dropout
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 1))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h0 = self.proj(x)
        if self.arch == "gat" and edge_weight is not None:
            h = self.n1(h0 + F.dropout(F.gelu(self.conv1(h0, edge_index, edge_attr=edge_weight)), p=self.dropout, training=self.training))
            h = self.n2(h + F.dropout(F.gelu(self.conv2(h, edge_index, edge_attr=edge_weight)), p=self.dropout, training=self.training))
        else:
            h = self.n1(h0 + F.dropout(F.gelu(self.conv1(h0, edge_index)), p=self.dropout, training=self.training))
            h = self.n2(h + F.dropout(F.gelu(self.conv2(h, edge_index)), p=self.dropout, training=self.training))
        return self.head(torch.cat([h, h0], dim=-1)).squeeze(-1)


class StaticHeteroGNN(nn.Module):
    """B4: 2-layer relation-specific HeteroConv(SAGEConv) (`heterosage`) or `HANConv` (`han`).

    NOTE: `heterosage` is NOT basis-decomposed R-GCN (`RGCNConv`); it applies separate
    `SAGEConv` projections per relation triple with mean cross-relation aggregation.
    """

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        node_in_dims: dict[str, int],
        hidden_dim: int = 64,
        arch: str = "heterosage",
        dropout: float = 0.25,
    ):
        super().__init__()
        self.node_types, self.edge_types = metadata
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.arch = arch
        self.in_proj = nn.ModuleDict(
            {nt: nn.Sequential(nn.Linear(node_in_dims[nt], hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()) for nt in self.node_types}
        )
        if arch in ("heterosage", "rgcn"):
            self.conv1 = HeteroConv({et: SAGEConv((hidden_dim, hidden_dim), hidden_dim) for et in self.edge_types}, aggr="mean")
            self.conv2 = HeteroConv({et: SAGEConv((hidden_dim, hidden_dim), hidden_dim) for et in self.edge_types}, aggr="mean")
        elif arch == "han":
            self.conv1 = HANConv(hidden_dim, hidden_dim, metadata, heads=4, dropout=dropout)
            self.conv2 = HANConv(hidden_dim, hidden_dim, metadata, heads=4, dropout=dropout)
        else:
            raise ValueError(arch)
        self.n1 = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})
        self.n2 = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 1))

    def forward(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict) -> torch.Tensor:
        device = next(self.parameters()).device
        h = {
            nt: (self.in_proj[nt](x_dict[nt]) if nt in x_dict and x_dict[nt].shape[0] > 0 else torch.zeros((0, self.hidden_dim), device=device))
            for nt in self.node_types
        }
        h0_p = h["P"]
        valid_ei = {et: ei for et, ei in edge_index_dict.items() if et in self.edge_types and ei.numel() > 0}
        for conv, norm in ((self.conv1, self.n1), (self.conv2, self.n2)):
            h_new = conv(h, valid_ei)
            for nt in self.node_types:
                if nt in h_new and h_new[nt] is not None and h_new[nt].shape[0] > 0:
                    h[nt] = norm[nt](h[nt] + F.dropout(F.gelu(h_new[nt]), p=self.dropout, training=self.training))
        return self.head(torch.cat([h["P"], h0_p], dim=-1)).squeeze(-1)


class TempHomogGNN(nn.Module):
    """B5: Temporal Edge-Weighted Homogeneous GAT + Causal Provider GRU over monthly P-P snapshots."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, gru_dim: int = 64, time_dim: int = 8, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.conv1 = GATConv(hidden_dim, hidden_dim // 4, heads=4, edge_dim=1, dropout=dropout)
        self.conv2 = GATConv(hidden_dim, hidden_dim // 4, heads=4, edge_dim=1, dropout=dropout)
        self.n1 = nn.LayerNorm(hidden_dim)
        self.n2 = nn.LayerNorm(hidden_dim)
        self.time_enc = HarmonicTimeEncoding(time_dim)
        self.gru = nn.GRU(hidden_dim + in_dim + time_dim + 1, gru_dim, batch_first=True)
        self.dropout = dropout
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(gru_dim, 1))

    def encode_snapshot(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h0 = self.proj(x)
        h = self.n1(h0 + F.dropout(F.gelu(self.conv1(h0, edge_index, edge_attr=edge_weight)), p=self.dropout, training=self.training))
        h = self.n2(h + F.dropout(F.gelu(self.conv2(h, edge_index, edge_attr=edge_weight)), p=self.dropout, training=self.training))
        return h

    def forward_sequence(self, h_seq: torch.Tensor, x_seq: torch.Tensor, dt_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        te = self.time_enc(dt_seq)
        out, _ = self.gru(torch.cat([h_seq, x_seq, te, act_seq], dim=-1))
        return self.head(out).squeeze(-1)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _snapshot_state(model: nn.Module) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in model.state_dict().items():
        if isinstance(v, torch.nn.parameter.UninitializedParameter):
            out[k] = None
        else:
            out[k] = v.detach().cpu().clone()
    return out


def _restore_state(model: nn.Module, state: dict[str, Any] | None, device: torch.device) -> None:
    if state is None:
        return
    filtered = {k: v.to(device) for k, v in state.items() if v is not None}
    model.load_state_dict(filtered, strict=False)


def _horizon_step_indices(months_since_t0: np.ndarray, indices: np.ndarray, h_months: int, T: int) -> np.ndarray:
    """Map each provider to its latest observed snapshot <= ΔT = `h_months` after t0."""
    target_dt = h_months - 1
    out = np.empty(len(indices), dtype=np.int64)
    for k, pi in enumerate(indices):
        row = months_since_t0[pi]
        valid = np.where((row >= 0) & (row <= target_dt))[0]
        if len(valid) > 0:
            out[k] = valid[-1]
        else:
            seen = np.where(row >= 0)[0]
            out[k] = seen[0] if len(seen) > 0 else T - 1
    return out


def _cutoff_bucket_map(providers: list[str], cutoffs: pd.Series, bucket_freq: str = "M") -> dict[pd.Timestamp, list[str]]:
    """Floor each provider's cutoff so ALL peer edges strictly obey `vis_dt <= b_key <= t_cut(p)`.

    `bucket_freq="M"` (default) uses month-start floors (<=12 buckets, ~2x faster & half RAM).
    `bucket_freq="14D"` uses bi-weekly floors (<=24 buckets).
    """
    buckets: dict[pd.Timestamp, list[str]] = defaultdict(list)
    default_ts = cutoffs.min() if len(cutoffs) else pd.Timestamp("2009-01-01")
    for p in providers:
        ts = pd.Timestamp(cutoffs.get(p, default_ts))
        if pd.isna(ts):
            ts = default_ts
        if bucket_freq == "14D":
            b_key = pd.Timestamp(year=ts.year, month=ts.month, day=1 if ts.day < 15 else 15)
        else:
            b_key = pd.Timestamp(year=ts.year, month=ts.month, day=1)
        buckets[b_key].append(p)
    return dict(sorted(buckets.items()))


def _strict_causal_pp_eval(
    model: StaticHomogGNN,
    claims_allowed: pd.DataFrame,
    x_t: torch.Tensor,
    providers: list[str],
    p_map: dict[str, int],
    target_providers: list[str],
    cutoffs: pd.Series,
    device: torch.device,
    bucket_freq: str = "M",
) -> np.ndarray:
    """Evaluate `StaticHomogGNN` strictly causally per cutoff bucket (zero future peer edges)."""
    model.eval()
    logits_out = np.zeros(len(target_providers), dtype=np.float64)
    t_pos = {p: i for i, p in enumerate(target_providers)}
    buckets = _cutoff_bucket_map(target_providers, cutoffs, bucket_freq=bucket_freq)
    with torch.no_grad():
        for b_key, grp_p in buckets.items():
            c_ctx = claims_allowed[claims_allowed["vis_dt"] <= b_key]
            ei, ew = build_projected_pp_edges(c_ctx, providers)
            lg = model(x_t, ei.to(device), ew.to(device)).cpu().numpy()
            for p in grp_p:
                logits_out[t_pos[p]] = float(lg[p_map[p]])
    return logits_out


def _run_static_homog(
    claims_r: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    arch: str,
    horizons: list[int],
    seeds: list[int],
    device: torch.device,
    epochs: int = 50,
    hidden_dim: int = 64,
    bucket_freq: str = "M",
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, float]]:
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    out_oof: dict[int, np.ndarray] = {}
    out_seeds: dict[int, np.ndarray] = {}
    out_thr: dict[int, float] = {}

    for h in horizons:
        cutoffs = compute_provider_cutoffs(claims_r, horizon_months=h)
        # Per-provider tabular features strictly obey vis_dt <= t0(p) + h*30d
        t0_all = claims_r.groupby("Provider", observed=True)["vis_dt"].transform("min")
        c_slice_tab = claims_r[claims_r["vis_dt"] <= t0_all + pd.Timedelta(days=int(h * 30))]
        X_df = build_causal_provider_features(c_slice_tab, bene, providers, include_bene_attributes=True)
        oof = np.zeros((len(seeds), len(providers)), dtype=np.float64)
        thrs: list[float] = []

        for fold_obj in splits["folds"]:
            tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
            tr_set, va_set = set(tr_p), set(tr_p) | set(va_p)
            tr_idx = torch.tensor([p_map[p] for p in tr_p], dtype=torch.long, device=device)
            te_idx_np = np.array([p_map[p] for p in te_p], dtype=np.int64)
            va_y = y_all[[p_map[p] for p in va_p]]

            scaler = RobustScaler().fit(X_df.loc[tr_p].to_numpy(dtype=np.float32))
            X_scaled = np.clip(scaler.transform(X_df.to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
            x_t = torch.tensor(X_scaled, dtype=torch.float32, device=device)
            y_t = torch.tensor(y_all, dtype=torch.float32, device=device)

            # Strictly causal training graph bounded at max train cutoff within h (no future peer edges across months!)
            c_tr_all = claims_r[claims_r["Provider"].isin(tr_set)]
            c_va_all = claims_r[claims_r["Provider"].isin(va_set)]
            # Use median train cutoff for training graph OR bucketed per-epoch batches
            tr_buckets = _cutoff_bucket_map(tr_p, cutoffs, bucket_freq=bucket_freq)
            tr_graph_batches = []
            for b_key, grp_p in tr_buckets.items():
                ei_b, ew_b = build_projected_pp_edges(c_tr_all[c_tr_all["vis_dt"] <= b_key], providers)
                idx_b = torch.tensor([p_map[p] for p in grp_p], dtype=torch.long, device=device)
                tr_graph_batches.append((ei_b.to(device), ew_b.to(device), idx_b))

            for s_i, seed in enumerate(seeds):
                _set_seed(seed)
                model = StaticHomogGNN(x_t.shape[1], hidden_dim=hidden_dim, arch=arch).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                crit = FocalLossWithLogits(alpha_pos=0.75, gamma=2.0)

                best_ap, best_state = -1.0, None
                for ep in range(epochs):
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    loss_sum = torch.tensor(0.0, device=device)
                    n_tot = 0
                    for ei_b, ew_b, idx_b in tr_graph_batches:
                        lg = model(x_t, ei_b, ew_b)
                        loss_sum = loss_sum + crit(lg[idx_b], y_t[idx_b]) * float(idx_b.numel())
                        n_tot += int(idx_b.numel())
                    loss = loss_sum / max(n_tot, 1)
                    if torch.isfinite(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()

                    if (ep + 1) % 5 == 0 or ep == epochs - 1:
                        lv = _strict_causal_pp_eval(model, c_va_all, x_t, providers, p_map, va_p, cutoffs, device, bucket_freq=bucket_freq)
                        if np.isfinite(lv).all():
                            ap = float(average_precision_score(va_y, lv))
                            if ap > best_ap:
                                best_ap = ap
                                best_state = _snapshot_state(model)

                _restore_state(model, best_state, device)
                lv_cal = _strict_causal_pp_eval(model, c_va_all, x_t, providers, p_map, va_p, cutoffs, device, bucket_freq=bucket_freq)
                lt = _strict_causal_pp_eval(model, claims_r, x_t, providers, p_map, te_p, cutoffs, device, bucket_freq=bucket_freq)
                platt = fit_platt_scaling(lv_cal, va_y, is_logit=True)
                pv = apply_platt_scaling(lv_cal, platt, is_logit=True)
                pt = apply_platt_scaling(lt, platt, is_logit=True)
                oof[s_i, te_idx_np] = pt
                thrs.append(select_best_f1_threshold(va_y, pv))

        out_seeds[h] = oof
        out_oof[h] = oof.mean(axis=0)
        out_thr[h] = float(np.median(thrs))
        print(f"  [B3_{arch} h={h}mo] AP={average_precision_score(y_all, out_oof[h]):.4f}", flush=True)
    return out_oof, out_seeds, out_thr


def _strict_causal_hetero_eval(
    model: StaticHeteroGNN,
    bucket_graphs: list[tuple[list[str], Any]],
    p_map: dict[str, int],
    target_providers: list[str],
    device: torch.device,
) -> np.ndarray:
    model.eval()
    logits_out = np.zeros(len(target_providers), dtype=np.float64)
    t_pos = {p: i for i, p in enumerate(target_providers)}
    with torch.no_grad():
        for grp_p, g_cpu in bucket_graphs:
            g = g_cpu.to(device)
            lg = model(g.x_dict, g.edge_index_dict).cpu().numpy()
            for p in grp_p:
                if p in t_pos:
                    logits_out[t_pos[p]] = float(lg[p_map[p]])
    return logits_out


def _run_static_hetero_pair(
    claims_raw: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    horizons: list[int],
    seeds: list[int],
    regime: str,
    device: torch.device,
    epochs: int = 30,
    hidden_dim: int = 64,
    rare_code_min_freq: int = 5,
    max_code_hub_percentile: float = 99.0,
    bucket_freq: str = "M",
    oof_dir: Path | None = None,
) -> tuple[
    dict[int, np.ndarray], dict[int, np.ndarray],
    dict[int, np.ndarray], dict[int, np.ndarray],
    dict[int, float], dict[int, float],
]:
    """Build strictly causal cutoff-bucketed HINs shared across `B4_HeteroSAGE` & `B4_HAN`."""
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    claims_r = apply_visibility_regime(claims_raw, regime)
    metadata = _canonical_metadata(include_phy=True, include_bene=True, include_codes=True, include_shortcuts=True)

    out_hs: dict[int, np.ndarray] = {}
    out_han: dict[int, np.ndarray] = {}
    out_hs_seeds: dict[int, np.ndarray] = {}
    out_han_seeds: dict[int, np.ndarray] = {}
    out_hs_thr: dict[int, float] = {}
    out_han_thr: dict[int, float] = {}

    for h in horizons:
        # WORKING per-horizon resume check!
        p_partial = (oof_dir / f"partial_B4_regime_{regime}_h{h}m.npz") if oof_dir is not None else None
        if p_partial is not None and p_partial.exists():
            d = np.load(p_partial, allow_pickle=True)
            if "B4_HeteroSAGE" in d.files and "B4_HAN" in d.files and "thresholds_json" in d.files:
                out_hs[h] = d["B4_HeteroSAGE"]
                out_han[h] = d["B4_HAN"]
                out_hs_seeds[h] = d["B4_HeteroSAGE_seeds"] if "B4_HeteroSAGE_seeds" in d.files else d["B4_HeteroSAGE"][None, :]
                out_han_seeds[h] = d["B4_HAN_seeds"] if "B4_HAN_seeds" in d.files else d["B4_HAN"][None, :]
                th = json.loads(str(d["thresholds_json"]))
                out_hs_thr[h] = float(th["B4_HeteroSAGE"])
                out_han_thr[h] = float(th["B4_HAN"])
                print(f"  [B4 h={h}mo] REUSED cached {p_partial}", flush=True)
                continue

        cutoffs = compute_provider_cutoffs(claims_r, horizon_months=h)
        oof_by_arch = {
            "heterosage": np.zeros((len(seeds), len(providers)), dtype=np.float64),
            "han": np.zeros((len(seeds), len(providers)), dtype=np.float64),
        }
        thrs_by_arch = {"heterosage": [], "han": []}

        for fold_obj in splits["folds"]:
            tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
            tr_set, va_set = set(tr_p), set(tr_p) | set(va_p)
            te_idx_np = np.array([p_map[p] for p in te_p], dtype=np.int64)
            va_y = y_all[[p_map[p] for p in va_p]]
            y_t = torch.tensor(y_all, dtype=torch.float32, device=device)

            c_tr = claims_r[claims_r["Provider"].isin(tr_set)]
            c_va = claims_r[claims_r["Provider"].isin(va_set)]
            vocab_max_cut = pd.Series(cutoffs.reindex(tr_p)).max()
            vocab = fit_code_vocab(
                c_tr[c_tr["vis_dt"] <= vocab_max_cut],
                min_freq=rare_code_min_freq,
                max_hub_percentile=max_code_hub_percentile,
            )

            # Build strictly causal cutoff-bucketed graphs (NO future cross-provider edges!)
            # Delay building `te_buckets` until after training finishes to cut peak CPU RAM ~33%.
            def _build_buckets(c_allowed: pd.DataFrame, target_p: list[str], fit_sc: RobustScaler | None = None):
                b_map = _cutoff_bucket_map(target_p, cutoffs, bucket_freq=bucket_freq)
                raw_x = []
                slices = []
                for b_key, grp_p in b_map.items():
                    c_ctx = c_allowed[c_allowed["vis_dt"] <= b_key]
                    xp = build_causal_provider_features(c_ctx, bene, providers, include_bene_attributes=True)
                    raw_x.append((b_key, grp_p, xp))
                    slices.append(c_ctx)
                ref_cols = max((x[2].columns for x in raw_x), key=len) if raw_x else pd.Index([])
                if fit_sc is None:
                    tr_rows = [x[2].reindex(columns=ref_cols, fill_value=0.0).loc[tr_p].to_numpy(dtype=np.float32) for x in raw_x]
                    fit_sc = RobustScaler().fit(np.vstack(tr_rows))
                built = []
                for (b_key, grp_p, xp), c_ctx in zip(raw_x, slices):
                    arr = np.clip(fit_sc.transform(xp.reindex(columns=ref_cols, fill_value=0.0).to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
                    sdf = pd.DataFrame(arr, index=providers, columns=ref_cols)
                    g = build_snapshot_heterodata(c_ctx, sdf, providers, vocab, bene_df=bene)
                    built.append((grp_p, g))
                return built, fit_sc, len(ref_cols)

            tr_buckets, sc, f_p = _build_buckets(c_tr, tr_p, fit_sc=None)
            va_buckets, _, _ = _build_buckets(c_va, va_p, fit_sc=sc)
            node_in_dims = {"P": f_p, "C": 9, "B": 7, "Phy": 4, "D": 2, "Pr": 2}

            trained_states: list[tuple[str, int, dict[str, Any] | None, np.ndarray]] = []
            for arch in ("heterosage", "han"):
                for s_i, seed in enumerate(seeds):
                    _set_seed(seed)
                    model = StaticHeteroGNN(metadata, node_in_dims, hidden_dim=hidden_dim, arch=arch).to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                    crit = FocalLossWithLogits(alpha_pos=0.75, gamma=2.0)

                    best_ap, best_state = -1.0, None
                    for ep in range(epochs):
                        model.train()
                        opt.zero_grad(set_to_none=True)
                        loss_sum = torch.tensor(0.0, device=device)
                        n_tot = 0
                        for grp_p, g_cpu in tr_buckets:
                            g = g_cpu.to(device)
                            idx_b = torch.tensor([p_map[p] for p in grp_p], dtype=torch.long, device=device)
                            lg = model(g.x_dict, g.edge_index_dict)
                            loss_sum = loss_sum + crit(lg[idx_b], y_t[idx_b]) * float(idx_b.numel())
                            n_tot += int(idx_b.numel())
                        loss = loss_sum / max(n_tot, 1)
                        if torch.isfinite(loss):
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                            opt.step()

                        if (ep + 1) % 5 == 0 or ep == epochs - 1:
                            lv = _strict_causal_hetero_eval(model, va_buckets, p_map, va_p, device)
                            if np.isfinite(lv).all():
                                ap = float(average_precision_score(va_y, lv))
                                if ap > best_ap:
                                    best_ap = ap
                                    best_state = _snapshot_state(model)

                    _restore_state(model, best_state, device)
                    lv_cal = _strict_causal_hetero_eval(model, va_buckets, p_map, va_p, device)
                    trained_states.append((arch, s_i, best_state, lv_cal))

            # Free train/val graphs BEFORE allocating test buckets (saves ~33-50% CPU RAM)
            del tr_buckets, va_buckets
            te_buckets, _, _ = _build_buckets(claims_r, te_p, fit_sc=sc)
            for arch, s_i, best_state, lv_cal in trained_states:
                model = StaticHeteroGNN(metadata, node_in_dims, hidden_dim=hidden_dim, arch=arch).to(device)
                _restore_state(model, best_state, device)
                lt = _strict_causal_hetero_eval(model, te_buckets, p_map, te_p, device)
                platt = fit_platt_scaling(lv_cal, va_y, is_logit=True)
                pv = apply_platt_scaling(lv_cal, platt, is_logit=True)
                oof_by_arch[arch][s_i, te_idx_np] = apply_platt_scaling(lt, platt, is_logit=True)
                thrs_by_arch[arch].append(select_best_f1_threshold(va_y, pv))

            del te_buckets, trained_states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out_hs_seeds[h] = oof_by_arch["heterosage"]
        out_han_seeds[h] = oof_by_arch["han"]
        out_hs[h] = oof_by_arch["heterosage"].mean(axis=0)
        out_han[h] = oof_by_arch["han"].mean(axis=0)
        out_hs_thr[h] = float(np.median(thrs_by_arch["heterosage"]))
        out_han_thr[h] = float(np.median(thrs_by_arch["han"]))
        print(f"  [B4_HeteroSAGE h={h}mo] AP={average_precision_score(y_all, out_hs[h]):.4f}", flush=True)
        print(f"  [B4_HAN        h={h}mo] AP={average_precision_score(y_all, out_han[h]):.4f}", flush=True)
        if p_partial is not None:
            np.savez_compressed(
                p_partial,
                providers=np.array(providers),
                y=y_all.astype(int),
                B4_HeteroSAGE=out_hs[h],
                B4_HAN=out_han[h],
                B4_HeteroSAGE_seeds=out_hs_seeds[h],
                B4_HAN_seeds=out_han_seeds[h],
                thresholds_json=json.dumps({"B4_HeteroSAGE": out_hs_thr[h], "B4_HAN": out_han_thr[h]}),
            )
    return out_hs, out_han, out_hs_seeds, out_han_seeds, out_hs_thr, out_han_thr


def _run_temporal_homog(
    claims_raw: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    horizons: list[int],
    seeds: list[int],
    regime: str,
    device: torch.device,
    epochs: int = 45,
    hidden_dim: int = 64,
    spatial_window_months: int = 3,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, float]]:
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    claims_r = apply_visibility_regime(claims_raw, regime)
    claims_r["snap_month"] = assign_snapshot_month(claims_r["vis_dt"])
    months = sorted(claims_r["snap_month"].dropna().unique().tolist())
    T = len(months)
    m_to_i = {m: i for i, m in enumerate(months)}

    out_oof = {h: np.zeros((len(seeds), len(providers)), dtype=np.float64) for h in horizons}
    out_thr: dict[int, list[float]] = {h: [] for h in horizons}

    for fold_obj in splits["folds"]:
        tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
        tr_idx = np.array([p_map[p] for p in tr_p])
        va_idx = np.array([p_map[p] for p in va_p])
        te_idx = np.array([p_map[p] for p in te_p])

        act = np.zeros((len(providers), T, 1), dtype=np.float32)
        dt = np.zeros((len(providers), T, 1), dtype=np.float32)
        months_since = np.full((len(providers), T), -1, dtype=np.int64)
        first_m = claims_r.groupby("Provider", observed=True)["snap_month"].min().to_dict()
        for p, m in first_m.items():
            if p in p_map:
                t0 = m_to_i[m]
                for ti in range(t0, T):
                    months_since[p_map[p], ti] = ti - t0
                    dt[p_map[p], ti, 0] = float(ti - t0)

        x_raw = []
        scalers_t: list[RobustScaler] = []
        ei_tr_list, ew_tr_list = [], []
        ei_va_list, ew_va_list = [], []
        ei_te_list, ew_te_list = [], []
        for t_i, m in enumerate(months):
            cum = claims_r[claims_r["snap_month"] <= m]
            lo_m = months[max(0, t_i - spatial_window_months + 1)]
            win = cum[cum["snap_month"] >= lo_m]
            for p in cum.loc[cum["snap_month"] == m, "Provider"].astype(str).unique():
                if p in p_map:
                    act[p_map[p], t_i, 0] = 1.0
            xp = build_causal_provider_features(cum, bene, providers, include_bene_attributes=True)
            x_raw.append(xp)
            # Strictly causal per-snapshot scaler (train providers <= m ONLY!)
            scalers_t.append(RobustScaler().fit(xp.iloc[tr_idx].to_numpy(dtype=np.float32)))

            ei_tr, ew_tr = build_projected_pp_edges(win[win["Provider"].isin(set(tr_p))], providers)
            ei_va, ew_va = build_projected_pp_edges(win[win["Provider"].isin(set(tr_p) | set(va_p))], providers)
            ei_te, ew_te = build_projected_pp_edges(win, providers)
            ei_tr_list.append(ei_tr.to(device)); ew_tr_list.append(ew_tr.to(device))
            ei_va_list.append(ei_va.to(device)); ew_va_list.append(ew_va.to(device))
            ei_te_list.append(ei_te.to(device)); ew_te_list.append(ew_te.to(device))

        ref_cols = max((df.columns for df in x_raw), key=len) if x_raw else pd.Index([])
        x_seq = np.stack(
            [
                np.clip(sc.transform(df.reindex(columns=ref_cols, fill_value=0.0).to_numpy(dtype=np.float32)), -10.0, 10.0)
                if sc.n_features_in_ == len(ref_cols)
                else np.zeros((len(providers), len(ref_cols)), dtype=np.float32)
                for df, sc in zip(x_raw, scalers_t)
            ],
            axis=1,
        ).astype(np.float32)
        x_t = torch.tensor(x_seq, dtype=torch.float32, device=device)
        dt_t = torch.tensor(dt, dtype=torch.float32, device=device)
        act_t = torch.tensor(act, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_all, dtype=torch.float32, device=device)
        tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)

        for s_i, seed in enumerate(seeds):
            _set_seed(seed)
            model = TempHomogGNN(x_t.shape[2], hidden_dim=hidden_dim, gru_dim=hidden_dim).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            best_ap, best_state = -1.0, None
            mask_tr = torch.tensor(months_since[tr_idx] >= 0, dtype=torch.float32, device=device)
            tgt = y_t[tr_idx_t].unsqueeze(1).expand(-1, T)

            for ep in range(epochs):
                model.train()
                opt.zero_grad(set_to_none=True)
                h_seq = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_tr_list[t], ew_tr_list[t]) for t in range(T)], dim=1)
                logits_seq = model.forward_sequence(h_seq, x_t, dt_t, act_t)
                bce = F.binary_cross_entropy_with_logits(logits_seq[tr_idx_t], tgt, reduction="none")
                p = torch.sigmoid(logits_seq[tr_idx_t])
                pt = torch.where(tgt == 1, p, 1.0 - p)
                alpha = torch.where(tgt == 1, 0.75, 0.25)
                loss = (alpha * ((1.0 - pt) ** 2.0) * bce * mask_tr).sum() / mask_tr.sum().clamp(min=1.0)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                if (ep + 1) % 5 == 0 or ep == epochs - 1:
                    model.eval()
                    with torch.no_grad():
                        hv = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_va_list[t], ew_va_list[t]) for t in range(T)], dim=1)
                        lv = model.forward_sequence(hv, x_t, dt_t, act_t).cpu().numpy()
                    h_idx_va = _horizon_step_indices(months_since, va_idx, 3, T)
                    scores_va = lv[va_idx, h_idx_va]
                    if np.isfinite(scores_va).all():
                        ap = float(average_precision_score(y_all[va_idx], scores_va))
                        if ap > best_ap:
                            best_ap = ap
                            best_state = _snapshot_state(model)

            _restore_state(model, best_state, device)
            model.eval()
            with torch.no_grad():
                hv = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_va_list[t], ew_va_list[t]) for t in range(T)], dim=1)
                lv_full = model.forward_sequence(hv, x_t, dt_t, act_t).cpu().numpy()
                ht = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_te_list[t], ew_te_list[t]) for t in range(T)], dim=1)
                lt_full = model.forward_sequence(ht, x_t, dt_t, act_t).cpu().numpy()

            for h in horizons:
                h_va_t = _horizon_step_indices(months_since, va_idx, h, T)
                h_te_t = _horizon_step_indices(months_since, te_idx, h, T)
                platt = fit_platt_scaling(lv_full[va_idx, h_va_t], y_all[va_idx], is_logit=True)
                pv = apply_platt_scaling(lv_full[va_idx, h_va_t], platt, is_logit=True)
                out_oof[h][s_i, te_idx] = apply_platt_scaling(lt_full[te_idx, h_te_t], platt, is_logit=True)
                out_thr[h].append(select_best_f1_threshold(y_all[va_idx], pv))

    res = {h: arr.mean(axis=0) for h, arr in out_oof.items()}
    thr_med = {h: float(np.median(out_thr[h])) for h in horizons}
    for h in horizons:
        print(f"  [B5_TempHomog h={h}mo] AP={average_precision_score(y_all, res[h]):.4f}", flush=True)
    return res, out_oof, thr_med


def _fmt_sec(sec: float) -> str:
    sec = max(0.0, float(sec))
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{sec:.1f}s"


def main(
    config_path: str = "configs/base.yaml",
    horizons: list[int] | None = None,
    seeds: list[int] | None = None,
    bucket_freq: str = "M",
    b3_epochs: int = 50,
    b4_epochs: int = 30,
    b5_epochs: int = 45,
    models_filter: list[str] | None = None,
) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    pdir = Path(cfg["data"]["processed_dir"])
    adir = Path(cfg["data"]["artifacts_dir"])
    oof_dir = adir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 2 GNN baselines on device={device}", flush=True)

    claims = pd.read_parquet(pdir / "claims.parquet")
    bene = pd.read_parquet(pdir / "beneficiaries.parquet")
    labels = pd.read_parquet(pdir / "labels.parquet")
    splits = load_splits(Path(cfg["splits"]["splits_path"]))
    providers = labels["Provider"].astype(str).tolist()
    y_all = labels["y"].to_numpy(dtype=int)
    regime = cfg["temporal"]["primary_regime"]
    horizons = horizons or cfg["temporal"]["horizons_months"]
    seeds = seeds or cfg["seeds_headline"]
    win_m = int(cfg["temporal"]["spatial_window_months"])
    k_pcts = tuple(cfg["eval"]["k_pcts"])
    k_abs = tuple(cfg["eval"]["k_abs"])
    ece_bins = int(cfg["eval"]["ece_bins"])
    claims_r = apply_visibility_regime(claims, regime)

    t0 = time.time()
    all_gnn: dict[str, dict[int, np.ndarray]] = {}
    all_seeds: dict[str, dict[int, np.ndarray]] = {}
    all_thrs: dict[str, dict[int, float]] = {}

    def _run_or_load(key: str, fn):
        p = oof_dir / f"partial_{key}_regime_{regime}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            if "thresholds_json" in d.files:
                th = json.loads(str(d["thresholds_json"]))
                print(f"[{key}] REUSED cached {p}", flush=True)
                return (
                    {h: d[f"h{h}m"] for h in horizons},
                    {h: (d[f"h{h}m_seeds"] if f"h{h}m_seeds" in d.files else d[f"h{h}m"][None, :]) for h in horizons},
                    {h: float(th[str(h)]) for h in horizons},
                )
        ts = time.time()
        print(f"[{key}] started (elapsed={_fmt_sec(ts - t0)})...", flush=True)
        out, sd, th = fn()
        np.savez_compressed(
            p,
            providers=np.array(providers),
            y=y_all,
            thresholds_json=json.dumps({str(h): th[h] for h in horizons}),
            **{f"h{h}m": out[h] for h in horizons},
            **{f"h{h}m_seeds": sd[h] for h in horizons},
        )
        print(f"[{key}] finished in {_fmt_sec(time.time() - ts)} (total elapsed={_fmt_sec(time.time() - t0)})", flush=True)
        return out, sd, th

    want = set(models_filter) if models_filter else {"B3", "B4", "B5"}
    if "B3" in want:
        all_gnn["B3_GraphSAGE"], all_seeds["B3_GraphSAGE"], all_thrs["B3_GraphSAGE"] = _run_or_load(
            "B3_GraphSAGE", lambda: _run_static_homog(claims_r, bene, labels, splits, "sage", horizons, seeds, device, epochs=b3_epochs, bucket_freq=bucket_freq)
        )
        all_gnn["B3_GAT"], all_seeds["B3_GAT"], all_thrs["B3_GAT"] = _run_or_load(
            "B3_GAT", lambda: _run_static_homog(claims_r, bene, labels, splits, "gat", horizons, seeds, device, epochs=b3_epochs, bucket_freq=bucket_freq)
        )

    if "B4" in want:
        p_b4_s = oof_dir / f"partial_B4_HeteroSAGE_regime_{regime}.npz"
        p_b4_h = oof_dir / f"partial_B4_HAN_regime_{regime}.npz"
        if p_b4_s.exists() and p_b4_h.exists():
            ds, dh = np.load(p_b4_s, allow_pickle=True), np.load(p_b4_h, allow_pickle=True)
            all_gnn["B4_HeteroSAGE"] = {h: ds[f"h{h}m"] for h in horizons}
            all_gnn["B4_HAN"] = {h: dh[f"h{h}m"] for h in horizons}
            all_seeds["B4_HeteroSAGE"] = {h: ds[f"h{h}m_seeds"] for h in horizons}
            all_seeds["B4_HAN"] = {h: dh[f"h{h}m_seeds"] for h in horizons}
            all_thrs["B4_HeteroSAGE"] = {h: float(v) for h, v in json.loads(str(ds["thresholds_json"])).items()}
            all_thrs["B4_HAN"] = {h: float(v) for h, v in json.loads(str(dh["thresholds_json"])).items()}
            print("[B4_HeteroSAGE & B4_HAN] REUSED cached partials", flush=True)
        else:
            ts = time.time()
            print(f"[B4_HeteroSAGE & B4_HAN] started (elapsed={_fmt_sec(ts - t0)})...", flush=True)
            (
                all_gnn["B4_HeteroSAGE"], all_gnn["B4_HAN"],
                all_seeds["B4_HeteroSAGE"], all_seeds["B4_HAN"],
                all_thrs["B4_HeteroSAGE"], all_thrs["B4_HAN"],
            ) = _run_static_hetero_pair(
                claims, bene, labels, splits, horizons, seeds, regime, device,
                epochs=b4_epochs, bucket_freq=bucket_freq,
                rare_code_min_freq=int(cfg["features"]["rare_code_min_freq"]),
                max_code_hub_percentile=float(cfg["features"]["max_code_hub_percentile"]),
                oof_dir=oof_dir,
            )
            for nm in ("B4_HeteroSAGE", "B4_HAN"):
                np.savez_compressed(
                    oof_dir / f"partial_{nm}_regime_{regime}.npz",
                    providers=np.array(providers),
                    y=y_all,
                    thresholds_json=json.dumps({str(h): all_thrs[nm][h] for h in horizons}),
                    **{f"h{h}m": all_gnn[nm][h] for h in horizons},
                    **{f"h{h}m_seeds": all_seeds[nm][h] for h in horizons},
                )
            print(f"[B4_HeteroSAGE & B4_HAN] finished in {_fmt_sec(time.time() - ts)} (total elapsed={_fmt_sec(time.time() - t0)})", flush=True)

    if "B5" in want:
        all_gnn["B5_TempHomog"], all_seeds["B5_TempHomog"], all_thrs["B5_TempHomog"] = _run_or_load(
            "B5_TempHomog",
            lambda: _run_temporal_homog(claims, bene, labels, splits, horizons, seeds, regime, device, epochs=b5_epochs, spatial_window_months=win_m),
        )

    summary: dict[str, Any] = {
        "regime": regime,
        "device": str(device),
        "seeds": seeds,
        "spatial_window_months": win_m,
        "calibration": "platt_scaling_val",
        "runtime_sec": round(time.time() - t0, 2),
        "provenance": get_run_provenance(cfg),
        "horizons": {},
        "auec": {},
    }
    for h in horizons:
        t0_all = claims_r.groupby("Provider", observed=True)["vis_dt"].transform("min")
        c_tab = claims_r[claims_r["vis_dt"] <= t0_all + pd.Timedelta(days=int(h * 30))]
        reimb_map = c_tab.groupby("Provider", observed=True)["reimb_amt"].sum().to_dict()
        reimb_totals = np.array([float(reimb_map.get(p, 0.0)) for p in providers], dtype=np.float64)
        thr_h = {m: all_thrs[m][h] for m in all_gnn}
        out_npz = oof_dir / f"gnn_baselines_regime_{regime}_h{h}m.npz"
        merged_probs = {m: all_gnn[m][h] for m in all_gnn}
        merged_thr = dict(thr_h)
        if out_npz.exists():
            prev = np.load(out_npz, allow_pickle=True)
            for k in prev.files:
                if k not in ("providers", "y", "thresholds_json") and k not in merged_probs:
                    merged_probs[k] = prev[k]
            if "thresholds_json" in prev.files:
                prev_thr = json.loads(str(prev["thresholds_json"]))
                for k, v in prev_thr.items():
                    if k not in merged_thr:
                        merged_thr[k] = float(v)
        np.savez_compressed(
            out_npz,
            providers=np.array(providers),
            y=y_all,
            thresholds_json=json.dumps(merged_thr),
            **merged_probs,
        )
        summary["horizons"][str(h)] = {}
        for m in all_gnn:
            met = compute_classification_metrics(
                y_all, all_gnn[m][h], threshold=thr_h[m],
                k_pcts=k_pcts, k_abs=k_abs, reimb_totals=reimb_totals, ece_bins=ece_bins,
            )
            seed_aps = [float(average_precision_score(y_all, all_seeds[m][h][si])) for si in range(all_seeds[m][h].shape[0])]
            met["seed_ap_mean"] = float(np.mean(seed_aps))
            met["seed_ap_std"] = float(np.std(seed_aps, ddof=0))
            summary["horizons"][str(h)][m] = met
    for m in all_gnn:
        summary["auec"][m] = compute_auec(horizons, [summary["horizons"][str(h)][m]["pr_auc"] for h in horizons])
    out_json = adir / f"baselines_gnn_regime_{regime}.json"
    if out_json.exists():
        prev_sum = json.loads(out_json.read_text())
        for hk, hdict in prev_sum.get("horizons", {}).items():
            cur_h = summary["horizons"].setdefault(hk, {})
            for mk, mval in hdict.items():
                cur_h.setdefault(mk, mval)
        for mk, aval in prev_sum.get("auec", {}).items():
            summary["auec"].setdefault(mk, aval)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved Phase 2 GNN baselines in {_fmt_sec(summary['runtime_sec'])} -> {out_json}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--bucket-freq", choices=["M", "14D"], default="M")
    parser.add_argument("--b3-epochs", type=int, default=50)
    parser.add_argument("--b4-epochs", type=int, default=30)
    parser.add_argument("--b5-epochs", type=int, default=45)
    parser.add_argument("--models", nargs="+", choices=["B3", "B4", "B5"], default=None)
    args = parser.parse_args()
    main(
        config_path=args.config,
        bucket_freq=args.bucket_freq,
        b3_epochs=args.b3_epochs,
        b4_epochs=args.b4_epochs,
        b5_epochs=args.b5_epochs,
        models_filter=args.models,
    )
