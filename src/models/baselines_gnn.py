"""Phase 2 GNN baselines (B3: GraphSAGE/GAT, B4: R-GCN/HAN, B5: Temporal Homogeneous).

All models enforce strict inductive provider isolation, identical locked 5-fold splits,
post-hoc validation temperature scaling, and save out-of-fold seed-averaged `.npz` arrays.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.preprocessing import RobustScaler
from torch_geometric.nn import GATConv, HANConv, HeteroConv, SAGEConv, SimpleConv

from src.data.preprocess import apply_visibility_regime
from src.data.splits import load_splits
from src.data.temporal_snapshots import assign_snapshot_month, build_monthly_bundle, build_projected_pp_edges
from src.eval.metrics import (
    compute_auec,
    compute_classification_metrics,
    holm_bonferroni,
    paired_bootstrap_ap_diff,
    select_best_f1_threshold,
)
from src.features.causal_stats import build_causal_provider_features, slice_claims_by_horizon
from src.models.ethgn import FocalLossWithLogits, HarmonicTimeEncoding


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Post-hoc temperature scaling on validation logits to calibrate probabilities."""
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
    """B3: 2-layer GraphSAGE or GAT over projected P-P graph."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, arch: str = "sage", dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        if arch == "sage":
            self.conv1 = SAGEConv(hidden_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        elif arch == "gat":
            self.conv1 = GATConv(hidden_dim, hidden_dim // 4, heads=4, dropout=dropout)
            self.conv2 = GATConv(hidden_dim, hidden_dim // 4, heads=4, dropout=dropout)
        else:
            raise ValueError(arch)
        self.n1 = nn.LayerNorm(hidden_dim)
        self.n2 = nn.LayerNorm(hidden_dim)
        self.dropout = dropout
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h = self.n1(h0 + F.dropout(F.gelu(self.conv1(h0, edge_index)), p=self.dropout, training=self.training))
        h = self.n2(h + F.dropout(F.gelu(self.conv2(h, edge_index)), p=self.dropout, training=self.training))
        return self.head(torch.cat([h, h0], dim=-1)).squeeze(-1)


class StaticHeteroGNN(nn.Module):
    """B4: 2-layer relation-aware R-GCN-style HeteroConv (SAGEConv per relation) or HANConv."""

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        node_in_dims: dict[str, int],
        hidden_dim: int = 64,
        arch: str = "rgcn",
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
        if arch == "rgcn":
            self.conv1 = HeteroConv({et: SAGEConv((-1, -1), hidden_dim) for et in self.edge_types}, aggr="mean")
            self.conv2 = HeteroConv({et: SAGEConv((-1, -1), hidden_dim) for et in self.edge_types}, aggr="mean")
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
    """B5: Temporal Homogeneous GraphSAGE + Causal Provider GRU over monthly P-P snapshots."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, gru_dim: int = 64, time_dim: int = 8, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.n1 = nn.LayerNorm(hidden_dim)
        self.n2 = nn.LayerNorm(hidden_dim)
        self.time_enc = HarmonicTimeEncoding(time_dim)
        self.gru = nn.GRU(hidden_dim + in_dim + time_dim + 1, gru_dim, batch_first=True)
        self.dropout = dropout
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(gru_dim, 1))

    def encode_snapshot(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h0 = self.proj(x)
        h = self.n1(h0 + F.dropout(F.gelu(self.conv1(h0, edge_index)), p=self.dropout, training=self.training))
        h = self.n2(h + F.dropout(F.gelu(self.conv2(h, edge_index)), p=self.dropout, training=self.training))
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


def _run_static_homog(
    claims_r: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    arch: str,
    horizons: list[int],
    seeds: list[int],
    device: torch.device,
    epochs: int = 80,
) -> dict[int, np.ndarray]:
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    out_oof: dict[int, np.ndarray] = {}

    for h in horizons:
        c_slice = slice_claims_by_horizon(claims_r, horizon_months=h)
        X_df = build_causal_provider_features(c_slice, bene, providers, include_bene_attributes=True)
        oof = np.zeros((len(seeds), len(providers)), dtype=np.float64)

        for fold_obj in splits["folds"]:
            tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
            tr_idx = torch.tensor([p_map[p] for p in tr_p], dtype=torch.long, device=device)
            va_idx = torch.tensor([p_map[p] for p in va_p], dtype=torch.long, device=device)
            te_idx = torch.tensor([p_map[p] for p in te_p], dtype=torch.long, device=device)

            scaler = RobustScaler().fit(X_df.loc[tr_p].to_numpy())
            X_scaled = np.clip(scaler.transform(X_df.to_numpy(dtype=np.float32)), -10.0, 10.0).astype(np.float32)
            x_t = torch.tensor(X_scaled, dtype=torch.float32, device=device)
            y_t = torch.tensor(y_all, dtype=torch.float32, device=device)

            # Strict inductive edges
            ei_tr, _ = build_projected_pp_edges(c_slice[c_slice["Provider"].isin(set(tr_p))], providers)
            ei_va, _ = build_projected_pp_edges(c_slice[c_slice["Provider"].isin(set(tr_p) | set(va_p))], providers)
            ei_te, _ = build_projected_pp_edges(c_slice, providers)
            ei_tr, ei_va, ei_te = ei_tr.to(device), ei_va.to(device), ei_te.to(device)

            for s_i, seed in enumerate(seeds):
                _set_seed(seed)
                model = StaticHomogGNN(x_t.shape[1], hidden_dim=64, arch=arch).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                crit = FocalLossWithLogits(alpha_pos=0.75, gamma=2.0)

                best_ap, best_state = -1.0, None
                for ep in range(epochs):
                    model.train()
                    opt.zero_grad()
                    logits = model(x_t, ei_tr)
                    loss = crit(logits[tr_idx], y_t[tr_idx])
                    loss.backward()
                    opt.step()

                    if (ep + 1) % 5 == 0 or ep == epochs - 1:
                        model.eval()
                        with torch.no_grad():
                            lv = model(x_t, ei_va)[va_idx].cpu().numpy()
                        yv = y_all[va_idx.cpu().numpy()]
                        from sklearn.metrics import average_precision_score
                        ap = float(average_precision_score(yv, lv))
                        if ap > best_ap:
                            best_ap = ap
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.no_grad():
                    lv_cal = model(x_t, ei_va)[va_idx].cpu().numpy()
                    lt = model(x_t, ei_te)[te_idx].cpu().numpy()
                temp = fit_temperature(lv_cal, y_all[va_idx.cpu().numpy()])
                probs_te = 1.0 / (1.0 + np.exp(-lt / temp))
                oof[s_i, te_idx.cpu().numpy()] = probs_te

        out_oof[h] = oof.mean(axis=0)
        from sklearn.metrics import average_precision_score
        print(f"  [B3_{arch} h={h}mo] AP={average_precision_score(y_all, out_oof[h]):.4f}", flush=True)
    return out_oof


def _run_static_hetero(
    claims_raw: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    arch: str,
    horizons: list[int],
    seeds: list[int],
    regime: str,
    device: torch.device,
    epochs: int = 40,
) -> dict[int, np.ndarray]:
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    out_oof: dict[int, np.ndarray] = {}

    for h in horizons:
        oof = np.zeros((len(seeds), len(providers)), dtype=np.float64)
        claims_r = apply_visibility_regime(claims_raw, regime)
        c_slice = slice_claims_by_horizon(claims_r, horizon_months=h)

        for fold_obj in splits["folds"]:
            tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
            tr_idx = torch.tensor([p_map[p] for p in tr_p], dtype=torch.long, device=device)
            va_idx = torch.tensor([p_map[p] for p in va_p], dtype=torch.long, device=device)
            te_idx = torch.tensor([p_map[p] for p in te_p], dtype=torch.long, device=device)

            # Build single collapsed HIN snapshot for train / val / test
            b_tr, vocab, scaler = build_monthly_bundle(
                claims_raw, bene, providers, tr_p, tr_p, regime=regime, spatial_window_months=99
            )
            b_va, _, _ = build_monthly_bundle(
                claims_raw, bene, providers, tr_p, tr_p + va_p, regime=regime, spatial_window_months=99,
                vocab=vocab, scaler=scaler
            )
            b_te, _, _ = build_monthly_bundle(
                claims_raw, bene, providers, tr_p, providers, regime=regime, spatial_window_months=99,
                vocab=vocab, scaler=scaler
            )
            # Pick snapshot matching horizon h
            g_idx = min(max(h - 1, 0), len(b_tr.graphs) - 1)
            g_tr = b_tr.graphs[g_idx].to(device)
            g_va = b_va.graphs[g_idx].to(device)
            g_te = b_te.graphs[g_idx].to(device)
            y_t = torch.tensor(y_all, dtype=torch.float32, device=device)

            for s_i, seed in enumerate(seeds):
                _set_seed(seed)
                model = StaticHeteroGNN(b_tr.metadata, b_tr.node_in_dims, hidden_dim=64, arch=arch).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                crit = FocalLossWithLogits(alpha_pos=0.75, gamma=2.0)

                best_ap, best_state = -1.0, None
                for ep in range(epochs):
                    model.train()
                    opt.zero_grad()
                    logits = model(g_tr.x_dict, g_tr.edge_index_dict)
                    loss = crit(logits[tr_idx], y_t[tr_idx])
                    loss.backward()
                    opt.step()

                    if (ep + 1) % 5 == 0 or ep == epochs - 1:
                        model.eval()
                        with torch.no_grad():
                            lv = model(g_va.x_dict, g_va.edge_index_dict)[va_idx].cpu().numpy()
                        from sklearn.metrics import average_precision_score
                        ap = float(average_precision_score(y_all[va_idx.cpu().numpy()], lv))
                        if ap > best_ap:
                            best_ap = ap
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                model.eval()
                with torch.no_grad():
                    lv_cal = model(g_va.x_dict, g_va.edge_index_dict)[va_idx].cpu().numpy()
                    lt = model(g_te.x_dict, g_te.edge_index_dict)[te_idx].cpu().numpy()
                temp = fit_temperature(lv_cal, y_all[va_idx.cpu().numpy()])
                oof[s_i, te_idx.cpu().numpy()] = 1.0 / (1.0 + np.exp(-lt / temp))

            del b_tr, b_va, b_te, g_tr, g_va, g_te
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out_oof[h] = oof.mean(axis=0)
        from sklearn.metrics import average_precision_score
        print(f"  [B4_{arch} h={h}mo] AP={average_precision_score(y_all, out_oof[h]):.4f}", flush=True)
    return out_oof


def _run_temporal_homog(
    claims_raw: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    horizons: list[int],
    seeds: list[int],
    regime: str,
    device: torch.device,
    epochs: int = 50,
    spatial_window_months: int = 3,
) -> dict[int, np.ndarray]:
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    claims_r = apply_visibility_regime(claims_raw, regime)
    claims_r["snap_month"] = assign_snapshot_month(claims_r["vis_dt"])
    months = sorted(claims_r["snap_month"].dropna().unique().tolist())
    T = len(months)
    m_to_i = {m: i for i, m in enumerate(months)}

    out_oof = {h: np.zeros((len(seeds), len(providers)), dtype=np.float64) for h in horizons}

    for fold_obj in splits["folds"]:
        tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
        tr_idx = np.array([p_map[p] for p in tr_p])
        va_idx = np.array([p_map[p] for p in va_p])
        te_idx = np.array([p_map[p] for p in te_p])

        # Precompute monthly X + projected edges for tr / va / te
        x_raw = []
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

        ei_tr_list, ei_va_list, ei_te_list = [], [], []
        for t_i, m in enumerate(months):
            cum = claims_r[claims_r["snap_month"] <= m]
            lo_m = months[max(0, t_i - spatial_window_months + 1)]
            win = cum[cum["snap_month"] >= lo_m]
            for p in cum.loc[cum["snap_month"] == m, "Provider"].astype(str).unique():
                if p in p_map:
                    act[p_map[p], t_i, 0] = 1.0
            x_raw.append(build_causal_provider_features(cum, bene, providers, include_bene_attributes=True))
            ei_tr_list.append(build_projected_pp_edges(win[win["Provider"].isin(set(tr_p))], providers)[0].to(device))
            ei_va_list.append(build_projected_pp_edges(win[win["Provider"].isin(set(tr_p) | set(va_p))], providers)[0].to(device))
            ei_te_list.append(build_projected_pp_edges(win, providers)[0].to(device))

        scaler = RobustScaler().fit(np.vstack([df.iloc[tr_idx].to_numpy(dtype=np.float32) for df in x_raw]))
        x_seq = np.stack([np.clip(scaler.transform(df.to_numpy(dtype=np.float32)), -10.0, 10.0) for df in x_raw], axis=1).astype(np.float32)
        x_t = torch.tensor(x_seq, dtype=torch.float32, device=device)
        dt_t = torch.tensor(dt, dtype=torch.float32, device=device)
        act_t = torch.tensor(act, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_all, dtype=torch.float32, device=device)

        tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
        va_idx_t = torch.tensor(va_idx, dtype=torch.long, device=device)

        for s_i, seed in enumerate(seeds):
            _set_seed(seed)
            model = TempHomogGNN(x_t.shape[2], hidden_dim=64, gru_dim=64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = FocalLossWithLogits(alpha_pos=0.75, gamma=2.0)
            best_ap, best_state = -1.0, None

            for ep in range(epochs):
                model.train()
                opt.zero_grad()
                h_seq = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_tr_list[t]) for t in range(T)], dim=1)
                logits_seq = model.forward_sequence(h_seq, x_t, dt_t, act_t)
                loss = crit(logits_seq[tr_idx_t, :].reshape(-1), y_t[tr_idx_t].unsqueeze(1).expand(-1, T).reshape(-1))
                loss.backward()
                opt.step()

                if (ep + 1) % 5 == 0 or ep == epochs - 1:
                    model.eval()
                    with torch.no_grad():
                        hv = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_va_list[t]) for t in range(T)], dim=1)
                        lv = model.forward_sequence(hv, x_t, dt_t, act_t).cpu().numpy()
                    # Monitor ΔT=3mo validation AP
                    h_idx_va = np.array([min(T - 1, max(0, np.searchsorted(months_since[pi], 2))) for pi in va_idx])
                    from sklearn.metrics import average_precision_score
                    ap = float(average_precision_score(y_all[va_idx], lv[va_idx, h_idx_va]))
                    if ap > best_ap:
                        best_ap = ap
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                hv = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_va_list[t]) for t in range(T)], dim=1)
                lv_full = model.forward_sequence(hv, x_t, dt_t, act_t).cpu().numpy()
                ht = torch.stack([model.encode_snapshot(x_t[:, t, :], ei_te_list[t]) for t in range(T)], dim=1)
                lt_full = model.forward_sequence(ht, x_t, dt_t, act_t).cpu().numpy()

            for h in horizons:
                h_va_t = np.array([min(T - 1, max(0, np.where(months_since[pi] == h - 1)[0][0] if (months_since[pi] == h - 1).any() else T - 1)) for pi in va_idx])
                h_te_t = np.array([min(T - 1, max(0, np.where(months_since[pi] == h - 1)[0][0] if (months_since[pi] == h - 1).any() else T - 1)) for pi in te_idx])
                temp = fit_temperature(lv_full[va_idx, h_va_t], y_all[va_idx])
                out_oof[h][s_i, te_idx] = 1.0 / (1.0 + np.exp(-lt_full[te_idx, h_te_t] / temp))

    return {h: arr.mean(axis=0) for h, arr in out_oof.items()}


def main(config_path: str = "configs/base.yaml", horizons: list[int] | None = None, seeds: list[int] | None = None) -> None:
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
    claims_r = apply_visibility_regime(claims, regime)

    t0 = time.time()
    all_gnn: dict[str, dict[int, np.ndarray]] = {}
    all_gnn["B3_GraphSAGE"] = _run_static_homog(claims_r, bene, labels, splits, "sage", horizons, seeds, device)
    all_gnn["B3_GAT"] = _run_static_homog(claims_r, bene, labels, splits, "gat", horizons, seeds, device)
    all_gnn["B4_RGCN"] = _run_static_hetero(claims, bene, labels, splits, "rgcn", horizons, seeds, regime, device)
    all_gnn["B4_HAN"] = _run_static_hetero(claims, bene, labels, splits, "han", horizons, seeds, regime, device)
    all_gnn["B5_TempHomog"] = _run_temporal_homog(claims, bene, labels, splits, horizons, seeds, regime, device)

    summary: dict[str, Any] = {"regime": regime, "device": str(device), "runtime_sec": round(time.time() - t0, 2), "horizons": {}, "auec": {}}
    for h in horizons:
        np.savez_compressed(
            oof_dir / f"gnn_baselines_regime_{regime}_h{h}m.npz",
            providers=np.array(providers),
            y=y_all,
            **{m: all_gnn[m][h] for m in all_gnn},
        )
        summary["horizons"][str(h)] = {m: compute_classification_metrics(y_all, all_gnn[m][h]) for m in all_gnn}
    for m in all_gnn:
        summary["auec"][m] = compute_auec(horizons, [summary["horizons"][str(h)]["models" if False else m]["pr_auc"] for h in horizons])
    (adir / f"baselines_gnn_regime_{regime}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved Phase 2 GNN baselines in {summary['runtime_sec']}s -> {adir / f'baselines_gnn_regime_{regime}.json'}")


if __name__ == "__main__":
    main()
