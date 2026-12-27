"""Locked v2 Primary Model P1: E-THGN (2-Layer Edge-Aware HGT + Causal Provider GRU)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv


class FocalLossWithLogits(nn.Module):
    def __init__(self, alpha_pos: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha_pos = alpha_pos
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(targets == 1, p, 1.0 - p)
        alpha = torch.where(targets == 1, self.alpha_pos, 1.0 - self.alpha_pos)
        loss = alpha * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


class HarmonicTimeEncoding(nn.Module):
    """Learnable Bochner relative-time encoding Φ(Δt)."""

    def __init__(self, dim: int = 8):
        super().__init__()
        assert dim % 2 == 0
        self.omega = nn.Parameter(torch.linspace(0.1, 2.0, dim // 2))
        self.dim = dim

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        # dt: [..., 1]
        angles = dt * self.omega
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1) / np.sqrt(self.dim)


class ETHGN(nn.Module):
    """Explainable Temporal Heterogeneous Graph Network (2L HGT + Causal Provider GRU).

    NO unparameterized per-edge scalar masks inside HGT (keeps inference 100% inductive).
    Optional inductive edge-gate MLP exists solely for Ablation A5.
    """

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        node_in_dims: dict[str, int],
        prov_tab_dim: int,
        hidden_dim: int = 64,
        gru_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        time_dim: int = 8,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.node_types, self.edge_types = metadata
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.in_proj = nn.ModuleDict(
            {
                nt: nn.Sequential(
                    nn.Linear(node_in_dims[nt], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                )
                for nt in self.node_types
            }
        )
        self.convs = nn.ModuleList(
            [HGTConv(hidden_dim, hidden_dim, metadata, heads=num_heads) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

        self.time_enc = HarmonicTimeEncoding(dim=time_dim)
        # GRU input: [h_P || x_P || Φ(Δt) || is_active]
        self.gru = nn.GRU(
            input_size=hidden_dim + prov_tab_dim + time_dim + 1,
            hidden_size=gru_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_dim, gru_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_dim // 2, 1),
        )

    def encode_snapshot(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict) -> torch.Tensor:
        h = {}
        for nt in self.node_types:
            if nt in x_dict and x_dict[nt].shape[0] > 0:
                h[nt] = self.in_proj[nt](x_dict[nt])
            else:
                # Preserve typed zero tensor so HGTConv handles empty node types safely
                device = next(self.parameters()).device
                h[nt] = torch.zeros((0, self.hidden_dim), device=device)

        for conv, norm in zip(self.convs, self.norms):
            # Filter edge_index_dict to non-empty edge types only
            valid_ei = {et: ei for et, ei in edge_index_dict.items() if et in self.edge_types and ei.numel() > 0}
            h_new = conv(h, valid_ei)
            for nt in self.node_types:
                if nt in h_new and h_new[nt] is not None and h_new[nt].shape[0] > 0:
                    h[nt] = norm(h[nt] + F.dropout(F.gelu(h_new[nt]), p=self.dropout, training=self.training))
        return h["P"]

    def forward_sequence(
        self,
        h_p_seq: torch.Tensor,      # [N_p, T, hidden_dim]
        x_p_seq: torch.Tensor,      # [N_p, T, prov_tab_dim]
        dt_seq: torch.Tensor,       # [N_p, T, 1]
        active_seq: torch.Tensor,   # [N_p, T, 1]
    ) -> torch.Tensor:
        """Return risk logits `[N_p, T]` for every causal snapshot step (multi-horizon supervision)."""
        t_emb = self.time_enc(dt_seq)
        gru_in = torch.cat([h_p_seq, x_p_seq, t_emb, active_seq], dim=-1)
        out, _ = self.gru(gru_in)
        return self.head(out).squeeze(-1)
