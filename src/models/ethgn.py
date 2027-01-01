"""Locked v2 Primary Model P1: E-THGN (2-Layer Edge-Aware HGT + Causal Provider GRU).

Implements genuine edge-attribute-conditioned heterogeneous attention (FINAL-PLAN.MD §3.1):
  alpha^h(u, e, v) = softmax_{u in N(v)}( (K_u^h W_att_rel Q_v^h^T * mu_rel) / sqrt(d_k) )
  m^h(u, e, v)     = V_u^h W_msg_rel + W_edge_rel(e_{uv})
  h_v^{l}          = beta_tau * GELU(W_out_tau(agg)) + (1 - beta_tau) * h_v^{l-1}
Unlike stock PyG `HGTConv`, this layer explicitly projects and injects `edge_attr` into
message vectors for every relation triple carrying edge features.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as pyg_softmax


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
        angles = dt * self.omega
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1) / np.sqrt(self.dim)


def _et_key(et: tuple[str, str, str]) -> str:
    return "__".join(et)


class EdgeAwareHGTLayer(nn.Module):
    """Inductive multi-head edge-aware HGT layer consuming `edge_attr` directly."""

    def __init__(
        self,
        hidden_dim: int,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        edge_attr_dims: dict[tuple[str, str, str], int] | None = None,
        heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.node_types, self.edge_types = metadata
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.d_k = hidden_dim // heads
        self.dropout = dropout
        edge_attr_dims = edge_attr_dims or {}

        # Type-specific Q, K, V projections and gated residual output projections
        self.k_lin = nn.ModuleDict({nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types})
        self.q_lin = nn.ModuleDict({nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types})
        self.v_lin = nn.ModuleDict({nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types})
        self.o_lin = nn.ModuleDict({nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types})
        self.skip_logit = nn.ParameterDict({nt: nn.Parameter(torch.zeros(1)) for nt in self.node_types})

        # Relation-specific attention/message matrices + relation prior mu + edge_attr projection
        self.rel_att = nn.ParameterDict()
        self.rel_msg = nn.ParameterDict()
        self.rel_pri = nn.ParameterDict()
        self.edge_proj = nn.ModuleDict()
        for et in self.edge_types:
            k = _et_key(et)
            w_att = torch.empty(heads, self.d_k, self.d_k)
            w_msg = torch.empty(heads, self.d_k, self.d_k)
            nn.init.xavier_uniform_(w_att)
            nn.init.xavier_uniform_(w_msg)
            self.rel_att[k] = nn.Parameter(w_att)
            self.rel_msg[k] = nn.Parameter(w_msg)
            self.rel_pri[k] = nn.Parameter(torch.ones(heads))
            e_dim = int(edge_attr_dims.get(et, 0))
            if e_dim > 0:
                self.edge_proj[k] = nn.Linear(e_dim, hidden_dim)

    def forward(
        self,
        h_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        edge_attr_dict = edge_attr_dict or {}
        scale = float(np.sqrt(self.d_k))

        # Accumulate per destination node type across all incoming relations
        msg_acc: dict[str, list[torch.Tensor]] = {nt: [] for nt in self.node_types}
        for et in self.edge_types:
            ei = edge_index_dict.get(et)
            if ei is None or ei.numel() == 0:
                continue
            src_t, _, dst_t = et
            h_src = h_dict.get(src_t)
            h_dst = h_dict.get(dst_t)
            if h_src is None or h_dst is None or h_src.shape[0] == 0 or h_dst.shape[0] == 0:
                continue

            rk = _et_key(et)
            src_idx, dst_idx = ei[0], ei[1]
            n_dst = h_dst.shape[0]

            k_src = self.k_lin[src_t](h_src).view(-1, self.heads, self.d_k)[src_idx]
            q_dst = self.q_lin[dst_t](h_dst).view(-1, self.heads, self.d_k)[dst_idx]
            v_src = self.v_lin[src_t](h_src).view(-1, self.heads, self.d_k)[src_idx]

            # Bilinear relation-specific attention logits (computed in fp32 for AMP stability)
            k_rel = torch.einsum("ehi,hio->eho", k_src, self.rel_att[rk])
            att_logits = (k_rel * q_dst).sum(dim=-1) * self.rel_pri[rk].unsqueeze(0) / scale
            att_w = pyg_softmax(att_logits.float(), dst_idx, num_nodes=n_dst).to(v_src.dtype)
            att_w = F.dropout(att_w, p=self.dropout, training=self.training)

            # Message vector + explicit W_edge * e_{uv} conditioning
            msg = torch.einsum("ehi,hio->eho", v_src, self.rel_msg[rk])
            if rk in self.edge_proj and et in edge_attr_dict and edge_attr_dict[et] is not None:
                ea = edge_attr_dict[et]
                if ea.shape[0] == ei.shape[1]:
                    e_emb = self.edge_proj[rk](ea.to(msg.dtype)).view(-1, self.heads, self.d_k)
                    msg = msg + e_emb

            weighted_msg = (msg * att_w.unsqueeze(-1)).reshape(-1, self.hidden_dim)
            agg = torch.zeros((n_dst, self.hidden_dim), dtype=weighted_msg.dtype, device=weighted_msg.device)
            agg.index_add_(0, dst_idx, weighted_msg)
            msg_acc[dst_t].append(agg)

        out: dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            h_cur = h_dict[nt]
            if h_cur.shape[0] == 0 or not msg_acc[nt]:
                out[nt] = h_cur
                continue
            combined = torch.stack(msg_acc[nt], dim=0).mean(dim=0)
            trans = F.gelu(self.o_lin[nt](combined))
            trans = F.dropout(trans, p=self.dropout, training=self.training)
            beta = torch.sigmoid(self.skip_logit[nt])
            out[nt] = beta * trans + (1.0 - beta) * h_cur
        return out


class ETHGN(nn.Module):
    """Explainable Temporal Heterogeneous Graph Network (2L Edge-Aware HGT + Causal Provider GRU).

    Consumes both `edge_index_dict` AND `edge_attr_dict` inside every HGT layer.
    No unparameterized per-edge scalar masks (keeps inference 100% inductive).
    """

    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        node_in_dims: dict[str, int],
        prov_tab_dim: int,
        edge_attr_dims: dict[tuple[str, str, str], int] | None = None,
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
        self.edge_attr_dims = dict(edge_attr_dims or {})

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
            [
                EdgeAwareHGTLayer(
                    hidden_dim=hidden_dim,
                    metadata=metadata,
                    edge_attr_dims=self.edge_attr_dims,
                    heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types}) for _ in range(num_layers)]
        )

        self.time_enc = HarmonicTimeEncoding(dim=time_dim)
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

    def encode_snapshot_dict(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict,
        edge_attr_dict: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        h = {
            nt: (
                self.in_proj[nt](x_dict[nt])
                if nt in x_dict and x_dict[nt].shape[0] > 0
                else torch.zeros((0, self.hidden_dim), device=device)
            )
            for nt in self.node_types
        }
        valid_ei = {et: ei for et, ei in edge_index_dict.items() if et in self.edge_types and ei.numel() > 0}
        valid_ea = (
            {et: ea for et, ea in edge_attr_dict.items() if et in valid_ei and ea is not None}
            if edge_attr_dict
            else {}
        )
        for conv, norm_dict in zip(self.convs, self.norms):
            h_new = conv(h, valid_ei, valid_ea)
            for nt in self.node_types:
                if nt in h_new and h_new[nt].shape[0] > 0:
                    h[nt] = norm_dict[nt](h_new[nt])
        return h

    def encode_snapshot(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict,
        edge_attr_dict: dict | None = None,
    ) -> torch.Tensor:
        return self.encode_snapshot_dict(x_dict, edge_index_dict, edge_attr_dict)["P"]

    def forward_sequence(
        self,
        h_p_seq: torch.Tensor,
        x_p_seq: torch.Tensor,
        dt_seq: torch.Tensor,
        active_seq: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_enc(dt_seq)
        gru_in = torch.cat([h_p_seq, x_p_seq, t_emb, active_seq], dim=-1)
        out, _ = self.gru(gru_in)
        return self.head(out).squeeze(-1)
