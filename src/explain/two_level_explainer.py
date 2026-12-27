"""Phase 4 Two-Level Explainability Module for frozen E-THGN (v2 locked).

Level 1 (Structural / Subgraph):
- Guaranteed fallback: Parameterized Hetero-PGExplainer (deep edge-scoring MLP conditioned
  on node embeddings per relation triple; fully inductive) + optional per-instance
  GNNExplainer-style mask optimization cross-check.
- Evaluated quantitatively via Fidelity+, Fidelity-, Characterization Score, Sparsity,
  and ALWAYS compared against equal-size random subgraphs.
  (HTGExplainer-style temporal edge embeddings can be plugged into `_score_edges` as an upgrade.)

Level 2 (Temporal / Feature):
- Causal temporal window occlusion (mask month t', measure Δŷ).
- Feature-group occlusion (report a shift as a trigger ONLY if occluding it changes score).
- Renders investigator-aligned SIU Audit Case Card (strictly triage signal, not proof).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData


def characterization_score(fid_plus: float, fid_minus: float, w_plus: float = 0.5) -> float:
    """Balanced faithfulness score (higher Fidelity+, lower Fidelity-)."""
    a = float(np.clip(fid_plus, 0.0, 1.0))
    b = float(np.clip(1.0 - max(0.0, fid_minus), 0.0, 1.0))
    if a + b <= 1e-12:
        return 0.0
    return float((a * b) / (w_plus * b + (1.0 - w_plus) * a))


class HeteroPGExplainer(nn.Module):
    """Inductive parameterized explainer assigning soft masks m(e) in (0, 1) per relation."""

    def __init__(self, edge_types: list[tuple[str, str, str]], emb_dim: int = 64, hidden: int = 32):
        super().__init__()
        self.edge_types = edge_types
        self.scorers = nn.ModuleDict(
            {
                "__".join(et): nn.Sequential(
                    nn.Linear(emb_dim * 2, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, 1),
                )
                for et in edge_types
            }
        )

    def predict_masks(
        self,
        h_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        temperature: float = 1.0,
    ) -> dict[tuple[str, str, str], torch.Tensor]:
        masks: dict[tuple[str, str, str], torch.Tensor] = {}
        for et, ei in edge_index_dict.items():
            key = "__".join(et)
            if key not in self.scorers or ei.numel() == 0:
                continue
            src_t, _, dst_t = et
            z = torch.cat([h_dict[src_t][ei[0]], h_dict[dst_t][ei[1]]], dim=-1)
            logits = self.scorers[key](z).squeeze(-1) / max(temperature, 1e-4)
            masks[et] = torch.sigmoid(logits)
        return masks


def mask_heterodata_edges(
    g: HeteroData,
    keep_masks: dict[tuple[str, str, str], torch.Tensor],
) -> HeteroData:
    """Return a shallow cloned HeteroData keeping only edges where boolean mask is True."""
    out = HeteroData()
    for nt in g.node_types:
        if "x" in g[nt]:
            out[nt].x = g[nt].x
        out[nt].num_nodes = g[nt].num_nodes
    for et in g.edge_types:
        ei = g[et].edge_index
        if et in keep_masks and ei.numel() > 0:
            m = keep_masks[et].bool()
            out[et].edge_index = ei[:, m]
        else:
            out[et].edge_index = ei
    return out


def topk_edge_masks(
    scores: dict[tuple[str, str, str], torch.Tensor],
    budget_edges: int = 25,
    random_baseline: bool = False,
    seed: int = 42,
) -> tuple[dict[tuple[str, str, str], torch.Tensor], float]:
    """Select top-`budget_edges` across all relations (or equal-size random subset).

    Returns (boolean_masks_dict, sparsity).
    """
    rng = np.random.default_rng(seed)
    flat_vals = []
    meta = []
    for et, sc in scores.items():
        if sc.numel() == 0:
            continue
        arr = rng.random(sc.numel()) if random_baseline else sc.detach().cpu().numpy()
        for idx, val in enumerate(arr):
            flat_vals.append(float(val))
            meta.append((et, idx))

    total = len(flat_vals)
    if total == 0:
        return {}, 1.0
    k = min(budget_edges, total)
    chosen_idx = set(np.argsort(-np.asarray(flat_vals))[:k].tolist())

    keep: dict[tuple[str, str, str], torch.Tensor] = {
        et: torch.zeros(sc.numel(), dtype=torch.bool, device=sc.device) for et, sc in scores.items()
    }
    for i in chosen_idx:
        et, idx = meta[i]
        keep[et][idx] = True
    sparsity = 1.0 - (k / float(total))
    return keep, float(sparsity)


@torch.no_grad()
def evaluate_subgraph_fidelity(
    model: nn.Module,
    graphs: list[HeteroData],
    x_p_seq: torch.Tensor,
    dt_seq: torch.Tensor,
    active_seq: torch.Tensor,
    provider_idx: int,
    target_t: int,
    edge_scores: dict[tuple[str, str, str], torch.Tensor],
    budget_edges: int = 25,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Fidelity+, Fidelity-, Characterization Score, Sparsity vs equal-size random subgraph."""
    model.eval()

    def _prob_at(g_override: HeteroData) -> float:
        gs = list(graphs)
        gs[target_t] = g_override
        h_seq = torch.stack([model.encode_snapshot(g.x_dict, g.edge_index_dict) for g in gs], dim=1)
        logits = model.forward_sequence(h_seq, x_p_seq, dt_seq, active_seq)
        return float(torch.sigmoid(logits[provider_idx, target_t]).item())

    p_orig = _prob_at(graphs[target_t])
    keep_exp, sparsity = topk_edge_masks(edge_scores, budget_edges=budget_edges, random_baseline=False, seed=seed)
    drop_exp = {et: ~m for et, m in keep_exp.items()}
    p_wo_exp = _prob_at(mask_heterodata_edges(graphs[target_t], drop_exp))
    p_only_exp = _prob_at(mask_heterodata_edges(graphs[target_t], keep_exp))

    keep_rnd, _ = topk_edge_masks(edge_scores, budget_edges=budget_edges, random_baseline=True, seed=seed)
    drop_rnd = {et: ~m for et, m in keep_rnd.items()}
    p_wo_rnd = _prob_at(mask_heterodata_edges(graphs[target_t], drop_rnd))
    p_only_rnd = _prob_at(mask_heterodata_edges(graphs[target_t], keep_rnd))

    fp, fm = p_orig - p_wo_exp, p_orig - p_only_exp
    rfp, rfm = p_orig - p_wo_rnd, p_orig - p_only_rnd
    return {
        "p_orig": p_orig,
        "fidelity_plus": fp,
        "fidelity_minus": fm,
        "char_score": characterization_score(fp, fm),
        "sparsity": sparsity,
        "random_fidelity_plus": rfp,
        "random_fidelity_minus": rfm,
        "random_char_score": characterization_score(rfp, rfm),
    }


@torch.no_grad()
def causal_window_occlusion(
    model: nn.Module,
    h_p_seq: torch.Tensor,
    x_p_seq: torch.Tensor,
    dt_seq: torch.Tensor,
    active_seq: torch.Tensor,
    provider_idx: int,
    target_t: int,
) -> list[dict[str, float]]:
    """Occlude each month t' <= target_t and report probability drop Δŷ(t')."""
    model.eval()
    base = float(torch.sigmoid(model.forward_sequence(h_p_seq, x_p_seq, dt_seq, active_seq)[provider_idx, target_t]).item())
    drops = []
    for t_occ in range(target_t + 1):
        h_mod = h_p_seq.clone()
        x_mod = x_p_seq.clone()
        a_mod = active_seq.clone()
        h_mod[provider_idx, t_occ, :] = 0.0
        x_mod[provider_idx, t_occ, :] = 0.0
        a_mod[provider_idx, t_occ, :] = 0.0
        p_occ = float(torch.sigmoid(model.forward_sequence(h_mod, x_mod, dt_seq, a_mod)[provider_idx, target_t]).item())
        drops.append({"month_idx": int(t_occ), "delta_prob": float(base - p_occ), "p_occluded": p_occ})
    return sorted(drops, key=lambda d: -d["delta_prob"])


@torch.no_grad()
def feature_group_occlusion(
    model: nn.Module,
    h_p_seq: torch.Tensor,
    x_p_seq: torch.Tensor,
    dt_seq: torch.Tensor,
    active_seq: torch.Tensor,
    provider_idx: int,
    target_t: int,
    feature_groups: dict[str, list[int]],
    min_delta: float = 0.01,
) -> list[dict[str, Any]]:
    """Occlude named feature groups on provider trajectory; flag triggers ONLY if |Δŷ| >= min_delta."""
    model.eval()
    base = float(torch.sigmoid(model.forward_sequence(h_p_seq, x_p_seq, dt_seq, active_seq)[provider_idx, target_t]).item())
    out = []
    for gname, cols in feature_groups.items():
        if not cols:
            continue
        x_mod = x_p_seq.clone()
        x_mod[provider_idx, : target_t + 1, cols] = 0.0
        p_occ = float(torch.sigmoid(model.forward_sequence(h_p_seq, x_mod, dt_seq, active_seq)[provider_idx, target_t]).item())
        delta = float(base - p_occ)
        out.append({"group": gname, "delta_prob": delta, "is_verified_trigger": abs(delta) >= min_delta})
    return sorted(out, key=lambda d: -abs(d["delta_prob"]))


def render_siu_case_card(
    provider_id: str,
    cutoff_label: str,
    risk_score: float,
    peer_percentile: float,
    fidelity: dict[str, float],
    top_windows: list[dict[str, float]],
    verified_triggers: list[dict[str, Any]],
    implicated_entities: dict[str, list[str]],
) -> dict[str, Any]:
    """Structured SIU Audit Case Card (human-in-the-loop triage only — NOT proof of fraud)."""
    return {
        "provider_id": provider_id,
        "evaluation_cutoff": cutoff_label,
        "calibrated_risk_score": round(float(risk_score), 4),
        "peer_percentile": round(float(peer_percentile), 2),
        "structural_fidelity": {k: round(float(v), 4) for k, v in fidelity.items()},
        "top_trigger_windows": top_windows[:3],
        "verified_feature_triggers": [t for t in verified_triggers if t.get("is_verified_trigger")],
        "implicated_entities": implicated_entities,
        "disclaimer": (
            "Synthetic/public benchmark triage signal for human Special Investigation Unit (SIU) review only. "
            "Model attributions describe statistical sensitivity, not causation, collusion, or legal findings."
        ),
    }
