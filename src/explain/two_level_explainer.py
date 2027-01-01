"""Phase 4 Two-Level Explainability Module for frozen Edge-Aware E-THGN (v2 locked).

Fixes vs v1:
- Adds `train_hetero_pg_explainer()` (real faithfulness + sparsity + entropy training loop).
- `mask_heterodata_edges()` preserves `edge_attr` AND masks forward/reverse edges symmetrically.
- `topk_edge_masks()` budgets canonical undirected link pairs (so one link does not consume 2 slots).
- `evaluate_subgraph_fidelity()` passes `edge_attr_dict`, supports `mask_all_snapshots=True`
  (avoids prior-month GRU bypass), and supports `baseline_x_p` diagnostic reporting.
- `causal_window_occlusion()` and `feature_group_occlusion()` accept a train-fold peer-median
  `baseline_x_p` (and `feature_group_occlusion` can optionally re-encode `P.x` so `h_p_seq`
  never leaks occluded features!).
- Adds pure-PyTorch `integrated_gradients_tabular()` and `eval_edge_recovery()` (P/R/IoU vs ground truth).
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


def _canonical_rev_type(et: tuple[str, str, str]) -> tuple[str, str, str]:
    src, rel, dst = et
    if rel.startswith("rev_"):
        return (dst, rel[4:], src)
    return (dst, f"rev_{rel}", src)


def _extract_ea_dict(g: HeteroData) -> dict[tuple[str, str, str], torch.Tensor]:
    return {et: g[et].edge_attr for et in g.edge_types if "edge_attr" in g[et]}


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
    symmetric: bool = True,
) -> HeteroData:
    """Return a shallow cloned HeteroData preserving `edge_attr` and optional symmetric rev-edge masking."""
    eff_masks = dict(keep_masks)
    if symmetric:
        for et, m in list(keep_masks.items()):
            rev_et = _canonical_rev_type(et)
            if rev_et in g.edge_types and rev_et not in eff_masks:
                if g[rev_et].edge_index.shape[1] == m.shape[0]:
                    eff_masks[rev_et] = m

    out = HeteroData()
    for nt in g.node_types:
        if "x" in g[nt]:
            out[nt].x = g[nt].x
        out[nt].num_nodes = g[nt].num_nodes
    for et in g.edge_types:
        ei = g[et].edge_index
        has_ea = "edge_attr" in g[et]
        if et in eff_masks and ei.numel() > 0:
            m = eff_masks[et].bool()
            out[et].edge_index = ei[:, m]
            if has_ea:
                out[et].edge_attr = g[et].edge_attr[m]
        else:
            out[et].edge_index = ei
            if has_ea:
                out[et].edge_attr = g[et].edge_attr
    return out


def topk_edge_masks(
    scores: dict[tuple[str, str, str], torch.Tensor],
    budget_edges: int = 25,
    random_baseline: bool = False,
    seed: int = 42,
) -> tuple[dict[tuple[str, str, str], torch.Tensor], float]:
    """Select top-`budget_edges` canonical (undirected-paired) links across relations.

    A forward relation `et` and its paired `rev_et` share one budget slot and identical mask.
    """
    rng = np.random.default_rng(seed)
    canon_items: list[tuple[tuple[str, str, str], int, float]] = []
    seen_et: set[tuple[str, str, str]] = set()
    pair_map: dict[tuple[str, str, str], tuple[str, str, str]] = {}

    for et, sc in scores.items():
        if sc.numel() == 0 or et in seen_et:
            continue
        rev_et = _canonical_rev_type(et)
        has_pair = rev_et in scores and scores[rev_et].shape == sc.shape
        seen_et.add(et)
        if has_pair:
            seen_et.add(rev_et)
            pair_map[et] = rev_et
            avg_sc = 0.5 * (sc.detach().cpu().numpy() + scores[rev_et].detach().cpu().numpy())
        else:
            avg_sc = sc.detach().cpu().numpy()
        arr = rng.random(len(avg_sc)) if random_baseline else avg_sc
        for idx, val in enumerate(arr):
            canon_items.append((et, idx, float(val)))

    total = len(canon_items)
    if total == 0:
        return {}, 1.0
    k = min(budget_edges, total)
    chosen = set(np.argsort(-np.asarray([x[2] for x in canon_items]))[:k].tolist())

    keep: dict[tuple[str, str, str], torch.Tensor] = {
        et: torch.zeros(sc.numel(), dtype=torch.bool, device=sc.device) for et, sc in scores.items()
    }
    for i in chosen:
        et, idx, _ = canon_items[i]
        keep[et][idx] = True
        if et in pair_map:
            keep[pair_map[et]][idx] = True
    sparsity = 1.0 - (k / float(total))
    return keep, float(sparsity)


def train_hetero_pg_explainer(
    model: nn.Module,
    explainer: HeteroPGExplainer,
    graph: HeteroData,
    x_p_seq: torch.Tensor,
    dt_seq: torch.Tensor,
    active_seq: torch.Tensor,
    target_t: int,
    target_providers: torch.Tensor,
    epochs: int = 30,
    lr: float = 5e-3,
    lambda_size: float = 0.05,
    lambda_ent: float = 0.05,
    temperature: float = 1.0,
) -> list[float]:
    """Train inductive `HeteroPGExplainer` against frozen `E-THGN` predictions.

    Optimizes faithfulness (soft-masked edge attributes + full-prediction matching),
    size sparsity, and binary mask entropy so masks converge to crisp explanatory subgraphs.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    explainer.train()
    opt = torch.optim.Adam(explainer.parameters(), lr=lr)

    ea_orig = _extract_ea_dict(graph)
    with torch.no_grad():
        h_dict_orig = model.encode_snapshot_dict(graph.x_dict, graph.edge_index_dict, ea_orig)
        h_p_orig = h_dict_orig["P"]
        t_len = x_p_seq.shape[1]
        h_seq_base = h_p_orig.unsqueeze(1).expand(-1, t_len, -1).clone()
        logits_orig = model.forward_sequence(h_seq_base, x_p_seq, dt_seq, active_seq)[target_providers, target_t]
        probs_orig = torch.sigmoid(logits_orig).detach()

    losses: list[float] = []
    for _ in range(epochs):
        opt.zero_grad()
        masks = explainer.predict_masks(
            {k: v.detach() for k, v in h_dict_orig.items()}, graph.edge_index_dict, temperature=temperature
        )
        # Soft-gate edge_attr for differentiable gradient flow into edge scorer MLPs
        ea_soft = {}
        reg_size = []
        reg_ent = []
        for et, m in masks.items():
            reg_size.append(m.mean())
            mc = m.clamp(1e-5, 1.0 - 1e-5)
            reg_ent.append(-(mc * torch.log(mc) + (1.0 - mc) * torch.log(1.0 - mc)).mean())
            if et in ea_orig:
                ea_soft[et] = ea_orig[et] * m.unsqueeze(-1)
        h_masked = model.encode_snapshot(graph.x_dict, graph.edge_index_dict, ea_soft)
        h_seq_m = h_seq_base.clone()
        h_seq_m[:, target_t, :] = h_masked
        logits_m = model.forward_sequence(h_seq_m, x_p_seq, dt_seq, active_seq)[target_providers, target_t]
        faith = F.binary_cross_entropy_with_logits(logits_m, probs_orig)
        l_sz = torch.stack(reg_size).mean() if reg_size else torch.tensor(0.0, device=logits_m.device)
        l_en = torch.stack(reg_ent).mean() if reg_ent else torch.tensor(0.0, device=logits_m.device)
        loss = faith + lambda_size * l_sz + lambda_ent * l_en
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return losses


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
    mask_all_snapshots: bool = False,
    baseline_x_p: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute Fidelity+, Fidelity-, Characterization Score, Sparsity vs equal-size random subgraph.

    Preserves `edge_attr` during masking and supports optional `mask_all_snapshots=True`
    plus `baseline_x_p` (peer-median baseline) to audit GRU/tabular bypass effects.
    """
    model.eval()
    x_eval = x_p_seq if baseline_x_p is None else baseline_x_p.expand_as(x_p_seq)

    def _prob_for(gs_use: list[HeteroData]) -> float:
        h_seq = torch.stack(
            [model.encode_snapshot(g.x_dict, g.edge_index_dict, _extract_ea_dict(g)) for g in gs_use], dim=1
        )
        logits = model.forward_sequence(h_seq, x_eval, dt_seq, active_seq)
        return float(torch.sigmoid(logits[provider_idx, target_t]).item())

    def _apply(mask_dict: dict[tuple[str, str, str], torch.Tensor]) -> list[HeteroData]:
        gs = list(graphs)
        if mask_all_snapshots:
            for ti in range(target_t + 1):
                if ti == target_t:
                    gs[ti] = mask_heterodata_edges(graphs[ti], mask_dict, symmetric=True)
                else:
                    # Drop edges across prior snapshots matching the same type budget shape
                    empty_m = {et: torch.zeros(graphs[ti][et].edge_index.shape[1], dtype=torch.bool, device=graphs[ti][et].edge_index.device) for et in graphs[ti].edge_types}
                    gs[ti] = mask_heterodata_edges(graphs[ti], empty_m, symmetric=True)
        else:
            gs[target_t] = mask_heterodata_edges(graphs[target_t], mask_dict, symmetric=True)
        return gs

    p_orig = _prob_for(graphs)
    keep_exp, sparsity = topk_edge_masks(edge_scores, budget_edges=budget_edges, random_baseline=False, seed=seed)
    drop_exp = {et: ~m for et, m in keep_exp.items()}
    p_wo_exp = _prob_for(_apply(drop_exp))
    p_only_exp = _prob_for(_apply(keep_exp))

    keep_rnd, _ = topk_edge_masks(edge_scores, budget_edges=budget_edges, random_baseline=True, seed=seed)
    drop_rnd = {et: ~m for et, m in keep_rnd.items()}
    p_wo_rnd = _prob_for(_apply(drop_rnd))
    p_only_rnd = _prob_for(_apply(keep_rnd))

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
    baseline_x_p: torch.Tensor | None = None,
    baseline_h_p: torch.Tensor | None = None,
) -> list[dict[str, float]]:
    """Occlude each month t' <= target_t using peer-median baseline (train-fold) and report Δŷ(t')."""
    model.eval()
    base = float(torch.sigmoid(model.forward_sequence(h_p_seq, x_p_seq, dt_seq, active_seq)[provider_idx, target_t]).item())
    bx = baseline_x_p.to(x_p_seq.device) if baseline_x_p is not None else torch.zeros_like(x_p_seq[provider_idx, 0])
    bh = baseline_h_p.to(h_p_seq.device) if baseline_h_p is not None else torch.zeros_like(h_p_seq[provider_idx, 0])
    drops = []
    for t_occ in range(target_t + 1):
        h_mod = h_p_seq.clone()
        x_mod = x_p_seq.clone()
        a_mod = active_seq.clone()
        h_mod[provider_idx, t_occ, :] = bh.squeeze()
        x_mod[provider_idx, t_occ, :] = bx.squeeze()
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
    baseline_x_p: torch.Tensor | None = None,
    graphs: list[HeteroData] | None = None,
) -> list[dict[str, Any]]:
    """Occlude named feature groups on provider trajectory using peer-median baseline.

    When `graphs` is provided, also replaces the matching columns in `g['P'].x` and re-encodes
    so `h_p_seq` cannot bypass the feature-group occlusion!
    """
    model.eval()
    bx = baseline_x_p.to(x_p_seq.device).squeeze() if baseline_x_p is not None else torch.zeros_like(x_p_seq[provider_idx, 0])
    base = float(torch.sigmoid(model.forward_sequence(h_p_seq, x_p_seq, dt_seq, active_seq)[provider_idx, target_t]).item())
    out = []
    for gname, cols in feature_groups.items():
        if not cols:
            continue
        x_mod = x_p_seq.clone()
        x_mod[provider_idx, : target_t + 1, cols] = bx[cols].unsqueeze(0)
        if graphs is not None:
            h_mod = h_p_seq.clone()
            for ti in range(target_t + 1):
                g_mod = graphs[ti].clone()
                px = g_mod["P"].x.clone()
                px[provider_idx, cols] = bx[cols]
                g_mod["P"].x = px
                h_mod[:, ti, :] = model.encode_snapshot(g_mod.x_dict, g_mod.edge_index_dict, _extract_ea_dict(g_mod))
        else:
            h_mod = h_p_seq
        p_occ = float(torch.sigmoid(model.forward_sequence(h_mod, x_mod, dt_seq, active_seq)[provider_idx, target_t]).item())
        delta = float(base - p_occ)
        out.append({"group": gname, "delta_prob": delta, "is_verified_trigger": abs(delta) >= min_delta})
    return sorted(out, key=lambda d: -abs(d["delta_prob"]))


def integrated_gradients_tabular(
    model: nn.Module,
    h_p_seq: torch.Tensor,
    x_p_seq: torch.Tensor,
    dt_seq: torch.Tensor,
    active_seq: torch.Tensor,
    provider_idx: int,
    target_t: int,
    baseline_x_p: torch.Tensor | None = None,
    steps: int = 24,
) -> np.ndarray:
    """Pure-PyTorch Integrated Gradients attribution on provider trajectory `x_p_seq`."""
    model.eval()
    x_orig = x_p_seq[provider_idx, : target_t + 1, :].detach()
    bx = (
        baseline_x_p.to(x_p_seq.device).squeeze().unsqueeze(0).expand_as(x_orig)
        if baseline_x_p is not None
        else torch.zeros_like(x_orig)
    )
    diff = x_orig - bx
    grad_sum = torch.zeros_like(x_orig)
    for k in range(1, steps + 1):
        alpha = float(k) / float(steps)
        x_step = x_p_seq.clone().detach()
        x_interp = (bx + alpha * diff).detach().requires_grad_(True)
        x_step[provider_idx, : target_t + 1, :] = x_interp
        logit = model.forward_sequence(h_p_seq.detach(), x_step, dt_seq.detach(), active_seq.detach())[provider_idx, target_t]
        prob = torch.sigmoid(logit)
        grad = torch.autograd.grad(prob, x_interp, retain_graph=False)[0]
        grad_sum = grad_sum + grad.detach()
    ig = diff * (grad_sum / float(steps))
    return ig.cpu().numpy()


def eval_edge_recovery(
    predicted_links: set[tuple[str, str, str]],
    gt_ring_edges: list[dict[str, str]] | set[tuple[str, str, str]],
) -> dict[str, float]:
    """Compute edge-level Precision, Recall, F1, and IoU against motif ground-truth links.

    Links are represented as `(Provider, EntityType, EntityID)` tuples.
    """
    if isinstance(gt_ring_edges, list):
        gt = {(r["Provider"], r["EntityType"], r["EntityID"]) for r in gt_ring_edges}
    else:
        gt = set(gt_ring_edges)
    pred = set(predicted_links)
    tp = len(pred & gt)
    union = len(pred | gt)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gt) if gt else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    iou = tp / union if union > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "iou": float(iou), "tp": float(tp), "n_pred": float(len(pred)), "n_gt": float(len(gt))}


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
