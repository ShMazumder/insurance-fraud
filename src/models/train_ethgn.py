"""Phase 3 Trainer: Primary P1 (E-THGN: 2L Edge-Aware HGT + GRU) + Core Ablations.

Fixes vs v1:
- Passes `edge_attr_dict` directly into `EdgeAwareHGTLayer` (true edge conditioning).
- Uses strictly causal per-snapshot `vocabs[t]` and `scalers[t]` (zero future leakage).
- Reads `spatial_window_months`, `rare_code_min_freq`, `max_code_hub_percentile`, and eval
  settings directly from `configs/base.yaml` (no silent `W=1` drift!).
- Uses Platt scaling (`a*z + b`) per horizon (corrects Focal-Loss base-rate shift).
- Uses non-deprecated `torch.amp.GradScaler("cuda")`, NaN-safe checkpointing,
  alert flip rate, DeLong ROC test, per-seed AP mean/std, `thresholds_json`, and provenance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.data.preprocess import apply_visibility_regime
from src.data.splits import load_splits
from src.data.temporal_snapshots import build_monthly_bundle
from src.eval.metrics import (
    apply_platt_scaling,
    compute_alert_flip_rate,
    compute_auec,
    compute_classification_metrics,
    compute_earliness_and_delay,
    delong_roc_test,
    fit_platt_scaling,
    get_run_provenance,
    paired_bootstrap_ap_diff,
    select_best_f1_threshold,
    threshold_at_target_fpr,
)
from src.models.ethgn import ETHGN


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def run_ethgn_experiment(
    run_name: str,
    claims: pd.DataFrame,
    bene: pd.DataFrame,
    labels: pd.DataFrame,
    splits: dict[str, Any],
    horizons_months: list[int],
    seeds: list[int],
    regime: str = "A",
    include_phy: bool = True,
    include_bene: bool = True,
    include_codes: bool = True,
    include_bene_attributes: bool = True,
    include_shortcuts: bool = True,
    use_gru: bool = True,
    loss_type: str = "focal",
    epochs: int = 45,
    lr: float = 1.5e-3,
    hidden_dim: int = 64,
    gru_dim: int = 64,
    spatial_window_months: int = 3,
    rare_code_min_freq: int = 5,
    max_code_hub_percentile: float = 99.0,
    k_pcts: tuple[float, ...] = (0.01, 0.05, 0.10),
    k_abs: tuple[int, ...] = (25, 50),
    ece_bins: int = 10,
    target_fpr: float = 0.05,
    consecutive_alert: int = 2,
    bootstrap_resamples: int = 10000,
    config_snapshot: dict | None = None,
    out_dir: Path = Path("artifacts"),
    save_checkpoints: bool = False,
    device_str: str | None = None,
    use_amp: bool = True,
    use_grad_checkpoint: bool = True,
    pin_on_gpu: bool = True,
) -> dict[str, Any]:
    out_json = out_dir / f"{run_name}.json"
    if out_json.exists():
        print(f"SKIP [{run_name}] — already completed ({out_json})", flush=True)
        return json.loads(out_json.read_text())

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(
        f"START [{run_name}] device={device} W={spatial_window_months}m amp={amp_enabled} "
        f"grad_ckpt={use_grad_checkpoint} hidden={hidden_dim} epochs={epochs} seeds={len(seeds)}",
        flush=True,
    )
    providers = labels["Provider"].astype(str).tolist()
    p_map = {p: i for i, p in enumerate(providers)}
    y_all = labels["y"].to_numpy(dtype=np.float32)
    N_p = len(providers)

    oof_dir = out_dir / "oof"
    ckpt_dir = out_dir / "checkpoints" / run_name
    oof_dir.mkdir(parents=True, exist_ok=True)
    if save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    oof_h = {h: np.zeros((len(seeds), N_p), dtype=np.float64) for h in horizons_months}
    val_f1_thrs = {h: [] for h in horizons_months}
    val_fpr_thrs = []
    traj_sum: np.ndarray | None = None
    traj_cnt = np.zeros(N_p, dtype=np.float64)
    t0_global = np.full(N_p, -1, dtype=np.int64)
    T_global = 0

    for fold_obj in splits["folds"]:
        f_id = fold_obj["fold"]
        tr_p, va_p, te_p = fold_obj["train"], fold_obj["val"], fold_obj["test"]
        tr_idx = np.array([p_map[p] for p in tr_p])
        va_idx = np.array([p_map[p] for p in va_p])
        te_idx = np.array([p_map[p] for p in te_p])

        b_tr, vocabs, scalers = build_monthly_bundle(
            claims, bene, providers, tr_p, tr_p,
            regime=regime, spatial_window_months=spatial_window_months,
            include_bene_attributes=include_bene_attributes, include_phy=include_phy,
            include_bene=include_bene, include_codes=include_codes, include_shortcuts=include_shortcuts,
            rare_code_min_freq=rare_code_min_freq, max_code_hub_percentile=max_code_hub_percentile,
        )
        b_va, _, _ = build_monthly_bundle(
            claims, bene, providers, tr_p, tr_p + va_p,
            regime=regime, spatial_window_months=spatial_window_months,
            include_bene_attributes=include_bene_attributes, include_phy=include_phy,
            include_bene=include_bene, include_codes=include_codes, include_shortcuts=include_shortcuts,
            vocabs=vocabs, scalers=scalers,
            rare_code_min_freq=rare_code_min_freq, max_code_hub_percentile=max_code_hub_percentile,
        )
        b_te, _, _ = build_monthly_bundle(
            claims, bene, providers, tr_p, providers,
            regime=regime, spatial_window_months=spatial_window_months,
            include_bene_attributes=include_bene_attributes, include_phy=include_phy,
            include_bene=include_bene, include_codes=include_codes, include_shortcuts=include_shortcuts,
            vocabs=vocabs, scalers=scalers,
            rare_code_min_freq=rare_code_min_freq, max_code_hub_percentile=max_code_hub_percentile,
        )
        T = len(b_tr.months)
        T_global = T
        if traj_sum is None:
            traj_sum = np.zeros((N_p, T), dtype=np.float64)
        t0_global[te_idx] = b_te.t0_month_idx[te_idx]

        if pin_on_gpu and device.type == "cuda":
            tr_graphs = [g.to(device) for g in b_tr.graphs]
            va_graphs = [g.to(device) for g in b_va.graphs]
            te_graphs = [g.to(device) for g in b_te.graphs]
        else:
            tr_graphs = b_tr.graphs
            va_graphs = b_va.graphs
            te_graphs = b_te.graphs
        x_tr_t, dt_tr_t, act_tr_t = b_tr.x_p_seq.to(device), b_tr.dt_seq.to(device), b_tr.active_seq.to(device)
        x_va_t, dt_va_t, act_va_t = b_va.x_p_seq.to(device), b_va.dt_seq.to(device), b_va.active_seq.to(device)
        x_te_t, dt_te_t, act_te_t = b_te.x_p_seq.to(device), b_te.dt_seq.to(device), b_te.active_seq.to(device)
        y_t = torch.tensor(y_all, dtype=torch.float32, device=device)
        tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)

        pos_w = float((y_all[tr_idx] == 0).sum()) / max(float((y_all[tr_idx] == 1).sum()), 1.0)
        ms_va = b_va.months_since_t0
        ms_te = b_te.months_since_t0
        h3_va_t = _horizon_step_indices(ms_va, va_idx, 3, T)

        for s_i, seed in enumerate(seeds):
            _set_seed(seed)
            t_run = time.time()
            model = ETHGN(
                metadata=b_tr.metadata,
                node_in_dims=b_tr.node_in_dims,
                prov_tab_dim=b_tr.prov_tab_dim,
                edge_attr_dims=b_tr.edge_attr_dims,
                hidden_dim=hidden_dim,
                gru_dim=gru_dim,
                num_layers=2,
                num_heads=4,
            ).to(device)
            static_head = torch.nn.Linear(hidden_dim + b_tr.prov_tab_dim, 1).to(device) if not use_gru else None
            params = list(model.parameters()) + (list(static_head.parameters()) if static_head is not None else [])
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
            scaler_amp = torch.amp.GradScaler("cuda", enabled=amp_enabled)

            def _encode_one_graph(g_obj):
                g_gpu = g_obj if (pin_on_gpu and device.type == "cuda") else g_obj.to(device, non_blocking=False)
                x_d = g_gpu.x_dict
                ei_d = g_gpu.edge_index_dict
                ea_d = {et: g_gpu[et].edge_attr for et in g_gpu.edge_types if "edge_attr" in g_gpu[et]}
                if use_grad_checkpoint and model.training:
                    nt_keys = list(x_d.keys())
                    et_keys = list(ei_d.keys())
                    ea_keys = list(ea_d.keys())
                    tensors = [x_d[k] for k in nt_keys] + [ei_d[k] for k in et_keys] + [ea_d[k] for k in ea_keys]

                    def _fn(*args):
                        i0 = len(nt_keys)
                        i1 = i0 + len(et_keys)
                        xd = {k: args[i] for i, k in enumerate(nt_keys)}
                        eid = {k: args[i0 + j] for j, k in enumerate(et_keys)}
                        ead = {k: args[i1 + m] for m, k in enumerate(ea_keys)}
                        return model.encode_snapshot(xd, eid, ead)

                    return grad_checkpoint(_fn, *tensors, use_reentrant=False)
                return model.encode_snapshot(x_d, ei_d, ea_d)

            def _forward_logits(graphs_seq, x_s, dt_s, act_s):
                h_seq = torch.stack([_encode_one_graph(g_obj) for g_obj in graphs_seq], dim=1)
                if use_gru:
                    return model.forward_sequence(h_seq, x_s, dt_s, act_s)
                return static_head(torch.cat([h_seq, x_s], dim=-1)).squeeze(-1)

            best_ap, best_state, best_sh = -1.0, None, None
            mask_tr = torch.tensor(b_tr.months_since_t0[tr_idx] >= 0, dtype=torch.float32, device=device)
            tgt = y_t[tr_idx].unsqueeze(1).expand(-1, T)
            for ep in range(epochs):
                model.train()
                if static_head is not None:
                    static_head.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    logits_seq = _forward_logits(tr_graphs, x_tr_t, dt_tr_t, act_tr_t)
                    if loss_type == "focal":
                        bce = F.binary_cross_entropy_with_logits(logits_seq[tr_idx_t], tgt, reduction="none")
                        p = torch.sigmoid(logits_seq[tr_idx_t])
                        pt = torch.where(tgt == 1, p, 1.0 - p)
                        alpha = torch.where(tgt == 1, 0.75, 0.25)
                        per_elem = alpha * ((1.0 - pt) ** 2.0) * bce * mask_tr
                        loss = per_elem.sum() / mask_tr.sum().clamp(min=1.0)
                    else:
                        bce = F.binary_cross_entropy_with_logits(
                            logits_seq[tr_idx_t], tgt, pos_weight=torch.tensor(pos_w, device=device), reduction="none"
                        )
                        loss = (bce * mask_tr).sum() / mask_tr.sum().clamp(min=1.0)
                if torch.isfinite(loss):
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    scaler_amp.step(opt)
                    scaler_amp.update()

                if (ep + 1) % 5 == 0 or ep == epochs - 1:
                    model.eval()
                    if static_head is not None:
                        static_head.eval()
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                        lv = _forward_logits(va_graphs, x_va_t, dt_va_t, act_va_t).float().cpu().numpy()
                    scores_va = lv[va_idx, h3_va_t]
                    if np.isfinite(scores_va).all():
                        ap = float(average_precision_score(y_all[va_idx], scores_va))
                        if ap > best_ap:
                            best_ap = ap
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            best_sh = {k: v.detach().cpu().clone() for k, v in static_head.state_dict().items()} if static_head else None

            if best_state is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            if static_head is not None and best_sh is not None:
                static_head.load_state_dict({k: v.to(device) for k, v in best_sh.items()})
            if save_checkpoints and s_i == 0 and best_state is not None:
                torch.save(
                    {
                        "model": best_state,
                        "metadata": b_tr.metadata,
                        "node_in_dims": b_tr.node_in_dims,
                        "edge_attr_dims": b_tr.edge_attr_dims,
                        "prov_tab_dim": b_tr.prov_tab_dim,
                    },
                    ckpt_dir / f"fold{f_id}_seed{seed}.pt",
                )

            model.eval()
            if static_head is not None:
                static_head.eval()
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                lv_all = _forward_logits(va_graphs, x_va_t, dt_va_t, act_va_t).float().cpu().numpy()
                lt_all = _forward_logits(te_graphs, x_te_t, dt_te_t, act_te_t).float().cpu().numpy()

            # Per-snapshot Platt calibration for trajectory early-alert metrics
            probs_te_traj = np.zeros((len(te_idx), T), dtype=np.float64)
            for t_i in range(T):
                va_seen = va_idx[ms_va[va_idx, t_i] >= 0]
                if len(va_seen) >= 10 and len(np.unique(y_all[va_seen])) >= 2:
                    platt_t = fit_platt_scaling(lv_all[va_seen, t_i], y_all[va_seen], is_logit=True)
                else:
                    platt_t = fit_platt_scaling(lv_all[va_idx, h3_va_t], y_all[va_idx], is_logit=True)
                probs_te_traj[:, t_i] = apply_platt_scaling(lt_all[te_idx, t_i], platt_t, is_logit=True)
            traj_sum[te_idx] += probs_te_traj
            traj_cnt[te_idx] += 1.0

            platt_h3 = fit_platt_scaling(lv_all[va_idx, h3_va_t], y_all[va_idx], is_logit=True)
            probs_va_h3 = apply_platt_scaling(lv_all[va_idx, h3_va_t], platt_h3, is_logit=True)
            val_fpr_thrs.append(threshold_at_target_fpr(y_all[va_idx], probs_va_h3, target_fpr=target_fpr))

            for h in horizons_months:
                va_t = _horizon_step_indices(ms_va, va_idx, h, T)
                te_t = _horizon_step_indices(ms_te, te_idx, h, T)
                platt_h = fit_platt_scaling(lv_all[va_idx, va_t], y_all[va_idx], is_logit=True)
                pv = apply_platt_scaling(lv_all[va_idx, va_t], platt_h, is_logit=True)
                pt = apply_platt_scaling(lt_all[te_idx, te_t], platt_h, is_logit=True)
                oof_h[h][s_i, te_idx] = pt
                val_f1_thrs[h].append(select_best_f1_threshold(y_all[va_idx], pv))

            vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            print(
                f"[{run_name}] fold={f_id} seed={seed} ({s_i+1}/{len(seeds)}) "
                f"best_val_AP@3m={best_ap:.4f} | run={time.time()-t_run:.1f}s | "
                f"elapsed={time.time()-t_start:.1f}s | peak_vram={vram_gb:.2f}GB",
                flush=True,
            )

        del b_tr, b_va, b_te, tr_graphs, va_graphs, te_graphs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    seed_avg_h = {h: oof_h[h].mean(axis=0) for h in horizons_months}
    med_thrs = {h: float(np.median(val_f1_thrs[h])) for h in horizons_months}
    traj_avg = traj_sum / np.maximum(traj_cnt[:, None], 1.0)
    np.savez_compressed(
        oof_dir / f"{run_name}.npz",
        providers=np.array(providers),
        y=y_all.astype(int),
        t0_month_idx=t0_global,
        traj=traj_avg,
        thresholds_json=json.dumps({str(h): med_thrs[h] for h in horizons_months}),
        **{f"h{h}m": seed_avg_h[h] for h in horizons_months},
        **{f"h{h}m_seeds": oof_h[h] for h in horizons_months},
    )

    claims_r = apply_visibility_regime(claims, regime)
    metrics_by_h: dict[str, Any] = {}
    for h in horizons_months:
        t0_all = claims_r.groupby("Provider", observed=True)["vis_dt"].transform("min")
        c_tab = claims_r[claims_r["vis_dt"] <= t0_all + pd.Timedelta(days=int(h * 30))]
        reimb_map = c_tab.groupby("Provider", observed=True)["reimb_amt"].sum().to_dict()
        reimb_totals = np.array([float(reimb_map.get(p, 0.0)) for p in providers], dtype=np.float64)
        met = compute_classification_metrics(
            y_all, seed_avg_h[h], threshold=med_thrs[h],
            k_pcts=k_pcts, k_abs=k_abs, reimb_totals=reimb_totals, ece_bins=ece_bins,
        )
        seed_aps = [float(average_precision_score(y_all, oof_h[h][si])) for si in range(len(seeds))]
        met["seed_ap_mean"] = float(np.mean(seed_aps))
        met["seed_ap_std"] = float(np.std(seed_aps, ddof=0))
        metrics_by_h[str(h)] = met

    auec = compute_auec(horizons_months, [metrics_by_h[str(h)]["pr_auc"] for h in horizons_months])

    score_series = {providers[i]: [(t, float(traj_avg[i, t])) for t in range(max(0, int(t0_global[i])), T_global)] for i in range(N_p)}
    y_map = {providers[i]: int(y_all[i]) for i in range(N_p)}
    t0_map = {providers[i]: int(max(0, t0_global[i])) for i in range(N_p)}
    fpr_thr = float(np.median(val_fpr_thrs))
    earliness_r2 = compute_earliness_and_delay(score_series, y_map, t0_map, T_global - 1, fpr_thr, consecutive=consecutive_alert)
    earliness_r1 = compute_earliness_and_delay(score_series, y_map, t0_map, T_global - 1, fpr_thr, consecutive=1)
    flip_rate = compute_alert_flip_rate(traj_avg, t0_global, fpr_thr)

    primary_cmp: dict[str, Any] = {}
    b_oof = oof_dir / f"tabular_regime_{regime}_h3m.npz"
    if b_oof.exists() and 3 in seed_avg_h:
        bd = np.load(b_oof, allow_pickle=True)
        assert (bd["providers"] == np.array(providers)).all(), "Provider order mismatch!"
        primary_cmp["P1_vs_B2plus_3m"] = paired_bootstrap_ap_diff(
            y_all, seed_avg_h[3], bd["B2plus_XGB_Graph"], n_resamples=bootstrap_resamples, seed=42
        )
        primary_cmp["P1_vs_B2plus_3m_delong"] = delong_roc_test(y_all, seed_avg_h[3], bd["B2plus_XGB_Graph"])
        primary_cmp["P1_vs_B1_LR_3m"] = paired_bootstrap_ap_diff(
            y_all, seed_avg_h[3], bd["B1_LogReg"], n_resamples=bootstrap_resamples, seed=42
        )
        primary_cmp["P1_vs_B2_LGBM_3m"] = paired_bootstrap_ap_diff(
            y_all, seed_avg_h[3], bd["B2_LGBM"], n_resamples=bootstrap_resamples, seed=42
        )

    result = {
        "run_name": run_name,
        "regime": regime,
        "flags": {
            "include_phy": include_phy,
            "include_bene": include_bene,
            "include_codes": include_codes,
            "include_bene_attributes": include_bene_attributes,
            "include_shortcuts": include_shortcuts,
            "use_gru": use_gru,
            "loss_type": loss_type,
            "edge_aware": True,
            "spatial_window_months": spatial_window_months,
            "calibration": "platt_scaling_per_snapshot",
        },
        "seeds": seeds,
        "epochs": epochs,
        "lr": lr,
        "hidden_dim": hidden_dim,
        "device": str(device),
        "runtime_sec": round(time.time() - t_start, 2),
        "provenance": get_run_provenance(config_snapshot),
        "auec": auec,
        "horizons": metrics_by_h,
        "earliness_r2": earliness_r2,
        "earliness_r1": earliness_r1,
        "alert_flip_rate": flip_rate,
        "primary_comparison": primary_cmp,
    }
    out_json.write_text(json.dumps(result, indent=2))
    print(f"DONE [{run_name}] AUEC={auec:.4f} AP@3m={metrics_by_h.get('3', {}).get('pr_auc', 0):.4f} time={result['runtime_sec']}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--suite", choices=["p1", "ablations", "all"], default="p1")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--window-months", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--no-pin-gpu", action="store_true")
    parser.add_argument("--only", nargs="+", default=None, help="Run only specific named ablation(s)")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    pdir = Path(cfg["data"]["processed_dir"])
    adir = Path(cfg["data"]["artifacts_dir"])
    claims = pd.read_parquet(pdir / "claims.parquet")
    bene = pd.read_parquet(pdir / "beneficiaries.parquet")
    labels = pd.read_parquet(pdir / "labels.parquet")
    splits = load_splits(Path(cfg["splits"]["splits_path"]))
    horizons = cfg["temporal"]["horizons_months"]
    win_m = int(args.window_months if args.window_months is not None else cfg["temporal"]["spatial_window_months"])

    common = dict(
        spatial_window_months=win_m,
        hidden_dim=args.hidden_dim,
        gru_dim=args.hidden_dim,
        rare_code_min_freq=int(cfg["features"]["rare_code_min_freq"]),
        max_code_hub_percentile=float(cfg["features"]["max_code_hub_percentile"]),
        k_pcts=tuple(cfg["eval"]["k_pcts"]),
        k_abs=tuple(cfg["eval"]["k_abs"]),
        ece_bins=int(cfg["eval"]["ece_bins"]),
        target_fpr=float(cfg["eval"]["target_fpr_for_alert"]),
        consecutive_alert=int(cfg["eval"]["alert_consecutive_snapshots"]),
        bootstrap_resamples=int(cfg["eval"]["bootstrap_resamples"]),
        config_snapshot=cfg,
        use_amp=not args.no_amp,
        use_grad_checkpoint=not args.no_grad_ckpt,
        pin_on_gpu=not args.no_pin_gpu,
        out_dir=adir,
    )

    if args.only is None and args.suite in ("p1", "all"):
        run_ethgn_experiment(
            "P1_ETHGN_regime_A", claims, bene, labels, splits, horizons,
            seeds=cfg["seeds_headline"], regime="A", epochs=args.epochs,
            save_checkpoints=args.save_checkpoints, **common,
        )

    if args.only is not None or args.suite in ("ablations", "all"):
        ab_seeds = cfg["seeds_ablation"]
        ablations = [
            ("A1_no_GRU", dict(regime="A", use_gru=False)),
            ("A2_no_Phy", dict(regime="A", include_phy=False)),
            ("A3_no_Bene", dict(regime="A", include_bene=False)),
            ("A9_no_BeneAttrs", dict(regime="A", include_bene_attributes=False)),
            ("A11_Regime_Alag30", dict(regime="A_lag30")),
            ("A11_Regime_B_intake", dict(regime="B")),
        ]
        for name, kw in ablations:
            if args.only is not None and name not in args.only:
                continue
            run_ethgn_experiment(name, claims, bene, labels, splits, horizons, seeds=ab_seeds, epochs=args.epochs, **common, **kw)


if __name__ == "__main__":
    main()
