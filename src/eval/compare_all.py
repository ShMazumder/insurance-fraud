"""Unified Phase 5 Comparator: aggregates B0-B2+, B3-B5, P1 & 5 core ablations.

Computes exact aligned paired bootstrap CIs (10,000 resamples, Holm-Bonferroni),
writes reports/FINAL_RESULTS_TABLE.md, and saves earliness curve PNG.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.eval.metrics import compute_auec, compute_classification_metrics, holm_bonferroni, paired_bootstrap_ap_diff


def aggregate_all_results(artifacts_dir: Path = Path("artifacts"), reports_dir: Path = Path("reports")) -> None:
    oof_dir = artifacts_dir / "oof"
    reports_dir.mkdir(parents=True, exist_ok=True)
    horizons = [1, 2, 3, 6, 9, 12]

    # Collect per-model OOF probabilities at each horizon
    series: dict[str, dict[int, np.ndarray]] = {}
    y_ref: np.ndarray | None = None
    prov_ref: np.ndarray | None = None

    def _register(name: str, h: int, provs: np.ndarray, y: np.ndarray, probs: np.ndarray):
        nonlocal y_ref, prov_ref
        if y_ref is None:
            y_ref, prov_ref = y, provs
        else:
            assert (provs == prov_ref).all(), f"Provider mismatch for {name} h={h}!"
        series.setdefault(name, {})[h] = probs

    # 1. Phase 1 tabular baselines
    for h in horizons:
        p = oof_dir / f"tabular_regime_A_h{h}m.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            for m in ["B0_StatAnomaly", "B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]:
                if m in d.files:
                    _register(m, h, d["providers"], d["y"], d[m])

    # 2. Phase 2 GNN baselines
    for h in horizons:
        p = oof_dir / f"gnn_baselines_regime_A_h{h}m.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            for m in ["B3_GraphSAGE", "B3_GAT", "B4_RGCN", "B4_HAN", "B5_TempHomog"]:
                if m in d.files:
                    _register(m, h, d["providers"], d["y"], d[m])

    # 3. Phase 3 P1 & ablations
    for run in ["P1_ETHGN_regime_A", "A1_no_GRU", "A2_no_Phy", "A3_no_Bene", "A9_no_BeneAttrs", "A11_Regime_Alag30", "A11_Regime_B_intake"]:
        p = oof_dir / f"{run}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            for h in horizons:
                key = f"h{h}m"
                if key in d.files:
                    _register(run, h, d["providers"], d["y"], d[key])

    if y_ref is None or not series:
        raise SystemExit("No OOF arrays found in artifacts/oof/.")

    # Build summary table
    lines = [
        "# Final Comparative Results Table (Locked v2, 5-Fold Inductive Provider Splits)",
        "",
        "| Model | 1 mo | 2 mo | 3 mo *(primary)* | 6 mo | 9 mo | 12 mo | **AUEC** | ROC@3m | P@5%@3m | P@50@3m | Brier@3m | ECE@3m |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ap_plot: dict[str, tuple[list[int], list[float]]] = {}
    for m, hmap in series.items():
        hs = sorted(hmap.keys())
        aps = [compute_classification_metrics(y_ref, hmap[h])["pr_auc"] for h in hs]
        ap_plot[m] = (hs, aps)
        auec = compute_auec(hs, aps)
        cells = [f"`{compute_classification_metrics(y_ref, hmap[h])['pr_auc']:.4f}`" if h in hmap else "`-`" for h in horizons]
        if 3 in hmap:
            m3 = compute_classification_metrics(y_ref, hmap[3])
            extra = f"`{m3['roc_auc']:.4f}` | `{m3['P@5pct']:.4f}` | `{m3['P@50']:.4f}` | `{m3['brier']:.4f}` | `{m3['ece']:.4f}`"
        else:
            extra = "`-` | `-` | `-` | `-` | `-`"
        lines.append(f"| `{m}` | " + " | ".join(cells) + f" | **`{auec:.4f}`** | {extra} |")

    # Pre-registered primary comparison + Holm-Bonferroni secondary comparisons at ΔT = 3 mo
    if "P1_ETHGN_regime_A" in series and 3 in series["P1_ETHGN_regime_A"]:
        p1_3 = series["P1_ETHGN_regime_A"][3]
        lines += ["", "## Paired Bootstrap Tests at Primary Horizon (`ΔT = 3 mo`, 10,000 Resamples)", ""]
        lines += ["| Comparison | ΔAP | 95% CI | Raw `p` | Holm `p` | Excludes 0? |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
        raw_p, boots = {}, {}
        for ref_m in ["B2plus_XGB_Graph", "B1_LogReg", "B2_LGBM", "B2_XGB", "B3_GraphSAGE", "B4_HAN", "B5_TempHomog"]:
            if ref_m in series and 3 in series[ref_m]:
                b = paired_bootstrap_ap_diff(y_ref, p1_3, series[ref_m][3], n_resamples=10000, seed=42)
                boots[ref_m] = b
                raw_p[ref_m] = b["p_value"]
        adj_p = holm_bonferroni(raw_p)
        for ref_m, b in boots.items():
            tag = " *(PRIMARY)*" if ref_m == "B2plus_XGB_Graph" else ""
            lines.append(
                f"| `P1 - {ref_m}`{tag} | `{b['diff']:+.4f}` | `[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]` | "
                f"`{b['p_value']:.4f}` | `{adj_p[ref_m]:.4f}` | `{'YES' if b['excludes_zero'] else 'NO'}` |"
            )

    (reports_dir / "FINAL_RESULTS_TABLE.md").write_text("\n".join(lines) + "\n")

    # Earliness curve plot
    plt.figure(figsize=(8.5, 5.2))
    for m, (hs, aps) in ap_plot.items():
        if m.startswith("A") and m not in ("A1_no_GRU",):
            continue
        lw = 2.6 if m == "P1_ETHGN_regime_A" else 1.5
        ls = "-" if m in ("P1_ETHGN_regime_A", "B1_LogReg", "B2_LGBM", "B2plus_XGB_Graph") else "--"
        plt.plot(hs, aps, marker="o", linewidth=lw, linestyle=ls, label=m)
    plt.xlabel("Observation Horizon ΔT (months after first claim)")
    plt.ylabel("Out-of-Fold PR-AUC (Average Precision)")
    plt.title("Early Provider Fraud-Risk Detection Curves (Regime A, 5-Fold Inductive)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(reports_dir / "earliness_curves.png", dpi=200)
    plt.close()
    print(f"Saved {reports_dir / 'FINAL_RESULTS_TABLE.md'} and {reports_dir / 'earliness_curves.png'}")


if __name__ == "__main__":
    aggregate_all_results()
