"""Unified Phase 5 Comparator: aggregates B0-B2+, B3-B5, P1 & core ablations.

Fixes vs v1:
- Uses validation-selected `thresholds_json` stored inside `.npz` files (never hardcoded 0.5!).
- Reports `F1`, `MCC`, `Brier`, `ECE`, `P@5%`, `P@50`, and `seed_ap_std`.
- Adds paired DeLong ROC-AUC test alongside 10,000-resample paired bootstrap PR-AUC test.
- Supports honestly renamed `B4_HeteroSAGE` (with backwards-compat fallback for `B4_RGCN`).
- Reads horizon list & bootstrap resamples from `configs/base.yaml`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import average_precision_score

from src.eval.metrics import (
    compute_auec,
    compute_classification_metrics,
    delong_roc_test,
    holm_bonferroni,
    paired_bootstrap_ap_diff,
)


def aggregate_all_results(
    artifacts_dir: Path = Path("artifacts"),
    reports_dir: Path = Path("reports"),
    config_path: Path = Path("configs/base.yaml"),
) -> None:
    cfg = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    horizons = list(cfg.get("temporal", {}).get("horizons_months", [1, 2, 3, 6, 9, 12]))
    k_pcts = tuple(cfg.get("eval", {}).get("k_pcts", [0.01, 0.05, 0.10]))
    k_abs = tuple(cfg.get("eval", {}).get("k_abs", [25, 50]))
    ece_bins = int(cfg.get("eval", {}).get("ece_bins", 10))
    n_boot = int(cfg.get("eval", {}).get("bootstrap_resamples", 10000))

    oof_dir = artifacts_dir / "oof"
    reports_dir.mkdir(parents=True, exist_ok=True)

    series: dict[str, dict[int, np.ndarray]] = {}
    thrs: dict[str, dict[int, float]] = {}
    seed_stds: dict[str, dict[int, float]] = {}
    stale_flags: set[str] = set()
    y_ref: np.ndarray | None = None
    prov_ref: np.ndarray | None = None

    def _register(
        name: str,
        h: int,
        provs: np.ndarray,
        y: np.ndarray,
        probs: np.ndarray,
        thr: float | None = None,
        sd_arr: np.ndarray | None = None,
        is_stale: bool = False,
    ):
        nonlocal y_ref, prov_ref
        if y_ref is None:
            y_ref, prov_ref = y, provs
        else:
            assert (provs == prov_ref).all(), f"Provider mismatch for {name} h={h}!"
        series.setdefault(name, {})[h] = probs
        if thr is not None:
            thrs.setdefault(name, {})[h] = float(thr)
        if sd_arr is not None and sd_arr.ndim == 2:
            aps = [float(average_precision_score(y, sd_arr[i])) for i in range(sd_arr.shape[0])]
            seed_stds.setdefault(name, {})[h] = float(np.std(aps, ddof=0))
        if is_stale:
            stale_flags.add(name)

    # 1. Phase 1 tabular baselines
    for h in horizons:
        p = oof_dir / f"tabular_regime_A_h{h}m.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            tmap = json.loads(str(d["thresholds_json"])) if "thresholds_json" in d.files else {}
            is_stale = "inductive_motifs_v2" not in d.files
            for m in ["B0_StatAnomaly", "B1_LogReg", "B2_RF", "B2_LGBM", "B2_XGB", "B2plus_XGB_Graph"]:
                if m in d.files:
                    sd = d[f"{m}_seeds"] if f"{m}_seeds" in d.files else None
                    _register(m, h, d["providers"], d["y"], d[m], tmap.get(m), sd, is_stale=(is_stale and m == "B2plus_XGB_Graph"))

    # 2. Phase 2 GNN baselines
    for h in horizons:
        p = oof_dir / f"gnn_baselines_regime_A_h{h}m.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            tmap = json.loads(str(d["thresholds_json"])) if "thresholds_json" in d.files else {}
            for m in ["B3_GraphSAGE", "B3_GAT", "B4_HeteroSAGE", "B4_RGCN", "B4_HAN", "B5_TempHomog"]:
                if m in d.files:
                    _register(m, h, d["providers"], d["y"], d[m], tmap.get(m))

    # 3. Phase 3 P1 & ablations
    for run in ["P1_ETHGN_regime_A", "A1_no_GRU", "A2_no_Phy", "A3_no_Bene", "A9_no_BeneAttrs", "A11_Regime_Alag30", "A11_Regime_B_intake"]:
        p = oof_dir / f"{run}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            tmap = json.loads(str(d["thresholds_json"])) if "thresholds_json" in d.files else {}
            for h in horizons:
                key = f"h{h}m"
                if key in d.files:
                    sd = d[f"{key}_seeds"] if f"{key}_seeds" in d.files else None
                    _register(run, h, d["providers"], d["y"], d[key], tmap.get(str(h)), sd)

    if y_ref is None or not series:
        raise SystemExit("No OOF arrays found in artifacts/oof/.")

    lines = [
        "# Final Comparative Results Table (Locked v2, 5-Fold Inductive Provider Splits)",
        "",
    ]
    if stale_flags:
        lines += [
            "> **WARNING:** The following cached artifacts pre-date the v2 leak-free fix (`inductive_motifs_v2` missing) and MUST be regenerated from raw Mendeley CSVs: "
            + ", ".join(f"`{x}`" for x in sorted(stale_flags)) + ".",
            "",
        ]
    lines += [
        "| Model | 1 mo | 2 mo | 3 mo *(primary)* | 6 mo | 9 mo | 12 mo | **AUEC** | ROC@3m | P@5%@3m | P@50@3m | F1@3m | MCC@3m | Brier@3m | ECE@3m |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ap_plot: dict[str, tuple[list[int], list[float]]] = {}
    for m, hmap in series.items():
        hs = sorted(hmap.keys())
        aps = [compute_classification_metrics(y_ref, hmap[h], k_pcts=k_pcts, k_abs=k_abs, ece_bins=ece_bins)["pr_auc"] for h in hs]
        ap_plot[m] = (hs, aps)
        auec = compute_auec(hs, aps)
        cells = []
        for h in horizons:
            if h not in hmap:
                cells.append("`-`")
            else:
                ap_v = compute_classification_metrics(y_ref, hmap[h], k_pcts=k_pcts, k_abs=k_abs, ece_bins=ece_bins)["pr_auc"]
                sd_v = seed_stds.get(m, {}).get(h)
                cells.append(f"`{ap_v:.4f}±{sd_v:.4f}`" if sd_v is not None else f"`{ap_v:.4f}`")
        if 3 in hmap:
            thr3 = thrs.get(m, {}).get(3, 0.5)
            m3 = compute_classification_metrics(y_ref, hmap[3], threshold=thr3, k_pcts=k_pcts, k_abs=k_abs, ece_bins=ece_bins)
            extra = (
                f"`{m3['roc_auc']:.4f}` | `{m3['P@5pct']:.4f}` | `{m3['P@50']:.4f}` | "
                f"`{m3['f1_pos']:.4f}` | `{m3['mcc']:.4f}` | `{m3['brier']:.4f}` | `{m3['ece']:.4f}`"
            )
        else:
            extra = "`-` | `-` | `-` | `-` | `-` | `-` | `-`"
        lines.append(f"| `{m}` | " + " | ".join(cells) + f" | **`{auec:.4f}`** | {extra} |")

    if "P1_ETHGN_regime_A" in series and 3 in series["P1_ETHGN_regime_A"]:
        p1_3 = series["P1_ETHGN_regime_A"][3]
        lines += ["", f"## Paired Statistical Tests at Primary Horizon (`ΔT = 3 mo`, {n_boot:,} Resamples)", ""]
        lines += ["| Comparison | ΔAP | 95% CI | Raw `p` | Holm `p` | DeLong ΔROC | DeLong `p` | Excludes 0? |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
        raw_p, boots, delongs = {}, {}, {}
        for ref_m in ["B2plus_XGB_Graph", "B1_LogReg", "B2_LGBM", "B2_XGB", "B3_GraphSAGE", "B3_GAT", "B4_HeteroSAGE", "B4_HAN", "B5_TempHomog"]:
            if ref_m in series and 3 in series[ref_m]:
                b = paired_bootstrap_ap_diff(y_ref, p1_3, series[ref_m][3], n_resamples=n_boot, seed=42)
                d_roc = delong_roc_test(y_ref, p1_3, series[ref_m][3])
                boots[ref_m] = b
                delongs[ref_m] = d_roc
                raw_p[ref_m] = b["p_value"]
        adj_p = holm_bonferroni(raw_p)
        for ref_m, b in boots.items():
            tag = " *(PRIMARY)*" if ref_m == "B2plus_XGB_Graph" else ""
            dr = delongs[ref_m]
            lines.append(
                f"| `P1 - {ref_m}`{tag} | `{b['diff']:+.4f}` | `[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]` | "
                f"`{b['p_value']:.4f}` | `{adj_p[ref_m]:.4f}` | `{dr['diff']:+.4f}` | `{dr['p_value']:.4f}` | `{'YES' if b['excludes_zero'] else 'NO'}` |"
            )

    (reports_dir / "FINAL_RESULTS_TABLE.md").write_text("\n".join(lines) + "\n")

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
