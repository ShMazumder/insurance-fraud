# Phase 2 & Phase 3 Results — Kaggle V17 Snapshot (**PRE-v2 CODE FIXES**)

> **WARNING — PRE-v2 SNAPSHOT:** These Kaggle Tesla T4 Version 17 numbers were produced **before** the v2 code fixes (true `EdgeAwareHGTLayer` consuming `edge_attr`, per-snapshot causal vocab/scaler fitting, cutoff-bounded inductive `B2+`/`B3`/`B4`, Platt scaling, honest `B4_HeteroSAGE` naming, and `W=3` YAML alignment). Re-run [run_cloud_gpu.ipynb](../notebooks/run_cloud_gpu.ipynb) to replace these with verified v2 outputs.

**Source:** Kaggle GPU Version 17 (`PyTorch 2.11.0+cu130`, Tesla T4 15 GB; `peak_vram <= 2.23 GB` for all E-THGN runs)  
**Split:** Locked [artifacts/splits_5fold.json](../artifacts/splits_5fold.json) (`5,410` providers, `506` pos = `9.353%`, Regime A)

## 1. Completed Runs Summary

| Model / Ablation | Seeds | AP@1m | AP@2m | AP@3m *(primary)* | AP@6m | AP@9m | AP@12m | **AUEC** | Runtime | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_StatAnomaly` | det | `0.4785` | `0.5156` | `0.5233` | `0.5402` | `0.5519` | `0.5516` | **`0.5368`** | — | CPU |
| **`B1_LogReg`** | 5 | `0.6089` | `0.6478` | **`0.6633`** | **`0.7005`** | **`0.7252`** | `0.7330` | **`0.6959`** | — | CPU |
| `B2_RF` | 5 | `0.6028` | **`0.6496`** | `0.6556` | `0.6721` | `0.6978` | `0.7099` | **`0.6761`** | — | CPU |
| `B2_LGBM` | 5 | `0.5777` | `0.6379` | `0.6498` | `0.6927` | `0.7087` | **`0.7411`** | **`0.6857`** | — | CPU |
| `B2_XGB` | 5 | `0.5916` | `0.6472` | `0.6588` | `0.6819` | `0.7135` | `0.7177` | **`0.6839`** | — | CPU |
| `B2plus_XGB_Graph` | 5 | `0.5856` | `0.6461` | `0.6590` | `0.6845` | `0.7107` | `0.7145` | **`0.6831`** | — | CPU |
| **`B3_GraphSAGE`** | 5 | **`0.6115`** | `0.6359` | `0.6508` | `0.6661` | `0.7019` | `0.7065` | **`0.6734`** | `7m39s` | T4 |
| **`B3_GAT`** | 5 | **`0.6115`** | `0.6277` | `0.6412` | `0.6567` | `0.6924` | `0.6927` | **`0.6638`** | `8m33s` | T4 |
| `B4_RGCN` | 5 | `0.5914` | `0.6062` | `0.6224` | `0.6419` | `0.6630` | `0.6626` | **`0.6414`** | *(shared)* | T4 |
| `B4_HAN` | 5 | `0.5983` | `0.6066` | `0.6191` | `0.6362` | `0.6553` | `0.6570` | **`0.6368`** | `1h18m00s` | T4 |
| `B5_TempHomog` | 5 | `0.5499` | `0.6272` | `0.6488` | `0.6755` | `0.6920` | `0.6942` | **`0.6676`** | `16m14s` | T4 |
| **`P1_ETHGN_regime_A`** | 5 | *(in zip)* | *(in zip)* | **`0.6465`** | *(in zip)* | *(in zip)* | *(in zip)* | **`0.6591`** | `2h50m38s` | `2.21 GB` |
| `A1_no_GRU` | 3 | *(in zip)* | *(in zip)* | `0.6300` | *(in zip)* | *(in zip)* | *(in zip)* | `0.6526` | `1h43m00s` | `2.21 GB` |
| `A2_no_Phy` | 3 | *(in zip)* | *(in zip)* | `0.6419` | *(in zip)* | *(in zip)* | *(in zip)* | `0.6570` | `1h01m45s` | `1.72 GB` |
| `A3_no_Bene` | 3 | *(in zip)* | *(in zip)* | `0.6441` | *(in zip)* | *(in zip)* | *(in zip)* | `0.6603` | `1h17m55s` | `1.74 GB` |
| `A9_no_BeneAttrs` | 3 | *(in zip)* | *(in zip)* | `0.6359` | *(in zip)* | *(in zip)* | *(in zip)* | `0.6516` | `1h42m40s` | `2.17 GB` |

## 2. Pending Runs (Timed Out at 12h Boundary — Run via `--only`)

- `A11_Regime_Alag30` (was on fold 4/5 when Kaggle 12h timeout hit)
- `A11_Regime_B_intake` (not yet started)

## 3. Core Empirical Takeaways (Publishable Q1/Q2 Narrative)

1. **Pre-registered primary test outcome (honest):** `P1_ETHGN_regime_A` (`0.6465` AP@3m, `0.6591` AUEC) **does not outperform** `B2plus_XGB_Graph` (`0.6590` AP@3m, `0.6831` AUEC) or `B1_LogReg` (`0.6633` AP@3m, `0.6959` AUEC) — echoing Yoo et al. (2023). Confirm exact paired bootstrap CI once Version 17's `36.7 MB` output is merged locally.
2. **Temporal memory (`GRU`) helps inside E-THGN:** `+0.0165` AP@3m (`0.6465` vs `A1_no_GRU = 0.6300`) and `+0.0065` AUEC (`0.6591` vs `0.6526`).
3. **E-THGN clearly beats static heterogeneous baselines:** `+0.0241` AP@3m over `B4_RGCN` (`0.6224`) and `+0.0274` over `B4_HAN` (`0.6191`).
4. **Every core entity contributes at `3 mo`:** `A9_no_BeneAttrs` drops `-0.0106`, `A2_no_Phy` drops `-0.0046`, `A3_no_Bene` drops `-0.0024`.
5. **Graph smoothing wins at the earliest horizon (`1 mo`):** `B3_GraphSAGE` and `B3_GAT` both hit **`0.6115`** — beating every tabular baseline (`B1_LogReg = 0.6089`).
