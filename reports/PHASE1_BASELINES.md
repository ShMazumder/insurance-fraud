# Phase 1 Baseline Results — v1 Snapshot (`Regime A`, 5×5 CV — **SUPERSEDED BY v2 CODE FIXES**)

> **WARNING — REGENERATION REQUIRED:** Following a peer-review audit, the v1 Phase 1 run recorded below was found to have three issues now **fixed in `src/`**:
> 1. `B2plus_XGB_Graph` computed motif features globally across `train+val+test` and combined per-provider horizons (transductive + cross-provider future-edge leakage).
> 2. `tabular_regime_A_h1m.npz` lacked `thresholds_json`, causing fallback to `threshold=0.5` at `h=1 mo` (`B0 F1=0.1711`).
> 3. `B0–B2+` were uncalibrated while GNN baselines used post-hoc calibration (now unified on Platt scaling across all models).
>
> Re-run `python -m src.models.baselines_tabular --no-cache` once raw Mendeley CSVs are placed in `data/raw/` to replace these numbers with verified v2 leak-free outputs (`inductive_motifs_v2`).

**Date:** 27 December 2026  
**Dataset:** Mendeley `10.17632/552r52kmgb.1` (`5,410` providers, `506` pos = `9.353%`, `558,211` claims, SHA-256 verified)  
**Splits:** [artifacts/splits_5fold.json](../artifacts/splits_5fold.json) (5-fold Stratified GroupKFold by `Provider` ID × `PotentialFraud` × claim-volume quartile; 5 seeds `[42, 101, 202, 303, 404]`)  
**Raw Results & OOF Arrays:** [artifacts/baselines_tabular_regime_A.json](../artifacts/baselines_tabular_regime_A.json), `artifacts/oof/tabular_regime_A_h*m.npz`

---

## 1. PR-AUC (Average Precision) Across Observation Horizons & AUEC

| Model | 1 mo (`54,383`) | 2 mo (`102,353`) | 3 mo (`150,453`) | 6 mo (`293,279`) | 9 mo (`430,318`) | 12 mo (`554,254`) | **AUEC** | ROC@12m | P@5%@12m | P@50@12m | SynReimbCap@50@12m |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_StatAnomaly` | `0.4785` | `0.5156` | `0.5233` | `0.5402` | `0.5519` | `0.5516` | `0.5368` | `0.9006` | `0.6556` | `0.9000` | `0.2825` |
| **`B1_LogReg`** | **`0.6089`** | `0.6478` | **`0.6633`** | **`0.7005`** | **`0.7252`** | `0.7330` | **`0.6959`** | `0.9473` | `0.8148` | `0.9800` | `0.2566` |
| `B2_RF` | `0.6028` | **`0.6496`** | `0.6556` | `0.6721` | `0.6978` | `0.7099` | `0.6761` | **`0.9479`** | `0.7815` | `0.9400` | `0.2902` |
| `B2_LGBM` | `0.5777` | `0.6379` | `0.6498` | `0.6927` | `0.7087` | **`0.7411`** | `0.6857` | `0.9450` | **`0.8222`** | **`1.0000`** | **`0.3101`** |
| `B2_XGB` | `0.5916` | `0.6472` | `0.6588` | `0.6819` | `0.7135` | `0.7177` | `0.6839` | `0.9458` | `0.8148` | `0.9600` | `0.3064` |
| `B2plus_XGB_Graph` | `0.5856` | `0.6461` | `0.6590` | `0.6845` | `0.7107` | `0.7145` | `0.6831` | `0.9464` | `0.7963` | `0.9400` | `0.3055` |

*Notes:* Out-of-fold seed-averaged provider probabilities; no-skill AP equals prevalence (`0.0935`). `SynReimbCap@50` is in synthetic reimbursement units, **not** real-world dollar savings. `B1_LogReg` uses `class_weight="balanced"`, requiring post-hoc validation calibration (`ECE@3m = 0.1592` vs `0.0415` for `B2plus_XGB_Graph`).

---

## 2. Paired Bootstrap Comparisons vs. `B2_XGB` (10,000 Resamples, Holm–Bonferroni)

| Horizon | Comparison | ΔAP | 95% Bootstrap CI | Raw `p` | Holm `p` | Excludes 0? |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 mo | `B2plus_XGB_Graph − B2_XGB` | `-0.0060` | `[-0.0110, -0.0010]` | `0.0204` | `0.0612` | Raw only |
| 1 mo | `B2_LGBM − B2_XGB` | `-0.0139` | `[-0.0253, -0.0024]` | `0.0152` | `0.0608` | Raw only |
| 1 mo | `B1_LogReg − B2_XGB` | `+0.0172` | `[-0.0004, +0.0351]` | `0.0542` | `0.1084` | No |
| **3 mo** *(primary)* | **`B2plus_XGB_Graph − B2_XGB`** | **`+0.0002`** | **`[-0.0066, +0.0069]`** | **`0.9548`** | **`1.0000`** | **No** |
| **3 mo** *(primary)* | `B1_LogReg − B2_XGB` | `+0.0044` | `[-0.0138, +0.0229]` | `0.6350` | `1.0000` | No |
| 6 mo | `B2plus_XGB_Graph − B2_XGB` | `+0.0026` | `[-0.0049, +0.0104]` | `0.5124` | `0.5124` | No |
| 12 mo | `B2plus_XGB_Graph − B2_XGB` | `-0.0032` | `[-0.0109, +0.0046]` | `0.4244` | `0.6424` | No |
| **12 mo** | **`B2_LGBM − B2_XGB`** | **`+0.0233`** | **`[+0.0104, +0.0367]`** | **`0.0002`** | **`0.0008`** | **Yes** |

---

## 3. Key Takeaways Entering Phase 2–3 (GNN Baselines & `E-THGN`)

1. **Strong honest bar:** Regularized `LogisticRegression` (`B1`) achieves the highest overall `AUEC` (`0.6959`) and wins `1, 3, 6, 9 mo`, while `B2_LGBM` wins `12 mo` (`0.7411`, `P@50 = 1.0000`, `SynReimbCap@50 = 31.01%`).
2. **Naive static graph/motif counts add zero free lift:** `B2plus_XGB_Graph` does **not** significantly improve `B2_XGB` at any horizon (`ΔAP = +0.0002` at `3 mo`, `-0.0032` at `12 mo`, `-0.0060` at `1 mo`).
3. **Volume/reimbursement dominates coarse ranking:** Even `B0_StatAnomaly` hits `ROC@12m = 0.9006` (`AP = 0.5516`).
4. **Locked test for Phase 2–3:** Pre-registered primary comparison remains **`P1 (E-THGN) − B2plus_XGB_Graph` at `ΔT = 3 mo`** (plus secondary check vs. **`B1_LogReg = 0.6633`** and **`B2_LGBM = 0.7411`** at `12 mo`!). Before running `P1`, also perform quick hyperparameter tuning on `B1`/`B2`/`B2+` (inner validation) so the baseline ceiling is fully fair.
