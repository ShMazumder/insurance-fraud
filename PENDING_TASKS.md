# Pending Tasks — `insurance-fraud` (`E-THGN` v2)

**Last Updated:** 2027-01-02  
**Current Branch Tip:** `390b43d` + `motif_benchmark` pandas 3.0 read-only fix (`10/10` pytest checks verified green under `OMP_NUM_THREADS=1` on macOS)  
**Target Venue:** *Discover Applied Sciences* (Springer Nature)

> **Why items below remain pending:** Raw Mendeley CSVs (`data/raw/`) are not stored on this machine, so full experimental runs, explainability outputs, motif-benchmark numbers, and manuscript tables must be executed on a machine/Colab/Kaggle environment with the dataset and GPU.

---

## 1. Data Setup & Re-Audit (Prerequisite)

- [x] **Download raw Mendeley dataset (`10.17632/552r52kmgb.1`)** manually into `data/raw/` (`Train.csv`, `Train_Beneficiarydata.csv`, `Train_Inpatientdata.csv`, `Train_Outpatientdata.csv`). *(Present locally; upload to Kaggle/Colab for GPU runs.)*
- [x] **Re-run schema audit** (`python -m src.data.audit_schema`) — fixed `NameError` in `verify_raw_files`, verified SHA-256 checksums, and populated `reports/data_audit.json` & `reports/DATA_AUDIT.md`:
  - `unique_physicians_total`: **`100,737`**
  - `admit_diag_code_stats`: IP **`100.00%`** / OP **`20.36%`** non-null
  - `claim_id_null_ip`: **`0`** / `claim_id_null_op`: **`0`**
- [ ] **Rebuild canonical Parquet tables** (`python -m src.data.preprocess`) so `DiagnosisGroupCode` masking in Regime B and strict `ClaimID` NA checks are applied.
- [ ] **Resolve provenance `[VERIFY]` tag:** Confirm whether Mendeley `10.17632/552r52kmgb.1` documents DE-SynPUF derivation or label adjudication; otherwise keep stated strictly as undocumented CMS-style benchmark.

---

## 2. Re-Run Full v2 Experimental Pipeline (`notebooks/run_cloud_gpu.ipynb`)

All committed results in `artifacts/` and `reports/PHASE1_BASELINES.md` / `reports/PHASE2_3_PARTIAL_RESULTS.md` are **pre-v2 snapshots** and must be replaced with v2 leak-free outputs:

- [ ] **Phase 1 — Tabular baselines (`Regime A`):**  
  `python -u -m src.models.baselines_tabular --no-cache`  
  *(Regenerates `artifacts/baselines_tabular_regime_A.json` & `tabular_regime_A_h*.npz` with inductive cutoff-bounded motifs, Platt scaling, fixed `B0`, `thresholds_json`, `seed_ap_std`, DeLong ROC tests, global Holm–Bonferroni, and provenance.)*
- [ ] **Phase 1 — Tabular baselines (`Regime A_lag30` & `Regime B`):**  
  - `python -u -m src.models.baselines_tabular --regime A_lag30 --no-cache`  
  - `python -u -m src.models.baselines_tabular --regime B --no-cache`
- [ ] **Phase 1 — Equal-budget tuning check:** Run `baselines_tabular --tune --no-cache` (or verify whether tuned `B1`/`B2`/`B2+` shift conclusions).
- [ ] **Phase 2 — GNN baselines (`B3–B5`):**  
  `python -u -m src.models.baselines_gnn`  
  *(Runs `B3_GraphSAGE`, edge-weighted `B3_GAT`, honestly renamed `B4_HeteroSAGE`, `B4_HAN`, and edge-weighted `B5_TempHomog` under strict cutoff-bucketed causality & Platt scaling.)*
- [ ] **Phase 3 — Primary `P1` (`EdgeAwareHGTLayer` + GRU, 5×5 CV, `W=3`):**  
  `python -u -m src.models.train_ethgn --suite p1 --epochs 45 --save-checkpoints`
- [ ] **Phase 3 — Core ablations (5×3 CV, `W=3`):**  
  `python -u -m src.models.train_ethgn --suite ablations --epochs 40`  
  *(Split across Kaggle 12h sessions using `--only A1_no_GRU A2_no_Phy A3_no_Bene A9_no_BeneAttrs` then `--only A11_Regime_Alag30 A11_Regime_B_intake`.)*
- [ ] **Phase 4 — Confounder-free motif-injection benchmark:**  
  `python -u -m src.eval.motif_benchmark`  
  *(Saves `data/processed/motif_benchmark/` incl. `injected_claim_ids.json`, `ring_edges_gt.parquet`, `eval_providers_motif.json` and `artifacts/motif_benchmark_results.json`.)*
- [ ] **Phase 5 — Unified comparator & figures:**  
  `python -u -m src.eval.compare_all`  
  *(Regenerates `reports/FINAL_RESULTS_TABLE.md` and `reports/earliness_curves.png` with zero stale warnings, saved validation thresholds, seed SDs, and DeLong p-values.)*
- [ ] **Archive/replace pre-v2 results** once v2 `.json`/`.npz` outputs are downloaded and merged back into the repo (update `reports/PHASE1_BASELINES.md`, `reports/PHASE2_3_PARTIAL_RESULTS.md`, and `README.md` status banner).

---

## 3. Code & Experiment Gaps Remaining (vs. `FINAL-PLAN.MD`)

### High Priority (Needed for Strong Q1/Q2 Review Defense)
- [ ] **End-to-end Phase 4 Explainability runner script** (e.g., `src/explain/run_explainability.py`):
  - Load saved `P1` checkpoints (`artifacts/checkpoints/P1_ETHGN_regime_A/`)
  - Train `HeteroPGExplainer` across representative true-positive & high-risk cases
  - Report `Fidelity+`, `Fidelity-`, `Characterization Score`, `Sparsity`, and **Fidelity–Sparsity curves** vs. equal-size random subgraphs (both `mask_all_snapshots=False` and `True`)
  - Measure explainer **seed stability**
  - Run `causal_window_occlusion`, `feature_group_occlusion` (with `graphs` re-encoding), and `integrated_gradients_tabular` using train-fold peer-median baselines
  - Generate structured **SIU Audit Case Cards** (`render_siu_case_card`) for qualitative case studies
- [ ] **Extend `src/eval/motif_benchmark.py` to evaluate `P1_ETHGN` (and `B3`/`B4`)** alongside `B2_XGB` / `B2plus_XGB_Graph` on the exact same saved `data/processed/motif_benchmark/` split, and report:
  - Held-out-variant PR-AUC / ROC-AUC
  - **True detection delay from onset** (saved `onset_dt`)
  - Explainer **edge Precision / Recall / F1 / IoU** via `eval_edge_recovery()`
- [ ] **Equal-budget hyperparameter tuning for GNN baselines (`B3`, `B4`, `B5`, `P1`)** (e.g., Optuna or compact fixed grid over `lr`, `hidden_dim`, `dropout`, `gamma` inside validation folds) to fully match `FINAL-PLAN.MD` §4.2.
- [ ] **Subgroup / fairness error-rate audit** (provider claim-volume quartile, state, beneficiary age/gender) before making any deployment-readiness or triage claims.

### Medium Priority (Robustness & Diagnostic Split Audits in `FINAL-PLAN.MD`)
- [ ] **Global calendar replay ($t_{\text{cal}} \in \{3, 6, 9, 12\}$ months)** with active-provider coverage reported alongside PR-AUC.
- [ ] **First-$n$ claims horizon** evaluation.
- [ ] **Retrospective $k\% \in \{10, 20, 30, 50, 75, 100\}$** sensitivity (labeled non-deployable).
- [ ] **Forward-in-time replay** split (train on months 1–8, test unseen providers on later windows).
- [ ] **Entity-disjoint stress test** (drop cross-split `B`/`Phy` bridges between train and test providers).
- [ ] **Community-level fold split test** & secondary transductive run (clearly separated from inductive table).
- [ ] **Physician-ID dropout stress test** (10%, 25%, 50% random missingness on headline model).
- [ ] **Delayed-audit label-noise stress test** (flip 5%, 10%, 20% of positive train labels to negative).
- [ ] **`nnPU` sensitivity sweep** ($\pi_p \in \{0.06, 0.10, 0.15, 0.20\}$) + **Focal vs. weighted BCE** CLI toggle comparison.
- [ ] **Snapshot width & rolling window ablation** ($\Delta w \in \{14, 30, 90\}$ days; $W \in \{1, 3\}$ months).
- [ ] **Per-instance `Hetero-GNNExplainer` cross-check** (and optional `HTGExplainer`-style temporal edge upgrade).

---

## 4. Literature Verification, Reproducibility & Manuscript Submission

- [ ] **Iowa State anchor (`126e0630-b3e4-4e71-970e-93e984d4c6db`):** Retrieve and read PDF in full, or formally omit from all manuscript citations.
- [ ] **BibTeX / publisher metadata verification (`[VERIFY BibTeX]`):**
  - Hong et al. (2024, MHGSL `10.1016/j.heliyon.2024.e30045`)
  - Foundational papers (`HGT`, `TGN`, `GNNExplainer`, `PGExplainer`, `HAN`, `R-GCN`, `DySAT`, `GraphSAGE`, `GAT`, `Focal Loss`, `nnPU`, `Integrated Gradients`, `GraphFramEx`)
- [ ] **Journal submission rules check (*Discover Applied Sciences*, Springer Nature):** Verify current quartile, keyword cap (trim 8 → 4–6 if capped), figure/table specs, and Generative-AI disclosure policy.
- [ ] **Freeze exact dependency lockfile** (e.g., `pip freeze` from the final GPU run environment) and mint a **Zenodo DOI** for the release tag.
- [ ] **Draft full manuscript** from verified v2 artifacts only:
  - Fill all `[...]` placeholders in `FINAL-PLAN.MD` §5.1 structured abstract
  - Frame the primary RQ1 result candidly (report honestly if `B1_LogReg` / `B2_LGBM` / `B2+` match or beat `P1`, consistent with Yoo et al., 2023)
  - Keep real-data `PotentialFraud` findings strictly separated from synthetic motif-injection results
  - Include Ethics/waiver, Competing Interests, Funding, Data Availability, Code Availability, Author Contributions (CRediT), and AI Disclosure

---

## 5. Minor Code Cleanup (Optional)

- [ ] Silence pandas `FutureWarning` on all-NA column concatenation in `src/eval/motif_injector.py` (line 257).
- [ ] Pass named DataFrame (or match column names) to `LGBMClassifier` in `src/models/baselines_tabular.py` to eliminate sklearn feature-name `UserWarning`s.
- [ ] Add tiny CPU end-to-end training loop smoke tests for `baselines_gnn.py` and `train_ethgn.py` in `tests/test_leakage.py` (currently forward-pass smoke tests run for GNN classes and full CV smoke runs for `baselines_tabular.py`).
- [ ] Decide whether to commit `PENDING_TASKS.md` to git or keep it as a local tracking checklist.
