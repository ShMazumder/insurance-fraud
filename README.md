# Explainable Temporal Heterogeneous Graph Learning for Early Detection of Potentially Coordinated Healthcare Insurance Fraud

Target venue: *Discover Applied Sciences* (Springer Nature).

> **Important Status Notice:** Only the Phase 0 schema audit and an initial v1 Phase 1 tabular baseline run (`artifacts/baselines_tabular_regime_A.json`, `Regime A`) are currently committed. Following an internal peer-review audit, **critical leakage, edge-awareness, calibration, motif-confounder, and explainer issues were fixed in `src/`**. The committed Phase 1 `B2plus_XGB_Graph` artifact pre-dates the v2 leak-free fix (`inductive_motifs_v2`) and **must be regenerated** from the raw Mendeley CSVs alongside Phases 2–5 (`B3–B5`, `P1`, ablations, motif benchmark, explainability).

## Repository Layout

- `configs/base.yaml` — Locked experiment configuration (seeds, splits, temporal windows, eval metrics).
- `src/data/` — `audit_schema.py` (SHA-256 & schema audit), `preprocess.py` (vertical union + Regime A/A+30d/B masking incl. DRG), `splits.py` (5-fold provider-disjoint stratified splits), `graph_builder.py` (vectorized claim-reified HIN + causal shortcuts), `temporal_snapshots.py` (per-snapshot causal vocab & scaler).
- `src/features/` — `causal_stats.py` (strictly causal provider stats & cutoff helpers), `motifs.py` (inductive, cutoff-bounded coordination motifs + Jaccard sync bursts), `null_models.py` (degree-preserving, month-stratified bipartite null z-scores).
- `src/models/` — `baselines_tabular.py` (`B0–B2+` w/ Platt scaling, inductive motifs, optional `--tune`), `baselines_gnn.py` (`B3_GraphSAGE`/`B3_GAT`, `B4_HeteroSAGE`/`B4_HAN`, `B5_TempHomog`), `ethgn.py` (true 2-layer `EdgeAwareHGTLayer` + causal provider GRU), `train_ethgn.py` (`P1` + ablations `A1, A2, A3, A9, A11`).
- `src/eval/` — `metrics.py` (AP, AUEC, Platt scaling, DeLong ROC test, paired bootstrap, Holm–Bonferroni, ES, alert flip rate, provenance), `motif_injector.py` (confounder-free table-level motif injection + matched look-alikes), `motif_benchmark.py` (held-out variant evaluation), `compare_all.py` (unified results table + earliness plot using saved validation thresholds).
- `src/explain/` — `two_level_explainer.py` (`HeteroPGExplainer` training, symmetric edge masking preserving `edge_attr`, full-history fidelity evaluation, peer-median temporal/feature occlusion, Integrated Gradients, edge-recovery P/R/F1/IoU, SIU Audit Case Card).
- `tests/test_leakage.py` — Pytest suite covering schema, DRG masking, transductive & future-edge isolation, temporal vocab/scaler causality, `ETHGN` edge-awareness, confounder-free motif injection, explainer symmetry/IG, calibration/stats, and end-to-end smoke tests.
- `notebooks/run_cloud_gpu.ipynb` — Google Colab / Kaggle GPU runner for full Phases 1–5 reproduction.

## Data Setup (Manual Download Required)

1. Download the 4 CSVs from Mendeley Data (`10.17632/552r52kmgb.1`): https://data.mendeley.com/datasets/552r52kmgb/1
2. Place them in `data/raw/`:
   - `Train.csv`
   - `Train_Beneficiarydata.csv`
   - `Train_Inpatientdata.csv`
   - `Train_Outpatientdata.csv`
3. Verify checksums & preprocess:
   ```bash
   python -m src.data.audit_schema
   python -m src.data.preprocess
   ```

## Reproducing Experiments (v2 Leak-Free Pipeline)

```bash
pip install -r requirements.txt
pytest -v tests/test_leakage.py

# Phase 1: Re-run leak-free B0-B2+ (invalidates stale v1 cached OOFs)
python -m src.models.baselines_tabular --no-cache

# Phase 2: GNN baselines (B3_GraphSAGE, B3_GAT, B4_HeteroSAGE, B4_HAN, B5_TempHomog)
python -m src.models.baselines_gnn

# Phase 3: Primary P1 (Edge-Aware HGT + GRU) + Core Ablations (A1, A2, A3, A9, A11)
python -m src.models.train_ethgn --suite p1 --epochs 45 --save-checkpoints
python -m src.models.train_ethgn --suite ablations --epochs 40

# Phase 4: Confounder-free Motif-Injection Benchmark (real Yes providers excluded)
python -m src.eval.motif_benchmark

# Phase 5: Unified Comparison Table & Earliness Curve
python -m src.eval.compare_all
```

## Key Methodological Notes & Limitations

- `PotentialFraud` is a static provider-level binary label with no onset date, adjudication timestamp, or confirmed collusion membership. Findings are strictly algorithmic triage signals for human SIU review—not proof of fraud, real-world prevalence, or dollar savings.
- Exact `B4_HeteroSAGE` uses relation-specific `HeteroConv(SAGEConv)` rather than basis-decomposed `RGCNConv`.
- DE-SynPUF derivation of Mendeley `10.17632/552r52kmgb.1` remains unverified (`[VERIFY]`) in dataset metadata.
- Iowa State item `126e0630-b3e4-4e71-970e-93e984d4c6db` remains unindexed/unretrieved (`[VERIFY]`) and must not be cited until read in full.
