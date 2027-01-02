# Understanding Our Research Project: Catching Healthcare Fraud Networks Early

**Title:** *Explainable Temporal Heterogeneous Graph Learning for Early Detection of Potentially Coordinated Healthcare Insurance Fraud*  
**Target Journal:** *Discover Applied Sciences* (Springer Nature)  
**Audience:** Undergraduate computer science, data science, or engineering student reading about this project for the first time.  
**Last Updated:** 3 January 2027

---

## 1. What Problem Are We Trying to Solve?

Health insurers pay hospitals and clinics for millions of medical claims. Most claims are honest, and a small fraction are fraudulent. Catching fraud matters because investigators (called Special Investigation Units, or SIUs) can only review a limited number of clinics each month.

Most student projects and standard machine learning tutorials treat fraud detection like a spreadsheet problem. They take all claims filed by a clinic, calculate averages (average bill, total bill, number of patients, number of inpatient visits), and pass that one summary row into a classifier like Random Forest or XGBoost.

That works when one clinic submits absurdly expensive claims on its own. It misses two things:

1. **Connections between people and clinics.** Imagine Clinic A and Clinic B look completely normal in a spreadsheet. Both bill moderate amounts and see 300 patients. If you look at the raw records, though, the same 25 patients bounce back and forth between Clinic A and Clinic B every few days, and the same doctor signs off on claims at both places. Flattening the data into one row per clinic erases those links.
2. **Timing.** A clinic that bills steadily for twelve months has the same annual total as a clinic that stays quiet for eleven months and suddenly sends a flood of expensive bills in month twelve. Totals hide *when* the behavior changed.

Our project asks a specific, testable question: **If we keep those connections and timestamps intact using a graph model, can we flag risky clinics earlier in their history than strong tabular models, and can we show investigators *why* a clinic got flagged?**

---

## 2. What Does Our Data Actually Look Like?

We use a public four-table dataset hosted on Mendeley Data (Zhou, 2024; DOI: `10.17632/552r52kmgb.1`, CC BY 4.0). All four CSV files were downloaded manually and verified against Mendeley's official SHA-256 checksums.

| Table | What one row represents | Verified count |
| :--- | :--- | ---: |
| `Train.csv` | One provider (clinic/hospital) with a `PotentialFraud` label (`Yes`/`No`) | 5,410 providers (506 `Yes` = 9.353%, 4,904 `No`) |
| `Train_Beneficiarydata.csv` | One patient (age, gender, state/county, chronic conditions) | 138,556 beneficiaries |
| `Train_Inpatientdata.csv` | One hospital admission claim (includes admission & discharge dates) | 40,474 claims |
| `Train_Outpatientdata.csv` | One clinic visit claim (no overnight stay) | 517,737 claims |

A few facts from our schema audit (`reports/DATA_AUDIT.md`) explain why we built the pipeline the way we did:

- Combined, there are **558,211 claims** with zero exact duplicate rows and zero `ClaimID` collisions between inpatient and outpatient files.
- There are **100,737 unique physicians** across three roles (`AttendingPhysician`, `OperatingPhysician`, `OtherPhysician`), **11,014 unique diagnosis codes**, and **1,324 unique procedure codes**.
- Nearly all claims fall inside **12 full months** (January to December 2009), with just 1 claim ending in December 2008 under our primary timestamp rule.
- `OperatingPhysician` is blank in **41.1%** of inpatient claims and **82.5%** of outpatient claims. `OtherPhysician` is blank in **88.4%** of inpatient claims and **62.3%** of outpatient claims. If you turned blank IDs into a `"NULL"` physician node, you would accidentally tie hundreds of thousands of unrelated claims together into one giant fake clique. Our code drops blank IDs as edges and keeps a missingness flag instead.
- One flagged provider submits its very first claim in December 2009, the last month of the dataset. That matters when measuring how early a model catches fraud, because dividing by zero elapsed months breaks naive formulas.

### Three Honest Limits of This Dataset

Before writing any claims about "catching fraud rings," you have to know what the dataset *does not* tell you:

1. **No confirmed link to CMS DE-SynPUF.** Many blogs say this Kaggle/Mendeley dataset comes from the U.S. government's synthetic Medicare files (CMS DE-SynPUF). The Mendeley page only says *"This is a U.S. Medicare fraud data with four datasets"* and documents neither the generation process nor how `PotentialFraud` labels were assigned. CMS itself warns that SynPUF files are synthetic and have limited inferential value for real Medicare populations. So we never claim real-world fraud rates, medical conclusions, or dollar savings.
2. **Static provider-level labels.** The label `PotentialFraud = Yes` applies to the whole provider across the whole year. It gives **no fraud start date**, **no claim-level label**, and **no ring membership ID**. So on this benchmark, "early detection" only means *identifying an eventually flagged provider from fewer months of history*. It does not prove we caught fraud right after it started.
3. **No confirmed collusion.** Seeing two clinics share a doctor or a patient is *not* proof of a kickback. Rural clinics and normal hospital referral networks share doctors and patients all the time. That is why our title says *"Potentially Coordinated"* and why we never accuse a provider of proven collusion from the benchmark alone.

---

## 3. Related Literature and What It Already Knows

A common mistake in student papers is claiming *"nobody has used graphs for healthcare fraud before."* That is false. Several strong papers already did.

1. **Lu et al. (2023), MHAMFD** (*BMC Medical Informatics and Decision Making*) built an attributed heterogeneous information network (a graph with multiple types of nodes and edges) with hierarchical attention to spot health insurance fraud from patient multi-visit behavior.
2. **Hong et al. (2024), MHGSL** (*Heliyon*) used multi-channel heterogeneous graph structure learning connecting patients, departments, and medical items to catch evolving billing patterns.
3. **Yoo, Shin, & Kyeong (2023)** (*IEEE Access*) ran a direct head-to-head comparison on Medicare claims data between graph neural networks (GNNs) and ordinary machine learning models given graph centrality features (like degree and PageRank). **Their key result is a warning for our whole project:** regular machine learning with graph features *beat* their best GNN on precision, recall, and F1. That means you cannot assume a fancy GNN automatically beats XGBoost or logistic regression.
4. **Curtis et al. (2025)** (*Journal of Big Data*) surveyed machine learning classifiers for healthcare fraud and pointed to graph methods, fair benchmarking, incremental/early learning, and explainability as open practical challenges.
5. **Hu et al. (2020), HGT** (*WWW '20*) introduced the Heterogeneous Graph Transformer, which learns separate attention weights for each node type and edge type.
6. **Ying et al. (2019), GNNExplainer** and **Luo et al. (2020), PGExplainer** (*NeurIPS*) introduced perturbation-based ways to pick the small subgraph that explains why a GNN made a prediction.
7. **Li, Zhang, & Zhang (2023), HTGExplainer** (*CIKM '23*) extended graph explainability specifically to heterogeneous *temporal* graphs, keeping both edge types and time steps intact.
8. **Reference student/blog baseline (`rohansoni634` on GitHub):** We audited this widely referenced notebook at commit `281e9b5eb25699093e3cf618e39102a4bbb72f5e` and found concrete problems that make its scores impossible to compare fairly:
   - It combines inpatient and outpatient tables with a horizontal **outer merge** instead of stacking them vertically.
   - It feeds prohibited fields such as patient date of death (`DOD`) and annual reimbursement totals into the model.
   - It fits a `Normalizer` directly on test columns separately from training.
   - It splits **claim rows randomly** 80/20, so the exact same provider appears in both training and test sets.

*(Note: A prompt anchor in the Iowa State Digital Repository, UUID `126e0630-b3e4-4e71-970e-93e984d4c6db`, was not publicly indexed or retrievable during our audit. We refuse to guess what is inside it and keep it marked `[VERIFY]` until the PDF is read.)*

---

## 4. The Research Gaps We Are Actually Addressing

Putting the literature and our baseline audit together, our project targets **five specific gaps**:

1. **Data leakage in common fraud benchmarks.** Random claim-level splits let models memorize providers they already saw during training. Using `ClaimStartDt` while keeping final payout amounts leaks future information before a service ends. Using `DOD` or annual beneficiary totals leaks full-year outcomes into early predictions. We enforce strict provider-disjoint splits, end-of-service visibility rules (`max(ClaimEndDt, DischargeDt)`), a `+30 day` lag check, and a strict intake-only stress test (`Regime B`) that masks payouts, discharge dates, procedures, operating physicians, and final diagnoses/DRG codes.
2. **Partial-history ("early") evaluation.** Most benchmarks evaluate a model after seeing 100% of a provider's claims. In real screening, you want to rank risky providers after seeing only 1, 2, 3, or 6 months of claims from the day they first appear.
3. **Unfair graph comparisons (Yoo et al., 2023).** Many GNN papers compare a graph model against a plain tabular model that knows nothing about the network, or against a random-split baseline. We compare every model on the exact same provider-disjoint folds and include **XGBoost plus causal graph centrality and motif counts (`B2+`)** to test whether message passing adds anything beyond engineered graph features.
4. **Attention weights are not explanations.** Many GNN papers plot raw attention scores and call them "explanations." We measure explanations with perturbation tests: if you delete the highlighted edges (`Fidelity+`), does the risk score actually drop? If you keep *only* the highlighted edges (`Fidelity-`), does the score stay close? We always compare against randomly picked subgraphs of the same size, and we occlude time windows and feature groups to verify behavioral triggers.
5. **Testing "coordination" when the benchmark has no ring labels.** Because the real dataset does not tell us which providers colluded together, we built a separate **table-level motif-injection benchmark**. We inject synthetic patterns (patient-churning loops, shared-physician triads, synchronized billing bursts, and repeated code templates) into raw claim tables of *only originally unflagged (`No`) providers*, alongside matched legitimate look-alike referral networks labeled `0`. We hold out unseen motif variants at test time so a model cannot just memorize the generator.

---

## 5. How Our System Works (Plain-English Walkthrough)

Think of the system in four steps:

### Step 1: Turn the 4 CSV Tables into Monthly Typed Graphs
For each month `t`, we build a heterogeneous graph $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \tau, \phi)$ containing six node types:
- **Provider (`P`)** — the clinic we want to score.
- **Claim (`C`)** — sits in the middle so a single bill keeps its exact mix of patient, doctors, codes, amount, and date together.
- **Beneficiary (`B`)** — the patient.
- **Physician (`Phy`)** — connected by role (`attended_by`, `operated_by`, `other_by`).
- **Diagnosis (`D`)** and **Procedure (`Pr`)** — medical codes (rare codes become `__UNK__`, and overly common codes are capped so they do not connect every clinic to every other clinic).

**One clever structural detail:** With `Claim` in the middle, getting from Provider A to Provider B through a shared doctor takes **4 hops** (`P → C → Phy → C' → P'`). A standard 2-layer GNN cannot reach 4 hops. To solve that without causing 4-layer oversmoothing, we add four causal shortcut edges computed strictly from claims visible up to month `t`: `P–Phy`, `P–B`, `P–D`, and `P–Pr`. Now a 2-layer model sees co-billing peers in just 2 hops.

### Step 2: Score Each Provider Across Time (`E-THGN`)
Our proposed model (`P1`) has two parts:
1. **Spatial part (2-layer Edge-Aware HGT):** Looks at a provider's local graph neighborhood within a rolling window (`W = 3` months in v2) and combines information from claims, patients, doctors, and medical codes, including edge attributes (such as reimbursement log-amount, role, and code IDF weight).
2. **Temporal part (Provider GRU):** Reads the sequence of monthly graph summaries *plus* the provider's cumulative causal stats, elapsed time since its first claim, and an active/inactive month flag. A Gated Recurrent Unit (GRU) keeps a running memory of how the clinic behaves over time.

Because only `9.35%` of providers are positive, we train with Focal Loss (which focuses more on hard examples), never use SMOTE on graphs (fake rows break entity links and time order), and calibrate predicted probabilities on the validation fold using Platt scaling.

### Step 3: Explain Every High-Risk Alert at Two Levels
For any flagged provider, we aim to show investigators:
- **Structural level (Who & How):** A parameterized `HeteroPGExplainer` picks a compact subgraph (for example, top 25 edges) showing which doctors, patients, and code clusters drove the score. We measure `Fidelity+`, `Fidelity-`, `Characterization Score`, and `Sparsity` against equal-size random subgraphs.
- **Temporal & feature level (When & What Changed):** We hide one month at a time (`causal_window_occlusion`) or one feature group at a time (`feature_group_occlusion`), and compute Integrated Gradients against a train-fold peer-median baseline. A behavioral shift (like a billing spike or falling diagnosis entropy) is reported as a trigger *only* if hiding it changes the predicted risk.

### Step 4: Compare Against Honest, Strong Baselines
Every model uses the exact same 5-fold provider-disjoint splits (`artifacts/splits_5fold.json`):
- `B0`: Simple volume + reimbursement z-score anomaly scorer.
- `B1`: Logistic Regression.
- `B2`: Random Forest, LightGBM, XGBoost on causal provider stats.
- `B2+`: XGBoost plus causal graph centrality, motif counts, and degree-preserving null-model z-scores.
- `B3`: Static homogeneous GraphSAGE and GAT (on a projected provider-to-provider graph).
- `B4`: Static heterogeneous `B4_HeteroSAGE` and `HAN`.
- `B5`: Temporal homogeneous GraphSAGE + GRU.
- `P1`: Our `E-THGN` (2-layer Edge-Aware HGT + GRU).

**Our single pre-registered main test:** We claim `P1` beats `B2+` at `ΔT = 3` months *only* if the 95% paired bootstrap confidence interval (10,000 resamples over out-of-fold seed-averaged providers) of `AP(P1) - AP(B2+)` excludes zero. *(Why not a Wilcoxon test across 5 folds? On only 5 folds, a two-sided Wilcoxon test can never produce a p-value below `0.0625`!)*

---

## 6. What Have We Found So Far (and What Is Still Running)?

Before diving into numbers, an important warning: **a major v2 code fix landed on 1 January 2027** (commit `58feb6c`) that upgraded HGT to truly consume `edge_attr`, fixed subtle vocab/scaler/motif causality issues, added Platt calibration, and added DRG masking in `Regime B`. So all numbers below are **pre-v2 snapshots** from earlier runs and are currently being regenerated on Kaggle GPU.

Still, those pre-v2 snapshots already hinted at a realistic, honest story:

- On the earlier leakage-free `Regime A` run, **simple regularized Logistic Regression (`B1`) scored highest overall** (`AUEC = 0.6959`, `AP@3m = 0.6633`), and **LightGBM (`B2`) led at 12 months** (`AP@12m = 0.7411`).
- **Adding static graph counts to XGBoost (`B2+`) did not beat plain XGBoost** at 3 months (`0.6590` vs `0.6588`).
- **At just 1 month of history (`ΔT = 1m`)**, both homogeneous GNNs (`B3_GraphSAGE` and `B3_GAT`, `AP = 0.6115`) edged out every tabular model (`B1 = 0.6089`).
- **Inside the earlier `E-THGN` snapshot (Kaggle V17):**
  - `P1` hit `AP@3m = 0.6465` (`AUEC = 0.6591`) — beating static heterogeneous baselines (`B4_RGCN = 0.6224`, `B4_HAN = 0.6191`) and beating `A1_no_GRU` (`0.6300`), showing that temporal memory helped.
  - Dropping beneficiary attributes (`A9`), physicians (`A2`), or beneficiaries (`A3`) each lowered `AP@3m` slightly.
  - Even so, `P1` did *not* beat `B1_LogReg` or `B2+` on the real static provider labels.

If the regenerated v2 numbers tell a similar story, that is **not** a failed paper. Following Yoo et al. (2023), showing clearly *when* simpler models match or beat complex temporal GNNs on static provider labels, *why* leakage inflates older claims, and whether the GNN instead pulls ahead on *true injected coordination motifs* is a much stronger and more honest applied science paper than cherry-picking an unfair baseline.

---

## 7. What Still Needs to Be Done?

From `PENDING_TASKS.md`:

1. Finish re-running the **v2 leak-free pipeline** (`Regime A / A_lag30 / B` tabular baselines, `B3–B5`, `P1`, core ablations `A1, A2, A3, A9, A11`, and `motif_benchmark`) on Kaggle T4 GPU.
2. Build and run the end-to-end **Phase 4 explainability script** (`HeteroPGExplainer` training, Fidelity–Sparsity curves vs. random, seed stability, occlusion, Integrated Gradients, SIU Audit Case Cards).
3. Extend `motif_benchmark.py` to test **`P1` (`E-THGN`)** directly against `B2` / `B2+` on held-out injected variants, measuring true detection delay from onset and edge-recovery IoU.
4. Add equal-budget hyperparameter tuning for GNN baselines and a subgroup error-rate check (provider size, state, beneficiary age/gender).
5. Verify BibTeX metadata (especially Hong et al., 2024 and the unretrieved Iowa State record), check *Discover Applied Sciences* formatting rules, freeze the dependency lockfile, and write the final manuscript strictly from the verified v2 outputs.

---

## 8. Key References

### Dataset & Provenance
- **Zhou, T. (2024).** *HEALTHCARE PROVIDER FRAUD DETECTION ANALYSIS*. Mendeley Data, Version 1 (CC BY 4.0). DOI: `10.17632/552r52kmgb.1`.
- **CMS.** *Medicare Claims Synthetic Public Use Files (DE-SynPUF)*. `https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files` *(Note: link between Mendeley dataset and DE-SynPUF is `[VERIFY]`, not documented on the Mendeley page).*
- **Reference Baseline Repository.** `rohansoni634/Healthcare-Provider-Fraud-Detection-Analysis` (audited at commit `281e9b5eb25699093e3cf618e39102a4bbb72f5e`, 10 October 2020).
- **Iowa State Digital Repository.** UUID `126e0630-b3e4-4e71-970e-93e984d4c6db` — **`[VERIFY]`** (unindexed / unretrieved; do not cite claims from it until inspected directly).

### Healthcare Fraud & Graph Learning Literature (DOIs Verified)
- **Yoo, Y., Shin, J., & Kyeong, S. (2023).** *Medicare Fraud Detection Using Graph Analysis: A Comparative Study of Machine Learning and Graph Neural Networks*. *IEEE Access*, 11, 88278–88294. DOI: `10.1109/ACCESS.2023.3305962`.
- **Curtis, E. D., Khoshgoftaar, T. M., et al. (2025).** *A review of distinct machine learning classifiers for healthcare fraud detection*. *Journal of Big Data*, 12, 238. DOI: `10.1186/s40537-025-01295-3`.
- **Lu, J., Lin, K., Chen, R., et al. (2023).** *Health insurance fraud detection by using an attributed heterogeneous information network with a hierarchical attention mechanism* (MHAMFD). *BMC Medical Informatics and Decision Making*, 23, 62. DOI: `10.1186/s12911-023-02152-0`.
- **Hong, B., Lu, P., Lu, J., et al. (2024).** *Health insurance fraud detection based on multi-channel heterogeneous graph structure learning* (MHGSL). *Heliyon*, 10, e30045. DOI: `10.1016/j.heliyon.2024.e30045` *(recheck full PDF metadata before submission `[VERIFY]`)*.

### Graph Models & Explainability Methods
- **Hu, Z., Dong, Y., Wang, K., & Sun, Y. (2020).** *Heterogeneous Graph Transformer*. *Proceedings of The Web Conference (WWW '20)*. DOI: `10.1145/3366423.3380027` `[VERIFY BibTeX]`.
- **Rossi, E., et al. (2020).** *Temporal Graph Networks for Deep Learning on Dynamic Graphs*. `arXiv:2006.10637` `[VERIFY BibTeX]`.
- **Ying, Z., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019).** *GNNExplainer: Generating Explanations for Graph Neural Networks*. *NeurIPS*. `arXiv:1903.03894` `[VERIFY BibTeX]`.
- **Luo, D., et al. (2020).** *Parameterized Explainer for Graph Neural Network* (PGExplainer). *NeurIPS*. `arXiv:2011.04573` `[VERIFY BibTeX]`.
- **Li, J., Zhang, C., & Zhang, C. (2023).** *Heterogeneous Temporal Graph Neural Network Explainer* (HTGExplainer). *CIKM '23*, pp. 1298–1307. DOI: `10.1145/3583780.3614909`.

*(Foundational baseline methods also used in the study — `GraphSAGE`, `GAT`, `HAN`, `R-GCN`, `Focal Loss`, `Integrated Gradients` — will have full publisher BibTeX metadata verified prior to journal submission.)*
