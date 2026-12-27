# Research & Publication Blueprint: Explainable Temporal Heterogeneous Graph Learning for Early Detection of Coordinated Healthcare Insurance Fraud

**Target Journal:** *Discover Applied Sciences* (Springer Nature) — Q1/Q2 Applied Data Science Track `[VERIFY current JCR/Scopus quartile at submission]`  
**Manuscript Working Title:** *Explainable Temporal Heterogeneous Graph Learning for Early Detection of Coordinated Healthcare Insurance Fraud*  
**Document Type:** Pre-Implementation Methodology, Experimental Protocol, and Peer-Review Readiness Blueprint  
**Verification Policy:** Zero fabricated citations, DOIs, dataset counts, or benchmark scores. Every external or not-yet-audited detail is explicitly tagged `[VERIFY]`.

---

## 0. Reference Context, Data Provenance & Schema Audit

### 0.1 Reference Anchors

| Anchor ID | Source / Identifier | Role in Study | Verification Status |
| :--- | :--- | :--- | :--- |
| **Ref-1** | Mendeley Data: *Healthcare Provider Fraud Detection Analysis*, DOI: `10.17632/552r52kmgb.1` (`https://data.mendeley.com/datasets/552r52kmgb/1`) | Primary 4-table relational benchmark dataset | DOI confirmed publicly; exact file manifest, row counts, license, and exact checksums `[VERIFY upon download]` |
| **Ref-2** | CMS Documentation: *Medicare Claims Synthetic Public Use Files (DE-SynPUF)* (`https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files`) | Data provenance, synthetic Medicare schema context (Parts A & B, 2008–2010), privacy framing | Official CMS scope verified; exact mapping between Ref-1 tables and specific DE-SynPUF sample(s) `[VERIFY in dataset documentation]` |
| **Ref-3** | Iowa State University Digital Repository (`https://dr.lib.iastate.edu/entities/publication/126e0630-b3e4-4e71-970e-93e984d4c6db`) | Related prior academic work / literature anchor | **UUID contents NOT independently indexed/verified.** Author, title, year, dataset, methods, and reported metrics must be read directly from the PDF and marked `[VERIFY]` until audited |
| **Ref-4** | GitHub: `rohansoni634/Healthcare-Provider-Fraud-Detection-Analysis` | Reference tabular ML baseline pipeline | Repository existence confirmed; exact script names, feature engineering steps, CV scheme, hyperparameters, and reported scores `[VERIFY by inspecting repo commit SHA]` |

### 0.2 Canonical 4-Table Relational Schema

Before modeling, run an automated schema audit script against the downloaded Mendeley archive to resolve exact column names (e.g., `Bene_ID` vs. `BeneID`, `County` vs. `Country`, presence of `OtherPhysician`, `DiagnosisGroupCode`, `DeductibleAmtPaid`, `DOD`, and exact encoding of `ChronicCond_*` flags such as `{1, 2}` vs. `{0, 1}`).

| Table | Entity Grain | Key & Core Fields (Schema Reference) | Exact Details to `[VERIFY]` |
| :--- | :--- | :--- | :--- |
| **Beneficiaries** | 1 row / `Bene_ID` | `Bene_ID`, `DOB`, `Gender`, `State`/`County` (`Country` per prompt alias), `RenalDiseaseIndicator`, `ChronicCond_Diabetes`, `ChronicCond_Depression`, plus additional chronic indicators | Exact list of chronic flags, race/deceased (`DOD`) fields, Part A/B months, `1=Yes / 2=No` encoding, total rows |
| **Inpatient Claims** | 1 row / `ClaimID` | `ClaimID`, `Bene_ID`, `Provider`, `AttendingPhysician`, `OperatingPhysician`, `ClmDiagnosisCode` (1–10), `ClmProcedureCode` (1–6), `InscClaimAmtReimbursed`, `ClaimStartDt`, `ClaimEndDt`, `AdmissionDt`, `DischargeDt` | Presence of `OtherPhysician`, `ClmAdmitDiagnosisCode`, `DiagnosisGroupCode`, `DeductibleAmtPaid`, date range, ICD code version (likely ICD-9-CM `[VERIFY]`), missingness rate |
| **Outpatient Claims** | 1 row / `ClaimID` | `ClaimID`, `Bene_ID`, `Provider`, `AttendingPhysician`, `OperatingPhysician`, `ClmDiagnosisCode` (1–10), `ClmProcedureCode` (1–6), `InscClaimAmtReimbursed`, `ClaimStartDt`, `ClaimEndDt` | Presence of `OtherPhysician`, missingness of physician IDs, overlap of `ClaimID`/`Bene_ID` with inpatient claims, duplicate rows |
| **Provider Labels** | 1 row / `Provider` | `Provider`, `PotentialFraud` (`Yes`/`No`; heavily class-imbalanced) | Exact train vs. unlabeled test split sizes, exact positive class ratio (`~6–10%` commonly reported in mirrors `[VERIFY]`), whether test labels are withheld |

> **Provenance Guardrail (CMS DE-SynPUF):** CMS DE-SynPUF files are *synthetically generated* to mirror the structural format of Medicare Limited Data Sets (Parts A & B) for safe data-mining, software prototyping, and training without exposing real beneficiary Protected Health Information (PHI). Because synthetic data alters joint clinical/geographic distributions to prevent re-identification, **this manuscript must make zero epidemiological, clinical-prevalence, or policy-dollar-savings claims about real-world Medicare populations**. All findings must be framed strictly around *algorithmic fraud-ring detection, temporal earliness, robustness under imbalance, and investigator-facing auditability*.

---

## 1. Problem Formulation & Research Gaps (vs. Tabular Baselines)

### 1.1 Consistent Mathematical Notation

All sections share the following notation:

- **Temporal Heterogeneous Information Network (HIN):** At discrete snapshot $t \in \{1, \dots, T\}$, define
  $$\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \tau, \phi)$$
  where $\mathcal{V}_t$ is the set of active/observed nodes up to window $t$, $\mathcal{E}_t \subseteq \mathcal{V}_t \times \mathcal{V}_t$ is the set of directed typed edges, $\tau: \mathcal{V}_t \to \mathcal{A}$ maps each node to a node type in $\mathcal{A}$, and $\phi: \mathcal{E}_t \to \mathcal{R}$ maps each edge to a relation type in $\mathcal{R}$. Each edge $e = (u, v) \in \mathcal{E}_t$ carries canonical relation triple $\psi(e) = (\tau(u), \phi(e), \tau(v))$, timestamp $s(e) \in \mathbb{R}_{\ge 0}$, and optional edge attribute vector $\mathbf{e}_{uv}(s) \in \mathbb{R}^{d_r}$.
- **Continuous-Time Event Stream (Alternative Formulation):**
  $$\mathcal{S} = \{(u_i, v_i, r_i, s_i, \mathbf{e}_i)\}_{i=1}^{N}, \quad s_1 \le s_2 \le \dots \le s_N$$
  where $r_i \in \mathcal{R}$ and $s_i$ is the event timestamp (`ClaimStartDt` or `AdmissionDt`).
- **Cumulative History Graph:** For any global or provider-relative cutoff $t_{\text{cut}}$, $\mathcal{G}_{\le t_{\text{cut}}} = (\mathcal{V}_{\le t_{\text{cut}}}, \mathcal{E}_{\le t_{\text{cut}}}, \tau, \phi)$ includes *strictly* nodes and edges with $s(e) \le t_{\text{cut}}$.
- **Target & Task:** For each provider node $p \in \mathcal{V}^P = \{v : \tau(v) = P\}$, the ground-truth label is $y_p \in \{0, 1\}$ (`PotentialFraud`: No = 0, Yes = 1). Given an observation cutoff $t_{\text{cut}}$ (representing either the first $k\%$ of provider $p$'s claim sequence or the first $\Delta T$ months after $p$'s first claim $t_0(p)$), the **early detection task** learns a calibrated risk scorer:
  $$f_\theta\!\left(p, \{\mathcal{G}_t\}_{t \le t_{\text{cut}}}\right) = \hat{y}_p(t_{\text{cut}}) \in [0, 1]$$
  together with a **two-level explanation** $(\mathcal{G}_p^{\text{exp}}, \mathbf{a}_p^{\text{temp}}, \mathbf{a}_p^{\text{feat}})$ justifying the risk score at time $t_{\text{cut}}$.

### 1.2 Structural & Temporal Blind Spots of Tabular Baselines

Conventional pipelines (e.g., Logistic Regression, Random Forest, XGBoost, LightGBM on provider-level aggregates, as typified by Ref-4 `[VERIFY exact feature set]`) apply a flat aggregation operator $\mathbf{x}_p = \operatorname{Agg}(\{c : \text{Provider}(c) = p\})$ (mean/sum/std/nunique of reimbursements, lengths of stay, diagnosis counts, and chronic condition ratios). This paradigm induces **five core research gaps** for coordinated, early-stage healthcare fraud:

| Limitation Dimension | Aggregated Tabular Baselines | Temporal Heterogeneous Graph Learning (Proposed) |
| :--- | :--- | :--- |
| **1. Relational Topology (Collusion Blindness)** | Treats every provider $p$ as an i.i.d. row; destroys cross-provider edges through shared physicians, shared beneficiaries, and co-occurring code clusters. | Explicitly encodes multi-hop, typed interactions ($P\text{--}C\text{--}Phy\text{--}C\text{--}P$, $P\text{--}C\text{--}B\text{--}C\text{--}P$) and learns structural representations of collusion rings. |
| **2. Semantic Heterogeneity** | Collapses inpatient/outpatient claims, attending vs. operating physician roles, and clinical codes into flat summary statistics or high-cardinality encodings. | Preserves distinct node types $\mathcal{A}$ and directed relation types $\mathcal{R}$ via type-specific projections and relation-aware message passing. |
| **3. Temporal Ordering & Burst Dynamics** | Full-horizon aggregation is permutation-invariant: a steady 12-month billing stream produces the same mean/sum as a sudden 2-week upcoding burst. | Models ordered snapshots $\{\mathcal{G}_t\}$ (or event stream $\mathcal{S}$) with causal attention/memory to capture acceleration, synchronization, and regime shifts. |
| **4. Early Detection & Leakage Risk** | Standard random splits or full-history feature aggregation implicitly leak future claim volume, future reimbursements, and full-period target statistics. | Enforces strictly causal prefix graphs $\mathcal{G}_{\le t_{\text{cut}}}$ evaluated across increasing observation horizons ($k\%$ / $\Delta T$ months). |
| **5. Actionable Auditability** | Feature-importance tools (e.g., SHAP) rank scalar aggregates (e.g., `mean_InscClaimAmtReimbursed`), giving investigators *no relational lead* on co-conspirators or trigger windows. | Outputs compact suspicious subgraphs (specific providers, physicians, beneficiaries, codes) paired with exact alert-triggering time intervals and feature drifts. |

### 1.3 Formalization of Coordinated Fraud Rings as Temporal Heterogeneous Motifs

Coordinated healthcare fraud rarely manifests as an isolated abnormal claim; it manifests as **recurring, multi-relational, time-evolving motifs** inside $\mathcal{G}_t$:

1. **Patient-Churning Loops (Cyclical Referral & Bounce-Back):**
   - *Motif:* A subset of beneficiaries $B^* \subseteq \mathcal{V}^B$ cycles rapidly across a closed set of providers $\{p_1, p_2, \dots, p_m\} \subseteq \mathcal{V}^P$ with short inter-claim intervals $\Delta s = s(c_{j+1}) - s(c_j) \le \delta_{\text{churn}}$ (e.g., $\le 7\text{–}14$ days), forming high-density temporal $P \to C \to B \to C \to P$ cycles and overlapping bipartite cliques.
   - *Why tabular baselines miss it:* Provider $p_1$ alone sees only a normal-looking claim count per beneficiary; the cross-provider bounce-back frequency and cycle closure disappear after collapsing to provider rows.

2. **Shared-Physician Kickback Triads & Role-Swapping Cliques:**
   - *Motif:* Physicians $phy \in \mathcal{V}^{Phy}$ act simultaneously as `AttendingPhysician` at $p_1$ and `OperatingPhysician` (or `AttendingPhysician`) at $p_2$ over overlapping time windows $[t, t+\delta]$, often paired with shared beneficiary cohorts:
     $$(p_1, c_1, phy) \land (p_2, c_2, phy) \land (c_1, b) \land (c_2, b), \quad |s(c_1) - s(c_2)| \le \delta_{\text{sync}}$$
   - *Formal structural signature:* Disproportionate edge weight/density on metapath $P \to C \to Phy \to C \to P$ co-occurring with $P \to C \to B \to C \to P$ (*coupled physician–patient triad*), plus elevated bipartite modularity/assortativity relative to same-state peer groups.

3. **Synchronized Upcoding Bursts:**
   - *Motif:* Within a short window $[t, t+\Delta t]$, two or more linked providers (sharing $Phy$ or $B$) simultaneously shift their claim mix toward identical high-reimbursement `(Diagnosis, Procedure)` pairs $(d^*, pr^*)$, producing a synchronized spike in:
     - Claim reimbursement z-score relative to peer `(State, ClaimType, PrimaryDiag)` baselines;
     - Pairwise Jensen–Shannon divergence / cosine jump in diagnosis-code distributions between $t-1$ and $t$;
     - Co-occurrence concentration (falling Shannon entropy $H(D \mid p, t)$ despite rising claim volume).

4. **Chronically Mismatched / Template Billing Clusters (Co-Occurring Code Cliques):**
   - *Motif:* Dense temporal $P \to C \to \{D, Pr\}$ subgraphs where identical multi-code bundles repeat across unrelated beneficiary chronic-condition profiles (e.g., high-severity procedures billed for low-chronic-burden beneficiaries or uncharacteristic renal/diabetes combinations), creating anomalously low structural variance in code templates.

5. **Dormancy-to-Burst Onboarding (Early-Lifecycle Anomaly):**
   - *Motif:* A newly appearing provider exhibits sparse, routine claims over $[t_0, t_0 + \Delta_1]$ followed by rapid attachment to pre-existing high-degree physician/beneficiary neighborhoods and an abrupt step-change in claim velocity—precisely the pattern early-detection temporal encoders aim to flag *before* cumulative loss grows large.

> **Research Hypotheses to Test (Falsifiable):**
> - **H1 (Topological Value):** Modeling multi-relational entities ($P, Phy, B, D, Pr$) via heterogeneous message passing significantly improves PR-AUC and Precision@K over both flat tabular GBDTs and homogeneous provider-projection GNNs.
> - **H2 (Temporal Earliness Value):** Incorporating causal temporal encoding achieves higher PR-AUC and lower Detection Delay at restricted prefixes ($k \le 30\%$ or $\Delta T \le 3$ months) than static collapsed HINs using identical information up to $t_{\text{cut}}$.
> - **H3 (Explainability Faithfulness):** Combining metapath/temporal attention with perturbation-based subgraph/temporal attribution yields higher $Fidelity+$ and Characterization Score than scalar-only feature importance or attention alone, while maintaining compact investigator-auditable explanations (high Sparsity).

---

## 2. Heterogeneous Graph Construction & Temporal Modeling

### 2.1 HIN Schema Definition ($\mathcal{A}$ and $\mathcal{R}$)

We adopt a **Claim-Reified Heterogeneous Information Network** as the primary schema so that multi-way claim interactions (simultaneously binding one `Provider`, one `Beneficiary`, up to 2–3 `Physician` roles, up to 10 `Diagnosis` codes, up to 6 `Procedure` codes, exact reimbursement amount, and exact timestamp) are preserved losslessly without clique-expansion blowup. (A direct projected variant *without* `Claim` nodes is included in the Section 4 ablation suite.)

#### Node Types $\mathcal{A} = \{P, Phy, B, C, D, Pr\}$

| Symbol | Node Type | Source Table(s) | Identity Key | Role in Fraud Motifs |
| :---: | :--- | :--- | :--- | :--- |
| $P$ | **Provider** | Labels / Claims | `Provider` | Primary classification target ($y_p \in \{0,1\}$); institution/entity submitting claims |
| $Phy$ | **Physician** | Inpatient / Outpatient | `AttendingPhysician`, `OperatingPhysician` (+ `OtherPhysician` `[VERIFY]`) | Collusion bridge across providers; role-swapping hubs (never instantiate a node for `NULL`/missing IDs) |
| $B$ | **Beneficiary** | Beneficiaries | `Bene_ID` | Patient-churning bridge across providers; chronic-condition & demographic anchor |
| $C$ | **Claim** | Inpatient / Outpatient | `ClaimID` (prefixed `IP_`/`OP_` if collisions exist `[VERIFY]`) | Reified event node holding exact timestamp, claim type, length of stay, and reimbursement |
| $D$ | **Diagnosis** | Claims (`ClmDiagnosisCode` 1–10) | Normalized ICD code `[VERIFY ICD version]` | Upcoding & template-billing cluster anchor; rare/high-cost code grouping |
| $Pr$ | **Procedure** | Claims (`ClmProcedureCode` 1–6) | Normalized procedure code `[VERIFY coding system]` | Upcoding & unbundling anchor; paired with $D$ |

#### Edge Types $\mathcal{R}$ (with Inverse Relations for Bidirectional Message Passing)

| Relation Name $\phi(e)$ | Canonical Triple $\psi(e)$ | Timestamp $s(e)$ | Edge Attributes $\mathbf{e}_{uv}$ | Inverse Relation |
| :--- | :--- | :--- | :--- | :--- |
| `submitted` | $(P, \text{submitted}, C)$ | `ClaimStartDt` / `AdmissionDt` | `is_inpatient`, log(`InscClaimAmtReimbursed`), claim sequence index (causal) | `submitted_by` |
| `for_bene` | $(C, \text{for\_bene}, B)$ | `ClaimStartDt` / `AdmissionDt` | `inter_claim_gap_days` (causal since $B$'s prior claim), age at claim | `has_claim` |
| `attended_by` | $(C, \text{attended\_by}, Phy)$ | `ClaimStartDt` / `AdmissionDt` | Role flag `is_attending=1`, `is_same_as_operating` | `attends` |
| `operated_by` | $(C, \text{operated\_by}, Phy)$ | `ClaimStartDt` / `AdmissionDt` | Role flag `is_operating=1`, `is_same_as_attending` | `operates` |
| `other_phy` *(if present)* | $(C, \text{other\_phy}, Phy)$ | `ClaimStartDt` / `AdmissionDt` | Role flag `is_other=1` `[VERIFY]` | `other_on` |
| `has_diag` | $(C, \text{has\_diag}, D)$ | `ClaimStartDt` / `AdmissionDt` | Slot position `1–10`, `is_primary` (`slot==1`), normalized code slot | `diag_in` |
| `has_proc` | $(C, \text{has\_proc}, Pr)$ | `ClaimStartDt` / `AdmissionDt` | Slot position `1–6`, `is_primary` (`slot==1`) | `proc_in` |

*Optional explicit derived relation (tested as an ablation, NOT assumed by default):* time-decayed `next_claim` sequential edge $(c_{i}, c_{i+1})$ linking consecutive claims of the same beneficiary $B$ within $\delta_{\text{churn}}$ days to explicitly expose churning transitions.

### 2.2 Node & Edge Feature Encodings (Strictly Leakage-Free)

All continuous features are transformed with $\log(1+x)$ when heavy-tailed and scaled (`RobustScaler` or z-score) using **training-fold, pre-cutoff ($\le t_{\text{cut}}$) statistics only**. Missing numerical values receive median imputation + binary missingness indicator.

| Node Type | Static / Intrinsic Features (Available at Appearance) | Time-Causal Dynamic Features at Snapshot $t$ (Computed Strictly from Events $\le t$) |
| :--- | :--- | :--- |
| **$P$ (Provider)** | Learnable type/entity base projection (inductive: zero ID-memorizing embeddings for unseen test $P$!); optional binary flags for IP-only / OP-only / dual activity observed up to $t$ | Cumulative & current-window claim count, IP ratio, log-mean/std/max/IQR reimbursement (in *synthetic units*), mean/std LOS, unique $B$ & $Phy$ counts, $B$-to-claim ratio (repeat-visit rate), $Phy$ multiplicity (`attending == operating` rate), primary-diag Shannon entropy $H(D \mid p, t)$, missing-physician rate, peer-relative reimbursement z-score (fit on train $\le t$), temporal deltas ($\Delta$ vs. $t-1$) |
| **$Phy$ (Physician)** | Missingness/role-capability indicators (never use provider label stats!) | Active window claim count, count of distinct providers affiliated up to $t$, cross-provider entropy, IP/OP ratio, mean log-reimbursement of claims up to $t$, role-swap count (appears as both attending and operating up to $t$) |
| **$B$ (Beneficiary)** | `Gender`, `State`/`County` categorical embedding, birth-cohort/age (derived from `DOB` vs. $t$, avoiding negative/future age bugs), `RenalDiseaseIndicator`, binary chronic-condition vector (`ChronicCond_*`, normalized from source encoding `[VERIFY]`), total chronic burden count | Cumulative claim count up to $t$, distinct providers visited up to $t$, inter-claim gap statistics (min/mean/std), acute-vs-outpatient ratio, recent provider switch count in window $t$ |
| **$C$ (Claim)** | `is_inpatient`, count of populated diag codes (1–10), count of populated proc codes (1–6), `has_attending`, `has_operating`, `attending_eq_operating`, calendar month/quarter cyclical encoding ($\sin/\cos$) | **Operational Availability Toggle (see §2.4):** *Ex-post adjudicated mode:* `InscClaimAmtReimbursed`, `ClaimDuration` (`ClaimEndDt - ClaimStartDt`), `LOS` (`DischargeDt - AdmissionDt`), `DeductibleAmtPaid` `[VERIFY]`; *Online open-claim mode:* masks fields not available at `ClaimStartDt` (`ClaimEndDt`, `DischargeDt`, final payout if post-adjudication) |
| **$D$ (Diagnosis)** | Learnable embedding initialized from **training-only** SVD / Node2Vec / co-occurrence matrix over ICD codes (`UNK`/rare bucket for codes with train frequency $< m$, e.g., $m=5$) | Trailing-window frequency across training claims $\le t$, IP propensity, empirical mean log-reimbursement of code up to $t$ (fit on train $\le t$, zero label leakage!) |
| **$Pr$ (Procedure)** | Learnable embedding initialized from **training-only** co-occurrence SVD (`UNK`/rare bucket for frequency $< m$) | Trailing-window frequency, empirical mean log-reimbursement up to $t$ (fit on train $\le t$) |

> **Critical Implementation Guardrails:**
> 1. **Inductive Integrity:** Never assign unique memorizable node ID embeddings to `Provider` (or `Claim`) nodes, because unseen test providers have no trained ID vector. All `Provider` representations must be synthesized strictly from features + neighborhood message passing.
> 2. **No Mega-Hub `NULL` Nodes:** Missing `AttendingPhysician`, `OperatingPhysician`, `ClmDiagnosisCode_*`, or `ClmProcedureCode_*` entries must be *omitted* as edges and recorded as binary missingness attributes on node $C$. Inserting a shared `NULL` node collapses millions of unrelated claims into an artificial clique.
> 3. **Duplicate / Multi-Edge Integrity:** Deduplicate exact duplicate rows during preprocessing; preserve distinct claims referencing the same $(P, Phy, B)$ tuple via the reified `Claim` node.

### 2.3 Key Metapaths & Fraud Semantics

| Metapath (Short Form) | Claim-Reified Path | Fraud Ring Semantics |
| :--- | :--- | :--- |
| $P \to B \to P$ | $P \xrightarrow{\text{sub}} C \xrightarrow{\text{for\_bene}} B \xrightarrow{\text{has\_clm}} C' \xrightarrow{\text{sub\_by}} P'$ | **Patient-churning & shared-beneficiary rings:** elevated weight + short $|s(C')-s(C)|$ reveals referrals/bounce-backs |
| $P \to Phy \to P$ | $P \xrightarrow{\text{sub}} C \xrightarrow{\text{att/op}} Phy \xrightarrow{\text{att/op}^{-1}} C' \xrightarrow{\text{sub\_by}} P'$ | **Shared-physician kickback triads:** cross-provider collusion, shell-clinic splitting, and rotating physician billing |
| $P \to C \to D$ | $P \xrightarrow{\text{sub}} C \xrightarrow{\text{has\_diag}} D$ | **Diagnostic concentration / upcoding drift:** sudden shift toward high-cost or template diagnosis mixes |
| $P \to C \to Pr$ | $P \xrightarrow{\text{sub}} C \xrightarrow{\text{has\_proc}} Pr$ | **Procedure unbundling / upcoding:** abnormal procedure bundles relative to peer providers |
| $P \to D \to P$ | $P \to C \to D \to C' \to P'$ | **Synchronized diagnosis mimicry:** peer providers adopting identical diagnosis clusters in the same window $t$ |
| $P \to Pr \to P$ | $P \to C \to Pr \to C' \to P'$ | **Synchronized procedure mimicry:** coordinated billing of identical rare/high-value procedure sets |
| $Phy \to B \to Phy$ | $Phy \leftarrow C \to B \leftarrow C' \to Phy'$ | **Physician referral syndicate:** pairs of physicians sharing suspiciously high Jaccard overlap of beneficiaries |
| $B \to D \to Pr$ | $B \leftarrow C \to \{D, Pr\}$ | **Clinical plausibility check:** detects mismatches between beneficiary chronic-condition vector and billed acute codes |

*Metapath Pruning Note:* High-degree common diagnosis/procedure codes (e.g., top-frequency routine codes) create noisy $P \to D \to P$ hubs. Apply inverse-document-frequency (IDF) edge weighting or cap neighbor sampling per relation using frequency-aware importance sampling (`top-K` or probability $\propto 1/\log(1+\text{deg}(v))$) computed strictly on training $\le t$.

### 2.4 Temporal Partitioning & Early Detection Formulation

We define two complementary temporal representations (both evaluated on the exact same splits):

1. **Primary — Discrete-Time Snapshot Sequence $\{\mathcal{G}_t\}_{t=1}^{T}$:**
   - Timestamp assignment: $s(C) = \text{AdmissionDt}$ (inpatient, falling back to `ClaimStartDt` if missing) and $s(C) = \text{ClaimStartDt}$ (outpatient). Verify date span and anomalies (e.g., `ClaimEndDt < ClaimStartDt` or pre/post-range dates `[VERIFY]`).
   - Partition into uniform windows of width $\Delta w$ (primary: **monthly**, $\Delta w = 30$ days; ablations: **bi-weekly** 14-day and **quarterly** 90-day).
   - Compare **cumulative window** $\mathcal{G}_t^{\text{cum}} = \mathcal{G}_{\le t}$ (preserves long-term collusion bridges formed months earlier) vs. **sliding window** $\mathcal{G}_t^{\text{win}}$ containing edges in $(t - W, t]$ (sharper burst sensitivity, lower memory). Primary recommendation: **rolling-active window for spatial message passing** (e.g., current + previous 2 months, so inactive historical hubs do not bloat neighborhoods) **paired with temporal memory/attention across all prior snapshots $1 \dots t$** to retain long-horizon patterns.

2. **Secondary / Comparison — Continuous-Time Event Stream $\mathcal{S}$:**
   - Sort all claim events strictly by $(s_i, \text{ClaimID}_i)$ into $\mathcal{S} = \{(u_i, v_i, r_i, s_i, \mathbf{e}_i)\}_{i=1}^{N}$.
   - Avoids discretization artifacts at month boundaries and supports event-level TGN memory updates immediately upon claim arrival.

3. **Adjudication-Time Leakage Check (Two Operational Regimes):**
   - **Regime A — Post-Adjudication Early Provider Flagging (*Primary Benchmark*):** A claim $C$ becomes visible at timestamp $s_{\text{vis}}(C) = \max(\text{ClaimEndDt}, \text{DischargeDt})$ (or `ClaimEndDt` if outpatient), ensuring `InscClaimAmtReimbursed`, `LOS`, and final codes are genuinely known at decision time without future peeking.
   - **Regime B — Open-Claim / Start-Date Screening (*Stress Test*):** A claim $C$ becomes visible at `ClaimStartDt`/`AdmissionDt`, and fields finalized post-discharge (`ClaimEndDt`, `DischargeDt`, final paid reimbursement) are masked until closeout. Reporting both regimes transparently addresses a subtle real-world timing leak often missed in healthcare fraud benchmarks.

4. **Early Detection Horizons (Zero Future Leakage):**
   - **Provider-Relative Percentage Prefix ($k\%$):** For each test provider $p$ with total observed timeline $L_p$ claims sorted chronologically, form prefix cutoff $t_k(p)$ retaining only the first $\max(1, \lceil k \cdot L_p / 100 \rceil)$ claims of $p$, with $k \in \{10, 20, 30, 50, 75, 100\}$. All context nodes/edges from *other* providers included in message passing must ALSO satisfy $s(e) \le t_k(p)$!
   - **Provider-Relative Calendar Horizon ($\Delta T$ months):** From provider $p$'s first observed claim $t_0(p)$, evaluate at $t_{\text{cut}}(p) = t_0(p) + \Delta T$ for $\Delta T \in \{1, 2, 3, 6, 9, 12\}$ months. Exclude or separately bucket cold-start providers with $0$ claims in the window and report the **coverage fraction** alongside PR-AUC.
   - **Global Calendar Replay ($t_{\text{cal}}$):** Freeze the entire universe of claims at calendar date $t_{\text{cal}}$ (e.g., months 3, 6, 9, 12) to simulate real payer deployment without retroactively knowing each provider's eventual total claim count $L_p$ (crucial because $k\%$ knows $L_p$ retroactively, whereas $\Delta T$ and $t_{\text{cal}}$ are strictly online-deployable!).

---

## 3. Model Architecture & Explainability Framework

### 3.1 End-to-End Architecture: E-THGN

We name the proposed architecture **E-THGN** (*Explainable Temporal Heterogeneous Graph Network*).

```mermaid
flowchart LR
    A["4-Table CMS-Style Schema<br/>(Bene, IP, OP, Labels)"] --> B["Causal Graph Builder<br/>Snapshots G_1..G_t (s <= t_cut)<br/>No Future Edges / No NULL Hubs"]
    B --> C["Type-Specific Feature Encoders<br/>Linear + LayerNorm + Static/Dynamic Split"]
    C --> D["Spatial HIN Encoder (L layers)<br/>Primary: HGT (Alt: HAN / R-GCN)<br/>Relation-Aware Multi-Head Attention"]
    D --> E["Per-Snapshot Provider State<br/>z_p(t) + Subgraph Stats Token"]
    E --> F["Causal Temporal Encoder<br/>Relative Time Encoding +<br/>Causal Transformer / GRU + Decay"]
    F --> G["Risk Head (MLP + Sigmoid)<br/>y_hat_p(t) in [0, 1]"]
    G --> H["Training Objective<br/>Focal / Weighted BCE +<br/>XAI Sparsity/Smoothness Reg."]
    D --> I["Structural XAI<br/>HGT/Metapath Attn +<br/>Hetero-PGExplainer Subgraph"]
    F --> J["Temporal & Feature XAI<br/>Causal Window Drop +<br/>Integrated Gradients"]
    I --> K["SIU Audit Case Card<br/>(Collusion Ring + Trigger Window)"]
    J --> K
```

#### Stage 1: Type-Specific Input Projection
For every node $v \in \mathcal{V}_t$ of type $\tau(v) = a \in \mathcal{A}$:
$$\mathbf{h}_v^{(0, t)} = \operatorname{GELU}\!\left(\operatorname{LayerNorm}\!\left(\mathbf{W}_a^{\text{in}}\,\mathbf{x}_v^{(t)} + \mathbf{b}_a^{\text{in}}\right)\right) \in \mathbb{R}^{d}$$

#### Stage 2: Heterogeneous Spatial Encoder (HGT Primary; HAN & R-GCN Alternatives)
At each snapshot $t$ and layer $\ell \in \{1, \dots, L\}$ (typically $L = 2$ or $3$ to reach $P \to C \to \{Phy, B, D, Pr\}$ and 2-hop provider bridges $P \to C \to Phy \to C' \to P'$ without oversmoothing; note that because `Claim` is reified, a $P \to C \to Phy \to C' \to P'$ bridge requires **4 hops** unless supplemented by either a 4-layer residual HGT or a 2-layer HGT over claim-reified edges plus lightweight projected $P\text{--}Phy$ / $P\text{--}B$ residual edges—**explicitly recommended to use $L=2$ layers on claim-reified edges combined with typed meta-edge shortcuts or $L=4$ with JK/residual connections to prevent oversmoothing**):

Using **Heterogeneous Graph Transformer (HGT)** relation-aware multi-head attention ($H$ heads, edge $e = (u, v)$ with $\psi(e) = (\tau(u), \phi(e), \tau(v))$):
$$\mathbf{Q}_v^{h} = \mathbf{W}_{\tau(v)}^{Q, h}\,\mathbf{h}_v^{(\ell-1, t)}, \qquad \mathbf{K}_u^{h} = \mathbf{W}_{\tau(u)}^{K, h}\,\mathbf{h}_u^{(\ell-1, t)}, \qquad \mathbf{V}_u^{h} = \mathbf{W}_{\tau(u)}^{V, h}\,\mathbf{h}_u^{(\ell-1, t)}$$
$$\alpha^{h}(u, e, v) = \operatorname*{softmax}_{u \in \mathcal{N}_t(v)}\!\left(\frac{\left(\mathbf{K}_u^{h}\,\mathbf{W}_{\phi(e)}^{\text{ATT}}\,(\mathbf{Q}_v^{h})^\top\right)\cdot \mu_{\psi(e)}}{\sqrt{d/H}}\right)$$
$$\mathbf{m}^{h}(u, e, v) = \mathbf{V}_u^{h}\,\mathbf{W}_{\phi(e)}^{\text{MSG}} + \mathbf{W}_{\phi(e)}^{\text{E}}\,\mathbf{e}_{uv}(t)$$
$$\tilde{\mathbf{h}}_v^{(\ell, t)} = \bigoplus_{h=1}^{H} \sum_{u \in \mathcal{N}_t(v)} \alpha^{h}(u, e, v)\,\mathbf{m}^{h}(u, e, v)$$
$$\mathbf{h}_v^{(\ell, t)} = \beta_{\tau(v)}\,\sigma\!\left(\mathbf{W}_{\tau(v)}^{\text{out}}\,\tilde{\mathbf{h}}_v^{(\ell, t)}\right) + (1 - \beta_{\tau(v)})\,\mathbf{h}_v^{(\ell-1, t)}$$
where $\mu_{\psi(e)}$ is a learnable relation-triple prior scalar, $\mathbf{W}_{\phi(e)}^{\text{E}}$ injects edge attributes (role flags, inter-claim gap, log-reimbursement), and $\beta_{\tau(v)}$ is a learnable residual gate.

*Architectural Trade-Off Table (Why HGT Primary):*

| Backbone | Strengths | Limitations | Role in Study |
| :--- | :--- | :--- | :--- |
| **HGT** | Learns dynamic type- & relation-specific attention without manual metapath enumeration; natively incorporates edge attributes | Higher per-edge parameter/compute cost; requires mini-batch HGSampling at scale | **Primary E-THGN Spatial Encoder** |
| **HAN** | Explicitly interpretable metapath-level attention weights ($\beta_{\Phi}$) matching SIU domain narratives | Manual metapath selection; drops intermediate edge attributes unless modified | **Strong Heterogeneous Baseline & Interpretability Comparator** |
| **R-GCN** | Parameter-efficient via basis decomposition; fast convergence on small/medium graphs | Equal weighting of neighbors within same relation (less expressive for bursts/outliers) | **Heterogeneous Baseline** |

#### Stage 3: Causal Temporal Sequence / Memory Encoding
Let $\mathbf{z}_p(t) = \mathbf{h}_p^{(L, t)} \in \mathbb{R}^d$ denote provider $p$'s spatial representation at snapshot $t$, concatenated optionally with a skip-connection of causal dynamic stats $\mathbf{x}_p^{(t)}$. Add a **continuous relative time encoding** (harmonic/Bochner encoding):
$$\Phi(\Delta t) = \sqrt{\frac{1}{d_t}}\left[\cos(\omega_1 \Delta t), \sin(\omega_1 \Delta t), \dots, \cos(\omega_{d_t/2} \Delta t), \sin(\omega_{d_t/2} \Delta t)\right]$$
where $\Delta t = t_{\text{cut}} - t$ captures recency relative to the evaluation cutoff, and $\omega_j$ are learnable frequencies.

- **Primary (Discrete-Time Causal Self-Attention, DySAT-style):** Over valid provider snapshots $\{1, \dots, t_{\text{cut}}\}$ with strictly lower-triangular causal mask $M_{ij} = -\infty$ for $j > i$ (plus binary padding mask for inactive months before $t_0(p)$):
  $$\mathbf{U}_p = \operatorname{CausalMultiHeadAttn}\!\left(\mathbf{Z}_p + \Phi(\Delta\mathbf{t}),\, \mathbf{Z}_p + \Phi(\Delta\mathbf{t}),\, \mathbf{Z}_p + \Phi(\Delta\mathbf{t});\, M\right)$$
  Readout combines the **latest state** and an **attention-pooled summary** (allowing sharp burst alerts without forgetting earlier cycles):
  $$\mathbf{u}_p(t_{\text{cut}}) = \left[\mathbf{U}_p[t_{\text{cut}}] \,\Big\|\, \sum_{t'=1}^{t_{\text{cut}}} \gamma_p(t')\,\mathbf{U}_p[t'] \,\Big\|\, \left(\mathbf{U}_p[t_{\text{cut}}] - \mathbf{U}_p[t_{\text{cut}}-1]\right)\right]$$
  where $\gamma_p(t')$ is a learned causal temporal pooling weight and the difference term explicitly exposes sudden trajectory jumps.

- **Alternative (Continuous-Time Heterogeneous Memory Encoder, Hetero-TGN):** Maintain per-node memory $\mathbf{m}_u(t^-)$ updated strictly *after* predicting each arriving event batch via:
  $$\mathbf{m}_u(s^+) = \operatorname{GRU}\!\left(\mathbf{m}_u(s^-),\; \operatorname{Msg}\!\left(\mathbf{m}_u(s^-), \mathbf{m}_v(s^-), \Phi(s - s_u^-), \mathbf{e}_{uv}, \phi(e)\right)\right)$$
  Compute temporal embeddings using causal neighbor sampling ($s' < s$). Use **stop-gradient detach** across truncated BPTT windows to bound GPU memory and prevent future-batch leakage.

#### Stage 4: Prediction Head, Class Imbalance & Label-Noise Handling
$$\hat{y}_p(t_{\text{cut}}) = \sigma\!\left(\operatorname{MLP}\!\left(\mathbf{u}_p(t_{\text{cut}})\right)\right) \in (0, 1)$$

**Composite Training Objective:**
$$\mathcal{L} = \frac{1}{|\mathcal{P}_{\text{tr}}|} \sum_{p \in \mathcal{P}_{\text{tr}}} \sum_{t \in \mathcal{T}_p} w(t)\,\mathcal{L}_{\text{cls}}\!\left(y_p, \hat{y}_p(t)\right) + \lambda_{\text{sp}}\,\mathcal{L}_{\text{sparse}} + \lambda_{\text{ent}}\,\mathcal{L}_{\text{ent}} + \lambda_{\text{sm}}\,\mathcal{L}_{\text{smooth}}$$

1. **Multi-Horizon Early Supervision ($w(t)$):** Training on *all* valid causal prefixes $t \in \mathcal{T}_p$ (not only final $T$) teaches the model to detect early signals rather than relying solely on cumulative volume. Optional weighting $w(t)$ slightly prioritizes earlier horizons (e.g., uniform vs. $1/\sqrt{t}$ sensitivity check).
2. **Class-Imbalance Losses ($\mathcal{L}_{\text{cls}}$ — compared systematically):**
   - *Class-Weighted BCE:* $w_+ = N_{\text{neg}} / N_{\text{pos}}$ (calibrated afterward via Platt/temperature scaling on validation set so probabilities remain well-calibrated for triage).
   - *Focal Loss (Primary candidate):* $\mathcal{L}_{\text{FL}}(y, \hat{y}) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ with $\gamma \in \{1.0, 2.0\}$ and $\alpha_+$ tuned on validation PR-AUC.
   - *PU-Learning Sensitivity Check (nnPU):* Because `PotentialFraud = No` in real healthcare claims may contain **unflagged/undetected fraud** (false negatives in historical audits), run an optional non-negative Positive–Unlabeled (nnPU) loss experiment sweeping assumed class prior $\pi_p \in \{0.06, 0.10, 0.15, 0.20\}$ to test ranking robustness under label under-reporting.
3. **Explainability Regularization (optional, ablated at $\lambda = 0$):**
   - $\mathcal{L}_{\text{sparse}}$: $L_1$ penalty on edge-explanation masks / temporal gate weights encouraging compact subgraphs.
   - $\mathcal{L}_{\text{ent}}$: entropy minimization on metapath/relation attention or explainer masks so attributions concentrate on decisive motifs rather than uniform noise.
   - $\mathcal{L}_{\text{smooth}}$: total-variation penalty $\|\mathbf{U}_p[t] - \mathbf{U}_p[t-1]\|_2$ scaled down on suspected regime-shift steps to prevent erratic alert flickering.

### 3.2 Two-Level Explainability Framework (Investigator-Aligned)

> **Methodological Caveat (Attention $\neq$ Explanation):** Peer reviewers rightly challenge manuscripts equating raw GNN attention weights with causal explanations. Therefore, our framework treats attention strictly as an *auxiliary internal signal* and pairs it with **perturbation-validated post-hoc attribution**, measuring both quantitatively with $Fidelity+$, $Fidelity-$, and Sparsity.

#### Level 1 — Structural / Subgraph-Level Explanation (Who & How?)
Given a flagged provider $p$ at cutoff $t_{\text{cut}}$ with $k$-hop causal computation subgraph $\mathcal{G}_p^{\text{comp}} \subseteq \mathcal{G}_{\le t_{\text{cut}}}$:
1. **Hetero-PGExplainer (Primary Scalable Explainer) / Hetero-GNNExplainer (Per-Instance Audit):**
   - Learn a typed edge mask $\mathbf{M}_p = \{m_e \in [0, 1] : e \in \mathcal{E}_p^{\text{comp}}\}$ maximizing mutual information between the prediction and the masked subgraph:
     $$\max_{\mathbf{M}_p}\; \operatorname{MI}\!\left(f_\theta(p, \mathcal{G}_p^{\text{comp}}),\; f_\theta(p, \mathcal{G}_p^{\text{comp}} \odot \mathbf{M}_p)\right) - \beta_1 \|\mathbf{M}_p\|_1 - \beta_2 H(\mathbf{M}_p)$$
   - Enforce **connectivity** and **budget** constraints ($|\mathcal{E}_p^{\text{exp}}| \le B_{\max}$, e.g., top 15–30 edges) so every explanation is a single coherent, human-inspectable collusion subgraph.
2. **Intrinsic Relation/Metapath Profiling:** Extract normalized HGT attention aggregations by relation triple $\psi(e)$ (and HAN metapath weights $\beta_\Phi$) to report the dominant fraud mechanism share (e.g., physician-sharing vs. beneficiary-churning vs. diagnosis-cluster signal).
3. **Output Artifacts:** Ranked list of implicated `Physician` IDs (with co-billed provider counts & role-swap flags), top shared `Beneficiary` IDs (with inter-claim bounce gaps), and top anomalous `(Diagnosis, Procedure)` pairs.

#### Level 2 — Temporal / Feature-Level Explanation (When & What Changed?)
1. **Causal Temporal Window Attribution:** Combine pooling weights $\gamma_p(t')$ with **counterfactual temporal occlusion** (mask/zero snapshot $t'$ in the causal sequence and measure probability drop $\Delta \hat{y}_p(t') = \hat{y}_p(t_{\text{cut}}) - \hat{y}_p^{\setminus t'}(t_{\text{cut}})$) to identify the exact alert-triggering interval(s) $\Delta t^*$.
2. **Temporal Feature Attribution:** Apply **Integrated Gradients (IG)** with respect to each snapshot's dynamic features $\mathbf{x}_v^{(t)}$ (baseline: peer-median benign snapshot vector from training fold $\le t_{\text{cut}}$) to attribute risk spikes to interpretable domain shifts:
   - Claim reimbursement surge (e.g., peer-normalized z-score jump, 90th-percentile shift);
   - Diagnosis / procedure **Shannon entropy collapse** (template billing) or sudden code-mix **Jensen–Shannon divergence**;
   - Length-of-stay anomaly or outpatient-to-inpatient conversion jump;
   - Burst velocity ($\Delta$ claims/week) & sudden drop in inter-claim gap for shared beneficiaries;
   - Physician-sharing Jaccard overlap acceleration.

#### Illustrative SIU Investigator Audit Case Card (Schema Only — No Real Data)
```text
[ALERT CARD — ILLUSTRATIVE SCHEMA, NOT EXPERIMENTAL OUTPUT]
Provider ID:        <PRV_XXXX>           Evaluation Cutoff: Month t = <k> (Early Prefix)
Risk Score:         <0.xx> (Calibrated)  Peer Percentile:   <Top x%> (State=<ST>)
Alert Trigger Win.: Month <t-1> to <t>   Risk Jump (Δŷ):    <+0.xx> vs. Month <t-2>
Primary Motif:      <e.g., Coupled Shared-Physician + Patient-Churn Triad>
Top Subgraph Leads:
  - Physicians:     <PHY_A> (co-bills w/ <PRV_YYYY>, role-swap flag: YES)
  - Beneficiaries:  <BENE_1, BENE_2> (median inter-claim gap: <d> days across 2 providers)
  - Code Clusters:  <Diag D1/D2 + Proc P1> (template repeat ratio: <r>%)
Top Feature Shifts: [1] Reimb. z-score: <+z>, [2] Diag Entropy Δ: <-ΔH>, [3] Shared-Phy Ratio: <+Δ>
Caveat:             Synthetic benchmark alert for SIU triage only; requires human audit.
```

---

## 4. Rigorous Experimental & Evaluation Protocol

### 4.1 Leakage-Free Splitting Strategy

> **Prohibited Split:** Random *claim-level* train/test splits are strictly forbidden. Splitting claims randomly places the same `Provider` in both train and test sets and allows future claims to inform past history, causing severe, invalid metric inflation.

We enforce **three complementary validation regimes**:

1. **Primary — Stratified Inductive Provider Split (5-Fold GroupKFold by `Provider` ID):**
   - Partition unique `Provider` IDs into 5 folds stratified jointly by `PotentialFraud` and provider claim-volume quartile (prevents one fold from receiving all tiny cold-start providers).
   - Inside each fold: hold out 15% of training providers as a **validation set** for early stopping, hyperparameter tuning, calibration, and classification threshold selection. Test providers are touched **once** for final reporting.
   - **Strict Label & Statistics Isolation:** Feature scalers, peer z-score statistics, ICD/procedure vocabulary cutoffs, SVD embeddings, and rare-code bucketing are fit **exclusively** on training providers' claims with $s(e) \le t_{\text{cut}}$.

2. **Entity-Overlap Boundary Audit (Two Inductive Variants):**
   - *Operational Inductive Setting (Primary):* Test provider nodes $p \in \mathcal{P}_{\text{te}}$ and their labels $y_p$ are completely hidden during training. At inference time $t_{\text{cut}}$, test providers *may* connect through pre-cutoff (`<= t_cut`) `Beneficiary`/`Physician`/`Code` nodes shared with unlabeled historical claims from other providers—mirroring real payer deployment where a newly audited clinic shares patients/physicians with existing providers (training labels $y_{p'}$ are **never** fed as node features).
   - *Strict Entity-Disjoint Stress Test (Diagnostic):* Drop cross-split shared `B` and `Phy` bridges between $\mathcal{P}_{\text{tr}}$ and $\mathcal{P}_{\text{te}}$ (or construct connected-component splits). Comparing Operational vs. Disjoint quantifies *exactly* how much lift derives from cross-provider collusion bridges vs. local provider-centric motif structure (and rules out inadvertent split contamination).

3. **Chronological Forward-Chaining Validation (Deployment Simulation):**
   - Train only on snapshots $t \le t_{\text{train}}$ (e.g., first 6–8 months of the dataset date span `[VERIFY exact span]`), validate on $t_{\text{val}}$, and replay inference strictly forward on unseen future windows $t > t_{\text{val}}$ to test temporal generalization and drift resilience.

### 4.2 Primary Evaluation Metrics

Because `PotentialFraud` is heavily imbalanced, **Accuracy is excluded as a headline metric** (reported at most in an appendix footnote).

| Metric Category | Metric | Formal Definition / Operational Meaning | Notes |
| :--- | :--- | :--- | :--- |
| **Primary Ranking** | **PR-AUC (Average Precision)** | Area under Precision–Recall curve over test providers | **Headline metric**; sensitive to minority-class precision under heavy imbalance |
| **Secondary Ranking** | **ROC-AUC** | Probability a random fraud provider ranks above a random benign provider | Comparable to legacy literature (e.g., Ref-4); interpret alongside prevalence |
| **Calibration** | **Brier Score & ECE** | $\frac{1}{N}\sum(\hat{y}_p - y_p)^2$; Expected Calibration Error (10 bins) | Essential before operational risk-tiering or thresholding |
| **Thresholded** | **F1-score (Fraud & Macro), MCC, Precision, Recall** | Threshold $\theta^*$ chosen **strictly on validation set** (e.g., max F1 or target Recall@fixed FPR) | Never tune $\theta^*$ on the test set |
| **Auditor Capacity** | **Precision@K, Recall@K, Lift@K** | Fraction of top-$K$ ranked providers that are truly fraudulent; $K \in \{10, 25, 50, 100\}$ (and top $1\%, 5\%, 10\%$) | Directly reflects fixed SIU investigator audit queue capacity |
| **Exposure Proxy** | **Synthetic Reimb. Captured@K** | Share of total synthetic `InscClaimAmtReimbursed` from fraud providers within top-$K$ | Explicitly labeled *synthetic reimbursement units* (NOT real dollar savings) |
| **Early Detection** | **AUEC** (*Area Under Earliness Curve*) | Trapezoidal integral of PR-AUC across prefix budgets $k \in \{10, 20, 30, 50, 75, 100\}\%$ (and $\Delta T$ months) | Summarizes early-stage detection dominance in one scalar |
| **Early Detection** | **Detection Delay** ($\Delta t_p$) & **Earliness Score** | First causal step $t_{\text{alert}}(p) = \min\{t : \hat{y}_p(t) \ge \theta^*\}$ (persisting $\ge r$ windows, e.g., $r=1$ or $2$); delay $= t_{\text{alert}}(p) - t_0(p)$; earliness $= 1 - \frac{t_{\text{alert}}(p) - t_0(p)}{T_p - t_0(p)}$ | Report conditional on detected fraudsters **together with** fraction detected (recall) & benign false-alarm rate |
| **Alert Stability** | **Flip Rate** | Frequency of $\hat{y}_p(t)$ oscillating across $\theta^*$ between consecutive snapshots | Operational metric preventing investigator alert fatigue |
| **Explainability** | **$Fidelity+$** | $\frac{1}{|\mathcal{P}_{\text{exp}}|}\sum_p \left(\hat{y}_p(\mathcal{G}_p) - \hat{y}_p(\mathcal{G}_p \setminus \mathcal{G}_p^{\text{exp}})\right)$ | **Higher is better:** removing explanation drops confidence |
| **Explainability** | **$Fidelity-$** | $\frac{1}{|\mathcal{P}_{\text{exp}}|}\sum_p \left(\hat{y}_p(\mathcal{G}_p) - \hat{y}_p(\mathcal{G}_p^{\text{exp}})\right)$ | **Lower is better:** keeping *only* explanation preserves confidence |
| **Explainability** | **Characterization Score** | Harmonic mean of $Fidelity+$ and $(1 - Fidelity-)$ (with valid bounds check) | Balanced faithfulness summary |
| **Explainability** | **Sparsity** | $1 - \frac{|\mathcal{E}_p^{\text{exp}}|}{|\mathcal{E}_p^{\text{comp}}|}$ | **Higher is better:** compact, auditable subgraphs (always plot Fidelity–Sparsity curves!) |

*Statistical Rigor:* Run **5 random seeds** per fold (25 total runs across 5-fold CV, or 5 seeds on fixed chronological replay). Report `mean ± std`, **95% paired bootstrap confidence intervals** (10,000 resamples) for PR-AUC/AUEC/Precision@K, and **paired significance tests** (DeLong test for ROC-AUC; paired permutation/bootstrap test for PR-AUC; Wilcoxon signed-rank across folds) with **Holm–Bonferroni correction** for multiple pairwise comparisons against E-THGN.

### 4.3 Required Baselines (Matched Splits & Tuning Budgets)

| # | Baseline Model | Input Representation | Purpose in Comparison |
| :---: | :--- | :--- | :--- |
| **B1** | **Logistic Regression** (L2, class-weighted) | Provider-level aggregated tabular features (Ref-4 style) | Linear interpretable floor |
| **B2** | **LightGBM & XGBoost** | Provider-level aggregated tabular features + **causal snapshot stats** (evaluated at identical cutoffs $t_{\text{cut}}$) | Strongest flat tabular SOTA baseline |
| **B2+** | **XGBoost + Handcrafted Graph Features** | B2 features + causal centrality, degree, shared-`Phy`/shared-`B` overlap counts, PageRank | *Crucial reviewer-proofing baseline:* separates **end-to-end message passing** from static engineered graph features |
| **B3** | **Static Homogeneous GraphSAGE & GAT** | Projected homogeneous `Provider–Provider` graph (edges weighted by shared `B`/`Phy`, collapsed $\le t_{\text{cut}}$) | Isolates value of **heterogeneity** & explicit node types |
| **B4** | **Static Heterogeneous R-GCN & HAN** | Full HIN schema $\mathcal{G}_{\le t_{\text{cut}}}$ (collapsed over time) | Isolates value of **temporal dynamics** & **HGT** attention |
| **B5** | **Temporal Homogeneous TGN** (or DySAT) | Dynamic homogeneous `Provider–Beneficiary` (or projected `P–P`) event stream | Isolates value of **heterogeneity inside temporal modeling** |
| **P1** | **Proposed E-THGN (HGT + Causal Transformer)** | Snapshot sequence $\{\mathcal{G}_t\}_{t \le t_{\text{cut}}}$ + Focal/weighted BCE + XAI reg. | Primary proposed method |
| **P2** | **E-THGN-Mem (Hetero-TGN variant)** *(optional)* | Continuous-time stream $\mathcal{S}_{\le t_{\text{cut}}}$ | Evaluates discrete snapshots vs. continuous-time memory |

*Fair Tuning Protocol:* Allocate equal hyperparameter search budget (e.g., Optuna Bayesian search, 30–50 trials on inner validation PR-AUC) across B2, B2+, B3, B4, B5, and P1/P2. Record exact search spaces, winning hyperparameters, parameter counts, and wall-clock training/inference times.

### 4.4 Ablation Studies & Robustness Stress Tests

1. **Architectural Component Ablations** (hold splits, seeds, and loss fixed):
   - `E-THGN w/o Temporal Module` (collapse $\{\mathcal{G}_t\}_{t \le t_{\text{cut}}}$ to single static HIN)
   - `E-THGN w/o Physician Nodes` (drop `Phy` and `attended_by`/`operated_by`/`other_phy`)
   - `E-THGN w/o Beneficiary Nodes` (drop `B` and `for_bene`)
   - `E-THGN w/o Diagnosis & Procedure Nodes` (move codes to flat TF-IDF/SVD vector on $P$)
   - `E-THGN w/o Claim Reification` (direct projected multi-edges between $P, B, Phy, D, Pr$)
   - `E-THGN w/o Explainability Regularization` ($\lambda_{\text{sp}} = \lambda_{\text{ent}} = \lambda_{\text{sm}} = 0$)
   - `E-THGN w/o Dynamic Feature Deltas` (structural message passing only vs. full fusion)
2. **Imbalance & Loss Ablations:** Unweighted BCE vs. Class-Weighted BCE vs. Focal Loss ($\gamma \in \{1, 2\}$) vs. nnPU sensitivity ($\pi_p \in \{0.06, 0.10, 0.15, 0.20\}$).
3. **Temporal Granularity & Windowing:** Bi-weekly (14d) vs. Monthly (30d) vs. Quarterly (90d); Cumulative vs. Sliding ($W \in \{2, 3, 6\}$ months); Regime A (post-adjudication) vs. Regime B (open-claim start date).
4. **Observation Horizon Sweep:** $k \in \{10, 20, 30, 50, 75, 100\}\%$ and $\Delta T \in \{1, 2, 3, 6, 9, 12\}$ months, plotting PR-AUC curves and Detection Delay vs. False-Alarm Rate.
5. **Adversarial / Perturbation & Data-Quality Stress Tests:**
   - *Synthetic Collusion-Injection Test:* Because Ref-1 lacks explicit ground-truth *ring-membership IDs*, inject controlled synthetic motifs (patient-churn loops, shared-physician kickback triads, synchronized upcoding bursts) into held-out benign providers to directly measure motif recall and explainer **ring-recovery IoU / Precision@K on injected edges**!
   - *Missing Physician ID Dropout:* Randomly mask 10%, 25%, 50% of `AttendingPhysician`/`OperatingPhysician` edges to assess operational robustness under incomplete claims data.
   - *Label-Noise / Delayed-Audit Simulation:* Flip 5%, 10%, 20% of positive training labels to negative (simulating undetected fraud) and track PR-AUC degradation.

### 4.5 Reporting Table Template (Placeholders Only — Zero Fabricated Scores)

| Model | PR-AUC (100%) | PR-AUC (30%) | AUEC | ROC-AUC (100%) | F1 (Val-$\theta^*$) | P@50 | R@50 | Mean Delay (mo) | $Fidelity+$ | $Fidelity-$ | Sparsity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Logistic Regression | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | N/A | N/A | N/A |
| B2: LightGBM | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | N/A | N/A | N/A |
| B2: XGBoost | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | N/A | N/A | N/A |
| B2+: XGBoost + Graph Stats | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | N/A | N/A | N/A |
| B3: Static GraphSAGE | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| B3: Static GAT | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| B4: Static R-GCN | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| B4: Static HAN | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| B5: Temporal Homog. TGN | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **P1: E-THGN (Ours)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **P2: E-THGN-Mem (Opt.)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 4.6 Computational Complexity & Reproducibility Requirements

- **Neighbor Sampling:** Use `HGTLoader` / `NeighborLoader` with fanout caps per relation (e.g., `[15, 10]` per hop) to keep peak VRAM bounded on a single mid-range GPU (16–24 GB VRAM) and prevent popular diagnosis/beneficiary hubs from stalling mini-batches.
- **Reproducibility Artifacts:** Pin PyTorch, PyTorch Geometric (or DGL), LightGBM/XGBoost, scikit-learn, and Optuna versions; log exact git commit SHA, random seeds, dataset SHA-256 checksums, fold assignments (CSV/JSON), and wall-clock/peak-memory profiles.
- **Recommended Codebase Layout:** `src/data/` (schema audit, causal builder), `src/models/` (baselines, HGT/HAN/R-GCN, causal temporal encoder), `src/explain/` (Hetero-PGExplainer, causal IG, window drop, case card renderer), `src/eval/` (leakage checks, metrics, bootstrap tests, synthetic motif injector), `configs/` (YAML experiment specs).

---

## 5. Publication Readiness Check (*Discover Applied Sciences*, Springer Nature)

### 5.1 Draft Structured Abstract (212 words; target 150–250 words)

> **Background:** Coordinated healthcare insurance fraud frequently operates through evolving collusion rings involving providers, physicians, beneficiaries, and billing-code clusters. Conventional provider-level tabular classifiers aggregate claims into static summaries, obscuring cross-entity relationships, temporal billing bursts, and early-stage warning signals required by investigators.
>
> **Methods:** We formulate early provider fraud detection on a synthetic four-table Medicare-style relational benchmark (derived from the CMS DE-SynPUF structural paradigm; Mendeley DOI: 10.17632/552r52kmgb.1) as inductive classification over a strictly causal temporal heterogeneous information network (HIN). The proposed Explainable Temporal Heterogeneous Graph Network (E-THGN) represents providers, physicians, beneficiaries, claims, diagnoses, and procedures via claim-reified typed relations, encoding multi-relational neighborhoods with a Heterogeneous Graph Transformer and modeling ordered claim snapshots with causal self-attention and class-imbalance-aware loss. A two-level explainability module pairs perturbation-validated subgraph attribution with counterfactual temporal window and feature-shift analysis to generate investigator-ready audit summaries. Evaluation enforces provider-level, leakage-free splits across prefix observation horizons without future-edge access.
>
> **Results:** Upon execution, comparative performance will be reported against linear, gradient-boosted (including handcrafted graph statistics), static homogeneous/heterogeneous GNN, and temporal homogeneous baselines using PR-AUC, AUEC, Precision@K, Detection Delay, and explanation Fidelity+/Fidelity−/Sparsity `[INSERT VERIFIED EXPERIMENTAL SUMMARY POST-EXECUTION]`.
>
> **Conclusions:** By integrating multi-relational collusion structure, causal temporal earliness, and auditable explanations, this framework establishes a reproducible, privacy-preserving blueprint for human-in-the-loop Special Investigation Unit triage on synthetic claims benchmarks.

*Abstract Self-Check:* 212 words (including section labels; within Springer's 150–250 word window); no references, figures, or tables cited; no fabricated metrics; clearly separates protocol framing from post-execution results placeholder; avoids epidemiological claims on synthetic data.

### 5.2 Novelty Contributions (5 Bulleted, Reviewer-Defensible Claims)

- **Claim-Reified Temporal HIN Formulation for Coordinated Fraud:** We formalize coordinated fraud motifs (patient-churning loops, shared-physician kickback triads, synchronized upcoding bursts, and template billing) over a causal, claim-reified temporal HIN $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \tau, \phi)$ that preserves multi-way co-occurrence, physician roles, and exact timing without introducing missing-value mega-hubs.
- **Strictly Causal Early-Detection Evaluation Protocol:** We eliminate claim-level and future-edge leakage via stratified inductive provider splits, an entity-disjoint stress test, dual adjudication-time visibility regimes (post-adjudication vs. open-claim), and multi-horizon replay ($k\%$, $\Delta T$ months, global calendar cutoff), summarized via the Area Under the Earliness Curve (AUEC) and Detection Delay.
- **Coupled Heterogeneous–Temporal Architecture under Severe Imbalance:** We design E-THGN, uniting relation-aware heterogeneous message passing (HGT) with relative-time causal sequence encoding, multi-horizon prefix supervision, and systematic imbalance/PU-learning sensitivity analysis (weighted BCE, Focal Loss, nnPU).
- **Two-Level, Faithfulness-Validated Investigator Explainability:** Rather than equating raw attention weights with explanations, we combine perturbation-validated subgraph attribution (Hetero-PGExplainer / GNNExplainer) with counterfactual temporal occlusion and Integrated Gradients, quantitatively audited via $Fidelity+$, $Fidelity-$, Characterization Score, and Sparsity, and rendered into structured SIU Audit Case Cards.
- **Controlled Synthetic Ring-Recovery & Robustness Benchmarking:** Alongside real-label benchmark performance, we introduce a controlled synthetic collusion-injection test, missing-physician dropout test, and simulated delayed-audit label-noise benchmark to directly measure ring-recovery fidelity where explicit ground-truth collusion-ring IDs are absent.

### 5.3 Indexing Keywords

1. Healthcare fraud detection
2. Temporal heterogeneous graph neural networks
3. Explainable artificial intelligence
4. Early anomaly detection
5. Collusion network analysis
6. Class-imbalanced learning
7. Synthetic Medicare claims

> **Journal Formatting Note:** *Discover Applied Sciences* / Springer *Discover* portals commonly request **4–6 keywords** `[VERIFY exact submission-portal cap at upload]`. If capped at 6, omit item 7 (`Synthetic Medicare claims`) from the keyword box and keep `DE-SynPUF / synthetic claims` prominent in the abstract and methods. Also avoid repeating verbatim title words unnecessarily if optimizing for Scopus/Google Scholar discovery.

### 5.4 Limitations & Ethical / Synthetic-Data Disclaimer

1. **Synthetic Data Provenance & External Validity:** The primary benchmark schema reflects CMS DE-SynPUF-style synthetic Medicare claims (Parts A & B) rather than real, adjudicated Research Identifiable Files (RIFs). Synthetic generation breaks or alters true population-level clinical, demographic, and billing correlations to guarantee zero Protected Health Information (PHI) exposure. Consequently, **no claims may be drawn regarding real-world fraud prevalence, clinical epidemiology, or exact CMS monetary recovery**. Model transfer to real payer data requires re-validation under institutional IRB/data-use agreements, domain-shift adaptation, and local coding-system updates (e.g., ICD-10-CM/PCS vs. legacy ICD-9-CM `[VERIFY dataset code version]`).
2. **Literature Anchor Transparency — Iowa State Reference (`126e0630-b3e4-4e71-970e-93e984d4c6db`):** At the time this blueprint was drafted, the specific metadata, authorship, publication year, dataset variant, modeling methodology, and reported metrics of `https://dr.lib.iastate.edu/entities/publication/126e0630-b3e4-4e71-970e-93e984d4c6db` could **not** be independently retrieved or verified (`[VERIFY]`). No technical claims, numerical baselines, or comparative statements may cite this record until the authors directly inspect the full PDF and record exact bibliographic details.
3. **Label Granularity & Unobserved Fraud (PU Regime):** Binary `PotentialFraud` labels exist only at the *provider* level—not at individual claims, physicians, or collusion rings. Therefore, (a) a flagged provider's history likely mixes fraudulent and legitimate claims (weak supervision / multiple-instance noise), (b) unflagged providers (`No`) may contain undetected fraudsters (positive-unlabeled bias), and (c) ring-level explanation accuracy can only be measured directly via synthetic collusion injection or expert human audit, not ground-truth ring labels inside Ref-1.
4. **Temporal Horizon & Non-Stationarity:** CMS DE-SynPUF spans a bounded historical window (`2008–2010` for canonical DE-SynPUF `[VERIFY exact date span in Ref-1]`). Models evaluated inside a fixed window cannot by themselves prove robustness to multi-year regulatory shifts, policy changes (e.g., telehealth expansion, DRG updates), or **adversarial adaptation** by organized fraud networks deliberately altering referral cadence or physician rotation to evade detection.
5. **Explainability Assumptions & Over-Reliance Risk:** Subgraph perturbation explainers (`GNNExplainer`/`PGExplainer`) face distribution-shift artifacts (masked subgraphs are out-of-distribution relative to full graphs), and raw attention weights are not guaranteed to be causally faithful. Quantitative $Fidelity+$/$Fidelity-$ scores measure *model* faithfulness, not *legal* proof of intent or fraud.
6. **Ethical Governance & Human-in-the-Loop Requirement:** Automated risk scores from healthcare fraud models carry severe fairness, false-accusation, and access-to-care risks—rural or safety-net providers treating high-complexity/chronic cohorts can resemble statistical outliers. Accordingly, **E-THGN is strictly scoped as a human-in-the-loop triage decision-support tool for Special Investigation Units (SIUs)**. It must **never** be deployed for automated claim denial, reimbursement clawback, or legal enforcement without independent clinical and forensic review, plus subgroup error-rate auditing across provider size, rural/urban proxy, and state cohorts.

### 5.5 Mandatory *Discover Applied Sciences* Submission Declarations Checklist

*Discover Applied Sciences* requires explicit back-matter declaration sections `[VERIFY exact wording in latest Springer template]`:

- [ ] **Ethics Approval & Consent to Participate:** State clearly that the study uses publicly available, fully synthetic/de-identified benchmark data (no human subjects or PHI); confirm whether institutional waiver applies `[VERIFY]`.
- [ ] **Competing Interests:** Declare financial and non-financial conflicts of interest.
- [ ] **Funding:** Specify grant numbers or "No funding was received."
- [ ] **Data Availability:** Link Mendeley DOI `10.17632/552r52kmgb.1` and CMS DE-SynPUF docs, noting any exact subset/preprocessing scripts and checksums.
- [ ] **Code Availability:** Public repository URL (archived via Zenodo DOI at acceptance) containing preprocessing, training, evaluation, and explainability scripts.
- [ ] **Author Contributions:** CRediT roles for all authors.
- [ ] **AI/LLM Disclosure:** Comply with Springer Nature's current policy on declaring generative AI assistance during drafting or editing `[VERIFY current policy]`.

---

## Appendix A: Verification & Fact-Check Register

| Item | Status | Required Action Before Manuscript Submission |
| :--- | :---: | :--- |
| Mendeley DOI `10.17632/552r52kmgb.1` exact files, row counts, column spellings (`Bene_ID`/`BeneID`, `County`/`Country`, `OtherPhysician`, `DeductibleAmtPaid`), class balance, date range, ICD version | `[VERIFY]` | Download archive, record SHA-256, run `scripts/audit_schema.py`, paste exact summary stats table into Section 2/4 |
| Exact lineage linking `10.17632/552r52kmgb.1` to CMS DE-SynPUF (2008–2010) sample(s) | `[VERIFY]` | Inspect dataset description/license and cite exact provenance accurately |
| Iowa State Digital Repository UUID `126e0630-b3e4-4e71-970e-93e984d4c6db` (author, title, year, models, results) | `[VERIFY]` | Open URL directly, download PDF, extract verified metadata & BibTeX entry (do *not* assume identity with unrelated repository theses) |
| GitHub `rohansoni634/Healthcare-Provider-Fraud-Detection-Analysis` (commit SHA, features, split method, models, scores) | `[VERIFY]` | Clone/inspect notebooks, document exact baseline parity and differences |
| *Discover Applied Sciences* exact JCR/Scopus quartile, keyword limit, structured vs. unstructured abstract preference, LaTeX template | `[VERIFY]` | Check journal homepage author guidelines immediately prior to submission |
| All external paper citations (HGT, HAN, R-GCN, TGN, DySAT, GNNExplainer, PGExplainer, Focal Loss, nnPU, Integrated Gradients, GraphSAGE, GAT, LightGBM, XGBoost) | `[VERIFY]` | Add verified BibTeX entries (authors, venue, year, DOI) only after checking primary sources |

---

## Appendix B: Peer-Reviewer Red-Team Checklist (Pre-Empting Q1/Q2 Rejections)

1. **"Is the gain actually from GNN message passing or just extra graph features?"** → Answered by **B2+ (XGBoost + handcrafted graph features)**.
2. **"Did you leak future claims or test providers into training?"** → Answered by **Provider-level GroupKFold, train-only pre-cutoff scalers/vocab, Regimes A & B, and entity-disjoint stress test**.
3. **"Does `$k\%$` prefix evaluation leak total claim count `$L_p$`?"** → Answered by pairing `$k\%$` with **online-deployable $\Delta T$-month and global calendar replay $t_{\text{cal}}$**.
4. **"Why claim attention weights explain fraud?"** → Answered by **perturbation-based Hetero-PGExplainer + counterfactual temporal occlusion + $Fidelity+$/$Fidelity-$/Sparsity$ curves**.
5. **"How do you validate collusion-ring detection without ring-level labels?"** → Answered by **controlled synthetic collusion-injection stress test** measuring ring-recovery IoU.
6. **"Why treat `NULL` physician IDs as nodes or ignore missingness?"** → Answered by **explicitly forbidding `NULL` mega-hub nodes** + encoding missingness flags + **physician-dropout stress test**.
7. **"What if `PotentialFraud = No` contains undetected fraud?"** → Answered by **nnPU sensitivity analysis** and **label-noise flip stress test**.
8. **"Are synthetic Medicare dollar savings overstated?"** → Answered by **strict synthetic-unit framing** and zero epidemiological/policy-savings claims.
9. **"Are improvements statistically significant over random variance?"** → Answered by **5 seeds × 5 folds, 95% paired bootstrap CIs, DeLong/Wilcoxon tests, Holm–Bonferroni correction**.
10. **"Can a real SIU investigator use the output?"** → Answered by **top-$K$ queue metrics (P@K, R@K, Lift@K), probability calibration (Brier/ECE), flip-rate stability, and compact SIU Audit Case Cards**.

---

## Appendix C: Phased Execution Roadmap

1. **Phase 1 — Audit & Data Integrity:** Download Ref-1, inspect Ref-3 and Ref-4 directly, clear every `[VERIFY]` tag in Appendix A, produce verified EDA table & schema tests (unit tests asserting zero `NULL` hubs, zero future-timestamp edges, zero train/test provider overlap).
2. **Phase 2 — Leakage-Free Baselines:** Build B1, B2, B2+ across 5-fold inductive splits and horizons ($k\%$, $\Delta T$, $t_{\text{cal}}$); lock benchmark harness and metric logger.
3. **Phase 3 — Static & Homogeneous Graph Baselines:** Implement B3 (GraphSAGE/GAT), B4 (R-GCN/HAN), and B5 (temporal homogeneous TGN) with matched Optuna budgets.
4. **Phase 4 — E-THGN Core & Ablations:** Train P1 (HGT + Causal Transformer, plus optional P2 Hetero-TGN), run full ablation suite, imbalance/nnPU sweep, and Regime A vs. B comparison.
5. **Phase 5 — Explainability & Stress Tests:** Run Hetero-PGExplainer + causal window occlusion + IG, evaluate Fidelity–Sparsity curves, execute synthetic collusion injection, missing-physician dropout, and label-noise tests; generate anonymized SIU Audit Case Cards.
6. **Phase 6 — Statistical Verification & Manuscript Drafting:** Compute paired CIs and significance tests, replace every `TBD` and `[INSERT VERIFIED EXPERIMENTAL SUMMARY]` with verified outputs, run final Springer Nature formatting & AI-disclosure check, and prepare submission package.
