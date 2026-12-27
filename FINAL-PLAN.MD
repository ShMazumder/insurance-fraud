# FINAL-PLAN.MD (v2) — Locked Pre-Implementation Research Blueprint

**Working Title:** *Explainable Temporal Heterogeneous Graph Learning for Early Detection of Potentially Coordinated Healthcare Insurance Fraud*  
**Target Journal:** *Discover Applied Sciences* (Springer Nature; verify exact quartile, keyword cap, and formatting rules immediately prior to submission `[VERIFY]`)  
**Status:** **LOCKED v2** (post-comparison synthesis + Claude technical review fixes — see [VERDICT.MD](file:///Users/rohansmac/Documents/projects/insurance-fraud/VERDICT.MD))  
**Date Locked:** 27 December 2026  
**Integrity Rule:** Zero fabricated numbers, citations, DOIs, or dataset counts. Every unverified external/raw-data detail carries `[VERIFY]` until resolved in Phase 0.

---

## 0. Verification Register & Data Provenance Guardrails

### 0.1 Reference Anchors & Literature Status

| Anchor | Identifier / Citation | Role | Status |
| :--- | :--- | :--- | :--- |
| **Data-1** | Zhou, T. (2024). *HEALTHCARE PROVIDER FRAUD DETECTION ANALYSIS*, Mendeley Data v1, DOI: `10.17632/552r52kmgb.1` (CC BY 4.0, published `2024-04-12`) | Primary 4-table benchmark dataset | **Verified & SHA-256 matched:** `5,410` providers (`506` pos = `9.353%`), `138,556` beneficiaries, `40,474` IP + `517,737` OP claims (`558,211` total, `0` dups, `0` IP∩OP ID collisions), `100,737` unique physicians, `11,014` diag / `1,324` proc codes (ICD-9-CM style), dates `2008-11-27`–`2009-12-31` (`2009-01`–`2009-12` full coverage; `1` claim in `2008-12` under Regime A). Exact label adjudication & DE-SynPUF lineage still undocumented (**`[VERIFY]`**). |
| **Doc-1** | CMS *Medicare Claims Synthetic Public Use Files (DE-SynPUF)* (`cms.gov/.../medicare-claims-synthetic-public-use-files`) | Schema semantics (`CLM_FROM_DT`, `CLM_THRU_DT`) & synthetic-data caution | Confirmed CMS warns DE-SynPUF has limited inferential value; exact link from Data-1 to DE-SynPUF **`[VERIFY]`** |
| **Lit-1** | Iowa State Digital Repository UUID `126e0630-b3e4-4e71-970e-93e984d4c6db` | Prompt literature anchor | **Unindexed / unretrieved.** Do NOT cite any claim, title, method, or metric until PDF is read in full **`[VERIFY]`** |
| **Repo-1** | GitHub: `rohansoni634/Healthcare-Provider-Fraud-Detection-Analysis` | Historical tabular baseline reference | **Verified at commit `281e9b5eb25699093e3cf618e39102a4bbb72f5e` (`2020-10-10`):** Kaggle origin, horizontal outer merge, `DOD`/annual-amt leakage, test-set `Normalizer().fit(...)` bug, claim-level random split, 70-tree stacked ensemble (quarantined from main table; see [PHASE0_AUDIT.md](file:///Users/rohansmac/Documents/projects/insurance-fraud/reports/PHASE0_AUDIT.md)). |
| **Lit-2** | Yoo, Shin & Kyeong (2023). *Medicare Fraud Detection Using Graph Analysis: A Comparative Study of Machine Learning and Graph Neural Networks*. *IEEE Access*, 11, 88278–88294. DOI: `10.1109/ACCESS.2023.3305962` | Justifies mandatory **B2+ (ML + graph centrality)** baseline | **Verified** |
| **Lit-3** | Curtis et al. (2025). *A review of distinct machine learning classifiers for healthcare fraud detection*. *Journal of Big Data*, 12, 238. DOI: `10.1186/s40537-025-01295-3` | Recent healthcare fraud survey framing | **Verified** |
| **Lit-4** | Lu et al. (2023). *Health insurance fraud detection by using an attributed heterogeneous information network with a hierarchical attention mechanism* (MHAMFD). *BMC Med. Inform. Decis. Mak.*, 23, 62. DOI: `10.1186/s12911-023-02152-0` | Prior HIN fraud baseline context | **Verified** |
| **Lit-5** | Hong et al. (2024). *Health insurance fraud detection based on multi-channel heterogeneous graph structure learning* (MHGSL). *Heliyon*, 10, e30045. DOI: `10.1016/j.heliyon.2024.e30045` | Prior multi-channel HIN context | **DOI verified** *(recheck full PDF metadata `[VERIFY]`)* |
| **Lit-6** | Li, Zhang & Zhang (2023). *Heterogeneous Temporal Graph Neural Network Explainer* (**HTGExplainer**). *CIKM '23*, 1298–1307. DOI: `10.1145/3583780.3614909` | Direct inspiration for Level-1 temporal-heterogeneous explainer | **Verified** |
| **Lit-7** | Foundational methods: **HGT** (Hu et al., *WWW '20*, `10.1145/3366423.3380027`), **TGN** (Rossi et al., `arXiv:2006.10637`), **GNNExplainer** (Ying et al., `arXiv:1903.03894`), **PGExplainer** (Luo et al., `arXiv:2011.04573`); plus **HAN**, **R-GCN**, **DySAT**, **GraphSAGE**, **GAT**, **Focal Loss**, **nnPU**, **Integrated Gradients**, **GraphFramEx** | Architectural, loss, and XAI building blocks | Primary publisher metadata check before submission **`[VERIFY BibTeX]`** |

### 0.2 Hard Framing & Provenance Boundaries

1. **Synthetic / Undocumented Provenance:** Refer to Data-1 as a *public four-table, CMS-style Medicare claims benchmark (Mendeley DOI: `10.17632/552r52kmgb.1`)*—do **not** state as established fact that it was derived from DE-SynPUF unless verified in the downloaded metadata/documentation. Make **zero** claims about real-world Medicare fraud prevalence, clinical epidemiology, or real dollar savings.
2. **Three-Way Claim Boundary:** Maintain this distinction everywhere in the paper:
   - *Provider fraud-risk classification* (directly supported by `PotentialFraud` labels).
   - *Potentially coordinated pattern detection* (exploratory on Data-1; directly ground-truthed **only** in the controlled motif-injection benchmark, §4.4).
   - *Confirmed fraud-ring identification / kickback / upcoding* (**not** established by Data-1; never claim proof of collusion or legal misconduct).
3. **Static Label Reality:** `PotentialFraud` is a static provider-level binary label with **no onset date, no ring ID, no claim-level label, and no adjudication timestamp**. Therefore:
   - *"Early detection"* on Data-1 means **identifying an eventually flagged provider from a shorter observed claim history**.
   - Use **`time-to-first-alert`** ($D_{\text{obs}}$) on Data-1; reserve **`true detection delay from onset`** exclusively for the motif-injection experiment.

---

## 1. Problem Formulation, Notation & Research Questions

### 1.1 Unified Mathematical Notation

No symbol overloading is permitted across sections ($\mathcal{R}$ strictly denotes **relation types**, never procedures):

- **Temporal Heterogeneous Information Network (HIN):** At discrete snapshot $t \in \{1, \dots, T\}$,
  $$\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \tau, \phi), \qquad \tau: \mathcal{V}_t \to \mathcal{A}, \qquad \phi: \mathcal{E}_t \to \mathcal{R}$$
  with node types $\mathcal{A} = \{P, Phy, B, C, D, Pr\}$ (Provider, Physician, Beneficiary, Claim, Diagnosis, Procedure) and edge relation triples $\psi(e) = (\tau(u), \phi(e), \tau(v))$, timestamp $s_{\text{vis}}(e)$, and edge feature vector $\mathbf{e}_{uv}(t) \in \mathbb{R}^{d_r}$.
- **Cumulative Causal Graph:** $\mathcal{G}_{\le t_{\text{cut}}} = (\mathcal{V}_{\le t_{\text{cut}}}, \mathcal{E}_{\le t_{\text{cut}}}, \tau, \phi)$ containing *strictly* entities and events with $s_{\text{vis}}(e) \le t_{\text{cut}}$.
- **Provider Label & Objective:** For $p \in \mathcal{V}^P$, $y_p \in \{0, 1\}$ (`PotentialFraud`: No=0, Yes=1). Given cutoff $t_{\text{cut}}$, learn a calibrated risk score:
  $$\hat{y}_{p, t_{\text{cut}}} = f_\theta\!\left(p, \{\mathcal{G}_t\}_{t \le t_{\text{cut}}}\right) \in [0, 1]$$
  paired with a two-level explanation $(\mathcal{G}_p^{\text{exp}}, \mathbf{a}_p^{\text{temp}}, \mathbf{a}_p^{\text{feat}})$.

### 1.2 Research Questions (Falsifiable — Do Not Pre-Assume GNN Wins)

Because Yoo et al. (2023) showed conventional ML with graph centrality can beat GNNs, frame the study around **testing hypotheses**, not assuming superiority:

- **RQ1 (Relational Value):** Does end-to-end heterogeneous message passing outperform both strong flat tabular models (LightGBM/XGBoost) *and* centrality/motif-augmented XGBoost (**B2+**) under leakage-free inductive provider splits?
- **RQ2 (Temporal Earliness):** Does causal temporal sequence modeling improve PR-AUC, AUEC, and time-to-first-alert at restricted early horizons ($\Delta T \in \{1, 2, 3\}$ months) compared with static collapsed HINs using identical information up to $t_{\text{cut}}$?
- **RQ3 (Explainability Faithfulness & Ring Recovery):** Do perturbation-validated, temporal-heterogeneous explanations achieve higher $Fidelity+$ / lower $Fidelity-$ than random equal-size subgraphs, and recover held-out injected coordination motifs (vs. legitimate look-alike clusters)?
- **RQ4 (Operational Robustness):** How sensitive are rankings and alerts to timestamp visibility (`end-of-service` vs. `+30d lag` vs. `open-claim start`), missing physician IDs, untimestamped beneficiary attributes, and potential undetected positives (PU noise)?

### 1.3 Candidate Coordination Motifs (Review Signals, Not Proof of Collusion)

For provider $p$ in window $(t - W, t]$, let $C_t(p)$, $B_t(p)$, and $Phy_t(p)$ be its claims, beneficiaries, and physicians. Normalize motif counts against **degree-preserving, time-stratified randomized null graphs** before treating them as anomalous (frequent codes/physicians naturally create dense hubs):

1. **Patient-Churning Loops:** Beneficiaries traversing $P_1 \to C_1 \to B \to C_2 \to P_2 \to \dots \to P_1$ with inter-claim gaps $\Delta s \le \delta_{\text{churn}}$ (e.g., 7–14 days). Metric: share of $B_t(p)$ participating in closed cycles.
2. **Synchronized Billing Bursts:** Linked providers spiking together above past peer/self baselines:
   $$s_{pq,t} = \mathbb{1}[z_{p,t} > \kappa \wedge z_{q,t} > \kappa] \cdot J\!\left(B_t(p) \cup Phy_t(p),\; B_t(q) \cup Phy_t(q)\right)$$
   where $z_{p,t}$ is the causal reimbursement z-score and $J$ is Jaccard overlap. *(Proxy only — true upcoding requires clinical ground truth.)*
3. **Shared-Physician Triads & Role Swapping:** Physicians acting across multiple providers (e.g., `Attending` at $p_1$, `Operating` at $p_2$) with overlapping beneficiary cohorts in $|s(c_1) - s(c_2)| \le \delta_{\text{sync}}$. *(Could reflect legitimate referrals or rural care.)*
4. **Code-Template Reuse:** Unusually low diagnosis/procedure entropy $H_{p,t} = -\sum_x q_{p,t}(x)\log q_{p,t}(x)$ or high cross-provider rare-code cluster similarity repeated across unrelated chronic-condition profiles.

---

## 2. Canonical Data Pipeline, Graph Schema & Temporal Protocol

### 2.1 Data Preprocessing & Integrity Rules (Mandatory)

1. Load and SHA-256 hash the 4 raw tables; standardize column aliases (`Bene_ID`/`BeneID`, `County`/`Country`, `ChronicCond_*` encoding `{1,2}` vs `{0,1}` `[VERIFY]`).
2. **Vertical Claim Union (NEVER Horizontal Outer Merge):** Align Inpatient and Outpatient schemas, add `is_inpatient`, prefix `ClaimID` with `IP_`/`OP_` if collisions exist `[VERIFY]`, and **vertically concatenate**. Deduplicate exact duplicates.
3. Join `Beneficiaries` on `Bene_ID` and `Provider Labels` separately on `Provider` (never leak labels into claim/node tables).
4. **Mandatory Audit Table:** Unique counts (providers, beneficiaries, physicians by role, IP/OP claims, diagnoses, procedures), class balance, missing physician rates, date min/max/anomalies (`ClaimEndDt < ClaimStartDt`), ICD code version `[VERIFY]`, and duplicates.
5. **Prohibited Features:** Exclude `DOD` (date of death), annual reimbursement totals (if present in Beneficiary table), raw entity IDs as numeric values, and test-set/future statistics. **Toggle Beneficiary chronic flags & demographics** (run *with* and *without* — untimestamped-flag leakage & proxy-bias audit).

### 2.2 Claim-Reified HIN + Causal Meta-Edge Shortcuts

**Critical Architectural Fix:** Pure claim reification requires **4 hops** to connect two providers sharing a physician ($P \to C \to Phy \to C' \to P'$). To avoid 4-layer oversmoothing while keeping multi-way claim fidelity, the primary graph combines **claim-reified core edges** with **two causal typed shortcut edges** (updated strictly from events with $s_{\text{vis}} \le t$):

#### Node Types $\mathcal{A} = \{P, Phy, B, C, D, Pr\}$

| Symbol | Node | Static / Intrinsic Features | Causal Dynamic Features ($\le t_{\text{cut}}$, train-only scaling) |
| :---: | :--- | :--- | :--- |
| $P$ | Provider | **No ID-memorizing embedding** (inductive!); IP/OP activity flags seen up to $t$ | Window & cumulative claim count, IP ratio, log-mean/median/IQR/std/max reimbursement (synthetic units), LOS mean/std, unique $B$/$Phy$/$D$/$Pr$, repeat-visit ratio, `attending==operating` rate, missing-physician rate, $H_D$, $H_{Pr}$, $\Delta$ vs. $t-1$, peer z-score (fit on train $\le t$) |
| $Phy$ | Physician | Role-capability flags (omit `NULL` IDs!) | Window claim count, distinct providers up to $t$, cross-provider entropy, IP/OP ratio, mean log-reimb., role-swap count |
| $B$ | Beneficiary | `Gender`, `State`/`County` *(ablated)*, age at claim (from `DOB` vs. $t$), chronic-condition vector *(ablated)* | Cumulative claims $\le t$, distinct providers visited, inter-claim gap min/mean/std, recent provider switch count |
| $C$ | Claim | `is_inpatient`, diag/proc code counts, `has_attending`/`has_operating`/`has_other`, `attending==operating`, month/quarter $\sin/\cos$ | Regime A: $\log(1+\text{reimb})$ (sign-safe), deductible `[VERIFY]`, claim duration, inpatient LOS. **Regime B masks post-discharge fields.** |
| $D$ | Diagnosis | Train-only SVD/co-occurrence init; rare codes (`freq < m`, e.g. $m=5$) → `UNK` | Trailing train-only frequency, IP propensity, mean log-reimb. (no labels!) |
| $Pr$ | Procedure | Train-only SVD init; rare codes → `UNK` | Trailing train-only frequency, mean log-reimb. (no labels!) |

#### Edge Types $\mathcal{R}$ (All With Reverse Relations)

| Relation $\phi(e)$ | Triple $\psi(e)$ | Edge Attributes $\mathbf{e}_{uv}(t)$ | Notes |
| :--- | :--- | :--- | :--- |
| `billed_by` | $(C, \text{billed\_by}, P)$ | `is_inpatient`, log(reimb) *(Regime A)* | Reified core |
| `for_patient` | $(C, \text{for\_patient}, B)$ | `inter_claim_gap_days` (causal since $B$'s prior claim) | Reified core |
| `attended_by` / `operated_by` / `other_by` | $(C, \text{role}, Phy)$ | Role encoded by relation type; `att==op` flag | Omit missing `Phy`! (Never create `NULL` hub) |
| `has_diagnosis` | $(C, \text{has\_diagnosis}, D)$ | Slot `1–10`, `is_primary`, IDF weight (train $\le t$) | Reified core; cap/down-weight hub codes |
| `has_procedure` | $(C, \text{has\_procedure}, Pr)$ | Slot `1–6`, `is_primary`, IDF weight (train $\le t$) | Reified core; cap/down-weight hub codes |
| `co_bills_phy` *(shortcut)* | $(P, \text{co\_bills\_phy}, Phy)$ | Causal count $\le t$, IP ratio, recency, role-swap count | Enables **2-layer** $P \leftrightarrow Phy \leftrightarrow P'$ passing |
| `shares_bene` *(shortcut)* | $(P, \text{shares\_bene}, B)$ | Causal visit count $\le t$, min gap, recency | Enables **2-layer** $P \leftrightarrow B \leftrightarrow P'$ passing |
| `co_codes_diag` *(shortcut)* | $(P, \text{co\_codes\_diag}, D)$ | Causal count $\le t$, IDF weight (train $\le t$), recency | Enables **2-layer** $P \leftrightarrow D \leftrightarrow P'$ template-reuse passing; cap hub codes (`top-K` / IDF threshold) |
| `co_codes_proc` *(shortcut)* | $(P, \text{co\_codes\_proc}, Pr)$ | Causal count $\le t$, IDF weight (train $\le t$), recency | Enables **2-layer** $P \leftrightarrow Pr \leftrightarrow P'$ passing; cap hub codes |

**Key Metapaths (for HAN baseline, motifs, & explanations):** $P\text{--}B\text{--}P$, $P\text{--}Phy\text{--}P$, $P\text{--}C\text{--}D$, $P\text{--}C\text{--}Pr$, $P\text{--}D\text{--}P$, $P\text{--}Pr\text{--}P$, $Phy\text{--}B\text{--}Phy$, $B\text{--}C\text{--}\{D,Pr\}$.

> **Guardrails:** Fit all scalers (`RobustScaler`), vocabularies, rare-code thresholds, SVD embeddings, and IDF weights **exclusively on training providers with $s_{\text{vis}} \le t_{\text{cut}}$**. Zero `NULL` mega-hubs; zero memorizable `Provider`/`Claim` ID embeddings.

### 2.3 Timestamp Semantics & Early-Detection Horizons

Explicitly separate three timestamps: (1) **service time** (`ClaimStartDt`, `ClaimEndDt`, `AdmissionDt`, `DischargeDt`), (2) **observation/visibility time** ($s_{\text{vis}}$), and (3) **fraud-adjudication time** (unobserved in Data-1). Per CMS DE-SynPUF documentation, `ClaimEndDt` is the last day of service—**not** settlement date.

| Visibility Regime | Rule for $s_{\text{vis}}(C)$ | Fields Visible | Purpose |
| :--- | :--- | :--- | :--- |
| **Regime A (Primary)** | `max(ClaimEndDt, DischargeDt)` (OP: `ClaimEndDt`) | All end-of-service fields (`reimb`, `LOS`, codes) | Prevents leaking payout/LOS before service ends |
| **Regime A+30d (Sensitivity)** | Regime A + 30 days | Same as A, delayed | Simulates unobserved claims-processing/adjudication lag |
| **Regime B (Stress Test)** | `ClaimStartDt` / `AdmissionDt` | **Intake-only fields:** retain only `Provider`, `Bene_ID`, `AttendingPhysician`, `is_inpatient`, start/admission date, prior history, and `ClmAdmitDiagnosisCode` *(verified present: `100.0%` IP, `20.36%` OP)*. **Mask** `ClaimEndDt`, `DischargeDt`, `InscClaimAmtReimbursed`, `DeductibleAmtPaid`, `LOS`, `OperatingPhysician`, `ClmProcedureCode_*`, and final `ClmDiagnosisCode_*` | Simulates strict online open-claim screening at intake without post-admission leakage |

- **Snapshot Partitioning (Primary):** Monthly ($\Delta w = 30$ days; ablate 14d bi-weekly & 90d quarterly). Spatial message passing runs over a rolling-active window $W \in \{1, 3\}$ months (prevents hub bloat) while the `GRU` carries historical state across all prior months $1 \dots t$.
- **Early-Detection Horizons:**
  1. **Online-Deployable Primary:** Fixed provider-relative duration $\Delta T \in \{1, 2, 3, 6, 9, 12\}$ months from $t_0(p)$ (report active-provider coverage alongside PR-AUC), plus **first-$n$ claims** and **global calendar replay** $t_{\text{cal}}$ (freeze entire universe at month $3, 6, 9, 12$).
  2. **Retrospective Sensitivity Only:** First $k\% \in \{10, 20, 30, 50, 75, 100\}$ of $p$'s claims (clearly labeled non-deployable because $L_p$ requires knowing future claim counts). All context edges from *other* providers must also satisfy $s_{\text{vis}}(e) \le t_{\text{cut}}(p)$.

---

## 3. Model Architecture & Two-Level Explainability

### 3.1 Primary Model: `E-THGN` (`2-Layer Edge-Aware HGT + GRU`)

**Why `HGT + GRU` only (tightened scope)?** On the verified **`5,410` providers** and **12 full months (`2009-01`–`2009-12`)**, a lean `GRU` over monthly `HGT` embeddings prevents Transformer/TGN overfitting, handles variable-length/inactive histories cleanly, and keeps compute tractable for one focused paper. (`HGT + Causal Transformer` and `HGT + TGN` are deferred to **future work**, not included in this manuscript.)

```mermaid
flowchart LR
    A["4-Table Schema<br/>(Vertical Union, No Outer Merge)"] --> B["Causal Snapshot Builder<br/>G_1..G_t (s_vis <= t_cut)<br/>Claim-Reified + P-Phy / P-B Shortcuts"]
    B --> C["Type-Specific Encoders<br/>Linear + LayerNorm + GELU"]
    C --> D["2-Layer Edge-Aware HGT<br/>Relation-Specific Attn + Edge Attrs<br/>(Phase 2: Alt Trans / TGN)"]
    D --> E["Provider GRU Memory<br/>s_{p,t} = GRU(s_{p,t-1}, [h_p || x_p || dt || act])"]
    E --> F["Risk Head (MLP + Sigmoid)<br/>Focal / Weighted BCE + Calib."]
    D --> G["Level-1 Structural XAI<br/>Hetero-PGExplainer / HTGExplainer<br/>+ GNNExplainer Cross-Check"]
    E --> H["Level-2 Temporal/Feature XAI<br/>Causal Window Occlusion + IG/SHAP"]
    G --> I["SIU Audit Case Card<br/>(Triage Signal Only)"]
    H --> I
```

1. **Type-Specific Projection:** $\mathbf{h}_v^{(0,t)} = \operatorname{GELU}(\operatorname{LayerNorm}(\mathbf{W}_{\tau(v)}^{\text{in}}\mathbf{x}_v^{(t)} + \mathbf{b}_{\tau(v)}^{\text{in}})) \in \mathbb{R}^d$.
2. **2-Layer Edge-Aware HGT** (Hu et al., 2020; residual gate $\beta_{\tau(v)}$, $H$ heads, relation prior $\mu_{\psi(e)}$, edge projection $\mathbf{W}_{\phi(e)}^E$):
   $$\alpha^h(u,e,v) = \operatorname*{softmax}_{u \in \mathcal{N}_t(v)}\!\left(\frac{\mathbf{K}_u^h \mathbf{W}_{\phi(e)}^{\text{ATT}}(\mathbf{Q}_v^h)^\top \cdot \mu_{\psi(e)}}{\sqrt{d/H}}\right), \qquad \mathbf{m}^h(u,e,v) = \mathbf{V}_u^h \mathbf{W}_{\phi(e)}^{\text{MSG}} + \mathbf{W}_{\phi(e)}^E \mathbf{e}_{uv}(t)$$
   $$\tilde{\mathbf{h}}_v^{(\ell,t)} = \bigoplus_{h=1}^H \sum_{u \in \mathcal{N}_t(v)} \alpha^h(u,e,v)\,\mathbf{m}^h(u,e,v), \qquad \mathbf{h}_v^{(\ell,t)} = \beta_{\tau(v)}\sigma\!\left(\mathbf{W}_{\tau(v)}^{\text{out}}\tilde{\mathbf{h}}_v^{(\ell,t)}\right) + (1-\beta_{\tau(v)})\mathbf{h}_v^{(\ell-1,t)}$$
   *(Do **not** include an unparameterized per-edge scalar mask inside primary HGT; it breaks inductive inference. Test inductive MLP gating only in Ablation A5.)*
3. **Causal Provider GRU Memory:** Pass an explicit `is_active` flag during empty months (never invent claim features) plus relative elapsed time $\Delta t$ (harmonic/scalar):
   $$\mathbf{s}_{p,t} = \operatorname{GRU}\!\left(\mathbf{s}_{p,t-1},\; \left[\mathbf{h}_p^{(L,t)} \,\|\, \mathbf{x}_p^{(t)} \,\|\, \Phi(\Delta t) \,\|\, \text{act}_{p,t}\right]\right), \qquad \hat{y}_{p,t} = \sigma\!\left(\operatorname{MLP}(\mathbf{s}_{p,t})\right)$$
4. **Training Objective & Class Imbalance:**
   - **Multi-horizon supervision:** Train over all valid causal prefixes $t \in \mathcal{T}_p$, weighted equally across providers/horizons (sensitivity check: early-weighting $w(t) = 1/\sqrt{t}$).
   - **Primary loss comparison:** Class-weighted BCE vs. **Focal Loss** $\mathcal{L}_{\text{FL}} = -\alpha_y (1 - p_t)^\gamma \log(p_t)$ ($\gamma \in \{1, 2\}$ tuned on val PR-AUC), **plus post-hoc temperature/Platt scaling on validation set**.
   - **No SMOTE on graphs** (breaks entity identity, temporal order, and relational integrity).
   - **PU-learning sensitivity (`nnPU`):** Test sweeping assumed prior $\pi_p \in \{0.06, 0.10, 0.15, 0.20\}$ as a *sensitivity analysis* (negative labels may contain undetected positives).
   - **Optional XAI regularization (Ablation A5 only):** Inductive edge-gate MLP $m(e) = \sigma(\operatorname{MLP}([\mathbf{h}_u\|\mathbf{h}_v\|\mathbf{e}_{uv}]))$ with $\lambda_1 \overline{m} + \lambda_2 \overline{H(m)} + \lambda_3 \sum_t \|m_t - \operatorname{Align}(m_{t-1})\|_1$ (gentle enough not to suppress genuine regime shifts).

### 3.2 Two-Level Explainability Framework

> **Core Rule:** Raw attention weights are **not** causal explanations. Use HGT/HAN attention strictly as auxiliary internal diagnostics; validate every claim with perturbation-based fidelity and random-subgraph baselines.

- **Level 1 — Structural / Subgraph (*Who & How?*):**
  - Primary scalable explainer (guaranteed fallback): **Hetero-PGExplainer** trained on the frozen `E-THGN`, upgrading to **HTGExplainer-style** heterogeneous + temporal edge re-parameterization (Li et al., CIKM 2023) *if* adaptation to `2L Edge-HGT + GRU` proves clean and stable within budget.
  - Per-instance cross-check: **Hetero-GNNExplainer** on sampled case studies.
  - Enforce **connectivity** and **edge budget** ($|\mathcal{E}_p^{\text{exp}}| \le B_{\max}$, e.g. 15–30 edges) naming implicated `Physician`, `Beneficiary`, and `(Diagnosis, Procedure)` nodes.
- **Level 2 — Temporal / Feature (*When & What Changed?*):**
  - **Causal Temporal Window Occlusion:** Zero/mask snapshot $t'$ in the provider's history and record $\Delta \hat{y}_p(t') = \hat{y}_p(t_{\text{cut}}) - \hat{y}_p^{\setminus t'}(t_{\text{cut}})$.
  - **Feature Attribution:** Integrated Gradients (or SHAP on `x_p` pathway; baseline = train-fold peer-median snapshot vector $\le t_{\text{cut}}$). **Rule:** A behavioral shift (reimbursement z-score jump, $\Delta H_D$, burst velocity, physician-sharing Jaccard) is reported as a trigger **only if occluding that window/group changes the risk score**.
- **Output Artifact:** Structured **SIU Audit Case Card** (Provider ID, cutoff, calibrated score + peer percentile, trigger window & $\Delta \hat{y}$, top motif label, top implicated physicians/beneficiaries/codes, verified feature shifts, and mandatory human-review disclaimer).

---

## 4. Experimental & Evaluation Protocol

### 4.1 Leakage-Free Splitting Strategy

**Strictly forbidden:** Random claim-level splits, resampling before splitting, full-period feature aggregation, or tuning thresholds/scalers/vocab on test data.

1. **Primary (Inductive Provider Split):** 5-fold **Stratified GroupKFold by `Provider` ID** (stratified jointly by `PotentialFraud` × claim-volume quartile), repeated across **5 random seeds** (25 runs). Inside each fold, hold out 15% of training providers as validation for early stopping, Optuna tuning, calibration, and threshold selection. Test providers are attached only at inference (no training labels ever fed as features).
2. **Forward-in-Time Replay:** Train on training providers' claims up to cutoff $t_{\text{tr}}$ (e.g., month 8 `[adjust to verified span]`), validate on $t_{\text{val}}$, test unseen providers on later windows.
3. **Diagnostic Split Audits:**
   - *Entity-Disjoint Stress Test:* Drop cross-split `B`/`Phy` bridges between train and test providers to measure lift from cross-provider links vs. local motifs.
   - *Community-Level Fold Test:* Keep dense provider communities inside the same fold.
   - *Transductive Setting (Secondary, clearly labeled):* Unlabeled test-provider edges visible during training.

### 4.2 Baselines (Equal Tuning Budget, Identical Causal Histories)

| ID | Model | Input / Purpose |
| :--- | :--- | :--- |
| **B0** | Statistical Anomaly Scorer *(+ Repo-1 Repro)* | Volume/reimbursement z-score floor. *(Reproduce `rohansoni634` separately if random-split—**never** put random-split scores in the leakage-free main table!)* |
| **B1** | Logistic Regression (L2, weighted) | Linear tabular baseline |
| **B2** | Random Forest, LightGBM, XGBoost | Strong causal provider-level tabular aggregates |
| **B2+** | **XGBoost + Causal Graph Centrality & Motifs** | **Mandatory per Yoo et al. (2023):** B2 + causal degree, PageRank, shared-`Phy`/`B` counts, null-normalized motif scores |
| **B3** | Static Homogeneous GraphSAGE & GAT | Projected `P–P` graph $\le t_{\text{cut}}$ (tests heterogeneity) |
| **B4** | Static Heterogeneous R-GCN & HAN | Full HIN collapsed $\le t_{\text{cut}}$ (tests temporality & HGT) |
| **B5** | Temporal Homogeneous TGN / DySAT | Dynamic homogeneous stream/snapshots (tests heterogeneity + time) |
| **P1** | **E-THGN (`2L Edge-HGT + GRU`) [PRIMARY]** | Claim-reified + causal shortcuts (`P–Phy`, `P–B`, `P–D`, `P–Pr`), monthly snapshots, Focal/wBCE |

*(Out-of-scope / future work: `HGT + Causal Transformer` and continuous-time `HGT + TGN` are dropped from this manuscript to keep evaluation rigorous and tractable.)*

### 4.3 Metrics & Statistical Validation

**Exclude Accuracy as a headline metric.** Because a two-sided Wilcoxon signed-rank test on $n = 5$ folds has a minimum possible $p = 0.0625$, **do not use fold-level Wilcoxon tests**. Instead, **average each provider's out-of-fold probability predictions across the 5 random seeds**, then run **10,000-resample paired bootstrap 95% CIs** over all providers $p \in \mathcal{V}^P$ (plus DeLong test for ROC-AUC), using **Holm–Bonferroni correction** for secondary pairwise comparisons.

| Category | Metric (Exact Definition) |
| :--- | :--- |
| **Ranking** | **PR-AUC / Average Precision** *(headline; explicitly `average_precision_score`, note no-skill = prevalence)*, **ROC-AUC** |
| **Calibration & Thresholded** | **Brier Score**, **ECE** (10 bins); **F1 (fraud & macro)**, **MCC**, Precision, Recall at **val-chosen $\theta^*$** |
| **Auditor Queue** | **Precision@K, Recall@K, Lift@K** ($K \in \{1\%, 5\%, 10\%\}$ & absolute $\{25, 50\}$ `[adjust post-audit]`); **Synthetic Reimb. Captured@K** *(synthetic units only)* |
| **Early Detection** | **AUEC** (trapezoidal PR-AUC across $\Delta T \in \{1,2,3,6,9,12\}$ mo); **Alert Rule** = first snapshot with $\hat{y}_{p,t} \ge \theta^*$ for **2 consecutive snapshots** ($\theta^*$ fixed at val FPR) for **$\Delta T \ge 2$ months** *(for $\Delta T = 1$ month, 2 consecutive snapshots is impossible — report single-snapshot $r = 1$ separately alongside $r = 1$ sensitivity across all horizons)*; **Time-to-First-Alert** ($D_{\text{obs}} = T_p^* - t_p^0$, reported *with* % missed & false-alarm rate); **Earliness Score** ($\text{ES} = \frac{1}{|P^+_{\text{elig}}|}\sum_{p\in\text{detected}}(1 - \frac{T_p^* - t_p^0}{t_{\text{end}} - t_p^0})$, missed = 0, **computed strictly over eligible positives with $t_p^0 < t_{\text{end}}$ to avoid division by zero; report excluded count**); **Alert Flip Rate** |
| **Explainability** | **$Fidelity+ = f(\mathcal{G})_c - f(\mathcal{G}\setminus S)_c$** (higher better), **$Fidelity- = f(\mathcal{G})_c - f(S)_c$** (lower better), **Characterization Score**, **Sparsity** $= 1 - |S|/|E(\mathcal{G})|$, **Fidelity–Sparsity curves**, **seed stability**, always benchmarked against **equal-size random subgraphs** |
| **Systems** | Wall-clock train/inference time, peak VRAM, parameter count (`HGTLoader` fanout `[15, 10]` caps on 16–24 GB GPU) |

**Pre-Registered Primary Success Criterion (One Primary Test):** Claim **`P1` outperforms `B2+` (XGBoost + causal graph centrality & motif features) at $\Delta T = 3$ months** *only* if the 95% paired bootstrap CI of $\Delta\text{PR-AUC}(\text{P1} - \text{B2+})$ over out-of-fold seed-averaged provider predictions excludes zero. *(Separately report `P1` vs. pure tabular `B2` as a secondary check.)* Report candidly wherever simpler models match or beat `P1`.

### 4.4 Core Ablations & Controlled Stress Tests (Tightened Scope)

1. **Five Core Ablations (fixed 5-fold split, 3 seeds for ablations / 5 seeds for headline table):**
   - **A1:** Remove `GRU` (static cumulative HIN) — tests temporal memory.
   - **A2:** Remove `Phy` nodes & `co_bills_phy` — tests physician collusion signal.
   - **A3:** Remove `B` nodes & `shares_bene` — tests shared-beneficiary signal.
   - **A9:** Beneficiary attributes OFF vs. ON (chronic flags + demographics) — tests untimestamped-flag leakage & proxy bias.
   - **A11:** Visibility regime comparison (**Regime A** vs. **Regime A+30d** vs. **Regime B** strict intake-only).
   *(Deferred to compact supplement only if compute permits: Focal vs. wBCE + `nnPU`, inductive MLP edge gate, pure 4-layer vs. shortcuts, window width $W$, and code-node removal.)*
2. **Motif-Injection Benchmark (Separate Track — Carries the Word "Coordinated"):**
   - **Table-Level Injection First:** Inject §1.3 motifs directly into copies of the **raw claim tables** *before* feature engineering, motif extraction, and graph construction, so **B2+**, static GNNs, and **P1** receive the exact same modified data.
   - **Clean Label Definition:** Create a dedicated binary target $y_p^{\text{motif}} \in \{0, 1\}$. Inject coordinated motifs **only into originally unflagged (`PotentialFraud = No`) providers** ($y_p^{\text{motif}} = 1$), pair with **matched legitimate look-alike clusters** (e.g., normal referral networks) on separate unflagged providers ($y_p^{\text{motif}} = 0$), and **exclude originally flagged `PotentialFraud = Yes` providers** from motif-injection evaluation so ambiguous real labels never contaminate ground truth.
   - **Anti-Memorization Split:** Train on a subset of motif generator variants and hold out unseen variants (varied ring size, intensity, onset month). Measure motif detection, **true detection delay from onset**, and explainer **edge Precision / Recall / IoU**. Report strictly separate from Data-1 benchmark results.
3. **Robustness Stress Tests (Headline Model Only):** Random `Physician` ID dropout (10%, 25%, 50%); simulated delayed-audit label noise (flip 5%, 10%, 20% of positive train labels to negative).

---

## 5. Publication Readiness (*Discover Applied Sciences*)

### 5.1 Structured Abstract Template (216 words; 150–250 word target — fill `[...]` only from verified runs)

> **Background:** Healthcare insurance fraud screening typically relies on provider-level tabular summaries, discarding evolving relationships among providers, physicians, beneficiaries, and clinical codes.
> **Objective:** We investigate whether explainable temporal heterogeneous graph learning can identify potentially fraudulent providers from partial claim histories and surface auditable relational evidence for human review.
> **Methods:** We model a public four-table, CMS-style Medicare claims benchmark (Mendeley DOI: `10.17632/552r52kmgb.1`) as a strictly causal, claim-reified temporal heterogeneous information network augmented with causal provider–physician and provider–beneficiary shortcuts. The proposed E-THGN pairs a two-layer edge-aware Heterogeneous Graph Transformer with recurrent provider memory, trained under provider-disjoint inductive splits and end-of-service visibility rules. Two-level explanations combine parameterized temporal-heterogeneous subgraph attribution with occlusion-verified temporal feature shifts. We evaluate against tabular, centrality-augmented boosted, static graph, and temporal homogeneous baselines, plus a separate motif-injection benchmark with legitimate look-alike clusters.
> **Results:** At `[T]` months of history, E-THGN achieved PR-AUC `[val ± CI]` versus `[val ± CI]` for `[strongest baseline]`, Precision@`[K]` of `[val]`, and Fidelity+ / Fidelity− of `[vals]` at sparsity `[val]`. On held-out injected motifs, edge recovery F1 was `[val]`. `[Note where simpler baselines matched or outperformed E-THGN.]`
> **Conclusions:** `[Supported conclusion.]` Because benchmark provenance and static labels lack onset dates and confirmed collusion membership, findings are strictly algorithmic and do not establish real-world prevalence or deployment readiness.

### 5.2 Five Defensible Novelty Contributions (Earn via Experiments)

1. **Leakage-Controlled Temporal HIN Formulation:** A claim-reified + causal-shortcut heterogeneous graph preserving multi-way interactions and physician roles without `NULL` hubs, entity-ID memorization, or future-edge leakage.
2. **Audit-Realistic Early-Detection Protocol:** Three visibility regimes (end-of-service, +30d lag, open-claim), online-deployable horizons ($\Delta T$, $t_{\text{cal}}$, first-$n$), and mandatory comparison against **centrality/motif-augmented XGBoost (B2+)**.
3. **Lightweight Coupled Architecture Under Imbalance:** Edge-aware `2L-HGT + GRU` benchmarked systematically against linear, boosted, centrality-augmented boosted, static homogeneous/heterogeneous, and temporal homogeneous baselines.
4. **Faithfulness-Validated Two-Level Explainability:** Parameterized temporal-heterogeneous subgraph attribution paired with occlusion-verified behavioral shifts and SIU Audit Case Cards—audited against equal-size random subgraphs.
5. **Controlled Motif-Injection Benchmark with Look-Alikes:** Reproducible code benchmark directly testing coordinated-pattern detection, true onset delay, and edge-recovery IoU without overclaiming labels on Data-1.

### 5.3 Keywords (Trim to portal cap `[VERIFY: often 4–6]`)

`healthcare insurance fraud`; `temporal heterogeneous graph neural networks`; `explainable artificial intelligence`; `early detection`; `class-imbalanced learning`; `Medicare claims`; `collusion network analysis`; `audit prioritization`

### 5.4 Limitations, Ethics & Back-Matter Checklist

- **Data & Synthetic Provenance:** Generation process and label adjudication of Data-1 remain `[VERIFY]`; to the extent it mirrors CMS DE-SynPUF, CMS cautions it has limited inferential value for real Medicare beneficiaries. No epidemiological, clinical, or monetary-recovery claims.
- **Labels & Time:** `PotentialFraud` marks *potential* fraud (no onset date, ring ID, or adjudication timestamp); negatives may include undetected fraud. Injected motifs reflect generator assumptions.
- **Ethical / Human-in-the-Loop Governance:** Risk scores are **strictly for SIU human-review prioritization**—never automated claim denial, clawbacks, or accusations. Rural/safety-net providers and normal referral networks can trigger structural outliers; report subgroup error rates (provider size, state, beneficiary age/gender) before any real-world transfer.
- **Iowa State Item (`126e0630-b3e4-4e71-970e-93e984d4c6db`):** Unverified `[VERIFY]`; omit from citations unless read in full.
- **Required Declarations:** Ethics/waiver (public synthetic/de-identified data), Competing Interests, Funding, Data Availability (Mendeley DOI + SHA-256), Code Availability (public repo + Zenodo DOI), Author Contributions (CRediT), and Springer Nature Generative-AI Disclosure `[VERIFY current policy]`.

---

## 6. Locked Execution Roadmap & Codebase Layout

```text
src/
  data/      # audit_schema.py, preprocess.py (vertical union), splits.py, graph_builder.py
  features/  # causal_stats.py, motifs.py, null_models.py (degree-preserving randomization)
  models/    # baselines_tabular.py (B0-B2+), baselines_gnn.py (B3-B5), ethgn.py (P1)
  explain/   # htg_pg_explainer.py, gnn_explainer_check.py, temporal_occlusion.py, case_card.py
  eval/      # metrics.py, stats_tests.py (bootstrap/DeLong/Holm), motif_injector.py, stress_tests.py
configs/     # YAML specs for every horizon, regime, fold, seed, and Optuna space
tests/       # unit tests asserting zero NULL hubs, zero future edges, zero provider overlap
```

| Phase | Gate / Deliverable | Exit Criterion |
| :---: | :--- | :--- |
| **0** | Download Data-1, SHA-256, `audit_schema.py`, inspect `Repo-1` commit & `Lit-1` PDF | **DONE** (Data-1 SHA-256 verified, [DATA_AUDIT.md](file:///Users/rohansmac/Documents/projects/insurance-fraud/reports/DATA_AUDIT.md), [PHASE0_AUDIT.md](file:///Users/rohansmac/Documents/projects/insurance-fraud/reports/PHASE0_AUDIT.md); `Lit-1` unindexed) |
| **1** | Lock splits JSON + causal feature pipeline + **B0, B1, B2, B2+** | **DONE** — [PHASE1_BASELINES.md](file:///Users/rohansmac/Documents/projects/insurance-fraud/reports/PHASE1_BASELINES.md) (`AUEC`: `B1_LogReg=0.6959`, `B2_LGBM=0.6857`, `B2_XGB=0.6839`, `B2+=0.6831`) |
| **2** | Static & homogeneous GNN baselines (**B3, B4, B5**) with equal Optuna budget | Matched CV logs + runtime/VRAM profiles |
| **3** | Primary **P1 (`2L Edge-HGT + GRU`)** + 5 core ablations (**A1, A2, A3, A9, A11**) | 5×5 CV headline + 3-seed ablations, calibration, Regime A/A+30d/B |
| **4** | Two-level XAI (PGExplainer/occlusion + optional HTGExplainer) + **table-level motif-injection benchmark** + dropout/label-noise tests | Fidelity–Sparsity curves vs. random, IoU, SIU Case Cards |
| **5** | Out-of-fold seed-averaged paired bootstrap (10k) + DeLong + Holm–Bonferroni + manuscript drafting | Zero `TBD`/`[VERIFY]` placeholders; Springer package ready |
