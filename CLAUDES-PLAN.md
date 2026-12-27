# Explainable Temporal Heterogeneous Graph Learning for Early Detection of Coordinated Healthcare Insurance Fraud

Shazzad · Manuscript plan for *Discover Applied Sciences* · Draft of 27 December 2026

## 0. Verification status and framing risks

Resolve these before writing results. Each one can sink the paper in review.

| Issue | Status | Action |
| --- | --- | --- |
| Mendeley record 10.17632/552r52kmgb.1 | Page confirms title, contributor (涛 zhou), 12 April 2024, CC BY 4.0, “U.S. Medicare fraud data with four datasets”. No file list or provenance on the page read | Download, record file hashes and row counts |
| Link between this data and DE-SynPUF | **Not established.** No source consulted shows derivation, and the SynPUF documentation consulted lists no provider fraud label | Write “CMS-style claims data of undocumented generation process” unless a source proves derivation \[VERIFY\] |
| Counts: 5,410 providers, 506 positive (9.35%), 138,556 beneficiaries, 40,474 inpatient and 517,737 outpatient claims | From third-party GitHub copies of the Kaggle release | Recompute from the Mendeley files \[VERIFY\] |
| Time span of about 13 months (late 2008 to end 2009) | From a third-party repository | Recompute \[VERIFY\] |
| Labels | Static, per provider, meaning “potential” fraud. No onset date, ring ID or claim label | Limits what “early” and “coordinated” can claim (Sections 1 and 4) |
| Iowa State record 126e0630-b3e4-4e71-970e-93e984d4c6db | Not retrieved | Title, authors, methods and results all \[VERIFY\] |
| rohansoni634 repository | Not retrieved | Contents and scores \[VERIFY\] |

## 1. Problem formulation and research gaps

### 1.1 Task

The graph of all claim events available by time t is written below, with τ mapping nodes to node types and φ mapping edges to relation types.

```latex
\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t, \tau, \phi), \quad \tau: \mathcal{V}_t \to \mathcal{A}, \quad \phi: \mathcal{E}_t \to \mathcal{R}
```

For provider p with label y ∈ {0,1}, learn a risk score and raise an alert at the first time the alert rule holds:

```latex
\hat{y}_{p,t} = f_\theta(\mathcal{G}_t, p)
```

Because labels carry no onset date, “early detection” means **identifying an eventually flagged provider from a shorter history**. It does not mean detecting fraud soon after it starts.

### 1.2 Tabular baselines versus THGNN

| Aspect | Provider-level XGBoost or Random Forest | THGNN |
| --- | --- | --- |
| Unit | One summary vector per provider | Typed, time-stamped neighborhood |
| Shared patients and physicians | Only if hand-engineered | Learned by message passing |
| Order and timing | Lost in totals | Kept across snapshots |
| Cost and auditability | Cheap, stable, SHAP-ready | Costlier, explanations need validation |

Superiority of GNNs is **not** a safe premise. Yoo, Shin and Kyeong (*IEEE Access*, 2023, DOI 10.1109/ACCESS.2023.3305962) report that conventional ML with graph centrality features beat their best GNN on precision, recall and F1. A centrality-augmented boosted model is therefore a mandatory baseline.

### 1.3 Candidate coordination motifs

These are review signals, not proof of collusion. For provider p in the window (t−W, t\], let C(p) be its claims, B(p) its beneficiaries and D(p) its physicians.

- **Patient churning loop:** a beneficiary moves p → q → p with gaps of at most δ days. Score: the share of B(p) on such a cycle.
- **Synchronized billing burst:** linked providers spike together. With z the deviation of a provider’s reimbursement from its own past, J Jaccard similarity and U(p) = B(p) ∪ D(p):

```latex
s_{pq,t} = \mathbb{1}[z_{p,t} > \kappa \wedge z_{q,t} > \kappa] \cdot J(U_t(p), U_t(q))
```

- **Shared-physician triad:** providers p and q and a physician d in both D(p) and D(q), with overlapping beneficiaries. This may be legitimate referral; a kickback is unobservable.
- **Code-template reuse:** unusually similar diagnosis and procedure sets across different beneficiaries and linked providers.

Upcoding itself cannot be observed without clinical ground truth, so a billing burst is only a proxy.

### 1.4 Gaps to test

1. Provider summaries discard relational and temporal structure.
2. Random claim-level splits put one provider on both sides.
3. Full-history evaluation says nothing about performance on partial histories.
4. Explanations are often shown as examples without fidelity or ground-truth tests.

Run a systematic search before claiming any gap is open. Spatio-temporal GNNs for medical insurance fraud already exist \[VERIFY the closest works\].

## 2. Graph construction and temporal modeling

### 2.1 Node types

| Node | Features | Leakage control |
| --- | --- | --- |
| Provider P | Running counts, amounts, inpatient share, up to t | Never the label; never full-period totals |
| Beneficiary B | Age at claim, gender, state | Exclude date of death and annual reimbursement totals. Chronic flags have no timestamp: test with and without |
| Physician Phy | Degree, claim volume up to t | Missing ID means no edge, plus a missingness flag on the claim |
| Claim Clm | log(1 + amount) with sign handling, duration, inpatient flag, deductible | Visible only from its availability time |
| Diagnosis Diag, Procedure Proc | Learned code embedding, hierarchy prefix | Vocabulary fitted on training data; unknown token |

### 2.2 Edge types

| Edge | Relation | Attributes |
| --- | --- | --- |
| Clm → P | billed\_by | availability time |
| Clm → B | for\_patient | days since patient’s previous claim |
| Clm → Phy | attended\_by, operated\_by, other\_by | role is the edge type |
| Clm → Diag | has\_diagnosis | code position 1–10 |
| Clm → Proc | has\_procedure | code position 1–6 |

All edges get reverse relations. Claim nodes are kept so that co-occurrence of physician, patient and code is not lost.

### 2.3 Metapaths

Used by HAN, the motif counts and the explanations:

- P–Clm–B–Clm–P (P→B→P): shared patients
- P–Clm–Phy–Clm–P (P→Phy→P): shared physicians
- P–Clm–Diag–Clm–P and P–Clm–Proc–Clm–P: shared coding patterns
- P–Clm–B–Clm–Phy: patient-mediated provider–physician link

Cap or down-weight very frequent codes, which otherwise connect almost every provider.

### 2.4 Time

Each claim gets an availability time: ClaimEndDt for outpatient claims and the later of DischargeDt and ClaimEndDt for inpatient claims. Start and admission dates remain features. Using the start date as the visibility time would reveal amounts before the service ends. Real adjudication lag is unobserved, so test an added 30-day lag.

The primary design uses monthly snapshots: the graph at month t holds claims that became available in (t−W, t\], with W of 1 or 3 months. A continuous-time event stream (TGN) is the comparison design.

Horizons: observe each provider for T = 1, 2, 3, 6, 9 or 12 months from its first claim, or for its first n claims. Do **not** use “first k% of claims” as a deployment setting: computing k% requires knowing the future total. Report it only as retrospective sensitivity analysis.

## 3. Model and explainability

### 3.1 Architecture: HGT + GRU

Pipeline: claims up to t → monthly typed graphs → HGT encoder with edge mask → provider GRU → risk score → subgraph and temporal explanations.

For node v at layer l in snapshot t, with type-aware attention α and learnable edge mask m in \[0,1\]:

```latex
h_{v,t}^{(l)} = \sigma\Big(W_{\tau(v)} \sum_{u \in \mathcal{N}_t(v)} m_{uv,t}\, \alpha_{uv,t}\, M_{\phi(u,v)}\, h_{u,t}^{(l-1)}\Big) + h_{v,t}^{(l-1)}
```

The provider memory combines the graph embedding h, tabular features x and elapsed time Δt:

```latex
s_{p,t} = \mathrm{GRU}\big(s_{p,t-1}, [h_{p,t}^{(L)} \,\|\, x_{p,t} \,\|\, \Delta t]\big), \qquad \hat{y}_{p,t} = \mathrm{sigmoid}(w^\top s_{p,t} + b)
```

Use 2 or 3 layers and neighbor sampling restricted to past events. A month without claims passes an activity flag, not invented values.

### 3.2 Loss and imbalance

Focal loss on the probability of the true class, plus two explainability regularizers (mean mask value and mean binary entropy of the mask):

```latex
\mathcal{L}_{cls} = -\alpha_y (1-\hat{p})^{\gamma} \log \hat{p}
```

```latex
\mathcal{L} = \mathcal{L}_{cls} + \lambda_1 \overline{m} + \lambda_2 \overline{H(m)}
```

Weight horizons equally so long histories do not dominate. Compare class-weighted BCE. Non-negative PU learning is a sensitivity analysis, since unflagged providers may include undetected cases; its class prior is an assumption to vary.

### 3.3 Two-level explanations

**Structural.** Train PGExplainer on the frozen model, and use GNNExplainer on a case sample as a cross-check. Return a small subgraph naming shared beneficiaries, co-billing physicians and codes. Attention weights alone are not treated as explanations.

**Temporal and feature.** For each alert, occlude one month or one feature group and record the score change. Show alongside it the reimbursement deviation z and the change in diagnosis entropy, where q(x) is the share of code x among the provider’s claims that month:

```latex
H_{p,t} = -\sum_{x} q_{p,t}(x) \log q_{p,t}(x), \qquad \Delta H_{p,t} = H_{p,t} - H_{p,t-1}
```

A shift is reported as a trigger only if occluding it changes the score.

## 4. Experimental and evaluation protocol

### 4.1 Splits

- **Primary, inductive:** 5-fold provider-level stratified cross-validation, repeated with 5 seeds. Training graphs contain no claims of validation or test providers; these are attached only at inference.
- **Forward-in-time:** train on training providers with claims up to month 8, validate on months 9–10, test unseen providers on later months. Adjust to the verified span.
- **Transductive, secondary:** unlabeled test-provider edges visible in training. Label it clearly.
- **Robustness:** keep whole provider communities in one fold.

Fit scalers, vocabularies and thresholds on training data only. No random claim splits, no resampling before splitting, no features computed over all providers.

### 4.2 Metrics

Report mean, standard deviation and a paired bootstrap interval over providers.

- PR-AUC (primary; the no-skill value equals prevalence), ROC-AUC, F1 at a validation-chosen threshold.
- Precision@K and Recall@K at K = 1%, 5% and 10% of test providers.
- Alert time: the first horizon where the score is at least θ for two consecutive snapshots. Fix θ on validation at a set false-alert rate.
- Detection delay: median time from first claim to alert over detected positives, always with the share missed.
- Earliness score over all positives, missed cases counting zero. T\* is alert time, t0 first claim, and the end time is used for scoring only:

```latex
ES = \frac{1}{N^+} \sum_{p \in \text{detected}} \Big(1 - \frac{T_p^* - t_p^0}{t_{end} - t_p^0}\Big)
```

Explanation quality, for predicted class c and explanation subgraph S:

```latex
Fid^+ = \frac{1}{N}\sum_i \big[f(\mathcal{G}_i)_{c} - f(\mathcal{G}_i \setminus \mathcal{G}_{S,i})_{c}\big]
```

```latex
Fid^- = \frac{1}{N}\sum_i \big[f(\mathcal{G}_i)_{c} - f(\mathcal{G}_{S,i})_{c}\big]
```

```latex
Sparsity = \frac{1}{N}\sum_i \Big(1 - \frac{|\mathcal{E}_{S,i}|}{|\mathcal{E}_i|}\Big)
```

Higher Fidelity+ and lower Fidelity− are better. Compare with random subgraphs of equal size.

### 4.3 Motif-injection study

The benchmark has no ring labels, so this experiment carries the word “coordinated”. Inject the Section 1.3 motifs into copies of the data at varied ring size, intensity and onset month, with matched legitimate look-alikes such as normal referral clusters. Measure detection, true delay from onset, and edge precision and recall of explanations. Train on some motif variants and test on others, so the model cannot just memorize the generator. Report these results separately from benchmark results.

### 4.4 Baselines

| Group | Models | Question |
| --- | --- | --- |
| Tabular | Logistic Regression, Random Forest, XGBoost, LightGBM | Are graphs needed? |
| Tabular + graph | XGBoost with centrality and motif counts | Is message passing needed? |
| Static homogeneous | GraphSAGE, GAT | Do types matter? |
| Static heterogeneous | R-GCN, HAN, HGT | Does time matter? |
| Temporal homogeneous | TGN | Do time and types together matter? |

All see identical histories at every horizon, with equal tuning budgets.

### 4.5 Ablations

1. Remove the GRU (static model on the cumulative graph).
2. Remove physician nodes.
3. Remove beneficiary nodes.
4. Remove diagnosis and procedure nodes.
5. Remove explainability regularization (λ1 = λ2 = 0).
6. Replace focal loss with weighted BCE.
7. Replace availability time with start date, to measure optimism from that choice.

Decide in advance what counts as success, for example a PR-AUC gain whose 95% interval excludes zero against the best non-GNN baseline at 3 months. Also report training time and memory.

## 5. Publication readiness

### 5.1 Abstract (fill placeholders only from real runs)

**Background:** Healthcare insurance fraud screening often relies on provider-level summaries, which discard relationships among providers, physicians, beneficiaries and clinical codes, and the timing of claims. **Objective:** We study whether temporal heterogeneous graph learning can identify providers labeled as potentially fraudulent from partial claim histories, with explanations suited to audit. **Methods:** We represent claims as a time-stamped heterogeneous graph and combine a Heterogeneous Graph Transformer with recurrent provider memory. Explanations operate at two levels: influential subgraphs, and temporal changes that drive risk scores. Evaluation uses provider-disjoint, time-respecting splits on a public four-table Medicare-style benchmark, with tabular, graph and temporal baselines. A separate motif-injection experiment tests coordinated patterns against known ground truth. **Results:** At \[T\] months of history, the model achieved PR-AUC \[value\] versus \[value\] for the strongest baseline, and Precision@\[K\] of \[value\]. Explanation fidelity was \[values\], and recovery of injected edges was \[value\]. \[State the finding, including where simpler models were equal or better.\] **Conclusions:** \[Conclusion supported by the results.\] The benchmark’s provenance and static labels restrict findings to algorithmic evaluation; they do not establish real-world fraud prevalence, confirmed collusion or deployment readiness.

### 5.2 Novelty contributions (claims to earn, not yet results)

- A claim-centered temporal heterogeneous graph formulation for provider screening from partial histories.
- A leakage-controlled protocol: availability-time visibility, provider-disjoint inductive folds and fixed observation horizons.
- An explanation module linking co-billing subgraphs with month-level changes, evaluated by fidelity and injected ground truth.
- A controlled motif-injection benchmark for coordinated patterns, released with code.
- An evidence-based comparison of when graph and temporal modeling improve on strong tabular and centrality baselines.

The combination of HGT and GRU is not novel by itself. Lead with the protocol and the evaluation.

### 5.3 Keywords

healthcare insurance fraud; temporal heterogeneous graph neural networks; explainable artificial intelligence; early detection; imbalanced learning; Medicare claims; collusion detection; audit prioritization

### 5.4 Limitations and ethical and synthetic-data disclaimer

**Data.** The benchmark’s generation process and label procedure are not documented on the repository page consulted. CMS states that SynPUF files have very limited inferential research value for conclusions about Medicare beneficiaries. To the extent the benchmark is synthetic or derived from SynPUF \[VERIFY\], the same caution applies. No prevalence, financial-loss or clinical conclusion is drawn.

**Labels and time.** A positive label marks potential fraud, not a legal finding. No onset date or ring membership is given, and the history is short. Injected motifs reflect our assumptions.

**Use.** Scores are for prioritizing human review only. They should not trigger payment denial, sanctions or accusations. Shared patients or physicians often have legitimate causes, such as referral networks, rural access or specialty care. Explanations describe model behavior, not causation. Deployment would need validation on governed real data, subgroup error analysis (age, gender, state, provider size) and an appeal route.

**Related work caveat.** The Iowa State repository item (126e0630-b3e4-4e71-970e-93e984d4c6db) could not be retrieved. Its title, authorship, data, method and findings are all \[VERIFY\]; do not cite it for any claim until read in full.

**Declarations.** State data availability, code availability, ethics applicability, competing interests, funding and any AI assistance according to current journal rules \[VERIFY\]. Also verify the journal’s abstract format and current quartile.

## Sources

Consulted on 27 December 2026:

- [Mendeley Data record](https://data.mendeley.com/datasets/552r52kmgb/1)
- [CMS SynPUF page](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files)
- [Yoo et al. 2023 record](https://ieeexplore.ieee.org/document/10223204/) (abstract read through an index copy)
- [Third-party copy with dataset counts](https://github.com/techabhy/Healthcare-Provider-Fraud-Analysis)

Method papers to cite, listed from background knowledge; check every entry against the publisher \[VERIFY\]:

- Hu et al., Heterogeneous Graph Transformer, WWW 2020
- Wang et al., Heterogeneous Graph Attention Network, WWW 2019
- Schlichtkrull et al., R-GCN, ESWC 2018
- Rossi et al., Temporal Graph Networks, 2020
- Sankar et al., DySAT, WSDM 2020
- Hamilton et al., GraphSAGE, NeurIPS 2017
- Veličković et al., Graph Attention Networks, ICLR 2018
- Ying et al., GNNExplainer, NeurIPS 2019
- Luo et al., PGExplainer, NeurIPS 2020
- Amara et al., GraphFramEx, LoG 2022
- Lin et al., Focal Loss, ICCV 2017
- Kiryo et al., Non-negative PU learning, NeurIPS 2017
