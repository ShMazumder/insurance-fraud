# Phase 0 Audit Report (Pre-Dataset Download — Historical Snapshot)

> **Status Update:** This pre-download report is preserved as a historical record of the Mendeley API query and `rohansoni634` repo audit. The 4 raw CSVs were subsequently downloaded manually and SHA-256 verified in [DATA_AUDIT.md](DATA_AUDIT.md) and [data_audit.json](data_audit.json).

**Date:** 27 December 2026  
**Plan Reference:** [FINAL-PLAN.MD](../FINAL-PLAN.MD) (v2)

---

## 1. Environment Audit

- **OS / Arch:** `macOS 15.7` (`x86_64`)
- **Python:** `3.12.8` (`/usr/local/bin/python3`)
- **Installed Core Packages:** `pandas 3.0.3`, `numpy 1.26.4`, `scipy 1.17.1`, `scikit-learn 1.8.0`, `xgboost 3.3.0`, `lightgbm 4.7.0`, `torch 2.2.2`, `torch_geometric 2.7.0`, `networkx 3.6.1`, `shap 0.52.0`, `matplotlib 3.10.9`, `requests 2.32.5`
- **Missing:** `optuna` (not blocking; can install or use `RandomizedSearchCV`/fixed search budget)

---

## 2. Mendeley Dataset (`10.17632/552r52kmgb.1`) Metadata & Download Status

Queried directly from the public Mendeley Data API (`public-api/datasets/552r52kmgb?version=1` and `api/datasets/552r52kmgb/files?version=1`):

- **Title:** `HEALTHCARE PROVIDER FRAUD DETECTION ANALYSIS`
- **DOI:** `10.17632/552r52kmgb.1` (Version 1)
- **Contributor:** 涛 zhou
- **Published:** `2024-04-12T09:15:08.711Z`
- **Description:** `"This is a U.S. Medicare fraud data with four datasets"` *(No DE-SynPUF lineage or label-adjudication documentation appears in the Mendeley metadata — keep DE-SynPUF derivation tagged `[VERIFY]`.)*
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Category:** `Insurance Fraud`

### Official File Manifest & SHA-256 Checksums

| Filename | Size (bytes) | Official SHA-256 | Local Status |
| :--- | ---: | :--- | :--- |
| `Train.csv` | `87,094` | `09315a0e0c262ddfb91df15df76b196a80de2ff1001fad46b362b562df2e7e43` | **Blocked by Cloudflare HTTP 403** |
| `Train_Beneficiarydata.csv` | `11,444,821` | `1fb7fb14efeaae04b970bfeb3176cdf938c755748217377109081d6dae01ecfd` | **Blocked by Cloudflare HTTP 403** |
| `Train_Inpatientdata.csv` | `8,572,555` | `395bc2d01a102bf44a26ba4b36c63e7086943eaf2d5d1489c776bf47d1613ac0` | **Blocked by Cloudflare HTTP 403** |
| `Train_Outpatientdata.csv` | `77,391,090` | `f532ed7e25f50d6abf3ba89ceeb2a23e2a352792f90d086b13999a561fd23889` | **Blocked by Cloudflare HTTP 403** |

> **Block Note:** Automated downloads from `https://data.mendeley.com/public-files/datasets/552r52kmgb/.../file_downloaded` returned HTTP `403` with `Cf-Mitigated: challenge` (Cloudflare anti-bot challenge). Per policy, no bypass was attempted and the 4 challenge HTML files were deleted immediately. **Action required:** Download the 4 CSVs manually in a browser from `https://data.mendeley.com/datasets/552r52kmgb/1` into `data/raw/`, then run `python3 -m src.data.audit_schema`.

---

## 3. Reference Repository Audit (`rohansoni634/Healthcare-Provider-Fraud-Detection-Analysis`)

- **Pinned Commit SHA:** `281e9b5eb25699093e3cf618e39102a4bbb72f5e` (`2020-10-10T13:27:24Z`, `"Update README.md"`)
- **Files:** `README.md`, `Healthcare Provider Fraud Detection Analysis_EDA_First_cut_Models.ipynb`, `Healthcare Provider Fraud Detection Analysis_Final_Pipeline.ipynb`
- **Verified Methodological Issues (Why It Cannot Serve as a Leakage-Free Benchmark):**
  1. **Data source:** README cites Kaggle (`rohitrox/healthcare-provider-fraud-detection-analysis`), not Mendeley directly.
  2. **Horizontal outer merge (`Final_Pipeline.ipynb`, Cell 3):** Merges inpatient and outpatient tables via `pd.merge(inpatient, outpatient, left_on=common_cols, right_on=common_cols, how='outer')`. Our pipeline replaces this with **vertical concatenation + `is_inpatient`**.
  3. **Leaky / prohibited features (`Final_Pipeline.ipynb`, Cells 3 & 7):** Uses `DOD` (`Is_Dead`), `IPAnnualReimbursementAmt`, `IPAnnualDeductibleAmt`, `OPAnnualReimbursementAmt`, and `OPAnnualDeductibleAmt`. Our pipeline **excludes** all of these.
  4. **Test-set normalization bug (`Final_Pipeline.ipynb`, Cell 7):** Fits `Normalizer()` independently on test columns (`normalizer.fit(X[col].values.reshape(1, -1))`). Our pipeline fits `RobustScaler` strictly on **train providers with `s_vis <= t_cut`**.
  5. **Claim-level random split (`EDA.ipynb`, Cell 240):** `train_test_split(data, test_size=0.2, random_state=42)` on claim-merged rows, placing the same `Provider` in both train and test.
  6. **Stacked ensemble (`EDA.ipynb`, Cells 243–277):** `k = 70` `DecisionTreeClassifier(class_weight='balanced', max_depth=50, min_samples_split=270)` on 60% row / `>=3` column subsets stacked into LR/DT/RF/XGB meta-models (reported LR meta-model F1 `0.7026`, AUC `0.8132` on the leaked claim-level split — **quarantined** from our main leakage-free table).

---

## 4. Iowa State Reference (`126e0630-b3e4-4e71-970e-93e984d4c6db`)

- Public search returned no indexed record on 27 December 2026, and the direct DSpace REST API request timed out (15s).
- **Status:** Remains strictly **`[VERIFY]`** — do not cite any metadata, method, or result from this item unless retrieved and read directly.
