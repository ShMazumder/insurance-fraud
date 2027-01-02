# Verified Data Audit Report (`10.17632/552r52kmgb.1`)

## 1. SHA-256 Verification

| File | OK | Size | SHA-256 |
| :--- | :---: | ---: | :--- |
| `Train.csv` | YES | `87094` | `09315a0e0c262ddfb91df15df76b196a80de2ff1001fad46b362b562df2e7e43` |
| `Train_Beneficiarydata.csv` | YES | `11444821` | `1fb7fb14efeaae04b970bfeb3176cdf938c755748217377109081d6dae01ecfd` |
| `Train_Inpatientdata.csv` | YES | `8572555` | `395bc2d01a102bf44a26ba4b36c63e7086943eaf2d5d1489c776bf47d1613ac0` |
| `Train_Outpatientdata.csv` | YES | `77391090` | `f532ed7e25f50d6abf3ba89ceeb2a23e2a352792f90d086b13999a561fd23889` |

## 2. Entity & Table Counts

- **Providers:** `5410` (`506` positive = `9.353%`, `4904` negative)
- **Providers appearing in claims:** `5410`
- **Beneficiaries:** `138556` unique (`138556` rows)
- **Inpatient claims:** `40474` (exact dups: `0`)
- **Outpatient claims:** `517737` (exact dups: `0`)
- **ClaimID overlap (IP ∩ OP):** `0`
- **Unique diagnosis codes:** `11014` | **Unique procedure codes:** `1324` | **Unique physicians (union IP∪OP):** `100737`
- **Null ClaimIDs:** IP=`0`, OP=`0`
- **`ClmAdmitDiagnosisCode` present:** IP=`True` (`100.00%` non-null), OP=`True` (`20.36%` non-null)
- **Beneficiary `DOD` present:** `True` | **Annual amt cols:** `['IPAnnualReimbursementAmt', 'IPAnnualDeductibleAmt', 'OPAnnualReimbursementAmt', 'OPAnnualDeductibleAmt']`

## 3. Date Coverage & Anomalies

```json
{
  "ip": {
    "ClaimStartDt": {
      "min": "2008-11-27",
      "max": "2009-12-31",
      "null_count": 0
    },
    "ClaimEndDt": {
      "min": "2009-01-01",
      "max": "2009-12-31",
      "null_count": 0
    },
    "AdmissionDt": {
      "min": "2008-11-27",
      "max": "2009-12-31",
      "null_count": 0
    },
    "DischargeDt": {
      "min": "2009-01-01",
      "max": "2009-12-31",
      "null_count": 0
    },
    "end_before_start": 0,
    "discharge_before_admission": 0
  },
  "op": {
    "ClaimStartDt": {
      "min": "2008-12-12",
      "max": "2009-12-31",
      "null_count": 0
    },
    "ClaimEndDt": {
      "min": "2008-12-28",
      "max": "2009-12-31",
      "null_count": 0
    },
    "end_before_start": 0
  }
}
```

## 4. Physician Missingness

```json
{
  "ip": {
    "unique_total": 18256,
    "missing_by_role": {
      "AttendingPhysician": {
        "null_count": 112,
        "null_pct": 0.2767208578346593
      },
      "OperatingPhysician": {
        "null_count": 16644,
        "null_pct": 41.122696051786335
      },
      "OtherPhysician": {
        "null_count": 35784,
        "null_pct": 88.41231407817364
      }
    }
  },
  "op": {
    "unique_total": 89770,
    "missing_by_role": {
      "AttendingPhysician": {
        "null_count": 1396,
        "null_pct": 0.26963496910593604
      },
      "OperatingPhysician": {
        "null_count": 427120,
        "null_pct": 82.4974842439308
      },
      "OtherPhysician": {
        "null_count": 322691,
        "null_pct": 62.32720473908567
      }
    }
  }
}
```

## 5. Reimbursement Checks

```json
{
  "ip_min": 0.0,
  "ip_max": 125000.0,
  "ip_neg_count": 0,
  "op_min": 0.0,
  "op_max": 102500.0,
  "op_neg_count": 0
}
```
