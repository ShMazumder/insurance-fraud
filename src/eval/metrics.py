"""Locked v2 evaluation metrics & statistical tests (no 5-fold Wilcoxon!)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    thresholds = np.unique(np.quantile(y_prob, np.linspace(0.05, 0.99, 95)))
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def threshold_at_target_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.05) -> float:
    neg_scores = y_prob[y_true == 0]
    if len(neg_scores) == 0:
        return 0.5
    return float(np.quantile(neg_scores, 1.0 - target_fpr))


def precision_recall_lift_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> dict[str, float]:
    n = len(y_true)
    k_eff = max(1, min(int(k), n))
    order = np.argsort(-y_prob)[:k_eff]
    tp = float(y_true[order].sum())
    pos_total = max(float(y_true.sum()), 1.0)
    prev = max(float(y_true.mean()), 1e-12)
    prec = tp / k_eff
    return {
        "precision": prec,
        "recall": tp / pos_total,
        "lift": prec / prev,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    k_pcts: tuple[float, ...] = (0.01, 0.05, 0.10),
    k_abs: tuple[int, ...] = (25, 50),
    reimb_totals: np.ndarray | None = None,
    ece_bins: int = 10,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)

    out: dict[str, float] = {
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=ece_bins),
        "f1_pos": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 and len(np.unique(y_true)) > 1 else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "prevalence": float(y_true.mean()),
    }

    n = len(y_true)
    for kp in k_pcts:
        k = max(1, int(round(kp * n)))
        m = precision_recall_lift_at_k(y_true, y_prob, k)
        tag = f"{int(round(kp * 100))}pct"
        out[f"P@{tag}"] = m["precision"]
        out[f"R@{tag}"] = m["recall"]
        out[f"Lift@{tag}"] = m["lift"]
    for ka in k_abs:
        if ka <= n:
            m = precision_recall_lift_at_k(y_true, y_prob, ka)
            out[f"P@{ka}"] = m["precision"]
            out[f"R@{ka}"] = m["recall"]
            if reimb_totals is not None:
                order = np.argsort(-y_prob)[:ka]
                denom = max(float(reimb_totals[y_true == 1].sum()), 1e-12)
                out[f"SynReimbCap@{ka}"] = float(reimb_totals[order][y_true[order] == 1].sum()) / denom
    return out


def compute_auec(horizons_months: list[int], pr_aucs: list[float]) -> float:
    """Normalized trapezoidal Area Under the Earliness Curve across ΔT horizons."""
    h = np.asarray(horizons_months, dtype=np.float64)
    p = np.asarray(pr_aucs, dtype=np.float64)
    if len(h) < 2 or h[-1] == h[0]:
        return float(p.mean()) if len(p) else 0.0
    order = np.argsort(h)
    h, p = h[order], p[order]
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(_trapz(p, h) / (h[-1] - h[0]))


def compute_earliness_and_delay(
    score_series: dict[str, list[tuple[int, float]]],
    y_map: dict[str, int],
    t0_map: dict[str, int],
    t_end: int,
    threshold: float,
    consecutive: int = 2,
) -> dict[str, float]:
    """Compute Time-to-First-Alert (D_obs) and Earliness Score (ES) with v2 edge-case guards.

    - For ΔT = 1 (single snapshot available), pass `consecutive=1`.
    - ES excludes positives with `t0 >= t_end` to prevent divide-by-zero and reports excluded count.
    """
    pos_eligible = 0
    pos_excluded_t0_eq_end = 0
    delays: list[float] = []
    es_sum = 0.0
    neg_total = 0
    neg_false_alerts = 0

    for prov, y in y_map.items():
        seq = sorted(score_series.get(prov, []), key=lambda x: x[0])
        alert_t = None
        streak = 0
        for t, s in seq:
            if s >= threshold:
                streak += 1
                if streak >= consecutive:
                    alert_t = t
                    break
            else:
                streak = 0

        if y == 1:
            t0 = t0_map[prov]
            if t0 >= t_end:
                pos_excluded_t0_eq_end += 1
                continue
            pos_eligible += 1
            if alert_t is not None:
                delays.append(float(alert_t - t0))
                es_sum += max(0.0, 1.0 - (alert_t - t0) / float(t_end - t0))
        else:
            neg_total += 1
            if alert_t is not None:
                neg_false_alerts += 1

    detected = len(delays)
    return {
        "es": es_sum / pos_eligible if pos_eligible > 0 else 0.0,
        "median_time_to_first_alert": float(np.median(delays)) if detected > 0 else float("nan"),
        "detected_pos_rate": detected / pos_eligible if pos_eligible > 0 else 0.0,
        "missed_pos_rate": 1.0 - (detected / pos_eligible) if pos_eligible > 0 else 1.0,
        "benign_false_alert_rate": neg_false_alerts / neg_total if neg_total > 0 else 0.0,
        "pos_eligible": float(pos_eligible),
        "pos_excluded_t0_ge_tend": float(pos_excluded_t0_eq_end),
    }


def _fast_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast Average Precision identical to sklearn.metrics.average_precision_score (no tie-order distortion)."""
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    ys = y_score[order]
    # Handle ties identically to sklearn: evaluate at the end of each distinct score group
    distinct = np.where(np.diff(ys))[0]
    thresh_idx = np.r_[distinct, yt.size - 1]
    tps = np.cumsum(yt)[thresh_idx]
    total_pos = tps[-1]
    if total_pos == 0:
        return 0.0
    fps = (1 + thresh_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / total_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def paired_bootstrap_ap_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for ΔPR-AUC = AP(prob_a) - AP(prob_b) over providers."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.float64)
    prob_a = np.asarray(prob_a, dtype=np.float64)
    prob_b = np.asarray(prob_b, dtype=np.float64)
    n = len(y_true)
    obs = _fast_ap(y_true, prob_a) - _fast_ap(y_true, prob_b)

    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        s = yt.sum()
        if s == 0 or s == n:
            diffs[i] = 0.0
        else:
            diffs[i] = _fast_ap(yt, prob_a[idx]) - _fast_ap(yt, prob_b[idx])

    lo, hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided paired bootstrap p-value
    p_val = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "diff": obs,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": min(1.0, p_val),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm–Bonferroni step-down adjustment across named comparisons."""
    items = sorted(p_values.items(), key=lambda x: x[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (name, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[name] = float(running_max)
    return adj


def fit_platt_scaling(scores_val: np.ndarray, y_val: np.ndarray, is_logit: bool = True) -> tuple[float, float]:
    """Post-hoc Platt calibration `p = sigmoid(a * z + b)` fit on validation set.

    Unlike single-scalar temperature scaling, Platt scaling corrects base-rate shifts
    caused by class-weighted BCE, `class_weight="balanced"`, or Focal Loss.
    """
    from scipy.optimize import minimize

    z = np.asarray(scores_val, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64)
    if not is_logit:
        zc = np.clip(z, 1e-6, 1.0 - 1e-6)
        z = np.log(zc / (1.0 - zc))
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 1.0, 0.0

    def nll(params: np.ndarray) -> float:
        a, b = params
        lin = np.clip(a * z + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        # Mild L2 regularization on slope to avoid overfitting small val folds
        reg = 1e-4 * ((a - 1.0) ** 2 + b ** 2)
        return float(-np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)) + reg)

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    a, b = float(res.x[0]), float(res.x[1])
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.0:
        return 1.0, 0.0
    return float(np.clip(a, 0.05, 20.0)), float(np.clip(b, -50.0, 50.0))


def apply_platt_scaling(scores: np.ndarray, params: tuple[float, float], is_logit: bool = True) -> np.ndarray:
    z = np.asarray(scores, dtype=np.float64)
    if not is_logit:
        zc = np.clip(z, 1e-6, 1.0 - 1e-6)
        z = np.log(zc / (1.0 - zc))
    a, b = params
    lin = np.clip(a * z + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-lin))


def _delong_structural_components(pos: np.ndarray, neg: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute AUC and DeLong placement values V10 (positives) and V01 (negatives)."""
    m, n = len(pos), len(neg)
    # Vectorized via sorting for O((m+n) log(m+n)) runtime
    order_neg = np.sort(neg)
    # For each pos score x: count(neg < x) + 0.5 * count(neg == x)
    lt = np.searchsorted(order_neg, pos, side="left")
    le = np.searchsorted(order_neg, pos, side="right")
    v10 = (lt + 0.5 * (le - lt)) / float(n)

    order_pos = np.sort(pos)
    gt = m - np.searchsorted(order_pos, neg, side="right")
    ge = m - np.searchsorted(order_pos, neg, side="left")
    v01 = (gt + 0.5 * (ge - gt)) / float(m)
    return float(v10.mean()), v10, v01


def delong_roc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict[str, float]:
    """Two-sided paired DeLong test for ROC-AUC difference AUC(a) - AUC(b)."""
    from scipy.stats import norm

    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    pos_mask = y == 1
    neg_mask = y == 0
    m, n = int(pos_mask.sum()), int(neg_mask.sum())
    if m < 2 or n < 2:
        return {"auc_a": 0.5, "auc_b": 0.5, "diff": 0.0, "z_stat": 0.0, "p_value": 1.0}

    auc_a, v10_a, v01_a = _delong_structural_components(pa[pos_mask], pa[neg_mask])
    auc_b, v10_b, v01_b = _delong_structural_components(pb[pos_mask], pb[neg_mask])
    diff_v10 = v10_a - v10_b
    diff_v01 = v01_a - v01_b
    var = float(np.var(diff_v10, ddof=1) / m + np.var(diff_v01, ddof=1) / n)
    diff = auc_a - auc_b
    if var <= 1e-18:
        return {"auc_a": auc_a, "auc_b": auc_b, "diff": diff, "z_stat": 0.0, "p_value": 1.0}
    z = diff / float(np.sqrt(var))
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"auc_a": auc_a, "auc_b": auc_b, "diff": diff, "z_stat": float(z), "p_value": p_val}


def compute_alert_flip_rate(traj_probs: np.ndarray, t0_month_idx: np.ndarray, threshold: float) -> float:
    """Fraction of consecutive active provider-month transitions that flip alert state."""
    n_p, t_len = traj_probs.shape
    flips = 0
    transitions = 0
    for i in range(n_p):
        t0 = max(0, int(t0_month_idx[i]))
        if t0 >= t_len - 1:
            continue
        alerts = traj_probs[i, t0:] >= threshold
        flips += int(np.sum(alerts[1:] != alerts[:-1]))
        transitions += len(alerts) - 1
    return float(flips / transitions) if transitions > 0 else 0.0


def get_run_provenance(config: dict | None = None) -> dict:
    """Return reproducible run metadata (git SHA, UTC timestamp, config snapshot)."""
    import datetime
    import subprocess

    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        sha = "unknown"
    return {
        "git_sha": sha,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "config": config or {},
    }
