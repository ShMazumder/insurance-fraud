"""Comprehensive leakage, causality, edge-awareness, metric, motif, explainer & end-to-end tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.graph_builder import build_snapshot_heterodata, fit_code_vocab
from src.data.preprocess import (
    DIAG_COLS,
    PROC_COLS,
    PROHIBITED_BENE_COLS,
    apply_visibility_regime,
    build_canonical_tables,
)
from src.data.splits import make_provider_splits
from src.data.temporal_snapshots import build_monthly_bundle
from src.eval.compare_all import aggregate_all_results
from src.eval.metrics import (
    apply_platt_scaling,
    compute_alert_flip_rate,
    compute_earliness_and_delay,
    delong_roc_test,
    fit_platt_scaling,
    holm_bonferroni,
    paired_bootstrap_ap_diff,
)
from src.eval.motif_benchmark import run_motif_benchmark
from src.eval.motif_injector import inject_motifs_into_claims
from src.explain.two_level_explainer import (
    HeteroPGExplainer,
    causal_window_occlusion,
    eval_edge_recovery,
    evaluate_subgraph_fidelity,
    feature_group_occlusion,
    integrated_gradients_tabular,
    mask_heterodata_edges,
    topk_edge_masks,
    train_hetero_pg_explainer,
)
from src.features.causal_stats import build_causal_provider_features, compute_provider_cutoffs, slice_claims_by_horizon
from src.features.motifs import build_inductive_causal_motif_features
from src.models.baselines_gnn import StaticHeteroGNN, StaticHomogGNN, TempHomogGNN
from src.models.baselines_tabular import _fit_predict_b0, run_tabular_benchmark
from src.models.ethgn import ETHGN


def _make_synthetic_raw(seed: int = 7, n_prov: int = 60, n_bene: int = 120):
    rng = np.random.default_rng(seed)
    provs = [f"PRV{i:03d}" for i in range(n_prov)]
    y = np.zeros(n_prov, dtype=int)
    y[: max(10, n_prov // 5)] = 1
    labels = pd.DataFrame({"Provider": provs, "PotentialFraud": ["Yes" if v else "No" for v in y]})

    benes = [f"B{i:04d}" for i in range(n_bene)]
    bene = pd.DataFrame(
        {
            "BeneID": benes,
            "DOB": pd.date_range("1935-01-01", periods=n_bene, freq="40D").strftime("%Y-%m-%d"),
            "DOD": [pd.NA if i % 5 else "2009-12-01" for i in range(n_bene)],
            "Gender": rng.choice([1, 2], size=n_bene),
            "RenalDiseaseIndicator": rng.choice(["0", "Y"], size=n_bene, p=[0.85, 0.15]),
            "ChronicCond_Diabetes": rng.choice([1, 2], size=n_bene),
            "IPAnnualReimbursementAmt": rng.integers(0, 5000, size=n_bene),
        }
    )

    phys = [f"PHY{i:03d}" for i in range(25)]
    fraud_phys = phys[:3]
    fraud_benes = benes[:12]

    ip_rows, op_rows = [], []
    base = pd.Timestamp("2009-01-01")
    for p_i, p in enumerate(provs):
        is_fraud = y[p_i] == 1
        n_clm = 18 if is_fraud else 12
        for j in range(n_clm):
            start = base + pd.Timedelta(days=int(rng.integers(0, 220)))
            end = start + pd.Timedelta(days=int(rng.integers(1, 6)))
            b = rng.choice(fraud_benes if (is_fraud and j % 2 == 0) else benes)
            att = rng.choice(fraud_phys if (is_fraud and j % 2 == 0) else phys) if rng.random() > 0.1 else np.nan
            op_phy = rng.choice(phys) if rng.random() > 0.5 else "  "
            reimb = float(rng.integers(2000, 9000) if is_fraud else rng.integers(100, 1500))
            row = {
                "BeneID": b,
                "ClaimID": f"CLM{p_i}_{j}",
                "ClaimStartDt": start.strftime("%Y-%m-%d"),
                "ClaimEndDt": end.strftime("%Y-%m-%d"),
                "Provider": p,
                "InscClaimAmtReimbursed": reimb,
                "AttendingPhysician": att,
                "OperatingPhysician": op_phy,
                "OtherPhysician": np.nan,
                "DeductibleAmtPaid": 100.0 if j % 4 == 0 else 0.0,
                "ClmDiagnosisCode_1": f"D{int(rng.integers(1, 10))}",
                "ClmDiagnosisCode_2": f"D{int(rng.integers(10, 20))}",
                "ClmProcedureCode_1": f"P{int(rng.integers(1, 6))}" if j % 3 == 0 else np.nan,
                "ClmAdmitDiagnosisCode": f"A{int(rng.integers(1, 5))}",
            }
            if j % 5 == 0:
                ip_row = dict(
                    row,
                    AdmissionDt=start.strftime("%Y-%m-%d"),
                    DischargeDt=end.strftime("%Y-%m-%d"),
                    DiagnosisGroupCode=f"DRG{int(rng.integers(1, 5))}",
                    ClaimID=f"SHARED_{p_i}_{j}",
                )
                ip_rows.append(ip_row)
            else:
                op_rows.append(dict(row, ClaimID=f"SHARED_{p_i}_{j}"))

    return labels, bene, pd.DataFrame(ip_rows), pd.DataFrame(op_rows)


@pytest.fixture(scope="module")
def synth_data():
    labels_raw, bene_raw, ip_raw, op_raw = _make_synthetic_raw()
    claims, bene, labels = build_canonical_tables(labels_raw, bene_raw, ip_raw, op_raw)
    return labels_raw, bene_raw, ip_raw, op_raw, claims, bene, labels


def test_schema_vertical_union_and_na_claimid(synth_data):
    labels_raw, bene_raw, ip_raw, op_raw, claims, bene, labels = synth_data
    assert len(claims) == len(ip_raw) + len(op_raw)
    assert claims["ClaimID"].nunique() == len(claims)
    assert not (set(bene.columns) & PROHIBITED_BENE_COLS)
    for col in ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]:
        bad = claims[col].dropna().astype(str).str.strip().isin(["", "nan", "None", "NULL", "null"])
        assert not bad.any(), f"Pseudo-NULL string leaked into {col}!"

    # Missing ClaimID must fail explicitly instead of silently becoming "IP_<NA>"
    bad_ip = ip_raw.copy()
    bad_ip.loc[0, "ClaimID"] = np.nan
    with pytest.raises(ValueError, match="Missing ClaimID"):
        build_canonical_tables(labels_raw, bene_raw, bad_ip, op_raw)


def test_regime_masking_including_drg(synth_data):
    _, _, _, _, claims, _, _ = synth_data
    c_b = apply_visibility_regime(claims, "B")
    assert c_b["reimb_amt"].sum() == 0.0 and c_b["los_days"].sum() == 0.0
    assert c_b["ClaimEndDt"].isna().all() and c_b["DischargeDt"].isna().all()
    assert c_b["OperatingPhysician"].isna().all()
    assert c_b["DiagnosisGroupCode"].isna().all(), "Regime B leaked DiagnosisGroupCode (DRG)!"
    for col in DIAG_COLS + PROC_COLS:
        if col in c_b.columns:
            assert c_b[col].isna().all(), f"Regime B leaked {col}!"

    c_a = apply_visibility_regime(claims, "A")
    c_lag = apply_visibility_regime(claims, "A_lag30")
    assert ((c_lag["vis_dt"] - c_a["vis_dt"]).dt.days == 30).all()


def test_claims_per_30d_no_single_claim_spike(synth_data):
    _, _, _, _, claims, bene, _ = synth_data
    c_a = apply_visibility_regime(claims, "A")
    one_row = c_a.iloc[[0]].copy()
    p0 = str(one_row["Provider"].iloc[0])
    feat = build_causal_provider_features(one_row, bene, [p0])
    assert abs(float(feat.loc[p0, "claims_per_30d"]) - 1.0) < 1e-5


def test_transductive_and_future_edge_isolation_in_motifs(synth_data):
    """Mutating a test provider OR adding a future Nov claim must NOT alter Jan train motifs."""
    _, _, _, _, claims, _, labels = synth_data
    c_a = apply_visibility_regime(claims, "A")
    provs = labels["Provider"].astype(str).tolist()
    tr_p = provs[:30]
    te_p = provs[30:]
    cutoffs = compute_provider_cutoffs(c_a, horizon_months=1)

    m_base = build_inductive_causal_motif_features(
        c_a, tr_p, allowed_context_providers=set(tr_p), provider_cutoffs=cutoffs, n_null=0
    )

    # 1. Inject massive fake links on TEST providers sharing entities with TRAIN providers
    c_mut_te = c_a.copy()
    extra = c_a.iloc[:15].copy()
    extra["Provider"] = te_p[0]
    extra["ClaimID"] = [f"MUT_TE_{i}" for i in range(len(extra))]
    c_mut_te = pd.concat([c_mut_te, extra], ignore_index=True)

    m_after_te = build_inductive_causal_motif_features(
        c_mut_te, tr_p, allowed_context_providers=set(tr_p), provider_cutoffs=cutoffs, n_null=0
    )
    pd.testing.assert_frame_equal(m_base, m_after_te)

    # 2. Add a FUTURE November claim for a TRAIN provider; January train provider must be unchanged!
    jan_provs = [p for p in tr_p if pd.Timestamp(cutoffs[p]) <= pd.Timestamp("2009-02-28")]
    assert len(jan_provs) > 0
    c_mut_fut = c_a.copy()
    fut = c_a[c_a["Provider"] == jan_provs[0]].iloc[[0]].copy()
    fut["Provider"] = tr_p[-1]
    fut["ClaimID"] = "MUT_FUTURE_NOV"
    fut["ClaimStartDt"] = pd.Timestamp("2009-11-20")
    fut["ClaimEndDt"] = pd.Timestamp("2009-11-22")
    fut["vis_dt"] = pd.Timestamp("2009-11-22")
    fut["vis_dt_A"] = pd.Timestamp("2009-11-22")
    c_mut_fut = pd.concat([c_mut_fut, fut], ignore_index=True)

    m_after_fut = build_inductive_causal_motif_features(
        c_mut_fut, jan_provs, allowed_context_providers=set(tr_p), provider_cutoffs=cutoffs, n_null=0
    )
    pd.testing.assert_frame_equal(m_base.loc[jan_provs], m_after_fut.loc[jan_provs])


def test_temporal_snapshots_no_future_vocab_or_scaler_leakage(synth_data):
    """Mutating month-12 train claims must NOT alter snapshot-0 x_p_seq or vocab."""
    _, _, _, _, claims, bene, labels = synth_data
    provs = labels["Provider"].astype(str).tolist()
    tr_p = provs[:40]
    b1, v1, _ = build_monthly_bundle(claims, bene, provs, tr_p, tr_p, regime="A", spatial_window_months=3, rare_code_min_freq=2)

    c_mut = claims.copy()
    late = c_mut.iloc[:20].copy()
    late["Provider"] = tr_p[0]
    late["ClaimID"] = [f"LATE_{i}" for i in range(len(late))]
    late["ClaimStartDt"] = pd.Timestamp("2009-12-10")
    late["ClaimEndDt"] = pd.Timestamp("2009-12-15")
    late["vis_dt_A"] = pd.Timestamp("2009-12-15")
    late["reimb_amt"] = np.float32(999999.0)
    late["reimb_log"] = np.float32(np.log1p(999999.0))
    late["ClmDiagnosisCode_1"] = "ZZZZ_FUTURE_CODE"
    c_mut = pd.concat([c_mut, late], ignore_index=True)

    b2, v2, _ = build_monthly_bundle(c_mut, bene, provs, tr_p, tr_p, regime="A", spatial_window_months=3, rare_code_min_freq=2)
    assert v1[0].diag_to_idx == v2[0].diag_to_idx, "Future code leaked into snapshot-0 vocab!"
    assert torch.allclose(b1.x_p_seq[:, 0, :], b2.x_p_seq[:, 0, :]), "Future scale stats leaked into snapshot-0 scaler!"


def test_ethgn_is_genuinely_edge_aware(synth_data):
    """Changing `edge_attr` with fixed `x_dict` and `edge_index_dict` MUST change ETHGN logits."""
    _, _, _, _, claims, bene, labels = synth_data
    provs = labels["Provider"].astype(str).tolist()
    b, _, _ = build_monthly_bundle(claims, bene, provs, provs[:40], provs[:40], regime="A", spatial_window_months=2, rare_code_min_freq=1)
    g = b.graphs[min(2, len(b.graphs) - 1)]
    torch.manual_seed(0)
    model = ETHGN(b.metadata, b.node_in_dims, b.prov_tab_dim, edge_attr_dims=b.edge_attr_dims, hidden_dim=16, gru_dim=16, num_heads=4)
    model.eval()
    ea1 = {et: g[et].edge_attr for et in g.edge_types if "edge_attr" in g[et]}
    ea2 = {et: torch.randn_like(ea) * 10.0 for et, ea in ea1.items()}
    assert len(ea1) > 0
    with torch.no_grad():
        h1 = model.encode_snapshot(g.x_dict, g.edge_index_dict, ea1)
        h2 = model.encode_snapshot(g.x_dict, g.edge_index_dict, ea2)
    diff = float((h1 - h2).abs().max().item())
    assert diff > 1e-4, f"ETHGN ignored edge_attr (max diff={diff})!"


def test_motif_injector_confounder_free_and_benchmark(synth_data):
    """Verify no synthetic PHY prefixes, matched marginals, deduplicated GT edges, and y==1 exclusion."""
    _, _, _, _, claims, bene, labels = synth_data
    inj = inject_motifs_into_claims(
        claims, labels, variants=("churn_loop", "phy_triad"), n_rings_per_variant=2, n_lookalike_rings=4, ring_size=3, seed=11
    )
    flagged = set(labels.loc[labels["y"] == 1, "Provider"].astype(str))
    assert not (set(inj.eval_providers) & flagged), "Real flagged providers leaked into eval_providers!"

    syn_rows = inj.claims_injected[inj.claims_injected["ClaimID"].isin(inj.injected_claim_ids)]
    assert not syn_rows["AttendingPhysician"].dropna().astype(str).str.startswith(("INJ_PHY_", "LK_PHY_")).any()
    assert not syn_rows["OperatingPhysician"].dropna().astype(str).str.startswith(("INJ_PHY_", "LK_PHY_")).any()
    assert syn_rows["ClmAdmitDiagnosisCode"].isna().all(), "Template ClmAdmitDiagnosisCode leaked onto synthetic claims!"

    # Identical n_diag and n_proc between positive rings and look-alike clusters
    pos_provs = set(inj.y_motif_labels.loc[inj.y_motif_labels["y_motif"] == 1, "Provider"])
    lk_provs = set(inj.y_motif_labels.loc[inj.y_motif_labels["variant"] == "lookalike_referral", "Provider"])
    pos_syn = syn_rows[syn_rows["Provider"].isin(pos_provs)]
    lk_syn = syn_rows[syn_rows["Provider"].isin(lk_provs)]
    assert pos_syn["n_diag"].mean() == lk_syn["n_diag"].mean()
    assert pos_syn["n_proc"].mean() == lk_syn["n_proc"].mean()

    # Deduplicated GT edges
    keys = [(r["Provider"], r["EntityType"], r["EntityID"], r["ring_id"]) for r in inj.ring_edges_gt]
    assert len(keys) == len(set(keys))

    # Full motif benchmark runner smoke test
    res = run_motif_benchmark(
        claims, bene, labels,
        train_variants=("churn_loop",), test_variants=("phy_triad",),
        n_rings_per_variant=2, n_lookalike_rings=4, seed=11,
    )
    assert set(res["models"].keys()) == {"B2_XGB", "B2plus_XGB_Graph"}


def test_two_level_explainer_symmetric_mask_training_and_ig(synth_data):
    _, _, _, _, claims, bene, labels = synth_data
    provs = labels["Provider"].astype(str).tolist()
    b, _, _ = build_monthly_bundle(claims, bene, provs, provs[:30], provs[:30], regime="A", spatial_window_months=2, rare_code_min_freq=1)
    g = b.graphs[min(1, len(b.graphs) - 1)]
    model = ETHGN(b.metadata, b.node_in_dims, b.prov_tab_dim, edge_attr_dims=b.edge_attr_dims, hidden_dim=16, gru_dim=16, num_heads=4)
    exp = HeteroPGExplainer(b.metadata[1], emb_dim=16, hidden=8)

    t_idx = torch.arange(min(10, len(provs)))
    losses = train_hetero_pg_explainer(model, exp, g, b.x_p_seq, b.dt_seq, b.active_seq, target_t=0, target_providers=t_idx, epochs=3)
    assert len(losses) == 3 and all(np.isfinite(losses))

    with torch.no_grad():
        h_d = model.encode_snapshot_dict(g.x_dict, g.edge_index_dict, {et: g[et].edge_attr for et in g.edge_types if "edge_attr" in g[et]})
        scores = exp.predict_masks(h_d, g.edge_index_dict)
    keep, sp = topk_edge_masks(scores, budget_edges=10)
    assert 0.0 <= sp <= 1.0
    if ("C", "billed_by", "P") in keep and ("P", "rev_billed_by", "C") in keep:
        assert torch.equal(keep[("C", "billed_by", "P")], keep[("P", "rev_billed_by", "C")])

    mg = mask_heterodata_edges(g, keep, symmetric=True)
    assert "edge_attr" in mg[("C", "billed_by", "P")]

    fid = evaluate_subgraph_fidelity(model, b.graphs[:2], b.x_p_seq[:, :2], b.dt_seq[:, :2], b.active_seq[:, :2], 0, 1, scores, budget_edges=10, mask_all_snapshots=True)
    assert np.isfinite(fid["fidelity_plus"]) and np.isfinite(fid["fidelity_minus"])

    h_seq = torch.stack([model.encode_snapshot(gr.x_dict, gr.edge_index_dict, {et: gr[et].edge_attr for et in gr.edge_types if "edge_attr" in gr[et]}) for gr in b.graphs[:2]], dim=1)
    bx = b.x_p_seq[:, 0].median(dim=0).values
    occ = causal_window_occlusion(model, h_seq, b.x_p_seq[:, :2], b.dt_seq[:, :2], b.active_seq[:, :2], 0, 1, baseline_x_p=bx)
    assert len(occ) == 2
    focc = feature_group_occlusion(model, h_seq, b.x_p_seq[:, :2], b.dt_seq[:, :2], b.active_seq[:, :2], 0, 1, {"vol": [0, 1]}, baseline_x_p=bx, graphs=b.graphs[:2])
    assert len(focc) == 1
    ig = integrated_gradients_tabular(model, h_seq, b.x_p_seq[:, :2], b.dt_seq[:, :2], b.active_seq[:, :2], 0, 1, baseline_x_p=bx, steps=4)
    assert ig.shape == (2, b.prov_tab_dim) and np.isfinite(ig).all()

    rec = eval_edge_recovery({("P1", "Phy", "H1"), ("P2", "B", "B9")}, [("P1", "Phy", "H1") if False else {"Provider": "P1", "EntityType": "Phy", "EntityID": "H1"}])
    assert rec["precision"] == 0.5 and rec["recall"] == 1.0 and abs(rec["iou"] - 0.5) < 1e-6


def test_metrics_platt_delong_bootstrap_flip_and_b0():
    # B0 signed z-score avoids 0.5 tie collapse
    X_tr = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
    z_va, z_te = _fit_predict_b0(X_tr, np.array([[0.5, 1.0], [5.0, 10.0]]), X_tr)
    assert z_va[0] < 0.0 < z_va[1] and len(np.unique(z_te)) == 4

    # Platt scaling corrects upward shift (non-separable realistic logits)
    rng_p = np.random.default_rng(123)
    y = np.array([0] * 90 + [1] * 10)
    raw_logits = y * 2.5 + rng_p.normal(0.5, 1.0, size=100)
    params = fit_platt_scaling(raw_logits, y, is_logit=True)
    cal = apply_platt_scaling(raw_logits, params, is_logit=True)
    assert abs(cal.mean() - y.mean()) < 0.02

    # Paired bootstrap & DeLong ROC test
    rng = np.random.default_rng(0)
    pa = np.clip(y * 0.6 + rng.normal(0.2, 0.2, len(y)), 0.01, 0.99)
    pb = np.clip(y * 0.1 + rng.normal(0.4, 0.2, len(y)), 0.01, 0.99)
    boot = paired_bootstrap_ap_diff(y, pa, pb, n_resamples=300, seed=42)
    assert boot["diff"] > 0 and boot["excludes_zero"]
    dl = delong_roc_test(y, pa, pb)
    assert dl["diff"] > 0 and dl["p_value"] < 0.05

    # Earliness edge cases + alert flip rate + Holm
    es_out = compute_earliness_and_delay(
        score_series={"P1": [(1, 0.9), (2, 0.9)], "P2": [(5, 0.95)], "N1": [(1, 0.1), (2, 0.8)]},
        y_map={"P1": 1, "P2": 1, "N1": 0},
        t0_map={"P1": 1, "P2": 5, "N1": 1},
        t_end=5, threshold=0.5, consecutive=2,
    )
    assert es_out["pos_excluded_t0_ge_tend"] == 1.0 and es_out["es"] == 0.75
    assert es_out["benign_false_alert_rate"] == 0.0

    flip = compute_alert_flip_rate(np.array([[0.1, 0.9, 0.1, 0.9]]), np.array([0]), threshold=0.5)
    assert abs(flip - 1.0) < 1e-6

    adj = holm_bonferroni({"a": 0.01, "b": 0.03, "c": 0.2})
    assert adj["a"] == 0.03 and adj["b"] == 0.06 and adj["c"] == 0.2


def test_gnn_baselines_and_end_to_end_tabular_smoke(synth_data, tmp_path: Path):
    _, _, _, _, claims, bene, labels = synth_data
    splits = make_provider_splits(claims, labels, n_folds=5, val_frac=0.15, volume_bins=2, seed=42)
    for f in splits["folds"]:
        assert not (set(f["train"]) & set(f["val"]))
        assert not (set(f["train"]) & set(f["test"]))
        assert not (set(f["val"]) & set(f["test"]))

    res = run_tabular_benchmark(
        claims, bene, labels, splits,
        horizons_months=[1, 3], regime="A", seeds=[42, 101],
        bootstrap_resamples=200, n_null=2, oof_dir=tmp_path / "oof", use_cache=False,
    )
    assert res["inductive_motifs"] is True
    assert "provenance" in res and "git_sha" in res["provenance"]
    assert "p_holm_global" in res["horizons"]["3"]["paired_vs_B2_XGB"]["B2plus_XGB_Graph"]
    assert "seed_ap_std" in res["horizons"]["3"]["models"]["B1_LogReg"]
    assert "thresholds_json" in np.load(tmp_path / "oof" / "tabular_regime_A_h1m.npz", allow_pickle=True).files

    # Comparator uses saved thresholds cleanly
    aggregate_all_results(artifacts_dir=tmp_path, reports_dir=tmp_path / "reports")
    assert (tmp_path / "reports" / "FINAL_RESULTS_TABLE.md").exists()

    # Smoke forward on B3_GAT (edge_dim=1), B4_HeteroSAGE, B5_TempHomog
    m_gat = StaticHomogGNN(6, hidden_dim=16, arch="gat")
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    ew = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
    assert m_gat(torch.randn(4, 6), ei, ew).shape == (4,)

    m_hs = StaticHeteroGNN((["P", "C"], [("C", "billed_by", "P"), ("P", "rev_billed_by", "C")]), {"P": 6, "C": 4}, hidden_dim=16, arch="heterosage")
    out_hs = m_hs({"P": torch.randn(3, 6), "C": torch.randn(2, 4)}, {("C", "billed_by", "P"): torch.tensor([[0, 1], [0, 1]]), ("P", "rev_billed_by", "C"): torch.tensor([[0, 1], [0, 1]])})
    assert out_hs.shape == (3,)

    m_b5 = TempHomogGNN(6, hidden_dim=16, gru_dim=16)
    h = m_b5.encode_snapshot(torch.randn(4, 6), ei, ew)
    out_b5 = m_b5.forward_sequence(h.unsqueeze(1).repeat(1, 2, 1), torch.randn(4, 2, 6), torch.zeros(4, 2, 1), torch.ones(4, 2, 1))
    assert out_b5.shape == (4, 2)
