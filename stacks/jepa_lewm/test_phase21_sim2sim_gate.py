"""Wave 0 CPU unit tests for Phase 21 Wave II (D1b-v4) Cross-Engine Sim2Sim Gate (5D Red-Line Compliant)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
import pytest

from stacks.jepa_lewm.phase21_sim2sim_gate import (
    MAX_SIM2SIM_RETENTION_DROP_PCT,
    USES_PRIVILEGED_SIM2SIM_STATE,
    USES_PROPRIO_IN_TWIN_VISION,
    VAL_SEEDS_P21A_HOLDOUT24,
    VAL_SEEDS_P21B_HOLDOUT16,
    VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES,
    NeffHoverConsensusFilter21B,
    PegTwinConfig21B,
    build_mujoco_peg_box_bore_twin_xml,
    compute_sim2sim_retention_audit,
    compute_tail_wrench_safety_stats_21b,
    compute_weighted_neff_hover_se_21b,
    guard_sim2sim_validation_cohorts,
    sample_val_a_twin_perturbation,
)


def test_d1b_v4_sim2sim_retention_and_holdout_cohorts() -> None:
    assert MAX_SIM2SIM_RETENTION_DROP_PCT == 10.0
    assert USES_PRIVILEGED_SIM2SIM_STATE is False
    assert USES_PROPRIO_IN_TWIN_VISION is False
    assert VAL_SEEDS_P21A_HOLDOUT24 == tuple(range(7824, 7848))
    assert VAL_SEEDS_P21B_HOLDOUT16 == tuple(range(7916, 7932))
    assert len(VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES) == 24

    guards = guard_sim2sim_validation_cohorts()
    for key in ("val_a_active24_guard", "val_a_holdout24_guard", "val_b_active16_guard", "val_b_holdout16_guard"):
        assert guards[key]["vault_locked_clean"] is True
        assert guards[key]["headline_blind_claim_permitted"] is False

    src_b = [1] * 15 + [0]
    res_14 = compute_sim2sim_retention_audit(src_b, [1] * 14 + [0, 0])
    assert res_14["gate_pass"] is True
    assert res_14["rel_drop_pct"] == 6.67


def test_d1b_v4_neff_weighted_hover_se_and_tail_safety_gate() -> None:
    # Positively autocorrelated & outlier-downweighted sequence MUST yield N_eff < k and SE >= naive i.i.d. SE
    samples = np.array(
        [
            [0.030, -0.0040, 0.0020, 0.0, 0.0, 0.0],
            [0.028, -0.0032, 0.0018, 0.0, 0.0, 0.0],
            [0.026, -0.0021, 0.0014, 0.0, 0.0, 0.0],
            [0.024, -0.0010, 0.0009, 0.0, 0.0, 0.0],
            [0.022, 0.0002, 0.0003, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.08, 0.14, 0.20, 0.26, 0.32], dtype=np.float64)
    st = compute_weighted_neff_hover_se_21b(samples, weights)
    assert st["n_eff_kish"] < 5.0
    assert st["lag1_autocorr_rho"] > 0.0
    assert st["n_eff_adjusted"] < st["n_eff_kish"]
    assert st["consensus_se_yz_m"] > st["iid_naive_se_yz_m"]

    filt = NeffHoverConsensusFilter21B()
    assert filt.USES_PROPRIO is False
    for row in samples:
        _, d = filt.update_visual_6d(row)
    assert d["n_eff"] < d["frames"]
    assert d["consensus_se_yz_mm"] >= d["iid_naive_se_yz_mm"]

    tail = compute_tail_wrench_safety_stats_21b([2.1, 2.4, 2.8, 3.2, 4.4], hard_ceiling=6.0)
    assert tail["tail_gate_pass"] is True
    assert tail["p95"] <= 4.5


def test_d1b_v4_gravity_compensated_tcp_pivoted_xml_and_vault_block() -> None:
    with pytest.raises(ValueError):
        sample_val_a_twin_perturbation(9000)
    with pytest.raises(PermissionError):
        sample_val_a_twin_perturbation(10105)
    pert_hold = sample_val_a_twin_perturbation(7830)
    assert abs(pert_hold["hole_dy_m"]) <= 0.015

    xml_str = build_mujoco_peg_box_bore_twin_xml(hole_dy_m=0.004, hole_dz_m=-0.003, cfg=PegTwinConfig21B(clearance_mm=1.0))
    root = ET.fromstring(xml_str)
    carrier = next(b for b in root.iter("body") if b.attrib.get("name") == "peg_carrier")
    peg_body = next(b for b in root.iter("body") if b.attrib.get("name") == "peg_body")
    tip_site = next(s for s in root.iter("site") if s.attrib.get("name") == "peg_tip_site")
    assert carrier.attrib.get("gravcomp") == "1"
    assert peg_body.attrib.get("gravcomp") == "1"
    assert tip_site.attrib.get("pos") == "0 0 0"
