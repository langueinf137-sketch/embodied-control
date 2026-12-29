"""Wave 0 CPU unit tests for Phase 21 (D1b) Cross-Engine Sim2Sim Physics Migration Gate."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import pytest

from stacks.jepa_lewm.phase21_sim2sim_gate import (
    MAX_SIM2SIM_RETENTION_DROP_PCT,
    USES_PRIVILEGED_SIM2SIM_STATE,
    USES_PROPRIO_IN_TWIN_VISION,
    VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES,
    PegTwinConfig21B,
    build_mujoco_peg_box_bore_twin_xml,
    compute_sim2sim_retention_audit,
    guard_sim2sim_validation_cohorts,
    sample_val_a_twin_perturbation,
)


def test_d1b_sim2sim_retention_gate_math_and_10pct_threshold() -> None:
    assert MAX_SIM2SIM_RETENTION_DROP_PCT == 10.0
    assert USES_PRIVILEGED_SIM2SIM_STATE is False
    assert USES_PROPRIO_IN_TWIN_VISION is False
    assert len(VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES) == 24
    assert sum(VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES) == 13

    # 15/16 -> 15/16 (0.0% drop) passes
    src_b = [1] * 15 + [0]
    tgt_b_ok = [1] * 15 + [0]
    res_ok = compute_sim2sim_retention_audit(src_b, tgt_b_ok)
    assert res_ok["gate_pass"] is True
    assert res_ok["abs_drop_pct"] == 0.0
    assert res_ok["rel_drop_pct"] == 0.0

    # 15/16 -> 14/16 (abs drop 6.25%, rel drop 6.67% <= 10%) passes
    tgt_b_14 = [1] * 14 + [0, 0]
    res_14 = compute_sim2sim_retention_audit(src_b, tgt_b_14)
    assert res_14["gate_pass"] is True
    assert res_14["abs_drop_pct"] == 6.25
    assert res_14["rel_drop_pct"] == 6.67

    # 15/16 -> 11/16 (abs drop 25%, rel drop 26.67% > 10%) fails
    tgt_b_fail = [1] * 11 + [0] * 5
    res_fail = compute_sim2sim_retention_audit(src_b, tgt_b_fail)
    assert res_fail["gate_pass"] is False


def test_d1b_box_bore_twin_xml_geometry_and_seed_firewall() -> None:
    guards = guard_sim2sim_validation_cohorts()
    assert guards["val_a_guard"]["vault_locked_clean"] is True
    assert guards["val_b_guard"]["vault_locked_clean"] is True
    assert guards["val_a_guard"]["headline_blind_claim_permitted"] is False
    assert guards["val_b_guard"]["headline_blind_claim_permitted"] is False

    # Sealed 9000..9023 and Vault 10000..10199 must be rejected by sample_val_a_twin_perturbation
    with pytest.raises(ValueError):
        sample_val_a_twin_perturbation(9000)
    with pytest.raises(PermissionError):
        sample_val_a_twin_perturbation(10105)

    for clr in (0.6, 1.0, 1.5):
        xml_str = build_mujoco_peg_box_bore_twin_xml(
            hole_dy_m=0.005,
            hole_dz_m=-0.004,
            cfg=PegTwinConfig21B(clearance_mm=clr),
        )
        root = ET.fromstring(xml_str)
        assert root.tag == "mujoco"
        geoms = {g.attrib.get("name"): g for g in root.iter("geom")}
        assert {"wall_top", "wall_bot", "wall_left", "wall_right", "wall_back", "peg_geom"} <= set(geoms)
        sensors = {s.attrib.get("name") for s in root.find("sensor") or []}
        assert sensors == {"wrist_force", "wrist_torque"}
