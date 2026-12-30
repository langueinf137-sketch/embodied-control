"""Wave 0 CPU unit tests for Phase 23A-v3 Track A bounded-Z spiral latch, <25N force relief & 1/6 bore unwedge."""
from __future__ import annotations
import numpy as np
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase23a_tracka_v3 import (
    REGRASP_OFFSETS_M_V3, USES_PRIVILEGED_BORE_POSE_23A_V3, USES_PROPRIO_23A_V3,
    USES_QVEL_23A_V3, USES_TCP_POS_IN_VISION_23A_V3, VAL_A_FULL100_SEEDS_V3,
    Phase23AV3Config, WristFTTare23AV3, compute_bore_rcc_unwedge_1of6_23av3, compute_universal_force_relief_23av3,
)

def test_p23a_v3_zero_privilege_seed_vault_and_safe_xy_regrasp() -> None:
    assert not (USES_PROPRIO_23A_V3 or USES_QVEL_23A_V3 or USES_TCP_POS_IN_VISION_23A_V3 or USES_PRIVILEGED_BORE_POSE_23A_V3)
    g = guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS_V3, mode="val_a")
    assert g["seed_count"] == 100 and g["seed_range"] == [7800, 7899] and g["vault_locked_clean"] is True
    assert all(off[2] >= -0.0020 for off in REGRASP_OFFSETS_M_V3)

def test_p23a_v3_universal_force_relief_and_1of6_unwedge_forward_progress() -> None:
    cfg, tare = Phase23AV3Config(), WristFTTare23AV3()
    _, ft, fl = tare.update(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), in_free_air=True)
    assert ft == 0.0 and fl == 0.0
    assert np.allclose(compute_universal_force_relief_23av3(np.array([-8.0, 0.0, 0.0, 0, 0, 0]), 8.0, cfg), np.zeros(3))
    rel = compute_universal_force_relief_23av3(np.array([-22.0, 0.0, 10.0, 0, 0, 0]), 24.0, cfg)
    assert rel[0] < -0.001 and rel[2] > 0.0005
    ax = np.array([1.0, 0.0, 0.0])
    assert sum(float(np.dot(compute_bore_rcc_unwedge_1of6_23av3(np.zeros(6), ax, 5, p, cfg)[0], ax)) for p in range(6)) > 0.010
