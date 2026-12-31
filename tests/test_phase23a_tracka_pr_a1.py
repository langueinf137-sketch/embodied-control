"""Wave 0 CPU unit tests for Phase 23A-A1 Track A PR #60 baseline + action-override re-grasp collision force cap."""
from __future__ import annotations
import numpy as np
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase23a_tracka_pr_a1 import (
    REGRASP_OFFSETS_M_A1, USES_PRIVILEGED_BORE_POSE_23A_A1, USES_PROPRIO_23A_A1,
    USES_QVEL_23A_A1, USES_TCP_POS_IN_VISION_23A_A1, VAL_A_FULL100_SEEDS_A1,
    Phase23AA1Config, WristFTTare23AA1, apply_regrasp_collision_force_cap_a1,
)

def test_p23a_a1_zero_privilege_seed_vault_and_pr60_baseline_params() -> None:
    assert not (USES_PROPRIO_23A_A1 or USES_QVEL_23A_A1 or USES_TCP_POS_IN_VISION_23A_A1 or USES_PRIVILEGED_BORE_POSE_23A_A1)
    g = guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS_A1, mode="val_a")
    assert g["seed_count"] == 100 and g["seed_range"] == [7800, 7899] and g["vault_locked_clean"] is True
    assert all(off[2] >= -0.0015 for off in REGRASP_OFFSETS_M_A1)
    cfg = Phase23AA1Config()
    assert cfg.z_sag_max_m >= 0.015 and cfg.spiral_dr_per_rad_m >= 0.00030 and cfg.recenter_lift_z_m >= 0.005

def test_p23a_a1_action_override_force_cap_cancels_plunge() -> None:
    cfg, tare = Phase23AA1Config(), WristFTTare23AA1()
    _, ft, fl = tare.update(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), in_free_air=True)
    assert ft == 0.0 and fl == 0.0
    q7, act_plunge = np.zeros(7, dtype=np.float32), np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -1.0], dtype=np.float32)
    low, high, Jw = np.full(8, -2.0, dtype=np.float32), np.full(8, 2.0, dtype=np.float32), np.eye(6, 7, dtype=np.float64)
    dls = lambda J, dp, dr, **kw: np.concatenate([dp, dr, [0.0]])
    a_no, c_no = apply_regrasp_collision_force_cap_a1(act_plunge, q7, Jw, np.array([0, 0, 8.0, 0, 0, 0]), 8.0, in_grasp_stage=True, dls_ik_fn=dls, act_low=low, act_high=high, cfg=cfg)
    assert not c_no and np.allclose(a_no, act_plunge)
    a_cap, c_cap = apply_regrasp_collision_force_cap_a1(act_plunge, q7, Jw, np.array([0, 0, 18.0, 0, 0, 0]), 20.0, in_grasp_stage=True, dls_ik_fn=dls, act_low=low, act_high=high, cfg=cfg)
    assert c_cap and float(a_cap[0]) == 0.0 and float(a_cap[2]) > 0.005 and float(a_cap[7]) == float(high[7])
