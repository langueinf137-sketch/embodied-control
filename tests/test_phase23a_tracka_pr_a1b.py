"""Wave 0 CPU unit tests for Phase 23A-A1b Track A pre-impact PD slew-rate cap & de-duplicated Z-sag."""
from __future__ import annotations
import numpy as np
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase23a_tracka_pr_a1b import (
    REGRASP_OFFSETS_M_A1B, USES_PRIVILEGED_BORE_POSE_23A_A1B, USES_PROPRIO_23A_A1B,
    USES_QVEL_23A_A1B, USES_TCP_POS_IN_VISION_23A_A1B, VAL_A_FULL100_SEEDS_A1B,
    Phase23AA1BConfig, WristFTTare23AA1B, apply_preimpact_and_force_cap_a1b,
)

def test_p23a_a1b_zero_privilege_seed_vault_and_dedup_zsag() -> None:
    assert not (USES_PROPRIO_23A_A1B or USES_QVEL_23A_A1B or USES_TCP_POS_IN_VISION_23A_A1B or USES_PRIVILEGED_BORE_POSE_23A_A1B)
    g = guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS_A1B, mode="val_a")
    assert g["seed_count"] == 100 and g["seed_range"] == [7800, 7899] and g["vault_locked_clean"] is True
    assert all(off[2] >= -0.0015 for off in REGRASP_OFFSETS_M_A1B)
    cfg = Phase23AA1BConfig()
    assert cfg.grasp_max_dq_rad <= 0.025 and cfg.spiral_ring2_z_bias_m <= 0.0025

def test_p23a_a1b_preimpact_slew_cap_and_force_override() -> None:
    cfg, tare = Phase23AA1BConfig(), WristFTTare23AA1B()
    _, ft, fl = tare.update(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), in_free_air=True)
    assert ft == 0.0 and fl == 0.0
    q7, act_plunge = np.zeros(7, dtype=np.float32), np.array([0.4, -0.4, 0.4, 0.4, 0.4, 0.4, 0.4, -1.0], dtype=np.float32)
    low, high, Jw = np.full(8, -2.0, dtype=np.float32), np.full(8, 2.0, dtype=np.float32), np.eye(6, 7, dtype=np.float64)
    dls = lambda J, dp, dr, **kw: np.concatenate([dp, dr, [0.0]])
    a_slew, c_slew = apply_preimpact_and_force_cap_a1b(act_plunge, q7, Jw, np.array([0, 0, 2.0, 0, 0, 0]), 2.0, in_grasp_stage=True, low_z_grasp=True, dls_ik_fn=dls, act_low=low, act_high=high, cfg=cfg)
    assert not c_slew and float(np.max(np.abs(a_slew[:7] - q7))) <= cfg.grasp_max_dq_rad + 1e-6
    a_cap, c_cap = apply_preimpact_and_force_cap_a1b(act_plunge, q7, Jw, np.array([0, 0, 18.0, 0, 0, 0]), 20.0, in_grasp_stage=True, low_z_grasp=True, dls_ik_fn=dls, act_low=low, act_high=high, cfg=cfg)
    assert c_cap and float(a_cap[2]) > 0.005 and float(a_cap[7]) == float(high[7])
