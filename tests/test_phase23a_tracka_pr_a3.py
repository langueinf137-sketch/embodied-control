"""Wave 0 unit tests for Phase 23A-A3 Z-sag restored + non-starving force guard + train_p21a calibrator."""
from __future__ import annotations
import numpy as np, torch
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase23a_tracka_pr_a3 import (
    Phase23AA3Config, TRAIN_P21A_HOLDOUT_SEEDS_A3, TRAIN_P21A_R1_SEEDS_A3, USES_PRIVILEGED_BORE_POSE_23A_A3,
    USES_PROPRIO_23A_A3, VAL_A_FULL100_SEEDS_A3, VisuoWrenchResidualCalibrator23A3,
    apply_non_starving_force_guard_a3, build_visuo_wrench_calib_feat_214d_a3, compute_bore_rcc_unwedge_a3,
)

def test_phase23a_a3_zero_privilege_and_non_starving_guard() -> None:
    assert USES_PROPRIO_23A_A3 is False and USES_PRIVILEGED_BORE_POSE_23A_A3 is False
    assert guard_phase21_eval_seeds(TRAIN_P21A_R1_SEEDS_A3 + TRAIN_P21A_HOLDOUT_SEEDS_A3, mode="train_p21a")["seed_count"] == 72
    assert guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS_A3, mode="val_a")["seed_count"] == 100
    cal = VisuoWrenchResidualCalibrator23A3(); f = build_visuo_wrench_calib_feat_214d_a3(np.zeros(128), np.zeros(64), np.zeros(6), np.zeros(11), np.zeros(6), np.zeros(4))
    assert np.allclose(cal.calibrate_live_6d(np.zeros(6), f, torch.device("cpu")), 0.0)
    cfg, J, ik = Phase23AA3Config(), np.eye(6, 7), (lambda Jm, dp, dr, **kw: np.concatenate([dp, dr, [0.0]]))
    act, prev = np.array([0.06, 0.05, 0.04, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), np.zeros(8, dtype=np.float32)
    out_mid, cap_mid = apply_non_starving_force_guard_a3(act, prev, J, np.array([8.0, 0, 0, 0, 0, 0]), 8.0, tcp_z_m=0.09, in_grasp_unlatched=False, dls_ik_fn=ik, act_low=np.full(8, -1.0), act_high=np.full(8, 1.0), cfg=cfg)
    assert (not cap_mid) and np.allclose(out_mid, act)
    out_hi, cap_hi = apply_non_starving_force_guard_a3(act, prev, J, np.array([18.0, 0, 0, 0, 0, 0]), 18.0, tcp_z_m=0.09, in_grasp_unlatched=False, dls_ik_fn=ik, act_low=np.full(8, -1.0), act_high=np.full(8, 1.0), cfg=cfg)
    dp_u, dr_u, unw = compute_bore_rcc_unwedge_a3(np.array([0.0, 2.0, -1.0, 0.1, 0.2, 0.0]), np.array([1.0, 0.0, 0.0]), 5, 0, cfg)
    assert cap_hi and out_hi[0] > 0.0 and unw and np.linalg.norm(dp_u) <= cfg.rcc_max_pos_m + 1e-9 and np.linalg.norm(dr_u) <= cfg.rcc_max_rot_rad + 1e-9
