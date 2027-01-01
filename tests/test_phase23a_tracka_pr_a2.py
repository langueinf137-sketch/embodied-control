"""Wave 0 CPU unit tests for Phase 23A-A2 Track A disjoint train_p21a DAgger calibrator & force guard."""
from __future__ import annotations
import numpy as np, torch
from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase23a_tracka_pr_a2 import (
    REGRASP_OFFSETS_M_A2, TRAIN_P21A_HOLDOUT_SEEDS_A2, TRAIN_P21A_R1_SEEDS_A2, TRAIN_P21A_R2_SEEDS_A2,
    USES_PRIVILEGED_BORE_POSE_23A_A2, USES_PROPRIO_23A_A2, USES_QVEL_23A_A2, USES_TCP_POS_IN_VISION_23A_A2,
    VAL_A_FULL100_SEEDS_A2, Phase23AA2Config, VisuoWrenchResidualCalibrator23A2, WristFTTare23AA2,
    apply_incremental_slew_and_force_guard_a2, build_visuo_wrench_calib_feat_214d_a2,
)

def test_p23a_a2_disjoint_seed_vault_and_zero_privilege_calibrator() -> None:
    assert not (USES_PROPRIO_23A_A2 or USES_QVEL_23A_A2 or USES_TCP_POS_IN_VISION_23A_A2 or USES_PRIVILEGED_BORE_POSE_23A_A2)
    gt = guard_phase21_eval_seeds(TRAIN_P21A_R1_SEEDS_A2 + TRAIN_P21A_R2_SEEDS_A2 + TRAIN_P21A_HOLDOUT_SEEDS_A2, mode="train_p21a")
    gv = guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS_A2, mode="val_a")
    assert gt["vault_locked_clean"] and gv["vault_locked_clean"] and gt["seed_range"] == [20000, 20079] and gv["seed_range"] == [7800, 7899] and all(o[2] >= 0.0 for o in REGRASP_OFFSETS_M_A2)
    cal = VisuoWrenchResidualCalibrator23A2(); f214 = build_visuo_wrench_calib_feat_214d_a2(np.zeros(128), np.zeros(64), np.ones(6) * 0.01, np.zeros(11), np.zeros(6), np.zeros(4))
    assert not (cal.USES_PROPRIO or cal.USES_PRIVILEGED_BORE_POSE) and f214.shape == (214,) and np.allclose(cal.calibrate_live_6d(np.ones(6) * 0.01, f214, torch.device("cpu")), np.ones(6) * 0.01, atol=1e-6)

def test_p23a_a2_incremental_guard_preserves_gravity_offset_and_unloads_force() -> None:
    cfg, tare = Phase23AA2Config(), WristFTTare23AA2(); _, ft, fl = tare.update(np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), in_free_air=True)
    assert ft == 0.0 and fl == 0.0
    prev_act, plunge = np.array([0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, -1.0], dtype=np.float32), np.array([0.12, 0.12, 0.08, 0.12, 0.12, 0.12, 0.12, -1.0], dtype=np.float32)
    low, high, Jw = np.full(8, -2.0, dtype=np.float32), np.full(8, 2.0, dtype=np.float32), np.eye(6, 7, dtype=np.float64)
    a_rel, capped = apply_incremental_slew_and_force_guard_a2(plunge, prev_act, Jw, np.array([0.0, 0.0, 18.0, 0.0, 0.0, 0.0]), 19.0, tcp_z_m=0.05, in_grasp_stage=True, near_contact=False, dls_ik_fn=lambda J, dp, dr, **kw: np.concatenate([dp, dr, [0.0]]), act_low=low, act_high=high, cfg=cfg)
    assert capped and abs(float(a_rel[0]) - 0.12) <= 1e-5 and float(a_rel[2]) > 0.122
