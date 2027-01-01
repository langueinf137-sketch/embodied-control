"""Wave 0 CPU Unit & Zero-Trust Verification Tests for Phase 22/23 A100 Population Foundry."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stacks.jepa_lewm.phase21_seed_vault import (
    VAL_SEEDS_P21A_ACTIVE24,
    assert_phase21_seed_vault_integrity,
    guard_phase21_eval_seeds,
)
from stacks.jepa_lewm.phase21a_diff_force_critic import VAL_SEEDS_P21A_HOLDOUT24
from stacks.visuo_wrench_jepa.phase22_a100_population_foundry import (
    DEFAULT_POPULATION_GENES_23A,
    MASTER_HISTORY_L_MAX_23A,
    MASTER_HORIZON_H_MAX_23A,
    USES_PRIVILEGED_BORE_POSE_23A,
    USES_PROPRIO_23A,
    USES_QVEL_23A,
    USES_TCP_POS_IN_VISION_23A,
    NonPrivilegedWristFTLeadEstimator23A,
    apply_incremental_pd_force_guardrail_23a,
    audit_foundry_champion_val_a_23a,
    build_sapien_master_sliding_windows_23a,
    compute_contact_bank_quantile_stats_23a,
    compute_gene_spiral_preload_23a,
    pack_sapien_zero_proprio_contact_24d_23a,
    resolve_foundry_scale_from_cu_budget,
    score_sapien_tournament_arm_23a,
    slice_candidate_lh_dataset_23a,
    train_single_population_candidate_a100_23a,
)
from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchACJEPAConfig22,
)
from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
    HistoryRolloutVisuoWrenchACJEPA22B,
    JointBoundaryTrainConfig22B,
)


def _toy_dls_ik(
    J: np.ndarray,
    dp: np.ndarray,
    dr: np.ndarray,
    *,
    damping: float = 0.055,
    max_pos_step_m: float = 0.006,
    max_rot_step_rad: float = 0.025,
    max_dq_rad: float = 0.030,
) -> np.ndarray:
    dp_c = np.asarray(dp, dtype=np.float64).reshape(3)
    pn = float(np.linalg.norm(dp_c))
    if pn > max_pos_step_m and pn > 1e-12:
        dp_c = dp_c * (max_pos_step_m / pn)
    dr_c = np.asarray(dr, dtype=np.float64).reshape(3)
    rn = float(np.linalg.norm(dr_c))
    if rn > max_rot_step_rad and rn > 1e-12:
        dr_c = dr_c * (max_rot_step_rad / rn)
    twist = np.concatenate([dp_c, dr_c], axis=0)
    jjt = J @ J.T + (float(damping) ** 2) * np.eye(6, dtype=np.float64)
    dq = J.T @ np.linalg.solve(jjt, twist)
    return np.clip(dq, -float(max_dq_rad), float(max_dq_rad))


class TestPhase22A100PopulationFoundry(unittest.TestCase):
    def test_zero_proprio_and_nine_partition_seed_firewall(self) -> None:
        self.assertFalse(USES_PROPRIO_23A)
        self.assertFalse(USES_QVEL_23A)
        self.assertFalse(USES_TCP_POS_IN_VISION_23A)
        self.assertFalse(USES_PRIVILEGED_BORE_POSE_23A)
        self.assertFalse(NonPrivilegedWristFTLeadEstimator23A.USES_PROPRIO)

        vault = assert_phase21_seed_vault_integrity(pre_unassign_drain_s=35.0)
        self.assertTrue(vault["vault_locked_clean"])

        for cu in (12.0, 65.0):
            sc = resolve_foundry_scale_from_cu_budget(cu_budget_limit=cu, max_wall_s=17100)
            self.assertEqual(sc.population_size_k, 8)
            guard_phase21_eval_seeds(sc.mujoco_critic_seeds, mode="train_p21a")
            guard_phase21_eval_seeds(sc.mujoco_egl_p21a_seeds, mode="train_p21a")
            guard_phase21_eval_seeds(sc.mujoco_egl_p22_seeds, mode="train_p22")
            guard_phase21_eval_seeds(sc.sapien_bank_seeds, mode="train_p21a")
            guard_phase21_eval_seeds(sc.tournament_round1_seeds, mode="train_p21a")
            guard_phase21_eval_seeds(sc.tournament_round2_seeds, mode="train_p21a")
            s_bank = set(sc.sapien_bank_seeds)
            s_r1 = set(sc.tournament_round1_seeds)
            s_r2 = set(sc.tournament_round2_seeds)
            s_val = set(VAL_SEEDS_P21A_ACTIVE24) | set(VAL_SEEDS_P21A_HOLDOUT24)
            self.assertEqual(len(s_bank & s_r1), 0)
            self.assertEqual(len(s_bank & s_r2), 0)
            self.assertEqual(len(s_r1 & s_r2), 0)
            self.assertEqual(len((s_bank | s_r1 | s_r2) & s_val), 0)

    def test_k8_population_genes_and_15m_25m_param_band(self) -> None:
        self.assertEqual(len(DEFAULT_POPULATION_GENES_23A), 8)
        ids = {g.candidate_id for g in DEFAULT_POPULATION_GENES_23A}
        self.assertEqual(len(ids), 8)
        lh_pairs = {(g.history_len_l, g.horizon_h) for g in DEFAULT_POPULATION_GENES_23A}
        self.assertGreaterEqual(len(lh_pairs), 5)

        for l_val, h_val in sorted(lh_pairs):
            tcfg = JointBoundaryTrainConfig22B(history_len_l=l_val, rollout_horizon_h=h_val)
            mcfg = VisuoWrenchACJEPAConfig22()
            model = HistoryRolloutVisuoWrenchACJEPA22B(mcfg, tcfg)
            n_params = model.count_total_parameters()
            self.assertGreaterEqual(n_params, TARGET_PARAM_MIN_P22)
            self.assertLessEqual(n_params, TARGET_PARAM_MAX_P22)

        for g in DEFAULT_POPULATION_GENES_23A:
            self.assertGreaterEqual(g.spiral_preload_min_m, 0.00100)
            p_hi = compute_gene_spiral_preload_23a(np.zeros(6, dtype=np.float32), gene=g, f_lead_n=0.5)
            p_lo = compute_gene_spiral_preload_23a(
                np.array([-9.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), gene=g, f_lead_n=9.0
            )
            self.assertAlmostEqual(p_hi, g.spiral_preload_max_m, places=6)
            self.assertGreaterEqual(p_lo, 0.00100)

    def test_incremental_pd_guardrail_preserves_gravity_hold_and_relieves_impact(self) -> None:
        J = np.zeros((6, 7), dtype=np.float64)
        for i in range(6):
            J[i, i] = 0.50
        lo = -2.5 * np.ones(7, dtype=np.float32)
        hi = 2.5 * np.ones(7, dtype=np.float32)
        gene = DEFAULT_POPULATION_GENES_23A[2]

        q_hold = np.array([0.04, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        act_in = np.append(q_hold, 0.0).astype(np.float32)
        act_out, diag_idle = apply_incremental_pd_force_guardrail_23a(
            act_in,
            prev_q_cmd_7=q_hold.copy(),
            jacobian_world_6x7=J,
            w6_tared=np.zeros(6, dtype=np.float32),
            f_lead_n=0.2,
            tcp_pos=np.array([0.10, 0.0, 0.12]),
            aligned_insert_dir_world=np.array([1.0, 0.0, 0.0]),
            act_low=lo,
            act_high=hi,
            fsm_state_str="GUARDED_CONTACT_SPIRAL",
            dls_ik_fn=_toy_dls_ik,
            gene=gene,
        )
        np.testing.assert_allclose(act_out, act_in, atol=1e-7)
        self.assertFalse(diag_idle["step_paced"])
        self.assertFalse(diag_idle["reaction_relieved"])

        q_push = q_hold.copy()
        q_push[0] += 0.012
        act_push = np.append(q_push, 0.0).astype(np.float32)
        w_wall = np.array([-6.8, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32)
        act_rel, diag_rel = apply_incremental_pd_force_guardrail_23a(
            act_push,
            prev_q_cmd_7=q_hold.copy(),
            jacobian_world_6x7=J,
            w6_tared=w_wall,
            f_lead_n=6.85,
            tcp_pos=np.array([0.10, 0.0, 0.12]),
            aligned_insert_dir_world=np.array([1.0, 0.0, 0.0]),
            act_low=lo,
            act_high=hi,
            fsm_state_str="GUARDED_CONTACT_SPIRAL",
            dls_ik_fn=_toy_dls_ik,
            gene=gene,
        )
        self.assertTrue(diag_rel["step_paced"] or diag_rel["reaction_relieved"])
        self.assertLess(float(act_rel[0]), float(act_push[0]))
        self.assertGreaterEqual(float(act_rel[2]), float(q_hold[2]) - 1e-5)

    def test_master_contact_bank_slicing_quantiles_and_cpu_candidate_smoke(self) -> None:
        rng = np.random.default_rng(2305)
        stream: list[dict[str, object]] = []
        for t in range(20):
            w6 = rng.normal(0.0, 1.8, size=6).astype(np.float32)
            ib6 = rng.normal(0.0, 0.01, size=6).astype(np.float32)
            c24 = pack_sapien_zero_proprio_contact_24d_23a(w6, ib6, in_spiral=(t >= 5))
            stream.append(
                {
                    "rgb_112_chw": rng.uniform(0.0, 1.0, size=(3, 112, 112)).astype(np.float32),
                    "c24": c24,
                    "prev_a8": rng.uniform(-0.5, 0.5, size=8).astype(np.float32),
                    "a8": rng.uniform(-0.5, 0.5, size=8).astype(np.float32),
                    "w6_tared": w6,
                    "jammed": bool(t == 12),
                }
            )
        master = build_sapien_master_sliding_windows_23a([stream, stream], stride=2)
        self.assertEqual(master["hist_blc"].shape[1], MASTER_HISTORY_L_MAX_23A)
        self.assertEqual(master["acts_bhd"].shape[1], MASTER_HORIZON_H_MAX_23A)

        sliced_4_3 = slice_candidate_lh_dataset_23a(master, history_len_l=4, horizon_h=3, hazard_force_n=4.0)
        self.assertEqual(sliced_4_3["hist_blc"].shape[1], 4)
        self.assertEqual(sliced_4_3["acts_bhd"].shape[1], 3)
        self.assertEqual(sliced_4_3["rgb_seq"].shape[1], 3)

        critic_ds = {
            "state_16d": rng.normal(0.0, 0.5, size=(32, 16)).astype(np.float32),
            "action_8d": rng.uniform(-1.0, 1.0, size=(32, 8)).astype(np.float32),
            "target_force_n": rng.uniform(0.5, 7.5, size=32).astype(np.float32),
            "target_jam": (rng.uniform(0.0, 1.0, size=32) > 0.7).astype(np.float32),
        }
        q_stats = compute_contact_bank_quantile_stats_23a(master, critic_ds)
        self.assertEqual(len(q_stats["wrench_6d_q01"]), 6)
        self.assertLessEqual(q_stats["force_norm_quantiles_n"]["q01"], q_stats["force_norm_quantiles_n"]["q99"])

        smoke_bundle = train_single_population_candidate_a100_23a(
            DEFAULT_POPULATION_GENES_23A[1],
            train_master_ds=master,
            val_sapien_master_ds=master,
            critic_ds=critic_ds,
            device=torch.device("cpu"),
            acjepa_steps=2,
            acjepa_batch_size=4,
            critic_steps=4,
        )
        self.assertTrue(smoke_bundle["metrics"]["param_band_15m_25m_ok"])

    def test_tournament_scorer_penalizes_false_gravity_sag_and_auditor(self) -> None:
        pr56_style_arm = {
            "sr_wilson95": {"k": 1, "n": 6},
            "drop_in_latches_total": 6,
            "peak_forces_n": [6.5, 7.0, 8.2, 9.1, 10.4, 11.0],
            "per_seed_diagnostics": [
                {"success": (i == 0), "drop_in_latched": True, "fin_z_mm": (-8.0 if i == 0 else -42.0)}
                for i in range(6)
            ],
        }
        healthy_arm = {
            "sr_wilson95": {"k": 4, "n": 6},
            "drop_in_latches_total": 5,
            "peak_forces_n": [3.8, 4.1, 4.4, 4.6, 4.7, 4.9],
            "per_seed_diagnostics": [
                {"success": (i < 4), "drop_in_latched": (i < 5), "fin_z_mm": -6.5}
                for i in range(6)
            ],
        }
        s_bad = score_sapien_tournament_arm_23a(pr56_style_arm)
        s_good = score_sapien_tournament_arm_23a(healthy_arm)
        self.assertEqual(s_bad["false_gravity_sag_latches"], 5)
        self.assertEqual(s_good["false_gravity_sag_latches"], 0)
        self.assertGreater(s_good["composite_fitness"], s_bad["composite_fitness"] + 80.0)

        arm_c_24 = {"sr_wilson95": {"k": 17, "n": 24}, "peak_forces_n": [8.5] * 23 + [12.4]}
        arm_d_24 = {"sr_wilson95": {"k": 18, "n": 24}, "peak_forces_n": [4.2] * 23 + [4.8]}
        hld_c_24 = {"sr_wilson95": {"k": 13, "n": 24}, "peak_forces_n": [9.8] * 23 + [17.4]}
        hld_d_24 = {"sr_wilson95": {"k": 16, "n": 24}, "peak_forces_n": [4.3] * 23 + [4.9]}
        aud = audit_foundry_champion_val_a_23a(
            arm_c_24,
            arm_d_24,
            hld_c_24,
            hld_d_24,
            champion_metrics={
                "candidate_id": "cand_2_balanced_pomdp_l6_h4",
                "param_band_15m_25m_ok": True,
                "anti_collapse_8x_ok": True,
                "latency_50hz": {"p50_le_5ms_redline_ok": True},
            },
        )
        self.assertTrue(aud["foundry_tournament_gate_pass"])
        self.assertTrue(aud["strict_p95_sub_5n_vault_ready"])


if __name__ == "__main__":
    unittest.main()
