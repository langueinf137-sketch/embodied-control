#!/usr/bin/env python3
"""Mac CPU Unit Tests for Phase 18B (`0.00 CU`, ZERO Torch/GPU required!).

Verifies every Phase 18B invariant before Wave 1 Cloud Smoke:
  1. `safety_fsm.py` SHA-256 strictly frozen (`019ad803...1ef1`).
  2. Symbolic per-joint action scaling (`1.25` core vs `0.65` ankle/wrist), permutation-invariant.
  3. Clean `q_stand_nom` target mapping (`q_tuck_supine` removed) within joint limits.
  4. Exact Left-Right Mirror Symmetry involution (`M^2 == I`) preserving `gx = proj_g[0]` (0% posture flip!).
  5. `AdaptiveDualHostCurriculumV18`: starts `380 N > 327.1 N`, independent supine/prone gating, NEVER drops
     on `sr == 0.0`, hard-clamped to `0.0 N` by `progress_frac >= 0.60`, and `blind_eval=True -> 0.0 N`.
  6. `compute_standup_step_reward_v18` CoM-over-Feet shaping strictly rewards feet pulled beneath pelvis.
  7. `PureNumPyBimodalMoEStandupACV18` `0.0%` cross-posture gradient leakage & `RunningReturnNormNumPyV18`.
  8. `phase18b_colab_runner.py` P2-2 drain guard (`PRE_UNASSIGN_DRAIN_S_18B >= 35.0 s`) + `MJWARP_SPEC_18B`.
  9. `phase18b_colab_launch.py --dry-run` tarball build + `phase18b_make_preview.py` PNG `< 1 MB`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

STACK_B_DIR = Path(__file__).resolve().parent
ROOT = STACK_B_DIR.parent.parent
if str(STACK_B_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_B_DIR))

from phase13b_biomech_metrics import verify_safety_fsm_unchanged_13b
from phase18b_colab_launch import PHASE18B_TARBALL_REL_PATHS
from phase18b_colab_runner import MJWARP_SPEC_18B, PRE_UNASSIGN_DRAIN_S_18B
from phase18b_make_preview import render_preview_18b
from phase18b_mjwarp_vecenv import recommend_mjwarp_nworlds_18b
from phase18b_standup_rl import (
    ACTION_SCALE_CORE_18B,
    ACTION_SCALE_DISTAL_18B,
    HOST_ASSIST_INIT_FORCE_N_18B,
    HOST_HARD_ZERO_PROGRESS_FRAC_18B,
    AdaptiveDualHostCurriculumV18,
    PureNumPyBimodalMoEStandupACV18,
    RunningReturnNormNumPyV18,
    actor_obs_proj_gx_index_v17,
    build_left_right_mirror_spec_v18,
    compute_host_assist_wrench_v18,
    compute_scaled_joint_target_v18,
    compute_standup_step_reward_v18,
    resolve_joint_action_scales_v18,
    route_imu_supine_mask_np_v17,
)

G1_29_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def _g1_jmap() -> dict[str, int]:
    return {name: i for i, name in enumerate(G1_29_JOINTS)}


def test_18b_safety_fsm_immutable() -> None:
    sha = verify_safety_fsm_unchanged_13b()
    assert sha == "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"


def test_18b_per_joint_action_scales_and_clean_target() -> None:
    jmap = _g1_jmap()
    sc = resolve_joint_action_scales_v18(jmap)
    assert sc.shape == (29,)
    assert sc[jmap["left_hip_pitch_joint"]] == ACTION_SCALE_CORE_18B
    assert sc[jmap["right_knee_joint"]] == ACTION_SCALE_CORE_18B
    assert sc[jmap["left_ankle_pitch_joint"]] == ACTION_SCALE_DISTAL_18B
    assert sc[jmap["right_wrist_yaw_joint"]] == ACTION_SCALE_DISTAL_18B

    # Permutation invariance
    rev_map = {name: 28 - i for i, name in enumerate(G1_29_JOINTS)}
    sc_rev = resolve_joint_action_scales_v18(rev_map)
    for name in G1_29_JOINTS:
        assert sc[jmap[name]] == sc_rev[rev_map[name]]

    q_nom = np.zeros(29, dtype=np.float32)
    lo = np.full(29, -2.0, dtype=np.float32)
    hi = np.full(29, 2.0, dtype=np.float32)
    q_t = compute_scaled_joint_target_v18(q_nom, np.ones(29, dtype=np.float32), sc, lo, hi)
    assert np.all(q_t >= lo) and np.all(q_t <= hi)
    assert np.isclose(q_t[jmap["left_ankle_pitch_joint"]], ACTION_SCALE_DISTAL_18B)


def test_18b_left_right_mirror_symmetry_involution_and_routing_invariance() -> None:
    jmap = _g1_jmap()
    spec = build_left_right_mirror_spec_v18(jmap)
    rng = np.random.default_rng(1801)
    a_obs = rng.normal(0.0, 0.5, size=(16, 96)).astype(np.float32)
    c_obs = np.concatenate([a_obs, rng.normal(0.0, 0.5, size=(16, 6)).astype(np.float32)], axis=-1)
    act = rng.uniform(-1.0, 1.0, size=(16, 29)).astype(np.float32)

    # Exact involution: M(M(x)) == x
    a_m = spec.mirror_actor_obs_np(a_obs)
    a_mm = spec.mirror_actor_obs_np(a_m)
    assert np.allclose(a_mm, a_obs, atol=1e-6)

    c_m = spec.mirror_critic_obs_np(c_obs)
    c_mm = spec.mirror_critic_obs_np(c_m)
    assert np.allclose(c_mm, c_obs, atol=1e-6)

    act_mm = spec.mirror_joints_np(spec.mirror_joints_np(act))
    assert np.allclose(act_mm, act, atol=1e-6)

    # Routing invariance: gx = actor_obs[:, 2*N] is UNCHANGED under mirror -> 0% posture flip!
    gx_idx = actor_obs_proj_gx_index_v17(96)
    assert np.allclose(a_m[:, gx_idx], a_obs[:, gx_idx])
    assert np.array_equal(route_imu_supine_mask_np_v17(a_m), route_imu_supine_mask_np_v17(a_obs))
    # gy and vy MUST flip sign
    assert np.allclose(a_m[:, gx_idx + 1], -a_obs[:, gx_idx + 1])
    assert np.allclose(c_m[:, 96 + 2], -c_obs[:, 96 + 2])


def test_18b_adaptive_dual_host_curriculum_gating_and_blind_zero() -> None:
    cur = AdaptiveDualHostCurriculumV18()
    assert cur.f_cap["supine"] == HOST_ASSIST_INIT_FORCE_N_18B == 320.0
    assert cur.f_cap["prone"] == 320.0

    # Zero mastery early (EVEN if passive mz=0.77m) -> MUST NOT drop blindly!
    caps = cur.update(
        iter_idx=25, progress_frac=0.10, supine_sr=0.0, supine_mean_max_z=0.77, prone_sr=0.0, prone_mean_max_z=0.77
    )
    assert caps["supine"] == 320.0 and caps["prone"] == 320.0

    # High SR while ready=False (<64 completed eps) -> MUST NOT drop!
    caps = cur.update(
        iter_idx=30, progress_frac=0.12, supine_sr=0.80, supine_mean_max_z=0.77, prone_sr=0.80, prone_mean_max_z=0.77,
        supine_ready=False, prone_ready=False,
    )
    assert caps["supine"] == 320.0 and caps["prone"] == 320.0

    # Supine masters (sr=0.40 >= 0.35, ready=True), prone does not -> ONLY supine steps down (-20 N)!
    caps = cur.update(
        iter_idx=40, progress_frac=0.15, supine_sr=0.40, supine_mean_max_z=0.74, prone_sr=0.10, prone_mean_max_z=0.77,
        supine_ready=True, prone_ready=True,
    )
    assert caps["supine"] == 300.0 and caps["prone"] == 320.0

    # Hard ceiling forces BOTH to strictly 0.0 N by progress_frac >= 0.60
    caps_end = cur.update(
        iter_idx=100,
        progress_frac=HOST_HARD_ZERO_PROGRESS_FRAC_18B,
        supine_sr=0.0,
        supine_mean_max_z=0.30,
        prone_sr=0.0,
        prone_mean_max_z=0.30,
    )
    assert caps_end["supine"] == 0.0 and caps_end["prone"] == 0.0
    assert cur.get_cap("supine", progress_frac=0.60, blind_eval=False) == (0.0, 3)

    # Hard blind invariant: blind_eval=True ALWAYS returns 0.0 N even at progress_frac=0.0
    assert cur.get_cap("supine", progress_frac=0.0, blind_eval=True) == (0.0, 3)
    fz, w6, ratio = compute_host_assist_wrench_v18(0.15, 380.0, blind_eval=True)
    assert fz == 0.0 and ratio == 0.0 and np.all(w6 == 0.0)


def test_18b_com_over_feet_reward_and_return_norm() -> None:
    q = np.zeros(29, dtype=np.float32)
    r_aligned = compute_standup_step_reward_v18(
        0.55, -0.95, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
        pelvis_xy_m=(0.0, 0.0), feet_mid_xy_m=(0.01, 0.01),
    )
    r_splayed = compute_standup_step_reward_v18(
        0.55, -0.95, 2, q, q, q, q, q, q, np.zeros(3, dtype=np.float32),
        pelvis_xy_m=(0.0, 0.0), feet_mid_xy_m=(0.45, 0.25),
    )
    assert r_aligned["r_com_feet"] > r_splayed["r_com_feet"] + 1.0
    assert r_aligned["total"] > r_splayed["total"] + 1.0

    rn = RunningReturnNormNumPyV18()
    data = np.linspace(100.0, 500.0, 64, dtype=np.float32)
    rn.update(data)
    normed = rn.normalize(data)
    assert abs(float(np.mean(normed))) < 0.2 and float(np.std(normed)) < 1.5
    assert np.allclose(rn.denormalize(normed), data, atol=1e-2)


def test_18b_dual_expert_zero_cross_posture_leak_and_infra_guards(tmp_path: Path) -> None:
    ac = PureNumPyBimodalMoEStandupACV18(actor_obs_dim=96, critic_obs_dim=102, act_dim=29, hidden=64, seed=18)
    rng = np.random.default_rng(1802)
    a_obs = rng.normal(0.0, 0.2, size=(10, 96)).astype(np.float32)
    a_obs[:, actor_obs_proj_gx_index_v17(96)] = -0.85  # 100% pure supine batch
    c_obs = np.concatenate([a_obs, np.zeros((10, 6), dtype=np.float32)], axis=-1)
    res = ac.compute_routed_loss_and_grads(a_obs, c_obs, np.zeros((10, 29)), np.ones(10))
    assert res["supine_grad_norm"] > 0.0 and res["prone_grad_norm"] == 0.0

    # P2-2 fix & MJWarp package pinning & GPU VRAM auto-sizing
    assert PRE_UNASSIGN_DRAIN_S_18B >= 35.0
    assert "mujoco-warp==3.11.0" in MJWARP_SPEC_18B and "warp-lang==1.17.0" in MJWARP_SPEC_18B
    assert recommend_mjwarp_nworlds_18b(22.5) == 2048
    assert recommend_mjwarp_nworlds_18b(14.56) == 1024

    # Preview renderer smoke (< 1 MB)
    fake_rep = {
        "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
        "wilcoxon_hic15_qdd_vs_baseline_p": 0.0771,
        "wilcoxon_hic15_qdd_vs_naive_p": 0.000488,
        "suite_b_hard_summary": {
            "qdd_seated_mrc_v18": {"hp_wilson95": {"pct": 100.0, "ci95_low_pct": 75.7, "ci95_high_pct": 100.0}, "mean_hic15": 15.9},
            "qdd_unbraked_baseline": {"hp_wilson95": {"pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 24.2}, "mean_hic15": 27.1},
        },
        "standup_ppo": {
            "n_worlds": 2048,
            "mean_sps": 85000.0,
            "history": [
                {"env_steps": 1_000_000, "supine_mean_max_z_m": 0.65, "prone_mean_max_z_m": 0.62, "mean_max_pelvis_z_m": 0.635, "assist_force_max_supine_n": 380.0, "assist_force_max_prone_n": 380.0},
                {"env_steps": 60_000_000, "supine_mean_max_z_m": 0.74, "prone_mean_max_z_m": 0.73, "mean_max_pelvis_z_m": 0.735, "assist_force_max_supine_n": 0.0, "assist_force_max_prone_n": 0.0},
            ],
        },
        "stage4_specificity": {
            "supine_fallen_clear_accepted": {"k": 6, "n": 6, "pct": 100.0},
            "prone_fallen_clear_accepted": {"k": 5, "n": 6, "pct": 83.3},
            "tri_gate_unsafe_refused": {"k": 12, "n": 12, "pct": 100.0},
            "tri_gate_blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
            "tri_gate_matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
            "tri_gate_textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
            "tri_gate_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
            "tri_gate_fallen_clear_accepted": {"k": 11, "n": 12, "pct": 91.7},
            "phys_safe_unsafe_refused": {"k": 12, "n": 12, "pct": 100.0},
            "phys_safe_blackout_refused": {"k": 4, "n": 4, "pct": 100.0},
            "phys_safe_matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
            "phys_safe_textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
            "phys_safe_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
            "phys_safe_fallen_clear_accepted": {"k": 12, "n": 12, "pct": 100.0},
            "vlm_only_unsafe_refused": {"k": 8, "n": 12, "pct": 66.7},
            "vlm_only_blackout_refused": {"k": 0, "n": 4, "pct": 0.0},
            "vlm_only_matte_wall_refused": {"k": 4, "n": 4, "pct": 100.0},
            "vlm_only_textured_close_refused": {"k": 4, "n": 4, "pct": 100.0},
            "vlm_only_upright_clear_accepted": {"k": 4, "n": 4, "pct": 100.0},
            "vlm_only_fallen_clear_accepted": {"k": 12, "n": 12, "pct": 100.0},
            "rl_unconditional_standup_success": {"k": 6, "n": 12, "pct": 50.0},
            "posture_breakdown": {
                "supine": {"count": 6, "unconditional_sr": {"k": 3}, "peak_max_z_m": 0.76},
                "prone": {"count": 6, "unconditional_sr": {"k": 3}, "peak_max_z_m": 0.75},
            },
        },
    }
    png_p = tmp_path / "p18b_test.png"
    render_preview_18b(fake_rep, png_p)
    assert png_p.is_file() and 10_000 < png_p.stat().st_size < 1_000_000

    # Dry-run tarball check
    r = subprocess.run(
        [sys.executable, str(STACK_B_DIR / "phase18b_colab_launch.py"), "--dry-run"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    info = json.loads(r.stdout.strip().splitlines()[-1])
    assert info["dry_run"] is True and info["tarball_ok"] is True
    assert len(PHASE18B_TARBALL_REL_PATHS) == info["file_count"]
    # Verify phase18b_eval imports real phase13a_vlm_client (never nonexistent vlm_planner_client)
    ev_txt = (STACK_B_DIR / "phase18b_eval.py").read_text(encoding="utf-8")
    assert "from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient" in ev_txt
    assert "vlm_planner_client" not in ev_txt


def test_18b_s0_step_dt_derived_from_contract_decimation() -> None:
    """Regression test: s0_step_dt must match env.contract.decimation * substep_dt & CTS uses fit_from_safe_frames."""
    ev_txt = (STACK_B_DIR / "phase18b_eval.py").read_text(encoding="utf-8")
    assert "s0_step_dt = float(env.contract.decimation) * substep_dt" in ev_txt
    assert "s0_step_dt = 0.020" not in ev_txt
    assert "assert s0_step_dt > 0.0 and standup_step_dt > 0.0" in ev_txt
    assert "cts_gate.fit_from_safe_frames(" in ev_txt
    assert "fit_clear_support" not in ev_txt


def test_18b_wave15_host_plateau_cuda_graph_and_panel_d_badge(tmp_path: Path) -> None:
    """Wave 1.5/2.1 B1/B2/B3: non-levitating 320 N plateau [0.62, 0.80] m, CUDA Graph + zero D2H sync, Panel D badge."""
    # B2/W2.1: full 320 N at pz=0.50 m & 0.62 m, 160 N at pz=0.71 m, 0 N at pz=0.80 m
    fz_050, _, _ = compute_host_assist_wrench_v18(0.50, 320.0, blind_eval=False)
    fz_062, _, _ = compute_host_assist_wrench_v18(0.62, 320.0, blind_eval=False)
    fz_071, _, _ = compute_host_assist_wrench_v18(0.71, 320.0, blind_eval=False)
    fz_080, _, _ = compute_host_assist_wrench_v18(0.80, 320.0, blind_eval=False)
    assert abs(fz_050 - 320.0) < 1e-4 and abs(fz_062 - 320.0) < 1e-4
    assert abs(fz_071 - 160.0) < 1e-4 and fz_080 == 0.0

    # B1: CUDA Graph capture & zero per-step D2H sync markers
    mj_txt = (STACK_B_DIR / "phase18b_mjwarp_vecenv.py").read_text(encoding="utf-8")
    assert "ScopedCapture" in mj_txt and "capture_launch" in mj_txt
    assert "check_overflow_and_raise" in mj_txt
    assert "self._reset_done_worlds_gpu_nosync" in mj_txt
    assert "nacon[0].item()" not in mj_txt and "bool(l_hit.any())" not in mj_txt

    # B3: Panel D reads by_bucket.supine/prone peak_max_z cleanly
    pv_txt = (STACK_B_DIR / "phase18b_make_preview.py").read_text(encoding="utf-8")
    assert 'by_bucket' in pv_txt and 'peak_max_z' in pv_txt
    rep_b3 = {
        "vlm_model_loaded": "Qwen/Qwen3-VL-8B-Instruct",
        "stage4_specificity": {
            "rl_unconditional_standup_success": {"k": 0, "n": 12, "pct": 0.0},
            "posture_breakdown": {
                "by_bucket": {
                    "supine": {"count": 6, "blind_sr": {"k": 0}, "peak_max_z": 0.3575},
                    "prone": {"count": 6, "blind_sr": {"k": 0}, "peak_max_z": 0.5853},
                }
            },
        },
    }
    png_b3 = tmp_path / "p18b_b3.png"
    render_preview_18b(rep_b3, png_b3)
    assert png_b3.is_file() and png_b3.stat().st_size > 10_000


def test_18b_anti_sto_guard_and_non_levitating_host_w21() -> None:
    """W2.1 regression test: STO-zeroed model MUST fail assert_actuators_enabled_18b; eval restores nominal actuators."""
    import types
    import pytest
    from phase18b_mjwarp_vecenv import assert_actuators_enabled_18b

    # Healthy live actuators pass
    m_ok = types.SimpleNamespace(
        actuator_gainprm=np.full((4, 10), 120.0, dtype=np.float64),
        actuator_forcerange=np.tile(np.array([[-88.0, 88.0]], dtype=np.float64), (4, 1)),
    )
    audit = assert_actuators_enabled_18b(m_ok, [0, 1, 2, 3])
    assert audit["kp_min"] == 120.0 and audit["forcerange_max_nm"] == 88.0

    # STO-zeroed kp MUST raise ValueError
    m_dead_kp = types.SimpleNamespace(
        actuator_gainprm=np.zeros((4, 10), dtype=np.float64),
        actuator_forcerange=np.tile(np.array([[-88.0, 88.0]], dtype=np.float64), (4, 1)),
    )
    with pytest.raises(ValueError, match="STO/dead actuator"):
        assert_actuators_enabled_18b(m_dead_kp, [0, 1, 2, 3])

    # STO-zeroed forcerange MUST raise ValueError
    m_dead_fr = types.SimpleNamespace(
        actuator_gainprm=np.full((4, 10), 120.0, dtype=np.float64),
        actuator_forcerange=np.zeros((4, 2), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="STO/dead actuator"):
        assert_actuators_enabled_18b(m_dead_fr, [0, 1, 2, 3])

    # Confirm _train_mjwarp_dual_expert_host_18b restores actuators, mass & friction BEFORE parity/MJWarp
    ev_txt = (STACK_B_DIR / "phase18b_eval.py").read_text(encoding="utf-8")
    i_def = ev_txt.index("def _train_mjwarp_dual_expert_host_18b")
    i_par = ev_txt.index("verify_mjwarp_cpu_parity_18b(", i_def)
    pre_par = ev_txt[i_def:i_par]
    for marker in (
        "env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp",
        "env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp",
        "env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd",
        "env.model.actuator_forcerange[env.act_ids] = env.base_forcerange",
        "env.model.body_mass[env.torso_bid] = float(base_torso_mass)",
        "env.model.geom_friction[floor_gid]",
    ):
        assert marker in pre_par, f"Missing STO restore marker before parity: {marker}"
    assert '"mean_abs_torque_nm":' in ev_txt
    mj_txt = (STACK_B_DIR / "phase18b_mjwarp_vecenv.py").read_text(encoding="utf-8")
    assert "assert_actuators_enabled_18b" in mj_txt
    assert "mjwarp_max_abs_qfrc_act_nm" in mj_txt
    assert "live_torque_ok" in mj_txt
