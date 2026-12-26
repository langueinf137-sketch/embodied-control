#!/usr/bin/env python3
"""Mac CPU Zero-Compute Unit Tests for Phase 17A (`0.00 CU`, zero-Torch compatible).

Verifies all Phase 17 Charter Wave 0 mandatory Track 17A invariants:
  1. **Seed Firewall & Non-Privileged 103D Obs (`assert_peg_16a_seed_isolation`, `build_spiral_residual_rl_obs_17a`)**:
     - `demo (4000..4219)`, `rl_train (5000..6999)`, `val (7800..7815)` strictly `< 8000` vs `blind >= 8000`.
     - `103D` observation strictly passes `assert_non_privileged_obs`; injecting any privileged key fails closed.
  2. **Non-Privileged Post-Grasp Gripper Hard-Lock (`NonPrivilegedGraspLatch17A`)**:
     - Detects grasp strictly from Panda finger width `qpos[7:9] == 0.020 m` + closed command (`< -0.20`),
       and locks `act[7] == -1.0` (`0` accidental drops under noisy `+1.0` open perturbations!).
  3. **Deterministic Sub-3 mm (`2.5 mm`) Spiral + Tilt Drop-In vs Pure Admittance (`PureCPUSub3mmSpiralPegEnv17A`)**:
     - Starting from a **`3.5 mm` (`> 2.5 mm` hole tolerance) lateral vision bias** AND **`0.093 rad` (`> 0.080 rad`)
       cocked angular misalignment**:
         * `Arm B` (`CartesianAdmittanceFilter15A` without spiral/tilt primitive): stalls at the `-hx` box face (`0%` success).
         * `Arm C` (`CartesianSpiralImpedanceController17A` @ 20 Hz 2-substep): activates contact spiral on `> 5.0 N`
           wall resistance, nulls rim tipping torque via `-K_rot * tau_perp`, sweeps Archimedes spiral to `~3.5 mm`,
           engages `drop_in_latched == True` (`r -> 0`) on axial force drop + forward slip, maintains `0` gripper drops,
           and reaches native `info["success"] == True` (`dx_hole >= 0.035 m`)!
  4. **Zero-Init Equivalence (`Arm D == Arm C` at Step 0) & Finite 64k-Config Clipped PPO Updates**:
     - `PureNumPyPegSpiralResidualPPO17A` outputs exact `0.0` residual at initialization so `Arm D == Arm C`
       bit-identically (`max_abs_diff == 0.0`), and clipped PPO updates (`[-15, 15]` log-ratio clamp) stay finite.
  5. **7-Axis `28/28/28` Symmetric Compound Fault Regression & Cloud Runner / Tarball Guards**:
     - `compute_fault_injection_symmetry_16a` & `derive_s2_s1_boundary_isolated_16a` verified.
     - `MAX_CU_BUDGET_17A == 22.0`, `DEFAULT_PEG_RL_STEPS_17A == 64000`, `>= 65.0 s` backoff, `420 s` zstd timeout.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
BIN_DIR = THIS_DIR.parent.parent / "bin"
for _p in (str(THIS_DIR), str(BIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_tier1_env import NoisyWristFTSensor, assert_non_privileged_obs  # noqa: E402
from phase15a_peg_policy import (  # noqa: E402
    CartesianAdmittanceFilter15A,
    _extract_proprio_18d,
    extract_dual_view_rgb_15a,
)
from phase17a_colab_launch import (  # noqa: E402
    DEFAULT_PEG_RL_STEPS_17A,
    MAX_CU_BUDGET_17A,
    build_phase17a_tarball,
)
from phase17a_colab_runner import (  # noqa: E402
    ENV_PACK_DOWNLOAD_TIMEOUT_S_17A,
    ENV_PACK_EXTRACT_TIMEOUT_S_17A,
    INTER_FILE_PACE_S_17A,
    PacedDriveUploader17A,
    RATE_LIMIT_BACKOFF_SCHEDULE_17A,
)
from phase17a_eval_pipeline import (  # noqa: E402
    ARMS_17A,
    BLIND_SEEDS_17A,
    CTS_COMPILE_SEEDS_17A,
    compute_fault_injection_symmetry_16a,
    derive_s2_s1_boundary_isolated_16a,
)
from phase17a_peg_spiral_impedance_rl import (  # noqa: E402
    CartesianSpiralImpedanceController17A,
    NonPrivilegedGraspLatch17A,
    PEG_BLIND_SEEDS_17A,
    PEG_DEMO_SEEDS_17A,
    PEG_RL_TRAIN_SEEDS_17A,
    PEG_VAL_SEEDS_17A,
    PureCPUSub3mmSpiralPegEnv17A,
    PureNumPyPegSpiralResidualPPO17A,
    RESIDUAL_ACT_DIM_17A,
    RESIDUAL_OBS_DIM_17A,
    SpiralResidualPPOConfig17A,
    assert_peg_16a_seed_isolation,
    build_spiral_residual_rl_obs_17a,
    compute_gae_returns_16a,
    compute_peg_spiral_rl_reward_17a,
)


def test_seed_firewall_and_103d_non_privileged_obs_17a() -> None:
    assert_peg_16a_seed_isolation(
        PEG_DEMO_SEEDS_17A, PEG_RL_TRAIN_SEEDS_17A, PEG_BLIND_SEEDS_17A[:24], val_seeds=PEG_VAL_SEEDS_17A
    )
    assert max(PEG_DEMO_SEEDS_17A) < 8000
    assert max(PEG_RL_TRAIN_SEEDS_17A) < 8000
    assert max(CTS_COMPILE_SEEDS_17A) < 8000
    assert min(PEG_BLIND_SEEDS_17A) >= 8000
    assert min(BLIND_SEEDS_17A) >= 8000

    obs_103 = build_spiral_residual_rl_obs_17a(
        np.zeros(64, dtype=np.float32),
        np.zeros(18, dtype=np.float32),
        np.zeros(6, dtype=np.float32),
        np.zeros(7, dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        np.zeros(4, dtype=np.float32),
    )
    assert obs_103.shape == (103,)
    assert RESIDUAL_OBS_DIM_17A == 103
    assert RESIDUAL_ACT_DIM_17A == 8

    # Confirm privileged key rejection remains active
    with pytest.raises(Exception):
        assert_non_privileged_obs({"proprio": np.zeros(18), "hole_pos_gt": np.zeros(3)})


def test_non_privileged_post_grasp_gripper_hard_lock_17a() -> None:
    latch = NonPrivilegedGraspLatch17A(confirm_ticks=2)
    prop = np.zeros(18, dtype=np.float32)
    prop[7:9] = 0.020  # 20 mm clamped on peg
    prop[16:18] = 0.0

    # Tick 1 with closed command: streak=1 (not yet latched)
    assert latch.update(prop, prev_grip_cmd=-1.0) is False
    # Tick 2 with closed command: streak=2 -> LATCHED!
    assert latch.update(prop, prev_grip_cmd=-1.0) is True

    # Even if noisy RL or base chunk commands +0.95 (OPEN!), hard-lock forces act[7] == -1.0!
    noisy_open_cmd = np.array([0.0, 0.0, 0.0, -1.5, 0.0, 1.2, 0.0, 0.95], dtype=np.float32)
    locked_cmd = latch.lock_action(noisy_open_cmd)
    assert float(locked_cmd[7]) == pytest.approx(-1.0)
    assert latch.locked_steps == 1


def test_sub3mm_biased_contact_spiral_dropin_vs_admittance_stall_17a() -> None:
    """Core Wave 0 physics proof: 3.5 mm lateral bias + 0.093 rad tilt into 2.5 mm hole tolerance."""

    def _biased_vision_base_cmd(env: PureCPUSub3mmSpiralPegEnv17A) -> np.ndarray:
        # Simulates a vision base policy permanently biased +3.5 mm in +Y (> 2.5 mm hole clearance!)
        # pushing straight along +X with ZERO hole ground truth available to the controller!
        sn = env.get_snapshot()
        dq_push = np.linalg.lstsq(sn.jacobian_6x7[:3, :], np.array([0.0055, 0.0, 0.0]), rcond=None)[0]
        return np.concatenate([sn.qpos_7 + dq_push, np.array([-1.0])]).astype(np.float32)

    # 1) Arm B (10 Hz CartesianAdmittanceFilter15A ONLY, no spiral/tilt primitive): MUST stall outside hole!
    env_b = PureCPUSub3mmSpiralPegEnv17A(hole_clearance_radius_m=0.0025, hole_ang_tol_rad=0.080)
    env_b.reset(seed=5100)
    env_b.place_grasped_at_biased_hole_contact(lat_offset_yz_m=(0.0035, 0.0), tilt_pitch_yaw_rad=(0.055, 0.075))
    adm_b = CartesianAdmittanceFilter15A()
    ft_b = NoisyWristFTSensor(seed=5100)
    ft_b.reset(seed=5100)
    succ_b = False
    for st_i in range(75):
        base_a = _biased_vision_base_cmd(env_b)
        nw6 = ft_b.measure(env_b.wrench_6d)
        act_b, _ = adm_b.filter_action(
            base_a,
            qpos_7=env_b.qpos[:7].astype(np.float32),
            jacobian_world_6x7=env_b._J,
            noisy_w6=nw6,
            act_low=env_b.act_low,
            act_high=env_b.act_high,
            step_idx=st_i,
        )
        _, _, _, _, info_b = env_b.step(act_b)
        if info_b["success"]:
            succ_b = True
            break
    assert succ_b is False

    # 2) Arm C (20 Hz CartesianSpiralImpedanceController17A with ContactSpiralTiltSearchPrimitive17A):
    #    MUST trigger spiral, null tipping moment, drop into the 2.5 mm hole, latch r->0, and SUCCEED with 0 drops!
    env_c = PureCPUSub3mmSpiralPegEnv17A(hole_clearance_radius_m=0.0025, hole_ang_tol_rad=0.080)
    env_c.reset(seed=5100)
    obs_c = env_c.place_grasped_at_biased_hole_contact(lat_offset_yz_m=(0.0035, 0.0), tilt_pitch_yaw_rad=(0.055, 0.075))
    ctrl_c = CartesianSpiralImpedanceController17A()
    ctrl_c._prev_grip_cmd = -1.0
    ft_c = NoisyWristFTSensor(seed=5100)
    ft_c.reset(seed=5100)

    succ_c = False
    ever_dropped = False
    peak_f_c = 0.0
    for st_i in range(75):
        prop_c = _extract_proprio_18d(obs_c)
        base_a = _biased_vision_base_cmd(env_c)
        # Inject adversarial +0.8 gripper opening noise on base_a after tick 3 to verify hard-lock prevents drop!
        if st_i >= 3:
            base_a[7] = 0.80
        nw6 = ft_c.measure(env_c.wrench_6d)
        dx_w, _ = ctrl_c.update_kinematic_displacement_history(env_c.tcp_pos, env_c.tcp_quat)
        act_c, meta_c = ctrl_c.compute_joint_command(
            base_a,
            proprio_18d=prop_c,
            qpos_7=env_c.qpos[:7].astype(np.float32),
            tcp_pos=env_c.tcp_pos,
            tcp_quat_wxyz=env_c.tcp_quat,
            jacobian_world_6x7=env_c._J,
            dx_tcp_realized_world=dx_w,
            noisy_w6=nw6,
            act_low=env_c.act_low,
            act_high=env_c.act_high,
            step_idx=st_i,
            rl_action_8=None,
        )
        obs_c, _, _, _, info_c = env_c.step(act_c)
        peak_f_c = max(peak_f_c, float(np.linalg.norm(env_c.wrench_6d[:3])))
        if not info_c["is_grasped"]:
            ever_dropped = True
        if info_c["success"]:
            succ_c = True
            break

    assert ever_dropped is False
    assert ctrl_c.spiral.total_spiral_triggers >= 1
    assert ctrl_c.spiral.total_drop_in_latches >= 1
    assert ctrl_c.spiral.drop_in_latched is True
    assert ctrl_c.spiral.r_cur_m == 0.0
    assert succ_c is True
    assert peak_f_c < 45.0


def test_zero_init_arm_d_equals_arm_c_and_finite_ppo_update_17a() -> None:
    cfg = SpiralResidualPPOConfig17A(rollout_steps=32, ppo_epochs=3, minibatch_size=16, lr=3e-3)
    ppo = PureNumPyPegSpiralResidualPPO17A(cfg, seed=1701)

    env = PureCPUSub3mmSpiralPegEnv17A()
    env.reset(seed=5200)
    obs = env.place_grasped_at_biased_hole_contact()
    b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
    prop = _extract_proprio_18d(obs)
    w7 = np.asarray(embed_tactile_wrench_7d(env.wrench_6d), dtype=np.float32)

    ctrl_c = CartesianSpiralImpedanceController17A()
    ctrl_d = CartesianSpiralImpedanceController17A()
    dx_c, hist_c = ctrl_c.update_kinematic_displacement_history(env.tcp_pos, env.tcp_quat)
    dx_d, hist_d = ctrl_d.update_kinematic_displacement_history(env.tcp_pos, env.tcp_quat)

    rl_obs = build_spiral_residual_rl_obs_17a(
        np.zeros(64, dtype=np.float32),
        prop,
        hist_d,
        w7,
        ctrl_d.spiral.get_axial_wrench_features_4d(),
        ctrl_d.spiral.get_phase_features_4d(),
        base_rgb=b_rgb,
        wrist_rgb=w_rgb,
    )
    rl_init_a8 = ppo.act_deterministic(rl_obs)
    assert np.all(rl_init_a8 == 0.0)

    base_a = np.concatenate([env.qpos[:7].astype(np.float32) + 0.01, np.array([-1.0], dtype=np.float32)])
    act_c, _ = ctrl_c.compute_joint_command(
        base_a,
        proprio_18d=prop,
        qpos_7=env.qpos[:7].astype(np.float32),
        tcp_pos=env.tcp_pos,
        tcp_quat_wxyz=env.tcp_quat,
        jacobian_world_6x7=env._J,
        dx_tcp_realized_world=dx_c,
        noisy_w6=env.wrench_6d,
        act_low=env.act_low,
        act_high=env.act_high,
        step_idx=0,
        rl_action_8=None,
    )
    act_d, _ = ctrl_d.compute_joint_command(
        base_a,
        proprio_18d=prop,
        qpos_7=env.qpos[:7].astype(np.float32),
        tcp_pos=env.tcp_pos,
        tcp_quat_wxyz=env.tcp_quat,
        jacobian_world_6x7=env._J,
        dx_tcp_realized_world=dx_d,
        noisy_w6=env.wrench_6d,
        act_low=env.act_low,
        act_high=env.act_high,
        step_idx=0,
        rl_action_8=rl_init_a8,
    )
    assert float(np.max(np.abs(act_d - act_c))) == 0.0

    # Verify clipped PPO update stays strictly finite under extreme log-prob differences
    rng = np.random.default_rng(1709)
    obs_b = rng.normal(0.0, 1.0, size=(32, 103)).astype(np.float32)
    u_b = rng.normal(0.0, 0.2, size=(32, 8)).astype(np.float32)
    old_lp = np.full(32, -80.0, dtype=np.float32)  # Tests [-15, 15] log-ratio clamp!
    rews = rng.normal(1.0, 0.3, size=32).astype(np.float32)
    vals = np.zeros(32, dtype=np.float32)
    dones = np.zeros(32, dtype=np.float32)
    dones[-1] = 1.0
    adv, rets = compute_gae_returns_16a(rews, vals, dones, last_value=0.0)
    st = ppo.ppo_update(obs_b, u_b, old_lp, adv, rets)
    assert all(math.isfinite(v) for v in st.values())

    r_tot, f_pen, s_pen = compute_peg_spiral_rl_reward_17a(1.2, 26.0, u_b[0], drop_in_just_latched=True)
    assert math.isfinite(r_tot) and f_pen > 0.0 and s_pen >= 0.0


def test_7axis_symmetry_regression_and_runner_tarball_guards_17a() -> None:
    counts_28 = {a: 28 for a in ARMS_17A}
    sym = compute_fault_injection_symmetry_16a(counts_28, counts_28, counts_28)
    assert sym["fault_injection_symmetric"] is True
    assert (
        derive_s2_s1_boundary_isolated_16a(
            s1_normal_policy_steps=1200,
            s1_interruptions_during_normal=0,
            s2_async_replans_submitted_outside_reobserve=0,
            s2_sync_vlm_calls_after_step0=0,
        )
        is True
    )

    assert MAX_CU_BUDGET_17A == pytest.approx(22.0)
    assert DEFAULT_PEG_RL_STEPS_17A == 64000
    assert min(RATE_LIMIT_BACKOFF_SCHEDULE_17A) >= 65.0
    assert INTER_FILE_PACE_S_17A >= 2.0
    assert ENV_PACK_EXTRACT_TIMEOUT_S_17A >= 420.0
    assert ENV_PACK_DOWNLOAD_TIMEOUT_S_17A >= 600.0
    with pytest.raises(ValueError, match="65.0"):
        PacedDriveUploader17A(backoff_schedule_s=(20.0, 65.0), skip_init_auth=True)

    tp, rels = build_phase17a_tarball()
    try:
        assert tp.is_file() and tp.stat().st_size > 10_000
        assert "stacks/jepa_lewm/phase17a_peg_spiral_impedance_rl.py" in rels
        assert "stacks/jepa_lewm/phase17a_eval_pipeline.py" in rels
        assert "stacks/jepa_lewm/phase17a_make_preview.py" in rels
    finally:
        tp.unlink(missing_ok=True)


def test_multi_tier_fallback_and_wave_orchestrator_guards_17a() -> None:
    from phase17_wave_orchestrator import build_wave_commands, detect_allocated_gpu_from_log
    from phase17a_colab_launch import validate_fallback_gpus_17a

    assert validate_fallback_gpus_17a("L4,T4") == "L4,T4"
    assert validate_fallback_gpus_17a("t4") == "T4"
    assert validate_fallback_gpus_17a("") == ""
    with pytest.raises(Exception):
        validate_fallback_gpus_17a("V100")

    cmd_a1, log_a1, cmd_b1, log_b1 = build_wave_commands(1, sys.executable)
    assert "L4,T4" in cmd_a1
    n_smoke = int(cmd_a1[cmd_a1.index("--n-per-axis") + 1])
    assert n_smoke >= 2, f"Wave 1 smoke --n-per-axis must be >=2 so seed 8001 (%3==0) triggers faults, got {n_smoke}"
    assert any(s % 3 == 0 for s in BLIND_SEEDS_17A[:n_smoke])
    assert "Embodied_AI_Cloud/runs/phase17_a_smoke" in cmd_a1
    assert "16" in cmd_a1[cmd_a1.index("--peg-train-demos") + 1]
    assert "Embodied_AI_Cloud/runs/phase17_b_smoke" in cmd_b1
    assert str(log_a1) == "/tmp/p17a_w1_smoke.log" and str(log_b1) == "/tmp/p17b_w1_smoke.log"

    launch_a_src = (THIS_DIR / "phase17a_colab_launch.py").read_text(encoding="utf-8")
    launch_b_src = (THIS_DIR.parent / "stack_b" / "phase17b_colab_launch.py").read_text(encoding="utf-8")
    assert "if session_owned:" in launch_a_src
    assert "if session_owned:" in launch_b_src
    assert detect_allocated_gpu_from_log(Path("/nonexistent/log")) is None

