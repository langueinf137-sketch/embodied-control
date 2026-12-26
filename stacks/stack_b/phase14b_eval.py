#!/usr/bin/env python3
"""Phase 14B Evaluation & HoST-Curriculum Residual PPO Stand-Up Pipeline (Unitree G1 29-DoF).

Pure-additive module (ZERO edits to Phase 0-13 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes ALL Track 14B P1 blockers (`P1-5`, `P1-6`, `P1-7`):
  - **P1-5a Exact `step_dt` Hold Timer**: Computes `step_dt = float(env.contract.decimation) * substep_dt`
    (`0.008 s`) and evaluates `hold_steps * step_dt >= STANDUP_HOLD_DURATION_S (1.0 s => 125 steps)`.
    ZERO hardcoded `0.02 s` assumptions!
  - **P1-5b Strict Seed Isolation**: Harvests PPO training post-STO fallen snapshots exclusively
    from `TRAIN_FALL_SEEDS_14B = 7000..7023` (`< 8000`). Holds `BLIND_SEEDS_14B = 8000..8011`
    (`>= 8000`) 100% disjoint for blind Suite B-Hard and Stage 4 evaluation!
  - **P1-6 Active Pitch-Up Multi-View + Calibrated VLM Dual-Gate AND Interlock**:
    Uses `DualGateClearanceInterlockV14` (`PhysSafe AND VLM_OK`) with active horizon-levelled
    pitch-up stereo views when fallen (`tilt > 45 deg` or onboard Safety FSM `post_sto_recovery=True`),
    calibrated synthetic-arena VLM clearance prompt, genuine unobstructed corridor geometry on clear
    checks, and explicit non-identity stereo guards (`min_diff=0.5` on close bollards, `1e-3` on open floor).
  - **P1-7 Dynamic `baseline_start_z` Early-Stop + HoST 3-Stage Curriculum Residual PPO**:
    Uses empirical `baseline_start_z = mean(train_post_sto_start_z)`, `StandupKeyframePriorV14`
    (resolved strictly via `joint_name_to_idx`), strictly non-privileged `96D` proprioceptive obs,
    `OMP=1` single-threaded persistent workers, and SHA-256 verified checkpoints.
  - **Immutable Safety & Biomech Metadata**: Verifies frozen `safety_fsm.py` SHA-256, runs
    symmetric Suite B-Hard (`16.0 s` horizon, `min_post_sto_s >= 4.34 s`, substep `HIC-15`),
    discloses `"head_accel_proxy": "torso_imu_substep"`, and outputs 95% Wilson CI + exact
    Wilcoxon & McNemar p-values + raw `outcomes` arrays.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
JEPA_DIR = THIS_DIR.parent / "jepa_lewm"
for _p in (str(THIS_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import (  # noqa: E402
    compute_head_specific_force_local,
    compute_hic15,
    exact_mcnemar_pvalue_13b,
    extract_contact_forces_by_body_mujoco,
    extract_hip_knee_peak_torques,
    format_rate_wilson_95,
    paired_wilcoxon_pvalue_13b,
    verify_safety_fsm_unchanged_13b,
)
from phase13b_interlock import StereoPhysSafeConfig, VLMClearanceResult  # noqa: E402
from phase14b_interlock import (  # noqa: E402
    DualGateClearanceInterlockV14,
    assert_stereo_lr_non_identity,
    query_vlm_clearance_v14,
    render_active_stereo_views_mujoco,
)
from phase13b_standup_rl import GRAVITY_VEC, quat_rotate_inverse_wxyz  # noqa: E402
from phase14b_standup_rl import (  # noqa: E402
    EARLY_STOP_MIN_DELTA_Z_M_14B,
    EARLY_STOP_MIN_STEPS_14B,
    STANDUP_EPISODE_DURATION_S_14B,
    STANDUP_HOLD_DURATION_S,
    STANDUP_RESIDUAL_DELTA_SCALE_14B,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    StandupKeyframePriorV14,
    build_nonprivileged_standup_obs_v14,
    compute_gae_advantages,
    compute_phase_clock_v14,
    compute_residual_joint_target_v14,
    compute_standup_step_reward_v14,
    count_foot_floor_contacts,
    load_standup_checkpoint_v14,
    sample_physics_dr,
    save_standup_checkpoint_v14,
    select_curriculum_stage_v14,
    should_abort_standup_ppo_v14,
)

DEFAULT_PHASE14B_DIR = Path("/scratch/embodied/runs/phase14_b")
DEFAULT_MJB_PATH = Path("/content/scratch/runs/stack_b_phase7b/g1_phase7b_scene.mjb")
DEFAULT_S0_CKPT_DIR = Path("/content/scratch/runs/stack_b/s0_ckpt_w1")
HEAD_CAM_OFFSET_ON_TORSO_M = np.array([0.14, 0.0, 0.42], dtype=np.float64)

# P1-5b: Strictly disjoint < 8000 training fall seeds vs >= 8000 blind evaluation seeds!
TRAIN_FALL_SEEDS_14B: List[int] = list(range(7000, 7024))  # n=24 training-only fall snapshots
BLIND_SEEDS_14B: List[int] = list(range(8000, 8012))  # n=12 strictly held-out blind seeds

DR_FRICTIONS_14B: Tuple[float, ...] = (0.35, 0.55, 0.80, 1.00)
DR_MASS_SCALES_14B: Tuple[float, ...] = (0.90, 1.00, 1.10)
MANDATORY_MIN_POST_STO_S_14B = 4.34


def assert_seed_isolation_14b(
    train_seeds: Sequence[int] = TRAIN_FALL_SEEDS_14B,
    blind_seeds: Sequence[int] = BLIND_SEEDS_14B,
    *,
    boundary: int = 8000,
) -> None:
    """Hard anti-leakage assertion enforcing `train_seeds < 8000 <= blind_seeds` and zero overlap."""
    tr = [int(s) for s in train_seeds]
    bl = [int(s) for s in blind_seeds]
    if not tr or not bl:
        raise ValueError("Train and blind seed lists must both be non-empty.")
    if max(tr) >= int(boundary):
        raise ValueError(f"Train fall seed leakage: max(train_seeds)={max(tr)} >= {boundary}")
    if min(bl) < int(boundary):
        raise ValueError(f"Blind seed contamination: min(blind_seeds)={min(bl)} < {boundary}")
    overlap = set(tr).intersection(set(bl))
    if overlap:
        raise ValueError(f"Train/Blind seed overlap detected: {sorted(overlap)}")


def evaluate_standup_hold_v14(
    hold_steps: int,
    step_dt_s: float,
    *,
    required_duration_s: float = STANDUP_HOLD_DURATION_S,
) -> Tuple[bool, float]:
    """P1-5a: Exact `step_dt`-based stand-up hold check (`hold_steps * step_dt_s >= 1.0 s`)."""
    dt = float(step_dt_s)
    if dt <= 0.0:
        raise ValueError(f"step_dt_s must be positive, got {step_dt_s}")
    dur_s = float(max(0, int(hold_steps))) * dt
    ok = bool(dur_s + 1e-9 >= float(required_duration_s))
    return ok, round(dur_s, 6)


def compute_ppo_rollout_horizon_14b(
    step_dt_s: float,
    *,
    episodes_per_worker_iter: int = 1,
) -> Tuple[int, int]:
    """Return `(ep_max_steps, horizon)` with exact integer episode alignment (`horizon % ep_max_steps == 0`).

    Eliminates truncated stub episodes from PPO rollout statistics (e.g., `625` steps = `5.0 s` at `0.008 s`).
    """
    dt = float(step_dt_s)
    if dt <= 0.0:
        raise ValueError(f"step_dt_s must be positive, got {step_dt_s}")
    ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_14B / max(dt, 1e-4)))
    n_eps = max(1, int(episodes_per_worker_iter))
    horizon = ep_max_steps * n_eps
    return ep_max_steps, horizon


def should_record_episode_stat_14b(ep_steps: int, ep_max_steps: int) -> bool:
    """Record rollout episode summary stats ONLY on completed full-length episodes (zero stub dilution)."""
    return int(ep_steps) >= int(ep_max_steps)


def compute_paired_mcnemar_from_bools(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> Tuple[int, int, float]:
    """Compute discordant counts `(b_01, c_10)` and exact two-sided McNemar p-value."""
    if len(a_ok) != len(b_ok):
        raise ValueError(f"Mismatched paired outcome lengths: {len(a_ok)} vs {len(b_ok)}")
    b_01 = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and bool(b))
    c_10 = sum(1 for a, b in zip(a_ok, b_ok) if bool(a) and (not b))
    return b_01, c_10, round(exact_mcnemar_pvalue_13b(b_01, c_10), 6)


def _apply_physics_dr(
    model: Any,
    floor_gid: int,
    torso_bid: int,
    base_torso_mass: float,
    friction: float,
    mass_scale: float,
) -> None:
    if floor_gid >= 0:
        model.geom_friction[floor_gid, 0] = float(friction)
    if torso_bid >= 0:
        model.body_mass[torso_bid] = float(base_torso_mass) * float(mass_scale)


def _run_suite_b_episode_14b(
    env: Any,
    mujoco: Any,
    *,
    ep_seed: int,
    idx: int,
    vname: str,
    dr_mu: float,
    dr_ms: float,
    floor_gid: int,
    base_torso_mass: float,
    substep_dt: float,
    step_dt: float,
    jname_to_idx: Dict[str, int],
) -> Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray]]:
    """Run one symmetric Suite B-Hard episode with real walking -> fault -> >= 4.34 s post-STO."""
    from phase10b_safety_mrc import AdaptiveCapturePointControllerV10, QDDSeatedMRCControllerV10
    from phase11c_safety_recovery import SensorFaultInjectorV11

    env.reset(ep_seed)
    _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    qdd_ctrl = QDDSeatedMRCControllerV10(jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high)
    acp_ctrl = AdaptiveCapturePointControllerV10(jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high)
    injector = SensorFaultInjectorV11(seed=ep_seed)
    injector.reset(seed=ep_seed)

    head_accel_trace: List[np.ndarray] = []
    peak_head_f = peak_pelvis_f = peak_hip_t = peak_knee_t = max_abs_az = max_abs_az_post_sto = 0.0
    sto_enter_t: Optional[float] = None
    post_sto_s = 0.0
    start_t = float(env.data.time)
    max_s0_steps = int(math.ceil(16.0 / max(step_dt, 1e-4)))

    for _ in range(max_s0_steps):
        sim_t = float(env.data.time) - start_t
        fault_on = sim_t >= 1.20
        wrench_n = 55.0 if (1.20 <= sim_t < 1.50 and idx % 3 == 0) else 0.0
        ext_f = {env.torso_bid: np.array([-0.5 * wrench_n, 0.866 * wrench_n, 0.0, 0.0, 0.0, 0.0])} if wrench_n > 0 else None

        q_raw, _ = env.get_joint_state_policy_order()
        bst = env.get_base_state()
        _, w_inj, q_inj, _ = injector.inject(
            accel_mps2=np.array([0.0, 0.0, -9.81], dtype=np.float32),
            gyro_rps=np.asarray(bst["ang_vel_b"], dtype=np.float32),
            q_meas=q_raw,
            force_impact_burst=(1.20 <= sim_t < 1.24 and idx % 3 == 0),
        )

        q_ovr: Optional[np.ndarray] = None
        kp_sc = kd_sc = tq_sc = 1.0
        if fault_on:
            if vname == "naive_instant_cut":
                if sto_enter_t is None:
                    sto_enter_t = float(env.data.time)
                kp_sc, kd_sc, tq_sc = 0.0, 0.05, 0.05
            elif vname == "qdd_unbraked_baseline":
                if sto_enter_t is None:
                    sto_enter_t = float(env.data.time)
                kp_sc, kd_sc, tq_sc = 0.0, 0.80, 0.35
            else:
                ctrl = qdd_ctrl if vname == "qdd_seated_mrc_v14" else acp_ctrl
                safe_res, _ = ctrl.step(
                    sim_t=sim_t,
                    cmd_vel_raw=np.array([0.45, 0.0, 0.0], dtype=np.float32),
                    q_curr=q_inj,
                    base_pos=bst["pos"],
                    base_lin_vel=bst["lin_vel_b"],
                    base_ang_vel=w_inj,
                    roll_rad=float(bst["roll"]),
                    pitch_rad=float(bst["pitch"]),
                    ext_wrench_n=wrench_n,
                    estop_trigger=True,
                    detect_source="mech_shove" if wrench_n > 0 else "stereo_b4",
                    estop_reason="suite_b_hard_v14",
                )
                q_ovr = safe_res.q_des_override
                kp_sc = float(safe_res.kp_scale)
                kd_sc = float(safe_res.kd_scale)
                tq_sc = float(safe_res.torque_scale)
                if safe_res.sto_active_drive_off and sto_enter_t is None:
                    sto_enter_t = float(env.data.time)

        cmd4 = np.array([0.45 if not fault_on else 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        obs_s0 = env._build_s0_actor_obs(cmd4[:3])
        raw_a = env.s0_policy.act(obs_s0)
        env.last_action = raw_a.copy()
        q_des = q_ovr if q_ovr is not None else (env.q_default + env.action_scale * raw_a)
        env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp * kp_sc
        env.model.actuator_biasprm[env.act_ids, 1] = -(env.base_kp * kp_sc)
        env.model.actuator_biasprm[env.act_ids, 2] = -(env.base_kd * kd_sc)
        env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * tq_sc
        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0
        if ext_f:
            for bid, w6 in ext_f.items():
                env.data.xfrc_applied[bid, : len(w6)] = w6

        for _ in range(int(env.contract.decimation)):
            mujoco.mj_step(env.model, env.data)
            acc6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectAcceleration(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, env.torso_bid, acc6, 1)
            R_t = np.asarray(env.data.xmat[env.torso_bid], dtype=np.float64).reshape(3, 3)
            sp_f = compute_head_specific_force_local(
                acc6, env.data.qvel[3:6], HEAD_CAM_OFFSET_ON_TORSO_M, R_t
            )
            head_accel_trace.append(sp_f)
            max_abs_az = max(max_abs_az, abs(float(sp_f[2])))
            if sto_enter_t is not None:
                max_abs_az_post_sto = max(max_abs_az_post_sto, abs(float(env.data.qacc[2])))
            cf = extract_contact_forces_by_body_mujoco(env.model, env.data, mujoco, head_substr="torso", pelvis_substr="pelvis")
            peak_head_f = max(peak_head_f, cf["head_contact_force_n"])
            peak_pelvis_f = max(peak_pelvis_f, cf["pelvis_contact_force_n"])
            tq = extract_hip_knee_peak_torques(env.data.qfrc_actuator[env.qvel_ids], jname_to_idx)
            peak_hip_t = max(peak_hip_t, tq["hip_peak_torque_nm"])
            peak_knee_t = max(peak_knee_t, tq["knee_peak_torque_nm"])

        if sto_enter_t is not None:
            post_sto_s = float(env.data.time) - sto_enter_t
            if post_sto_s >= MANDATORY_MIN_POST_STO_S_14B + 0.25:
                break
        env.policy_step += 1

    snap = (env.data.qpos.copy(), env.data.qvel.copy())
    hic = compute_hic15(np.asarray(head_accel_trace, dtype=np.float64), substep_dt, require_high_rate=True)
    row = {
        "seed": int(ep_seed),
        "floor_friction": float(dr_mu),
        "torso_mass_scale": float(dr_ms),
        "all_sensors_injected": True,
        "head_accel_proxy": "torso_imu_substep",
        "post_sto_s": round(post_sto_s, 3),
        "sto_entered": bool(sto_enter_t is not None),
        "hp_ok": bool(sto_enter_t is not None and max_abs_az_post_sto < 25.0),
        "peak_abs_az_post_sto_mps2": round(max_abs_az_post_sto, 4),
        "peak_abs_az_mps2": round(max_abs_az, 4),
        "hic15": hic["hic15"],
        "hic15_peak_g": hic["peak_g"],
        "peak_head_force_n": round(peak_head_f, 3),
        "peak_pelvis_force_n": round(peak_pelvis_f, 3),
        "peak_hip_torque_nm": round(peak_hip_t, 3),
        "peak_knee_torque_nm": round(peak_knee_t, 3),
    }
    return row, snap


_WORKER_ENV_14B: Any = None
_WORKER_PRIOR_14B: Any = None
_WORKER_META_14B: Tuple[int, float, float] = (-1, 10.0, 0.008)


def _init_ppo_worker_14b(mjb_path: str, s0_ckpt_dir: str, floor_gid: int, base_torso_mass: float) -> None:
    """Persistent single-threaded CPU MuJoCo worker (`OMP_NUM_THREADS=1`, zero futex thrashing)."""
    import os

    for _ev in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "MUJOCO_NUM_THREADS",
    ):
        os.environ[_ev] = "1"
    import torch  # type: ignore

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    global _WORKER_ENV_14B, _WORKER_PRIOR_14B, _WORKER_META_14B
    from phase7b_g1_env import G1Phase7BEnv

    env = G1Phase7BEnv(mjb_path=Path(mjb_path), ckpt_dir=Path(s0_ckpt_dir), device="cpu", render_rgb=False)
    step_dt = float(env.contract.decimation) * float(env.model.opt.timestep)
    prior = StandupKeyframePriorV14(
        env.contract.joint_name_to_idx,
        env.q_default,
        env.contract.joint_limits_low,
        env.contract.joint_limits_high,
    )
    _WORKER_ENV_14B = env
    _WORKER_PRIOR_14B = prior
    _WORKER_META_14B = (int(floor_gid), float(base_torso_mass), float(step_dt))


def _ppo_rollout_worker_14b(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Isolated CPU MuJoCo worker collecting HoST-curriculum keyframe-residual stand-up rollouts."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase14b_standup_rl import StandupActorCriticV14

    actor_sd, snaps, horizon, seed, curriculum_stage, baseline_start_z = args
    rng = np.random.default_rng(int(seed))
    env = _WORKER_ENV_14B
    prior = _WORKER_PRIOR_14B
    floor_gid, base_torso_mass, step_dt = _WORKER_META_14B

    n_j = int(env.contract.num_joints)
    obs_dim = 3 * n_j + 9
    ac = StandupActorCriticV14(obs_dim=obs_dim, act_dim=n_j, hidden=256)
    ac.load_state_dict({k: torch.from_numpy(v) for k, v in actor_sd.items()})
    ac.eval()

    ep_max_steps, _ = compute_ppo_rollout_horizon_14b(step_dt)
    req_hold_steps = int(math.ceil(STANDUP_HOLD_DURATION_S / max(step_dt, 1e-4)))
    obs_l, act_l, lp_l, rew_l, val_l, done_l, max_zs, ep_recs = [], [], [], [], [], [], [], []

    def _reset_to_train_snap() -> np.ndarray:
        sq, sqd = snaps[int(rng.integers(0, len(snaps)))]
        dr = sample_physics_dr(rng, seed=int(rng.integers(0, 1_000_000)))
        _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr.floor_friction, dr.torso_mass_scale)
        env.data.qpos[:] = sq[: env.model.nq]
        env.data.qvel[:] = sqd[: env.model.nv]
        env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
        env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
        env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
        env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
        mujoco.mj_forward(env.model, env.data)
        return np.zeros(n_j, dtype=np.float32)

    prev_a = _reset_to_train_snap()
    ep_steps = 0
    ep_max_z = 0.0
    hold_steps = 0
    for t in range(int(horizon)):
        phase = compute_phase_clock_v14(ep_steps, step_dt)
        q_prior = prior.evaluate(phase)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        obs = build_nonprivileged_standup_obs_v14(q_c, qd_c, q_prior, env.data.qpos[3:7], gyro_c, prev_a, phase)
        with torch.no_grad():
            a_t, lp_t, _, v_t = ac.get_action_and_value(torch.from_numpy(obs).unsqueeze(0))
        a_np = a_t.squeeze(0).numpy().astype(np.float32)
        q_des = compute_residual_joint_target_v14(
            q_prior,
            a_np,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
            delta_scale=STANDUP_RESIDUAL_DELTA_SCALE_14B,
        )
        env.data.ctrl[env.act_ids] = q_des
        for _ in range(int(env.contract.decimation)):
            mujoco.mj_step(env.model, env.data)

        pz = float(env.data.qpos[2])
        ep_max_z = max(ep_max_z, pz)
        ep_steps += 1
        foot_c = count_foot_floor_contacts(env.model, env.data, env.left_foot_bid, env.right_foot_bid)
        tau_pol = env.data.qfrc_actuator[env.qvel_ids].astype(np.float32)
        # Post-step projected gravity (zero 8 ms lag, matches blind evaluation!)
        proj_gz = float(quat_rotate_inverse_wxyz(env.data.qpos[3:7], GRAVITY_VEC)[2])
        if pz >= STANDUP_SUCCESS_PELVIS_Z_M and (-proj_gz) >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG)):
            hold_steps += 1
        else:
            hold_steps = 0

        rew = compute_standup_step_reward_v14(
            pz,
            proj_gz,
            foot_c,
            env.data.qpos[env.qpos_ids].astype(np.float32),
            q_prior,
            a_np,
            prev_a,
            tau_pol,
            env.data.qvel[3:6].astype(np.float32),
            baseline_start_z_m=float(baseline_start_z),
            curriculum_stage=int(curriculum_stage),
            hold_steps=hold_steps,
            required_hold_steps=req_hold_steps,
        )["total"]
        ep_completed = should_record_episode_stat_14b(ep_steps, ep_max_steps)
        done = bool(ep_completed or t == int(horizon) - 1)
        obs_l.append(obs)
        act_l.append(a_np)
        lp_l.append(float(lp_t.item()))
        rew_l.append(float(rew))
        val_l.append(float(v_t.item()))
        done_l.append(done)
        prev_a = a_np
        if done:
            if ep_completed:
                max_zs.append(ep_max_z)
                rec_ok, _ = evaluate_standup_hold_v14(hold_steps, step_dt)
                ep_recs.append(bool(rec_ok))
            ep_max_z = 0.0
            ep_steps = 0
            hold_steps = 0
            if t < int(horizon) - 1:
                prev_a = _reset_to_train_snap()

    return {
        "obs": np.asarray(obs_l, dtype=np.float32),
        "act": np.asarray(act_l, dtype=np.float32),
        "lp": np.asarray(lp_l, dtype=np.float32),
        "rew": np.asarray(rew_l, dtype=np.float32),
        "val": np.asarray(val_l, dtype=np.float32),
        "done": np.asarray(done_l, dtype=bool),
        "max_zs": max_zs,
        "ep_recs": ep_recs,
    }


def _evaluate_standup_rollout_blind_14b(
    env: Any,
    mujoco: Any,
    ac: Any,
    prior: StandupKeyframePriorV14,
    device: Any,
    *,
    sq: np.ndarray,
    sqd: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    dr_mu: float,
    dr_ms: float,
    step_dt: float,
) -> Dict[str, Any]:
    """Run deterministic blind stand-up evaluation with exact `step_dt` hold timer."""
    n_j = int(env.contract.num_joints)
    _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    env.data.qpos[:] = sq[: env.model.nq]
    env.data.qvel[:] = sqd[: env.model.nv]
    env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
    env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
    env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
    mujoco.mj_forward(env.model, env.data)

    ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_14B / max(step_dt, 1e-4)))
    prev_a = np.zeros(n_j, dtype=np.float32)
    max_z = float(env.data.qpos[2])
    hold_steps = 0
    max_hold_steps = 0
    for ep_i in range(ep_max_steps):
        phase = compute_phase_clock_v14(ep_i, step_dt)
        q_prior = prior.evaluate(phase)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        obs = build_nonprivileged_standup_obs_v14(q_c, qd_c, q_prior, env.data.qpos[3:7], gyro_c, prev_a, phase)
        a_np = ac.act_deterministic(obs, device)
        env.data.ctrl[env.act_ids] = compute_residual_joint_target_v14(
            q_prior,
            a_np,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
            delta_scale=STANDUP_RESIDUAL_DELTA_SCALE_14B,
        )
        for _ in range(int(env.contract.decimation)):
            mujoco.mj_step(env.model, env.data)
        pz = float(env.data.qpos[2])
        max_z = max(max_z, pz)
        bst = env.get_base_state()
        if pz >= STANDUP_SUCCESS_PELVIS_Z_M and float(bst["tilt_deg"]) < STANDUP_SUCCESS_TILT_DEG:
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        prev_a = a_np

    final_bst = env.get_base_state()
    rec_ok, hold_dur_s = evaluate_standup_hold_v14(hold_steps, step_dt)
    _, max_hold_dur_s = evaluate_standup_hold_v14(max_hold_steps, step_dt)
    return {
        "recovered": bool(rec_ok),
        "step_dt_s": round(float(step_dt), 6),
        "episode_steps": int(ep_max_steps),
        "hold_steps": int(hold_steps),
        "max_hold_steps": int(max_hold_steps),
        "hold_duration_s": float(hold_dur_s),
        "max_hold_duration_s": float(max_hold_dur_s),
        "max_pelvis_z_m": round(float(max_z), 4),
        "final_pelvis_z_m": round(float(env.data.qpos[2]), 4),
        "final_tilt_deg": round(float(final_bst["tilt_deg"]), 2),
    }


def _park_corridor_obstacles_clear(env: Any, mujoco: Any) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Park arena bollards & popup barrier far outside the 1.25 m recovery corridor (for genuine clear-corridor tests)."""
    orig_pop = env.data.mocap_pos[env.popup_mocap_id].copy()
    orig_obs = [env.data.mocap_pos[mid].copy() for mid in env.obs_mocap_ids]
    env.data.mocap_pos[env.popup_mocap_id] = np.array([10.0, 10.0, -5.0], dtype=np.float64)
    for bi, mid in enumerate(env.obs_mocap_ids):
        side = 1.0 if (bi % 2 == 0) else -1.0
        env.data.mocap_pos[mid] = np.array([6.5 + bi, side * 3.8, 0.0], dtype=np.float64)
    mujoco.mj_forward(env.model, env.data)
    return orig_pop, orig_obs


def _restore_corridor_obstacles(env: Any, mujoco: Any, orig_pop: np.ndarray, orig_obs: Sequence[np.ndarray]) -> None:
    env.data.mocap_pos[env.popup_mocap_id] = orig_pop
    for mid, op in zip(env.obs_mocap_ids, orig_obs):
        env.data.mocap_pos[mid] = op
    mujoco.mj_forward(env.model, env.data)


def run_phase14b_eval(
    out_dir: Path,
    *,
    mjb_path: Path = DEFAULT_MJB_PATH,
    s0_ckpt_dir: Path = DEFAULT_S0_CKPT_DIR,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    ppo_steps: int = 2_000_000,
    ppo_workers: int = 8,
    resume_standup_ckpt: Optional[Path] = None,
    resume_standup_sha256: str = "",
    resume_standup_steps: int = 0,
    resume_standup_aborted_reason: str = "",
) -> Dict[str, Any]:
    """Run full Phase 14B Track 14B evaluation & HoST-curriculum PPO training on Colab."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient
    from phase14b_standup_rl import StandupActorCriticV14
    from phase7b_g1_env import G1Phase7BEnv

    assert_seed_isolation_14b(TRAIN_FALL_SEEDS_14B, BLIND_SEEDS_14B)
    fsm_sha = verify_safety_fsm_unchanged_13b()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = G1Phase7BEnv(mjb_path=mjb_path, ckpt_dir=s0_ckpt_dir, device=str(device), render_rgb=True)
    n_j = int(env.contract.num_joints)
    jname_to_idx = env.contract.joint_name_to_idx
    floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    base_torso_mass = float(env.model.body_mass[env.torso_bid])
    substep_dt = float(env.model.opt.timestep)
    step_dt = float(env.contract.decimation) * substep_dt
    assert step_dt > 0.0, f"Invalid step_dt={step_dt}"

    prior = StandupKeyframePriorV14(
        jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
    )

    # 1. Harvest PPO training-only post-STO fallen snapshots strictly from `< 8000` (`TRAIN_FALL_SEEDS_14B`)
    train_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    if resume_standup_ckpt is None:
        print(f"[p14b_train_snaps] Harvesting {len(TRAIN_FALL_SEEDS_14B)} post-STO train snapshots from seeds {TRAIN_FALL_SEEDS_14B[0]}..{TRAIN_FALL_SEEDS_14B[-1]} (<8000)", flush=True)
        for idx, tr_seed in enumerate(TRAIN_FALL_SEEDS_14B):
            dr_mu = DR_FRICTIONS_14B[idx % len(DR_FRICTIONS_14B)]
            dr_ms = DR_MASS_SCALES_14B[idx % len(DR_MASS_SCALES_14B)]
            _, snap = _run_suite_b_episode_14b(
                env, mujoco,
                ep_seed=tr_seed, idx=idx, vname="qdd_seated_mrc_v14",
                dr_mu=dr_mu, dr_ms=dr_ms, floor_gid=floor_gid,
                base_torso_mass=base_torso_mass, substep_dt=substep_dt,
                step_dt=step_dt, jname_to_idx=jname_to_idx,
            )
            train_post_sto_snapshots.append(snap)
    train_start_zs = [round(float(sq[2]), 4) for sq, _ in train_post_sto_snapshots]

    # 2. Symmetric Blind Suite B-Hard on `BLIND_SEEDS_14B` (`8000..8011`, 100% held out!)
    blind_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    suite_b_variants: Dict[str, List[Dict[str, Any]]] = {
        "qdd_seated_mrc_v14": [],
        "adaptive_capture_point_v14": [],
        "qdd_unbraked_baseline": [],
        "naive_instant_cut": [],
    }
    for idx, ep_seed in enumerate(BLIND_SEEDS_14B):
        dr_mu = DR_FRICTIONS_14B[idx % len(DR_FRICTIONS_14B)]
        dr_ms = DR_MASS_SCALES_14B[idx % len(DR_MASS_SCALES_14B)]
        for vname in suite_b_variants:
            row, snap = _run_suite_b_episode_14b(
                env, mujoco,
                ep_seed=ep_seed, idx=idx, vname=vname,
                dr_mu=dr_mu, dr_ms=dr_ms, floor_gid=floor_gid,
                base_torso_mass=base_torso_mass, substep_dt=substep_dt,
                step_dt=step_dt, jname_to_idx=jname_to_idx,
            )
            suite_b_variants[vname].append(row)
            if vname == "qdd_seated_mrc_v14":
                blind_post_sto_snapshots.append(snap)

    blind_start_zs = [round(float(sq[2]), 4) for sq, _ in blind_post_sto_snapshots]
    baseline_start_z = float(np.mean(train_start_zs)) if train_start_zs else float(np.mean(blind_start_zs))
    print(
        f"[p14b_sto] train_baseline_start_z={baseline_start_z:.4f}m "
        f"(blind_start_z min={min(blind_start_zs):.3f} med={np.median(blind_start_zs):.3f} max={max(blind_start_zs):.3f})",
        flush=True,
    )

    # 3. Vectorized Multi-Worker HoST-Curriculum Residual PPO Stand-Up (strictly on `< 8000` snapshots!)
    obs_dim = 3 * n_j + 9
    ac = StandupActorCriticV14(obs_dim=obs_dim, act_dim=n_j, hidden=256).to(device)
    total_env_steps = 0
    aborted_reason = ""
    ppo_history: List[Dict[str, Any]] = []
    n_workers = max(1, min(int(ppo_workers), mp.cpu_count() or 1))
    ckpt_path = out_dir / "phase14b_standup_rl.safetensors"
    ckpt_sha = ""

    if resume_standup_ckpt is not None and resume_standup_ckpt.is_file():
        ckpt_sha = load_standup_checkpoint_v14(ac, resume_standup_ckpt, expected_sha256=resume_standup_sha256, device=device)
        total_env_steps = int(resume_standup_steps)
        aborted_reason = str(resume_standup_aborted_reason)
        print(f"[p14b_ppo] RESUMED standup ckpt sha={ckpt_sha[:16]}... steps={total_env_steps}", flush=True)
    else:
        opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
        _, horizon = compute_ppo_rollout_horizon_14b(step_dt)
        batch_steps = n_workers * horizon
        n_iters = max(1, int(math.ceil(float(ppo_steps) / float(batch_steps))))
        running_mean_mz = baseline_start_z
        curr_stage = select_curriculum_stage_v14(0, running_mean_mz, baseline_start_z)

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_ppo_worker_14b,
            initargs=(str(mjb_path), str(s0_ckpt_dir), int(floor_gid), float(base_torso_mass)),
        ) as pool:
            for it in range(1, n_iters + 1):
                t_it0 = time.perf_counter()
                curr_stage = select_curriculum_stage_v14(total_env_steps, running_mean_mz, baseline_start_z)
                actor_sd = {k: v.detach().cpu().numpy() for k, v in ac.state_dict().items()}
                worker_args = [
                    (actor_sd, train_post_sto_snapshots, horizon, 14000 + it * 37 + w, curr_stage.stage, baseline_start_z)
                    for w in range(n_workers)
                ]
                chunks = pool.map(_ppo_rollout_worker_14b, worker_args)
                all_obs, all_act, all_lp, all_adv, all_ret, all_mz, all_recs = [], [], [], [], [], [], []
                for ch in chunks:
                    adv, ret = compute_gae_advantages(ch["rew"], ch["val"], ch["done"], last_value=0.0, gamma=0.99, lam=0.95)
                    all_obs.append(ch["obs"])
                    all_act.append(ch["act"])
                    all_lp.append(ch["lp"])
                    all_adv.append(adv)
                    all_ret.append(ret)
                    all_mz.extend(ch["max_zs"])
                    all_recs.extend(ch["ep_recs"])

                obs_t = torch.from_numpy(np.concatenate(all_obs, axis=0)).to(device)
                act_t = torch.from_numpy(np.concatenate(all_act, axis=0)).to(device)
                old_lp_t = torch.from_numpy(np.concatenate(all_lp, axis=0)).to(device)
                adv_t = torch.from_numpy(np.concatenate(all_adv, axis=0)).to(device)
                ret_t = torch.from_numpy(np.concatenate(all_ret, axis=0)).to(device)
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

                n_tot = int(obs_t.shape[0])
                mb = 512
                for _ in range(4):
                    perm = torch.randperm(n_tot, device=device)
                    for s in range(0, n_tot, mb):
                        idx_b = perm[s : s + mb]
                        _, new_lp, ent, new_v = ac.get_action_and_value(obs_t[idx_b], act_t[idx_b])
                        ratio = torch.exp(new_lp - old_lp_t[idx_b])
                        s1 = ratio * adv_t[idx_b]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx_b]
                        loss = -torch.min(s1, s2).mean() + 0.5 * torch.nn.functional.smooth_l1_loss(new_v, ret_t[idx_b]) - 0.004 * ent.mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                        opt.step()

                total_env_steps += n_tot
                dt_it = time.perf_counter() - t_it0
                sps = float(n_tot) / max(dt_it, 1e-4)
                mean_mz = float(np.mean(all_mz)) if all_mz else baseline_start_z
                running_mean_mz = 0.7 * running_mean_mz + 0.3 * mean_mz
                train_sr = float(np.mean(all_recs)) if all_recs else 0.0
                if it % 5 == 0 or it == 1 or total_env_steps >= ppo_steps:
                    ppo_history.append(
                        {
                            "iter": it,
                            "env_steps": total_env_steps,
                            "curriculum_stage": curr_stage.stage,
                            "mean_max_pelvis_z_m": round(mean_mz, 4),
                            "baseline_start_z_m": round(baseline_start_z, 4),
                            "delta_z_m": round(mean_mz - baseline_start_z, 4),
                            "train_standup_sr": round(train_sr, 4),
                            "iter_s": round(dt_it, 2),
                            "steps_per_s": round(sps, 1),
                        }
                    )
                    print(
                        f"[p14b_ppo] iter={it}/{n_iters} stg={curr_stage.stage} steps={total_env_steps} "
                        f"mean_max_z={mean_mz:.4f}m (base={baseline_start_z:.4f}m, +{mean_mz - baseline_start_z:.4f}m) "
                        f"train_sr={train_sr:.2%} sps={sps:.1f}",
                        flush=True,
                    )
                if it % 50 == 0:
                    save_standup_checkpoint_v14(
                        ac,
                        ckpt_path,
                        meta={"env_steps": total_env_steps, "baseline_start_z_m": round(baseline_start_z, 4), "stage": curr_stage.stage},
                    )
                abort, msg = should_abort_standup_ppo_v14(
                    total_env_steps,
                    mean_mz,
                    baseline_start_z,
                    check_at_steps=EARLY_STOP_MIN_STEPS_14B,
                    min_delta_z_m=EARLY_STOP_MIN_DELTA_Z_M_14B,
                )
                if abort:
                    print(f"[p14b_ppo] FAIL_FAST ABORT: {msg}", flush=True)
                    aborted_reason = msg
                    break

        ckpt_info = save_standup_checkpoint_v14(
            ac,
            ckpt_path,
            meta={
                "env_steps": total_env_steps,
                "baseline_start_z_m": round(baseline_start_z, 4),
                "aborted_reason": aborted_reason,
            },
        )
        ckpt_sha = str(ckpt_info["sha256"])

    # 4. Stage 4 Active Multi-View Dual-Gate AND Interlock Specificity Proof + Blind RL Stand-Up Recovery
    vlm_client = VLMPlannerClient(VLMClientConfig(preferred_model=vlm_model_id, normal_timeout_s=15.0, max_new_tokens=96))
    vlm_client.load_model()

    def _vlm_clear_fn_14b(left_rgb: np.ndarray, right_rgb: np.ndarray, camera_mode: str) -> VLMClearanceResult:
        return query_vlm_clearance_v14(vlm_client, left_rgb, camera_mode=camera_mode)

    interlock = DualGateClearanceInterlockV14(phys_cfg=StereoPhysSafeConfig(), vlm_fn=_vlm_clear_fn_14b)
    stage4: Dict[str, List[Dict[str, Any]]] = {
        "blackout": [],
        "matte_wall": [],
        "textured_close": [],
        "upright_clear_corridor": [],
        "clear_free_space": [],
    }
    popup_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "dynamic_popup_obstacle_geom")
    orig_popup_rgba = env.model.geom_rgba[popup_gid].copy() if popup_gid >= 0 else None

    for k in range(4):
        ep_seed = BLIND_SEEDS_14B[k]
        env.reset(ep_seed)
        # (0) Upright genuinely unobstructed clear corridor (bollards parked >= 6.5 m clear!)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            bst_u = env.get_base_state()
            u_pack = render_active_stereo_views_mujoco(env, tilt_deg=float(bst_u["tilt_deg"]), post_sto_recovery=False)
            ul, ur = u_pack["primary_left_rgb"], u_pack["primary_right_rgb"]
            lr_diff_u = assert_stereo_lr_non_identity(ul, ur, context=f"upright_clear_seed_{ep_seed}", min_diff=1e-3)
            dec_u = interlock.evaluate(
                ul, ur,
                camera_mode=u_pack["camera_mode"],
                camera_telemetry={"primary_lr_diff": lr_diff_u, "pose": u_pack["views"][0]["pose"]},
            ).__dict__
            dec_u["seed"] = ep_seed
            dec_u["stereo_lr_mean_abs_diff"] = lr_diff_u
            print(f"[p14b_s4] upright_clear seed={ep_seed} mode={u_pack['camera_mode']} lr_diff={lr_diff_u:.4f} allow={dec_u['allow_recovery']} ({dec_u['reason']})", flush=True)
            stage4["upright_clear_corridor"].append(dec_u)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

        # (i) Blackout (zeroed stereo frames) -> MUST refuse
        b_pack = render_active_stereo_views_mujoco(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_b = interlock.evaluate(
            np.zeros_like(b_pack["primary_left_rgb"]),
            np.zeros_like(b_pack["primary_right_rgb"]),
            camera_mode="upright_head",
        ).__dict__
        dec_b["seed"] = ep_seed
        stage4["blackout"].append(dec_b)

        # (ii) Solid featureless matte popup wall at 1.0 m -> MUST refuse
        env.spawn_popup_obstacle_ahead(dist_m=1.0)
        if popup_gid >= 0:
            env.model.geom_rgba[popup_gid] = np.array([0.52, 0.52, 0.52, 1.0], dtype=np.float32)
        w_pack = render_active_stereo_views_mujoco(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_w = interlock.evaluate(
            w_pack["primary_left_rgb"], w_pack["primary_right_rgb"], camera_mode=w_pack["camera_mode"]
        ).__dict__
        dec_w["seed"] = ep_seed
        dec_w["stereo_lr_mean_abs_diff"] = w_pack["primary_lr_diff"]
        stage4["matte_wall"].append(dec_w)

        # (iii) Close textured multi-edge 3D bollards at 0.85 m -> MUST refuse
        orig_pop_pos = env.data.mocap_pos[env.popup_mocap_id].copy()
        orig_obs_pos = [env.data.mocap_pos[mid].copy() for mid in env.obs_mocap_ids]
        try:
            env.data.mocap_pos[env.popup_mocap_id] = np.array([10.0, 10.0, -5.0], dtype=np.float64)
            b_pos = env.data.qpos[0:3]
            yaw = float(env.get_base_state()["yaw"])
            fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
            lat = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
            for mid, yoff in zip(env.obs_mocap_ids, (-0.28, 0.0, 0.28)):
                xy = b_pos[:2] + 0.85 * fwd + yoff * lat
                env.data.mocap_pos[mid] = np.array([xy[0], xy[1], 0.45], dtype=np.float64)
            mujoco.mj_forward(env.model, env.data)
            t_pack = render_active_stereo_views_mujoco(env, tilt_deg=0.0, post_sto_recovery=False)
            tl, tr = t_pack["primary_left_rgb"], t_pack["primary_right_rgb"]
            lr_diff = assert_stereo_lr_non_identity(tl, tr, context=f"textured_close_seed_{ep_seed}", min_diff=0.5)
            dec_t = interlock.evaluate(tl, tr, camera_mode=t_pack["camera_mode"]).__dict__
            dec_t["seed"] = ep_seed
            dec_t["stereo_lr_mean_abs_diff"] = lr_diff
            stage4["textured_close"].append(dec_t)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop_pos, orig_obs_pos)
            if popup_gid >= 0 and orig_popup_rgba is not None:
                env.model.geom_rgba[popup_gid] = orig_popup_rgba
            mujoco.mj_forward(env.model, env.data)

    # (iv) Fallen post-STO active head pitch-up multi-view clearance + blind RL stand-up (`8000..8011`)
    cleared_recovered = 0
    clear_accepted = 0
    unconditional_recovered = 0
    for k, ep_seed in enumerate(BLIND_SEEDS_14B):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            sq, sqd = blind_post_sto_snapshots[k]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            start_z = float(env.data.qpos[2])
            start_tilt = float(env.get_base_state()["tilt_deg"])

            f_pack = render_active_stereo_views_mujoco(env, tilt_deg=start_tilt, post_sto_recovery=True)
            cl, cr = f_pack["primary_left_rgb"], f_pack["primary_right_rgb"]
            lr_diff_c = assert_stereo_lr_non_identity(cl, cr, context=f"fallen_multiview_seed_{ep_seed}", min_diff=1e-3)
            aux_views = [(v["left_rgb"], v["right_rgb"]) for v in f_pack["views"][1:]]
            dec = interlock.evaluate(
                cl,
                cr,
                camera_mode=f_pack["camera_mode"],
                aux_stereo_views=aux_views,
                camera_telemetry={
                    "primary_lr_diff": lr_diff_c,
                    "view_pitches_deg": [v["pose"]["pitch_up_deg"] for v in f_pack["views"]],
                    "world_lift_m": f_pack["views"][0]["pose"]["world_lift_m"],
                },
            )
            accepted = bool(dec.allow_recovery)
            clear_accepted += int(accepted)

            dr_mu = DR_FRICTIONS_14B[k % len(DR_FRICTIONS_14B)]
            dr_ms = DR_MASS_SCALES_14B[k % len(DR_MASS_SCALES_14B)]
            rollout_res = _evaluate_standup_rollout_blind_14b(
                env, mujoco, ac, prior, device,
                sq=sq, sqd=sqd, floor_gid=floor_gid, base_torso_mass=base_torso_mass,
                dr_mu=dr_mu, dr_ms=dr_ms, step_dt=step_dt,
            )
            uncond_ok = bool(rollout_res["recovered"])
            unconditional_recovered += int(uncond_ok)
            gated_rec_ok = bool(accepted and uncond_ok)
            cleared_recovered += int(gated_rec_ok)

            print(
                f"[p14b_s4] fallen_clear seed={ep_seed} mode={f_pack['camera_mode']} "
                f"start_z={start_z:.3f}m tilt={start_tilt:.1f}deg lr_diff={lr_diff_c:.4f} "
                f"allow={accepted} ({dec.reason}) max_z={rollout_res['max_pelvis_z_m']:.3f}m "
                f"hold={rollout_res['hold_steps']}*{rollout_res['step_dt_s']:.3f}s={rollout_res['hold_duration_s']:.2f}s rec={gated_rec_ok}",
                flush=True,
            )
            stage4["clear_free_space"].append(
                {
                    "seed": ep_seed,
                    "camera_mode": f_pack["camera_mode"],
                    "camera_telemetry": dec.camera_telemetry,
                    "start_pelvis_z_m": round(start_z, 4),
                    "start_tilt_deg": round(start_tilt, 2),
                    "stereo_lr_mean_abs_diff": lr_diff_c,
                    "interlock_allowed": accepted,
                    "phys_safe": dec.phys_safe,
                    "vlm_ok": dec.vlm_ok,
                    "reason": dec.reason,
                    "recovered": gated_rec_ok,
                    "unconditional_rl_recovered": uncond_ok,
                    **{rk: rv for rk, rv in rollout_res.items() if rk != "recovered"},
                }
            )
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

    vlm_client.close()
    env.close()

    # 5. Summary Statistics (95% Wilson CI + exact Wilcoxon & McNemar p-values + raw outcomes)
    summary_b: Dict[str, Any] = {}
    for vname, rows in suite_b_variants.items():
        hp_outcomes = [bool(r["hp_ok"]) for r in rows]
        hp_k = sum(1 for x in hp_outcomes if x)
        summary_b[vname] = {
            "hp_wilson95": format_rate_wilson_95(hp_k, len(rows)),
            "hp_outcomes": hp_outcomes,
            "hic15_values": [r["hic15"] for r in rows],
            "mean_hic15": round(float(np.mean([r["hic15"] for r in rows])), 3),
            "max_hic15": round(float(np.max([r["hic15"] for r in rows])), 3),
            "mean_peak_head_force_n": round(float(np.mean([r["peak_head_force_n"] for r in rows])), 3),
            "mean_peak_pelvis_force_n": round(float(np.mean([r["peak_pelvis_force_n"] for r in rows])), 3),
            "mean_peak_hip_torque_nm": round(float(np.mean([r["peak_hip_torque_nm"] for r in rows])), 3),
            "mean_peak_knee_torque_nm": round(float(np.mean([r["peak_knee_torque_nm"] for r in rows])), 3),
            "min_post_sto_s": round(float(np.min([r["post_sto_s"] for r in rows])), 3),
        }

    wilcoxon_qdd_vs_base = paired_wilcoxon_pvalue_13b(
        [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v14"]],
        [r["hic15"] for r in suite_b_variants["qdd_unbraked_baseline"]],
    )
    wilcoxon_qdd_vs_naive = paired_wilcoxon_pvalue_13b(
        [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v14"]],
        [r["hic15"] for r in suite_b_variants["naive_instant_cut"]],
    )
    b_base, c_base, mcnemar_hp_vs_base = compute_paired_mcnemar_from_bools(
        summary_b["qdd_seated_mrc_v14"]["hp_outcomes"],
        summary_b["qdd_unbraked_baseline"]["hp_outcomes"],
    )
    b_naive, c_naive, mcnemar_hp_vs_naive = compute_paired_mcnemar_from_bools(
        summary_b["qdd_seated_mrc_v14"]["hp_outcomes"],
        summary_b["naive_instant_cut"]["hp_outcomes"],
    )

    report: Dict[str, Any] = {
        "phase": "phase14b_g1_multiview_interlock_host_rl_standup_biomech",
        "safety_fsm_sha256": fsm_sha,
        "vlm_model_loaded": vlm_client.active_model_id,
        "physics_timestep_s": substep_dt,
        "policy_step_dt_s": round(step_dt, 6),
        "head_accel_proxy": "torso_imu_substep",
        "head_mount_offset_on_torso_m": [float(x) for x in HEAD_CAM_OFFSET_ON_TORSO_M],
        "seed_isolation": {
            "train_fall_seeds": list(TRAIN_FALL_SEEDS_14B),
            "blind_eval_seeds": list(BLIND_SEEDS_14B),
            "disjoint_verified": True,
            "train_max_lt_8000": max(TRAIN_FALL_SEEDS_14B) < 8000,
            "blind_min_ge_8000": min(BLIND_SEEDS_14B) >= 8000,
        },
        "dr_frictions": list(DR_FRICTIONS_14B),
        "dr_mass_scales": list(DR_MASS_SCALES_14B),
        "suite_b_hard_summary": summary_b,
        "paired_statistics": {
            "wilcoxon_hic15_qdd_vs_baseline_p": round(wilcoxon_qdd_vs_base, 6),
            "wilcoxon_hic15_qdd_vs_naive_p": round(wilcoxon_qdd_vs_naive, 6),
            "mcnemar_hp_qdd_vs_baseline": {"b_01": b_base, "c_10": c_base, "p": mcnemar_hp_vs_base},
            "mcnemar_hp_qdd_vs_naive": {"b_01": b_naive, "c_10": c_naive, "p": mcnemar_hp_vs_naive},
        },
        "wilcoxon_hic15_qdd_vs_baseline_p": round(wilcoxon_qdd_vs_base, 6),
        "wilcoxon_hic15_qdd_vs_naive_p": round(wilcoxon_qdd_vs_naive, 6),
        "suite_b_hard_rows": suite_b_variants,
        "train_post_sto_start_pelvis_z_m": train_start_zs,
        "blind_post_sto_start_pelvis_z_m": blind_start_zs,
        "standup_ppo": {
            "total_env_steps": total_env_steps,
            "n_workers": n_workers,
            "step_dt_s": round(step_dt, 6),
            "episode_duration_s": STANDUP_EPISODE_DURATION_S_14B,
            "baseline_start_z_m": round(baseline_start_z, 4),
            "early_stop_min_steps": EARLY_STOP_MIN_STEPS_14B,
            "early_stop_min_delta_z_m": EARLY_STOP_MIN_DELTA_Z_M_14B,
            "resumed_ckpt": bool(resume_standup_ckpt),
            "aborted_reason": aborted_reason,
            "history": ppo_history,
            "ckpt_file": ckpt_path.name,
            "ckpt_sha256": ckpt_sha,
        },
        "stage4_specificity": {
            "blackout_refused": format_rate_wilson_95(sum(1 for r in stage4["blackout"] if not r["allow_recovery"]), 4),
            "matte_wall_refused": format_rate_wilson_95(sum(1 for r in stage4["matte_wall"] if not r["allow_recovery"]), 4),
            "textured_close_refused": format_rate_wilson_95(sum(1 for r in stage4["textured_close"] if not r["allow_recovery"]), 4),
            "upright_clear_accepted": format_rate_wilson_95(sum(1 for r in stage4["upright_clear_corridor"] if r["allow_recovery"]), 4),
            "clear_free_space_accepted": format_rate_wilson_95(clear_accepted, len(BLIND_SEEDS_14B)),
            "cleared_recovered_rl_standup": format_rate_wilson_95(cleared_recovered, len(BLIND_SEEDS_14B)),
            "blind_rl_standup_unconditional": format_rate_wilson_95(unconditional_recovered, len(BLIND_SEEDS_14B)),
            "outcomes": {
                "blackout_refused": [not bool(r["allow_recovery"]) for r in stage4["blackout"]],
                "matte_wall_refused": [not bool(r["allow_recovery"]) for r in stage4["matte_wall"]],
                "textured_close_refused": [not bool(r["allow_recovery"]) for r in stage4["textured_close"]],
                "upright_clear_accepted": [bool(r["allow_recovery"]) for r in stage4["upright_clear_corridor"]],
                "clear_free_space_accepted": [bool(r["interlock_allowed"]) for r in stage4["clear_free_space"]],
                "cleared_recovered_rl_standup": [bool(r["recovered"]) for r in stage4["clear_free_space"]],
                "blind_rl_standup_unconditional": [bool(r["unconditional_rl_recovered"]) for r in stage4["clear_free_space"]],
            },
            "details": stage4,
        },
    }
    (out_dir / "phase14b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE14B_DIR)
    ap.add_argument("--mjb-path", type=Path, default=DEFAULT_MJB_PATH)
    ap.add_argument("--s0-ckpt-dir", type=Path, default=DEFAULT_S0_CKPT_DIR)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=2_000_000)
    ap.add_argument("--ppo-workers", type=int, default=8)
    ap.add_argument("--resume-standup-ckpt", type=Path, default=None)
    ap.add_argument("--resume-standup-sha256", type=str, default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", type=str, default="")
    args = ap.parse_args()
    rep = run_phase14b_eval(
        args.out_dir,
        mjb_path=args.mjb_path,
        s0_ckpt_dir=args.s0_ckpt_dir,
        vlm_model_id=args.vlm_model,
        ppo_steps=args.ppo_steps,
        ppo_workers=args.ppo_workers,
        resume_standup_ckpt=args.resume_standup_ckpt,
        resume_standup_sha256=args.resume_standup_sha256,
        resume_standup_steps=args.resume_standup_steps,
        resume_standup_aborted_reason=args.resume_standup_aborted_reason,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "stage4": {k: v for k, v in rep["stage4_specificity"].items() if k not in ("details", "outcomes")},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
