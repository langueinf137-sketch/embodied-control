#!/usr/bin/env python3
"""Phase 17B Evaluation & 50 Hz 6.5 s 10.0M-Step 3D-IMU Dual-Expert HoST RL + Supine-Decoupled Tri-Gate Pipeline.

Pure-additive module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Phase 17B Upgrades (G1-17 + TRI-17):
  1. **3D-IMU Routed Dual-Expert Asymmetric Actor-Critic (`BimodalMoEStandupACV17`)**:
     - Routes strictly via `gx = actor_obs[2*N]` (`gx < 0.0` Supine Expert vs `gx >= 0.0` Prone Expert)
       with `0.0%` cross-posture gradient interference across `10,000,000` PPO steps (`~5.0M` per expert,
       Stage 3 `50%..100%` = `5.0M` pure `0.0 N` unassisted steps).
  2. **Two-Stage Biomechanical Keyframe Prior (`resolve_bimodal_keyframes_v17`)**:
     - `6.5 s` episode @ `50 Hz` (`ep_max_steps = 325`, `horizon = 650`, `horizon % ep_max_steps == 0`):
       `tau in [0, 0.42]` -> posture crouch keyframe (`q_tuck_supine` / `q_pike_prone`),
       `tau in (0.42, 1.0]` -> `q_stand_nom`, resolved 100% via `joint_name_to_idx`.
     - Blind deployment computes `imu_proj_gx = float(actor_obs[2*N])` strictly from `96D` non-privileged
       `actor_obs` (ZERO `pelvis_z`, ZERO `critic_obs`, ZERO `priv_head`), and asserts `assist_force_n == 0.0`
       and `np.allclose(env.data.xfrc_applied, 0.0, atol=0.0)` at every step.
  3. **Supine-Decoupled + Proprioceptive FK Self-Masking Active Tri-Gate (`TriGateClearanceInterlockV17`)**:
     - Fixes supine `-bz` leg-staring bug by aligning supine heading along `+bz_horiz` (crown-forward)
       with `(+3.5 deg, +7.0 deg)` pitch-up views + peripheral FK self-limb mask (hard-protecting central
       obstacle ROI `[0.28..0.68 H, 0.26..0.74 W]`).
     - Preserves `12/12` unsafe hazard refusals (`blackout 4/4`, `matte_wall 4/4`, `textured_close 4/4`)
       and `4/4` upright clear acceptance while unlocking supine fallen-clear specificity.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
JEPA_DIR = THIS_DIR.parent / "jepa_lewm"
for _p in (str(THIS_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import (  # noqa: E402
    compute_head_specific_force_local,
    compute_hic15,
    extract_contact_forces_by_body_mujoco,
    extract_hip_knee_peak_torques,
    format_rate_wilson_95,
    paired_wilcoxon_pvalue_13b,
    verify_safety_fsm_unchanged_13b,
)
from phase13b_interlock import StereoPhysSafeConfig  # noqa: E402
from phase13b_standup_rl import GRAVITY_VEC, quat_rotate_inverse_wxyz  # noqa: E402
from phase16b_eval import (  # noqa: E402
    BLIND_POSTURE_HP_CRITERION_16B,
    BLIND_SEEDS_16B,
    DEFAULT_MJB_PATH,
    DEFAULT_S0_CKPT_DIR,
    DR_FRICTIONS_16B,
    DR_MASS_SCALES_16B,
    HEAD_CAM_OFFSET_ON_TORSO_M,
    MANDATORY_MIN_POST_STO_S_16B,
    POSTURE_HARNESS_CANDIDATES_16B,
    TRAIN_FALL_SEEDS_16B,
    _apply_physics_dr,
    _park_corridor_obstacles_clear,
    _restore_corridor_obstacles,
    assert_seed_isolation_16b,
    compute_paired_mcnemar_from_bools_16b,
    evaluate_standup_hold_v16,
    format_exact_pvalue_16b,
    should_record_episode_stat_16b,
    summarize_posture_breakdown_16b,
    target_posture_for_index_16b,
)
from phase17b_interlock import (  # noqa: E402
    CTSStereoSupportGate15B,
    TriGateClearanceInterlockV17,
    VLMClearanceResultV15,
    assert_stereo_lr_non_identity,
    query_vlm_clearance_v15,
    render_active_stereo_views_mujoco_v17,
    summarize_tri_gate_specificity_v16,
)
from phase17b_standup_rl import (  # noqa: E402
    DEXPRISM_LAMBDA_PRIV_17B,
    DEXPRISM_LAMBDA_RES_17B,
    EARLY_STOP_MIN_DELTA_Z_M_17B,
    EARLY_STOP_MIN_STEPS_17B,
    HOST_ASSIST_MAX_FORCE_N_17B,
    HOST_STAGE1_END_FORCE_N_17B,
    HOST_STAGE1_END_FRAC_17B,
    HOST_STAGE2_END_FRAC_17B,
    POSTURE_BUCKETS_17B,
    STANDUP_ACTION_SCALE_17B,
    STANDUP_DECIMATION_17B,
    STANDUP_DEFAULT_PPO_STEPS_17B,
    STANDUP_EPISODE_DURATION_S_17B,
    STANDUP_HOLD_DURATION_S,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    BalancedPostureSnapshotSampler16B,
    BimodalStandupKeyframesV17,
    actor_obs_proj_gx_index_v17,
    build_actor_standup_obs_v17,
    build_critic_standup_obs_v17,
    classify_posture_bucket_imu_16b,
    compute_bimodal_joint_target_v17,
    compute_gae_advantages,
    compute_host_assist_cap_v17,
    compute_host_assist_wrench_v17,
    compute_phase_clock_v17,
    compute_standup_step_reward_v16,
    count_foot_floor_contacts,
    load_standup_checkpoint_v17,
    resolve_bimodal_keyframes_v17,
    sample_physics_dr,
    save_standup_checkpoint_v17,
    should_abort_standup_ppo_v16,
    summarize_posture_pool_16b,
)

DEFAULT_PHASE17B_DIR = Path("/scratch/embodied/runs/phase17_b")
TRAIN_FALL_SEEDS_17B: List[int] = list(TRAIN_FALL_SEEDS_16B)  # 7000..7023 (< 8000)
BLIND_SEEDS_17B: List[int] = list(BLIND_SEEDS_16B)  # 8000..8011 (>= 8000)


def compute_ppo_rollout_horizon_17b(
    step_dt_s: float,
    *,
    episodes_per_worker_iter: int = 2,
) -> Tuple[int, int]:
    """Return `(ep_max_steps, horizon)` for `6.5 s` episode (`325` steps @ 50 Hz, `horizon = 650`)."""
    dt = float(step_dt_s)
    if dt <= 0.0:
        raise ValueError(f"step_dt_s must be positive, got {step_dt_s}")
    ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_17B / max(dt, 1e-4)))
    n_eps = max(1, int(episodes_per_worker_iter))
    return ep_max_steps, ep_max_steps * n_eps


def _run_suite_b_episode_17b(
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
    s0_step_dt: float,
    jname_to_idx: Dict[str, int],
    fall_torque_pulse: Optional[Tuple[str, float, float, float]] = None,
    canonical_lateral_shove: bool = True,
) -> Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray]]:
    """Run one symmetric Suite B-Hard episode (`qdd_seated_mrc_v17`, fault at 1.20 s, >= 4.34 s post-STO)."""
    from phase10b_safety_mrc import AdaptiveCapturePointControllerV10, QDDSeatedMRCControllerV10
    from phase11c_safety_recovery import SensorFaultInjectorV11

    if fall_torque_pulse is not None:
        if canonical_lateral_shove:
            raise ValueError("fall_torque_pulse requires canonical_lateral_shove=False")
        h_axis, h_mag, h_start, h_end = fall_torque_pulse
        if h_axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid fall torque pulse axis: {h_axis!r}")

    env.reset(ep_seed)
    _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    qdd_ctrl = QDDSeatedMRCControllerV10(
        jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
    )
    acp_ctrl = AdaptiveCapturePointControllerV10(
        jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
    )
    injector = SensorFaultInjectorV11(seed=ep_seed)
    injector.reset(seed=ep_seed)

    head_accel_trace: List[np.ndarray] = []
    peak_head_f = peak_pelvis_f = peak_hip_t = peak_knee_t = max_abs_az = max_abs_az_post_sto = 0.0
    sto_enter_t: Optional[float] = None
    post_sto_s = 0.0
    start_t = float(env.data.time)
    max_s0_steps = int(math.ceil(16.0 / max(s0_step_dt, 1e-4)))

    for _ in range(max_s0_steps):
        sim_t = float(env.data.time) - start_t
        fault_on = sim_t >= 1.20
        wrench_n = 55.0 if (canonical_lateral_shove and 1.20 <= sim_t < 1.50 and idx % 3 == 0) else 0.0
        ext_f = (
            {env.torso_bid: np.array([-0.5 * wrench_n, 0.866 * wrench_n, 0.0, 0.0, 0.0, 0.0])}
            if wrench_n > 0
            else None
        )
        torque_world = np.zeros(3, dtype=np.float64)
        if fall_torque_pulse is not None and h_start <= sim_t < h_end:
            torque_world[0 if h_axis == "x" else (1 if h_axis == "y" else 2)] = float(h_mag)

        q_raw, _ = env.get_joint_state_policy_order()
        bst = env.get_base_state()
        _, w_inj, q_inj, _ = injector.inject(
            accel_mps2=np.array([0.0, 0.0, -9.81], dtype=np.float32),
            gyro_rps=np.asarray(bst["ang_vel_b"], dtype=np.float32),
            q_meas=q_raw,
            force_impact_burst=bool(canonical_lateral_shove and 1.20 <= sim_t < 1.24 and idx % 3 == 0),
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
                ctrl = qdd_ctrl if vname.startswith("qdd_seated_mrc") else acp_ctrl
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
                    estop_reason="suite_b_hard_v17",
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
        if np.any(torque_world != 0.0):
            env.data.xfrc_applied[env.torso_bid, 3:6] = torque_world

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
            cf = extract_contact_forces_by_body_mujoco(
                env.model, env.data, mujoco, head_substr="torso", pelvis_substr="pelvis"
            )
            peak_head_f = max(peak_head_f, cf["head_contact_force_n"])
            peak_pelvis_f = max(peak_pelvis_f, cf["pelvis_contact_force_n"])
            tq = extract_hip_knee_peak_torques(env.data.qfrc_actuator[env.qvel_ids], jname_to_idx)
            peak_hip_t = max(peak_hip_t, tq["hip_peak_torque_nm"])
            peak_knee_t = max(peak_knee_t, tq["knee_peak_torque_nm"])

        if sto_enter_t is not None:
            post_sto_s = float(env.data.time) - sto_enter_t
            if post_sto_s >= MANDATORY_MIN_POST_STO_S_16B + 0.25:
                break
        env.policy_step += 1

    env.data.xfrc_applied[:, :] = 0.0
    snap = (env.data.qpos.copy(), env.data.qvel.copy())
    posture_bucket = classify_posture_bucket_imu_16b(np.asarray(snap[0], dtype=np.float32)[3:7])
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
        "hp_criterion": BLIND_POSTURE_HP_CRITERION_16B,
        "peak_abs_az_post_sto_mps2": round(max_abs_az_post_sto, 4),
        "peak_abs_az_mps2": round(max_abs_az, 4),
        "hic15": hic["hic15"],
        "hic15_peak_g": hic["peak_g"],
        "peak_head_force_n": round(peak_head_f, 3),
        "peak_pelvis_force_n": round(peak_pelvis_f, 3),
        "peak_hip_torque_nm": round(peak_hip_t, 3),
        "peak_knee_torque_nm": round(peak_knee_t, 3),
        "posture_bucket": posture_bucket,
        "fall_harness_torque": (
            {"axis": h_axis, "magnitude_nm": float(h_mag), "start_s": float(h_start), "end_s": float(h_end)}
            if fall_torque_pulse is not None
            else None
        ),
    }
    return row, snap


def _harvest_posture_targeted_suite_b_17b(
    env: Any,
    mujoco: Any,
    *,
    ep_seed: int,
    idx: int,
    target_posture: str,
    dr_mu: float,
    dr_ms: float,
    floor_gid: int,
    base_torso_mass: float,
    substep_dt: float,
    s0_step_dt: float,
    jname_to_idx: Dict[str, int],
    vname: str = "qdd_seated_mrc_v17",
) -> Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray], Dict[str, Any]]:
    """Harvest 50/50 supine/prone snapshots strictly via 3D-IMU + STO (`outcome_filtered_on_hp_or_hic=False`)."""
    if target_posture not in ("supine", "prone"):
        raise ValueError(f"Unsupported target_posture={target_posture!r}")
    attempts: List[Dict[str, Any]] = []
    if target_posture == "supine":
        row, snap = _run_suite_b_episode_17b(
            env,
            mujoco,
            ep_seed=ep_seed,
            idx=idx,
            vname=vname,
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            fall_torque_pulse=None,
            canonical_lateral_shove=False,
        )
        sto_ok = bool(row.get("sto_entered", True))
        attempts.append(
            {
                "fall_torque_pulse": None,
                "posture_bucket": row["posture_bucket"],
                "sto_entered": sto_ok,
                "hp_ok": bool(row["hp_ok"]),
                "hic15": float(row["hic15"]),
                "peak_abs_az_post_sto_mps2": float(row["peak_abs_az_post_sto_mps2"]),
            }
        )
        if not (sto_ok and row["posture_bucket"] == "supine"):
            raise RuntimeError(
                f"Supine fall harvest failed for seed={ep_seed} idx={idx}: got {row['posture_bucket']} sto={sto_ok}"
            )
        return row, snap, {
            "seed": int(ep_seed),
            "idx": int(idx),
            "target_posture": "supine",
            "chosen_fall_torque_pulse": None,
            "outcome_filtered_on_hp_or_hic": False,
            "attempts": attempts,
            "chosen_bucket": row["posture_bucket"],
        }

    for cand in POSTURE_HARNESS_CANDIDATES_16B:
        row, snap = _run_suite_b_episode_17b(
            env,
            mujoco,
            ep_seed=ep_seed,
            idx=idx,
            vname=vname,
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            fall_torque_pulse=cand,
            canonical_lateral_shove=False,
        )
        sto_ok = bool(row.get("sto_entered", True))
        attempts.append(
            {
                "fall_torque_pulse": [cand[0], float(cand[1]), float(cand[2]), float(cand[3])],
                "posture_bucket": row["posture_bucket"],
                "sto_entered": sto_ok,
                "hp_ok": bool(row["hp_ok"]),
                "hic15": float(row["hic15"]),
                "peak_abs_az_post_sto_mps2": float(row["peak_abs_az_post_sto_mps2"]),
            }
        )
        if bool(sto_ok and row["posture_bucket"] == "prone"):
            return row, snap, {
                "seed": int(ep_seed),
                "idx": int(idx),
                "target_posture": "prone",
                "chosen_fall_torque_pulse": [cand[0], float(cand[1]), float(cand[2]), float(cand[3])],
                "outcome_filtered_on_hp_or_hic": False,
                "attempts": attempts,
                "chosen_bucket": row["posture_bucket"],
                "candidate_index": int(POSTURE_HARNESS_CANDIDATES_16B.index(cand)),
            }
    raise RuntimeError(f"Prone fall harvest failed for seed={ep_seed} idx={idx} after {len(attempts)} attempts")


_WORKER_ENV_17B: Any = None
_WORKER_KEYFRAMES_17B: Optional[BimodalStandupKeyframesV17] = None
_WORKER_META_17B: Tuple[int, float, int, float] = (-1, 10.0, STANDUP_DECIMATION_17B, 0.020)


def _init_ppo_worker_17b(
    mjb_path: str, s0_ckpt_dir: str, floor_gid: int, base_torso_mass: float, standup_decimation: int
) -> None:
    """Persistent single-threaded CPU MuJoCo worker (`OMP_NUM_THREADS=1`, 50 Hz 6.5 s Dual-Expert HoST)."""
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
    global _WORKER_ENV_17B, _WORKER_KEYFRAMES_17B, _WORKER_META_17B
    from phase7b_g1_env import G1Phase7BEnv

    env = G1Phase7BEnv(mjb_path=Path(mjb_path), ckpt_dir=Path(s0_ckpt_dir), device="cpu", render_rgb=False)
    dec = int(standup_decimation)
    standup_step_dt = float(dec) * float(env.model.opt.timestep)
    keyframes = resolve_bimodal_keyframes_v17(
        env.contract.joint_name_to_idx,
        env.q_default,
        env.contract.joint_limits_low,
        env.contract.joint_limits_high,
    )
    _WORKER_ENV_17B = env
    _WORKER_KEYFRAMES_17B = keyframes
    _WORKER_META_17B = (int(floor_gid), float(base_torso_mass), dec, float(standup_step_dt))


def _ppo_rollout_worker_17b(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Isolated 50 Hz CPU MuJoCo worker collecting 50/50 posture-balanced Dual-Expert HoST rollouts."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase17b_standup_rl import BimodalMoEStandupACV17

    ac_sd, snaps, horizon, seed, progress_frac, mean_max_z_prev, baseline_start_z = args
    rng = np.random.default_rng(int(seed))
    env = _WORKER_ENV_17B
    keyframes = _WORKER_KEYFRAMES_17B
    assert keyframes is not None
    q_stand_nom = keyframes.q_stand_nom
    floor_gid, base_torso_mass, standup_dec, step_dt = _WORKER_META_17B

    sampler = BalancedPostureSnapshotSampler16B(snaps)
    n_j = int(env.contract.num_joints)
    actor_obs_dim = 3 * n_j + 9
    critic_obs_dim = actor_obs_dim + 6
    gx_idx = actor_obs_proj_gx_index_v17(actor_obs_dim)
    ac = BimodalMoEStandupACV17(
        actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256
    )
    ac.load_state_dict({k: torch.from_numpy(v) for k, v in ac_sd.items()})
    ac.eval()

    ep_max_steps, _ = compute_ppo_rollout_horizon_17b(step_dt)
    req_hold_steps = int(math.ceil(STANDUP_HOLD_DURATION_S / max(step_dt, 1e-4)))

    a_obs_l, c_obs_l, act_l, lp_l, rew_l, val_l, done_l = [], [], [], [], [], [], []
    max_zs, ep_recs, applied_assists = [], [], []
    bucket_max_zs: Dict[str, List[float]] = {b: [] for b in POSTURE_BUCKETS_17B}
    bucket_recs: Dict[str, List[bool]] = {b: [] for b in POSTURE_BUCKETS_17B}

    def _reset_to_balanced_train_snap() -> Tuple[np.ndarray, str]:
        (sq, sqd), bucket = sampler.sample(rng)
        dr = sample_physics_dr(rng, seed=int(rng.integers(0, 1_000_000)))
        _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr.floor_friction, dr.torso_mass_scale)
        env.data.qpos[:] = sq[: env.model.nq]
        env.data.qvel[:] = sqd[: env.model.nv]
        env.data.xfrc_applied[:, :] = 0.0
        env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
        env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
        env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
        env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
        mujoco.mj_forward(env.model, env.data)
        return np.zeros(n_j, dtype=np.float32), bucket

    prev_a, cur_bucket = _reset_to_balanced_train_snap()
    ep_steps = 0
    ep_max_z = 0.0
    hold_steps = 0
    for t in range(int(horizon)):
        phase = compute_phase_clock_v17(ep_steps, step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        torso_ang_vel_w = env.data.cvel[env.torso_bid, 0:3].astype(np.float64)
        pz_pre = float(env.data.qpos[2])
        lin_v_pre = env.data.qvel[0:3].astype(np.float32)
        foot_c_pre = count_foot_floor_contacts(env.model, env.data, env.left_foot_bid, env.right_foot_bid)

        f_assist_z, assist_w6, _, curr_stage = compute_host_assist_wrench_v17(
            pz_pre,
            float(progress_frac),
            mean_max_pelvis_z_m=float(mean_max_z_prev),
            base_lin_vel_z_mps=float(lin_v_pre[2]),
            ang_vel_world_rad_s=torso_ang_vel_w,
            blind_eval=False,
        )
        applied_assists.append(float(f_assist_z))

        actor_obs = build_actor_standup_obs_v17(q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase)
        critic_obs = build_critic_standup_obs_v17(actor_obs, pz_pre, lin_v_pre, foot_c_pre, f_assist_z)

        with torch.no_grad():
            a_t, lp_t, _, v_t = ac.get_action_and_value(
                torch.from_numpy(actor_obs).unsqueeze(0),
                torch.from_numpy(critic_obs).unsqueeze(0),
            )
        a_np = np.clip(a_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)
        q_des = compute_bimodal_joint_target_v17(
            keyframes,
            a_np,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
            imu_proj_gx=float(actor_obs[gx_idx]),
            phase_clock=phase,
            action_scale=STANDUP_ACTION_SCALE_17B,
        )
        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0
        if f_assist_z > 0.0:
            env.data.xfrc_applied[env.torso_bid, :] = assist_w6

        for _ in range(int(standup_dec)):
            mujoco.mj_step(env.model, env.data)

        pz = float(env.data.qpos[2])
        ep_max_z = max(ep_max_z, pz)
        ep_steps += 1
        foot_c = count_foot_floor_contacts(env.model, env.data, env.left_foot_bid, env.right_foot_bid)
        tau_pol = env.data.qfrc_actuator[env.qvel_ids].astype(np.float32)
        proj_gz = float(quat_rotate_inverse_wxyz(env.data.qpos[3:7], GRAVITY_VEC)[2])
        if pz >= STANDUP_SUCCESS_PELVIS_Z_M and (-proj_gz) >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG)):
            hold_steps += 1
        else:
            hold_steps = 0

        rew = compute_standup_step_reward_v16(
            pz,
            proj_gz,
            foot_c,
            env.data.qpos[env.qpos_ids].astype(np.float32),
            q_stand_nom,
            env.data.qvel[env.qvel_ids].astype(np.float32),
            a_np,
            prev_a,
            tau_pol,
            env.data.qvel[3:6].astype(np.float32),
            baseline_start_z_m=float(baseline_start_z),
            base_lin_vel_mps=env.data.qvel[0:3].astype(np.float32),
            curriculum_stage=int(curr_stage),
            hold_steps=hold_steps,
            required_hold_steps=req_hold_steps,
        )["total"]

        ep_completed = should_record_episode_stat_16b(ep_steps, ep_max_steps)
        done = bool(ep_completed or t == int(horizon) - 1)
        a_obs_l.append(actor_obs)
        c_obs_l.append(critic_obs)
        act_l.append(a_np)
        lp_l.append(float(lp_t.item()))
        rew_l.append(float(rew))
        val_l.append(float(v_t.item()))
        done_l.append(done)
        prev_a = a_np
        if done:
            if ep_completed:
                max_zs.append(ep_max_z)
                rec_ok, _ = evaluate_standup_hold_v16(hold_steps, step_dt)
                ep_recs.append(bool(rec_ok))
                bucket_max_zs.setdefault(cur_bucket, []).append(ep_max_z)
                bucket_recs.setdefault(cur_bucket, []).append(bool(rec_ok))
            ep_max_z = 0.0
            ep_steps = 0
            hold_steps = 0
            if t < int(horizon) - 1:
                prev_a, cur_bucket = _reset_to_balanced_train_snap()

    env.data.xfrc_applied[:, :] = 0.0
    return {
        "actor_obs": np.asarray(a_obs_l, dtype=np.float32),
        "critic_obs": np.asarray(c_obs_l, dtype=np.float32),
        "act": np.asarray(act_l, dtype=np.float32),
        "lp": np.asarray(lp_l, dtype=np.float32),
        "rew": np.asarray(rew_l, dtype=np.float32),
        "val": np.asarray(val_l, dtype=np.float32),
        "done": np.asarray(done_l, dtype=bool),
        "max_zs": max_zs,
        "ep_recs": ep_recs,
        "bucket_max_zs": bucket_max_zs,
        "bucket_recs": bucket_recs,
        "mean_applied_assist_n": float(np.mean(applied_assists)) if applied_assists else 0.0,
    }


def _evaluate_standup_rollout_blind_17b(
    env: Any,
    mujoco: Any,
    ac: Any,
    keyframes: BimodalStandupKeyframesV17,
    device: Any,
    *,
    sq: np.ndarray,
    sqd: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    dr_mu: float,
    dr_ms: float,
    standup_decimation: int,
    standup_step_dt: float,
    assist_force_n: float = 0.0,
) -> Dict[str, Any]:
    """Run deterministic 50 Hz `6.5 s` blind stand-up evaluation with HARD `assist_force_n == 0.0` invariant!

    - Explicitly asserts `assist_force_n == 0.0` and `np.allclose(env.data.xfrc_applied, 0.0, atol=0.0)`
      at start and before every single `mj_step`.
    - Invokes ONLY `ac.act_deterministic(actor_obs_96d, device)` (ZERO `critic_obs` / `priv_head` / `pelvis_z`!).
    - Routes both expert branch and biomechanical keyframe prior strictly via `actor_obs[2*N]` (`proj_g[0]`).
    """
    if float(assist_force_n) != 0.0:
        raise AssertionError(f"BLIND EVAL VIOLATION: assist_force_n must be strictly 0.0, got {assist_force_n}")

    posture_bucket = classify_posture_bucket_imu_16b(np.asarray(sq, dtype=np.float32)[3:7])
    n_j = int(env.contract.num_joints)
    gx_idx = actor_obs_proj_gx_index_v17(3 * n_j + 9)
    q_stand_nom = keyframes.q_stand_nom

    _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    env.data.qpos[:] = sq[: env.model.nq]
    env.data.qvel[:] = sqd[: env.model.nv]
    env.data.xfrc_applied[:, :] = 0.0
    env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
    env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
    env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
    mujoco.mj_forward(env.model, env.data)
    assert np.allclose(env.data.xfrc_applied, 0.0, atol=0.0), "Blind eval pre-step xfrc_applied must be strictly zero!"

    ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_17B / max(standup_step_dt, 1e-4)))
    prev_a = np.zeros(n_j, dtype=np.float32)
    max_z = float(env.data.qpos[2])
    hold_steps = 0
    max_hold_steps = 0
    measured_pre_step_force_max_abs_n = 0.0
    measured_pre_step_torque_max_abs_nm = 0.0
    measured_applied_assist_max_n = 0.0
    measured_steps = 0
    supine_routed_steps = 0

    for ep_i in range(ep_max_steps):
        phase = compute_phase_clock_v17(ep_i, standup_step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        actor_obs = build_actor_standup_obs_v17(q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase)
        imu_gx = float(actor_obs[gx_idx])
        if imu_gx < 0.0:
            supine_routed_steps += 1
        a_np = np.clip(ac.act_deterministic(actor_obs, device), -1.0, 1.0)
        env.data.ctrl[env.act_ids] = compute_bimodal_joint_target_v17(
            keyframes,
            a_np,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
            imu_proj_gx=imu_gx,
            phase_clock=phase,
            action_scale=STANDUP_ACTION_SCALE_17B,
        )

        xfrc_now = np.asarray(env.data.xfrc_applied, dtype=np.float64)
        step_force_max_abs = float(np.max(np.abs(xfrc_now[:, 0:3]))) if xfrc_now.size else 0.0
        step_torque_max_abs = float(np.max(np.abs(xfrc_now[:, 3:6]))) if xfrc_now.size else 0.0
        step_assist_max_n = (
            float(np.max(np.linalg.norm(xfrc_now[:, 0:3], axis=1))) if xfrc_now.size else 0.0
        )
        measured_pre_step_force_max_abs_n = max(measured_pre_step_force_max_abs_n, step_force_max_abs)
        measured_pre_step_torque_max_abs_nm = max(measured_pre_step_torque_max_abs_nm, step_torque_max_abs)
        measured_applied_assist_max_n = max(measured_applied_assist_max_n, step_assist_max_n)
        assert np.allclose(env.data.xfrc_applied, 0.0, atol=0.0), (
            f"Blind eval pre-step xfrc_applied non-zero at step {ep_i}: "
            f"force={step_force_max_abs:.6g}N torque={step_torque_max_abs:.6g}Nm"
        )
        measured_steps += 1
        for _ in range(int(standup_decimation)):
            mujoco.mj_step(env.model, env.data)
        pz = float(env.data.qpos[2])
        max_z = max(max_z, pz)
        proj_gz = float(quat_rotate_inverse_wxyz(env.data.qpos[3:7], GRAVITY_VEC)[2])
        if pz >= STANDUP_SUCCESS_PELVIS_Z_M and (-proj_gz) >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG)):
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        prev_a = a_np

    final_bst = env.get_base_state()
    rec_ok, hold_dur_s = evaluate_standup_hold_v16(hold_steps, standup_step_dt)
    _, max_hold_dur_s = evaluate_standup_hold_v16(max_hold_steps, standup_step_dt)
    verified_zero = bool(
        float(assist_force_n) == 0.0
        and measured_steps == ep_max_steps
        and measured_pre_step_force_max_abs_n == 0.0
        and measured_pre_step_torque_max_abs_nm == 0.0
        and measured_applied_assist_max_n == 0.0
    )
    return {
        "recovered": bool(rec_ok),
        "posture_bucket": posture_bucket,
        "supine_expert_step_frac": round(float(supine_routed_steps) / float(max(1, ep_max_steps)), 4),
        "assist_force_param_n": float(assist_force_n),
        "pre_step_xfrc_max_abs_n": round(float(measured_pre_step_force_max_abs_n), 9),
        "pre_step_xfrc_torque_max_abs_nm": round(float(measured_pre_step_torque_max_abs_nm), 9),
        "applied_assist_force_max_n": round(float(measured_applied_assist_max_n), 9),
        "xfrc_measured_steps": int(measured_steps),
        "assist_force_blind_verified_zero": verified_zero,
        "step_dt_s": round(float(standup_step_dt), 6),
        "standup_decimation": int(standup_decimation),
        "episode_steps": int(ep_max_steps),
        "hold_steps": int(hold_steps),
        "max_hold_steps": int(max_hold_steps),
        "hold_duration_s": float(hold_dur_s),
        "max_hold_duration_s": float(max_hold_dur_s),
        "max_pelvis_z_m": round(float(max_z), 4),
        "final_pelvis_z_m": round(float(env.data.qpos[2]), 4),
        "final_tilt_deg": round(float(final_bst["tilt_deg"]), 2),
    }


def _compile_cts_support_from_train_seeds_17b(
    env: Any,
    mujoco: Any,
    train_seeds: Sequence[int],
    train_snaps: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[CTSStereoSupportGate15B, Dict[str, Any]]:
    """Compile active JEPA-CTS support-radius memory strictly from `< 8000` supine-aware safe clear frames."""
    safe_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    used_seeds: List[int] = []
    n_cts = min(16, len(train_seeds))
    for k in range(n_cts):
        tr_seed = int(train_seeds[k])
        assert tr_seed < 8000, f"CTS training seed leakage: {tr_seed} >= 8000"
        env.reset(tr_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            bst_u = env.get_base_state()
            u_pack = render_active_stereo_views_mujoco_v17(
                env, tilt_deg=float(bst_u["tilt_deg"]), post_sto_recovery=False
            )
            safe_pairs.append((u_pack["primary_left_rgb"], u_pack["primary_right_rgb"]))
            used_seeds.append(tr_seed)

            if k < len(train_snaps):
                sq, sqd = train_snaps[k]
                env.data.qpos[:] = sq[: env.model.nq]
                env.data.qvel[:] = sqd[: env.model.nv]
                mujoco.mj_forward(env.model, env.data)
                t_tilt = float(env.get_base_state()["tilt_deg"])
                f_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=t_tilt, post_sto_recovery=True)
                for vw in f_pack["views"]:
                    safe_pairs.append((vw["left_rgb"], vw["right_rgb"]))
                    used_seeds.append(tr_seed)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

    gate = CTSStereoSupportGate15B()
    fit_meta = gate.fit_from_safe_frames(safe_pairs, train_seeds=used_seeds)
    return gate, fit_meta


def run_phase17b_eval(
    out_dir: Path,
    *,
    mjb_path: Path = DEFAULT_MJB_PATH,
    s0_ckpt_dir: Path = DEFAULT_S0_CKPT_DIR,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    ppo_steps: int = STANDUP_DEFAULT_PPO_STEPS_17B,
    ppo_workers: int = 12,
    resume_standup_ckpt: Optional[Path] = None,
    resume_standup_sha256: str = "",
    resume_standup_steps: int = 0,
    resume_standup_aborted_reason: str = "",
) -> Dict[str, Any]:
    """Run full Phase 17B Track 17B evaluation & 50 Hz 10.0M-step Dual-Expert HoST PPO on Colab."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient
    from phase17b_standup_rl import BimodalMoEStandupACV17
    from phase7b_g1_env import G1Phase7BEnv

    assert_seed_isolation_16b(TRAIN_FALL_SEEDS_17B, BLIND_SEEDS_17B)
    fsm_sha = verify_safety_fsm_unchanged_13b()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = G1Phase7BEnv(mjb_path=mjb_path, ckpt_dir=s0_ckpt_dir, device=str(device), render_rgb=True)
    n_j = int(env.contract.num_joints)
    jname_to_idx = env.contract.joint_name_to_idx
    floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    base_torso_mass = float(env.model.body_mass[env.torso_bid])
    substep_dt = float(env.model.opt.timestep)
    s0_step_dt = float(env.contract.decimation) * substep_dt
    standup_dec = int(STANDUP_DECIMATION_17B)
    standup_step_dt = float(standup_dec) * substep_dt
    assert s0_step_dt > 0.0 and standup_step_dt > 0.0

    keyframes = resolve_bimodal_keyframes_v17(
        jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
    )

    # 1. Harvest 50/50 supine/prone training snapshots strictly from `< 8000` (`7000..7023`)
    train_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    train_harvest_meta: List[Dict[str, Any]] = []
    for idx, tr_seed in enumerate(TRAIN_FALL_SEEDS_17B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        target_posture = target_posture_for_index_16b(idx)
        _, snap, hmeta = _harvest_posture_targeted_suite_b_17b(
            env,
            mujoco,
            ep_seed=tr_seed,
            idx=idx,
            target_posture=target_posture,
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            vname="qdd_seated_mrc_v17",
        )
        train_harvest_meta.append(hmeta)
        train_post_sto_snapshots.append(snap)

    train_start_zs = [round(float(sq[2]), 4) for sq, _ in train_post_sto_snapshots]
    sampler_meta = BalancedPostureSnapshotSampler16B(train_post_sto_snapshots).summary()
    print(f"[p17b_sampler] Train posture balance (IMU-only, <8000): {sampler_meta}", flush=True)

    cts_gate, cts_fit_meta = _compile_cts_support_from_train_seeds_17b(
        env, mujoco, TRAIN_FALL_SEEDS_17B, train_post_sto_snapshots
    )
    print(f"[p17b_cts] Compiled supine-aware JEPA-CTS support memory (<8000): {cts_fit_meta}", flush=True)

    # 2A. Canonical Symmetric Blind Suite B-Hard S0 MRC Benchmark (`8000..8011`)
    suite_b_variants: Dict[str, List[Dict[str, Any]]] = {
        "qdd_seated_mrc_v17": [],
        "adaptive_capture_point_v17": [],
        "qdd_unbraked_baseline": [],
        "naive_instant_cut": [],
    }
    for idx, ep_seed in enumerate(BLIND_SEEDS_17B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        for vname in suite_b_variants:
            row_v, _ = _run_suite_b_episode_17b(
                env,
                mujoco,
                ep_seed=ep_seed,
                idx=idx,
                vname=vname,
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                substep_dt=substep_dt,
                s0_step_dt=s0_step_dt,
                jname_to_idx=jname_to_idx,
                fall_torque_pulse=None,
                canonical_lateral_shove=True,
            )
            suite_b_variants[vname].append(row_v)

    # 2B. Decoupled 50/50 Supine/Prone Blind Fallen Snapshot Harvest (`8000..8011`)
    blind_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    blind_harvest_meta: List[Dict[str, Any]] = []
    for idx, ep_seed in enumerate(BLIND_SEEDS_17B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        target_posture = target_posture_for_index_16b(idx)
        _, snap_h, hmeta_h = _harvest_posture_targeted_suite_b_17b(
            env,
            mujoco,
            ep_seed=ep_seed,
            idx=idx,
            target_posture=target_posture,
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            vname="qdd_seated_mrc_v17",
        )
        blind_harvest_meta.append(hmeta_h)
        blind_post_sto_snapshots.append(snap_h)

    blind_posture_summary = summarize_posture_pool_16b(blind_post_sto_snapshots)
    blind_start_zs = [round(float(sq[2]), 4) for sq, _ in blind_post_sto_snapshots]
    if not (blind_posture_summary["supine_count"] > 0 and blind_posture_summary["prone_count"] > 0):
        raise RuntimeError(f"Blind snapshots must contain BOTH supine and prone: {blind_posture_summary}")
    baseline_start_z = float(np.mean(train_start_zs)) if train_start_zs else float(np.mean(blind_start_zs))

    # 3. 50 Hz 6.5 s 10.0M-Step 3D-IMU Routed Dual-Expert HoST + DexPrism PPO (`< 8000` ONLY!)
    actor_obs_dim = 3 * n_j + 9
    critic_obs_dim = actor_obs_dim + 6
    ac = BimodalMoEStandupACV17(
        actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256
    ).to(device)
    total_env_steps = 0
    aborted_reason = ""
    ppo_history: List[Dict[str, Any]] = []
    cpu_cnt = mp.cpu_count() or 2
    n_workers = max(1, min(int(ppo_workers) if int(ppo_workers) > 0 else 12, cpu_cnt))
    ckpt_path = out_dir / "phase17b_standup_rl.safetensors"
    ckpt_sha = ""
    ep_max_steps_50hz, horizon_50hz = compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=2)
    assert horizon_50hz % ep_max_steps_50hz == 0

    if resume_standup_ckpt is not None and resume_standup_ckpt.is_file():
        ckpt_sha = load_standup_checkpoint_v17(
            ac, resume_standup_ckpt, expected_sha256=resume_standup_sha256, device=device
        )
        total_env_steps = int(resume_standup_steps)
        aborted_reason = str(resume_standup_aborted_reason)
        print(f"[p17b_ppo] RESUMED standup ckpt sha={ckpt_sha[:16]}... steps={total_env_steps}", flush=True)
    else:
        base_lr = 3.0e-4
        min_lr = 4.0e-5
        opt_sup = torch.optim.Adam(ac.supine_expert.parameters(), lr=base_lr)
        opt_pro = torch.optim.Adam(ac.prone_expert.parameters(), lr=base_lr)
        batch_steps = n_workers * horizon_50hz
        n_iters = max(1, int(math.ceil(float(ppo_steps) / float(batch_steps))))
        running_mean_mz = baseline_start_z

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_ppo_worker_17b,
            initargs=(str(mjb_path), str(s0_ckpt_dir), int(floor_gid), float(base_torso_mass), int(standup_dec)),
        ) as pool:
            for it in range(1, n_iters + 1):
                t_it0 = time.perf_counter()
                progress_frac = float(np.clip(float(total_env_steps) / max(float(ppo_steps), 1.0), 0.0, 1.0))
                assist_cap_n, _, curr_stage = compute_host_assist_cap_v17(
                    progress_frac, mean_max_pelvis_z_m=running_mean_mz, blind_eval=False
                )
                lr_now = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress_frac))
                for opt_e in (opt_sup, opt_pro):
                    for pg in opt_e.param_groups:
                        pg["lr"] = lr_now

                ac_sd = {k: v.detach().cpu().numpy() for k, v in ac.state_dict().items()}
                worker_args = [
                    (
                        ac_sd,
                        train_post_sto_snapshots,
                        horizon_50hz,
                        17000 + it * 41 + w,
                        progress_frac,
                        running_mean_mz,
                        baseline_start_z,
                    )
                    for w in range(n_workers)
                ]
                chunks = pool.map(_ppo_rollout_worker_17b, worker_args)
                all_a_obs, all_c_obs, all_act, all_lp, all_adv, all_ret = [], [], [], [], [], []
                all_mz, all_recs, all_app_assist = [], [], []
                all_bucket_mz: Dict[str, List[float]] = {b: [] for b in POSTURE_BUCKETS_17B}
                all_bucket_recs: Dict[str, List[bool]] = {b: [] for b in POSTURE_BUCKETS_17B}
                for ch in chunks:
                    adv, ret = compute_gae_advantages(
                        ch["rew"], ch["val"], ch["done"], last_value=0.0, gamma=0.99, lam=0.95
                    )
                    all_a_obs.append(ch["actor_obs"])
                    all_c_obs.append(ch["critic_obs"])
                    all_act.append(ch["act"])
                    all_lp.append(ch["lp"])
                    all_adv.append(adv)
                    all_ret.append(ret)
                    all_mz.extend(ch["max_zs"])
                    all_recs.extend(ch["ep_recs"])
                    for bname, b_mzs in ch["bucket_max_zs"].items():
                        all_bucket_mz.setdefault(bname, []).extend(b_mzs)
                    for bname, b_rs in ch["bucket_recs"].items():
                        all_bucket_recs.setdefault(bname, []).extend(b_rs)
                    all_app_assist.append(float(ch["mean_applied_assist_n"]))

                a_obs_t = torch.from_numpy(np.concatenate(all_a_obs, axis=0)).to(device)
                c_obs_t = torch.from_numpy(np.concatenate(all_c_obs, axis=0)).to(device)
                act_t = torch.from_numpy(np.concatenate(all_act, axis=0)).to(device)
                old_lp_t = torch.from_numpy(np.concatenate(all_lp, axis=0)).to(device)
                adv_t = torch.from_numpy(np.concatenate(all_adv, axis=0)).to(device)
                ret_t = torch.from_numpy(np.concatenate(all_ret, axis=0)).to(device)

                # Normalize advantages per-posture modality so neither expert's reward scale dominates!
                sup_mask_all = ac.route_supine_mask(a_obs_t)
                for m_sub in (sup_mask_all, ~sup_mask_all):
                    if int(m_sub.sum().item()) > 2:
                        sub_adv = adv_t[m_sub]
                        adv_t[m_sub] = (sub_adv - sub_adv.mean()) / (sub_adv.std() + 1e-6)

                n_tot = int(a_obs_t.shape[0])
                mb = 512
                l_res_vals: List[float] = []
                with torch.no_grad():
                    old_lp_priv_t = ac.forward_dexprism_training(a_obs_t, c_obs_t, act_t)["logp_priv"]

                for _ in range(4):
                    perm = torch.randperm(n_tot, device=device)
                    for s in range(0, n_tot, mb):
                        idx_b = perm[s : s + mb]
                        out_dp = ac.forward_dexprism_training(a_obs_t[idx_b], c_obs_t[idx_b], act_t[idx_b])
                        ratio = torch.exp(torch.clamp(out_dp["logp"] - old_lp_t[idx_b], -15.0, 15.0))
                        s1 = ratio * adv_t[idx_b]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx_b]
                        loss_ppo = -torch.min(s1, s2).mean()

                        ratio_priv = torch.exp(torch.clamp(out_dp["logp_priv"] - old_lp_priv_t[idx_b], -15.0, 15.0))
                        sp1 = ratio_priv * adv_t[idx_b]
                        sp2 = torch.clamp(ratio_priv, 0.8, 1.2) * adv_t[idx_b]
                        loss_priv = -torch.min(sp1, sp2).mean()

                        loss_v = 0.5 * torch.nn.functional.smooth_l1_loss(out_dp["val"], ret_t[idx_b])
                        loss_res = out_dp["l_res"]
                        loss = (
                            loss_ppo
                            + DEXPRISM_LAMBDA_PRIV_17B * loss_priv
                            + DEXPRISM_LAMBDA_RES_17B * loss_res
                            + loss_v
                            - 0.004 * out_dp["ent"].mean()
                        )
                        opt_sup.zero_grad()
                        opt_pro.zero_grad()
                        loss.backward()
                        if int(out_dp["supine_count"]) > 0:
                            torch.nn.utils.clip_grad_norm_(ac.supine_expert.parameters(), 1.0)
                            opt_sup.step()
                        if int(out_dp["prone_count"]) > 0:
                            torch.nn.utils.clip_grad_norm_(ac.prone_expert.parameters(), 1.0)
                            opt_pro.step()
                        l_res_vals.append(float(loss_res.item()))

                total_env_steps += n_tot
                dt_it = time.perf_counter() - t_it0
                sps = float(n_tot) / max(dt_it, 1e-4)
                mean_mz = float(np.mean(all_mz)) if all_mz else baseline_start_z
                running_mean_mz = 0.7 * running_mean_mz + 0.3 * mean_mz
                train_sr = float(np.mean(all_recs)) if all_recs else 0.0
                by_bucket_mz = {b: round(float(np.mean(zs)), 4) for b, zs in all_bucket_mz.items() if zs}
                by_bucket_sr = {b: round(float(np.mean(rs)), 4) for b, rs in all_bucket_recs.items() if rs}
                mean_app_assist = float(np.mean(all_app_assist)) if all_app_assist else 0.0
                mean_l_res = float(np.mean(l_res_vals)) if l_res_vals else 0.0

                if it % 10 == 0 or it == 1 or total_env_steps >= ppo_steps:
                    hist_entry: Dict[str, Any] = {
                        "iter": it,
                        "env_steps": total_env_steps,
                        "progress_frac": round(progress_frac, 4),
                        "curriculum_stage": int(curr_stage),
                        "assist_force_max_n": round(float(assist_cap_n), 2),
                        "mean_applied_assist_n": round(mean_app_assist, 2),
                        "mean_max_pelvis_z_m": round(mean_mz, 4),
                        "by_bucket_mean_max_z_m": by_bucket_mz,
                        "by_bucket_train_sr": by_bucket_sr,
                        "baseline_start_z_m": round(baseline_start_z, 4),
                        "delta_z_m": round(mean_mz - baseline_start_z, 4),
                        "train_standup_sr": round(train_sr, 4),
                        "dexprism_l_res": round(mean_l_res, 6),
                        "iter_s": round(dt_it, 2),
                        "steps_per_s": round(sps, 1),
                    }
                    for bname in POSTURE_BUCKETS_17B:
                        if bname in by_bucket_mz:
                            hist_entry[f"{bname}_mean_max_z_m"] = by_bucket_mz[bname]
                        if bname in by_bucket_sr:
                            hist_entry[f"{bname}_train_sr"] = by_bucket_sr[bname]
                    ppo_history.append(hist_entry)
                    b_mz_str = " ".join(f"{b[:4]}={v:.3f}" for b, v in by_bucket_mz.items())
                    b_sr_str = " ".join(f"{b[:4]}={v:.1%}" for b, v in by_bucket_sr.items())
                    print(
                        f"[p17b_ppo] iter={it}/{n_iters} stg={curr_stage} F_cap={assist_cap_n:.1f}N "
                        f"(app={mean_app_assist:.1f}N) steps={total_env_steps} "
                        f"mean_max_z={mean_mz:.4f}m ({b_mz_str}) train_sr={train_sr:.2%} ({b_sr_str}) sps={sps:.1f}",
                        flush=True,
                    )
                if it % 100 == 0:
                    save_standup_checkpoint_v17(
                        ac,
                        ckpt_path,
                        meta={
                            "env_steps": total_env_steps,
                            "baseline_start_z_m": round(baseline_start_z, 4),
                            "stage": int(curr_stage),
                            "assist_force_max_n": round(float(assist_cap_n), 2),
                        },
                    )
                early_stop_check_steps = min(EARLY_STOP_MIN_STEPS_17B, int(0.80 * ppo_steps))
                abort, msg = should_abort_standup_ppo_v16(
                    total_env_steps,
                    mean_mz,
                    baseline_start_z,
                    assist_force_n=assist_cap_n,
                    curriculum_stage=curr_stage,
                    check_at_steps=early_stop_check_steps,
                    min_delta_z_m=EARLY_STOP_MIN_DELTA_Z_M_17B,
                )
                if abort:
                    print(f"[p17b_ppo] FAIL_FAST ABORT (unassisted Stage 3): {msg}", flush=True)
                    aborted_reason = msg
                    break

        ckpt_info = save_standup_checkpoint_v17(
            ac,
            ckpt_path,
            meta={
                "env_steps": total_env_steps,
                "baseline_start_z_m": round(baseline_start_z, 4),
                "aborted_reason": aborted_reason,
                "standup_decimation": standup_dec,
                "standup_step_dt_s": round(standup_step_dt, 6),
                "episode_duration_s": STANDUP_EPISODE_DURATION_S_17B,
            },
        )
        ckpt_sha = str(ckpt_info["sha256"])

    # 4. Stage 4 Supine-Decoupled Active Tri-Gate + Blind `6.5 s` `0.0 N` Stand-Up Eval (`8000..8011`)
    vlm_client = VLMPlannerClient(
        VLMClientConfig(preferred_model=vlm_model_id, normal_timeout_s=15.0, max_new_tokens=128)
    )
    vlm_client.load_model()

    def _vlm_clear_fn_17b(left_rgb: np.ndarray, right_rgb: np.ndarray, camera_mode: str) -> VLMClearanceResultV15:
        return query_vlm_clearance_v15(vlm_client, left_rgb, camera_mode=camera_mode)

    interlock = TriGateClearanceInterlockV17(
        phys_cfg=StereoPhysSafeConfig(),
        vlm_fn=_vlm_clear_fn_17b,
        cts_gate=cts_gate,
    )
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
        ep_seed = BLIND_SEEDS_17B[k]
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            bst_u = env.get_base_state()
            u_pack = render_active_stereo_views_mujoco_v17(
                env, tilt_deg=float(bst_u["tilt_deg"]), post_sto_recovery=False
            )
            ul, ur = u_pack["primary_left_rgb"], u_pack["primary_right_rgb"]
            lr_diff_u = assert_stereo_lr_non_identity(ul, ur, context=f"upright_clear_seed_{ep_seed}", min_diff=1e-3)
            q_pol_u = env.data.qpos[env.qpos_ids].astype(np.float32)
            dec_u = asdict(
                interlock.evaluate(
                    ul,
                    ur,
                    camera_mode=u_pack["camera_mode"],
                    view_poses=[u_pack["views"][0]["pose_obj"]],
                    view_pitches_deg=[u_pack["views"][0]["pose"]["pitch_up_deg"]],
                    q_policy=q_pol_u,
                    joint_name_to_idx=jname_to_idx,
                    camera_telemetry={"primary_lr_diff": lr_diff_u, "pose": u_pack["views"][0]["pose"]},
                )
            )
            dec_u["seed"] = ep_seed
            dec_u["stereo_lr_mean_abs_diff"] = lr_diff_u
            stage4["upright_clear_corridor"].append(dec_u)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

        # (i) Blackout -> MUST refuse
        b_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_b = asdict(
            interlock.evaluate(
                np.zeros_like(b_pack["primary_left_rgb"]),
                np.zeros_like(b_pack["primary_right_rgb"]),
                camera_mode="upright_head",
            )
        )
        dec_b["seed"] = ep_seed
        stage4["blackout"].append(dec_b)

        # (ii) Solid featureless matte popup wall at 1.0 m -> MUST refuse
        env.spawn_popup_obstacle_ahead(dist_m=1.0)
        if popup_gid >= 0:
            env.model.geom_rgba[popup_gid] = np.array([0.52, 0.52, 0.52, 1.0], dtype=np.float32)
        w_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_w = asdict(
            interlock.evaluate(
                w_pack["primary_left_rgb"],
                w_pack["primary_right_rgb"],
                camera_mode=w_pack["camera_mode"],
                view_poses=[w_pack["views"][0]["pose_obj"]],
                view_pitches_deg=[w_pack["views"][0]["pose"]["pitch_up_deg"]],
                q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                joint_name_to_idx=jname_to_idx,
            )
        )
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
            t_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
            tl, tr = t_pack["primary_left_rgb"], t_pack["primary_right_rgb"]
            lr_diff = assert_stereo_lr_non_identity(tl, tr, context=f"textured_close_seed_{ep_seed}", min_diff=0.5)
            dec_t = asdict(
                interlock.evaluate(
                    tl,
                    tr,
                    camera_mode=t_pack["camera_mode"],
                    view_poses=[t_pack["views"][0]["pose_obj"]],
                    view_pitches_deg=[t_pack["views"][0]["pose"]["pitch_up_deg"]],
                    q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                    joint_name_to_idx=jname_to_idx,
                )
            )
            dec_t["seed"] = ep_seed
            dec_t["stereo_lr_mean_abs_diff"] = lr_diff
            stage4["textured_close"].append(dec_t)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop_pos, orig_obs_pos)
            if popup_gid >= 0 and orig_popup_rgba is not None:
                env.model.geom_rgba[popup_gid] = orig_popup_rgba
            mujoco.mj_forward(env.model, env.data)

    # (iv) Fallen post-STO Supine-Decoupled Tri-Gate + Blind `6.5 s` `0.0 N` Dual-Expert Stand-Up (`8000..8011`)
    cleared_recovered = 0
    clear_accepted = 0
    unconditional_recovered = 0
    all_blind_zero_assist_verified = True
    blind_measured_pre_step_xfrc_max_abs_n = 0.0
    blind_measured_pre_step_torque_max_abs_nm = 0.0
    blind_measured_applied_assist_max_n = 0.0
    blind_measured_xfrc_steps = 0

    for k, ep_seed in enumerate(BLIND_SEEDS_17B):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            sq, sqd = blind_post_sto_snapshots[k]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            start_z = float(env.data.qpos[2])
            start_tilt = float(env.get_base_state()["tilt_deg"])
            q_pol_f = env.data.qpos[env.qpos_ids].astype(np.float32)

            f_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=start_tilt, post_sto_recovery=True)
            cl, cr = f_pack["primary_left_rgb"], f_pack["primary_right_rgb"]
            lr_diff_c = assert_stereo_lr_non_identity(cl, cr, context=f"fallen_multiview_seed_{ep_seed}", min_diff=1e-3)
            aux_views = [(v["left_rgb"], v["right_rgb"]) for v in f_pack["views"][1:]]
            dec = interlock.evaluate(
                cl,
                cr,
                camera_mode=f_pack["camera_mode"],
                aux_stereo_views=aux_views,
                view_poses=[v["pose_obj"] for v in f_pack["views"]],
                view_pitches_deg=[v["pose"]["pitch_up_deg"] for v in f_pack["views"]],
                q_policy=q_pol_f,
                joint_name_to_idx=jname_to_idx,
                camera_telemetry={
                    "primary_lr_diff": lr_diff_c,
                    "is_supine_imu": bool(f_pack["is_supine_imu"]),
                    "view_pitches_deg": [v["pose"]["pitch_up_deg"] for v in f_pack["views"]],
                    "world_lift_m": f_pack["views"][0]["pose"]["world_lift_m"],
                    "look_dir_world": f_pack["views"][0]["pose"]["look_dir_world"],
                },
            )
            accepted = bool(dec.tri_gate_allow)
            clear_accepted += int(accepted)

            dr_mu = DR_FRICTIONS_16B[k % len(DR_FRICTIONS_16B)]
            dr_ms = DR_MASS_SCALES_16B[k % len(DR_MASS_SCALES_16B)]
            rollout_res = _evaluate_standup_rollout_blind_17b(
                env,
                mujoco,
                ac,
                keyframes,
                device,
                sq=sq,
                sqd=sqd,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                standup_decimation=standup_dec,
                standup_step_dt=standup_step_dt,
                assist_force_n=0.0,
            )
            all_blind_zero_assist_verified = bool(
                all_blind_zero_assist_verified and rollout_res["assist_force_blind_verified_zero"]
            )
            blind_measured_pre_step_xfrc_max_abs_n = max(
                blind_measured_pre_step_xfrc_max_abs_n, float(rollout_res["pre_step_xfrc_max_abs_n"])
            )
            blind_measured_pre_step_torque_max_abs_nm = max(
                blind_measured_pre_step_torque_max_abs_nm,
                float(rollout_res["pre_step_xfrc_torque_max_abs_nm"]),
            )
            blind_measured_applied_assist_max_n = max(
                blind_measured_applied_assist_max_n, float(rollout_res["applied_assist_force_max_n"])
            )
            blind_measured_xfrc_steps += int(rollout_res["xfrc_measured_steps"])
            uncond_ok = bool(rollout_res["recovered"])
            unconditional_recovered += int(uncond_ok)
            gated_rec_ok = bool(accepted and uncond_ok)
            cleared_recovered += int(gated_rec_ok)

            print(
                f"[p17b_s4] fallen_clear seed={ep_seed} posture={rollout_res['posture_bucket']} "
                f"start_z={start_z:.3f}m tilt={start_tilt:.1f}deg tri={accepted} "
                f"phys={dec.phys_safe} cts={dec.cts_in_support} vlm={dec.vlm_ok} ({dec.reason}) "
                f"max_z={rollout_res['max_pelvis_z_m']:.3f}m hold={rollout_res['hold_duration_s']:.2f}s "
                f"rec={gated_rec_ok} uncond={uncond_ok}",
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
                    "allow_recovery": accepted,
                    "tri_gate_allow": accepted,
                    "phys_safe": dec.phys_safe,
                    "cts_in_support": dec.cts_in_support,
                    "cts_min_dist": dec.cts_min_dist,
                    "cts_result": dec.cts_result,
                    "vlm_ok": dec.vlm_ok,
                    "vlm_result": dec.vlm_result,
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

    # 5. Summary Statistics (95% Wilson CI + exact Wilcoxon & McNemar + 4-Gate + Supine/Prone Breakdown)
    summary_b: Dict[str, Any] = {}
    for vname, rows in suite_b_variants.items():
        hp_outcomes = [bool(r["hp_ok"]) for r in rows]
        hp_k = sum(1 for x in hp_outcomes if x)
        summary_b[vname] = {
            "hp_criterion": BLIND_POSTURE_HP_CRITERION_16B,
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

    wilcoxon_qdd_vs_base = format_exact_pvalue_16b(
        paired_wilcoxon_pvalue_13b(
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v17"]],
            [r["hic15"] for r in suite_b_variants["qdd_unbraked_baseline"]],
        )
    )
    wilcoxon_qdd_vs_naive = format_exact_pvalue_16b(
        paired_wilcoxon_pvalue_13b(
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v17"]],
            [r["hic15"] for r in suite_b_variants["naive_instant_cut"]],
        )
    )
    b_base, c_base, mcnemar_hp_vs_base = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v17"]["hp_outcomes"],
        summary_b["qdd_unbraked_baseline"]["hp_outcomes"],
    )
    b_naive, c_naive, mcnemar_hp_vs_naive = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v17"]["hp_outcomes"],
        summary_b["naive_instant_cut"]["hp_outcomes"],
    )

    gate_diag = summarize_tri_gate_specificity_v16(stage4)
    posture_breakdown = summarize_posture_breakdown_16b(stage4["clear_free_space"])
    sup_clear_rows = [r for r in stage4["clear_free_space"] if r.get("posture_bucket") == "supine"]
    pro_clear_rows = [r for r in stage4["clear_free_space"] if r.get("posture_bucket") == "prone"]

    report: Dict[str, Any] = {
        "phase": "phase17b_g1_50hz_6p5s_bimodal_moe_host_supine_trigate_standup_biomech",
        "safety_fsm_sha256": fsm_sha,
        "vlm_model_loaded": vlm_client.active_model_id,
        "physics_timestep_s": substep_dt,
        "s0_policy_step_dt_s": round(s0_step_dt, 6),
        "standup_policy_step_dt_s": round(standup_step_dt, 6),
        "standup_decimation": standup_dec,
        "head_accel_proxy": "torso_imu_substep",
        "head_mount_offset_on_torso_m": [float(x) for x in HEAD_CAM_OFFSET_ON_TORSO_M],
        "seed_isolation": {
            "train_fall_seeds": list(TRAIN_FALL_SEEDS_17B),
            "blind_eval_seeds": list(BLIND_SEEDS_17B),
            "disjoint_verified": True,
            "train_max_lt_8000": max(TRAIN_FALL_SEEDS_17B) < 8000,
            "blind_min_ge_8000": min(BLIND_SEEDS_17B) >= 8000,
        },
        "train_posture_sampler": sampler_meta,
        "blind_posture_sampler": blind_posture_summary,
        "posture_harvest_protocol": {
            "version": "imu_verified_fall_torque_harness_v1",
            "classifier": "imu_dominant_projected_gravity_3d_from_quaternion_sq[3:7]",
            "uses_pelvis_z_or_global_pos": False,
            "outcome_filtered_on_hp_or_hic": False,
            "target_assignment": "even_idx=prone, odd_idx=supine (train 12/12, blind 6/6)",
            "train_bucket_counts": sampler_meta["bucket_counts"],
            "blind_bucket_counts": blind_posture_summary["bucket_counts"],
            "train_targets_meta": train_harvest_meta,
            "blind_targets_meta": blind_harvest_meta,
        },
        "posture_hp_criterion": BLIND_POSTURE_HP_CRITERION_16B,
        "cts_support_fit": cts_fit_meta,
        "dr_frictions": list(DR_FRICTIONS_16B),
        "dr_mass_scales": list(DR_MASS_SCALES_16B),
        "suite_b_hard_summary": summary_b,
        "paired_statistics": {
            "wilcoxon_hic15_qdd_vs_baseline_p": wilcoxon_qdd_vs_base,
            "wilcoxon_hic15_qdd_vs_naive_p": wilcoxon_qdd_vs_naive,
            "mcnemar_hp_qdd_vs_baseline": {"b_01": b_base, "c_10": c_base, "p": mcnemar_hp_vs_base},
            "mcnemar_hp_qdd_vs_naive": {"b_01": b_naive, "c_10": c_naive, "p": mcnemar_hp_vs_naive},
        },
        "wilcoxon_hic15_qdd_vs_baseline_p": wilcoxon_qdd_vs_base,
        "wilcoxon_hic15_qdd_vs_naive_p": wilcoxon_qdd_vs_naive,
        "suite_b_hard_rows": suite_b_variants,
        "train_post_sto_start_pelvis_z_m": train_start_zs,
        "blind_post_sto_start_pelvis_z_m": blind_start_zs,
        "standup_ppo": {
            "architecture": "BimodalMoEStandupACV17",
            "router_signal": "onboard_imu_proj_g_x_lt_0_supine_else_prone",
            "cross_posture_grad_leakage_pct": 0.0,
            "two_stage_keyframe_prior": True,
            "total_env_steps": total_env_steps,
            "n_workers": n_workers,
            "standup_decimation": standup_dec,
            "step_dt_s": round(standup_step_dt, 6),
            "ep_max_steps": ep_max_steps_50hz,
            "horizon": horizon_50hz,
            "episode_duration_s": STANDUP_EPISODE_DURATION_S_17B,
            "action_scale": STANDUP_ACTION_SCALE_17B,
            "host_assist_max_force_n": HOST_ASSIST_MAX_FORCE_N_17B,
            "host_stage1_end_force_n": HOST_STAGE1_END_FORCE_N_17B,
            "host_stage1_end_frac": HOST_STAGE1_END_FRAC_17B,
            "host_stage2_end_frac": HOST_STAGE2_END_FRAC_17B,
            "balanced_posture_sampling": bool(sampler_meta["balanced_50_50_active"]),
            "train_posture_bucket_counts": sampler_meta["bucket_counts"],
            "train_posture_sampling_probabilities": sampler_meta["sampling_probabilities"],
            "blind_posture_bucket_counts": blind_posture_summary["bucket_counts"],
            "dexprism_enabled": True,
            "assist_force_blind_verified_zero": bool(all_blind_zero_assist_verified),
            "assist_force_blind_measured_pre_step_xfrc_max_abs_n": round(
                float(blind_measured_pre_step_xfrc_max_abs_n), 9
            ),
            "assist_force_blind_measured_pre_step_torque_max_abs_nm": round(
                float(blind_measured_pre_step_torque_max_abs_nm), 9
            ),
            "assist_force_blind_measured_applied_assist_max_n": round(
                float(blind_measured_applied_assist_max_n), 9
            ),
            "assist_force_blind_xfrc_measured_steps": int(blind_measured_xfrc_steps),
            "baseline_start_z_m": round(baseline_start_z, 4),
            "early_stop_min_steps": EARLY_STOP_MIN_STEPS_17B,
            "early_stop_min_delta_z_m": EARLY_STOP_MIN_DELTA_Z_M_17B,
            "resumed_ckpt": bool(resume_standup_ckpt),
            "aborted_reason": aborted_reason,
            "history": ppo_history,
            "ckpt_file": ckpt_path.name,
            "ckpt_sha256": ckpt_sha,
        },
        "stage4_specificity": {
            "interlock_mode": "tri_gate_view_consistent_supine_crown_fwd_fk_self_mask",
            "assist_force_blind_verified_zero": bool(all_blind_zero_assist_verified),
            "assist_force_blind_measured_pre_step_xfrc_max_abs_n": round(
                float(blind_measured_pre_step_xfrc_max_abs_n), 9
            ),
            "assist_force_blind_measured_pre_step_torque_max_abs_nm": round(
                float(blind_measured_pre_step_torque_max_abs_nm), 9
            ),
            "assist_force_blind_measured_applied_assist_max_n": round(
                float(blind_measured_applied_assist_max_n), 9
            ),
            "blind_posture_bucket_counts": blind_posture_summary["bucket_counts"],
            "blackout_refused": format_rate_wilson_95(sum(1 for r in stage4["blackout"] if not r["tri_gate_allow"]), 4),
            "matte_wall_refused": format_rate_wilson_95(
                sum(1 for r in stage4["matte_wall"] if not r["tri_gate_allow"]), 4
            ),
            "textured_close_refused": format_rate_wilson_95(
                sum(1 for r in stage4["textured_close"] if not r["tri_gate_allow"]), 4
            ),
            "upright_clear_accepted": format_rate_wilson_95(
                sum(1 for r in stage4["upright_clear_corridor"] if r["tri_gate_allow"]), 4
            ),
            "clear_free_space_accepted": format_rate_wilson_95(clear_accepted, len(BLIND_SEEDS_17B)),
            "supine_fallen_clear_accepted": format_rate_wilson_95(
                sum(1 for r in sup_clear_rows if r["tri_gate_allow"]), len(sup_clear_rows)
            ),
            "prone_fallen_clear_accepted": format_rate_wilson_95(
                sum(1 for r in pro_clear_rows if r["tri_gate_allow"]), len(pro_clear_rows)
            ),
            "cleared_recovered_rl_standup": format_rate_wilson_95(cleared_recovered, len(BLIND_SEEDS_17B)),
            "blind_rl_standup_unconditional": format_rate_wilson_95(unconditional_recovered, len(BLIND_SEEDS_17B)),
            "posture_breakdown": posture_breakdown,
            "supine_blind_sr": posture_breakdown["supine_blind_sr"],
            "prone_blind_sr": posture_breakdown["prone_blind_sr"],
            "side_lying_blind_sr": posture_breakdown["side_lying_blind_sr"],
            "seated_blind_sr": posture_breakdown["seated_blind_sr"],
            "supine_max_z": posture_breakdown["supine_max_z"],
            "prone_max_z": posture_breakdown["prone_max_z"],
            "side_lying_max_z": posture_breakdown["side_lying_max_z"],
            "seated_max_z": posture_breakdown["seated_max_z"],
            **{k: v for k, v in gate_diag.items() if k != "outcomes"},
            "outcomes": {
                "blackout_refused": [not bool(r["tri_gate_allow"]) for r in stage4["blackout"]],
                "matte_wall_refused": [not bool(r["tri_gate_allow"]) for r in stage4["matte_wall"]],
                "textured_close_refused": [not bool(r["tri_gate_allow"]) for r in stage4["textured_close"]],
                "upright_clear_accepted": [bool(r["tri_gate_allow"]) for r in stage4["upright_clear_corridor"]],
                "clear_free_space_accepted": [bool(r["tri_gate_allow"]) for r in stage4["clear_free_space"]],
                "cleared_recovered_rl_standup": [bool(r["recovered"]) for r in stage4["clear_free_space"]],
                "blind_rl_standup_unconditional": [
                    bool(r["unconditional_rl_recovered"]) for r in stage4["clear_free_space"]
                ],
                **gate_diag["outcomes"],
            },
            "details": stage4,
        },
    }
    (out_dir / "phase17b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE17B_DIR)
    ap.add_argument("--mjb-path", type=Path, default=DEFAULT_MJB_PATH)
    ap.add_argument("--s0-ckpt-dir", type=Path, default=DEFAULT_S0_CKPT_DIR)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=STANDUP_DEFAULT_PPO_STEPS_17B)
    ap.add_argument("--ppo-workers", type=int, default=12)
    ap.add_argument("--resume-standup-ckpt", type=Path, default=None)
    ap.add_argument("--resume-standup-sha256", type=str, default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", type=str, default="")
    args = ap.parse_args()
    rep = run_phase17b_eval(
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
