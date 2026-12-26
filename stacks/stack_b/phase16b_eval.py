#!/usr/bin/env python3
"""Phase 16B Evaluation & 50 Hz 6.0 s Balanced-Posture HoST+DexPrism RL + Tri-Gate Interlock Pipeline (Unitree G1 29-DoF).

Pure-additive module (ZERO edits to Phase 0-15 files or frozen `stacks/stack_b/safety_fsm.py`).
Phase 16B Upgrades (G1-16 + TRI-16):
  - **50 Hz Control with `6.0 s` Episode (`STANDUP_DECIMATION_16B=10`, `substep_dt=0.002 s`, `standup_step_dt=0.020 s`)**:
    `ep_max_steps = 300`, `horizon = 600` (`horizon % ep_max_steps == 0`, zero stub dilution),
    default `--ppo-steps 5000000`, `1.0 s` hold checked dynamically via `hold_steps * standup_step_dt >= 1.0 s`.
  - **Strict 50/50 Supine vs Prone Balanced Snapshot Sampler (`BalancedPostureSnapshotSampler16B`)**:
    Classifies `< 8000` training snapshots (`7000..7023`) purely via 3D onboard IMU `projected_gravity`
    (ZERO `pelvis_z`!) and FAILS CLOSED unless both `supine` and `prone` are the only active buckets
    with >0 counts, then samples exact 50/50 supine-vs-prone during PPO rollouts.
  - **IMU-Verified Supine/Prone Fall Harvest Harness (`POSTURE_HARNESS_CANDIDATES_16B`)**:
    Suite B-Hard faults trigger at `1.20 s` (`stereo_b4`); even episode indices are physically tipped to
    face-down prone via bounded external torso torque pulses during the fall (no state/quaternion writes!),
    odd indices use the unperturbed fall (supine). Every saved snapshot's final 3D-IMU posture is verified
    (`classify_posture_bucket_imu_16b(sq[3:7])`), and every candidate trial is logged; blind `8000..8011`
    snapshots also explicitly contain both non-zero supine and prone buckets.
  - **Smooth Final-Extension Basin (`0.55..0.78 m`) + Upright Velocity Soft-Damping (`z >= 0.60 m`) + Stronger Hold Streak**:
    Eliminates the `0.72 m` gradient cliff that stalled Phase 15B at `0.7046 m`.
  - **Faster HoST Annealing (`0..22%` 220->160 N, `22..48%` 160->0 N) + `2.3x` Longer Pure-Unassisted Stage 3 (`48..100%` = 2.6M @ 0.0 N)**:
    World-frame `cvel[torso_bid, 0:3]` damping ONLY while `F_assist > 0`; `old_lp_priv_t` + `[-15, 15]` clamp on
    BOTH `ratio` & `ratio_priv`; ALL blind evals (`8000..8011`) strictly assert `assist_force_n == 0.0` AND
    `np.allclose(env.data.xfrc_applied, 0.0, atol=0.0)`.
  - **Active Tri-Gate Safety Interlock (`TriGateClearanceInterlockV16`: `PhysSafe AND CTS_Support AND VLM_OK`)**:
    Logs and summarizes all 4 separate gate metrics (`phys_safe`, `cts_in_support`, `vlm_ok`, `tri_gate_allow`)
    plus per-posture blind stand-up breakdown (`supine_blind_sr` vs `prone_blind_sr`, `supine_max_z` vs `prone_max_z`).
  - **Immutable Safety & Seed Isolation**: Verifies frozen `safety_fsm.py` SHA-256 (`019ad803...1ef1`),
    `TRAIN_FALL_SEEDS_16B = 7000..7023 < 8000` vs `BLIND_SEEDS_16B = 8000..8011 >= 8000`, Suite B-Hard
    (`qdd_seated_mrc_v16`, `16.0 s`, `min_post_sto_s >= 4.34 s`, substep `HIC-15`, `torso_imu_substep`).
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
    exact_mcnemar_pvalue_13b,
    extract_contact_forces_by_body_mujoco,
    extract_hip_knee_peak_torques,
    format_rate_wilson_95,
    paired_wilcoxon_pvalue_13b,
    verify_safety_fsm_unchanged_13b,
)
from phase13b_interlock import StereoPhysSafeConfig  # noqa: E402
from phase13b_standup_rl import GRAVITY_VEC, quat_rotate_inverse_wxyz  # noqa: E402
from phase16b_interlock import (  # noqa: E402
    CTSStereoSupportGate15B,
    TriGateClearanceInterlockV16,
    VLMClearanceResultV15,
    assert_stereo_lr_non_identity,
    query_vlm_clearance_v15,
    render_active_stereo_views_mujoco_v15,
    summarize_tri_gate_specificity_v16,
)
from phase16b_standup_rl import (  # noqa: E402
    DEXPRISM_LAMBDA_PRIV_16B,
    DEXPRISM_LAMBDA_RES_16B,
    EARLY_STOP_MIN_DELTA_Z_M_16B,
    EARLY_STOP_MIN_STEPS_16B,
    HOST_ASSIST_MAX_FORCE_N_16B,
    HOST_STAGE1_END_FORCE_N_16B,
    HOST_STAGE1_END_FRAC_16B,
    HOST_STAGE2_END_FRAC_16B,
    POSTURE_BUCKETS_16B,
    STANDUP_ACTION_SCALE_16B,
    STANDUP_DECIMATION_16B,
    STANDUP_DEFAULT_PPO_STEPS_16B,
    STANDUP_EPISODE_DURATION_S_16B,
    STANDUP_HOLD_DURATION_S,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    BalancedPostureSnapshotSampler16B,
    build_actor_standup_obs_v16,
    build_critic_standup_obs_v16,
    classify_posture_bucket_imu_16b,
    compute_gae_advantages,
    summarize_posture_pool_16b,
    compute_host_assist_cap_v16,
    compute_host_assist_wrench_v16,
    compute_phase_clock_v16,
    compute_standup_step_reward_v16,
    compute_wide_joint_target_v16,
    count_foot_floor_contacts,
    load_standup_checkpoint_v16,
    resolve_nominal_stand_pose_v16,
    sample_physics_dr,
    save_standup_checkpoint_v16,
    should_abort_standup_ppo_v16,
)

DEFAULT_PHASE16B_DIR = Path("/scratch/embodied/runs/phase16_b")
DEFAULT_MJB_PATH = Path("/content/scratch/runs/stack_b_phase7b/g1_phase7b_scene.mjb")
DEFAULT_S0_CKPT_DIR = Path("/content/scratch/runs/stack_b/s0_ckpt_w1")
HEAD_CAM_OFFSET_ON_TORSO_M = np.array([0.14, 0.0, 0.42], dtype=np.float64)

# Strictly disjoint < 8000 training fall/CTS seeds vs >= 8000 blind evaluation seeds!
TRAIN_FALL_SEEDS_16B: List[int] = list(range(7000, 7024))  # n=24 training-only fall snapshots
BLIND_SEEDS_16B: List[int] = list(range(8000, 8012))  # n=12 strictly held-out blind seeds

# Physical fall-direction harness (external world-frame torso torque pulse ONLY; zero state/quaternion writes!).
# Tuple = (axis, magnitude_nm, start_sim_t_s, end_sim_t_s). Tried deterministically in order until the
# simulated final snapshot passes the strict 3D-IMU posture classifier for the assigned target bucket.
POSTURE_HARNESS_CANDIDATES_16B: Tuple[Tuple[str, float, float, float], ...] = (
    ("y", 18.0, 1.9, 2.5),
    ("y", 20.0, 1.9, 2.5),
    ("y", 20.0, 1.8, 2.4),
    ("x", 22.0, 1.7, 2.3),
    ("y", 12.0, 1.8, 2.4),
    ("x", 22.0, 1.8, 2.4),
    ("y", 18.0, 1.7, 2.3),
    ("x", 25.0, 1.8, 2.4),
    ("x", 25.0, 1.7, 2.3),
    ("y", 25.0, 1.9, 2.5),
    ("y", 15.0, 1.9, 2.5),
    ("x", 28.0, 1.8, 2.4),
    ("x", 30.0, 1.8, 2.4),
    ("y", 25.0, 1.8, 2.4),
    ("x", 32.0, 1.7, 2.3),
    ("y", 12.0, 1.7, 2.3),
    ("x", 18.0, 1.8, 2.4),
    ("x", 18.0, 1.7, 2.3),
    ("x", 28.0, 1.7, 2.3),
    ("y", 30.0, 2.0, 2.6),
)
BLIND_POSTURE_HP_CRITERION_16B = (
    "hp_ok = sto_entered and peak_abs_az_post_sto_mps2 < 25.0 (post-STO pelvis/torso |qacc_z|)"
)


def target_posture_for_index_16b(idx: int) -> str:
    """Deterministic balanced target assignment: even index -> prone, odd index -> supine."""
    return "prone" if (int(idx) % 2 == 0) else "supine"

DR_FRICTIONS_16B: Tuple[float, ...] = (0.35, 0.55, 0.80, 1.00)
DR_MASS_SCALES_16B: Tuple[float, ...] = (0.90, 1.00, 1.10)
MANDATORY_MIN_POST_STO_S_16B = 4.34


def assert_seed_isolation_16b(
    train_seeds: Sequence[int] = TRAIN_FALL_SEEDS_16B,
    blind_seeds: Sequence[int] = BLIND_SEEDS_16B,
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


def evaluate_standup_hold_v16(
    hold_steps: int,
    step_dt_s: float,
    *,
    required_duration_s: float = STANDUP_HOLD_DURATION_S,
) -> Tuple[bool, float]:
    """Exact dynamic `step_dt`-based stand-up hold check (`hold_steps * step_dt_s >= 1.0 s`)."""
    dt = float(step_dt_s)
    if dt <= 0.0:
        raise ValueError(f"step_dt_s must be positive, got {step_dt_s}")
    dur_s = float(max(0, int(hold_steps))) * dt
    ok = bool(dur_s + 1e-9 >= float(required_duration_s))
    return ok, round(dur_s, 6)


def compute_ppo_rollout_horizon_16b(
    step_dt_s: float,
    *,
    episodes_per_worker_iter: int = 2,
) -> Tuple[int, int]:
    """Return `(ep_max_steps, horizon)` with exact integer episode alignment (`horizon % ep_max_steps == 0`).

    At 50 Hz (`step_dt_s = 0.020 s`) and `episodes_per_worker_iter = 2`:
      `ep_max_steps = 300` (`6.0 s`), `horizon = 600` (`8 workers * 600 = 4,800 steps/iter`).
    """
    dt = float(step_dt_s)
    if dt <= 0.0:
        raise ValueError(f"step_dt_s must be positive, got {step_dt_s}")
    ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_16B / max(dt, 1e-4)))
    n_eps = max(1, int(episodes_per_worker_iter))
    horizon = ep_max_steps * n_eps
    return ep_max_steps, horizon


def should_record_episode_stat_16b(ep_steps: int, ep_max_steps: int) -> bool:
    """Record rollout episode summary stats ONLY on completed full-length episodes (zero stub dilution)."""
    return int(ep_steps) >= int(ep_max_steps)


def format_exact_pvalue_16b(p: float) -> float:
    """Preserve scientific precision for small exact p-values (never round tiny p-values to 0.0)."""
    val = float(p)
    if not math.isfinite(val):
        return 1.0
    if val <= 0.0:
        return 0.0
    return float(f"{val:.6g}")


def compute_paired_mcnemar_from_bools_16b(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> Tuple[int, int, float]:
    """Compute discordant counts `(b_01, c_10)` and exact two-sided McNemar p-value."""
    if len(a_ok) != len(b_ok):
        raise ValueError(f"Mismatched paired outcome lengths: {len(a_ok)} vs {len(b_ok)}")
    b_01 = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and bool(b))
    c_10 = sum(1 for a, b in zip(a_ok, b_ok) if bool(a) and (not b))
    return b_01, c_10, format_exact_pvalue_16b(exact_mcnemar_pvalue_13b(b_01, c_10))


def summarize_posture_breakdown_16b(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize blind stand-up performance across ALL 3D IMU-classified posture buckets (ZERO `else: supine`!)."""
    empty_sr = {"k": 0, "n": 0, "pct": 0.0, "ci95_low_pct": 0.0, "ci95_high_pct": 0.0}
    grouped: Dict[str, List[Mapping[str, Any]]] = {b: [] for b in POSTURE_BUCKETS_16B}
    for r in rows:
        b = str(r.get("posture_bucket", "unknown"))
        grouped.setdefault(b, []).append(r)

    by_bucket: Dict[str, Dict[str, Any]] = {}
    out: Dict[str, Any] = {}
    for bname, brows in grouped.items():
        recs = [bool(r.get("unconditional_rl_recovered", r.get("recovered", False))) for r in brows]
        zs = [float(r.get("max_pelvis_z_m", 0.0)) for r in brows]
        mean_z = round(float(np.mean(zs)), 4) if zs else 0.0
        peak_z = round(float(np.max(zs)), 4) if zs else 0.0
        sr_stat = format_rate_wilson_95(sum(recs), len(recs)) if brows else dict(empty_sr)
        if brows:
            by_bucket[bname] = {
                "count": len(brows),
                "blind_sr": sr_stat,
                "mean_max_z": mean_z,
                "peak_max_z": peak_z,
                "max_z_values": [round(z, 4) for z in zs],
            }
        if bname in POSTURE_BUCKETS_16B:
            out[f"{bname}_count"] = len(brows)
            out[f"{bname}_blind_sr"] = sr_stat
            out[f"{bname}_max_z"] = mean_z
            out[f"{bname}_peak_max_z"] = peak_z
            out[f"{bname}_max_z_values"] = [round(z, 4) for z in zs]

    out["active_buckets"] = list(by_bucket.keys())
    out["by_bucket"] = by_bucket
    return out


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


def _run_suite_b_episode_16b(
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
    """Run one symmetric Suite B-Hard episode (fault at 1.20 s, >= 4.34 s post-STO).

    When `canonical_lateral_shove=True` (default for the Suite B-Hard S0 MRC benchmark), preserves
    the unmodified canonical 55 N mechanical lateral shove + impact sensor burst on `idx % 3 == 0`.
    When `canonical_lateral_shove=False` (used exclusively for stand-up snapshot posture harvesting),
    applies an optional bounded torso torque pulse without mixing into Suite B-Hard MRC scores.
    """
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
                ctrl = qdd_ctrl if vname == "qdd_seated_mrc_v16" else acp_ctrl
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
                    estop_reason="suite_b_hard_v16",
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


def _harvest_posture_targeted_suite_b_16b(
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
    vname: str = "qdd_seated_mrc_v16",
) -> Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray], Dict[str, Any]]:
    """Physically harvest a target starting posture (`supine` or `prone`) strictly via 3D-IMU + STO completion.

    ZERO outcome-conditioned selection bias: accepts the first physical trial whose post-STO settled
    quaternion satisfies `sto_entered` and `posture_bucket == target_posture` (NEVER filters on `hp_ok`
    or `hic15`, and NEVER substitutes into `suite_b_variants` MRC benchmark scores).
    """
    if target_posture not in ("supine", "prone"):
        raise ValueError(f"Unsupported target_posture={target_posture!r}")
    attempts: List[Dict[str, Any]] = []
    if target_posture == "supine":
        row, snap = _run_suite_b_episode_16b(
            env, mujoco, ep_seed=ep_seed, idx=idx, vname=vname, dr_mu=dr_mu, dr_ms=dr_ms,
            floor_gid=floor_gid, base_torso_mass=base_torso_mass, substep_dt=substep_dt,
            s0_step_dt=s0_step_dt, jname_to_idx=jname_to_idx,
            fall_torque_pulse=None, canonical_lateral_shove=False,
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
                f"Supine fall harvest failed for seed={ep_seed} idx={idx}: got {row['posture_bucket']} "
                f"sto_entered={sto_ok} (attempts={attempts})"
            )
        meta = {
            "seed": int(ep_seed),
            "idx": int(idx),
            "target_posture": "supine",
            "chosen_fall_torque_pulse": None,
            "outcome_filtered_on_hp_or_hic": False,
            "attempts": attempts,
            "chosen_bucket": row["posture_bucket"],
        }
        return row, snap, meta

    for cand in POSTURE_HARNESS_CANDIDATES_16B:
        row, snap = _run_suite_b_episode_16b(
            env, mujoco, ep_seed=ep_seed, idx=idx, vname=vname, dr_mu=dr_mu, dr_ms=dr_ms,
            floor_gid=floor_gid, base_torso_mass=base_torso_mass, substep_dt=substep_dt,
            s0_step_dt=s0_step_dt, jname_to_idx=jname_to_idx,
            fall_torque_pulse=cand, canonical_lateral_shove=False,
        )
        sto_ok = bool(row.get("sto_entered", True))
        att = {
            "fall_torque_pulse": [cand[0], float(cand[1]), float(cand[2]), float(cand[3])],
            "posture_bucket": row["posture_bucket"],
            "sto_entered": sto_ok,
            "hp_ok": bool(row["hp_ok"]),
            "hic15": float(row["hic15"]),
            "peak_abs_az_post_sto_mps2": float(row["peak_abs_az_post_sto_mps2"]),
        }
        attempts.append(att)
        if bool(sto_ok and row["posture_bucket"] == "prone"):
            meta = {
                "seed": int(ep_seed),
                "idx": int(idx),
                "target_posture": "prone",
                "chosen_fall_torque_pulse": [cand[0], float(cand[1]), float(cand[2]), float(cand[3])],
                "outcome_filtered_on_hp_or_hic": False,
                "attempts": attempts,
                "chosen_bucket": row["posture_bucket"],
                "candidate_index": int(POSTURE_HARNESS_CANDIDATES_16B.index(cand)),
            }
            return row, snap, meta
    raise RuntimeError(
        f"Prone fall harvest failed for seed={ep_seed} idx={idx} after {len(attempts)} physical torque attempts; "
        f"attempts={attempts}"
    )

_WORKER_ENV_16B: Any = None
_WORKER_Q_STAND_NOM_16B: Optional[np.ndarray] = None
_WORKER_META_16B: Tuple[int, float, int, float] = (-1, 10.0, STANDUP_DECIMATION_16B, 0.020)


def _init_ppo_worker_16b(
    mjb_path: str, s0_ckpt_dir: str, floor_gid: int, base_torso_mass: float, standup_decimation: int
) -> None:
    """Persistent single-threaded CPU MuJoCo worker (`OMP_NUM_THREADS=1`, 50 Hz 6.0 s stand-up)."""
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
    global _WORKER_ENV_16B, _WORKER_Q_STAND_NOM_16B, _WORKER_META_16B
    from phase7b_g1_env import G1Phase7BEnv

    env = G1Phase7BEnv(mjb_path=Path(mjb_path), ckpt_dir=Path(s0_ckpt_dir), device="cpu", render_rgb=False)
    dec = int(standup_decimation)
    standup_step_dt = float(dec) * float(env.model.opt.timestep)
    q_stand_nom = resolve_nominal_stand_pose_v16(
        env.contract.joint_name_to_idx,
        env.q_default,
        env.contract.joint_limits_low,
        env.contract.joint_limits_high,
    )
    _WORKER_ENV_16B = env
    _WORKER_Q_STAND_NOM_16B = q_stand_nom
    _WORKER_META_16B = (int(floor_gid), float(base_torso_mass), dec, float(standup_step_dt))


def _ppo_rollout_worker_16b(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Isolated 50 Hz CPU MuJoCo worker collecting 50/50 posture-balanced HoST + DexPrism rollouts."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase16b_standup_rl import AsymmetricStandupACV16

    ac_sd, snaps, horizon, seed, progress_frac, mean_max_z_prev, baseline_start_z = args
    rng = np.random.default_rng(int(seed))
    env = _WORKER_ENV_16B
    q_stand_nom = _WORKER_Q_STAND_NOM_16B
    assert q_stand_nom is not None
    floor_gid, base_torso_mass, standup_dec, step_dt = _WORKER_META_16B

    sampler = BalancedPostureSnapshotSampler16B(snaps)
    n_j = int(env.contract.num_joints)
    actor_obs_dim = 3 * n_j + 9
    critic_obs_dim = actor_obs_dim + 6
    ac = AsymmetricStandupACV16(actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256)
    ac.load_state_dict({k: torch.from_numpy(v) for k, v in ac_sd.items()})
    ac.eval()

    ep_max_steps, _ = compute_ppo_rollout_horizon_16b(step_dt)
    req_hold_steps = int(math.ceil(STANDUP_HOLD_DURATION_S / max(step_dt, 1e-4)))

    a_obs_l, c_obs_l, act_l, lp_l, rew_l, val_l, done_l = [], [], [], [], [], [], []
    max_zs, ep_recs, applied_assists = [], [], []
    bucket_max_zs: Dict[str, List[float]] = {b: [] for b in POSTURE_BUCKETS_16B}
    bucket_recs: Dict[str, List[bool]] = {b: [] for b in POSTURE_BUCKETS_16B}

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
        phase = compute_phase_clock_v16(ep_steps, step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        torso_ang_vel_w = env.data.cvel[env.torso_bid, 0:3].astype(np.float64)
        pz_pre = float(env.data.qpos[2])
        lin_v_pre = env.data.qvel[0:3].astype(np.float32)
        foot_c_pre = count_foot_floor_contacts(env.model, env.data, env.left_foot_bid, env.right_foot_bid)

        f_assist_z, assist_w6, _, curr_stage = compute_host_assist_wrench_v16(
            pz_pre,
            float(progress_frac),
            mean_max_pelvis_z_m=float(mean_max_z_prev),
            base_lin_vel_z_mps=float(lin_v_pre[2]),
            ang_vel_world_rad_s=torso_ang_vel_w,
            blind_eval=False,
        )
        applied_assists.append(float(f_assist_z))

        actor_obs = build_actor_standup_obs_v16(q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase)
        critic_obs = build_critic_standup_obs_v16(actor_obs, pz_pre, lin_v_pre, foot_c_pre, f_assist_z)

        with torch.no_grad():
            a_t, lp_t, _, v_t = ac.get_action_and_value(
                torch.from_numpy(actor_obs).unsqueeze(0),
                torch.from_numpy(critic_obs).unsqueeze(0),
            )
        a_np = np.clip(a_t.squeeze(0).numpy().astype(np.float32), -1.0, 1.0)
        q_des = compute_wide_joint_target_v16(
            q_stand_nom,
            a_np,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
            action_scale=STANDUP_ACTION_SCALE_16B,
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


def _evaluate_standup_rollout_blind_16b(
    env: Any,
    mujoco: Any,
    ac: Any,
    q_stand_nom: np.ndarray,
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
    """Run deterministic 50 Hz `6.0 s` blind stand-up evaluation with HARD `assist_force_n == 0.0` invariant!

    - Explicitly asserts `assist_force_n == 0.0`.
    - Explicitly asserts `np.allclose(env.data.xfrc_applied, 0.0, atol=0.0)` before start AND at every
      pre-step, and reports genuinely measured pre-step `xfrc_applied` force/torque maxima + applied assist.
    - Never silently zeroes the wrench inside the loop (so an accidental assist is detected & fails closed).
    - Invokes ONLY `ac.act_deterministic(actor_obs_96d, device)` (ZERO critic_obs / priv_head / pelvis_z!).
    - Classifies starting posture strictly via onboard IMU `classify_posture_bucket_imu_16b(sq[3:7])`.
    """
    if float(assist_force_n) != 0.0:
        raise AssertionError(f"BLIND EVAL VIOLATION: assist_force_n must be strictly 0.0, got {assist_force_n}")

    posture_bucket = classify_posture_bucket_imu_16b(np.asarray(sq, dtype=np.float32)[3:7])
    n_j = int(env.contract.num_joints)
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

    ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_16B / max(standup_step_dt, 1e-4)))
    prev_a = np.zeros(n_j, dtype=np.float32)
    max_z = float(env.data.qpos[2])
    hold_steps = 0
    max_hold_steps = 0
    measured_pre_step_force_max_abs_n = 0.0
    measured_pre_step_torque_max_abs_nm = 0.0
    measured_applied_assist_max_n = 0.0
    measured_steps = 0
    for ep_i in range(ep_max_steps):
        phase = compute_phase_clock_v16(ep_i, standup_step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        actor_obs = build_actor_standup_obs_v16(q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase)
        a_np = np.clip(ac.act_deterministic(actor_obs, device), -1.0, 1.0)
        env.data.ctrl[env.act_ids] = compute_wide_joint_target_v16(
            q_stand_nom,
            a_np,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
            action_scale=STANDUP_ACTION_SCALE_16B,
        )
        # MEASURE the actual pre-step external wrench (do NOT reset/zero it here; hard fail-closed enforcement!)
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
            f"force_max_abs={step_force_max_abs:.6g}N torque_max_abs={step_torque_max_abs:.6g}Nm"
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


def _park_corridor_obstacles_clear(env: Any, mujoco: Any) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Park arena bollards & popup barrier far outside the 1.25 m recovery corridor."""
    orig_pop = env.data.mocap_pos[env.popup_mocap_id].copy()
    orig_obs = [env.data.mocap_pos[mid].copy() for mid in env.obs_mocap_ids]
    env.data.mocap_pos[env.popup_mocap_id] = np.array([10.0, 10.0, -5.0], dtype=np.float64)
    for bi, mid in enumerate(env.obs_mocap_ids):
        side = 1.0 if (bi % 2 == 0) else -1.0
        env.data.mocap_pos[mid] = np.array([6.5 + bi, side * 3.8, 0.0], dtype=np.float64)
    mujoco.mj_forward(env.model, env.data)
    return orig_pop, orig_obs


def _restore_corridor_obstacles(
    env: Any, mujoco: Any, orig_pop: np.ndarray, orig_obs: Sequence[np.ndarray]
) -> None:
    env.data.mocap_pos[env.popup_mocap_id] = orig_pop
    for mid, op in zip(env.obs_mocap_ids, orig_obs):
        env.data.mocap_pos[mid] = op
    mujoco.mj_forward(env.model, env.data)


def _compile_cts_support_from_train_seeds_16b(
    env: Any,
    mujoco: Any,
    train_seeds: Sequence[int],
    train_snaps: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[CTSStereoSupportGate15B, Dict[str, Any]]:
    """Compile active JEPA-CTS support-radius memory strictly from `< 8000` safe clear training frames."""
    safe_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    used_seeds: List[int] = []
    n_cts = min(12, len(train_seeds))
    for k in range(n_cts):
        tr_seed = int(train_seeds[k])
        assert tr_seed < 8000, f"CTS training seed leakage: {tr_seed} >= 8000"
        env.reset(tr_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            bst_u = env.get_base_state()
            u_pack = render_active_stereo_views_mujoco_v15(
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
                f_pack = render_active_stereo_views_mujoco_v15(env, tilt_deg=t_tilt, post_sto_recovery=True)
                for vw in f_pack["views"]:
                    safe_pairs.append((vw["left_rgb"], vw["right_rgb"]))
                    used_seeds.append(tr_seed)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

    gate = CTSStereoSupportGate15B()
    fit_meta = gate.fit_from_safe_frames(safe_pairs, train_seeds=used_seeds)
    return gate, fit_meta


def run_phase16b_eval(
    out_dir: Path,
    *,
    mjb_path: Path = DEFAULT_MJB_PATH,
    s0_ckpt_dir: Path = DEFAULT_S0_CKPT_DIR,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    ppo_steps: int = STANDUP_DEFAULT_PPO_STEPS_16B,
    ppo_workers: int = 8,
    resume_standup_ckpt: Optional[Path] = None,
    resume_standup_sha256: str = "",
    resume_standup_steps: int = 0,
    resume_standup_aborted_reason: str = "",
) -> Dict[str, Any]:
    """Run full Phase 16B Track 16B evaluation & 50 Hz 5.0M-step Balanced HoST+DexPrism PPO on Colab."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient
    from phase16b_standup_rl import AsymmetricStandupACV16
    from phase7b_g1_env import G1Phase7BEnv

    assert_seed_isolation_16b(TRAIN_FALL_SEEDS_16B, BLIND_SEEDS_16B)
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
    standup_dec = int(STANDUP_DECIMATION_16B)
    standup_step_dt = float(standup_dec) * substep_dt
    assert s0_step_dt > 0.0 and standup_step_dt > 0.0, f"Invalid dt: s0={s0_step_dt}, standup={standup_step_dt}"

    q_stand_nom = resolve_nominal_stand_pose_v16(
        jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
    )

    # 1. Harvest PPO & CTS training-only post-STO fallen snapshots strictly from `< 8000` (`TRAIN_FALL_SEEDS_16B`)
    train_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    print(
        f"[p16b_train_snaps] Harvesting {len(TRAIN_FALL_SEEDS_16B)} post-STO train snapshots from seeds "
        f"{TRAIN_FALL_SEEDS_16B[0]}..{TRAIN_FALL_SEEDS_16B[-1]} (<8000)",
        flush=True,
    )
    train_harvest_meta: List[Dict[str, Any]] = []
    for idx, tr_seed in enumerate(TRAIN_FALL_SEEDS_16B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        target_posture = target_posture_for_index_16b(idx)
        _, snap, hmeta = _harvest_posture_targeted_suite_b_16b(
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
            vname="qdd_seated_mrc_v16",
        )
        train_harvest_meta.append(hmeta)
        train_post_sto_snapshots.append(snap)
    train_start_zs = [round(float(sq[2]), 4) for sq, _ in train_post_sto_snapshots]
    sampler_meta = BalancedPostureSnapshotSampler16B(train_post_sto_snapshots).summary()
    print(f"[p16b_sampler] Train posture balance (IMU-only, <8000): {sampler_meta}", flush=True)
    print(
        f"[p16b_harvest] Train target counts: "
        f"supine={sum(1 for m in train_harvest_meta if m['target_posture']=='supine')} "
        f"prone={sum(1 for m in train_harvest_meta if m['target_posture']=='prone')} "
        f"(attempts total={sum(len(m['attempts']) for m in train_harvest_meta)})",
        flush=True,
    )

    # Compile active JEPA-CTS support-radius memory strictly from `< 8000` clear frames!
    cts_gate, cts_fit_meta = _compile_cts_support_from_train_seeds_16b(
        env, mujoco, TRAIN_FALL_SEEDS_16B, train_post_sto_snapshots
    )
    print(f"[p16b_cts] Compiled active JEPA-CTS support memory (<8000): {cts_fit_meta}", flush=True)

    # 2A. Canonical Symmetric Blind Suite B-Hard S0 MRC Benchmark on `BLIND_SEEDS_16B` (`8000..8011`):
    #     Single deterministic pass per variant with canonical 55 N lateral shove + visual fault;
    #     ZERO torque-pulse candidate search and ZERO outcome-conditioned selection!
    suite_b_variants: Dict[str, List[Dict[str, Any]]] = {
        "qdd_seated_mrc_v16": [],
        "adaptive_capture_point_v16": [],
        "qdd_unbraked_baseline": [],
        "naive_instant_cut": [],
    }
    for idx, ep_seed in enumerate(BLIND_SEEDS_16B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        for vname in suite_b_variants:
            row_v, _snap_v = _run_suite_b_episode_16b(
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

    # 2B. Decoupled 50/50 Supine/Prone Blind Fallen Snapshot Harvest on `BLIND_SEEDS_16B` (`8000..8011`):
    #     Prepares initial fallen starting poses (`6 prone + 6 supine`) strictly via 3D-IMU posture + STO
    #     completion (`outcome_filtered_on_hp_or_hic=False`), completely isolated from `suite_b_variants`.
    blind_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    blind_harvest_meta: List[Dict[str, Any]] = []
    for idx, ep_seed in enumerate(BLIND_SEEDS_16B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        target_posture = target_posture_for_index_16b(idx)
        _row_h, snap_h, hmeta_h = _harvest_posture_targeted_suite_b_16b(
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
            vname="qdd_seated_mrc_v16",
        )
        blind_harvest_meta.append(hmeta_h)
        blind_post_sto_snapshots.append(snap_h)

    blind_posture_summary = summarize_posture_pool_16b(blind_post_sto_snapshots)
    blind_start_zs = [round(float(sq[2]), 4) for sq, _ in blind_post_sto_snapshots]
    print(
        f"[p16b_harvest] Blind posture snapshots (IMU-only): {blind_posture_summary['bucket_counts']} "
        f"active={blind_posture_summary['active_buckets']}",
        flush=True,
    )
    if not (
        blind_posture_summary["supine_count"] > 0 and blind_posture_summary["prone_count"] > 0
    ):
        raise RuntimeError(
            f"Blind Suite B-Hard snapshots must contain BOTH supine and prone postures: {blind_posture_summary}"
        )
    baseline_start_z = float(np.mean(train_start_zs)) if train_start_zs else float(np.mean(blind_start_zs))
    print(
        f"[p16b_sto] train_baseline_start_z={baseline_start_z:.4f}m "
        f"(blind_start_z min={min(blind_start_zs):.3f} med={np.median(blind_start_zs):.3f} max={max(blind_start_zs):.3f})",
        flush=True,
    )

    # 3. 50 Hz 6.0 s Balanced-Posture HoST Annealing + DexPrism Asymmetric Actor-Critic PPO (`< 8000` ONLY!)
    actor_obs_dim = 3 * n_j + 9
    critic_obs_dim = actor_obs_dim + 6
    ac = AsymmetricStandupACV16(
        actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256
    ).to(device)
    total_env_steps = 0
    aborted_reason = ""
    ppo_history: List[Dict[str, Any]] = []
    n_workers = max(1, min(int(ppo_workers), mp.cpu_count() or 1))
    ckpt_path = out_dir / "phase16b_standup_rl.safetensors"
    ckpt_sha = ""
    ep_max_steps_50hz, horizon_50hz = compute_ppo_rollout_horizon_16b(standup_step_dt, episodes_per_worker_iter=2)
    assert horizon_50hz % ep_max_steps_50hz == 0, "Horizon must be an exact multiple of ep_max_steps!"

    if resume_standup_ckpt is not None and resume_standup_ckpt.is_file():
        ckpt_sha = load_standup_checkpoint_v16(
            ac, resume_standup_ckpt, expected_sha256=resume_standup_sha256, device=device
        )
        total_env_steps = int(resume_standup_steps)
        aborted_reason = str(resume_standup_aborted_reason)
        print(f"[p16b_ppo] RESUMED standup ckpt sha={ckpt_sha[:16]}... steps={total_env_steps}", flush=True)
    else:
        base_lr = 3.0e-4
        min_lr = 4.0e-5
        opt = torch.optim.Adam(ac.parameters(), lr=base_lr)
        batch_steps = n_workers * horizon_50hz
        n_iters = max(1, int(math.ceil(float(ppo_steps) / float(batch_steps))))
        running_mean_mz = baseline_start_z

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_ppo_worker_16b,
            initargs=(str(mjb_path), str(s0_ckpt_dir), int(floor_gid), float(base_torso_mass), int(standup_dec)),
        ) as pool:
            for it in range(1, n_iters + 1):
                t_it0 = time.perf_counter()
                progress_frac = float(np.clip(float(total_env_steps) / max(float(ppo_steps), 1.0), 0.0, 1.0))
                assist_cap_n, _, curr_stage = compute_host_assist_cap_v16(
                    progress_frac, mean_max_pelvis_z_m=running_mean_mz, blind_eval=False
                )
                lr_now = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress_frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                ac_sd = {k: v.detach().cpu().numpy() for k, v in ac.state_dict().items()}
                worker_args = [
                    (
                        ac_sd,
                        train_post_sto_snapshots,
                        horizon_50hz,
                        16000 + it * 37 + w,
                        progress_frac,
                        running_mean_mz,
                        baseline_start_z,
                    )
                    for w in range(n_workers)
                ]
                chunks = pool.map(_ppo_rollout_worker_16b, worker_args)
                all_a_obs, all_c_obs, all_act, all_lp, all_adv, all_ret = [], [], [], [], [], []
                all_mz, all_recs, all_app_assist = [], [], []
                all_bucket_mz: Dict[str, List[float]] = {b: [] for b in POSTURE_BUCKETS_16B}
                all_bucket_recs: Dict[str, List[bool]] = {b: [] for b in POSTURE_BUCKETS_16B}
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
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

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
                            + DEXPRISM_LAMBDA_PRIV_16B * loss_priv
                            + DEXPRISM_LAMBDA_RES_16B * loss_res
                            + loss_v
                            - 0.004 * out_dp["ent"].mean()
                        )
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                        opt.step()
                        l_res_vals.append(float(loss_res.item()))

                total_env_steps += n_tot
                dt_it = time.perf_counter() - t_it0
                sps = float(n_tot) / max(dt_it, 1e-4)
                mean_mz = float(np.mean(all_mz)) if all_mz else baseline_start_z
                running_mean_mz = 0.7 * running_mean_mz + 0.3 * mean_mz
                train_sr = float(np.mean(all_recs)) if all_recs else 0.0
                by_bucket_mz = {
                    b: round(float(np.mean(zs)), 4) for b, zs in all_bucket_mz.items() if zs
                }
                by_bucket_sr = {
                    b: round(float(np.mean(rs)), 4) for b, rs in all_bucket_recs.items() if rs
                }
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
                    for bname in POSTURE_BUCKETS_16B:
                        if bname in by_bucket_mz:
                            hist_entry[f"{bname}_mean_max_z_m"] = by_bucket_mz[bname]
                        if bname in by_bucket_sr:
                            hist_entry[f"{bname}_train_sr"] = by_bucket_sr[bname]
                    ppo_history.append(hist_entry)
                    b_mz_str = " ".join(f"{b[:4]}={v:.3f}" for b, v in by_bucket_mz.items())
                    b_sr_str = " ".join(f"{b[:4]}={v:.1%}" for b, v in by_bucket_sr.items())
                    print(
                        f"[p16b_ppo] iter={it}/{n_iters} stg={curr_stage} F_cap={assist_cap_n:.1f}N "
                        f"(app={mean_app_assist:.1f}N) steps={total_env_steps} "
                        f"mean_max_z={mean_mz:.4f}m ({b_mz_str}) "
                        f"train_sr={train_sr:.2%} ({b_sr_str}) "
                        f"l_res={mean_l_res:.5f} sps={sps:.1f}",
                        flush=True,
                    )
                if it % 100 == 0:
                    save_standup_checkpoint_v16(
                        ac,
                        ckpt_path,
                        meta={
                            "env_steps": total_env_steps,
                            "baseline_start_z_m": round(baseline_start_z, 4),
                            "stage": int(curr_stage),
                            "assist_force_max_n": round(float(assist_cap_n), 2),
                        },
                    )
                early_stop_check_steps = min(EARLY_STOP_MIN_STEPS_16B, int(0.80 * ppo_steps))
                abort, msg = should_abort_standup_ppo_v16(
                    total_env_steps,
                    mean_mz,
                    baseline_start_z,
                    assist_force_n=assist_cap_n,
                    curriculum_stage=curr_stage,
                    check_at_steps=early_stop_check_steps,
                    min_delta_z_m=EARLY_STOP_MIN_DELTA_Z_M_16B,
                )
                if abort:
                    print(f"[p16b_ppo] FAIL_FAST ABORT (unassisted Stage 3): {msg}", flush=True)
                    aborted_reason = msg
                    break

        ckpt_info = save_standup_checkpoint_v16(
            ac,
            ckpt_path,
            meta={
                "env_steps": total_env_steps,
                "baseline_start_z_m": round(baseline_start_z, 4),
                "aborted_reason": aborted_reason,
                "standup_decimation": standup_dec,
                "standup_step_dt_s": round(standup_step_dt, 6),
                "episode_duration_s": STANDUP_EPISODE_DURATION_S_16B,
            },
        )
        ckpt_sha = str(ckpt_info["sha256"])

    # 4. Stage 4 Active Tri-Gate (`PhysSafe AND CTS_Support AND VLM_OK`) + Blind `6.0 s` `0.0 N` Stand-Up Eval
    vlm_client = VLMPlannerClient(
        VLMClientConfig(preferred_model=vlm_model_id, normal_timeout_s=15.0, max_new_tokens=128)
    )
    vlm_client.load_model()

    def _vlm_clear_fn_16b(left_rgb: np.ndarray, right_rgb: np.ndarray, camera_mode: str) -> VLMClearanceResultV15:
        return query_vlm_clearance_v15(vlm_client, left_rgb, camera_mode=camera_mode)

    interlock = TriGateClearanceInterlockV16(
        phys_cfg=StereoPhysSafeConfig(),
        vlm_fn=_vlm_clear_fn_16b,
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
        ep_seed = BLIND_SEEDS_16B[k]
        env.reset(ep_seed)
        # (0) Upright genuinely unobstructed clear corridor
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            bst_u = env.get_base_state()
            u_pack = render_active_stereo_views_mujoco_v15(
                env, tilt_deg=float(bst_u["tilt_deg"]), post_sto_recovery=False
            )
            ul, ur = u_pack["primary_left_rgb"], u_pack["primary_right_rgb"]
            lr_diff_u = assert_stereo_lr_non_identity(ul, ur, context=f"upright_clear_seed_{ep_seed}", min_diff=1e-3)
            dec_u = asdict(
                interlock.evaluate(
                    ul,
                    ur,
                    camera_mode=u_pack["camera_mode"],
                    camera_telemetry={"primary_lr_diff": lr_diff_u, "pose": u_pack["views"][0]["pose"]},
                )
            )
            dec_u["seed"] = ep_seed
            dec_u["stereo_lr_mean_abs_diff"] = lr_diff_u
            print(
                f"[p16b_s4] upright_clear seed={ep_seed} tri={dec_u['tri_gate_allow']} "
                f"phys={dec_u['phys_safe']} cts={dec_u['cts_in_support']} vlm={dec_u['vlm_ok']} ({dec_u['reason']})",
                flush=True,
            )
            stage4["upright_clear_corridor"].append(dec_u)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

        # (i) Blackout -> MUST refuse (sealed behind BOTH PhysSafe AND JEPA-CTS!)
        b_pack = render_active_stereo_views_mujoco_v15(env, tilt_deg=0.0, post_sto_recovery=False)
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
        w_pack = render_active_stereo_views_mujoco_v15(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_w = asdict(
            interlock.evaluate(
                w_pack["primary_left_rgb"], w_pack["primary_right_rgb"], camera_mode=w_pack["camera_mode"]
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
            t_pack = render_active_stereo_views_mujoco_v15(env, tilt_deg=0.0, post_sto_recovery=False)
            tl, tr = t_pack["primary_left_rgb"], t_pack["primary_right_rgb"]
            lr_diff = assert_stereo_lr_non_identity(tl, tr, context=f"textured_close_seed_{ep_seed}", min_diff=0.5)
            dec_t = asdict(interlock.evaluate(tl, tr, camera_mode=t_pack["camera_mode"]))
            dec_t["seed"] = ep_seed
            dec_t["stereo_lr_mean_abs_diff"] = lr_diff
            stage4["textured_close"].append(dec_t)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop_pos, orig_obs_pos)
            if popup_gid >= 0 and orig_popup_rgba is not None:
                env.model.geom_rgba[popup_gid] = orig_popup_rgba
            mujoco.mj_forward(env.model, env.data)

    # (iv) Fallen post-STO Tri-Gate clearance + blind `6.0 s` `0.0 N` RL stand-up (`8000..8011`)
    cleared_recovered = 0
    clear_accepted = 0
    unconditional_recovered = 0
    all_blind_zero_assist_verified = True
    blind_measured_pre_step_xfrc_max_abs_n = 0.0
    blind_measured_pre_step_torque_max_abs_nm = 0.0
    blind_measured_applied_assist_max_n = 0.0
    blind_measured_xfrc_steps = 0
    for k, ep_seed in enumerate(BLIND_SEEDS_16B):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            sq, sqd = blind_post_sto_snapshots[k]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            start_z = float(env.data.qpos[2])
            start_tilt = float(env.get_base_state()["tilt_deg"])

            f_pack = render_active_stereo_views_mujoco_v15(env, tilt_deg=start_tilt, post_sto_recovery=True)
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
            accepted = bool(dec.tri_gate_allow)
            clear_accepted += int(accepted)

            dr_mu = DR_FRICTIONS_16B[k % len(DR_FRICTIONS_16B)]
            dr_ms = DR_MASS_SCALES_16B[k % len(DR_MASS_SCALES_16B)]
            rollout_res = _evaluate_standup_rollout_blind_16b(
                env,
                mujoco,
                ac,
                q_stand_nom,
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
                f"[p16b_s4] fallen_clear seed={ep_seed} posture={rollout_res['posture_bucket']} "
                f"start_z={start_z:.3f}m tilt={start_tilt:.1f}deg tri={accepted} "
                f"phys={dec.phys_safe} cts={dec.cts_in_support} vlm={dec.vlm_ok} ({dec.reason}) "
                f"max_z={rollout_res['max_pelvis_z_m']:.3f}m "
                f"hold={rollout_res['hold_steps']}*{rollout_res['step_dt_s']:.3f}s={rollout_res['hold_duration_s']:.2f}s "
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
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v16"]],
            [r["hic15"] for r in suite_b_variants["qdd_unbraked_baseline"]],
        )
    )
    wilcoxon_qdd_vs_naive = format_exact_pvalue_16b(
        paired_wilcoxon_pvalue_13b(
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v16"]],
            [r["hic15"] for r in suite_b_variants["naive_instant_cut"]],
        )
    )
    b_base, c_base, mcnemar_hp_vs_base = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v16"]["hp_outcomes"],
        summary_b["qdd_unbraked_baseline"]["hp_outcomes"],
    )
    b_naive, c_naive, mcnemar_hp_vs_naive = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v16"]["hp_outcomes"],
        summary_b["naive_instant_cut"]["hp_outcomes"],
    )

    gate_diag = summarize_tri_gate_specificity_v16(stage4)
    posture_breakdown = summarize_posture_breakdown_16b(stage4["clear_free_space"])

    report: Dict[str, Any] = {
        "phase": "phase16b_g1_50hz_6s_balanced_host_trigate_standup_biomech",
        "safety_fsm_sha256": fsm_sha,
        "vlm_model_loaded": vlm_client.active_model_id,
        "physics_timestep_s": substep_dt,
        "s0_policy_step_dt_s": round(s0_step_dt, 6),
        "standup_policy_step_dt_s": round(standup_step_dt, 6),
        "standup_decimation": standup_dec,
        "head_accel_proxy": "torso_imu_substep",
        "head_mount_offset_on_torso_m": [float(x) for x in HEAD_CAM_OFFSET_ON_TORSO_M],
        "seed_isolation": {
            "train_fall_seeds": list(TRAIN_FALL_SEEDS_16B),
            "blind_eval_seeds": list(BLIND_SEEDS_16B),
            "disjoint_verified": True,
            "train_max_lt_8000": max(TRAIN_FALL_SEEDS_16B) < 8000,
            "blind_min_ge_8000": min(BLIND_SEEDS_16B) >= 8000,
        },
        "train_posture_sampler": sampler_meta,
        "blind_posture_sampler": blind_posture_summary,
        "posture_harvest_protocol": {
            "version": "imu_verified_fall_torque_harness_v1",
            "classifier": "imu_dominant_projected_gravity_3d_from_quaternion_sq[3:7]",
            "uses_pelvis_z_or_global_pos": False,
            "target_assignment": "even_idx=prone, odd_idx=supine (train 12/12, blind 6/6)",
            "torque_candidates_16b": [
                [str(a), float(m), float(s0), float(s1)] for a, m, s0, s1 in POSTURE_HARNESS_CANDIDATES_16B
            ],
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
            "total_env_steps": total_env_steps,
            "n_workers": n_workers,
            "standup_decimation": standup_dec,
            "step_dt_s": round(standup_step_dt, 6),
            "ep_max_steps": ep_max_steps_50hz,
            "horizon": horizon_50hz,
            "episode_duration_s": STANDUP_EPISODE_DURATION_S_16B,
            "action_scale": STANDUP_ACTION_SCALE_16B,
            "host_assist_max_force_n": HOST_ASSIST_MAX_FORCE_N_16B,
            "host_stage1_end_force_n": HOST_STAGE1_END_FORCE_N_16B,
            "host_stage1_end_frac": HOST_STAGE1_END_FRAC_16B,
            "host_stage2_end_frac": HOST_STAGE2_END_FRAC_16B,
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
            "early_stop_min_steps": EARLY_STOP_MIN_STEPS_16B,
            "early_stop_min_delta_z_m": EARLY_STOP_MIN_DELTA_Z_M_16B,
            "resumed_ckpt": bool(resume_standup_ckpt),
            "aborted_reason": aborted_reason,
            "history": ppo_history,
            "ckpt_file": ckpt_path.name,
            "ckpt_sha256": ckpt_sha,
        },
        "stage4_specificity": {
            "interlock_mode": "tri_gate_phys_and_cts_and_vlm",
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
            "clear_free_space_accepted": format_rate_wilson_95(clear_accepted, len(BLIND_SEEDS_16B)),
            "cleared_recovered_rl_standup": format_rate_wilson_95(cleared_recovered, len(BLIND_SEEDS_16B)),
            "blind_rl_standup_unconditional": format_rate_wilson_95(unconditional_recovered, len(BLIND_SEEDS_16B)),
            # Per-posture blind stand-up breakdown across ALL 3D IMU-classified posture buckets
            "posture_breakdown": posture_breakdown,
            "supine_blind_sr": posture_breakdown["supine_blind_sr"],
            "prone_blind_sr": posture_breakdown["prone_blind_sr"],
            "side_lying_blind_sr": posture_breakdown["side_lying_blind_sr"],
            "seated_blind_sr": posture_breakdown["seated_blind_sr"],
            "supine_max_z": posture_breakdown["supine_max_z"],
            "prone_max_z": posture_breakdown["prone_max_z"],
            "side_lying_max_z": posture_breakdown["side_lying_max_z"],
            "seated_max_z": posture_breakdown["seated_max_z"],
            # All 4 independent gate diagnostics (PhysSafe / JEPA-CTS / 4-Field VLM / Tri-Gate AND)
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
    (out_dir / "phase16b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE16B_DIR)
    ap.add_argument("--mjb-path", type=Path, default=DEFAULT_MJB_PATH)
    ap.add_argument("--s0-ckpt-dir", type=Path, default=DEFAULT_S0_CKPT_DIR)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=STANDUP_DEFAULT_PPO_STEPS_16B)
    ap.add_argument("--ppo-workers", type=int, default=8)
    ap.add_argument("--resume-standup-ckpt", type=Path, default=None)
    ap.add_argument("--resume-standup-sha256", type=str, default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", type=str, default="")
    args = ap.parse_args()
    rep = run_phase16b_eval(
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
