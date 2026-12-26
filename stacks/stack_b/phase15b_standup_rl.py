#!/usr/bin/env python3
"""Phase 15B Real HoST Vertical Pull-Force Annealing Curriculum + Asymmetric Actor-Critic @ 50 Hz (SCI-1).

Pure-additive module (ZERO edits to Phase 0-14 files or frozen `stacks/stack_b/safety_fsm.py`).
Addresses Phase 14B's real scientific bottleneck (blind stand-up 0/12 under 125 Hz + 1.2M unassisted steps):
  1. **Standard 50 Hz Policy Control (`decimation=10`, `dt=0.002 s`, `step_dt=0.020 s`)**:
     - `5.0 s` stand-up episode = `250` policy steps; `1.0 s` hold = `50` steps (ALWAYS computed
       dynamically via `hold_steps * step_dt >= 1.0 s`, ZERO hardcoded step constants!).
     - `2.5x` faster physical-horizon credit assignment per step (`4M` steps @ 50 Hz = `10M` steps @ 125 Hz).
  2. **Real HoST Vertical Pull-Force Assistance Annealing (`compute_host_assist_force_v15`)**:
     - Stage 1 (`0..35%` progress): Upward torso pull force `F_assist` up to `220.0 N` (`~0.62*mg`)
       proportional to `clip((0.74 - pelvis_z) / 0.55, 0, 1)` ONLY when `pelvis_z < 0.74 m`, plus
       gentle upright stabilization damping so G1 discovers rolling/pushing off flat floor poses.
     - Stage 2 (`35%..72%` progress): Smooth cosine annealing of `F_assist_max` from `220.0 N -> 0.0 N`
       (further modulated by training `mean_max_z` progress) so legs & arms progressively absorb 100% weight.
     - Stage 3 (`72%..100%` progress): **STRICTLY `F_assist == 0.0 N`** unassisted self-standup + `>= 1.0 s`
       hold under full physical DR (`mu in [0.35, 1.0]`, torso mass `+-10%`) + smoothness/torque reg.
     - **HARD BLIND EVAL INVARIANT**: `blind_eval=True` unconditionally returns `0.0 N` / zero wrench.
  3. **Asymmetric Actor-Critic (`AsymmetricStandupACV15`) + Wide-Range Targets Around `q_stand_nom`**:
     - **Actor obs (100% strictly non-privileged, `96D` for 29-DoF G1)**:
       `[q - q_stand_nom (29), qdot * 0.1 (29), projected_gravity (3), body_gyro * 0.25 (3), prev_action (29), phase_clock (3)]`
       ZERO `pelvis_z`, ZERO global `x/y/z`, ZERO obstacle coords, ZERO `assist_force`!
     - **Critic obs (training-only privileged value estimation, `102D`)**:
       `[actor_obs (96), pelvis_z_norm (1), base_lin_vel * 0.5 (3), foot_contacts_norm (1), assist_ratio (1)]`.
     - **Wide-range action target around `q_stand_nom`** (NOT locked to a rigid open-loop keyframe):
       `q_target = clip(q_stand_nom + 1.40 * a_ppo, ctrl_low, ctrl_high)`, resolved strictly via
       `joint_name_to_idx` (ZERO hardcoded joint indices!).
  4. **Dynamic `baseline_start_z` Unassisted Early-Stop Guard (`should_abort_standup_ppo_v15`)**:
     Never aborts during Stage 1/2 assistance annealing; checks meaningful unassisted climb ONLY
     during Stage 3 (`F_assist == 0.0 N` and `env_steps_done >= 3,200,000`).
  5. **SHA-256 Verified Checkpoint Save / Load**.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from phase13b_standup_rl import (
    FRICTION_DR_RANGE_13B,
    GRAVITY_VEC,
    STANDUP_HOLD_DURATION_S,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    TORSO_MASS_DR_RANGE_13B,
    StandupDRSample,
    compute_gae_advantages,
    count_foot_floor_contacts,
    quat_rotate_inverse_wxyz,
    sample_physics_dr,
)

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Normal

    _HAS_TORCH = True
except ModuleNotFoundError:  # pragma: no cover - Mac CPU thin control plane
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Normal = None  # type: ignore[assignment]
    _HAS_TORCH = False

FRICTION_DR_RANGE_15B: Tuple[float, float] = FRICTION_DR_RANGE_13B  # (0.35, 1.00)
TORSO_MASS_DR_RANGE_15B: Tuple[float, float] = TORSO_MASS_DR_RANGE_13B  # (0.90, 1.10)

# Standard 50 Hz policy control parameters (decimation=10 * substep_dt=0.002 s => step_dt=0.020 s)
STANDUP_DECIMATION_15B = 10
STANDUP_EPISODE_DURATION_S_15B = 5.0  # 250 steps @ 50 Hz (step_dt=0.020 s)
STANDUP_TRAJ_DURATION_S_15B = 3.5
STANDUP_ACTION_SCALE_15B = 1.40
STANDUP_DEFAULT_PPO_STEPS_15B = 4_000_000

# HoST vertical pull-force assistance annealing schedule
HOST_ASSIST_MAX_FORCE_N_15B = 220.0
HOST_ASSIST_HEIGHT_CUTOFF_M_15B = 0.74
HOST_ASSIST_HEIGHT_SPAN_M_15B = 0.55
HOST_STAGE1_END_FRAC_15B = 0.35
HOST_STAGE2_END_FRAC_15B = 0.72
HOST_STAB_DAMP_GAIN_NM_PER_RADS_15B = 8.0
HOST_STAB_DAMP_MAX_NM_15B = 12.0
HOST_VEL_DAMP_GAIN_N_PER_MPS_15B = 35.0
HOST_VEL_DAMP_THRESH_MPS_15B = 0.35

# Unassisted Stage-3 early-stop guard (never triggers during Stage 1/2 annealing!)
EARLY_STOP_MIN_STEPS_15B = 3_200_000
EARLY_STOP_MIN_DELTA_Z_M_15B = 0.08

# DexPrism privileged-to-causal residual action distillation weights (arXiv:2612.29869)
DEXPRISM_LAMBDA_RES_15B = 1.0
DEXPRISM_LAMBDA_PRIV_15B = 0.10


@dataclass(frozen=True)
class HostStageConfigV15:
    stage: int
    name: str
    w_height: float
    w_upright: float
    w_feet: float
    w_stand_pose: float
    w_crouch_bonus: float
    w_stand_bonus: float
    w_hold_streak: float
    w_smooth: float
    w_torque: float
    w_qvel: float
    w_angvel_upright: float


HOST_CURRICULUM_STAGES_15B: Dict[int, HostStageConfigV15] = {
    1: HostStageConfigV15(
        stage=1,
        name="stage1_host_assist_discover",
        w_height=3.4,
        w_upright=2.6,
        w_feet=0.55,
        w_stand_pose=0.45,
        w_crouch_bonus=1.2,
        w_stand_bonus=2.5,
        w_hold_streak=0.40,
        w_smooth=0.015,
        w_torque=0.8e-5,
        w_qvel=0.002,
        w_angvel_upright=0.02,
    ),
    2: HostStageConfigV15(
        stage=2,
        name="stage2_host_assist_anneal",
        w_height=3.8,
        w_upright=3.0,
        w_feet=0.70,
        w_stand_pose=0.55,
        w_crouch_bonus=1.6,
        w_stand_bonus=4.0,
        w_hold_streak=0.90,
        w_smooth=0.030,
        w_torque=1.5e-5,
        w_qvel=0.004,
        w_angvel_upright=0.04,
    ),
    3: HostStageConfigV15(
        stage=3,
        name="stage3_unassisted_self_standup",
        w_height=4.0,
        w_upright=3.4,
        w_feet=0.75,
        w_stand_pose=0.65,
        w_crouch_bonus=1.2,
        w_stand_bonus=5.5,
        w_hold_streak=1.80,
        w_smooth=0.050,
        w_torque=2.2e-5,
        w_qvel=0.006,
        w_angvel_upright=0.06,
    ),
}


def sha256_file_15b(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def resolve_nominal_stand_pose_v15(
    joint_name_to_idx: Mapping[str, int],
    q_default: Sequence[float],
    joint_limits_low: Sequence[float],
    joint_limits_high: Sequence[float],
    *,
    overrides: Optional[Mapping[str, float]] = None,
    margin_rad: float = 0.02,
) -> np.ndarray:
    """Resolve nominal standing pose `q_stand_nom` strictly via `joint_name_to_idx` (ZERO hardcoded indices!)."""
    n_j = len(joint_name_to_idx)
    if n_j <= 0:
        raise ValueError("joint_name_to_idx must be non-empty")
    idx_values = sorted(int(v) for v in joint_name_to_idx.values())
    if idx_values != list(range(n_j)):
        raise ValueError(f"joint_name_to_idx indices must be contiguous 0..{n_j - 1}, got {idx_values}")

    q_nom = np.asarray(q_default, dtype=np.float32).reshape(n_j).copy()
    lo = np.asarray(joint_limits_low, dtype=np.float32).reshape(n_j)
    hi = np.asarray(joint_limits_high, dtype=np.float32).reshape(n_j)
    if overrides:
        for jname, val in overrides.items():
            if jname in joint_name_to_idx:
                q_nom[int(joint_name_to_idx[jname])] = float(val)
    lo_safe = np.minimum(lo + float(margin_rad), hi)
    hi_safe = np.maximum(hi - float(margin_rad), lo)
    return np.clip(q_nom, lo_safe, hi_safe).astype(np.float32)


def compute_phase_clock_v15(
    ep_step: int,
    step_dt_s: float,
    *,
    traj_duration_s: float = STANDUP_TRAJ_DURATION_S_15B,
) -> float:
    """Compute normalized `[0, 1]` stand-up phase clock strictly from step count and `step_dt_s`."""
    t_s = max(0.0, float(ep_step) * float(step_dt_s))
    return float(np.clip(t_s / max(float(traj_duration_s), 1e-4), 0.0, 1.0))


def compute_wide_joint_target_v15(
    q_stand_nom: np.ndarray,
    action_norm: np.ndarray,
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    action_scale: float = STANDUP_ACTION_SCALE_15B,
) -> np.ndarray:
    """Wide-range PD target around `q_stand_nom`: `clip(q_stand_nom + 1.40 * a_ppo, lo, hi)`.

    Unlike 14B's rigid open-loop phase keyframes, this lets PPO freely coordinate asymmetric
    roll, tuck, arm-push, kneel, and leg-extension maneuvers across the full joint range.
    """
    a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    qs = np.asarray(q_stand_nom, dtype=np.float32)
    lo = np.asarray(joint_limits_low, dtype=np.float32)
    hi = np.asarray(joint_limits_high, dtype=np.float32)
    return np.clip(qs + float(action_scale) * a, lo, hi).astype(np.float32)


def select_host_curriculum_stage_v15(progress_frac: float) -> HostStageConfigV15:
    """Select HoST curriculum stage strictly from training progress fraction in `[0, 1]`."""
    p = float(np.clip(progress_frac, 0.0, 1.0))
    if p < HOST_STAGE1_END_FRAC_15B:
        return HOST_CURRICULUM_STAGES_15B[1]
    if p < HOST_STAGE2_END_FRAC_15B:
        return HOST_CURRICULUM_STAGES_15B[2]
    return HOST_CURRICULUM_STAGES_15B[3]


def compute_host_assist_cap_v15(
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_15B,
    stage1_end: float = HOST_STAGE1_END_FRAC_15B,
    stage2_end: float = HOST_STAGE2_END_FRAC_15B,
    blind_eval: bool = False,
) -> Tuple[float, float, int]:
    """Return `(f_assist_max_n, assist_scale, stage)` for HoST vertical pull-force annealing.

    - Stage 1 (`0..35%` progress): `assist_scale = 1.0`, `f_assist_max_n = 220.0 N`.
    - Stage 2 (`35%..72%` progress): Smooth cosine annealing `220.0 N -> 0.0 N`, further
      modulated downward when `mean_max_pelvis_z_m` climbs above `0.58 m` so G1 sheds
      assistance as soon as its legs/arms can carry body weight.
    - Stage 3 (`>= 72%` progress) or `blind_eval=True`: STRICTLY `0.0 N` (`assist_scale = 0.0`).
    """
    if blind_eval:
        return 0.0, 0.0, 3
    p = float(np.clip(progress_frac, 0.0, 1.0))
    if p >= float(stage2_end):
        return 0.0, 0.0, 3
    if p < float(stage1_end):
        return float(max_assist_n), 1.0, 1

    # Stage 2 cosine annealing from 1.0 -> 0.0
    u = (p - float(stage1_end)) / max(float(stage2_end) - float(stage1_end), 1e-6)
    u = float(np.clip(u, 0.0, 1.0))
    cos_scale = 0.5 * (1.0 + math.cos(math.pi * u))

    # Optional progress modulation when policy is already reaching high pelvis_z
    z_mod = 1.0
    mz = float(mean_max_pelvis_z_m)
    if mz > 0.58:
        z_mod = float(np.clip(1.0 - 0.50 * ((mz - 0.58) / 0.20), 0.35, 1.0))

    scale = float(np.clip(cos_scale * z_mod, 0.0, 1.0))
    return float(max_assist_n) * scale, scale, 2


def compute_host_assist_force_v15(
    pelvis_z_m: float,
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    base_lin_vel_z_mps: float = 0.0,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_15B,
    height_cutoff_m: float = HOST_ASSIST_HEIGHT_CUTOFF_M_15B,
    height_span_m: float = HOST_ASSIST_HEIGHT_SPAN_M_15B,
    blind_eval: bool = False,
) -> float:
    """Compute instantaneous HoST upward torso pull force `F_assist` (Newtons).

    Applied ONLY during training Stages 1-2 when `pelvis_z_m < 0.74 m`:
      `F_assist = F_assist_max(progress, mean_max_z) * clip((0.74 - pelvis_z) / 0.55, 0, 1)`
    with gentle upward velocity damping to avoid catapulting.
    STRICTLY returns `0.0` in Stage 3 (`progress_frac >= 0.72`), when `pelvis_z >= 0.74 m`,
    or whenever `blind_eval=True`.
    """
    if blind_eval:
        return 0.0
    f_cap, _, stage = compute_host_assist_cap_v15(
        progress_frac,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        max_assist_n=max_assist_n,
        blind_eval=False,
    )
    if stage >= 3 or f_cap <= 0.0:
        return 0.0
    pz = float(pelvis_z_m)
    if pz >= float(height_cutoff_m):
        return 0.0
    h_frac = float(np.clip((float(height_cutoff_m) - pz) / max(float(height_span_m), 1e-4), 0.0, 1.0))
    f_z = f_cap * h_frac
    vz = float(base_lin_vel_z_mps)
    if vz > HOST_VEL_DAMP_THRESH_MPS_15B:
        f_z = max(0.0, f_z - HOST_VEL_DAMP_GAIN_N_PER_MPS_15B * (vz - HOST_VEL_DAMP_THRESH_MPS_15B))
    return float(max(0.0, f_z))


def compute_host_assist_wrench_v15(
    pelvis_z_m: float,
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    base_lin_vel_z_mps: float = 0.0,
    ang_vel_world_rad_s: Optional[Sequence[float]] = None,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_15B,
    height_cutoff_m: float = HOST_ASSIST_HEIGHT_CUTOFF_M_15B,
    height_span_m: float = HOST_ASSIST_HEIGHT_SPAN_M_15B,
    blind_eval: bool = False,
) -> Tuple[float, np.ndarray, float, int]:
    """Compute `(f_assist_z, wrench6_world, assist_ratio, stage)` for `data.xfrc_applied[torso_bid]`.

    Includes gentle roll/pitch angular-velocity stabilization damping ONLY while `f_assist_z > 0.0`.
    In Stage 3 (`progress_frac >= 0.72`) and ALL blind evaluation (`blind_eval=True`), returns
    STRICTLY `(0.0, np.zeros(6), 0.0, 3)`.
    """
    zero_w = np.zeros(6, dtype=np.float64)
    if blind_eval:
        return 0.0, zero_w, 0.0, 3

    f_cap, scale, stage = compute_host_assist_cap_v15(
        progress_frac,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        max_assist_n=max_assist_n,
        blind_eval=False,
    )
    if stage >= 3 or f_cap <= 0.0:
        return 0.0, zero_w, 0.0, 3

    f_z = compute_host_assist_force_v15(
        pelvis_z_m,
        progress_frac,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        base_lin_vel_z_mps=base_lin_vel_z_mps,
        max_assist_n=max_assist_n,
        height_cutoff_m=height_cutoff_m,
        height_span_m=height_span_m,
        blind_eval=False,
    )
    if f_z <= 0.0:
        return 0.0, zero_w, 0.0, stage

    wrench = np.zeros(6, dtype=np.float64)
    wrench[2] = float(f_z)
    if ang_vel_world_rad_s is not None:
        w_arr = np.asarray(ang_vel_world_rad_s, dtype=np.float64).reshape(3)
        damp_gain = HOST_STAB_DAMP_GAIN_NM_PER_RADS_15B * scale
        wrench[3] = float(np.clip(-damp_gain * w_arr[0], -HOST_STAB_DAMP_MAX_NM_15B, HOST_STAB_DAMP_MAX_NM_15B))
        wrench[4] = float(np.clip(-damp_gain * w_arr[1], -HOST_STAB_DAMP_MAX_NM_15B, HOST_STAB_DAMP_MAX_NM_15B))

    assist_ratio = float(np.clip(f_z / max(float(max_assist_n), 1.0), 0.0, 1.0))
    return float(f_z), wrench, assist_ratio, stage


def build_actor_standup_obs_v15(
    q: np.ndarray,
    qdot: np.ndarray,
    q_stand_nom: np.ndarray,
    base_quat_wxyz: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    prev_action: np.ndarray,
    phase_clock: float,
) -> np.ndarray:
    """Build strictly non-privileged `(3*N + 9 = 96D)` actor observation (deployed at blind eval).

    ZERO `pelvis_z`, ZERO global `x/y/z`, ZERO obstacle coordinates, ZERO `assist_force`!
    Layout:
      [0 : N]       : clipped (q - q_stand_nom)
      [N : 2N]      : clipped (qdot * 0.1)
      [2N : 2N+3]   : projected_gravity (body frame, from onboard IMU quat)
      [2N+3 : 2N+6] : clipped (body_gyro * 0.25)
      [2N+6 : 3N+6] : clipped prev_action
      [3N+6 : 3N+9] : [phase, sin(pi * phase), cos(pi * phase)]
    """
    q_arr = np.asarray(q, dtype=np.float32).reshape(-1)
    qd_arr = np.asarray(qdot, dtype=np.float32).reshape(-1)
    qs_arr = np.asarray(q_stand_nom, dtype=np.float32).reshape(-1)
    pa_arr = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if not (q_arr.size == qd_arr.size == qs_arr.size == pa_arr.size):
        raise ValueError("Joint array size mismatch in build_actor_standup_obs_v15")
    proj_g = quat_rotate_inverse_wxyz(base_quat_wxyz, GRAVITY_VEC)
    gyro = np.clip(np.asarray(body_gyro_rad_s, dtype=np.float32).reshape(3) * 0.25, -4.0, 4.0)
    ph = float(np.clip(phase_clock, 0.0, 1.0))
    ph_feat = np.array([ph, math.sin(math.pi * ph), math.cos(math.pi * ph)], dtype=np.float32)
    return np.concatenate(
        [
            np.clip(q_arr - qs_arr, -3.5, 3.5),
            np.clip(qd_arr * 0.1, -4.0, 4.0),
            proj_g,
            gyro,
            np.clip(pa_arr, -1.0, 1.0),
            ph_feat,
        ],
        axis=0,
    ).astype(np.float32)


def build_critic_standup_obs_v15(
    actor_obs: np.ndarray,
    pelvis_z_m: float,
    base_lin_vel_mps: Sequence[float],
    foot_contact_count: int,
    assist_force_n: float,
    *,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_15B,
) -> np.ndarray:
    """Build training-only privileged critic observation (`actor_obs_dim + 6 = 102D`).

    NEVER passed to the actor or used during blind evaluation!
    Privileged suffix (6D):
      [0]   : pelvis_z_norm = clip((pelvis_z_m - 0.40) / 0.40, -2.0, 2.0)
      [1:4] : clip(base_lin_vel * 0.5, -4.0, 4.0)
      [4]   : foot_contacts_norm = clip(foot_contact_count / 2.0, 0.0, 1.0)
      [5]   : assist_ratio = clip(assist_force_n / max_assist_n, 0.0, 1.0)
    """
    a_obs = np.asarray(actor_obs, dtype=np.float32).reshape(-1)
    pz_norm = float(np.clip((float(pelvis_z_m) - 0.40) / 0.40, -2.0, 2.0))
    lin_v = np.clip(np.asarray(base_lin_vel_mps, dtype=np.float32).reshape(3) * 0.5, -4.0, 4.0)
    foot_n = float(np.clip(float(foot_contact_count) / 2.0, 0.0, 1.0))
    assist_r = float(np.clip(float(assist_force_n) / max(float(max_assist_n), 1.0), 0.0, 1.0))
    priv = np.array([pz_norm, lin_v[0], lin_v[1], lin_v[2], foot_n, assist_r], dtype=np.float32)
    return np.concatenate([a_obs, priv], axis=0).astype(np.float32)


def compute_standup_step_reward_v15(
    pelvis_z_m: float,
    projected_gravity_z: float,
    foot_contact_count: int,
    q_curr: np.ndarray,
    q_stand_nom: np.ndarray,
    qdot_curr: np.ndarray,
    action: np.ndarray,
    prev_action: np.ndarray,
    torques: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    *,
    baseline_start_z_m: float,
    curriculum_stage: int = 1,
    hold_steps: int = 0,
    required_hold_steps: int = 50,
    target_z_m: float = 0.76,
) -> Dict[str, float]:
    """HoST-inspired dense shaping reward for 50 Hz unassisted full-body stand-up."""
    st_cfg = HOST_CURRICULUM_STAGES_15B.get(int(curriculum_stage), HOST_CURRICULUM_STAGES_15B[1])
    pz = float(pelvis_z_m)
    denom = max(float(target_z_m) - float(baseline_start_z_m), 0.15)
    z_prog = float(np.clip((pz - float(baseline_start_z_m)) / denom, 0.0, 1.15))
    r_height = st_cfg.w_height * z_prog

    # Uprightness: -projected_gravity_z == +1.0 when perfectly upright
    upright = float(np.clip(-float(projected_gravity_z), -1.0, 1.0))
    up_norm = max(0.0, (upright + 0.15) / 1.15)
    r_upright = st_cfg.w_upright * (0.65 * up_norm + 0.35 * (up_norm * up_norm))

    # Planted feet bonus (encourages pushing through feet rather than flailing airborne)
    r_feet = st_cfg.w_feet * min(int(foot_contact_count), 2)

    # Nominal standing posture attraction gated on height >= 0.52 m so floor push-up is unconstrained
    dq_stand = np.asarray(q_curr, dtype=np.float32) - np.asarray(q_stand_nom, dtype=np.float32)
    stand_gate = float(np.clip((pz - 0.45) / 0.27, 0.0, 1.0))
    r_stand_pose = st_cfg.w_stand_pose * stand_gate * math.exp(-1.2 * float(np.mean(dq_stand * dq_stand)))

    is_crouch = (pz >= 0.48) and (upright >= math.cos(math.radians(38.0)))
    is_upright = (pz >= STANDUP_SUCCESS_PELVIS_Z_M) and (
        upright >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG))
    )
    r_crouch_bonus = st_cfg.w_crouch_bonus if is_crouch else 0.0
    r_stand_bonus = st_cfg.w_stand_bonus if is_upright else 0.0
    r_hold = (
        st_cfg.w_hold_streak * min(float(hold_steps) / max(float(required_hold_steps), 1.0), 1.0)
        if is_upright
        else 0.0
    )

    da = np.asarray(action, dtype=np.float32) - np.asarray(prev_action, dtype=np.float32)
    p_smooth = -st_cfg.w_smooth * float(np.mean(da * da))
    p_torque = -st_cfg.w_torque * float(np.mean(np.asarray(torques, dtype=np.float32) ** 2))
    qd_sq = float(np.mean(np.asarray(qdot_curr, dtype=np.float32) ** 2))
    p_qvel = -st_cfg.w_qvel * min(qd_sq, 40.0)
    gyro_sq = float(np.sum(np.asarray(body_gyro_rad_s, dtype=np.float32) ** 2))
    p_angvel = -st_cfg.w_angvel_upright * min(gyro_sq, 25.0) if is_crouch else 0.0

    total = (
        r_height
        + r_upright
        + r_feet
        + r_stand_pose
        + r_crouch_bonus
        + r_stand_bonus
        + r_hold
        + p_smooth
        + p_torque
        + p_qvel
        + p_angvel
    )
    return {
        "total": float(total),
        "r_height": float(r_height),
        "r_upright": float(r_upright),
        "r_feet": float(r_feet),
        "r_stand_pose": float(r_stand_pose),
        "r_crouch_bonus": float(r_crouch_bonus),
        "r_stand_bonus": float(r_stand_bonus),
        "r_hold": float(r_hold),
        "p_smooth": float(p_smooth),
        "p_torque": float(p_torque),
        "p_qvel": float(p_qvel),
        "p_angvel": float(p_angvel),
        "curriculum_stage": float(st_cfg.stage),
    }


def should_abort_standup_ppo_v15(
    env_steps_done: int,
    mean_max_pelvis_z_m: float,
    baseline_start_z_m: float,
    *,
    assist_force_n: float = 0.0,
    curriculum_stage: int = 3,
    check_at_steps: int = EARLY_STOP_MIN_STEPS_15B,
    min_delta_z_m: float = EARLY_STOP_MIN_DELTA_Z_M_15B,
) -> Tuple[bool, str]:
    """Dynamic `baseline_start_z` early-stop guard strictly gated on unassisted Stage 3.

    NEVER aborts during Stage 1/2 HoST pull-force annealing (`curriculum_stage < 3` or
    `assist_force_n > 0.0`). Only checks meaningful unassisted climb once Stage 3 is active
    and `env_steps_done >= check_at_steps` (default `3,200,000` steps).
    """
    steps = int(env_steps_done)
    if int(curriculum_stage) < 3 or float(assist_force_n) > 1e-9:
        return (
            False,
            f"assist_active_no_abort:stage={int(curriculum_stage)},assist_n={float(assist_force_n):.1f}",
        )
    if steps < int(check_at_steps):
        return False, f"before_unassisted_check_window:{steps}<{int(check_at_steps)}"
    delta_z = float(mean_max_pelvis_z_m) - float(baseline_start_z_m)
    if delta_z < float(min_delta_z_m):
        return (
            True,
            f"unassisted_flat_progress:delta_z={delta_z:.4f}m<{float(min_delta_z_m):.4f}m"
            f"(mean_max_z={float(mean_max_pelvis_z_m):.4f}m,baseline_start_z={float(baseline_start_z_m):.4f}m)"
            f"_at_{steps}_steps",
        )
    return (
        False,
        f"ok_unassisted:delta_z={delta_z:.4f}m(mean_max_z={float(mean_max_pelvis_z_m):.4f}m,baseline_start_z={float(baseline_start_z_m):.4f}m)",
    )


if _HAS_TORCH:

    class AsymmetricStandupACV15(nn.Module):
        """Asymmetric Actor-Critic + DexPrism Privileged-to-Causal Residual Adapter (`arXiv:2612.29869`).

        - Actor consumes strictly non-privileged `96D` proprioceptive + phase-clock obs.
        - Critic consumes training-only privileged `102D` obs (`actor_obs + 6D privileged`).
        - During `< 8000` training ONLY, `priv_head(critic_extra_6d)` computes a paired privileged
          action shift `r_act = (mu_priv - base_mu).detach()`, distilling it into the zero-initialized
          lightweight causal residual adapter `causal_res_adapter(actor_h.detach())` (`L_res = ||f_res - r_act||^2`).
        - HARD DEPLOYMENT INVARIANT (`seed >= 8000`): `act_deterministic(actor_obs_96d, device)`
          consumes ONLY `96D` non-privileged proprio+phase (`base_mu + causal_res_adapter(actor_h)`),
          with `priv_head` and `critic_extra_6d` 100% UNUSED/REMOVED at blind eval!
        """

        def __init__(
            self,
            actor_obs_dim: int = 96,
            critic_obs_dim: int = 102,
            act_dim: int = 29,
            hidden: int = 256,
        ) -> None:
            super().__init__()
            self.actor_obs_dim = int(actor_obs_dim)
            self.critic_obs_dim = int(critic_obs_dim)
            self.priv_extra_dim = int(critic_obs_dim) - int(actor_obs_dim)
            if self.priv_extra_dim <= 0:
                raise ValueError(
                    f"critic_obs_dim ({critic_obs_dim}) must exceed actor_obs_dim ({actor_obs_dim})"
                )
            self.act_dim = int(act_dim)
            self.actor_backbone = nn.Sequential(
                nn.Linear(self.actor_obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden // 2),
                nn.ELU(),
            )
            self.base_actor_head = nn.Linear(hidden // 2, self.act_dim)
            # DexPrism zero-initialized causal residual adapter (strictly non-privileged!)
            self.causal_res_adapter = nn.Sequential(
                nn.Linear(hidden // 2, hidden // 4),
                nn.ELU(),
                nn.Linear(hidden // 4, self.act_dim),
            )
            # Training-only privileged residual branch (100% unused during blind eval!)
            self.priv_head = nn.Sequential(
                nn.Linear((hidden // 2) + self.priv_extra_dim, hidden // 2),
                nn.ELU(),
                nn.Linear(hidden // 2, self.act_dim),
            )
            self.log_std = nn.Parameter(torch.full((self.act_dim,), -0.65))
            self.critic_net = nn.Sequential(
                nn.Linear(self.critic_obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden // 2),
                nn.ELU(),
                nn.Linear(hidden // 2, 1),
            )
            nn.init.orthogonal_(self.base_actor_head.weight, gain=0.05)
            nn.init.zeros_(self.base_actor_head.bias)
            # Zero-init final causal residual layer so deployed policy starts strictly at base_mu!
            nn.init.zeros_(self.causal_res_adapter[-1].weight)
            nn.init.zeros_(self.causal_res_adapter[-1].bias)
            nn.init.orthogonal_(self.priv_head[-1].weight, gain=0.05)
            nn.init.zeros_(self.priv_head[-1].bias)
            nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)
            nn.init.zeros_(self.critic_net[-1].bias)

        def forward_actor_components(
            self, actor_obs: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return `(deploy_mu, base_mu, res_mu, actor_h)` strictly from `96D` non-privileged obs."""
            actor_h = self.actor_backbone(actor_obs)
            base_mu = torch.tanh(self.base_actor_head(actor_h))
            res_mu = self.causal_res_adapter(actor_h.detach())
            # LeWM clip-before-execute hygiene: bound deployed mean strictly inside [-1, 1]
            deploy_mu = torch.clamp(base_mu + res_mu, -1.0, 1.0)
            return deploy_mu, base_mu, res_mu, actor_h

        def forward_actor(self, actor_obs: torch.Tensor) -> torch.Tensor:
            deploy_mu, _, _, _ = self.forward_actor_components(actor_obs)
            return deploy_mu

        def forward_critic(self, critic_obs: torch.Tensor) -> torch.Tensor:
            return self.critic_net(critic_obs).squeeze(-1)

        def forward(
            self, actor_obs: torch.Tensor, critic_obs: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            return self.forward_actor(actor_obs), self.forward_critic(critic_obs)

        def forward_dexprism_training(
            self,
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            """Training-only DexPrism paired causal + privileged residual distillation step (`seed < 8000`)."""
            deploy_mu, base_mu, res_mu, actor_h = self.forward_actor_components(actor_obs)
            val = self.forward_critic(critic_obs)
            std = torch.exp(self.log_std.clamp(-2.8, -0.15))

            dist_deploy = Normal(deploy_mu, std)
            logp = dist_deploy.log_prob(action).sum(dim=-1)
            ent = dist_deploy.entropy().sum(dim=-1)

            # Privileged posture-aware residual branch using ONLY training-only actor_h.detach() + critic_extra_6d
            critic_extra = critic_obs[:, self.actor_obs_dim :]
            priv_in = torch.cat([actor_h.detach(), critic_extra], dim=-1)
            priv_delta = 0.35 * torch.tanh(self.priv_head(priv_in))
            mu_priv = torch.clamp(base_mu.detach() + priv_delta, -1.0, 1.0)
            dist_priv = Normal(mu_priv, std.detach())
            logp_priv = dist_priv.log_prob(action).sum(dim=-1)

            # Detached privileged shift supervised into zero-init causal_res_adapter
            r_act = (mu_priv - base_mu).detach()
            l_res = torch.mean((res_mu - r_act) ** 2)
            return {
                "deploy_mu": deploy_mu,
                "base_mu": base_mu,
                "res_mu": res_mu,
                "mu_priv": mu_priv,
                "r_act": r_act,
                "logp": logp,
                "logp_priv": logp_priv,
                "ent": ent,
                "val": val,
                "l_res": l_res,
            }

        def get_action_and_value(
            self,
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mu = self.forward_actor(actor_obs)
            val = self.forward_critic(critic_obs)
            std = torch.exp(self.log_std.clamp(-2.8, -0.15))
            dist = Normal(mu, std)
            if action is None:
                action = dist.sample().clamp(-1.0, 1.0)
            logp = dist.log_prob(action).sum(dim=-1)
            ent = dist.entropy().sum(dim=-1)
            return action, logp, ent, val

        @torch.no_grad()
        def act_deterministic(self, actor_obs_np: np.ndarray, device: torch.device) -> np.ndarray:
            """Blind deployment inference: consumes ONLY `96D` non-privileged obs (ZERO priv_head/critic!)."""
            arr = np.asarray(actor_obs_np, dtype=np.float32).reshape(-1)
            if arr.size != self.actor_obs_dim:
                raise ValueError(
                    f"act_deterministic expects strictly {self.actor_obs_dim}D non-privileged actor_obs, got {arr.size}D"
                )
            t = torch.from_numpy(arr).unsqueeze(0).to(device)
            deploy_mu = self.forward_actor(t)
            return np.clip(deploy_mu.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)


def save_standup_checkpoint_v15(
    actor_critic: Any,
    ckpt_path: Path,
    *,
    meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Save safetensors checkpoint + sidecar SHA-256 metadata for verified resume."""
    from safetensors.torch import save_file as safetensors_save  # type: ignore

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in actor_critic.state_dict().items()}
    safetensors_save(sd, str(ckpt_path))
    sha = sha256_file_15b(ckpt_path)
    info = {
        "ckpt_file": ckpt_path.name,
        "sha256": sha,
        "bytes": int(ckpt_path.stat().st_size),
        **(dict(meta) if meta else {}),
    }
    meta_path = ckpt_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_standup_checkpoint_v15(
    actor_critic: Any,
    ckpt_path: Path,
    *,
    expected_sha256: str = "",
    device: Any = "cpu",
) -> str:
    """Load safetensors checkpoint with strict SHA-256 verification."""
    from safetensors.torch import load_file as safetensors_load  # type: ignore

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stand-up checkpoint not found: {ckpt_path}")
    got_sha = sha256_file_15b(ckpt_path)
    if expected_sha256 and not got_sha.startswith(str(expected_sha256)):
        raise RuntimeError(
            f"Stand-up checkpoint SHA-256 mismatch: got={got_sha}, expected_prefix={expected_sha256}"
        )
    sd = safetensors_load(str(ckpt_path), device="cpu")
    actor_critic.load_state_dict(sd)
    actor_critic.to(device).eval()
    return got_sha


__all__ = [
    "DEXPRISM_LAMBDA_PRIV_15B",
    "DEXPRISM_LAMBDA_RES_15B",
    "EARLY_STOP_MIN_DELTA_Z_M_15B",
    "EARLY_STOP_MIN_STEPS_15B",
    "FRICTION_DR_RANGE_15B",
    "HOST_ASSIST_HEIGHT_CUTOFF_M_15B",
    "HOST_ASSIST_HEIGHT_SPAN_M_15B",
    "HOST_ASSIST_MAX_FORCE_N_15B",
    "HOST_CURRICULUM_STAGES_15B",
    "HOST_STAGE1_END_FRAC_15B",
    "HOST_STAGE2_END_FRAC_15B",
    "HostStageConfigV15",
    "STANDUP_ACTION_SCALE_15B",
    "STANDUP_DECIMATION_15B",
    "STANDUP_DEFAULT_PPO_STEPS_15B",
    "STANDUP_EPISODE_DURATION_S_15B",
    "STANDUP_HOLD_DURATION_S",
    "STANDUP_SUCCESS_PELVIS_Z_M",
    "STANDUP_SUCCESS_TILT_DEG",
    "STANDUP_TRAJ_DURATION_S_15B",
    "StandupDRSample",
    "TORSO_MASS_DR_RANGE_15B",
    "build_actor_standup_obs_v15",
    "build_critic_standup_obs_v15",
    "compute_gae_advantages",
    "compute_host_assist_cap_v15",
    "compute_host_assist_force_v15",
    "compute_host_assist_wrench_v15",
    "compute_phase_clock_v15",
    "compute_standup_step_reward_v15",
    "compute_wide_joint_target_v15",
    "count_foot_floor_contacts",
    "load_standup_checkpoint_v15",
    "resolve_nominal_stand_pose_v15",
    "sample_physics_dr",
    "save_standup_checkpoint_v15",
    "select_host_curriculum_stage_v15",
    "sha256_file_15b",
    "should_abort_standup_ppo_v15",
]
if _HAS_TORCH:
    __all__.append("AsymmetricStandupACV15")
