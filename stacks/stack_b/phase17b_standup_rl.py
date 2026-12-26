#!/usr/bin/env python3
"""Phase 17B 3D-IMU Routed Dual-Expert HoST Stand-Up RL + Two-Stage Biomechanical Keyframe Prior (G1-17).

Pure-additive module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Resolves Phase 16B Bottleneck B1 (single shared MLP supine/prone anti-phase gradient interference that
capped 50/50 blind unassisted stand-up at `supine=0.6711 m`, `prone=0.5018 m`, `0/12` full hold):
  1. **Onboard 3D-IMU Routed Dual-Expert Asymmetric Actor-Critic (`BimodalMoEStandupACV17`)**:
     - Routes strictly on onboard IMU longitudinal projected gravity `gx = proj_g[0]` already inside
       the `96D` non-privileged `actor_obs` (`index = 2 * N = 58` for `N = 29`, ZERO `pelvis_z` /
       world xyz / external posture labels!):
         * `gx < 0.0`  -> **Supine Expert Branch** (`expert_id = 0`)
         * `gx >= 0.0` -> **Prone Expert Branch**  (`expert_id = 1`)
     - Disjoint parameter spaces per posture (`actor_backbone 256->256->128`, `base_actor_head`,
       zero-initialized `causal_res_adapter`, posture-specific `log_std`, and training-only `102D`
       `critic_net + priv_head`).
     - Index-partitioned forward & backward pass guarantees **exact `0.0%` cross-posture gradient
       leakage** (`||grad_prone|| == 0.0` on pure supine batches and `||grad_supine|| == 0.0` on
       pure prone batches), verified both in PyTorch and in `PureNumPyBimodalMoEStandupACV17`.
  2. **Two-Stage Biomechanical Phase-Clock Keyframe Prior (`compute_bimodal_phase_reference_v17`)**:
     - `6.5 s` episode @ `50 Hz` (`decimation=10`, `step_dt=0.020 s`, `ep_max_steps=325`, `horizon=650`):
       `4.5 s` stand-up climb (`tau in [0, 1]`) + `2.0 s` upright hold stabilization (`>= 1.0 s` required).
     - `tau in [0.0, 0.42]` (Tuck / Support-Build Phase): cosine-smooth interpolation into posture-specific
       crouch keyframe `q_tuck_supine` (hip/knee flexion + heel tuck + dorsal arm push) or `q_pike_prone`
       (ventral push-up + hip/knee tuck under torso), resolved 100% via `joint_name_to_idx` (zero hardcoded indices).
     - `tau in (0.42, 1.0]` (Extension & Lock-In Phase): cosine-smooth interpolation from crouch keyframe
       to `q_stand_nom`, shrinking upper exploration `log_std` ceiling for `tau >= 0.72` to prevent toppling.
     - Wide PD target around biomechanical prior: `q_target = clip(q_ref(gx, tau) + 1.35 * a_ppo, lo, hi)`.
  3. **10.0M-Step Balanced HoST Curriculum (`STANDUP_DEFAULT_PPO_STEPS_17B = 10_000_000`)**:
     - `~5.0M` steps per posture expert (doubling effective per-mode capacity vs 16B), with Stage 3
       (`50%..100%` = `5.0M` steps) strictly at `F_assist == 0.0 N`.
     - HARD BLIND INVARIANT: `blind_eval=True` unconditionally returns `0.0 N` and zero wrench, and
       `act_deterministic` consumes strictly `96D` non-privileged `actor_obs`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
from phase16b_standup_rl import (
    BALANCED_SAMPLING_BUCKETS_16B,
    DEXPRISM_LAMBDA_PRIV_16B,
    DEXPRISM_LAMBDA_RES_16B,
    FINAL_EXT_MAX_Z_M_16B,
    FINAL_EXT_MIN_Z_M_16B,
    FINAL_EXT_TARGET_Z_M_16B,
    HOST_ASSIST_HEIGHT_CUTOFF_M_16B,
    HOST_ASSIST_HEIGHT_SPAN_M_16B,
    HOST_ASSIST_MAX_FORCE_N_16B,
    HOST_CURRICULUM_STAGES_16B,
    HOST_STAGE1_END_FORCE_N_16B,
    HOST_STAGE1_END_FRAC_16B,
    POSTURE_BUCKETS_16B,
    UPRIGHT_VEL_DAMP_MIN_Z_M_16B,
    BalancedPostureSnapshotSampler16B,
    HostStageConfigV16,
    build_actor_standup_obs_v16,
    build_critic_standup_obs_v16,
    classify_posture_bucket_imu_16b,
    compute_host_assist_cap_v16,
    compute_host_assist_force_v16,
    compute_host_assist_wrench_v16,
    compute_standup_step_reward_v16,
    resolve_nominal_stand_pose_v16,
    should_abort_standup_ppo_v16,
    summarize_posture_pool_16b,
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

FRICTION_DR_RANGE_17B: Tuple[float, float] = FRICTION_DR_RANGE_13B  # (0.35, 1.00)
TORSO_MASS_DR_RANGE_17B: Tuple[float, float] = TORSO_MASS_DR_RANGE_13B  # (0.90, 1.10)

# 50 Hz policy control with 6.5 s episode (4.5 s climb + 2.0 s stabilize/hold -> 325 steps, horizon 650)
STANDUP_DECIMATION_17B: int = 10
STANDUP_EPISODE_DURATION_S_17B: float = 6.5
STANDUP_TRAJ_DURATION_S_17B: float = 4.5
STANDUP_ACTION_SCALE_17B: float = 1.35
STANDUP_DEFAULT_PPO_STEPS_17B: int = 10_000_000

# Two-stage biomechanical phase-clock transition & hold exploration contraction
PHASE_TUCK_SPLIT_17B: float = 0.42
PHASE_HOLD_STD_SHRINK_TAU_17B: float = 0.72
LOG_STD_MIN_17B: float = -2.80
LOG_STD_MAX_CLIMB_17B: float = -0.15
LOG_STD_MAX_HOLD_17B: float = -0.75

# 10.0M HoST schedule: 0..22% (220->160 N), 22..50% (160->0 N), 50..100% (5.0M pure 0.0 N Stage 3!)
HOST_ASSIST_MAX_FORCE_N_17B: float = HOST_ASSIST_MAX_FORCE_N_16B  # 220.0
HOST_STAGE1_END_FORCE_N_17B: float = HOST_STAGE1_END_FORCE_N_16B  # 160.0
HOST_STAGE1_END_FRAC_17B: float = HOST_STAGE1_END_FRAC_16B  # 0.22
HOST_STAGE2_END_FRAC_17B: float = 0.50

# Unassisted Stage-3 early-stop guard (only after >= 8.0M steps or 80% of budget in pure 0.0 N Stage 3)
EARLY_STOP_MIN_STEPS_17B: int = 8_000_000
EARLY_STOP_MIN_DELTA_Z_M_17B: float = 0.08

DEXPRISM_LAMBDA_RES_17B: float = DEXPRISM_LAMBDA_RES_16B
DEXPRISM_LAMBDA_PRIV_17B: float = DEXPRISM_LAMBDA_PRIV_16B
POSTURE_BUCKETS_17B: Tuple[str, ...] = POSTURE_BUCKETS_16B
BALANCED_SAMPLING_BUCKETS_17B: Tuple[str, str] = BALANCED_SAMPLING_BUCKETS_16B


def sha256_file_17b(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Strict Non-Privileged 3D-IMU Posture Router (ZERO pelvis_z / ZERO world xyz!)
# ---------------------------------------------------------------------------

def actor_obs_joint_count_v17(actor_obs_dim: int) -> int:
    """Infer joint count `N` from non-privileged `actor_obs_dim = 3 * N + 9`."""
    rem = int(actor_obs_dim) - 9
    if rem <= 0 or (rem % 3) != 0:
        raise ValueError(f"Invalid actor_obs_dim={actor_obs_dim}; expected 3*N + 9")
    return rem // 3


def actor_obs_proj_gx_index_v17(actor_obs_dim: int) -> int:
    """Exact index of onboard IMU longitudinal `proj_g[0]` (`gx`) inside `actor_obs` (`2 * N`)."""
    return 2 * actor_obs_joint_count_v17(actor_obs_dim)


def actor_obs_phase_index_v17(actor_obs_dim: int) -> int:
    """Exact index of normalized phase clock `tau in [0, 1]` inside `actor_obs` (`3 * N + 6`)."""
    return 3 * actor_obs_joint_count_v17(actor_obs_dim) + 6


def route_imu_supine_mask_np_v17(actor_obs: np.ndarray) -> np.ndarray:
    """Deterministic non-privileged supine routing mask from `actor_obs` IMU `gx = proj_g[0] < 0.0`.

    Returns boolean array (`True` -> Supine Expert 0, `False` -> Prone Expert 1).
    NEVER reads `pelvis_z`, `critic_obs`, or any external label.
    """
    arr = np.asarray(actor_obs, dtype=np.float32)
    gx_idx = actor_obs_proj_gx_index_v17(int(arr.shape[-1]))
    return np.asarray(arr[..., gx_idx] < 0.0, dtype=bool)


# ---------------------------------------------------------------------------
# Symbolic Two-Stage Biomechanical Keyframe Prior (ZERO Hardcoded Joint Indices!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BimodalStandupKeyframesV17:
    """Posture-specific transition crouch keyframes + nominal stand pose in `joint_name_to_idx` order."""

    q_stand_nom: np.ndarray
    q_tuck_supine: np.ndarray
    q_pike_prone: np.ndarray


# Symbolic joint token -> target radian angle for transitional crouch keyframes (clamped to joint limits)
SUPINE_TUCK_SYMBOLIC_TARGETS_17B: Tuple[Tuple[str, float], ...] = (
    ("left_hip_pitch", -1.35),
    ("right_hip_pitch", -1.35),
    ("left_knee", 2.05),
    ("right_knee", 2.05),
    ("left_ankle_pitch", -0.75),
    ("right_ankle_pitch", -0.75),
    ("waist_pitch", 0.35),
    ("torso_pitch", 0.35),
    ("left_shoulder_pitch", 0.65),
    ("right_shoulder_pitch", 0.65),
    ("left_elbow", 0.85),
    ("right_elbow", 0.85),
)

PRONE_PIKE_SYMBOLIC_TARGETS_17B: Tuple[Tuple[str, float], ...] = (
    ("left_hip_pitch", -1.25),
    ("right_hip_pitch", -1.25),
    ("left_knee", 1.85),
    ("right_knee", 1.85),
    ("left_ankle_pitch", -0.65),
    ("right_ankle_pitch", -0.65),
    ("waist_pitch", 0.25),
    ("torso_pitch", 0.25),
    ("left_shoulder_pitch", -0.85),
    ("right_shoulder_pitch", -0.85),
    ("left_elbow", 1.05),
    ("right_elbow", 1.05),
)


def _apply_symbolic_targets_by_name(
    joint_name_to_idx: Mapping[str, int],
    q_base: np.ndarray,
    lo_safe: np.ndarray,
    hi_safe: np.ndarray,
    symbolic_targets: Sequence[Tuple[str, float]],
) -> np.ndarray:
    """Resolve joint targets strictly via `joint_name_to_idx` string tokens (100% permutation-invariant)."""
    out = np.asarray(q_base, dtype=np.float32).copy()
    for jname, idx in joint_name_to_idx.items():
        jn_low = str(jname).lower()
        i = int(idx)
        for tok, val in symbolic_targets:
            if jn_low == tok or jn_low == f"{tok}_joint" or tok in jn_low:
                out[i] = float(val)
                break
    return np.clip(out, lo_safe, hi_safe).astype(np.float32)


def resolve_bimodal_keyframes_v17(
    joint_name_to_idx: Mapping[str, int],
    q_default: Sequence[float],
    joint_limits_low: Sequence[float],
    joint_limits_high: Sequence[float],
    *,
    stand_overrides: Optional[Mapping[str, float]] = None,
    margin_rad: float = 0.03,
) -> BimodalStandupKeyframesV17:
    """Build `(q_stand_nom, q_tuck_supine, q_pike_prone)` strictly via `joint_name_to_idx`."""
    q_stand = resolve_nominal_stand_pose_v16(
        joint_name_to_idx,
        q_default,
        joint_limits_low,
        joint_limits_high,
        overrides=stand_overrides,
        margin_rad=margin_rad,
    )
    n_j = len(joint_name_to_idx)
    lo = np.asarray(joint_limits_low, dtype=np.float32).reshape(n_j)
    hi = np.asarray(joint_limits_high, dtype=np.float32).reshape(n_j)
    lo_safe = np.minimum(lo + float(margin_rad), hi)
    hi_safe = np.maximum(hi - float(margin_rad), lo)

    q_sup = _apply_symbolic_targets_by_name(
        joint_name_to_idx, q_stand, lo_safe, hi_safe, SUPINE_TUCK_SYMBOLIC_TARGETS_17B
    )
    q_pro = _apply_symbolic_targets_by_name(
        joint_name_to_idx, q_stand, lo_safe, hi_safe, PRONE_PIKE_SYMBOLIC_TARGETS_17B
    )
    return BimodalStandupKeyframesV17(
        q_stand_nom=q_stand,
        q_tuck_supine=q_sup,
        q_pike_prone=q_pro,
    )


def compute_phase_clock_v17(
    ep_step: int,
    step_dt_s: float,
    *,
    traj_duration_s: float = STANDUP_TRAJ_DURATION_S_17B,
) -> float:
    """Normalized `[0, 1]` stand-up phase clock (`4.5 s` climb + `2.0 s` hold @ `tau = 1.0`)."""
    t_s = max(0.0, float(ep_step) * float(step_dt_s))
    return float(np.clip(t_s / max(float(traj_duration_s), 1e-4), 0.0, 1.0))


def compute_bimodal_phase_reference_v17(
    keyframes: BimodalStandupKeyframesV17,
    *,
    imu_proj_gx: float,
    phase_clock: float,
    tuck_split: float = PHASE_TUCK_SPLIT_17B,
) -> np.ndarray:
    """Compute smooth C1 two-stage biomechanical reference `q_ref(imu_mode, tau)`.

    - Routes strictly on onboard IMU `imu_proj_gx < 0.0` (supine `q_tuck_supine`) vs `>= 0.0` (prone `q_pike_prone`).
    - Stage A (`tau in [0.0, 0.42]`): cosine ramp from `0.5 * (q_stand_nom + q_key)` into full crouch `q_key`.
    - Stage B (`tau in (0.42, 1.0]`): cosine ramp from `q_key` into upright `q_stand_nom` (locked at `q_stand_nom`
      throughout the `[4.5 s, 6.5 s]` hold window where `tau == 1.0`).
    """
    tau = float(np.clip(phase_clock, 0.0, 1.0))
    split = float(np.clip(tuck_split, 0.10, 0.85))
    q_nom = keyframes.q_stand_nom
    q_key = keyframes.q_tuck_supine if float(imu_proj_gx) < 0.0 else keyframes.q_pike_prone

    if tau <= split:
        u1 = tau / max(split, 1e-6)
        alpha1 = 0.5 * (1.0 - math.cos(math.pi * u1))
        q_start = 0.5 * (q_nom + q_key)
        return ((1.0 - alpha1) * q_start + alpha1 * q_key).astype(np.float32)

    u2 = (tau - split) / max(1.0 - split, 1e-6)
    alpha2 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, u2)))
    return ((1.0 - alpha2) * q_key + alpha2 * q_nom).astype(np.float32)


def compute_bimodal_joint_target_v17(
    keyframes: BimodalStandupKeyframesV17,
    action_norm: np.ndarray,
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    imu_proj_gx: float,
    phase_clock: float,
    action_scale: float = STANDUP_ACTION_SCALE_17B,
) -> np.ndarray:
    """Map normalized PPO action onto biomechanical prior: `clip(q_ref(gx, tau) + 1.35 * a_ppo, lo, hi)`."""
    q_ref = compute_bimodal_phase_reference_v17(
        keyframes, imu_proj_gx=float(imu_proj_gx), phase_clock=float(phase_clock)
    )
    a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    lo = np.asarray(joint_limits_low, dtype=np.float32)
    hi = np.asarray(joint_limits_high, dtype=np.float32)
    return np.clip(q_ref + float(action_scale) * a, lo, hi).astype(np.float32)


def compute_phase_log_std_upper_v17(phase_clock: float) -> float:
    """Shrink exploration `log_std` ceiling smoothly when `tau >= 0.72` to suppress standing overshoot."""
    tau = float(np.clip(phase_clock, 0.0, 1.0))
    if tau < PHASE_HOLD_STD_SHRINK_TAU_17B:
        return LOG_STD_MAX_CLIMB_17B
    u = (tau - PHASE_HOLD_STD_SHRINK_TAU_17B) / max(1.0 - PHASE_HOLD_STD_SHRINK_TAU_17B, 1e-6)
    alpha = 0.5 * (1.0 - math.cos(math.pi * min(1.0, u)))
    return float(LOG_STD_MAX_CLIMB_17B + alpha * (LOG_STD_MAX_HOLD_17B - LOG_STD_MAX_CLIMB_17B))


# ---------------------------------------------------------------------------
# Phase 17B HoST 10.0M-Step Schedule Helpers (Stage 3 = 50%..100% = 5.0M @ 0.0 N)
# ---------------------------------------------------------------------------

def compute_host_assist_cap_v17(
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_17B,
    stage1_end_force_n: float = HOST_STAGE1_END_FORCE_N_17B,
    stage1_end: float = HOST_STAGE1_END_FRAC_17B,
    stage2_end: float = HOST_STAGE2_END_FRAC_17B,
    blind_eval: bool = False,
) -> Tuple[float, float, int]:
    """Return `(f_assist_max_n, assist_scale, stage)` with Stage 3 (`>= 50%`) strictly `0.0 N`."""
    return compute_host_assist_cap_v16(
        progress_frac,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        max_assist_n=max_assist_n,
        stage1_end_force_n=stage1_end_force_n,
        stage1_end=stage1_end,
        stage2_end=stage2_end,
        blind_eval=blind_eval,
    )


def compute_host_assist_wrench_v17(
    pelvis_z_m: float,
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    base_lin_vel_z_mps: float = 0.0,
    ang_vel_world_rad_s: Optional[Sequence[float]] = None,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_17B,
    height_cutoff_m: float = HOST_ASSIST_HEIGHT_CUTOFF_M_16B,
    height_span_m: float = HOST_ASSIST_HEIGHT_SPAN_M_16B,
    blind_eval: bool = False,
) -> Tuple[float, np.ndarray, float, int]:
    """Compute `(f_assist_z, wrench6_world, assist_ratio, stage)` for 10.0M-step HoST schedule.

    In Stage 3 (`progress_frac >= 0.50`) and ALL blind evaluation (`blind_eval=True`), returns
    STRICTLY `(0.0, np.zeros(6), 0.0, 3)`.
    """
    zero_w = np.zeros(6, dtype=np.float64)
    if blind_eval:
        return 0.0, zero_w, 0.0, 3
    f_cap, _, stage = compute_host_assist_cap_v17(
        progress_frac,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        max_assist_n=max_assist_n,
        blind_eval=False,
    )
    if stage >= 3 or f_cap <= 0.0:
        return 0.0, zero_w, 0.0, 3
    # Remap progress fraction onto 16B helper's [0..0.48] stage2 boundary cleanly
    mapped_p = float(progress_frac) * (0.48 / HOST_STAGE2_END_FRAC_17B)
    return compute_host_assist_wrench_v16(
        pelvis_z_m,
        mapped_p,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        base_lin_vel_z_mps=base_lin_vel_z_mps,
        ang_vel_world_rad_s=ang_vel_world_rad_s,
        max_assist_n=max_assist_n,
        height_cutoff_m=height_cutoff_m,
        height_span_m=height_span_m,
        blind_eval=False,
    )


def build_actor_standup_obs_v17(
    q: np.ndarray,
    qdot: np.ndarray,
    q_stand_nom: np.ndarray,
    base_quat_wxyz: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    prev_action: np.ndarray,
    phase_clock: float,
) -> np.ndarray:
    """Build strictly non-privileged `(3*N + 9 = 96D)` actor observation (ZERO pelvis_z/global xyz/assist)."""
    return build_actor_standup_obs_v16(
        q, qdot, q_stand_nom, base_quat_wxyz, body_gyro_rad_s, prev_action, phase_clock
    )


def build_critic_standup_obs_v17(
    actor_obs: np.ndarray,
    pelvis_z_m: float,
    base_lin_vel_mps: Sequence[float],
    foot_contact_count: int,
    assist_force_n: float,
    *,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_17B,
) -> np.ndarray:
    """Build training-only privileged critic observation (`actor_obs_dim + 6 = 102D`)."""
    return build_critic_standup_obs_v16(
        actor_obs,
        pelvis_z_m,
        base_lin_vel_mps,
        foot_contact_count,
        assist_force_n,
        max_assist_n=max_assist_n,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Mirror of Dual-Expert HoST AC (Zero-Torch Mac CPU Gradient Tests!)
# ---------------------------------------------------------------------------

class _PureNumPySinglePostureExpert17B:
    """Single posture expert branch (`supine` or `prone`) with analytic backprop for Mac CPU verification."""

    def __init__(self, actor_obs_dim: int, critic_obs_dim: int, act_dim: int, hidden: int, seed: int) -> None:
        rng = np.random.default_rng(int(seed))
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        h2 = max(16, hidden // 2)
        h4 = max(8, hidden // 4)

        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(self.actor_obs_dim), size=(self.actor_obs_dim, h2)).astype(np.float64)
        self.b1 = np.zeros(h2, dtype=np.float64)
        self.W_base = rng.normal(0.0, 0.05 / math.sqrt(h2), size=(h2, self.act_dim)).astype(np.float64)
        self.b_base = np.zeros(self.act_dim, dtype=np.float64)
        self.W_res1 = rng.normal(0.0, 1.0 / math.sqrt(h2), size=(h2, h4)).astype(np.float64)
        self.b_res1 = np.zeros(h4, dtype=np.float64)
        # Strict zero-init causal residual head
        self.W_res2 = np.zeros((h4, self.act_dim), dtype=np.float64)
        self.b_res2 = np.zeros(self.act_dim, dtype=np.float64)
        self.log_std = np.full(self.act_dim, -0.65, dtype=np.float64)

        self.W_v1 = rng.normal(0.0, 1.0 / math.sqrt(self.critic_obs_dim), size=(self.critic_obs_dim, h2)).astype(
            np.float64
        )
        self.b_v1 = np.zeros(h2, dtype=np.float64)
        self.W_v2 = rng.normal(0.0, 0.1 / math.sqrt(h2), size=(h2, 1)).astype(np.float64)
        self.b_v2 = np.zeros(1, dtype=np.float64)

    def zero_grads_dict(self) -> Dict[str, np.ndarray]:
        return {
            "W1": np.zeros_like(self.W1),
            "b1": np.zeros_like(self.b1),
            "W_base": np.zeros_like(self.W_base),
            "b_base": np.zeros_like(self.b_base),
            "W_res1": np.zeros_like(self.W_res1),
            "b_res1": np.zeros_like(self.b_res1),
            "W_res2": np.zeros_like(self.W_res2),
            "b_res2": np.zeros_like(self.b_res2),
            "log_std": np.zeros_like(self.log_std),
            "W_v1": np.zeros_like(self.W_v1),
            "b_v1": np.zeros_like(self.b_v1),
            "W_v2": np.zeros_like(self.W_v2),
            "b_v2": np.zeros_like(self.b_v2),
        }

    def forward_actor(self, a_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(a_obs, dtype=np.float64)
        z1 = x @ self.W1 + self.b1[None, :]
        h = np.tanh(z1)
        z_base = h @ self.W_base + self.b_base[None, :]
        base_mu = np.tanh(z_base)
        h_res = np.tanh(h @ self.W_res1 + self.b_res1[None, :])
        res_mu = h_res @ self.W_res2 + self.b_res2[None, :]
        deploy_mu = np.clip(base_mu + res_mu, -1.0, 1.0)
        return deploy_mu, base_mu, res_mu, h

    def forward_critic(self, c_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c = np.asarray(c_obs, dtype=np.float64)
        hv = np.tanh(c @ self.W_v1 + self.b_v1[None, :])
        val = (hv @ self.W_v2 + self.b_v2[None, :]).squeeze(-1)
        return val, hv

    def loss_and_analytic_grads(
        self,
        a_obs: np.ndarray,
        c_obs: np.ndarray,
        act_target: np.ndarray,
        ret_target: np.ndarray,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute exact analytic gradients of MSE surrogate + critic loss on this expert's subset."""
        n = int(a_obs.shape[0])
        if n == 0:
            return 0.0, self.zero_grads_dict()
        x = np.asarray(a_obs, dtype=np.float64)
        c = np.asarray(c_obs, dtype=np.float64)
        y_a = np.asarray(act_target, dtype=np.float64)
        y_v = np.asarray(ret_target, dtype=np.float64).reshape(-1)

        z1 = x @ self.W1 + self.b1[None, :]
        h = np.tanh(z1)
        z_base = h @ self.W_base + self.b_base[None, :]
        base_mu = np.tanh(z_base)

        # Detached h into causal_res_adapter (matching DexPrism stop-grad)
        h_det = h.copy()
        z_res1 = h_det @ self.W_res1 + self.b_res1[None, :]
        h_res = np.tanh(z_res1)
        res_mu = h_res @ self.W_res2 + self.b_res2[None, :]
        mu = base_mu + res_mu

        std = np.exp(np.clip(self.log_std, LOG_STD_MIN_17B, LOG_STD_MAX_CLIMB_17B))
        var = std * std
        diff_a = mu - y_a
        nll = 0.5 * np.mean(np.sum((diff_a * diff_a) / var[None, :] + 2.0 * np.log(std)[None, :], axis=-1))

        d_mu = diff_a / (float(n) * var[None, :])
        d_z_base = d_mu * (1.0 - base_mu * base_mu)
        g_W_base = h.T @ d_z_base
        g_b_base = np.sum(d_z_base, axis=0)
        d_h = d_z_base @ self.W_base.T
        d_z1 = d_h * (1.0 - h * h)
        g_W1 = x.T @ d_z1
        g_b1 = np.sum(d_z1, axis=0)

        g_W_res2 = h_res.T @ d_mu
        g_b_res2 = np.sum(d_mu, axis=0)
        d_h_res = d_mu @ self.W_res2.T
        d_z_res1 = d_h_res * (1.0 - h_res * h_res)
        g_W_res1 = h_det.T @ d_z_res1
        g_b_res1 = np.sum(d_z_res1, axis=0)

        g_log_std = np.mean(1.0 - (diff_a * diff_a) / var[None, :], axis=0)

        hv = np.tanh(c @ self.W_v1 + self.b_v1[None, :])
        val = (hv @ self.W_v2 + self.b_v2[None, :]).reshape(-1)
        diff_v = val - y_v
        v_loss = 0.5 * float(np.mean(diff_v * diff_v))
        d_val = (diff_v / float(n))[:, None]
        g_W_v2 = hv.T @ d_val
        g_b_v2 = np.sum(d_val, axis=0)
        d_hv = d_val @ self.W_v2.T
        d_zv1 = d_hv * (1.0 - hv * hv)
        g_W_v1 = c.T @ d_zv1
        g_b_v1 = np.sum(d_zv1, axis=0)

        grads = {
            "W1": g_W1,
            "b1": g_b1,
            "W_base": g_W_base,
            "b_base": g_b_base,
            "W_res1": g_W_res1,
            "b_res1": g_b_res1,
            "W_res2": g_W_res2,
            "b_res2": g_b_res2,
            "log_std": g_log_std,
            "W_v1": g_W_v1,
            "b_v1": g_b_v1,
            "W_v2": g_W_v2,
            "b_v2": g_b_v2,
        }
        return float(nll + v_loss), grads


class PureNumPyBimodalMoEStandupACV17:
    """Pure-NumPy mirror of `BimodalMoEStandupACV17` proving 0.0% cross-posture gradient leakage on Mac CPU."""

    def __init__(
        self,
        actor_obs_dim: int = 96,
        critic_obs_dim: int = 102,
        act_dim: int = 29,
        hidden: int = 128,
        seed: int = 1701,
    ) -> None:
        if int(critic_obs_dim) <= int(actor_obs_dim):
            raise ValueError("critic_obs_dim must exceed actor_obs_dim")
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.act_dim = int(act_dim)
        self.gx_idx = actor_obs_proj_gx_index_v17(self.actor_obs_dim)
        self.phase_idx = actor_obs_phase_index_v17(self.actor_obs_dim)
        self.supine_expert = _PureNumPySinglePostureExpert17B(
            self.actor_obs_dim, self.critic_obs_dim, self.act_dim, hidden, seed=seed
        )
        self.prone_expert = _PureNumPySinglePostureExpert17B(
            self.actor_obs_dim, self.critic_obs_dim, self.act_dim, hidden, seed=seed + 97
        )

    def act_deterministic(self, actor_obs_np: np.ndarray, device: Any = None) -> np.ndarray:
        """Strictly 96D non-privileged deployment inference routed purely via onboard IMU `gx`."""
        arr = np.asarray(actor_obs_np, dtype=np.float32).reshape(-1)
        if arr.size != self.actor_obs_dim:
            raise ValueError(
                f"act_deterministic expects strictly {self.actor_obs_dim}D non-privileged actor_obs, got {arr.size}D"
            )
        expert = self.supine_expert if float(arr[self.gx_idx]) < 0.0 else self.prone_expert
        deploy_mu, _, _, _ = expert.forward_actor(arr[None, :])
        return np.clip(deploy_mu[0].astype(np.float32), -1.0, 1.0)

    def compute_routed_loss_and_grads(
        self,
        actor_obs: np.ndarray,
        critic_obs: np.ndarray,
        act_target: np.ndarray,
        ret_target: np.ndarray,
    ) -> Dict[str, Any]:
        """Index-partitioned forward & backward pass returning exact per-expert gradient norms."""
        a_obs = np.asarray(actor_obs, dtype=np.float64)
        c_obs = np.asarray(critic_obs, dtype=np.float64)
        acts = np.asarray(act_target, dtype=np.float64)
        rets = np.asarray(ret_target, dtype=np.float64).reshape(-1)
        if a_obs.ndim != 2 or a_obs.shape[1] != self.actor_obs_dim:
            raise ValueError(f"Expected (B, {self.actor_obs_dim}) actor_obs, got {a_obs.shape}")

        sup_mask = route_imu_supine_mask_np_v17(a_obs)
        pro_mask = ~sup_mask
        n_tot = max(1, int(a_obs.shape[0]))
        n_sup = int(np.sum(sup_mask))
        n_pro = int(np.sum(pro_mask))

        if n_sup > 0:
            loss_sup, grads_sup = self.supine_expert.loss_and_analytic_grads(
                a_obs[sup_mask], c_obs[sup_mask], acts[sup_mask], rets[sup_mask]
            )
            w_sup = float(n_sup) / float(n_tot)
            grads_sup = {k: v * w_sup for k, v in grads_sup.items()}
        else:
            loss_sup = 0.0
            grads_sup = self.supine_expert.zero_grads_dict()
            w_sup = 0.0

        if n_pro > 0:
            loss_pro, grads_pro = self.prone_expert.loss_and_analytic_grads(
                a_obs[pro_mask], c_obs[pro_mask], acts[pro_mask], rets[pro_mask]
            )
            w_pro = float(n_pro) / float(n_tot)
            grads_pro = {k: v * w_pro for k, v in grads_pro.items()}
        else:
            loss_pro = 0.0
            grads_pro = self.prone_expert.zero_grads_dict()
            w_pro = 0.0

        sup_grad_norm = float(math.sqrt(sum(float(np.sum(g * g)) for g in grads_sup.values())))
        pro_grad_norm = float(math.sqrt(sum(float(np.sum(g * g)) for g in grads_pro.values())))
        return {
            "total_loss": float(w_sup * loss_sup + w_pro * loss_pro),
            "supine_count": n_sup,
            "prone_count": n_pro,
            "supine_grad_norm": sup_grad_norm,
            "prone_grad_norm": pro_grad_norm,
            "supine_grads": grads_sup,
            "prone_grads": grads_pro,
        }


# ---------------------------------------------------------------------------
# PyTorch Dual-Expert HoST + DexPrism Network (`BimodalMoEStandupACV17`)
# ---------------------------------------------------------------------------

if _HAS_TORCH:

    class _SinglePostureStandupExpertV17(nn.Module):
        """Independent posture expert branch (`256->256->128` actor + DexPrism residual + `102D` critic)."""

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
            self.act_dim = int(act_dim)
            self.phase_idx = actor_obs_phase_index_v17(self.actor_obs_dim)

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
            self.causal_res_adapter = nn.Sequential(
                nn.Linear(hidden // 2, hidden // 4),
                nn.ELU(),
                nn.Linear(hidden // 4, self.act_dim),
            )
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
            nn.init.zeros_(self.causal_res_adapter[-1].weight)
            nn.init.zeros_(self.causal_res_adapter[-1].bias)
            nn.init.orthogonal_(self.priv_head[-1].weight, gain=0.05)
            nn.init.zeros_(self.priv_head[-1].bias)
            nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)
            nn.init.zeros_(self.critic_net[-1].bias)

        def _effective_std(self, actor_obs: torch.Tensor) -> torch.Tensor:
            tau = torch.clamp(actor_obs[:, self.phase_idx], 0.0, 1.0)
            u = torch.clamp(
                (tau - PHASE_HOLD_STD_SHRINK_TAU_17B) / max(1.0 - PHASE_HOLD_STD_SHRINK_TAU_17B, 1e-6),
                0.0,
                1.0,
            )
            alpha = 0.5 * (1.0 - torch.cos(math.pi * u))
            hi_bound = (
                LOG_STD_MAX_CLIMB_17B + alpha * (LOG_STD_MAX_HOLD_17B - LOG_STD_MAX_CLIMB_17B)
            ).unsqueeze(-1)
            ls = torch.minimum(self.log_std.clamp(min=LOG_STD_MIN_17B).unsqueeze(0).expand(actor_obs.shape[0], -1), hi_bound)
            return torch.exp(ls)

        def forward_actor_components(
            self, actor_obs: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            actor_h = self.actor_backbone(actor_obs)
            base_mu = torch.tanh(self.base_actor_head(actor_h))
            res_mu = self.causal_res_adapter(actor_h.detach())
            deploy_mu = torch.clamp(base_mu + res_mu, -1.0, 1.0)
            return deploy_mu, base_mu, res_mu, actor_h

        def forward_actor(self, actor_obs: torch.Tensor) -> torch.Tensor:
            deploy_mu, _, _, _ = self.forward_actor_components(actor_obs)
            return deploy_mu

        def forward_critic(self, critic_obs: torch.Tensor) -> torch.Tensor:
            return self.critic_net(critic_obs).squeeze(-1)

        def forward_dexprism_subset(
            self,
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            deploy_mu, base_mu, res_mu, actor_h = self.forward_actor_components(actor_obs)
            val = self.forward_critic(critic_obs)
            std = self._effective_std(actor_obs)

            dist_deploy = Normal(deploy_mu, std)
            logp = dist_deploy.log_prob(action).sum(dim=-1)
            ent = dist_deploy.entropy().sum(dim=-1)

            critic_extra = critic_obs[:, self.actor_obs_dim :]
            priv_in = torch.cat([actor_h.detach(), critic_extra], dim=-1)
            priv_delta = 0.35 * torch.tanh(self.priv_head(priv_in))
            mu_priv = torch.clamp(base_mu.detach() + priv_delta, -1.0, 1.0)
            dist_priv = Normal(mu_priv, std.detach())
            logp_priv = dist_priv.log_prob(action).sum(dim=-1)

            r_act = (mu_priv - base_mu).detach()
            l_res_per_row = torch.mean((res_mu - r_act) ** 2, dim=-1)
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
                "l_res_per_row": l_res_per_row,
            }

        def get_action_and_value_subset(
            self,
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mu = self.forward_actor(actor_obs)
            val = self.forward_critic(critic_obs)
            std = self._effective_std(actor_obs)
            dist = Normal(mu, std)
            if action is None:
                action = dist.sample().clamp(-1.0, 1.0)
            logp = dist.log_prob(action).sum(dim=-1)
            ent = dist.entropy().sum(dim=-1)
            return action, logp, ent, val

    class BimodalMoEStandupACV17(nn.Module):
        """3D-IMU Routed Dual-Expert Asymmetric Actor-Critic (`0.0%` cross-posture gradient interference).

        Hard Deployment & Gradient Invariants:
          - Routing uses ONLY `gx = actor_obs[:, 2*N]` (`gx < 0.0` -> `supine_expert`, `gx >= 0.0` -> `prone_expert`).
          - Index-partitioned execution invokes ONLY active expert(s), so inactive expert parameters are
            completely absent from the autograd graph (`grad is None` or `0.0`, exact `0.0` norm!).
          - `act_deterministic` consumes strictly `96D` non-privileged `actor_obs` and NEVER touches
            `priv_head` or `critic_net`.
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
            self.gx_idx = actor_obs_proj_gx_index_v17(self.actor_obs_dim)

            self.supine_expert = _SinglePostureStandupExpertV17(
                actor_obs_dim=self.actor_obs_dim,
                critic_obs_dim=self.critic_obs_dim,
                act_dim=self.act_dim,
                hidden=hidden,
            )
            self.prone_expert = _SinglePostureStandupExpertV17(
                actor_obs_dim=self.actor_obs_dim,
                critic_obs_dim=self.critic_obs_dim,
                act_dim=self.act_dim,
                hidden=hidden,
            )

        def route_supine_mask(self, actor_obs: torch.Tensor) -> torch.Tensor:
            """Return boolean tensor (`True` for supine `gx < 0.0`, `False` for prone `gx >= 0.0`)."""
            return actor_obs[:, self.gx_idx] < 0.0

        def forward_actor(self, actor_obs: torch.Tensor) -> torch.Tensor:
            bsz = int(actor_obs.shape[0])
            out = torch.empty((bsz, self.act_dim), dtype=actor_obs.dtype, device=actor_obs.device)
            sup_mask = self.route_supine_mask(actor_obs)
            sup_idx = torch.nonzero(sup_mask, as_tuple=False).squeeze(-1)
            pro_idx = torch.nonzero(~sup_mask, as_tuple=False).squeeze(-1)
            if sup_idx.numel() > 0:
                out[sup_idx] = self.supine_expert.forward_actor(actor_obs[sup_idx])
            if pro_idx.numel() > 0:
                out[pro_idx] = self.prone_expert.forward_actor(actor_obs[pro_idx])
            return out

        def forward_critic(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
            bsz = int(critic_obs.shape[0])
            out = torch.empty((bsz,), dtype=critic_obs.dtype, device=critic_obs.device)
            sup_mask = self.route_supine_mask(actor_obs)
            sup_idx = torch.nonzero(sup_mask, as_tuple=False).squeeze(-1)
            pro_idx = torch.nonzero(~sup_mask, as_tuple=False).squeeze(-1)
            if sup_idx.numel() > 0:
                out[sup_idx] = self.supine_expert.forward_critic(critic_obs[sup_idx])
            if pro_idx.numel() > 0:
                out[pro_idx] = self.prone_expert.forward_critic(critic_obs[pro_idx])
            return out

        def forward_dexprism_training(
            self,
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            """Index-partitioned training pass guaranteeing 0.0% gradient flow into unrouted expert."""
            bsz = int(actor_obs.shape[0])
            dev = actor_obs.device
            dt = actor_obs.dtype

            deploy_mu = torch.empty((bsz, self.act_dim), dtype=dt, device=dev)
            base_mu = torch.empty((bsz, self.act_dim), dtype=dt, device=dev)
            res_mu = torch.empty((bsz, self.act_dim), dtype=dt, device=dev)
            mu_priv = torch.empty((bsz, self.act_dim), dtype=dt, device=dev)
            r_act = torch.empty((bsz, self.act_dim), dtype=dt, device=dev)
            logp = torch.empty((bsz,), dtype=dt, device=dev)
            logp_priv = torch.empty((bsz,), dtype=dt, device=dev)
            ent = torch.empty((bsz,), dtype=dt, device=dev)
            val = torch.empty((bsz,), dtype=dt, device=dev)
            l_res_rows = torch.empty((bsz,), dtype=dt, device=dev)

            sup_mask = self.route_supine_mask(actor_obs)
            sup_idx = torch.nonzero(sup_mask, as_tuple=False).squeeze(-1)
            pro_idx = torch.nonzero(~sup_mask, as_tuple=False).squeeze(-1)

            if sup_idx.numel() > 0:
                s_out = self.supine_expert.forward_dexprism_subset(
                    actor_obs[sup_idx], critic_obs[sup_idx], action[sup_idx]
                )
                deploy_mu[sup_idx] = s_out["deploy_mu"]
                base_mu[sup_idx] = s_out["base_mu"]
                res_mu[sup_idx] = s_out["res_mu"]
                mu_priv[sup_idx] = s_out["mu_priv"]
                r_act[sup_idx] = s_out["r_act"]
                logp[sup_idx] = s_out["logp"]
                logp_priv[sup_idx] = s_out["logp_priv"]
                ent[sup_idx] = s_out["ent"]
                val[sup_idx] = s_out["val"]
                l_res_rows[sup_idx] = s_out["l_res_per_row"]

            if pro_idx.numel() > 0:
                p_out = self.prone_expert.forward_dexprism_subset(
                    actor_obs[pro_idx], critic_obs[pro_idx], action[pro_idx]
                )
                deploy_mu[pro_idx] = p_out["deploy_mu"]
                base_mu[pro_idx] = p_out["base_mu"]
                res_mu[pro_idx] = p_out["res_mu"]
                mu_priv[pro_idx] = p_out["mu_priv"]
                r_act[pro_idx] = p_out["r_act"]
                logp[pro_idx] = p_out["logp"]
                logp_priv[pro_idx] = p_out["logp_priv"]
                ent[pro_idx] = p_out["ent"]
                val[pro_idx] = p_out["val"]
                l_res_rows[pro_idx] = p_out["l_res_per_row"]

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
                "l_res": torch.mean(l_res_rows),
                "supine_count": sup_idx.numel(),
                "prone_count": pro_idx.numel(),
            }

        def get_action_and_value(
            self,
            actor_obs: torch.Tensor,
            critic_obs: torch.Tensor,
            action: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz = int(actor_obs.shape[0])
            dev = actor_obs.device
            dt = actor_obs.dtype
            act_out = torch.empty((bsz, self.act_dim), dtype=dt, device=dev)
            lp_out = torch.empty((bsz,), dtype=dt, device=dev)
            ent_out = torch.empty((bsz,), dtype=dt, device=dev)
            val_out = torch.empty((bsz,), dtype=dt, device=dev)

            sup_mask = self.route_supine_mask(actor_obs)
            sup_idx = torch.nonzero(sup_mask, as_tuple=False).squeeze(-1)
            pro_idx = torch.nonzero(~sup_mask, as_tuple=False).squeeze(-1)

            if sup_idx.numel() > 0:
                a_s, lp_s, e_s, v_s = self.supine_expert.get_action_and_value_subset(
                    actor_obs[sup_idx],
                    critic_obs[sup_idx],
                    None if action is None else action[sup_idx],
                )
                act_out[sup_idx] = a_s
                lp_out[sup_idx] = lp_s
                ent_out[sup_idx] = e_s
                val_out[sup_idx] = v_s

            if pro_idx.numel() > 0:
                a_p, lp_p, e_p, v_p = self.prone_expert.get_action_and_value_subset(
                    actor_obs[pro_idx],
                    critic_obs[pro_idx],
                    None if action is None else action[pro_idx],
                )
                act_out[pro_idx] = a_p
                lp_out[pro_idx] = lp_p
                ent_out[pro_idx] = e_p
                val_out[pro_idx] = v_p

            return act_out, lp_out, ent_out, val_out

        @torch.no_grad()
        def act_deterministic(self, actor_obs_np: np.ndarray, device: torch.device) -> np.ndarray:
            """Blind deployment inference: strictly `96D` non-privileged obs (ZERO priv_head/critic!)."""
            arr = np.asarray(actor_obs_np, dtype=np.float32).reshape(-1)
            if arr.size != self.actor_obs_dim:
                raise ValueError(
                    f"act_deterministic expects strictly {self.actor_obs_dim}D non-privileged actor_obs, got {arr.size}D"
                )
            t = torch.from_numpy(arr).unsqueeze(0).to(device)
            expert = self.supine_expert if float(arr[self.gx_idx]) < 0.0 else self.prone_expert
            deploy_mu = expert.forward_actor(t)
            return np.clip(deploy_mu.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)


def save_standup_checkpoint_v17(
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
    sha = sha256_file_17b(ckpt_path)
    info = {
        "ckpt_file": ckpt_path.name,
        "sha256": sha,
        "bytes": int(ckpt_path.stat().st_size),
        "architecture": "BimodalMoEStandupACV17",
        **(dict(meta) if meta else {}),
    }
    meta_path = ckpt_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_standup_checkpoint_v17(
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
    got_sha = sha256_file_17b(ckpt_path)
    if expected_sha256 and not got_sha.startswith(str(expected_sha256)):
        raise RuntimeError(
            f"Stand-up checkpoint SHA-256 mismatch: got={got_sha}, expected_prefix={expected_sha256}"
        )
    sd = safetensors_load(str(ckpt_path), device="cpu")
    actor_critic.load_state_dict(sd)
    actor_critic.to(device).eval()
    return got_sha


__all__ = [
    "BALANCED_SAMPLING_BUCKETS_17B",
    "BalancedPostureSnapshotSampler16B",
    "BimodalStandupKeyframesV17",
    "DEXPRISM_LAMBDA_PRIV_17B",
    "DEXPRISM_LAMBDA_RES_17B",
    "EARLY_STOP_MIN_DELTA_Z_M_17B",
    "EARLY_STOP_MIN_STEPS_17B",
    "FINAL_EXT_MAX_Z_M_16B",
    "FINAL_EXT_MIN_Z_M_16B",
    "FINAL_EXT_TARGET_Z_M_16B",
    "FRICTION_DR_RANGE_17B",
    "HOST_ASSIST_MAX_FORCE_N_17B",
    "HOST_CURRICULUM_STAGES_16B",
    "HOST_STAGE1_END_FORCE_N_17B",
    "HOST_STAGE1_END_FRAC_17B",
    "HOST_STAGE2_END_FRAC_17B",
    "HostStageConfigV16",
    "LOG_STD_MAX_CLIMB_17B",
    "LOG_STD_MAX_HOLD_17B",
    "LOG_STD_MIN_17B",
    "PHASE_HOLD_STD_SHRINK_TAU_17B",
    "PHASE_TUCK_SPLIT_17B",
    "POSTURE_BUCKETS_17B",
    "PRONE_PIKE_SYMBOLIC_TARGETS_17B",
    "PureNumPyBimodalMoEStandupACV17",
    "STANDUP_ACTION_SCALE_17B",
    "STANDUP_DECIMATION_17B",
    "STANDUP_DEFAULT_PPO_STEPS_17B",
    "STANDUP_EPISODE_DURATION_S_17B",
    "STANDUP_HOLD_DURATION_S",
    "STANDUP_SUCCESS_PELVIS_Z_M",
    "STANDUP_SUCCESS_TILT_DEG",
    "STANDUP_TRAJ_DURATION_S_17B",
    "SUPINE_TUCK_SYMBOLIC_TARGETS_17B",
    "StandupDRSample",
    "TORSO_MASS_DR_RANGE_17B",
    "UPRIGHT_VEL_DAMP_MIN_Z_M_16B",
    "actor_obs_joint_count_v17",
    "actor_obs_phase_index_v17",
    "actor_obs_proj_gx_index_v17",
    "build_actor_standup_obs_v17",
    "build_critic_standup_obs_v17",
    "classify_posture_bucket_imu_16b",
    "compute_bimodal_joint_target_v17",
    "compute_bimodal_phase_reference_v17",
    "compute_gae_advantages",
    "compute_host_assist_cap_v17",
    "compute_host_assist_force_v16",
    "compute_host_assist_wrench_v17",
    "compute_phase_clock_v17",
    "compute_phase_log_std_upper_v17",
    "compute_standup_step_reward_v16",
    "count_foot_floor_contacts",
    "load_standup_checkpoint_v17",
    "resolve_bimodal_keyframes_v17",
    "resolve_nominal_stand_pose_v16",
    "route_imu_supine_mask_np_v17",
    "sample_physics_dr",
    "save_standup_checkpoint_v17",
    "sha256_file_17b",
    "should_abort_standup_ppo_v16",
    "summarize_posture_pool_16b",
]
if _HAS_TORCH:
    __all__.append("BimodalMoEStandupACV17")
