#!/usr/bin/env python3
"""Phase 16B 50 Hz Balanced-Posture HoST Annealing + Smooth Final-Extension Basin + Asymmetric AC (G1-16).

Pure-additive module (ZERO edits to Phase 0-15 files or frozen `stacks/stack_b/safety_fsm.py`).
Targets the final 1.54 cm gap from Phase 15B (`0.7046 m -> >= 0.72 m & tilt < 25 deg` for `>= 1.0 s`
unassisted blind hold on both supine & prone poses):
  1. **50 Hz Control with `6.0 s` Episode (`decimation=10`, `step_dt=0.020 s`, `ep_max_steps=300`, `horizon=600`)**:
     - Gives G1 `4.5 s` to climb + `1.5 s` (`75` steps) to stabilize and hold `>= 1.0 s` (`50` steps,
       ALWAYS computed dynamically via `hold_steps * step_dt >= 1.0 s`, ZERO hardcoded step counts!).
     - Default `--ppo-steps 5000000`, `horizon % ep_max_steps == 0` (zero stub dilution).
  2. **Strict 50/50 Supine vs Prone Balanced Snapshot Sampler (`BalancedPostureSnapshotSampler16B`)**:
     - Classifies `< 8000` training snapshots (`7000..7023`) purely via 3D onboard IMU `projected_gravity`
       (body-frame dominant axis `gx >= 0.0` prone vs `gx < 0.0` supine; ZERO privileged `pelvis_z`!) and
       FAILS CLOSED unless BOTH `prone` and `supine` are the ONLY active buckets with >0 counts; then
       samples exact 50/50 supine-vs-prone during PPO rollouts (never silently accepts `supine + side_lying`).
  3. **Smooth Final-Extension Standing-Basin Reward & Hold Stabilization (`compute_standup_step_reward_v16`)**:
     - Keeps 15B dense height + upright + planted-feet + nominal standing pose shaping.
     - Adds smooth final-extension Gaussian basin active from `z >= 0.55 m` up to `0.78 m`:
       `r_final_ext = w_final_ext * exp(-18.0 * max(0.0, 0.76 - pz)^2) * exp(-2.5 * tilt_rad^2)`
       eliminating the binary `0.72 m` gradient cliff that stalled 15B at `0.7046 m`.
     - Adds upright linear/angular velocity soft-damping once `pz >= 0.60 m` so G1 settles stably
       at `0.74-0.76 m` instead of overshooting and toppling.
     - Stronger `r_hold` consecutive-step streak bonus + full-hold completion bonus (`>= 1.0 s`).
  4. **Faster HoST Annealing + `2.3x` Longer Pure-Unassisted Stage 3 (`compute_host_assist_force_v16`)**:
     - Stage 1 (`0..22%`, `0..1.1M` steps): linear `F_cap: 220 N -> 160 N` (rapid basin discovery).
     - Stage 2 (`22..48%`, `1.1M..2.4M` steps): smooth cosine anneal `160 N -> 0.0 N`.
     - Stage 3 (`48..100%`, `2.4M..5.0M` steps = `2.6M` pure `0.0 N` unassisted steps): strictly
       `F_assist == 0.0 N` + full physical DR (`mu in [0.35, 1.0]`, mass `+-10%`) + world-frame
       `cvel` damping ONLY when `F_assist > 0`.
     - HARD BLIND INVARIANT: `blind_eval=True` unconditionally returns `0.0 N` and zero wrench.
  5. **Asymmetric Actor-Critic + DexPrism Residual Adapter (`AsymmetricStandupACV16`)**:
     - Inherits all verified 15B fixes (`96D` strictly non-privileged actor, posture-aware `priv_head`,
       zero-initialized `causal_res_adapter`, `act_deterministic` strictly 96D & zero `priv_head`/`critic_net`).
  6. **Unassisted Stage-3 Early-Stop Guard (`should_abort_standup_ppo_v16`)**:
     - Checks only after `>= 4,000,000` steps (`min(4_000_000, int(0.80 * ppo_steps))`) strictly during
       unassisted Stage 3 (`F_assist == 0.0 N`).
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
from phase15b_standup_rl import (
    DEXPRISM_LAMBDA_PRIV_15B,
    DEXPRISM_LAMBDA_RES_15B,
    HOST_ASSIST_HEIGHT_CUTOFF_M_15B,
    HOST_ASSIST_HEIGHT_SPAN_M_15B,
    HOST_STAB_DAMP_GAIN_NM_PER_RADS_15B,
    HOST_STAB_DAMP_MAX_NM_15B,
    HOST_VEL_DAMP_GAIN_N_PER_MPS_15B,
    HOST_VEL_DAMP_THRESH_MPS_15B,
    build_actor_standup_obs_v15,
    build_critic_standup_obs_v15,
    compute_wide_joint_target_v15,
    resolve_nominal_stand_pose_v15,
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

FRICTION_DR_RANGE_16B: Tuple[float, float] = FRICTION_DR_RANGE_13B  # (0.35, 1.00)
TORSO_MASS_DR_RANGE_16B: Tuple[float, float] = TORSO_MASS_DR_RANGE_13B  # (0.90, 1.10)

# 50 Hz policy control with 6.0 s episode (4.5 s climb + 1.5 s stabilize/hold)
STANDUP_DECIMATION_16B = 10
STANDUP_EPISODE_DURATION_S_16B = 6.0  # 300 steps @ 50 Hz (step_dt=0.020 s)
STANDUP_TRAJ_DURATION_S_16B = 4.5
STANDUP_ACTION_SCALE_16B = 1.40
STANDUP_DEFAULT_PPO_STEPS_16B = 5_000_000

# Faster HoST annealing + 2.3x longer pure-unassisted Stage 3 (48%..100% = 2.6M steps @ 5.0M)
HOST_ASSIST_MAX_FORCE_N_16B = 220.0
HOST_STAGE1_END_FORCE_N_16B = 160.0
HOST_STAGE1_END_FRAC_16B = 0.22
HOST_STAGE2_END_FRAC_16B = 0.48
HOST_ASSIST_HEIGHT_CUTOFF_M_16B = HOST_ASSIST_HEIGHT_CUTOFF_M_15B  # 0.74 m
HOST_ASSIST_HEIGHT_SPAN_M_16B = HOST_ASSIST_HEIGHT_SPAN_M_15B  # 0.55 m
HOST_STAB_DAMP_GAIN_NM_PER_RADS_16B = HOST_STAB_DAMP_GAIN_NM_PER_RADS_15B
HOST_STAB_DAMP_MAX_NM_16B = HOST_STAB_DAMP_MAX_NM_15B
HOST_VEL_DAMP_GAIN_N_PER_MPS_16B = HOST_VEL_DAMP_GAIN_N_PER_MPS_15B
HOST_VEL_DAMP_THRESH_MPS_16B = HOST_VEL_DAMP_THRESH_MPS_15B

# Smooth final-extension basin & upright velocity soft-damping thresholds
FINAL_EXT_MIN_Z_M_16B = 0.55
FINAL_EXT_TARGET_Z_M_16B = 0.76
FINAL_EXT_MAX_Z_M_16B = 0.78
UPRIGHT_VEL_DAMP_MIN_Z_M_16B = 0.60

# Unassisted Stage-3 early-stop guard (only after >= 4.0M steps in Stage 3)
EARLY_STOP_MIN_STEPS_16B = 4_000_000
EARLY_STOP_MIN_DELTA_Z_M_16B = 0.08

# DexPrism privileged-to-causal residual action distillation weights
DEXPRISM_LAMBDA_RES_16B = DEXPRISM_LAMBDA_RES_15B  # 1.0
DEXPRISM_LAMBDA_PRIV_16B = DEXPRISM_LAMBDA_PRIV_15B  # 0.10


@dataclass(frozen=True)
class HostStageConfigV16:
    stage: int
    name: str
    w_height: float
    w_upright: float
    w_feet: float
    w_stand_pose: float
    w_crouch_bonus: float
    w_final_ext: float
    w_stand_bonus: float
    w_hold_streak: float
    w_hold_complete: float
    w_smooth: float
    w_torque: float
    w_qvel: float
    w_upright_linvel: float
    w_upright_angvel: float


HOST_CURRICULUM_STAGES_16B: Dict[int, HostStageConfigV16] = {
    1: HostStageConfigV16(
        stage=1,
        name="stage1_host_rapid_basin",
        w_height=3.4,
        w_upright=2.6,
        w_feet=0.55,
        w_stand_pose=0.45,
        w_crouch_bonus=1.2,
        w_final_ext=2.4,
        w_stand_bonus=2.8,
        w_hold_streak=0.70,
        w_hold_complete=0.80,
        w_smooth=0.015,
        w_torque=0.8e-5,
        w_qvel=0.002,
        w_upright_linvel=0.18,
        w_upright_angvel=0.03,
    ),
    2: HostStageConfigV16(
        stage=2,
        name="stage2_host_cosine_anneal",
        w_height=3.8,
        w_upright=3.0,
        w_feet=0.70,
        w_stand_pose=0.55,
        w_crouch_bonus=1.4,
        w_final_ext=3.4,
        w_stand_bonus=4.2,
        w_hold_streak=1.75,
        w_hold_complete=1.40,
        w_smooth=0.030,
        w_torque=1.5e-5,
        w_qvel=0.004,
        w_upright_linvel=0.35,
        w_upright_angvel=0.06,
    ),
    3: HostStageConfigV16(
        stage=3,
        name="stage3_unassisted_self_standup_16b",
        w_height=4.0,
        w_upright=3.4,
        w_feet=0.80,
        w_stand_pose=0.70,
        w_crouch_bonus=1.0,
        w_final_ext=4.6,
        w_stand_bonus=5.5,
        w_hold_streak=3.60,
        w_hold_complete=2.40,
        w_smooth=0.045,
        w_torque=2.0e-5,
        w_qvel=0.005,
        w_upright_linvel=0.55,
        w_upright_angvel=0.10,
    ),
}


def sha256_file_16b(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


POSTURE_BUCKETS_16B: Tuple[str, ...] = ("supine", "prone", "side_lying", "seated")
BALANCED_SAMPLING_BUCKETS_16B: Tuple[str, str] = ("supine", "prone")


def classify_posture_bucket_imu_16b(base_quat_wxyz: Sequence[float]) -> str:
    """Classify fallen posture strictly via dominant 3D onboard IMU `projected_gravity` axis (ZERO `pelvis_z`!).

    Body frame (+x forward, +y left, +z up):
      - `|gz| >= max(|gx|, |gy|)` -> `"seated"` (upright/seated/inverted along torso z-axis)
      - `|gy| > |gx|`             -> `"side_lying"` (lateral shove landing on left/right side)
      - `gx >= 0.0`               -> `"prone"` (face-down)
      - `gx <  0.0`               -> `"supine"` (face-up)
    """
    proj_g = quat_rotate_inverse_wxyz(np.asarray(base_quat_wxyz, dtype=np.float32).reshape(4), GRAVITY_VEC)
    gx, gy, gz = float(proj_g[0]), float(proj_g[1]), float(proj_g[2])
    if abs(gz) >= max(abs(gx), abs(gy)):
        return "seated"
    if abs(gy) > abs(gx):
        return "side_lying"
    return "prone" if gx >= 0.0 else "supine"


def summarize_posture_pool_16b(
    snapshots: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """Compute honest 3D-IMU-only posture bucket summary (ZERO `pelvis_z` / global position!)."""
    bucket_counts: Dict[str, int] = {name: 0 for name in POSTURE_BUCKETS_16B}
    for sq, _sqd in snapshots:
        quat_imu = np.asarray(sq, dtype=np.float32)[3:7]
        bucket = classify_posture_bucket_imu_16b(quat_imu)
        bucket_counts[bucket] += 1
    active_buckets = [name for name in POSTURE_BUCKETS_16B if bucket_counts[name] > 0]
    supine_count = int(bucket_counts["supine"])
    prone_count = int(bucket_counts["prone"])
    strict_supine_prone_active = bool(
        active_buckets == list(BALANCED_SAMPLING_BUCKETS_16B) and supine_count > 0 and prone_count > 0
    )
    prob_supine = 0.5 if strict_supine_prone_active else 0.0
    prob_prone = 0.5 if strict_supine_prone_active else 0.0
    balanced_50_50_active = bool(
        strict_supine_prone_active
        and supine_count > 0
        and prone_count > 0
        and abs(prob_supine - 0.5) < 1e-12
        and abs(prob_prone - 0.5) < 1e-12
    )
    return {
        "total_snapshots": len(snapshots),
        "bucket_counts": bucket_counts,
        "active_buckets": active_buckets,
        "strict_supine_prone_active": strict_supine_prone_active,
        "balanced_active": bool(strict_supine_prone_active),
        "balanced_50_50_active": balanced_50_50_active,
        "sampling_probabilities": {"supine": prob_supine, "prone": prob_prone},
        "supine_count": supine_count,
        "prone_count": prone_count,
        "side_lying_count": int(bucket_counts["side_lying"]),
        "seated_count": int(bucket_counts["seated"]),
        "classifier_feature": "imu_dominant_projected_gravity_3d",
        "uses_pelvis_z": False,
    }


class BalancedPostureSnapshotSampler16B:
    """Strict 50/50 supine-vs-prone training snapshot sampler using ONLY 3D onboard IMU `projected_gravity`.

    NEVER reads `pelvis_z` / `qpos[2]` or any global world position. Uses ONLY `sq[3:7]`
    (onboard IMU orientation quaternion). Fails closed with `ValueError` unless BOTH `supine` and `prone`
    are the ONLY active buckets with >0 counts (e.g. `supine + side_lying` or `supine`-only is rejected
    instead of silently claiming a 50/50 balance), then samples exact 50/50 supine vs prone.
    """

    def __init__(self, snapshots: Sequence[Tuple[np.ndarray, np.ndarray]]) -> None:
        if not snapshots:
            raise ValueError("BalancedPostureSnapshotSampler16B requires at least 1 snapshot")
        self.snapshots: List[Tuple[np.ndarray, np.ndarray]] = list(snapshots)
        stats = summarize_posture_pool_16b(self.snapshots)
        if not stats["balanced_50_50_active"]:
            raise ValueError(
                "BalancedPostureSnapshotSampler16B requires BOTH supine and prone as the ONLY active buckets "
                f"with >0 counts (got bucket_counts={stats['bucket_counts']}, active_buckets={stats['active_buckets']})"
            )
        self._summary_stats: Dict[str, Any] = stats
        self._buckets: Dict[str, List[int]] = {name: [] for name in POSTURE_BUCKETS_16B}
        for idx, (sq, _sqd) in enumerate(self.snapshots):
            quat_imu = np.asarray(sq, dtype=np.float32)[3:7]
            bucket = classify_posture_bucket_imu_16b(quat_imu)
            self._buckets[bucket].append(idx)
        self.supine_indices: List[int] = self._buckets["supine"]
        self.prone_indices: List[int] = self._buckets["prone"]
        self.side_lying_indices: List[int] = self._buckets["side_lying"]
        self.seated_indices: List[int] = self._buckets["seated"]
        self._active_bucket_names: List[str] = [
            name for name in POSTURE_BUCKETS_16B if len(self._buckets[name]) > 0
        ]

    @property
    def active_buckets(self) -> Tuple[str, ...]:
        return tuple(self._active_bucket_names)

    def sample(self, rng: np.random.Generator) -> Tuple[Tuple[np.ndarray, np.ndarray], str]:
        """Sample a snapshot with exact 50/50 probability across strict `supine` and `prone` buckets."""
        bucket = BALANCED_SAMPLING_BUCKETS_16B[int(rng.integers(0, len(BALANCED_SAMPLING_BUCKETS_16B)))]
        pool = self._buckets[bucket]
        snap_idx = pool[int(rng.integers(0, len(pool)))]
        return self.snapshots[snap_idx], bucket

    def summary(self) -> Dict[str, Any]:
        out = dict(self._summary_stats)
        out["bucket_counts"] = dict(out["bucket_counts"])
        out["sampling_probabilities"] = dict(out["sampling_probabilities"])
        return out

def resolve_nominal_stand_pose_v16(
    joint_name_to_idx: Mapping[str, int],
    q_default: Sequence[float],
    joint_limits_low: Sequence[float],
    joint_limits_high: Sequence[float],
    *,
    overrides: Optional[Mapping[str, float]] = None,
    margin_rad: float = 0.02,
) -> np.ndarray:
    """Resolve nominal standing pose `q_stand_nom` strictly via `joint_name_to_idx`."""
    return resolve_nominal_stand_pose_v15(
        joint_name_to_idx,
        q_default,
        joint_limits_low,
        joint_limits_high,
        overrides=overrides,
        margin_rad=margin_rad,
    )


def compute_phase_clock_v16(
    ep_step: int,
    step_dt_s: float,
    *,
    traj_duration_s: float = STANDUP_TRAJ_DURATION_S_16B,
) -> float:
    """Compute normalized `[0, 1]` stand-up phase clock (`4.5 s` climb horizon + `1.5 s` hold)."""
    t_s = max(0.0, float(ep_step) * float(step_dt_s))
    return float(np.clip(t_s / max(float(traj_duration_s), 1e-4), 0.0, 1.0))


def compute_wide_joint_target_v16(
    q_stand_nom: np.ndarray,
    action_norm: np.ndarray,
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    action_scale: float = STANDUP_ACTION_SCALE_16B,
) -> np.ndarray:
    """Wide-range PD target around `q_stand_nom`: `clip(q_stand_nom + 1.40 * a_ppo, lo, hi)`."""
    return compute_wide_joint_target_v15(
        q_stand_nom, action_norm, joint_limits_low, joint_limits_high, action_scale=action_scale
    )


def select_host_curriculum_stage_v16(progress_frac: float) -> HostStageConfigV16:
    """Select Phase 16B HoST curriculum stage strictly from training progress fraction in `[0, 1]`."""
    p = float(np.clip(progress_frac, 0.0, 1.0))
    if p < HOST_STAGE1_END_FRAC_16B:
        return HOST_CURRICULUM_STAGES_16B[1]
    if p < HOST_STAGE2_END_FRAC_16B:
        return HOST_CURRICULUM_STAGES_16B[2]
    return HOST_CURRICULUM_STAGES_16B[3]


def compute_host_assist_cap_v16(
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_16B,
    stage1_end_force_n: float = HOST_STAGE1_END_FORCE_N_16B,
    stage1_end: float = HOST_STAGE1_END_FRAC_16B,
    stage2_end: float = HOST_STAGE2_END_FRAC_16B,
    blind_eval: bool = False,
) -> Tuple[float, float, int]:
    """Return `(f_assist_max_n, assist_scale, stage)` for Phase 16B faster HoST annealing.

    - Stage 1 (`0..22%` progress, `0..1.1M` @ 5M): linear `220.0 N -> 160.0 N` (rapid basin discovery).
    - Stage 2 (`22..48%` progress, `1.1M..2.4M` @ 5M): smooth cosine annealing `160.0 N -> 0.0 N`
      (further modulated downward once `mean_max_pelvis_z_m > 0.62 m`).
    - Stage 3 (`48..100%` progress, `2.4M..5.0M` = `2.6M` pure `0.0 N` steps) or `blind_eval=True`:
      STRICTLY `0.0 N` (`assist_scale = 0.0`, `stage = 3`).
    """
    if blind_eval:
        return 0.0, 0.0, 3
    p = float(np.clip(progress_frac, 0.0, 1.0))
    if p >= float(stage2_end):
        return 0.0, 0.0, 3

    f_max = max(float(max_assist_n), 1.0)
    f_s1_end = float(np.clip(stage1_end_force_n, 0.0, f_max))
    if p < float(stage1_end):
        u1 = p / max(float(stage1_end), 1e-6)
        f_cap = f_max + (f_s1_end - f_max) * float(np.clip(u1, 0.0, 1.0))
        return float(f_cap), float(np.clip(f_cap / f_max, 0.0, 1.0)), 1

    # Stage 2: smooth cosine annealing from stage1_end_force_n (160 N) -> 0.0 N
    u2 = (p - float(stage1_end)) / max(float(stage2_end) - float(stage1_end), 1e-6)
    u2 = float(np.clip(u2, 0.0, 1.0))
    cos_scale = 0.5 * (1.0 + math.cos(math.pi * u2))

    z_mod = 1.0
    mz = float(mean_max_pelvis_z_m)
    if mz > 0.62:
        z_mod = float(np.clip(1.0 - 0.35 * ((mz - 0.62) / 0.16), 0.50, 1.0))

    f_cap = f_s1_end * cos_scale * z_mod
    scale = float(np.clip(f_cap / f_max, 0.0, 1.0))
    return float(max(0.0, f_cap)), scale, 2


def compute_host_assist_force_v16(
    pelvis_z_m: float,
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    base_lin_vel_z_mps: float = 0.0,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_16B,
    height_cutoff_m: float = HOST_ASSIST_HEIGHT_CUTOFF_M_16B,
    height_span_m: float = HOST_ASSIST_HEIGHT_SPAN_M_16B,
    blind_eval: bool = False,
) -> float:
    """Compute instantaneous Phase 16B HoST upward torso pull force `F_assist` (Newtons).

    STRICTLY returns `0.0` in Stage 3 (`progress_frac >= 0.48`), when `pelvis_z_m >= 0.74 m`,
    or whenever `blind_eval=True`.
    """
    if blind_eval:
        return 0.0
    f_cap, _, stage = compute_host_assist_cap_v16(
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
    if vz > HOST_VEL_DAMP_THRESH_MPS_16B:
        f_z = max(0.0, f_z - HOST_VEL_DAMP_GAIN_N_PER_MPS_16B * (vz - HOST_VEL_DAMP_THRESH_MPS_16B))
    return float(max(0.0, f_z))


def compute_host_assist_wrench_v16(
    pelvis_z_m: float,
    progress_frac: float,
    *,
    mean_max_pelvis_z_m: float = 0.0,
    base_lin_vel_z_mps: float = 0.0,
    ang_vel_world_rad_s: Optional[Sequence[float]] = None,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_16B,
    height_cutoff_m: float = HOST_ASSIST_HEIGHT_CUTOFF_M_16B,
    height_span_m: float = HOST_ASSIST_HEIGHT_SPAN_M_16B,
    blind_eval: bool = False,
) -> Tuple[float, np.ndarray, float, int]:
    """Compute `(f_assist_z, wrench6_world, assist_ratio, stage)` for `data.xfrc_applied[torso_bid]`.

    Applies world-frame `cvel` roll/pitch damping ONLY while `f_assist_z > 0.0`.
    In Stage 3 (`progress_frac >= 0.48`) and ALL blind evaluation (`blind_eval=True`), returns
    STRICTLY `(0.0, np.zeros(6), 0.0, 3)`.
    """
    zero_w = np.zeros(6, dtype=np.float64)
    if blind_eval:
        return 0.0, zero_w, 0.0, 3

    f_cap, scale, stage = compute_host_assist_cap_v16(
        progress_frac,
        mean_max_pelvis_z_m=mean_max_pelvis_z_m,
        max_assist_n=max_assist_n,
        blind_eval=False,
    )
    if stage >= 3 or f_cap <= 0.0:
        return 0.0, zero_w, 0.0, 3

    f_z = compute_host_assist_force_v16(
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
        damp_gain = HOST_STAB_DAMP_GAIN_NM_PER_RADS_16B * scale
        wrench[3] = float(np.clip(-damp_gain * w_arr[0], -HOST_STAB_DAMP_MAX_NM_16B, HOST_STAB_DAMP_MAX_NM_16B))
        wrench[4] = float(np.clip(-damp_gain * w_arr[1], -HOST_STAB_DAMP_MAX_NM_16B, HOST_STAB_DAMP_MAX_NM_16B))

    assist_ratio = float(np.clip(f_z / max(float(max_assist_n), 1.0), 0.0, 1.0))
    return float(f_z), wrench, assist_ratio, stage


def build_actor_standup_obs_v16(
    q: np.ndarray,
    qdot: np.ndarray,
    q_stand_nom: np.ndarray,
    base_quat_wxyz: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    prev_action: np.ndarray,
    phase_clock: float,
) -> np.ndarray:
    """Build strictly non-privileged `(3*N + 9 = 96D)` actor observation (ZERO pelvis_z/global xyz/assist)."""
    return build_actor_standup_obs_v15(
        q, qdot, q_stand_nom, base_quat_wxyz, body_gyro_rad_s, prev_action, phase_clock
    )


def build_critic_standup_obs_v16(
    actor_obs: np.ndarray,
    pelvis_z_m: float,
    base_lin_vel_mps: Sequence[float],
    foot_contact_count: int,
    assist_force_n: float,
    *,
    max_assist_n: float = HOST_ASSIST_MAX_FORCE_N_16B,
) -> np.ndarray:
    """Build training-only privileged critic observation (`actor_obs_dim + 6 = 102D`)."""
    return build_critic_standup_obs_v15(
        actor_obs,
        pelvis_z_m,
        base_lin_vel_mps,
        foot_contact_count,
        assist_force_n,
        max_assist_n=max_assist_n,
    )


def compute_standup_step_reward_v16(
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
    base_lin_vel_mps: Sequence[float] = (0.0, 0.0, 0.0),
    curriculum_stage: int = 1,
    hold_steps: int = 0,
    required_hold_steps: int = 50,
    target_z_m: float = FINAL_EXT_TARGET_Z_M_16B,
) -> Dict[str, float]:
    """Phase 16B dense shaping reward with smooth final-extension basin & upright velocity soft-damping.

    Key upgrades over 15B:
      1. Smooth final-extension Gaussian basin active from `z >= 0.55 m` up to `0.78 m`:
         `r_final_ext = w_final_ext * exp(-18.0 * max(0.0, 0.76 - pz)^2) * exp(-2.5 * tilt_rad^2)`
         (with gentle decay above `0.78 m` so jumping is not rewarded over standing).
      2. Upright linear + angular velocity soft-damping active once `pz >= 0.60 m` so G1 settles
         stably at `0.74-0.76 m` instead of overshooting and toppling.
      3. Stronger `r_hold` streak bonus + completion bonus for holding `>= 1.0 s` (`hold_steps >= req`).
    """
    st_cfg = HOST_CURRICULUM_STAGES_16B.get(int(curriculum_stage), HOST_CURRICULUM_STAGES_16B[1])
    pz = float(pelvis_z_m)
    denom = max(float(target_z_m) - float(baseline_start_z_m), 0.15)
    z_prog = float(np.clip((pz - float(baseline_start_z_m)) / denom, 0.0, 1.15))
    r_height = st_cfg.w_height * z_prog

    # Uprightness: -projected_gravity_z == +1.0 when perfectly upright
    upright = float(np.clip(-float(projected_gravity_z), -1.0, 1.0))
    tilt_rad = math.acos(upright)
    up_norm = max(0.0, (upright + 0.15) / 1.15)
    r_upright = st_cfg.w_upright * (0.65 * up_norm + 0.35 * (up_norm * up_norm))

    # Planted feet bonus
    r_feet = st_cfg.w_feet * min(int(foot_contact_count), 2)

    # Nominal standing posture attraction gated on height >= 0.45 m
    dq_stand = np.asarray(q_curr, dtype=np.float32) - np.asarray(q_stand_nom, dtype=np.float32)
    stand_gate = float(np.clip((pz - 0.45) / 0.27, 0.0, 1.0))
    r_stand_pose = st_cfg.w_stand_pose * stand_gate * math.exp(-1.2 * float(np.mean(dq_stand * dq_stand)))

    # Smooth final-extension Gaussian basin active from z >= 0.55 m up to 0.78 m
    if pz >= FINAL_EXT_MIN_Z_M_16B:
        if pz <= FINAL_EXT_MAX_Z_M_16B:
            z_def = max(0.0, FINAL_EXT_TARGET_Z_M_16B - pz)
            r_final_ext = st_cfg.w_final_ext * math.exp(-18.0 * (z_def * z_def)) * math.exp(
                -2.5 * (tilt_rad * tilt_rad)
            )
        else:
            z_over = pz - FINAL_EXT_MAX_Z_M_16B
            r_final_ext = st_cfg.w_final_ext * math.exp(-18.0 * (z_over * z_over)) * math.exp(
                -2.5 * (tilt_rad * tilt_rad)
            )
    else:
        r_final_ext = 0.0

    is_crouch = (pz >= 0.48) and (upright >= math.cos(math.radians(38.0)))
    is_upright = (pz >= STANDUP_SUCCESS_PELVIS_Z_M) and (
        upright >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG))
    )
    r_crouch_bonus = st_cfg.w_crouch_bonus if is_crouch else 0.0
    r_stand_bonus = st_cfg.w_stand_bonus if is_upright else 0.0

    req_h = max(float(required_hold_steps), 1.0)
    if is_upright:
        hold_frac = min(float(hold_steps) / req_h, 1.0)
        r_hold = st_cfg.w_hold_streak * hold_frac
        if int(hold_steps) >= int(required_hold_steps):
            r_hold += st_cfg.w_hold_complete
    else:
        r_hold = 0.0

    # Action smoothness, actuator torque & joint velocity regularization
    da = np.asarray(action, dtype=np.float32) - np.asarray(prev_action, dtype=np.float32)
    p_smooth = -st_cfg.w_smooth * float(np.mean(da * da))
    p_torque = -st_cfg.w_torque * float(np.mean(np.asarray(torques, dtype=np.float32) ** 2))
    qd_sq = float(np.mean(np.asarray(qdot_curr, dtype=np.float32) ** 2))
    p_qvel = -st_cfg.w_qvel * min(qd_sq, 40.0)

    # Upright linear & angular velocity soft-damping active once pz >= 0.60 m
    if pz >= UPRIGHT_VEL_DAMP_MIN_Z_M_16B:
        vel_gate = float(np.clip((pz - UPRIGHT_VEL_DAMP_MIN_Z_M_16B) / 0.12, 0.25, 1.0))
        lv = np.asarray(base_lin_vel_mps, dtype=np.float32).reshape(3)
        lin_v_sq = float(lv[0] * lv[0] + lv[1] * lv[1] + 1.5 * lv[2] * lv[2])
        gyro_sq = float(np.sum(np.asarray(body_gyro_rad_s, dtype=np.float32) ** 2))
        p_upright_linvel = -st_cfg.w_upright_linvel * vel_gate * min(lin_v_sq, 16.0)
        p_upright_angvel = -st_cfg.w_upright_angvel * vel_gate * min(gyro_sq, 25.0)
    else:
        p_upright_linvel = 0.0
        p_upright_angvel = 0.0

    total = (
        r_height
        + r_upright
        + r_feet
        + r_stand_pose
        + r_final_ext
        + r_crouch_bonus
        + r_stand_bonus
        + r_hold
        + p_smooth
        + p_torque
        + p_qvel
        + p_upright_linvel
        + p_upright_angvel
    )
    return {
        "total": float(total),
        "r_height": float(r_height),
        "r_upright": float(r_upright),
        "r_feet": float(r_feet),
        "r_stand_pose": float(r_stand_pose),
        "r_final_ext": float(r_final_ext),
        "r_crouch_bonus": float(r_crouch_bonus),
        "r_stand_bonus": float(r_stand_bonus),
        "r_hold": float(r_hold),
        "p_smooth": float(p_smooth),
        "p_torque": float(p_torque),
        "p_qvel": float(p_qvel),
        "p_upright_linvel": float(p_upright_linvel),
        "p_upright_angvel": float(p_upright_angvel),
        "curriculum_stage": float(st_cfg.stage),
    }


def should_abort_standup_ppo_v16(
    env_steps_done: int,
    mean_max_pelvis_z_m: float,
    baseline_start_z_m: float,
    *,
    assist_force_n: float = 0.0,
    curriculum_stage: int = 3,
    check_at_steps: int = EARLY_STOP_MIN_STEPS_16B,
    min_delta_z_m: float = EARLY_STOP_MIN_DELTA_Z_M_16B,
) -> Tuple[bool, str]:
    """Unassisted Stage-3 early-stop guard (`>= 4,000,000` steps or `0.80 * ppo_steps`, strictly `F_assist == 0.0`)."""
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

    class AsymmetricStandupACV16(nn.Module):
        """Asymmetric Actor-Critic + DexPrism Privileged-to-Causal Residual Adapter (Phase 16B).

        Inherits all verified Phase 15B invariants:
          - Strictly `96D` non-privileged actor (`base_mu + causal_res_adapter(actor_h.detach())`).
          - Training-only `102D` critic + posture-aware `priv_head(cat([actor_h.detach(), critic_extra]))`.
          - Zero-initialized `causal_res_adapter[-1]` so initial deployed action == `base_mu`.
          - HARD DEPLOYMENT INVARIANT (`seed >= 8000`): `act_deterministic` strictly consumes `96D`
            non-privileged obs and NEVER touches `priv_head` or `critic_net`.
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
            """Training-only DexPrism paired causal + posture-aware privileged residual step (`seed < 8000`)."""
            deploy_mu, base_mu, res_mu, actor_h = self.forward_actor_components(actor_obs)
            val = self.forward_critic(critic_obs)
            std = torch.exp(self.log_std.clamp(-2.8, -0.15))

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
            """Blind deployment inference: strictly `96D` non-privileged obs (ZERO priv_head/critic!)."""
            arr = np.asarray(actor_obs_np, dtype=np.float32).reshape(-1)
            if arr.size != self.actor_obs_dim:
                raise ValueError(
                    f"act_deterministic expects strictly {self.actor_obs_dim}D non-privileged actor_obs, got {arr.size}D"
                )
            t = torch.from_numpy(arr).unsqueeze(0).to(device)
            deploy_mu = self.forward_actor(t)
            return np.clip(deploy_mu.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)


def save_standup_checkpoint_v16(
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
    sha = sha256_file_16b(ckpt_path)
    info = {
        "ckpt_file": ckpt_path.name,
        "sha256": sha,
        "bytes": int(ckpt_path.stat().st_size),
        **(dict(meta) if meta else {}),
    }
    meta_path = ckpt_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_standup_checkpoint_v16(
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
    got_sha = sha256_file_16b(ckpt_path)
    if expected_sha256 and not got_sha.startswith(str(expected_sha256)):
        raise RuntimeError(
            f"Stand-up checkpoint SHA-256 mismatch: got={got_sha}, expected_prefix={expected_sha256}"
        )
    sd = safetensors_load(str(ckpt_path), device="cpu")
    actor_critic.load_state_dict(sd)
    actor_critic.to(device).eval()
    return got_sha


__all__ = [
    "BalancedPostureSnapshotSampler16B",
    "DEXPRISM_LAMBDA_PRIV_16B",
    "DEXPRISM_LAMBDA_RES_16B",
    "EARLY_STOP_MIN_DELTA_Z_M_16B",
    "EARLY_STOP_MIN_STEPS_16B",
    "FINAL_EXT_MAX_Z_M_16B",
    "FINAL_EXT_MIN_Z_M_16B",
    "FINAL_EXT_TARGET_Z_M_16B",
    "FRICTION_DR_RANGE_16B",
    "HOST_ASSIST_HEIGHT_CUTOFF_M_16B",
    "HOST_ASSIST_HEIGHT_SPAN_M_16B",
    "HOST_ASSIST_MAX_FORCE_N_16B",
    "HOST_CURRICULUM_STAGES_16B",
    "HOST_STAGE1_END_FORCE_N_16B",
    "HOST_STAGE1_END_FRAC_16B",
    "HOST_STAGE2_END_FRAC_16B",
    "HostStageConfigV16",
    "POSTURE_BUCKETS_16B",
    "STANDUP_ACTION_SCALE_16B",
    "STANDUP_DECIMATION_16B",
    "STANDUP_DEFAULT_PPO_STEPS_16B",
    "STANDUP_EPISODE_DURATION_S_16B",
    "STANDUP_HOLD_DURATION_S",
    "STANDUP_SUCCESS_PELVIS_Z_M",
    "STANDUP_SUCCESS_TILT_DEG",
    "STANDUP_TRAJ_DURATION_S_16B",
    "StandupDRSample",
    "TORSO_MASS_DR_RANGE_16B",
    "UPRIGHT_VEL_DAMP_MIN_Z_M_16B",
    "build_actor_standup_obs_v16",
    "build_critic_standup_obs_v16",
    "classify_posture_bucket_imu_16b",
    "compute_gae_advantages",
    "compute_host_assist_cap_v16",
    "compute_host_assist_force_v16",
    "compute_host_assist_wrench_v16",
    "compute_phase_clock_v16",
    "compute_standup_step_reward_v16",
    "compute_wide_joint_target_v16",
    "count_foot_floor_contacts",
    "load_standup_checkpoint_v16",
    "resolve_nominal_stand_pose_v16",
    "sample_physics_dr",
    "save_standup_checkpoint_v16",
    "select_host_curriculum_stage_v16",
    "sha256_file_16b",
    "should_abort_standup_ppo_v16",
]
if _HAS_TORCH:
    __all__.append("AsymmetricStandupACV16")
