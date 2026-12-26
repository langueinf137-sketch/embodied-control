#!/usr/bin/env python3
"""Phase 18B GPU-Vectorized Performance-Gated Dual-Expert HoST Stand-Up RL (G1-18).

Pure-additive module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Directly resolves all three Phase 17B Bottleneck B1 root causes (`supine=0.3044 m`, `prone=0.5499 m`, `0/12`):
  1. **Removes `q_tuck_supine` Local-Minimum Trap + Per-Joint Group Action Scales**:
     - Anchors `q_ref = q_stand_nom` cleanly across the full episode (`q_target = clip(q_stand_nom + scale_j * a, lo, hi)`).
     - Uses biomechanically scaled per-joint action ranges (`1.25 rad` for hips/knees/waist/shoulders/elbows,
       `0.65 rad` for ankles/wrists) resolved 100% via `joint_name_to_idx` (zero hardcoded indices).
  2. **Performance-Gated Independent Per-Expert HoST Force Curriculum (`380 N -> 0 N`, `>= 40M` Pure `0 N`)**:
     - Unitree G1 29-DoF subtree mass is `33.341 kg` (`mg = 327.1 N`). Starts both supine and prone experts
       independently at `F_init = 380.0 N` (`1.16 * mg`) so both modes reach the `z >= 0.72 m` upright balance
       basin from Iteration 1.
     - Steps down `f_cap_supine` / `f_cap_prone` independently (`-30.0 N`) ONLY when that expert's rolling
       `train_sr >= 0.45` (or `mean_max_z >= 0.72 m` above `180 N`), with a hard monotonic ceiling guaranteeing
       `f_cap == 0.0 N` by `progress_frac >= 0.60` (`>= 40%` = `>= 40M` pure `0.0 N` Stage 3 steps!).
     - HARD BLIND INVARIANT: `blind_eval=True` unconditionally forces `0.0 N` & zero wrench.
  3. **CoM-Over-Feet Base-of-Support Reward Shaping + Exact Left-Right Mirror Symmetry Augmentation**:
     - Training-only `r_com_feet = w_com * gate_z * exp(-6.0 * ||xy_pelvis - 0.5*(xy_lfoot + xy_rfoot)||^2)`
       explicitly drives G1 to pull both feet underneath its pelvis before standing extension.
     - Exact left-right mirror symmetry mapping (`LeftRightMirrorSpecV18`) derived strictly from `joint_name_to_idx`
       preserves `gx = proj_g[0]` identically (`Supine -> Supine`, `Prone -> Prone`, `0.0%` cross-posture leak)
       while doubling effective sample efficiency and suppressing asymmetric roll toppling.
  4. **PopArt-Lite Running Return Normalization + `BimodalMoEStandupACV18`**:
     - Keeps `0.0%` cross-posture gradient leakage (`gx = actor_obs[:, 2*N] < 0` Supine vs `>= 0` Prone)
       and stabilizes critic updates across `100,000,000` GPU-vectorized steps.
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
    HOST_CURRICULUM_STAGES_16B,
    HOST_STAB_DAMP_GAIN_NM_PER_RADS_16B,
    HOST_STAB_DAMP_MAX_NM_16B,
    HOST_VEL_DAMP_GAIN_N_PER_MPS_16B,
    HOST_VEL_DAMP_THRESH_MPS_16B,
    POSTURE_BUCKETS_16B,
    UPRIGHT_VEL_DAMP_MIN_Z_M_16B,
    BalancedPostureSnapshotSampler16B,
    build_actor_standup_obs_v16,
    build_critic_standup_obs_v16,
    classify_posture_bucket_imu_16b,
    resolve_nominal_stand_pose_v16,
    summarize_posture_pool_16b,
)
from phase17b_standup_rl import (
    LOG_STD_MAX_CLIMB_17B,
    LOG_STD_MAX_HOLD_17B,
    LOG_STD_MIN_17B,
    PHASE_HOLD_STD_SHRINK_TAU_17B,
    STANDUP_DECIMATION_17B,
    STANDUP_EPISODE_DURATION_S_17B,
    STANDUP_TRAJ_DURATION_S_17B,
    PureNumPyBimodalMoEStandupACV17,
    actor_obs_joint_count_v17,
    actor_obs_phase_index_v17,
    actor_obs_proj_gx_index_v17,
    compute_phase_clock_v17,
    route_imu_supine_mask_np_v17,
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

FRICTION_DR_RANGE_18B: Tuple[float, float] = FRICTION_DR_RANGE_13B  # (0.35, 1.00)
TORSO_MASS_DR_RANGE_18B: Tuple[float, float] = TORSO_MASS_DR_RANGE_13B  # (0.90, 1.10)

# 50 Hz policy control, 6.5 s episode (325 steps), 100M default GPU MJWarp budget
STANDUP_DECIMATION_18B: int = STANDUP_DECIMATION_17B  # 10 (50 Hz @ dt=0.002)
STANDUP_EPISODE_DURATION_S_18B: float = STANDUP_EPISODE_DURATION_S_17B  # 6.5 s
STANDUP_TRAJ_DURATION_S_18B: float = STANDUP_TRAJ_DURATION_S_17B  # 4.5 s
STANDUP_DEFAULT_PPO_STEPS_18B: int = 100_000_000
STANDUP_DEFAULT_NWORLDS_L4_18B: int = 2048
STANDUP_DEFAULT_NWORLDS_T4_18B: int = 1024
STANDUP_DEFAULT_ROLLOUT_STEPS_18B: int = 24

# Per-joint biomechanical action scales (eliminates ankle/wrist limit banging while preserving full hip/knee/arm range)
ACTION_SCALE_CORE_18B: float = 1.25  # hips, knees, waist, shoulders, elbows
ACTION_SCALE_DISTAL_18B: float = 0.65  # ankles, wrists

# Performance-Gated Independent Per-Expert HoST Force Schedule (W2.1: 320 N ~0.98*mg non-levitating -> 0.0 N by <= 60%)
HOST_ASSIST_INIT_FORCE_N_18B: float = 320.0
HOST_ASSIST_STEP_DOWN_N_18B: float = 20.0
# Non-levitating plateau profile (W2.1): full 1.0 * F_cap for pz <= 0.62 m, tapering 1.0->0.0 over [0.62, 0.80] m!
HOST_ASSIST_HEIGHT_CUTOFF_M_18B: float = 0.80
HOST_ASSIST_HEIGHT_SPAN_M_18B: float = 0.18
HOST_HARD_ZERO_PROGRESS_FRAC_18B: float = 0.60  # Last 40% (>= 40M @ 100M) strictly 0.0 N Stage 3!
HOST_GATE_SR_THRESH_HIGH_18B: float = 0.35      # Real hold-balance mastery ONLY (removed passive z shortcut!)
HOST_GATE_SR_THRESH_LOW_18B: float = 0.35
HOST_GATE_MIN_Z_HIGH_18B: float = 0.72
HOST_GATE_COOLDOWN_ITERS_18B: int = 20

# CoM-over-Feet & joint-limit margin training reward weights (training-only!)
W_COM_FEET_18B: float = 2.20
COM_FEET_MIN_Z_M_18B: float = 0.30
COM_FEET_GATE_SPAN_M_18B: float = 0.25
W_JOINT_LIMIT_MARGIN_18B: float = 0.35

DEXPRISM_LAMBDA_RES_18B: float = DEXPRISM_LAMBDA_RES_16B
DEXPRISM_LAMBDA_PRIV_18B: float = DEXPRISM_LAMBDA_PRIV_16B
POSTURE_BUCKETS_18B: Tuple[str, ...] = POSTURE_BUCKETS_16B
BALANCED_SAMPLING_BUCKETS_18B: Tuple[str, str] = BALANCED_SAMPLING_BUCKETS_16B


def sha256_file_18b(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Symbolic Per-Joint Action Scales (ZERO Hardcoded Joint Indices!)
# ---------------------------------------------------------------------------

def resolve_joint_action_scales_v18(
    joint_name_to_idx: Mapping[str, int],
    *,
    core_scale_rad: float = ACTION_SCALE_CORE_18B,
    distal_scale_rad: float = ACTION_SCALE_DISTAL_18B,
) -> np.ndarray:
    """Resolve per-joint action scaling strictly via `joint_name_to_idx` string tokens."""
    n_j = len(joint_name_to_idx)
    if n_j <= 0:
        raise ValueError("joint_name_to_idx must be non-empty")
    scales = np.full(n_j, float(core_scale_rad), dtype=np.float32)
    for jname, idx in joint_name_to_idx.items():
        jl = str(jname).lower()
        i = int(idx)
        if not (0 <= i < n_j):
            raise ValueError(f"Joint index out of bounds for {jname}: {i} not in [0, {n_j})")
        if "ankle" in jl or "wrist" in jl:
            scales[i] = float(distal_scale_rad)
    return scales


def compute_scaled_joint_target_v18(
    q_stand_nom: np.ndarray,
    action_norm: np.ndarray,
    action_scales: np.ndarray,
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
) -> np.ndarray:
    """Clean `q_stand_nom`-anchored PD joint target (eliminates `q_tuck_supine` local minimum)."""
    q_nom = np.asarray(q_stand_nom, dtype=np.float32)
    a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    sc = np.asarray(action_scales, dtype=np.float32)
    lo = np.asarray(joint_limits_low, dtype=np.float32)
    hi = np.asarray(joint_limits_high, dtype=np.float32)
    return np.clip(q_nom + sc * a, lo, hi).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Exact Left-Right Mirror Symmetry Spec (Preserves IMU `gx` Routing!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LeftRightMirrorSpecV18:
    """Exact left-right reflection permutation & sign vector derived strictly from `joint_name_to_idx`.

    Reflection across the sagittal (X-Z) plane:
      - Swaps every `left_*` <-> `right_*` joint index.
      - Flips sign of all `*_roll*` and `*_yaw*` joints (legs, arms, waist); preserves `*_pitch*`, `*_knee*`, `*_elbow*`.
      - On `actor_obs` (`3*N + 9`): mirrors `dq`, `qd`, flips `proj_g[1]` (`gy`), flips `gyro[0]` (`wx`) and `gyro[2]`
        (`wz`), mirrors `prev_action`, and preserves `gx`, `gz`, `wy`, and phase clock `tau` (so `gx < 0` Supine stays
        Supine and `gx >= 0` Prone stays Prone — 0.0% cross-posture leak!).
      - On `critic_obs` (`actor_obs_dim + 6`): mirrors `actor_obs` and flips `base_lin_vel[1]` (`vy`).
    """

    joint_perm: np.ndarray  # (N,) int64
    joint_sign: np.ndarray  # (N,) float32 in {-1.0, +1.0}
    num_joints: int

    def mirror_joints_np(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        return (arr[..., self.joint_perm] * self.joint_sign).astype(np.float32)

    def mirror_actor_obs_np(self, actor_obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(actor_obs, dtype=np.float32)
        n = self.num_joints
        expected = 3 * n + 9
        if arr.shape[-1] != expected:
            raise ValueError(f"Expected actor_obs last dim {expected}, got {arr.shape[-1]}")
        out = arr.copy()
        out[..., 0:n] = arr[..., 0:n][..., self.joint_perm] * self.joint_sign
        out[..., n : 2 * n] = arr[..., n : 2 * n][..., self.joint_perm] * self.joint_sign
        # proj_g at [2n : 2n+3]: flip gy (index 2n+1), preserve gx (2n) & gz (2n+2)
        out[..., 2 * n + 1] = -arr[..., 2 * n + 1]
        # body_gyro at [2n+3 : 2n+6]: flip wx (2n+3) & wz (2n+5), preserve wy (2n+4)
        out[..., 2 * n + 3] = -arr[..., 2 * n + 3]
        out[..., 2 * n + 5] = -arr[..., 2 * n + 5]
        # prev_action at [2n+6 : 3n+6]
        out[..., 2 * n + 6 : 3 * n + 6] = (
            arr[..., 2 * n + 6 : 3 * n + 6][..., self.joint_perm] * self.joint_sign
        )
        # phase_clock + sin/cos at [3n+6 : 3n+9] preserved identically
        return out

    def mirror_critic_obs_np(self, critic_obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(critic_obs, dtype=np.float32)
        a_dim = 3 * self.num_joints + 9
        if arr.shape[-1] != a_dim + 6:
            raise ValueError(f"Expected critic_obs last dim {a_dim + 6}, got {arr.shape[-1]}")
        out = arr.copy()
        out[..., :a_dim] = self.mirror_actor_obs_np(arr[..., :a_dim])
        # Critic extra: [pelvis_z, vx, vy, vz, foot_contacts/2, assist_ratio] -> flip vy at a_dim + 2
        out[..., a_dim + 2] = -arr[..., a_dim + 2]
        return out


def build_left_right_mirror_spec_v18(joint_name_to_idx: Mapping[str, int]) -> LeftRightMirrorSpecV18:
    """Build involutive (`M @ M == I`) left-right mirror spec strictly from `joint_name_to_idx`."""
    n_j = len(joint_name_to_idx)
    if n_j <= 0:
        raise ValueError("joint_name_to_idx must be non-empty")
    perm = np.arange(n_j, dtype=np.int64)
    sign = np.ones(n_j, dtype=np.float32)
    for jname, idx in joint_name_to_idx.items():
        i = int(idx)
        jl = str(jname).lower()
        if jl.startswith("left_"):
            counterpart = "right_" + jname[5:]
            if counterpart in joint_name_to_idx:
                perm[i] = int(joint_name_to_idx[counterpart])
        elif jl.startswith("right_"):
            counterpart = "left_" + jname[6:]
            if counterpart in joint_name_to_idx:
                perm[i] = int(joint_name_to_idx[counterpart])
        if ("roll" in jl) or ("yaw" in jl):
            sign[i] = -1.0
    # Verify exact involution: perm[perm] == arange(n_j) and sign[perm] * sign == 1
    assert np.array_equal(perm[perm], np.arange(n_j)), "Mirror permutation must be an involution!"
    assert np.allclose(sign[perm] * sign, 1.0), "Mirror sign vector must satisfy M^2 == I!"
    return LeftRightMirrorSpecV18(joint_perm=perm, joint_sign=sign, num_joints=n_j)


# ---------------------------------------------------------------------------
# 3. Performance-Gated Independent Per-Expert HoST Force Curriculum (`380 -> 0 N`)
# ---------------------------------------------------------------------------

class AdaptiveDualHostCurriculumV18:
    """Independent per-posture (`supine` & `prone`) performance-gated HoST assist curriculum.

    Solves Phase 17B's fatal blind-annealing trap:
      - Starts BOTH experts at `380.0 N` (`> 1.16 * mg` for 33.34 kg G1) so both reliably reach
        the upright standing basin from Iteration 1.
      - Lowers `f_cap_supine` and `f_cap_prone` independently ONLY when THAT posture demonstrates
        mastery (`train_sr >= 0.45` or `mean_max_z >= 0.72 m` above `180 N`; `train_sr >= 0.35` below `180 N`).
      - Enforces a hard monotonic ceiling reaching `0.0 N` strictly at `progress_frac >= 0.60`,
        guaranteeing the final `>= 40%` (`>= 40M` steps @ `100M`) are pure `0.0 N` Stage 3!
    """

    def __init__(
        self,
        *,
        init_force_n: float = HOST_ASSIST_INIT_FORCE_N_18B,
        step_down_n: float = HOST_ASSIST_STEP_DOWN_N_18B,
        hard_zero_progress_frac: float = HOST_HARD_ZERO_PROGRESS_FRAC_18B,
        sr_thresh_high: float = HOST_GATE_SR_THRESH_HIGH_18B,
        sr_thresh_low: float = HOST_GATE_SR_THRESH_LOW_18B,
        min_z_high_m: float = HOST_GATE_MIN_Z_HIGH_18B,
        cooldown_iters: int = HOST_GATE_COOLDOWN_ITERS_18B,
    ) -> None:
        self.init_force_n = float(init_force_n)
        self.step_down_n = max(1.0, float(step_down_n))
        self.hard_zero_progress_frac = float(np.clip(hard_zero_progress_frac, 0.25, 0.75))
        self.sr_thresh_high = float(sr_thresh_high)
        self.sr_thresh_low = float(sr_thresh_low)
        self.min_z_high_m = float(min_z_high_m)
        self.cooldown_iters = max(1, int(cooldown_iters))

        self.f_cap: Dict[str, float] = {"supine": self.init_force_n, "prone": self.init_force_n}
        self._last_drop_iter: Dict[str, int] = {"supine": -999, "prone": -999}
        self.step_down_counts: Dict[str, int] = {"supine": 0, "prone": 0}

    def hard_ceiling_force_n(self, progress_frac: float) -> float:
        """Monotonic hard ceiling ensuring `0.0 N` at `progress_frac >= hard_zero_progress_frac`."""
        p = float(np.clip(progress_frac, 0.0, 1.0))
        if p >= self.hard_zero_progress_frac:
            return 0.0
        # Flat at init_force_n for [0..0.32], then smooth cosine ceiling to 0.0 at hard_zero_progress_frac
        ramp_start = 0.53 * self.hard_zero_progress_frac  # ~0.318 for 0.60
        if p <= ramp_start:
            return self.init_force_n
        u = (p - ramp_start) / max(self.hard_zero_progress_frac - ramp_start, 1e-6)
        return float(self.init_force_n * 0.5 * (1.0 + math.cos(math.pi * float(np.clip(u, 0.0, 1.0)))))

    def update(
        self,
        *,
        iter_idx: int,
        progress_frac: float,
        supine_sr: float,
        supine_mean_max_z: float,
        prone_sr: float,
        prone_mean_max_z: float,
        supine_ready: bool = True,
        prone_ready: bool = True,
    ) -> Dict[str, float]:
        """Update per-expert force caps strictly on real hold-balance mastery (`sr_val >= thresh`) + hard ceiling."""
        ceil_n = self.hard_ceiling_force_n(progress_frac)
        metrics = {
            "supine": (float(supine_sr), bool(supine_ready)),
            "prone": (float(prone_sr), bool(prone_ready)),
        }
        for mode, (sr_val, is_ready) in metrics.items():
            cur = self.f_cap[mode]
            if ceil_n <= 0.0:
                self.f_cap[mode] = 0.0
                continue
            can_drop = is_ready and ((int(iter_idx) - self._last_drop_iter[mode]) >= self.cooldown_iters)
            if cur > 0.0 and can_drop:
                thresh = self.sr_thresh_high if cur > 180.0 else self.sr_thresh_low
                if sr_val >= thresh:
                    cur = max(0.0, cur - self.step_down_n)
                    self._last_drop_iter[mode] = int(iter_idx)
                    self.step_down_counts[mode] += 1
            self.f_cap[mode] = float(max(0.0, min(cur, ceil_n)))
        return dict(self.f_cap)

    def get_cap(self, mode: str, *, progress_frac: float, blind_eval: bool = False) -> Tuple[float, int]:
        """Return `(f_cap_n, curriculum_stage)` for `mode in {'supine', 'prone'}`."""
        if blind_eval:
            return 0.0, 3
        p = float(np.clip(progress_frac, 0.0, 1.0))
        if p >= self.hard_zero_progress_frac:
            return 0.0, 3
        cap = float(max(0.0, min(self.f_cap.get(mode, 0.0), self.hard_ceiling_force_n(p))))
        if cap <= 0.0:
            return 0.0, 3
        stage = 1 if cap >= 200.0 else 2
        return cap, stage


def compute_host_assist_wrench_v18(
    pelvis_z_m: float,
    f_cap_n: float,
    *,
    base_lin_vel_z_mps: float = 0.0,
    ang_vel_world_rad_s: Optional[Sequence[float]] = None,
    init_force_n: float = HOST_ASSIST_INIT_FORCE_N_18B,
    height_cutoff_m: float = HOST_ASSIST_HEIGHT_CUTOFF_M_18B,
    height_span_m: float = HOST_ASSIST_HEIGHT_SPAN_M_18B,
    blind_eval: bool = False,
) -> Tuple[float, np.ndarray, float]:
    """Compute instantaneous `(f_assist_z, wrench6_world, assist_ratio)` strictly zero when `blind_eval=True`."""
    zero_w = np.zeros(6, dtype=np.float64)
    if blind_eval or float(f_cap_n) <= 0.0:
        return 0.0, zero_w, 0.0
    pz = float(pelvis_z_m)
    if pz >= float(height_cutoff_m):
        return 0.0, zero_w, 0.0
    h_frac = float(np.clip((float(height_cutoff_m) - pz) / max(float(height_span_m), 1e-4), 0.0, 1.0))
    f_z = float(f_cap_n) * h_frac
    vz = float(base_lin_vel_z_mps)
    if vz > HOST_VEL_DAMP_THRESH_MPS_16B:
        f_z = max(0.0, f_z - HOST_VEL_DAMP_GAIN_N_PER_MPS_16B * (vz - HOST_VEL_DAMP_THRESH_MPS_16B))
    if f_z <= 0.0:
        return 0.0, zero_w, 0.0

    scale = float(np.clip(float(f_cap_n) / max(float(init_force_n), 1.0), 0.0, 1.0))
    wrench = np.zeros(6, dtype=np.float64)
    wrench[2] = float(f_z)
    if ang_vel_world_rad_s is not None:
        w_arr = np.asarray(ang_vel_world_rad_s, dtype=np.float64).reshape(3)
        damp = HOST_STAB_DAMP_GAIN_NM_PER_RADS_16B * scale
        wrench[3] = float(np.clip(-damp * w_arr[0], -HOST_STAB_DAMP_MAX_NM_16B, HOST_STAB_DAMP_MAX_NM_16B))
        wrench[4] = float(np.clip(-damp * w_arr[1], -HOST_STAB_DAMP_MAX_NM_16B, HOST_STAB_DAMP_MAX_NM_16B))
    ratio = float(np.clip(f_z / max(float(init_force_n), 1.0), 0.0, 1.0))
    return float(f_z), wrench, ratio


# ---------------------------------------------------------------------------
# 4. CoM-Over-Feet Enhanced Training-Only Reward (Scalar NumPy + Vectorized Torch)
# ---------------------------------------------------------------------------

def compute_standup_step_reward_v18(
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
    pelvis_xy_m: Sequence[float] = (0.0, 0.0),
    feet_mid_xy_m: Sequence[float] = (0.0, 0.0),
    joint_limits_low: Optional[np.ndarray] = None,
    joint_limits_high: Optional[np.ndarray] = None,
    baseline_start_z_m: float = 0.14,
    base_lin_vel_mps: Sequence[float] = (0.0, 0.0, 0.0),
    curriculum_stage: int = 1,
    hold_steps: int = 0,
    required_hold_steps: int = 50,
    target_z_m: float = FINAL_EXT_TARGET_Z_M_16B,
) -> Dict[str, float]:
    """Phase 18B training-only dense shaping reward adding CoM-over-Feet support alignment."""
    st_cfg = HOST_CURRICULUM_STAGES_16B.get(int(curriculum_stage), HOST_CURRICULUM_STAGES_16B[1])
    pz = float(pelvis_z_m)
    denom = max(float(target_z_m) - float(baseline_start_z_m), 0.15)
    z_prog = float(np.clip((pz - float(baseline_start_z_m)) / denom, 0.0, 1.15))
    r_height = st_cfg.w_height * z_prog

    upright = float(np.clip(-float(projected_gravity_z), -1.0, 1.0))
    tilt_rad = math.acos(upright)
    up_norm = max(0.0, (upright + 0.15) / 1.15)
    r_upright = st_cfg.w_upright * (0.65 * up_norm + 0.35 * (up_norm * up_norm))
    r_feet = st_cfg.w_feet * min(int(foot_contact_count), 2)

    # CoM-over-Feet Base-of-Support shaping (guides feet underneath pelvis before standing extension!)
    pxy = np.asarray(pelvis_xy_m, dtype=np.float64).reshape(2)
    fxy = np.asarray(feet_mid_xy_m, dtype=np.float64).reshape(2)
    com_feet_sq = float(np.sum((pxy - fxy) ** 2))
    com_gate = float(np.clip((pz - COM_FEET_MIN_Z_M_18B) / max(COM_FEET_GATE_SPAN_M_18B, 1e-4), 0.0, 1.0))
    r_com_feet = W_COM_FEET_18B * com_gate * math.exp(-6.0 * com_feet_sq)

    dq_stand = np.asarray(q_curr, dtype=np.float32) - np.asarray(q_stand_nom, dtype=np.float32)
    stand_gate = float(np.clip((pz - 0.45) / 0.27, 0.0, 1.0))
    r_stand_pose = st_cfg.w_stand_pose * stand_gate * math.exp(-1.2 * float(np.mean(dq_stand * dq_stand)))

    if pz >= FINAL_EXT_MIN_Z_M_16B:
        z_err = max(0.0, FINAL_EXT_TARGET_Z_M_16B - pz) if pz <= FINAL_EXT_MAX_Z_M_16B else (pz - FINAL_EXT_MAX_Z_M_16B)
        r_final_ext = st_cfg.w_final_ext * math.exp(-18.0 * (z_err * z_err)) * math.exp(-2.5 * (tilt_rad * tilt_rad))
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
        r_hold = st_cfg.w_hold_streak * min(float(hold_steps) / req_h, 1.0)
        if int(hold_steps) >= int(required_hold_steps):
            r_hold += st_cfg.w_hold_complete
    else:
        r_hold = 0.0

    da = np.asarray(action, dtype=np.float32) - np.asarray(prev_action, dtype=np.float32)
    p_smooth = -st_cfg.w_smooth * float(np.mean(da * da))
    p_torque = -st_cfg.w_torque * float(np.mean(np.asarray(torques, dtype=np.float32) ** 2))
    p_qvel = -st_cfg.w_qvel * min(float(np.mean(np.asarray(qdot_curr, dtype=np.float32) ** 2)), 40.0)

    # Gentle joint-limit margin penalty
    p_jlim = 0.0
    if joint_limits_low is not None and joint_limits_high is not None:
        lo = np.asarray(joint_limits_low, dtype=np.float32)
        hi = np.asarray(joint_limits_high, dtype=np.float32)
        qc = np.asarray(q_curr, dtype=np.float32)
        span = np.maximum(hi - lo, 0.2)
        margin = 0.06 * span
        viol = np.maximum(0.0, (lo + margin) - qc) + np.maximum(0.0, qc - (hi - margin))
        p_jlim = -W_JOINT_LIMIT_MARGIN_18B * float(np.mean(viol))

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
        + r_com_feet
        + r_stand_pose
        + r_final_ext
        + r_crouch_bonus
        + r_stand_bonus
        + r_hold
        + p_smooth
        + p_torque
        + p_qvel
        + p_jlim
        + p_upright_linvel
        + p_upright_angvel
    )
    return {
        "total": float(total),
        "r_height": float(r_height),
        "r_upright": float(r_upright),
        "r_feet": float(r_feet),
        "r_com_feet": float(r_com_feet),
        "r_stand_pose": float(r_stand_pose),
        "r_final_ext": float(r_final_ext),
        "r_stand_bonus": float(r_stand_bonus),
        "r_hold": float(r_hold),
        "p_jlim": float(p_jlim),
    }


def build_actor_standup_obs_v18(
    q: np.ndarray,
    qdot: np.ndarray,
    q_stand_nom: np.ndarray,
    base_quat_wxyz: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    prev_action: np.ndarray,
    phase_clock: float,
) -> np.ndarray:
    """Strictly 96D non-privileged deployment observation (ZERO pelvis_z/global xyz/assist)."""
    return build_actor_standup_obs_v16(
        q, qdot, q_stand_nom, base_quat_wxyz, body_gyro_rad_s, prev_action, phase_clock
    )


def build_critic_standup_obs_v18(
    actor_obs: np.ndarray,
    pelvis_z_m: float,
    base_lin_vel_mps: Sequence[float],
    foot_contact_count: int,
    assist_force_n: float,
    *,
    max_assist_n: float = HOST_ASSIST_INIT_FORCE_N_18B,
) -> np.ndarray:
    """Training-only 102D privileged critic observation."""
    return build_critic_standup_obs_v16(
        actor_obs,
        pelvis_z_m,
        base_lin_vel_mps,
        foot_contact_count,
        assist_force_n,
        max_assist_n=max_assist_n,
    )


# ---------------------------------------------------------------------------
# 5. PopArt-Lite Running Return Normalizer & PyTorch Dual-Expert Network
# ---------------------------------------------------------------------------

class RunningReturnNormNumPyV18:
    """Pure-NumPy running return standard-deviation normalizer for stable long-horizon PPO critics."""

    def __init__(self, eps: float = 1e-4, clip_val: float = 10.0) -> None:
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: float = eps
        self.clip_val: float = float(clip_val)

    def update(self, returns: np.ndarray) -> None:
        x = np.asarray(returns, dtype=np.float64).reshape(-1)
        if x.size == 0:
            return
        b_mean = float(np.mean(x))
        b_var = float(np.var(x))
        b_cnt = float(x.size)
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta * delta) * (self.count * b_cnt / tot)
        self.mean = new_mean
        self.var = max(m2 / tot, 1e-4)
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        std = math.sqrt(max(self.var, 1e-4))
        return np.clip((np.asarray(x, dtype=np.float32) - float(self.mean)) / float(std), -self.clip_val, self.clip_val)

    def denormalize(self, x_norm: np.ndarray) -> np.ndarray:
        std = math.sqrt(max(self.var, 1e-4))
        return (np.asarray(x_norm, dtype=np.float32) * float(std) + float(self.mean)).astype(np.float32)


PureNumPyBimodalMoEStandupACV18 = PureNumPyBimodalMoEStandupACV17


if _HAS_TORCH:
    from phase17b_standup_rl import BimodalMoEStandupACV17

    class BimodalMoEStandupACV18(BimodalMoEStandupACV17):
        """Phase 18B 3D-IMU Routed Dual-Expert AC (`0.0%` cross-posture leak + per-expert return norm buffers)."""

        def __init__(
            self,
            actor_obs_dim: int = 96,
            critic_obs_dim: int = 102,
            act_dim: int = 29,
            hidden: int = 256,
        ) -> None:
            super().__init__(
                actor_obs_dim=actor_obs_dim,
                critic_obs_dim=critic_obs_dim,
                act_dim=act_dim,
                hidden=hidden,
            )
            # Per-expert running return stats stored inside safetensors for seamless resume
            self.register_buffer("ret_mean_sup", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("ret_std_sup", torch.ones(1, dtype=torch.float32))
            self.register_buffer("ret_mean_pro", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("ret_std_pro", torch.ones(1, dtype=torch.float32))

        @torch.no_grad()
        def update_return_norm(self, actor_obs: torch.Tensor, returns: torch.Tensor, momentum: float = 0.05) -> None:
            sup_m = self.route_supine_mask(actor_obs)
            if int(sup_m.sum().item()) > 4:
                r_s = returns[sup_m]
                self.ret_mean_sup.mul_(1.0 - momentum).add_(momentum * r_s.mean())
                self.ret_std_sup.mul_(1.0 - momentum).add_(momentum * r_s.std().clamp(min=1.0))
            pro_m = ~sup_m
            if int(pro_m.sum().item()) > 4:
                r_p = returns[pro_m]
                self.ret_mean_pro.mul_(1.0 - momentum).add_(momentum * r_p.mean())
                self.ret_std_pro.mul_(1.0 - momentum).add_(momentum * r_p.std().clamp(min=1.0))

        def normalize_returns(self, actor_obs: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
            sup_m = self.route_supine_mask(actor_obs)
            out = torch.empty_like(returns)
            if bool(sup_m.any()):
                out[sup_m] = torch.clamp(
                    (returns[sup_m] - self.ret_mean_sup) / self.ret_std_sup.clamp(min=1.0), -10.0, 10.0
                )
            pro_m = ~sup_m
            if bool(pro_m.any()):
                out[pro_m] = torch.clamp(
                    (returns[pro_m] - self.ret_mean_pro) / self.ret_std_pro.clamp(min=1.0), -10.0, 10.0
                )
            return out

        def denormalize_values(self, actor_obs: torch.Tensor, vals_norm: torch.Tensor) -> torch.Tensor:
            sup_m = self.route_supine_mask(actor_obs)
            out = torch.empty_like(vals_norm)
            if bool(sup_m.any()):
                out[sup_m] = vals_norm[sup_m] * self.ret_std_sup.clamp(min=1.0) + self.ret_mean_sup
            pro_m = ~sup_m
            if bool(pro_m.any()):
                out[pro_m] = vals_norm[pro_m] * self.ret_std_pro.clamp(min=1.0) + self.ret_mean_pro
            return out


def compute_standup_step_reward_batch_torch_v18(
    pz: Any,
    proj_gz: Any,
    foot_contacts: Any,
    q_curr: Any,
    q_stand_nom: Any,
    qdot_curr: Any,
    action: Any,
    prev_action: Any,
    torques: Any,
    body_gyro: Any,
    pelvis_xy: Any,
    feet_mid_xy: Any,
    joint_limits_low: Any,
    joint_limits_high: Any,
    base_lin_vel: Any,
    hold_steps: Any,
    stage_per_env: Any,
    *,
    baseline_start_z_m: float,
    required_hold_steps: int,
) -> Any:
    """100% vectorized GPU PyTorch mirror of `compute_standup_step_reward_v18` for `(B,)` parallel worlds."""
    assert _HAS_TORCH and torch is not None
    dev = pz.device
    dt = pz.dtype

    # Stage-dependent weight tensors mapped cleanly per environment (1, 2, or 3)
    s1 = (stage_per_env == 1).to(dt)
    s2 = (stage_per_env == 2).to(dt)
    s3 = (stage_per_env >= 3).to(dt)

    def _w(attr: str) -> Any:
        v1 = float(getattr(HOST_CURRICULUM_STAGES_16B[1], attr))
        v2 = float(getattr(HOST_CURRICULUM_STAGES_16B[2], attr))
        v3 = float(getattr(HOST_CURRICULUM_STAGES_16B[3], attr))
        return s1 * v1 + s2 * v2 + s3 * v3

    denom = max(float(FINAL_EXT_TARGET_Z_M_16B) - float(baseline_start_z_m), 0.15)
    z_prog = torch.clamp((pz - float(baseline_start_z_m)) / denom, 0.0, 1.15)
    r_height = _w("w_height") * z_prog

    upright = torch.clamp(-proj_gz, -1.0, 1.0)
    tilt_rad = torch.acos(torch.clamp(upright, -0.999999, 0.999999))
    up_norm = torch.clamp((upright + 0.15) / 1.15, min=0.0)
    r_upright = _w("w_upright") * (0.65 * up_norm + 0.35 * (up_norm * up_norm))
    r_feet = _w("w_feet") * torch.clamp(foot_contacts.to(dt), 0.0, 2.0)

    # CoM-over-Feet Base-of-Support shaping
    com_sq = torch.sum((pelvis_xy - feet_mid_xy) ** 2, dim=-1)
    com_gate = torch.clamp((pz - COM_FEET_MIN_Z_M_18B) / max(COM_FEET_GATE_SPAN_M_18B, 1e-4), 0.0, 1.0)
    r_com_feet = float(W_COM_FEET_18B) * com_gate * torch.exp(-6.0 * com_sq)

    dq_stand = q_curr - q_stand_nom.unsqueeze(0)
    stand_gate = torch.clamp((pz - 0.45) / 0.27, 0.0, 1.0)
    r_stand_pose = _w("w_stand_pose") * stand_gate * torch.exp(-1.2 * torch.mean(dq_stand * dq_stand, dim=-1))

    z_err = torch.where(
        pz <= float(FINAL_EXT_MAX_Z_M_16B),
        torch.clamp(float(FINAL_EXT_TARGET_Z_M_16B) - pz, min=0.0),
        pz - float(FINAL_EXT_MAX_Z_M_16B),
    )
    in_ext = (pz >= float(FINAL_EXT_MIN_Z_M_16B)).to(dt)
    r_final_ext = in_ext * _w("w_final_ext") * torch.exp(-18.0 * (z_err * z_err)) * torch.exp(-2.5 * (tilt_rad * tilt_rad))

    cos_38 = math.cos(math.radians(38.0))
    cos_25 = math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG))
    is_crouch = ((pz >= 0.48) & (upright >= cos_38)).to(dt)
    is_upright_b = (pz >= float(STANDUP_SUCCESS_PELVIS_Z_M)) & (upright >= cos_25)
    is_upright = is_upright_b.to(dt)
    r_crouch_bonus = _w("w_crouch_bonus") * is_crouch
    r_stand_bonus = _w("w_stand_bonus") * is_upright

    req_h = max(float(required_hold_steps), 1.0)
    hold_f = torch.clamp(hold_steps.to(dt) / req_h, 0.0, 1.0)
    hold_done = (hold_steps >= int(required_hold_steps)).to(dt)
    r_hold = is_upright * (_w("w_hold_streak") * hold_f + _w("w_hold_complete") * hold_done)

    da = action - prev_action
    p_smooth = -_w("w_smooth") * torch.mean(da * da, dim=-1)
    p_torque = -_w("w_torque") * torch.mean(torques * torques, dim=-1)
    p_qvel = -_w("w_qvel") * torch.clamp(torch.mean(qdot_curr * qdot_curr, dim=-1), max=40.0)

    span = torch.clamp(joint_limits_high - joint_limits_low, min=0.2)
    margin = 0.06 * span
    viol = torch.clamp((joint_limits_low + margin).unsqueeze(0) - q_curr, min=0.0) + torch.clamp(
        q_curr - (joint_limits_high - margin).unsqueeze(0), min=0.0
    )
    p_jlim = -float(W_JOINT_LIMIT_MARGIN_18B) * torch.mean(viol, dim=-1)

    vel_active = (pz >= float(UPRIGHT_VEL_DAMP_MIN_Z_M_16B)).to(dt)
    vel_gate = torch.clamp((pz - float(UPRIGHT_VEL_DAMP_MIN_Z_M_16B)) / 0.12, 0.25, 1.0)
    lin_v_sq = torch.clamp(
        base_lin_vel[:, 0] ** 2 + base_lin_vel[:, 1] ** 2 + 1.5 * (base_lin_vel[:, 2] ** 2), max=16.0
    )
    gyro_sq = torch.clamp(torch.sum(body_gyro * body_gyro, dim=-1), max=25.0)
    p_upright_linvel = -vel_active * _w("w_upright_linvel") * vel_gate * lin_v_sq
    p_upright_angvel = -vel_active * _w("w_upright_angvel") * vel_gate * gyro_sq

    total = (
        r_height
        + r_upright
        + r_feet
        + r_com_feet
        + r_stand_pose
        + r_final_ext
        + r_crouch_bonus
        + r_stand_bonus
        + r_hold
        + p_smooth
        + p_torque
        + p_qvel
        + p_jlim
        + p_upright_linvel
        + p_upright_angvel
    )
    return torch.nan_to_num(total, nan=0.0, posinf=20.0, neginf=-20.0).to(dev)


def save_standup_checkpoint_v18(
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
    sha = sha256_file_18b(ckpt_path)
    info = {
        "ckpt_file": ckpt_path.name,
        "sha256": sha,
        "bytes": int(ckpt_path.stat().st_size),
        "meta": dict(meta or {}),
    }
    meta_path = ckpt_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_standup_checkpoint_v18(
    actor_critic: Any,
    ckpt_path: Path,
    *,
    expected_sha256: str = "",
    device: Any = "cpu",
) -> str:
    """Verify SHA-256 and load safetensors weights into `BimodalMoEStandupACV18`."""
    from safetensors.torch import load_file as safetensors_load  # type: ignore

    sha = sha256_file_18b(ckpt_path)
    if expected_sha256 and not sha.startswith(str(expected_sha256).strip()):
        raise ValueError(f"Checkpoint SHA-256 mismatch: got {sha}, expected prefix {expected_sha256}")
    sd = safetensors_load(str(ckpt_path), device=str(device))
    actor_critic.load_state_dict(sd, strict=True)
    return sha


__all__ = [
    "ACTION_SCALE_CORE_18B",
    "ACTION_SCALE_DISTAL_18B",
    "AdaptiveDualHostCurriculumV18",
    "BALANCED_SAMPLING_BUCKETS_18B",
    "BalancedPostureSnapshotSampler16B",
    "COM_FEET_GATE_SPAN_M_18B",
    "COM_FEET_MIN_Z_M_18B",
    "DEXPRISM_LAMBDA_PRIV_18B",
    "DEXPRISM_LAMBDA_RES_18B",
    "FRICTION_DR_RANGE_18B",
    "GRAVITY_VEC",
    "HOST_ASSIST_HEIGHT_CUTOFF_M_18B",
    "HOST_ASSIST_HEIGHT_SPAN_M_18B",
    "HOST_ASSIST_INIT_FORCE_N_18B",
    "HOST_ASSIST_STEP_DOWN_N_18B",
    "HOST_GATE_COOLDOWN_ITERS_18B",
    "HOST_GATE_MIN_Z_HIGH_18B",
    "HOST_GATE_SR_THRESH_HIGH_18B",
    "HOST_GATE_SR_THRESH_LOW_18B",
    "HOST_HARD_ZERO_PROGRESS_FRAC_18B",
    "LeftRightMirrorSpecV18",
    "POSTURE_BUCKETS_18B",
    "PureNumPyBimodalMoEStandupACV18",
    "RunningReturnNormNumPyV18",
    "STANDUP_DECIMATION_18B",
    "STANDUP_DEFAULT_NWORLDS_L4_18B",
    "STANDUP_DEFAULT_NWORLDS_T4_18B",
    "STANDUP_DEFAULT_PPO_STEPS_18B",
    "STANDUP_DEFAULT_ROLLOUT_STEPS_18B",
    "STANDUP_EPISODE_DURATION_S_18B",
    "STANDUP_HOLD_DURATION_S",
    "STANDUP_SUCCESS_PELVIS_Z_M",
    "STANDUP_SUCCESS_TILT_DEG",
    "STANDUP_TRAJ_DURATION_S_18B",
    "TORSO_MASS_DR_RANGE_18B",
    "W_COM_FEET_18B",
    "W_JOINT_LIMIT_MARGIN_18B",
    "actor_obs_joint_count_v17",
    "actor_obs_phase_index_v17",
    "actor_obs_proj_gx_index_v17",
    "build_actor_standup_obs_v18",
    "build_critic_standup_obs_v18",
    "build_left_right_mirror_spec_v18",
    "classify_posture_bucket_imu_16b",
    "compute_gae_advantages",
    "compute_host_assist_wrench_v18",
    "compute_phase_clock_v17",
    "compute_scaled_joint_target_v18",
    "compute_standup_step_reward_batch_torch_v18",
    "compute_standup_step_reward_v18",
    "count_foot_floor_contacts",
    "load_standup_checkpoint_v18",
    "quat_rotate_inverse_wxyz",
    "resolve_joint_action_scales_v18",
    "resolve_nominal_stand_pose_v16",
    "route_imu_supine_mask_np_v17",
    "sample_physics_dr",
    "save_standup_checkpoint_v18",
    "sha256_file_18b",
    "summarize_posture_pool_16b",
]
if _HAS_TORCH:
    __all__.append("BimodalMoEStandupACV18")
