#!/usr/bin/env python3
"""Phase 14B HoST-Style Curriculum + Keyframe Action-Prior Residual PPO Stand-Up (P1-7).

Pure-additive module (ZERO edits to Phase 0-13 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes ALL Phase 13B P1-7 root causes:
  1. **Dynamic Empirical `baseline_start_z` Early-Stop Guard (`should_abort_standup_ppo_v14`)**:
     Uses the ACTUAL empirical `baseline_start_z = mean(post_sto_start_z)` (e.g. ~0.09–0.16 m),
     NEVER hardcoded `0.30 m`! Requires meaningful net climb `delta_z = mean_max_z - baseline_start_z`
     only after `>= 1,200,000` exploration steps.
  2. **Smooth Keyframe Action-Prior Residual Policy (`StandupKeyframePriorV14`)**:
     Resolves every joint strictly via `joint_name_to_idx` (ZERO hardcoded indices!) to synthesize
     a C1-continuous nominal stand-up trajectory (`tuck -> push-up/kneel -> crouch -> upright stand`)
     driven purely by `phase_clock in [0, 1]`. PPO outputs bounded residual joint position targets:
       `q_target = clip(q_prior(phase) + delta_scale * a_ppo, ctrl_low, ctrl_high)`.
  3. **Strictly Non-Privileged Proprioceptive Observations (`3*N + 9 = 96D`)**:
     `[q - q_prior, qdot * 0.1, projected_gravity (3), body_gyro * 0.25 (3), prev_action, phase_clock (3)]`
     ZERO global `x/y/z`, ZERO `pelvis_z`, ZERO obstacle coordinates in actor observations!
  4. **3-Stage HoST-Style Curriculum + Physics DR (`mu in [0.35, 1.0]`, mass `+-10%`)**:
     Stage 1 (Roll/Tuck & Torso Lift) -> Stage 2 (Crouch/Kneel Balance) -> Stage 3 (Full Upright
     `z >= 0.72 m & tilt < 25 deg` + `>= 1.0 s` Hold + Torque/Smoothness Regularization).
  5. **SHA-256 Verified Checkpoint Save / Resume**.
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

FRICTION_DR_RANGE_14B: Tuple[float, float] = FRICTION_DR_RANGE_13B  # (0.35, 1.00)
TORSO_MASS_DR_RANGE_14B: Tuple[float, float] = TORSO_MASS_DR_RANGE_13B  # (0.90, 1.10)
STANDUP_EPISODE_DURATION_S_14B = 5.0  # 625 steps @ step_dt=0.008 s (3.2 s climb + 1.8 s hold)
STANDUP_TRAJ_DURATION_S_14B = 3.2
STANDUP_RESIDUAL_DELTA_SCALE_14B = 0.75
EARLY_STOP_MIN_STEPS_14B = 1_200_000
EARLY_STOP_MIN_DELTA_Z_M_14B = 0.08


# Nominal Unitree G1 29-DoF stand-up keyframe poses (strictly keyed by canonical joint names!)
# Sign conventions match verified phase9b/10b_safety_mrc.py:
#   hip_pitch < 0 (flexion), knee > 0 (flexion), ankle_pitch < 0 (dorsiflexion),
#   waist_pitch > 0 (forward lean), shoulder_pitch < 0 (forward arm reach).
KEYFRAME_SPECS_14B: Tuple[Tuple[float, Dict[str, float]], ...] = (
    # KF0 (phase=0.00): Prone/seated four-point push-prep (tuck legs & plant forearms)
    (
        0.00,
        {
            "left_hip_pitch_joint": -1.75,
            "right_hip_pitch_joint": -1.75,
            "left_hip_roll_joint": 0.16,
            "right_hip_roll_joint": -0.16,
            "left_hip_yaw_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "left_knee_joint": 2.25,
            "right_knee_joint": 2.25,
            "left_ankle_pitch_joint": -0.65,
            "right_ankle_pitch_joint": -0.65,
            "left_ankle_roll_joint": -0.05,
            "right_ankle_roll_joint": 0.05,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.45,
            "left_shoulder_pitch_joint": -0.95,
            "right_shoulder_pitch_joint": -0.95,
            "left_shoulder_roll_joint": 0.24,
            "right_shoulder_roll_joint": -0.24,
            "left_elbow_joint": 0.75,
            "right_elbow_joint": 0.75,
        },
    ),
    # KF1 (phase=0.30): Push-up / deep kneel tuck (lift torso & load planted feet under CoM)
    (
        0.30,
        {
            "left_hip_pitch_joint": -1.52,
            "right_hip_pitch_joint": -1.52,
            "left_hip_roll_joint": 0.13,
            "right_hip_roll_joint": -0.13,
            "left_hip_yaw_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "left_knee_joint": 2.10,
            "right_knee_joint": 2.10,
            "left_ankle_pitch_joint": -0.78,
            "right_ankle_pitch_joint": -0.78,
            "left_ankle_roll_joint": -0.06,
            "right_ankle_roll_joint": 0.06,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.36,
            "left_shoulder_pitch_joint": -0.35,
            "right_shoulder_pitch_joint": -0.35,
            "left_shoulder_roll_joint": 0.20,
            "right_shoulder_roll_joint": -0.20,
            "left_elbow_joint": 0.35,
            "right_elbow_joint": 0.35,
        },
    ),
    # KF2 (phase=0.62): Low squat / crouch balance (extend knees while leaning forward over feet)
    (
        0.62,
        {
            "left_hip_pitch_joint": -0.82,
            "right_hip_pitch_joint": -0.82,
            "left_hip_roll_joint": 0.08,
            "right_hip_roll_joint": -0.08,
            "left_hip_yaw_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "left_knee_joint": 1.48,
            "right_knee_joint": 1.48,
            "left_ankle_pitch_joint": -0.66,
            "right_ankle_pitch_joint": -0.66,
            "left_ankle_roll_joint": -0.04,
            "right_ankle_roll_joint": 0.04,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.20,
            "left_shoulder_pitch_joint": -0.42,
            "right_shoulder_pitch_joint": -0.42,
            "left_shoulder_roll_joint": 0.14,
            "right_shoulder_roll_joint": -0.14,
            "left_elbow_joint": 0.55,
            "right_elbow_joint": 0.55,
        },
    ),
    # KF3 (phase=1.00): Upright standing (`q_stand` baseline)
    (1.00, {}),
)


@dataclass(frozen=True)
class CurriculumStageConfig:
    stage: int
    name: str
    w_height: float
    w_upright: float
    w_feet: float
    w_prior: float
    w_crouch_bonus: float
    w_stand_bonus: float
    w_hold_streak: float
    w_smooth: float
    w_torque: float
    w_angvel_upright: float


CURRICULUM_STAGES_14B: Dict[int, CurriculumStageConfig] = {
    1: CurriculumStageConfig(
        stage=1,
        name="stage1_roll_tuck_lift",
        w_height=3.0,
        w_upright=2.2,
        w_feet=0.45,
        w_prior=0.80,
        w_crouch_bonus=1.0,
        w_stand_bonus=2.0,
        w_hold_streak=0.25,
        w_smooth=0.02,
        w_torque=1.0e-5,
        w_angvel_upright=0.01,
    ),
    2: CurriculumStageConfig(
        stage=2,
        name="stage2_crouch_kneel_balance",
        w_height=3.6,
        w_upright=2.8,
        w_feet=0.60,
        w_prior=0.35,
        w_crouch_bonus=1.8,
        w_stand_bonus=3.5,
        w_hold_streak=0.60,
        w_smooth=0.035,
        w_torque=1.8e-5,
        w_angvel_upright=0.03,
    ),
    3: CurriculumStageConfig(
        stage=3,
        name="stage3_upright_stand_hold",
        w_height=3.8,
        w_upright=3.2,
        w_feet=0.65,
        w_prior=0.10,
        w_crouch_bonus=1.2,
        w_stand_bonus=5.0,
        w_hold_streak=1.50,
        w_smooth=0.055,
        w_torque=2.5e-5,
        w_angvel_upright=0.06,
    ),
}


def sha256_file_14b(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class StandupKeyframePriorV14:
    """Smooth C1-continuous nominal stand-up keyframe generator resolved strictly by `joint_name_to_idx`."""

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        q_stand: Sequence[float],
        joint_limits_low: Sequence[float],
        joint_limits_high: Sequence[float],
        *,
        margin_rad: float = 0.03,
    ) -> None:
        self.name_to_idx: Dict[str, int] = {str(k): int(v) for k, v in joint_name_to_idx.items()}
        self.num_joints = len(self.name_to_idx)
        self.q_stand = np.asarray(q_stand, dtype=np.float32).reshape(self.num_joints).copy()
        self.q_low = np.asarray(joint_limits_low, dtype=np.float32).reshape(self.num_joints).copy()
        self.q_high = np.asarray(joint_limits_high, dtype=np.float32).reshape(self.num_joints).copy()

        lo_safe = np.minimum(self.q_low + float(margin_rad), self.q_high)
        hi_safe = np.maximum(self.q_high - float(margin_rad), self.q_low)
        self._phases: list[float] = []
        self._poses: list[np.ndarray] = []
        for ph, overrides in KEYFRAME_SPECS_14B:
            pose = self.q_stand.copy()
            for jname, val in overrides.items():
                if jname in self.name_to_idx:
                    idx = self.name_to_idx[jname]
                    pose[idx] = float(val)
            pose = np.clip(pose, lo_safe, hi_safe).astype(np.float32)
            self._phases.append(float(ph))
            self._poses.append(pose)

    def evaluate(self, phase_clock: float) -> np.ndarray:
        """Evaluate smooth cosine-eased nominal joint posture `q_prior(phase)` for `phase in [0, 1]`."""
        ph = float(np.clip(phase_clock, 0.0, 1.0))
        if ph <= self._phases[0]:
            return self._poses[0].copy()
        if ph >= self._phases[-1]:
            return self._poses[-1].copy()
        for i in range(len(self._phases) - 1):
            p0, p1 = self._phases[i], self._phases[i + 1]
            if p0 <= ph <= p1:
                u = (ph - p0) / max(p1 - p0, 1e-6)
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                return ((1.0 - s) * self._poses[i] + s * self._poses[i + 1]).astype(np.float32)
        return self._poses[-1].copy()


def compute_phase_clock_v14(
    ep_step: int,
    step_dt_s: float,
    *,
    traj_duration_s: float = STANDUP_TRAJ_DURATION_S_14B,
) -> float:
    """Compute normalized `[0, 1]` stand-up trajectory phase strictly from step count & `step_dt_s`."""
    t_s = max(0.0, float(ep_step) * float(step_dt_s))
    return float(np.clip(t_s / max(float(traj_duration_s), 1e-4), 0.0, 1.0))


def compute_residual_joint_target_v14(
    q_prior: np.ndarray,
    action_norm: np.ndarray,
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    delta_scale: float = STANDUP_RESIDUAL_DELTA_SCALE_14B,
) -> np.ndarray:
    """Compute bounded residual PD joint position target `clip(q_prior + delta_scale * a, lo, hi)`."""
    a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    qp = np.asarray(q_prior, dtype=np.float32)
    lo = np.asarray(joint_limits_low, dtype=np.float32)
    hi = np.asarray(joint_limits_high, dtype=np.float32)
    return np.clip(qp + float(delta_scale) * a, lo, hi).astype(np.float32)


def build_nonprivileged_standup_obs_v14(
    q: np.ndarray,
    qdot: np.ndarray,
    q_prior: np.ndarray,
    base_quat_wxyz: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    prev_action: np.ndarray,
    phase_clock: float,
) -> np.ndarray:
    """Build strictly non-privileged `(3*N + 9)` proprioceptive + phase-clock observation.

    ZERO global `x/y/z`, ZERO `pelvis_z`, ZERO obstacle coordinates!
    Layout:
      [0 : N]       : clipped (q - q_prior)
      [N : 2N]      : clipped (qdot * 0.1)
      [2N : 2N+3]   : projected_gravity (body frame, from onboard IMU quat)
      [2N+3 : 2N+6] : clipped (body_gyro * 0.25)
      [2N+6 : 3N+6] : clipped prev_action
      [3N+6 : 3N+9] : [phase, sin(pi * phase), cos(pi * phase)]
    """
    q_arr = np.asarray(q, dtype=np.float32).reshape(-1)
    qd_arr = np.asarray(qdot, dtype=np.float32).reshape(-1)
    qp_arr = np.asarray(q_prior, dtype=np.float32).reshape(-1)
    pa_arr = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if not (q_arr.size == qd_arr.size == qp_arr.size == pa_arr.size):
        raise ValueError("Joint array size mismatch in build_nonprivileged_standup_obs_v14")
    proj_g = quat_rotate_inverse_wxyz(base_quat_wxyz, GRAVITY_VEC)
    gyro = np.clip(np.asarray(body_gyro_rad_s, dtype=np.float32).reshape(3) * 0.25, -4.0, 4.0)
    ph = float(np.clip(phase_clock, 0.0, 1.0))
    ph_feat = np.array([ph, math.sin(math.pi * ph), math.cos(math.pi * ph)], dtype=np.float32)
    return np.concatenate(
        [
            np.clip(q_arr - qp_arr, -3.5, 3.5),
            np.clip(qd_arr * 0.1, -4.0, 4.0),
            proj_g,
            gyro,
            np.clip(pa_arr, -1.0, 1.0),
            ph_feat,
        ],
        axis=0,
    ).astype(np.float32)


def select_curriculum_stage_v14(
    env_steps_done: int,
    mean_max_pelvis_z_m: float,
    baseline_start_z_m: float,
) -> CurriculumStageConfig:
    """HoST-style 3-stage curriculum scheduler advancing on BOTH height progress and step budget."""
    steps = int(env_steps_done)
    mz = float(mean_max_pelvis_z_m)
    base_z = float(baseline_start_z_m)
    net_gain = mz - base_z

    if mz >= 0.62 or steps >= 1_000_000:
        return CURRICULUM_STAGES_14B[3]
    if mz >= 0.42 or net_gain >= 0.28 or steps >= 400_000:
        return CURRICULUM_STAGES_14B[2]
    return CURRICULUM_STAGES_14B[1]


def compute_standup_step_reward_v14(
    pelvis_z_m: float,
    projected_gravity_z: float,
    foot_contact_count: int,
    q_curr: np.ndarray,
    q_prior: np.ndarray,
    action: np.ndarray,
    prev_action: np.ndarray,
    torques: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    *,
    baseline_start_z_m: float,
    curriculum_stage: int = 1,
    hold_steps: int = 0,
    required_hold_steps: int = 125,
    target_z_m: float = 0.76,
) -> Dict[str, float]:
    """HoST-style staged stand-up shaping reward using dynamic empirical `baseline_start_z_m`."""
    st_cfg = CURRICULUM_STAGES_14B.get(int(curriculum_stage), CURRICULUM_STAGES_14B[1])
    denom = max(float(target_z_m) - float(baseline_start_z_m), 0.15)
    z_prog = float(np.clip((float(pelvis_z_m) - float(baseline_start_z_m)) / denom, 0.0, 1.15))
    r_height = st_cfg.w_height * z_prog

    upright = float(np.clip(-float(projected_gravity_z), -1.0, 1.0))
    r_upright = st_cfg.w_upright * max(0.0, (upright + 0.15) / 1.15)

    # Planted feet bonus (strictly real foot bodies touching floor)
    r_feet = st_cfg.w_feet * min(int(foot_contact_count), 2)

    # Soft prior tracking bonus (stronger in Stage 1 to bootstrap tuck/push, fades in Stage 3)
    dq_prior = np.asarray(q_curr, dtype=np.float32) - np.asarray(q_prior, dtype=np.float32)
    r_prior = st_cfg.w_prior * math.exp(-1.5 * float(np.mean(dq_prior * dq_prior)))

    # Stage-gated intermediate crouch & full upright stand bonuses
    is_crouch = (float(pelvis_z_m) >= 0.48) and (upright >= math.cos(math.radians(38.0)))
    is_upright = (float(pelvis_z_m) >= STANDUP_SUCCESS_PELVIS_Z_M) and (
        upright >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG))
    )
    r_crouch_bonus = st_cfg.w_crouch_bonus if is_crouch else 0.0
    r_stand_bonus = st_cfg.w_stand_bonus if is_upright else 0.0
    r_hold = st_cfg.w_hold_streak * min(float(hold_steps) / max(float(required_hold_steps), 1.0), 1.0) if is_upright else 0.0

    # Smoothness, torque & upright angular velocity damping regularization
    da = np.asarray(action, dtype=np.float32) - np.asarray(prev_action, dtype=np.float32)
    p_smooth = -st_cfg.w_smooth * float(np.mean(da * da))
    p_torque = -st_cfg.w_torque * float(np.mean(np.asarray(torques, dtype=np.float32) ** 2))
    gyro_sq = float(np.sum(np.asarray(body_gyro_rad_s, dtype=np.float32) ** 2))
    p_angvel = -st_cfg.w_angvel_upright * min(gyro_sq, 25.0) if is_crouch else 0.0

    total = r_height + r_upright + r_feet + r_prior + r_crouch_bonus + r_stand_bonus + r_hold + p_smooth + p_torque + p_angvel
    return {
        "total": float(total),
        "r_height": float(r_height),
        "r_upright": float(r_upright),
        "r_feet": float(r_feet),
        "r_prior": float(r_prior),
        "r_crouch_bonus": float(r_crouch_bonus),
        "r_stand_bonus": float(r_stand_bonus),
        "r_hold": float(r_hold),
        "p_smooth": float(p_smooth),
        "p_torque": float(p_torque),
        "p_angvel": float(p_angvel),
        "curriculum_stage": float(st_cfg.stage),
    }


def should_abort_standup_ppo_v14(
    env_steps_done: int,
    mean_max_pelvis_z_m: float,
    baseline_start_z_m: float,
    *,
    check_at_steps: int = EARLY_STOP_MIN_STEPS_14B,
    min_delta_z_m: float = EARLY_STOP_MIN_DELTA_Z_M_14B,
) -> Tuple[bool, str]:
    """Dynamic `baseline_start_z` early-stop guard (P1-7 fix — NEVER hardcodes `0.30 m`!).

    Aborts ONLY after `env_steps_done >= check_at_steps` (default `1,200,000`) AND when net
    climb `delta_z = mean_max_pelvis_z_m - baseline_start_z_m < min_delta_z_m`.
    """
    steps = int(env_steps_done)
    if steps < int(check_at_steps):
        return False, f"before_check_window:{steps}<{int(check_at_steps)}"
    delta_z = float(mean_max_pelvis_z_m) - float(baseline_start_z_m)
    if delta_z < float(min_delta_z_m):
        return (
            True,
            f"flat_progress:delta_z={delta_z:.4f}m<{float(min_delta_z_m):.4f}m"
            f"(mean_max_z={float(mean_max_pelvis_z_m):.4f}m,baseline_start_z={float(baseline_start_z_m):.4f}m)"
            f"_at_{steps}_steps",
        )
    return (
        False,
        f"ok:delta_z={delta_z:.4f}m(mean_max_z={float(mean_max_pelvis_z_m):.4f}m,baseline_start_z={float(baseline_start_z_m):.4f}m)",
    )


if _HAS_TORCH:

    class StandupActorCriticV14(nn.Module):
        """Compact LayerNorm-ELU residual actor-critic for 29-DoF G1 HoST-curriculum stand-up PPO."""

        def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.act_dim = int(act_dim)
            self.actor_net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden // 2),
                nn.ELU(),
                nn.Linear(hidden // 2, act_dim),
            )
            self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))
            self.critic_net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, 1),
            )
            # Zero-init final actor layer so policy starts smoothly on the nominal keyframe prior!
            nn.init.zeros_(self.actor_net[-1].weight)
            nn.init.zeros_(self.actor_net[-1].bias)

        def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            mu = torch.tanh(self.actor_net(obs))
            val = self.critic_net(obs).squeeze(-1)
            return mu, val

        def get_action_and_value(
            self, obs: torch.Tensor, action: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mu, val = self.forward(obs)
            std = torch.exp(self.log_std.clamp(-3.0, -0.25))
            dist = Normal(mu, std)
            if action is None:
                action = dist.sample().clamp(-1.0, 1.0)
            logp = dist.log_prob(action).sum(dim=-1)
            ent = dist.entropy().sum(dim=-1)
            return action, logp, ent, val

        @torch.no_grad()
        def act_deterministic(self, obs_np: np.ndarray, device: torch.device) -> np.ndarray:
            t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).unsqueeze(0).to(device)
            mu, _ = self.forward(t)
            return mu.squeeze(0).cpu().numpy().astype(np.float32)


def save_standup_checkpoint_v14(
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
    sha = sha256_file_14b(ckpt_path)
    info = {
        "ckpt_file": ckpt_path.name,
        "sha256": sha,
        "bytes": int(ckpt_path.stat().st_size),
        **(dict(meta) if meta else {}),
    }
    meta_path = ckpt_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_standup_checkpoint_v14(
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
    got_sha = sha256_file_14b(ckpt_path)
    if expected_sha256 and not got_sha.startswith(str(expected_sha256)):
        raise RuntimeError(f"Stand-up checkpoint SHA-256 mismatch: got={got_sha}, expected_prefix={expected_sha256}")
    sd = safetensors_load(str(ckpt_path), device="cpu")
    actor_critic.load_state_dict(sd)
    actor_critic.to(device).eval()
    return got_sha


__all__ = [
    "CURRICULUM_STAGES_14B",
    "CurriculumStageConfig",
    "EARLY_STOP_MIN_DELTA_Z_M_14B",
    "EARLY_STOP_MIN_STEPS_14B",
    "FRICTION_DR_RANGE_14B",
    "KEYFRAME_SPECS_14B",
    "STANDUP_EPISODE_DURATION_S_14B",
    "STANDUP_HOLD_DURATION_S",
    "STANDUP_RESIDUAL_DELTA_SCALE_14B",
    "STANDUP_SUCCESS_PELVIS_Z_M",
    "STANDUP_SUCCESS_TILT_DEG",
    "STANDUP_TRAJ_DURATION_S_14B",
    "StandupDRSample",
    "StandupKeyframePriorV14",
    "TORSO_MASS_DR_RANGE_14B",
    "build_nonprivileged_standup_obs_v14",
    "compute_gae_advantages",
    "compute_phase_clock_v14",
    "compute_residual_joint_target_v14",
    "compute_standup_step_reward_v14",
    "count_foot_floor_contacts",
    "load_standup_checkpoint_v14",
    "sample_physics_dr",
    "save_standup_checkpoint_v14",
    "select_curriculum_stage_v14",
    "sha256_file_14b",
    "should_abort_standup_ppo_v14",
]
if _HAS_TORCH:
    __all__.append("StandupActorCriticV14")
