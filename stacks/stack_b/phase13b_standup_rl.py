#!/usr/bin/env python3
"""Phase 13B Closed-Loop Whole-Body RL Stand-Up Policy (Unitree G1 29-DoF + Physics DR).

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
Replaces Phase 12C's failed open-loop 3-phase PD stand-up (`0/12`, tilt `87.1-99.5 deg`).

Key design invariants (aligned with Supervisor Guardrail #4):
  1. PD joint-position-target action space:
       `tau = clip(kp * (q_ref + action_scale * a - q) - kd * qdot, -tau_lim, tau_lim)`
  2. Strictly privileged-free proprioceptive observation (`93D` for 29-DoF G1):
       `[q - q_stand, qdot * 0.1, projected_gravity (3), body_gyro (3), prev_action (29)]`
     NO global x/y/z or pelvis height inside policy observations!
  3. Initialized from actual post-STO (`>= 4.34 s` unbraked QDDSeated) fallen/seated rollouts.
  4. Physics Domain Randomization: floor friction `mu in [0.35, 1.0]`, torso mass `+-10%`.
  5. Early fail-fast progress check (`should_abort_standup_ppo`) to save Colab CU on flat runs.
  6. Joint indices resolved exclusively via `joint_name_to_idx` (zero hardcoded indices).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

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

GRAVITY_VEC = np.array([0.0, 0.0, -1.0], dtype=np.float32)
FRICTION_DR_RANGE_13B: Tuple[float, float] = (0.35, 1.00)
TORSO_MASS_DR_RANGE_13B: Tuple[float, float] = (0.90, 1.10)
STANDUP_SUCCESS_PELVIS_Z_M = 0.72
STANDUP_SUCCESS_TILT_DEG = 25.0
STANDUP_HOLD_DURATION_S = 1.0


@dataclass(frozen=True)
class StandupDRSample:
    floor_friction: float
    torso_mass_scale: float
    seed: int


def sample_physics_dr(
    rng: np.random.Generator,
    *,
    friction_range: Tuple[float, float] = FRICTION_DR_RANGE_13B,
    mass_range: Tuple[float, float] = TORSO_MASS_DR_RANGE_13B,
    seed: int = 0,
) -> StandupDRSample:
    mu = float(rng.uniform(friction_range[0], friction_range[1]))
    ms = float(rng.uniform(mass_range[0], mass_range[1]))
    return StandupDRSample(floor_friction=round(mu, 4), torso_mass_scale=round(ms, 4), seed=int(seed))


def quat_rotate_inverse_wxyz(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world-frame vector `v` into body frame using unit quaternion `[w, x, y, z]`."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.asarray(v, dtype=np.float32)
    q = q / n
    w, xyz = q[0], q[1:4]
    vec = np.asarray(v, dtype=np.float64)
    a = vec * (2.0 * w * w - 1.0)
    b = np.cross(xyz, vec) * (2.0 * w)
    c = xyz * (2.0 * float(np.dot(xyz, vec)))
    # Inverse rotation negates the cross product term
    return (a - b + c).astype(np.float32)


def build_nonprivileged_standup_obs(
    q: np.ndarray,
    qdot: np.ndarray,
    q_stand: np.ndarray,
    base_quat_wxyz: np.ndarray,
    body_gyro_rad_s: np.ndarray,
    prev_action: np.ndarray,
) -> np.ndarray:
    """Build strictly privileged-free `(3*N + 6)` proprioception vector.

    Explicitly excludes global `x, y, z` / `pelvis_z` / ground-truth obstacle positions!
    """
    q_arr = np.asarray(q, dtype=np.float32).reshape(-1)
    qd_arr = np.asarray(qdot, dtype=np.float32).reshape(-1)
    qs_arr = np.asarray(q_stand, dtype=np.float32).reshape(-1)
    pa_arr = np.asarray(prev_action, dtype=np.float32).reshape(-1)
    if not (q_arr.size == qd_arr.size == qs_arr.size == pa_arr.size):
        raise ValueError("Joint array size mismatch in build_nonprivileged_standup_obs")
    proj_g = quat_rotate_inverse_wxyz(base_quat_wxyz, GRAVITY_VEC)
    gyro = np.clip(np.asarray(body_gyro_rad_s, dtype=np.float32).reshape(3) * 0.25, -4.0, 4.0)
    obs = np.concatenate(
        [
            np.clip(q_arr - qs_arr, -3.5, 3.5),
            np.clip(qd_arr * 0.1, -4.0, 4.0),
            proj_g,
            gyro,
            np.clip(pa_arr, -1.0, 1.0),
        ],
        axis=0,
    ).astype(np.float32)
    return obs


def compute_pd_position_target_torques(
    action_norm: np.ndarray,
    q: np.ndarray,
    qdot: np.ndarray,
    q_ref: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    tau_limit: np.ndarray,
    *,
    action_scale: float = 0.45,
) -> np.ndarray:
    """PD joint-position-target control law (stable for contact-rich RL stand-up)."""
    a = np.clip(np.asarray(action_norm, dtype=np.float32), -1.0, 1.0)
    q_des = np.asarray(q_ref, dtype=np.float32) + float(action_scale) * a
    tau = np.asarray(kp, dtype=np.float32) * (q_des - np.asarray(q, dtype=np.float32)) - np.asarray(kd, dtype=np.float32) * np.asarray(qdot, dtype=np.float32)
    lim = np.asarray(tau_limit, dtype=np.float32)
    return np.clip(tau, -lim, lim).astype(np.float32)


def compute_standup_step_reward(
    pelvis_z_m: float,
    projected_gravity_z: float,
    foot_contact_count: int,
    action: np.ndarray,
    prev_action: np.ndarray,
    torques: np.ndarray,
    *,
    target_z_m: float = 0.76,
    seated_z_m: float = 0.30,
) -> Dict[str, float]:
    """Staged dense shaping reward encouraging smooth upright recovery without jumping."""
    # Progress from seated/fallen (~0.30 m) toward standing (~0.76 m)
    z_prog = float(np.clip((pelvis_z_m - seated_z_m) / max(target_z_m - seated_z_m, 1e-4), 0.0, 1.15))
    r_height = 2.5 * z_prog
    # Uprightness: projected_gravity_z == -1.0 when perfectly upright
    upright = float(np.clip(-projected_gravity_z, -1.0, 1.0))
    r_upright = 2.0 * max(0.0, (upright + 0.2) / 1.2)
    # Gate bonus upright reward once torso lifts above knee height
    r_stand_bonus = 3.0 if (pelvis_z_m >= STANDUP_SUCCESS_PELVIS_Z_M and upright >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG))) else 0.0
    # Encourage planted feet rather than flailing airborne
    r_feet = 0.35 * min(int(foot_contact_count), 2)
    # Smoothness & torque regularization
    da = np.asarray(action, dtype=np.float32) - np.asarray(prev_action, dtype=np.float32)
    p_smooth = -0.04 * float(np.mean(da * da))
    p_torque = -2e-5 * float(np.mean(np.asarray(torques, dtype=np.float32) ** 2))
    total = r_height + r_upright + r_stand_bonus + r_feet + p_smooth + p_torque
    return {
        "total": float(total),
        "r_height": float(r_height),
        "r_upright": float(r_upright),
        "r_stand_bonus": float(r_stand_bonus),
        "r_feet": float(r_feet),
        "p_smooth": float(p_smooth),
        "p_torque": float(p_torque),
    }


def compute_gae_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    last_value: float = 0.0,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GAE(gamma, lambda) with strict `done` masking (ZERO cross-episode return leakage!)."""
    r = np.asarray(rewards, dtype=np.float32)
    v = np.asarray(values, dtype=np.float32)
    d = np.asarray(dones, dtype=np.float32)
    if not (r.size == v.size == d.size):
        raise ValueError(f"Mismatched GAE buffers: {r.shape}, {v.shape}, {d.shape}")
    adv = np.zeros_like(r)
    gae = 0.0
    for t in reversed(range(r.size)):
        non_term = 1.0 - d[t]
        next_val = float(last_value) if t == (r.size - 1) else float(v[t + 1])
        delta = float(r[t]) + float(gamma) * next_val * non_term - float(v[t])
        gae = delta + float(gamma) * float(lam) * non_term * gae
        adv[t] = gae
    ret = adv + v
    return adv, ret


def count_foot_floor_contacts(
    model: Any,
    data: Any,
    left_foot_bid: int,
    right_foot_bid: int,
) -> int:
    """Count distinct planted feet (`0`, `1`, or `2`) touching floor — NEVER counts head/pelvis!"""
    left_hit = False
    right_hit = False
    for i in range(int(data.ncon)):
        con = data.contact[i]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        if b1 == left_foot_bid or b2 == left_foot_bid:
            left_hit = True
        if b1 == right_foot_bid or b2 == right_foot_bid:
            right_hit = True
        if left_hit and right_hit:
            break
    return int(left_hit) + int(right_hit)


def should_abort_standup_ppo(
    env_steps_done: int,
    mean_max_pelvis_z_m: float,
    initial_seated_z_m: float,
    *,
    check_at_steps: int = 800_000,
    min_gain_m: float = 0.06,
) -> Tuple[bool, str]:
    """Fail-fast guard: abort flat PPO runs that fail to climb pelvis height early."""
    if env_steps_done < check_at_steps:
        return False, "before_check_window"
    gain = float(mean_max_pelvis_z_m) - float(initial_seated_z_m)
    if gain < float(min_gain_m):
        return True, f"flat_progress:gain={gain:.3f}m<{min_gain_m:.3f}m_at_{env_steps_done}_steps"
    return False, f"ok:gain={gain:.3f}m"


if _HAS_TORCH:

    class StandupActorCritic(nn.Module):
        """Compact LayerNorm-MLP actor-critic for 29-DoF G1 closed-loop stand-up PPO."""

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
            self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))
            self.critic_net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.ELU(),
                nn.Linear(hidden, 1),
            )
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
            std = torch.exp(self.log_std.clamp(-3.0, -0.3))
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


def build_default_g1_standup_gains(joint_name_to_idx: Mapping[str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Named PD gains & torque limits derived purely from `joint_name_to_idx`."""
    n = len(joint_name_to_idx)
    kp = np.full(n, 60.0, dtype=np.float32)
    kd = np.full(n, 2.5, dtype=np.float32)
    tau_lim = np.full(n, 25.0, dtype=np.float32)
    for name, idx in joint_name_to_idx.items():
        nl = name.lower()
        if "hip_pitch" in nl or "knee" in nl:
            kp[idx], kd[idx], tau_lim[idx] = 160.0, 6.0, 120.0
        elif "hip_roll" in nl or "hip_yaw" in nl:
            kp[idx], kd[idx], tau_lim[idx] = 120.0, 5.0, 88.0
        elif "ankle" in nl:
            kp[idx], kd[idx], tau_lim[idx] = 55.0, 2.5, 45.0
        elif "waist" in nl:
            kp[idx], kd[idx], tau_lim[idx] = 140.0, 5.5, 88.0
        elif "shoulder" in nl or "elbow" in nl:
            kp[idx], kd[idx], tau_lim[idx] = 45.0, 2.0, 25.0
    return kp, kd, tau_lim
