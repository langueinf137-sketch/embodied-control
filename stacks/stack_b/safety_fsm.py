#!/usr/bin/env python3
"""Soft Safety Envelope & Bipedal STO Fail-Passive Graded Degradation State Machine (Wave 1 P1-15 Fix).

Architecture (IEC 61800-5-2 / ISO 10218-1 adapted for bipedal humanoids):
  NORMAL
    -> TIER1_SLS_SLT       (Safe Limited Speed / Safe Limited Torque; runs in S0 50 Hz local loop <20 ms latency;
                            non-latched soft-envelope activations on >35 N external wrench recover cleanly)
    -> TIER2_SS2_SS1_SQUAT (Controlled CoM-over-foot balanced crouch lowering CoM ~22 cm into MRC;
                            uses simulator subtree_com + elevated PD stance stiffness > m*g*h threshold)
    -> TIER3_STO_BRAKE     (C0-continuous torque handoff to Safe Torque Off + ASSUMED mechanical brake hold)

HONEST HARDWARE BOUNDARY NOTE:
  - Tier 3 `mechanical_brake` mode simulates 29-DoF spring-applied power-off brakes (`kp_scale=12.0, kd_scale=10.0`).
  - Real Unitree G1 QDD actuators do NOT include full 29-DoF spring-applied mechanical brakes; true unbraked QDD
    hardware requires a physical ground-contact kneeling/seated MRC (evaluated explicitly via `qdd_unbraked_damping`
    mode in our A/B stress suite to prevent overclaiming!).

All joint references strictly use `joint_name_to_idx` (zero hardcoded 23/29-DoF array indices).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional

import numpy as np


class SafetyTier(IntEnum):
    NORMAL = 0
    TIER1_SLS_SLT = 1
    TIER2_SS2_SS1_SQUAT = 2
    TIER3_STO_BRAKE = 3


TIER_NAMES: Dict[SafetyTier, str] = {
    SafetyTier.NORMAL: "NORMAL",
    SafetyTier.TIER1_SLS_SLT: "Tier1_SLS_SLT",
    SafetyTier.TIER2_SS2_SS1_SQUAT: "Tier2_SS2_SS1_Squat_MRC",
    SafetyTier.TIER3_STO_BRAKE: "Tier3_STO_Brake",
}


@dataclass
class SafetyConfig:
    # S0 50 Hz local soft envelope thresholds (20 ms cycle -> <50 ms hard E-Stop trigger latency)
    soft_tilt_deg: float = 18.0
    critical_tilt_deg: float = 42.0
    max_rpc_age_ms: float = 150.0
    critical_rpc_age_ms: float = 260.0  # Watchdog E-Stop if S1 link silent > 260 ms
    soft_wrench_n: float = 35.0
    # Tier 1 SLS/SLT limits (active during unmasked 40 N pushes & E-Stop deceleration)
    sls_max_vx: float = 0.45
    sls_max_vy: float = 0.20
    sls_max_wz: float = 0.30
    slt_torque_scale: float = 0.90
    tier1_min_decel_s: float = 0.85
    tier1_max_decel_s: float = 1.65
    tier1_stop_speed_mps: float = 0.12
    tier1_stop_yaw_rps: float = 0.35
    tier1_recover_s: float = 0.45
    # Tier 2 SS2/SS1 controlled squat (kp > m*g*h inverted-pendulum threshold)
    squat_duration_s: float = 1.45
    squat_settle_steps: int = 15  # 0.30 s @ 50 Hz
    squat_kp_scale: float = 2.8
    squat_kd_scale: float = 2.4
    squat_torque_scale: float = 0.92
    mrc_target_com_x_m: float = 0.025
    mrc_max_lin_vel: float = 0.07
    mrc_max_ang_vel: float = 0.32
    mrc_max_tilt_deg: float = 16.0
    # Tier 3 mode:
    #   "assumed_mechanical_brake" -> spring-applied brake hold (requires brake hardware; NOT standard G1 QDD)
    #   "qdd_unbraked_damping"     -> realistic unbraked G1 QDD passive back-EMF damping after crouch (kp=0)
    tier3_mode: str = "assumed_mechanical_brake"
    brake_kp_scale: float = 12.0
    brake_kd_scale: float = 10.0
    brake_torque_scale: float = 1.0
    qdd_passive_kd_scale: float = 1.5
    qdd_passive_torque_scale: float = 0.30


@dataclass
class SafetyStepResult:
    tier: SafetyTier
    tier_name: str
    cmd_vel_safe: np.ndarray
    q_des_override: Optional[np.ndarray]
    torque_scale: float
    kp_scale: float
    kd_scale: float
    sto_active_drive_off: bool
    brake_engaged: bool
    squat_alpha: float
    reason: str


class BipedalSafetyStateMachine:
    """S0-local 50 Hz Graded Fail-Passive state machine using explicit joint_name_to_idx."""

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        cfg: Optional[SafetyConfig] = None,
    ) -> None:
        self.name_to_idx: Dict[str, int] = {str(k): int(v) for k, v in joint_name_to_idx.items()}
        self.num_joints = len(self.name_to_idx)
        self.q_default = np.asarray(default_joint_pos, dtype=np.float32).copy()
        self.q_low = np.asarray(joint_limits_low, dtype=np.float32).copy()
        self.q_high = np.asarray(joint_limits_high, dtype=np.float32).copy()
        self.cfg = cfg or SafetyConfig()

        self.q_squat_mrc = self._build_named_squat_pose()

        self.tier: SafetyTier = SafetyTier.NORMAL
        self.tier_enter_t: float = 0.0
        self.estop_latched: bool = False
        self.estop_trigger_t: Optional[float] = None
        self.trigger_reason: str = "nominal"
        self.q_squat_start: Optional[np.ndarray] = None
        self.q_brake_hold: Optional[np.ndarray] = None
        self._last_tier2_q_des: Optional[np.ndarray] = None
        self._healthy_since_t: Optional[float] = None
        self._settled_steps: int = 0
        self.transitions: List[Dict[str, Any]] = []

    def _build_named_squat_pose(self) -> np.ndarray:
        """Build a statically balanced low-CoM Unitree G1 crouch pose strictly by joint name."""
        q = self.q_default.copy()
        named_targets = {
            "left_hip_pitch_joint": -0.80,
            "right_hip_pitch_joint": -0.80,
            "left_hip_roll_joint": 0.04,
            "right_hip_roll_joint": -0.04,
            "left_hip_yaw_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "left_knee_joint": 1.64,
            "right_knee_joint": 1.64,
            "left_ankle_pitch_joint": -0.84,
            "right_ankle_pitch_joint": -0.84,
            "left_ankle_roll_joint": -0.04,
            "right_ankle_roll_joint": 0.04,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.02,
            "left_shoulder_pitch_joint": -0.25,
            "right_shoulder_pitch_joint": -0.25,
            "left_shoulder_roll_joint": 0.18,
            "right_shoulder_roll_joint": -0.18,
            "left_elbow_joint": 0.85,
            "right_elbow_joint": 0.85,
        }
        for jname, val in named_targets.items():
            if jname in self.name_to_idx:
                idx = self.name_to_idx[jname]
                q[idx] = float(np.clip(val, self.q_low[idx] + 0.04, self.q_high[idx] - 0.04))
        return q

    def reset(self) -> None:
        self.tier = SafetyTier.NORMAL
        self.tier_enter_t = 0.0
        self.estop_latched = False
        self.estop_trigger_t = None
        self.trigger_reason = "nominal"
        self.q_squat_start = None
        self.q_brake_hold = None
        self._last_tier2_q_des = None
        self._healthy_since_t = None
        self._settled_steps = 0
        self.transitions = []

    def _transition(self, new_tier: SafetyTier, sim_t: float, reason: str, q_curr: np.ndarray) -> None:
        if new_tier == self.tier:
            return
        self.transitions.append(
            {
                "t_s": round(float(sim_t), 4),
                "from": TIER_NAMES[self.tier],
                "to": TIER_NAMES[new_tier],
                "reason": reason,
            }
        )
        self.tier = new_tier
        self.tier_enter_t = float(sim_t)
        self.trigger_reason = reason
        if new_tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
            self.q_squat_start = np.asarray(q_curr, dtype=np.float32).copy()
            self._settled_steps = 0
        elif new_tier == SafetyTier.TIER3_STO_BRAKE:
            q_now = np.asarray(q_curr, dtype=np.float32)
            q_ref = self._last_tier2_q_des if self._last_tier2_q_des is not None else q_now
            if self.cfg.tier3_mode == "assumed_mechanical_brake":
                ratio = float(self.cfg.squat_kp_scale / max(self.cfg.brake_kp_scale, 1e-6))
                self.q_brake_hold = (q_now + ratio * (q_ref - q_now)).astype(np.float32)
            else:
                self.q_brake_hold = q_now.copy()

    def _apply_com_balance_trim(
        self,
        q_target: np.ndarray,
        com_rel_foot_xy_body: np.ndarray,
        base_lin_vel: np.ndarray,
        roll_rad: float,
        pitch_rad: float,
        ang_vel_body: np.ndarray,
    ) -> np.ndarray:
        """Closed-loop CoM-over-support-polygon balance trim strictly by joint name."""
        q = q_target.copy()
        dx_b = float(com_rel_foot_xy_body[0]) - self.cfg.mrc_target_com_x_m
        dy_b = float(com_rel_foot_xy_body[1])

        ap_fb = float(
            np.clip(
                3.2 * dx_b + 0.85 * float(base_lin_vel[0]) + 0.35 * pitch_rad + 0.10 * float(ang_vel_body[1]),
                -0.45,
                0.45,
            )
        )
        ar_fb = float(
            np.clip(
                -2.5 * dy_b - 0.55 * float(base_lin_vel[1]) - 0.35 * roll_rad - 0.08 * float(ang_vel_body[0]),
                -0.25,
                0.25,
            )
        )
        hp_fb = float(np.clip(-0.40 * pitch_rad - 0.08 * float(ang_vel_body[1]), -0.25, 0.25))

        for side in ("left", "right"):
            for jname, delta in (
                (f"{side}_ankle_pitch_joint", ap_fb),
                (f"{side}_ankle_roll_joint", ar_fb),
                (f"{side}_hip_pitch_joint", hp_fb),
            ):
                if jname in self.name_to_idx:
                    i = self.name_to_idx[jname]
                    q[i] = float(np.clip(q[i] + delta, self.q_low[i], self.q_high[i]))
        return q

    def step(
        self,
        *,
        sim_t: float,
        cmd_vel_raw: np.ndarray,
        q_curr: np.ndarray,
        base_pos: np.ndarray,
        base_lin_vel: np.ndarray,
        base_ang_vel: np.ndarray,
        roll_rad: float,
        pitch_rad: float,
        com_rel_foot_xy_body: Optional[np.ndarray] = None,
        rpc_age_ms: float = 0.0,
        ext_wrench_n: float = 0.0,
        estop_trigger: bool = False,
        estop_reason: str = "",
    ) -> SafetyStepResult:
        cmd_raw = np.asarray(cmd_vel_raw, dtype=np.float32).copy()
        tilt_deg = math.degrees(math.hypot(roll_rad, pitch_rad))
        speed_xy = float(math.hypot(base_lin_vel[0], base_lin_vel[1]))
        yaw_rate = abs(float(base_ang_vel[2]))
        speed_norm = float(np.linalg.norm(base_lin_vel))
        omega_norm = float(np.linalg.norm(base_ang_vel))
        com_rel = (
            np.asarray(com_rel_foot_xy_body, dtype=np.float32)
            if com_rel_foot_xy_body is not None
            else np.array([self.cfg.mrc_target_com_x_m, 0.0], dtype=np.float32)
        )

        # S0 local 50 Hz immediate E-Stop latch (< 20 ms cycle latency!)
        if estop_trigger and not self.estop_latched:
            self.estop_latched = True
            self.estop_trigger_t = float(sim_t)
            reason = estop_reason or "s0_local_estop_trigger"
            if self.tier == SafetyTier.NORMAL:
                self._transition(SafetyTier.TIER1_SLS_SLT, sim_t, reason, q_curr)
            else:
                self.trigger_reason = reason
                self.tier_enter_t = float(sim_t)

        # Local S0 RPC watchdog & critical tilt latching (works from NORMAL or non-latched Tier 1)
        if not self.estop_latched:
            if rpc_age_ms >= self.cfg.critical_rpc_age_ms:
                self.estop_latched = True
                self.estop_trigger_t = float(sim_t)
                reason = f"s0_rpc_watchdog_timeout_{rpc_age_ms:.0f}ms"
                if self.tier == SafetyTier.NORMAL:
                    self._transition(SafetyTier.TIER1_SLS_SLT, sim_t, reason, q_curr)
                else:
                    self.trigger_reason = reason
                    self.tier_enter_t = float(sim_t)
            elif tilt_deg > self.cfg.critical_tilt_deg:
                self.estop_latched = True
                self.estop_trigger_t = float(sim_t)
                reason = f"s0_critical_tilt_{tilt_deg:.1f}deg"
                if self.tier == SafetyTier.NORMAL:
                    self._transition(SafetyTier.TIER1_SLS_SLT, sim_t, reason, q_curr)
                else:
                    self.trigger_reason = reason
                    self.tier_enter_t = float(sim_t)

        # Non-latched soft envelope trigger (unmasked ext_wrench_n > 35 N / soft tilt / RPC jitter)
        if self.tier == SafetyTier.NORMAL and not self.estop_latched:
            if (
                tilt_deg > self.cfg.soft_tilt_deg
                or rpc_age_ms > self.cfg.max_rpc_age_ms
                or ext_wrench_n > self.cfg.soft_wrench_n
            ):
                reason = (
                    f"soft_tilt_{tilt_deg:.1f}deg"
                    if tilt_deg > self.cfg.soft_tilt_deg
                    else (
                        f"rpc_delay_{rpc_age_ms:.0f}ms"
                        if rpc_age_ms > self.cfg.max_rpc_age_ms
                        else f"ext_wrench_{ext_wrench_n:.1f}N"
                    )
                )
                self._transition(SafetyTier.TIER1_SLS_SLT, sim_t, reason, q_curr)
                self._healthy_since_t = None

        if self.tier == SafetyTier.NORMAL:
            return SafetyStepResult(
                tier=SafetyTier.NORMAL,
                tier_name=TIER_NAMES[SafetyTier.NORMAL],
                cmd_vel_safe=cmd_raw,
                q_des_override=None,
                torque_scale=1.0,
                kp_scale=1.0,
                kd_scale=1.0,
                sto_active_drive_off=False,
                brake_engaged=False,
                squat_alpha=0.0,
                reason="nominal",
            )

        if self.tier == SafetyTier.TIER1_SLS_SLT:
            elapsed = sim_t - self.tier_enter_t
            if self.estop_latched:
                # Active S0 RL brings robot smoothly to upright double-support stop before crouching
                cmd_safe = np.zeros(3, dtype=np.float32)
                ready_to_squat = (
                    elapsed >= self.cfg.tier1_min_decel_s
                    and speed_xy <= self.cfg.tier1_stop_speed_mps
                    and yaw_rate <= self.cfg.tier1_stop_yaw_rps
                    and tilt_deg < 7.0
                    and ext_wrench_n < 5.0  # wait for active impulse push to subside if still pushing
                ) or (elapsed >= self.cfg.tier1_max_decel_s)
                if ready_to_squat:
                    self._transition(
                        SafetyTier.TIER2_SS2_SS1_SQUAT,
                        sim_t,
                        f"double_support_stop_vxy={speed_xy:.3f}m/s_wz={yaw_rate:.2f}_tilt={tilt_deg:.1f}deg",
                        q_curr,
                    )
                else:
                    return SafetyStepResult(
                        tier=SafetyTier.TIER1_SLS_SLT,
                        tier_name=TIER_NAMES[SafetyTier.TIER1_SLS_SLT],
                        cmd_vel_safe=cmd_safe,
                        q_des_override=None,
                        torque_scale=self.cfg.slt_torque_scale,
                        kp_scale=1.0,
                        kd_scale=1.0,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=0.0,
                        reason=self.trigger_reason,
                    )
            else:
                # Non-latched Tier 1 SLS/SLT during external push or RPC jitter, with automatic recovery
                cmd_safe = np.array(
                    [
                        np.clip(cmd_raw[0], -self.cfg.sls_max_vx, self.cfg.sls_max_vx),
                        np.clip(cmd_raw[1], -self.cfg.sls_max_vy, self.cfg.sls_max_vy),
                        np.clip(cmd_raw[2], -self.cfg.sls_max_wz, self.cfg.sls_max_wz),
                    ],
                    dtype=np.float32,
                )
                healthy = (
                    tilt_deg < 0.75 * self.cfg.soft_tilt_deg
                    and rpc_age_ms < 0.8 * self.cfg.max_rpc_age_ms
                    and ext_wrench_n < 0.8 * self.cfg.soft_wrench_n
                )
                if healthy:
                    if self._healthy_since_t is None:
                        self._healthy_since_t = sim_t
                    elif (sim_t - self._healthy_since_t) >= self.cfg.tier1_recover_s:
                        self._transition(SafetyTier.NORMAL, sim_t, "envelope_recovered", q_curr)
                else:
                    self._healthy_since_t = None
                return SafetyStepResult(
                    tier=self.tier,
                    tier_name=TIER_NAMES[self.tier],
                    cmd_vel_safe=cmd_safe,
                    q_des_override=None,
                    torque_scale=self.cfg.slt_torque_scale if self.tier == SafetyTier.TIER1_SLS_SLT else 1.0,
                    kp_scale=1.0,
                    kd_scale=1.0,
                    sto_active_drive_off=False,
                    brake_engaged=False,
                    squat_alpha=0.0,
                    reason=self.trigger_reason,
                )

        if self.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
            elapsed = sim_t - self.tier_enter_t
            u = float(np.clip(elapsed / max(self.cfg.squat_duration_s, 1e-3), 0.0, 1.0))
            alpha = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            q_start = self.q_squat_start if self.q_squat_start is not None else self.q_default
            q_interp = (1.0 - alpha) * q_start + alpha * self.q_squat_mrc
            q_bal = self._apply_com_balance_trim(
                q_interp, com_rel, base_lin_vel, roll_rad, pitch_rad, base_ang_vel
            )
            self._last_tier2_q_des = q_bal.copy()

            mrc_ready = (
                u >= 1.0
                and speed_norm <= self.cfg.mrc_max_lin_vel
                and omega_norm <= self.cfg.mrc_max_ang_vel
                and tilt_deg <= self.cfg.mrc_max_tilt_deg
            )
            if mrc_ready:
                self._settled_steps += 1
            else:
                self._settled_steps = 0

            timeout_settled = elapsed >= (self.cfg.squat_duration_s + 1.1) and base_pos[2] <= 0.62 and tilt_deg <= 20.0
            if self._settled_steps >= self.cfg.squat_settle_steps or timeout_settled:
                self._transition(
                    SafetyTier.TIER3_STO_BRAKE,
                    sim_t,
                    f"mrc_settled_z={base_pos[2]:.3f}m_v={speed_norm:.3f}m/s_tilt={tilt_deg:.1f}deg_mode={self.cfg.tier3_mode}",
                    q_curr,
                )
            else:
                return SafetyStepResult(
                    tier=SafetyTier.TIER2_SS2_SS1_SQUAT,
                    tier_name=TIER_NAMES[SafetyTier.TIER2_SS2_SS1_SQUAT],
                    cmd_vel_safe=np.zeros(3, dtype=np.float32),
                    q_des_override=q_bal,
                    torque_scale=self.cfg.squat_torque_scale,
                    kp_scale=self.cfg.squat_kp_scale,
                    kd_scale=self.cfg.squat_kd_scale,
                    sto_active_drive_off=False,
                    brake_engaged=False,
                    squat_alpha=alpha,
                    reason=self.trigger_reason,
                )

        # TIER3_STO_BRAKE
        q_hold = self.q_brake_hold if self.q_brake_hold is not None else self.q_squat_mrc
        if self.cfg.tier3_mode == "assumed_mechanical_brake":
            return SafetyStepResult(
                tier=SafetyTier.TIER3_STO_BRAKE,
                tier_name=TIER_NAMES[SafetyTier.TIER3_STO_BRAKE],
                cmd_vel_safe=np.zeros(3, dtype=np.float32),
                q_des_override=q_hold,
                torque_scale=self.cfg.brake_torque_scale,
                kp_scale=self.cfg.brake_kp_scale,
                kd_scale=self.cfg.brake_kd_scale,
                sto_active_drive_off=True,
                brake_engaged=True,
                squat_alpha=1.0,
                reason=self.trigger_reason,
            )
        # Honest real-G1-QDD unbraked passive damping mode (zero active position hold, passive back-EMF damping)
        return SafetyStepResult(
            tier=SafetyTier.TIER3_STO_BRAKE,
            tier_name="Tier3_QDD_Unbraked_PassiveDamp",
            cmd_vel_safe=np.zeros(3, dtype=np.float32),
            q_des_override=q_curr.copy(),
            torque_scale=self.cfg.qdd_passive_torque_scale,
            kp_scale=0.0,
            kd_scale=self.cfg.qdd_passive_kd_scale,
            sto_active_drive_off=True,
            brake_engaged=False,
            squat_alpha=1.0,
            reason=self.trigger_reason,
        )
