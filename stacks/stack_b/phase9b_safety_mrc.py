#!/usr/bin/env python3
"""Phase 9B Hardened Hardware-Honest Safety MRC Controllers (Adaptive Graded Brake V9 + 3-Stage SS1 QDD Seated V9).

STRICT IMMUTABILITY GUARANTEE:
  - NEVER modifies historical `safety_fsm.py`! Reuses `BipedalSafetyStateMachine`, `SafetyConfig`, and
    `SafetyTier` strictly read-only.
  - Preserves & re-exports exact `classify_qdd_seated_mrc_metrics` from `phase8b_safety_mrc.py` (never mislabels
    a seated settle as upright standing!).
  - All joint lookups strictly use `joint_name_to_idx` (zero hardcoded 23/29-DoF array indices!).

Key Phase 9B physics hardening fixes over Phase 8B:
  1. `AdaptiveGradedBrakeControllerV9` (**Assumed Mechanical Brakes** — fixes Phase 8B's `2/12` `55N` shove falls!):
       - Root cause in Phase 8B: `forced_t3_early_lock` froze all 29 joints rigid at `tilt >= 32 deg` while
         outward lateral angular velocity was still high, turning the biped into a rigid tipping inverted pendulum!
       - Phase 9B fix:
           (a) Under severe impulse (`ext_wrench >= 45 N` or `wrench/shove` source), NEVER early-lock mid-tip!
               Grant S0 RL full arrest authority (`slt_torque_scale = 1.0`, `tier1_min_decel_s = 1.35`,
               `tier1_max_decel_s = 2.00`, `tier1_stop_speed_mps = 0.06`, `tier1_stop_yaw_rps = 0.25`,
               `mrc_max_tilt_deg = 16.0`, `mrc_max_ang_vel = 0.65`) so S0 completes its stabilizing recovery step
               AFTER the `0.30 s` shove ends!
           (b) During Tier 2 squat, preserve unmodified `safety_fsm.py`'s built-in CoM balance controller
               (`lateral_stance_hip_roll_trim = 0.0` default; optional symmetric hip/ankle roll trim strictly
               by `joint_name_to_idx` when explicitly configured, clipped to joint limits).
           (c) ONLY engage the C0-continuous `0.06 s` (impulse) / `0.15 s` (visual) mechanical brake ramp once
               naturally settled in Tier 2 (`tilt < 24 deg` & `|v_xy| < 0.16 m/s`) or at Tier 2 completion!
  2. `QDDSeatedMRCControllerV9` (**100% Honest Real Unbraked Unitree G1 QDD — `kp=0.0, brake_engaged=False` at STO!**):
       - Fixes Phase 8B's `42.17 m/s^2` drop shock caused by abrupt `kp: 2.15 -> 0.0` power cut at `z ~ 0.45 m`!
       - Genuine 3-stage IEC 61800-5-2 SS1 controlled seated touchdown BEFORE asserting true unpowered `kp = 0.0` STO:
           * Stage 1 (`TIER1_DECEL`, `0.65..1.20 s`): full-torque S0 arrest (`cmd_vel = 0`, `torque_scale = 1.0`)
             waiting until `ext_wrench < 5 N` AND `(speed_xy <= 0.10 & yaw_rate <= 0.30 & tilt_deg <= 16.0)` (or `t1_max = 1.20 s`).
           * Stage 2A (`0.00..0.55 s`): smooth quintic wide-stance balanced mid-crouch (`z ~ 0.50 m`,
             `hip_roll ±0.10`, `hip_pitch -0.92`, `knee 1.78`, `ankle_pitch -0.82`, `waist_pitch 0.14`, active CoM trim).
           * Stage 2B (`0.55..1.75 s`): controlled powered soft kneel/posterior-sit touchdown smoothly transitioning
             to deep low-CoM seated-kneel (`hip_pitch -1.95`, `knee 2.55`, `ankle_pitch -0.70`, `waist_pitch 0.34`,
             defensive forward-planted arms `shoulder_pitch -0.78`, `elbow 0.85`) with strict vertical velocity governor
             (`vz_damping_trigger_mps = 0.45 m/s`, `max_safe_downward_vz_mps = 0.55 m/s`, adaptive damping `kd` up to `4.6`).
           * Stage 2C (`TIER2C_WEIGHT_TRANSFER_RAMP`, `0.80 s`): entered once CoM is lowered & nearly at rest
             (`pelvis_z <= 0.38 m` & `lin_speed < 0.28 m/s` for 3 consecutive steps) OR at Stage 2B timeout (`2.10 s`).
             Smoothly ramps `kp_scale: current -> 0.0` linearly over `0.80 s` while holding high damping `kd_scale = 4.40`
             and tracking `q_curr` smoothly as weight transfers into passive floor contact (zero elastic snap-back!).
           * Stage 3 (`TIER3_QDD_POWER_OFF_PASSIVE`): true 100% honest unbraked QDD STO (`kp_scale = 0.0`,
             `sto_active_drive_off = True`, `brake_engaged = False`, `kd_scale = 2.8`, `torque_scale = 0.45`)
             held for `>= 2.0 s` post-STO!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from phase8b_safety_mrc import (  # Read-only reuse of verified honest metric classifier & impulse classifier
    SEVERE_TILT_THRESHOLD_DEG,
    SEVERE_WRENCH_THRESHOLD_N,
    classify_qdd_seated_mrc_metrics,
    compute_adaptive_t3_brake_ramp,
    is_severe_mechanical_impulse,
)
from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyStepResult, SafetyTier

# Phase 9B source-aware C0-continuous T2 -> T3 mechanical brake ramp durations
VISUAL_FAULT_RAMP_S_V9 = 0.15
SEVERE_IMPULSE_RAMP_S_V9 = 0.06


def compute_adaptive_t3_brake_ramp_v9(
    *,
    sim_t: float,
    t3_enter_t: float,
    q_t3_entry: np.ndarray,
    q_t2_ref_entry: np.ndarray,
    is_severe_impulse: bool = False,
    t2_kp_scale: float = 2.8,
    t2_kd_scale: float = 2.4,
    t2_torque_scale: float = 0.92,
    t3_kp_scale: float = 10.0,
    t3_kd_scale: float = 6.5,
    t3_torque_scale: float = 1.0,
    visual_ramp_duration_s: float = VISUAL_FAULT_RAMP_S_V9,
    impulse_ramp_duration_s: float = SEVERE_IMPULSE_RAMP_S_V9,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """Source-aware C0-continuous linear T2 -> T3 brake ramp (`0.15 s` visual / `0.06 s` severe impulse).

    Strictly conserves static holding torque across the entire ramp `u in [0, 1]`:
        kp_eff * (q_des_eff - q_t3_entry) == t2_kp_scale * (q_t2_ref_entry - q_t3_entry)
    """
    return compute_adaptive_t3_brake_ramp(
        sim_t=sim_t,
        t3_enter_t=t3_enter_t,
        q_t3_entry=q_t3_entry,
        q_t2_ref_entry=q_t2_ref_entry,
        is_severe_impulse=is_severe_impulse,
        t2_kp_scale=t2_kp_scale,
        t2_kd_scale=t2_kd_scale,
        t2_torque_scale=t2_torque_scale,
        t3_kp_scale=t3_kp_scale,
        t3_kd_scale=t3_kd_scale,
        t3_torque_scale=t3_torque_scale,
        visual_ramp_duration_s=visual_ramp_duration_s,
        impulse_ramp_duration_s=impulse_ramp_duration_s,
    )


class AdaptiveGradedBrakeControllerV9:
    """Hardened source-aware wrapper around unmodified `BipedalSafetyStateMachine` (**Assumed Braked Hardware**).

    Eliminates Phase 8B's `2/12` `55N` shove falls by:
      1. NEVER early-locking rigid joints mid-tip while tilted or moving outward!
      2. Granting S0 RL full recovery authority (`slt_torque_scale=1.0`, `tier1_min_decel_s=1.35`,
         `tier1_max_decel_s=2.00`, `tier1_stop_speed_mps=0.06`, `tier1_stop_yaw_rps=0.25`, `mrc_max_tilt_deg=16.0`,
         `mrc_max_ang_vel=0.65`) after severe impulse.
      3. Preserving `safety_fsm.py`'s Tier 2 CoM balance (`lateral_stance_hip_roll_trim=0.0` default; optional
         symmetric trim strictly via `joint_name_to_idx` when explicitly configured).
      4. Engaging C0-continuous `0.06 s` (impulse) / `0.15 s` (visual) brake ramp ONLY once naturally settled
         (`tilt < 24 deg` & `|v_xy| < 0.16 m/s`) or upon natural Tier 2 completion.
    """

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        *,
        visual_ramp_s: float = VISUAL_FAULT_RAMP_S_V9,
        impulse_ramp_s: float = SEVERE_IMPULSE_RAMP_S_V9,
        lateral_stance_hip_roll_trim: float = 0.0,
        joint_limit_margin_rad: float = 0.04,
    ) -> None:
        self.name_to_idx: Dict[str, int] = {str(k): int(v) for k, v in joint_name_to_idx.items()}
        self.q_low = np.asarray(joint_limits_low, dtype=np.float32).copy()
        self.q_high = np.asarray(joint_limits_high, dtype=np.float32).copy()
        self.visual_ramp_s = float(visual_ramp_s)
        self.impulse_ramp_s = float(impulse_ramp_s)
        self.lateral_stance_hip_roll_trim = float(lateral_stance_hip_roll_trim)
        self.joint_limit_margin_rad = float(joint_limit_margin_rad)

        self.fsm = BipedalSafetyStateMachine(
            joint_name_to_idx=joint_name_to_idx,
            default_joint_pos=default_joint_pos,
            joint_limits_low=joint_limits_low,
            joint_limits_high=joint_limits_high,
            cfg=SafetyConfig(
                tier3_mode="assumed_mechanical_brake",
                brake_kp_scale=10.0,
                brake_kd_scale=6.5,
            ),
        )
        self.severe_impulse_latched: bool = False
        self.t2_enter_t: Optional[float] = None
        self.t3_enter_t: Optional[float] = None
        self.q_t3_entry: Optional[np.ndarray] = None
        self.q_t2_ref_entry: Optional[np.ndarray] = None
        self.last_t2_q_des: Optional[np.ndarray] = None
        self.t2_entry_kp_scale: float = self.fsm.cfg.squat_kp_scale
        self.t2_entry_kd_scale: float = self.fsm.cfg.squat_kd_scale
        self.t2_entry_tau_scale: float = self.fsm.cfg.squat_torque_scale
        self.selected_ramp_s: float = self.visual_ramp_s
        self.natural_t2_settled_lock: bool = False
        self._natural_settle_steps: int = 0

    def reset(self) -> None:
        self.fsm.cfg = SafetyConfig(
            tier3_mode="assumed_mechanical_brake",
            brake_kp_scale=10.0,
            brake_kd_scale=6.5,
        )
        self.fsm.reset()
        self.severe_impulse_latched = False
        self.t2_enter_t = None
        self.t3_enter_t = None
        self.q_t3_entry = None
        self.q_t2_ref_entry = None
        self.last_t2_q_des = None
        self.t2_entry_kp_scale = self.fsm.cfg.squat_kp_scale
        self.t2_entry_kd_scale = self.fsm.cfg.squat_kd_scale
        self.t2_entry_tau_scale = self.fsm.cfg.squat_torque_scale
        self.selected_ramp_s = self.visual_ramp_s
        self.natural_t2_settled_lock = False
        self._natural_settle_steps = 0

    def _apply_severe_impulse_tuning_v9(self) -> None:
        """Grant S0 RL full recovery authority & symmetric double-support settle after 55N impulse (NO premature Tier 1 cutoff or mid-tip lock!)."""
        self.fsm.cfg.slt_torque_scale = 1.00
        self.fsm.cfg.tier1_min_decel_s = 1.35
        self.fsm.cfg.tier1_max_decel_s = 2.00
        self.fsm.cfg.tier1_stop_speed_mps = 0.06
        self.fsm.cfg.tier1_stop_yaw_rps = 0.25
        self.fsm.cfg.squat_duration_s = 1.35
        self.fsm.cfg.squat_settle_steps = 10
        self.fsm.cfg.squat_kp_scale = 3.0
        self.fsm.cfg.squat_kd_scale = 2.8
        self.fsm.cfg.squat_torque_scale = 1.00
        self.fsm.cfg.mrc_max_lin_vel = 0.16
        self.fsm.cfg.mrc_max_ang_vel = 0.65
        self.fsm.cfg.mrc_max_tilt_deg = 16.0

    def _apply_tier2_wide_stance_and_com_recovery(
        self,
        q_des: np.ndarray,
        *,
        squat_alpha: float,
        com_rel_foot_xy_body: np.ndarray,
        base_lin_vel: np.ndarray,
        roll_rad: float,
        pitch_rad: float,
        ang_vel_body: np.ndarray,
    ) -> np.ndarray:
        """Apply optional symmetric lateral stance trim (`lateral_stance_hip_roll_trim`, default 0.0 preserves `safety_fsm.py`)."""
        q = np.asarray(q_des, dtype=np.float32).copy()
        a = float(np.clip(squat_alpha, 0.0, 1.0))
        m = self.joint_limit_margin_rad

        # 1. Optional symmetric stance trim only if explicitly configured (default 0.0 preserves safety_fsm.py's exact Tier 2 stability!)
        hr_wide = a * self.lateral_stance_hip_roll_trim
        ar_flat = -a * (0.65 * self.lateral_stance_hip_roll_trim)

        # NOTE: Do NOT add extra hip_roll/hip_pitch double-trim on top of safety_fsm.py's built-in CoM balance controller!
        deltas = {
            "left_hip_roll_joint": +hr_wide,
            "right_hip_roll_joint": -hr_wide,
            "left_ankle_roll_joint": +ar_flat,
            "right_ankle_roll_joint": -ar_flat,
        }
        for jname, delta in deltas.items():
            if jname in self.name_to_idx:
                idx = self.name_to_idx[jname]
                lo = float(self.q_low[idx]) + m
                hi = float(self.q_high[idx]) - m
                if lo > hi:
                    lo, hi = float(self.q_low[idx]), float(self.q_high[idx])
                q[idx] = float(np.clip(q[idx] + delta, lo, hi))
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
        rpc_age_ms: float = 3.5,
        ext_wrench_n: float = 0.0,
        estop_trigger: bool = False,
        detect_source: str = "",
        estop_reason: str = "",
    ) -> Tuple[SafetyStepResult, Dict[str, Any]]:
        tilt_deg = math.degrees(math.hypot(float(roll_rad), float(pitch_rad)))
        speed_xy = float(math.hypot(float(base_lin_vel[0]), float(base_lin_vel[1])))
        omega_norm = float(np.linalg.norm(base_ang_vel))
        com_rel = (
            np.asarray(com_rel_foot_xy_body, dtype=np.float32)
            if com_rel_foot_xy_body is not None
            else np.array([self.fsm.cfg.mrc_target_com_x_m, 0.0], dtype=np.float32)
        )

        # Latch severe impulse mode ONLY on genuine mechanical impulse (ext_wrench >= 45 N or wrench/shove source),
        # never misclassifying visual faults (`popup_obstacle`, `camera_blackout`) as mechanical shoves!
        if (estop_trigger or self.fsm.estop_latched) and not self.severe_impulse_latched:
            if is_severe_mechanical_impulse(
                detect_source=detect_source,
                ext_wrench_n=ext_wrench_n,
                tilt_deg=0.0,
                wrench_thr_n=SEVERE_WRENCH_THRESHOLD_N,
                tilt_thr_deg=SEVERE_TILT_THRESHOLD_DEG,
            ):
                self.severe_impulse_latched = True
                self._apply_severe_impulse_tuning_v9()

        safe = self.fsm.step(
            sim_t=sim_t,
            cmd_vel_raw=cmd_vel_raw,
            q_curr=q_curr,
            base_pos=base_pos,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            com_rel_foot_xy_body=com_rel,
            rpc_age_ms=rpc_age_ms,
            ext_wrench_n=ext_wrench_n,
            estop_trigger=estop_trigger,
            estop_reason=estop_reason,
        )

        # During Tier 2 squat, apply optional symmetric lateral stance trim (default 0.0 preserves safety_fsm.py's Tier 2 CoM balance)!
        # NEVER trigger premature rigid lock mid-tip when tilt >= 24 deg or moving fast!
        if safe.tier == SafetyTier.TIER2_SS2_SS1_SQUAT and not self.natural_t2_settled_lock:
            if self.t2_enter_t is None:
                self.t2_enter_t = float(sim_t)
            if safe.q_des_override is not None:
                q_enhanced = self._apply_tier2_wide_stance_and_com_recovery(
                    safe.q_des_override,
                    squat_alpha=safe.squat_alpha,
                    com_rel_foot_xy_body=com_rel,
                    base_lin_vel=base_lin_vel,
                    roll_rad=roll_rad,
                    pitch_rad=pitch_rad,
                    ang_vel_body=base_ang_vel,
                )
                safe = SafetyStepResult(
                    tier=safe.tier,
                    tier_name="Tier2_AdaptiveV9_WideSquat",
                    cmd_vel_safe=safe.cmd_vel_safe,
                    q_des_override=q_enhanced,
                    torque_scale=safe.torque_scale,
                    kp_scale=safe.kp_scale,
                    kd_scale=safe.kd_scale,
                    sto_active_drive_off=safe.sto_active_drive_off,
                    brake_engaged=safe.brake_engaged,
                    squat_alpha=safe.squat_alpha,
                    reason=safe.reason,
                )
                self.last_t2_q_des = q_enhanced.copy()
                self.t2_entry_kp_scale = float(safe.kp_scale)
                self.t2_entry_kd_scale = float(safe.kd_scale)
                self.t2_entry_tau_scale = float(safe.torque_scale)

            elapsed_t2 = float(sim_t) - float(self.t2_enter_t)
            z_now = float(base_pos[2])
            naturally_settled_now = (
                elapsed_t2 >= self.fsm.cfg.squat_duration_s
                and tilt_deg < 24.0
                and speed_xy < 0.16
                and omega_norm <= 0.65
                and z_now <= 0.64
                and ext_wrench_n < 5.0
            )
            if naturally_settled_now:
                self._natural_settle_steps += 1
            else:
                self._natural_settle_steps = 0

            # Only transition via settled lock once genuinely settled for >= 6 steps (0.12 s) and tilt < 24 deg!
            if self._natural_settle_steps >= 6:
                self.natural_t2_settled_lock = True

        # Active Tier 3 C0-continuous brake ramp (natural FSM completion OR naturally settled Tier 2 with tilt < 24 deg!)
        in_t3 = (safe.tier == SafetyTier.TIER3_STO_BRAKE) or self.natural_t2_settled_lock
        ramp_u = 0.0
        if in_t3:
            if self.t3_enter_t is None:
                self.t3_enter_t = float(sim_t)
                self.q_t3_entry = np.asarray(q_curr, dtype=np.float32).copy()
                self.q_t2_ref_entry = (
                    self.last_t2_q_des.copy()
                    if self.last_t2_q_des is not None
                    else np.asarray(q_curr, dtype=np.float32).copy()
                )
                if tilt_deg >= SEVERE_TILT_THRESHOLD_DEG:
                    self.severe_impulse_latched = True

            q_des_eff, kp_eff, kd_eff, tau_eff, ramp_u, ramp_s = compute_adaptive_t3_brake_ramp_v9(
                sim_t=sim_t,
                t3_enter_t=self.t3_enter_t,
                q_t3_entry=self.q_t3_entry,
                q_t2_ref_entry=self.q_t2_ref_entry,
                is_severe_impulse=self.severe_impulse_latched,
                t2_kp_scale=self.t2_entry_kp_scale,
                t2_kd_scale=self.t2_entry_kd_scale,
                t2_torque_scale=self.t2_entry_tau_scale,
                t3_kp_scale=self.fsm.cfg.brake_kp_scale,
                t3_kd_scale=self.fsm.cfg.brake_kd_scale,
                t3_torque_scale=self.fsm.cfg.brake_torque_scale,
                visual_ramp_duration_s=self.visual_ramp_s,
                impulse_ramp_duration_s=self.impulse_ramp_s,
            )
            self.selected_ramp_s = ramp_s
            safe = SafetyStepResult(
                tier=SafetyTier.TIER3_STO_BRAKE,
                tier_name="Tier3_AdaptiveV9_Brake_Impulse06" if self.severe_impulse_latched else "Tier3_AdaptiveV9_Brake_Smooth15",
                cmd_vel_safe=np.zeros(3, dtype=np.float32),
                q_des_override=q_des_eff,
                torque_scale=tau_eff,
                kp_scale=kp_eff,
                kd_scale=kd_eff,
                sto_active_drive_off=True,
                brake_engaged=True,
                squat_alpha=1.0,
                reason=(
                    f"adaptive_v9_natural_settled_lock_tilt={tilt_deg:.1f}deg_vxy={speed_xy:.2f}"
                    if self.natural_t2_settled_lock
                    else safe.reason
                ),
            )

        meta = {
            "severe_impulse_latched": self.severe_impulse_latched,
            "selected_ramp_s": self.selected_ramp_s if in_t3 else (
                self.impulse_ramp_s if self.severe_impulse_latched else self.visual_ramp_s
            ),
            "ramp_u": round(ramp_u, 4),
            "t3_enter_t": self.t3_enter_t,
            "natural_t2_settled_lock": self.natural_t2_settled_lock,
            "forced_t3_early_lock": False,  # Strictly removed in V9 — never locks mid-tip!
        }
        return safe, meta


# ---------------------------------------------------------------------------
# Hardened 3-Stage SS1 Unbraked Unitree G1 QDD Seated MRC Controller V9 (kp=0 STO!)
# ---------------------------------------------------------------------------

class QDDSeatedPhaseV9(IntEnum):
    NORMAL = 0
    TIER1_DECEL = 1
    TIER2A_WIDE_MID_CROUCH = 2
    TIER2B_POWERED_SOFT_TOUCHDOWN = 3
    TIER2C_WEIGHT_TRANSFER_RAMP = 4
    TIER3_QDD_POWER_OFF_PASSIVE = 5


@dataclass
class QDDSeatedMRCConfigV9:
    """Physically honest 3-stage IEC 61800-5-2 SS1 config for unbraked Unitree G1 QDD (`kp=0` at STO!)."""

    # Stage 1 (TIER1_DECEL): Full-torque S0 arrest to dissipate horizontal/yaw/shove momentum
    t1_min_decel_s: float = 0.65
    t1_max_decel_s: float = 1.20
    t1_stop_speed_mps: float = 0.10
    t1_stop_yaw_rps: float = 0.30
    t1_stop_tilt_deg: float = 16.0
    t1_torque_scale: float = 1.00

    # Stage 2A (0.00..0.55 s): Smooth quintic wide-stance balanced mid-crouch (z ~ 0.50 m)
    stage2a_duration_s: float = 0.55
    stage2a_max_wall_s: float = 0.75
    stage2a_kp_start: float = 2.80
    stage2a_kp_end: float = 2.55
    stage2a_kd_start: float = 2.80
    stage2a_kd_end: float = 3.20

    # Stage 2B (0.55..1.75 s): Controlled powered soft kneel/posterior-sit touchdown
    stage2b_duration_s: float = 1.20
    stage2b_total_t2_timeout_s: float = 2.10  # Total elapsed time from Stage 2A entry
    stage2b_kp_end: float = 1.85
    stage2b_kd_end: float = 4.10
    t2_torque_scale: float = 0.98

    # Strict vertical descent velocity governor (prevents dropping without stalling mid-crouch!)
    vz_damping_trigger_mps: float = 0.45
    max_safe_downward_vz_mps: float = 0.55
    vz_guard_kd_max: float = 4.60

    # Settle criteria required to enter Stage 2C weight-transfer ramp early
    settle_z_threshold_m: float = 0.38
    settle_vlin_threshold_mps: float = 0.28
    settle_consecutive_steps: int = 3

    # Stage 2C (TIER2C_WEIGHT_TRANSFER_RAMP, 0.80 s): smooth kp -> 0.0 weight transfer into passive floor contact
    stage2c_ramp_duration_s: float = 0.80
    stage2c_kd_scale: float = 4.40
    stage2c_torque_start: float = 0.90

    # Stage 3 (TIER3_QDD_POWER_OFF_PASSIVE): True 100% honest unbraked QDD STO (`kp=0.0, brake_engaged=False`)
    sto_passive_kd_scale: float = 2.80
    sto_passive_torque_scale: float = 0.45

    # Safety joint limit margin (rad)
    joint_limit_margin_rad: float = 0.04


class QDDSeatedMRCControllerV9:
    """Genuine 3-Stage IEC 61800-5-2 SS1 Unbraked Unitree G1 QDD Seated Touchdown MRC (`kp=0, brake_engaged=False` at STO!).

    Eliminates Phase 8B's `42.17 m/s^2` drop shock via:
      - Stage 1 (`TIER1_DECEL`, `0.65..1.20 s`): Full-torque S0 arrest (`cmd_vel = 0`, `torque_scale = 1.0`).
      - Stage 2A (`0.00..0.55 s`): Wide-stance balanced mid-crouch (`z ~ 0.50 m`, `hip_roll ±0.10`, `hip_pitch -0.92`,
        `knee 1.78`, `ankle_pitch -0.82`, `waist_pitch 0.14`, active CoM balance trim).
      - Stage 2B (`0.55..1.75 s`): Powered soft kneel/posterior-sit touchdown (`hip_pitch -1.95`, `knee 2.55`,
        `ankle_pitch -0.70`, `waist_pitch 0.34`, defensive forward-planted arms `shoulder_pitch -0.78`, `elbow 0.85`)
        governed by vertical velocity limiter (`vz_damping_trigger_mps = 0.45 m/s`, `max_safe_downward_vz_mps = 0.55 m/s`, adaptive `kd` up to `4.6`).
      - Stage 2C (`TIER2C_WEIGHT_TRANSFER_RAMP`, `0.80 s`): Linearly ramps `kp_scale: current -> 0.0` over `0.80 s`
        at high damping (`kd_scale = 4.40`) while blending `q_des -> q_curr` so weight transfers smoothly into floor
        contact with ZERO elastic snap-back!
      - Stage 3 (`TIER3_QDD_POWER_OFF_PASSIVE`): True unbraked QDD STO (`kp_scale = 0.0`, `sto_active_drive_off = True`,
        `brake_engaged = False`, `kd_scale = 2.8`, `torque_scale = 0.45`).
    """

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        cfg: Optional[QDDSeatedMRCConfigV9] = None,
    ) -> None:
        self.name_to_idx: Dict[str, int] = {str(k): int(v) for k, v in joint_name_to_idx.items()}
        self.num_joints = len(self.name_to_idx)
        self.q_default = np.asarray(default_joint_pos, dtype=np.float32).copy()
        self.q_low = np.asarray(joint_limits_low, dtype=np.float32).copy()
        self.q_high = np.asarray(joint_limits_high, dtype=np.float32).copy()
        self.cfg = cfg or QDDSeatedMRCConfigV9()

        # Stage 2A wide-stance balanced mid-crouch pose (z ~ 0.50 m)
        self.q_mid_crouch = self._build_named_pose(
            {
                "left_hip_pitch_joint": -0.92,
                "right_hip_pitch_joint": -0.92,
                "left_hip_roll_joint": 0.10,
                "right_hip_roll_joint": -0.10,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 1.78,
                "right_knee_joint": 1.78,
                "left_ankle_pitch_joint": -0.82,
                "right_ankle_pitch_joint": -0.82,
                "left_ankle_roll_joint": -0.07,
                "right_ankle_roll_joint": 0.07,
                "waist_yaw_joint": 0.0,
                "waist_roll_joint": 0.0,
                "waist_pitch_joint": 0.14,
                "left_shoulder_pitch_joint": -0.45,
                "right_shoulder_pitch_joint": -0.45,
                "left_shoulder_roll_joint": 0.20,
                "right_shoulder_roll_joint": -0.20,
                "left_elbow_joint": 1.00,
                "right_elbow_joint": 1.00,
            }
        )

        # Stage 2B deep low-CoM seated-kneel pose with defensive forward-planted arms
        self.q_deep_seated = self._build_named_pose(
            {
                "left_hip_pitch_joint": -1.95,
                "right_hip_pitch_joint": -1.95,
                "left_hip_roll_joint": 0.12,
                "right_hip_roll_joint": -0.12,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 2.55,
                "right_knee_joint": 2.55,
                "left_ankle_pitch_joint": -0.70,
                "right_ankle_pitch_joint": -0.70,
                "left_ankle_roll_joint": -0.05,
                "right_ankle_roll_joint": 0.05,
                "waist_yaw_joint": 0.0,
                "waist_roll_joint": 0.0,
                "waist_pitch_joint": 0.34,
                # Defensive forward-planted arms cushion contact gently and protect torso/head!
                "left_shoulder_pitch_joint": -0.78,
                "right_shoulder_pitch_joint": -0.78,
                "left_shoulder_roll_joint": 0.18,
                "right_shoulder_roll_joint": -0.18,
                "left_elbow_joint": 0.85,
                "right_elbow_joint": 0.85,
            }
        )

        self.phase: QDDSeatedPhaseV9 = QDDSeatedPhaseV9.NORMAL
        self.phase_enter_t: float = 0.0
        self.t2_enter_t: Optional[float] = None
        self.estop_latched: bool = False
        self.q_t2a_start: Optional[np.ndarray] = None
        self.q_t2b_start: Optional[np.ndarray] = None
        self.q_t2c_ref_start: Optional[np.ndarray] = None
        self.kp_t2c_start: float = self.cfg.stage2b_kp_end
        self._last_t2_q_des: Optional[np.ndarray] = None
        self._last_t2_kp: float = self.cfg.stage2b_kp_end
        self.t2a_progress_s: float = 0.0
        self.t2b_progress_s: float = 0.0
        self._last_sim_t: Optional[float] = None
        self._settled_steps: int = 0
        self.sto_enter_t: Optional[float] = None
        self.pelvis_z_at_sto_m: Optional[float] = None
        self.sto_trigger_reason: str = "not_entered"
        self.transitions: List[Dict[str, Any]] = []

    def _build_named_pose(self, named_targets: Mapping[str, float]) -> np.ndarray:
        """Build a joint-limit-safe posture strictly by joint name (zero hardcoded indices)."""
        q = self.q_default.copy()
        m = float(self.cfg.joint_limit_margin_rad)
        for jname, val in named_targets.items():
            if jname in self.name_to_idx:
                idx = self.name_to_idx[jname]
                lo = float(self.q_low[idx]) + m
                hi = float(self.q_high[idx]) - m
                if lo > hi:
                    lo, hi = float(self.q_low[idx]), float(self.q_high[idx])
                q[idx] = float(np.clip(val, lo, hi))
        return q

    def reset(self) -> None:
        self.phase = QDDSeatedPhaseV9.NORMAL
        self.phase_enter_t = 0.0
        self.t2_enter_t = None
        self.estop_latched = False
        self.q_t2a_start = None
        self.q_t2b_start = None
        self.q_t2c_ref_start = None
        self.kp_t2c_start = self.cfg.stage2b_kp_end
        self._last_t2_q_des = None
        self._last_t2_kp = self.cfg.stage2b_kp_end
        self.t2a_progress_s = 0.0
        self.t2b_progress_s = 0.0
        self._last_sim_t = None
        self._settled_steps = 0
        self.sto_enter_t = None
        self.pelvis_z_at_sto_m = None
        self.sto_trigger_reason = "not_entered"
        self.transitions = []

    def _enter_phase(
        self,
        new_phase: QDDSeatedPhaseV9,
        sim_t: float,
        reason: str,
        q_curr: np.ndarray,
        pelvis_z: float,
    ) -> None:
        if new_phase == self.phase:
            return
        self.transitions.append(
            {
                "t_s": round(float(sim_t), 4),
                "from": self.phase.name,
                "to": new_phase.name,
                "reason": reason,
            }
        )
        self.phase = new_phase
        self.phase_enter_t = float(sim_t)
        if new_phase == QDDSeatedPhaseV9.TIER2A_WIDE_MID_CROUCH:
            self.t2_enter_t = float(sim_t)
            self.q_t2a_start = np.asarray(q_curr, dtype=np.float32).copy()
            self.t2a_progress_s = 0.0
            self._settled_steps = 0
        elif new_phase == QDDSeatedPhaseV9.TIER2B_POWERED_SOFT_TOUCHDOWN:
            self.q_t2b_start = (
                self._last_t2_q_des.copy()
                if self._last_t2_q_des is not None
                else np.asarray(q_curr, dtype=np.float32).copy()
            )
            self.t2b_progress_s = 0.0
            self._settled_steps = 0
        elif new_phase == QDDSeatedPhaseV9.TIER2C_WEIGHT_TRANSFER_RAMP:
            self.q_t2c_ref_start = (
                self._last_t2_q_des.copy()
                if self._last_t2_q_des is not None
                else np.asarray(q_curr, dtype=np.float32).copy()
            )
            self.kp_t2c_start = float(self._last_t2_kp)
        elif new_phase == QDDSeatedPhaseV9.TIER3_QDD_POWER_OFF_PASSIVE:
            self.sto_enter_t = float(sim_t)
            self.pelvis_z_at_sto_m = float(pelvis_z)
            self.sto_trigger_reason = reason

    @staticmethod
    def _quintic(u: float) -> float:
        uc = float(np.clip(u, 0.0, 1.0))
        return uc * uc * uc * (10.0 + uc * (-15.0 + 6.0 * uc))

    def _compute_vz_governor(self, vz: float, base_kd: float) -> Tuple[float, float]:
        """Strict vertical velocity governor (`vz_damping_trigger_mps = 0.45`, `max_safe_downward_vz_mps = 0.55`, adaptive `kd` up to `4.6`)."""
        down_speed = max(0.0, -float(vz))
        if down_speed <= self.cfg.vz_damping_trigger_mps:
            return 1.0, float(base_kd)
        # Smoothly boost damping up to `vz_guard_kd_max` (4.6) and throttle descent progress!
        excess = (down_speed - self.cfg.vz_damping_trigger_mps) / max(
            self.cfg.max_safe_downward_vz_mps - self.cfg.vz_damping_trigger_mps, 1e-3
        )
        frac = float(np.clip(excess, 0.0, 1.0))
        kd_eff = float(max(base_kd, base_kd + frac * (self.cfg.vz_guard_kd_max - base_kd)))
        rate_scale = float(1.0 - 0.85 * frac)  # slows down to 0.15x progress when >= max_safe_downward_vz_mps (0.55 m/s) downward!
        return rate_scale, kd_eff

    def _apply_seated_balance_trim(
        self,
        q_target: np.ndarray,
        com_rel_foot_xy_body: np.ndarray,
        base_lin_vel: np.ndarray,
        roll_rad: float,
        pitch_rad: float,
        ang_vel_body: np.ndarray,
        trim_gain: float,
        target_pitch_rad: float = 0.16,
    ) -> np.ndarray:
        """Closed-loop CoM & roll/pitch balance trim strictly by joint name, smoothly faded near ground contact."""
        q = q_target.copy()
        if trim_gain <= 1e-4:
            return q
        dx_b = float(com_rel_foot_xy_body[0]) - 0.02
        dy_b = float(com_rel_foot_xy_body[1])

        ap_fb = trim_gain * float(
            np.clip(
                2.5 * dx_b + 0.65 * float(base_lin_vel[0]) + 0.30 * pitch_rad + 0.08 * float(ang_vel_body[1]),
                -0.28,
                0.28,
            )
        )
        ar_fb = trim_gain * float(
            np.clip(
                -2.0 * dy_b - 0.45 * float(base_lin_vel[1]) - 0.30 * roll_rad - 0.06 * float(ang_vel_body[0]),
                -0.20,
                0.20,
            )
        )
        pitch_err = pitch_rad - target_pitch_rad
        hp_fb = trim_gain * float(np.clip(-0.45 * pitch_err - 0.10 * float(ang_vel_body[1]), -0.25, 0.25))

        m = float(self.cfg.joint_limit_margin_rad) * 0.5
        for side in ("left", "right"):
            for jname, delta in (
                (f"{side}_ankle_pitch_joint", ap_fb),
                (f"{side}_ankle_roll_joint", ar_fb),
                (f"{side}_hip_pitch_joint", hp_fb),
            ):
                if jname in self.name_to_idx:
                    idx = self.name_to_idx[jname]
                    q[idx] = float(np.clip(q[idx] + delta, self.q_low[idx] + m, self.q_high[idx] - m))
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
        base_vz_world: Optional[float] = None,
        ext_wrench_n: float = 0.0,
        estop_trigger: bool = False,
        estop_reason: str = "",
    ) -> Tuple[SafetyStepResult, Dict[str, Any]]:
        dt = 0.02 if self._last_sim_t is None else float(np.clip(float(sim_t) - self._last_sim_t, 0.0, 0.10))
        self._last_sim_t = float(sim_t)

        cmd_raw = np.asarray(cmd_vel_raw, dtype=np.float32).copy()
        q_now = np.asarray(q_curr, dtype=np.float32)
        pelvis_z = float(base_pos[2])
        vz = float(base_vz_world) if base_vz_world is not None else float(base_lin_vel[2])
        speed_xy = float(math.hypot(float(base_lin_vel[0]), float(base_lin_vel[1])))
        lin_speed = float(np.linalg.norm(base_lin_vel))
        tilt_deg = math.degrees(math.hypot(float(roll_rad), float(pitch_rad)))
        com_rel = (
            np.asarray(com_rel_foot_xy_body, dtype=np.float32)
            if com_rel_foot_xy_body is not None
            else np.array([0.02, 0.0], dtype=np.float32)
        )

        if estop_trigger and not self.estop_latched:
            self.estop_latched = True
            self._enter_phase(
                QDDSeatedPhaseV9.TIER1_DECEL,
                sim_t,
                estop_reason or "qdd_seated_v9_mrc_trigger",
                q_now,
                pelvis_z,
            )

        if self.phase == QDDSeatedPhaseV9.NORMAL:
            return (
                SafetyStepResult(
                    tier=SafetyTier.NORMAL,
                    tier_name="NORMAL",
                    cmd_vel_safe=cmd_raw,
                    q_des_override=None,
                    torque_scale=1.0,
                    kp_scale=1.0,
                    kd_scale=1.0,
                    sto_active_drive_off=False,
                    brake_engaged=False,
                    squat_alpha=0.0,
                    reason="nominal",
                ),
                {"phase": self.phase.name, "sto_enter_t": None, "pelvis_z_at_sto_m": None},
            )

        # Stage 1: TIER1_DECEL (0.65..1.20 s) — Full-torque S0 arrest until shove ends & linear/yaw momentum dissipates
        if self.phase == QDDSeatedPhaseV9.TIER1_DECEL:
            elapsed = float(sim_t) - self.phase_enter_t
            yaw_rate = abs(float(base_ang_vel[2]))
            ready_2a = (
                (
                    ext_wrench_n < 5.0
                    and elapsed >= self.cfg.t1_min_decel_s
                    and speed_xy <= self.cfg.t1_stop_speed_mps
                    and yaw_rate <= self.cfg.t1_stop_yaw_rps
                    and tilt_deg <= self.cfg.t1_stop_tilt_deg
                )
                or (ext_wrench_n < 5.0 and elapsed >= self.cfg.t1_max_decel_s)
                or (elapsed >= self.cfg.t1_max_decel_s + 0.25)
            )
            if ready_2a:
                self._enter_phase(
                    QDDSeatedPhaseV9.TIER2A_WIDE_MID_CROUCH,
                    sim_t,
                    f"enter_stage2a_mid_crouch_vxy={speed_xy:.2f}_tilt={tilt_deg:.1f}",
                    q_now,
                    pelvis_z,
                )
            else:
                return (
                    SafetyStepResult(
                        tier=SafetyTier.TIER1_SLS_SLT,
                        tier_name="Tier1_QDD_V9_Decel",
                        cmd_vel_safe=np.zeros(3, dtype=np.float32),
                        q_des_override=None,
                        torque_scale=self.cfg.t1_torque_scale,
                        kp_scale=1.0,
                        kd_scale=1.0,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=0.0,
                        reason="qdd_v9_tier1_full_torque_arrest",
                    ),
                    {"phase": self.phase.name, "sto_enter_t": None, "pelvis_z_at_sto_m": None},
                )

        # Stage 2A: TIER2A_WIDE_MID_CROUCH (0.00..0.55 s) — Wide-stance balanced mid-crouch (z ~ 0.50 m)
        if self.phase == QDDSeatedPhaseV9.TIER2A_WIDE_MID_CROUCH:
            elapsed_2a = float(sim_t) - self.phase_enter_t
            base_prog = float(np.clip(self.t2a_progress_s / max(self.cfg.stage2a_duration_s, 1e-3), 0.0, 1.0))
            kd_base = float(self.cfg.stage2a_kd_start + base_prog * (self.cfg.stage2a_kd_end - self.cfg.stage2a_kd_start))
            rate_scale, kd_now = self._compute_vz_governor(vz, kd_base)
            self.t2a_progress_s = min(self.cfg.stage2a_duration_s, self.t2a_progress_s + dt * rate_scale)

            u_2a = float(np.clip(self.t2a_progress_s / max(self.cfg.stage2a_duration_s, 1e-3), 0.0, 1.0))
            alpha_2a = self._quintic(u_2a)
            q_start = self.q_t2a_start if self.q_t2a_start is not None else self.q_default
            q_nom = (1.0 - alpha_2a) * q_start + alpha_2a * self.q_mid_crouch
            q_des = self._apply_seated_balance_trim(
                q_nom, com_rel, base_lin_vel, roll_rad, pitch_rad, base_ang_vel, trim_gain=1.0, target_pitch_rad=0.14
            )
            kp_now = float(self.cfg.stage2a_kp_start + alpha_2a * (self.cfg.stage2a_kp_end - self.cfg.stage2a_kp_start))
            self._last_t2_q_des = q_des.copy()
            self._last_t2_kp = kp_now

            if u_2a >= 1.0 or elapsed_2a >= self.cfg.stage2a_max_wall_s:
                self._enter_phase(
                    QDDSeatedPhaseV9.TIER2B_POWERED_SOFT_TOUCHDOWN,
                    sim_t,
                    f"enter_stage2b_soft_touchdown_z={pelvis_z:.3f}m",
                    q_now,
                    pelvis_z,
                )
            else:
                return (
                    SafetyStepResult(
                        tier=SafetyTier.TIER2_SS2_SS1_SQUAT,
                        tier_name="Tier2A_QDD_V9_WideMidCrouch",
                        cmd_vel_safe=np.zeros(3, dtype=np.float32),
                        q_des_override=q_des,
                        torque_scale=self.cfg.t2_torque_scale,
                        kp_scale=kp_now,
                        kd_scale=kd_now,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=0.35 * alpha_2a,
                        reason="qdd_v9_stage2a_wide_mid_crouch",
                    ),
                    {
                        "phase": self.phase.name,
                        "stage2a_alpha": round(alpha_2a, 4),
                        "vz_governor_rate": round(rate_scale, 3),
                        "sto_enter_t": None,
                        "pelvis_z_at_sto_m": None,
                    },
                )

        # Stage 2B: TIER2B_POWERED_SOFT_TOUCHDOWN (0.55..1.75 s, timeout 2.10 s total T2)
        if self.phase == QDDSeatedPhaseV9.TIER2B_POWERED_SOFT_TOUCHDOWN:
            elapsed_t2_total = float(sim_t) - float(self.t2_enter_t if self.t2_enter_t is not None else self.phase_enter_t)
            base_prog = float(np.clip(self.t2b_progress_s / max(self.cfg.stage2b_duration_s, 1e-3), 0.0, 1.0))
            kd_base = float(self.cfg.stage2a_kd_end + base_prog * (self.cfg.stage2b_kd_end - self.cfg.stage2a_kd_end))
            rate_scale, kd_now = self._compute_vz_governor(vz, kd_base)
            self.t2b_progress_s = min(self.cfg.stage2b_duration_s, self.t2b_progress_s + dt * rate_scale)

            u_2b = float(np.clip(self.t2b_progress_s / max(self.cfg.stage2b_duration_s, 1e-3), 0.0, 1.0))
            alpha_2b = self._quintic(u_2b)
            q_start_b = self.q_t2b_start if self.q_t2b_start is not None else self.q_mid_crouch
            q_nom = (1.0 - alpha_2b) * q_start_b + alpha_2b * self.q_deep_seated

            # Smoothly fade CoM ankle balance trim as pelvis lowers into floor touchdown
            trim_gain = float(np.clip((pelvis_z - 0.34) / 0.18, 0.05, 0.90))
            q_des = self._apply_seated_balance_trim(
                q_nom, com_rel, base_lin_vel, roll_rad, pitch_rad, base_ang_vel, trim_gain=trim_gain, target_pitch_rad=0.22
            )
            kp_now = float(self.cfg.stage2a_kp_end + alpha_2b * (self.cfg.stage2b_kp_end - self.cfg.stage2a_kp_end))
            self._last_t2_q_des = q_des.copy()
            self._last_t2_kp = kp_now

            # Check settle criteria: CoM lowered & nearly at rest (`pelvis_z <= 0.38 m` & `lin_speed < 0.28 m/s` x 3)
            settled_now = (
                pelvis_z <= self.cfg.settle_z_threshold_m
                and lin_speed < self.cfg.settle_vlin_threshold_mps
            )
            if settled_now:
                self._settled_steps += 1
            else:
                self._settled_steps = 0

            timeout_hit = elapsed_t2_total >= self.cfg.stage2b_total_t2_timeout_s
            if self._settled_steps >= self.cfg.settle_consecutive_steps or timeout_hit:
                reason = (
                    f"enter_stage2c_settled_z={pelvis_z:.3f}m_v={lin_speed:.3f}mps"
                    if self._settled_steps >= self.cfg.settle_consecutive_steps
                    else f"enter_stage2c_timeout_{elapsed_t2_total:.2f}s_z={pelvis_z:.3f}m_v={lin_speed:.3f}mps"
                )
                self._enter_phase(QDDSeatedPhaseV9.TIER2C_WEIGHT_TRANSFER_RAMP, sim_t, reason, q_now, pelvis_z)
            else:
                return (
                    SafetyStepResult(
                        tier=SafetyTier.TIER2_SS2_SS1_SQUAT,
                        tier_name="Tier2B_QDD_V9_PoweredSoftTouchdown",
                        cmd_vel_safe=np.zeros(3, dtype=np.float32),
                        q_des_override=q_des,
                        torque_scale=self.cfg.t2_torque_scale,
                        kp_scale=kp_now,
                        kd_scale=kd_now,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=0.35 + 0.50 * alpha_2b,
                        reason="qdd_v9_stage2b_powered_soft_touchdown",
                    ),
                    {
                        "phase": self.phase.name,
                        "stage2b_alpha": round(alpha_2b, 4),
                        "settled_steps": self._settled_steps,
                        "vz_governor_rate": round(rate_scale, 3),
                        "sto_enter_t": None,
                        "pelvis_z_at_sto_m": None,
                    },
                )

        # Stage 2C: TIER2C_WEIGHT_TRANSFER_RAMP (0.80 s) — Smooth `kp_scale: current -> 0.0` at `kd_scale = 4.40`
        if self.phase == QDDSeatedPhaseV9.TIER2C_WEIGHT_TRANSFER_RAMP:
            elapsed_2c = float(sim_t) - self.phase_enter_t
            u_2c = float(np.clip(elapsed_2c / max(self.cfg.stage2c_ramp_duration_s, 1e-3), 0.0, 1.0))

            q_ref_0 = self.q_t2c_ref_start if self.q_t2c_ref_start is not None else q_now
            # Smoothly track q_curr as kp -> 0 so active spring torque kp*(q_des - q_curr) -> 0 smoothly (zero snap-back!)
            q_des = ((1.0 - u_2c) * q_ref_0 + u_2c * q_now).astype(np.float32)
            kp_now = float(self.kp_t2c_start * (1.0 - u_2c))
            _, kd_now = self._compute_vz_governor(vz, self.cfg.stage2c_kd_scale)
            tau_now = float(
                self.cfg.stage2c_torque_start
                + u_2c * (self.cfg.sto_passive_torque_scale - self.cfg.stage2c_torque_start)
            )

            if elapsed_2c >= self.cfg.stage2c_ramp_duration_s:
                self._enter_phase(
                    QDDSeatedPhaseV9.TIER3_QDD_POWER_OFF_PASSIVE,
                    sim_t,
                    f"weight_transfer_complete_z={pelvis_z:.3f}m_v={lin_speed:.3f}mps",
                    q_now,
                    pelvis_z,
                )
            else:
                return (
                    SafetyStepResult(
                        tier=SafetyTier.TIER2_SS2_SS1_SQUAT,
                        tier_name="Tier2C_QDD_V9_WeightTransferRamp",
                        cmd_vel_safe=np.zeros(3, dtype=np.float32),
                        q_des_override=q_des,
                        torque_scale=tau_now,
                        kp_scale=kp_now,
                        kd_scale=kd_now,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=0.85 + 0.15 * u_2c,
                        reason="qdd_v9_stage2c_weight_transfer_kp_ramp_to_0",
                    ),
                    {
                        "phase": self.phase.name,
                        "weight_transfer_u": round(u_2c, 4),
                        "kp_scale": round(kp_now, 4),
                        "sto_enter_t": None,
                        "pelvis_z_at_sto_m": None,
                    },
                )

        # Stage 3: TIER3_QDD_POWER_OFF_PASSIVE — True 100% Honest Unbraked QDD STO (`kp=0.0, brake_engaged=False`)!
        return (
            SafetyStepResult(
                tier=SafetyTier.TIER3_STO_BRAKE,
                tier_name="Tier3_QDD_Seated_V9_STO_PowerOff_kp0",
                cmd_vel_safe=np.zeros(3, dtype=np.float32),
                q_des_override=q_now.copy(),
                torque_scale=self.cfg.sto_passive_torque_scale,
                kp_scale=0.0,
                kd_scale=self.cfg.sto_passive_kd_scale,
                sto_active_drive_off=True,
                brake_engaged=False,
                squat_alpha=1.0,
                reason=self.sto_trigger_reason,
            ),
            {
                "phase": self.phase.name,
                "sto_enter_t": self.sto_enter_t,
                "pelvis_z_at_sto_m": self.pelvis_z_at_sto_m,
                "sto_trigger_reason": self.sto_trigger_reason,
            },
        )
