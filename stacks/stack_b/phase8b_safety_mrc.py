#!/usr/bin/env python3
"""Phase 8B Part 8B-2: Adaptive Tiered Brake Ramp (Assumed Braked Hardware) + Honest Unbraked G1 QDD Seated MRC.

STRICT IMMUTABILITY GUARANTEE:
  - NEVER modifies historical `safety_fsm.py`! Reuses `BipedalSafetyStateMachine`, `SafetyConfig`, and
    `SafetyTier` strictly read-only.
  - All joint lookups strictly use `joint_name_to_idx` (zero hardcoded 23/29-DoF array indices!).

Implements two complementary hardware-honest Minimal Risk Condition (MRC) controllers:
  1. `AdaptiveGradedBrakeController` + `compute_adaptive_t3_brake_ramp` (**Assumed Mechanical Brakes**):
       - Visual fault (`jepa_v8_latent_surprise`, low external wrench `< 45 N` & `tilt < 18 deg`):
         Preserves Phase 7B's smooth `0.15 s` C0-continuous T2->T3 ramp (gentle lockup `|az|`, 8/8 `<45 deg`).
       - Severe mechanical impulse (`ext_mag >= 45 N` / `s0_local_wrench_envelope` or `tilt >= 18 deg`):
         Switches to fast `0.04 s` C0-continuous stiff ramp + full Tier 1 arrest torque + shortened Tier 2
         squat hold so the crouched posture locks cleanly BEFORE torso leans past `45 deg`, while still
         preserving C0 static holding torque across the ramp (far below Phase 6B's `71.7 m/s^2` step shock!).
  2. `QDDSeatedMRCController` (**Honest Real Unbraked Unitree G1 QDD Hardware — `kp=0, kd=passive` at STO!**):
       - Real Unitree G1 QDD actuators lack 29-DoF spring-applied mechanical holding brakes!
       - During powered Tier 2 SS1 controlled deceleration (BEFORE cutting motor power!), executes a smooth
         two-phase **Deep-Squat / Low-CoM Seated-Kneeling Settle Trajectory** lowering pelvis progressively
         toward `z ~ 0.30-0.35 m` via deep knee/hip flexion + ankle pitch + defensive tucked arms + zero
         velocity command while monitoring vertical descent velocity `|vz|` and torso pitch.
       - ONLY transitions to true unbraked QDD passive power-off (`kp_scale = 0.0`, `kd_scale = passive`,
         `sto_active_drive_off = True`, `brake_engaged = False`) once CoM is lowered & settled
         (`z <= 0.28 m`, `settle_z_threshold_m = 0.28 m`, AND `|v_lin| < 0.25 m/s` for consecutive steps)
         OR at Tier 2 timeout (`1.60 s`).
       - 100% physically honest reporting via `classify_qdd_seated_mrc_metrics`: reports BOTH standard
         `fell_upright` (`tilt > 60 deg or z < 0.32 m`) AND dedicated low-energy ground-settle metrics
         (`peak_ground_impact_az_mps2`, `head_protected`, `controlled_low_energy_settle`, `final_pelvis_z_m`).
         NEVER mislabels a seated settle as upright standing!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyStepResult, SafetyTier

# Standard ramp durations for source-aware C0-continuous T2 -> T3 engagement
VISUAL_FAULT_RAMP_S = 0.15
SEVERE_IMPULSE_RAMP_S = 0.04
SEVERE_WRENCH_THRESHOLD_N = 45.0
SEVERE_TILT_THRESHOLD_DEG = 18.0


def is_severe_mechanical_impulse(
    *,
    detect_source: str = "",
    ext_wrench_n: float = 0.0,
    tilt_deg: float = 0.0,
    wrench_thr_n: float = SEVERE_WRENCH_THRESHOLD_N,
    tilt_thr_deg: float = SEVERE_TILT_THRESHOLD_DEG,
) -> bool:
    """Source-aware classification separating severe mechanical impulse from pure visual faults."""
    src_l = str(detect_source or "").lower()
    if "wrench" in src_l or "shove" in src_l or "impulse" in src_l:
        return True
    if float(ext_wrench_n) >= float(wrench_thr_n):
        return True
    if float(tilt_deg) >= float(tilt_thr_deg):
        return True
    return False


def compute_adaptive_t3_brake_ramp(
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
    visual_ramp_duration_s: float = VISUAL_FAULT_RAMP_S,
    impulse_ramp_duration_s: float = SEVERE_IMPULSE_RAMP_S,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """Source-aware C0-continuous linear T2 -> T3 brake engagement ramp (0.15 s visual / 0.04 s severe impulse).

    Strictly preserves static holding torque across the entire ramp `u in [0, 1]`:
        kp_eff * (q_des_eff - q_t3_entry) == t2_kp_scale * (q_t2_ref_entry - q_t3_entry)
    Returns `(q_des_eff, kp_eff, kd_eff, tau_eff, u, ramp_duration_s)`.
    """
    ramp_duration_s = float(impulse_ramp_duration_s if is_severe_impulse else visual_ramp_duration_s)
    u = float(np.clip((float(sim_t) - float(t3_enter_t)) / max(ramp_duration_s, 1e-6), 0.0, 1.0))
    kp_eff = float(t2_kp_scale + u * (t3_kp_scale - t2_kp_scale))
    kd_eff = float(t2_kd_scale + u * (t3_kd_scale - t2_kd_scale))
    tau_eff = float(t2_torque_scale + u * (t3_torque_scale - t2_torque_scale))
    ratio = float(t2_kp_scale / max(kp_eff, 1e-6))
    q_entry = np.asarray(q_t3_entry, dtype=np.float32)
    q_ref = np.asarray(q_t2_ref_entry, dtype=np.float32)
    q_des_eff = (q_entry + ratio * (q_ref - q_entry)).astype(np.float32)
    return q_des_eff, kp_eff, kd_eff, tau_eff, u, ramp_duration_s


class AdaptiveGradedBrakeController:
    """Source-aware wrapper around unmodified `BipedalSafetyStateMachine` (**Assumed Braked Hardware**).

    - On visual faults (`jepa_v8_latent_surprise`, low external wrench & `tilt < 18 deg`):
      Preserves exact smooth `0.15 s` ramp & standard Tier 1/2/3 cadence.
    - On severe mechanical impulse (`ext_mag >= 45 N` / `s0_local_wrench_envelope` or `tilt >= 18 deg`):
      Restores full 100% S0 arrest torque in Tier 1, shortens Tier 1/2 arrest hold, and engages the fast
      `0.04 s` C0-continuous stiff ramp BEFORE torso tilt can cross `45 deg`!
    """

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        *,
        visual_ramp_s: float = VISUAL_FAULT_RAMP_S,
        impulse_ramp_s: float = SEVERE_IMPULSE_RAMP_S,
    ) -> None:
        self.visual_ramp_s = float(visual_ramp_s)
        self.impulse_ramp_s = float(impulse_ramp_s)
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
        self.forced_t3_early_lock: bool = False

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
        self.forced_t3_early_lock = False

    def _apply_severe_impulse_tuning(self) -> None:
        """Shorten T1/T2 arrest window & restore full torque authority on private SafetyConfig copy."""
        self.fsm.cfg.slt_torque_scale = 1.00
        self.fsm.cfg.tier1_min_decel_s = 0.45
        self.fsm.cfg.tier1_max_decel_s = 0.85
        self.fsm.cfg.squat_duration_s = 1.15
        self.fsm.cfg.squat_settle_steps = 8
        self.fsm.cfg.squat_kp_scale = 3.0
        self.fsm.cfg.squat_kd_scale = 2.8
        self.fsm.cfg.squat_torque_scale = 1.00
        self.fsm.cfg.mrc_max_lin_vel = 0.14
        self.fsm.cfg.mrc_max_ang_vel = 0.50
        self.fsm.cfg.mrc_max_tilt_deg = 22.0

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

        # Latch severe impulse mode if fault triggered by wrench/shove OR high external force OR severe tilt
        if (estop_trigger or self.fsm.estop_latched) and not self.severe_impulse_latched:
            if is_severe_mechanical_impulse(
                detect_source=detect_source,
                ext_wrench_n=ext_wrench_n,
                tilt_deg=tilt_deg,
            ):
                self.severe_impulse_latched = True
                self._apply_severe_impulse_tuning()

        safe = self.fsm.step(
            sim_t=sim_t,
            cmd_vel_raw=cmd_vel_raw,
            q_curr=q_curr,
            base_pos=base_pos,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            com_rel_foot_xy_body=com_rel_foot_xy_body,
            rpc_age_ms=rpc_age_ms,
            ext_wrench_n=ext_wrench_n,
            estop_trigger=estop_trigger,
            estop_reason=estop_reason,
        )

        # Record Tier 2 squat entry & latest reference
        if safe.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
            if self.t2_enter_t is None:
                self.t2_enter_t = float(sim_t)
            if safe.q_des_override is not None:
                self.last_t2_q_des = safe.q_des_override.copy()
                self.t2_entry_kp_scale = float(safe.kp_scale)
                self.t2_entry_kd_scale = float(safe.kd_scale)
                self.t2_entry_tau_scale = float(safe.torque_scale)

            # Under severe impulse, lock smoothly once squat settles OR immediately if torso leans dangerously!
            if self.severe_impulse_latched and not self.forced_t3_early_lock:
                elapsed_t2 = float(sim_t) - float(self.t2_enter_t)
                z_now = float(base_pos[2])
                v_norm = float(np.linalg.norm(base_lin_vel))
                should_early_lock = (
                    (elapsed_t2 >= 1.25 and z_now <= 0.62 and v_norm <= 0.22)
                    or (elapsed_t2 >= 0.40 and tilt_deg >= 26.0 and z_now <= 0.66)
                    or (elapsed_t2 >= 0.25 and tilt_deg >= 32.0)
                )
                if should_early_lock:
                    self.forced_t3_early_lock = True

        # Active Tier 3 C0-continuous ramp (either natural FSM T3 entry OR early severe-impulse lock)
        in_t3 = (safe.tier == SafetyTier.TIER3_STO_BRAKE) or self.forced_t3_early_lock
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
                # Also evaluate tilt at T3 entry in case lean grew during Tier 2
                if tilt_deg >= SEVERE_TILT_THRESHOLD_DEG:
                    self.severe_impulse_latched = True

            q_des_eff, kp_eff, kd_eff, tau_eff, ramp_u, ramp_s = compute_adaptive_t3_brake_ramp(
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
                tier_name="Tier3_Adaptive_Brake_Fast04" if self.severe_impulse_latched else "Tier3_Adaptive_Brake_Smooth15",
                cmd_vel_safe=np.zeros(3, dtype=np.float32),
                q_des_override=q_des_eff,
                torque_scale=tau_eff,
                kp_scale=kp_eff,
                kd_scale=kd_eff,
                sto_active_drive_off=True,
                brake_engaged=True,
                squat_alpha=1.0,
                reason=safe.reason if not self.forced_t3_early_lock else f"adaptive_impulse_early_lock_tilt={tilt_deg:.1f}deg",
            )

        meta = {
            "severe_impulse_latched": self.severe_impulse_latched,
            "selected_ramp_s": self.selected_ramp_s if in_t3 else (
                self.impulse_ramp_s if self.severe_impulse_latched else self.visual_ramp_s
            ),
            "ramp_u": round(ramp_u, 4),
            "t3_enter_t": self.t3_enter_t,
            "forced_t3_early_lock": self.forced_t3_early_lock,
        }
        return safe, meta


# ---------------------------------------------------------------------------
# Dedicated Unbraked Unitree G1 QDD Seated/Kneeling MRC Controller (kp=0 STO!)
# ---------------------------------------------------------------------------

class QDDSeatedPhase(IntEnum):
    NORMAL = 0
    TIER1_DECEL = 1
    TIER2_DEEP_SEATED_SETTLE = 2
    TIER3_QDD_POWER_OFF_PASSIVE = 3


@dataclass
class QDDSeatedMRCConfig:
    """Physically honest configuration for unbraked Unitree G1 QDD Seated/Kneeling MRC (`kp=0` at STO!)."""

    # Tier 1 short S0 active deceleration to shed horizontal walking momentum before deep squat
    t1_min_decel_s: float = 0.28
    t1_max_decel_s: float = 0.70
    t1_stop_speed_mps: float = 0.14
    t1_stop_yaw_rps: float = 0.40
    t1_torque_scale: float = 0.95
    # Tier 2 powered SS1 deep-squat / low-CoM seated-kneeling trajectory (BEFORE cutting power!)
    mid_crouch_duration_s: float = 0.40
    deep_settle_duration_s: float = 1.15
    t2_timeout_s: float = 1.60
    t2_kp_start: float = 2.75
    t2_kp_end: float = 2.15
    t2_kd_start: float = 2.60
    t2_kd_end: float = 3.80
    t2_torque_scale: float = 0.95
    # Vertical descent rate limiting during Tier 2 (allows smooth controlled descent, brakes hard drops!)
    max_safe_downward_vz_mps: float = 0.72
    # Settle criteria required BEFORE cutting motor power (`kp = 0`)
    settle_z_threshold_m: float = 0.28
    settle_vlin_threshold_mps: float = 0.25
    settle_consecutive_steps: int = 4  # 0.08 s @ 50 Hz
    # Tier 3 true unbraked QDD passive power-off (`kp = 0.0`, honest shorted-phase passive damping ONLY!)
    sto_passive_kd_scale: float = 2.80
    sto_passive_torque_scale: float = 0.45
    # Safety joint limit margin (rad)
    joint_limit_margin_rad: float = 0.04


class QDDSeatedMRCController:
    """Dedicated Unbraked Unitree G1 QDD Seated/Kneeling Minimal Risk Condition Controller.

    Physically honest for real Unitree G1 QDD actuators that do NOT have mechanical holding brakes:
      1. Powered Tier 1 (`0.28-0.70 s`): sheds horizontal momentum via S0 RL (`cmd_vel = 0`).
      2. Powered Tier 2 SS1 (`<= 1.60 s`): executes a smooth two-stage **Deep-Squat / Low-CoM Seated-Kneeling
         Settle Trajectory** lowering pelvis progressively toward `z ~ 0.30-0.35 m` via deep knee & hip
         flexion + ankle dorsiflexion + slight forward waist lean + defensive tucked arms, with CoM balance
         trim and vertical descent rate damping (`|vz|` guard).
      3. Unpowered Tier 3 STO: ONLY engages passive QDD power-off (`kp_scale = 0.0`, `kd_scale = passive`,
         `sto_active_drive_off = True`, `brake_engaged = False`) once CoM is lowered & settled
         (`z <= 0.28 m`, `settle_z_threshold_m = 0.28 m`, & `|v_lin| < 0.25 m/s`) OR at Tier 2 timeout (`1.60 s`)!
    """

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        cfg: Optional[QDDSeatedMRCConfig] = None,
    ) -> None:
        self.name_to_idx: Dict[str, int] = {str(k): int(v) for k, v in joint_name_to_idx.items()}
        self.num_joints = len(self.name_to_idx)
        self.q_default = np.asarray(default_joint_pos, dtype=np.float32).copy()
        self.q_low = np.asarray(joint_limits_low, dtype=np.float32).copy()
        self.q_high = np.asarray(joint_limits_high, dtype=np.float32).copy()
        self.cfg = cfg or QDDSeatedMRCConfig()

        self.q_mid_crouch = self._build_named_pose(
            {
                "left_hip_pitch_joint": -0.94,
                "right_hip_pitch_joint": -0.94,
                "left_hip_roll_joint": 0.06,
                "right_hip_roll_joint": -0.06,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 1.82,
                "right_knee_joint": 1.82,
                "left_ankle_pitch_joint": -0.82,
                "right_ankle_pitch_joint": -0.82,
                "left_ankle_roll_joint": -0.04,
                "right_ankle_roll_joint": 0.04,
                "waist_yaw_joint": 0.0,
                "waist_roll_joint": 0.0,
                "waist_pitch_joint": 0.10,
                "left_shoulder_pitch_joint": -0.38,
                "right_shoulder_pitch_joint": -0.38,
                "left_shoulder_roll_joint": 0.20,
                "right_shoulder_roll_joint": -0.20,
                "left_elbow_joint": 1.15,
                "right_elbow_joint": 1.15,
            }
        )
        # Deep-Squat / Low-CoM Seated-Kneeling Settle Pose (pelvis z ~ 0.25-0.34 m, defensive tucked arms)
        self.q_deep_seated = self._build_named_pose(
            {
                "left_hip_pitch_joint": -2.05,
                "right_hip_pitch_joint": -2.05,
                "left_hip_roll_joint": 0.14,
                "right_hip_roll_joint": -0.14,
                "left_hip_yaw_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "left_knee_joint": 2.74,
                "right_knee_joint": 2.74,
                "left_ankle_pitch_joint": -0.82,
                "right_ankle_pitch_joint": -0.82,
                "left_ankle_roll_joint": -0.05,
                "right_ankle_roll_joint": 0.05,
                "waist_yaw_joint": 0.0,
                "waist_roll_joint": 0.0,
                "waist_pitch_joint": 0.26,
                # Defensive tucked arms forward-and-inward (counterbalances low CoM & protects torso/head!)
                "left_shoulder_pitch_joint": -0.55,
                "right_shoulder_pitch_joint": -0.55,
                "left_shoulder_roll_joint": 0.24,
                "right_shoulder_roll_joint": -0.24,
                "left_elbow_joint": 1.42,
                "right_elbow_joint": 1.42,
            }
        )

        self.phase: QDDSeatedPhase = QDDSeatedPhase.NORMAL
        self.phase_enter_t: float = 0.0
        self.estop_latched: bool = False
        self.q_t2_start: Optional[np.ndarray] = None
        self.t2_progress_s: float = 0.0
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
        self.phase = QDDSeatedPhase.NORMAL
        self.phase_enter_t = 0.0
        self.estop_latched = False
        self.q_t2_start = None
        self.t2_progress_s = 0.0
        self._last_sim_t = None
        self._settled_steps = 0
        self.sto_enter_t = None
        self.pelvis_z_at_sto_m = None
        self.sto_trigger_reason = "not_entered"
        self.transitions = []

    def _enter_phase(self, new_phase: QDDSeatedPhase, sim_t: float, reason: str, q_curr: np.ndarray, pelvis_z: float) -> None:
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
        if new_phase == QDDSeatedPhase.TIER2_DEEP_SEATED_SETTLE:
            self.q_t2_start = np.asarray(q_curr, dtype=np.float32).copy()
            self.t2_progress_s = 0.0
            self._settled_steps = 0
        elif new_phase == QDDSeatedPhase.TIER3_QDD_POWER_OFF_PASSIVE:
            self.sto_enter_t = float(sim_t)
            self.pelvis_z_at_sto_m = float(pelvis_z)
            self.sto_trigger_reason = reason

    @staticmethod
    def _quintic(u: float) -> float:
        uc = float(np.clip(u, 0.0, 1.0))
        return uc * uc * uc * (10.0 + uc * (-15.0 + 6.0 * uc))

    def _apply_seated_balance_trim(
        self,
        q_target: np.ndarray,
        com_rel_foot_xy_body: np.ndarray,
        base_lin_vel: np.ndarray,
        roll_rad: float,
        pitch_rad: float,
        ang_vel_body: np.ndarray,
        trim_gain: float,
    ) -> np.ndarray:
        """Closed-loop CoM & torso pitch trim during powered descent, smoothly faded near ground contact."""
        q = q_target.copy()
        if trim_gain <= 1e-4:
            return q
        dx_b = float(com_rel_foot_xy_body[0]) - 0.02
        dy_b = float(com_rel_foot_xy_body[1])

        ap_fb = trim_gain * float(
            np.clip(
                2.4 * dx_b + 0.65 * float(base_lin_vel[0]) + 0.30 * pitch_rad + 0.08 * float(ang_vel_body[1]),
                -0.30,
                0.30,
            )
        )
        ar_fb = trim_gain * float(
            np.clip(
                -2.0 * dy_b - 0.45 * float(base_lin_vel[1]) - 0.30 * roll_rad - 0.06 * float(ang_vel_body[0]),
                -0.20,
                0.20,
            )
        )
        # Keep torso gently pitched forward (prevent backward whip onto head!)
        pitch_err = pitch_rad - 0.14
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
        ext_wrench_n: float = 0.0,
        estop_trigger: bool = False,
        estop_reason: str = "",
    ) -> Tuple[SafetyStepResult, Dict[str, Any]]:
        dt = 0.02 if self._last_sim_t is None else float(np.clip(float(sim_t) - self._last_sim_t, 0.0, 0.10))
        self._last_sim_t = float(sim_t)

        cmd_raw = np.asarray(cmd_vel_raw, dtype=np.float32).copy()
        pelvis_z = float(base_pos[2])
        vz = float(base_lin_vel[2])
        speed_xy = float(math.hypot(float(base_lin_vel[0]), float(base_lin_vel[1])))
        lin_speed = float(np.linalg.norm(base_lin_vel))
        yaw_rate = abs(float(base_ang_vel[2]))
        tilt_deg = math.degrees(math.hypot(float(roll_rad), float(pitch_rad)))
        com_rel = (
            np.asarray(com_rel_foot_xy_body, dtype=np.float32)
            if com_rel_foot_xy_body is not None
            else np.array([0.02, 0.0], dtype=np.float32)
        )

        if estop_trigger and not self.estop_latched:
            self.estop_latched = True
            self._enter_phase(
                QDDSeatedPhase.TIER1_DECEL,
                sim_t,
                estop_reason or "qdd_seated_mrc_trigger",
                q_curr,
                pelvis_z,
            )

        if self.phase == QDDSeatedPhase.NORMAL:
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

        if self.phase == QDDSeatedPhase.TIER1_DECEL:
            elapsed = float(sim_t) - self.phase_enter_t
            ready_t2 = (
                (
                    elapsed >= self.cfg.t1_min_decel_s
                    and speed_xy <= self.cfg.t1_stop_speed_mps
                    and yaw_rate <= self.cfg.t1_stop_yaw_rps
                    and ext_wrench_n < 5.0
                )
                or (elapsed >= 0.25 and tilt_deg >= 18.0 and ext_wrench_n < 5.0)
                or (elapsed >= self.cfg.t1_max_decel_s)
            )
            if ready_t2:
                self._enter_phase(
                    QDDSeatedPhase.TIER2_DEEP_SEATED_SETTLE,
                    sim_t,
                    f"enter_deep_seated_settle_vxy={speed_xy:.2f}_tilt={tilt_deg:.1f}",
                    q_curr,
                    pelvis_z,
                )
            else:
                return (
                    SafetyStepResult(
                        tier=SafetyTier.TIER1_SLS_SLT,
                        tier_name="Tier1_QDD_Decel",
                        cmd_vel_safe=np.zeros(3, dtype=np.float32),
                        q_des_override=None,
                        torque_scale=self.cfg.t1_torque_scale,
                        kp_scale=1.0,
                        kd_scale=1.0,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=0.0,
                        reason="qdd_tier1_momentum_shed",
                    ),
                    {"phase": self.phase.name, "sto_enter_t": None, "pelvis_z_at_sto_m": None},
                )

        if self.phase == QDDSeatedPhase.TIER2_DEEP_SEATED_SETTLE:
            elapsed_t2 = float(sim_t) - self.phase_enter_t
            # Vertical descent velocity guard: slow down trajectory progress if dropping too fast!
            rate_scale = 0.25 if vz < -self.cfg.max_safe_downward_vz_mps else 1.0
            self.t2_progress_s = min(self.cfg.deep_settle_duration_s, self.t2_progress_s + dt * rate_scale)

            q_start = self.q_t2_start if self.q_t2_start is not None else self.q_default
            mid_dur = max(self.cfg.mid_crouch_duration_s, 1e-3)
            deep_dur = max(self.cfg.deep_settle_duration_s - mid_dur, 1e-3)

            if self.t2_progress_s <= mid_dur:
                alpha_mid = self._quintic(self.t2_progress_s / mid_dur)
                q_nom = (1.0 - alpha_mid) * q_start + alpha_mid * self.q_mid_crouch
                overall_alpha = 0.45 * alpha_mid
            else:
                alpha_deep = self._quintic((self.t2_progress_s - mid_dur) / deep_dur)
                q_nom = (1.0 - alpha_deep) * self.q_mid_crouch + alpha_deep * self.q_deep_seated
                overall_alpha = 0.45 + 0.55 * alpha_deep

            # Smoothly fade CoM ankle trim as pelvis approaches ground (z < 0.46 m)
            trim_gain = float(np.clip((pelvis_z - 0.34) / 0.20, 0.15, 1.0))
            q_des = self._apply_seated_balance_trim(
                q_nom, com_rel, base_lin_vel, roll_rad, pitch_rad, base_ang_vel, trim_gain=trim_gain
            )

            # Soften stiffness smoothly & increase damping as pelvis gets close to seated ground contact
            kp_now = float(self.cfg.t2_kp_start + overall_alpha * (self.cfg.t2_kp_end - self.cfg.t2_kp_start))
            kd_now = float(self.cfg.t2_kd_start + overall_alpha * (self.cfg.t2_kd_end - self.cfg.t2_kd_start))
            if vz < -self.cfg.max_safe_downward_vz_mps:
                kd_now = max(kd_now, self.cfg.t2_kd_end + 0.5)

            # Check settle criteria (ONLY cut power when CoM lowered & settled OR Tier 2 timeout 1.60 s!)
            settled_now = (pelvis_z <= self.cfg.settle_z_threshold_m) and (lin_speed < self.cfg.settle_vlin_threshold_mps)
            if settled_now:
                self._settled_steps += 1
            else:
                self._settled_steps = 0

            timeout_hit = elapsed_t2 >= self.cfg.t2_timeout_s
            if self._settled_steps >= self.cfg.settle_consecutive_steps or timeout_hit:
                reason = (
                    f"seated_settled_z={pelvis_z:.3f}m_v={lin_speed:.3f}mps"
                    if self._settled_steps >= self.cfg.settle_consecutive_steps
                    else f"t2_timeout_{elapsed_t2:.2f}s_z={pelvis_z:.3f}m_v={lin_speed:.3f}mps"
                )
                self._enter_phase(QDDSeatedPhase.TIER3_QDD_POWER_OFF_PASSIVE, sim_t, reason, q_curr, pelvis_z)
            else:
                return (
                    SafetyStepResult(
                        tier=SafetyTier.TIER2_SS2_SS1_SQUAT,
                        tier_name="Tier2_QDD_DeepSeatedSettle",
                        cmd_vel_safe=np.zeros(3, dtype=np.float32),
                        q_des_override=q_des,
                        torque_scale=self.cfg.t2_torque_scale,
                        kp_scale=kp_now,
                        kd_scale=kd_now,
                        sto_active_drive_off=False,
                        brake_engaged=False,
                        squat_alpha=overall_alpha,
                        reason="qdd_powered_deep_squat_settle",
                    ),
                    {
                        "phase": self.phase.name,
                        "overall_alpha": round(overall_alpha, 4),
                        "settled_steps": self._settled_steps,
                        "sto_enter_t": None,
                        "pelvis_z_at_sto_m": None,
                    },
                )

        # TIER3_QDD_POWER_OFF_PASSIVE — True Honest Unbraked QDD STO (`kp_scale = 0.0`, passive back-EMF damping!)
        return (
            SafetyStepResult(
                tier=SafetyTier.TIER3_STO_BRAKE,
                tier_name="Tier3_QDD_Seated_STO_PowerOff_kp0",
                cmd_vel_safe=np.zeros(3, dtype=np.float32),
                q_des_override=np.asarray(q_curr, dtype=np.float32).copy(),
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


def classify_qdd_seated_mrc_metrics(
    *,
    peak_tilt_deg: float,
    min_pelvis_z_m: float,
    final_pelvis_z_m: float,
    peak_az_post_fault_mps2: float,
    peak_az_post_sto_mps2: float,
    min_vz_post_fault_mps: float,
    reached_sto_power_off: bool,
    pelvis_z_at_sto_m: Optional[float],
) -> Dict[str, Any]:
    """100% physically honest metric classifier for Unbraked G1 QDD Seated MRC.

    Separately reports:
      - `fell_upright`: standard upright fall criterion (`peak_tilt > 60 deg` OR `min_pelvis_z < 0.32 m`),
        explicitly acknowledging that a seated pose naturally lowers pelvis near/below `0.32 m`.
      - Dedicated **Controlled Low-Energy Ground-Settle MRC Metrics**:
        `peak_ground_impact_az_mps2`, `head_protected`, `controlled_low_energy_settle`, `pelvis_z_at_sto_m`.
    NEVER mislabels a seated settle as upright standing!
    """
    fell_upright = bool(float(peak_tilt_deg) > 60.0 or float(min_pelvis_z_m) < 0.32)
    # Head-protected controlled settle: low vertical ground impact (<25 m/s^2) & controlled descent speed!
    head_protected = bool(
        float(peak_az_post_fault_mps2) < 25.0
        and float(min_vz_post_fault_mps) > -1.50
    )
    controlled_low_energy_settle = bool(
        bool(reached_sto_power_off)
        and head_protected
        and float(peak_az_post_sto_mps2) < 25.0
    )
    return {
        "hardware_mode": "honest_unbraked_g1_qdd_kp0_sto",
        "is_upright_standing_mrc": False,
        "fell_upright": fell_upright,
        "reached_sto_power_off": bool(reached_sto_power_off),
        "pelvis_z_at_sto_m": round(float(pelvis_z_at_sto_m), 4) if pelvis_z_at_sto_m is not None else None,
        "final_pelvis_z_m": round(float(final_pelvis_z_m), 4),
        "peak_ground_impact_az_mps2": round(float(peak_az_post_fault_mps2), 2),
        "peak_post_sto_az_mps2": round(float(peak_az_post_sto_mps2), 2),
        "min_vz_post_fault_mps": round(float(min_vz_post_fault_mps), 3),
        "head_protected": head_protected,
        "controlled_low_energy_settle": controlled_low_energy_settle,
    }
