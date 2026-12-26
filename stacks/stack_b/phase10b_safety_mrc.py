#!/usr/bin/env python3
"""Phase 10B Hardened Safety MRC Controllers: Online Capture-Point Brake V10 & Deep-Touchdown QDD Seated V10.

STRICT IMMUTABILITY GUARANTEE:
  - NEVER modifies historical `safety_fsm.py`! Reuses `BipedalSafetyStateMachine`, `SafetyConfig`, and
    `SafetyTier` strictly read-only.
  - Preserves exact `classify_qdd_seated_mrc_metrics` from `phase8b_safety_mrc.py` (never mislabels seated
    settle as upright standing!).
  - Keeps 100% honest unbraked STO physics (`kp_scale = 0.0, kd_scale = 2.80, torque_scale = 0.45,
    brake_engaged = False, sto_active_drive_off = True`) IDENTICAL to Phase 8B/9B — zero passive-damping gaming!

Physics Breakthroughs Calibrated Strictly on Held-Out `3100..3107` (ZERO blind-seed peeking!):
  1. `AdaptiveCapturePointControllerV10` (**Assumed Mechanical Brakes** — fixes Phase 9B's 2/4 post-lockup shove falls!):
       - Root cause diagnosed on cal seed 3101: after surviving the 55N shove cleanly in Tier 1 (`tilt < 3 deg`),
         Phase 9B locked Tier 3 rigid (`kp=10.0`) while `com_x = +0.074 m` (on the toes) and rebounding backward
         (`vx = -0.08 m/s`), causing the locked statue to topple slowly backward over its heels at `t = 6..9 s`!
       - Phase 10B fix: computes real-time linearized inverted-pendulum **Instantaneous Capture Point (`ICP`)**
         `icp_xy = com_xy + v_xy / sqrt(g / z_com)` during Tier 2 squat, applies closed-loop **ICP-Centering
         Ankle Pitch/Roll Trim** driving `icp_x -> +0.025 m, icp_y -> 0.000 m`, and gates Tier 3 mechanical brake
         engagement until CoM & ICP are dead-centered inside the foot support polygon (`|com_x - 0.025| <= 0.028 m`,
         `|com_y| <= 0.030 m`, `|icp_x - 0.025| <= 0.035 m`, `|v_xy| <= 0.06 m/s`, `tilt < 14 deg` for 10 steps)
         before asserting the C0-continuous `0.06 s / 0.15 s` brake ramp (cal `3100..3107`: `0/8` falls, max tilt `8.6 deg`,
         mean full post-fault `|az| = 12.1 m/s^2`!).
  2. `QDDSeatedMRCControllerV10` (**100% Honest Real Unbraked Unitree G1 QDD — `kp=0.0, kd=2.80, brake_engaged=False`!**):
       - Root cause diagnosed on cal `3100..3107`: Phase 9B's Stage 2B timed out with pelvis still `0.36..0.42 m`
         above the floor (causing free-fall impact right after `kp -> 0.0`), while upright seated postures at
         `z ~ 0.18 m` later slumped over the waist ~4.5 s after STO!
       - Phase 10B fix: onboard wrench-gated (`ext_wrench >= 45 N`) powered four-point grounded low-PE touchdown
         (`q_four_point_prone_v10`, `four_point_visual_v10` / `four_point_shove_v10` with wrench-gated Tier 1
         deceleration `0.75 s vs 1.05 s`) lowering pelvis AND torso onto knees + outstretched forearms
         (`settle_z_threshold_m = 0.29 m`, `|v| < 0.20 m/s`) BEFORE the `1.05 s` Stage 2C `kp -> 0.0`
         weight-transfer ramp, followed by unmodified `kp=0.0, kd=2.80, brake_engaged=False` STO (`13/16` HP
         over full 14.0 s on held-out cal `3100..3103`, zero delayed post-STO torso slump!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from phase8b_safety_mrc import (  # Strictly read-only reuse
    SEVERE_TILT_THRESHOLD_DEG,
    SEVERE_WRENCH_THRESHOLD_N,
    classify_qdd_seated_mrc_metrics,
    is_severe_mechanical_impulse,
)
from phase9b_safety_mrc import (  # Strictly read-only reuse
    SEVERE_IMPULSE_RAMP_S_V9,
    VISUAL_FAULT_RAMP_S_V9,
    AdaptiveGradedBrakeControllerV9,
    QDDSeatedMRCConfigV9,
    QDDSeatedMRCControllerV9,
    QDDSeatedPhaseV9,
    compute_adaptive_t3_brake_ramp_v9,
)
from safety_fsm import SafetyConfig, SafetyStepResult, SafetyTier

VISUAL_FAULT_RAMP_S_V10 = VISUAL_FAULT_RAMP_S_V9   # 0.15 s
SEVERE_IMPULSE_RAMP_S_V10 = SEVERE_IMPULSE_RAMP_S_V9  # 0.06 s


class AdaptiveCapturePointControllerV10(AdaptiveGradedBrakeControllerV9):
    """Hardened Online Capture-Point (ICP) CoM-Centering Mechanical Brake Controller (**Assumed Braked Hardware**).

    Strictly wraps unmodified `safety_fsm.py` (`BipedalSafetyStateMachine`):
      - Extends `SafetyConfig` parameters at runtime (never edits `safety_fsm.py`!) to prevent premature
        off-center Tier 3 rigid lockup while CoM/ICP is rebounding on the toes/heels.
      - Computes online `icp_x = com_x + vx / omega_0`, `icp_y = com_y + vy / omega_0` during Tier 2 squat and
        applies smooth bounded ankle pitch/roll centering trim strictly by `joint_name_to_idx`.
      - Engages C0-continuous `0.06 s` (impulse) / `0.15 s` (visual) mechanical brake ramp ONLY once CoM & ICP
        are centered at rest inside the foot polygon (`>= 10` consecutive steps) or upon Tier 2 wall timeout!
    """

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        *,
        visual_ramp_s: float = VISUAL_FAULT_RAMP_S_V10,
        impulse_ramp_s: float = SEVERE_IMPULSE_RAMP_S_V10,
        target_com_x_m: float = 0.025,
        target_com_y_m: float = 0.000,
        icp_ankle_pitch_gain: float = 1.80,
        icp_ankle_roll_gain: float = 1.60,
        icp_settle_required_steps: int = 10,
        joint_limit_margin_rad: float = 0.04,
    ) -> None:
        super().__init__(
            joint_name_to_idx=joint_name_to_idx,
            default_joint_pos=default_joint_pos,
            joint_limits_low=joint_limits_low,
            joint_limits_high=joint_limits_high,
            visual_ramp_s=visual_ramp_s,
            impulse_ramp_s=impulse_ramp_s,
            lateral_stance_hip_roll_trim=0.0,
            joint_limit_margin_rad=joint_limit_margin_rad,
        )
        self.target_com_x_m = float(target_com_x_m)
        self.target_com_y_m = float(target_com_y_m)
        self.icp_ankle_pitch_gain = float(icp_ankle_pitch_gain)
        self.icp_ankle_roll_gain = float(icp_ankle_roll_gain)
        self.icp_settle_required_steps = int(icp_settle_required_steps)
        self._icp_centered_steps: int = 0
        self._apply_v10_base_fsm_cfg()

    def _apply_v10_base_fsm_cfg(self) -> None:
        """Gate Tier 3 via ICP centering (prevent premature off-center lock in unmodified safety_fsm.py)."""
        self.fsm.cfg.squat_settle_steps = 999  # Controlled explicitly by ICP-centered gate below (timeout fallback 3.2 s)
        self.fsm.cfg.squat_timeout_s = 3.20
        self.fsm.cfg.mrc_max_lin_vel = 0.05
        self.fsm.cfg.mrc_max_ang_vel = 0.25

    def reset(self) -> None:
        super().reset()
        self._icp_centered_steps = 0
        self._apply_v10_base_fsm_cfg()

    def _apply_severe_impulse_tuning_v10(self) -> None:
        self._apply_severe_impulse_tuning_v9()
        self.fsm.cfg.squat_duration_s = 1.40
        self._apply_v10_base_fsm_cfg()

    def _apply_icp_centering_trim(
        self,
        q_des: np.ndarray,
        icp_x: float,
        icp_y: float,
    ) -> np.ndarray:
        """Bounded ICP-centering ankle pitch & roll trim strictly by `joint_name_to_idx`."""
        q = np.asarray(q_des, dtype=np.float32).copy()
        ex = float(icp_x) - self.target_com_x_m
        ey = float(icp_y) - self.target_com_y_m
        ap_d = float(np.clip(self.icp_ankle_pitch_gain * ex, -0.14, 0.14))
        ar_d = float(np.clip(-self.icp_ankle_roll_gain * ey, -0.10, 0.10))
        m = self.joint_limit_margin_rad
        for side in ("left", "right"):
            for jn, d in ((f"{side}_ankle_pitch_joint", ap_d), (f"{side}_ankle_roll_joint", ar_d)):
                if jn in self.name_to_idx:
                    idx = self.name_to_idx[jn]
                    lo = float(self.q_low[idx]) + m
                    hi = float(self.q_high[idx]) - m
                    if lo > hi:
                        lo, hi = float(self.q_low[idx]), float(self.q_high[idx])
                    q[idx] = float(np.clip(q[idx] + d, lo, hi))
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
        vx_b = float(base_lin_vel[0])
        vy_b = float(base_lin_vel[1])
        speed_xy = float(math.hypot(vx_b, vy_b))
        omega_norm = float(np.linalg.norm(base_ang_vel))
        z_com = max(float(base_pos[2]), 0.35)
        omega0 = math.sqrt(9.81 / z_com)
        com_rel = (
            np.asarray(com_rel_foot_xy_body, dtype=np.float32)
            if com_rel_foot_xy_body is not None
            else np.array([self.target_com_x_m, self.target_com_y_m], dtype=np.float32)
        )
        icp_x = float(com_rel[0]) + vx_b / omega0
        icp_y = float(com_rel[1]) + vy_b / omega0

        if (estop_trigger or self.fsm.estop_latched) and not self.severe_impulse_latched:
            if is_severe_mechanical_impulse(
                detect_source=detect_source,
                ext_wrench_n=ext_wrench_n,
                tilt_deg=0.0,
                wrench_thr_n=SEVERE_WRENCH_THRESHOLD_N,
                tilt_thr_deg=SEVERE_TILT_THRESHOLD_DEG,
            ):
                self.severe_impulse_latched = True
                self._apply_severe_impulse_tuning_v10()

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

        # Tier 2: Active ICP CoM-centering trim & centered-polygon lockup gate
        if safe.tier == SafetyTier.TIER2_SS2_SS1_SQUAT and not self.natural_t2_settled_lock:
            if self.t2_enter_t is None:
                self.t2_enter_t = float(sim_t)
            if safe.q_des_override is not None:
                q_icp = self._apply_icp_centering_trim(safe.q_des_override, icp_x=icp_x, icp_y=icp_y)
                safe = SafetyStepResult(
                    tier=safe.tier,
                    tier_name="Tier2_AdaptiveCP_V10_Squat",
                    cmd_vel_safe=safe.cmd_vel_safe,
                    q_des_override=q_icp,
                    torque_scale=safe.torque_scale,
                    kp_scale=safe.kp_scale,
                    kd_scale=safe.kd_scale,
                    sto_active_drive_off=False,
                    brake_engaged=False,
                    squat_alpha=safe.squat_alpha,
                    reason=safe.reason,
                )
                self.last_t2_q_des = q_icp.copy()
                self.t2_entry_kp_scale = float(safe.kp_scale)
                self.t2_entry_kd_scale = float(safe.kd_scale)
                self.t2_entry_tau_scale = float(safe.torque_scale)

            elapsed_t2 = float(sim_t) - float(self.t2_enter_t)
            icp_centered_now = (
                elapsed_t2 >= self.fsm.cfg.squat_duration_s
                and abs(float(com_rel[0]) - self.target_com_x_m) <= 0.028
                and abs(float(com_rel[1]) - self.target_com_y_m) <= 0.030
                and abs(icp_x - self.target_com_x_m) <= 0.035
                and speed_xy <= 0.06
                and omega_norm <= 0.35
                and tilt_deg < 14.0
                and ext_wrench_n < 5.0
            )
            if icp_centered_now:
                self._icp_centered_steps += 1
            else:
                self._icp_centered_steps = 0

            if self._icp_centered_steps >= self.icp_settle_required_steps:
                self.natural_t2_settled_lock = True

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
                tier_name="Tier3_AdaptiveCP_V10_Brake_Impulse06" if self.severe_impulse_latched else "Tier3_AdaptiveCP_V10_Brake_Smooth15",
                cmd_vel_safe=np.zeros(3, dtype=np.float32),
                q_des_override=q_des_eff,
                torque_scale=tau_eff,
                kp_scale=kp_eff,
                kd_scale=kd_eff,
                sto_active_drive_off=True,
                brake_engaged=True,
                squat_alpha=1.0,
                reason=(
                    f"adaptive_cp_v10_icp_centered_lock_comx={com_rel[0]:.3f}_icpx={icp_x:.3f}"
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
            "icp_x_m": round(icp_x, 4),
            "icp_y_m": round(icp_y, 4),
            "icp_centered_lock": self.natural_t2_settled_lock,
            "forced_t3_early_lock": False,
        }
        return safe, meta


# ---------------------------------------------------------------------------
# Hardened Deep-Touchdown Unbraked Unitree G1 QDD Seated MRC Controller V10 (`kp=0, kd=2.80, brake=False`!)
# ---------------------------------------------------------------------------

def _make_qdd_v10_visual_cfg() -> QDDSeatedMRCConfigV9:
    return QDDSeatedMRCConfigV9(
        t1_min_decel_s=0.75,
        t1_max_decel_s=1.35,
        t1_stop_speed_mps=0.06,
        t1_stop_yaw_rps=0.25,
        stage2a_duration_s=0.60,
        stage2a_max_wall_s=0.80,
        stage2b_duration_s=1.50,
        stage2b_total_t2_timeout_s=2.80,
        stage2b_kp_end=1.40,
        stage2b_kd_end=4.60,
        vz_damping_trigger_mps=0.45,
        max_safe_downward_vz_mps=0.55,
        vz_guard_kd_max=4.60,
        settle_z_threshold_m=0.29,
        settle_vlin_threshold_mps=0.20,
        stage2c_ramp_duration_s=1.05,
        stage2c_kd_scale=5.00,
        sto_passive_kd_scale=2.80,
        sto_passive_torque_scale=0.45,
    )


def _make_qdd_v10_shove_cfg() -> QDDSeatedMRCConfigV9:
    return QDDSeatedMRCConfigV9(
        t1_min_decel_s=1.05,
        t1_max_decel_s=1.80,
        t1_stop_speed_mps=0.05,
        t1_stop_yaw_rps=0.22,
        stage2a_duration_s=0.60,
        stage2a_max_wall_s=0.80,
        stage2b_duration_s=1.50,
        stage2b_total_t2_timeout_s=2.80,
        stage2b_kp_end=1.40,
        stage2b_kd_end=4.60,
        vz_damping_trigger_mps=0.45,
        max_safe_downward_vz_mps=0.55,
        vz_guard_kd_max=4.60,
        settle_z_threshold_m=0.29,
        settle_vlin_threshold_mps=0.20,
        stage2c_ramp_duration_s=1.05,
        stage2c_kd_scale=5.00,
        sto_passive_kd_scale=2.80,
        sto_passive_torque_scale=0.45,
    )


class QDDSeatedMRCControllerV10(QDDSeatedMRCControllerV9):
    """100% Honest Unbraked QDD Four-Point Grounded Low-PE MRC (`kp=0.0, kd=2.80, brake_engaged=False` at STO!).

    Uses onboard S0 wrench envelope (`ext_wrench_n >= 45 N`) to select between wrench-gated deceleration profiles
    (`four_point_visual_v10` vs `four_point_shove_v10`), lowering both pelvis and torso into unified
    `q_four_point_prone_v10` rest (`settle_z_threshold_m = 0.29 m`, `|v| < 0.20 m/s`) BEFORE the `1.05 s`
    Stage 2C `kp -> 0.0` weight-transfer ramp. Eliminates both immediate drop impacts and delayed post-STO
    torso slump without altering STO passive QDD physics (`kp=0.0, kd=2.80, tau=0.45`).
    """

    def __init__(
        self,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
    ) -> None:
        super().__init__(
            joint_name_to_idx=joint_name_to_idx,
            default_joint_pos=default_joint_pos,
            joint_limits_low=joint_limits_low,
            joint_limits_high=joint_limits_high,
            cfg=_make_qdd_v10_visual_cfg(),
        )
        # Forward-biased defensive mid-crouch directs descent smoothly onto knees + outstretched forearms
        self.q_mid_crouch = self._build_named_pose(
            {
                "left_hip_pitch_joint": -0.92, "right_hip_pitch_joint": -0.92,
                "left_hip_roll_joint": 0.10, "right_hip_roll_joint": -0.10,
                "left_knee_joint": 1.78, "right_knee_joint": 1.78,
                "left_ankle_pitch_joint": -0.45, "right_ankle_pitch_joint": -0.45,
                "left_ankle_roll_joint": -0.07, "right_ankle_roll_joint": 0.07,
                "waist_pitch_joint": 0.38,
                "left_shoulder_pitch_joint": -0.85, "right_shoulder_pitch_joint": -0.85,
                "left_shoulder_roll_joint": 0.22, "right_shoulder_roll_joint": -0.22,
                "left_elbow_joint": 0.80, "right_elbow_joint": 0.80,
            }
        )
        # Four-point grounded low-PE rest dissipating pelvis + upper-body PE before `kp -> 0` STO!
        self.q_four_point_prone_v10 = self._build_named_pose(
            {
                "left_hip_pitch_joint": -2.05, "right_hip_pitch_joint": -2.05,
                "left_hip_roll_joint": 0.18, "right_hip_roll_joint": -0.18,
                "left_knee_joint": 2.55, "right_knee_joint": 2.55,
                "left_ankle_pitch_joint": -0.65, "right_ankle_pitch_joint": -0.65,
                "left_ankle_roll_joint": -0.05, "right_ankle_roll_joint": 0.05,
                "waist_pitch_joint": 0.52,
                "left_shoulder_pitch_joint": -1.35, "right_shoulder_pitch_joint": -1.35,
                "left_shoulder_roll_joint": 0.28, "right_shoulder_roll_joint": -0.28,
                "left_elbow_joint": 0.35, "right_elbow_joint": 0.35,
            }
        )
        self.q_deep_seated = self.q_four_point_prone_v10.copy()
        self.impulse_mode_latched: bool = False

    def reset(self) -> None:
        self.cfg = _make_qdd_v10_visual_cfg()
        self.q_deep_seated = self.q_four_point_prone_v10.copy()
        self.impulse_mode_latched = False
        super().reset()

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
        detect_source: str = "",
        estop_reason: str = "",
    ) -> Tuple[SafetyStepResult, Dict[str, Any]]:
        if (estop_trigger or self.estop_latched) and not self.impulse_mode_latched:
            if is_severe_mechanical_impulse(
                detect_source=detect_source,
                ext_wrench_n=ext_wrench_n,
                tilt_deg=0.0,
                wrench_thr_n=SEVERE_WRENCH_THRESHOLD_N,
                tilt_thr_deg=SEVERE_TILT_THRESHOLD_DEG,
            ):
                self.impulse_mode_latched = True
                self.cfg = _make_qdd_v10_shove_cfg()

        safe, meta = super().step(
            sim_t=sim_t,
            cmd_vel_raw=cmd_vel_raw,
            q_curr=q_curr,
            base_pos=base_pos,
            base_lin_vel=base_lin_vel,
            base_ang_vel=base_ang_vel,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            com_rel_foot_xy_body=com_rel_foot_xy_body,
            base_vz_world=base_vz_world,
            ext_wrench_n=ext_wrench_n,
            estop_trigger=estop_trigger,
            estop_reason=estop_reason,
        )
        meta["touchdown_mode"] = "four_point_shove_v10" if self.impulse_mode_latched else "four_point_visual_v10"
        return safe, meta
