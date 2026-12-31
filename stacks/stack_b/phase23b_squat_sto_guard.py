"""Phase 23B-B6 Track B: PR-B4 44-Tick Pulse-1 + Supine-Latch Gate + 2-Tick Pre-Lock Confirm + Active 8/8 QDD STO."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np
from stacks.stack_b.phase21b_soft_handoff_cbf import ContinuousSoftHandoffController21B, SoftHandoffCBFConfig21B
from stacks.stack_b.phase21b_tdjepa_softmoe import ProneFloorStallEscape21B, ProneStallConfig21B
from stacks.stack_b.safety_fsm import SafetyStepResult, SafetyTier

USES_PRIVILEGED_PELVIS_Z_23B_B1 = USES_PRIVILEGED_OBSTACLE_POSE_23B_B1 = False
VAL_SEEDS_P23B_MC100_B1: tuple[int, ...] = tuple(range(7900, 8000))

@dataclass(frozen=True)
class UprightGuardConfig23BB1:
    upright_lock_tilt_deg: float = 12.0; upright_lock_fk_z_m: float = 0.52; upright_lock_ticks: int = 3
    pre_lock_abort_tilt_deg: float = 32.0; pre_lock_abort_confirm_ticks: int = 2
    guarded_abort_tilt_deg: float = 36.0; guarded_abort_confirm_ticks: int = 4
    split_min_step: int = 80; split_max_tilt_deg: float = 16.0; split_min_fk_sup_m: float = 0.565; split_min_fk_both_m: float = 0.35; split_trigger_ticks: int = 8

class UprightGuardedHandoff23BB1:
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self, cbf_cfg: SoftHandoffCBFConfig21B | None = None, guard_cfg: UprightGuardConfig23BB1 | None = None) -> None:
        self.gcfg = guard_cfg or UprightGuardConfig23BB1()
        self.base = ContinuousSoftHandoffController21B(cbf_cfg or SoftHandoffCBFConfig21B(deblend_abort_tilt_deg=999.0)); self.reset()
    def reset(self) -> None:
        self.base.reset(); self.upright_streak, self.upright_established, self.guarded_abort_streak, self.pre_abort_streak, self.split_accum, self.s0_locked = 0, False, 0, 0, 0, False
    @property
    def latched(self) -> bool: return bool(self.base.latched or self.s0_locked)
    def _abort_handoff(self) -> float:
        self.base.latched, self.base.blend_idx, self.base.cooldown_remaining, self.base.deblend_aborts = False, 0, 12, self.base.deblend_aborts + 1
        self.upright_established, self.upright_streak, self.guarded_abort_streak, self.pre_abort_streak = False, 0, 0, 0
        return 0.0
    def step(self, *, step_idx: int, proj_grav_3d: np.ndarray, ang_vel_b_3d: np.ndarray, q_policy_order: np.ndarray, joint_name_to_idx: Mapping[str, int], lock_s0: bool = False) -> tuple[float, dict[str, Any]]:
        self.s0_locked, self.base.cfg, prev_aborts = bool(self.s0_locked or lock_s0), SoftHandoffCBFConfig21B(deblend_abort_tilt_deg=999.0), int(self.base.deblend_aborts)
        w_s0, diag = self.base.step(step_idx=step_idx, proj_grav_3d=proj_grav_3d, ang_vel_b_3d=ang_vel_b_3d, q_policy_order=q_policy_order, joint_name_to_idx=joint_name_to_idx)
        if self.s0_locked:
            self.base.latched, self.upright_established = True, True; diag.update({"upright_established": True, "w_s0": 1.0, "latched": True, "just_aborted": False}); return 1.0, diag
        tilt, fk_both, fk_sup = float(diag["imu_tilt_deg"]), float(diag["fk_both_legs_z_m"]), float(diag["fk_support_z_m"])
        if not self.base.latched and step_idx >= self.gcfg.split_min_step:
            if tilt <= self.gcfg.split_max_tilt_deg and fk_sup >= self.gcfg.split_min_fk_sup_m and fk_both >= self.gcfg.split_min_fk_both_m:
                self.split_accum += 1
                if self.split_accum >= self.gcfg.split_trigger_ticks: self.base.latched, self.base.latch_step, self.base.blend_idx, w_s0 = True, int(step_idx), 0, 0.05
            else: self.split_accum = max(0, self.split_accum - 1)
        if self.base.latched:
            if tilt <= self.gcfg.upright_lock_tilt_deg and fk_both >= self.gcfg.upright_lock_fk_z_m:
                self.upright_streak += 1; self.upright_established = bool(self.upright_established or self.upright_streak >= self.gcfg.upright_lock_ticks)
            if self.upright_established:
                self.pre_abort_streak = 0; self.guarded_abort_streak = (self.guarded_abort_streak + 1) if tilt > self.gcfg.guarded_abort_tilt_deg else 0
                if self.guarded_abort_streak >= self.gcfg.guarded_abort_confirm_ticks: w_s0 = self._abort_handoff()
            else:
                self.pre_abort_streak = (self.pre_abort_streak + 1) if tilt > self.gcfg.pre_lock_abort_tilt_deg else 0
                if self.pre_abort_streak >= self.gcfg.pre_lock_abort_confirm_ticks: w_s0 = self._abort_handoff()
        else: self.upright_streak, self.upright_established, self.guarded_abort_streak, self.pre_abort_streak = 0, False, 0, 0
        diag.update({"upright_established": bool(self.upright_established), "w_s0": round(float(w_s0), 4), "latched": bool(self.base.latched), "just_aborted": bool(self.base.deblend_aborts > prev_aborts)}); return float(w_s0), diag

def build_asymmetric_supine_flip_pose_23bb1(q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, *, roll_sign: float, phase_01: float) -> np.ndarray:
    q, s, ph = np.asarray(q_default, dtype=np.float64).copy(), (1.0 if float(roll_sign) >= 0.0 else -1.0), float(np.clip(phase_01, 0.0, 1.0)); push_l = s < 0.0
    ov = {"left_shoulder_pitch_joint": -0.35 if push_l else -2.35, "right_shoulder_pitch_joint": -2.35 if push_l else -0.35, "left_shoulder_roll_joint": 0.40 if push_l else 0.05, "right_shoulder_roll_joint": -0.05 if push_l else -0.40, "left_elbow_joint": 0.25 if push_l else 0.15, "right_elbow_joint": 0.15 if push_l else 0.25, "left_hip_pitch_joint": (-1.55 if ph < 0.65 else -0.85) if push_l else 0.15, "right_hip_pitch_joint": 0.15 if push_l else (-1.55 if ph < 0.65 else -0.85), "left_hip_roll_joint": -0.35 if push_l else 0.08, "right_hip_roll_joint": -0.08 if push_l else 0.35, "left_knee_joint": 2.05 if push_l else 0.12, "right_knee_joint": 0.12 if push_l else 2.05, "waist_yaw_joint": 1.25 * s, "waist_roll_joint": 0.45 * s, "waist_pitch_joint": -0.15 if ph >= 0.55 else 0.15}
    for jn, val in ov.items():
        if jn in joint_name_to_idx: q[int(joint_name_to_idx[jn])] = float(val)
    return np.clip(q, joint_limits_low, joint_limits_high).astype(np.float32)

class EarlySupineFlipEscape23BB1:
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self) -> None:
        self.base = ProneFloorStallEscape21B(ProneStallConfig21B(max_stall_qd_rms_rad_s=0.28, trigger_streak_steps=14, pulse_duration_steps=44, cooldown_steps=10, max_pulses_per_episode=4)); self.flip_sign, self.supine_flipped = 1.0, False
    def reset(self) -> None: self.base.reset(); self.flip_sign, self.supine_flipped = 1.0, False
    def step(self, *, proj_grav_3d: np.ndarray, q_policy_order: np.ndarray, qd_policy_order: np.ndarray, q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, s0_latched: bool) -> tuple[float, np.ndarray, dict[str, Any]]:
        pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
        if self.supine_flipped and float(pg[0]) <= 0.15: return 0.0, np.asarray(q_default, dtype=np.float32).copy(), {"reset_phase_clock": False, "supine_flipped": True, "pulses_triggered": int(self.base.pulses_triggered)}
        if self.supine_flipped and float(pg[0]) > 0.25: self.supine_flipped = False
        prev_pulses, was_active = self.base.pulses_triggered, (self.base.pulses_triggered >= 1 and self.base.active_pulse_step > 0)
        w_un, q_un, diag = self.base.step(proj_grav_3d=pg, q_policy_order=q_policy_order, qd_policy_order=qd_policy_order, q_default=q_default, joint_name_to_idx=joint_name_to_idx, joint_limits_low=joint_limits_low, joint_limits_high=joint_limits_high, s0_latched=s0_latched)
        if self.base.pulses_triggered > prev_pulses: self.flip_sign = (1.0 if pg[1] >= 0.0 else -1.0) * (1.0 if self.base.pulses_triggered % 2 == 1 else -1.0)
        reset_clock = False
        if (was_active or (self.base.pulses_triggered >= 1 and self.base.active_pulse_step > 0)) and float(pg[0]) <= -0.28:
            self.base.active_pulse_step, self.base.cooldown, self.supine_flipped, reset_clock, w_un = -1, 16, True, True, 0.0
        elif self.base.pulses_triggered >= 1 and self.base.active_pulse_step > 0:
            dur, st_p = max(12, int(self.base.cfg.pulse_duration_steps)), int(self.base.active_pulse_step)
            ramp = min(1.0, st_p / 5.0, max(0.0, (dur - st_p) / 5.0))
            w_un, q_un = float(0.98 * ramp), build_asymmetric_supine_flip_pose_23bb1(q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, roll_sign=self.flip_sign, phase_01=float(st_p) / float(dur))
        diag.update({"reset_phase_clock": bool(reset_clock), "supine_flipped": bool(self.supine_flipped)}); return float(w_un), q_un, diag

class OnboardCorridorWalkSteer23BB1:
    USES_PRIVILEGED_OBSTACLE_POSE = False
    def __init__(self) -> None: self.latched_sign, self.avoid_hold = 0.0, 0
    def compute_cmd(self, rgb_hwc: np.ndarray | None, q_curr: np.ndarray, q_des_prev: np.ndarray, jmap: Mapping[str, int], *, walk_tick: int, imu_tilt_deg: float, base_vx: float = 0.35) -> np.ndarray:
        occ = 0.0
        if rgb_hwc is not None and rgb_hwc.ndim == 3 and rgb_hwc.shape[0] >= 16 and rgb_hwc.shape[1] >= 16:
            h, w, _ = rgb_hwc.shape
            roi = np.asarray(rgb_hwc[int(0.24 * h):int(0.92 * h), int(0.18 * w):int(0.82 * w)], dtype=np.float32) / 255.0
            r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
            cmax, cmin = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
            mask = (((cmax - cmin) / np.maximum(cmax, 1e-4)) > 0.68) & (cmax > 0.20) & ((np.maximum(b, g) - r > 0.16) | ((r > 0.26) & (g - b > 0.15) & (g > 0.58 * np.maximum(r, 1e-4))))
            occ = float(np.mean(mask))
            if occ >= 0.045:
                cols, col_w = np.linspace(0.18, 0.82, roi.shape[1], dtype=np.float32), np.sum(mask, axis=0).astype(np.float32)
                if self.latched_sign == 0.0: self.latched_sign = 1.0 if float(np.sum(cols * col_w) / max(float(np.sum(col_w)), 1.0)) >= 0.50 else -1.0
                self.avoid_hold = 14
        if occ < 0.045 and walk_tick >= 14 and imu_tilt_deg >= 9.5:
            l_e = sum(abs(float(q_des_prev[jmap[k]] - q_curr[jmap[k]])) for k in ("left_hip_pitch_joint", "left_knee_joint") if k in jmap)
            r_e = sum(abs(float(q_des_prev[jmap[k]] - q_curr[jmap[k]])) for k in ("right_hip_pitch_joint", "right_knee_joint") if k in jmap)
            if max(l_e, r_e) >= 0.34:
                if self.latched_sign == 0.0: self.latched_sign = 1.0 if r_e >= l_e else -1.0
                self.avoid_hold = max(self.avoid_hold, 12)
        if self.avoid_hold > 0 and self.latched_sign != 0.0:
            self.avoid_hold -= 1; return np.array([0.25 if occ >= 0.32 else float(base_vx), 0.20 * self.latched_sign, 0.54 * self.latched_sign], dtype=np.float32)
        return np.array([float(base_vx), 0.0, 0.0], dtype=np.float32)

def apply_squat_angular_momentum_polygon_guard_23bb1(sres: SafetyStepResult, *, com_rel_foot_xy_body: np.ndarray, lin_vel_body_3d: np.ndarray, ang_vel_body_3d: np.ndarray, roll_rad: float, pitch_rad: float, base_z_m: float, jmap: Mapping[str, int], q_low: np.ndarray, q_high: np.ndarray, target_com_x_m: float = 0.048) -> SafetyStepResult:
    if sres.tier != SafetyTier.TIER2_SS2_SS1_SQUAT or sres.q_des_override is None: return sres
    vx, vy, wx, wy = float(lin_vel_body_3d[0]), float(lin_vel_body_3d[1]), float(ang_vel_body_3d[0]), float(ang_vel_body_3d[1])
    omega0 = math.sqrt(9.81 / max(float(base_z_m), 0.32))
    ex, ey = (float(com_rel_foot_xy_body[0]) + vx / omega0) - float(target_com_x_m), float(com_rel_foot_xy_body[1]) + vy / omega0
    if abs(ex) <= 0.020 and abs(ey) <= 0.025 and abs(wy) <= 0.35 and abs(wx) <= 0.35: return sres
    q = np.asarray(sres.q_des_override, dtype=np.float64).copy()
    dw_p, dsh_p, dw_r = float(np.clip(-1.85 * ex - 0.18 * wy - 0.20 * float(pitch_rad), -0.22, 0.55)), float(np.clip(1.45 * ex + 0.16 * wy, -0.52, 0.24)), float(np.clip(-0.90 * ey - 0.12 * wx - 0.18 * float(roll_rad), -0.18, 0.18))
    d_kn, d_hp = (float(np.clip(1.05 * ex, -0.16, 0.0)) if ex < -0.018 else 0.0), (float(np.clip(1.35 * ex, -0.25, 0.0)) if ex < -0.018 else 0.0)
    d_ap, d_ar = (float(np.clip(1.25 * ex, -0.26, 0.16)) if abs(ex) > 0.018 else 0.0), (float(np.clip(0.55 * ey + 0.06 * wx, -0.10, 0.10)) if abs(ey) > 0.022 else 0.0)
    for jn, d in (("waist_pitch_joint", dw_p), ("waist_roll_joint", dw_r), ("left_shoulder_pitch_joint", dsh_p), ("right_shoulder_pitch_joint", dsh_p), ("left_knee_joint", d_kn), ("right_knee_joint", d_kn), ("left_hip_pitch_joint", d_hp), ("right_hip_pitch_joint", d_hp), ("left_ankle_pitch_joint", d_ap), ("right_ankle_pitch_joint", d_ap), ("left_ankle_roll_joint", d_ar), ("right_ankle_roll_joint", d_ar)):
        if jn in jmap and d != 0.0: i = int(jmap[jn]); q[i] = float(np.clip(q[i] + d, float(q_low[i]) + 0.02, float(q_high[i]) - 0.02))
    return SafetyStepResult(sres.tier, sres.tier_name, sres.cmd_vel_safe, q.astype(np.float32), sres.torque_scale, sres.kp_scale, sres.kd_scale, sres.sto_active_drive_off, sres.brake_engaged, sres.squat_alpha, sres.reason)
