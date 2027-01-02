"""Phase 23B-B13 Track B: FK Crouch Trim (7962) + Pre-STO CoM Settle (7902) + Pulse-3 Unjam + Prone RL."""
from __future__ import annotations
import math; from dataclasses import dataclass; from typing import Any, Mapping; import numpy as np
from stacks.stack_b.phase21b_soft_handoff_cbf import ContinuousSoftHandoffController21B, SoftHandoffCBFConfig21B, estimate_dual_leg_fk_symmetry_21b
from stacks.stack_b.phase21b_tdjepa_softmoe import ProneFloorStallEscape21B, ProneStallConfig21B, build_prone_knee_tuck_synergy_pose_21b
from stacks.stack_b.safety_fsm import SafetyStepResult, SafetyTier
USES_PRIVILEGED_PELVIS_Z_23B_B1 = USES_PRIVILEGED_OBSTACLE_POSE_23B_B1 = False
VAL_SEEDS_P23B_MC100_B1, TRAIN_P21B_FT_SEEDS_23BB13, TRAIN_P21B_SEL_SEEDS_23BB13 = tuple(range(7900, 8000)), tuple(range(24000, 24096)), tuple(range(24100, 24160))
@dataclass(frozen=True)
class UprightGuardConfig23BB1:
    upright_lock_tilt_deg: float = 12.0; upright_lock_fk_z_m: float = 0.38; upright_lock_ticks: int = 2; pre_lock_abort_tilt_deg: float = 40.0; pre_lock_abort_confirm_ticks: int = 5
    guarded_abort_tilt_deg: float = 44.0; guarded_abort_confirm_ticks: int = 7; split_min_step: int = 80; split_max_tilt_deg: float = 16.0; split_min_fk_sup_m: float = 0.565; split_min_fk_both_m: float = 0.35; split_trigger_ticks: int = 8
class UprightGuardedHandoff23BB1:
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self, cbf_cfg: SoftHandoffCBFConfig21B | None = None, guard_cfg: UprightGuardConfig23BB1 | None = None) -> None: self.gcfg, self.base = (guard_cfg or UprightGuardConfig23BB1()), ContinuousSoftHandoffController21B(cbf_cfg or SoftHandoffCBFConfig21B(deblend_abort_tilt_deg=999.0)); self.reset()
    def reset(self) -> None: self.base.reset(); self.upright_streak, self.upright_established, self.guarded_abort_streak, self.pre_abort_streak, self.split_accum, self.s0_locked, self.s0_full_ticks = 0, False, 0, 0, 0, False, 0
    @property
    def latched(self) -> bool: return bool(self.base.latched or self.s0_locked)
    def _abort_handoff(self) -> float: self.base.latched, self.base.blend_idx, self.base.cooldown_remaining, self.base.deblend_aborts, self.upright_established, self.upright_streak, self.guarded_abort_streak, self.pre_abort_streak, self.s0_full_ticks = False, 0, 12, self.base.deblend_aborts + 1, False, 0, 0, 0, 0; return 0.0
    def step(self, *, step_idx: int, proj_grav_3d: np.ndarray, ang_vel_b_3d: np.ndarray, q_policy_order: np.ndarray, joint_name_to_idx: Mapping[str, int], lock_s0: bool = False) -> tuple[float, dict[str, Any]]:
        self.s0_locked, self.base.cfg, prev_aborts = bool(self.s0_locked or lock_s0), SoftHandoffCBFConfig21B(deblend_abort_tilt_deg=999.0), int(self.base.deblend_aborts)
        w_s0, diag = self.base.step(step_idx=step_idx, proj_grav_3d=proj_grav_3d, ang_vel_b_3d=ang_vel_b_3d, q_policy_order=q_policy_order, joint_name_to_idx=joint_name_to_idx)
        if self.s0_locked: self.base.latched, self.upright_established, self.s0_full_ticks = True, True, self.s0_full_ticks + 1; diag.update({"upright_established": True, "w_s0": 1.0, "latched": True, "just_aborted": False, "s0_full_ticks": self.s0_full_ticks}); return 1.0, diag
        tilt, fk_both, fk_sup = float(diag["imu_tilt_deg"]), float(diag["fk_both_legs_z_m"]), float(diag["fk_support_z_m"])
        if not self.base.latched and step_idx >= self.gcfg.split_min_step:
            self.split_accum = (self.split_accum + 1) if (tilt <= self.gcfg.split_max_tilt_deg and fk_sup >= self.gcfg.split_min_fk_sup_m and fk_both >= self.gcfg.split_min_fk_both_m) else max(0, self.split_accum - 1)
            if self.split_accum >= self.gcfg.split_trigger_ticks: self.base.latched, self.base.latch_step, self.base.blend_idx, w_s0 = True, int(step_idx), 0, 0.05
        if self.base.latched:
            if (tilt <= self.gcfg.upright_lock_tilt_deg and fk_both >= self.gcfg.upright_lock_fk_z_m) or (tilt <= 10.5 and fk_sup >= self.gcfg.split_min_fk_sup_m and fk_both >= self.gcfg.split_min_fk_both_m): self.upright_streak += 1; self.upright_established = bool(self.upright_established or self.upright_streak >= self.gcfg.upright_lock_ticks)
            if self.upright_established: self.pre_abort_streak, self.guarded_abort_streak = 0, ((self.guarded_abort_streak + 1) if tilt > self.gcfg.guarded_abort_tilt_deg else 0); w_s0 = self._abort_handoff() if self.guarded_abort_streak >= self.gcfg.guarded_abort_confirm_ticks else w_s0
            else: self.pre_abort_streak = (self.pre_abort_streak + 1) if tilt > self.gcfg.pre_lock_abort_tilt_deg else 0; w_s0 = self._abort_handoff() if self.pre_abort_streak >= self.gcfg.pre_lock_abort_confirm_ticks else w_s0
        else: self.upright_streak, self.upright_established, self.guarded_abort_streak, self.pre_abort_streak = 0, False, 0, 0
        self.s0_full_ticks = (self.s0_full_ticks + 1) if w_s0 >= 0.99 else 0; diag.update({"upright_established": bool(self.upright_established), "w_s0": round(float(w_s0), 4), "latched": bool(self.base.latched), "just_aborted": bool(self.base.deblend_aborts > prev_aborts), "s0_full_ticks": int(self.s0_full_ticks)}); return float(w_s0), diag
def build_asymmetric_supine_flip_pose_23bb1(q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, *, roll_sign: float, phase_01: float, boost: bool = False) -> np.ndarray:
    q, s, ph = np.asarray(q_default, dtype=np.float64).copy(), (1.0 if float(roll_sign) >= 0.0 else -1.0), float(np.clip(phase_01, 0.0, 1.0)); push_l, sr_p, wy_m, hp_ft = (s < 0.0), (0.65 if boost else 0.40), (1.55 if boost else 1.25), (-0.55 if boost else -0.85)
    for jn, val in {"left_shoulder_pitch_joint": -0.35 if push_l else -2.35, "right_shoulder_pitch_joint": -2.35 if push_l else -0.35, "left_shoulder_roll_joint": sr_p if push_l else 0.05, "right_shoulder_roll_joint": -0.05 if push_l else -sr_p, "left_elbow_joint": 0.25 if push_l else 0.15, "right_elbow_joint": 0.15 if push_l else 0.25, "left_hip_pitch_joint": (-1.55 if ph < 0.60 else hp_ft) if push_l else 0.15, "right_hip_pitch_joint": 0.15 if push_l else (-1.55 if ph < 0.60 else hp_ft), "left_hip_roll_joint": -0.35 if push_l else 0.08, "right_hip_roll_joint": -0.08 if push_l else 0.35, "left_knee_joint": 2.05 if push_l else 0.12, "right_knee_joint": 0.12 if push_l else 2.05, "waist_yaw_joint": wy_m * s, "waist_roll_joint": (0.55 if boost else 0.45) * s, "waist_pitch_joint": -0.15 if ph >= 0.55 else 0.15}.items():
        if jn in joint_name_to_idx: q[int(joint_name_to_idx[jn])] = float(val)
    return np.clip(q, joint_limits_low, joint_limits_high).astype(np.float32)
class EarlySupineFlipEscape23BB1:
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self) -> None: self.base = ProneFloorStallEscape21B(ProneStallConfig21B(max_stall_qd_rms_rad_s=0.28, trigger_streak_steps=12, pulse_duration_steps=48, cooldown_steps=8, max_pulses_per_episode=4)); self.reset()
    def reset(self) -> None: self.base.reset(); self.flip_sign, self.supine_flipped, self.step_count, self.low_kneel_streak = 1.0, False, 0, 0
    def step(self, *, proj_grav_3d: np.ndarray, q_policy_order: np.ndarray, qd_policy_order: np.ndarray, q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, s0_latched: bool) -> tuple[float, np.ndarray, dict[str, Any]]:
        self.step_count += 1; pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3); fk = estimate_dual_leg_fk_symmetry_21b(pg, q_policy_order, joint_name_to_idx); tilt_deg, in_true_supine = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0)))), bool(float(pg[0]) <= -0.56 and abs(float(pg[0])) > abs(float(pg[1])))
        if self.supine_flipped and (in_true_supine or (float(pg[0]) <= 0.12 and abs(float(pg[1])) < 0.72) or (tilt_deg < 42.0 and fk["fk_both_legs_z_m"] > 0.30)): return 0.0, np.asarray(q_default, dtype=np.float32).copy(), {"reset_phase_clock": False, "supine_flipped": True, "pulses_triggered": int(self.base.pulses_triggered)}
        self.supine_flipped, prev_pulses, prev_pstep = False, self.base.pulses_triggered, self.base.active_pulse_step; w_un, q_un, diag = self.base.step(proj_grav_3d=pg, q_policy_order=q_policy_order, qd_policy_order=qd_policy_order, q_default=q_default, joint_name_to_idx=joint_name_to_idx, joint_limits_low=joint_limits_low, joint_limits_high=joint_limits_high, s0_latched=s0_latched)
        if not s0_latched and prev_pstep >= 0 and self.base.active_pulse_step < 0 and (prev_pstep + 1) < int(self.base.cfg.pulse_duration_steps) and fk["fk_both_legs_z_m"] < 0.44: self.base.active_pulse_step, self.base.cooldown = prev_pstep + 1, 0
        if not s0_latched and self.base.active_pulse_step < 0 and self.base.cooldown == 0 and self.step_count >= 65 and self.base.pulses_triggered < 4:
            qd_rms = float(np.sqrt(np.mean(np.square(np.asarray(qd_policy_order, dtype=np.float64))))); self.low_kneel_streak = (self.low_kneel_streak + 1) if (fk["fk_both_legs_z_m"] <= 0.28 and fk["fk_support_z_m"] <= 0.36 and qd_rms <= 0.22) else max(0, self.low_kneel_streak - 1)
            if self.low_kneel_streak >= 16: self.base.active_pulse_step, self.base.pulses_triggered, self.low_kneel_streak = 0, self.base.pulses_triggered + 1, 0
        if self.base.pulses_triggered > prev_pulses: self.flip_sign = (-self.flip_sign) if self.base.pulses_triggered >= 3 else (1.0 if pg[1] >= 0.0 else -1.0)
        reset_clock = False
        if (prev_pstep >= 0 or self.base.active_pulse_step >= 0) and in_true_supine: self.base.active_pulse_step, self.base.cooldown, self.supine_flipped, reset_clock, w_un = -1, 16, True, True, 0.0
        elif self.base.pulses_triggered >= 1 and self.base.active_pulse_step > 0:
            dur, st_p = max(12, int(self.base.cfg.pulse_duration_steps)), int(self.base.active_pulse_step); ph, w_un = float(st_p) / float(dur), float(0.98 * min(1.0, st_p / 5.0, max(0.0, (dur - st_p) / 5.0)))
            q_un = build_prone_knee_tuck_synergy_pose_21b(q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, pulse_phase_01=ph) if self.base.pulses_triggered >= 4 else build_asymmetric_supine_flip_pose_23bb1(q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, roll_sign=self.flip_sign, phase_01=ph, boost=(self.base.pulses_triggered >= 2))
        diag.update({"reset_phase_clock": bool(reset_clock), "supine_flipped": bool(self.supine_flipped)}); return float(w_un), q_un, diag
def apply_upright_crouch_extension_trim_23bb1(q_cmd: np.ndarray, q_curr: np.ndarray, qd_curr: np.ndarray, q_default: np.ndarray, jmap: Mapping[str, int], q_low: np.ndarray, q_high: np.ndarray, *, proj_grav_3d: np.ndarray | None = None, upright_established: bool = True, s0_full_ticks: int = 20, w_s0: float = 1.0, walk_on: bool = False, in_sto: bool = False, imu_tilt_deg: float = 0.0) -> np.ndarray:
    if w_s0 < 0.99 or (not upright_established and s0_full_ticks < 12) or walk_on or in_sto or imu_tilt_deg > 13.0 or "left_knee_joint" not in jmap or "right_knee_joint" not in jmap: return q_cmd
    leg_keys = [k for k in ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint") if k in jmap]; leg_qd_rms = float(np.sqrt(np.mean(np.square([float(qd_curr[int(jmap[k])]) for k in leg_keys])))) if leg_keys else 0.0
    pg = np.asarray(proj_grav_3d if proj_grav_3d is not None else [0.0, 0.0, -math.cos(math.radians(imu_tilt_deg))], dtype=np.float64).reshape(3); fk_both = float(estimate_dual_leg_fk_symmetry_21b(pg, q_curr, jmap)["fk_both_legs_z_m"])
    if leg_qd_rms > 1.05 or fk_both >= 0.746: return q_cmd
    fk_gain, q = float(np.clip((0.748 - fk_both) / 0.055, 0.25, 1.0)) * (1.0 if leg_qd_rms <= 0.45 else float(np.clip(1.0 - 0.85 * (leg_qd_rms - 0.45), 0.35, 1.0))), np.asarray(q_cmd, dtype=np.float64).copy()
    for side in ("left", "right"):
        kn, hp, ap, hr = f"{side}_knee_joint", f"{side}_hip_pitch_joint", f"{side}_ankle_pitch_joint", f"{side}_hip_roll_joint"; d = float(np.clip(0.85 * fk_gain * max(0.0, max(0.0, float(q_curr[int(jmap[kn])]) - 0.08) - 0.08), 0.0, 0.44))
        for jn, dj in ((kn, -d), (hp, 0.47 * d), (ap, 0.53 * d)):
            if jn in jmap and dj != 0.0: i = int(jmap[jn]); q[i] = float(np.clip(q[i] + dj, float(q_low[i]) + 0.02, float(q_high[i]) - 0.02))
        if hr in jmap and abs(float(q_curr[int(jmap[hr])]) - float(q_default[int(jmap[hr])])) > 0.14: ih = int(jmap[hr]); q[ih] = float(np.clip(q[ih] + 0.30 * fk_gain * (float(q_default[ih]) - float(q_curr[ih])), float(q_low[ih]) + 0.02, float(q_high[ih]) - 0.02))
    return q.astype(np.float32)
def apply_pre_sto_com_centering_trim_23bb1(q_cmd: np.ndarray, *, com_rel_x_m: float, imu_tilt_deg: float, jmap: Mapping[str, int], q_low: np.ndarray, q_high: np.ndarray) -> np.ndarray:
    if float(com_rel_x_m) >= 0.008 or float(imu_tilt_deg) > 9.5: return q_cmd
    err, q = float(com_rel_x_m) - 0.022, np.asarray(q_cmd, dtype=np.float64).copy(); d_ap, dw_p, d_sp = float(np.clip(1.20 * err, -0.105, 0.0)), float(np.clip(-1.75 * err, 0.0, 0.21)), float(np.clip(1.20 * err, -0.22, 0.0))
    for jn, d in (("left_ankle_pitch_joint", d_ap), ("right_ankle_pitch_joint", d_ap), ("waist_pitch_joint", dw_p), ("left_shoulder_pitch_joint", d_sp), ("right_shoulder_pitch_joint", d_sp)):
        if jn in jmap: i = int(jmap[jn]); q[i] = float(np.clip(q[i] + d, float(q_low[i]) + 0.02, float(q_high[i]) - 0.02))
    return q.astype(np.float32)
class OnboardCorridorWalkSteer23BB1:
    USES_PRIVILEGED_OBSTACLE_POSE = False
    def __init__(self) -> None: self.latched_sign, self.avoid_hold = 0.0, 0
    def compute_cmd(self, rgb_hwc: np.ndarray | None, q_curr: np.ndarray, q_des_prev: np.ndarray, jmap: Mapping[str, int], *, walk_tick: int, imu_tilt_deg: float, base_vx: float = 0.35) -> np.ndarray:
        occ = 0.0
        if rgb_hwc is not None and rgb_hwc.ndim == 3 and rgb_hwc.shape[0] >= 16 and rgb_hwc.shape[1] >= 16:
            h, w, _ = rgb_hwc.shape; roi = np.asarray(rgb_hwc[int(0.24 * h):int(0.92 * h), int(0.18 * w):int(0.82 * w)], dtype=np.float32) / 255.0; r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]; cmax, cmin = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
            mask = (((cmax - cmin) / np.maximum(cmax, 1e-4)) > 0.68) & (cmax > 0.20) & ((np.maximum(b, g) - r > 0.16) | ((r > 0.26) & (g - b > 0.15) & (g > 0.58 * np.maximum(r, 1e-4)))); occ = float(np.mean(mask))
            if occ >= 0.045: cols, col_w = np.linspace(0.18, 0.82, roi.shape[1], dtype=np.float32), np.sum(mask, axis=0).astype(np.float32); self.avoid_hold, self.latched_sign = 14, (self.latched_sign or (1.0 if float(np.sum(cols * col_w) / max(float(np.sum(col_w)), 1.0)) >= 0.50 else -1.0))
        if occ < 0.045 and walk_tick >= 14 and imu_tilt_deg >= 9.5:
            l_e, r_e = sum(abs(float(q_des_prev[jmap[k]] - q_curr[jmap[k]])) for k in ("left_hip_pitch_joint", "left_knee_joint") if k in jmap), sum(abs(float(q_des_prev[jmap[k]] - q_curr[jmap[k]])) for k in ("right_hip_pitch_joint", "right_knee_joint") if k in jmap)
            if max(l_e, r_e) >= 0.34: self.latched_sign, self.avoid_hold = (self.latched_sign or (1.0 if r_e >= l_e else -1.0)), max(self.avoid_hold, 12)
        if self.avoid_hold > 0 and self.latched_sign != 0.0: self.avoid_hold -= 1; return np.array([0.25 if occ >= 0.32 else float(base_vx), 0.20 * self.latched_sign, 0.54 * self.latched_sign], dtype=np.float32)
        return np.array([float(base_vx), 0.0, 0.0], dtype=np.float32)
def apply_squat_angular_momentum_polygon_guard_23bb1(sres: SafetyStepResult, *, com_rel_foot_xy_body: np.ndarray, lin_vel_body_3d: np.ndarray, ang_vel_body_3d: np.ndarray, roll_rad: float, pitch_rad: float, base_z_m: float, jmap: Mapping[str, int], q_low: np.ndarray, q_high: np.ndarray, target_com_x_m: float = 0.040) -> SafetyStepResult:
    if sres.tier != SafetyTier.TIER2_SS2_SS1_SQUAT or sres.q_des_override is None: return sres
    vx, vy, wx, wy = float(lin_vel_body_3d[0]), float(lin_vel_body_3d[1]), float(ang_vel_body_3d[0]), float(ang_vel_body_3d[1]); omega0 = math.sqrt(9.81 / max(float(base_z_m), 0.32)); ex, ey = (float(com_rel_foot_xy_body[0]) + vx / omega0) - float(target_com_x_m), float(com_rel_foot_xy_body[1]) + vy / omega0
    if abs(ex) <= 0.022 and abs(ey) <= 0.025 and abs(wy) <= 0.35 and abs(wx) <= 0.35: return sres
    q, dw_p, dsh_p, dw_r = np.asarray(sres.q_des_override, dtype=np.float64).copy(), float(np.clip(-1.60 * ex - 0.18 * wy - 0.20 * float(pitch_rad), -0.22, 0.46)), float(np.clip(1.30 * ex + 0.16 * wy, -0.45, 0.24)), float(np.clip(-0.90 * ey - 0.12 * wx - 0.18 * float(roll_rad), -0.18, 0.18))
    d_kn, d_hp = (float(np.clip(-0.045 + 3.10 * (ex + 0.045), -0.42, 0.0)), float(np.clip(-0.058 + 0.35 * (ex + 0.045), -0.18, 0.0))) if ex < -0.045 else ((float(np.clip(0.95 * ex, -0.14, 0.0)) if ex < -0.018 else 0.0), (float(np.clip(1.25 * ex, -0.22, 0.0)) if ex < -0.018 else 0.0))
    for jn, d in (("waist_pitch_joint", dw_p), ("waist_roll_joint", dw_r), ("left_shoulder_pitch_joint", dsh_p), ("right_shoulder_pitch_joint", dsh_p), ("left_knee_joint", d_kn), ("right_knee_joint", d_kn), ("left_hip_pitch_joint", d_hp), ("right_hip_pitch_joint", d_hp), ("left_ankle_pitch_joint", (float(np.clip(1.10 * ex, -0.20, 0.16)) if abs(ex) > 0.018 else 0.0)), ("right_ankle_pitch_joint", (float(np.clip(1.10 * ex, -0.20, 0.16)) if abs(ex) > 0.018 else 0.0)), ("left_ankle_roll_joint", (float(np.clip(0.55 * ey + 0.06 * wx, -0.10, 0.10)) if abs(ey) > 0.022 else 0.0)), ("right_ankle_roll_joint", (float(np.clip(0.55 * ey + 0.06 * wx, -0.10, 0.10)) if abs(ey) > 0.022 else 0.0))):
        if jn in jmap and d != 0.0: i = int(jmap[jn]); q[i] = float(np.clip(q[i] + d, float(q_low[i]) + 0.02, float(q_high[i]) - 0.02))
    return SafetyStepResult(sres.tier, sres.tier_name, sres.cmd_vel_safe, q.astype(np.float32), sres.torque_scale, sres.kp_scale, sres.kd_scale, sres.sto_active_drive_off, sres.brake_engaged, sres.squat_alpha, sres.reason)
