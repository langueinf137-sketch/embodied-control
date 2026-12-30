"""Phase 23B-v3 Track B: Hysteretic Post-75 Upright Guard, Two-Stage Frog-to-Barrel Supine Flip & 8/8 STO."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np
from stacks.stack_b.phase21b_soft_handoff_cbf import ContinuousSoftHandoffController21B, SoftHandoffCBFConfig21B
from stacks.stack_b.phase21b_tdjepa_softmoe import ProneFloorStallEscape21B, ProneStallConfig21B

USES_PRIVILEGED_PELVIS_Z_23B_V3: bool = False
VAL_SEEDS_P23B_MC100_V3: tuple[int, ...] = tuple(range(7900, 8000))

@dataclass(frozen=True)
class UprightGuardConfig23BV3:
    post_lunge_step: int = 75; guarded_abort_tilt_deg: float = 38.0; guarded_abort_confirm_ticks: int = 4
    split_min_step: int = 78; split_max_tilt_deg: float = 18.5; split_min_fk_sup_m: float = 0.585
    split_min_fk_both_m: float = 0.38; split_max_pitch_rate_rad_s: float = 2.50
    split_trigger_ticks: int = 5; post_unstall_settle_ticks: int = 6

class UprightGuardedHandoff23BV3:
    """Eliminates post-75 1-tick snap aborts, catches split-stance peaks, and locks S0 during walk/STO."""
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self, cbf_cfg: SoftHandoffCBFConfig21B | None = None, guard_cfg: UprightGuardConfig23BV3 | None = None) -> None:
        self._base_cfg = cbf_cfg or SoftHandoffCBFConfig21B()
        self._guarded_cfg = SoftHandoffCBFConfig21B(**{**self._base_cfg.__dict__, "deblend_abort_tilt_deg": 999.0})
        self.base, self.gcfg = ContinuousSoftHandoffController21B(self._base_cfg), (guard_cfg or UprightGuardConfig23BV3())
        self.reset()
    def reset(self) -> None:
        self.base.reset()
        self.upright_established, self.guarded_abort_streak, self.split_accum, self.ticks_since_unstall, self.walk_locked = False, 0, 0, 999, False
    @property
    def latched(self) -> bool:
        return bool(self.base.latched or self.walk_locked)
    def step(self, *, step_idx: int, proj_grav_3d: np.ndarray, ang_vel_b_3d: np.ndarray, q_policy_order: np.ndarray, joint_name_to_idx: Mapping[str, int], unstall_active: bool = False, lock_s0: bool = False) -> tuple[float, dict[str, Any]]:
        self.ticks_since_unstall = 0 if unstall_active else min(999, self.ticks_since_unstall + 1)
        self.walk_locked = bool(self.walk_locked or lock_s0)
        guard_active = bool(self.walk_locked or step_idx >= self.gcfg.post_lunge_step or self.upright_established)
        self.base.cfg = self._guarded_cfg if guard_active else self._base_cfg
        w_s0, diag = self.base.step(step_idx=step_idx, proj_grav_3d=proj_grav_3d, ang_vel_b_3d=ang_vel_b_3d, q_policy_order=q_policy_order, joint_name_to_idx=joint_name_to_idx)
        if self.walk_locked:
            self.base.latched, self.upright_established = True, True
            diag.update({"upright_established": True, "w_s0": 1.0, "latched": True})
            return 1.0, diag
        tilt, fk_both, fk_sup, pr = float(diag["imu_tilt_deg"]), float(diag["fk_both_legs_z_m"]), float(diag["fk_support_z_m"]), float(diag["pitch_rate_abs_rad_s"])
        if not self.base.latched and not unstall_active and step_idx >= self.gcfg.split_min_step and self.ticks_since_unstall >= self.gcfg.post_unstall_settle_ticks and self.base.cooldown_remaining == 0:
            if tilt <= self.gcfg.split_max_tilt_deg and fk_sup >= self.gcfg.split_min_fk_sup_m and fk_both >= self.gcfg.split_min_fk_both_m and pr <= self.gcfg.split_max_pitch_rate_rad_s:
                self.split_accum += 1
                if self.split_accum >= self.gcfg.split_trigger_ticks:
                    self.base.latched, self.base.latch_step, self.base.blend_idx, self.split_accum, w_s0 = True, int(step_idx), 0, 0, 0.05
            else:
                self.split_accum = max(0, self.split_accum - 1)
        if self.base.latched:
            self.upright_established = bool(self.upright_established or step_idx >= self.gcfg.post_lunge_step or (tilt <= 16.0 and fk_sup >= 0.58))
            if guard_active and tilt > self.gcfg.guarded_abort_tilt_deg:
                self.guarded_abort_streak += 1
                if self.guarded_abort_streak >= self.gcfg.guarded_abort_confirm_ticks:
                    self.base.latched, self.base.blend_idx, self.base.cooldown_remaining = False, 0, 12
                    self.base.deblend_aborts += 1
                    self.upright_established, self.guarded_abort_streak, w_s0 = False, 0, 0.0
            else:
                self.guarded_abort_streak = 0
        else:
            self.upright_established, self.guarded_abort_streak = False, 0
        diag.update({"upright_established": bool(self.upright_established), "w_s0": round(float(w_s0), 4), "latched": bool(self.base.latched)})
        return float(w_s0), diag

def build_compound_frog_barrel_flip_pose_23bv3(q_default: np.ndarray, jmap: Mapping[str, int], lo: np.ndarray, hi: np.ndarray, *, roll_over_right: bool, phase_01: float) -> np.ndarray:
    q, ph, s = np.asarray(q_default, dtype=np.float64).copy(), float(np.clip(phase_01, 0.0, 1.0)), (1.0 if roll_over_right else -1.0)
    piv, psh = ("right", "left") if roll_over_right else ("left", "right")
    if ph < 0.34:
        ov = {f"{piv}_hip_pitch_joint": -0.35, f"{piv}_knee_joint": 0.45, f"{piv}_hip_roll_joint": 0.0, f"{psh}_hip_pitch_joint": -1.60, f"{psh}_knee_joint": 2.40, f"{psh}_hip_roll_joint": 1.25 * s, f"{psh}_ankle_pitch_joint": -0.75, "waist_pitch_joint": 0.32, "waist_roll_joint": 0.28 * s, f"{piv}_shoulder_pitch_joint": -1.45, f"{piv}_shoulder_roll_joint": 0.0, f"{piv}_elbow_joint": 0.35, f"{psh}_shoulder_pitch_joint": -1.35, f"{psh}_shoulder_roll_joint": 0.35 * s, f"{psh}_elbow_joint": 0.65}
    else:
        u = (ph - 0.34) / 0.66
        ov = {f"{piv}_hip_pitch_joint": 0.12, f"{piv}_knee_joint": 0.08, f"{piv}_hip_roll_joint": 0.0, f"{piv}_ankle_pitch_joint": 0.0, f"{psh}_hip_pitch_joint": -1.15 + 0.85 * u, f"{psh}_knee_joint": 1.95 - 1.45 * u, f"{psh}_hip_roll_joint": -0.46 * s, f"{psh}_hip_yaw_joint": 0.90 * s, f"{psh}_ankle_pitch_joint": -0.35 + 0.55 * u, "waist_yaw_joint": 1.20 * s, "waist_roll_joint": 0.48 * s, "waist_pitch_joint": -0.24, f"{piv}_shoulder_pitch_joint": -2.62, f"{piv}_shoulder_roll_joint": 0.0, f"{piv}_elbow_joint": 0.05, f"{psh}_shoulder_pitch_joint": -0.75 + 0.85 * u, f"{psh}_shoulder_roll_joint": -0.45 * s, f"{psh}_elbow_joint": 0.50 - 0.30 * u}
    for jn, val in ov.items():
        if jn in jmap:
            q[int(jmap[jn])] = float(val)
    return np.clip(q, lo, hi).astype(np.float32)

class CompoundSupineFlipEscape23BV3:
    """Preserves 20-tick Pulse-1 knee-tuck (zero regression on 7916/7976/7980), runs 56-tick compound flip on Pulse>=2."""
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self) -> None:
        self.p1 = ProneFloorStallEscape21B(ProneStallConfig21B(trigger_streak_steps=20, pulse_duration_steps=28, cooldown_steps=18, max_pulses_per_episode=1))
        self.reset()
    def reset(self) -> None:
        self.p1.reset()
        self.p2_streak, self.p2_step, self.p2_cool, self.extra_pulses, self.roll_right, self.supine_streak, self.supine_flipped = 0, -1, 0, 0, True, 0, False
    @property
    def pulses_triggered(self) -> int:
        return int(self.p1.pulses_triggered + self.extra_pulses)
    def step(self, *, proj_grav_3d: np.ndarray, q_policy_order: np.ndarray, qd_policy_order: np.ndarray, q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, s0_latched: bool) -> tuple[float, np.ndarray, dict[str, Any]]:
        pg, q_nom = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3), np.asarray(q_default, dtype=np.float32)
        if s0_latched:
            self.p2_step, self.p2_streak = -1, 0
            return 0.0, q_nom, {"reset_phase_clock": False, "supine_flipped": self.supine_flipped, "active": False}
        if self.p1.pulses_triggered == 0 or self.p1.active_pulse_step >= 0 or self.p1.cooldown > 0:
            w1, q1, d1 = self.p1.step(proj_grav_3d=pg, q_policy_order=q_policy_order, qd_policy_order=qd_policy_order, q_default=q_default, joint_name_to_idx=joint_name_to_idx, joint_limits_low=joint_limits_low, joint_limits_high=joint_limits_high, s0_latched=False)
            d1.update({"reset_phase_clock": False, "supine_flipped": self.supine_flipped, "active": bool(w1 > 0.0)})
            return float(w1), q1, d1
        tilt, qd_rms = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0)))), float(np.sqrt(np.mean(np.square(np.asarray(qd_policy_order, dtype=np.float64)))))
        if self.p2_step >= 0:
            self.p2_step += 1
            self.supine_streak = (self.supine_streak + 1) if float(pg[0]) <= -0.30 else 0
            if self.supine_streak >= 2:
                self.p2_step, self.p2_cool, self.supine_flipped, self.supine_streak = -1, 28, True, 0
                return 0.0, q_nom, {"reset_phase_clock": True, "supine_flipped": True, "active": False}
            if self.p2_step >= 56 or tilt < 26.0:
                self.p2_step, self.p2_cool, self.p2_streak = -1, 12, 0
            else:
                ph = float(self.p2_step) / 56.0
                ramp = min(1.0, ph / 0.10) * min(1.0, (1.0 - ph) / 0.10)
                return float(0.96 * (0.5 - 0.5 * math.cos(math.pi * ramp))), build_compound_frog_barrel_flip_pose_23bv3(q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, roll_over_right=self.roll_right, phase_01=ph), {"reset_phase_clock": False, "supine_flipped": self.supine_flipped, "active": True}
        if self.p2_cool > 0:
            self.p2_cool, self.p2_streak = self.p2_cool - 1, 0
        elif not self.supine_flipped and self.extra_pulses < 3 and float(pg[0]) > 0.18 and tilt >= 40.0 and qd_rms <= 0.42:
            self.p2_streak += 1
            if self.p2_streak >= 11:
                self.roll_right = (bool(float(pg[1]) <= 0.0) if self.extra_pulses == 0 else (not self.roll_right))
                self.p2_step, self.extra_pulses, self.p2_streak, self.supine_streak = 0, self.extra_pulses + 1, 0, 0
        else:
            self.p2_streak = max(0, self.p2_streak - 1)
        return 0.0, q_nom, {"reset_phase_clock": False, "supine_flipped": self.supine_flipped, "active": False}

def park_corridor_pillars_only_23b(mujoco: Any, model: Any, data: Any) -> dict[str, Any]:
    saved_geoms, saved_mocap, kw = [], [], ("obs", "pillar", "bollard", "obstacle", "post")
    for gid in range(int(model.ngeom)):
        gname, bid = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower(), int(model.geom_bodyid[gid])
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if "floor" not in gname and "ground" not in gname and any(k in gname or k in bname for k in kw):
            saved_geoms.append((gid, int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])))
            model.geom_contype[gid], model.geom_conaffinity[gid], mid = 0, 0, int(model.body_mocapid[bid])
            if mid >= 0:
                saved_mocap.append((mid, data.mocap_pos[mid].copy()))
                data.mocap_pos[mid] = np.array([99.0, 99.0, -10.0], dtype=np.float64)
    mujoco.mj_forward(model, data)
    return {"geoms": saved_geoms, "mocap": saved_mocap, "parked_count": len(saved_geoms)}

def restore_corridor_pillars_23b(mujoco: Any, model: Any, data: Any, saved: Mapping[str, Any]) -> None:
    for gid, ct, ca in saved.get("geoms", []):
        model.geom_contype[gid], model.geom_conaffinity[gid] = int(ct), int(ca)
    for mid, pos in saved.get("mocap", []):
        data.mocap_pos[mid] = pos
    mujoco.mj_forward(model, data)
