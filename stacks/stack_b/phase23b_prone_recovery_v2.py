"""Phase 23B-v2 Track B: Upright-Guarded C1 Handoff, Early Supine Flip & Pillar-Only Park."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np
from stacks.stack_b.phase21b_soft_handoff_cbf import ContinuousSoftHandoffController21B, SoftHandoffCBFConfig21B
from stacks.stack_b.phase21b_tdjepa_softmoe import ProneFloorStallEscape21B, ProneStallConfig21B

USES_PRIVILEGED_PELVIS_Z_23B_V2: bool = False
VAL_SEEDS_P23B_MC100_V2: tuple[int, ...] = tuple(range(7900, 8000))

@dataclass(frozen=True)
class UprightGuardConfig23BV2:
    upright_lock_tilt_deg: float = 12.0
    upright_lock_fk_z_m: float = 0.56
    upright_lock_ticks: int = 6
    guarded_abort_tilt_deg: float = 36.0
    guarded_abort_confirm_ticks: int = 4
    split_min_step: int = 80
    split_max_tilt_deg: float = 18.0
    split_min_fk_sup_m: float = 0.615
    split_min_fk_both_m: float = 0.35
    split_trigger_ticks: int = 12

class UprightGuardedHandoff23BV2:
    """Suppresses spurious post-upright deblend aborts while keeping early-lunge protection."""
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self, cbf_cfg: SoftHandoffCBFConfig21B | None = None, guard_cfg: UprightGuardConfig23BV2 | None = None) -> None:
        self._base_abort_deg = float((cbf_cfg or SoftHandoffCBFConfig21B()).deblend_abort_tilt_deg)
        self.base, self.gcfg = ContinuousSoftHandoffController21B(cbf_cfg), (guard_cfg or UprightGuardConfig23BV2())
        self.reset()
    def reset(self) -> None:
        self.base.reset()
        self.upright_streak, self.upright_established, self.guarded_abort_streak, self.split_accum = 0, False, 0, 0
    @property
    def latched(self) -> bool:
        return bool(self.base.latched)
    def step(self, *, step_idx: int, proj_grav_3d: np.ndarray, ang_vel_b_3d: np.ndarray, q_policy_order: np.ndarray, joint_name_to_idx: Mapping[str, int]) -> tuple[float, dict[str, Any]]:
        self.base.cfg = SoftHandoffCBFConfig21B(deblend_abort_tilt_deg=999.0 if self.upright_established else self._base_abort_deg)
        w_s0, diag = self.base.step(step_idx=step_idx, proj_grav_3d=proj_grav_3d, ang_vel_b_3d=ang_vel_b_3d, q_policy_order=q_policy_order, joint_name_to_idx=joint_name_to_idx)
        tilt, fk_both, fk_sup = float(diag["imu_tilt_deg"]), float(diag["fk_both_legs_z_m"]), float(diag["fk_support_z_m"])
        if not self.base.latched and step_idx >= self.gcfg.split_min_step:
            if tilt <= self.gcfg.split_max_tilt_deg and fk_sup >= self.gcfg.split_min_fk_sup_m and fk_both >= self.gcfg.split_min_fk_both_m:
                self.split_accum += 1
                if self.split_accum >= self.gcfg.split_trigger_ticks:
                    self.base.latched, self.base.latch_step, self.base.blend_idx, w_s0 = True, int(step_idx), 0, 0.05
            else:
                self.split_accum = max(0, self.split_accum - 1)
        if self.base.latched:
            if tilt <= self.gcfg.upright_lock_tilt_deg and fk_both >= self.gcfg.upright_lock_fk_z_m:
                self.upright_streak += 1
                if self.upright_streak >= self.gcfg.upright_lock_ticks:
                    self.upright_established = True
            if self.upright_established and tilt > self.gcfg.guarded_abort_tilt_deg:
                self.guarded_abort_streak += 1
                if self.guarded_abort_streak >= self.gcfg.guarded_abort_confirm_ticks:
                    self.base.latched, self.base.blend_idx, self.base.cooldown_remaining = False, 0, 12
                    self.base.deblend_aborts += 1
                    self.upright_established, self.upright_streak, self.guarded_abort_streak, w_s0 = False, 0, 0, 0.0
            else:
                self.guarded_abort_streak = 0
        else:
            self.upright_streak, self.upright_established, self.guarded_abort_streak = 0, False, 0
        diag.update({"upright_established": bool(self.upright_established), "w_s0": round(float(w_s0), 4), "latched": bool(self.base.latched)})
        return float(w_s0), diag

def build_asymmetric_supine_flip_pose_23bv2(q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, *, roll_sign: float, phase_01: float) -> np.ndarray:
    """High-authority asymmetric hip/waist roll-to-supine target exploiting 100% supine recovery."""
    q, s, ph = np.asarray(q_default, dtype=np.float64).copy(), (1.0 if float(roll_sign) >= 0.0 else -1.0), float(np.clip(phase_01, 0.0, 1.0))
    ov = {"left_hip_roll_joint": 0.42 * s if s > 0 else -0.25 * s, "right_hip_roll_joint": -0.25 * s if s > 0 else 0.42 * s, "left_hip_pitch_joint": -1.45 if ph < 0.6 else -0.65, "right_hip_pitch_joint": -0.45 if ph < 0.6 else -1.15, "left_knee_joint": 2.25 if s > 0 else 0.95, "right_knee_joint": 0.95 if s > 0 else 2.25, "waist_yaw_joint": 0.95 * s, "waist_roll_joint": 0.35 * s, "left_shoulder_roll_joint": 1.15 if s > 0 else 0.25, "right_shoulder_roll_joint": -0.25 if s > 0 else -1.15, "left_shoulder_pitch_joint": -1.25 if s > 0 else 0.45, "right_shoulder_pitch_joint": 0.45 if s > 0 else -1.25}
    for jn, val in ov.items():
        if jn in joint_name_to_idx:
            q[int(joint_name_to_idx[jn])] = float(val)
    return np.clip(q, joint_limits_low, joint_limits_high).astype(np.float32)

class EarlySupineFlipEscape23BV2:
    """Preserves Pulse 1 knee-tuck, escalates Pulse >=2 to early asymmetric supine flip."""
    USES_PRIVILEGED_PELVIS_Z = False
    def __init__(self) -> None:
        self.base = ProneFloorStallEscape21B(ProneStallConfig21B(trigger_streak_steps=14, pulse_duration_steps=32, cooldown_steps=16, max_pulses_per_episode=4))
        self.flip_sign, self.supine_flipped = 1.0, False
    def reset(self) -> None:
        self.base.reset()
        self.flip_sign, self.supine_flipped = 1.0, False
    def step(self, *, proj_grav_3d: np.ndarray, q_policy_order: np.ndarray, qd_policy_order: np.ndarray, q_default: np.ndarray, joint_name_to_idx: Mapping[str, int], joint_limits_low: np.ndarray, joint_limits_high: np.ndarray, s0_latched: bool) -> tuple[float, np.ndarray, dict[str, Any]]:
        pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
        prev_pulses, was_p2_active = self.base.pulses_triggered, (self.base.pulses_triggered >= 2 and self.base.active_pulse_step > 0)
        w_un, q_un, diag = self.base.step(proj_grav_3d=pg, q_policy_order=q_policy_order, qd_policy_order=qd_policy_order, q_default=q_default, joint_name_to_idx=joint_name_to_idx, joint_limits_low=joint_limits_low, joint_limits_high=joint_limits_high, s0_latched=s0_latched)
        if self.base.pulses_triggered > prev_pulses:
            self.flip_sign = (1.0 if pg[1] >= 0.0 else -1.0) * (1.0 if self.base.pulses_triggered % 2 == 0 else -1.0)
        reset_clock = False
        if (was_p2_active or (self.base.pulses_triggered >= 2 and self.base.active_pulse_step > 0)) and float(pg[0]) <= -0.28:
            self.base.active_pulse_step, self.base.cooldown, self.supine_flipped, reset_clock, w_un = -1, 16, True, True, 0.0
        elif self.base.pulses_triggered >= 2 and self.base.active_pulse_step > 0:
            ph = float(self.base.active_pulse_step) / float(max(4, self.base.cfg.pulse_duration_steps))
            w_un = float(0.95 * (math.sin(math.pi * ph) ** 0.7))
            q_un = build_asymmetric_supine_flip_pose_23bv2(q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, roll_sign=self.flip_sign, phase_01=ph)
        diag.update({"reset_phase_clock": bool(reset_clock), "supine_flipped": bool(self.supine_flipped)})
        return float(w_un), q_un, diag

def park_corridor_pillars_only_23b(mujoco: Any, model: Any, data: Any) -> dict[str, Any]:
    """Park ONLY named corridor obstacle pillars (never floor or robot body geoms)."""
    saved_geoms, saved_mocap, kw = [], [], ("obs", "pillar", "bollard", "obstacle", "post")
    for gid in range(int(model.ngeom)):
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        bid = int(model.geom_bodyid[gid])
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        if "floor" not in gname and "ground" not in gname and any(k in gname or k in bname for k in kw):
            saved_geoms.append((gid, int(model.geom_contype[gid]), int(model.geom_conaffinity[gid])))
            model.geom_contype[gid], model.geom_conaffinity[gid] = 0, 0
            mid = int(model.body_mocapid[bid])
            if mid >= 0:
                saved_mocap.append((mid, data.mocap_pos[mid].copy()))
                data.mocap_pos[mid] = np.array([99.0, 99.0, -10.0], dtype=np.float64)
    mujoco.mj_forward(model, data)
    return {"geoms": saved_geoms, "mocap": saved_mocap, "parked_count": len(saved_geoms)}

def restore_corridor_pillars_23b(mujoco: Any, model: Any, data: Any, saved: Mapping[str, Any]) -> None:
    """Restore parked corridor pillar geoms and mocap positions."""
    for gid, ct, ca in saved.get("geoms", []):
        model.geom_contype[gid], model.geom_conaffinity[gid] = int(ct), int(ca)
    for mid, pos in saved.get("mocap", []):
        data.mocap_pos[mid] = pos
    mujoco.mj_forward(model, data)
