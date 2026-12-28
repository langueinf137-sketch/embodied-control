"""Phase 21B (D2a): Unitree G1 29-DoF Continuous Soft Handoff + Pitch-Momentum / Dual-Leg FK Symmetry CBF.

Resolves Phase 20 Wave 3B's (`v0.20.4-wave3b`) remaining prone premature-handoff failures
(`9004, 9006, 9010` latched at `1.06..1.08 s` and `7902, 7910` latched mid-lunge) using 100%
non-privileged onboard IMU + 29-DoF encoders:
  1. Continuous recovery-progress estimator `alpha_t in [0, 1]` combining dual-leg 2-link analytical FK
     height, bilateral leg support symmetry `|z_L - z_R|`, IMU tilt margin, and pitch angular-rate decay.
  2. Calibrated CBF handoff gate `h_cbf >= 0` (`fk_support_z >= 0.645 m`, `fk_both_legs_z >= 0.585 m`,
     `|z_L - z_R| <= 0.080 m`, `|omega_pitch_ema| <= 2.35 rad/s`, `||omega_ema|| <= 3.45 rad/s`,
     `tilt <= 22.0 deg`, `5` consecutive ticks = `0.10 s`) calibrated to G1's nominal bent-knee standup
     posture while blocking mid-pushup single-leg lunges.
  3. Full-horizon reversible CBF safety de-blend (`deblend_abort_tilt_deg = 21.5 deg` with `12`-tick
     re-stabilization cooldown): if post-latch torso tilt exceeds `21.5 deg` at ANY step after latch,
     smoothly returns authority to `BimodalMoEStandupACV18` to arrest the lunge and re-latches once
     re-centered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF_21B: bool = False

G1_THIGH_LEN_M_21B: float = 0.30
G1_SHANK_LEN_M_21B: float = 0.30
G1_PELVIS_ANKLE_VERT_OFFSET_M_21B: float = 0.18


@dataclass(frozen=True)
class SoftHandoffCBFConfig21B:
    max_tilt_deg: float = 22.0
    deblend_abort_tilt_deg: float = 21.5
    deblend_cooldown_steps: int = 12      # 0.24 s @ 50 Hz 18B re-stabilization window after abort
    gyro_ema_alpha: float = 0.35
    max_gyro_norm_rad_s: float = 3.45
    max_pitch_rate_rad_s: float = 2.35
    min_fk_support_z_m: float = 0.645
    min_fk_both_legs_z_m: float = 0.585
    max_fk_leg_asymmetry_m: float = 0.080
    ready_consecutive_steps: int = 5      # 0.10 s @ 50 Hz sustained CBF margin >= 0
    cosine_blend_steps: int = 18          # 0.36 s C1 cosine soft-MoE transfer
    min_recovery_progress_alpha: float = 0.64


def estimate_dual_leg_fk_symmetry_21b(
    proj_grav_3d: np.ndarray,
    q_policy_order: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
) -> dict[str, float]:
    """Compute non-privileged `(z_left_m, z_right_m, fk_support_z_m, fk_both_z_m, fk_asym_m)`."""
    pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
    q = np.asarray(q_policy_order, dtype=np.float64)
    cos_tilt = max(0.0, float(np.clip(-pg[2], -1.0, 1.0)))

    lhp = float(q[int(joint_name_to_idx["left_hip_pitch_joint"])])
    lhr = float(q[int(joint_name_to_idx["left_hip_roll_joint"])]) if "left_hip_roll_joint" in joint_name_to_idx else 0.0
    lkn = float(q[int(joint_name_to_idx["left_knee_joint"])])

    rhp = float(q[int(joint_name_to_idx["right_hip_pitch_joint"])])
    rhr = float(q[int(joint_name_to_idx["right_hip_roll_joint"])]) if "right_hip_roll_joint" in joint_name_to_idx else 0.0
    rkn = float(q[int(joint_name_to_idx["right_knee_joint"])])

    z_left = max(
        0.0,
        (
            G1_THIGH_LEN_M_21B * math.cos(lhp)
            + G1_SHANK_LEN_M_21B * math.cos(lhp + lkn)
            + G1_PELVIS_ANKLE_VERT_OFFSET_M_21B
        )
        * max(0.0, math.cos(lhr))
        * cos_tilt,
    )
    z_right = max(
        0.0,
        (
            G1_THIGH_LEN_M_21B * math.cos(rhp)
            + G1_SHANK_LEN_M_21B * math.cos(rhp + rkn)
            + G1_PELVIS_ANKLE_VERT_OFFSET_M_21B
        )
        * max(0.0, math.cos(rhr))
        * cos_tilt,
    )
    return {
        "z_left_m": float(z_left),
        "z_right_m": float(z_right),
        "fk_support_z_m": float(max(z_left, z_right)),
        "fk_both_legs_z_m": float(min(z_left, z_right)),
        "fk_leg_asymmetry_m": float(abs(z_left - z_right)),
    }


def compute_recovery_progress_and_cbf_21b(
    proj_grav_3d: np.ndarray,
    ang_vel_ema_3d: np.ndarray,
    q_policy_order: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
    cfg: SoftHandoffCBFConfig21B | None = None,
) -> tuple[bool, dict[str, float]]:
    """Evaluate continuous recovery progress `alpha_t in [0, 1]` and CBF safety margin `h_cbf`."""
    c = cfg or SoftHandoffCBFConfig21B()
    pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
    wb = np.asarray(ang_vel_ema_3d, dtype=np.float64).reshape(3)

    imu_tilt_deg = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0))))
    gyro_norm = float(np.linalg.norm(wb))
    pitch_rate_abs = abs(float(wb[1]))
    fk = estimate_dual_leg_fk_symmetry_21b(pg, q_policy_order, joint_name_to_idx)

    p_height = float(np.clip((fk["fk_both_legs_z_m"] - 0.32) / (0.72 - 0.32), 0.0, 1.0))
    p_sym = float(np.clip(1.0 - fk["fk_leg_asymmetry_m"] / 0.140, 0.0, 1.0))
    p_tilt = float(np.clip(1.0 - imu_tilt_deg / 45.0, 0.0, 1.0))
    p_pitch_mom = float(np.clip(1.0 - pitch_rate_abs / 3.80, 0.0, 1.0))
    alpha_t = float((p_height * p_sym * p_tilt * p_pitch_mom) ** 0.25)

    margins = (
        (c.max_tilt_deg - imu_tilt_deg) / max(c.max_tilt_deg, 1e-6),
        (c.max_gyro_norm_rad_s - gyro_norm) / max(c.max_gyro_norm_rad_s, 1e-6),
        (c.max_pitch_rate_rad_s - pitch_rate_abs) / max(c.max_pitch_rate_rad_s, 1e-6),
        (fk["fk_support_z_m"] - c.min_fk_support_z_m) / 0.10,
        (fk["fk_both_legs_z_m"] - c.min_fk_both_legs_z_m) / 0.10,
        (c.max_fk_leg_asymmetry_m - fk["fk_leg_asymmetry_m"]) / max(c.max_fk_leg_asymmetry_m, 1e-6),
        (alpha_t - c.min_recovery_progress_alpha) / 0.20,
    )
    h_cbf = float(min(margins))
    ready = bool(h_cbf >= 0.0)

    return ready, {
        "imu_tilt_deg": round(imu_tilt_deg, 3),
        "gyro_norm_rad_s": round(gyro_norm, 3),
        "pitch_rate_abs_rad_s": round(pitch_rate_abs, 3),
        "fk_support_z_m": round(fk["fk_support_z_m"], 4),
        "fk_both_legs_z_m": round(fk["fk_both_legs_z_m"], 4),
        "fk_leg_asymmetry_m": round(fk["fk_leg_asymmetry_m"], 4),
        "recovery_progress_alpha": round(alpha_t, 4),
        "h_cbf_margin": round(h_cbf, 4),
    }


def c1_cosine_blend_weight_21b(blend_step: int, total_steps: int) -> float:
    """Smooth C1 cosine blend weight in [0.0, 1.0]."""
    if total_steps <= 0 or blend_step >= total_steps:
        return 1.0
    if blend_step < 0:
        return 0.0
    u = float(blend_step + 1) / float(total_steps)
    return float(0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u)))))


class ContinuousSoftHandoffController21B:
    """Stateful non-privileged soft-MoE handoff tracker with full-horizon reversible CBF tilt de-blend."""

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(self, cfg: SoftHandoffCBFConfig21B | None = None) -> None:
        self.cfg = cfg or SoftHandoffCBFConfig21B()
        self.reset()

    def reset(self) -> None:
        self.gyro_ema_3d: np.ndarray | None = None
        self.ready_streak: int = 0
        self.max_ready_streak: int = 0
        self.cooldown_remaining: int = 0
        self.latched: bool = False
        self.latch_step: int | None = None
        self.blend_idx: int = 0
        self.deblend_aborts: int = 0
        self.s0_active_steps: int = 0
        self.peak_alpha: float = 0.0
        self.peak_h_cbf: float = -999.0

    def step(
        self,
        *,
        step_idx: int,
        proj_grav_3d: np.ndarray,
        ang_vel_b_3d: np.ndarray,
        q_policy_order: np.ndarray,
        joint_name_to_idx: Mapping[str, int],
    ) -> tuple[float, dict[str, Any]]:
        """Update EMA + CBF gate and return `(w_s0 in [0, 1], diagnostics)`."""
        wb = np.asarray(ang_vel_b_3d, dtype=np.float64).reshape(3)
        if self.gyro_ema_3d is None:
            self.gyro_ema_3d = wb.copy()
        else:
            a = float(self.cfg.gyro_ema_alpha)
            self.gyro_ema_3d = a * wb + (1.0 - a) * self.gyro_ema_3d

        is_rdy, diag = compute_recovery_progress_and_cbf_21b(
            proj_grav_3d, self.gyro_ema_3d, q_policy_order, joint_name_to_idx, self.cfg
        )
        self.peak_alpha = max(self.peak_alpha, float(diag["recovery_progress_alpha"]))
        self.peak_h_cbf = max(self.peak_h_cbf, float(diag["h_cbf_margin"]))

        # Full-horizon reversible CBF safety de-blend if torso pitches past capture basin
        if self.latched and float(diag["imu_tilt_deg"]) > float(self.cfg.deblend_abort_tilt_deg):
            self.latched = False
            self.ready_streak = 0
            self.blend_idx = 0
            self.cooldown_remaining = int(self.cfg.deblend_cooldown_steps)
            self.deblend_aborts += 1
        elif not self.latched:
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
                self.ready_streak = 0
            elif is_rdy:
                self.ready_streak += 1
                self.max_ready_streak = max(self.max_ready_streak, self.ready_streak)
                if self.ready_streak >= self.cfg.ready_consecutive_steps:
                    self.latched = True
                    self.latch_step = int(step_idx)
                    self.blend_idx = 0
            else:
                self.ready_streak = 0

        if self.latched:
            w_s0 = c1_cosine_blend_weight_21b(self.blend_idx, self.cfg.cosine_blend_steps)
            self.blend_idx += 1
            self.s0_active_steps += 1
        else:
            w_s0 = 0.0

        out_diag = dict(diag)
        out_diag["w_s0"] = round(w_s0, 4)
        out_diag["latched"] = bool(self.latched)
        out_diag["ready_streak"] = int(self.ready_streak)
        out_diag["deblend_aborts"] = int(self.deblend_aborts)
        return w_s0, out_diag


def compute_leg_vs_arm_thermal_effort_ratio_21b(
    q_delta: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
) -> dict[str, float]:
    """Quantify bilateral leg vs upper-limb joint effort ratio (`J_therm` proxy) strictly by joint name."""
    dq = np.asarray(q_delta, dtype=np.float64)
    leg_sq = 0.0
    arm_sq = 0.0
    leg_n = 0
    arm_n = 0
    for jname, idx in joint_name_to_idx.items():
        val = float(dq[int(idx)])
        if any(k in jname for k in ("hip_", "knee_", "ankle_")):
            leg_sq += val * val
            leg_n += 1
        elif any(k in jname for k in ("shoulder_", "elbow_", "wrist_")):
            arm_sq += val * val
            arm_n += 1
    leg_rms = math.sqrt(leg_sq / max(leg_n, 1))
    arm_rms = math.sqrt(arm_sq / max(arm_n, 1))
    return {
        "leg_rms_rad": round(leg_rms, 5),
        "arm_rms_rad": round(arm_rms, 5),
        "arm_to_leg_ratio": round(arm_rms / max(leg_rms, 1e-6), 4),
    }


def resolve_s0_50hz_decimation_21b(substep_dt: float, target_s0_dt_s: float = 0.02) -> int:
    """Resolve exact 50 Hz S0 policy decimation from MuJoCo model.opt.timestep (e.g. 0.002s -> 10, 0.005s -> 4)."""
    dt = float(substep_dt)
    if dt <= 0.0:
        raise ValueError(f"substep_dt must be positive, got {substep_dt}")
    return max(1, int(round(float(target_s0_dt_s) / dt)))
