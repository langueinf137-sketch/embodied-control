#!/usr/bin/env python3
"""Phase 12C Safety & Posture-Aware Stage 4 Recovery (Unitree G1 29-DoF).

Pure new module (ZERO edits to historical Phase 1-11 files or `safety_fsm.py`).
Pure NumPy at module import time so Mac CPU tests run with zero `torch` dependency;
Phase 11C torch-dependent controllers are re-exported lazily when needed.

Key Phase 12C fixes over Phase 11C:
  1. `check_posture_aware_clearance_v12(head_rgb, chest_rgb, tilt_deg, ...)`:
       - Fixes Phase 11C's 0/12 stand-up bug caused by comparing SEATED patches
         (`pelvis_z=0.18-0.23m, tilt=30.85-82.37 deg`) against STANDING pre-fault
         patches (`ref_sim < 0.72` refused 12/12 cleared scenarios!).
       - Fixes Phase 11C `seed 8100` false `safe_refusal_blind` by requiring
         **dual-camera** blackout (`head_p95 < thr AND chest_p95 < thr`) instead
         of refusing when a single tilted camera faces a dark floor!
       - Uses a strictly non-privileged central-ROI upright-barrier edge/contrast
         detector on the brighter/visible camera(s) (ZERO ground-truth obstacle coords!).
  2. `Stage4RecoveryControllerV12`:
       - Upgraded 3-phase smooth PD stand-up (`REPOW_TO_MID` strong hip/knee tuck ->
         `MID_TO_STAND` ankle + hip pitch/roll balance trim -> `UPRIGHT_HOLD`
         `pelvis_z >= 0.72 m, tilt < 15 deg, >= 2.0 s`), staying honestly passive
         unbraked (`kp=0.0, kd=2.80, tau=0.45`) on `SAFE_REFUSAL`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_BLACKOUT_P95_THR_V12 = 18.0
DEFAULT_BARRIER_SCORE_THR_V12 = 0.065
DEFAULT_FLOOR_BRIGHT_MIN_V12 = 28.0
DEFAULT_UPRIGHT_Z_M_V12 = 0.72
DEFAULT_UPRIGHT_TILT_DEG_V12 = 15.0
DEFAULT_REQUIRED_HOLD_S_V12 = 2.00
STAGE4_RECOVERY_STEPS_V12 = 300  # 6.0 s at 50 Hz (1.4s repow + 1.6s stand + 3.0s hold)


def compute_fast_rgb_p95_np(rgb_uint8: np.ndarray) -> float:
    """Fast pure-NumPy 95th percentile RGB intensity (matches `phase9b_dinov2_jepa_v9.compute_fast_rgb_p95`)."""
    arr = np.asarray(rgb_uint8)
    if arr.size == 0:
        return 0.0
    # Strided sampling for < 0.2 ms overhead at 224x224x3
    sub = arr[::2, ::2, :] if arr.ndim == 3 and arr.shape[0] >= 16 and arr.shape[1] >= 16 else arr
    return float(np.percentile(sub, 95.0))


def compute_upright_barrier_score_v12(
    rgb_uint8: np.ndarray,
    *,
    roi_rows: Tuple[int, int] = (48, 176),
    roi_cols: Tuple[int, int] = (56, 168),
) -> Dict[str, float]:
    """Compute strictly non-privileged central-ROI upright-barrier score from onboard RGB.

    High horizontal gradient (`|dI/dx|`, vertical edges of close-range upright obstacles)
    combined with vertical gradient and local contrast cleanly separates solid upright
    barriers from smooth/mildly-textured arena floors seen from seated/tilted postures.
    """
    arr = np.asarray(rgb_uint8, dtype=np.float32)
    h, w = arr.shape[:2]
    r0 = max(0, min(h - 4, int(roi_rows[0])))
    r1 = max(r0 + 4, min(h, int(roi_rows[1])))
    c0 = max(0, min(w - 4, int(roi_cols[0])))
    c1 = max(c0 + 4, min(w, int(roi_cols[1])))
    sub = arr[r0:r1, c0:c1, :] / 255.0

    # Rec.601 luma for lighting-normalized structural edge measurement
    luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    gx = float(np.abs(np.diff(luma, axis=1)).mean())
    gy = float(np.abs(np.diff(luma, axis=0)).mean())
    local_std = float(luma.std())
    luma_p95 = float(np.percentile(luma, 95.0)) * 255.0
    color_gx = float(np.abs(np.diff(sub, axis=1)).mean())

    # Emphasize vertical edges (upright obstacles) + strong contrast above flat floor baseline
    edge_score = 0.65 * max(gx, color_gx) + 0.35 * gy
    contrast_excess = max(0.0, local_std - 0.10) * 0.25
    barrier_score = edge_score + contrast_excess
    vertical_ratio = float(gx / max(gy, 1e-4))
    is_floor_like = bool(local_std < 0.045 and edge_score < 0.025)

    return {
        "barrier_score": round(float(barrier_score), 5),
        "gx_mean": round(gx, 5),
        "gy_mean": round(gy, 5),
        "color_gx_mean": round(color_gx, 5),
        "local_std": round(local_std, 5),
        "vertical_ratio": round(vertical_ratio, 4),
        "luma_p95": round(luma_p95, 2),
        "is_floor_like": float(1.0 if is_floor_like else 0.0),
    }


def calibrate_barrier_threshold_v12(
    cleared_scores: Sequence[float],
    blocked_scores: Sequence[float],
    *,
    default_thr: float = DEFAULT_BARRIER_SCORE_THR_V12,
    safety_margin: float = 1.25,
) -> float:
    """Calibrate barrier threshold strictly on synthetic/clean seated cleared vs blocked stats."""
    cl = np.asarray(list(cleared_scores), dtype=np.float64)
    bl = np.asarray(list(blocked_scores), dtype=np.float64)
    if cl.size == 0 or bl.size == 0:
        return float(default_thr)
    cl_hi = float(np.percentile(cl, 95.0))
    bl_lo = float(np.percentile(bl, 10.0))
    if bl_lo > cl_hi:
        return float(0.5 * (cl_hi + bl_lo))
    return float(max(cl_hi * float(safety_margin), default_thr))


def check_posture_aware_clearance_v12(
    head_rgb_uint8: np.ndarray,
    chest_rgb_uint8: np.ndarray,
    tilt_deg: float = 0.0,
    *,
    blackout_p95_thr: float = DEFAULT_BLACKOUT_P95_THR_V12,
    barrier_score_thr: float = DEFAULT_BARRIER_SCORE_THR_V12,
    floor_bright_min: float = DEFAULT_FLOOR_BRIGHT_MIN_V12,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Strictly non-privileged posture-aware stereo obstacle clearance gate for Stage 4 recovery.

    Rules:
      1. Dual-camera blackout (`head_p95 < thr AND chest_p95 < thr`) -> `safe_refusal_blind`.
         Never refuses solely because ONE tilted camera faces a dark floor when the other is lit!
      2. Selects visible camera(s) (both if lit; otherwise the single lit camera). If robot is
         heavily tilted (`tilt_deg > 20`) and one camera is dim/floor-like while the other is
         brighter, trusts the brighter camera rather than rejecting a clear seated corridor.
      3. Evaluates central-ROI upright-barrier score against `barrier_score_thr` (NO standing
         pre-fault patch comparison `ref_sim < 0.72` and NO privileged obstacle coordinates!).
    """
    h_p95 = compute_fast_rgb_p95_np(head_rgb_uint8)
    c_p95 = compute_fast_rgb_p95_np(chest_rgb_uint8)
    head_lit = h_p95 >= blackout_p95_thr
    chest_lit = c_p95 >= blackout_p95_thr

    if (not head_lit) and (not chest_lit):
        return False, "safe_refusal_blind", {
            "head_p95": round(h_p95, 2),
            "chest_p95": round(c_p95, 2),
            "tilt_deg": round(float(tilt_deg), 2),
            "dual_blackout": True,
            "cams_evaluated": [],
        }

    h_stats = compute_upright_barrier_score_v12(head_rgb_uint8) if head_lit else None
    c_stats = compute_upright_barrier_score_v12(chest_rgb_uint8) if chest_lit else None

    cams_eval: list[str] = []
    scores_eval: list[float] = []
    if head_lit and chest_lit:
        assert h_stats is not None and c_stats is not None
        # When strongly tilted on the floor, one camera may graze a dark/flat floor while the other sees forward.
        h_dim_floor = (h_p95 < floor_bright_min) and (h_stats["is_floor_like"] > 0.5)
        c_dim_floor = (c_p95 < floor_bright_min) and (c_stats["is_floor_like"] > 0.5)
        if abs(float(tilt_deg)) > 20.0 and h_dim_floor and not c_dim_floor:
            cams_eval, scores_eval = ["chest"], [c_stats["barrier_score"]]
        elif abs(float(tilt_deg)) > 20.0 and c_dim_floor and not h_dim_floor:
            cams_eval, scores_eval = ["head"], [h_stats["barrier_score"]]
        else:
            cams_eval = ["head", "chest"]
            scores_eval = [h_stats["barrier_score"], c_stats["barrier_score"]]
    elif head_lit and h_stats is not None:
        cams_eval, scores_eval = ["head"], [h_stats["barrier_score"]]
    elif chest_lit and c_stats is not None:
        cams_eval, scores_eval = ["chest"], [c_stats["barrier_score"]]

    max_barrier = float(max(scores_eval)) if scores_eval else 0.0
    blocked = bool(max_barrier >= float(barrier_score_thr))
    info: Dict[str, Any] = {
        "head_p95": round(h_p95, 2),
        "chest_p95": round(c_p95, 2),
        "tilt_deg": round(float(tilt_deg), 2),
        "dual_blackout": False,
        "head_lit": bool(head_lit),
        "chest_lit": bool(chest_lit),
        "cams_evaluated": cams_eval,
        "max_barrier_score": round(max_barrier, 5),
        "barrier_score_thr": round(float(barrier_score_thr), 5),
        "head_barrier": h_stats,
        "chest_barrier": c_stats,
    }
    if blocked:
        return False, "safe_refusal_obstacle_blocked", info
    return True, "corridor_clear_ok_to_stand", info


class Stage4RecoveryControllerV12:
    """Improved 3-phase smooth PD stand-up controller for real 29-DoF Unitree G1 recovery.

    Phases:
      - `SAFE_REFUSAL`: stays honestly unbraked/passive (`kp=0.0, kd=2.80, tau=0.45`).
      - `REPOW_TO_MID`: strong hip/knee tuck waypoint bringing CoM over feet before lifting (`1.40 s`).
      - `MID_TO_STAND`: smooth rise with ankle pitch/roll + hip pitch balance trim (`1.60 s`).
      - `UPRIGHT_HOLD`: active upright hold verifying `pelvis_z >= 0.72 m, tilt < 15 deg` for `>= 2.0 s`.
    """

    def __init__(
        self,
        *,
        joint_name_to_idx: Mapping[str, int],
        default_joint_pos: np.ndarray,
        q_four_point: np.ndarray,
        q_mid_crouch: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        repow_duration_s: float = 1.40,
        stand_duration_s: float = 1.60,
        required_hold_s: float = DEFAULT_REQUIRED_HOLD_S_V12,
        upright_z_m: float = DEFAULT_UPRIGHT_Z_M_V12,
        upright_tilt_deg: float = DEFAULT_UPRIGHT_TILT_DEG_V12,
    ) -> None:
        self.jmap = dict(joint_name_to_idx)
        self.q_stand = np.asarray(default_joint_pos, dtype=np.float32).copy()
        self.q_four_point = np.asarray(q_four_point, dtype=np.float32).copy()
        self.q_mid_crouch = np.asarray(q_mid_crouch, dtype=np.float32).copy()
        self.q_lo = np.asarray(joint_limits_low, dtype=np.float32)
        self.q_hi = np.asarray(joint_limits_high, dtype=np.float32)
        self.repow_duration_s = float(repow_duration_s)
        self.stand_duration_s = float(stand_duration_s)
        self.required_hold_s = float(required_hold_s)
        self.upright_z_m = float(upright_z_m)
        self.upright_tilt_deg = float(upright_tilt_deg)

        # Build tucked mid-crouch target with stronger hip/knee tuck & forward torso lean for lifting from seated
        self.q_tuck_mid = self.q_mid_crouch.copy()
        tuck_overrides = {
            "left_hip_pitch_joint": -1.18, "right_hip_pitch_joint": -1.18,
            "left_knee_joint": 2.05, "right_knee_joint": 2.05,
            "left_ankle_pitch_joint": -0.78, "right_ankle_pitch_joint": -0.78,
            "waist_pitch_joint": 0.48,
            "left_shoulder_pitch_joint": -0.55, "right_shoulder_pitch_joint": -0.55,
        }
        for nm, val in tuck_overrides.items():
            if nm in self.jmap:
                self.q_tuck_mid[self.jmap[nm]] = float(val)
        self.q_tuck_mid = np.clip(self.q_tuck_mid, self.q_lo, self.q_hi)

        self.phase: str = "IDLE"
        self.start_t: Optional[float] = None
        self.refusal_reason: str = ""
        self.q_entry: Optional[np.ndarray] = None
        self.upright_hold_accum_s: float = 0.0
        self.recovery_succeeded: bool = False
        self.last_t: Optional[float] = None

    def reset(self) -> None:
        self.phase = "IDLE"
        self.start_t = None
        self.refusal_reason = ""
        self.q_entry = None
        self.upright_hold_accum_s = 0.0
        self.recovery_succeeded = False
        self.last_t = None

    @staticmethod
    def _smoothstep(u: float) -> float:
        x = max(0.0, min(1.0, float(u)))
        return x * x * (3.0 - 2.0 * x)

    def _apply_balance_trim(
        self, q_des: np.ndarray, *, roll_rad: float, pitch_rad: float, hip_gain: float = 0.22
    ) -> np.ndarray:
        out = q_des.copy()
        for nm, sgn in (("left_ankle_pitch_joint", -0.75), ("right_ankle_pitch_joint", -0.75)):
            if nm in self.jmap:
                out[self.jmap[nm]] += sgn * float(pitch_rad)
        for nm, sgn in (("left_ankle_roll_joint", -0.60), ("right_ankle_roll_joint", -0.60)):
            if nm in self.jmap:
                out[self.jmap[nm]] += sgn * float(roll_rad)
        if hip_gain > 0.0:
            for nm in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
                if nm in self.jmap:
                    out[self.jmap[nm]] -= hip_gain * float(pitch_rad)
        return np.clip(out, self.q_lo, self.q_hi)

    def step(
        self,
        *,
        sim_t: float,
        q_curr: np.ndarray,
        pelvis_z_m: float,
        roll_rad: float,
        pitch_rad: float,
        corridor_clear: bool,
        clearance_reason: str,
    ) -> Tuple[np.ndarray, float, float, float, Dict[str, Any]]:
        """Returns `(q_des, kp_scale, kd_scale, torque_scale, meta)`."""
        dt = 0.02 if self.last_t is None else max(0.0, min(0.10, float(sim_t) - self.last_t))
        self.last_t = float(sim_t)
        tilt_deg = math.degrees(math.hypot(float(roll_rad), float(pitch_rad)))

        if self.phase == "IDLE":
            if not corridor_clear:
                self.phase = "SAFE_REFUSAL"
                self.refusal_reason = str(clearance_reason)
            else:
                self.phase = "REPOW_TO_MID"
                self.start_t = float(sim_t)
                self.q_entry = np.asarray(q_curr, dtype=np.float32).copy()

        if self.phase == "SAFE_REFUSAL":
            # Strictly unbraked passive QDD hold — zero blind stand-up collisions!
            return self.q_four_point.copy(), 0.0, 2.80, 0.45, {
                "phase": "SAFE_REFUSAL",
                "safe_refused": True,
                "refusal_reason": self.refusal_reason,
                "recovery_succeeded": False,
                "upright_hold_s": 0.0,
            }

        assert self.start_t is not None and self.q_entry is not None
        elapsed = float(sim_t) - self.start_t
        if elapsed < self.repow_duration_s:
            self.phase = "REPOW_TO_MID"
            u = elapsed / max(self.repow_duration_s, 1e-4)
            s = self._smoothstep(u)
            if u < 0.55:
                s_tuck = self._smoothstep(u / 0.55)
                q_des = (1.0 - s_tuck) * self.q_entry + s_tuck * self.q_tuck_mid
            else:
                s_mid = self._smoothstep((u - 0.55) / 0.45)
                q_des = (1.0 - s_mid) * self.q_tuck_mid + s_mid * self.q_mid_crouch
            kp, kd, tau = 0.35 + 2.45 * s, 3.40 - 0.40 * s, 1.0
        elif elapsed < self.repow_duration_s + self.stand_duration_s:
            self.phase = "MID_TO_STAND"
            s = self._smoothstep((elapsed - self.repow_duration_s) / max(self.stand_duration_s, 1e-4))
            q_des = (1.0 - s) * self.q_mid_crouch + s * self.q_stand
            q_des = self._apply_balance_trim(q_des, roll_rad=roll_rad, pitch_rad=pitch_rad, hip_gain=0.20 * (1.0 - 0.5 * s))
            kp, kd, tau = 2.80 + 0.60 * s, 3.00 - 0.60 * s, 1.0
        else:
            self.phase = "UPRIGHT_HOLD"
            q_des = self._apply_balance_trim(self.q_stand, roll_rad=roll_rad, pitch_rad=pitch_rad, hip_gain=0.10)
            kp, kd, tau = 3.20, 2.40, 1.0
            if pelvis_z_m >= self.upright_z_m and tilt_deg < self.upright_tilt_deg:
                self.upright_hold_accum_s += dt
                if self.upright_hold_accum_s >= self.required_hold_s:
                    self.recovery_succeeded = True
            else:
                self.upright_hold_accum_s = 0.0

        return np.clip(q_des, self.q_lo, self.q_hi), float(kp), float(kd), float(tau), {
            "phase": self.phase,
            "safe_refused": False,
            "refusal_reason": "",
            "tilt_deg": round(tilt_deg, 2),
            "pelvis_z_m": round(float(pelvis_z_m), 4),
            "upright_hold_s": round(self.upright_hold_accum_s, 3),
            "recovery_succeeded": bool(self.recovery_succeeded),
        }


def load_phase11c_safety_classes() -> Dict[str, Any]:
    """Lazy import of torch-dependent Phase 11C safety controllers (keeps Mac CPU unit tests fast & torch-free)."""
    from phase11c_safety_recovery import (  # noqa: E402
        IMU_ACCEL_SAT_MPS2,
        IMU_GYRO_SAT_RPS,
        AdaptiveCapturePointControllerV11,
        EstimatorHealthMonitorV11,
        QDDSeatedMRCControllerV11,
        SensorFaultInjectorV11,
        Stage4RecoveryControllerV11,
    )
    return {
        "AdaptiveCapturePointControllerV11": AdaptiveCapturePointControllerV11,
        "QDDSeatedMRCControllerV11": QDDSeatedMRCControllerV11,
        "SensorFaultInjectorV11": SensorFaultInjectorV11,
        "EstimatorHealthMonitorV11": EstimatorHealthMonitorV11,
        "Stage4RecoveryControllerV11": Stage4RecoveryControllerV11,
        "IMU_ACCEL_SAT_MPS2": IMU_ACCEL_SAT_MPS2,
        "IMU_GYRO_SAT_RPS": IMU_GYRO_SAT_RPS,
    }
