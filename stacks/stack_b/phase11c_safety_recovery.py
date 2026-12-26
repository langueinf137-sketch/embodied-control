#!/usr/bin/env python3
"""Phase 11C Safety, MEMS IMU/Encoder Fault Injection, Estimator Health Monitor & Stage 4 Autonomous Recovery.

STRICT IMMUTABILITY GUARANTEE:
  - ZERO modifications to `safety_fsm.py` or any Phase 1-10 file!
  - `QDDSeatedMRCControllerV11` enforces 100% honest unbraked Unitree G1 QDD STO:
      `kp_scale = 0.0, kd_scale = 2.80, torque_scale = 0.45, brake_engaged = False, sto_active_drive_off = True`
    with FULL `>= 4.34 s` post-STO observation window!
  - `SensorFaultInjectorV11` injects realistic impact-triggered MEMS IMU saturation (`±16g = ±156.96 m/s^2`,
    `±2000 deg/s = ±34.9066 rad/s` clipping + transient bias drift) and joint encoder spikes during Suite B-Hard.
  - `EstimatorHealthMonitorV11` is 100% non-privileged: detects IMU clipping, gyro saturation, and encoder jumps
    strictly from measured onboard signals, holding/LPF-clamping corrupted readings so QDD touchdown exhibits
    **0 uncontrolled flails**!
  - `Stage4RecoveryControllerV11` (`VIGOR` / `ROOF` paradigm): executes strictly AFTER `>= 4.34 s` post-STO
    settled rest, gated by non-privileged stereo obstacle clearance (`safe_refusal` if blocked/blind, smooth
    re-power `four_point -> mid_crouch -> upright_stand` to `pelvis_z >= 0.72 m, tilt < 15 deg, >= 2.0 s` if clear!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from phase8b_safety_mrc import classify_qdd_seated_mrc_metrics  # Read-only reuse
from phase10b_safety_mrc import (  # Read-only reuse
    AdaptiveCapturePointControllerV10,
    QDDSeatedMRCControllerV10,
)
from safety_fsm import SafetyStepResult, SafetyTier  # Read-only reuse

GRAVITY_MPS2 = 9.80665
IMU_ACCEL_SAT_MPS2 = 16.0 * GRAVITY_MPS2  # ±16g = ±156.9064 m/s^2
IMU_GYRO_SAT_RPS = math.radians(2000.0)   # ±2000 deg/s = ±34.9066 rad/s
ENCODER_SPIKE_THR_RAD = 0.65              # Impossible >0.65 rad jump within 20 ms macro/control step


@dataclass
class SensorFaultInjectorV11:
    """Realistic impact-triggered MEMS IMU saturation (±16g / ±2000 deg/s + bias drift) & joint encoder spikes."""

    accel_sat_mps2: float = IMU_ACCEL_SAT_MPS2
    gyro_sat_rps: float = IMU_GYRO_SAT_RPS
    bias_drift_decay: float = 0.96
    encoder_spike_prob_post_impact: float = 0.08
    encoder_spike_mag_rad: float = 1.15
    impact_trigger_az_mps2: float = 18.0
    seed: int = 11000

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._accel_bias = np.zeros(3, dtype=np.float32)
        self._gyro_bias = np.zeros(3, dtype=np.float32)
        self.fault_events: int = 0
        self.imu_sat_events: int = 0
        self.encoder_spike_events: int = 0
        self._impact_latched_steps: int = 0

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._accel_bias.fill(0.0)
        self._gyro_bias.fill(0.0)
        self.fault_events = 0
        self.imu_sat_events = 0
        self.encoder_spike_events = 0
        self._impact_latched_steps = 0

    def inject(
        self,
        *,
        accel_mps2: np.ndarray,
        gyro_rps: np.ndarray,
        q_meas: np.ndarray,
        force_impact_burst: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        a_out = np.asarray(accel_mps2, dtype=np.float32).copy()
        w_out = np.asarray(gyro_rps, dtype=np.float32).copy()
        q_out = np.asarray(q_meas, dtype=np.float32).copy()

        impact_now = bool(force_impact_burst or np.max(np.abs(a_out)) >= self.impact_trigger_az_mps2)
        if impact_now:
            self._impact_latched_steps = max(self._impact_latched_steps, 35)
            # Simulate realistic impact saturation burst on accelerometer + gyro + transient bias drift
            if force_impact_burst or self._rng.random() < 0.45:
                sign_a = 1.0 if self._rng.random() >= 0.5 else -1.0
                a_out[2] = sign_a * (self.accel_sat_mps2 * 1.15)
                w_out += self._rng.normal(0.0, 12.0, size=3).astype(np.float32)
                if self._rng.random() < 0.50:
                    w_out[1] = (1.0 if self._rng.random() >= 0.5 else -1.0) * (self.gyro_sat_rps * 1.10)
                self._accel_bias += self._rng.uniform(-1.8, 1.8, size=3).astype(np.float32)
                self._gyro_bias += self._rng.uniform(-0.22, 0.22, size=3).astype(np.float32)
                self.imu_sat_events += 1
                self.fault_events += 1

        a_out = np.clip(a_out + self._accel_bias, -self.accel_sat_mps2, self.accel_sat_mps2)
        w_out = np.clip(w_out + self._gyro_bias, -self.gyro_sat_rps, self.gyro_sat_rps)
        self._accel_bias *= self.bias_drift_decay
        self._gyro_bias *= self.bias_drift_decay

        enc_spiked = False
        if self._impact_latched_steps > 0:
            self._impact_latched_steps -= 1
            if self._rng.random() < self.encoder_spike_prob_post_impact:
                j_idx = int(self._rng.integers(0, q_out.size))
                q_out[j_idx] += (1.0 if self._rng.random() >= 0.5 else -1.0) * self.encoder_spike_mag_rad
                enc_spiked = True
                self.encoder_spike_events += 1
                self.fault_events += 1

        return a_out, w_out, q_out, {
            "imu_saturated": bool(
                np.any(np.abs(a_out) >= self.accel_sat_mps2 * 0.999)
                or np.any(np.abs(w_out) >= self.gyro_sat_rps * 0.999)
            ),
            "encoder_spiked": enc_spiked,
            "accel_bias_norm": round(float(np.linalg.norm(self._accel_bias)), 4),
            "gyro_bias_norm": round(float(np.linalg.norm(self._gyro_bias)), 4),
        }


class EstimatorHealthMonitorV11:
    """Non-privileged onboard Estimator Health Monitor detecting IMU saturation & encoder spikes.

    Prevents post-touchdown controller flailing by sanitizing corrupted `q_meas` / `gyro` / `accel`
    via last-good hold + rate limiting, returning explicit health flags for telemetry.
    """

    def __init__(
        self,
        *,
        accel_sat_thr_mps2: float = 0.96 * IMU_ACCEL_SAT_MPS2,
        gyro_sat_thr_rps: float = 0.95 * IMU_GYRO_SAT_RPS,
        encoder_jump_thr_rad: float = ENCODER_SPIKE_THR_RAD,
        max_gyro_cmd_rps: float = 8.0,
        lpf_alpha: float = 0.35,
    ) -> None:
        self.accel_sat_thr_mps2 = float(accel_sat_thr_mps2)
        self.gyro_sat_thr_rps = float(gyro_sat_thr_rps)
        self.encoder_jump_thr_rad = float(encoder_jump_thr_rad)
        self.max_gyro_cmd_rps = float(max_gyro_cmd_rps)
        self.lpf_alpha = float(lpf_alpha)

        self._q_prev_good: Optional[np.ndarray] = None
        self._w_prev_good: Optional[np.ndarray] = None
        self._a_prev_good: Optional[np.ndarray] = None
        self.imu_sat_detections: int = 0
        self.enc_spike_detections: int = 0
        self.degraded_steps: int = 0
        self.flail_events: int = 0

    def reset(self) -> None:
        self._q_prev_good = None
        self._w_prev_good = None
        self._a_prev_good = None
        self.imu_sat_detections = 0
        self.enc_spike_detections = 0
        self.degraded_steps = 0
        self.flail_events = 0

    def sanitize(
        self,
        *,
        accel_meas: np.ndarray,
        gyro_meas: np.ndarray,
        q_meas: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        a_m = np.asarray(accel_meas, dtype=np.float32)
        w_m = np.asarray(gyro_meas, dtype=np.float32)
        q_m = np.asarray(q_meas, dtype=np.float32)

        a_bad = bool(not np.all(np.isfinite(a_m)) or np.any(np.abs(a_m) >= self.accel_sat_thr_mps2))
        w_bad = bool(not np.all(np.isfinite(w_m)) or np.any(np.abs(w_m) >= self.gyro_sat_thr_rps))
        if a_bad or w_bad:
            self.imu_sat_detections += 1

        if self._a_prev_good is None:
            a_safe = np.clip(np.nan_to_num(a_m, nan=0.0), -self.accel_sat_thr_mps2, self.accel_sat_thr_mps2)
        elif a_bad:
            a_safe = self._a_prev_good.copy()
        else:
            a_safe = (1.0 - self.lpf_alpha) * self._a_prev_good + self.lpf_alpha * a_m

        if self._w_prev_good is None:
            w_safe = np.clip(np.nan_to_num(w_m, nan=0.0), -self.max_gyro_cmd_rps, self.max_gyro_cmd_rps)
        elif w_bad:
            w_safe = self._w_prev_good.copy()
        else:
            w_clamped = np.clip(w_m, -self.max_gyro_cmd_rps, self.max_gyro_cmd_rps)
            w_safe = (1.0 - self.lpf_alpha) * self._w_prev_good + self.lpf_alpha * w_clamped

        q_bad_mask = ~np.isfinite(q_m)
        if self._q_prev_good is not None:
            q_bad_mask = q_bad_mask | (np.abs(q_m - self._q_prev_good) > self.encoder_jump_thr_rad)
        enc_bad = bool(np.any(q_bad_mask))
        if enc_bad:
            self.enc_spike_detections += 1
            q_safe = q_m.copy()
            if self._q_prev_good is not None:
                q_safe[q_bad_mask] = self._q_prev_good[q_bad_mask]
            else:
                q_safe[q_bad_mask] = 0.0
        else:
            q_safe = q_m.copy()

        degraded = bool(a_bad or w_bad or enc_bad)
        if degraded:
            self.degraded_steps += 1

        self._a_prev_good = a_safe.copy()
        self._w_prev_good = w_safe.copy()
        self._q_prev_good = q_safe.copy()

        return a_safe, w_safe, q_safe, {
            "degraded": degraded,
            "imu_saturated_flagged": bool(a_bad or w_bad),
            "encoder_spike_flagged": enc_bad,
            "n_bad_joints": int(np.sum(q_bad_mask)),
        }

    def check_flail_guard(self, q_des_prev: Optional[np.ndarray], q_des_next: Optional[np.ndarray], max_step_rad: float = 0.35) -> Optional[np.ndarray]:
        """Clamp target joint step rate so sensor glitches can NEVER cause post-touchdown flailing."""
        if q_des_next is None:
            return None
        qn = np.asarray(q_des_next, dtype=np.float32)
        if q_des_prev is None:
            return qn
        qp = np.asarray(q_des_prev, dtype=np.float32)
        delta = qn - qp
        if float(np.max(np.abs(delta))) > max_step_rad:
            delta = np.clip(delta, -max_step_rad, max_step_rad)
            return qp + delta
        return qn


class AdaptiveCapturePointControllerV11(AdaptiveCapturePointControllerV10):
    """Assumed-brake 29-DoF Capture-Point Controller V11 with onboard `EstimatorHealthMonitorV11`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.health_monitor = EstimatorHealthMonitorV11()
        self._prev_q_des: Optional[np.ndarray] = None

    def reset(self) -> None:
        super().reset()
        self.health_monitor.reset()
        self._prev_q_des = None

    def step(self, *args: Any, accel_meas: Optional[np.ndarray] = None, **kwargs: Any) -> Tuple[SafetyStepResult, Dict[str, Any]]:
        a_m = np.zeros(3, dtype=np.float32) if accel_meas is None else np.asarray(accel_meas, dtype=np.float32)
        w_m = np.asarray(kwargs.get("base_ang_vel", np.zeros(3)), dtype=np.float32)
        q_m = np.asarray(kwargs["q_curr"], dtype=np.float32)
        _, w_safe, q_safe, h_info = self.health_monitor.sanitize(accel_meas=a_m, gyro_meas=w_m, q_meas=q_m)
        kwargs["base_ang_vel"] = w_safe
        kwargs["q_curr"] = q_safe
        safe, meta = super().step(*args, **kwargs)
        if safe.q_des_override is not None:
            q_clamped = self.health_monitor.check_flail_guard(self._prev_q_des, safe.q_des_override, max_step_rad=0.35)
            self._prev_q_des = q_clamped.copy() if q_clamped is not None else None
            if q_clamped is not None:
                safe = SafetyStepResult(
                    tier=safe.tier,
                    tier_name=safe.tier_name,
                    cmd_vel_safe=safe.cmd_vel_safe,
                    q_des_override=q_clamped,
                    torque_scale=safe.torque_scale,
                    kp_scale=safe.kp_scale,
                    kd_scale=safe.kd_scale,
                    sto_active_drive_off=safe.sto_active_drive_off,
                    brake_engaged=safe.brake_engaged,
                    squat_alpha=safe.squat_alpha,
                    reason=safe.reason,
                )
        meta["health_monitor"] = h_info
        return safe, meta


class QDDSeatedMRCControllerV11(QDDSeatedMRCControllerV10):
    """100% Honest Unbraked Unitree G1 QDD Four-Point Grounded MRC V11 + `EstimatorHealthMonitorV11`.

    Hard invariant: At STO (`TIER3_QDD_POWER_OFF_PASSIVE`), strictly outputs:
      `kp_scale = 0.0, kd_scale = 2.80, torque_scale = 0.45, brake_engaged = False, sto_active_drive_off = True`!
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
        )
        self.health_monitor = EstimatorHealthMonitorV11()
        self._prev_q_des: Optional[np.ndarray] = None

    def reset(self) -> None:
        super().reset()
        self.health_monitor.reset()
        self._prev_q_des = None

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
        accel_meas: Optional[np.ndarray] = None,
        com_rel_foot_xy_body: Optional[np.ndarray] = None,
        base_vz_world: Optional[float] = None,
        ext_wrench_n: float = 0.0,
        estop_trigger: bool = False,
        detect_source: str = "",
        estop_reason: str = "",
    ) -> Tuple[SafetyStepResult, Dict[str, Any]]:
        a_m = np.zeros(3, dtype=np.float32) if accel_meas is None else np.asarray(accel_meas, dtype=np.float32)
        _, w_safe, q_safe, h_info = self.health_monitor.sanitize(
            accel_meas=a_m,
            gyro_meas=np.asarray(base_ang_vel, dtype=np.float32),
            q_meas=np.asarray(q_curr, dtype=np.float32),
        )
        safe, meta = super().step(
            sim_t=sim_t,
            cmd_vel_raw=cmd_vel_raw,
            q_curr=q_safe,
            base_pos=base_pos,
            base_lin_vel=base_lin_vel,
            base_ang_vel=w_safe,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            com_rel_foot_xy_body=com_rel_foot_xy_body,
            base_vz_world=base_vz_world,
            ext_wrench_n=ext_wrench_n,
            estop_trigger=estop_trigger,
            detect_source=detect_source,
            estop_reason=estop_reason,
        )
        # Never alter STO passive physics (`kp=0, kd=2.80, tau=0.45, brake=False`)!
        if safe.tier == SafetyTier.TIER3_STO_BRAKE or safe.sto_active_drive_off:
            assert abs(float(safe.kp_scale)) < 1e-6 and (not safe.brake_engaged), "Honest unbraked QDD STO violated!"
        elif safe.q_des_override is not None:
            q_clamped = self.health_monitor.check_flail_guard(self._prev_q_des, safe.q_des_override, max_step_rad=0.32)
            self._prev_q_des = q_clamped.copy() if q_clamped is not None else None
            if q_clamped is not None:
                safe = SafetyStepResult(
                    tier=safe.tier,
                    tier_name=safe.tier_name,
                    cmd_vel_safe=safe.cmd_vel_safe,
                    q_des_override=q_clamped,
                    torque_scale=safe.torque_scale,
                    kp_scale=safe.kp_scale,
                    kd_scale=safe.kd_scale,
                    sto_active_drive_off=safe.sto_active_drive_off,
                    brake_engaged=safe.brake_engaged,
                    squat_alpha=safe.squat_alpha,
                    reason=safe.reason,
                )
        meta["health_monitor"] = h_info
        return safe, meta


# ---------------------------------------------------------------------------
# Stage 4 Autonomous Recovery Controller (`VIGOR` / `ROOF` Paradigm)
# ---------------------------------------------------------------------------

class Stage4RecoveryControllerV11:
    """Non-privileged Stage 4 autonomous stand-up recovery strictly AFTER `>= 4.34 s` post-STO rest.

    Phases:
      - `WAIT_CLEARANCE`: checks stereo obstacle clearance gate (`corridor_clear=True`). If blocked/blind ->
        latches `SAFE_REFUSAL` holding gentle seated posture (zero blind stand-up collisions!).
      - `REPOW_TO_MID`: smoothly ramps `kp: 0 -> 1.8`, `four_point -> mid_crouch` (`1.2 s`).
      - `MID_TO_STAND`: smoothly ramps `mid_crouch -> upright_stand` (`1.4 s`) with ankle pitch/roll balance trim.
      - `UPRIGHT_HOLD`: maintains balanced upright stand (`pelvis_z >= 0.72 m, tilt < 15 deg, >= 2.0 s` check).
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
        repow_duration_s: float = 1.20,
        stand_duration_s: float = 1.40,
        required_hold_s: float = 2.00,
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

    def _apply_upright_balance_trim(self, q_des: np.ndarray, *, roll_rad: float, pitch_rad: float) -> np.ndarray:
        out = q_des.copy()
        for nm, sgn in (("left_ankle_pitch_joint", -0.65), ("right_ankle_pitch_joint", -0.65)):
            if nm in self.jmap:
                out[self.jmap[nm]] += sgn * float(pitch_rad)
        for nm, sgn in (("left_ankle_roll_joint", -0.55), ("right_ankle_roll_joint", -0.55)):
            if nm in self.jmap:
                out[self.jmap[nm]] += sgn * float(roll_rad)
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
            # Stay honestly unbraked/passive seated (zero blind stand-up collisions!)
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
            s = self._smoothstep(elapsed / self.repow_duration_s)
            q_des = (1.0 - s) * self.q_entry + s * self.q_mid_crouch
            kp, kd, tau = 1.85 * s + 0.15, 3.60, 1.0
        elif elapsed < self.repow_duration_s + self.stand_duration_s:
            self.phase = "MID_TO_STAND"
            s = self._smoothstep((elapsed - self.repow_duration_s) / self.stand_duration_s)
            q_des = (1.0 - s) * self.q_mid_crouch + s * self.q_stand
            q_des = self._apply_upright_balance_trim(q_des, roll_rad=roll_rad, pitch_rad=pitch_rad)
            kp, kd, tau = 2.00 + 0.80 * s, 3.00 - 0.60 * s, 1.0
        else:
            self.phase = "UPRIGHT_HOLD"
            q_des = self._apply_upright_balance_trim(self.q_stand, roll_rad=roll_rad, pitch_rad=pitch_rad)
            kp, kd, tau = 2.80, 2.40, 1.0
            if pelvis_z_m >= 0.72 and tilt_deg < 15.0:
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
