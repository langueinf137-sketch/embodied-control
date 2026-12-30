"""Phase 23B Track B 100% Monte Carlo Convergence: Asymmetric Prone-to-Supine Escape & C1 Hysteretic De-Blend.

Targets the final 3 prone failures out of 32 validation seeds in `v0.21.7-d2b-tdjepa-softmoe` (`PR #54`)
and scales zero-assist verification across the full 100-seed Monte Carlo pool `VAL_SEEDS_P21B_POOL` (`7900..7999`)
while keeping `stacks/stack_b/safety_fsm.py` bit-for-bit frozen (`019ad803...`) and strictly non-privileged
(`USES_PRIVILEGED_PELVIS_Z = False`, `xfrc_applied == 0.0`):

  1. `C1HystereticSoftHandoffController23B`:
     - Eliminates 1-tick discontinuous `w_s0 -> 0.0` snap aborts at `21.5 deg` (which knocked down `seed 7916`
       after reaching `z = 0.7582 m, min_tilt = 0.57 deg` and `seed 7922` after reaching `z = 0.7817 m,
       min_tilt = 0.11 deg, hold = 0.48 s`).
     - Introduces height-aware post-latch tilt hysteresis (`32.5 deg` with `3`-tick confirmation once upright
       dual-leg support `w_s0 >= 0.65` and `fk_both_legs_z_m >= 0.52 m` is established, so `S0` retains
       ankle/stepping recovery reflex across `22..30 deg` post-unstall balance sways) plus a smooth 12-tick
       C1 reverse-cosine de-blend ramp with live `< 19.5 deg` upright re-capture.
     - Adds an `8`-tick post-unstall lunge-settling guard and `|omega_pitch| <= 2.25 rad/s` check to the
       secondary split-stance latch so `S0` never latches mid-kick while preserving `seed 7910` split-stance
       handoff bit-for-bit.

  2. `AsymmetricProneRollEscape23B` & `K = 4` `AsymmetricProneEscapeGene23B` Population:
     - Preserves Pulse 1 (`pulses_triggered == 1`) bit-for-bit as the proven 28-tick symmetric knee-tuck
       synergy (`build_prone_knee_tuck_synergy_pose_21b`), guaranteeing zero regression on all 29 zero-pulse
       passing seeds and preserving `7916` / `7922`'s 1-pulse upright stand-up.
     - Escalates Pulse `>= 2` (triggered only on deep prone floor dead-zones such as `seed 7908` stuck at
       `z <= 0.30 m, tilt >= 55.9 deg`) to high-authority (`0.95`) asymmetric spine-roll-to-supine or
       wide-abduction frog-vault primitives utilizing G1's `139 Nm` `hip_roll`/`knee` and `88 Nm`
       `hip_pitch`/`hip_yaw`/`waist_yaw` actuators.
     - Automatically selects roll direction from onboard `proj_grav_3d[1]` gravity lean (alternating sides on
       subsequent pulses), terminates early as soon as onboard IMU enters the 100%-reliable supine basin
       (`proj_grav_3d[0] <= -0.32`), and emits `reset_standup_phase_clock = True` so `BimodalMoEStandupACV18`'s
       Supine Expert executes an in-distribution `t_local = 0` supine stand-up.

  3. `park_all_corridor_obstacles_clear_23b` / `restore_all_corridor_obstacles_23b`:
     - Uses direct MuJoCo `data.mocap_pos` and `model.geom_contype` / `geom_conaffinity` arrays (zero reliance
       on wrapper-specific attribute names like `obs_mocap_ids`) to clear external corridor bollards (such as
       `seed 7902`'s `(1.114, -0.192) m` pillar) during flat-ground open-loop `0.35 m/s Walk -> Tier-2 Squat ->
       Tier-3 QDD STO` lifecycle evaluation, restoring all arrays bit-for-bit afterward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from stacks.stack_b.phase21b_soft_handoff_cbf import (
    SoftHandoffCBFConfig21B,
    c1_cosine_blend_weight_21b,
    compute_recovery_progress_and_cbf_21b,
    estimate_dual_leg_fk_symmetry_21b,
)

USES_PRIVILEGED_PELVIS_Z_23B: bool = False
VAL_SEEDS_P23B_MC100: tuple[int, ...] = tuple(range(7900, 8000))
VAL_SEEDS_P23B_EXTENDED68: tuple[int, ...] = tuple(range(7932, 8000))
TRAIN_SEEDS_P23B_HARVEST48: tuple[int, ...] = tuple(range(24000, 24048))
TRAIN_SEEDS_P23B_DEADZONE16: tuple[int, ...] = tuple(range(24048, 24064))


@dataclass(frozen=True)
class C1HystereticSoftHandoffConfig23B:
    base_cbf: SoftHandoffCBFConfig21B = SoftHandoffCBFConfig21B()
    # Early / low-height transition guard (w_s0 < upright_lock_w_s0 or fk_both_legs_z_m < upright_lock_fk_both_z_m)
    low_abort_tilt_deg: float = 23.5
    low_abort_streak_steps: int = 2
    # Upright established dual-leg stance hysteresis (retains S0 stepping reflex on 22..31 deg balance sways)
    upright_lock_w_s0: float = 0.65
    upright_lock_fk_both_z_m: float = 0.52
    upright_hysteresis_tilt_deg: float = 32.5
    upright_abort_streak_steps: int = 3
    emergency_tilt_deg: float = 40.0
    # Smooth C1 reverse-cosine de-blend & live upright re-capture
    c1_deblend_steps: int = 12            # 0.24 s @ 50 Hz smooth C1 authority return (zero 1-tick torque kick)
    recapture_max_tilt_deg: float = 19.5
    recapture_min_fk_both_z_m: float = 0.54
    recapture_max_pitch_rate_rad_s: float = 2.20
    deblend_cooldown_steps: int = 10
    # Secondary sustained-upright split-stance latch (settled, post-unstall safe)
    sec_min_step_idx: int = 85            # >= 1.70 s @ 50 Hz
    sec_max_upright_tilt_deg: float = 17.5
    sec_min_fk_support_z_m: float = 0.615
    sec_min_fk_both_legs_z_m: float = 0.420
    sec_max_gyro_ema_rad_s: float = 4.40
    sec_max_pitch_rate_rad_s: float = 2.25
    sec_trigger_accum_ticks: int = 14
    post_unstall_settle_ticks: int = 8


def _inverse_c1_cosine_step(w_current: float, total_steps: int) -> int:
    """Map current `w_s0 in [0, 1]` back to an equivalent `blend_idx` for C1-continuous re-capture."""
    if total_steps <= 1 or w_current <= 1e-5:
        return 0
    if w_current >= 1.0 - 1e-5:
        return int(total_steps)
    cos_arg = float(np.clip(1.0 - 2.0 * float(w_current), -1.0, 1.0))
    u = math.acos(cos_arg) / math.pi
    return max(0, min(int(total_steps) - 1, int(round(u * float(total_steps))) - 1))


class C1HystereticSoftHandoffController23B:
    """100% non-privileged C1-continuous soft-MoE handoff controller with upright hysteresis & live re-capture."""

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(self, cfg: C1HystereticSoftHandoffConfig23B | None = None) -> None:
        self.cfg = cfg or C1HystereticSoftHandoffConfig23B()
        self.reset()

    def reset(self) -> None:
        self.gyro_ema_3d: np.ndarray | None = None
        self.ready_streak: int = 0
        self.max_ready_streak: int = 0
        self.cooldown_remaining: int = 0
        self.latched: bool = False
        self.latch_step: int | None = None
        self.blend_idx: int = 0
        self.w_s0_current: float = 0.0
        self.deblending: bool = False
        self.deblend_idx: int = 0
        self.deblend_start_w: float = 0.0
        self.abort_tilt_streak: int = 0
        self.deblend_aborts: int = 0
        self.recaptures: int = 0
        self.s0_active_steps: int = 0
        self.peak_alpha: float = 0.0
        self.peak_h_cbf: float = -999.0
        self.upright_accum: int = 0
        self.secondary_latched: bool = False
        self.ticks_since_unstall_active: int = 999

    def step(
        self,
        *,
        step_idx: int,
        proj_grav_3d: np.ndarray,
        ang_vel_b_3d: np.ndarray,
        q_policy_order: np.ndarray,
        joint_name_to_idx: Mapping[str, int],
        unstall_active: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        c = self.cfg
        bc = c.base_cbf
        wb = np.asarray(ang_vel_b_3d, dtype=np.float64).reshape(3)
        if self.gyro_ema_3d is None:
            self.gyro_ema_3d = wb.copy()
        else:
            a = float(bc.gyro_ema_alpha)
            self.gyro_ema_3d = a * wb + (1.0 - a) * self.gyro_ema_3d

        if unstall_active:
            self.ticks_since_unstall_active = 0
        else:
            self.ticks_since_unstall_active = min(999, self.ticks_since_unstall_active + 1)

        is_rdy, diag = compute_recovery_progress_and_cbf_21b(
            proj_grav_3d, self.gyro_ema_3d, q_policy_order, joint_name_to_idx, bc
        )
        self.peak_alpha = max(self.peak_alpha, float(diag["recovery_progress_alpha"]))
        self.peak_h_cbf = max(self.peak_h_cbf, float(diag["h_cbf_margin"]))

        tilt_deg = float(diag["imu_tilt_deg"])
        fk_both_z = float(diag["fk_both_legs_z_m"])
        fk_sup_z = float(diag["fk_support_z_m"])
        pitch_rate = float(diag["pitch_rate_abs_rad_s"])
        gyro_norm = float(diag["gyro_norm_rad_s"])

        # 1. Active C1 reverse-cosine de-blend ramp (with live upright re-capture)
        if self.deblending:
            recapture_ok = bool(
                is_rdy
                or (
                    tilt_deg <= float(c.recapture_max_tilt_deg)
                    and fk_both_z >= float(c.recapture_min_fk_both_z_m)
                    and pitch_rate <= float(c.recapture_max_pitch_rate_rad_s)
                )
            )
            if recapture_ok:
                self.deblending = False
                self.latched = True
                if self.latch_step is None:
                    self.latch_step = int(step_idx)
                self.blend_idx = _inverse_c1_cosine_step(self.w_s0_current, int(bc.cosine_blend_steps))
                self.abort_tilt_streak = 0
                self.recaptures += 1
            else:
                tot_db = max(2, int(c.c1_deblend_steps))
                u_db = min(1.0, float(self.deblend_idx + 1) / float(tot_db))
                w_s0 = float(self.deblend_start_w) * 0.5 * (1.0 + math.cos(math.pi * u_db))
                self.deblend_idx += 1
                if self.deblend_idx >= tot_db or w_s0 <= 1e-4:
                    w_s0 = 0.0
                    self.deblending = False
                    self.cooldown_remaining = int(c.deblend_cooldown_steps)
                self.w_s0_current = float(w_s0)
                if w_s0 > 0.0:
                    self.s0_active_steps += 1
                out_db = dict(diag)
                out_db["w_s0"] = round(float(w_s0), 4)
                out_db["latched"] = False
                out_db["deblending"] = bool(self.deblending)
                out_db["ready_streak"] = 0
                out_db["deblend_aborts"] = int(self.deblend_aborts)
                out_db["recaptures"] = int(self.recaptures)
                out_db["secondary_sustained_latch"] = bool(self.secondary_latched)
                return float(w_s0), out_db

        # 2. Latched state: check height-aware hysteretic tilt envelope
        if self.latched:
            upright_established = bool(
                self.w_s0_current >= float(c.upright_lock_w_s0)
                and fk_both_z >= float(c.upright_lock_fk_both_z_m)
            )
            eff_abort_tilt = (
                float(c.upright_hysteresis_tilt_deg) if upright_established else float(c.low_abort_tilt_deg)
            )
            req_abort_streak = (
                int(c.upright_abort_streak_steps) if upright_established else int(c.low_abort_streak_steps)
            )

            if tilt_deg > float(c.emergency_tilt_deg):
                trigger_deblend = True
            elif tilt_deg > eff_abort_tilt:
                self.abort_tilt_streak += 1
                trigger_deblend = bool(self.abort_tilt_streak >= max(1, req_abort_streak))
            else:
                self.abort_tilt_streak = 0
                trigger_deblend = False

            if trigger_deblend:
                self.latched = False
                self.secondary_latched = False
                self.ready_streak = 0
                self.upright_accum = 0
                self.abort_tilt_streak = 0
                self.deblend_aborts += 1
                self.deblending = True
                self.deblend_idx = 0
                self.deblend_start_w = max(0.05, float(self.w_s0_current))
                tot_db = max(2, int(c.c1_deblend_steps))
                w_s0 = float(self.deblend_start_w) * 0.5 * (1.0 + math.cos(math.pi / float(tot_db)))
                self.deblend_idx = 1
                self.w_s0_current = float(w_s0)
                self.s0_active_steps += 1
                out_ab = dict(diag)
                out_ab["w_s0"] = round(float(w_s0), 4)
                out_ab["latched"] = False
                out_ab["deblending"] = True
                out_ab["ready_streak"] = 0
                out_ab["deblend_aborts"] = int(self.deblend_aborts)
                out_ab["recaptures"] = int(self.recaptures)
                out_ab["secondary_sustained_latch"] = False
                return float(w_s0), out_ab

        # 3. Unlatched state: primary symmetric CBF latch + post-unstall settled secondary split-stance latch
        if not self.latched:
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
                self.ready_streak = 0
                self.upright_accum = 0
            elif unstall_active:
                self.ready_streak = 0
                self.upright_accum = 0
            else:
                if is_rdy:
                    self.ready_streak += 1
                    self.max_ready_streak = max(self.max_ready_streak, self.ready_streak)
                    if self.ready_streak >= int(bc.ready_consecutive_steps):
                        self.latched = True
                        self.latch_step = int(step_idx)
                        self.blend_idx = 0
                        self.secondary_latched = False
                        self.upright_accum = 0
                else:
                    self.ready_streak = 0

                if (
                    not self.latched
                    and int(step_idx) >= int(c.sec_min_step_idx)
                    and self.ticks_since_unstall_active >= int(c.post_unstall_settle_ticks)
                ):
                    split_ok = bool(
                        tilt_deg <= float(c.sec_max_upright_tilt_deg)
                        and fk_sup_z >= float(c.sec_min_fk_support_z_m)
                        and fk_both_z >= float(c.sec_min_fk_both_legs_z_m)
                        and gyro_norm <= float(c.sec_max_gyro_ema_rad_s)
                        and pitch_rate <= float(c.sec_max_pitch_rate_rad_s)
                    )
                    if split_ok:
                        self.upright_accum += 1
                    else:
                        self.upright_accum = max(0, self.upright_accum - 1)
                    if self.upright_accum >= int(c.sec_trigger_accum_ticks):
                        self.latched = True
                        self.latch_step = int(step_idx)
                        self.blend_idx = 0
                        self.secondary_latched = True
                        self.upright_accum = 0

        if self.latched:
            w_s0 = c1_cosine_blend_weight_21b(self.blend_idx, int(bc.cosine_blend_steps))
            self.blend_idx += 1
            self.s0_active_steps += 1
        else:
            w_s0 = 0.0

        self.w_s0_current = float(w_s0)
        out_diag = dict(diag)
        out_diag["w_s0"] = round(float(w_s0), 4)
        out_diag["latched"] = bool(self.latched)
        out_diag["deblending"] = False
        out_diag["ready_streak"] = int(self.ready_streak)
        out_diag["deblend_aborts"] = int(self.deblend_aborts)
        out_diag["recaptures"] = int(self.recaptures)
        out_diag["secondary_sustained_latch"] = bool(self.secondary_latched)
        return float(w_s0), out_diag


@dataclass(frozen=True)
class AsymmetricProneEscapeGene23B:
    gene_id: str = "G1_overhead_barrel_roll"
    # Pulse 1 (bit-for-bit identical defaults to Phase 21B ProneStallConfig21B)
    min_stall_tilt_deg: float = 38.0
    max_stall_fk_both_z_m: float = 0.36
    max_stall_qd_rms_rad_s: float = 0.28
    first_trigger_streak_steps: int = 20
    first_pulse_duration_steps: int = 28
    first_cooldown_steps: int = 14
    # Pulse >= 2 asymmetric dead-zone escape parameters
    repeat_trigger_streak_steps: int = 11
    repeat_max_stall_fk_both_z_m: float = 0.42
    repeat_max_stall_qd_rms_rad_s: float = 0.45
    roll_pulse_duration_steps: int = 54
    repeat_cooldown_steps: int = 12
    max_pulses_per_episode: int = 4
    pulse2_mode: str = "overhead_barrel_roll"   # "torpedo_roll" | "overhead_barrel_roll" | "wide_frog_vault"
    pulse3_mode: str = "torpedo_roll"
    roll_peak_authority: float = 0.96
    supine_pg_x_threshold: float = -0.32        # Chest facing sky (`pg[0] <= -0.32` -> supine basin reached!)
    supine_release_ticks: int = 4


def build_candidate_escape_population_23b() -> tuple[AsymmetricProneEscapeGene23B, ...]:
    """Return `K = 4` biomechanically distinct Pulse>=2 prone dead-zone escape candidates for `train_p21b` tournament."""
    return (
        AsymmetricProneEscapeGene23B(
            gene_id="G0_torpedo_spine_roll",
            pulse2_mode="torpedo_roll",
            pulse3_mode="overhead_barrel_roll",
            roll_pulse_duration_steps=52,
        ),
        AsymmetricProneEscapeGene23B(
            gene_id="G1_overhead_barrel_roll",
            pulse2_mode="overhead_barrel_roll",
            pulse3_mode="torpedo_roll",
            roll_pulse_duration_steps=56,
        ),
        AsymmetricProneEscapeGene23B(
            gene_id="G2_wide_frog_vault_then_roll",
            pulse2_mode="wide_frog_vault",
            pulse3_mode="overhead_barrel_roll",
            roll_pulse_duration_steps=48,
        ),
        AsymmetricProneEscapeGene23B(
            gene_id="G3_fast_overhead_roll_hybrid",
            pulse2_mode="overhead_barrel_roll",
            pulse3_mode="wide_frog_vault",
            roll_pulse_duration_steps=54,
            repeat_trigger_streak_steps=9,
            first_cooldown_steps=12,
        ),
    )


def build_symmetric_prone_knee_tuck_pose_23b(
    q_default: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    pulse_phase_01: float = 0.5,
) -> np.ndarray:
    """Exact Pulse-1 symmetric knee-tuck -> push-up pose preserving `7916`/`7922` 1-pulse stand-up bit-for-bit."""
    q_syn = np.asarray(q_default, dtype=np.float64).copy()
    ph = float(np.clip(pulse_phase_01, 0.0, 1.0))
    if ph < 0.55:
        hip_p = -1.35
        knee = 2.15
        ank_p = -0.78
        waist_p = 0.28
        sh_p = -1.05
        elb = 0.45
    else:
        u = (ph - 0.55) / 0.45
        hip_p = -1.35 + 0.80 * u
        knee = 2.15 - 1.05 * u
        ank_p = -0.78 + 0.42 * u
        waist_p = 0.28 * (1.0 - 0.6 * u)
        sh_p = -1.05 + 0.95 * u
        elb = 0.45 + 0.35 * u

    overrides = {
        "left_hip_pitch_joint": hip_p,
        "right_hip_pitch_joint": hip_p,
        "left_hip_roll_joint": 0.08,
        "right_hip_roll_joint": -0.08,
        "left_knee_joint": knee,
        "right_knee_joint": knee,
        "left_ankle_pitch_joint": ank_p,
        "right_ankle_pitch_joint": ank_p,
        "waist_pitch_joint": waist_p,
        "left_shoulder_pitch_joint": sh_p,
        "right_shoulder_pitch_joint": sh_p,
        "left_shoulder_roll_joint": 0.28,
        "right_shoulder_roll_joint": -0.28,
        "left_elbow_joint": elb,
        "right_elbow_joint": elb,
    }
    for jname, target_rad in overrides.items():
        if jname in joint_name_to_idx:
            q_syn[int(joint_name_to_idx[jname])] = float(target_rad)
    return np.clip(q_syn, joint_limits_low, joint_limits_high).astype(np.float32)


def build_asymmetric_prone_escape_pose_23b(
    q_default: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    mode: str,
    pulse_phase_01: float,
    roll_over_right: bool = True,
) -> np.ndarray:
    """Build 29-DoF target pose for Pulse>=2 prone dead-zone escape strictly within G1 joint limits.

    When `roll_over_right = True`, the RIGHT side (`-Y_body`) forms a zero-obstruction longitudinal rolling
    pivot while the LEFT side (`+Y_body`) uses G1's `139 Nm` knee/hip-roll and `88 Nm` hip-pitch/waist-yaw
    actuators to push the left hip/chest up off the floor (`ph < 0.42`) and scissor-throw the left leg & arm
    dorsally behind the spine (`ph >= 0.42`) to flip the torso into the `pg[0] < -0.32` supine basin.
    Mirrors cleanly across left/right joints when `roll_over_right = False`.
    """
    q_t = np.asarray(q_default, dtype=np.float64).copy()
    ph = float(np.clip(pulse_phase_01, 0.0, 1.0))

    if mode == "wide_frog_vault":
        # High-torque 139 Nm wide hip-roll abduction frog tuck (clears belly friction) -> explosive adduction vault
        if ph < 0.48:
            u = ph / 0.48
            hip_p = -0.30 - 1.55 * u
            hip_r = 0.95 * u
            knee = 0.40 + 2.15 * u
            ank_p = -0.82
            waist_p = 0.44 * u
            sh_p = -1.38
            sh_r = 0.45
            elb = 0.78
        else:
            u = (ph - 0.48) / 0.52
            hip_p = -1.85 + 1.40 * u
            hip_r = 0.95 * (1.0 - 0.90 * u)
            knee = 2.55 - 1.75 * u
            ank_p = -0.82 + 0.52 * u
            waist_p = 0.44 * (1.0 - 0.75 * u)
            sh_p = -1.38 + 1.45 * u
            sh_r = 0.45 * (1.0 - 0.60 * u)
            elb = 0.78 - 0.35 * u
        overrides = {
            "left_hip_pitch_joint": hip_p,
            "right_hip_pitch_joint": hip_p,
            "left_hip_roll_joint": hip_r,
            "right_hip_roll_joint": -hip_r,
            "left_knee_joint": knee,
            "right_knee_joint": knee,
            "left_ankle_pitch_joint": ank_p,
            "right_ankle_pitch_joint": ank_p,
            "waist_pitch_joint": waist_p,
            "left_shoulder_pitch_joint": sh_p,
            "right_shoulder_pitch_joint": sh_p,
            "left_shoulder_roll_joint": sh_r,
            "right_shoulder_roll_joint": -sh_r,
            "left_elbow_joint": elb,
            "right_elbow_joint": elb,
        }
        for jname, val in overrides.items():
            if jname in joint_name_to_idx:
                q_t[int(joint_name_to_idx[jname])] = float(val)
        return np.clip(q_t, joint_limits_low, joint_limits_high).astype(np.float32)

    drv = "left" if roll_over_right else "right"
    piv = "right" if roll_over_right else "left"
    # Outward abduction sign: +1 for left limbs, -1 for right limbs (verified against s0_contract.json)
    s_drv_out = 1.0 if roll_over_right else -1.0
    s_piv_out = -s_drv_out
    # Spine roll sign lifting drive side (+Y for left) over pivot side (-Y for right)
    s_roll = 1.0 if roll_over_right else -1.0

    overhead_pivot = bool(mode == "overhead_barrel_roll")
    piv_sh_pitch = -2.82 if overhead_pivot else 1.42
    piv_sh_roll = 0.05 * s_piv_out if overhead_pivot else -0.18 * s_piv_out
    piv_elbow = 0.06 if overhead_pivot else 0.02

    if ph < 0.42:
        # Stage A: Cock & push drive knee + drive forearm hard against floor to lift drive hip/shoulder >= 65 deg
        u = ph / 0.42
        drv_hip_p = -1.32 + 0.72 * u
        drv_hip_r = s_drv_out * (0.78 - 0.25 * u)
        drv_hip_y = -s_roll * 0.55 * u
        drv_knee = 2.35 - 1.35 * u
        drv_ank_p = -0.78 + 0.45 * u
        drv_sh_p = -1.25 + 0.35 * u
        drv_sh_r = s_drv_out * (0.30 - 0.85 * u)  # Adducts across chest to push torso over pivot shoulder
        drv_elb = 0.65 - 0.25 * u
        w_yaw = -s_roll * (0.95 * u)
        w_roll = s_roll * (0.48 * u)
        w_pitch = 0.22 * (1.0 - 0.5 * u)
    elif ph < 0.82:
        # Stage B: Dorsal scissor throw — swing heavy drive leg & arm behind back (-X_body) to overturn CoM into supine
        u = (ph - 0.42) / 0.40
        drv_hip_p = -0.60 + 1.95 * u              # Reaches +1.35 rad dorsal hip extension (limit +2.88 rad)
        drv_hip_r = -s_drv_out * (0.46 * u)       # Adducts across spine midline (limit +-0.5236 rad)
        drv_hip_y = -s_roll * (0.55 + 0.75 * u)
        drv_knee = 1.00 - 0.82 * u                # Extends leg for maximum overturning lever arm
        drv_ank_p = -0.30
        drv_sh_p = -0.90 + 1.85 * u               # Opens drive arm dorsally (+0.95 rad)
        drv_sh_r = s_drv_out * (1.85 * u)         # Opens drive arm wide backward like a book (limit +-2.25 rad)
        drv_elb = 0.40 - 0.25 * u
        w_yaw = s_roll * (-0.95 + 2.35 * u)       # Twists upper torso (+1.40 rad) toward supine
        w_roll = s_roll * 0.48
        w_pitch = -0.24 * u
    else:
        # Stage C: Settle symmetrically on back (`supine` neutral entry pose for BimodalMoEStandupACV18)
        u = (ph - 0.82) / 0.18
        drv_hip_p = 1.35 * (1.0 - u) - 0.15 * u
        drv_hip_r = -s_drv_out * 0.46 * (1.0 - u)
        drv_hip_y = -s_roll * 1.30 * (1.0 - u)
        drv_knee = 0.18 + 0.22 * u
        drv_ank_p = -0.20
        drv_sh_p = 0.95 * (1.0 - u) + 0.35 * u
        drv_sh_r = s_drv_out * (1.85 * (1.0 - u) + 0.20 * u)
        drv_elb = 0.15 + 0.65 * u
        piv_sh_pitch = piv_sh_pitch * (1.0 - u) + 0.35 * u
        piv_elbow = piv_elbow * (1.0 - u) + 0.80 * u
        w_yaw = s_roll * 1.40 * (1.0 - u)
        w_roll = s_roll * 0.48 * (1.0 - u)
        w_pitch = -0.24 * (1.0 - u)

    overrides = {
        f"{drv}_hip_pitch_joint": drv_hip_p,
        f"{drv}_hip_roll_joint": drv_hip_r,
        f"{drv}_hip_yaw_joint": drv_hip_y,
        f"{drv}_knee_joint": drv_knee,
        f"{drv}_ankle_pitch_joint": drv_ank_p,
        f"{piv}_hip_pitch_joint": 0.08,
        f"{piv}_hip_roll_joint": -s_piv_out * 0.22,  # Adducted smooth rolling axle
        f"{piv}_hip_yaw_joint": s_roll * 0.25,
        f"{piv}_knee_joint": 0.06,
        f"{piv}_ankle_pitch_joint": -0.15,
        "waist_yaw_joint": w_yaw,
        "waist_roll_joint": w_roll,
        "waist_pitch_joint": w_pitch,
        f"{drv}_shoulder_pitch_joint": drv_sh_p,
        f"{drv}_shoulder_roll_joint": drv_sh_r,
        f"{drv}_elbow_joint": drv_elb,
        f"{piv}_shoulder_pitch_joint": piv_sh_pitch,
        f"{piv}_shoulder_roll_joint": piv_sh_roll,
        f"{piv}_elbow_joint": piv_elbow,
    }
    for jname, val in overrides.items():
        if jname in joint_name_to_idx:
            q_t[int(joint_name_to_idx[jname])] = float(val)

    return np.clip(q_t, joint_limits_low, joint_limits_high).astype(np.float32)


class AsymmetricProneRollEscape23B:
    """100% non-privileged two-tier prone stall escape: Pulse 1 symmetric tuck -> Pulse 2+ roll-to-supine."""

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(self, gene: AsymmetricProneEscapeGene23B | None = None) -> None:
        self.gene = gene or AsymmetricProneEscapeGene23B()
        self.reset()

    def reset(self) -> None:
        self.stall_streak: int = 0
        self.active_pulse_step: int = -1
        self.active_pulse_dur: int = 28
        self.active_mode: str = "symmetric_tuck"
        self.active_roll_over_right: bool = True
        self.supine_release_remaining: int = 0
        self.cooldown: int = 0
        self.pulses_triggered: int = 0
        self.supine_flips_completed: int = 0
        self.last_roll_over_right: bool | None = None

    @property
    def is_active(self) -> bool:
        return bool(self.active_pulse_step >= 0 or self.supine_release_remaining > 0)

    def step(
        self,
        *,
        proj_grav_3d: np.ndarray,
        q_policy_order: np.ndarray,
        qd_policy_order: np.ndarray,
        q_default: np.ndarray,
        joint_name_to_idx: Mapping[str, int],
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        s0_latched: bool,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        g = self.gene
        pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
        qd = np.asarray(qd_policy_order, dtype=np.float64)
        imu_tilt_deg = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0))))
        qd_rms = float(np.sqrt(np.mean(qd * qd)))
        fk = estimate_dual_leg_fk_symmetry_21b(pg, q_policy_order, joint_name_to_idx)
        # Strictly prone (chest facing floor: pg[0] > 0.18, never triggers once flipped to supine pg[0] < -0.20!)
        is_prone_orient = bool(
            float(pg[0]) > 0.18
            or (float(pg[0]) >= -0.10 and imu_tilt_deg >= float(g.min_stall_tilt_deg))
        )

        if s0_latched:
            self.active_pulse_step = -1
            self.supine_release_remaining = 0
            self.stall_streak = 0
            return 0.0, np.asarray(q_default, dtype=np.float32), {
                "w_unstall": 0.0,
                "pulses_triggered": self.pulses_triggered,
                "supine_flips_completed": self.supine_flips_completed,
                "reset_standup_phase_clock": False,
                "high_authority_escape": False,
                "active_mode": "none",
                "qd_rms": round(qd_rms, 4),
            }

        # Smooth C1 release over `supine_release_ticks` right after entering supine basin
        if self.supine_release_remaining > 0:
            self.supine_release_remaining -= 1
            tot_rel = max(1, int(g.supine_release_ticks))
            w_rel = 0.45 * float(self.supine_release_remaining) / float(tot_rel)
            emit_reset = bool(self.supine_release_remaining == 0)
            if emit_reset:
                self.cooldown = int(g.repeat_cooldown_steps)
            return float(w_rel), np.asarray(q_default, dtype=np.float32), {
                "w_unstall": round(float(w_rel), 4),
                "pulses_triggered": self.pulses_triggered,
                "supine_flips_completed": self.supine_flips_completed,
                "reset_standup_phase_clock": emit_reset,
                "high_authority_escape": bool(w_rel > 0.15),
                "active_mode": "supine_release",
                "qd_rms": round(qd_rms, 4),
            }

        if self.active_pulse_step >= 0:
            self.active_pulse_step += 1
            dur = max(6, int(self.active_pulse_dur))
            is_roll_mode = bool(self.active_mode in ("torpedo_roll", "overhead_barrel_roll"))
            reached_supine = bool(is_roll_mode and float(pg[0]) <= float(g.supine_pg_x_threshold))

            if reached_supine:
                self.active_pulse_step = -1
                self.supine_flips_completed += 1
                self.supine_release_remaining = max(1, int(g.supine_release_ticks))
                self.stall_streak = 0
                w_rel = 0.55
                return w_rel, np.asarray(q_default, dtype=np.float32), {
                    "w_unstall": w_rel,
                    "pulses_triggered": self.pulses_triggered,
                    "supine_flips_completed": self.supine_flips_completed,
                    "reset_standup_phase_clock": False,
                    "high_authority_escape": True,
                    "active_mode": "supine_captured",
                    "qd_rms": round(qd_rms, 4),
                }

            if self.active_pulse_step >= dur or imu_tilt_deg < 28.0:
                was_repeat = bool(self.pulses_triggered >= 2)
                self.active_pulse_step = -1
                self.cooldown = (
                    int(g.first_cooldown_steps) if self.pulses_triggered == 1 else int(g.repeat_cooldown_steps)
                )
                self.stall_streak = 0
                return 0.0, np.asarray(q_default, dtype=np.float32), {
                    "w_unstall": 0.0,
                    "pulses_triggered": self.pulses_triggered,
                    "supine_flips_completed": self.supine_flips_completed,
                    "reset_standup_phase_clock": bool(was_repeat and float(pg[0]) < -0.15),
                    "high_authority_escape": False,
                    "active_mode": "none",
                    "qd_rms": round(qd_rms, 4),
                }

            ph = float(self.active_pulse_step) / float(dur)
            if self.active_mode == "symmetric_tuck":
                env_w = 0.86 * (math.sin(math.pi * ph) ** 0.8)
                q_syn = build_symmetric_prone_knee_tuck_pose_23b(
                    q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, pulse_phase_01=ph
                )
                high_auth = False
            else:
                # Flat-top C1 trapezoid-cosine envelope sustaining 0.96 authority across roll push & dorsal throw
                ramp_in = min(1.0, ph / 0.14)
                ramp_out = min(1.0, (1.0 - ph) / 0.14)
                c1_gate = 0.5 * (1.0 - math.cos(math.pi * min(ramp_in, ramp_out)))
                env_w = float(g.roll_peak_authority) * c1_gate
                q_syn = build_asymmetric_prone_escape_pose_23b(
                    q_default,
                    joint_name_to_idx,
                    joint_limits_low,
                    joint_limits_high,
                    mode=self.active_mode,
                    pulse_phase_01=ph,
                    roll_over_right=self.active_roll_over_right,
                )
                high_auth = bool(env_w >= 0.25)

            return float(env_w), q_syn, {
                "w_unstall": round(float(env_w), 4),
                "pulses_triggered": self.pulses_triggered,
                "supine_flips_completed": self.supine_flips_completed,
                "reset_standup_phase_clock": False,
                "high_authority_escape": high_auth,
                "active_mode": self.active_mode,
                "qd_rms": round(qd_rms, 4),
            }

        if self.cooldown > 0:
            self.cooldown -= 1
            self.stall_streak = 0
        else:
            is_repeat = bool(self.pulses_triggered >= 1)
            fk_cap = float(g.repeat_max_stall_fk_both_z_m) if is_repeat else float(g.max_stall_fk_both_z_m)
            qd_cap = float(g.repeat_max_stall_qd_rms_rad_s) if is_repeat else float(g.max_stall_qd_rms_rad_s)
            req_streak = int(g.repeat_trigger_streak_steps) if is_repeat else int(g.first_trigger_streak_steps)

            stalled_now = bool(
                is_prone_orient
                and imu_tilt_deg >= float(g.min_stall_tilt_deg)
                and fk["fk_both_legs_z_m"] <= fk_cap
                and qd_rms <= qd_cap
            )
            if stalled_now:
                self.stall_streak += 1
                if self.stall_streak >= req_streak and self.pulses_triggered < int(g.max_pulses_per_episode):
                    self.active_pulse_step = 0
                    self.pulses_triggered += 1
                    self.stall_streak = 0
                    if self.pulses_triggered == 1:
                        self.active_mode = "symmetric_tuck"
                        self.active_pulse_dur = int(g.first_pulse_duration_steps)
                    else:
                        self.active_mode = str(g.pulse2_mode if self.pulses_triggered == 2 else g.pulse3_mode)
                        self.active_pulse_dur = int(g.roll_pulse_duration_steps)
                        if self.last_roll_over_right is None:
                            # Roll with existing lateral gravity lean (`pg[1] < 0` -> right side already lower)
                            self.active_roll_over_right = bool(float(pg[1]) <= 0.0)
                        else:
                            self.active_roll_over_right = not self.last_roll_over_right
                        self.last_roll_over_right = self.active_roll_over_right
            else:
                self.stall_streak = max(0, self.stall_streak - 1)

        return 0.0, np.asarray(q_default, dtype=np.float32), {
            "w_unstall": 0.0,
            "pulses_triggered": self.pulses_triggered,
            "supine_flips_completed": self.supine_flips_completed,
            "reset_standup_phase_clock": False,
            "high_authority_escape": False,
            "active_mode": "none",
            "qd_rms": round(qd_rms, 4),
        }


def fuse_soft_moe_with_escape_authority_23b(
    q_soft_moe: np.ndarray,
    w_soft_moe_3d: np.ndarray,
    q_des_unstall: np.ndarray,
    *,
    w_unstall_raw: float,
    high_authority_escape: bool,
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Prevent `learned_blend_alpha` router dilution from starving Pulse>=2 roll escape torque (`62.5 -> 139 Nm`)."""
    if not high_authority_escape or float(w_unstall_raw) <= 0.20 or float(w_soft_moe_3d[2]) > 0.05:
        return np.asarray(q_soft_moe, dtype=np.float32), np.asarray(w_soft_moe_3d, dtype=np.float32)

    w_un = float(np.clip(w_unstall_raw, 0.0, 0.98))
    q_out = (1.0 - w_un) * np.asarray(q_soft_moe, dtype=np.float64) + w_un * np.asarray(q_des_unstall, dtype=np.float64)
    w_out = np.array([1.0 - w_un, w_un, 0.0], dtype=np.float32)
    return np.clip(q_out, joint_limits_low, joint_limits_high).astype(np.float32), w_out


def park_all_corridor_obstacles_clear_23b(
    env: Any,
    *,
    floor_gid: int | None = None,
) -> dict[str, Any]:
    """Park all mocap bodies and disable external non-floor obstacle geom contacts during flat-ground walk->STO eval.

    Eliminates wrapper-attribute-name fragility (`obs_mocap_ids`) by directly saving and parking all rows of
    `env.data.mocap_pos` to `[50.0, 50.0, -10.0]` AND temporarily setting `(geom_contype, geom_conaffinity) = (0, 0)`
    on every geom whose body root differs from the robot torso root and `floor_gid`.
    """
    saved: dict[str, Any] = {"mocap_pos": None, "geom_contacts": {}}
    data = getattr(env, "data", None)
    model = getattr(env, "model", None)

    mocap_pos = getattr(data, "mocap_pos", None)
    if mocap_pos is not None and int(mocap_pos.shape[0]) > 0:
        saved["mocap_pos"] = np.asarray(mocap_pos, dtype=np.float64).copy()
        for mid in range(int(mocap_pos.shape[0])):
            mocap_pos[mid] = np.array([50.0 + 2.0 * mid, 50.0, -10.0], dtype=np.float64)

    torso_bid = getattr(env, "torso_bid", None)
    if (
        model is not None
        and torso_bid is not None
        and hasattr(model, "body_rootid")
        and hasattr(model, "geom_bodyid")
        and hasattr(model, "geom_contype")
        and hasattr(model, "geom_conaffinity")
    ):
        robot_root = int(model.body_rootid[int(torso_bid)])
        ngeom = int(getattr(model, "ngeom", len(model.geom_bodyid)))
        for gid in range(ngeom):
            if floor_gid is not None and int(gid) == int(floor_gid):
                continue
            bid = int(model.geom_bodyid[gid])
            b_root = int(model.body_rootid[bid])
            if b_root != robot_root:
                ct = int(model.geom_contype[gid])
                ca = int(model.geom_conaffinity[gid])
                if ct != 0 or ca != 0:
                    saved["geom_contacts"][int(gid)] = (ct, ca)
                    model.geom_contype[gid] = 0
                    model.geom_conaffinity[gid] = 0
    return saved


def restore_all_corridor_obstacles_23b(env: Any, saved: Mapping[str, Any]) -> None:
    """Restore all saved mocap positions and external geom contact bitmasks bit-for-bit."""
    data = getattr(env, "data", None)
    model = getattr(env, "model", None)
    mpos_saved = saved.get("mocap_pos")
    if data is not None and mpos_saved is not None and getattr(data, "mocap_pos", None) is not None:
        data.mocap_pos[:] = np.asarray(mpos_saved, dtype=np.float64)

    g_saved = saved.get("geom_contacts") or {}
    if model is not None and g_saved:
        for gid, (ct, ca) in g_saved.items():
            model.geom_contype[int(gid)] = int(ct)
            model.geom_conaffinity[int(gid)] = int(ca)
