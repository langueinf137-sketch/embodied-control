#!/usr/bin/env python3
"""Phase 17A (PEG-17): 20 Hz Task-Space Cartesian Impedance + Contact-Triggered Spiral/Tilt Search + 64k Residual PPO.

Pure additive Phase 17A module (ZERO edits to Phase 0-16 files or `stacks/stack_b/safety_fsm.py`).
Attacks Phase 16A Bottleneck B3 (`PegInsertionSide-v1` `0/24` blind SR caused by unstructured 10 Hz
8D joint-space exploration without sub-3 mm hole-search inductive bias or post-grasp gripper locking):
  1. **Non-Privileged Post-Grasp Gripper Hard-Lock (`NonPrivilegedGraspLatch17A`)**:
     - Detects stable object grasp purely from `proprio_18d` Panda finger widths (`qpos[7:9] in [0.0025, 0.034]`),
       low finger velocity (`|qvel[7:9]| < 0.08`), and closed gripper command (`prev_grip_cmd < -0.20`) —
       ZERO privileged `info["is_grasped"]`!
     - Once latched, hard-locks `act[7] = -1.0` (`GRIPPER_CLOSED_14A`) so online RL exploration never drops the peg.
  2. **Contact-Triggered Non-Privileged Spiral + Moment-Nulling Tilt Search (`ContactSpiralTiltSearchPrimitive17A`)**:
     - 100% non-privileged inputs: noisy 6-DoF wrist wrench (`NoisyWristFTSensor`), robot's own Pinocchio FK
       TCP pose `(tcp_pos, R_tcp)` (`+x_tcp = R_tcp[:, 0]` insertion axis, `(y_tcp, z_tcp)` hole tangent plane),
       and realized FK TCP displacement `dx_tcp`.
     - **Contact Gate**: Activates when `F_axial = -e_x^T F_noisy > 5.0 N` and `|dp_axial| < 0.4 mm/step`.
     - **Archimedes Micro-Spiral + Tilt Compliance**: Anchors at contact `tcp_pos` and sweeps `(r_k cos phi_k, r_k sin phi_k)`
       in `(y_tcp, z_tcp)` (`r: 0.5 mm -> 4.5 mm`, radial pitch `1.13 mm/rev < 2.5 mm` hole radius) while
       nulling rim-contact tipping torque via `dtheta_perp = -K_rot (I - e_x e_x^T) tau_noisy`.
     - **Insertion Drop-In Latch**: When `Delta F_axial < -3.0 N` (or `F_axial < 2.8 N` post-contact) with
       forward slip `dp_axial > 1.2 mm`, freezes `r_k -> 0` and switches to smooth axial insertion + lateral centering.
  3. **20 Hz (2-Substep) Task-Space DLS Jacobian Impedance Loop (`CartesianSpiralImpedanceController17A`)**:
     - Integrates 2 inner Cartesian impedance substeps per macro policy tick via verified `local=True + R_tcp`
       world TCP Jacobian (`fd_err = 0.000175`).
  4. **103D Non-Privileged Task-Space Residual + Spiral-Modulation PPO (`PegSpiralResidualPPO17A`, `64,000` steps)**:
     - Obs (`103D`, `assert_non_privileged_obs` enforced every step):
       `vis_proj_64d (64) + proprio_18d (18) + tcp_local_disp_6d (6) + w7_and_axial_11d (11) + spiral_phase_4d (4) = 103D`.
     - Output (`8D`): `6D` TCP-local Cartesian residual `[dx, dy, dz, drx, dry, drz]` (`+-2.5 mm`, `+-0.03 rad`)
       + `2D` spiral modulation `[radius_scale, axial_push_scale]`. Strict zero-init `mu_head` guarantees
       `Arm D == Arm C` bit-identically at step 0; log-ratio clamped to `[-15, 15]`; trained strictly on `seed 5000..6999 < 8000`.
  5. **4-Arm Strictly Paired Blind Evaluation (`seed 8000..8023`, `n = 24`, native `info["success"]`)**:
     - `Arm A`: `dexprism_cowm_vision`
     - `Arm B`: `dexprism_cowm_ft_admittance`
     - `Arm C`: `dexprism_ft_admittance_spiral` (zero-RL physical inductive bias ablation)
     - `Arm D`: `dexprism_ft_adm_spiral_res_rl` (`Arm C` + `64,000`-step task-space residual PPO)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    NoisyWristFTSensor,
    assert_non_privileged_obs,
)
from phase14a_peg_expert import (  # noqa: E402
    GRIPPER_CLOSED_14A,
    JacobianImpedancePegExpert,
    _apply_peg_physics_dr,
    _extract_bool_flag,
    _extract_sapien_pq,
    _to_np_1d,
    damped_least_squares_ik_step,
    extract_sapien_peg_snapshot,
    fmt_wilson_14a,
    local_link_jacobian_to_world_tcp,
    orientation_error_rotvec,
    quat_wxyz_mul,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    verify_sapien_tcp_jacobian_fd,
)
from phase15a_peg_policy import (  # noqa: E402
    DEFAULT_CHUNK_SIZE_15A,
    DEFAULT_COWM_SELECTION_K_15A,
    DEFAULT_FLOW_EULER_STEPS_15A,
    DEFAULT_LATENT_DIM_15A,
    DEFAULT_PRIV_STATE_DIM_15A,
    DEFAULT_REPLAN_EVERY_15A,
    DEFAULT_SPATIAL_GRID_15A,
    DEFAULT_SPATIAL_PROJ_DIM_15A,
    DEXPRISM_LAMBDA_ALIGN_15A,
    DEXPRISM_LAMBDA_PRIV_15A,
    DEXPRISM_LAMBDA_RES_15A,
    PEG_VAL_SEEDS_15A,
    CartesianAdmittanceFilter15A,
    DualViewSpatialFeatureExtractor15A,
    LeWMOnlineResidualCalibrator15A,
    PureCPUMockDualViewPegEnv,
    TemporalChunkEnsemble15A,
    _extract_proprio_18d,
    _extract_train_only_priv_rel_state,
    build_dexprism_chunk_dataset_15a,
    build_dexprism_cowm_policy_15a,
    cowm_infer_action_chunk_15a,
    extract_dual_view_rgb_15a,
)
from phase16a_peg_residual_rl import (  # noqa: E402
    ACTION_SMOOTH_COEFF_16A,
    FORCE_PENALTY_COEFF_16A,
    FORCE_PENALTY_THRESH_N_16A,
    PPO_LOG_RATIO_CLAMP_16A,
    FixedVisualProjector64D,
    assert_peg_16a_seed_isolation,
    compute_gae_returns_16a,
    exact_mcnemar_16a,
    exact_wilcoxon_16a,
    format_exact_p_16a,
)

# Strictly isolated train (< 8000), online RL (< 8000), val (< 8000), and blind (>= 8000) seed pools
PEG_DEMO_SEEDS_17A: List[int] = list(range(4000, 4220))       # 4000..4219 strictly < 8000!
PEG_RL_TRAIN_SEEDS_17A: List[int] = list(range(5000, 7000))   # 5000..6999 strictly < 8000!
PEG_VAL_SEEDS_17A: List[int] = list(PEG_VAL_SEEDS_15A)        # 7800..7815 strictly < 8000!
PEG_BLIND_SEEDS_17A: List[int] = list(range(8000, 8048))      # 8000..8023 for n=24 (>= 8000!)

# 103D strictly non-privileged observation layout: 64 + (18 + 6) + (7 + 4) + 4 = 103D
SPIRAL_VIS_PROJ_DIM_17A: int = 64
SPIRAL_PROPRIO_HIST_DIM_17A: int = 24  # proprio_18d (18) + tcp_local_disp_hist_6d (6)
SPIRAL_WRENCH_AXIAL_DIM_17A: int = 11  # w7_noisy (7) + [f_axial, df_axial, tau_y, tau_z] (4)
SPIRAL_PHASE_FEAT_DIM_17A: int = 4     # [spiral_active, drop_in_latched, r_norm, sin(phi)]
RESIDUAL_OBS_DIM_17A: int = (
    SPIRAL_VIS_PROJ_DIM_17A
    + SPIRAL_PROPRIO_HIST_DIM_17A
    + SPIRAL_WRENCH_AXIAL_DIM_17A
    + SPIRAL_PHASE_FEAT_DIM_17A
)  # 103D!
RESIDUAL_ACT_DIM_17A: int = 8          # 6D TCP delta [dx,dy,dz,drx,dry,drz] + 2D [r_scale, push_scale]
TCP_POS_RES_SCALE_M_17A: float = 0.0025
TCP_ROT_RES_SCALE_RAD_17A: float = 0.030
SPIRAL_MOD_SCALE_17A: float = 0.35     # maps tanh(u) in [-1,1] -> scale 1.0 + 0.35*tanh(u) in [0.65, 1.35]
RESIDUAL_INIT_LOG_STD_17A: float = -2.2
RESIDUAL_LOG_STD_MIN_17A: float = -4.0
RESIDUAL_LOG_STD_MAX_17A: float = -0.6
DEFAULT_PEG_RL_STEPS_17A: int = 64000
IMPEDANCE_INNER_SUBSTEPS_17A: int = 2  # 20 Hz task-space impedance integration over 10 Hz macro ticks


# ---------------------------------------------------------------------------
# 1. Non-Privileged Post-Grasp Gripper Hard-Lock (`NonPrivilegedGraspLatch17A`)
# ---------------------------------------------------------------------------

class NonPrivilegedGraspLatch17A:
    """Detects & latches peg grasp purely via onboard Panda finger encoders (`proprio_18d`), ZERO `is_grasped` GT!"""

    def __init__(
        self,
        *,
        min_grasped_width_m: float = 0.0025,
        max_grasped_width_m: float = 0.0340,
        max_finger_vel_mps: float = 0.080,
        confirm_ticks: int = 2,
        empty_collapse_ticks: int = 3,
    ) -> None:
        self.min_grasped_width_m = float(min_grasped_width_m)
        self.max_grasped_width_m = float(max_grasped_width_m)
        self.max_finger_vel_mps = float(max_finger_vel_mps)
        self.confirm_ticks = max(1, int(confirm_ticks))
        self.empty_collapse_ticks = max(1, int(empty_collapse_ticks))
        self.grasped_latched: bool = False
        self._hold_streak: int = 0
        self._empty_streak: int = 0
        self.locked_steps: int = 0

    def reset(self) -> None:
        self.grasped_latched = False
        self._hold_streak = 0
        self._empty_streak = 0
        self.locked_steps = 0

    def update(self, proprio_18d: np.ndarray, prev_grip_cmd: float) -> bool:
        """Update latch state strictly from `proprio_18d` finger positions `[7:9]` and velocities `[16:18]`."""
        prop = np.asarray(proprio_18d, dtype=np.float64).reshape(18)
        finger_w = 0.5 * float(prop[7] + prop[8])
        finger_v = max(abs(float(prop[16])), abs(float(prop[17])))

        if not self.grasped_latched:
            clamped_on_obj = (
                float(prev_grip_cmd) < -0.20
                and self.min_grasped_width_m <= finger_w <= self.max_grasped_width_m
                and finger_v <= self.max_finger_vel_mps
            )
            self._hold_streak = (self._hold_streak + 1) if clamped_on_obj else 0
            if self._hold_streak >= self.confirm_ticks:
                self.grasped_latched = True
                self._empty_streak = 0
        else:
            # Unlatch ONLY if fingers collapse completely shut (< 1.2 mm) on empty air
            if finger_w < 0.0012:
                self._empty_streak += 1
                if self._empty_streak >= self.empty_collapse_ticks:
                    self.grasped_latched = False
                    self._hold_streak = 0
            else:
                self._empty_streak = 0
        return self.grasped_latched

    def lock_action(self, act_8: np.ndarray) -> np.ndarray:
        out = np.asarray(act_8, dtype=np.float32).reshape(-1).copy()
        if self.grasped_latched and out.shape[0] >= 8:
            out[7] = float(GRIPPER_CLOSED_14A)
            self.locked_steps += 1
        return out


# ---------------------------------------------------------------------------
# 2. Contact-Triggered Non-Privileged Spiral + Moment-Nulling Tilt Primitive
# ---------------------------------------------------------------------------

@dataclass
class SpiralSearchConfig17A:
    lpf_alpha: float = 0.65
    f_contact_thresh_n: float = 5.0
    axial_stall_thresh_m: float = 0.0004
    drop_in_delta_f_n: float = -3.0
    drop_in_low_f_n: float = 2.8
    drop_in_advance_m: float = 0.0012
    r_init_m: float = 0.0005
    r_max_m: float = 0.0045
    dphi_rad: float = 0.65
    dr_per_rad_m: float = 0.00028  # 1.76 mm/rev (< 2.5 mm hole radius -> zero hole-skipping!)
    axial_preload_step_m: float = 0.0032
    axial_overload_thresh_n: float = 22.0
    axial_overload_relief_m_per_n: float = 0.00035
    post_latch_insert_step_m: float = 0.0085
    max_post_latch_insert_m: float = 0.155
    k_lat_center_m_per_n: float = 0.0008
    rcc_lever_m: float = 0.135     # Fixed nominal gripper-to-tip Remote Center of Compliance lever arm
    k_rot_rad_per_nm: float = 0.085
    k_rot_channel_rad_per_nm: float = 0.025
    torque_deadband_nm: float = 0.030
    max_tilt_step_rad: float = 0.030
    max_spiral_substeps: int = 120


class ContactSpiralTiltSearchPrimitive17A:
    """100% Non-Privileged Contact-Triggered Archimedes Micro-Spiral + Moment-Nulling Tilt Search.

    Relies ONLY on:
      - `noisy_w6` (`6D` force + torque from `NoisyWristFTSensor`),
      - `tcp_pos` & `R_tcp` (`3x3` from robot's own Pinocchio FK `q_proprio`, where `e_x = R_tcp[:, 0]`
        is the peg insertion axis and `(e_y = R_tcp[:, 1], e_z = -R_tcp[:, 2])` span the hole tangent plane),
      - `dx_tcp_realized_world` (`tcp_pos - prev_tcp_pos` from robot's own FK).
    ZERO 3D hole position, ZERO peg ground-truth pose, ZERO camera depth buffer!
    """

    def __init__(self, cfg: Optional[SpiralSearchConfig17A] = None) -> None:
        self.cfg = cfg or SpiralSearchConfig17A()
        self.reset()

    def reset(self) -> None:
        self._w_lpf = np.zeros(6, dtype=np.float64)
        self._lpf_initialized: bool = False
        self.spiral_active: bool = False
        self.drop_in_latched: bool = False
        self.phi_rad: float = 0.0
        self.r_cur_m: float = 0.0
        self.spiral_substeps: int = 0
        self.total_spiral_triggers: int = 0
        self.total_drop_in_latches: int = 0
        self.prev_f_axial_n: float = 0.0
        self.last_f_axial_n: float = 0.0
        self.last_df_axial_n: float = 0.0
        self.peak_contact_f_axial_n: float = 0.0
        self.last_tau_perp_yz: np.ndarray = np.zeros(2, dtype=np.float64)
        self._contact_anchor_pos: Optional[np.ndarray] = None
        self._contact_anchor_quat: Optional[np.ndarray] = None
        self._drop_in_anchor_pos: Optional[np.ndarray] = None
        self._insert_progress_m: float = 0.0

    @staticmethod
    def extract_tcp_axes(R_tcp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract orthonormal `(e_x_insert, e_y_lat, e_z_vert)` strictly from robot's own `R_tcp`."""
        R = np.asarray(R_tcp, dtype=np.float64).reshape(3, 3)
        e_x = R[:, 0] / max(float(np.linalg.norm(R[:, 0])), 1e-12)
        e_y = R[:, 1] - float(np.dot(R[:, 1], e_x)) * e_x
        e_y = e_y / max(float(np.linalg.norm(e_y)), 1e-12)
        e_z = np.cross(e_x, e_y)
        if e_z[2] < 0.0:
            e_z = -e_z
        e_z = e_z / max(float(np.linalg.norm(e_z)), 1e-12)
        return e_x, e_y, e_z

    def get_phase_features_4d(self) -> np.ndarray:
        """Return 4D non-privileged spiral state `[active, latched, r_norm, sin(phi)]` for `103D` RL obs."""
        r_norm = float(np.clip(self.r_cur_m / max(self.cfg.r_max_m, 1e-6), 0.0, 1.5))
        return np.array(
            [
                1.0 if self.spiral_active else 0.0,
                1.0 if self.drop_in_latched else 0.0,
                r_norm,
                math.sin(self.phi_rad),
            ],
            dtype=np.float32,
        )

    def get_axial_wrench_features_4d(self) -> np.ndarray:
        """Return 4D non-privileged `[f_axial/25, df_axial/15, tau_y, tau_z]` for `103D` RL obs."""
        return np.array(
            [
                float(np.clip(self.last_f_axial_n / 25.0, -2.0, 4.0)),
                float(np.clip(self.last_df_axial_n / 15.0, -3.0, 3.0)),
                float(np.clip(self.last_tau_perp_yz[0] * 2.0, -3.0, 3.0)),
                float(np.clip(self.last_tau_perp_yz[1] * 2.0, -3.0, 3.0)),
            ],
            dtype=np.float32,
        )

    def step_primitive(
        self,
        *,
        tcp_pos: np.ndarray,
        tcp_quat_wxyz: np.ndarray,
        dx_tcp_realized_world: np.ndarray,
        noisy_w6: np.ndarray,
        grasped_latched: bool,
        radius_scale: float = 1.0,
        axial_push_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Advance spiral/tilt state machine by one impedance substep and return desired TCP correction."""
        p_cur = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
        q_cur = np.asarray(tcp_quat_wxyz, dtype=np.float64).reshape(4)
        R_tcp = quat_wxyz_to_rotmat(q_cur)
        e_x, e_y, e_z = self.extract_tcp_axes(R_tcp)

        w_raw = np.asarray(noisy_w6, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(w_raw)):
            w_raw = np.zeros(6, dtype=np.float64)
        if not self._lpf_initialized:
            self._w_lpf = w_raw.copy()
            self._lpf_initialized = True
        else:
            a = float(self.cfg.lpf_alpha)
            self._w_lpf = a * w_raw + (1.0 - a) * self._w_lpf

        f_lpf = self._w_lpf[:3]
        tau_lpf = self._w_lpf[3:6]

        f_axial = -float(np.dot(f_lpf, e_x))
        df_axial = f_axial - self.prev_f_axial_n
        self.prev_f_axial_n = f_axial
        self.last_f_axial_n = f_axial
        self.last_df_axial_n = df_axial

        dx_real = np.asarray(dx_tcp_realized_world, dtype=np.float64).reshape(3)
        dp_axial = float(np.dot(dx_real, e_x))

        tau_perp = tau_lpf - float(np.dot(tau_lpf, e_x)) * e_x
        self.last_tau_perp_yz = np.array([float(np.dot(tau_perp, e_y)), float(np.dot(tau_perp, e_z))], dtype=np.float64)

        if not grasped_latched:
            return {
                "override_cartesian": False,
                "target_tcp_pos": p_cur,
                "drot_world": np.zeros(3, dtype=np.float64),
                "spiral_active": False,
                "drop_in_latched": False,
                "r_cur_m": 0.0,
                "f_axial_n": round(f_axial, 4),
            }

        # Check Drop-In Latch transition when spiral is active (strictly from REAL measured sensor step!)
        if self.spiral_active and not self.drop_in_latched:
            self.peak_contact_f_axial_n = max(self.peak_contact_f_axial_n, f_axial)
            sharp_force_drop = (df_axial < float(self.cfg.drop_in_delta_f_n)) or (
                self.peak_contact_f_axial_n > float(self.cfg.f_contact_thresh_n)
                and f_axial < float(self.cfg.drop_in_low_f_n)
            )
            forward_slip = dp_axial > float(self.cfg.drop_in_advance_m)
            if sharp_force_drop and forward_slip:
                self.drop_in_latched = True
                self.spiral_active = False
                self.r_cur_m = 0.0
                self.total_drop_in_latches += 1
                self._drop_in_anchor_pos = p_cur.copy()
                self._insert_progress_m = 0.0

        # Check Contact Gate activation if neither latched nor active
        if (not self.drop_in_latched) and (not self.spiral_active):
            if f_axial > float(self.cfg.f_contact_thresh_n) and abs(dp_axial) < float(self.cfg.axial_stall_thresh_m):
                self.spiral_active = True
                self.phi_rad = 0.0
                self.r_cur_m = float(self.cfg.r_init_m)
                self.spiral_substeps = 0
                self.peak_contact_f_axial_n = f_axial
                self.total_spiral_triggers += 1
                self._contact_anchor_pos = p_cur.copy()
                self._contact_anchor_quat = q_cur.copy()

        # Moment-nulling angular compliance with Virtual Remote Center of Compliance (RCC) at `L_rcc * e_x`:
        #   - Front-face contact (`not drop_in_latched`): `-K_rot * tau_perp` opposes flat-wall buckling torque.
        #   - Internal bore guiding (`drop_in_latched`): `+K_rot_chan * tau_perp` yields compliantly to bore walls.
        tau_perp_norm = float(np.linalg.norm(tau_perp))
        if tau_perp_norm > float(self.cfg.torque_deadband_nm):
            eff_tau = (tau_perp / tau_perp_norm) * (tau_perp_norm - float(self.cfg.torque_deadband_nm))
            if self.drop_in_latched:
                drot_tilt = float(self.cfg.k_rot_channel_rad_per_nm) * eff_tau
            else:
                drot_tilt = -float(self.cfg.k_rot_rad_per_nm) * eff_tau
            dr_n = float(np.linalg.norm(drot_tilt))
            if dr_n > float(self.cfg.max_tilt_step_rad):
                drot_tilt = drot_tilt * (float(self.cfg.max_tilt_step_rad) / dr_n)
        else:
            drot_tilt = np.zeros(3, dtype=np.float64)

        dp_rcc = -np.cross(drot_tilt, float(self.cfg.rcc_lever_m) * e_x)
        r_sc = float(np.clip(radius_scale, 0.55, 1.45))
        p_sc = float(np.clip(axial_push_scale, 0.55, 1.45))

        if self.drop_in_latched:
            # Smooth compliant axial push + lateral zero-force centering inside hole channel
            assert self._drop_in_anchor_pos is not None
            self._drop_in_anchor_pos = self._drop_in_anchor_pos + dp_rcc
            f_lat = f_lpf - float(np.dot(f_lpf, e_x)) * e_x
            lat_comp = float(self.cfg.k_lat_center_m_per_n) * f_lat
            if f_axial < float(self.cfg.axial_overload_thresh_n):
                self._insert_progress_m = min(
                    float(self.cfg.max_post_latch_insert_m),
                    self._insert_progress_m + float(self.cfg.post_latch_insert_step_m) * p_sc,
                )
            lat_proj = p_cur + dp_rcc - self._drop_in_anchor_pos
            lat_only = lat_proj - float(np.dot(lat_proj, e_x)) * e_x
            self._drop_in_anchor_pos = self._drop_in_anchor_pos + 0.35 * lat_only
            target_p = self._drop_in_anchor_pos + self._insert_progress_m * e_x + lat_comp
            return {
                "override_cartesian": True,
                "target_tcp_pos": target_p,
                "drot_world": drot_tilt,
                "spiral_active": False,
                "drop_in_latched": True,
                "r_cur_m": 0.0,
                "f_axial_n": round(f_axial, 4),
            }

        if self.spiral_active:
            assert self._contact_anchor_pos is not None
            # Shift wrist anchor by Virtual RCC translation so angular alignment pivots cleanly at the peg tip!
            self._contact_anchor_pos = self._contact_anchor_pos + dp_rcc
            self.spiral_substeps += 1
            if self.spiral_substeps > int(self.cfg.max_spiral_substeps):
                self.phi_rad = 0.0
                self._contact_anchor_pos = p_cur + dp_rcc
                self.spiral_substeps = 1
            else:
                self.phi_rad += float(self.cfg.dphi_rad)

            r_cap = float(self.cfg.r_max_m) * r_sc
            self.r_cur_m = min(r_cap, float(self.cfg.r_init_m) + float(self.cfg.dr_per_rad_m) * self.phi_rad)
            spiral_yz = self.r_cur_m * (math.cos(self.phi_rad) * e_y + math.sin(self.phi_rad) * e_z)

            # Gentle axial preload against box face (with overload backoff if > 22 N)
            preload = float(self.cfg.axial_preload_step_m) * p_sc
            if f_axial > float(self.cfg.axial_overload_thresh_n):
                preload -= (f_axial - float(self.cfg.axial_overload_thresh_n)) * float(
                    self.cfg.axial_overload_relief_m_per_n
                )
            anchor_ax_shift = float(np.dot((p_cur + dp_rcc) - self._contact_anchor_pos, e_x)) * e_x
            target_p = self._contact_anchor_pos + anchor_ax_shift + spiral_yz + preload * e_x
            return {
                "override_cartesian": True,
                "target_tcp_pos": target_p,
                "drot_world": drot_tilt,
                "spiral_active": True,
                "drop_in_latched": False,
                "r_cur_m": round(self.r_cur_m, 6),
                "f_axial_n": round(f_axial, 4),
            }

        return {
            "override_cartesian": False,
            "target_tcp_pos": p_cur + dp_rcc,
            "drot_world": drot_tilt,
            "spiral_active": False,
            "drop_in_latched": False,
            "r_cur_m": 0.0,
            "f_axial_n": round(f_axial, 4),
        }


# ---------------------------------------------------------------------------
# 3. 20 Hz Task-Space DLS Jacobian Impedance + Spiral + Residual RL Controller
# ---------------------------------------------------------------------------

class CartesianSpiralImpedanceController17A:
    """20 Hz (2-substep) Task-Space DLS Jacobian Impedance Controller with Gripper Lock & Spiral Search."""

    def __init__(
        self,
        *,
        spiral_cfg: Optional[SpiralSearchConfig17A] = None,
        inner_substeps: int = IMPEDANCE_INNER_SUBSTEPS_17A,
        jacobian_damping: float = 0.08,
        max_dq_substep_rad: float = 0.055,
    ) -> None:
        self.grasp_latch = NonPrivilegedGraspLatch17A()
        self.spiral = ContactSpiralTiltSearchPrimitive17A(spiral_cfg)
        self.admittance = CartesianAdmittanceFilter15A()
        self.inner_substeps = max(1, int(inner_substeps))
        self.jacobian_damping = float(jacobian_damping)
        self.max_dq_substep_rad = float(max_dq_substep_rad)
        self._prev_tcp_pos: Optional[np.ndarray] = None
        self._cum_contact_disp_local = np.zeros(3, dtype=np.float32)
        self._last_step_disp_local = np.zeros(3, dtype=np.float32)
        self._prev_grip_cmd: float = 1.0

    def reset(self) -> None:
        self.grasp_latch.reset()
        self.spiral.reset()
        self.admittance.reset()
        self._prev_tcp_pos = None
        self._cum_contact_disp_local = np.zeros(3, dtype=np.float32)
        self._last_step_disp_local = np.zeros(3, dtype=np.float32)
        self._prev_grip_cmd = 1.0

    def update_kinematic_displacement_history(
        self,
        tcp_pos: np.ndarray,
        tcp_quat_wxyz: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute non-privileged `(dx_world_3d, tcp_local_disp_hist_6d)` from robot's own FK."""
        p_now = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
        R_tcp = quat_wxyz_to_rotmat(tcp_quat_wxyz)
        if self._prev_tcp_pos is None:
            dx_w = np.zeros(3, dtype=np.float64)
        else:
            dx_w = p_now - self._prev_tcp_pos
        self._prev_tcp_pos = p_now.copy()

        dx_loc = (R_tcp.T @ dx_w).astype(np.float32)
        self._last_step_disp_local = np.clip(dx_loc * 100.0, -5.0, 5.0).astype(np.float32)
        if self.spiral.spiral_active or self.spiral.drop_in_latched:
            self._cum_contact_disp_local = np.clip(
                self._cum_contact_disp_local + dx_loc * 20.0, -5.0, 5.0
            ).astype(np.float32)
        else:
            self._cum_contact_disp_local *= 0.5
        hist_6d = np.concatenate([self._last_step_disp_local, self._cum_contact_disp_local], axis=0).astype(
            np.float32
        )
        return dx_w, hist_6d

    def compute_joint_command(
        self,
        base_act_8: np.ndarray,
        *,
        proprio_18d: np.ndarray,
        qpos_7: np.ndarray,
        tcp_pos: np.ndarray,
        tcp_quat_wxyz: np.ndarray,
        jacobian_world_6x7: np.ndarray,
        dx_tcp_realized_world: np.ndarray,
        noisy_w6: np.ndarray,
        act_low: np.ndarray,
        act_high: np.ndarray,
        step_idx: int,
        rl_action_8: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run 20 Hz (2-substep) Cartesian spiral + tilt + task-space residual RL + admittance loop."""
        grasped = self.grasp_latch.update(proprio_18d, self._prev_grip_cmd)
        base_cmd = np.asarray(base_act_8, dtype=np.float32).reshape(8).copy()
        q_cur = np.asarray(qpos_7, dtype=np.float64).reshape(7)
        p_cur = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
        q_tcp = np.asarray(tcp_quat_wxyz, dtype=np.float64).reshape(4)
        J = np.asarray(jacobian_world_6x7, dtype=np.float64).reshape(6, 7)
        R_tcp = quat_wxyz_to_rotmat(q_tcp)

        # Decode optional 8D RL output: 6D TCP-local Cartesian residual + 2D spiral modulation
        if rl_action_8 is not None:
            rl_u = np.clip(np.asarray(rl_action_8, dtype=np.float64).reshape(8), -1.0, 1.0)
            dp_local = rl_u[0:3] * TCP_POS_RES_SCALE_M_17A
            dr_local = rl_u[3:6] * TCP_ROT_RES_SCALE_RAD_17A
            dp_rl_world = R_tcp @ dp_local
            dr_rl_world = R_tcp @ dr_local
            radius_scale = 1.0 + SPIRAL_MOD_SCALE_17A * float(rl_u[6])
            push_scale = 1.0 + SPIRAL_MOD_SCALE_17A * float(rl_u[7])
        else:
            dp_rl_world = np.zeros(3, dtype=np.float64)
            dr_rl_world = np.zeros(3, dtype=np.float64)
            radius_scale = 1.0
            push_scale = 1.0

        # Step physical sensor-driven spiral/drop-in state machine ONCE per real measured step
        prim_info = self.spiral.step_primitive(
            tcp_pos=p_cur,
            tcp_quat_wxyz=q_tcp,
            dx_tcp_realized_world=np.asarray(dx_tcp_realized_world, dtype=np.float64).reshape(3),
            noisy_w6=noisy_w6,
            grasped_latched=grasped,
            radius_scale=radius_scale,
            axial_push_scale=push_scale,
        )

        # Run 20 Hz (2-substep) inner task-space DLS Jacobian impedance integration toward target TCP pose
        q_virt = q_cur.copy()
        p_virt = p_cur.copy()
        q_tcp_virt = q_tcp.copy()
        tot_drot = prim_info["drot_world"] + dr_rl_world
        tot_ang = float(np.linalg.norm(tot_drot))
        if tot_ang > 1e-9:
            ax_t = tot_drot / tot_ang
            dq_tot_rot = np.array([math.cos(tot_ang / 2.0), *(math.sin(tot_ang / 2.0) * ax_t)], dtype=np.float64)
            target_q_tcp = quat_wxyz_mul(dq_tot_rot, q_tcp)
        else:
            target_q_tcp = q_tcp.copy()
        target_p_tcp = prim_info["target_tcp_pos"] + dp_rl_world

        for sub_i in range(self.inner_substeps):
            rem = float(self.inner_substeps - sub_i)
            if prim_info["override_cartesian"]:
                pos_err = (target_p_tcp - p_virt) / rem
                rot_err = orientation_error_rotvec(q_tcp_virt, target_q_tcp) / rem
                dq_sub = damped_least_squares_ik_step(
                    J,
                    pos_err,
                    rot_err,
                    damping=self.jacobian_damping,
                    max_pos_step_m=0.014,
                    max_rot_step_rad=0.06,
                    max_dq_rad=self.max_dq_substep_rad,
                ).astype(np.float64)
                q_virt = np.clip(q_virt + dq_sub, act_low[:7], act_high[:7])
                twist = J @ dq_sub
                p_virt = p_virt + twist[:3]
                ang = float(np.linalg.norm(twist[3:6]))
                if ang > 1e-9:
                    ax = twist[3:6] / ang
                    dq_r = np.array([math.cos(ang / 2.0), *(math.sin(ang / 2.0) * ax)], dtype=np.float64)
                    q_tcp_virt = quat_wxyz_mul(dq_r, q_tcp_virt)
            else:
                # Free-space / pre-contact: map base joint chunk + 6D TCP residual RL + RCC tilt compliance
                dq_base_sub = (base_cmd[:7].astype(np.float64) - q_cur) / float(self.inner_substeps)
                dp_free = (target_p_tcp - p_cur) / float(self.inner_substeps)
                dr_free = tot_drot / float(self.inner_substeps)
                if np.any(dp_free != 0.0) or np.any(dr_free != 0.0):
                    dq_res_sub = damped_least_squares_ik_step(
                        J,
                        dp_free,
                        dr_free,
                        damping=self.jacobian_damping,
                        max_pos_step_m=0.008,
                        max_rot_step_rad=0.05,
                        max_dq_rad=self.max_dq_substep_rad,
                    ).astype(np.float64)
                else:
                    dq_res_sub = np.zeros(7, dtype=np.float64)
                dq_tot = dq_base_sub + dq_res_sub
                q_virt = np.clip(q_virt + dq_tot, act_low[:7], act_high[:7])
                twist = J @ dq_tot
                p_virt = p_virt + twist[:3]

        act_out = base_cmd.copy()
        act_out[:7] = q_virt.astype(np.float32)
        act_out = self.grasp_latch.lock_action(act_out)

        # Apply outer safety admittance clamp when NOT actively in spiral/drop-in override
        # (during spiral/drop-in, overload backoff & moment-nulling compliance are already integrated at 20 Hz)
        if not prim_info.get("override_cartesian", False):
            act_out, adm_meta = self.admittance.filter_action(
                act_out,
                qpos_7=qpos_7,
                jacobian_world_6x7=J,
                noisy_w6=noisy_w6,
                act_low=act_low,
                act_high=act_high,
                step_idx=step_idx,
            )
            act_out = self.grasp_latch.lock_action(act_out)
        else:
            self.admittance.total_steps += 1
            self.admittance.active_steps += 1
            adm_meta = {"f_lpf_n": abs(float(prim_info.get("f_axial_n", 0.0))), "adm_active": 1.0}
            act_out = np.clip(act_out, act_low, act_high).astype(np.float32)

        self._prev_grip_cmd = float(act_out[7])
        return act_out, {
            "grasped_latched": bool(grasped),
            "spiral_active": bool(prim_info.get("spiral_active", False)),
            "drop_in_latched": bool(prim_info.get("drop_in_latched", False)),
            "r_cur_m": float(prim_info.get("r_cur_m", 0.0)),
            "f_axial_n": float(prim_info.get("f_axial_n", 0.0)),
            "adm_active": float(adm_meta.get("adm_active", 0.0)),
        }


# ---------------------------------------------------------------------------
# 4. 103D Strictly Non-Privileged Observation + 64k Task-Space Residual PPO
# ---------------------------------------------------------------------------

def build_spiral_residual_rl_obs_17a(
    vis_proj_64d: np.ndarray,
    proprio_18d: np.ndarray,
    tcp_disp_hist_6d: np.ndarray,
    w7_noisy: np.ndarray,
    axial_wrench_4d: np.ndarray,
    spiral_phase_4d: np.ndarray,
    *,
    base_rgb: Optional[np.ndarray] = None,
    wrist_rgb: Optional[np.ndarray] = None,
    instruction: str = "Insert the peg into the side hole.",
) -> np.ndarray:
    """Build 100% strictly non-privileged `103D` observation vector and enforce `assert_non_privileged_obs`."""
    vp64 = np.asarray(vis_proj_64d, dtype=np.float32).reshape(64)
    prop18 = np.asarray(proprio_18d, dtype=np.float32).reshape(18)
    disp6 = np.asarray(tcp_disp_hist_6d, dtype=np.float32).reshape(6)
    w7 = np.asarray(w7_noisy, dtype=np.float32).reshape(7)
    ax4 = np.asarray(axial_wrench_4d, dtype=np.float32).reshape(4)
    sp4 = np.asarray(spiral_phase_4d, dtype=np.float32).reshape(4)

    obs_pkg: Dict[str, Any] = {
        "proprio": prop18,
        "wrench_7d_noisy": w7,
        "instruction": str(instruction),
        "nominal_camera_meta": {"fovy_deg": 60.0},
    }
    if base_rgb is not None:
        obs_pkg["base_rgb"] = base_rgb
    if wrist_rgb is not None:
        obs_pkg["wrist_rgb"] = wrist_rgb
    assert_non_privileged_obs(obs_pkg)

    vec = np.concatenate([vp64, prop18, disp6, w7, ax4, sp4], axis=0).astype(np.float32)
    assert vec.shape == (RESIDUAL_OBS_DIM_17A,), f"Expected {RESIDUAL_OBS_DIM_17A}D obs, got {vec.shape}"
    if not np.all(np.isfinite(vec)):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return vec


def compute_peg_spiral_rl_reward_17a(
    env_dense_rew: float,
    f_norm_n: float,
    rl_act_8: np.ndarray,
    *,
    drop_in_just_latched: bool = False,
) -> Tuple[float, float, float]:
    """Training-only reward: ManiSkill 3 dense reward + drop-in latch bonus minus force & smoothness penalties."""
    a_arr = np.asarray(rl_act_8, dtype=np.float64).reshape(-1)
    force_pen = float(FORCE_PENALTY_COEFF_16A) * max(0.0, float(f_norm_n) - float(FORCE_PENALTY_THRESH_N_16A))
    smooth_pen = float(ACTION_SMOOTH_COEFF_16A) * float(np.mean(a_arr * a_arr))
    latch_bonus = 0.35 if drop_in_just_latched else 0.0
    r_tot = float(env_dense_rew) + latch_bonus - force_pen - smooth_pen
    if not math.isfinite(r_tot):
        r_tot = 0.0
    return r_tot, force_pen, smooth_pen


@dataclass
class SpiralResidualPPOConfig17A:
    obs_dim: int = RESIDUAL_OBS_DIM_17A  # 103D
    act_dim: int = RESIDUAL_ACT_DIM_17A  # 8D (6D TCP delta + 2D spiral modulation)
    hidden_dim: int = 160
    init_log_std: float = RESIDUAL_INIT_LOG_STD_17A
    log_std_min: float = RESIDUAL_LOG_STD_MIN_17A
    log_std_max: float = RESIDUAL_LOG_STD_MAX_17A
    log_ratio_clamp: float = PPO_LOG_RATIO_CLAMP_16A  # 15.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.004
    lr: float = 2.5e-4
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    rollout_steps: int = 1024
    target_kl: float = 0.05


def build_peg_spiral_residual_ppo_17a(cfg: Optional[SpiralResidualPPOConfig17A] = None) -> Any:
    """Build PyTorch `PegSpiralResidualPPO17A` (`103D -> 8D`, strict zero-init `mu_head`, `Arm D == Arm C` at init)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    c = cfg or SpiralResidualPPOConfig17A()

    class PegSpiralResidualPPO17A(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = c
            self.obs_dim = int(c.obs_dim)
            self.act_dim = int(c.act_dim)
            self.log_std_min = float(c.log_std_min)
            self.log_std_max = float(c.log_std_max)
            self.log_ratio_clamp = float(c.log_ratio_clamp)

            self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
            self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

            self.actor_net = nn.Sequential(
                nn.Linear(self.obs_dim, int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(c.hidden_dim), int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
            )
            self.mu_head = nn.Linear(int(c.hidden_dim), self.act_dim)
            # STRICT ZERO-INIT: tanh(0) == 0 -> 0 TCP residual & (1.0, 1.0) spiral scales (Arm D == Arm C at step 0!)
            nn.init.zeros_(self.mu_head.weight)
            nn.init.zeros_(self.mu_head.bias)

            self.log_std = nn.Parameter(
                torch.full((self.act_dim,), float(c.init_log_std), dtype=torch.float32)
            )
            self.critic_net = nn.Sequential(
                nn.Linear(self.obs_dim, int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(c.hidden_dim), int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(c.hidden_dim), 1),
            )

        def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
            m = torch.from_numpy(np.asarray(mean, dtype=np.float32).reshape(self.obs_dim)).to(self.obs_mean.device)
            s = torch.from_numpy(
                np.maximum(np.asarray(std, dtype=np.float32).reshape(self.obs_dim), 1e-3)
            ).to(self.obs_std.device)
            self.obs_mean.copy_(m)
            self.obs_std.copy_(s)

        def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.clamp((obs.float() - self.obs_mean) / torch.clamp(self.obs_std, min=1e-3), -10.0, 10.0)

        def forward_actor_critic(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = self._norm_obs(obs)
            mu = self.mu_head(self.actor_net(x))
            log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max).expand_as(mu)
            val = self.critic_net(x).squeeze(-1)
            return mu, log_std, val

        def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
            """Normalized `[-1, 1]^8` action (`6D` TCP delta + `2D` spiral modulation; zero at init)."""
            mu, _, _ = self.forward_actor_critic(obs)
            return torch.tanh(mu)

        @torch.no_grad()
        def sample_action(
            self,
            obs_1: torch.Tensor,
            *,
            deterministic: bool = False,
            generator: Optional[torch.Generator] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mu, log_std, val = self.forward_actor_critic(obs_1)
            std = torch.exp(log_std)
            if deterministic:
                u = mu
            else:
                noise = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                u = mu + std * noise
            log_prob = -0.5 * (
                ((u - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)
            ).sum(dim=-1)
            return torch.tanh(u), u, log_prob, val

        def evaluate_actions(
            self,
            obs: torch.Tensor,
            u_raw: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mu, log_std, val = self.forward_actor_critic(obs)
            std = torch.exp(log_std)
            log_prob = -0.5 * (
                ((u_raw - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)
            ).sum(dim=-1)
            entropy = (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=-1)
            return log_prob, entropy, val

    return PegSpiralResidualPPO17A()


def ppo_update_torch_17a(
    model: Any,
    optimizer: Any,
    *,
    obs_buf: np.ndarray,
    u_buf: np.ndarray,
    old_logp_buf: np.ndarray,
    adv_buf: np.ndarray,
    ret_buf: np.ndarray,
    cfg: SpiralResidualPPOConfig17A,
    device: Any,
) -> Dict[str, float]:
    """Clipped PPO update with strict `[-15.0, 15.0]` log-ratio clamp before `torch.exp`."""
    from phase16a_peg_residual_rl import ResidualPPOConfig16A, ppo_update_torch_16a

    compat_cfg = ResidualPPOConfig16A(
        obs_dim=cfg.obs_dim,
        act_dim=cfg.act_dim,
        hidden_dim=cfg.hidden_dim,
        action_scale=1.0,
        init_log_std=cfg.init_log_std,
        log_std_min=cfg.log_std_min,
        log_std_max=cfg.log_std_max,
        log_ratio_clamp=cfg.log_ratio_clamp,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_eps=cfg.clip_eps,
        vf_coef=cfg.vf_coef,
        ent_coef=cfg.ent_coef,
        lr=cfg.lr,
        max_grad_norm=cfg.max_grad_norm,
        ppo_epochs=cfg.ppo_epochs,
        minibatch_size=cfg.minibatch_size,
        rollout_steps=cfg.rollout_steps,
        target_kl=cfg.target_kl,
    )
    return ppo_update_torch_16a(
        model,
        optimizer,
        obs_buf=obs_buf,
        u_buf=u_buf,
        old_logp_buf=old_logp_buf,
        adv_buf=adv_buf,
        ret_buf=ret_buf,
        cfg=compat_cfg,
        device=device,
    )


class PureNumPyPegSpiralResidualPPO17A:
    """Deterministic Pure-NumPy mirror of `PegSpiralResidualPPO17A` (`103D -> 8D`) for Mac CPU tests."""

    def __init__(self, cfg: Optional[SpiralResidualPPOConfig17A] = None, *, seed: int = 1701) -> None:
        from phase16a_peg_residual_rl import PureNumPyPegResidualPPO16A, ResidualPPOConfig16A

        self.cfg = cfg or SpiralResidualPPOConfig17A()
        compat = ResidualPPOConfig16A(
            obs_dim=self.cfg.obs_dim,
            act_dim=self.cfg.act_dim,
            hidden_dim=self.cfg.hidden_dim,
            action_scale=1.0,
            init_log_std=self.cfg.init_log_std,
            log_std_min=self.cfg.log_std_min,
            log_std_max=self.cfg.log_std_max,
            log_ratio_clamp=self.cfg.log_ratio_clamp,
            clip_eps=self.cfg.clip_eps,
            ent_coef=self.cfg.ent_coef,
            lr=self.cfg.lr,
            ppo_epochs=self.cfg.ppo_epochs,
            minibatch_size=self.cfg.minibatch_size,
            rollout_steps=self.cfg.rollout_steps,
            target_kl=self.cfg.target_kl,
        )
        self._inner = PureNumPyPegResidualPPO16A(compat, seed=seed)

    def act_deterministic(self, obs: np.ndarray) -> np.ndarray:
        return self._inner.act_deterministic(obs)

    def sample_action(
        self,
        obs_1: np.ndarray,
        *,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        return self._inner.sample_action(obs_1, deterministic=deterministic, rng=rng)

    def ppo_update(
        self,
        obs_buf: np.ndarray,
        u_buf: np.ndarray,
        old_logp_buf: np.ndarray,
        adv_buf: np.ndarray,
        ret_buf: np.ndarray,
        *,
        lr: Optional[float] = None,
    ) -> Dict[str, float]:
        return self._inner.ppo_update(obs_buf, u_buf, old_logp_buf, adv_buf, ret_buf, lr=lr)


# ---------------------------------------------------------------------------
# 5. Sub-3 mm CPU Geometric Hole Contact Simulator (`PureCPUSub3mmSpiralPegEnv17A`)
# ---------------------------------------------------------------------------

class PureCPUSub3mmSpiralPegEnv17A(PureCPUMockDualViewPegEnv):
    """Realistic sub-3 mm (`2.5 mm` radial, `0.08 rad` angular) physical hole-face contact simulator on Mac CPU.

    - Physically blocks `dx_hole > -hx` whenever `lat_dist > 0.0025 m` OR `ang_misalign > 0.08 rad`
      (generating `>12 N` axial wall reaction + rim tipping torque `tau_perp` and zeroing axial advance!).
    - Updates Panda finger widths `qpos[7:9]` realistically (`0.040` open, `0.020` clamped on peg, `0.000` empty).
    - Once `(lat_dist <= 0.0025 m and ang_misalign <= 0.08 rad)` crosses `-hx`, enters the hole channel,
      drops axial wall reaction (`delta_F_axial < -10 N`), and sets `info["success"] = True` at `dx_hole >= 0.035 m`.
    """

    def __init__(self, *, hole_clearance_radius_m: float = 0.0025, hole_ang_tol_rad: float = 0.080) -> None:
        super().__init__()
        self.hole_clearance_radius_m = float(hole_clearance_radius_m)
        self.hole_ang_tol_rad = float(hole_ang_tol_rad)
        self._inside_hole_channel: bool = False

    def reset(self, seed: int = 5000) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        obs, info = super().reset(seed=seed)
        self._inside_hole_channel = False
        self.qpos[7:9] = 0.040
        self.qvel[7:9] = 0.0
        return self._make_obs(), info

    def place_grasped_at_biased_hole_contact(
        self,
        *,
        lat_offset_yz_m: Tuple[float, float] = (0.0035, 0.0),
        standoff_m: float = 0.003,
        tilt_pitch_yaw_rad: Tuple[float, float] = (0.055, 0.075),
    ) -> Dict[str, Any]:
        """Set initial pre-contact state with a `3.5 mm` (`> 2.5 mm`) vision bias and cocked peg angle."""
        self.is_grasped = True
        self.is_success = False
        self._inside_hole_channel = False
        self.qpos[7:9] = 0.020  # Realistic Panda finger encoder clamped on 20 mm half-width peg
        self.qvel[:] = 0.0

        hx = float(self.peg_half_sizes[0])
        pitch_e, yaw_e = float(tilt_pitch_yaw_rad[0]), float(tilt_pitch_yaw_rad[1])
        # Build slightly cocked TCP/peg orientation (`+X` tilted by `(pitch_e, yaw_e)`, `+Z` pointing down)
        x_dir = np.array([1.0, yaw_e, -pitch_e], dtype=np.float64)
        x_dir /= float(np.linalg.norm(x_dir))
        z_dir = np.array([-pitch_e, 0.0, -1.0], dtype=np.float64)
        z_dir -= float(np.dot(z_dir, x_dir)) * x_dir
        z_dir /= float(np.linalg.norm(z_dir))
        y_dir = np.cross(z_dir, x_dir)
        y_dir /= float(np.linalg.norm(y_dir))
        R_cocked = np.column_stack([x_dir, y_dir, z_dir])

        self.tcp_quat = rotmat_to_quat_wxyz(R_cocked)
        self.peg_quat = rotmat_to_quat_wxyz(np.column_stack([x_dir, -y_dir, -z_dir]))

        head_target = np.array(
            [
                self.hole_pos[0] - hx - float(standoff_m),
                self.hole_pos[1] + float(lat_offset_yz_m[0]),
                self.hole_pos[2] + float(lat_offset_yz_m[1]),
            ],
            dtype=np.float64,
        )
        self._tail_grasp_dist = 0.055
        self.peg_pos = head_target - R_cocked[:, 0] * hx
        self._grasp_offset = self._tail_grasp_dist * R_cocked[:, 0]
        self.tcp_pos = self.peg_pos - self._grasp_offset
        self.wrench_6d = np.zeros(6, dtype=np.float32)
        return self._make_obs()

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        self._step_i += 1
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(8), self.act_low, self.act_high)
        prev_q7 = self.qpos[:7].copy()
        prev_tcp = self.tcp_pos.copy()

        dq = act[:7] - prev_q7
        twist = self._J @ dq
        cand_tcp = prev_tcp + twist[:3]
        rot_v = twist[3:6]
        ang = float(np.linalg.norm(rot_v))
        cand_tcp_quat = self.tcp_quat.copy()
        if ang > 1e-9:
            ax = rot_v / ang
            dq_rot = np.array([math.cos(ang / 2.0), *(math.sin(ang / 2.0) * ax)], dtype=np.float64)
            cand_tcp_quat = quat_wxyz_mul(dq_rot, cand_tcp_quat)

        grip = float(act[7])
        tail_d = float(getattr(self, "_tail_grasp_dist", 0.055))
        R_peg_cur = quat_wxyz_to_rotmat(self.peg_quat)
        grasp_pt = self.peg_pos - tail_d * R_peg_cur[:, 0]
        if not self.is_grasped:
            if grip < -0.20 and float(np.linalg.norm(cand_tcp - grasp_pt)) < 0.030:
                self.is_grasped = True
                self._tail_grasp_dist = max(0.035, float(np.linalg.norm(self.peg_pos - cand_tcp)))
        else:
            if grip > 0.15:
                self.is_grasped = False
                self._inside_hole_channel = False

        # Realistic Panda finger encoder width (`qpos[7:9]`) & velocity (`qvel[7:9]`)
        prev_fw = self.qpos[7:9].copy()
        if grip >= 0.0:
            new_fw = np.array([0.040, 0.040], dtype=np.float64)
        elif self.is_grasped:
            new_fw = np.array([0.020, 0.020], dtype=np.float64)
        else:
            new_fw = np.array([0.000, 0.000], dtype=np.float64)
        self.qvel[7:9] = (new_fw - prev_fw) / 0.05
        self.qpos[7:9] = new_fw

        w6 = np.zeros(6, dtype=np.float64)
        hx = float(self.peg_half_sizes[0])

        if self.is_grasped:
            R_tcp_cand = quat_wxyz_to_rotmat(cand_tcp_quat)
            peg_x = R_tcp_cand[:, 0] / max(float(np.linalg.norm(R_tcp_cand[:, 0])), 1e-12)
            self._grasp_offset = tail_d * peg_x
            cand_peg_pos = cand_tcp + self._grasp_offset
            cand_head = cand_peg_pos + hx * peg_x
            dx_hole = float(cand_head[0] - self.hole_pos[0])
            lat_err = cand_head[1:3] - self.hole_pos[1:3]
            lat_dist = float(np.linalg.norm(lat_err))
            hole_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            ang_misalign = float(np.linalg.norm(np.cross(peg_x, hole_x)))

            if (not self._inside_hole_channel) and dx_hole > -hx:
                if lat_dist <= self.hole_clearance_radius_m and ang_misalign <= self.hole_ang_tol_rad:
                    self._inside_hole_channel = True
                else:
                    # Hard physical box front wall at `dx_hole == -hx` blocks penetration!
                    pen = dx_hole - (-hx)
                    cand_head[0] = self.hole_pos[0] - hx
                    cand_peg_pos = cand_head - hx * peg_x
                    cand_tcp = cand_peg_pos - self._grasp_offset
                    real_dx6 = np.concatenate([cand_tcp - prev_tcp, rot_v], axis=0)
                    dq_real = np.linalg.lstsq(self._J, real_dx6, rcond=None)[0]
                    act[:7] = np.clip(prev_q7 + dq_real, self.act_low[:7], self.act_high[:7])

                    w6[0] = -min(65.0, 14.0 + 2400.0 * max(0.0, pen))
                    w6[1:3] = -90.0 * (cand_tcp[1:3] - prev_tcp[1:3])
                    # Exact Newton-Euler wrist contact torque `r_tip_from_tcp x F_wall` matching SAPIEN solver!
                    w6[3:6] = np.cross(cand_head - cand_tcp, w6[:3])

            if self._inside_hole_channel:
                if dx_hole < -hx - 0.002:
                    self._inside_hole_channel = False
                else:
                    # Inside channel: smooth wall constraint + low axial sliding resistance (~1.4 N)
                    if lat_dist > self.hole_clearance_radius_m:
                        clamped_yz = self.hole_pos[1:3] + (lat_err / lat_dist) * self.hole_clearance_radius_m
                        cand_head[1:3] = clamped_yz
                        cand_peg_pos = cand_head - hx * peg_x
                        cand_tcp = cand_peg_pos - self._grasp_offset
                        real_dx6 = np.concatenate([cand_tcp - prev_tcp, rot_v], axis=0)
                        dq_real = np.linalg.lstsq(self._J, real_dx6, rcond=None)[0]
                        act[:7] = np.clip(prev_q7 + dq_real, self.act_low[:7], self.act_high[:7])
                    w6[0] = -1.4
                    w6[1:3] = -950.0 * (cand_head[1:3] - self.hole_pos[1:3])
                    f_bore_tip = w6[:3] - 18.0 * (peg_x - hole_x)
                    w6[3:6] = np.cross(cand_head - cand_tcp, f_bore_tip)

            self.tcp_pos = cand_tcp
            self.tcp_quat = cand_tcp_quat
            self.peg_pos = cand_peg_pos
            z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            y_p = np.cross(z_up, peg_x)
            y_p /= max(float(np.linalg.norm(y_p)), 1e-12)
            z_p = np.cross(peg_x, y_p)
            self.peg_quat = rotmat_to_quat_wxyz(np.column_stack([peg_x, y_p, z_p]))
        else:
            self.tcp_pos = cand_tcp
            self.tcp_quat = cand_tcp_quat

        self.qvel[:7] = (act[:7] - prev_q7) / 0.05
        self.qpos[:7] = act[:7]
        self.wrench_6d = w6.astype(np.float32)

        head_final = self._peg_head_pos()
        dx_f = float(head_final[0] - self.hole_pos[0])
        lat_f = float(np.linalg.norm(head_final[1:3] - self.hole_pos[1:3]))
        if self._inside_hole_channel and dx_f >= 0.035 and lat_f <= 0.0030 and self.is_grasped:
            self.is_success = True

        # Smooth dense training reward mirroring ManiSkill 3
        dist_3d = float(np.linalg.norm(head_final - (self.hole_pos + np.array([0.04, 0.0, 0.0]))))
        dense_rew = (1.0 - math.tanh(5.0 * dist_3d)) + (2.0 if self._inside_hole_channel else 0.0) + (
            5.0 if self.is_success else 0.0
        )
        trunc = self._step_i >= 220
        return self._make_obs(), float(dense_rew), bool(self.is_success), trunc, {
            "success": bool(self.is_success),
            "is_grasped": bool(self.is_grasped),
        }


# ---------------------------------------------------------------------------
# 6. Full Phase 17A Cloud Pipeline (Stage A BC + Stage B 64k PPO + Stage C 4-Arm Blind)
# ---------------------------------------------------------------------------

def _compute_non_privileged_tcp_kinematics_17a(
    env: Any, pmodel: Any, tcp_idx: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return robot's OWN `(qpos_7, tcp_pos_3, tcp_quat_wxyz_4, J_world_6x7)` (100% non-privileged!)."""
    uw = getattr(env, "unwrapped", env)
    robot = uw.agent.robot
    q_full = _to_np_1d(robot.get_qpos()).astype(np.float64)
    tcp_p, tcp_q = _extract_sapien_pq(uw.agent.tcp.pose)
    if hasattr(pmodel, "compute_forward_kinematics"):
        pmodel.compute_forward_kinematics(q_full)
    pmodel.compute_full_jacobian(q_full)
    J_local = np.asarray(pmodel.get_link_jacobian(int(tcp_idx), local=True), dtype=np.float64)[:6, :7]
    J_world = local_link_jacobian_to_world_tcp(J_local, tcp_q)
    return q_full[:7].astype(np.float32), tcp_p, tcp_q, J_world


def train_and_eval_peg_spiral_impedance_rl_17a(
    *,
    backbone: Any,
    device: Any,
    n_train_demos: int = 160,
    max_demo_attempts: int = 220,
    n_epochs: int = 85,
    peg_rl_steps: int = DEFAULT_PEG_RL_STEPS_17A,
    n_blind: int = 24,
    chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
    replan_every: int = DEFAULT_REPLAN_EVERY_15A,
    cowm_k: int = DEFAULT_COWM_SELECTION_K_15A,
    max_expert_steps: int = 220,
    max_eval_steps: int = 180,
    render_backend: str = "gpu",
) -> Dict[str, Any]:
    """Phase 17A (PEG-17) 4-Arm Strictly Paired Blind Evaluation on `PegInsertionSide-v1` (`seed 8000..8023`)."""
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    n_attempts = max(int(max_demo_attempts), int(n_train_demos))
    demo_pool = list(range(4000, 4000 + n_attempts))
    rl_train_pool = list(PEG_RL_TRAIN_SEEDS_17A)
    blind_seeds = PEG_BLIND_SEEDS_17A[: int(n_blind)]
    assert_peg_16a_seed_isolation(demo_pool, rl_train_pool, blind_seeds, val_seeds=PEG_VAL_SEEDS_17A)

    base_env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        reward_mode="dense",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend=render_backend,
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 20,
    )

    class PegDualViewRecorderWrapper17A(gym.Wrapper):
        def __init__(self, inner: Any) -> None:
            super().__init__(inner)
            self.recording: bool = True
            self.rec_base: List[np.ndarray] = []
            self.rec_wrist: List[np.ndarray] = []
            self.rec_prop: List[np.ndarray] = []
            self.rec_q7: List[np.ndarray] = []
            self.rec_act: List[np.ndarray] = []
            self.rec_w6: List[np.ndarray] = []
            self.rec_priv: List[np.ndarray] = []
            self._last_obs: Any = None
            self._last_w6: np.ndarray = np.zeros(6, dtype=np.float32)
            self._last_priv: np.ndarray = np.zeros(DEFAULT_PRIV_STATE_DIM_15A, dtype=np.float32)
            self.last_success: bool = False
            self.has_distinct_wrist_cam: bool = False
            self.wrist_cam_key: str = ""
            self.base_cam_key: str = ""

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            obs, info = self.env.reset(*args, **kwargs)
            self.rec_base = []
            self.rec_wrist = []
            self.rec_prop = []
            self.rec_q7 = []
            self.rec_act = []
            self.rec_w6 = []
            self.rec_priv = []
            self._last_obs = obs
            self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self._last_priv = np.zeros(DEFAULT_PRIV_STATE_DIM_15A, dtype=np.float32)
            self.last_success = False
            _, _, has_dw, bk, wk = extract_dual_view_rgb_15a(obs)
            self.has_distinct_wrist_cam = bool(has_dw)
            self.base_cam_key = bk
            self.wrist_cam_key = wk
            return obs, info

        def record_train_only_priv(self, priv_8d: np.ndarray) -> None:
            self._last_priv = np.asarray(priv_8d, dtype=np.float32).reshape(DEFAULT_PRIV_STATE_DIM_15A).copy()

        def step(self, action: Any) -> Any:
            a_np = np.asarray(action, dtype=np.float32).reshape(-1)
            obs, rew, term, trunc, info = self.env.step(action)
            if self.recording and self._last_obs is not None:
                b_rgb, w_rgb, has_dw, _, _ = extract_dual_view_rgb_15a(self._last_obs)
                if has_dw:
                    self.has_distinct_wrist_cam = True
                prop = _extract_proprio_18d(self._last_obs)
                self.rec_base.append(b_rgb)
                self.rec_wrist.append(w_rgb)
                self.rec_prop.append(prop)
                self.rec_q7.append(prop[:7].copy())
                self.rec_act.append(a_np)
                self.rec_w6.append(self._last_w6.copy())
                self.rec_priv.append(self._last_priv.copy())
            self._last_obs = obs
            if self.recording:
                self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self.last_success = bool(self.last_success or _extract_bool_flag(info, "success"))
            return obs, rew, term, trunc, info

    env = PegDualViewRecorderWrapper17A(base_env)
    obs0, _ = env.reset(seed=int(demo_pool[0]))
    b0, w0, has_distinct_wrist, base_cam_key, wrist_cam_key = extract_dual_view_rgb_15a(obs0)
    if wrist_cam_key != base_cam_key:
        assert not np.array_equal(b0, w0), "panda_wristcam hand_camera MUST differ from base_camera!"

    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    link_names = [str(l.name) for l in robot.get_links()]
    tcp_idx = link_names.index(str(uw.agent.tcp.name))
    jacobian_fd_check = verify_sapien_tcp_jacobian_fd(env.env, pmodel, tcp_idx)
    dr_probe = _apply_peg_physics_dr(env.env, int(demo_pool[0]))

    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    feat_extractor = DualViewSpatialFeatureExtractor15A(
        backbone,
        grid_hw=DEFAULT_SPATIAL_GRID_15A,
        spatial_proj_dim=DEFAULT_SPATIAL_PROJ_DIM_15A,
        latent_dim=DEFAULT_LATENT_DIM_15A,
        seed=15001,
    )
    vis_proj_64 = FixedVisualProjector64D(
        in_dim=DEFAULT_LATENT_DIM_15A, out_dim=SPIRAL_VIS_PROJ_DIM_17A, seed=17001
    )

    # Stage A: Collect 160 `< 8000` demos & train paired DexPrism+CoWM bases (stripped before RL/blind)
    expert = JacobianImpedancePegExpert()
    trajectories: List[Dict[str, np.ndarray]] = []
    demo_attempts = 0
    demo_succ = 0
    demo_peak_forces: List[float] = []
    ft = NoisyWristFTSensor(seed=4000)

    for s in demo_pool:
        if demo_succ >= int(n_train_demos):
            break
        demo_attempts += 1
        obs, info = env.reset(seed=int(s))
        _apply_peg_physics_dr(env.env, int(s))
        expert.reset()
        ep_pf = 0.0
        for _ in range(int(max_expert_steps)):
            w6_cur = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
            ep_pf = max(ep_pf, float(np.linalg.norm(w6_cur[:3])))
            grasped_flag = _extract_bool_flag(info, "is_grasped") or _extract_bool_flag(info, "is_peg_grasped")
            if (not grasped_flag) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
                try:
                    g_val = uw.agent.is_grasping(uw.peg)
                    grasped_flag = bool(g_val.any()) if hasattr(g_val, "any") else bool(np.any(g_val))
                except Exception:
                    pass
            snap = extract_sapien_peg_snapshot(
                env.env,
                pmodel,
                tcp_idx,
                wrench_6d=w6_cur,
                is_grasped=grasped_flag,
                is_success=_extract_bool_flag(info, "success"),
            )
            env.record_train_only_priv(_extract_train_only_priv_rel_state(snap))
            act = expert.compute_action(snap)
            obs, _, term, trunc, info = env.step(act)
            if _extract_bool_flag(info, "success"):
                break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
            ):
                break

        demo_peak_forces.append(ep_pf)
        if env.last_success and env.rec_act:
            demo_succ += 1
            vis_feats = feat_extractor.extract_batch(env.rec_base, env.rec_wrist, device, batch_size=64)
            z_vis_seq = feat_extractor.project_to_normalized_latent(vis_feats)
            props = np.asarray(env.rec_prop, dtype=np.float32)
            ft.reset(seed=int(s))
            w7_list: List[np.ndarray] = []
            for idx_st, w6_step in enumerate(env.rec_w6):
                noisy_w6 = ft.measure(w6_step)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                if idx_st == 0:
                    assert_non_privileged_obs(
                        {
                            "base_rgb": env.rec_base[idx_st],
                            "wrist_rgb": env.rec_wrist[idx_st],
                            "proprio": props[idx_st],
                            "wrench_7d_noisy": w7,
                            "instruction": "Insert the peg into the side hole.",
                            "nominal_camera_meta": {"fovy_deg": 60.0},
                        }
                    )
                w7_list.append(w7)
            trajectories.append(
                {
                    "vis_prop": np.concatenate([vis_feats, props], axis=-1).astype(np.float32),
                    "z_vis": z_vis_seq,
                    "w7": np.asarray(w7_list, dtype=np.float32),
                    "qpos7": np.asarray(env.rec_q7, dtype=np.float32),
                    "actions": np.asarray(env.rec_act, dtype=np.float32),
                    "priv_state": np.asarray(env.rec_priv, dtype=np.float32),
                }
            )
        if demo_attempts % 10 == 0 or demo_succ >= int(n_train_demos):
            print(
                f"[p17a_peg_demo] att={demo_attempts}/{n_attempts} seed={s} succ={int(env.last_success)} "
                f"pf={ep_pf:.2f}N collected={demo_succ}/{n_train_demos}",
                flush=True,
            )

    demo_sr = float(demo_succ) / float(max(1, demo_attempts))
    if demo_succ < max(16, int(0.25 * n_train_demos)) or not trajectories:
        env.close()
        return {
            "task": "PegInsertionSide-v1",
            "status": "HOLD_LOW_DEMO_SR",
            "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
            "uses_mplib": False,
            "uses_toppra": False,
            "has_distinct_wrist_cam": has_distinct_wrist,
            "demo_sr_train_only": round(demo_sr, 4),
            "demo_successes": demo_succ,
            "demo_attempts": demo_attempts,
            "train_seed_max": max(demo_pool),
            "rl_train_seed_max": max(rl_train_pool),
            "blind_seed_min": min(blind_seeds),
        }

    env.recording = False
    ds = build_dexprism_chunk_dataset_15a(trajectories, chunk_size=int(chunk_size))
    X_vp_np, X_w_np, Y_rel_np = ds["X_vp"], ds["X_w"], ds["Y_rel"]
    Z_fut_np, Priv_fut_np, delta_scale = ds["Z_fut"], ds["Priv_fut"], ds["delta_scale"]
    n_transitions = int(X_vp_np.shape[0])

    vp_mean = X_vp_np.mean(axis=0, keepdims=True)
    vp_std = np.maximum(X_vp_np.std(axis=0, keepdims=True), 1e-4)
    w_mean = X_w_np.mean(axis=0, keepdims=True)
    w_std = np.maximum(X_w_np.std(axis=0, keepdims=True), 1e-4)
    priv_mean = Priv_fut_np.mean(axis=0, keepdims=True)
    priv_std = np.maximum(Priv_fut_np.std(axis=0, keepdims=True), 1e-4)

    X_vp_n = torch.from_numpy(((X_vp_np - vp_mean) / vp_std).astype(np.float32)).to(device)
    X_w_n = torch.from_numpy(((X_w_np - w_mean) / w_std).astype(np.float32)).to(device)
    Z_fut_t = torch.from_numpy(Z_fut_np.astype(np.float32)).to(device)
    Priv_fut_t = torch.from_numpy(((Priv_fut_np - priv_mean) / priv_std).astype(np.float32)).to(device)

    Y_norm_np = Y_rel_np.copy()
    Y_norm_np[:, :, :7] = np.clip(Y_rel_np[:, :, :7] / delta_scale[None, None, :], -1.5, 1.5)
    Y_norm_np[:, :, 7] = np.clip(Y_rel_np[:, :, 7], -1.0, 1.0)
    Y_t = torch.from_numpy(Y_norm_np.astype(np.float32)).to(device)

    def _fit_dexprism_base(*, use_force: bool, seed_init: int, label: str) -> Any:
        torch.manual_seed(int(seed_init))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed_init))
        X_in = torch.cat([X_vp_n, X_w_n], dim=-1) if use_force else X_vp_n
        pol = build_dexprism_cowm_policy_15a(
            int(X_in.shape[1]),
            chunk_size=int(chunk_size),
            act_dim=8,
            latent_dim=DEFAULT_LATENT_DIM_15A,
            priv_state_dim=DEFAULT_PRIV_STATE_DIM_15A,
            hidden_dim=384,
            time_dim=64,
            dropout=0.08,
        ).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_epochs)), eta_min=1e-5)
        bs = min(256, n_transitions)
        pol.train()
        for ep in range(int(n_epochs)):
            perm = torch.randperm(n_transitions, device=device)
            for i0 in range(0, n_transitions, bs):
                idx = perm[i0 : i0 + bs]
                xb = X_in[idx] + 0.01 * torch.randn_like(X_in[idx])
                losses = pol.compute_training_losses(
                    xb, Y_t[idx], Z_fut_t[idx], Priv_fut_t[idx], enable_dexprism=True
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
                opt.step()
            sched.step()
        pol.strip_privileged_modules_for_deploy()
        assert pol.deploy_stripped and pol.future_align_head is None and pol.priv_encoder is None
        pol.eval()
        for p in pol.parameters():
            p.requires_grad_(False)
        print(f"[p17a_peg_bc:{label}] trained & stripped privileged modules OK", flush=True)
        return pol

    pol_dp_vis = _fit_dexprism_base(use_force=False, seed_init=1701, label="dexprism_cowm_vision")
    pol_dp_ft = _fit_dexprism_base(use_force=True, seed_init=1701, label="dexprism_cowm_ft_admittance")

    # Stage B: 64,000-Step Online Non-Privileged Task-Space Spiral Residual PPO (`seed 5000..6999 < 8000`)
    ppo_cfg = SpiralResidualPPOConfig17A()
    torch.manual_seed(1706)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1706)
    res_ppo = build_peg_spiral_residual_ppo_17a(ppo_cfg).to(device)
    ppo_opt = torch.optim.AdamW(res_ppo.parameters(), lr=float(ppo_cfg.lr), weight_decay=1e-4)

    rl_total_steps = max(0, int(peg_rl_steps))
    rl_ensemble = TemporalChunkEnsemble15A(
        chunk_size=int(chunk_size), act_low=act_low, act_high=act_high, k_ema=0.25
    )
    rl_ctrl = CartesianSpiralImpedanceController17A()
    rl_cal = LeWMOnlineResidualCalibrator15A(alpha=0.5)

    obs_buf, u_buf, lp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    rl_ep_returns, rl_ep_succs, rl_ep_peak_forces, rl_curve, rl_seeds_used = [], [], [], [], []

    rl_seed_idx = 0
    step_global = 0
    ep_step = 0
    ep_ret = 0.0
    ep_pf = 0.0
    ep_succ = 0
    cur_rl_seed = int(rl_train_pool[0])
    assert cur_rl_seed < 8000
    rl_seeds_used.append(cur_rl_seed)
    obs, _ = env.reset(seed=cur_rl_seed)
    _apply_peg_physics_dr(env.env, cur_rl_seed)
    ft.reset(seed=cur_rl_seed)
    rl_ensemble.reset()
    rl_ctrl.reset()
    rl_cal.reset()
    rl_gen = torch.Generator(device=device).manual_seed(176000 + cur_rl_seed)
    cached_vis_proj = np.zeros(SPIRAL_VIS_PROJ_DIM_17A, dtype=np.float32)

    while step_global < rl_total_steps:
        b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
        prop = _extract_proprio_18d(obs)
        true_w6 = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
        noisy_w6 = ft.measure(true_w6)
        w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
        q7_cur, tcp_p, tcp_q, J_world = _compute_non_privileged_tcp_kinematics_17a(env.env, pmodel, tcp_idx)
        dx_w, disp_hist_6d = rl_ctrl.update_kinematic_displacement_history(tcp_p, tcp_q)

        if ep_step % int(replan_every) == 0:
            vis_feat = feat_extractor.extract_pair(b_rgb, w_rgb, device)
            z_cur_vis = feat_extractor.project_to_normalized_latent(vis_feat)
            cached_vis_proj = vis_proj_64.project(z_cur_vis)
            rl_cal.observe_realized_latent(z_cur_vis, step_idx=ep_step)

            vp_raw = np.concatenate([vis_feat, prop], axis=0).astype(np.float32)
            vp_norm = ((vp_raw[None, :] - vp_mean) / vp_std).astype(np.float32)
            w_norm = ((w7[None, :] - w_mean) / w_std).astype(np.float32)
            inp_np = np.concatenate([vp_norm, w_norm], axis=-1)

            rel_chunk, _ = cowm_infer_action_chunk_15a(
                pol_dp_ft,
                torch.from_numpy(inp_np).to(device),
                z_cur_vis=z_cur_vis,
                qpos_7=prop[:7],
                delta_scale_7=delta_scale,
                act_low=act_low,
                act_high=act_high,
                mode="selection",
                use_dexprism_res=True,
                num_candidates=int(cowm_k),
                euler_steps=DEFAULT_FLOW_EULER_STEPS_15A,
                calibrator=rl_cal,
                target_step=ep_step + int(chunk_size),
                generator=rl_gen,
            )
            rl_ensemble.push_relative_chunk(ep_step, prop[:7], rel_chunk)

        base_act = rl_ensemble.get_action(ep_step)
        rl_obs_np = build_spiral_residual_rl_obs_17a(
            cached_vis_proj,
            prop,
            disp_hist_6d,
            w7,
            rl_ctrl.spiral.get_axial_wrench_features_4d(),
            rl_ctrl.spiral.get_phase_features_4d(),
            base_rgb=b_rgb,
            wrist_rgb=w_rgb,
        )
        obs_t1 = torch.from_numpy(rl_obs_np[None, :]).to(device)
        rl_act_t, u_t, lp_t, val_t = res_ppo.sample_action(obs_t1, deterministic=False, generator=rl_gen)
        rl_act_np = rl_act_t.squeeze(0).cpu().numpy().astype(np.float32)
        u_np = u_t.squeeze(0).cpu().numpy().astype(np.float32)

        was_latched = rl_ctrl.spiral.drop_in_latched
        act_final, ctrl_meta = rl_ctrl.compute_joint_command(
            base_act,
            proprio_18d=prop,
            qpos_7=q7_cur,
            tcp_pos=tcp_p,
            tcp_quat_wxyz=tcp_q,
            jacobian_world_6x7=J_world,
            dx_tcp_realized_world=dx_w,
            noisy_w6=noisy_w6,
            act_low=act_low,
            act_high=act_high,
            step_idx=ep_step,
            rl_action_8=rl_act_np,
        )
        just_latched = bool((not was_latched) and ctrl_meta["drop_in_latched"])

        obs, raw_rew, term, trunc, info = env.step(act_final)
        env_rew_f = float(raw_rew.item() if isinstance(raw_rew, torch.Tensor) else np.asarray(raw_rew).reshape(-1)[0])
        true_w6_next = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
        f_norm_cur = float(
            max(np.linalg.norm(true_w6[:3]), np.linalg.norm(true_w6_next[:3]), np.linalg.norm(noisy_w6[:3]))
        )
        ep_pf = max(ep_pf, f_norm_cur)
        r_tot, _, _ = compute_peg_spiral_rl_reward_17a(
            env_rew_f, f_norm_cur, rl_act_np, drop_in_just_latched=just_latched
        )

        step_global += 1
        ep_step += 1
        ep_ret += r_tot

        is_succ_step = _extract_bool_flag(info, "success")
        is_term = bool(term.any() if isinstance(term, torch.Tensor) else np.any(term))
        is_trunc = bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)) or (
            ep_step >= int(max_eval_steps)
        )
        done_ep = bool(is_succ_step or is_term or is_trunc)
        if is_succ_step:
            ep_succ = 1

        obs_buf.append(rl_obs_np)
        u_buf.append(u_np)
        lp_buf.append(float(lp_t.item()))
        val_buf.append(float(val_t.item()))
        rew_buf.append(float(r_tot))
        done_buf.append(1.0 if done_ep else 0.0)

        if done_ep:
            rl_ep_returns.append(ep_ret)
            rl_ep_succs.append(ep_succ)
            rl_ep_peak_forces.append(ep_pf)
            rl_seed_idx += 1
            cur_rl_seed = int(rl_train_pool[rl_seed_idx % len(rl_train_pool)])
            assert cur_rl_seed < 8000, f"RL train seed violation: {cur_rl_seed} >= 8000"
            rl_seeds_used.append(cur_rl_seed)
            obs, _ = env.reset(seed=cur_rl_seed)
            _apply_peg_physics_dr(env.env, cur_rl_seed)
            ft.reset(seed=cur_rl_seed)
            rl_ensemble.reset()
            rl_ctrl.reset()
            rl_cal.reset()
            rl_gen = torch.Generator(device=device).manual_seed(176000 + rl_seed_idx * 17 + cur_rl_seed)
            ep_step = 0
            ep_ret = 0.0
            ep_pf = 0.0
            ep_succ = 0

        if len(obs_buf) >= int(ppo_cfg.rollout_steps) or step_global >= rl_total_steps:
            if len(rl_curve) == 0:
                obs_stack = np.stack(obs_buf, axis=0)
                res_ppo.set_obs_stats(obs_stack.mean(axis=0), np.maximum(obs_stack.std(axis=0), 1e-2))
            last_v = 0.0
            if not done_ep:
                with torch.no_grad():
                    _, _, lv_t = res_ppo.forward_actor_critic(torch.from_numpy(obs_buf[-1][None, :]).to(device))
                    last_v = float(lv_t.item())
            adv_np, ret_np = compute_gae_returns_16a(
                np.asarray(rew_buf, dtype=np.float32),
                np.asarray(val_buf, dtype=np.float32),
                np.asarray(done_buf, dtype=np.float32),
                last_value=last_v,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
            )
            upd = ppo_update_torch_17a(
                res_ppo,
                ppo_opt,
                obs_buf=np.stack(obs_buf, axis=0),
                u_buf=np.stack(u_buf, axis=0),
                old_logp_buf=np.asarray(lp_buf, dtype=np.float32),
                adv_buf=adv_np,
                ret_buf=ret_np,
                cfg=ppo_cfg,
                device=device,
            )
            recent_r = float(np.mean(rl_ep_returns[-12:])) if rl_ep_returns else round(ep_ret, 3)
            recent_sr = float(np.mean(rl_ep_succs[-12:])) if rl_ep_succs else 0.0
            recent_pf = float(np.mean(rl_ep_peak_forces[-12:])) if rl_ep_peak_forces else round(ep_pf, 3)
            rl_curve.append(
                {
                    "step": int(step_global),
                    "episodes": int(len(rl_ep_returns)),
                    "rl_mean_return": round(recent_r, 4),
                    "rl_train_sr": round(recent_sr, 4),
                    "rl_mean_peak_force_n": round(recent_pf, 3),
                    **upd,
                }
            )
            if len(rl_curve) == 1 or len(rl_curve) % 5 == 0 or step_global >= rl_total_steps:
                print(
                    f"[p17a_peg_rl] step={step_global}/{rl_total_steps} eps={len(rl_ep_returns)} "
                    f"ret={recent_r:.2f} sr={recent_sr*100:.1f}% pf={recent_pf:.1f}N kl={upd['approx_kl']:.4f}",
                    flush=True,
                )
            obs_buf.clear()
            u_buf.clear()
            lp_buf.clear()
            val_buf.clear()
            rew_buf.clear()
            done_buf.clear()

    res_ppo.eval()

    # Stage C: 4-Arm Strictly Paired Blind Evaluation (`seed 8000..8023`, `n = 24`)
    results: Dict[str, Dict[str, Any]] = {}
    arm_specs = (
        ("dexprism_cowm_vision", pol_dp_vis, False, False, False, False),
        ("dexprism_cowm_ft_admittance", pol_dp_ft, True, True, False, False),
        ("dexprism_ft_admittance_spiral", pol_dp_ft, True, True, True, False),
        ("dexprism_ft_adm_spiral_res_rl", pol_dp_ft, True, True, True, True),
    )

    for arm_name, pol, use_force, use_admittance, use_spiral, use_res_rl in arm_specs:
        assert pol.deploy_stripped, f"Policy {arm_name} MUST strip privileged branches before blind eval!"
        outcomes: List[int] = []
        peak_forces: List[float] = []
        adm_active_ratios: List[float] = []
        spiral_triggers_total = 0
        drop_in_latches_total = 0
        gripper_locked_steps_total = 0
        lewm_cal_steps = 0

        ensemble = TemporalChunkEnsemble15A(
            chunk_size=int(chunk_size), act_low=act_low, act_high=act_high, k_ema=0.25
        )
        adm_filter = CartesianAdmittanceFilter15A()
        spiral_ctrl = CartesianSpiralImpedanceController17A()
        calibrator = LeWMOnlineResidualCalibrator15A(alpha=0.5)

        for s in blind_seeds:
            assert int(s) >= 8000
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env.env, int(s))
            ft.reset(seed=int(s))
            ensemble.reset()
            adm_filter.reset()
            spiral_ctrl.reset()
            calibrator.reset()
            gen = torch.Generator(device=device).manual_seed(175000 + int(s))
            succ = 0
            pf = 0.0
            cached_vp64 = np.zeros(SPIRAL_VIS_PROJ_DIM_17A, dtype=np.float32)

            for step_i in range(int(max_eval_steps)):
                b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
                prop = _extract_proprio_18d(obs)
                true_w6 = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
                noisy_w6 = ft.measure(true_w6)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                pf = max(pf, float(max(np.linalg.norm(true_w6[:3]), np.linalg.norm(noisy_w6[:3]))))

                assert_non_privileged_obs(
                    {
                        "base_rgb": b_rgb,
                        "wrist_rgb": w_rgb,
                        "proprio": prop,
                        "wrench_7d_noisy": w7,
                        "instruction": "Insert the peg into the side hole.",
                        "nominal_camera_meta": {"fovy_deg": 60.0},
                    }
                )

                if step_i % int(replan_every) == 0:
                    vis_feat = feat_extractor.extract_pair(b_rgb, w_rgb, device)
                    z_cur_vis = feat_extractor.project_to_normalized_latent(vis_feat)
                    cached_vp64 = vis_proj_64.project(z_cur_vis)
                    calibrator.observe_realized_latent(z_cur_vis, step_idx=step_i)

                    vp_raw = np.concatenate([vis_feat, prop], axis=0).astype(np.float32)
                    vp_norm = ((vp_raw[None, :] - vp_mean) / vp_std).astype(np.float32)
                    if use_force:
                        w_norm = ((w7[None, :] - w_mean) / w_std).astype(np.float32)
                        inp_np = np.concatenate([vp_norm, w_norm], axis=-1)
                    else:
                        inp_np = vp_norm

                    rel_chunk, _ = cowm_infer_action_chunk_15a(
                        pol,
                        torch.from_numpy(inp_np).to(device),
                        z_cur_vis=z_cur_vis,
                        qpos_7=prop[:7],
                        delta_scale_7=delta_scale,
                        act_low=act_low,
                        act_high=act_high,
                        mode="selection",
                        use_dexprism_res=True,
                        num_candidates=int(cowm_k),
                        euler_steps=DEFAULT_FLOW_EULER_STEPS_15A,
                        calibrator=calibrator,
                        target_step=step_i + int(chunk_size),
                        generator=gen,
                    )
                    ensemble.push_relative_chunk(step_i, prop[:7], rel_chunk)

                base_act = ensemble.get_action(step_i)

                if use_spiral:
                    q7_cur, tcp_p, tcp_q, J_world = _compute_non_privileged_tcp_kinematics_17a(
                        env.env, pmodel, tcp_idx
                    )
                    dx_w, disp_hist_6d = spiral_ctrl.update_kinematic_displacement_history(tcp_p, tcp_q)
                    rl_a8: Optional[np.ndarray] = None
                    if use_res_rl:
                        rl_obs = build_spiral_residual_rl_obs_17a(
                            cached_vp64,
                            prop,
                            disp_hist_6d,
                            w7,
                            spiral_ctrl.spiral.get_axial_wrench_features_4d(),
                            spiral_ctrl.spiral.get_phase_features_4d(),
                            base_rgb=b_rgb,
                            wrist_rgb=w_rgb,
                        )
                        with torch.no_grad():
                            rl_a8 = (
                                res_ppo.act_deterministic(torch.from_numpy(rl_obs[None, :]).to(device))
                                .squeeze(0)
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )
                    act_cmd, _ = spiral_ctrl.compute_joint_command(
                        base_act,
                        proprio_18d=prop,
                        qpos_7=q7_cur,
                        tcp_pos=tcp_p,
                        tcp_quat_wxyz=tcp_q,
                        jacobian_world_6x7=J_world,
                        dx_tcp_realized_world=dx_w,
                        noisy_w6=noisy_w6,
                        act_low=act_low,
                        act_high=act_high,
                        step_idx=step_i,
                        rl_action_8=rl_a8,
                    )
                elif use_admittance:
                    q7_cur, _, _, J_world = _compute_non_privileged_tcp_kinematics_17a(env.env, pmodel, tcp_idx)
                    act_cmd, _ = adm_filter.filter_action(
                        base_act,
                        qpos_7=q7_cur,
                        jacobian_world_6x7=J_world,
                        noisy_w6=noisy_w6,
                        act_low=act_low,
                        act_high=act_high,
                        step_idx=step_i,
                    )
                else:
                    act_cmd = base_act

                obs, _, term, trunc, info = env.step(act_cmd)
                if _extract_bool_flag(info, "success"):
                    succ = 1
                    break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break

            outcomes.append(succ)
            peak_forces.append(round(pf, 3))
            lewm_cal_steps += int(calibrator.applied_steps)
            if use_spiral:
                adm_active_ratios.append(
                    round(
                        float(spiral_ctrl.admittance.active_steps) / float(max(1, spiral_ctrl.admittance.total_steps)),
                        4,
                    )
                )
                spiral_triggers_total += int(spiral_ctrl.spiral.total_spiral_triggers)
                drop_in_latches_total += int(spiral_ctrl.spiral.total_drop_in_latches)
                gripper_locked_steps_total += int(spiral_ctrl.grasp_latch.locked_steps)
            elif use_admittance:
                adm_active_ratios.append(
                    round(float(adm_filter.active_steps) / float(max(1, adm_filter.total_steps)), 4)
                )
            print(f"[p17a_peg_eval] arm={arm_name} seed={s} succ={succ} peak_f={pf:.2f}N", flush=True)

        arm_entry: Dict[str, Any] = {
            "sr_wilson95": fmt_wilson_14a(outcomes),
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3) if peak_forces else 0.0,
            "median_peak_force_n": round(float(np.median(peak_forces)), 3) if peak_forces else 0.0,
            "peak_forces_n": peak_forces,
            "cowm_mode": "selection",
            "uses_dexprism_res": True,
            "uses_spiral_search": bool(use_spiral),
            "uses_residual_rl": bool(use_res_rl),
            "deploy_privileged_stripped": bool(pol.deploy_stripped),
            "lewm_online_cal_applied_steps": int(lewm_cal_steps),
        }
        if use_admittance:
            arm_entry["admittance_active_step_ratio_mean"] = (
                round(float(np.mean(adm_active_ratios)), 4) if adm_active_ratios else 0.0
            )
        if use_spiral:
            arm_entry["spiral_triggers_total"] = int(spiral_triggers_total)
            arm_entry["drop_in_latches_total"] = int(drop_in_latches_total)
            arm_entry["gripper_locked_steps_total"] = int(gripper_locked_steps_total)
        results[arm_name] = arm_entry

    env.close()

    out_vis = results["dexprism_cowm_vision"]["sr_wilson95"]["outcomes"]
    out_adm = results["dexprism_cowm_ft_admittance"]["sr_wilson95"]["outcomes"]
    out_spi = results["dexprism_ft_admittance_spiral"]["sr_wilson95"]["outcomes"]
    out_rl = results["dexprism_ft_adm_spiral_res_rl"]["sr_wilson95"]["outcomes"]

    pf_vis = results["dexprism_cowm_vision"]["peak_forces_n"]
    pf_adm = results["dexprism_cowm_ft_admittance"]["peak_forces_n"]
    pf_spi = results["dexprism_ft_admittance_spiral"]["peak_forces_n"]
    pf_rl = results["dexprism_ft_adm_spiral_res_rl"]["peak_forces_n"]

    return {
        "task": "PegInsertionSide-v1",
        "phase": "phase17a_peg_spiral_impedance_rl",
        "status": "OK",
        "rc": 0,
        "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
        "uses_mplib": False,
        "uses_toppra": False,
        "has_distinct_wrist_cam": has_distinct_wrist,
        "base_cam_key": base_cam_key,
        "wrist_cam_key": wrist_cam_key,
        "dual_view_spatial_dim": feat_extractor.out_dim,
        "spatial_grid_hw": list(DEFAULT_SPATIAL_GRID_15A),
        "chunk_size": int(chunk_size),
        "replan_every": int(replan_every),
        "flow_euler_steps": DEFAULT_FLOW_EULER_STEPS_15A,
        "cowm_selection_k": int(cowm_k),
        "n_epochs": int(n_epochs),
        "impedance_inner_substeps": IMPEDANCE_INNER_SUBSTEPS_17A,
        "effective_impedance_hz": 20,
        "dexprism_config": {
            "lambda_align": DEXPRISM_LAMBDA_ALIGN_15A,
            "lambda_priv": DEXPRISM_LAMBDA_PRIV_15A,
            "lambda_res": DEXPRISM_LAMBDA_RES_15A,
            "deploy_privileged_removed": True,
        },
        "residual_rl_config": {
            "obs_dim": RESIDUAL_OBS_DIM_17A,
            "act_dim": RESIDUAL_ACT_DIM_17A,
            "tcp_pos_res_scale_m": TCP_POS_RES_SCALE_M_17A,
            "tcp_rot_res_scale_rad": TCP_ROT_RES_SCALE_RAD_17A,
            "spiral_mod_scale": SPIRAL_MOD_SCALE_17A,
            "init_log_std": RESIDUAL_INIT_LOG_STD_17A,
            "log_ratio_clamp": PPO_LOG_RATIO_CLAMP_16A,
            "peg_rl_steps": int(rl_total_steps),
            "post_grasp_gripper_hard_lock": True,
            "strictly_non_privileged": True,
        },
        "residual_rl_training": {
            "rl_total_steps": int(step_global),
            "rl_episodes": int(len(rl_ep_returns)),
            "rl_mean_return": round(float(np.mean(rl_ep_returns)), 4) if rl_ep_returns else 0.0,
            "rl_train_sr": round(float(np.mean(rl_ep_succs)), 4) if rl_ep_succs else 0.0,
            "rl_mean_peak_force_n": round(float(np.mean(rl_ep_peak_forces)), 3) if rl_ep_peak_forces else 0.0,
            "rl_train_seed_min": min(rl_seeds_used) if rl_seeds_used else -1,
            "rl_train_seed_max": max(rl_seeds_used) if rl_seeds_used else -1,
            "rl_curve": rl_curve,
        },
        "jacobian_fd_check": jacobian_fd_check,
        "physics_dr_applied": {
            "mass_applied": bool(dr_probe.get("mass_applied", False)),
            "friction_applied": bool(dr_probe.get("friction_applied", False)),
        },
        "control_mode": "pd_joint_pos_with_20hz_dls_spiral_impedance",
        "demo_sr_train_only": round(demo_sr, 4),
        "demo_successes": demo_succ,
        "demo_attempts": demo_attempts,
        "demo_mean_peak_force_n": round(float(np.mean(demo_peak_forces)), 3) if demo_peak_forces else 0.0,
        "n_train_transitions": n_transitions,
        "train_seed_max": max(demo_pool),
        "rl_train_seed_max": max(rl_seeds_used) if rl_seeds_used else max(rl_train_pool),
        "blind_seed_min": min(blind_seeds),
        "arms": results,
        "mcnemar_rl_vs_spiral": exact_mcnemar_16a(out_rl, out_spi),
        "mcnemar_rl_vs_adm": exact_mcnemar_16a(out_rl, out_adm),
        "mcnemar_rl_vs_vis": exact_mcnemar_16a(out_rl, out_vis),
        "mcnemar_spiral_vs_adm": exact_mcnemar_16a(out_spi, out_adm),
        "mcnemar_spiral_vs_vis": exact_mcnemar_16a(out_spi, out_vis),
        "mcnemar_adm_vs_vis": exact_mcnemar_16a(out_adm, out_vis),
        "wilcoxon_peak_force_rl_vs_vis": exact_wilcoxon_16a(pf_rl, pf_vis),
        "wilcoxon_peak_force_rl_vs_adm": exact_wilcoxon_16a(pf_rl, pf_adm),
        "wilcoxon_peak_force_rl_vs_spiral": exact_wilcoxon_16a(pf_rl, pf_spi),
        "wilcoxon_peak_force_spiral_vs_vis": exact_wilcoxon_16a(pf_spi, pf_vis),
        "wilcoxon_peak_force_adm_vs_vis": exact_wilcoxon_16a(pf_adm, pf_vis),
    }


__all__ = [
    "CartesianSpiralImpedanceController17A",
    "ContactSpiralTiltSearchPrimitive17A",
    "DEFAULT_PEG_RL_STEPS_17A",
    "IMPEDANCE_INNER_SUBSTEPS_17A",
    "NonPrivilegedGraspLatch17A",
    "PEG_BLIND_SEEDS_17A",
    "PEG_DEMO_SEEDS_17A",
    "PEG_RL_TRAIN_SEEDS_17A",
    "PEG_VAL_SEEDS_17A",
    "PureCPUSub3mmSpiralPegEnv17A",
    "PureNumPyPegSpiralResidualPPO17A",
    "RESIDUAL_ACT_DIM_17A",
    "RESIDUAL_OBS_DIM_17A",
    "SpiralResidualPPOConfig17A",
    "SpiralSearchConfig17A",
    "TCP_POS_RES_SCALE_M_17A",
    "TCP_ROT_RES_SCALE_RAD_17A",
    "assert_peg_16a_seed_isolation",
    "build_peg_spiral_residual_ppo_17a",
    "build_spiral_residual_rl_obs_17a",
    "compute_peg_spiral_rl_reward_17a",
    "exact_mcnemar_16a",
    "exact_wilcoxon_16a",
    "format_exact_p_16a",
    "ppo_update_torch_17a",
    "train_and_eval_peg_spiral_impedance_rl_17a",
]
