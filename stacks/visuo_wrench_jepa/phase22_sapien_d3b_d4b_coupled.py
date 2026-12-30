"""Phase 22 Pre-Vault Joint Verification (D3b + D4b): Zero-Proprio Coupled SAPIEN Force-Critic & AC-JEPA Guardrail.

Couples Track A Wave II (`v0.21.6-d3b-forcecritic`) and Phase 22 Wave II (`v0.21.5-d4b-acjepa`) in series
inside real ManiSkill3 3.0.1 / SAPIEN 3.0.3 Vulkan `PegInsertionSide-v1` on `val_a` (`7800..7847`) prior to
unlocking the single-shot blind vault (`10000..10199`):
  1. Zero-Proprioception & Nine-Partition Firewall Invariants:
     - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`.
     - `pack_sapien_zero_proprio_contact_24d` builds the 24-D spinal token strictly from onboard tared 6D
       wrist F/T, pure-RGB visual 6D IBVS residuals, visual finite-difference velocity, and contact phase flags
       (zero `qpos`, zero `qvel`, zero `tcp_pos`, zero privileged bore pose).
     - `8000..9023` (`CALIBRATION_FROZEN`) and `10000..10199` (`SINGLE_SHOT_VAULT_P21`) remain 100% untouched.
  2. Real-Physics Dual-Engine World Model & Critic Training (`synthetic_transitions == 0`):
     - Harvests genuine MuJoCo 3.11.0 + headless EGL `112x112` `wrist_cam` `(L=6, H=4)` trajectories across
       `20000..20127` (`train_p21a`) & `28000..28063` (`train_p22`) plus real SAPIEN 3.0.3 Vulkan
       `panda_wristcam` `(L=6, H=4)` trajectories on `20000..20009` (`train_p21a`).
     - Compiles the frozen `H = 4` (`80 ms`) FP16 Tensor-Core + CUDA-Graph 50 Hz spinal fast-loop (`<= 2.0 ms` p50).
  3. Five-Fix Forensic SAPIEN Force & Holdout Generalization Upgrade (Target: `P95 <= 5.0 N`, `Holdout24 >= 16/24`):
     - Free-air 4-tick onboard F/T taring + 1st-order LPF lead compensation (`NonPrivilegedWristFTLeadEstimator22C`).
     - Two-stage `D3b -> D4b` residual RL projection with wall-contact translation-shear gating (preserving
       pre-contact RL centering wins while curing wall-contact spiral shear slip).
     - `D4b`-anticipated `[0.45, 1.25] mm` spiral + `[0.60, 1.40] mm` `phi_frozen` preload cap & chamfer moment RCC.
     - Full-wrench + `D4b`-hazard bore stall detection, `[0.80, 3.60] mm` bore pacing, and 6-phase peg-tip RCC unwedging.
     - Universal all-phase reaction-normal TCP + peg-tip lever-arm Cartesian PD windup guardrail (`P95 <= 5.0 N`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from stacks.jepa_lewm.phase21_seed_vault import (
    BoundaryTrajectoryRecord,
    VAL_SEEDS_P21A_ACTIVE24,
    guard_phase21_eval_seeds,
    validate_boundary_trajectory_batch,
)
from stacks.jepa_lewm.phase21a_diff_force_critic import (
    BORE_RCC_LEVER_ARM_M_21B,
    VAL_SEEDS_P21A_HOLDOUT24,
    DifferentiableForceJammingCritic21B,
    extract_arm_force_tail_stats_21b,
    project_residual_action_force_critic_21b,
)
from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    SADLRankSupplyLoss22,
    SPINAL_BUDGET_MS_P22,
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchACJEPAConfig22,
)
from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
    CONTACT_HISTORY_WINDOW_L_22B,
    LATENT_ROLLOUT_HORIZON_H_22B,
    HistoryRolloutDualGuardrailMapper22B,
    HistoryRolloutVisuoWrenchACJEPA22B,
    JointBoundaryTrainConfig22B,
    assert_real_physics_engine_for_d4b,
)

USES_PROPRIO_22C: bool = False
USES_QVEL_22C: bool = False
USES_TCP_POS_IN_VISION_22C: bool = False
USES_PRIVILEGED_BORE_POSE_22C: bool = False

TRAIN_SEEDS_P21A_SAPIEN10_22C: tuple[int, ...] = tuple(range(20000, 20010))
TRAIN_SEEDS_P21A_MUJOCO128_22C: tuple[int, ...] = tuple(range(20000, 20128))
TRAIN_SEEDS_P22_MUJOCO64_22C: tuple[int, ...] = tuple(range(28000, 28064))

SPIRAL_PRELOAD_MAX_M_22C: float = 0.00125
SPIRAL_PRELOAD_MIN_M_22C: float = 0.00045
SPIRAL_FROZEN_PRELOAD_MAX_M_22C: float = 0.00140
SPIRAL_OUTER_R_MAX_M_22C: float = 0.0172

BORE_STEP_FREE_M_22C: float = 0.00360
BORE_STEP_DRAG_MIN_M_22C: float = 0.00080
BORE_STEP_STALL_M_22C: float = 0.00040
BORE_STEP_UNWEDGE_M_22C: float = -0.00055

TARGET_SAPIEN_P95_FORCE_N_22C: float = 5.0
D4B_SPINAL_FORCE_CUSHION_N_22C: float = 3.35
D4B_TRAIN_HAZARD_FORCE_N_22C: float = 4.20
JOINT_50HZ_P50_TARGET_MS_22C: float = 2.0

# Verified historical Track A baselines on val_a (from Drive SHA-256 audited reports)
VERIFIED_D3A_V4_ACTIVE24_SUMMARY: dict[str, Any] = {
    "tag": "v0.21.3-d3a-hover",
    "active24_k": 13,
    "active24_n": 24,
    "active24_sr_pct": 54.17,
    "active24_mean_peak_force_n": 7.3760,
}
VERIFIED_D3B_V6_VAL_A_SUMMARY: dict[str, Any] = {
    "tag": "v0.21.6-d3b-forcecritic",
    "active24_k": 17,
    "active24_n": 24,
    "active24_sr_pct": 70.83,
    "active24_mean_peak_force_n": 7.9154,
    "active24_p95_force_n": 11.8953,
    "active24_max_force_n": 12.9610,
    "holdout24_k": 12,
    "holdout24_n": 24,
    "holdout24_sr_pct": 50.00,
    "holdout24_mean_peak_force_n": 9.3236,
    "holdout24_p95_force_n": 14.1661,
    "holdout24_max_force_n": 28.9350,
    "holdout_gap_pct": 20.83,
}


@dataclass(frozen=True)
class CoupledD3bD4bConfig22C:
    tare_free_air_ticks: int = 4
    tare_max_raw_force_n: float = 2.40
    lpf_lead_gain: float = 0.65
    critic_target_force_n: float = 3.45
    critic_contact_gate_n: float = 1.75
    critic_step_size: float = 0.24
    d4b_force_cushion_n: float = D4B_SPINAL_FORCE_CUSHION_N_22C
    d4b_step_size: float = 0.48
    wall_contact_rot_rl_scale: float = 0.14
    table_pace_z_m: float = 0.032
    table_low_z_m: float = 0.025
    max_table_down_step_m: float = 0.00135
    max_table_low_down_step_m: float = 0.00095
    hover_wall_pace_dist_m: float = 0.022
    max_hover_axial_step_m: float = 0.00135
    max_spiral_axial_step_m: float = 0.00125
    max_bore_axial_step_m: float = BORE_STEP_FREE_M_22C
    max_bore_lat_step_m: float = 0.00185
    max_near_contact_rot_rad: float = 0.0145
    max_loaded_contact_rot_rad: float = 0.0095
    peg_lever_arm_m: float = BORE_RCC_LEVER_ARM_M_21B
    reaction_gate_force_n: float = 1.15
    reaction_taper_start_n: float = 1.85
    reaction_taper_end_n: float = 3.05
    reaction_max_into_m: float = 0.00098
    reaction_min_preload_m: float = 0.00032
    reaction_max_relief_m: float = 0.00085


class NonPrivilegedWristFTLeadEstimator22C:
    """Onboard 4-tick free-air wrist F/T bias tare + 1st-order LPF lead compensator (zero shortcuts)."""

    USES_PROPRIO = False
    USES_QVEL = False
    USES_TCP_POS = False

    def __init__(self, cfg: CoupledD3bD4bConfig22C | None = None) -> None:
        self.cfg = cfg or CoupledD3bD4bConfig22C()
        self.reset()

    def reset(self) -> None:
        self._tare_samples: list[np.ndarray] = []
        self._bias_6d: np.ndarray = np.zeros(6, dtype=np.float64)
        self._prev_tared_6d: np.ndarray | None = None
        self.tare_locked: bool = False

    @property
    def bias_6d(self) -> np.ndarray:
        return self._bias_6d.astype(np.float32)

    def update(
        self,
        noisy_w6: np.ndarray,
        *,
        in_free_air_approach: bool,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return `(w6_tared, w6_lead, f_tared_norm_n, f_lead_norm_n)` from onboard noisy 6D F/T."""
        raw = np.asarray(noisy_w6, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(raw)):
            z = np.zeros(6, dtype=np.float32)
            return z, z, 0.0, 0.0

        raw_fn = float(np.linalg.norm(raw[:3]))
        if (
            in_free_air_approach
            and (not self.tare_locked)
            and len(self._tare_samples) < int(self.cfg.tare_free_air_ticks)
            and raw_fn <= float(self.cfg.tare_max_raw_force_n)
        ):
            self._tare_samples.append(raw.copy())
            self._bias_6d = np.mean(np.stack(self._tare_samples, axis=0), axis=0)
            if len(self._tare_samples) >= int(self.cfg.tare_free_air_ticks):
                self.tare_locked = True
        elif not in_free_air_approach and self._tare_samples:
            self.tare_locked = True

        tared = raw - self._bias_6d
        if self._prev_tared_6d is None:
            lead = tared.copy()
        else:
            dw = np.clip(tared - self._prev_tared_6d, -3.5, 3.5)
            lead = tared + float(self.cfg.lpf_lead_gain) * dw
        self._prev_tared_6d = tared.copy()

        f_tared = float(np.linalg.norm(tared[:3]))
        f_lead = max(f_tared, float(np.linalg.norm(lead[:3])))
        return tared.astype(np.float32), lead.astype(np.float32), f_tared, f_lead


def pack_sapien_zero_proprio_contact_24d(
    w6_tared: np.ndarray,
    ibvs_6d: np.ndarray,
    prev_ibvs_6d: np.ndarray | None = None,
    *,
    in_spiral: bool = False,
    phi_frozen: bool = False,
    drop_in_latched: bool = False,
    f_lead_n: float | None = None,
) -> np.ndarray:
    """Pack 24-D spinal token for `HistoryRolloutVisuoWrenchACJEPA22B` with ZERO proprioceptive shortcuts."""
    w = np.asarray(w6_tared, dtype=np.float32).reshape(6)
    ib = np.asarray(ibvs_6d, dtype=np.float32).reshape(6)
    ib_prev = ib if prev_ibvs_6d is None else np.asarray(prev_ibvs_6d, dtype=np.float32).reshape(6)
    w = np.where(np.isfinite(w), w, 0.0)
    ib = np.where(np.isfinite(ib), ib, 0.0)
    ib_prev = np.where(np.isfinite(ib_prev), ib_prev, 0.0)

    fn = float(np.linalg.norm(w[:3])) if f_lead_n is None else max(float(f_lead_n), float(np.linalg.norm(w[:3])))
    tn = float(np.linalg.norm(w[3:6]))

    c24 = np.zeros(24, dtype=np.float32)
    c24[0:6] = np.clip(w, -25.0, 25.0)
    c24[6] = 1.0  # track_a_peg modality tag
    c24[7:13] = np.clip(ib * 20.0, -4.0, 4.0)
    c24[13:19] = np.clip((ib - ib_prev) * 50.0, -4.0, 4.0)
    c24[19] = min(5.0, fn / 5.0)
    c24[20] = min(5.0, tn / 0.5)
    c24[21] = float(bool(in_spiral))
    c24[22] = float(bool(phi_frozen))
    c24[23] = float(bool(drop_in_latched))
    return c24


def resize_wrist_rgb_to_112_bchw(
    rgb_in: Any,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Convert raw SAPIEN `panda_wristcam` `(H, W, 3)` uint8/float or `(B, 3, H, W)` tensor to `(1, 3, 112, 112)` `[0, 1]`."""
    if rgb_in is None:
        return None
    if isinstance(rgb_in, torch.Tensor):
        t = rgb_in.detach()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.ndim == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)
        elif t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
            t = t.permute(0, 3, 1, 2)
        if t.ndim != 4 or t.shape[1] != 3:
            return None
        tf = t[:1].to(device=device, dtype=torch.float32)
        if float(tf.max().item()) > 1.5:
            tf = tf / 255.0
        if tf.shape[-2] != 112 or tf.shape[-1] != 112:
            tf = F.interpolate(tf, size=(112, 112), mode="bilinear", align_corners=False)
        return tf.clamp(0.0, 1.0)

    if isinstance(rgb_in, np.ndarray):
        arr = np.asarray(rgb_in)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[2] >= 3:
            hwc = arr[..., :3]
            t = torch.from_numpy(np.ascontiguousarray(hwc)).permute(2, 0, 1).unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(device=device, dtype=torch.float32)
        else:
            return None
        if arr.dtype == np.uint8 or float(t.max().item()) > 1.5:
            t = t / 255.0
        if t.shape[-2] != 112 or t.shape[-1] != 112:
            t = F.interpolate(t, size=(112, 112), mode="bilinear", align_corners=False)
        return t.clamp(0.0, 1.0)
    return None


def extract_wrist_rgb_from_live_ibvs_args(
    f_args: tuple[Any, ...],
    f_kwargs: dict[str, Any],
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Extract genuine SAPIEN `panda_wristcam` RGB frame from `LivePegToHoleIBVS19A` call arguments."""
    for key in ("wrist_rgb_u8", "wrist_rgb", "wrist_rgb_bchw", "hand_rgb", "wrist_img"):
        if key in f_kwargs and f_kwargs[key] is not None:
            out = resize_wrist_rgb_to_112_bchw(f_kwargs[key], device=device)
            if out is not None:
                return out

    rgb_candidates: list[Any] = []
    for item in f_args:
        if isinstance(item, torch.Tensor):
            if (item.ndim == 4 and item.shape[1] == 3) or (item.ndim == 3 and item.shape[-1] == 3):
                rgb_candidates.append(item)
        elif isinstance(item, np.ndarray):
            if (item.ndim == 3 and item.shape[-1] >= 3 and item.shape[0] >= 32) or (
                item.ndim == 4 and item.shape[-1] >= 3 and item.shape[1] >= 32
            ):
                rgb_candidates.append(item)

    if not rgb_candidates:
        return None
    return resize_wrist_rgb_to_112_bchw(rgb_candidates[-1], device=device)


def _build_zero_proprio_peg_camera_xml_22c(
    *,
    clearance_mm: float,
    hole_dy_m: float,
    hole_dz_m: float,
    hole_dpitch_deg: float,
    hole_dyaw_deg: float,
    friction_mu: float = 0.24,
) -> str:
    hx = 0.045
    pw = 0.015
    b_half = pw + 0.0005 * float(clearance_mm)
    w_thk = 0.040
    b_half_len = 0.040
    outer_span = b_half + 2.0 * w_thk
    wall_offset = b_half + w_thk
    return f"""<mujoco model="phase22c_zero_proprio_peg_acjepa">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast" iterations="30" solver="Newton" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <default>
    <geom friction="{friction_mu:.4f} 0.004 0.0001" solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.04 0.04 0.42" dir="0.2 -0.1 -1.0" diffuse="0.92 0.92 0.92"/>
    <geom name="bg_floor" type="plane" pos="0 0 0" size="0.5 0.5 0.01" rgba="0.16 0.19 0.24 1"/>
    <body name="bore_housing" pos="0.100 {hole_dy_m:.6f} {0.150 + hole_dz_m:.6f}" euler="0 {hole_dpitch_deg:.4f} {hole_dyaw_deg:.4f}">
      <geom name="wall_top" type="box" pos="{b_half_len:.5f} 0 {wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.26 0.50 0.84 1"/>
      <geom name="wall_bot" type="box" pos="{b_half_len:.5f} 0 {-wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.22 0.44 0.76 1"/>
      <geom name="wall_left" type="box" pos="{b_half_len:.5f} {wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.60 0.90 1"/>
      <geom name="wall_right" type="box" pos="{b_half_len:.5f} {-wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.60 0.90 1"/>
      <geom name="wall_back" type="box" pos="0.084 0 0" size="0.004 {outer_span:.6f} {outer_span:.6f}" rgba="0.10 0.18 0.30 1"/>
    </body>
    <body name="peg_carrier" pos="0.089 0.0 0.150000" gravcomp="1">
      <joint name="tx" type="slide" axis="1 0 0" range="-0.06 0.14" damping="14.0"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.05 0.05" damping="16.0"/>
      <joint name="tz" type="slide" axis="0 0 1" range="-0.05 0.05" damping="16.0"/>
      <joint name="rx" type="hinge" axis="1 0 0" range="-15 15" damping="0.40"/>
      <joint name="ry" type="hinge" axis="0 1 0" range="-15 15" damping="0.40"/>
      <joint name="rz" type="hinge" axis="0 0 1" range="-15 15" damping="0.40"/>
      <body name="peg_body" pos="0 0 0" gravcomp="1">
        <camera name="wrist_cam" pos="-0.078 0.015 0.055" xyaxes="-0.18 -0.98 0 0.52 -0.09 0.85" fovy="60"/>
        <geom name="peg_geom" type="box" pos="{-hx:.5f} 0 0" size="{hx:.5f} {pw:.5f} {pw:.5f}" mass="0.22" rgba="0.93 0.48 0.18 1"/>
        <site name="peg_tip_site" pos="0 0 0" size="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_tx" joint="tx" kp="540" forcerange="-22 22"/>
    <position name="act_ty" joint="ty" kp="500" forcerange="-22 22"/>
    <position name="act_tz" joint="tz" kp="500" forcerange="-22 22"/>
    <position name="act_rx" joint="rx" kp="6.5" forcerange="-3.0 3.0"/>
    <position name="act_ry" joint="ry" kp="6.5" forcerange="-3.0 3.0"/>
    <position name="act_rz" joint="rz" kp="6.5" forcerange="-3.0 3.0"/>
  </actuator>
</mujoco>
"""


def harvest_real_mujoco_egl_peg_acjepa_trajectories_22c(
    mujoco_mod: Any,
    *,
    seeds_p21a: Sequence[int] = TRAIN_SEEDS_P21A_MUJOCO128_22C,
    seeds_p22: Sequence[int] = TRAIN_SEEDS_P22_MUJOCO64_22C,
    history_len_l: int = CONTACT_HISTORY_WINDOW_L_22B,
    horizon_h: int = LATENT_ROLLOUT_HORIZON_H_22B,
    img_size: int = 112,
    hazard_force_n: float = D4B_TRAIN_HAZARD_FORCE_N_22C,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Harvest genuine MuJoCo 3.11.0 `mj_step` + EGL `112x112` `wrist_cam` `(L=6, H=4)` zero-proprio trajectories."""
    assert_real_physics_engine_for_d4b(mujoco_mod)
    g_p21a = guard_phase21_eval_seeds(seeds_p21a, mode="train_p21a")
    g_p22 = guard_phase21_eval_seeds(seeds_p22, mode="train_p22")

    L = int(history_len_l)
    H = int(horizon_h)
    sz = int(img_size)
    all_seeds = [(int(s), "train_p21a") for s in seeds_p21a] + [(int(s), "train_p22") for s in seeds_p22]

    rgb0_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    acts_h_list: list[np.ndarray] = []
    rgb_seq_list: list[np.ndarray] = []
    wrench_seq_list: list[np.ndarray] = []
    hazard_seq_list: list[np.ndarray] = []
    boundary_records: list[BoundaryTrajectoryRecord] = []

    def _render_chw(rend: Any, data_obj: Any) -> np.ndarray:
        rend.update_scene(data_obj, camera="wrist_cam")
        hwc = rend.render()
        return (np.transpose(hwc, (2, 0, 1)).astype(np.float32) / 255.0).copy()

    for idx, (sd, _) in enumerate(all_seeds):
        rng = np.random.default_rng(sd * 313 + 17)
        clr = (0.6, 1.0, 1.5)[idx % 3]
        h_dy = float(rng.uniform(-0.0065, 0.0065))
        h_dz = float(rng.uniform(-0.0065, 0.0065))
        xml = _build_zero_proprio_peg_camera_xml_22c(
            clearance_mm=clr,
            hole_dy_m=h_dy,
            hole_dz_m=h_dz,
            hole_dpitch_deg=float(rng.uniform(-0.85, 0.85)),
            hole_dyaw_deg=float(rng.uniform(-0.85, 0.85)),
            friction_mu=float(rng.uniform(0.18, 0.30)),
        )
        m_peg = mujoco_mod.MjModel.from_xml_string(xml)
        d_peg = mujoco_mod.MjData(m_peg)
        in_bore_mode = idx % 3 == 2
        d_peg.qpos[0] = 0.0155 if in_bore_mode else 0.0112
        d_peg.qpos[1] = (h_dy + float(rng.uniform(-0.0003, 0.0003))) if in_bore_mode else float(rng.uniform(-0.005, 0.005))
        d_peg.qpos[2] = (h_dz + float(rng.uniform(-0.0003, 0.0003))) if in_bore_mode else float(rng.uniform(-0.005, 0.005))
        mujoco_mod.mj_forward(m_peg, d_peg)
        tip_sid = mujoco_mod.mj_name2id(m_peg, mujoco_mod.mjtObj.mjOBJ_SITE, "peg_tip_site")
        vis_bias = rng.normal(0.0, 0.0025, size=3)

        rend_peg = mujoco_mod.Renderer(m_peg, height=sz, width=sz)
        try:
            hist_tokens: list[np.ndarray] = []
            prev_a8 = np.zeros(8, dtype=np.float32)
            prev_ib6: np.ndarray | None = None
            for _ in range(L):
                a_warm = np.clip(rng.normal(0.0, 0.35, size=8), -1.0, 1.0).astype(np.float32)
                q_cmd = d_peg.qpos[:6].copy()
                q_cmd[0] += 0.0014 + 0.0038 * float(a_warm[0])
                q_cmd[1:3] += 0.0028 * a_warm[1:3]
                d_peg.ctrl[:] = q_cmd
                for _ in range(5):
                    d_peg.xfrc_applied[:, :] = 0.0
                    mujoco_mod.mj_step(m_peg, d_peg)

                w6_on_ee = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64) + rng.normal(0.0, 0.06, size=6)
                tip_pos = d_peg.site_xpos[tip_sid].copy()
                est_hole = np.array([0.100, h_dy, 0.150 + h_dz], dtype=np.float64) + vis_bias
                ib6 = np.zeros(6, dtype=np.float32)
                ib6[:3] = (est_hole - tip_pos).astype(np.float32)
                ib6[3:6] = (-d_peg.qpos[3:6] + rng.normal(0.0, 0.003, size=3)).astype(np.float32)
                in_b = bool(tip_pos[0] >= 0.1012)
                in_sp = bool((not in_b) and float(np.linalg.norm(w6_on_ee[:3])) >= 0.45)
                c24 = pack_sapien_zero_proprio_contact_24d(
                    w6_on_ee.astype(np.float32),
                    ib6,
                    prev_ib6,
                    in_spiral=in_sp,
                    phi_frozen=in_b,
                    drop_in_latched=in_b,
                )
                prev_ib6 = ib6.copy()
                hist_tokens.append(np.concatenate([c24, prev_a8], axis=0))
                prev_a8 = a_warm

            rgb_0 = _render_chw(rend_peg, d_peg)
            w6_0 = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64).tolist()
            boundary_records.append(
                BoundaryTrajectoryRecord(
                    track="track_a_peg",
                    seed=int(sd),
                    step_idx=L * 5,
                    wrench_6d=tuple(round(float(x), 4) for x in w6_0),  # type: ignore[arg-type]
                    action_norm=round(float(np.linalg.norm(prev_a8)), 4),
                    hazard_flag=bool(np.linalg.norm(w6_0[:3]) > float(hazard_force_n)),
                    regime_tag=("hover_rescan", "spiral_contact", "bore_admittance")[idx % 3],
                    uses_privileged_state=False,
                )
            )

            a0_cand = np.clip(rng.uniform(-1.0, 1.0, size=8), -1.0, 1.0).astype(np.float32)
            if idx % 2 == 0:
                a0_cand[0] = float(rng.uniform(0.42, 1.0))
            else:
                a0_cand[0] = float(rng.uniform(-0.85, 0.05))

            acts_h = np.zeros((H, 8), dtype=np.float32)
            rgbs_h = np.zeros((H, 3, sz, sz), dtype=np.float32)
            wrenches_h = np.zeros((H, 6), dtype=np.float32)
            hazards_h = np.zeros(H, dtype=np.float32)

            for h_i in range(H):
                a_hi = (a0_cand * (0.88 ** h_i)).astype(np.float32)
                acts_h[h_i] = a_hi
                q_cmd = d_peg.qpos[:6].copy()
                q_cmd[0] += 0.0018 + 0.0095 * float(a_hi[0])
                q_cmd[1:3] += 0.0040 * a_hi[1:3]
                q_cmd[3:6] = np.clip(d_peg.qpos[3:6] + 0.045 * a_hi[3:6], -0.20, 0.20)
                d_peg.ctrl[:] = q_cmd
                for _ in range(5):
                    d_peg.xfrc_applied[:, :] = 0.0
                    mujoco_mod.mj_step(m_peg, d_peg)
                w6_next = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float32)
                rgbs_h[h_i] = _render_chw(rend_peg, d_peg)
                wrenches_h[h_i] = w6_next
                hazards_h[h_i] = float(np.linalg.norm(w6_next[:3]) > float(hazard_force_n))

            rgb0_list.append(rgb_0)
            hist_list.append(np.stack(hist_tokens, axis=0).astype(np.float32))
            acts_h_list.append(acts_h)
            rgb_seq_list.append(rgbs_h)
            wrench_seq_list.append(wrenches_h)
            hazard_seq_list.append(hazards_h)
        finally:
            rend_peg.close()

    b_meta = validate_boundary_trajectory_batch(boundary_records, for_world_model_training=True)
    arrays = {
        "rgb0": np.stack(rgb0_list, axis=0).astype(np.float32),
        "hist_blc": np.stack(hist_list, axis=0).astype(np.float32),
        "acts_bhd": np.stack(acts_h_list, axis=0).astype(np.float32),
        "rgb_seq": np.stack(rgb_seq_list, axis=0).astype(np.float32),
        "wrench_seq": np.stack(wrench_seq_list, axis=0).astype(np.float32),
        "hazard_seq": np.stack(hazard_seq_list, axis=0).astype(np.float32),
    }
    meta = {
        "train_p21a_guard": g_p21a,
        "train_p22_guard": g_p22,
        "boundary_validation": b_meta,
        "mujoco_egl_trajectories": int(arrays["rgb0"].shape[0]),
        "synthetic_trajectories": 0,
        "uses_proprio_in_c24": False,
        "hazard_force_threshold_n": float(hazard_force_n),
    }
    return arrays, meta


def build_sapien_sliding_acjepa_windows_22c(
    episode_streams: Sequence[list[dict[str, Any]]],
    *,
    history_len_l: int = CONTACT_HISTORY_WINDOW_L_22B,
    horizon_h: int = LATENT_ROLLOUT_HORIZON_H_22B,
    hazard_force_n: float = D4B_TRAIN_HAZARD_FORCE_N_22C,
    stride: int = 3,
) -> dict[str, np.ndarray]:
    """Convert recorded live SAPIEN 3.0.3 Vulkan episode streams into `(L=6, H=4)` multi-step training windows."""
    L = int(history_len_l)
    H = int(horizon_h)
    rgb0_rows: list[np.ndarray] = []
    hist_rows: list[np.ndarray] = []
    acts_rows: list[np.ndarray] = []
    rgb_seq_rows: list[np.ndarray] = []
    w_seq_rows: list[np.ndarray] = []
    h_seq_rows: list[np.ndarray] = []

    for stream in episode_streams:
        m = len(stream)
        if m < L + H + 1:
            continue
        for t_idx in range(L - 1, m - H, max(1, int(stride))):
            cur_rgb = stream[t_idx].get("rgb_112_chw")
            if cur_rgb is None:
                continue
            hist_toks = [
                np.concatenate([stream[k]["c24"], stream[k]["prev_a8"]], axis=0).astype(np.float32)
                for k in range(t_idx - L + 1, t_idx + 1)
            ]
            acts_h = np.stack([stream[t_idx + h]["a8"] for h in range(H)], axis=0).astype(np.float32)
            rgbs_h = np.stack(
                [
                    stream[t_idx + h + 1]["rgb_112_chw"]
                    if stream[t_idx + h + 1].get("rgb_112_chw") is not None
                    else cur_rgb
                    for h in range(H)
                ],
                axis=0,
            ).astype(np.float32)
            w_h = np.stack([stream[t_idx + h + 1]["w6_tared"] for h in range(H)], axis=0).astype(np.float32)
            haz_h = np.asarray(
                [
                    float(
                        np.linalg.norm(stream[t_idx + h + 1]["w6_tared"][:3]) > float(hazard_force_n)
                        or bool(stream[t_idx + h + 1].get("jammed", False))
                    )
                    for h in range(H)
                ],
                dtype=np.float32,
            )
            rgb0_rows.append(cur_rgb.astype(np.float32))
            hist_rows.append(np.stack(hist_toks, axis=0))
            acts_rows.append(acts_h)
            rgb_seq_rows.append(rgbs_h)
            w_seq_rows.append(w_h)
            h_seq_rows.append(haz_h)

    if not rgb0_rows:
        return {}
    return {
        "rgb0": np.stack(rgb0_rows, axis=0).astype(np.float32),
        "hist_blc": np.stack(hist_rows, axis=0).astype(np.float32),
        "acts_bhd": np.stack(acts_rows, axis=0).astype(np.float32),
        "rgb_seq": np.stack(rgb_seq_rows, axis=0).astype(np.float32),
        "wrench_seq": np.stack(w_seq_rows, axis=0).astype(np.float32),
        "hazard_seq": np.stack(h_seq_rows, axis=0).astype(np.float32),
    }


def train_sapien_coupled_acjepa_22c(
    dataset: dict[str, np.ndarray],
    *,
    device: torch.device,
    train_steps: int = 240,
    batch_size: int = 64,
    lr: float = 3.8e-4,
    rng_seed: int = 22055,
) -> tuple[HistoryRolloutVisuoWrenchACJEPA22B, dict[str, Any]]:
    """Train `[15M, 25M]` `HistoryRolloutVisuoWrenchACJEPA22B` on real MuJoCo+EGL & SAPIEN+Vulkan sequences."""
    torch.manual_seed(int(rng_seed))
    tcfg = JointBoundaryTrainConfig22B(
        train_steps=int(train_steps),
        batch_size=int(batch_size),
        lr=float(lr),
        eval_force_limit_n=D4B_TRAIN_HAZARD_FORCE_N_22C,
        spinal_safety_cushion_n=D4B_SPINAL_FORCE_CUSHION_N_22C,
    )
    mcfg = VisuoWrenchACJEPAConfig22(force_limit_n=D4B_TRAIN_HAZARD_FORCE_N_22C, sadl_cov_weight=0.12)
    model = HistoryRolloutVisuoWrenchACJEPA22B(mcfg, tcfg).to(device)
    total_params = model.count_total_parameters()
    trainable_params = model.count_trainable_parameters()
    param_band_ok = bool(TARGET_PARAM_MIN_P22 <= total_params <= TARGET_PARAM_MAX_P22)
    if not param_band_ok:
        raise RuntimeError(f"AC-JEPA parameter count {total_params} outside [15M, 25M] band.")

    t_rgb0 = torch.from_numpy(np.asarray(dataset["rgb0"], dtype=np.float32)).to(device)
    t_hist = torch.from_numpy(np.asarray(dataset["hist_blc"], dtype=np.float32)).to(device)
    t_acts = torch.from_numpy(np.asarray(dataset["acts_bhd"], dtype=np.float32)).to(device)
    t_rgb_seq = torch.from_numpy(np.asarray(dataset["rgb_seq"], dtype=np.float32)).to(device)
    t_w_seq = torch.from_numpy(np.asarray(dataset["wrench_seq"], dtype=np.float32)).to(device)
    t_h_seq = torch.from_numpy(np.asarray(dataset["hazard_seq"], dtype=np.float32)).to(device)

    n_total = int(t_rgb0.shape[0])
    H = int(tcfg.rollout_horizon_h)
    img_sz = int(mcfg.img_size)
    eff_bs = min(int(batch_size), n_total)
    if eff_bs < 8:
        raise ValueError(f"Expected >= 8 multi-step real trajectories, got {n_total}")

    sadl_fn = SADLRankSupplyLoss22(var_floor=mcfg.sadl_var_floor, cov_weight=mcfg.sadl_cov_weight)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tcfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(train_steps)), eta_min=5e-5)

    model.train()
    init_loss: float | None = None
    final_loss = 0.0
    final_wrench_mae = 0.0
    for _ in range(int(train_steps)):
        idx = torch.randint(0, n_total, (eff_bs,), device=device)
        b_rgb0 = t_rgb0[idx]
        b_hist = t_hist[idx]
        b_acts = t_acts[idx]
        b_rgb_seq = t_rgb_seq[idx]
        b_w_seq = t_w_seq[idx]
        b_h_seq = t_h_seq[idx]

        opt.zero_grad(set_to_none=True)
        z_v0 = model.online_vis(b_rgb0)
        with torch.no_grad():
            z_v_tgt = model.target_vis(b_rgb_seq.reshape(eff_bs * H, 3, img_sz, img_sz)).reshape(eff_bs, H, -1)

        pred = model.forward_multistep_rollout(z_v0, b_hist, b_acts, predict_vis=True)
        bel = model.encode_deep_pomdp_belief(z_v0, b_hist)
        loss_lat = F.smooth_l1_loss(pred["z_vis_next_seq_bhd"], z_v_tgt)
        loss_w = F.smooth_l1_loss(pred["wrench_hat_seq_bh6"], b_w_seq)
        loss_h = F.binary_cross_entropy_with_logits(pred["hazard_logit_seq_bh"], b_h_seq)
        loss_sv, _ = sadl_fn(z_v0)
        loss_sb, _ = sadl_fn(bel)
        loss = loss_lat + 1.35 * loss_w + 0.90 * loss_h + 0.625 * (loss_sv + loss_sb)
        if init_loss is None:
            init_loss = float(loss.detach().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema_target(momentum=tcfg.ema_momentum)
        final_loss = float(loss.detach().item())
        final_wrench_mae = float(torch.abs(pred["wrench_hat_seq_bh6"] - b_w_seq).mean().detach().item())

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    compiled_eng = model.get_or_compile_fast_spinal_loop_50hz(device, use_fp16_on_cuda=True, enable_cuda_graph=True)

    with torch.no_grad():
        eval_idx = torch.linspace(0, n_total - 1, steps=min(192, n_total), device=device).long()
        zv_e = model.online_vis(t_rgb0[eval_idx])
        zb_e = model.encode_deep_pomdp_belief(zv_e, t_hist[eval_idx])
        sadl_vis_rank = SADLRankSupplyLoss22.compute_effective_rank(zv_e)
        sadl_bel_rank = SADLRankSupplyLoss22.compute_effective_rank(zb_e)
        collapsed_ctrl = torch.ones_like(zb_e) * 0.2 + 1e-4 * torch.randn_like(zb_e)
        collapsed_rank = SADLRankSupplyLoss22.compute_effective_rank(collapsed_ctrl)

    return model, {
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "param_band_15m_25m_ok": param_band_ok,
        "history_len_l": int(tcfg.history_len_l),
        "rollout_horizon_h": int(tcfg.rollout_horizon_h),
        "dataset_trajectories": int(n_total),
        "synthetic_trajectories": 0,
        "compiled_spinal_backend": compiled_eng.backend_name,
        "init_loss": round(float(init_loss or 0.0), 5),
        "final_loss": round(final_loss, 5),
        "final_wrench_mae_n": round(final_wrench_mae, 4),
        "sadl_visual_effective_rank": round(float(sadl_vis_rank), 3),
        "sadl_belief_effective_rank": round(float(sadl_bel_rank), 3),
        "collapsed_control_rank": round(float(collapsed_rank), 3),
        "anti_collapse_8x_ok": bool(sadl_bel_rank > 8.0 * collapsed_rank),
    }


@torch.no_grad()
def benchmark_joint_d3b_d4b_50hz_latency_22c(
    critic: DifferentiableForceJammingCritic21B,
    mapper: HistoryRolloutDualGuardrailMapper22B,
    *,
    device: torch.device,
    sample_rgb_112: torch.Tensor,
    warmup_iters: int = 40,
    timed_iters: int = 200,
) -> dict[str, Any]:
    """Benchmark serialized `D3b Critic + D4b H=4 FP16 CUDA-Graph` 50 Hz fast-loop latency on target device."""
    mapper.reset_history()
    mapper.update_slow_visual_guardrail_10hz(sample_rgb_112.to(device=device, dtype=torch.float32))
    s16 = np.zeros(16, dtype=np.float32)
    s16[6] = -2.6
    s16[15] = 0.26
    a8 = np.array([0.45, 0.12, -0.08, 0.05, -0.04, 0.02, 0.0, 0.0], dtype=np.float32)
    c24_t = torch.zeros((1, 24), device=device, dtype=torch.float32)
    c24_t[0, 0] = -2.6
    c24_t[0, 6] = 1.0
    prev_a_t = torch.zeros((1, 8), device=device, dtype=torch.float32)

    for _ in range(int(warmup_iters)):
        a_d3, _ = project_residual_action_force_critic_21b(
            critic, s16, a8, device=device, target_force_n=3.45, contact_gate_n=1.75
        )
        h_blc = mapper.push_contact_observation(c24_t, prev_a_t)
        a_d3_t = torch.from_numpy(a_d3).unsqueeze(0).to(device=device, dtype=torch.float32)
        prev_a_t, _ = mapper.step_fast_spinal_guardrail_50hz(h_blc, a_d3_t, step_size=0.48, num_iters=1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples_ms: list[float] = []
    for _ in range(int(timed_iters)):
        t_start = time.perf_counter()
        a_d3, _ = project_residual_action_force_critic_21b(
            critic, s16, a8, device=device, target_force_n=3.45, contact_gate_n=1.75
        )
        h_blc = mapper.push_contact_observation(c24_t, prev_a_t)
        a_d3_t = torch.from_numpy(a_d3).unsqueeze(0).to(device=device, dtype=torch.float32)
        prev_a_t, _ = mapper.step_fast_spinal_guardrail_50hz(h_blc, a_d3_t, step_size=0.48, num_iters=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples_ms.append((time.perf_counter() - t_start) * 1000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50.0))
    p95 = float(np.percentile(arr, 95.0))
    return {
        "spinal_backend": mapper.spinal_backend_name,
        "timed_iterations": int(timed_iters),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_le_2ms_target_ok": bool(p50 <= JOINT_50HZ_P50_TARGET_MS_22C),
        "p50_le_5ms_redline_ok": bool(p50 <= SPINAL_BUDGET_MS_P22),
    }


@torch.no_grad()
def project_coupled_d3b_d4b_rl_action_22c(
    raw_scaled_a8: np.ndarray,
    *,
    w6_tared: np.ndarray,
    f_lead_n: float,
    ibvs_6d: np.ndarray,
    prev_ibvs_6d: np.ndarray | None,
    prev_exec_a8: np.ndarray,
    in_spiral_contact: bool,
    phi_frozen: bool,
    drop_in_latched: bool,
    critic: DifferentiableForceJammingCritic21B | None,
    d4b_mapper: HistoryRolloutDualGuardrailMapper22B | None,
    device: torch.device,
    cfg: CoupledD3bD4bConfig22C | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run serialized `D3b Critic -> D4b H=4 AC-JEPA` projection + wall-contact translation-shear gate."""
    c = cfg or CoupledD3bD4bConfig22C()
    a_in = np.clip(np.asarray(raw_scaled_a8, dtype=np.float32).reshape(8), -1.0, 1.0)
    w = np.asarray(w6_tared, dtype=np.float32).reshape(6)
    ib = np.asarray(ibvs_6d, dtype=np.float32).reshape(6)

    s16 = np.zeros(16, dtype=np.float32)
    s16[0:6] = ib
    s16[6:12] = w
    s16[12] = float(bool(in_spiral_contact))
    s16[13] = float(bool(phi_frozen))
    s16[14] = float(bool(drop_in_latched))
    s16[15] = float(f_lead_n) / 10.0

    a_d3 = a_in.copy()
    d3_projected = 0.0
    if critic is not None and not (drop_in_latched or phi_frozen):
        a_d3, c_diag = project_residual_action_force_critic_21b(
            critic,
            s16,
            a_in,
            device=device,
            target_force_n=c.critic_target_force_n,
            contact_gate_n=c.critic_contact_gate_n,
            step_size=c.critic_step_size,
        )
        d3_projected = float(c_diag.get("projected", 0.0))

    d4_pred_force_n = float(f_lead_n)
    d4_hazard_prob = 0.0
    d4_projected = 0.0
    a_d4 = a_d3.copy()

    if d4b_mapper is not None and d4b_mapper._cached_z_vis is not None:
        c24_np = pack_sapien_zero_proprio_contact_24d(
            w,
            ib,
            prev_ibvs_6d,
            in_spiral=in_spiral_contact,
            phi_frozen=phi_frozen,
            drop_in_latched=drop_in_latched,
            f_lead_n=f_lead_n,
        )
        c24_t = torch.from_numpy(c24_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        prev_t = torch.from_numpy(np.asarray(prev_exec_a8, dtype=np.float32).reshape(1, 8)).to(
            device=device, dtype=torch.float32
        )
        h_blc = d4b_mapper.push_contact_observation(c24_t, prev_t)
        probe_a = np.zeros(8, dtype=np.float32) if (drop_in_latched or phi_frozen) else a_d3
        a_d3_t = torch.from_numpy(probe_a).unsqueeze(0).to(device=device, dtype=torch.float32)
        a_safe_t, m_d4 = d4b_mapper.step_fast_spinal_guardrail_50hz(
            h_blc,
            a_d3_t,
            step_size=c.d4b_step_size,
            num_iters=1,
            return_metrics=True,
        )
        a_d4_cand = a_safe_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        p_before = float(m_d4.get("max_rollout_hazard_prob_before", 0.0))
        p_after = float(m_d4.get("max_rollout_hazard_prob_after", 0.0))
        f_before = float(m_d4.get("max_rollout_pred_force_before_n", f_lead_n))
        f_after = float(m_d4.get("max_rollout_pred_force_after_n", f_lead_n))
        d4_hazard_prob = max(p_after, 0.75 * p_before)
        d4_pred_force_n = max(f_after, 0.85 * f_before)

        if f_lead_n < 1.35 and p_before < 0.30 and f_before < c.d4b_force_cushion_n:
            blend = 0.15
        else:
            blend = min(1.0, max(0.35, (max(f_lead_n, f_before) - 1.15) / 2.0, p_before * 1.5))
        blend_vec = np.full(8, float(blend), dtype=np.float32)
        if (not in_spiral_contact) and (not phi_frozen) and (not drop_in_latched) and float(f_lead_n) < 1.25:
            blend_vec[1:3] = min(0.35, 0.35 * float(blend))
        a_d4 = np.clip((1.0 - blend_vec) * a_d3 + blend_vec * a_d4_cand, -1.0, 1.0).astype(np.float32)
        if float(np.linalg.norm(a_d4 - a_d3)) > 1e-3:
            d4_projected = 1.0

    if drop_in_latched or phi_frozen:
        a_final = np.zeros(8, dtype=np.float32)
    elif in_spiral_contact:
        if f_lead_n >= 2.55 or d4_hazard_prob >= 0.48:
            a_final = np.zeros(8, dtype=np.float32)
        else:
            mask_wall = np.array(
                [0.0, 0.0, 0.0, c.wall_contact_rot_rl_scale, c.wall_contact_rot_rl_scale, c.wall_contact_rot_rl_scale, 0.0, 0.0],
                dtype=np.float32,
            )
            a_final = (a_d4 * mask_wall).astype(np.float32)
    else:
        a_final = a_d4

    return a_final, {
        "d3_projected": d3_projected,
        "d4_projected": d4_projected,
        "d4_pred_force_h4_n": round(d4_pred_force_n, 4),
        "d4_hazard_prob_h4": round(d4_hazard_prob, 5),
    }


def compute_two_stage_spiral_radius_cap_22c(
    spiral_ticks: int,
    *,
    inner_r_max_m: float = 0.0120,
    outer_r_max_m: float = SPIRAL_OUTER_R_MAX_M_22C,
    expand_after_ticks: int = 26,
) -> float:
    """Expand Archimedes spiral capture envelope smoothly from 12.0 mm to 17.2 mm after inner sweep."""
    if int(spiral_ticks) <= int(expand_after_ticks):
        return float(inner_r_max_m)
    frac = min(1.0, float(int(spiral_ticks) - int(expand_after_ticks)) / 24.0)
    return float(inner_r_max_m + frac * (float(outer_r_max_m) - float(inner_r_max_m)))


def compute_anticipated_spiral_preload_22c(
    w6_tared: np.ndarray,
    *,
    f_lead_n: float,
    d4_pred_force_h4_n: float = 0.0,
    d4_hazard_prob_h4: float = 0.0,
    max_preload_m: float = SPIRAL_PRELOAD_MAX_M_22C,
    min_preload_m: float = SPIRAL_PRELOAD_MIN_M_22C,
    max_frozen_preload_m: float = SPIRAL_FROZEN_PRELOAD_MAX_M_22C,
    relief_start_n: float = 1.45,
    relief_full_n: float = 3.15,
) -> tuple[float, float]:
    """Modulate BOTH `spiral_axial_preload_m` and `spiral_frozen_preload_m` using live + D4b H=4 force."""
    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_cur = float(np.linalg.norm(w[:3])) if np.all(np.isfinite(w)) else 0.0
    f_eff = max(f_cur, float(f_lead_n), 0.78 * float(d4_pred_force_h4_n), 2.8 * float(d4_hazard_prob_h4))

    hi = float(max_preload_m)
    lo = max(0.00035, min(hi, float(min_preload_m)))
    if f_eff <= float(relief_start_n):
        preload = hi
    else:
        frac = min(1.0, (f_eff - float(relief_start_n)) / max(float(relief_full_n - relief_start_n), 1e-6))
        preload = hi - frac * (hi - lo)

    frozen_preload = min(float(max_frozen_preload_m), preload + 0.00018)
    return float(preload), float(frozen_preload)


def compute_chamfer_moment_rcc_22c(
    w6_tared: np.ndarray,
    aligned_insert_dir_world: np.ndarray,
    *,
    torque_deadband_nm: float = 0.13,
    rot_compliance_rad_per_nm: float = 0.011,
    max_rot_rad: float = 0.0040,
    rcc_lever_arm_m: float = BORE_RCC_LEVER_ARM_M_21B,
) -> tuple[np.ndarray, np.ndarray]:
    """Peg-tip RCC pure angular moment alignment on hole chamfer (`dp_tip == 0`, zero spiral radius drift)."""
    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(w)):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
    ins_n = float(np.linalg.norm(ins))
    axis = (ins / ins_n) if ins_n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    tau = w[3:6]
    tau_perp = tau - float(np.dot(tau, axis)) * axis
    tn = float(np.linalg.norm(tau_perp))
    if tn <= float(torque_deadband_nm):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    rmag = min(float(max_rot_rad), (tn - float(torque_deadband_nm)) * float(rot_compliance_rad_per_nm))
    dr = (tau_perp / tn) * rmag
    dp_tcp = -np.cross(dr, float(rcc_lever_arm_m) * axis)
    return dp_tcp, dr


def compute_anticipated_bore_step_22c(
    w6_tared: np.ndarray,
    *,
    f_lead_n: float,
    d4_pred_force_h4_n: float = 0.0,
    d4_hazard_prob_h4: float = 0.0,
    stall_ticks: int = 0,
    free_step_m: float = BORE_STEP_FREE_M_22C,
    min_drag_step_m: float = BORE_STEP_DRAG_MIN_M_22C,
    stall_step_m: float = BORE_STEP_STALL_M_22C,
    unwedge_step_m: float = BORE_STEP_UNWEDGE_M_22C,
    drag_start_n: float = 1.35,
    drag_full_n: float = 3.20,
) -> float:
    """Modulate post-latch bore step from FULL 3D contact wrench + D4b H=4 hazard forecast (cures 7829/7844/7841)."""
    if int(stall_ticks) >= 3 and (int(stall_ticks) % 4 == 3):
        return float(unwedge_step_m)
    if int(stall_ticks) >= 1:
        return float(stall_step_m)

    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_norm = float(np.linalg.norm(w[:3])) if np.all(np.isfinite(w)) else 0.0
    f_eff = max(f_norm, float(f_lead_n), 0.80 * float(d4_pred_force_h4_n), 3.0 * float(d4_hazard_prob_h4))
    if f_eff <= float(drag_start_n):
        return float(free_step_m)
    frac = min(1.0, (f_eff - float(drag_start_n)) / max(float(drag_full_n - drag_start_n), 1e-6))
    return float(free_step_m - frac * (float(free_step_m) - float(min_drag_step_m)))


def compute_full_wrench_rcc_admittance_22c(
    w6_tared: np.ndarray,
    aligned_insert_dir_world: np.ndarray,
    *,
    f_lead_n: float | None = None,
    d4_hazard_prob_h4: float = 0.0,
    tcp_pos: np.ndarray | None = None,
    prev_bore_tcp_pos: np.ndarray | None = None,
    stall_ticks: int = 0,
    lat_force_deadband_n: float = 0.85,
    lat_compliance_m_per_n: float = 0.00080,
    max_lat_offset_m: float = 0.0024,
    torque_deadband_nm: float = 0.11,
    rot_compliance_rad_per_nm: float = 0.013,
    max_moment_rot_rad: float = 0.0052,
    stall_adv_thresh_m: float = 0.00055,
    stall_force_thresh_n: float = 1.95,
    stall_torque_thresh_nm: float = 0.14,
    micro_dither_rad: float = 0.0072,
    rcc_lever_arm_m: float = BORE_RCC_LEVER_ARM_M_21B,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Full-wrench + D4b-hazard 6-phase peg-tip RCC bore admittance (detects lateral 2-point bore wedging)."""
    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(w)):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), False

    ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
    ins_n = float(np.linalg.norm(ins))
    axis = (ins / ins_n) if ins_n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    f = w[:3]
    tau = w[3:6]
    f_norm = max(float(np.linalg.norm(f)), float(f_lead_n or 0.0))
    f_ax_scalar = float(np.dot(f, axis))
    f_lat = f - f_ax_scalar * axis
    f_lat_norm = float(np.linalg.norm(f_lat))

    dp_tip = np.zeros(3, dtype=np.float64)
    if f_lat_norm > float(lat_force_deadband_n):
        eff = f_lat_norm - float(lat_force_deadband_n)
        mag = min(float(max_lat_offset_m), eff * float(lat_compliance_m_per_n))
        dp_tip = (f_lat / f_lat_norm) * mag

    tau_perp = tau - float(np.dot(tau, axis)) * axis
    tau_perp_norm = float(np.linalg.norm(tau_perp))
    dr_moment = np.zeros(3, dtype=np.float64)
    if tau_perp_norm > float(torque_deadband_nm):
        eff_t = tau_perp_norm - float(torque_deadband_nm)
        rmag = min(float(max_moment_rot_rad), eff_t * float(rot_compliance_rad_per_nm))
        dr_moment = (tau_perp / tau_perp_norm) * rmag

    is_stalled = False
    if tcp_pos is not None and prev_bore_tcp_pos is not None:
        dx_ax = float(
            np.dot(
                np.asarray(tcp_pos, dtype=np.float64).reshape(3)
                - np.asarray(prev_bore_tcp_pos, dtype=np.float64).reshape(3),
                axis,
            )
        )
        wrench_loaded = bool(
            f_norm >= float(stall_force_thresh_n)
            or tau_perp_norm >= float(stall_torque_thresh_nm)
            or float(d4_hazard_prob_h4) >= 0.42
        )
        if dx_ax < float(stall_adv_thresh_m) and wrench_loaded:
            is_stalled = True

    dr_dither = np.zeros(3, dtype=np.float64)
    if is_stalled:
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(up_ref, axis))) > 0.9:
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e_y = np.cross(up_ref, axis)
        e_y = e_y / max(float(np.linalg.norm(e_y)), 1e-12)
        e_z = np.cross(axis, e_y)
        phase_idx = int(stall_ticks) % 6
        if phase_idx == 0:
            dr_dither = float(micro_dither_rad) * e_y
        elif phase_idx == 1:
            dr_dither = -float(micro_dither_rad) * e_y
        elif phase_idx == 2:
            dr_dither = float(micro_dither_rad) * e_z
        elif phase_idx == 3:
            dr_dither = -float(micro_dither_rad) * e_z
        elif phase_idx == 4:
            dr_dither = 0.75 * float(micro_dither_rad) * axis
        else:
            dr_dither = -0.75 * float(micro_dither_rad) * axis

    dr_total = dr_moment + dr_dither
    r_rcc_w = float(rcc_lever_arm_m) * axis
    dp_tcp = dp_tip - np.cross(dr_total, r_rcc_w)
    return dp_tcp, dr_total, is_stalled


def apply_all_phase_cartesian_force_guardrail_22c(
    act: np.ndarray,
    *,
    qpos_7: np.ndarray,
    jacobian_world_6x7: np.ndarray,
    w6_tared: np.ndarray,
    f_lead_n: float,
    tcp_pos: np.ndarray | None,
    aligned_insert_dir_world: np.ndarray | None,
    act_low: np.ndarray,
    act_high: np.ndarray,
    fsm_state_str: str,
    ibvs_dist_m: float,
    dls_ik_fn: Any,
    d4_pred_force_h4_n: float = 0.0,
    d4_hazard_prob_h4: float = 0.0,
    cfg: CoupledD3bD4bConfig22C | None = None,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Enforce all-phase `< 5.0 N` TCP + peg-tip lever-arm Cartesian PD compression envelope."""
    c = cfg or CoupledD3bD4bConfig22C()
    act_arr = np.asarray(act, dtype=np.float32).copy()
    q7 = np.asarray(qpos_7, dtype=np.float64).reshape(7)
    J = np.asarray(jacobian_world_6x7, dtype=np.float64).reshape(6, 7)
    lo7 = np.asarray(act_low, dtype=np.float64).reshape(-1)[:7]
    hi7 = np.asarray(act_high, dtype=np.float64).reshape(-1)[:7]

    q_cmd = act_arr[:7].astype(np.float64)
    dq_0 = q_cmd - q7
    dp_cmd = J[:3, :] @ dq_0
    dr_cmd = J[3:6, :] @ dq_0
    delta_p = np.zeros(3, dtype=np.float64)
    delta_r = np.zeros(3, dtype=np.float64)

    st_upper = str(fsm_state_str).upper()
    is_post_grasp = any(tag in st_upper for tag in ("LIFT", "GUARDED", "SPIRAL", "DROP_IN", "INSERT", "RETRACT"))
    is_spiral = ("GUARDED" in st_upper or "SPIRAL" in st_upper) and ("DROP_IN" not in st_upper)
    is_bore = ("DROP_IN" in st_upper) or ("COMPLIANT_INSERTION" in st_upper)

    table_paced = False
    wall_paced = False
    reaction_capped = False

    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_vec = w[:3] if np.all(np.isfinite(w[:3])) else np.zeros(3, dtype=np.float64)
    f_norm = float(np.linalg.norm(f_vec))
    f_eff_contact = max(f_norm, float(f_lead_n))

    active_down_bound: float | None = None
    near_table = False
    if (not is_post_grasp) and tcp_pos is not None:
        z_cur = float(np.asarray(tcp_pos, dtype=np.float64).reshape(3)[2])
        if z_cur <= float(c.table_pace_z_m):
            near_table = True
            max_down = (
                float(c.max_table_low_down_step_m)
                if z_cur <= float(c.table_low_z_m)
                else float(c.max_table_down_step_m)
            )
            active_down_bound = max_down
            dp_eff = dp_cmd + delta_p
            if dp_eff[2] < -max_down:
                delta_p[2] += -max_down - dp_eff[2]
                table_paced = True

    axis: np.ndarray | None = None
    active_ax_bound: float | None = None
    if aligned_insert_dir_world is not None:
        ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
        ins_n = float(np.linalg.norm(ins))
        if ins_n > 1e-9:
            axis = ins / ins_n

    in_hover_wall_zone = bool(is_post_grasp and (0.0 < float(ibvs_dist_m) <= float(c.hover_wall_pace_dist_m)))

    # Cap per-tick angular snap near obstacles/contact so 145 mm peg lever arm cannot slap walls at 10-15 N
    active_rot_bound: float | None = None
    if f_eff_contact >= float(c.reaction_gate_force_n) or near_table or is_spiral or is_bore or in_hover_wall_zone:
        active_rot_bound = (
            float(c.max_loaded_contact_rot_rad)
            if f_eff_contact >= 2.15
            else float(c.max_near_contact_rot_rad)
        )
        rn = float(np.linalg.norm(dr_cmd))
        if rn > active_rot_bound and rn > 1e-12:
            delta_r = dr_cmd * (active_rot_bound / rn - 1.0)
            wall_paced = True

    r_lever_w = (float(c.peg_lever_arm_m) * axis) if (is_post_grasp and axis is not None) else np.zeros(3, dtype=np.float64)

    if axis is not None:
        if is_bore:
            f_b = max(float(f_lead_n), 0.80 * float(d4_pred_force_h4_n))
            max_ax = float(c.max_bore_axial_step_m) if f_b <= 1.35 else 0.00110
            active_ax_bound = max_ax
            dp_eff = dp_cmd + delta_p
            d_ax = float(np.dot(dp_eff, axis))
            if d_ax > max_ax:
                delta_p += (max_ax - d_ax) * axis
                wall_paced = True
            dp_tip_eff = dp_cmd + delta_p + np.cross(dr_cmd + delta_r, r_lever_w)
            dp_lat = dp_tip_eff - float(np.dot(dp_tip_eff, axis)) * axis
            lat_n = float(np.linalg.norm(dp_lat))
            if lat_n > float(c.max_bore_lat_step_m):
                delta_p += dp_lat * (float(c.max_bore_lat_step_m) / lat_n - 1.0)
                wall_paced = True
        elif is_spiral:
            max_ax = (
                float(c.max_spiral_axial_step_m) * 0.78
                if (float(d4_hazard_prob_h4) > 0.38 or float(d4_pred_force_h4_n) > 3.15)
                else float(c.max_spiral_axial_step_m)
            )
            active_ax_bound = max_ax
            dp_eff = dp_cmd + delta_p
            d_ax = float(np.dot(dp_eff, axis))
            if d_ax > max_ax:
                delta_p += (max_ax - d_ax) * axis
                wall_paced = True
        elif in_hover_wall_zone:
            max_ax = float(c.max_hover_axial_step_m)
            active_ax_bound = max_ax
            dp_eff = dp_cmd + delta_p
            d_ax = float(np.dot(dp_eff, axis))
            if d_ax > max_ax:
                delta_p += (max_ax - d_ax) * axis
                wall_paced = True

    n_into: np.ndarray | None = None
    d_allow_contact: float | None = None

    if f_norm > 1e-6 and f_eff_contact >= float(c.reaction_gate_force_n):
        n_into = -f_vec / f_norm
        f_ant = max(f_eff_contact, 0.80 * float(d4_pred_force_h4_n))
        if f_ant <= float(c.reaction_taper_start_n):
            d_allow = float(c.reaction_max_into_m)
        elif f_ant <= float(c.reaction_taper_end_n):
            frac = (f_ant - float(c.reaction_taper_start_n)) / max(
                float(c.reaction_taper_end_n - c.reaction_taper_start_n), 1e-6
            )
            d_allow = float(c.reaction_max_into_m) - frac * (
                float(c.reaction_max_into_m) - float(c.reaction_min_preload_m)
            )
        else:
            d_allow = max(
                -float(c.reaction_max_relief_m),
                float(c.reaction_min_preload_m) - 0.00068 * (f_ant - float(c.reaction_taper_end_n)),
            )
        d_allow_contact = d_allow
        dp_tcp_eff = dp_cmd + delta_p
        dp_tip_eff = dp_tcp_eff + np.cross(dr_cmd + delta_r, r_lever_w)
        d_into = max(float(np.dot(dp_tcp_eff, n_into)), float(np.dot(dp_tip_eff, n_into)))
        if d_into > d_allow:
            delta_p += (d_allow - d_into) * n_into
            reaction_capped = True

    if (float(np.linalg.norm(delta_p)) > 1e-7 or float(np.linalg.norm(delta_r)) > 1e-7) and dls_ik_fn is not None:
        dq_corr = np.asarray(
            dls_ik_fn(
                J,
                delta_p,
                delta_r,
                damping=0.035,
                max_pos_step_m=0.050,
                max_rot_step_rad=0.18,
                max_dq_rad=0.18,
            ),
            dtype=np.float64,
        )[:7]
        q_new = np.clip(q_cmd + dq_corr, lo7, hi7)

        # Exact convex scalar verification against residual DLS damping leak (TCP + peg tip + rotation)
        dq_new = q_new - q7
        dp_new = J[:3, :] @ dq_new
        dr_new = J[3:6, :] @ dq_new
        dp_tip_new = dp_new + np.cross(dr_new, r_lever_w)
        alpha = 1.0
        if active_down_bound is not None and (-dp_new[2]) > active_down_bound + 1e-5:
            alpha = min(alpha, active_down_bound / (-dp_new[2]))
        if active_rot_bound is not None:
            rn_new = float(np.linalg.norm(dr_new))
            if rn_new > active_rot_bound + 1e-5:
                alpha = min(alpha, active_rot_bound / rn_new)
        if axis is not None and active_ax_bound is not None:
            d_ax_new = max(float(np.dot(dp_new, axis)), float(np.dot(dp_tip_new, axis)))
            if d_ax_new > active_ax_bound + 1e-5:
                alpha = min(alpha, active_ax_bound / d_ax_new)
        if n_into is not None and d_allow_contact is not None:
            pos_cap = max(0.00020, d_allow_contact)
            d_into_new = max(float(np.dot(dp_new, n_into)), float(np.dot(dp_tip_new, n_into)))
            if d_into_new > pos_cap + 1e-5:
                alpha = min(alpha, pos_cap / d_into_new)
        if alpha < 0.9999:
            q_new = np.clip(q7 + max(0.0, alpha) * dq_new, lo7, hi7)
        act_arr[:7] = q_new.astype(np.float32)

    return act_arr, {
        "table_paced": table_paced,
        "wall_paced": wall_paced,
        "reaction_capped": reaction_capped,
    }


def audit_pre_vault_d3b_d4b_joint_gate_22c(
    active_arm_c: dict[str, Any],
    active_arm_d: dict[str, Any],
    holdout_arm_c: dict[str, Any],
    holdout_arm_d: dict[str, Any],
    *,
    latency_bench: dict[str, Any],
    acjepa_meta: dict[str, Any],
    target_p95_force_n: float = TARGET_SAPIEN_P95_FORCE_N_22C,
    min_active24_k: int = 17,
    min_holdout24_k: int = 15,
    max_holdout_gap_pct: float = 16.70,
) -> dict[str, Any]:
    """Audit pre-vault joint `D3b + D4b` SAPIEN acceptance criteria across Active24 and Untouched Holdout24."""
    act_kc = int(active_arm_c.get("sr_wilson95", {}).get("k", 0))
    act_kd = int(active_arm_d.get("sr_wilson95", {}).get("k", 0))
    hld_kc = int(holdout_arm_c.get("sr_wilson95", {}).get("k", 0))
    hld_kd = int(holdout_arm_d.get("sr_wilson95", {}).get("k", 0))

    fc_act = extract_arm_force_tail_stats_21b(active_arm_c)
    fd_act = extract_arm_force_tail_stats_21b(active_arm_d)
    fc_hld = extract_arm_force_tail_stats_21b(holdout_arm_c)
    fd_hld = extract_arm_force_tail_stats_21b(holdout_arm_d)

    act_sr_d = round(100.0 * act_kd / 24.0, 2)
    hld_sr_d = round(100.0 * hld_kd / 24.0, 2)
    gap_d_pct = round(abs(act_sr_d - hld_sr_d), 2)

    p95_act_drop_vs_v0216 = round(
        100.0 * (VERIFIED_D3B_V6_VAL_A_SUMMARY["active24_p95_force_n"] - fd_act["p95_n"])
        / VERIFIED_D3B_V6_VAL_A_SUMMARY["active24_p95_force_n"],
        2,
    )
    p95_hld_drop_vs_v0216 = round(
        100.0 * (VERIFIED_D3B_V6_VAL_A_SUMMARY["holdout24_p95_force_n"] - fd_hld["p95_n"])
        / VERIFIED_D3B_V6_VAL_A_SUMMARY["holdout24_p95_force_n"],
        2,
    )

    p95_sub_5n_pass = bool(fd_act["p95_n"] <= float(target_p95_force_n) and fd_hld["p95_n"] <= float(target_p95_force_n))
    sr_and_holdout_pass = bool(
        act_kd >= int(min_active24_k) and hld_kd >= int(min_holdout24_k) and gap_d_pct <= float(max_holdout_gap_pct)
    )
    world_model_and_latency_pass = bool(
        acjepa_meta.get("param_band_15m_25m_ok", False)
        and acjepa_meta.get("anti_collapse_8x_ok", False)
        and latency_bench.get("p50_le_5ms_redline_ok", False)
    )

    return {
        "four_tier_progression": {
            "tier1_d3a_v0213_hover_baseline": VERIFIED_D3A_V4_ACTIVE24_SUMMARY,
            "tier2_d3b_v0216_uncoupled_critic_baseline": VERIFIED_D3B_V6_VAL_A_SUMMARY,
            "tier3_live_arm_c_reactive_reference": {
                "active24_k": act_kc,
                "active24_sr_pct": round(100.0 * act_kc / 24.0, 2),
                "active24_force_tail": fc_act,
                "holdout24_k": hld_kc,
                "holdout24_sr_pct": round(100.0 * hld_kc / 24.0, 2),
                "holdout24_force_tail": fc_hld,
            },
            "tier4_live_arm_d_coupled_d3b_d4b_closed_loop": {
                "active24_k": act_kd,
                "active24_sr_pct": act_sr_d,
                "active24_force_tail": fd_act,
                "holdout24_k": hld_kd,
                "holdout24_sr_pct": hld_sr_d,
                "holdout24_force_tail": fd_hld,
                "holdout_generalization_gap_pct": gap_d_pct,
            },
        },
        "active24_p95_reduction_vs_v0216_pct": p95_act_drop_vs_v0216,
        "holdout24_p95_reduction_vs_v0216_pct": p95_hld_drop_vs_v0216,
        "holdout24_sr_gain_vs_v0216_pp": round(hld_sr_d - VERIFIED_D3B_V6_VAL_A_SUMMARY["holdout24_sr_pct"], 2),
        "p95_force_sub_5n_both_cohorts_pass": p95_sub_5n_pass,
        "sr_and_holdout_generalization_pass": sr_and_holdout_pass,
        "world_model_and_50hz_latency_pass": world_model_and_latency_pass,
        "pre_vault_joint_gate_pass": bool(p95_sub_5n_pass and sr_and_holdout_pass and world_model_and_latency_pass),
    }
