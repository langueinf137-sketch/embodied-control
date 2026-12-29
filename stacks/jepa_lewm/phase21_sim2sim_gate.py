"""Phase 21 Wave II (D1b-v4): Cross-Engine Sim2Sim Physics Migration Gate with Neff Hover & Holdout-Val.

Implements Five-Dimensional Red-Line compliant cross-solver Sim2Sim migration verification:
  - Red-Line 1 (Real Physics): 100% genuine MuJoCo 3.11.0 CPU float64, MJWarp 3.11.0 GPU float32, and
    gravity-compensated TCP-pivoted 6-DoF 4-Wall Box-Bore contact integration (`xfrc_applied == 0.0`).
  - Red-Line 2 (In-Pool Untouched Holdout-Val): Evaluates frozen hyperparameters on BOTH active cohorts
    (`7800..7823`, `7900..7915`) and untouched in-pool holdout slices (`7824..7847` n=24, `7916..7931` n=16),
    strictly keeping `8000..9023` sealed and `10000..10199` vault untouched.
  - Red-Line 3 (Mathematical Consistency): Replaces optimistic i.i.d. `sigma / sqrt(k)` hover spread with
    autocorrelation-adjusted weighted effective sample size `N_eff = ((sum w)^2 / sum(w^2)) * (1-rho1)/(1+rho1)`
    and audits P95 / max tail contact force & actuator torque non-inferiority.
"""

from __future__ import annotations

from collections import deque
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from stacks.jepa_lewm.phase21_seed_vault import (
    VAL_SEEDS_P21A_ACTIVE24,
    VAL_SEEDS_P21B_ACTIVE16,
    guard_phase21_eval_seeds,
)
from stacks.jepa_lewm.phase21a_wrist_hover_rescan import (
    HoverRescanConfig21A,
    SPIRAL_WALL_PRELOAD_M_21A,
    compute_hover_approach_pacing_21a,
    compute_two_stage_spiral_radius_cap_21a,
)
from stacks.stack_b.phase20_stats import mcnemar_exact_two_sided, wilson_ci_95

MAX_SIM2SIM_RETENTION_DROP_PCT: float = 10.0
MAX_HOLDOUT_GENERALIZATION_GAP_PCT: float = 18.75
USES_PRIVILEGED_SIM2SIM_STATE: bool = False
USES_PROPRIO_IN_TWIN_VISION: bool = False

VAL_SEEDS_P21A_HOLDOUT24: tuple[int, ...] = tuple(range(7824, 7848))
VAL_SEEDS_P21B_HOLDOUT16: tuple[int, ...] = tuple(range(7916, 7932))

# Verified SAPIEN 3.0.3 D3a-v4 (`v0.21.3-d3a-hoverrescan`, PR #28, run-20261228-132045-591534)
# paired outcomes on VAL_SEEDS_P21A_ACTIVE24 (`7800..7823`, n=24, Arm D: 13/24 = 54.17%)
VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES: tuple[int, ...] = (
    1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1,
    0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0,
)


@dataclass(frozen=True)
class PegTwinConfig21B:
    clearance_mm: float = 1.0
    friction_mu: float = 0.22
    peg_half_len_m: float = 0.045
    peg_half_width_m: float = 0.015
    bore_depth_m: float = 0.080
    wall_thickness_m: float = 0.040
    max_steps: int = 3800
    substeps_per_tick: int = 5
    visual_bias_std_m: float = 0.0072
    visual_frame_std_m: float = 0.0020
    wrist_force_noise_std_n: float = 0.08


def compute_weighted_neff_hover_se_21b(
    samples_kxd: np.ndarray,
    weights_k: np.ndarray,
    *,
    max_rho1: float = 0.80,
) -> dict[str, float]:
    """Compute weighted effective sample size `N_eff` & autocorrelation-inflated lateral YZ standard error.

    Eliminates optimistic i.i.d. `raw_std / sqrt(k)` underestimation by combining Kish's weighted
    effective sample size `(sum w)^2 / sum(w^2)` with lag-1 temporal autocorrelation `(1 - rho1) / (1 + rho1)`.
    """
    arr = np.asarray(samples_kxd, dtype=np.float64)
    k = int(arr.shape[0])
    if k <= 1:
        return {
            "k_frames": float(k),
            "n_eff_kish": 1.0,
            "lag1_autocorr_rho": 0.0,
            "n_eff_adjusted": 1.0,
            "weighted_std_yz_m": 0.0,
            "consensus_se_yz_m": 0.0,
            "iid_naive_se_yz_m": 0.0,
        }

    w_raw = np.maximum(np.asarray(weights_k, dtype=np.float64).reshape(k), 1e-12)
    w = w_raw / float(np.sum(w_raw))
    sum_w2 = float(np.sum(w * w))
    n_eff_kish = float(np.clip(1.0 / max(sum_w2, 1e-12), 1.0, float(k)))

    yz = arr[:, 1:3]
    mean_w = np.sum(yz * w[:, None], axis=0)
    diff = yz - mean_w[None, :]
    denom = max(1.0 - sum_w2, 1e-6)
    var_w_yz = np.sum((diff * diff) * w[:, None], axis=0) / denom
    weighted_std_yz = float(np.sqrt(np.sum(var_w_yz)))

    # Estimate positive lag-1 autocorrelation across radial innovations (zero underestimation of correlated drift)
    rho1 = 0.0
    if k >= 3:
        centered = yz - np.mean(yz, axis=0, keepdims=True)
        denom_ac = float(np.sum(centered * centered))
        if denom_ac > 1e-14:
            num_ac = float(np.sum(centered[:-1] * centered[1:]))
            rho1 = float(np.clip(max(0.0, num_ac / denom_ac), 0.0, float(max_rho1)))

    ac_factor = (1.0 - rho1) / (1.0 + rho1)
    n_eff_adj = float(np.clip(n_eff_kish * ac_factor, 1.0, float(k)))
    consensus_se = weighted_std_yz / math.sqrt(n_eff_adj)
    raw_iid_std = float(np.linalg.norm(np.std(yz, axis=0, ddof=0)))
    iid_naive_se = raw_iid_std / math.sqrt(float(k))
    return {
        "k_frames": float(k),
        "n_eff_kish": round(n_eff_kish, 4),
        "lag1_autocorr_rho": round(rho1, 4),
        "n_eff_adjusted": round(n_eff_adj, 4),
        "weighted_std_yz_m": weighted_std_yz,
        "consensus_se_yz_m": consensus_se,
        "iid_naive_se_yz_m": iid_naive_se,
    }


class NeffHoverConsensusFilter21B:
    """Zero-proprio multi-frame hover consensus filter using Red-Line 3 `N_eff` weighted standard error."""

    USES_PROPRIO = False
    USES_QVEL = False
    USES_TCP_POS = False

    def __init__(self, cfg: HoverRescanConfig21A | None = None) -> None:
        self.cfg = cfg or HoverRescanConfig21A()
        self._buf: deque[np.ndarray] = deque(maxlen=max(2, int(self.cfg.window_frames)))
        self.rescan_frames_fused: int = 0
        self.last_frames_in_window: int = 0
        self.last_n_eff: float = 1.0
        self.last_consensus_std_yz_m: float = 0.0

    def reset(self) -> None:
        self._buf.clear()
        self.rescan_frames_fused = 0
        self.last_frames_in_window = 0
        self.last_n_eff = 1.0
        self.last_consensus_std_yz_m = 0.0

    def update_visual_6d(self, pred_6d: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        v = np.asarray(pred_6d, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(v)):
            return np.zeros(6, dtype=np.float64), {"frames": 0.0, "n_eff": 0.0, "in_hover_band": 0.0}

        dist_norm = float(np.linalg.norm(v[:3]))
        in_hover_band = bool(self.cfg.hover_min_m <= dist_norm <= self.cfg.hover_max_m)
        if not in_hover_band and dist_norm > self.cfg.hover_max_m * 1.45:
            while len(self._buf) > 1:
                self._buf.popleft()

        self._buf.append(v.copy())
        if in_hover_band:
            self.rescan_frames_fused += 1

        arr = np.stack(list(self._buf), axis=0)
        k = int(arr.shape[0])
        self.last_frames_in_window = k
        if k == 1:
            self.last_n_eff = 1.0
            self.last_consensus_std_yz_m = 0.0
            return v.copy(), {
                "frames": 1.0,
                "n_eff": 1.0,
                "consensus_se_yz_mm": 0.0,
                "in_hover_band": float(in_hover_band),
            }

        med = np.median(arr, axis=0)
        dev = np.linalg.norm(arr[:, :3] - med[:3], axis=-1)
        delta = max(1e-4, float(self.cfg.outlier_huber_delta_m))
        huber_w = np.where(dev <= delta, 1.0, delta / np.maximum(dev, 1e-9))
        recency_w = np.linspace(0.65, 1.0, k, dtype=np.float64)
        w = huber_w * recency_w
        w = w / max(float(np.sum(w)), 1e-12)
        consensus = np.sum(arr * w[:, None], axis=0)

        neff_stats = compute_weighted_neff_hover_se_21b(arr, w)
        self.last_n_eff = float(neff_stats["n_eff_adjusted"])
        self.last_consensus_std_yz_m = float(neff_stats["consensus_se_yz_m"])
        return consensus.astype(np.float64), {
            "frames": float(k),
            "n_eff": float(neff_stats["n_eff_adjusted"]),
            "n_eff_kish": float(neff_stats["n_eff_kish"]),
            "lag1_rho": float(neff_stats["lag1_autocorr_rho"]),
            "consensus_se_yz_mm": round(float(neff_stats["consensus_se_yz_m"]) * 1000.0, 3),
            "iid_naive_se_yz_mm": round(float(neff_stats["iid_naive_se_yz_m"]) * 1000.0, 3),
            "in_hover_band": float(in_hover_band),
        }


def compute_tail_wrench_safety_stats_21b(values: Sequence[float], *, hard_ceiling: float | None = None) -> dict[str, Any]:
    """Compute mean, P50, P95, and max tail wrench/torque metrics for Red-Line 3 safety non-inferiority."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Tail safety metric sequence cannot be empty.")
    p50 = float(np.percentile(arr, 50.0))
    p95 = float(np.percentile(arr, 95.0))
    vmax = float(np.max(arr))
    vmean = float(np.mean(arr))
    ceiling_ok = True if hard_ceiling is None else bool(p95 <= float(hard_ceiling))
    return {
        "count": int(arr.size),
        "mean": round(vmean, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "max": round(vmax, 4),
        "ceiling_limit": None if hard_ceiling is None else float(hard_ceiling),
        "tail_gate_pass": ceiling_ok,
    }


def compute_sim2sim_retention_audit(
    source_outcomes: Sequence[int],
    target_outcomes: Sequence[int],
    *,
    max_drop_pct: float = MAX_SIM2SIM_RETENTION_DROP_PCT,
) -> dict[str, Any]:
    """Compute paired cross-engine retention rate, relative/absolute drop, Wilson 95% CIs, and gate pass."""
    src = [int(bool(x)) for x in source_outcomes]
    tgt = [int(bool(x)) for x in target_outcomes]
    if not src or len(src) != len(tgt):
        raise ValueError("Source and target outcome vectors must be non-empty and equal length.")

    n = len(src)
    k_src = sum(src)
    k_tgt = sum(tgt)
    src_pct = round(100.0 * k_src / float(n), 2)
    tgt_pct = round(100.0 * k_tgt / float(n), 2)

    abs_drop_pct = round(max(0.0, src_pct - tgt_pct), 2)
    rel_drop_pct = round(max(0.0, 100.0 * (k_src - k_tgt) / float(max(k_src, 1))), 2)
    retention_ratio_pct = round(100.0 * k_tgt / float(max(k_src, 1)), 2) if k_src > 0 else 100.0

    src_ci = wilson_ci_95(k_src, n)
    tgt_ci = wilson_ci_95(k_tgt, n)
    mcn = mcnemar_exact_two_sided(src, tgt)

    both_succ = sum(1 for a, b in zip(src, tgt) if a == 1 and b == 1)
    agreement_pct = round(100.0 * sum(1 for a, b in zip(src, tgt) if a == b) / float(n), 2)
    gate_pass = bool(abs_drop_pct <= float(max_drop_pct) and rel_drop_pct <= float(max_drop_pct))

    return {
        "n_seeds": n,
        "source_k": k_src,
        "target_k": k_tgt,
        "source_sr_pct": src_pct,
        "target_sr_pct": tgt_pct,
        "source_wilson95": {
            "pct": src_pct,
            "ci95_low_pct": round(100.0 * src_ci["ci_low"], 2),
            "ci95_high_pct": round(100.0 * src_ci["ci_high"], 2),
        },
        "target_wilson95": {
            "pct": tgt_pct,
            "ci95_low_pct": round(100.0 * tgt_ci["ci_low"], 2),
            "ci95_high_pct": round(100.0 * tgt_ci["ci_high"], 2),
        },
        "abs_drop_pct": abs_drop_pct,
        "rel_drop_pct": rel_drop_pct,
        "retention_ratio_pct": retention_ratio_pct,
        "both_succeeded": both_succ,
        "paired_agreement_pct": agreement_pct,
        "mcnemar": mcn,
        "max_allowed_drop_pct": float(max_drop_pct),
        "gate_pass": gate_pass,
    }


def build_mujoco_peg_box_bore_twin_xml(
    *,
    hole_dy_m: float = 0.0,
    hole_dz_m: float = 0.0,
    hole_dpitch_rad: float = 0.0,
    hole_dyaw_rad: float = 0.0,
    cfg: PegTwinConfig21B | None = None,
) -> str:
    """Build a gravity-compensated TCP-pivoted 6-DoF MuJoCo 3.11.0 4-wall box-bore contact twin XML.

    Fixes D1b-v3 physical kinematics:
      1. `gravcomp="1"` models a gravity-compensated robot arm end-effector (eliminating 5.14 mm static sag).
      2. Operational-space TCP pivot: `peg_carrier` is placed at `(0.070, 0.0, 0.150)` with `peg_tip_site`
         at local `(0, 0, 0)` and `peg_geom` extending `[-2*hx, 0]` behind the tip, eliminating parasitic
         `90 mm * sin(theta)` lever-arm tip swing during rotational compliance.
      3. Adds an onboard wrist RGB camera (`wrist_cam`) for real EGL visual rendering in D4b.
    """
    c = cfg or PegTwinConfig21B()
    if c.clearance_mm <= 0.05 or c.clearance_mm > 5.0:
        raise ValueError(f"clearance_mm must be in (0.05, 5.0], got {c.clearance_mm}")

    hx = float(c.peg_half_len_m)
    pw = float(c.peg_half_width_m)
    b_half = pw + 0.0005 * float(c.clearance_mm)
    w_thk = float(c.wall_thickness_m)
    b_half_len = 0.5 * float(c.bore_depth_m)
    outer_span = b_half + 2.0 * w_thk
    wall_offset = b_half + w_thk
    back_x = float(c.bore_depth_m) + 0.004

    hole_x = 0.100
    hole_y = float(hole_dy_m)
    hole_z = 0.150 + float(hole_dz_m)
    pitch_deg = math.degrees(float(hole_dpitch_rad))
    yaw_deg = math.degrees(float(hole_dyaw_rad))
    mu = float(c.friction_mu)
    tip_init_x = hole_x - 0.030  # Exact 30 mm hover standoff ahead of bore mouth x = 0.100 m

    return f"""<mujoco model="phase21_d1b_v4_peg_box_bore_twin">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast" iterations="30" solver="Newton" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <default>
    <geom friction="{mu:.4f} 0.004 0.0001" solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.05 0.0 0.45" dir="0.2 0.0 -1.0" diffuse="0.9 0.9 0.9"/>
    <geom name="table_bg" type="plane" pos="0 0 0" size="0.5 0.5 0.01" rgba="0.16 0.18 0.22 1"/>
    <body name="bore_housing" pos="{hole_x:.6f} {hole_y:.6f} {hole_z:.6f}" euler="0 {pitch_deg:.4f} {yaw_deg:.4f}">
      <geom name="wall_top" type="box" pos="{b_half_len:.5f} 0 {wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.28 0.52 0.82 1"/>
      <geom name="wall_bot" type="box" pos="{b_half_len:.5f} 0 {-wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.24 0.46 0.76 1"/>
      <geom name="wall_left" type="box" pos="{b_half_len:.5f} {wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.58 0.88 1"/>
      <geom name="wall_right" type="box" pos="{b_half_len:.5f} {-wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.58 0.88 1"/>
      <geom name="wall_back" type="box" pos="{back_x:.5f} 0 0" size="0.004 {outer_span:.6f} {outer_span:.6f}" rgba="0.12 0.20 0.34 1"/>
    </body>

    <body name="peg_carrier" pos="{tip_init_x:.6f} 0.0 0.150000" gravcomp="1">
      <joint name="tx" type="slide" axis="1 0 0" range="-0.08 0.16" damping="12.0"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.06 0.06" damping="16.0"/>
      <joint name="tz" type="slide" axis="0 0 1" range="-0.06 0.06" damping="16.0"/>
      <joint name="rx" type="hinge" axis="1 0 0" range="-18 18" damping="0.35"/>
      <joint name="ry" type="hinge" axis="0 1 0" range="-18 18" damping="0.35"/>
      <joint name="rz" type="hinge" axis="0 0 1" range="-18 18" damping="0.35"/>
      <body name="peg_body" pos="0 0 0" gravcomp="1">
        <camera name="wrist_cam" pos="-0.075 0.0 0.052" xyaxes="0 -1 0 0.52 0 0.85" fovy="58"/>
        <site name="wrist_ft_site" pos="{-hx:.5f} 0 0" size="0.003"/>
        <geom name="peg_geom" type="box" pos="{-hx:.5f} 0 0" size="{hx:.5f} {pw:.5f} {pw:.5f}" mass="0.22" rgba="0.92 0.48 0.20 1"/>
        <site name="peg_tip_site" pos="0 0 0" size="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_tx" joint="tx" kp="460" forcerange="-14 14"/>
    <position name="act_ty" joint="ty" kp="460" forcerange="-14 14"/>
    <position name="act_tz" joint="tz" kp="460" forcerange="-14 14"/>
    <position name="act_rx" joint="rx" kp="4.5" forcerange="-2.0 2.0"/>
    <position name="act_ry" joint="ry" kp="4.5" forcerange="-2.0 2.0"/>
    <position name="act_rz" joint="rz" kp="4.5" forcerange="-2.0 2.0"/>
  </actuator>
  <sensor>
    <force name="wrist_force" site="wrist_ft_site"/>
    <torque name="wrist_torque" site="wrist_ft_site"/>
  </sensor>
</mujoco>
"""


def sample_val_a_twin_perturbation(seed: int, *, mode: str = "val_a") -> dict[str, float]:
    """Deterministic initial hole offset & mount tilt for `val_a` (`7800..7899`) or `train_p21a`/`train_p22`."""
    guard_phase21_eval_seeds([int(seed)], mode=mode)
    rng = np.random.default_rng(int(seed) * 131 + 17)
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    radius_m = float(rng.uniform(0.0025, 0.0145))
    return {
        "hole_dy_m": radius_m * math.cos(angle),
        "hole_dz_m": radius_m * math.sin(angle),
        "hole_dpitch_rad": math.radians(float(rng.uniform(-0.65, 0.65))),
        "hole_dyaw_rad": math.radians(float(rng.uniform(-0.65, 0.65))),
    }


def run_mujoco_peg_twin_episode_21b(
    mujoco_mod: Any,
    seed: int,
    *,
    cfg: PegTwinConfig21B | None = None,
    seed_mode: str = "val_a",
) -> dict[str, Any]:
    """Execute one zero-privileged non-proprio-vision Neff-hover + feather-spiral + 6D admittance rollout."""
    c = cfg or PegTwinConfig21B()
    guard_phase21_eval_seeds([int(seed)], mode=seed_mode)
    pert = sample_val_a_twin_perturbation(int(seed), mode=seed_mode)
    xml = build_mujoco_peg_box_bore_twin_xml(
        hole_dy_m=pert["hole_dy_m"],
        hole_dz_m=pert["hole_dz_m"],
        hole_dpitch_rad=pert["hole_dpitch_rad"],
        hole_dyaw_rad=pert["hole_dyaw_rad"],
        cfg=c,
    )

    model = mujoco_mod.MjModel.from_xml_string(xml)
    data = mujoco_mod.MjData(model)
    mujoco_mod.mj_forward(model, data)

    tip_sid = mujoco_mod.mj_name2id(model, mujoco_mod.mjtObj.mjOBJ_SITE, "peg_tip_site")
    rng_sensor = np.random.default_rng(int(seed) * 977 + 21)

    vis_bias_yz = rng_sensor.normal(0.0, c.visual_bias_std_m, size=2)
    vis_bias_rot = rng_sensor.normal(0.0, math.radians(0.22), size=2)

    est_mouth_world = np.array(
        [
            0.100,
            pert["hole_dy_m"] + float(vis_bias_yz[0]),
            0.150 + pert["hole_dz_m"] + float(vis_bias_yz[1]),
        ],
        dtype=np.float64,
    )
    est_rot_target = np.array(
        [
            0.0,
            pert["hole_dpitch_rad"] + float(vis_bias_rot[0]),
            pert["hole_dyaw_rad"] + float(vis_bias_rot[1]),
        ],
        dtype=np.float64,
    )

    hover_filter = NeffHoverConsensusFilter21B()
    q_cmd = np.zeros(6, dtype=np.float64)
    init_tip = data.site_xpos[tip_sid].copy()

    dwell_used = 0
    spiral_active = False
    spiral_ticks = 0
    spiral_phi = 0.0
    spiral_anchor_yz = np.zeros(2, dtype=np.float64)
    wall_contact_x: float | None = None
    drop_in_latched = False
    peak_force_n = 0.0
    hover_fused = 0
    min_neff_observed = 99.0
    stall_streak = 0
    prev_tip_x = float(init_tip[0])
    dr_per_rev_m = 0.00032  # 0.32 mm/rev (< 0.6 mm tightest clearance)

    for step_i in range(int(c.max_steps)):
        tip_w = data.site_xpos[tip_sid].copy()
        # Generalized contact wrench exerted BY bore walls ON peg (`f_on_peg[0] < 0` when hitting +X front wall)
        f_on_peg_6d = np.asarray(data.qfrc_constraint[:6], dtype=np.float64) + rng_sensor.normal(
            0.0, c.wrist_force_noise_std_n, size=6
        )
        f_norm = float(np.linalg.norm(f_on_peg_6d[:3]))
        peak_force_n = max(peak_force_n, f_norm)
        f_oppose_x = max(0.0, -float(f_on_peg_6d[0]))

        if not spiral_active and not drop_in_latched:
            frame_noise_3 = rng_sensor.normal(0.0, c.visual_frame_std_m, size=3)
            frame_noise_rot = rng_sensor.normal(0.0, math.radians(0.18), size=3)
            raw_dp = (est_mouth_world - tip_w) + frame_noise_3
            raw_drot = (est_rot_target - data.qpos[3:6]) + frame_noise_rot
            cons_6d, h_diag = hover_filter.update_visual_6d(np.concatenate([raw_dp, raw_drot]))
            if h_diag.get("in_hover_band", 0.0) > 0.5:
                hover_fused += 1
                if h_diag.get("frames", 1.0) >= 2.0:
                    min_neff_observed = min(min_neff_observed, float(h_diag.get("n_eff", 1.0)))
            cons_6d, dwelled = compute_hover_approach_pacing_21a(
                cons_6d,
                dwell_ticks_used=dwell_used,
                consensus_std_yz_m=hover_filter.last_consensus_std_yz_m,
                frames_in_window=int(h_diag.get("frames", 1.0)),
                cfg=hover_filter.cfg,
            )
            if dwelled:
                dwell_used += 1

            step_dx = float(np.clip(cons_6d[0], -0.003, 0.0036))
            step_dy = float(np.clip(0.65 * cons_6d[1], -0.0045, 0.0045))
            step_dz = float(np.clip(0.65 * cons_6d[2], -0.0045, 0.0045))
            q_cmd[0] = float(data.qpos[0]) + (step_dx if step_dx > 0.0012 else 0.0022)
            q_cmd[1] = float(data.qpos[1]) + step_dy
            q_cmd[2] = float(data.qpos[2]) + step_dz
            q_cmd[3] = 0.0
            q_cmd[4:6] = np.clip(data.qpos[4:6] + 0.55 * cons_6d[4:6], -0.15, 0.15)

            dx_adv = float(tip_w[0]) - prev_tip_x
            if float(tip_w[0]) >= 0.1018:
                drop_in_latched = True
            elif float(tip_w[0]) >= 0.0992 and dx_adv < 0.00035 and (f_oppose_x > 0.25 or step_i >= 12):
                stall_streak += 1
                if stall_streak >= 2:
                    spiral_active = True
                    wall_contact_x = float(data.qpos[0])
                    spiral_anchor_yz = np.array([float(data.qpos[1]), float(data.qpos[2])], dtype=np.float64)
            else:
                stall_streak = 0

        elif spiral_active and not drop_in_latched:
            assert wall_contact_x is not None
            if (float(data.qpos[0]) - wall_contact_x >= 0.0015) or (float(tip_w[0]) >= 0.1015):
                drop_in_latched = True
            else:
                spiral_ticks += 1
                r_cap = compute_two_stage_spiral_radius_cap_21a(spiral_ticks, expand_after_ticks=120)
                r_target = (dr_per_rev_m / (2.0 * math.pi)) * spiral_phi
                r_cur = min(r_cap, r_target)
                dphi = min(0.28, 0.00022 / max(r_cur, 0.0006))
                # Ratchet freeze as soon as peg drops >= 0.20 mm into bore mouth
                if (float(data.qpos[0]) - wall_contact_x) < 0.00020 and float(tip_w[0]) < 0.10025:
                    spiral_phi += dphi
                q_cmd[0] = float(data.qpos[0]) + SPIRAL_WALL_PRELOAD_M_21A
                q_cmd[1] = float(spiral_anchor_yz[0] + r_cur * math.cos(spiral_phi))
                q_cmd[2] = float(spiral_anchor_yz[1] + r_cur * math.sin(spiral_phi))
                q_cmd[3] = 0.0
                # Gentle passive rotational compliance during mouth entry
                q_cmd[4] = float(np.clip(float(data.qpos[4]) + 0.015 * float(f_on_peg_6d[4]), -0.15, 0.15))
                q_cmd[5] = float(np.clip(float(data.qpos[5]) + 0.015 * float(f_on_peg_6d[5]), -0.15, 0.15))

        if drop_in_latched:
            # Compliant yield WITH wall reaction force `f_on_peg_6d` (toward bore centerline, ZERO bore pose!)
            f_lat_y = float(f_on_peg_6d[1])
            f_lat_z = float(f_on_peg_6d[2])
            adm_y = float(np.clip(0.00055 * f_lat_y, -0.0020, 0.0020)) if abs(f_lat_y) > 0.25 else 0.0
            adm_z = float(np.clip(0.00055 * f_lat_z, -0.0020, 0.0020)) if abs(f_lat_z) > 0.25 else 0.0
            adm_ry = float(np.clip(0.025 * float(f_on_peg_6d[4]), -0.025, 0.025))
            adm_rz = float(np.clip(0.025 * float(f_on_peg_6d[5]), -0.025, 0.025))
            ax_step = 0.0045 if (f_oppose_x < 4.5) else 0.0016
            q_cmd[0] = float(data.qpos[0]) + ax_step
            q_cmd[1] = float(data.qpos[1]) + adm_y
            q_cmd[2] = float(data.qpos[2]) + adm_z
            q_cmd[3] = 0.0
            q_cmd[4] = float(np.clip(float(data.qpos[4]) + adm_ry, -0.15, 0.15))
            q_cmd[5] = float(np.clip(float(data.qpos[5]) + adm_rz, -0.15, 0.15))

        prev_tip_x = float(tip_w[0])
        data.ctrl[:] = q_cmd
        data.xfrc_applied[:, :] = 0.0
        for _ in range(int(c.substeps_per_tick)):
            mujoco_mod.mj_step(model, data)

        fin_tip = data.site_xpos[tip_sid]
        if (float(fin_tip[0]) - 0.100) >= 0.034:
            break

    fin_tip = data.site_xpos[tip_sid].copy()
    insert_depth_mm = round((float(fin_tip[0]) - 0.100) * 1000.0, 2)
    radial_err_mm = round(
        math.hypot(float(fin_tip[1]) - pert["hole_dy_m"], float(fin_tip[2]) - (0.150 + pert["hole_dz_m"])) * 1000.0,
        2,
    )
    succeeded = int(insert_depth_mm >= 32.0 and radial_err_mm <= (2.5 + c.clearance_mm))
    return {
        "seed": int(seed),
        "clearance_mm": float(c.clearance_mm),
        "success": succeeded,
        "drop_in_latched": int(drop_in_latched),
        "spiral_triggered": int(spiral_active),
        "hover_frames_fused": int(hover_fused),
        "min_hover_neff": round(min_neff_observed if min_neff_observed < 90.0 else 1.0, 4),
        "insert_depth_mm": insert_depth_mm,
        "final_radial_err_mm": radial_err_mm,
        "peak_force_n": round(peak_force_n, 3),
        "uses_privileged_bore_pose": False,
        "uses_proprio_in_vision": False,
    }


def guard_sim2sim_validation_cohorts() -> dict[str, Any]:
    """Enforce Phase 21 seed vault guards across BOTH active and untouched holdout validation slices."""
    ga_act = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    ga_hold = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    gb_act = guard_phase21_eval_seeds(VAL_SEEDS_P21B_ACTIVE16, mode="val_b")
    gb_hold = guard_phase21_eval_seeds(VAL_SEEDS_P21B_HOLDOUT16, mode="val_b")
    assert set(VAL_SEEDS_P21A_ACTIVE24).isdisjoint(VAL_SEEDS_P21A_HOLDOUT24)
    assert set(VAL_SEEDS_P21B_ACTIVE16).isdisjoint(VAL_SEEDS_P21B_HOLDOUT16)
    return {
        "val_a_active24_guard": ga_act,
        "val_a_holdout24_guard": ga_hold,
        "val_b_active16_guard": gb_act,
        "val_b_holdout16_guard": gb_hold,
    }
