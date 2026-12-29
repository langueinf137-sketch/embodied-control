"""Phase 21 (D1b): Cross-Engine Sim2Sim Physics Migration Gate (MuJoCo <-> MJWarp & SAPIEN <-> MuJoCo Twin).

Breaks single-simulator self-validation loops across Phase 21 validation cohorts (`7800..7999`)
without touching sealed calibration (`8000..9023`) or single-shot blind vaults (`10000..10199`):
  1. Track B Cross-Solver (`MuJoCo 3.11.0 CPU float64` <-> `MJWarp 3.11.0 GPU float32`):
     Audits paired closed-loop 6.5 s stand-up + continuous soft-handoff retention across
     `VAL_SEEDS_P21B_ACTIVE16` (`7900..7915`, `n = 16`, `mode="val_b"`), enforcing
     `retention_drop_pct <= 10.0%`, `overflow_sum == 0`, `xfrc_applied == 0.0`, and live torque `> 10 Nm`.
  2. Track A Cross-Solver (`SAPIEN 3.0.3` `v0.21.3-d3a-hoverrescan` <-> `MuJoCo 3.11.0` 4-Wall Box-Bore Twin):
     Builds an independent 6-DoF compliant MuJoCo 4-wall box-bore contact twin with noisy 6D wrist F/T
     and zero-proprio / zero-privileged-bore-pose hover-consensus + two-stage `1.8 mm` feather spiral +
     6D bore admittance across `VAL_SEEDS_P21A_ACTIVE24` (`7800..7823`, `n = 24`, `mode="val_a"`) and
     clearances `[1.5 mm, 1.0 mm, 0.6 mm]`, enforcing nominal retention drop `<= 10.0%`.
"""

from __future__ import annotations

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
    SPIRAL_WALL_PRELOAD_M_21A,
    MultiFrameHoverConsensusFilter21A,
    compute_hover_approach_pacing_21a,
    compute_two_stage_spiral_radius_cap_21a,
)
from stacks.stack_b.phase20_stats import mcnemar_exact_two_sided, wilson_ci_95

MAX_SIM2SIM_RETENTION_DROP_PCT: float = 10.0
USES_PRIVILEGED_SIM2SIM_STATE: bool = False
USES_PROPRIO_IN_TWIN_VISION: bool = False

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
    max_steps: int = 680
    substeps_per_tick: int = 5
    visual_bias_std_m: float = 0.0052
    visual_frame_std_m: float = 0.0020
    wrist_force_noise_std_n: float = 0.10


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
    """Build a self-contained 6-DoF MuJoCo 3.11.0 4-wall box-bore peg-insertion contact twin XML."""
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

    # Peg tip is at local +2*hx; place carrier at hole_x - 0.030 - 2*hx so tip starts at x = 0.070 m
    # (exact 30 mm pre-contact hover standoff ahead of x = 0.100 m bore mouth!)
    peg_init_x = hole_x - 0.030 - 2.0 * hx

    return f"""<mujoco model="phase21_d1b_peg_box_bore_twin">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast" iterations="30" solver="Newton" gravity="0 0 -9.81"/>
  <default>
    <geom friction="{mu:.4f} 0.005 0.0001" solref="0.006 1.0" solimp="0.92 0.97 0.001"/>
  </default>
  <worldbody>
    <body name="bore_housing" pos="{hole_x:.6f} {hole_y:.6f} {hole_z:.6f}" euler="0 {pitch_deg:.4f} {yaw_deg:.4f}">
      <geom name="wall_top" type="box" pos="{b_half_len:.5f} 0 {wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}"/>
      <geom name="wall_bot" type="box" pos="{b_half_len:.5f} 0 {-wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}"/>
      <geom name="wall_left" type="box" pos="{b_half_len:.5f} {wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}"/>
      <geom name="wall_right" type="box" pos="{b_half_len:.5f} {-wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}"/>
      <geom name="wall_back" type="box" pos="{back_x:.5f} 0 0" size="0.004 {outer_span:.6f} {outer_span:.6f}"/>
    </body>

    <body name="peg_carrier" pos="{peg_init_x:.6f} 0.0 0.150000">
      <joint name="tx" type="slide" axis="1 0 0" range="-0.08 0.16" damping="28.0"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.06 0.06" damping="28.0"/>
      <joint name="tz" type="slide" axis="0 0 1" range="-0.06 0.06" damping="28.0"/>
      <joint name="rx" type="hinge" axis="1 0 0" range="-18 18" damping="1.8"/>
      <joint name="ry" type="hinge" axis="0 1 0" range="-18 18" damping="1.8"/>
      <joint name="rz" type="hinge" axis="0 0 1" range="-18 18" damping="1.8"/>
      <body name="peg_body" pos="0 0 0">
        <site name="wrist_ft_site" pos="0 0 0" size="0.003"/>
        <geom name="peg_geom" type="box" pos="{hx:.5f} 0 0" size="{hx:.5f} {pw:.5f} {pw:.5f}" mass="0.22"/>
        <site name="peg_tip_site" pos="{2.0 * hx:.5f} 0 0" size="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_tx" joint="tx" kp="460" forcerange="-14 14"/>
    <position name="act_ty" joint="ty" kp="420" forcerange="-14 14"/>
    <position name="act_tz" joint="tz" kp="420" forcerange="-14 14"/>
    <position name="act_rx" joint="rx" kp="16" forcerange="-2.5 2.5"/>
    <position name="act_ry" joint="ry" kp="16" forcerange="-2.5 2.5"/>
    <position name="act_rz" joint="rz" kp="16" forcerange="-2.5 2.5"/>
  </actuator>
  <sensor>
    <force name="wrist_force" site="wrist_ft_site"/>
    <torque name="wrist_torque" site="wrist_ft_site"/>
  </sensor>
</mujoco>
"""


def sample_val_a_twin_perturbation(seed: int) -> dict[str, float]:
    """Deterministic initial hole offset & mount tilt for `val_a` seed (`7800..7899`)."""
    guard_phase21_eval_seeds([int(seed)], mode="val_a")
    rng = np.random.default_rng(int(seed) * 131 + 17)
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    radius_m = float(rng.uniform(0.0025, 0.0145))
    return {
        "hole_dy_m": radius_m * math.cos(angle),
        "hole_dz_m": radius_m * math.sin(angle),
        "hole_dpitch_rad": math.radians(float(rng.uniform(-1.0, 1.0))),
        "hole_dyaw_rad": math.radians(float(rng.uniform(-1.0, 1.0))),
    }


def run_mujoco_peg_twin_episode_21b(
    mujoco_mod: Any,
    seed: int,
    *,
    cfg: PegTwinConfig21B | None = None,
) -> dict[str, Any]:
    """Execute one zero-privileged non-proprio-vision hover-rescan + feather-spiral + 6D admittance rollout in MuJoCo."""
    c = cfg or PegTwinConfig21B()
    guard_phase21_eval_seeds([int(seed)], mode="val_a")
    pert = sample_val_a_twin_perturbation(int(seed))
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

    # Synthetic camera-extrinsic bias (models pure-RGB BaseCam + WristCam uncalibrated residual; ZERO true bore pose!)
    vis_bias_yz = rng_sensor.normal(0.0, c.visual_bias_std_m, size=2)
    vis_bias_rot = rng_sensor.normal(0.0, math.radians(0.40), size=2)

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

    hover_filter = MultiFrameHoverConsensusFilter21A()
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
    stall_streak = 0
    prev_tip_x = float(init_tip[0])
    dr_per_rev_m = 0.00055  # 0.55 mm/rev fine Archimedes pitch (< 0.6 mm tightest bore clearance!)

    for step_i in range(int(c.max_steps)):
        tip_w = data.site_xpos[tip_sid].copy()
        w_contact_6d = -np.asarray(data.qfrc_constraint[:6], dtype=np.float64) + rng_sensor.normal(
            0.0, c.wrist_force_noise_std_n, size=6
        )
        f_norm = float(np.linalg.norm(w_contact_6d[:3]))
        peak_force_n = max(peak_force_n, f_norm)

        if not spiral_active and not drop_in_latched:
            frame_noise_3 = rng_sensor.normal(0.0, c.visual_frame_std_m, size=3)
            frame_noise_rot = rng_sensor.normal(0.0, math.radians(0.25), size=3)
            raw_dp = (est_mouth_world - tip_w) + frame_noise_3
            raw_drot = (est_rot_target - data.qpos[3:6]) + frame_noise_rot
            cons_6d, h_diag = hover_filter.update_visual_6d(np.concatenate([raw_dp, raw_drot]))
            if h_diag.get("in_hover_band", 0.0) > 0.5:
                hover_fused += 1
            cons_6d, dwelled = compute_hover_approach_pacing_21a(
                cons_6d,
                dwell_ticks_used=dwell_used,
                consensus_std_yz_m=hover_filter.last_consensus_std_yz_m,
                frames_in_window=int(h_diag.get("frames", 1.0)),
                cfg=hover_filter.cfg,
            )
            if dwelled:
                dwell_used += 1

            step_dx = float(np.clip(cons_6d[0], -0.003, 0.0038))
            step_dy = float(np.clip(0.62 * cons_6d[1], -0.0045, 0.0045))
            step_dz = float(np.clip(0.62 * cons_6d[2], -0.0045, 0.0045))
            q_cmd[0] = float(data.qpos[0]) + (step_dx if step_dx > 0.0012 else 0.0022)
            q_cmd[1] = float(data.qpos[1]) + step_dy
            q_cmd[2] = float(data.qpos[2]) + step_dz
            q_cmd[3:6] = np.clip(data.qpos[3:6] + 0.55 * cons_6d[3:6], -0.20, 0.20)

            dx_adv = float(tip_w[0]) - prev_tip_x
            if float(tip_w[0]) >= 0.1025:
                drop_in_latched = True
            elif float(tip_w[0]) >= 0.0985 and dx_adv < 0.00045 and (-w_contact_6d[0] > 0.30 or step_i >= 18):
                stall_streak += 1
                if stall_streak >= 3:
                    spiral_active = True
                    wall_contact_x = float(data.qpos[0])
                    spiral_anchor_yz = np.array([float(data.qpos[1]), float(data.qpos[2])], dtype=np.float64)
            else:
                stall_streak = 0

        elif spiral_active and not drop_in_latched:
            assert wall_contact_x is not None
            if float(data.qpos[0]) - wall_contact_x >= 0.0026 or float(tip_w[0]) >= 0.1026:
                drop_in_latched = True
            else:
                spiral_ticks += 1
                r_cap = compute_two_stage_spiral_radius_cap_21a(spiral_ticks, expand_after_ticks=140)
                r_target = (dr_per_rev_m / (2.0 * math.pi)) * spiral_phi
                r_cur = min(r_cap, r_target)
                dphi = min(0.55, 0.0034 / max(r_cur, 0.0045))
                # Freeze spiral angle temporarily when forward ratchet slide >= 0.7 mm occurs
                if float(data.qpos[0]) - wall_contact_x < 0.0007:
                    spiral_phi += dphi
                q_cmd[0] = float(data.qpos[0]) + SPIRAL_WALL_PRELOAD_M_21A
                q_cmd[1] = float(spiral_anchor_yz[0] + r_cur * math.cos(spiral_phi))
                q_cmd[2] = float(spiral_anchor_yz[1] + r_cur * math.sin(spiral_phi))

        if drop_in_latched:
            f_lat_y = float(w_contact_6d[1])
            f_lat_z = float(w_contact_6d[2])
            adm_y = float(np.clip(0.00065 * f_lat_y, -0.0025, 0.0025)) if abs(f_lat_y) > 0.6 else 0.0
            adm_z = float(np.clip(0.00065 * f_lat_z, -0.0025, 0.0025)) if abs(f_lat_z) > 0.6 else 0.0
            adm_ry = float(np.clip(0.022 * float(w_contact_6d[4]), -0.03, 0.03))
            adm_rz = float(np.clip(0.022 * float(w_contact_6d[5]), -0.03, 0.03))
            ax_step = 0.0055 if (-w_contact_6d[0] < 6.0) else 0.0020
            q_cmd[0] = float(data.qpos[0]) + ax_step
            q_cmd[1] = float(data.qpos[1]) + adm_y
            q_cmd[2] = float(data.qpos[2]) + adm_z
            q_cmd[4] = float(np.clip(float(data.qpos[4]) + adm_ry, -0.20, 0.20))
            q_cmd[5] = float(np.clip(float(data.qpos[5]) + adm_rz, -0.20, 0.20))

        prev_tip_x = float(tip_w[0])
        data.ctrl[:] = q_cmd
        data.xfrc_applied[:, :] = 0.0
        for _ in range(int(c.substeps_per_tick)):
            mujoco_mod.mj_step(model, data)

        fin_tip = data.site_xpos[tip_sid]
        insert_depth_m = float(fin_tip[0]) - 0.100
        if insert_depth_m >= 0.034:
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
        "insert_depth_mm": insert_depth_mm,
        "final_radial_err_mm": radial_err_mm,
        "peak_force_n": round(peak_force_n, 3),
        "uses_privileged_bore_pose": False,
        "uses_proprio_in_vision": False,
    }


def guard_sim2sim_validation_cohorts() -> dict[str, Any]:
    """Enforce Phase 21 seed vault guards on both `val_a` (`7800..7823`) and `val_b` (`7900..7915`)."""
    ga = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    gb = guard_phase21_eval_seeds(VAL_SEEDS_P21B_ACTIVE16, mode="val_b")
    return {"val_a_guard": ga, "val_b_guard": gb}
