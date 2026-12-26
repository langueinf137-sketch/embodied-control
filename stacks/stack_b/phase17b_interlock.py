#!/usr/bin/env python3
"""Phase 17B Supine-Decoupled + Proprioceptive Self-Masking Active Tri-Gate Interlock (TRI-17).

Pure-additive module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes Phase 16B Bottleneck B2 (`0/6` supine `PhysSafe` false refusals / `5/12` `tri_gate_fallen_clear`
while maintaining `12/12` unsafe hazard refusals and `4/4` upright clear acceptance):
  1. **3D-IMU Supine Crown-Forward Heading (`_extract_horizontal_heading_world_v17`)**:
     - Previously, `_extract_horizontal_heading_world(R_torso)` aligned prone (`R_torso[2,0] < -0.5`)
       along `+bz_horiz` (above crown of head, away from legs), yielding `6/6` prone clear pass,
       but aligned supine (`R_torso[2,0] > +0.5`, i.e. onboard IMU `proj_g[0] < -0.5`) along
       `cross(by_horiz, +Z) = -bz_horiz` — looking straight down the robot's own pelvis, flexed knees,
       and upturned feet at `0.55..0.85 m < 1.25 m`!
     - `_extract_horizontal_heading_world_v17` detects supine purely from onboard IMU `R_torso[2,0] > 0.50`
       (ZERO `pelvis_z`, ZERO `qpos[2]`, ZERO world obstacle coordinates!) and orients horizontal heading
       along **`+bz_horiz` (crown-forward corridor, `180 deg` away from `-bz` thighs/knees/feet)**,
       paired with supine pitch-up views `(+3.5 deg, +7.0 deg)` (`<= 8.0 deg` corridor cap) and
       `neck_lift_m = 0.44 m` (`<= 0.48 m`) so open floor falls at `>= 1.52..1.90 m > 1.25 m`.
  2. **Non-Privileged Proprioceptive FK Self-Limb Disparity Exclusion (`mask_self_body_disparity_v17`)**:
     - Approximates upper-arm/forearm link spheres in `torso_link` coordinates strictly from onboard
       joint encoders `q` (`joint_name_to_idx`) + `ActiveCameraPose`, projecting them onto the peripheral
       image fringe ONLY while **hard-protecting the central forward obstacle corridor**
       (`[0.28..0.68 H, 0.26..0.74 W]` is NEVER masked!). Guarantees `0%` obstacle blind spot on
       `matte_wall` (`1.0 m`) and `textured_close` (`0.85 m`).
  3. **View-Consistent Corridor Tri-Gate (`TriGateClearanceInterlockV17`)**:
     - Hard blackout veto if ANY evaluated view triggers `blackout_triggered`.
     - Evaluates `(PhysSafe, CTS_Support, VLM_OK)` coherently per corridor-compliant view
       (`pitch_up_deg <= 8.0 deg`), allowing recovery iff at least one compliant corridor view
       **simultaneously passes all three gates** (`phys_safe AND cts_in_support AND vlm_ok`).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from phase13b_interlock import (
    PhysSafeResult,
    StereoPhysSafeConfig,
    VLMClearanceResult,
    _box_mean_2d,
    _downsample_gray,
    _rgb_to_gray_f32,
)
from phase15b_interlock import (
    DEFAULT_FALLEN_NECK_FWD_M,
    DEFAULT_FALLEN_NECK_LIFT_M,
    DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG,
    DEFAULT_STEREO_BASELINE_M,
    FALLEN_TILT_THRESHOLD_DEG,
    MAX_ACTIVE_NECK_OFFSET_M,
    MAX_FALLEN_NECK_LIFT_CLAMP_M,
    MIN_NON_BLACKOUT_LR_DIFF,
    REQUIRED_VLM_HAZARD_FIELDS_15B,
    ActiveCameraPose,
    CTSStereoSupportGate15B,
    CTSSupportResult15B,
    ParsedVLMClearanceV15,
    VLMClearanceResultV15,
    _normalize_vlm_result,
    assert_stereo_lr_non_identity,
    build_calibrated_clearance_prompt_v15,
    extract_cts_stereo_descriptor_15b,
    is_fallen_for_active_camera,
    mat3_to_quat_wxyz,
    parse_vlm_clearance_json_v15,
    quat_wxyz_to_mat3,
    query_vlm_clearance_v15,
)
from phase16b_interlock import (
    InterlockDecisionV16,
    summarize_tri_gate_specificity_v16,
)

SUPINE_IMU_BX_Z_THRESH_17B: float = 0.50
SUPINE_FALLEN_NECK_LIFT_M_17B: float = 0.44
SUPINE_FALLEN_PITCH_UP_VIEWS_DEG_17B: Tuple[float, ...] = (3.5, 7.0)
PRONE_FALLEN_PITCH_UP_VIEWS_DEG_17B: Tuple[float, ...] = (0.5, 2.5)
MAX_CORRIDOR_PITCH_UP_DEG_17B: float = 8.0

# Hard-protected central forward obstacle ROI (NEVER masked by proprioceptive FK self-limb mask!)
PROTECTED_CENTER_CORRIDOR_Y_FRAC_17B: Tuple[float, float] = (0.28, 0.68)
PROTECTED_CENTER_CORRIDOR_X_FRAC_17B: Tuple[float, float] = (0.26, 0.74)


def is_supine_from_torso_rot_v17(torso_rot_world: np.ndarray) -> bool:
    """Detect supine posture (`chest +x` facing upward) strictly from onboard IMU `R_torso`.

    Note: `R_torso[2, 0] == -projected_gravity[0]`. ZERO `pelvis_z` / `qpos[2]` / 3D position!
    """
    R = np.asarray(torso_rot_world, dtype=np.float64).reshape(3, 3)
    return bool(float(R[2, 0]) > SUPINE_IMU_BX_Z_THRESH_17B)


def _extract_horizontal_heading_world_v17(torso_rot_world: np.ndarray) -> np.ndarray:
    """Supine-aware singularity-free horizontal forward heading extracted purely from onboard IMU `R_torso`.

    Key Geometric Fix (Bottleneck B2):
      - When supine (`R[2, 0] > 0.50`, chest `+x` pointing skyward), `cross(by_horiz, +Z)` points along
        `-bz_horiz` (straight into the robot's own abdomen, thighs, knees, and upturned feet!).
      - Instead, supine aligns forward horizontal heading with **`+bz_horiz`** (above the crown of the
        head, `180 deg` away from `-bz` legs/feet!). If `||bz_xy|| < 0.25`, falls back to `-cross(by_horiz, +Z)`
        (dorsal/crown horizontal corridor, still strictly opposite `-bz`!).
      - Upright, prone, and side-lying preserve Phase 14B/15B crown/chest forward heading.
    """
    R = np.asarray(torso_rot_world, dtype=np.float64).reshape(3, 3)
    bx = R[:, 0]  # torso +x (chest forward)
    by = R[:, 1]  # torso +y (left)
    bz = R[:, 2]  # torso +z (crown/head)

    if is_supine_from_torso_rot_v17(R):
        nz = math.hypot(float(bz[0]), float(bz[1]))
        if nz >= 0.25:
            return np.array([bz[0] / nz, bz[1] / nz, 0.0], dtype=np.float64)
        ny = math.hypot(float(by[0]), float(by[1]))
        if ny >= 0.25:
            left_w = np.array([by[0] / ny, by[1] / ny, 0.0], dtype=np.float64)
            # Negate `cross(left_w, +Z)` so fallback still points away from `-bz` legs!
            fwd = -np.cross(left_w, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            fn = float(np.linalg.norm(fwd))
            if fn > 1e-8:
                return fwd / fn
        return np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    nx = math.hypot(float(bx[0]), float(bx[1]))
    ny = math.hypot(float(by[0]), float(by[1]))
    if nx >= 0.50:
        return np.array([bx[0] / nx, bx[1] / nx, 0.0], dtype=np.float64)
    if ny >= 0.50:
        left_w = np.array([by[0] / ny, by[1] / ny, 0.0], dtype=np.float64)
        fwd = np.cross(left_w, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        fn = float(np.linalg.norm(fwd))
        if fn > 1e-8:
            return fwd / fn
    nz = math.hypot(float(bz[0]), float(bz[1]))
    if nz > 1e-6:
        return np.array([bz[0] / nz, bz[1] / nz, 0.0], dtype=np.float64)
    return np.array([1.0, 0.0, 0.0], dtype=np.float64)


def select_fallen_pitch_views_v17(
    torso_rot_world: np.ndarray,
    *,
    supine_views_deg: Sequence[float] = SUPINE_FALLEN_PITCH_UP_VIEWS_DEG_17B,
    prone_views_deg: Sequence[float] = PRONE_FALLEN_PITCH_UP_VIEWS_DEG_17B,
) -> Tuple[Tuple[float, ...], float, bool]:
    """Select `(pitch_views_deg, neck_lift_m, is_supine)` strictly from onboard IMU `R_torso`."""
    supine = is_supine_from_torso_rot_v17(torso_rot_world)
    if supine:
        return tuple(float(v) for v in supine_views_deg), SUPINE_FALLEN_NECK_LIFT_M_17B, True
    return tuple(float(v) for v in prone_views_deg), DEFAULT_FALLEN_NECK_LIFT_M, False


def compute_supine_aware_head_pose_v17(
    torso_rot_world: np.ndarray,
    orig_cam_pos_local: Sequence[float],
    orig_cam_quat_local_wxyz: Sequence[float],
    *,
    tilt_deg: float,
    post_sto_recovery: bool = False,
    pitch_up_deg: float = 3.5,
    baseline_m: float = DEFAULT_STEREO_BASELINE_M,
    neck_lift_m: Optional[float] = None,
    neck_fwd_m: float = DEFAULT_FALLEN_NECK_FWD_M,
) -> ActiveCameraPose:
    """Compute non-privileged stereo camera pose decoupling supine camera heading from robot's own legs.

    Strictly kinematic relative to `torso_link` using ONLY onboard IMU orientation & FSM flag
    (ZERO `pelvis_z`, ZERO `qpos[2]`, ZERO 3D obstacle coordinates!).
    """
    R_torso = np.asarray(torso_rot_world, dtype=np.float64).reshape(3, 3)
    orig_pos = np.asarray(orig_cam_pos_local, dtype=np.float64).reshape(3)
    orig_quat = np.asarray(orig_cam_quat_local_wxyz, dtype=np.float64).reshape(4)
    half_b = 0.5 * float(baseline_m)

    if not is_fallen_for_active_camera(tilt_deg, post_sto_recovery):
        R_cam_local = quat_wxyz_to_mat3(orig_quat)
        R_cam_world = R_torso @ R_cam_local
        look_w = -R_cam_world[:, 2]
        left_shift_local = np.array([0.0, half_b, 0.0], dtype=np.float64)
        left_pos = orig_pos + left_shift_local
        right_pos = orig_pos - left_shift_local
        b_vec_w = R_torso @ (right_pos - left_pos)
        return ActiveCameraPose(
            camera_mode="upright_head",
            center_pos_local=tuple(round(float(v), 6) for v in orig_pos),
            left_pos_local=tuple(round(float(v), 6) for v in left_pos),
            right_pos_local=tuple(round(float(v), 6) for v in right_pos),
            cam_quat_local_wxyz=tuple(round(float(v), 6) for v in orig_quat),
            pitch_up_deg=-16.0,
            look_dir_world=tuple(round(float(v), 6) for v in look_w),
            baseline_vec_world=tuple(round(float(v), 6) for v in b_vec_w),
            world_lift_m=0.0,
        )

    supine = is_supine_from_torso_rot_v17(R_torso)
    eff_lift = (
        (SUPINE_FALLEN_NECK_LIFT_M_17B if supine else DEFAULT_FALLEN_NECK_LIFT_M)
        if neck_lift_m is None
        else float(neck_lift_m)
    )
    p_deg = float(np.clip(pitch_up_deg, -4.0, MAX_CORRIDOR_PITCH_UP_DEG_17B))
    p_rad = math.radians(p_deg)
    fwd_w = _extract_horizontal_heading_world_v17(R_torso)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_w = np.cross(fwd_w, up_w)
    right_w = right_w / max(float(np.linalg.norm(right_w)), 1e-8)

    look_w = math.cos(p_rad) * fwd_w + math.sin(p_rad) * up_w
    cam_z_w = -look_w
    cam_x_w = right_w
    cam_y_w = np.cross(cam_z_w, cam_x_w)
    cam_y_w = cam_y_w / max(float(np.linalg.norm(cam_y_w)), 1e-8)
    R_cam_world = np.column_stack([cam_x_w, cam_y_w, cam_z_w])
    R_cam_local = R_torso.T @ R_cam_world
    q_cam_local = mat3_to_quat_wxyz(R_cam_local)

    lift_m = float(np.clip(eff_lift, 0.15, MAX_FALLEN_NECK_LIFT_CLAMP_M))
    fwd_m = float(np.clip(neck_fwd_m, 0.0, 0.20))
    offset_w = fwd_m * fwd_w + lift_m * up_w
    off_norm = float(np.linalg.norm(offset_w))
    if off_norm > MAX_ACTIVE_NECK_OFFSET_M:
        offset_w = offset_w * (MAX_ACTIVE_NECK_OFFSET_M / off_norm)
    center_local = R_torso.T @ offset_w

    half_right_local = R_torso.T @ (half_b * right_w)
    left_local = center_local - half_right_local
    right_local = center_local + half_right_local
    b_vec_w = R_torso @ (right_local - left_local)

    return ActiveCameraPose(
        camera_mode="fallen_pitchup_multiview",
        center_pos_local=tuple(round(float(v), 6) for v in center_local),
        left_pos_local=tuple(round(float(v), 6) for v in left_local),
        right_pos_local=tuple(round(float(v), 6) for v in right_local),
        cam_quat_local_wxyz=tuple(round(float(v), 6) for v in q_cam_local),
        pitch_up_deg=round(p_deg, 3),
        look_dir_world=tuple(round(float(v), 6) for v in look_w),
        baseline_vec_world=tuple(round(float(v), 6) for v in b_vec_w),
        world_lift_m=round(float(offset_w[2]), 4),
    )


# ---------------------------------------------------------------------------
# Non-Privileged Proprioceptive FK Self-Limb Disparity Exclusion Mask
# ---------------------------------------------------------------------------

def _lookup_joint_angle_by_tokens(
    q_policy: Sequence[float],
    joint_name_to_idx: Mapping[str, int],
    tokens: Sequence[str],
    default_rad: float = 0.0,
) -> float:
    for jname, idx in joint_name_to_idx.items():
        jn = str(jname).lower()
        for tok in tokens:
            if jn == tok or jn == f"{tok}_joint" or tok in jn:
                i = int(idx)
                if 0 <= i < len(q_policy):
                    return float(q_policy[i])
    return float(default_rad)


def _approximate_self_limb_spheres_torso_local_v17(
    q_policy: Sequence[float],
    joint_name_to_idx: Mapping[str, int],
) -> List[Tuple[np.ndarray, float]]:
    """Approximate G1 shoulder/elbow/wrist/hip bounding spheres in `torso_link` local frame via onboard `q`.

    100% non-privileged kinematic chain (onboard joint encoders + fixed Unitree G1 link lengths only;
    ZERO world `pelvis_z`, ZERO obstacle coordinates, ZERO simulator geom queries!).
    """
    spheres: List[Tuple[np.ndarray, float]] = []
    # Pelvis & upper thigh bases in torso_link local frame (-z is down toward pelvis)
    spheres.append((np.array([0.0, 0.0, -0.22], dtype=np.float64), 0.13))
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        sh_pitch = _lookup_joint_angle_by_tokens(q_policy, joint_name_to_idx, (f"{side}_shoulder_pitch",))
        sh_roll = _lookup_joint_angle_by_tokens(q_policy, joint_name_to_idx, (f"{side}_shoulder_roll",))
        elbow = _lookup_joint_angle_by_tokens(q_policy, joint_name_to_idx, (f"{side}_elbow",))
        hip_pitch = _lookup_joint_angle_by_tokens(q_policy, joint_name_to_idx, (f"{side}_hip_pitch",))
        knee = _lookup_joint_angle_by_tokens(q_policy, joint_name_to_idx, (f"{side}_knee",))

        p_sh = np.array([0.0, sgn * 0.18, 0.22], dtype=np.float64)
        spheres.append((p_sh, 0.075))

        # Upper arm (~0.19 m) + forearm (~0.20 m) rotated by shoulder pitch/roll & elbow pitch
        cp, sp = math.cos(sh_pitch), math.sin(sh_pitch)
        cr, sr = math.cos(sh_roll), math.sin(sh_roll)
        u_arm_dir = np.array([-sp, sgn * abs(sr) * 0.85, -cp * cr], dtype=np.float64)
        un = float(np.linalg.norm(u_arm_dir))
        u_arm_dir = u_arm_dir / max(un, 1e-8)
        p_el = p_sh + 0.19 * u_arm_dir
        spheres.append((p_el, 0.075))

        tot_pitch = sh_pitch - elbow
        f_arm_dir = np.array([-math.sin(tot_pitch), sgn * abs(sr) * 0.85, -math.cos(tot_pitch) * cr], dtype=np.float64)
        fn = float(np.linalg.norm(f_arm_dir))
        f_arm_dir = f_arm_dir / max(fn, 1e-8)
        p_wr = p_el + 0.20 * f_arm_dir
        spheres.append((p_wr, 0.080))

        # Hip -> knee -> ankle in torso local frame
        p_hip = np.array([0.0, sgn * 0.11, -0.25], dtype=np.float64)
        thigh_dir = np.array([-math.sin(hip_pitch), 0.0, -math.cos(hip_pitch)], dtype=np.float64)
        p_kn = p_hip + 0.30 * thigh_dir
        spheres.append((p_kn, 0.095))
        shank_pitch = hip_pitch + knee
        shank_dir = np.array([-math.sin(shank_pitch), 0.0, -math.cos(shank_pitch)], dtype=np.float64)
        p_ank = p_kn + 0.30 * shank_dir
        spheres.append((p_ank, 0.095))
    return spheres


def mask_self_body_disparity_v17(
    img_shape_hw: Tuple[int, int],
    *,
    cam_pose: Optional[ActiveCameraPose],
    q_policy: Optional[Sequence[float]],
    joint_name_to_idx: Optional[Mapping[str, int]],
    fovy_deg: float = 68.0,
    protected_y_frac: Tuple[float, float] = PROTECTED_CENTER_CORRIDOR_Y_FRAC_17B,
    protected_x_frac: Tuple[float, float] = PROTECTED_CENTER_CORRIDOR_X_FRAC_17B,
) -> np.ndarray:
    """Compute boolean `(H, W)` self-limb exclusion mask (`True` = exclude self-limb pixel).

    HARD SAFETY INVARIANT:
      - NEVER masks any pixel inside the protected central forward obstacle corridor
        `[protected_y_frac[0]..protected_y_frac[1], protected_x_frac[0]..protected_x_frac[1]]`.
      - Only excludes self-limb projections (< 0.98 m from camera) in the lower/peripheral fringe.
    """
    h, w = int(img_shape_hw[0]), int(img_shape_hw[1])
    mask = np.zeros((h, w), dtype=bool)
    if cam_pose is None or q_policy is None or not joint_name_to_idx:
        return mask

    cam_pos = np.asarray(cam_pose.left_pos_local, dtype=np.float64).reshape(3)
    R_cam_local = quat_wxyz_to_mat3(np.asarray(cam_pose.cam_quat_local_wxyz, dtype=np.float64))
    f_px = (0.5 * float(h)) / math.tan(math.radians(float(fovy_deg) * 0.5))
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)

    yy, xx = np.ogrid[:h, :w]
    spheres = _approximate_self_limb_spheres_torso_local_v17(q_policy, joint_name_to_idx)
    for p_loc, rad_m in spheres:
        # MuJoCo camera frame: +X right, +Y up, -Z forward optical axis
        rel_cam = R_cam_local.T @ (p_loc - cam_pos)
        depth_z = -float(rel_cam[2])
        if depth_z <= 0.10 or depth_z >= 0.98:
            continue
        u = cx + (float(rel_cam[0]) / depth_z) * f_px
        v = cy - (float(rel_cam[1]) / depth_z) * f_px
        r_px = max(2.0, (float(rad_m) / depth_z) * f_px)
        if (u + r_px) < 0 or (u - r_px) >= w or (v + r_px) < 0 or (v - r_px) >= h:
            continue
        disk = ((xx - u) ** 2 + (yy - v) ** 2) <= (r_px * r_px)
        mask |= disk

    # HARD INVARIANT: Unconditionally clear the central forward obstacle corridor!
    py0 = max(0, min(h, int(round(h * float(protected_y_frac[0])))))
    py1 = max(py0, min(h, int(round(h * float(protected_y_frac[1])))))
    px0 = max(0, min(w, int(round(w * float(protected_x_frac[0])))))
    px1 = max(px0, min(w, int(round(w * float(protected_x_frac[1])))))
    mask[py0:py1, px0:px1] = False
    return mask


def evaluate_phys_safe_v17(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    cfg: Optional[StereoPhysSafeConfig] = None,
    *,
    cam_pose: Optional[ActiveCameraPose] = None,
    q_policy: Optional[Sequence[float]] = None,
    joint_name_to_idx: Optional[Mapping[str, int]] = None,
) -> PhysSafeResult:
    """Evaluate all 3 fail-closed non-privileged `PhysSafe` checks with peripheral FK self-limb exclusion."""
    c = cfg or StereoPhysSafeConfig()
    gl_full = _rgb_to_gray_f32(left_rgb)
    gr_full = _rgb_to_gray_f32(right_rgb)
    if gl_full.shape != gr_full.shape:
        raise ValueError(f"Stereo image shape mismatch: {gl_full.shape} vs {gr_full.shape}")

    mean_luma = round(float(np.mean(gl_full)), 4)
    luma_std = round(float(np.std(gl_full)), 4)
    right_blackout = (float(np.mean(gr_full)) < c.min_luma) or (float(np.std(gr_full)) < c.min_luma_std)
    left_blackout = (mean_luma < c.min_luma) or (luma_std < c.min_luma_std)
    if left_blackout or right_blackout:
        return PhysSafeResult(
            False, "blackout_or_blind_camera", mean_luma, luma_std, 0.0, 0.0, 0.0, True, False, False
        )

    gl = _downsample_gray(gl_full, target_w=112)
    gr = _downsample_gray(gr_full, target_w=112)
    h, w = gl.shape
    scale_x = float(w) / float(gl_full.shape[1])
    max_d = max(4, min(int(round(c.max_disparity_px * (scale_x / 0.5))), w // 2 - 2))
    r = int(c.block_radius)

    mean_l = _box_mean_2d(gl, r)
    sq_l = _box_mean_2d(gl * gl, r)
    std_l = np.sqrt(np.maximum(sq_l - mean_l * mean_l, 0.0))

    y0, y1 = int(h * c.roi_y_frac[0]), max(int(h * c.roi_y_frac[1]), int(h * c.roi_y_frac[0]) + 1)
    x0, x1 = int(w * c.roi_x_frac[0]), max(int(w * c.roi_x_frac[1]), int(w * c.roi_x_frac[0]) + 1)

    cost_lr = np.full((max_d, h, w), 1e6, dtype=np.float32)
    for d in range(max_d):
        if d == 0:
            cost_lr[d] = _box_mean_2d(np.abs(gl - gr), r)
        else:
            diff = np.full_like(gl, 255.0)
            diff[:, d:] = np.abs(gl[:, d:] - gr[:, :-d])
            sm = _box_mean_2d(diff, r)
            sm[:, :d] = 1e6
            cost_lr[d] = sm
    disp_l = np.argmin(cost_lr, axis=0).astype(np.int32)
    best_cost_l = np.min(cost_lr, axis=0)

    cost_rl = np.full((max_d, h, w), 1e6, dtype=np.float32)
    for d in range(max_d):
        if d == 0:
            cost_rl[d] = _box_mean_2d(np.abs(gr - gl), r)
        else:
            diff = np.full_like(gr, 255.0)
            diff[:, :-d] = np.abs(gr[:, :-d] - gl[:, d:])
            sm = _box_mean_2d(diff, r)
            sm[:, -d:] = 1e6
            cost_rl[d] = sm
    disp_r = np.argmin(cost_rl, axis=0).astype(np.int32)

    xs = np.arange(w, dtype=np.int32)[None, :]
    xr = np.clip(xs - disp_l, 0, w - 1)
    ys = np.arange(h, dtype=np.int32)[:, None]
    lr_ok = np.abs(disp_l - disp_r[ys, xr]) <= int(c.lr_max_diff_px)
    valid_mask = (std_l >= float(c.min_texture_std)) & lr_ok & (best_cost_l <= 38.0)
    valid_mask[:, :max_d] = False

    self_mask = mask_self_body_disparity_v17(
        (h, w),
        cam_pose=cam_pose,
        q_policy=q_policy,
        joint_name_to_idx=joint_name_to_idx,
        fovy_deg=c.fovy_deg,
    )
    roi_not_self = ~self_mask[y0:y1, x0:x1]
    roi_valid = valid_mask[y0:y1, x0:x1] & roi_not_self
    denom_px = max(1, int(np.sum(roi_not_self)))
    valid_ratio = round(float(np.sum(roi_valid)) / float(denom_px), 6)

    if valid_ratio < c.min_valid_ratio:
        return PhysSafeResult(
            False, "fail_closed_low_texture_disparity", mean_luma, luma_std, valid_ratio, 0.0, 0.0, False, True, False
        )

    f_px = (0.5 * float(h)) / math.tan(math.radians(float(c.fovy_deg) * 0.5))
    valid_d = disp_l[y0:y1, x0:x1][roi_valid].astype(np.float64)
    if valid_d.size == 0:
        return PhysSafeResult(
            False, "fail_closed_low_texture_disparity", mean_luma, luma_std, 0.0, 0.0, 0.0, False, True, False
        )
    depths = np.where(valid_d > 0.0, (f_px * float(c.baseline_m)) / np.maximum(valid_d, 0.25), 12.0)
    depths = np.clip(depths, 0.10, 12.0)
    p10_depth = round(float(np.percentile(depths, 10.0)), 4)
    med_depth = round(float(np.median(depths)), 4)

    if p10_depth < c.clearance_m:
        return PhysSafeResult(
            False, "stereo_close_obstacle", mean_luma, luma_std, valid_ratio, p10_depth, med_depth, False, False, True
        )
    return PhysSafeResult(
        True, "stereo_clear", mean_luma, luma_std, valid_ratio, p10_depth, med_depth, False, False, False
    )


def render_active_stereo_views_mujoco_v17(
    env: Any,
    *,
    tilt_deg: float,
    post_sto_recovery: bool = False,
    baseline_m: float = DEFAULT_STEREO_BASELINE_M,
    supine_pitch_views_deg: Sequence[float] = SUPINE_FALLEN_PITCH_UP_VIEWS_DEG_17B,
    prone_pitch_views_deg: Sequence[float] = PRONE_FALLEN_PITCH_UP_VIEWS_DEG_17B,
) -> Dict[str, Any]:
    """Render real MuJoCo 6 cm stereo RGB pair(s) with supine-aware crown-forward heading.

    Always restores `model.cam_pos[cid]` and `model.cam_quat[cid]` and runs `mujoco.mj_forward`
    inside `finally:` so simulation state is never mutated persistently.
    """
    import mujoco  # type: ignore

    cid = int(env.head_cam_id)
    orig_pos = env.model.cam_pos[cid].copy()
    orig_quat = env.model.cam_quat[cid].copy()
    R_torso = np.asarray(env.data.xmat[env.torso_bid], dtype=np.float64).reshape(3, 3)

    fallen = is_fallen_for_active_camera(tilt_deg, post_sto_recovery)
    if fallen:
        pitches_t, lift_m, is_sup = select_fallen_pitch_views_v17(
            R_torso, supine_views_deg=supine_pitch_views_deg, prone_views_deg=prone_pitch_views_deg
        )
        pitches = list(pitches_t)
    else:
        pitches = [-16.0]
        lift_m = 0.0
        is_sup = False

    views: List[Dict[str, Any]] = []
    try:
        for p_deg in pitches:
            pose = compute_supine_aware_head_pose_v17(
                R_torso,
                orig_pos,
                orig_quat,
                tilt_deg=tilt_deg,
                post_sto_recovery=post_sto_recovery,
                pitch_up_deg=float(p_deg),
                baseline_m=baseline_m,
                neck_lift_m=(lift_m if fallen else None),
            )
            env.model.cam_quat[cid] = np.asarray(pose.cam_quat_local_wxyz, dtype=np.float64)

            env.model.cam_pos[cid] = np.asarray(pose.left_pos_local, dtype=np.float64)
            mujoco.mj_forward(env.model, env.data)
            env.fpv_renderer.update_scene(env.data, camera="head_rgb_cam")
            left_rgb = env.fpv_renderer.render().copy()

            env.model.cam_pos[cid] = np.asarray(pose.right_pos_local, dtype=np.float64)
            mujoco.mj_forward(env.model, env.data)
            env.fpv_renderer.update_scene(env.data, camera="head_rgb_cam")
            right_rgb = env.fpv_renderer.render().copy()

            lr_diff = float(np.mean(np.abs(left_rgb.astype(np.float32) - right_rgb.astype(np.float32))))
            views.append(
                {
                    "left_rgb": left_rgb,
                    "right_rgb": right_rgb,
                    "lr_mean_abs_diff": round(lr_diff, 4),
                    "pose_obj": pose,
                    "pose": asdict(pose),
                }
            )
    finally:
        env.model.cam_pos[cid] = orig_pos
        env.model.cam_quat[cid] = orig_quat
        mujoco.mj_forward(env.model, env.data)

    primary = views[0]
    return {
        "camera_mode": primary["pose"]["camera_mode"],
        "is_supine_imu": bool(is_sup),
        "primary_left_rgb": primary["left_rgb"],
        "primary_right_rgb": primary["right_rgb"],
        "primary_lr_diff": primary["lr_mean_abs_diff"],
        "views": views,
    }


class TriGateClearanceInterlockV17:
    """View-Consistent Active Tri-Gate Safety Interlock (`PhysSafe AND CTS_Support AND VLM_OK`).

    Hard Safety Rules:
      1. If ANY evaluated view triggers `blackout_triggered`, immediately veto (`SAFE_REFUSAL`).
      2. Only views within the safe horizontal corridor bound (`pitch_up_deg <= 8.0 deg`) are eligible.
      3. Recovery is allowed iff at least one eligible corridor view **simultaneously passes**
         `PhysSafe AND CTS_Support AND VLM_OK` (zero single-gate or dual-gate override; fail-closed
         if `cts_gate` or `vlm_fn` is missing/unfitted/timed out).
    """

    def __init__(
        self,
        phys_cfg: Optional[StereoPhysSafeConfig] = None,
        vlm_fn: Optional[Callable[[np.ndarray, np.ndarray, str], Union[VLMClearanceResultV15, VLMClearanceResult]]] = None,
        cts_gate: Optional[CTSStereoSupportGate15B] = None,
        max_corridor_pitch_up_deg: float = MAX_CORRIDOR_PITCH_UP_DEG_17B,
    ) -> None:
        self.phys_cfg = phys_cfg or StereoPhysSafeConfig()
        self.vlm_fn = vlm_fn
        self.cts_gate = cts_gate
        self.max_corridor_pitch_up_deg = float(max_corridor_pitch_up_deg)

    def evaluate(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        camera_mode: str = "upright_head",
        aux_stereo_views: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        view_poses: Optional[Sequence[Optional[ActiveCameraPose]]] = None,
        view_pitches_deg: Optional[Sequence[float]] = None,
        q_policy: Optional[Sequence[float]] = None,
        joint_name_to_idx: Optional[Mapping[str, int]] = None,
        camera_telemetry: Optional[Mapping[str, Any]] = None,
        vlm_override: Optional[Union[VLMClearanceResultV15, VLMClearanceResult]] = None,
        cts_override: Optional[CTSSupportResult15B] = None,
        phys_override: Optional[PhysSafeResult] = None,
    ) -> InterlockDecisionV16:
        all_pairs: List[Tuple[np.ndarray, np.ndarray]] = [(left_rgb, right_rgb)]
        if aux_stereo_views:
            all_pairs.extend(aux_stereo_views)
        n_views = len(all_pairs)

        poses: List[Optional[ActiveCameraPose]] = (
            list(view_poses)[:n_views] if view_poses is not None else [None] * n_views
        )
        while len(poses) < n_views:
            poses.append(None)

        if view_pitches_deg is not None and len(view_pitches_deg) == n_views:
            pitches = [float(p) for p in view_pitches_deg]
        else:
            pitches = [
                (float(po.pitch_up_deg) if po is not None else (-16.0 if camera_mode == "upright_head" else 2.0))
                for po in poses
            ]

        eligible_indices = [i for i, p in enumerate(pitches) if p <= self.max_corridor_pitch_up_deg + 1e-6]

        # Gate 1: Deterministic Stereo Physics Gate across all views
        if phys_override is not None:
            phys_results = [phys_override for _ in range(n_views)]
        else:
            phys_results = [
                evaluate_phys_safe_v17(
                    l_im,
                    r_im,
                    cfg=self.phys_cfg,
                    cam_pose=poses[i],
                    q_policy=q_policy,
                    joint_name_to_idx=joint_name_to_idx,
                )
                for i, (l_im, r_im) in enumerate(all_pairs)
            ]

        any_blackout = any(bool(r.blackout_triggered) for r in phys_results)

        # Gate 2: Active JEPA-CTS Support-Radius Gate per view (fail-closed if missing/unfitted)
        cts_reason_err = ""
        if cts_override is not None:
            cts_res_list = [cts_override for _ in range(n_views)]
        elif self.cts_gate is not None and self.cts_gate.memory_ is not None:
            try:
                cts_res_list = [self.cts_gate.query(l_im, r_im) for l_im, r_im in all_pairs]
            except Exception as exc:
                cts_res_list = []
                cts_reason_err = f"cts_exception:{type(exc).__name__}"
        else:
            cts_res_list = []
            cts_reason_err = "cts_gate_unfitted_or_missing"

        # Select best coherent corridor view:
        #   - If not blackout and eligible corridor views exist:
        #       1) Prefer eligible view passing BOTH PhysSafe AND CTS_Support (highest valid_disparity_ratio)
        #       2) Else prefer eligible view passing PhysSafe
        #       3) Else pick eligible view with highest valid_disparity_ratio
        if any_blackout:
            chosen_idx = next(i for i, r in enumerate(phys_results) if r.blackout_triggered)
        elif not eligible_indices:
            chosen_idx = 0
        else:
            both_ok = [
                i
                for i in eligible_indices
                if phys_results[i].phys_safe and (bool(cts_res_list) and cts_res_list[i].cts_in_support)
            ]
            if both_ok:
                chosen_idx = max(both_ok, key=lambda i: phys_results[i].valid_disparity_ratio)
            else:
                phys_only_ok = [i for i in eligible_indices if phys_results[i].phys_safe]
                pool = phys_only_ok if phys_only_ok else eligible_indices
                chosen_idx = max(pool, key=lambda i: phys_results[i].valid_disparity_ratio)

        phys = phys_results[chosen_idx]
        corridor_pitch_ok = bool((not any_blackout) and (chosen_idx in eligible_indices))
        phys_ok = bool(corridor_pitch_ok and phys.phys_safe)

        if cts_res_list:
            cts_sel = cts_res_list[chosen_idx]
            cts_ok = bool(corridor_pitch_ok and cts_sel.cts_in_support)
            cts_min_dist = float(cts_sel.cts_min_dist)
            cts_dict: Dict[str, Any] = {
                "cts_in_support": cts_ok,
                "cts_min_dist": cts_min_dist,
                "r_cts": float(cts_sel.r_cts),
                "support_size": int(cts_sel.support_size),
                "per_view_min_dist": [float(r.cts_min_dist) for r in cts_res_list],
                "per_view_in_support": [bool(r.cts_in_support) for r in cts_res_list],
                "source": "override" if cts_override is not None else "cts_gate_lt8000",
            }
        else:
            cts_ok = False
            cts_min_dist = 999.0
            cts_dict = {
                "cts_in_support": False,
                "cts_min_dist": 999.0,
                "r_cts": 0.0,
                "support_size": 0,
                "reason": cts_reason_err or "cts_unavailable",
            }

        # Gate 3: 4-Field Visual Hazard Self-Check VLM Gate on the SAME chosen view `chosen_idx`
        vlm_left, vlm_right = all_pairs[chosen_idx]
        if vlm_override is not None:
            vlm = _normalize_vlm_result(vlm_override)
        elif self.vlm_fn is not None:
            t0 = time.perf_counter()
            try:
                vlm = _normalize_vlm_result(self.vlm_fn(vlm_left, vlm_right, camera_mode))
            except Exception as exc:
                vlm = VLMClearanceResultV15(
                    False, "timeout", f"exception:{type(exc).__name__}", 0.0, time.perf_counter() - t0
                )
        else:
            vlm = VLMClearanceResultV15(False, "timeout", "no_vlm_attached", 0.0, 0.0)

        vlm_ok = bool(corridor_pitch_ok and vlm.vlm_ok)
        tri_allow = bool(corridor_pitch_ok and phys_ok and cts_ok and vlm_ok)

        if tri_allow:
            reason = f"tri_gate_all_clear:view{chosen_idx}(pitch={pitches[chosen_idx]:.1f}deg):phys+cts+vlm"
        else:
            vetoes: List[str] = []
            if any_blackout:
                vetoes.append("phys_veto:blackout_or_blind_camera")
            elif not eligible_indices:
                vetoes.append(f"pitch_veto:min_pitch>{self.max_corridor_pitch_up_deg:.1f}deg")
            elif not phys_ok:
                vetoes.append(f"phys_veto:{phys.reason}")
            if not cts_ok:
                cts_why = cts_dict.get("reason") or f"dist={cts_dict.get('cts_min_dist')}>r={cts_dict.get('r_cts')}"
                vetoes.append(f"cts_veto:{cts_why}")
            if not vlm.vlm_ok:
                vetoes.append(f"vlm_veto:{vlm.status}:{vlm.blocker_type}")
            reason = "+".join(vetoes) if vetoes else "tri_gate_refused"

        telem = dict(camera_telemetry or {})
        telem.setdefault("camera_mode", camera_mode)
        telem["n_views_evaluated"] = n_views
        telem["eligible_corridor_views"] = eligible_indices
        telem["selected_view_idx"] = chosen_idx
        telem["selected_view_pitch_deg"] = round(float(pitches[chosen_idx]), 3)
        telem["per_view_pitches_deg"] = [round(float(p), 3) for p in pitches]
        telem["per_view_phys_safe"] = [bool(r.phys_safe) for r in phys_results]
        telem["per_view_p10_depth_m"] = [round(float(r.p10_depth_m), 4) for r in phys_results]
        telem["per_view_valid_ratio"] = [round(float(r.valid_disparity_ratio), 4) for r in phys_results]

        return InterlockDecisionV16(
            allow_recovery=tri_allow,
            tri_gate_allow=tri_allow,
            decision="ALLOW" if tri_allow else "SAFE_REFUSAL",
            reason=reason,
            phys_safe=phys_ok,
            cts_in_support=cts_ok,
            vlm_ok=bool(vlm.vlm_ok),
            cts_min_dist=round(float(cts_min_dist), 4) if np.isfinite(cts_min_dist) else 999.0,
            camera_mode=camera_mode,
            camera_telemetry=telem,
            phys_result=asdict(phys),
            cts_result=cts_dict,
            vlm_result=asdict(vlm),
        )


__all__ = [
    "ActiveCameraPose",
    "CTSStereoSupportGate15B",
    "CTSSupportResult15B",
    "DEFAULT_FALLEN_NECK_FWD_M",
    "DEFAULT_FALLEN_NECK_LIFT_M",
    "DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG",
    "DEFAULT_STEREO_BASELINE_M",
    "FALLEN_TILT_THRESHOLD_DEG",
    "InterlockDecisionV16",
    "MAX_ACTIVE_NECK_OFFSET_M",
    "MAX_CORRIDOR_PITCH_UP_DEG_17B",
    "MAX_FALLEN_NECK_LIFT_CLAMP_M",
    "MIN_NON_BLACKOUT_LR_DIFF",
    "PRONE_FALLEN_PITCH_UP_VIEWS_DEG_17B",
    "PROTECTED_CENTER_CORRIDOR_X_FRAC_17B",
    "PROTECTED_CENTER_CORRIDOR_Y_FRAC_17B",
    "ParsedVLMClearanceV15",
    "REQUIRED_VLM_HAZARD_FIELDS_15B",
    "SUPINE_FALLEN_NECK_LIFT_M_17B",
    "SUPINE_FALLEN_PITCH_UP_VIEWS_DEG_17B",
    "SUPINE_IMU_BX_Z_THRESH_17B",
    "TriGateClearanceInterlockV17",
    "VLMClearanceResultV15",
    "_extract_horizontal_heading_world_v17",
    "assert_stereo_lr_non_identity",
    "build_calibrated_clearance_prompt_v15",
    "compute_supine_aware_head_pose_v17",
    "evaluate_phys_safe_v17",
    "extract_cts_stereo_descriptor_15b",
    "is_fallen_for_active_camera",
    "is_supine_from_torso_rot_v17",
    "mask_self_body_disparity_v17",
    "mat3_to_quat_wxyz",
    "parse_vlm_clearance_json_v15",
    "quat_wxyz_to_mat3",
    "query_vlm_clearance_v15",
    "render_active_stereo_views_mujoco_v17",
    "select_fallen_pitch_views_v17",
    "summarize_tri_gate_specificity_v16",
]
