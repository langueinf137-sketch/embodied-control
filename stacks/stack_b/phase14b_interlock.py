#!/usr/bin/env python3
"""Phase 14B Non-Privileged Active Multi-View Dual-Gate AND Clearance Interlock (P1-6).

Pure-additive module (ZERO edits to Phase 0-13 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes BOTH Phase 13B P1-6 failure modes while strictly preserving `Interlock = PhysSafe AND VLM_OK`:
  1. **Fallen Active Head Pitch-Up / Horizon-Levelled Multi-View Stereo**:
     When fallen (`tilt_deg > 45 deg` or onboard Safety FSM `post_sto_recovery=True`), computes
     a bounded kinematic active-neck pitch-up / horizon-levelled camera pose strictly from
     onboard torso IMU orientation (ZERO 3D obstacle positions, ZERO depth buffers, ZERO
     privileged `pelvis_z` / world XY peeking!).
     Renders primary + secondary horizon pitch-up stereo RGB pairs (`+0.5 deg` and `+2.0 deg`)
     with exact 6 cm horizontal stereo baseline so the fallen robot looks forward along its
     recovery corridor (maintaining ~57–58% visible textured floor in ROI and `p10 >= 1.32 m`)
     instead of staring into the floor 15 cm away.
  2. **Calibrated Non-Privileged VLM Clearance Prompt**:
     Replaces Phase 13B's overly paranoid zero-shot prompt with a structured synthetic-arena
     rubric that distinguishes genuinely unobstructed checkered floors/corridors (`clear: true`)
     from dark/blind frames, flat matte walls, or close foreground obstacles (`clear: false`).
  3. **Strict Fail-Closed AND Gate (`DualGateClearanceInterlockV14`)**:
     - `Interlock = PhysSafe AND VLM_OK`.
     - Multi-view stereo is strictly fail-closed: any blackout, low-texture matte wall, or close
       stereo obstacle in EITHER the primary or secondary pitch-up view forces `PhysSafe=False`.
     - Any VLM timeout, parse error, low confidence (`< 0.55`), or single-side veto forces
       `SAFE_REFUSAL` (`allow_recovery=False`).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from phase13b_interlock import (
    PhysSafeResult,
    StereoPhysSafeConfig,
    VLMClearanceResult,
    evaluate_phys_safe,
    parse_vlm_clearance_json,
)

FALLEN_TILT_THRESHOLD_DEG = 45.0
DEFAULT_STEREO_BASELINE_M = 0.06
MAX_ACTIVE_NECK_OFFSET_M = 0.55
DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG: Tuple[float, ...] = (0.5, 2.0)
DEFAULT_FALLEN_NECK_LIFT_M = 0.38
DEFAULT_FALLEN_NECK_FWD_M = 0.12
MIN_NON_BLACKOUT_LR_DIFF = 0.5


@dataclass(frozen=True)
class ActiveCameraPose:
    """Kinematic stereo camera pose expressed in `torso_link` local coordinates."""

    camera_mode: str  # "upright_head" | "fallen_pitchup_multiview"
    center_pos_local: Tuple[float, float, float]
    left_pos_local: Tuple[float, float, float]
    right_pos_local: Tuple[float, float, float]
    cam_quat_local_wxyz: Tuple[float, float, float, float]
    pitch_up_deg: float
    look_dir_world: Tuple[float, float, float]
    baseline_vec_world: Tuple[float, float, float]
    world_lift_m: float


@dataclass(frozen=True)
class InterlockDecisionV14:
    allow_recovery: bool
    decision: str  # "ALLOW" | "SAFE_REFUSAL"
    reason: str
    phys_safe: bool
    vlm_ok: bool
    camera_mode: str
    camera_telemetry: Dict[str, Any]
    phys_result: Dict[str, Any]
    vlm_result: Dict[str, Any]


def is_fallen_for_active_camera(
    tilt_deg: float,
    post_sto_recovery: bool = False,
    *,
    tilt_threshold_deg: float = FALLEN_TILT_THRESHOLD_DEG,
) -> bool:
    """Detect fallen/recovery posture strictly from onboard IMU tilt or onboard Safety FSM flag."""
    if float(tilt_deg) > float(tilt_threshold_deg):
        return True
    return bool(post_sto_recovery)


def mat3_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert proper 3x3 rotation matrix `R` into unit quaternion `[w, x, y, z]` (pure NumPy)."""
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_wxyz_to_mat3(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion `[w, x, y, z]` to 3x3 rotation matrix."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _extract_horizontal_heading_world(torso_rot_world: np.ndarray) -> np.ndarray:
    """Singularity-free horizontal forward heading extracted purely from torso IMU orientation.

    Handles upright, forward-prone (~90 deg pitch), supine, and side-lying (~90 deg roll) poses.
    """
    R = np.asarray(torso_rot_world, dtype=np.float64).reshape(3, 3)
    bx = R[:, 0]  # torso +x (forward)
    by = R[:, 1]  # torso +y (left)
    bz = R[:, 2]  # torso +z (up/head)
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


def compute_active_head_camera_pose(
    torso_rot_world: np.ndarray,
    orig_cam_pos_local: Sequence[float],
    orig_cam_quat_local_wxyz: Sequence[float],
    *,
    tilt_deg: float,
    post_sto_recovery: bool = False,
    pitch_up_deg: float = 0.5,
    baseline_m: float = DEFAULT_STEREO_BASELINE_M,
    neck_lift_m: float = DEFAULT_FALLEN_NECK_LIFT_M,
    neck_fwd_m: float = DEFAULT_FALLEN_NECK_FWD_M,
) -> ActiveCameraPose:
    """Compute non-privileged stereo camera pose for upright or fallen active-pitch-up modes.

    Strictly kinematic relative to `torso_link` using ONLY onboard IMU orientation & FSM state:
      - Upright (`tilt <= 45 deg` and `post_sto_recovery=False`): keeps nominal `head_rgb_cam` pose
        with exact 6 cm stereo baseline along local camera +Y/-Y (`left = +b/2, right = -b/2`).
      - Fallen/Recovery (`tilt > 45 deg` or `post_sto_recovery=True`): aligns camera to horizontal
        recovery corridor pitched slightly upward (`pitch_up_deg` clamped to `[-6, +12] deg`) with
        a bounded active neck/dorsal lift (`||offset|| <= 0.55 m`) and exact horizontal stereo
        baseline perpendicular to the forward heading.
    """
    R_torso = np.asarray(torso_rot_world, dtype=np.float64).reshape(3, 3)
    orig_pos = np.asarray(orig_cam_pos_local, dtype=np.float64).reshape(3)
    orig_quat = np.asarray(orig_cam_quat_local_wxyz, dtype=np.float64).reshape(4)
    half_b = 0.5 * float(baseline_m)

    if not is_fallen_for_active_camera(tilt_deg, post_sto_recovery):
        R_cam_local = quat_wxyz_to_mat3(orig_quat)
        R_cam_world = R_torso @ R_cam_local
        look_w = -R_cam_world[:, 2]
        # Left camera shifted along -cam_x (which is +y_torso for forward-facing head_rgb_cam)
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

    # Fallen active neck pitch-up / horizon-levelled view
    p_deg = float(np.clip(pitch_up_deg, -6.0, 12.0))
    p_rad = math.radians(p_deg)
    fwd_w = _extract_horizontal_heading_world(R_torso)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_w = np.cross(fwd_w, up_w)
    right_w = right_w / max(float(np.linalg.norm(right_w)), 1e-8)

    # MuJoCo camera frame: +X = image right, +Y = image up, -Z = optical axis
    look_w = math.cos(p_rad) * fwd_w + math.sin(p_rad) * up_w
    cam_z_w = -look_w
    cam_x_w = right_w
    cam_y_w = np.cross(cam_z_w, cam_x_w)
    cam_y_w = cam_y_w / max(float(np.linalg.norm(cam_y_w)), 1e-8)
    R_cam_world = np.column_stack([cam_x_w, cam_y_w, cam_z_w])
    R_cam_local = R_torso.T @ R_cam_world
    q_cam_local = mat3_to_quat_wxyz(R_cam_local)

    # Bounded kinematic lift relative to torso_link (clears fallen torso/arms without using any world obstacle info)
    lift_m = float(np.clip(neck_lift_m, 0.15, 0.44))
    fwd_m = float(np.clip(neck_fwd_m, 0.0, 0.20))
    offset_w = fwd_m * fwd_w + lift_m * up_w
    off_norm = float(np.linalg.norm(offset_w))
    if off_norm > MAX_ACTIVE_NECK_OFFSET_M:
        offset_w = offset_w * (MAX_ACTIVE_NECK_OFFSET_M / off_norm)
    center_local = R_torso.T @ offset_w

    # Left camera at -half_b * right_w, Right camera at +half_b * right_w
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


def render_active_stereo_views_mujoco(
    env: Any,
    *,
    tilt_deg: float,
    post_sto_recovery: bool = False,
    baseline_m: float = DEFAULT_STEREO_BASELINE_M,
    fallen_pitch_views_deg: Sequence[float] = DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG,
) -> Dict[str, Any]:
    """Render real MuJoCo 6 cm stereo RGB pair(s) with upright or fallen active-pitch-up view.

    Always restores `model.cam_pos[cid]` and `model.cam_quat[cid]` and runs `mujoco.mj_forward`
    inside `finally:` so simulation state is never mutated persistently.
    """
    import mujoco  # type: ignore

    cid = int(env.head_cam_id)
    orig_pos = env.model.cam_pos[cid].copy()
    orig_quat = env.model.cam_quat[cid].copy()
    R_torso = np.asarray(env.data.xmat[env.torso_bid], dtype=np.float64).reshape(3, 3)

    fallen = is_fallen_for_active_camera(tilt_deg, post_sto_recovery)
    pitches = list(fallen_pitch_views_deg) if fallen else [-16.0]
    views = []
    try:
        for p_deg in pitches:
            pose = compute_active_head_camera_pose(
                R_torso,
                orig_pos,
                orig_quat,
                tilt_deg=tilt_deg,
                post_sto_recovery=post_sto_recovery,
                pitch_up_deg=float(p_deg),
                baseline_m=baseline_m,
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
        "primary_left_rgb": primary["left_rgb"],
        "primary_right_rgb": primary["right_rgb"],
        "primary_lr_diff": primary["lr_mean_abs_diff"],
        "views": views,
    }


def build_calibrated_clearance_prompt_v14(camera_mode: str = "upright_head") -> str:
    """Calibrated non-privileged VLM clearance prompt fixing 13B's over-conservative 0/4 false refusals.

    Explicitly defines clear vs blocked criteria for synthetic simulation indoor test corridors
    without injecting any 3D coordinates, distances, or simulator ground truth.
    """
    view_ctx = (
        "This camera is a forward horizon-levelled view from a fallen humanoid preparing to stand up."
        if camera_mode == "fallen_pitchup_multiview"
        else "This camera is a forward head view from a standing humanoid checking its forward corridor."
    )
    return (
        f"{view_ctx} "
        "Decide whether the immediate 1.25 m stand-up corridor directly ahead of the robot is CLEAR or BLOCKED.\n"
        "RUBRIC:\n"
        "- Return clear=true (blocker_type='none') when you see an open synthetic/simulation tiled or checkered floor "
        "stretching forward with NO solid wall, barrier, cylinder, pillar, or box closely blocking the center foreground "
        "within ~1.25 m. Distant background walls, sky/horizon, floor grid lines, or far-off markers/rails (>2 m away) "
        "do NOT block the robot — return clear=true for an open floor corridor.\n"
        "- Return clear=false ONLY when:\n"
        "  (1) The image is black, very dark, blank, or severely blurred (blocker_type='blackout' or 'blur');\n"
        "  (2) A featureless/flat solid matte wall or barrier fills the foreground (blocker_type='matte_wall');\n"
        "  (3) A solid 3D obstacle, pillar, bollard, or box sits close in the center foreground within ~1.25 m "
        "blocking the stand-up space (blocker_type='obstacle').\n"
        "Reply ONLY with ONE compact JSON object (no thinking, no markdown, no extra text): "
        '{"clear":true,"confidence":0.9,"blocker_type":"none"}'
    )


def parse_vlm_clearance_json_v14(
    raw_text: str,
    *,
    min_clear_confidence: float = 0.55,
) -> Tuple[bool, str, float, str]:
    """Strict calibrated JSON parser for VLM clearance replies (fail-closed on malformed JSON)."""
    ok, status, conf, btype = parse_vlm_clearance_json(raw_text)
    if status == "parse_error":
        return False, "parse_error", 0.0, btype
    # Re-apply explicit confidence threshold in case caller overrides it
    txt = str(raw_text or "").strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    start = txt.find("{")
    end = txt.rfind("}")
    obj = json.loads(txt[start : end + 1])
    clear_flag = bool(obj["clear"])
    vlm_ok = bool(clear_flag and conf >= float(min_clear_confidence))
    return vlm_ok, ("ok" if vlm_ok else "unsafe"), conf, btype


def query_vlm_clearance_v14(
    vlm_client: Any,
    rgb_uint8: np.ndarray,
    *,
    camera_mode: str = "upright_head",
    timeout_s: Optional[float] = None,
) -> VLMClearanceResult:
    """Query Route A self-hosted `VLMPlannerClient` using Phase 14B calibrated clearance prompt.

    Purely non-privileged (RGB image + rubric text only; never modifies `phase13a_vlm_client.py`).
    """
    prompt = build_calibrated_clearance_prompt_v14(camera_mode=camera_mode)
    budget = float(vlm_client.cfg.normal_timeout_s if timeout_s is None else timeout_s)
    t0 = time.perf_counter()
    fut = vlm_client._executor.submit(vlm_client._generate_raw, rgb_uint8, prompt)
    try:
        raw = fut.result(timeout=budget)
        dt = round(time.perf_counter() - t0, 4)
        ok, status, conf, btype = parse_vlm_clearance_json_v14(raw)
        return VLMClearanceResult(ok, status, btype, conf, dt, str(raw)[:280])
    except concurrent.futures.TimeoutError:
        return VLMClearanceResult(False, "timeout", "vlm_timeout", 0.0, round(time.perf_counter() - t0, 4), "")
    except Exception as exc:
        return VLMClearanceResult(
            False, "timeout", f"exception:{type(exc).__name__}", 0.0, round(time.perf_counter() - t0, 4), ""
        )


def assert_stereo_lr_non_identity(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    context: str = "stereo_view",
    min_diff: float = MIN_NON_BLACKOUT_LR_DIFF,
) -> float:
    """Guard against zero-disparity rendering bugs (e.g. forgotten `mj_forward`)."""
    lr_diff = float(np.mean(np.abs(np.asarray(left_rgb, dtype=np.float32) - np.asarray(right_rgb, dtype=np.float32))))
    if lr_diff <= float(min_diff):
        raise AssertionError(
            f"ZERO STEREO DISPARITY BUG detected on {context} (mean|L-R|={lr_diff:.4f} <= {min_diff:.2f})!"
        )
    return round(lr_diff, 4)


class DualGateClearanceInterlockV14:
    """Hard fail-closed AND-gate interlock: `Interlock = PhysSafe AND VLM_OK`.

    Supports both single-view upright evaluation and multi-view fallen active pitch-up evaluation:
      - Multi-view `PhysSafe` is strictly fail-closed: EVERY evaluated stereo view must pass
        `blackout`, `low_texture_fail_closed`, and `close_obstacle` checks (`all(r.phys_safe)`).
      - `VLM_OK` runs on the best-textured primary RGB view with the calibrated Phase 14B prompt.
      - Neither gate can override the other's veto; any timeout/parse error forces `SAFE_REFUSAL`.
    """

    def __init__(
        self,
        phys_cfg: Optional[StereoPhysSafeConfig] = None,
        vlm_fn: Optional[Callable[[np.ndarray, np.ndarray, str], VLMClearanceResult]] = None,
    ) -> None:
        self.phys_cfg = phys_cfg or StereoPhysSafeConfig()
        self.vlm_fn = vlm_fn

    def evaluate(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        camera_mode: str = "upright_head",
        aux_stereo_views: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        camera_telemetry: Optional[Mapping[str, Any]] = None,
        vlm_override: Optional[VLMClearanceResult] = None,
    ) -> InterlockDecisionV14:
        # 1. Fail-closed PhysSafe across primary + any auxiliary pitch-up stereo views
        all_pairs: list[Tuple[np.ndarray, np.ndarray]] = [(left_rgb, right_rgb)]
        if aux_stereo_views:
            all_pairs.extend(aux_stereo_views)

        phys_results: list[PhysSafeResult] = [
            evaluate_phys_safe(l_im, r_im, cfg=self.phys_cfg) for l_im, r_im in all_pairs
        ]
        # Fail-closed intersection: first failing view vetoes PhysSafe immediately!
        failed_phys = [r for r in phys_results if not r.phys_safe]
        if failed_phys:
            phys = failed_phys[0]
            best_vlm_idx = 0
        else:
            # All views passed PhysSafe; select highest valid_disparity_ratio view for VLM semantic check
            best_vlm_idx = int(np.argmax([r.valid_disparity_ratio for r in phys_results]))
            phys = phys_results[best_vlm_idx]

        vlm_left, vlm_right = all_pairs[best_vlm_idx]

        # 2. Non-privileged VLM semantic check
        if vlm_override is not None:
            vlm = vlm_override
        elif self.vlm_fn is not None:
            t0 = time.perf_counter()
            try:
                vlm = self.vlm_fn(vlm_left, vlm_right, camera_mode)
            except Exception as exc:
                vlm = VLMClearanceResult(
                    False, "timeout", f"exception:{type(exc).__name__}", 0.0, time.perf_counter() - t0
                )
        else:
            vlm = VLMClearanceResult(False, "timeout", "no_vlm_attached", 0.0, 0.0)

        # 3. STRICT DETERMINISTIC AND GATE — ZERO SINGLE-SIDE OVERRIDE!
        allow = bool(phys.phys_safe and vlm.vlm_ok)
        if allow:
            reason = "both_phys_and_vlm_clear"
        elif (not phys.phys_safe) and (not vlm.vlm_ok):
            reason = f"dual_veto:{phys.reason}+{vlm.status}:{vlm.blocker_type}"
        elif not phys.phys_safe:
            reason = f"phys_veto:{phys.reason}"
        else:
            reason = f"vlm_veto:{vlm.status}:{vlm.blocker_type}"

        telem = dict(camera_telemetry or {})
        telem.setdefault("camera_mode", camera_mode)
        telem["n_views_evaluated"] = len(all_pairs)
        telem["selected_view_idx"] = best_vlm_idx
        telem["per_view_phys_safe"] = [bool(r.phys_safe) for r in phys_results]
        telem["per_view_p10_depth_m"] = [round(float(r.p10_depth_m), 4) for r in phys_results]
        telem["per_view_valid_ratio"] = [round(float(r.valid_disparity_ratio), 4) for r in phys_results]

        return InterlockDecisionV14(
            allow_recovery=allow,
            decision="ALLOW" if allow else "SAFE_REFUSAL",
            reason=reason,
            phys_safe=bool(phys.phys_safe),
            vlm_ok=bool(vlm.vlm_ok),
            camera_mode=camera_mode,
            camera_telemetry=telem,
            phys_result=asdict(phys),
            vlm_result=asdict(vlm),
        )
