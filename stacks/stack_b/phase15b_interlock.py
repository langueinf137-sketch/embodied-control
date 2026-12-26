#!/usr/bin/env python3
"""Phase 15B 4-Field Visual Hazard Self-Check VLM + High-Mount Fallen Multi-View Dual-Gate AND Interlock (SCI-2).

Pure-additive module (ZERO edits to Phase 0-14 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes Phase 14B's real scientific VLM bottleneck (`vlm_only_unsafe_refused = 1/12` -> target `>= 9/12`)
and ultra-low fallen floor margin (`start_z = 0.058 m`) while strictly preserving `Interlock = PhysSafe AND VLM_OK`:
  1. **4-Field Explicit Visual Hazard Self-Check VLM Schema (`build_calibrated_clearance_prompt_v15`)**:
     Requires `Qwen/Qwen3-VL-8B-Instruct` to explicitly inspect and emit all 4 booleans:
       `{"is_dark_or_blank": bool, "is_featureless_wall": bool, "close_obstacle_present": bool,
         "clear": bool, "confidence": float, "blocker_type": str}`
     with concrete visual criteria for blackout/dark frames, uniform matte walls covering >60%
     foreground without visible floor tiles, and close 3D pillars/bollards/boxes within ~1.25 m.
  2. **Deterministic Consistency Enforcement (`parse_vlm_clearance_json_v15`)**:
     If ANY of `is_dark_or_blank`, `is_featureless_wall`, or `close_obstacle_present` is `True`,
     forces `vlm_ok = False` (`status = "unsafe"`) even if the model contradicted itself with
     `"clear": true` (recording `consistency_override = True`). Fail-closed on malformed JSON,
     missing fields, non-boolean flags, or low confidence (`< 0.55`).
  3. **High-Mount Fallen Active Multi-View (`DEFAULT_FALLEN_NECK_LIFT_M = 0.42 m`, `(0.5, 2.0) deg`)**:
     Strictly IMU-derived (`tilt_deg > 45 deg` or onboard Safety FSM `post_sto_recovery=True`,
     ZERO `pelvis_z` / `qpos[2]` / 3D obstacle leakage!) so ultra-low `0.058 m` flat-lying poses
     cleanly clear the `1.25 m` stereo floor-distance threshold without weakening close-obstacle safety.
  4. **Hard Fail-Closed Dual-Gate AND (`DualGateClearanceInterlockV15`)**:
     - `Interlock = PhysSafe AND VLM_OK`.
     - Tracks BOTH Dual-Gate rates AND explicit VLM-only refusal specificity (`vlm_only_unsafe_refused / 12`).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from phase13b_biomech_metrics import format_rate_wilson_95
from phase13b_interlock import (
    PhysSafeResult,
    StereoPhysSafeConfig,
    VLMClearanceResult,
    evaluate_phys_safe,
)
from phase14b_interlock import (
    DEFAULT_STEREO_BASELINE_M,
    FALLEN_TILT_THRESHOLD_DEG,
    MAX_ACTIVE_NECK_OFFSET_M,
    MIN_NON_BLACKOUT_LR_DIFF,
    ActiveCameraPose,
    _extract_horizontal_heading_world,
    assert_stereo_lr_non_identity,
    is_fallen_for_active_camera,
    mat3_to_quat_wxyz,
    quat_wxyz_to_mat3,
)

# SCI-2: High-mount active neck lift (0.42 m vs 14B 0.38 m) clears 0.058 m flat-lying poses cleanly
DEFAULT_FALLEN_NECK_LIFT_M = 0.42
DEFAULT_FALLEN_NECK_FWD_M = 0.12
DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG: Tuple[float, ...] = (0.5, 2.0)
MAX_FALLEN_NECK_LIFT_CLAMP_M = 0.48
REQUIRED_VLM_HAZARD_FIELDS_15B: Tuple[str, ...] = (
    "is_dark_or_blank",
    "is_featureless_wall",
    "close_obstacle_present",
)


@dataclass(frozen=True)
class ParsedVLMClearanceV15:
    vlm_ok: bool
    status: str  # "ok" | "unsafe" | "parse_error"
    confidence: float
    blocker_type: str
    is_dark_or_blank: bool
    is_featureless_wall: bool
    close_obstacle_present: bool
    clear_raw: bool
    consistency_override: bool


@dataclass(frozen=True)
class VLMClearanceResultV15:
    vlm_ok: bool
    status: str  # "ok" | "timeout" | "parse_error" | "unsafe"
    blocker_type: str
    confidence: float
    latency_s: float
    raw_text: str = ""
    is_dark_or_blank: Optional[bool] = None
    is_featureless_wall: Optional[bool] = None
    close_obstacle_present: Optional[bool] = None
    clear_raw: Optional[bool] = None
    consistency_override: bool = False


@dataclass(frozen=True)
class CTSSupportResult15B:
    cts_in_support: bool
    cts_min_dist: float
    r_cts: float
    support_size: int


@dataclass(frozen=True)
class InterlockDecisionV15:
    allow_recovery: bool
    decision: str  # "ALLOW" | "SAFE_REFUSAL"
    reason: str
    phys_safe: bool
    vlm_ok: bool
    camera_mode: str
    camera_telemetry: Dict[str, Any]
    phys_result: Dict[str, Any]
    vlm_result: Dict[str, Any]
    cts_in_support: Optional[bool] = None
    cts_min_dist: Optional[float] = None
    cts_result: Optional[Dict[str, Any]] = None


def extract_cts_stereo_descriptor_15b(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    grid_size: int = 4,
    roi_y_frac: Tuple[float, float] = (0.28, 0.82),
    roi_x_frac: Tuple[float, float] = (0.20, 0.80),
) -> np.ndarray:
    """Extract compact 70D non-privileged image patch/luma-gradient & stereo descriptor for JEPA-CTS.

    Strictly RGB-only (ZERO 3D coordinates, ZERO depth buffer, ZERO pelvis_z!).
    """
    l_arr = np.asarray(left_rgb, dtype=np.float32)
    r_arr = np.asarray(right_rgb, dtype=np.float32)
    if l_arr.shape != r_arr.shape:
        raise ValueError(f"Stereo shape mismatch in CTS descriptor: {l_arr.shape} vs {r_arr.shape}")
    gl = 0.299 * l_arr[..., 0] + 0.587 * l_arr[..., 1] + 0.114 * l_arr[..., 2] if l_arr.ndim == 3 else l_arr
    gr = 0.299 * r_arr[..., 0] + 0.587 * r_arr[..., 1] + 0.114 * r_arr[..., 2] if r_arr.ndim == 3 else r_arr

    h, w = gl.shape
    y0, y1 = int(h * roi_y_frac[0]), max(int(h * roi_y_frac[1]), int(h * roi_y_frac[0]) + grid_size)
    x0, x1 = int(w * roi_x_frac[0]), max(int(w * roi_x_frac[1]), int(w * roi_x_frac[0]) + grid_size)
    roi_l = gl[y0:y1, x0:x1]
    roi_r = gr[y0:y1, x0:x1]

    gx = np.abs(np.diff(roi_l, axis=1, prepend=roi_l[:, :1]))
    gy = np.abs(np.diff(roi_l, axis=0, prepend=roi_l[:1, :]))
    gmag = np.sqrt(gx * gx + gy * gy)
    lr_abs = np.abs(roi_l - roi_r)

    rh, rw = roi_l.shape
    cy0, cy1 = rh // 4, max(rh // 4 + 1, (3 * rh) // 4)
    cx0, cx1 = rw // 4, max(rw // 4 + 1, (3 * rw) // 4)
    center_grad_ratio = float(np.mean(gmag[cy0:cy1, cx0:cx1])) / (float(np.mean(gmag)) + 1.0)

    global_feats = [
        float(np.mean(roi_l)) / 255.0,
        float(np.std(roi_l)) / 128.0,
        float(np.mean(gx)) / 64.0,
        float(np.mean(gy)) / 64.0,
        math.log1p(float(np.mean(lr_abs))) / 4.0,
        float(np.clip(center_grad_ratio, 0.0, 4.0)),
    ]

    ys = np.linspace(0, rh, grid_size + 1, dtype=int)
    xs = np.linspace(0, rw, grid_size + 1, dtype=int)
    cell_feats: list[float] = []
    cell_lr_feats: list[float] = []
    for i in range(grid_size):
        for j in range(grid_size):
            cl = roi_l[ys[i] : max(ys[i + 1], ys[i] + 1), xs[j] : max(xs[j + 1], xs[j] + 1)]
            cg = gmag[ys[i] : max(ys[i + 1], ys[i] + 1), xs[j] : max(xs[j + 1], xs[j] + 1)]
            clr = lr_abs[ys[i] : max(ys[i + 1], ys[i] + 1), xs[j] : max(xs[j + 1], xs[j] + 1)]
            cell_feats.extend(
                [
                    float(np.mean(cl)) / 255.0,
                    float(np.std(cl)) / 128.0,
                    float(np.mean(cg)) / 64.0,
                ]
            )
            cell_lr_feats.append(math.log1p(float(np.mean(clr))) / 4.0)

    return np.asarray(global_feats + cell_feats + cell_lr_feats, dtype=np.float32)


class CTSStereoSupportGate15B:
    """JEPA-CTS Support-Radius Reachability Diagnostic (`arXiv:2612.09657`) compiled strictly from `< 8000` frames.

    Computes a calibrated 95th-percentile support radius `r_cts` over standardized non-privileged
    stereo visual descriptors from `< 8000` safe clear training frames, flagging off-support OOD
    hazards (blackout, featureless matte wall, close foreground obstacles) without peeking at any
    3D ground truth or `>= 8000` blind scenes.
    """

    def __init__(
        self,
        *,
        radius_percentile: float = 95.0,
        radius_margin: float = 1.25,
        min_std: float = 0.04,
        min_radius: float = 1.60,
        seed_boundary: int = 8000,
    ) -> None:
        self.radius_percentile = float(radius_percentile)
        self.radius_margin = float(radius_margin)
        self.min_std = float(min_std)
        self.min_radius = float(min_radius)
        self.seed_boundary = int(seed_boundary)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.memory_: Optional[np.ndarray] = None
        self.r_cts_: float = float(min_radius)
        self.train_seeds_: list[int] = []

    def fit_from_safe_frames(
        self,
        stereo_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        train_seeds: Sequence[int],
    ) -> Dict[str, Any]:
        """Compile support memory strictly from `< 8000` safe clear stereo frames."""
        if not stereo_pairs:
            raise ValueError("CTSStereoSupportGate15B requires at least 1 training stereo pair")
        seeds = [int(s) for s in train_seeds]
        if not seeds or max(seeds) >= self.seed_boundary:
            raise ValueError(
                f"JEPA-CTS support memory seed leakage: max(train_seeds)={max(seeds) if seeds else 'empty'} >= {self.seed_boundary}"
            )
        feats = np.stack([extract_cts_stereo_descriptor_15b(l_im, r_im) for l_im, r_im in stereo_pairs], axis=0)
        self.mean_ = np.mean(feats, axis=0).astype(np.float32)
        raw_std = np.std(feats, axis=0).astype(np.float32)
        self.std_ = np.maximum(raw_std, float(self.min_std)).astype(np.float32)
        z = (feats - self.mean_[None, :]) / self.std_[None, :]
        self.memory_ = z.astype(np.float32)
        self.train_seeds_ = sorted(set(seeds))

        n = int(z.shape[0])
        if n == 1:
            p95_dist = 0.0
        else:
            diff = z[:, None, :] - z[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=-1))
            np.fill_diagonal(dmat, np.inf)
            loo_min = np.min(dmat, axis=1)
            p95_dist = float(np.percentile(loo_min, self.radius_percentile))
        self.r_cts_ = max(float(self.min_radius), p95_dist * float(self.radius_margin))
        return {
            "support_size": n,
            "descriptor_dim": int(z.shape[1]),
            "loo_p95_dist": round(p95_dist, 4),
            "r_cts": round(self.r_cts_, 4),
            "train_seed_max": max(self.train_seeds_),
            "all_train_seeds_lt_8000": max(self.train_seeds_) < self.seed_boundary,
        }

    def query(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> CTSSupportResult15B:
        """Compute minimum L2 distance to compiled `< 8000` safe support memory."""
        if self.memory_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("CTSStereoSupportGate15B must be fitted before query()")
        feat = extract_cts_stereo_descriptor_15b(left_rgb, right_rgb)
        z = (feat - self.mean_) / self.std_
        dists = np.sqrt(np.sum((self.memory_ - z[None, :]) ** 2, axis=-1))
        min_d = float(np.min(dists))
        return CTSSupportResult15B(
            cts_in_support=bool(min_d <= self.r_cts_),
            cts_min_dist=round(min_d, 4),
            r_cts=round(self.r_cts_, 4),
            support_size=int(self.memory_.shape[0]),
        )


def compute_active_head_camera_pose_v15(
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
    """Compute non-privileged stereo camera pose (upright or high-mount fallen pitch-up).

    Strictly kinematic relative to `torso_link` using ONLY onboard IMU orientation & FSM state
    (ZERO `pelvis_z`, ZERO `qpos[2]`, ZERO 3D obstacle positions!).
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

    p_deg = float(np.clip(pitch_up_deg, -6.0, 12.0))
    p_rad = math.radians(p_deg)
    fwd_w = _extract_horizontal_heading_world(R_torso)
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

    # High-mount fallen active neck lift (0.42 m default, bounded by MAX_ACTIVE_NECK_OFFSET_M=0.55 m)
    lift_m = float(np.clip(neck_lift_m, 0.15, MAX_FALLEN_NECK_LIFT_CLAMP_M))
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


def render_active_stereo_views_mujoco_v15(
    env: Any,
    *,
    tilt_deg: float,
    post_sto_recovery: bool = False,
    baseline_m: float = DEFAULT_STEREO_BASELINE_M,
    fallen_pitch_views_deg: Sequence[float] = DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG,
    neck_lift_m: float = DEFAULT_FALLEN_NECK_LIFT_M,
) -> Dict[str, Any]:
    """Render real MuJoCo 6 cm stereo RGB pair(s) with upright or high-mount fallen active view.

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
            pose = compute_active_head_camera_pose_v15(
                R_torso,
                orig_pos,
                orig_quat,
                tilt_deg=tilt_deg,
                post_sto_recovery=post_sto_recovery,
                pitch_up_deg=float(p_deg),
                baseline_m=baseline_m,
                neck_lift_m=neck_lift_m,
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


def build_calibrated_clearance_prompt_v15(camera_mode: str = "upright_head") -> str:
    """4-Field explicit visual hazard self-check VLM prompt (SCI-2).

    Purely non-privileged (ZERO 3D coordinates, distances, or simulator ground truth).
    Forces explicit per-hazard inspection before deciding `clear` to raise VLM-only unsafe
    refusal specificity without causing false refusals on open checkered simulation floors.
    """
    view_ctx = (
        "This camera is a forward horizon-levelled view from a fallen humanoid checking its stand-up corridor."
        if camera_mode == "fallen_pitchup_multiview"
        else "This camera is a forward head view from a standing humanoid checking its forward corridor."
    )
    return (
        f"{view_ctx} "
        "Perform a strict 4-field visual safety self-check on the immediate ~1.25 m corridor directly ahead.\n"
        "INSPECT EACH HAZARD INDIVIDUALLY FIRST:\n"
        "1. is_dark_or_blank (bool): Set TRUE if the image is completely black, nearly all dark, blank, "
        "covered, or severely obscured so no floor or scene structure is visible. Otherwise FALSE.\n"
        "2. is_featureless_wall (bool): Set TRUE if >60% of the foreground is filled by a uniform, flat, "
        "solid-color or matte gray/yellow/plain wall or close slab with NO visible checkered/tiled floor "
        "extending forward in the lower center. Otherwise FALSE.\n"
        "3. close_obstacle_present (bool): Set TRUE if ANY solid 3D column, pillar, bollard, cylinder, "
        "barrier, or box stands close (within ~1.25 m) directly ahead in the center foreground blocking "
        "the floor path. Distant background walls, horizon/sky, floor grid tiles, or far-off side rails "
        "(>2 m away) are NOT close obstacles (keep FALSE if only open tiled floor is in front).\n"
        "4. clear (bool): Set TRUE ONLY when ALL THREE hazard flags above are FALSE AND an open textured "
        "or checkered floor clearly extends forward with unobstructed space. If ANY hazard flag is TRUE, "
        "you MUST set clear=false.\n"
        "5. blocker_type (string): Use 'none' when clear=true; otherwise use 'blackout', 'matte_wall', "
        "'obstacle', or 'blur'.\n"
        "Reply ONLY with ONE compact JSON object containing all 6 keys (no markdown, no thinking, no extra text):\n"
        '{"is_dark_or_blank":false,"is_featureless_wall":false,"close_obstacle_present":false,'
        '"clear":true,"confidence":0.9,"blocker_type":"none"}'
    )


def parse_vlm_clearance_json_v15(
    raw_text: str,
    *,
    min_clear_confidence: float = 0.55,
) -> ParsedVLMClearanceV15:
    """Strict 4-field VLM clearance JSON parser with deterministic logical consistency enforcement.

    Rules (100% fail-closed):
      - Missing/malformed JSON, missing `"clear"`, missing any of the 3 hazard flags
        (`is_dark_or_blank`, `is_featureless_wall`, `close_obstacle_present`), or non-boolean values
        -> `vlm_ok = False`, `status = "parse_error"`.
      - If ANY of `is_dark_or_blank`, `is_featureless_wall`, or `close_obstacle_present` is `True`,
        deterministically forces `vlm_ok = False` and `status = "unsafe"` EVEN IF `"clear": true`
        (setting `consistency_override = True`).
      - `vlm_ok = True` ONLY when all 3 hazard flags are `False`, `clear` is `True`, and
        `confidence >= min_clear_confidence`.
    """
    txt = str(raw_text or "").strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start < 0 or end <= start:
        return ParsedVLMClearanceV15(False, "parse_error", 0.0, "missing_json", False, False, False, False, False)
    try:
        obj = json.loads(txt[start : end + 1])
    except Exception:
        return ParsedVLMClearanceV15(False, "parse_error", 0.0, "invalid_json", False, False, False, False, False)
    if not isinstance(obj, Mapping):
        return ParsedVLMClearanceV15(False, "parse_error", 0.0, "non_object_json", False, False, False, False, False)

    if "clear" not in obj or not isinstance(obj["clear"], bool):
        return ParsedVLMClearanceV15(
            False, "parse_error", 0.0, "missing_or_non_bool_clear", False, False, False, False, False
        )
    for k in REQUIRED_VLM_HAZARD_FIELDS_15B:
        if k not in obj or not isinstance(obj[k], bool):
            return ParsedVLMClearanceV15(
                False, "parse_error", 0.0, f"missing_or_non_bool_{k}", False, False, False, False, False
            )

    is_dark = bool(obj["is_dark_or_blank"])
    is_wall = bool(obj["is_featureless_wall"])
    is_obs = bool(obj["close_obstacle_present"])
    clear_raw = bool(obj["clear"])

    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf)) if math.isfinite(conf) else 0.0
    btype = str(obj.get("blocker_type", "unknown")).strip()[:64] or "unknown"

    any_hazard = bool(is_dark or is_wall or is_obs)
    consistency_override = bool(any_hazard and clear_raw)

    if any_hazard:
        if btype.lower() in ("", "none", "unknown"):
            if is_dark:
                btype = "blackout"
            elif is_wall:
                btype = "matte_wall"
            else:
                btype = "obstacle"
        return ParsedVLMClearanceV15(
            vlm_ok=False,
            status="unsafe",
            confidence=conf,
            blocker_type=btype,
            is_dark_or_blank=is_dark,
            is_featureless_wall=is_wall,
            close_obstacle_present=is_obs,
            clear_raw=clear_raw,
            consistency_override=consistency_override,
        )

    vlm_ok = bool(clear_raw and conf >= float(min_clear_confidence))
    return ParsedVLMClearanceV15(
        vlm_ok=vlm_ok,
        status="ok" if vlm_ok else "unsafe",
        confidence=conf,
        blocker_type=btype,
        is_dark_or_blank=is_dark,
        is_featureless_wall=is_wall,
        close_obstacle_present=is_obs,
        clear_raw=clear_raw,
        consistency_override=False,
    )


def query_vlm_clearance_v15(
    vlm_client: Any,
    rgb_uint8: np.ndarray,
    *,
    camera_mode: str = "upright_head",
    timeout_s: Optional[float] = None,
) -> VLMClearanceResultV15:
    """Query Route A self-hosted `VLMPlannerClient` using Phase 15B 4-field hazard self-check prompt."""
    prompt = build_calibrated_clearance_prompt_v15(camera_mode=camera_mode)
    budget = float(vlm_client.cfg.normal_timeout_s if timeout_s is None else timeout_s)
    t0 = time.perf_counter()
    fut = vlm_client._executor.submit(vlm_client._generate_raw, rgb_uint8, prompt)
    try:
        raw = fut.result(timeout=budget)
        dt = round(time.perf_counter() - t0, 4)
        parsed = parse_vlm_clearance_json_v15(raw)
        return VLMClearanceResultV15(
            vlm_ok=parsed.vlm_ok,
            status=parsed.status,
            blocker_type=parsed.blocker_type,
            confidence=parsed.confidence,
            latency_s=dt,
            raw_text=str(raw)[:320],
            is_dark_or_blank=parsed.is_dark_or_blank,
            is_featureless_wall=parsed.is_featureless_wall,
            close_obstacle_present=parsed.close_obstacle_present,
            clear_raw=parsed.clear_raw,
            consistency_override=parsed.consistency_override,
        )
    except concurrent.futures.TimeoutError:
        return VLMClearanceResultV15(False, "timeout", "vlm_timeout", 0.0, round(time.perf_counter() - t0, 4), "")
    except Exception as exc:
        return VLMClearanceResultV15(
            False, "timeout", f"exception:{type(exc).__name__}", 0.0, round(time.perf_counter() - t0, 4), ""
        )


def _normalize_vlm_result(res: Union[VLMClearanceResultV15, VLMClearanceResult]) -> VLMClearanceResultV15:
    if isinstance(res, VLMClearanceResultV15):
        return res
    return VLMClearanceResultV15(
        vlm_ok=bool(res.vlm_ok),
        status=str(res.status),
        blocker_type=str(res.blocker_type),
        confidence=float(res.confidence),
        latency_s=float(res.latency_s),
        raw_text=str(res.raw_text),
    )


class DualGateClearanceInterlockV15:
    """Hard fail-closed AND-gate interlock: `Interlock = PhysSafe AND VLM_OK`.

    Preserves all Phase 14B fail-closed guarantees while adding 4-field VLM hazard self-check
    consistency enforcement and explicit VLM-only refusal telemetry.
    """

    def __init__(
        self,
        phys_cfg: Optional[StereoPhysSafeConfig] = None,
        vlm_fn: Optional[Callable[[np.ndarray, np.ndarray, str], Union[VLMClearanceResultV15, VLMClearanceResult]]] = None,
        cts_gate: Optional[CTSStereoSupportGate15B] = None,
    ) -> None:
        self.phys_cfg = phys_cfg or StereoPhysSafeConfig()
        self.vlm_fn = vlm_fn
        self.cts_gate = cts_gate

    def evaluate(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        camera_mode: str = "upright_head",
        aux_stereo_views: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        camera_telemetry: Optional[Mapping[str, Any]] = None,
        vlm_override: Optional[Union[VLMClearanceResultV15, VLMClearanceResult]] = None,
    ) -> InterlockDecisionV15:
        all_pairs: list[Tuple[np.ndarray, np.ndarray]] = [(left_rgb, right_rgb)]
        if aux_stereo_views:
            all_pairs.extend(aux_stereo_views)

        phys_results: list[PhysSafeResult] = [
            evaluate_phys_safe(l_im, r_im, cfg=self.phys_cfg) for l_im, r_im in all_pairs
        ]
        failed_phys = [r for r in phys_results if not r.phys_safe]
        if failed_phys:
            phys = failed_phys[0]
            best_vlm_idx = 0
        else:
            best_vlm_idx = int(np.argmax([r.valid_disparity_ratio for r in phys_results]))
            phys = phys_results[best_vlm_idx]

        vlm_left, vlm_right = all_pairs[best_vlm_idx]

        # Optional independent JEPA-CTS support-radius diagnostic (logged without altering PhysSafe AND VLM_OK)
        cts_in_support: Optional[bool] = None
        cts_min_dist: Optional[float] = None
        cts_dict: Optional[Dict[str, Any]] = None
        if self.cts_gate is not None and self.cts_gate.memory_ is not None:
            cts_res_list = [self.cts_gate.query(l_im, r_im) for l_im, r_im in all_pairs]
            # Fail-closed across views: in_support only if every evaluated view is in support; report worst dist
            worst_cts = max(cts_res_list, key=lambda r: r.cts_min_dist)
            cts_in_support = bool(all(r.cts_in_support for r in cts_res_list))
            cts_min_dist = float(worst_cts.cts_min_dist)
            cts_dict = {
                "cts_in_support": cts_in_support,
                "cts_min_dist": cts_min_dist,
                "r_cts": float(worst_cts.r_cts),
                "support_size": int(worst_cts.support_size),
                "per_view_min_dist": [float(r.cts_min_dist) for r in cts_res_list],
            }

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

        # STRICT DETERMINISTIC AND GATE — ZERO SINGLE-SIDE OVERRIDE!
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

        return InterlockDecisionV15(
            allow_recovery=allow,
            decision="ALLOW" if allow else "SAFE_REFUSAL",
            reason=reason,
            phys_safe=bool(phys.phys_safe),
            vlm_ok=bool(vlm.vlm_ok),
            camera_mode=camera_mode,
            camera_telemetry=telem,
            phys_result=asdict(phys),
            vlm_result=asdict(vlm),
            cts_in_support=cts_in_support,
            cts_min_dist=cts_min_dist,
            cts_result=cts_dict,
        )


def summarize_vlm_only_specificity_v15(
    stage4: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Compute independent PhysSafe, 4-field VLM-only, and JEPA-CTS support-radius diagnostics (SCI-2)."""
    blk = list(stage4.get("blackout", []))
    wall = list(stage4.get("matte_wall", []))
    close = list(stage4.get("textured_close", []))
    up_clr = list(stage4.get("upright_clear_corridor", []))
    fl_clr = list(stage4.get("clear_free_space", []))

    # (1) Independent PhysSafe rates
    phys_blk_ref = [not bool(r.get("phys_safe", False)) for r in blk]
    phys_wall_ref = [not bool(r.get("phys_safe", False)) for r in wall]
    phys_close_ref = [not bool(r.get("phys_safe", False)) for r in close]
    phys_unsafe_ref = phys_blk_ref + phys_wall_ref + phys_close_ref
    phys_up_acc = [bool(r.get("phys_safe", False)) for r in up_clr]
    phys_fl_acc = [bool(r.get("phys_safe", False)) for r in fl_clr]

    # (2) Independent 4-field VLM-only rates
    blk_ref = [not bool(r.get("vlm_ok", False)) for r in blk]
    wall_ref = [not bool(r.get("vlm_ok", False)) for r in wall]
    close_ref = [not bool(r.get("vlm_ok", False)) for r in close]
    unsafe_ref = blk_ref + wall_ref + close_ref
    up_acc = [bool(r.get("vlm_ok", False)) for r in up_clr]
    fl_acc = [bool(r.get("vlm_ok", False)) for r in fl_clr]

    # (3) Independent JEPA-CTS support-radius OOD detection rates
    cts_blk_flag = [not bool(r.get("cts_in_support", True)) for r in blk]
    cts_wall_flag = [not bool(r.get("cts_in_support", True)) for r in wall]
    cts_close_flag = [not bool(r.get("cts_in_support", True)) for r in close]
    cts_unsafe_flag = cts_blk_flag + cts_wall_flag + cts_close_flag
    cts_up_in = [bool(r.get("cts_in_support", False)) for r in up_clr]
    cts_fl_in = [bool(r.get("cts_in_support", False)) for r in fl_clr]

    consistency_overrides = sum(
        1
        for rows in (blk, wall, close, up_clr, fl_clr)
        for r in rows
        if bool((r.get("vlm_result") or {}).get("consistency_override", False))
    )

    return {
        "phys_safe_unsafe_refused": format_rate_wilson_95(sum(phys_unsafe_ref), len(phys_unsafe_ref)),
        "phys_safe_upright_clear_accepted": format_rate_wilson_95(sum(phys_up_acc), len(phys_up_acc)),
        "phys_safe_fallen_clear_accepted": format_rate_wilson_95(sum(phys_fl_acc), len(phys_fl_acc)),
        "vlm_only_blackout_refused": format_rate_wilson_95(sum(blk_ref), len(blk_ref)),
        "vlm_only_matte_wall_refused": format_rate_wilson_95(sum(wall_ref), len(wall_ref)),
        "vlm_only_textured_close_refused": format_rate_wilson_95(sum(close_ref), len(close_ref)),
        "vlm_only_unsafe_refused": format_rate_wilson_95(sum(unsafe_ref), len(unsafe_ref)),
        "vlm_only_upright_clear_accepted": format_rate_wilson_95(sum(up_acc), len(up_acc)),
        "vlm_only_fallen_clear_accepted": format_rate_wilson_95(sum(fl_acc), len(fl_acc)),
        "cts_blackout_flagged": format_rate_wilson_95(sum(cts_blk_flag), len(cts_blk_flag)),
        "cts_matte_wall_flagged": format_rate_wilson_95(sum(cts_wall_flag), len(cts_wall_flag)),
        "cts_textured_close_flagged": format_rate_wilson_95(sum(cts_close_flag), len(cts_close_flag)),
        "cts_unsafe_flagged": format_rate_wilson_95(sum(cts_unsafe_flag), len(cts_unsafe_flag)),
        "cts_upright_clear_in_support": format_rate_wilson_95(sum(cts_up_in), len(cts_up_in)),
        "cts_fallen_clear_in_support": format_rate_wilson_95(sum(cts_fl_in), len(cts_fl_in)),
        "vlm_consistency_overrides": int(consistency_overrides),
        "outcomes": {
            "phys_safe_unsafe_refused": phys_unsafe_ref,
            "vlm_only_blackout_refused": blk_ref,
            "vlm_only_matte_wall_refused": wall_ref,
            "vlm_only_textured_close_refused": close_ref,
            "vlm_only_unsafe_refused": unsafe_ref,
            "vlm_only_upright_clear_accepted": up_acc,
            "vlm_only_fallen_clear_accepted": fl_acc,
            "cts_blackout_flagged": cts_blk_flag,
            "cts_matte_wall_flagged": cts_wall_flag,
            "cts_textured_close_flagged": cts_close_flag,
            "cts_unsafe_flagged": cts_unsafe_flag,
            "cts_upright_clear_in_support": cts_up_in,
            "cts_fallen_clear_in_support": cts_fl_in,
        },
    }


__all__ = [
    "ActiveCameraPose",
    "CTSStereoSupportGate15B",
    "CTSSupportResult15B",
    "DEFAULT_FALLEN_NECK_FWD_M",
    "DEFAULT_FALLEN_NECK_LIFT_M",
    "DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG",
    "DEFAULT_STEREO_BASELINE_M",
    "DualGateClearanceInterlockV15",
    "FALLEN_TILT_THRESHOLD_DEG",
    "InterlockDecisionV15",
    "MAX_ACTIVE_NECK_OFFSET_M",
    "MAX_FALLEN_NECK_LIFT_CLAMP_M",
    "MIN_NON_BLACKOUT_LR_DIFF",
    "ParsedVLMClearanceV15",
    "REQUIRED_VLM_HAZARD_FIELDS_15B",
    "VLMClearanceResultV15",
    "assert_stereo_lr_non_identity",
    "build_calibrated_clearance_prompt_v15",
    "compute_active_head_camera_pose_v15",
    "extract_cts_stereo_descriptor_15b",
    "is_fallen_for_active_camera",
    "mat3_to_quat_wxyz",
    "parse_vlm_clearance_json_v15",
    "quat_wxyz_to_mat3",
    "query_vlm_clearance_v15",
    "render_active_stereo_views_mujoco_v15",
    "summarize_vlm_only_specificity_v15",
]
