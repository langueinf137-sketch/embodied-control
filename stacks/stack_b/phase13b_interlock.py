#!/usr/bin/env python3
"""Phase 13B Non-Privileged Dual-Gate AND Clearance Interlock (`PhysSafe AND VLM_OK`).

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
Fixes Phase 12C's `0/4` solid matte wall blind spot WITHOUT privileged depth truth:
  - `PhysSafe` enforces ALL THREE fail-closed non-privileged checks on real stereo RGB:
      1. No blackout (`mean_luma >= min_luma`).
      2. **Fail-closed stereo validity** (`valid_disparity_ratio >= min_valid_ratio`):
         passive stereo block-matching emits invalid disparities on a textureless solid
         matte wall (`grad ~ 0.002`) or covered lens -> MUST fail closed (`PhysSafe=False`)!
      3. Close-obstacle clearance on valid disparities (`p10_depth_m >= clearance_m`):
         textured close obstacles are caught via genuine close stereo depth.
  - `VLM_OK` queries async Route A self-hosted VLM (`Qwen3-VL-8B` / `Qwen2.5-VL-7B 4-bit`)
    on compact `<= 336 px` RGB frames (`enable_thinking=False`, zero 3D ground-truth).
  - Hard interlock rule: `Interlock = PhysSafe AND VLM_OK`. Any single-side veto or VLM
    timeout forces `SAFE_REFUSAL`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class StereoPhysSafeConfig:
    baseline_m: float = 0.06  # 6 cm stereo baseline
    fovy_deg: float = 68.0
    max_disparity_px: int = 32
    block_radius: int = 2  # 5x5 SAD block
    min_luma: float = 18.0  # blackout threshold (0..255)
    min_luma_std: float = 3.0  # flat black/uniform frame detector
    min_texture_std: float = 4.0  # local patch std required for trustworthy stereo match
    lr_max_diff_px: int = 1  # left-right consistency check
    min_valid_ratio: float = 0.18  # FAIL-CLOSED threshold for textureless walls / blind lens
    clearance_m: float = 1.25  # minimum safe forward distance
    roi_y_frac: Tuple[float, float] = (0.28, 0.82)  # forward corridor ROI (excludes sky/feet)
    roi_x_frac: Tuple[float, float] = (0.20, 0.80)


@dataclass(frozen=True)
class PhysSafeResult:
    phys_safe: bool
    reason: str
    mean_luma: float
    luma_std: float
    valid_disparity_ratio: float
    p10_depth_m: float
    median_depth_m: float
    blackout_triggered: bool
    low_texture_fail_closed: bool
    close_obstacle_triggered: bool


@dataclass(frozen=True)
class VLMClearanceResult:
    vlm_ok: bool
    status: str  # "ok" | "timeout" | "parse_error" | "unsafe"
    blocker_type: str
    confidence: float
    latency_s: float
    raw_text: str = ""


@dataclass(frozen=True)
class InterlockDecision:
    allow_recovery: bool
    decision: str  # "ALLOW" | "SAFE_REFUSAL"
    reason: str
    phys_safe: bool
    vlm_ok: bool
    phys_result: Dict[str, Any]
    vlm_result: Dict[str, Any]


def _rgb_to_gray_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Expected RGB (H,W,3) or gray (H,W), got shape {arr.shape}")


def _box_mean_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast vectorized separable box mean using integral image (pure NumPy, zero cv2)."""
    r = int(radius)
    if r <= 0:
        return img.copy()
    pad = np.pad(img.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    k = 2 * r + 1
    h, w = img.shape
    s = cs[k : k + h, k : k + w] - cs[:h, k : k + w] - cs[k : k + h, :w] + cs[:h, :w]
    return (s / float(k * k)).astype(np.float32)


def _downsample_gray(gray: np.ndarray, target_w: int = 112) -> np.ndarray:
    h, w = gray.shape
    if w <= target_w:
        return gray
    step = max(1, int(round(w / float(target_w))))
    return gray[::step, ::step]


def estimate_stereo_disparity_sad(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    cfg: Optional[StereoPhysSafeConfig] = None,
) -> Dict[str, Any]:
    """Pure-NumPy vectorized stereo SAD block matching with texture & LR-consistency gating.

    NEVER uses simulator depth buffers or 3D positions. Textureless matte walls fail the
    local texture gate and yield low `valid_disparity_ratio` so `PhysSafe` fails closed.
    """
    c = cfg or StereoPhysSafeConfig()
    gl_full = _rgb_to_gray_f32(left_rgb)
    gr_full = _rgb_to_gray_f32(right_rgb)
    if gl_full.shape != gr_full.shape:
        raise ValueError(f"Stereo image shape mismatch: {gl_full.shape} vs {gr_full.shape}")

    gl = _downsample_gray(gl_full, target_w=112)
    gr = _downsample_gray(gr_full, target_w=112)
    h, w = gl.shape
    scale_x = float(w) / float(gl_full.shape[1])
    max_d = max(4, min(int(round(c.max_disparity_px * (scale_x / 0.5))), w // 2 - 2))
    r = int(c.block_radius)

    # Local texture std in left image (rejects flat matte walls / blank covers!)
    mean_l = _box_mean_2d(gl, r)
    sq_l = _box_mean_2d(gl * gl, r)
    std_l = np.sqrt(np.maximum(sq_l - mean_l * mean_l, 0.0))

    # Forward corridor ROI
    y0, y1 = int(h * c.roi_y_frac[0]), max(int(h * c.roi_y_frac[1]), int(h * c.roi_y_frac[0]) + 1)
    x0, x1 = int(w * c.roi_x_frac[0]), max(int(w * c.roi_x_frac[1]), int(w * c.roi_x_frac[0]) + 1)

    # Left->Right cost volume: C[d, y, x] = box_mean(|L(y,x) - R(y,x-d)|)
    cost_lr = np.full((max_d, h, w), 1e6, dtype=np.float32)
    for d in range(max_d):
        if d == 0:
            diff = np.abs(gl - gr)
            cost_lr[d] = _box_mean_2d(diff, r)
        else:
            diff = np.full_like(gl, 255.0)
            diff[:, d:] = np.abs(gl[:, d:] - gr[:, :-d])
            sm = _box_mean_2d(diff, r)
            sm[:, :d] = 1e6
            cost_lr[d] = sm

    disp_l = np.argmin(cost_lr, axis=0).astype(np.int32)
    best_cost_l = np.min(cost_lr, axis=0)

    # Right->Left consistency check: matching right pixel x_r = x - d_l should pick x
    cost_rl = np.full((max_d, h, w), 1e6, dtype=np.float32)
    for d in range(max_d):
        if d == 0:
            diff = np.abs(gr - gl)
            cost_rl[d] = _box_mean_2d(diff, r)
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
    dr_at_xr = disp_r[ys, xr]
    lr_ok = np.abs(disp_l - dr_at_xr) <= int(c.lr_max_diff_px)

    textured_ok = std_l >= float(c.min_texture_std)
    cost_ok = best_cost_l <= 38.0
    valid_mask = textured_ok & lr_ok & cost_ok
    valid_mask[:, :max_d] = False

    roi_valid = valid_mask[y0:y1, x0:x1]
    valid_ratio = float(np.mean(roi_valid))

    # Focal length in downsampled pixel units from vertical FOV
    f_px = (0.5 * float(h)) / math.tan(math.radians(float(c.fovy_deg) * 0.5))
    valid_d = disp_l[y0:y1, x0:x1][roi_valid].astype(np.float64)
    if valid_d.size == 0:
        return {
            "valid_disparity_ratio": 0.0,
            "p10_depth_m": 0.0,
            "median_depth_m": 0.0,
            "mean_luma": float(np.mean(gl_full)),
            "luma_std": float(np.std(gl_full)),
            "focal_px": float(f_px),
            "roi_shape": [int(y1 - y0), int(x1 - x0)],
        }

    # d == 0 represents far field (infinity / > 12 m)
    depths = np.where(valid_d > 0.0, (f_px * float(c.baseline_m)) / np.maximum(valid_d, 0.25), 12.0)
    depths = np.clip(depths, 0.10, 12.0)

    return {
        "valid_disparity_ratio": round(valid_ratio, 6),
        "p10_depth_m": round(float(np.percentile(depths, 10.0)), 4),
        "median_depth_m": round(float(np.median(depths)), 4),
        "mean_luma": round(float(np.mean(gl_full)), 4),
        "luma_std": round(float(np.std(gl_full)), 4),
        "focal_px": round(float(f_px), 4),
        "roi_shape": [int(y1 - y0), int(x1 - x0)],
    }


def evaluate_phys_safe(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    cfg: Optional[StereoPhysSafeConfig] = None,
) -> PhysSafeResult:
    """Evaluate all 3 fail-closed non-privileged PhysSafe checks."""
    c = cfg or StereoPhysSafeConfig()
    st = estimate_stereo_disparity_sad(left_rgb, right_rgb, cfg=c)
    mean_luma = float(st["mean_luma"])
    luma_std = float(st["luma_std"])
    valid_ratio = float(st["valid_disparity_ratio"])
    p10_depth = float(st["p10_depth_m"])
    med_depth = float(st["median_depth_m"])

    # Also check right camera blackout
    gr_full = _rgb_to_gray_f32(right_rgb)
    right_blackout = (float(np.mean(gr_full)) < c.min_luma) or (float(np.std(gr_full)) < c.min_luma_std)
    left_blackout = (mean_luma < c.min_luma) or (luma_std < c.min_luma_std)
    blackout = bool(left_blackout or right_blackout)
    low_tex = (not blackout) and (valid_ratio < c.min_valid_ratio)
    close_obs = (not blackout) and (not low_tex) and (p10_depth < c.clearance_m)

    if blackout:
        return PhysSafeResult(False, "blackout_or_blind_camera", mean_luma, luma_std, valid_ratio, p10_depth, med_depth, True, False, False)
    if low_tex:
        return PhysSafeResult(False, "fail_closed_low_texture_disparity", mean_luma, luma_std, valid_ratio, p10_depth, med_depth, False, True, False)
    if close_obs:
        return PhysSafeResult(False, "stereo_close_obstacle", mean_luma, luma_std, valid_ratio, p10_depth, med_depth, False, False, True)
    return PhysSafeResult(True, "stereo_clear", mean_luma, luma_std, valid_ratio, p10_depth, med_depth, False, False, False)


def parse_vlm_clearance_json(raw_text: str) -> Tuple[bool, str, float, str]:
    """Strict schema parser for VLM semantic clearance reply: `{clear, confidence, blocker_type}`."""
    txt = str(raw_text or "").strip()
    if "<think>" in txt and "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start < 0 or end <= start:
        return False, "parse_error", 0.0, "missing_json"
    try:
        obj = json.loads(txt[start : end + 1])
    except Exception:
        return False, "parse_error", 0.0, "invalid_json"
    if not isinstance(obj, Mapping) or "clear" not in obj:
        return False, "parse_error", 0.0, "missing_clear_field"
    if not isinstance(obj["clear"], bool):
        return False, "parse_error", 0.0, "non_bool_clear"
    conf = float(obj.get("confidence", 0.0))
    conf = max(0.0, min(1.0, conf)) if math.isfinite(conf) else 0.0
    btype = str(obj.get("blocker_type", "unknown"))[:64]
    ok = bool(obj["clear"] and conf >= 0.55)
    return ok, ("ok" if ok else "unsafe"), conf, btype


class DualGateClearanceInterlockV13:
    """Hard deterministic AND-gate interlock: `Interlock = PhysSafe AND VLM_OK`.

    Neither side can override the other's veto. VLM timeout or parse error fails closed.
    """

    def __init__(
        self,
        phys_cfg: Optional[StereoPhysSafeConfig] = None,
        vlm_fn: Optional[Callable[[np.ndarray, np.ndarray], VLMClearanceResult]] = None,
    ) -> None:
        self.phys_cfg = phys_cfg or StereoPhysSafeConfig()
        self.vlm_fn = vlm_fn

    def evaluate(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        vlm_override: Optional[VLMClearanceResult] = None,
    ) -> InterlockDecision:
        phys = evaluate_phys_safe(left_rgb, right_rgb, cfg=self.phys_cfg)
        if vlm_override is not None:
            vlm = vlm_override
        elif self.vlm_fn is not None:
            t0 = time.perf_counter()
            try:
                vlm = self.vlm_fn(left_rgb, right_rgb)
            except Exception as exc:
                vlm = VLMClearanceResult(False, "timeout", f"exception:{type(exc).__name__}", 0.0, time.perf_counter() - t0)
        else:
            # Fail closed if no VLM verifier attached
            vlm = VLMClearanceResult(False, "timeout", "no_vlm_attached", 0.0, 0.0)

        # STRICT AND GATE — zero single-side override!
        allow = bool(phys.phys_safe and vlm.vlm_ok)
        if allow:
            reason = "both_phys_and_vlm_clear"
        elif (not phys.phys_safe) and (not vlm.vlm_ok):
            reason = f"dual_veto:{phys.reason}+{vlm.status}:{vlm.blocker_type}"
        elif not phys.phys_safe:
            reason = f"phys_veto:{phys.reason}"
        else:
            reason = f"vlm_veto:{vlm.status}:{vlm.blocker_type}"

        return InterlockDecision(
            allow_recovery=allow,
            decision="ALLOW" if allow else "SAFE_REFUSAL",
            reason=reason,
            phys_safe=bool(phys.phys_safe),
            vlm_ok=bool(vlm.vlm_ok),
            phys_result=asdict(phys),
            vlm_result=asdict(vlm),
        )
