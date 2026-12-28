"""Phase 21A (D3a): Zero-Proprio 25 mm Hover Multi-Frame Consensus Rescan + Adaptive Feather Spiral.

Addresses Phase 20 Wave 3A's (`v0.20.5-wave3a`) primary remaining bottleneck (`11/24` unlatched seeds
caused by single-frame pure-RGB visual jitter under `>10 mm` initial hole offset and `12 mm` spiral
capture ceiling) while strictly maintaining ALL zero-shortcut invariants:
  - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`
  - Wall contact preload strictly `1.8 mm` (`SPIRAL_WALL_PRELOAD_M_STRICT = 0.0018`, zero wall-shear slip).
  1. `MultiFrameHoverConsensusFilter21A`: Pure-visual temporal consensus filter accumulating `K = 5`
     consecutive 6D visual peg-to-hole predictions inside the `12..42 mm` (`~25 mm` nominal) pre-contact
     hover band and computing Huber/trimmed-median outlier-rejected consensus residuals, cutting single-frame
     YZ estimation variance before spiral anchor lock.
  2. `compute_hover_approach_pacing_21a`: Slows axial approach to `0.38x` for up to `4` hover-rescan ticks
     around `25 mm` standoff while lateral visual spread `sigma_yz > 1.8 mm`, allowing lateral IBVS centering
     to converge before wall contact.
  3. Two-stage constant-arc feather spiral (`12.0 mm` inner -> `16.0 mm` outer capture envelope) + 6D
     wrist-F/T bore admittance (`14.5 mm/tick` post-latch bore seating) + `0.55x -> 0.0x` latch-gated RL.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

SPIRAL_WALL_PRELOAD_M_21A: float = 0.0018
SPIRAL_OUTER_R_MAX_M_21A: float = 0.0160
BORE_INSERT_STEP_M_21A: float = 0.0145
HOVER_BAND_MIN_M_21A: float = 0.0120
HOVER_BAND_MAX_M_21A: float = 0.0420
HOVER_NOMINAL_M_21A: float = 0.0250
HOVER_WINDOW_FRAMES_21A: int = 5
HOVER_MAX_DWELL_TICKS_21A: int = 4
HOVER_YZ_CONVERGED_STD_M_21A: float = 0.0018
HOVER_DWELL_AXIAL_SCALE_21A: float = 0.38

PRE_LATCH_RESIDUAL_GAIN_21A: float = 0.55
POST_LATCH_RESIDUAL_GAIN_21A: float = 0.0
USES_PRIVILEGED_BORE_POSE_21A: bool = False


@dataclass(frozen=True)
class HoverRescanConfig21A:
    window_frames: int = HOVER_WINDOW_FRAMES_21A
    hover_min_m: float = HOVER_BAND_MIN_M_21A
    hover_max_m: float = HOVER_BAND_MAX_M_21A
    max_dwell_ticks: int = HOVER_MAX_DWELL_TICKS_21A
    converged_std_yz_m: float = HOVER_YZ_CONVERGED_STD_M_21A
    dwell_axial_scale: float = HOVER_DWELL_AXIAL_SCALE_21A
    outlier_huber_delta_m: float = 0.0080


class MultiFrameHoverConsensusFilter21A:
    """Zero-proprio temporal consensus filter over 6D visual `(dp_tip_to_hole, drot_peg_to_hole)` predictions."""

    USES_PROPRIO = False
    USES_QVEL = False
    USES_TCP_POS = False

    def __init__(self, cfg: HoverRescanConfig21A | None = None) -> None:
        self.cfg = cfg or HoverRescanConfig21A()
        self._buf: deque[np.ndarray] = deque(maxlen=max(2, int(self.cfg.window_frames)))
        self.rescan_frames_fused: int = 0
        self.last_raw_std_yz_m: float = 0.0
        self.last_consensus_std_yz_m: float = 0.0

    def reset(self) -> None:
        self._buf.clear()
        self.rescan_frames_fused = 0
        self.last_raw_std_yz_m = 0.0
        self.last_consensus_std_yz_m = 0.0

    def update_visual_6d(self, pred_6d: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Fuse visual-only 6D residual prediction via Huber-weighted trimmed consensus."""
        v = np.asarray(pred_6d, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(v)):
            return np.zeros(6, dtype=np.float64), {"frames": 0.0, "std_yz_mm": 0.0}

        dist_norm = float(np.linalg.norm(v[:3]))
        in_hover_band = bool(self.cfg.hover_min_m <= dist_norm <= self.cfg.hover_max_m)
        if not in_hover_band and dist_norm > self.cfg.hover_max_m * 1.35:
            while len(self._buf) > 1:
                self._buf.popleft()

        self._buf.append(v.copy())
        if in_hover_band:
            self.rescan_frames_fused += 1

        arr = np.stack(list(self._buf), axis=0)
        k = arr.shape[0]
        if k == 1:
            return v.copy(), {"frames": 1.0, "std_yz_mm": 0.0, "in_hover_band": float(in_hover_band)}

        med = np.median(arr, axis=0)
        dev = np.linalg.norm(arr[:, :3] - med[:3], axis=-1)
        delta = max(1e-4, float(self.cfg.outlier_huber_delta_m))
        huber_w = np.where(dev <= delta, 1.0, delta / np.maximum(dev, 1e-9))
        recency_w = np.linspace(0.65, 1.0, k, dtype=np.float64)
        w = huber_w * recency_w
        w = w / max(float(np.sum(w)), 1e-12)
        consensus = np.sum(arr * w[:, None], axis=0)

        raw_yz_std = float(np.linalg.norm(np.std(arr[:, 1:3], axis=0)))
        cons_yz_std = raw_yz_std / math.sqrt(float(k))
        self.last_raw_std_yz_m = raw_yz_std
        self.last_consensus_std_yz_m = cons_yz_std

        return consensus.astype(np.float64), {
            "frames": float(k),
            "raw_std_yz_mm": round(raw_yz_std * 1000.0, 3),
            "consensus_std_yz_mm": round(cons_yz_std * 1000.0, 3),
            "in_hover_band": float(in_hover_band),
        }


def compute_hover_approach_pacing_21a(
    pred_hole_tcp_6d: np.ndarray,
    *,
    dwell_ticks_used: int,
    consensus_std_yz_m: float,
    cfg: HoverRescanConfig21A | None = None,
) -> tuple[np.ndarray, bool]:
    """Attenuate forward axial step at ~25 mm hover standoff while multi-frame lateral consensus settles."""
    c = cfg or HoverRescanConfig21A()
    h = np.asarray(pred_hole_tcp_6d, dtype=np.float64).reshape(6).copy()
    dist = float(np.linalg.norm(h[:3]))
    should_dwell = bool(
        c.hover_min_m <= dist <= c.hover_max_m
        and int(dwell_ticks_used) < int(c.max_dwell_ticks)
        and float(consensus_std_yz_m) > float(c.converged_std_yz_m)
    )
    if should_dwell:
        ax_idx = int(np.argmax(np.abs(h[:3])))
        h[ax_idx] *= float(c.dwell_axial_scale)
    return h, should_dwell


def compute_two_stage_spiral_radius_cap_21a(
    spiral_ticks: int,
    *,
    inner_r_max_m: float = 0.0120,
    outer_r_max_m: float = SPIRAL_OUTER_R_MAX_M_21A,
    expand_after_ticks: int = 38,
) -> float:
    """Smoothly expand feather-spiral capture cap from 12.0 mm to 16.0 mm after inner sweep."""
    if int(spiral_ticks) <= int(expand_after_ticks):
        return float(inner_r_max_m)
    frac = min(1.0, float(int(spiral_ticks) - int(expand_after_ticks)) / 30.0)
    return float(inner_r_max_m + frac * (float(outer_r_max_m) - float(inner_r_max_m)))
