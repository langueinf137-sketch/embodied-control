#!/usr/bin/env python3
"""Deterministic, Episode-Consistent Visual OOD Perturbation Engine (Shared across Exp A & Exp B).

Applies realistic tabletop visual distribution shifts deterministically keyed by episode seed
so every evaluated method on the same seed sees the exact same visual environment:
  1. Illumination / contrast / gamma & RGB color-temperature shift.
  2. Spatial directional lighting gradient + low-frequency tabletop texture pattern.
  3. Non-occluding colored geometric clutter distractors placed strictly in the outer frame
     margins (never obscuring the central workspace play area [22%..78%]).
  4. Mild deterministic camera sensor readout noise (sigma = 4.0 / 255).

Pure NumPy, MIT/Apache-2.0 clean-room implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class VisualOODProfile:
    ep_seed: int
    brightness_gain: float
    contrast_gain: float
    gamma: float
    rgb_tint: Tuple[float, float, float]
    grad_angle: float
    grad_amp: float
    tex_freq_x: float
    tex_freq_y: float
    tex_phase: float
    tex_amp: float
    # List of (kind, x0_frac, y0_frac, w_frac, h_frac, (r, g, b))
    distractors: Tuple[Tuple[str, float, float, float, float, Tuple[int, int, int]], ...]
    noise_seed: int


def make_ood_profile(ep_seed: int) -> VisualOODProfile:
    """Create a deterministic, episode-consistent OOD visual perturbation profile."""
    rng = np.random.default_rng(70000 + int(ep_seed))
    brightness_gain = float(rng.uniform(0.74, 1.28))
    contrast_gain = float(rng.uniform(0.80, 1.26))
    gamma = float(rng.uniform(0.82, 1.24))
    rgb_tint = (
        float(rng.uniform(0.86, 1.15)),
        float(rng.uniform(0.86, 1.15)),
        float(rng.uniform(0.86, 1.15)),
    )
    grad_angle = float(rng.uniform(0.0, 2.0 * np.pi))
    grad_amp = float(rng.uniform(14.0, 26.0))
    tex_freq_x = float(rng.uniform(2.5, 6.0))
    tex_freq_y = float(rng.uniform(2.5, 6.0))
    tex_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    tex_amp = float(rng.uniform(9.0, 16.0))

    # Place 3 colored clutter distractors strictly inside outer margin strips
    # (never overlapping central [0.22..0.78] x [0.22..0.78] cube/goal play region).
    margin_zones = [
        (0.02, 0.02, 0.16, 0.16),   # top-left
        (0.82, 0.02, 0.16, 0.16),   # top-right
        (0.02, 0.82, 0.16, 0.16),   # bottom-left
        (0.82, 0.82, 0.16, 0.16),   # bottom-right
        (0.35, 0.02, 0.30, 0.14),   # top-center border
    ]
    chosen_idx = rng.choice(len(margin_zones), size=3, replace=False)
    distractors: List[Tuple[str, float, float, float, float, Tuple[int, int, int]]] = []
    for idx in chosen_idx:
        zx, zy, zw, zh = margin_zones[int(idx)]
        w = float(rng.uniform(0.06, min(0.13, zw)))
        h = float(rng.uniform(0.06, min(0.13, zh)))
        x0 = float(rng.uniform(zx, zx + max(0.005, zw - w)))
        y0 = float(rng.uniform(zy, zy + max(0.005, zh - h)))
        color = (
            int(rng.integers(30, 240)),
            int(rng.integers(30, 240)),
            int(rng.integers(30, 240)),
        )
        kind = "circle" if float(rng.random()) < 0.5 else "rect"
        distractors.append((kind, x0, y0, w, h, color))

    return VisualOODProfile(
        ep_seed=int(ep_seed),
        brightness_gain=brightness_gain,
        contrast_gain=contrast_gain,
        gamma=gamma,
        rgb_tint=rgb_tint,
        grad_angle=grad_angle,
        grad_amp=grad_amp,
        tex_freq_x=tex_freq_x,
        tex_freq_y=tex_freq_y,
        tex_phase=tex_phase,
        tex_amp=tex_amp,
        distractors=tuple(distractors),
        noise_seed=int(rng.integers(1, 2**31 - 1)),
    )


def apply_visual_ood(rgb_uint8: np.ndarray, ep_seed: int, step_idx: int = 0) -> np.ndarray:
    """Apply deterministic Visual OOD shift to an RGB uint8 image (H, W, 3)."""
    assert rgb_uint8.ndim == 3 and rgb_uint8.shape[2] == 3 and rgb_uint8.dtype == np.uint8, (
        f"Expected (H, W, 3) uint8 RGB image, got {rgb_uint8.shape} {rgb_uint8.dtype}"
    )
    prof = make_ood_profile(ep_seed)
    h, w, _ = rgb_uint8.shape

    img = rgb_uint8.astype(np.float32) / 255.0
    # 1. Gamma + contrast + brightness + color temperature tint
    img = np.power(np.clip(img, 1e-5, 1.0), prof.gamma)
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * prof.contrast_gain + mean_rgb
    tint = np.array(prof.rgb_tint, dtype=np.float32).reshape(1, 1, 3)
    img = img * prof.brightness_gain * tint * 255.0

    # 2. Directional lighting gradient + low-frequency tabletop surface texture wave
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    grad = (xs * np.cos(prof.grad_angle) + ys * np.sin(prof.grad_angle)) * prof.grad_amp
    tex = np.sin(prof.tex_freq_x * np.pi * xs + prof.tex_phase) * np.cos(prof.tex_freq_y * np.pi * ys) * prof.tex_amp
    img = img + (grad + tex)[:, :, None]

    # 3. Mild deterministic sensor Gaussian readout noise
    noise_rng = np.random.default_rng(prof.noise_seed + int(step_idx) * 997)
    img = img + noise_rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
    out = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

    # 4. Outer-margin colored clutter distractors (non-occluding central play area)
    yy, xx = np.ogrid[:h, :w]
    for kind, x0f, y0f, wf, hf, (r, g, b) in prof.distractors:
        x0 = int(round(x0f * w))
        y0 = int(round(y0f * h))
        x1 = max(x0 + 2, min(w, int(round((x0f + wf) * w))))
        y1 = max(y0 + 2, min(h, int(round((y0f + hf) * h))))
        if kind == "rect":
            out[y0:y1, x0:x1, 0] = r
            out[y0:y1, x0:x1, 1] = g
            out[y0:y1, x0:x1, 2] = b
        else:
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            rx = max(1.0, 0.5 * (x1 - x0))
            ry = max(1.0, 0.5 * (y1 - y0))
            mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            out[mask, 0] = r
            out[mask, 1] = g
            out[mask, 2] = b

    return np.ascontiguousarray(out)
