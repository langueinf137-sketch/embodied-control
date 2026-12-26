#!/usr/bin/env python3
"""Phase 10B Broadened Zero-Leakage 3D MuJoCo Arena Background Randomization (`train_v10` vs immutable `eval_unseen`).

Strictly non-invasive over immutable `phase7b_g1_env.py` and `phase8b_mujoco_bg.py`:
  - `palette_split="train_v10"`: Broadened 3D visual diversity for training & held-out calibration (`3000..3099`,
    `3100..3119`) covering 3 hue bands (`((0.04, 0.23), (0.45, 0.66), (0.91, 0.96))`), 3 procedural floor tile
    geometries (`orthogonal_checker`, `fine_grid_mortar`, `concentric_square_tiles`), wider `texrepeat` `[1.8, 6.8]`,
    and richer overhead lighting/specular/rail contrasts — 100% DISJOINT in hue, pattern, and texrepeat from
    immutable `eval_unseen` (`(0.27, 0.41) U (0.72, 0.88)`, diagonal-chevron/plank-stripes, `texrepeat [7.0, 10.5]`)
    AND strictly avoiding the crimson target beacon (`hue in [0.97..1.00] U [0.00..0.03]`).
  - `palette_split="eval_unseen"`: Delegates VERBATIM to `phase8b_mujoco_bg.randomize_arena_bg_materials(..., palette_split="eval_unseen")`
    so blind `unseen_mujoco_bg_swap` (`8000..8023`) remains 100% apples-to-apples comparable with Phase 8B and 9B!
  - Preserves REM-P6-3 bit-exact material & lighting restore on `reset()` and NEVER modifies target/obstacles/robot.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from phase8b_mujoco_bg import (  # Strictly read-only reuse of verified immutable Phase 8B BG primitives
    BG_GEOM_NAMES,
    EVAL_UNSEEN_HUE_INTERVALS,
    PROTECTED_TASK_GEOM_NAMES,
    Phase8BG1Env,
    _find_bg_ids,
    _hsv_to_rgb_array,
    _sample_hue_from_intervals,
    _upload_texture_if_attached,
    randomize_arena_bg_materials,
)

# Broadened 3-band training HSV hue intervals (strictly disjoint from EVAL_UNSEEN (0.27,0.41) U (0.72,0.88) & crimson beacon!)
TRAIN_HUE_INTERVALS_V10: Tuple[Tuple[float, float], ...] = (
    (0.04, 0.23),
    (0.45, 0.66),
    (0.91, 0.96),
)

TRAIN_PATTERNS_V10: Tuple[str, ...] = (
    "orthogonal_checkerboard",
    "fine_grid_mortar",
    "concentric_square_tiles",
)

EVAL_UNSEEN_PATTERNS_V10: Tuple[str, ...] = (
    "diagonal_chevron",
    "plank_stripes",
)

TRAIN_TEXREPEAT_RANGE_V10: Tuple[float, float] = (1.8, 6.8)
EVAL_UNSEEN_TEXREPEAT_RANGE_V10: Tuple[float, float] = (7.0, 10.5)

MUJOCO_BG_RAND_SPEC_V10: Dict[str, Any] = {
    "name": "MuJoCo_3D_Procedural_Arena_BG_Randomization_v10_Broadened",
    "strictly_preserved_elements": list(PROTECTED_TASK_GEOM_NAMES) + ["all robot/* geoms & physics/actuators"],
    "train_v10_palette": {
        "hue_intervals": [list(iv) for iv in TRAIN_HUE_INTERVALS_V10],
        "floor_patterns": list(TRAIN_PATTERNS_V10),
        "texrepeat_range": list(TRAIN_TEXREPEAT_RANGE_V10),
    },
    "eval_unseen_palette": {
        "hue_intervals": [list(iv) for iv in EVAL_UNSEEN_HUE_INTERVALS],
        "floor_patterns": list(EVAL_UNSEEN_PATTERNS_V10),
        "texrepeat_range": list(EVAL_UNSEEN_TEXREPEAT_RANGE_V10),
        "delegates_verbatim_to_phase8b_eval_unseen": True,
        "disjoint_from_train_hue_pattern_and_texrepeat": True,
    },
    "orthogonal_to_2d_visual_ood": True,
    "zero_2d_sinusoidal_waves": True,
    "zero_2d_margin_distractors": True,
    "zero_occlusion_cutouts": True,
}


def verify_v10_palette_disjointness() -> bool:
    """Hard-assert zero hue, pattern, or texrepeat overlap between `train_v10` and `eval_unseen`."""
    for t_lo, t_hi in TRAIN_HUE_INTERVALS_V10:
        assert 0.03 < t_lo < t_hi < 0.97, f"Train hue interval {t_lo}..{t_hi} intrudes on crimson beacon!"
        for e_lo, e_hi in EVAL_UNSEEN_HUE_INTERVALS:
            overlap = min(t_hi, e_hi) - max(t_lo, e_lo)
            assert overlap <= 0.0, f"Hue leakage: train ({t_lo},{t_hi}) overlaps eval_unseen ({e_lo},{e_hi})"
    assert set(TRAIN_PATTERNS_V10).isdisjoint(set(EVAL_UNSEEN_PATTERNS_V10))
    assert TRAIN_TEXREPEAT_RANGE_V10[1] < EVAL_UNSEEN_TEXREPEAT_RANGE_V10[0]
    return True


def _generate_train_v10_floor_texture(
    height: int,
    width: int,
    nchan: int,
    rgb1_u8: np.ndarray,
    rgb2_u8: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, str]:
    """Generate broadened procedural floor tile texture strictly inside `train_v10` subspace."""
    yy, xx = np.mgrid[0:height, 0:width]
    pat = str(rng.choice(TRAIN_PATTERNS_V10))
    if pat == "orthogonal_checkerboard":
        n_cells = int(rng.choice([2, 4, 6, 8]))
        ch = max(1, height // n_cells)
        cw = max(1, width // n_cells)
        mask = (((yy // ch) + (xx // cw)) % 2) == 0
    elif pat == "fine_grid_mortar":
        cell = max(6, int(width // int(rng.choice([4, 6, 8]))))
        thick = max(2, cell // 6)
        mask = ((yy % cell) >= thick) & ((xx % cell) >= thick)
    else:
        # concentric_square_tiles (Chebyshev distance rings per orthogonal tile)
        cell = max(12, int(width // int(rng.choice([2, 3, 4]))))
        cy = np.abs((yy % cell) - cell * 0.5)
        cx = np.abs((xx % cell) - cell * 0.5)
        ring = (np.maximum(cy, cx) / max(cell * 0.16, 1.0)).astype(np.int32)
        mask = (ring % 2) == 0

    tex = np.empty((height, width, nchan), dtype=np.uint8)
    tex[mask, :3] = rgb1_u8
    tex[~mask, :3] = rgb2_u8
    if nchan == 4:
        tex[:, :, 3] = 255
    return tex, pat


def randomize_arena_bg_materials_v10(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    *,
    palette_split: str = "train_v10",
    renderers: Optional[List[Optional[mujoco.Renderer]]] = None,
) -> Dict[str, Any]:
    """Broadened 3D MuJoCo arena BG randomization (`train_v10`) with verbatim `eval_unseen` continuity."""
    if palette_split in ("eval_unseen", "train"):
        return randomize_arena_bg_materials(
            model, rng, palette_split=palette_split, renderers=renderers
        )
    assert palette_split == "train_v10", f"Invalid palette_split '{palette_split}'"
    verify_v10_palette_disjointness()
    bg_gids, mat_id, tex_id = _find_bg_ids(model)

    # 1. Floor material & broadened procedural texture
    h_floor = _sample_hue_from_intervals(rng, TRAIN_HUE_INTERVALS_V10)
    s_floor = float(rng.uniform(0.14, 0.62))
    v_floor = float(rng.uniform(0.45, 0.94))
    floor_tint = _hsv_to_rgb_array(h_floor, s_floor, v_floor)

    h_tile2 = _sample_hue_from_intervals(rng, TRAIN_HUE_INTERVALS_V10)
    c1 = np.clip(
        np.rint(_hsv_to_rgb_array(h_floor, s_floor * 0.90, float(rng.uniform(0.55, 0.94))) * 255.0),
        12, 248,
    ).astype(np.uint8)
    c2 = np.clip(
        np.rint(_hsv_to_rgb_array(h_tile2, float(rng.uniform(0.12, 0.58)), float(rng.uniform(0.18, 0.58))) * 255.0),
        12, 248,
    ).astype(np.uint8)

    pat_used = "none"
    if mat_id >= 0:
        model.mat_rgba[mat_id, :3] = floor_tint
        model.mat_rgba[mat_id, 3] = 1.0
        tx = float(rng.uniform(*TRAIN_TEXREPEAT_RANGE_V10))
        ty = float(rng.uniform(*TRAIN_TEXREPEAT_RANGE_V10))
        model.mat_texrepeat[mat_id] = [tx, ty]
        model.mat_specular[mat_id] = float(rng.uniform(0.02, 0.50))
        model.mat_shininess[mat_id] = float(rng.uniform(0.05, 0.65))
        model.mat_reflectance[mat_id] = float(rng.uniform(0.0, 0.22))
    else:
        tx, ty = 3.0, 3.0

    if tex_id >= 0 and model.ntex > 0:
        th = int(model.tex_height[tex_id])
        tw = int(model.tex_width[tex_id])
        nch = int(model.tex_nchannel[tex_id])
        adr = int(model.tex_adr[tex_id])
        sz = th * tw * nch
        if sz > 0 and adr + sz <= model.tex_data.size:
            tex_arr, pat_used = _generate_train_v10_floor_texture(th, tw, nch, c1, c2, rng)
            model.tex_data[adr : adr + sz] = tex_arr.reshape(-1)
            _upload_texture_if_attached(model, tex_id, renderers)

    # 2. Terrain & side rails (`arena_rail_left`, `arena_rail_right`, `terrain` ONLY!)
    rail_rgbs: Dict[str, List[float]] = {}
    for gid in bg_gids:
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        h_g = _sample_hue_from_intervals(rng, TRAIN_HUE_INTERVALS_V10)
        if gname == "terrain":
            rgb_g = _hsv_to_rgb_array(h_floor, s_floor * 0.70, float(rng.uniform(0.48, 0.90)))
        else:
            rgb_g = _hsv_to_rgb_array(h_g, float(rng.uniform(0.20, 0.72)), float(rng.uniform(0.32, 0.88)))
        model.geom_rgba[gid, :3] = rgb_g
        model.geom_rgba[gid, 3] = 1.0
        rail_rgbs[gname] = [round(float(x), 4) for x in rgb_g]

    # 3. Overhead arena lighting (broader intensity/warmth/azimuth within train_v10 hemisphere)
    if model.nlight > 0:
        warm_r = float(rng.uniform(0.84, 1.14))
        warm_g = float(rng.uniform(0.88, 1.08))
        warm_b = float(rng.uniform(0.84, 1.14))
        tint_l = np.array([warm_r, warm_g, warm_b], dtype=np.float32)
        for li in range(model.nlight):
            diff_scale = float(rng.uniform(0.45, 0.95))
            amb_scale = float(rng.uniform(0.14, 0.42))
            model.light_diffuse[li] = np.clip(diff_scale * tint_l, 0.15, 1.0)
            model.light_ambient[li] = np.clip(amb_scale * tint_l, 0.05, 0.55)
            model.light_specular[li] = np.clip(float(rng.uniform(0.10, 0.45)) * tint_l, 0.05, 0.65)
            az = float(rng.uniform(-1.35, 1.35))
            el = float(rng.uniform(-0.92, -0.45))
            dvec = np.array([np.cos(az) * np.sqrt(1.0 - el * el), np.sin(az) * np.sqrt(1.0 - el * el), el], dtype=np.float32)
            model.light_dir[li] = dvec / (np.linalg.norm(dvec) + 1e-8)

    hl_gain = float(rng.uniform(0.55, 1.12))
    model.vis.headlight.ambient[:] = np.clip(np.array([0.14, 0.14, 0.14], dtype=np.float32) * hl_gain, 0.04, 0.38)
    model.vis.headlight.diffuse[:] = np.clip(np.array([0.36, 0.36, 0.36], dtype=np.float32) * hl_gain, 0.12, 0.68)

    return {
        "palette_split": palette_split,
        "floor_hue": round(h_floor, 4),
        "floor_pattern": pat_used,
        "texrepeat": [round(tx, 3), round(ty, 3)],
        "bg_geom_rgbs": rail_rgbs,
    }


class Phase10BG1Env(Phase8BG1Env):
    """Phase 10B G1 env adding `train_v10` broadened 3D BG randomization while keeping `eval_unseen` 100% immutable."""

    def apply_procedural_arena_bg(
        self,
        rng: np.random.Generator,
        palette_split: str = "train_v10",
    ) -> Dict[str, Any]:
        return randomize_arena_bg_materials_v10(
            self.model,
            rng,
            palette_split=palette_split,
            renderers=self._active_renderers(),
        )
