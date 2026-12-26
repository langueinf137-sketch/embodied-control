#!/usr/bin/env python3
"""Phase 8B Native 3D MuJoCo Procedural Arena/Floor/Rail/Lighting Randomization (arXiv:2612.26987 + CALI 2026.12).

Strictly non-invasive over immutable `phase7b_g1_env.py` and `g1_phase7b_scene.mjb`:
  1. Randomizes ONLY arena background elements:
       - Floor material (`groundplane`: `mat_rgba`, `mat_texrepeat`, `mat_specular`, `mat_shininess`,
         `mat_reflectance`, and procedural `tex_data` texture patterns uploaded safely if renderer attached),
       - Floor geom (`terrain` `geom_rgba`),
       - Arena side rails (`arena_rail_left`, `arena_rail_right` `geom_rgba`),
       - Overhead arena lighting (`sun`, `arena_sun` diffuse/ambient/specular/direction + `vis.headlight`).
  2. STRICTLY PRESERVES physical task geometry & semantics:
       - `target_beacon_*` (crimson target orb, pedestal, base ring) NEVER modified,
       - `obstacle_0..2_*` and `dynamic_popup_obstacle_*` NEVER modified,
       - ALL `robot/*` geoms, kinematics, and actuator gains NEVER modified!
  3. 100% DISJOINT hue, texture pattern, and spatial-frequency palettes between:
       - `palette_split="train"`       : Train seeds `3000..3099` ONLY! Hue in `[0.06,0.22] U [0.46,0.64]`,
         orthogonal checker floor tiles, `texrepeat in [2.0, 6.5]`.
       - `palette_split="eval_unseen"` : Held-out val `3100..3119` BG-swap probes & blind `8000..8023`
         `unseen_mujoco_bg_swap` domain ONLY! Hue in `[0.27,0.41] U [0.72,0.88]` (ZERO hue overlap with train!),
         novel diagonal-chevron / plank-stripe floor pattern, `texrepeat in [7.0, 10.5]`, opposite sun azimuth.
  4. 100% orthogonal to 2D test `visual_ood.py` (ZERO sinusoidal waves, ZERO 2D margin distractors, ZERO occlusion!).
  5. REM-P6-3 bit-exact material & lighting restore in `restore_arena_bg_materials()` and `Phase8BG1Env.reset()`.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from phase7b_g1_env import DEFAULT_S0_CKPT_W1, G1Phase7BEnv

BG_GEOM_NAMES: Tuple[str, ...] = ("arena_rail_left", "arena_rail_right", "terrain")
PROTECTED_TASK_GEOM_NAMES: Tuple[str, ...] = (
    "target_beacon_post",
    "target_beacon_orb",
    "target_beacon_base_ring",
    "obstacle_0_geom",
    "obstacle_0_cap",
    "obstacle_1_geom",
    "obstacle_1_cap",
    "obstacle_2_geom",
    "obstacle_2_cap",
    "dynamic_popup_obstacle_geom",
)

# Strictly disjoint HSV hue intervals (zero overlap between train & eval_unseen, avoiding crimson beacon!)
TRAIN_HUE_INTERVALS: Tuple[Tuple[float, float], ...] = ((0.06, 0.22), (0.46, 0.64))
EVAL_UNSEEN_HUE_INTERVALS: Tuple[Tuple[float, float], ...] = ((0.27, 0.41), (0.72, 0.88))

MUJOCO_BG_RAND_SPEC: Dict[str, Any] = {
    "name": "MuJoCo_3D_Procedural_Arena_BG_Randomization_v8",
    "randomized_elements": [
        "floor_material_groundplane (mat_rgba, mat_texrepeat, mat_specular, mat_shininess, mat_reflectance, procedural tex_data)",
        "terrain_geom_rgba",
        "arena_rail_left_geom_rgba",
        "arena_rail_right_geom_rgba",
        "overhead_lights (sun, arena_sun diffuse/ambient/specular/dir + vis.headlight)",
    ],
    "strictly_preserved_elements": list(PROTECTED_TASK_GEOM_NAMES) + ["all robot/* geoms & physics/actuators"],
    "train_palette": {
        "hue_intervals": [list(iv) for iv in TRAIN_HUE_INTERVALS],
        "floor_pattern": "orthogonal_checkerboard",
        "texrepeat_range": [2.0, 6.5],
    },
    "eval_unseen_palette": {
        "hue_intervals": [list(iv) for iv in EVAL_UNSEEN_HUE_INTERVALS],
        "floor_pattern": "diagonal_chevron_or_plank_stripes",
        "texrepeat_range": [7.0, 10.5],
        "disjoint_from_train_hue_and_pattern": True,
    },
    "orthogonal_to_2d_visual_ood": True,
    "zero_2d_sinusoidal_waves": True,
    "zero_2d_margin_distractors": True,
    "zero_occlusion_cutouts": True,
}


@dataclass
class ArenaMaterialSnapshot:
    """Bit-exact snapshot of baseline MuJoCo arena materials, textures, rail colors, and lights (REM-P6-3)."""

    bg_geom_ids: Tuple[int, ...]
    bg_geom_rgba: np.ndarray
    mat_id: int
    mat_rgba: np.ndarray
    mat_texrepeat: np.ndarray
    mat_specular: np.ndarray
    mat_shininess: np.ndarray
    mat_reflectance: np.ndarray
    tex_id: int
    tex_data: np.ndarray
    light_diffuse: np.ndarray
    light_ambient: np.ndarray
    light_specular: np.ndarray
    light_pos: np.ndarray
    light_dir: np.ndarray
    headlight_ambient: np.ndarray
    headlight_diffuse: np.ndarray
    headlight_specular: np.ndarray


def _find_bg_ids(model: mujoco.MjModel) -> Tuple[Tuple[int, ...], int, int]:
    bg_gids: List[int] = []
    for gname in BG_GEOM_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            bg_gids.append(int(gid))
    mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")
    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "groundplane")
    return tuple(bg_gids), int(mat_id), int(tex_id)


def capture_arena_bg_snapshot(model: mujoco.MjModel) -> ArenaMaterialSnapshot:
    """Capture an exact baseline copy of all mutable arena background arrays for REM-P6-3 restore."""
    bg_gids, mat_id, tex_id = _find_bg_ids(model)
    bg_rgba = np.array([model.geom_rgba[g].copy() for g in bg_gids], dtype=np.float32)
    return ArenaMaterialSnapshot(
        bg_geom_ids=bg_gids,
        bg_geom_rgba=bg_rgba,
        mat_id=mat_id,
        mat_rgba=model.mat_rgba.copy(),
        mat_texrepeat=model.mat_texrepeat.copy(),
        mat_specular=model.mat_specular.copy(),
        mat_shininess=model.mat_shininess.copy(),
        mat_reflectance=model.mat_reflectance.copy(),
        tex_id=tex_id,
        tex_data=model.tex_data.copy() if model.ntex > 0 else np.zeros(0, dtype=np.uint8),
        light_diffuse=model.light_diffuse.copy(),
        light_ambient=model.light_ambient.copy(),
        light_specular=model.light_specular.copy(),
        light_pos=model.light_pos.copy(),
        light_dir=model.light_dir.copy(),
        headlight_ambient=np.array(model.vis.headlight.ambient, dtype=np.float32).copy(),
        headlight_diffuse=np.array(model.vis.headlight.diffuse, dtype=np.float32).copy(),
        headlight_specular=np.array(model.vis.headlight.specular, dtype=np.float32).copy(),
    )


def _upload_texture_if_attached(
    model: mujoco.MjModel,
    tex_id: int,
    renderers: Optional[List[Optional[mujoco.Renderer]]] = None,
) -> None:
    if tex_id < 0 or not renderers:
        return
    for r in renderers:
        if r is None:
            continue
        ctx = getattr(r, "_mjr_context", None)
        if ctx is not None:
            try:
                mujoco.mjr_uploadTexture(model, ctx, int(tex_id))
            except Exception:
                pass


def restore_arena_bg_materials(
    model: mujoco.MjModel,
    snapshot: ArenaMaterialSnapshot,
    renderers: Optional[List[Optional[mujoco.Renderer]]] = None,
) -> None:
    """Bit-identically restore baseline MuJoCo arena floor, rails, texture, and lights (REM-P6-3!)."""
    for idx, gid in enumerate(snapshot.bg_geom_ids):
        model.geom_rgba[gid] = snapshot.bg_geom_rgba[idx]
    model.mat_rgba[:] = snapshot.mat_rgba
    model.mat_texrepeat[:] = snapshot.mat_texrepeat
    model.mat_specular[:] = snapshot.mat_specular
    model.mat_shininess[:] = snapshot.mat_shininess
    model.mat_reflectance[:] = snapshot.mat_reflectance
    if snapshot.tex_data.size > 0 and model.ntex > 0:
        model.tex_data[:] = snapshot.tex_data
        _upload_texture_if_attached(model, snapshot.tex_id, renderers)
    model.light_diffuse[:] = snapshot.light_diffuse
    model.light_ambient[:] = snapshot.light_ambient
    model.light_specular[:] = snapshot.light_specular
    model.light_pos[:] = snapshot.light_pos
    model.light_dir[:] = snapshot.light_dir
    model.vis.headlight.ambient[:] = snapshot.headlight_ambient
    model.vis.headlight.diffuse[:] = snapshot.headlight_diffuse
    model.vis.headlight.specular[:] = snapshot.headlight_specular


def _sample_hue_from_intervals(rng: np.random.Generator, intervals: Tuple[Tuple[float, float], ...]) -> float:
    iv = intervals[int(rng.integers(0, len(intervals)))]
    return float(rng.uniform(iv[0], iv[1]))


def _hsv_to_rgb_array(h: float, s: float, v: float) -> np.ndarray:
    r, g, b = colorsys.hsv_to_rgb(float(h) % 1.0, float(np.clip(s, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0)))
    return np.array([r, g, b], dtype=np.float32)


def _generate_procedural_floor_texture(
    height: int,
    width: int,
    nchan: int,
    rgb1_u8: np.ndarray,
    rgb2_u8: np.ndarray,
    palette_split: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate procedural tile texture strictly disjoint in pattern between `train` and `eval_unseen`."""
    yy, xx = np.mgrid[0:height, 0:width]
    if palette_split == "train":
        # Orthogonal checkerboard / grid tiles (train regime)
        n_cells = int(rng.choice([2, 4, 6]))
        cell_h = max(1, height // n_cells)
        cell_w = max(1, width // n_cells)
        mask = (((yy // cell_h) + (xx // cell_w)) % 2) == 0
    else:
        # Held-out unseen regime: diagonal chevron or plank stripes (NEVER orthogonal checker!)
        mode = int(rng.integers(0, 2))
        if mode == 0:
            period = max(12, int(width // int(rng.choice([3, 5]))))
            diag = (xx + yy) % period
            mask = diag < (period // 2)
        else:
            stripe_w = max(8, int(height // int(rng.choice([6, 8, 10]))))
            mask = ((yy // stripe_w) % 2) == 0

    tex = np.empty((height, width, nchan), dtype=np.uint8)
    tex[mask, :3] = rgb1_u8
    tex[~mask, :3] = rgb2_u8
    if nchan == 4:
        tex[:, :, 3] = 255
    return tex


def randomize_arena_bg_materials(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    *,
    palette_split: str = "train",
    renderers: Optional[List[Optional[mujoco.Renderer]]] = None,
) -> Dict[str, Any]:
    """Randomize ONLY MuJoCo arena floor, side rails, and overhead lighting (NEVER target/obstacles/robot!).

    `palette_split`:
      - `"train"`       : Strictly training hue/checker/texrepeat subspace (`3000..3099` ONLY!).
      - `"eval_unseen"` : Strictly disjoint held-out hue/stripe/texrepeat subspace (`3100..3119` val & `8000..8023` blind!).
    """
    assert palette_split in ("train", "eval_unseen"), f"Invalid palette_split '{palette_split}'"
    intervals = TRAIN_HUE_INTERVALS if palette_split == "train" else EVAL_UNSEEN_HUE_INTERVALS
    bg_gids, mat_id, tex_id = _find_bg_ids(model)

    # 1. Floor material (`groundplane`) + procedural texture
    h_floor = _sample_hue_from_intervals(rng, intervals)
    s_floor = float(rng.uniform(0.18, 0.52))
    v_floor = float(rng.uniform(0.55, 0.92))
    floor_tint = _hsv_to_rgb_array(h_floor, s_floor, v_floor)

    h_tile2 = _sample_hue_from_intervals(rng, intervals)
    c1 = np.clip(np.rint(_hsv_to_rgb_array(h_floor, s_floor * 0.85, float(rng.uniform(0.62, 0.90))) * 255.0), 15, 245).astype(np.uint8)
    c2 = np.clip(np.rint(_hsv_to_rgb_array(h_tile2, float(rng.uniform(0.15, 0.50)), float(rng.uniform(0.24, 0.52))) * 255.0), 15, 245).astype(np.uint8)

    if palette_split == "train":
        rep_x = float(rng.uniform(2.0, 6.5))
        rep_y = float(rng.uniform(2.0, 6.5))
    else:
        rep_x = float(rng.uniform(7.0, 10.5))
        rep_y = float(rng.uniform(7.0, 10.5))

    if mat_id >= 0:
        model.mat_rgba[mat_id, :3] = floor_tint
        model.mat_rgba[mat_id, 3] = 1.0
        model.mat_texrepeat[mat_id, 0] = rep_x
        model.mat_texrepeat[mat_id, 1] = rep_y
        model.mat_specular[mat_id] = float(rng.uniform(0.08, 0.70))
        model.mat_shininess[mat_id] = float(rng.uniform(0.15, 0.85))
        model.mat_reflectance[mat_id] = float(rng.uniform(0.0, 0.25))

    if tex_id >= 0 and model.ntex > tex_id:
        th = int(model.tex_height[tex_id])
        tw = int(model.tex_width[tex_id])
        tc = int(model.tex_nchannel[tex_id])
        adr = int(model.tex_adr[tex_id])
        nbytes = th * tw * tc
        if adr + nbytes <= model.tex_data.size:
            proc_tex = _generate_procedural_floor_texture(th, tw, tc, c1, c2, palette_split, rng)
            model.tex_data[adr : adr + nbytes] = proc_tex.reshape(-1)
            _upload_texture_if_attached(model, tex_id, renderers)

    # 2. Arena side rails & terrain geom_rgba (strictly ONLY `BG_GEOM_NAMES`)
    rail_rgbs: Dict[str, List[float]] = {}
    for gid in bg_gids:
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or str(gid)
        if gname == "terrain":
            t_col = _hsv_to_rgb_array(h_floor, s_floor * 0.45, float(rng.uniform(0.45, 0.80)))
            model.geom_rgba[gid, :3] = t_col
            model.geom_rgba[gid, 3] = 1.0
        else:
            h_r = _sample_hue_from_intervals(rng, intervals)
            r_col = _hsv_to_rgb_array(h_r, float(rng.uniform(0.28, 0.70)), float(rng.uniform(0.32, 0.78)))
            model.geom_rgba[gid, :3] = r_col
            model.geom_rgba[gid, 3] = 1.0
            rail_rgbs[gname] = [round(float(x), 4) for x in r_col]

    # 3. Overhead arena lighting (color temperature, ambient/diffuse balance, overhead azimuth)
    if palette_split == "train":
        lt_tint = rng.uniform(0.82, 1.12, size=(3,)).astype(np.float32)
        az_rad = float(rng.uniform(-0.85, 0.85))
    else:
        # Distinct held-out cool/tinted light color & opposite azimuth quadrant
        lt_tint = np.array(
            [float(rng.uniform(0.76, 0.96)), float(rng.uniform(0.88, 1.14)), float(rng.uniform(0.92, 1.18))],
            dtype=np.float32,
        )
        az_rad = float(rng.uniform(2.05, 3.85))

    diff_scale0 = float(rng.uniform(0.55, 0.98))
    diff_scale1 = float(rng.uniform(0.62, 1.05))
    amb_val = float(rng.uniform(0.02, 0.24))

    if model.nlight >= 1:
        model.light_diffuse[0] = np.clip(0.70 * diff_scale0 * lt_tint, 0.25, 1.0)
        model.light_ambient[0] = np.clip(amb_val * lt_tint, 0.0, 0.35)
        model.light_specular[0] = np.clip(float(rng.uniform(0.10, 0.45)) * lt_tint, 0.05, 0.60)
    if model.nlight >= 2:
        model.light_diffuse[1] = np.clip(0.85 * diff_scale1 * lt_tint, 0.28, 1.0)
        model.light_ambient[1] = np.clip(0.5 * amb_val * lt_tint, 0.0, 0.25)
        model.light_specular[1] = np.clip(float(rng.uniform(0.08, 0.40)) * lt_tint, 0.05, 0.55)
        r_xy = float(rng.uniform(1.8, 3.2))
        lx = 2.0 + r_xy * math.cos(az_rad)
        ly = r_xy * math.sin(az_rad)
        lz = float(rng.uniform(4.4, 6.2))
        model.light_pos[1] = [lx, ly, lz]
        ldir = np.array([1.6 - lx, -ly, -lz], dtype=np.float64)
        ldir = ldir / max(float(np.linalg.norm(ldir)), 1e-6)
        model.light_dir[1] = ldir

    hl_scale = float(rng.uniform(0.75, 1.15))
    model.vis.headlight.ambient[:] = np.clip(0.30 * hl_scale * lt_tint, 0.12, 0.48)
    model.vis.headlight.diffuse[:] = np.clip(0.60 * hl_scale * lt_tint, 0.30, 0.85)

    return {
        "palette_split": palette_split,
        "floor_hue": round(h_floor, 4),
        "floor_tint_rgb": [round(float(x), 4) for x in floor_tint],
        "texrepeat": [round(rep_x, 3), round(rep_y, 3)],
        "rail_rgbs": rail_rgbs,
        "light_tint": [round(float(x), 4) for x in lt_tint],
        "ambient": round(amb_val, 4),
    }


class Phase8BG1Env(G1Phase7BEnv):
    """Non-invasive Phase 8B subclass of `G1Phase7BEnv` with REM-P6-3 baseline MuJoCo material restore."""

    def __init__(
        self,
        mjb_path: Path,
        ckpt_dir: Path = DEFAULT_S0_CKPT_W1,
        device: str = "cuda:0",
        render_rgb: bool = True,
    ):
        super().__init__(mjb_path=mjb_path, ckpt_dir=ckpt_dir, device=device, render_rgb=render_rgb)
        self.baseline_bg_snapshot = capture_arena_bg_snapshot(self.model)
        self.active_bg_meta: Dict[str, Any] = {"palette_split": "clean_baseline"}

    def _active_renderers(self) -> List[Optional[mujoco.Renderer]]:
        return [self.fpv_renderer, self.ext_renderer]

    def restore_clean_arena_bg(self) -> None:
        restore_arena_bg_materials(self.model, self.baseline_bg_snapshot, renderers=self._active_renderers())
        self.active_bg_meta = {"palette_split": "clean_baseline"}

    def apply_procedural_arena_bg(self, rng: np.random.Generator, palette_split: str = "train") -> Dict[str, Any]:
        meta = randomize_arena_bg_materials(
            self.model,
            rng,
            palette_split=palette_split,
            renderers=self._active_renderers(),
        )
        self.active_bg_meta = meta
        return meta

    def reset(self, ep_seed: int) -> Dict[str, Any]:
        # REM-P6-3: Always restore clean baseline arena materials BEFORE resetting episode physics!
        self.restore_clean_arena_bg()
        return super().reset(ep_seed)
