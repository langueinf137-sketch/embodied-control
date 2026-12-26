#!/usr/bin/env python3
"""Phase 10A: Real 3D ManiSkill 3 / SAPIEN Procedural Background Randomization (Zero Leakage).

Randomizes ONLY background scene visual elements on `env.unwrapped.table_scene`:
  - `table_scene.table` (`RenderBodyComponent` -> `render_shapes` -> `part.material` / `shape.material`:
    `set_base_color`, `set_roughness`, `set_metallic`, `set_specular`, and optional procedural
    `sapien.render.RenderTexture2D` via `set_base_color_texture` with safe `try/except` fallback).
  - `table_scene.ground` (same visual material randomization).
  - `env.unwrapped.scene.sub_scenes[0].set_ambient_light([r, g, b])` + directional light tint/intensity.

HARD INVARIANTS:
  - STRICTLY PRESERVES `cube`, `cubeA`, `cubeB`, `obj`, `goal_site`, `goal_region`, robot links,
    and ALL physics/collision shapes (`add_box_collision` untouched)!
  - 100% Disjoint Palette Splits (excluding red cubeA `[0.95..1.00, 0.00..0.04]` & green cubeB `[0.25..0.38]`):
      * `train_3d`:
          - Hue intervals: `((0.06, 0.20), (0.48, 0.64))`
          - Patterns: `("orthogonal_checker", "fine_grid", "wood_planks")`
          - Ambient light: `[0.32, 0.72]` with warm bias (`r > b`)
          - Roughness: `[0.35, 0.88]`
      * `eval_unseen_3d`:
          - Hue intervals: `((0.40, 0.45), (0.70, 0.88))`
          - Patterns: `("diagonal_chevron", "hex_stripes")`
          - Ambient light: `[0.22, 0.30]` or `[0.76, 0.90]` with opposite cool bias (`b > r`)
  - Bit-exact Clean restoration via `capture_ms3_bg_snapshot(env)` + `restore_ms3_bg_materials(env, snap)`.
  - Streaming `render_paired_3d_bg_for_task_demos(...)` replays ONLY training episodes (`seeds < 8000`,
    hard-asserted via `assert_no_blind_seed_leakage`), encodes frames on the fly through frozen
    `DINOv2-Small` into disk-backed shard memmaps (NEVER holding `29,625` raw RGB images in RAM!),
    verifies `max |qpos_replay - qpos_h5|`, and logs exact `real_3d_replay_frame_rate` honestly.
"""

from __future__ import annotations

import atexit
import colorsys
import gc
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path("/content/embodied-workspace/stacks/jepa_lewm"),
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))


# ---------------------------------------------------------------------------
# 100% Disjoint 3D Background Palette Splits & Cube Hue Exclusion Zones
# ---------------------------------------------------------------------------

RED_CUBE_HUE_EXCLUSION: Tuple[Tuple[float, float], ...] = ((0.00, 0.04), (0.95, 1.00))
GREEN_CUBE_HUE_EXCLUSION: Tuple[Tuple[float, float], ...] = ((0.25, 0.38),)

TRAIN_3D_BG_HUE_INTERVALS: Tuple[Tuple[float, float], ...] = ((0.06, 0.20), (0.48, 0.64))
EVAL_UNSEEN_3D_BG_HUE_INTERVALS: Tuple[Tuple[float, float], ...] = ((0.40, 0.45), (0.70, 0.88))

TRAIN_3D_BG_PATTERNS: Tuple[str, ...] = ("orthogonal_checker", "fine_grid", "wood_planks")
EVAL_UNSEEN_3D_BG_PATTERNS: Tuple[str, ...] = ("diagonal_chevron", "hex_stripes")

TRAIN_3D_AMBIENT_BANDS: Tuple[Tuple[float, float], ...] = ((0.32, 0.72),)
EVAL_UNSEEN_3D_AMBIENT_BANDS: Tuple[Tuple[float, float], ...] = ((0.22, 0.30), (0.76, 0.90))

TRAIN_3D_ROUGHNESS_RANGE: Tuple[float, float] = (0.35, 0.88)
EVAL_UNSEEN_3D_ROUGHNESS_RANGE: Tuple[float, float] = (0.22, 0.94)

# Strict allowlist: ONLY table & ground on `env.unwrapped.table_scene` may ever be mutated!
ALLOWED_TABLE_SCENE_BG_ATTRS: Tuple[str, ...] = ("table", "ground")

# Keeps newly uploaded RenderTexture2D handles alive while bound to an env; cleared on restore/re-randomize.
_ACTIVE_ENV_TEXTURES: Dict[int, List[Any]] = {}
_TEX_TMP_DIR: Optional[Path] = None
_TEX_RING_IDX: int = 0
_TEX_RING_SIZE: int = 32


def _cleanup_tex_tmp_dir() -> None:
    global _TEX_TMP_DIR
    if _TEX_TMP_DIR is not None and _TEX_TMP_DIR.exists():
        shutil.rmtree(_TEX_TMP_DIR, ignore_errors=True)
    _TEX_TMP_DIR = None


atexit.register(_cleanup_tex_tmp_dir)


def _intervals_overlap(
    a_list: Sequence[Tuple[float, float]],
    b_list: Sequence[Tuple[float, float]],
    margin: float = 0.0,
) -> bool:
    for a0, a1 in a_list:
        for b0, b1 in b_list:
            if (a0 - margin) <= b1 and (b0 - margin) <= a1:
                return True
    return False


def hue_in_intervals(h: float, intervals: Sequence[Tuple[float, float]], eps: float = 1e-9) -> bool:
    hf = float(h) % 1.0
    return any((lo - eps) <= hf <= (hi + eps) for lo, hi in intervals)


def verify_disjoint_3d_bg_palettes() -> Dict[str, Any]:
    """Hard-assert 100% disjointness across train_3d, eval_unseen_3d, and red/green cube hue bands."""
    assert not _intervals_overlap(TRAIN_3D_BG_HUE_INTERVALS, EVAL_UNSEEN_3D_BG_HUE_INTERVALS, margin=0.015), (
        "train_3d and eval_unseen_3d hue intervals overlap or lack >=0.015 separation!"
    )
    cube_excl = RED_CUBE_HUE_EXCLUSION + GREEN_CUBE_HUE_EXCLUSION
    assert not _intervals_overlap(TRAIN_3D_BG_HUE_INTERVALS, cube_excl, margin=0.015), (
        "train_3d hue intervals encroach on red cubeA or green cubeB exclusion bands!"
    )
    assert not _intervals_overlap(EVAL_UNSEEN_3D_BG_HUE_INTERVALS, cube_excl, margin=0.015), (
        "eval_unseen_3d hue intervals encroach on red cubeA or green cubeB exclusion bands!"
    )
    assert set(TRAIN_3D_BG_PATTERNS).isdisjoint(set(EVAL_UNSEEN_3D_BG_PATTERNS)), (
        "train_3d and eval_unseen_3d procedural patterns overlap!"
    )
    assert not _intervals_overlap(TRAIN_3D_AMBIENT_BANDS, EVAL_UNSEEN_3D_AMBIENT_BANDS, margin=0.015), (
        "train_3d and eval_unseen_3d ambient light intervals overlap!"
    )
    return {
        "train_3d_hues": [list(iv) for iv in TRAIN_3D_BG_HUE_INTERVALS],
        "eval_unseen_3d_hues": [list(iv) for iv in EVAL_UNSEEN_3D_BG_HUE_INTERVALS],
        "red_cube_exclusion": [list(iv) for iv in RED_CUBE_HUE_EXCLUSION],
        "green_cube_exclusion": [list(iv) for iv in GREEN_CUBE_HUE_EXCLUSION],
        "train_3d_patterns": list(TRAIN_3D_BG_PATTERNS),
        "eval_unseen_3d_patterns": list(EVAL_UNSEEN_3D_BG_PATTERNS),
        "train_3d_ambient_bands": [list(iv) for iv in TRAIN_3D_AMBIENT_BANDS],
        "eval_unseen_3d_ambient_bands": [list(iv) for iv in EVAL_UNSEEN_3D_AMBIENT_BANDS],
        "disjoint_verified": True,
    }


def _sample_from_intervals(rng: np.random.Generator, intervals: Sequence[Tuple[float, float]]) -> float:
    lengths = np.asarray([max(0.0, float(hi) - float(lo)) for lo, hi in intervals], dtype=np.float64)
    probs = lengths / float(lengths.sum())
    idx = int(rng.choice(len(intervals), p=probs))
    lo, hi = intervals[idx]
    return float(rng.uniform(lo, hi))


def sample_3d_bg_scene_spec(
    rng: np.random.Generator,
    palette_split: str = "train_3d",
) -> Dict[str, Any]:
    """Sample a complete 3D background material + lighting spec strictly inside `palette_split`."""
    if palette_split == "train_3d":
        hue_intervals = TRAIN_3D_BG_HUE_INTERVALS
        patterns = TRAIN_3D_BG_PATTERNS
        rough_lo, rough_hi = TRAIN_3D_ROUGHNESS_RANGE
        # Warm bias (r > b) strictly inside [0.32, 0.72] on ALL 3 channels:
        # base a in [0.36, 0.66], warm delta w in [0.03, 0.08] -> [0.331, 0.713] subset [0.32, 0.72]
        amb_base = float(rng.uniform(0.36, 0.66))
        amb_w = float(rng.uniform(0.03, 0.08))
        ambient_rgb = [
            round(amb_base * (1.0 + amb_w), 5),
            round(amb_base, 5),
            round(amb_base * (1.0 - amb_w), 5),
        ]
        dir_tint = [1.0 + 0.5 * amb_w, 1.0, 1.0 - 0.5 * amb_w]
        dir_scale = float(rng.uniform(0.85, 1.15))
        warmth_sign = "warm"
    elif palette_split == "eval_unseen_3d":
        hue_intervals = EVAL_UNSEEN_3D_BG_HUE_INTERVALS
        patterns = EVAL_UNSEEN_3D_BG_PATTERNS
        rough_lo, rough_hi = EVAL_UNSEEN_3D_ROUGHNESS_RANGE
        # Opposite cool bias (b > r) strictly inside [0.22, 0.30] OR [0.76, 0.90] on ALL 3 channels:
        if float(rng.random()) < 0.50:
            amb_base = float(rng.uniform(0.24, 0.28))
            amb_w = float(rng.uniform(0.03, 0.06))
        else:
            amb_base = float(rng.uniform(0.80, 0.85))
            amb_w = float(rng.uniform(0.03, 0.05))
        ambient_rgb = [
            round(amb_base * (1.0 - amb_w), 5),
            round(amb_base, 5),
            round(amb_base * (1.0 + amb_w), 5),
        ]
        dir_tint = [1.0 - 0.5 * amb_w, 1.0, 1.0 + 0.5 * amb_w]
        dir_scale = float(rng.uniform(0.75, 1.25))
        warmth_sign = "cool"
    else:
        raise ValueError(f"Unsupported palette_split={palette_split!r}; expected 'train_3d' or 'eval_unseen_3d'")

    def _sample_surface(is_table: bool) -> Dict[str, Any]:
        h1 = _sample_from_intervals(rng, hue_intervals)
        # Keep secondary hue strictly inside the SAME split's intervals (either identical hue or re-sampled)
        h2 = h1 if float(rng.random()) < 0.65 else _sample_from_intervals(rng, hue_intervals)
        s1 = float(rng.uniform(0.20, 0.56)) if is_table else float(rng.uniform(0.16, 0.50))
        v1 = float(rng.uniform(0.26, 0.78)) if is_table else float(rng.uniform(0.18, 0.66))
        s2 = float(np.clip(s1 + float(rng.uniform(-0.12, 0.12)), 0.12, 0.62))
        v_delta = float(rng.uniform(0.10, 0.22)) * (1.0 if v1 < 0.50 else -1.0)
        v2 = float(np.clip(v1 + v_delta, 0.14, 0.88))
        rgb1 = colorsys.hsv_to_rgb(h1, s1, v1)
        rgb2 = colorsys.hsv_to_rgb(h2, s2, v2)
        pat = str(patterns[int(rng.integers(0, len(patterns)))])
        freq = int(rng.integers(4, 13))
        roughness = float(rng.uniform(rough_lo, rough_hi))
        metallic = float(rng.uniform(0.0, 0.18))
        specular = float(rng.uniform(0.15, 0.65))
        return {
            "hue_primary": round(h1, 5),
            "hue_secondary": round(h2, 5),
            "rgb_primary": [round(float(c), 5) for c in rgb1],
            "rgb_secondary": [round(float(c), 5) for c in rgb2],
            "rgba_primary": [round(float(c), 5) for c in rgb1] + [1.0],
            "pattern": pat,
            "pattern_freq": freq,
            "roughness": round(roughness, 4),
            "metallic": round(metallic, 4),
            "specular": round(specular, 4),
        }

    return {
        "palette_split": palette_split,
        "warmth_sign": warmth_sign,
        "ambient_rgb": ambient_rgb,
        "directional_tint": [round(float(c), 5) for c in dir_tint],
        "directional_scale": round(dir_scale, 4),
        "table": _sample_surface(is_table=True),
        "ground": _sample_surface(is_table=False),
    }


def generate_procedural_bg_texture_rgba(
    spec: Dict[str, Any],
    surface: str = "table",
    resolution: int = 256,
) -> np.ndarray:
    """Synthesize a crisp deterministic `(R, R, 4)` uint8 RGBA procedural background texture."""
    assert surface in ("table", "ground"), f"Invalid surface={surface!r}"
    s_cfg = spec[surface]
    pat = str(s_cfg["pattern"])
    freq = max(2, int(s_cfg.get("pattern_freq", 8)))
    R = int(resolution)

    c1 = np.asarray(s_cfg["rgb_primary"], dtype=np.float32).reshape(1, 1, 3)
    c2 = np.asarray(s_cfg["rgb_secondary"], dtype=np.float32).reshape(1, 1, 3)

    u = np.linspace(0.0, 1.0, R, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 1.0, R, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    if pat == "orthogonal_checker":
        ix = np.floor(uu * freq).astype(np.int32)
        iy = np.floor(vv * freq).astype(np.int32)
        blend = ((ix + iy) & 1).astype(np.float32)
    elif pat == "fine_grid":
        fu = (uu * (freq + 4)) % 1.0
        fv = (vv * (freq + 4)) % 1.0
        line_w = 0.08
        blend = ((fu < line_w) | (fv < line_w)).astype(np.float32)
    elif pat == "wood_planks":
        plank_id = np.floor(vv * freq).astype(np.int32)
        plank_v = (vv * freq) % 1.0
        seam = (plank_v < 0.05).astype(np.float32)
        # Alternating plank tone + smooth low-frequency longitudinal wood grain along U
        plank_base = (plank_id % 3).astype(np.float32) * 0.28
        grain = 0.16 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (uu * 2.0 + plank_v * 3.0 + plank_id * 0.37)))
        blend = np.clip(plank_base + grain + 0.45 * seam, 0.0, 1.0).astype(np.float32)
    elif pat == "diagonal_chevron":
        # 45-degree zigzag / herringbone chevron (exclusive to eval_unseen_3d!)
        tri = np.abs(((uu * freq) % 1.0) - 0.5) * 2.0
        phase = ((vv * freq) + tri) % 1.0
        blend = (phase < 0.50).astype(np.float32)
    elif pat == "hex_stripes":
        # Hexagonal cell tiling + diagonal stripe accent (exclusive to eval_unseen_3d!)
        sx = uu * freq
        sy = vv * freq * 1.1547005
        row = np.floor(sy).astype(np.int32)
        fx = (sx + 0.5 * (row & 1)) % 1.0 - 0.5
        fy = (sy % 1.0) - 0.5
        hex_edge = (np.maximum(np.abs(fx), 0.5 * np.abs(fx) + 0.8660254 * np.abs(fy)) > 0.42).astype(np.float32)
        diag = (((uu + vv) * (freq * 0.75)) % 1.0 < 0.35).astype(np.float32)
        blend = np.clip(0.65 * hex_edge + 0.35 * diag, 0.0, 1.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown procedural 3D BG pattern: {pat!r}")

    rgb = (1.0 - blend[..., None]) * c1 + blend[..., None] * c2
    rgb_u8 = np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    alpha_u8 = np.full((R, R, 1), 255, dtype=np.uint8)
    return np.ascontiguousarray(np.concatenate([rgb_u8, alpha_u8], axis=-1))


# ---------------------------------------------------------------------------
# ManiSkill 3 / SAPIEN 3 Render Material & Lighting Introspection Helpers
# ---------------------------------------------------------------------------

def _unwrap_env(env: Any) -> Any:
    return getattr(env, "unwrapped", env)


def _iter_actor_entities(actor: Any) -> List[Any]:
    if actor is None:
        return []
    for attr in ("_objs", "entities"):
        objs = getattr(actor, attr, None)
        if objs is not None:
            return list(objs)
    return [actor]


def _extract_actor_render_materials(actor: Any) -> List[Any]:
    """Extract all unique SAPIEN RenderMaterial objects attached to a ManiSkill 3 actor's RenderBodyComponent."""
    mats: List[Any] = []
    seen: set = set()

    sapien_rbc = None
    try:
        import sapien  # noqa: PLC0415
        sapien_rbc = getattr(getattr(sapien, "render", None), "RenderBodyComponent", None)
    except Exception:
        sapien_rbc = None

    for ent in _iter_actor_entities(actor):
        comps: List[Any] = []
        if sapien_rbc is not None and hasattr(ent, "find_component_by_type"):
            try:
                c = ent.find_component_by_type(sapien_rbc)
                if c is not None:
                    comps.append(c)
            except Exception:
                pass
        if not comps:
            get_comps = getattr(ent, "get_components", None)
            raw_comps = get_comps() if callable(get_comps) else getattr(ent, "components", [])
            for c in (raw_comps or []):
                if hasattr(c, "render_shapes") or c.__class__.__name__ == "RenderBodyComponent":
                    comps.append(c)
        for comp in comps:
            shapes = getattr(comp, "render_shapes", None)
            if shapes is None:
                continue
            for shape in shapes:
                parts = getattr(shape, "parts", None)
                if parts:
                    for part in parts:
                        m = getattr(part, "material", None)
                        if m is not None and id(m) not in seen:
                            seen.add(id(m))
                            mats.append(m)
                else:
                    try:
                        m_direct = getattr(shape, "material", None)
                    except RuntimeError:
                        m_direct = None
                    if m_direct is not None and id(m_direct) not in seen:
                        seen.add(id(m_direct))
                        mats.append(m_direct)
    return mats


def _get_sub_scene0(env: Any) -> Any:
    u = _unwrap_env(env)
    scene = getattr(u, "scene", None)
    if scene is None:
        return None
    sub_scenes = getattr(scene, "sub_scenes", None)
    if sub_scenes and len(sub_scenes) > 0:
        return sub_scenes[0]
    return scene


def _read_mat_prop(mat: Any, prop: str, getter: str) -> Any:
    fn = getattr(mat, getter, None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            pass
    return getattr(mat, prop, None)


def _write_mat_prop(mat: Any, prop: str, setter: str, val: Any) -> bool:
    fn = getattr(mat, setter, None)
    if callable(fn):
        try:
            fn(val)
            return True
        except Exception:
            pass
    if hasattr(mat, prop):
        try:
            setattr(mat, prop, val)
            return True
        except Exception:
            pass
    return False


def _iter_directional_lights(sub_scene: Any) -> List[Any]:
    if sub_scene is None:
        return []
    lights: List[Any] = []
    for attr in ("get_all_lights", "lights"):
        obj = getattr(sub_scene, attr, None)
        if callable(obj):
            try:
                lights = list(obj())
                break
            except Exception:
                pass
        elif obj is not None:
            lights = list(obj)
            break
    dir_lights: List[Any] = []
    for lt in lights:
        cls_name = lt.__class__.__name__.lower()
        if "directional" in cls_name or getattr(lt, "light_type", "") == "directional":
            dir_lights.append(lt)
    return dir_lights


def _update_scene_render_safe(env: Any) -> None:
    u = _unwrap_env(env)
    scene = getattr(u, "scene", None)
    if scene is not None and callable(getattr(scene, "update_render", None)):
        try:
            scene.update_render()
            return
        except Exception:
            pass
    sub0 = _get_sub_scene0(env)
    if sub0 is not None and callable(getattr(sub0, "update_render", None)):
        try:
            sub0.update_render()
        except Exception:
            pass


def _make_sapien_texture_2d(rgba_u8: np.ndarray, *, tag: str = "bg") -> Optional[Any]:
    """Create `sapien.render.RenderTexture2D` from `(R, R, 4)` uint8 array with safe multi-API fallback."""
    global _TEX_TMP_DIR, _TEX_RING_IDX
    try:
        import sapien  # noqa: PLC0415
        rt2d_cls = getattr(getattr(sapien, "render", None), "RenderTexture2D", None)
    except Exception:
        return None
    if rt2d_cls is None:
        return None

    # Attempt 1: Direct in-memory numpy array constructor (supported in SAPIEN 3.0+ builds)
    for ctor_fn in (
        lambda: rt2d_cls(rgba_u8, "R8G8B8A8Unorm", 1, "linear", "repeat", True),
        lambda: rt2d_cls(rgba_u8, format="R8G8B8A8Unorm"),
        lambda: rt2d_cls(rgba_u8),
    ):
        try:
            tex = ctor_fn()
            if tex is not None:
                return tex
        except Exception:
            pass

    # Attempt 2: File-backed PNG constructor using bounded ring buffer in temp dir
    try:
        from PIL import Image  # noqa: PLC0415
        if _TEX_TMP_DIR is None or not _TEX_TMP_DIR.exists():
            _TEX_TMP_DIR = Path(tempfile.mkdtemp(prefix="p10a_ms3_tex_"))
        slot = _TEX_RING_IDX % _TEX_RING_SIZE
        _TEX_RING_IDX += 1
        png_path = _TEX_TMP_DIR / f"{tag}_{slot:02d}.png"
        Image.fromarray(rgba_u8, mode="RGBA").save(str(png_path))
        for ctor_fn in (
            lambda: rt2d_cls(str(png_path), 1, "linear", "repeat", True),
            lambda: rt2d_cls(str(png_path)),
        ):
            try:
                tex = ctor_fn()
                if tex is not None:
                    return tex
            except Exception:
                pass
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Public Snapshot / Restore / Randomize API
# ---------------------------------------------------------------------------

def capture_ms3_bg_snapshot(env: Any) -> Dict[str, Any]:
    """Capture exact snapshot of ONLY `table_scene.table`, `table_scene.ground`, and scene lights."""
    u = _unwrap_env(env)
    table_scene = getattr(u, "table_scene", None)
    mat_snaps: List[Dict[str, Any]] = []
    touched_surfaces: List[str] = []

    if table_scene is not None:
        for attr in ALLOWED_TABLE_SCENE_BG_ATTRS:
            actor = getattr(table_scene, attr, None)
            if actor is None:
                continue
            mats = _extract_actor_render_materials(actor)
            if mats:
                touched_surfaces.append(attr)
            for mat in mats:
                bc = _read_mat_prop(mat, "base_color", "get_base_color")
                bc_arr = np.array(bc, dtype=np.float32).copy() if bc is not None else None
                rough = _read_mat_prop(mat, "roughness", "get_roughness")
                metal = _read_mat_prop(mat, "metallic", "get_metallic")
                spec = _read_mat_prop(mat, "specular", "get_specular")
                tex = _read_mat_prop(mat, "base_color_texture", "get_base_color_texture")
                mat_snaps.append({
                    "surface": attr,
                    "material": mat,
                    "base_color": bc_arr,
                    "roughness": float(rough) if rough is not None else None,
                    "metallic": float(metal) if metal is not None else None,
                    "specular": float(spec) if spec is not None else None,
                    "base_color_texture": tex,
                })

    sub0 = _get_sub_scene0(env)
    amb_arr: Optional[np.ndarray] = None
    if sub0 is not None:
        amb_raw = getattr(sub0, "ambient_light", None)
        if callable(getattr(sub0, "get_ambient_light", None)):
            try:
                amb_raw = sub0.get_ambient_light()
            except Exception:
                pass
        if amb_raw is not None:
            amb_arr = np.array(amb_raw, dtype=np.float32).copy()

    dir_snaps: List[Dict[str, Any]] = []
    for lt in _iter_directional_lights(sub0):
        col = getattr(lt, "color", None)
        if callable(getattr(lt, "get_color", None)):
            try:
                col = lt.get_color()
            except Exception:
                pass
        if col is not None:
            dir_snaps.append({"light": lt, "color": np.array(col, dtype=np.float32).copy()})

    return {
        "schema": "ms3_bg_snapshot_v1",
        "touched_surfaces": touched_surfaces,
        "materials": mat_snaps,
        "ambient_light": amb_arr,
        "directional_lights": dir_snaps,
    }


def restore_ms3_bg_materials(env: Any, snap: Dict[str, Any]) -> Dict[str, Any]:
    """Bit-exact restoration of `table_scene.table`, `table_scene.ground`, and scene lights from snapshot."""
    max_bc_diff = 0.0
    restored_mats = 0
    for entry in snap.get("materials", []):
        mat = entry["material"]
        if entry["base_color"] is not None:
            bc_orig = np.array(entry["base_color"], dtype=np.float32)
            _write_mat_prop(mat, "base_color", "set_base_color", bc_orig.tolist())
            bc_now = _read_mat_prop(mat, "base_color", "get_base_color")
            if bc_now is not None:
                max_bc_diff = max(max_bc_diff, float(np.max(np.abs(np.asarray(bc_now, dtype=np.float32) - bc_orig))))
        if entry["roughness"] is not None:
            _write_mat_prop(mat, "roughness", "set_roughness", float(entry["roughness"]))
        if entry["metallic"] is not None:
            _write_mat_prop(mat, "metallic", "set_metallic", float(entry["metallic"]))
        if entry["specular"] is not None:
            _write_mat_prop(mat, "specular", "set_specular", float(entry["specular"]))
        # Restore exact original base_color_texture (may be None or RenderTexture2D)
        _write_mat_prop(mat, "base_color_texture", "set_base_color_texture", entry["base_color_texture"])
        restored_mats += 1

    sub0 = _get_sub_scene0(env)
    amb_restored = False
    if sub0 is not None and snap.get("ambient_light") is not None:
        amb_orig = np.array(snap["ambient_light"], dtype=np.float32).tolist()
        if callable(getattr(sub0, "set_ambient_light", None)):
            sub0.set_ambient_light(amb_orig)
            amb_restored = True
        elif hasattr(sub0, "ambient_light"):
            setattr(sub0, "ambient_light", amb_orig)
            amb_restored = True

    dir_restored = 0
    for d_ent in snap.get("directional_lights", []):
        lt = d_ent["light"]
        col_orig = np.array(d_ent["color"], dtype=np.float32).tolist()
        if callable(getattr(lt, "set_color", None)):
            lt.set_color(col_orig)
            dir_restored += 1
        elif hasattr(lt, "color"):
            setattr(lt, "color", col_orig)
            dir_restored += 1

    _ACTIVE_ENV_TEXTURES.pop(id(_unwrap_env(env)), None)
    _update_scene_render_safe(env)
    return {
        "restored_materials": restored_mats,
        "ambient_restored": amb_restored,
        "directional_lights_restored": dir_restored,
        "max_base_color_diff": round(max_bc_diff, 8),
    }


def randomize_ms3_bg_materials(
    env: Any,
    rng: np.random.Generator,
    palette_split: str = "train_3d",
    *,
    enable_textures: bool = True,
    tex_resolution: int = 256,
    base_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply real 3D procedural background material & lighting randomization ONLY to table/ground & lights.

    NEVER touches `cube`, `cubeA`, `cubeB`, `obj`, `goal_site`, `goal_region`, robot links, or physics/collision!
    """
    spec = sample_3d_bg_scene_spec(rng, palette_split=palette_split)
    u = _unwrap_env(env)
    table_scene = getattr(u, "table_scene", None)

    kept_textures: List[Any] = []
    counts = {"table": 0, "ground": 0}
    tex_applied = {"table": False, "ground": False}

    if table_scene is not None:
        for surf in ALLOWED_TABLE_SCENE_BG_ATTRS:
            actor = getattr(table_scene, surf, None)
            if actor is None:
                continue
            mats = _extract_actor_render_materials(actor)
            if not mats:
                continue
            s_cfg = spec[surf]
            tex_obj = None
            if enable_textures:
                rgba_tex = generate_procedural_bg_texture_rgba(spec, surface=surf, resolution=tex_resolution)
                tex_obj = _make_sapien_texture_2d(rgba_tex, tag=f"{palette_split}_{surf}")
                if tex_obj is not None:
                    kept_textures.append(tex_obj)

            for mat in mats:
                if tex_obj is not None:
                    ok_tex = _write_mat_prop(mat, "base_color_texture", "set_base_color_texture", tex_obj)
                    if ok_tex:
                        tex_applied[surf] = True
                        # Procedural texture already carries exact disjoint RGB palette -> neutral white multiplier
                        _write_mat_prop(mat, "base_color", "set_base_color", [1.0, 1.0, 1.0, 1.0])
                    else:
                        _write_mat_prop(mat, "base_color_texture", "set_base_color_texture", None)
                        _write_mat_prop(mat, "base_color", "set_base_color", list(s_cfg["rgba_primary"]))
                else:
                    # Safe fallback to solid disjoint base_color (clearing original wood texture if permitted)
                    _write_mat_prop(mat, "base_color_texture", "set_base_color_texture", None)
                    _write_mat_prop(mat, "base_color", "set_base_color", list(s_cfg["rgba_primary"]))
                _write_mat_prop(mat, "roughness", "set_roughness", float(s_cfg["roughness"]))
                _write_mat_prop(mat, "metallic", "set_metallic", float(s_cfg["metallic"]))
                _write_mat_prop(mat, "specular", "set_specular", float(s_cfg["specular"]))
                counts[surf] += 1

    # Hold live Python references to newly bound RenderTexture2D handles for this env
    _ACTIVE_ENV_TEXTURES[id(u)] = kept_textures

    sub0 = _get_sub_scene0(env)
    amb_updated = False
    if sub0 is not None:
        amb_rgb = list(spec["ambient_rgb"])
        if callable(getattr(sub0, "set_ambient_light", None)):
            sub0.set_ambient_light(amb_rgb)
            amb_updated = True
        elif hasattr(sub0, "ambient_light"):
            setattr(sub0, "ambient_light", amb_rgb)
            amb_updated = True

    dir_updated = 0
    tint = np.asarray(spec["directional_tint"], dtype=np.float32)
    scale = float(spec["directional_scale"])
    if base_snapshot is not None and base_snapshot.get("directional_lights"):
        for d_ent in base_snapshot["directional_lights"]:
            lt = d_ent["light"]
            base_c = np.asarray(d_ent["color"], dtype=np.float32)
            new_c = np.clip(base_c * tint * scale, 0.05, 5.0).tolist()
            if callable(getattr(lt, "set_color", None)):
                lt.set_color(new_c)
                dir_updated += 1
            elif hasattr(lt, "color"):
                setattr(lt, "color", new_c)
                dir_updated += 1
    else:
        for lt in _iter_directional_lights(sub0):
            base_c = np.ones(3, dtype=np.float32)
            new_c = np.clip(base_c * tint * scale, 0.05, 5.0).tolist()
            if callable(getattr(lt, "set_color", None)):
                lt.set_color(new_c)
                dir_updated += 1
            elif hasattr(lt, "color"):
                setattr(lt, "color", new_c)
                dir_updated += 1

    _update_scene_render_safe(env)
    return {
        "spec": spec,
        "table_materials_updated": counts["table"],
        "ground_materials_updated": counts["ground"],
        "materials_updated": counts["table"] + counts["ground"],
        "texture_applied": bool(tex_applied["table"] or tex_applied["ground"]),
        "texture_applied_by_surface": tex_applied,
        "ambient_updated": amb_updated,
        "directional_lights_updated": dir_updated,
    }


def refresh_wrapper_obs_after_bg_change(wrapper: Any) -> Dict[str, Any]:
    """Force SAPIEN render sync and refresh `wrapper.last_obs` immediately after material/light mutation."""
    u = getattr(wrapper, "u", None)
    if u is not None:
        _update_scene_render_safe(u)
        if callable(getattr(u, "get_obs", None)):
            wrapper.last_obs = u.get_obs()
        if callable(getattr(u, "get_info", None)):
            wrapper.last_info = u.get_info()
    if callable(getattr(wrapper, "read_state", None)):
        return wrapper.read_state()
    raise RuntimeError("Wrapper does not implement read_state()")


# ---------------------------------------------------------------------------
# Streaming Paired 3D BG-Rand Demo Replay -> On-The-Fly DINOv2 Shard Writer
# ---------------------------------------------------------------------------

def render_paired_3d_bg_for_task_demos(
    task_id: str,
    demos_h5_path: Path,
    dino_bb: Any,
    device: Any,
    *,
    ep_shard_targets: Sequence[Tuple[int, int, int]],  # [(shard_idx, local_start, ep_len), ...] aligned to ep 0..n_ep-1
    shard_base_aug_maps: Sequence[np.ndarray],         # disk-backed memmaps per shard: (N_s, 256, 384) fp16
    shard_hand_aug_maps: Sequence[np.ndarray],         # disk-backed memmaps per shard: (N_s, 256, 384) fp16
    seed: int = 10200,
    dino_batch_size: int = 64,
    apply_ortho_photo: bool = True,
    enable_textures: bool = True,
    qpos_tol: float = 0.03,
    env_factory: Optional[Callable[[str, int], Any]] = None,
    encode_fn: Optional[Callable[..., np.ndarray]] = None,
) -> Dict[str, Any]:
    """Replay saved training demos under real 3D `train_3d` BG-Rand & stream DINOv2 patches into shard memmaps.

    NEVER holds `29,625` raw RGB images in RAM (only 1 episode ~60-100 frames at a time = ~15-30 MB!).
    Strictly enforces zero blind-seed leakage (`seeds < 8000`) via `assert_no_blind_seed_leakage*`.
    Logs exact physics alignment (`max |qpos_replay - qpos_h5|`) and honest `real_3d_replay_frame_rate`!
    """
    import h5py  # noqa: PLC0415

    from collect_4task_dualview_phase6 import DualViewTabletopEnvWrapper  # noqa: PLC0415
    from collect_stackcube_p7_400 import assert_no_blind_seed_leakage_p7  # noqa: PLC0415
    from phase4_eval_contract import ACTION_REPEAT, IMG_SIZE, assert_no_blind_seed_leakage  # noqa: PLC0415
    from phase9a_vjepa2_spatial_4task import (  # noqa: PLC0415
        apply_orthogonal_global_photometric_jitter,
        sample_orthogonal_photometric_params,
    )
    from vjepa2_s2_s1_phase4b import encode_images_dinov2_tokens  # noqa: PLC0415

    t0 = time.perf_counter()
    n_ep = len(ep_shard_targets)
    assert n_ep > 0, f"Empty ep_shard_targets for {task_id}"
    enc_fn = encode_fn if encode_fn is not None else encode_images_dinov2_tokens

    with h5py.File(demos_h5_path, "r") as fd:
        ep_seeds = fd["ep_seeds"][:n_ep].astype(np.int64)
        ep_starts = fd["ep_starts"][:n_ep].astype(np.int64)
        ep_lengths = fd["ep_lengths"][:n_ep].astype(np.int64)

        # HARD ZERO-LEAKAGE CHECK (strictly training seeds < 8000!)
        if task_id == "StackCube-v1" and int(ep_seeds.max()) > 3499:
            assert_no_blind_seed_leakage_p7(ep_seeds)
        else:
            assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
        assert bool(np.all(ep_seeds < 8000)), f"CRITICAL LEAKAGE: seed >= 8000 in {task_id}!"

        max_ep_len = int(ep_lengths.max())
        img_shape = tuple(int(x) for x in fd["base_pixels"].shape[1:])
        max_env_steps = (max_ep_len + 15) * ACTION_REPEAT
        wrapper = (
            env_factory(task_id, max_env_steps)
            if env_factory is not None
            else DualViewTabletopEnvWrapper(task_id, img_size=IMG_SIZE, max_episode_steps=max_env_steps)
        )
        bg_snap = capture_ms3_bg_snapshot(wrapper.env)
        rng = np.random.default_rng(int(seed))

        total_frames = 0
        real_3d_frames = 0
        fallback_frames = 0
        diverged_episodes = 0
        tex_applied_episodes = 0
        max_qpos_err_all = 0.0
        max_qpos_err_replayed = 0.0

        try:
            for ep_i in range(n_ep):
                ep_seed = int(ep_seeds[ep_i])
                s0 = int(ep_starts[ep_i])
                L = int(ep_lengths[ep_i])
                sh_idx, loc_s0, tgt_L = ep_shard_targets[ep_i]
                assert tgt_L == L, f"Shard length mismatch for {task_id} ep {ep_i}: {tgt_L} != {L}"

                acts_ep = fd["actions"][s0 : s0 + L].astype(np.float32)
                qpos_ep = fd["qpos"][s0 : s0 + L].astype(np.float32)

                # Reset to exact training seed, apply 1 distinct train_3d scene for the entire episode
                wrapper.reset(seed=ep_seed)
                rand_meta = randomize_ms3_bg_materials(
                    wrapper.env,
                    rng,
                    palette_split="train_3d",
                    enable_textures=enable_textures,
                    base_snapshot=bg_snap,
                )
                if rand_meta.get("texture_applied"):
                    tex_applied_episodes += 1
                st = refresh_wrapper_obs_after_bg_change(wrapper)

                # Episode-consistent orthogonal global photometric profile (keeps Delta_phi static-BG cancellation!)
                ep_photo_params = sample_orthogonal_photometric_params(rng) if apply_ortho_photo else None

                ep_base_u8 = np.empty((L,) + img_shape, dtype=np.uint8)
                ep_hand_u8 = np.empty((L,) + img_shape, dtype=np.uint8)
                diverged = False
                ep_diverged_counted = False

                for t in range(L):
                    if not diverged:
                        q_err = float(np.max(np.abs(st["qpos"][:9] - qpos_ep[t, :9])))
                        if q_err > max_qpos_err_all:
                            max_qpos_err_all = q_err
                        if q_err <= float(qpos_tol):
                            if q_err > max_qpos_err_replayed:
                                max_qpos_err_replayed = q_err
                            b_im = st["base_rgb"]
                            h_im = st["hand_rgb"]
                            if ep_photo_params is not None:
                                b_im = apply_orthogonal_global_photometric_jitter(b_im, rng, params=ep_photo_params)
                                h_im = apply_orthogonal_global_photometric_jitter(h_im, rng, params=ep_photo_params)
                            ep_base_u8[t] = b_im
                            ep_hand_u8[t] = h_im
                            real_3d_frames += 1
                        else:
                            diverged = True
                            if not ep_diverged_counted:
                                diverged_episodes += 1
                                ep_diverged_counted = True

                    if diverged:
                        # Fallback ONLY for diverged tail frames: saved HDF5 clean RGB + episode photojitter
                        b_fb = fd["base_pixels"][s0 + t]
                        h_fb = fd["hand_pixels"][s0 + t]
                        p_fb = ep_photo_params if ep_photo_params is not None else sample_orthogonal_photometric_params(rng)
                        ep_base_u8[t] = apply_orthogonal_global_photometric_jitter(b_fb, rng, params=p_fb)
                        ep_hand_u8[t] = apply_orthogonal_global_photometric_jitter(h_fb, rng, params=p_fb)
                        fallback_frames += 1

                    total_frames += 1
                    if (t + 1) < L and (not diverged):
                        st = wrapper.step_action(acts_ep[t], repeat=ACTION_REPEAT)

                # Encode this episode ON THE FLY through frozen DINOv2-Small directly into its shard memmap!
                b_tok = enc_fn(dino_bb, ep_base_u8, device, batch_size=dino_batch_size)[:, 1:, :]
                h_tok = enc_fn(dino_bb, ep_hand_u8, device, batch_size=dino_batch_size)[:, 1:, :]
                shard_base_aug_maps[sh_idx][loc_s0 : loc_s0 + L] = b_tok
                shard_hand_aug_maps[sh_idx][loc_s0 : loc_s0 + L] = h_tok
                del ep_base_u8, ep_hand_u8, b_tok, h_tok

                if (ep_i + 1) % 50 == 0 or (ep_i + 1) == n_ep:
                    rate_pct = 100.0 * real_3d_frames / max(1, total_frames)
                    print(
                        f"[p10a:3dbg_replay] {task_id:12s} | ep {ep_i + 1:3d}/{n_ep} | "
                        f"frames={total_frames:5d} | real_3d={rate_pct:5.2f}% | "
                        f"max_qpos_err={max_qpos_err_replayed:.5f} | {time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
        finally:
            try:
                restore_ms3_bg_materials(wrapper.env, bg_snap)
            finally:
                wrapper.close()
            gc.collect()

    for m_arr in list(shard_base_aug_maps) + list(shard_hand_aug_maps):
        if isinstance(m_arr, np.memmap):
            m_arr.flush()

    replay_rate = float(real_3d_frames) / float(max(1, total_frames))
    return {
        "task_id": task_id,
        "demos_h5": str(demos_h5_path),
        "palette_split": "train_3d",
        "apply_ortho_photo": bool(apply_ortho_photo),
        "num_episodes": int(n_ep),
        "total_frames": int(total_frames),
        "real_3d_frames": int(real_3d_frames),
        "fallback_tail_frames": int(fallback_frames),
        "real_3d_replay_frame_rate": round(replay_rate, 6),
        "diverged_episodes": int(diverged_episodes),
        "texture_applied_episodes": int(tex_applied_episodes),
        "qpos_tol": float(qpos_tol),
        "max_qpos_err_replayed": round(float(max_qpos_err_replayed), 6),
        "max_qpos_err_all": round(float(max_qpos_err_all), 6),
        "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
        "zero_blind_leakage": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
