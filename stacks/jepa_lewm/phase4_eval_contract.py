#!/usr/bin/env python3
"""Phase 4 Global Unified Evaluation Contract (Shared by Phase 4A & Phase 4B).

Strictly locks:
  1. Task & Observation Spec:
       - ManiSkill 3 `PickCube-v1` (`robot_uids="panda_wristcam"`, `control_mode="pd_joint_pos"`,
         `img_size=224`, `action_repeat=2`).
       - Primary benchmark arms: ONLY `base_camera` (224x224 RGB) + pure 16D proprioception
         `[qpos(9), tcp_pose(7)]`. ZERO oracle goal image, ZERO `cube_pos`/`goal_pos` fed to
         policy or planner!
       - Optional explicit engineering arm (4A): `Dual-View (base_camera + hand_camera)` + 16D proprio.
  2. Zero-Leakage Seed Splits:
       - Train / Fork pool: strictly within `3000..3499`.
       - Untouched blind test pool: strictly `8000..8047` (`n=48`).
       - Training frames: 100% clean unaugmented (`training_frames_ood_augmented = False`,
         `training_frames_occluded = False`).
  3. Three Shared Deterministic Zero-Shot Evaluation Domains:
       - `clean_id`: unmodified simulator RGB.
       - `visual_ood`: delegates to unmodified `visual_ood.apply_visual_ood`.
       - `partial_occlusion`: deterministic ~18% area foreground matte-textured occluder placed
         over the `base_camera` workspace region (keyed deterministically by `ep_seed`).
  4. Unified Metrics, 4-Stage PickCube Funnel, Exhaustive Pairwise Stats & Neutral VRAM Keys:
       - 4-stage monotonic funnel: `reached_cube -> grasped_cube -> lifted_cube -> solved`.
       - `final_cube_to_goal_dist_m`, `mean/p95_step_latency_ms`.
       - Optional `H=4` subgoal basis locked to `c + 0.5*t` and `c <= 0.025 & t <= 0.060`.
       - Exhaustive `C(M, 2)` Exact McNemar / Fisher / paired t / Wilcoxon persisted in JSON.
       - Neutral host 1 Hz VRAM summary keys: `gpu0_desktop_peak_mib`, `gpu1_peak_mib`,
         `gpu2_peak_mib`, `gpu0_under_300mib_ok`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, fisher_exact, ttest_rel, wilcoxon

from visual_ood import apply_visual_ood

# ---------------------------------------------------------------------------
# Hard Phase 4 Constants (100% identical across Phase 4A & Phase 4B)
# ---------------------------------------------------------------------------

ENV_ID = "PickCube-v1"
ROBOT_UID = "panda_wristcam"
CONTROL_MODE = "pd_joint_pos"
IMG_SIZE = 224
ACTION_REPEAT = 2
PROPRIO_DIM = 16
ACTION_DIM = 8

TRAIN_SEED_MIN = 3000
TRAIN_SEED_MAX = 3499
BLIND_EVAL_SEED_START = 8000
BLIND_EVAL_NUM = 48
BLIND_EVAL_SEEDS: Tuple[int, ...] = tuple(range(BLIND_EVAL_SEED_START, BLIND_EVAL_SEED_START + BLIND_EVAL_NUM))

EVAL_DOMAINS: Tuple[str, ...] = ("clean_id", "visual_ood", "partial_occlusion")

PHYS_9D_NAMES: Tuple[str, ...] = (
    "cube_x", "cube_y", "cube_z",
    "tcp_x", "tcp_y", "tcp_z",
    "goal_x", "goal_y", "goal_z",
)

# Unified H=4 subgoal metric contract (preventing P1-CODE-1 cross-track drift)
H4_CUBE_HIT_M = 0.025
H4_TCP_HIT_M = 0.060
H4_TCP_WEIGHT = 0.50

# PickCube 4-stage funnel thresholds
FUNNEL_REACH_DIST_M = 0.050
FUNNEL_LIFT_DELTA_Z_M = 0.040

# Partial occlusion target area fraction (~18% of base_camera pixels)
OCCLUSION_TARGET_AREA_FRAC = 0.18


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_blind_seed_leakage(train_seeds: Iterable[int], *, enforce_train_range: bool = True) -> None:
    """Hard-assert zero overlap between training/fork seeds and blind test pool 8000..8047."""
    s_set = {int(s) for s in train_seeds}
    overlap = s_set.intersection(BLIND_EVAL_SEEDS)
    assert not overlap, f"CRITICAL DATA LEAKAGE: overlap with blind pool 8000..8047: {sorted(overlap)[:10]}"
    if enforce_train_range:
        bad = [s for s in s_set if not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX)]
        assert not bad, f"Training seeds outside [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}]: {sorted(bad)[:10]}"


# ---------------------------------------------------------------------------
# Deterministic Shared Partial Occlusion (~18% base_camera workspace area)
# ---------------------------------------------------------------------------

def get_occlusion_box(ep_seed: int, height: int = IMG_SIZE, width: int = IMG_SIZE) -> Tuple[int, int, int, int, float]:
    """Return deterministic (y0, y1, x0, x1, area_frac) occluding ~18% of image over workspace."""
    rng = np.random.default_rng(94000 + int(ep_seed))
    # Vary aspect ratio between vertical pillar (0.28..0.38 w) and horizontal bar (0.42..0.56 w)
    if float(rng.random()) < 0.5:
        w_frac = float(rng.uniform(0.28, 0.38))
    else:
        w_frac = float(rng.uniform(0.42, 0.56))
    h_frac = OCCLUSION_TARGET_AREA_FRAC / w_frac

    box_w = max(1, int(round(w_frac * width)))
    box_h = max(1, int(round(h_frac * height)))

    # Place box center over the active tabletop/lift workspace [0.24..0.76] x [0.22..0.78]
    cx = float(rng.uniform(0.26, 0.74)) * width
    cy = float(rng.uniform(0.24, 0.76)) * height

    x0 = int(round(cx - box_w / 2.0))
    y0 = int(round(cy - box_h / 2.0))
    x0 = max(0, min(width - box_w, x0))
    y0 = max(0, min(height - box_h, y0))
    x1 = x0 + box_w
    y1 = y0 + box_h
    area_frac = float((y1 - y0) * (x1 - x0)) / float(height * width)
    return y0, y1, x0, x1, area_frac


def apply_partial_occlusion(
    rgb_uint8: np.ndarray,
    ep_seed: int,
    step_idx: int = 0,
) -> np.ndarray:
    """Apply deterministic ~18% area foreground matte occluder to a (H, W, 3) uint8 base_camera frame.

    Episode-consistent spatial occluder keyed by `ep_seed` (with subtle deterministic texture and
    border bevel, mimicking a static real-world fixture/pillar partially blocking the camera view).
    """
    assert rgb_uint8.ndim == 3 and rgb_uint8.shape[2] == 3 and rgb_uint8.dtype == np.uint8, (
        f"Expected (H, W, 3) uint8 RGB image, got {rgb_uint8.shape} {rgb_uint8.dtype}"
    )
    h, w, _ = rgb_uint8.shape
    y0, y1, x0, x1, _ = get_occlusion_box(ep_seed, height=h, width=w)

    rng = np.random.default_rng(94500 + int(ep_seed))
    base_color = rng.integers(32, 96, size=(1, 1, 3), dtype=np.int32)
    tex = rng.integers(-10, 11, size=(y1 - y0, x1 - x0, 1), dtype=np.int32)
    patch = np.clip(base_color + tex, 18, 120).astype(np.uint8)
    # Dark 2-pixel bezel around the occluder edge
    patch[:2, :, :] = np.clip(patch[:2, :, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    patch[-2:, :, :] = np.clip(patch[-2:, :, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    patch[:, :2, :] = np.clip(patch[:, :2, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    patch[:, -2:, :] = np.clip(patch[:, -2:, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)

    out = rgb_uint8.copy()
    out[y0:y1, x0:x1, :] = patch
    return out


def apply_domain_perturbation(
    rgb_uint8: np.ndarray,
    domain: str,
    ep_seed: int,
    step_idx: int = 0,
    camera: str = "base_camera",
) -> np.ndarray:
    """Apply shared Phase 4 domain shift to a single (H, W, 3) uint8 frame.

    - `clean_id`: identity copy.
    - `visual_ood`: shared `visual_ood.apply_visual_ood` (lighting/color/texture shift applies to
      all cameras in the scene consistently).
    - `partial_occlusion`: deterministic ~18% foreground occluder on `base_camera`; wrist-mounted
      `hand_camera` remains unobstructed (reflecting physical workspace occlusion geometry).
    """
    if domain == "clean_id":
        return rgb_uint8.copy()
    if domain == "visual_ood":
        return apply_visual_ood(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
    if domain == "partial_occlusion":
        if camera == "base_camera":
            return apply_partial_occlusion(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
        return rgb_uint8.copy()
    raise ValueError(f"Unsupported Phase 4 domain '{domain}'; expected one of {EVAL_DOMAINS}")


def apply_domain_to_array(
    arr: np.ndarray,
    domain: str,
    ep_ids: np.ndarray,
    camera: str = "base_camera",
    seed_offset: int = 86000,
) -> np.ndarray:
    """Apply shared domain shift over `(N, H, W, 3)` or `(N, T, H, W, 3)` uint8 arrays."""
    if domain == "clean_id":
        return arr.copy()
    out = np.empty_like(arr)
    if arr.ndim == 4:
        for i in range(len(arr)):
            out[i] = apply_domain_perturbation(
                arr[i], domain=domain, ep_seed=int(seed_offset + ep_ids[i]), step_idx=i, camera=camera
            )
    elif arr.ndim == 5:
        for i in range(len(arr)):
            for t in range(arr.shape[1]):
                out[i, t] = apply_domain_perturbation(
                    arr[i, t], domain=domain, ep_seed=int(seed_offset + ep_ids[i]), step_idx=t, camera=camera
                )
    else:
        raise ValueError(f"Expected 4D or 5D RGB array, got shape {arr.shape}")
    return out


# ---------------------------------------------------------------------------
# Unified 4-Stage PickCube-v1 Funnel Tracker & H=4 Subgoal Helper
# ---------------------------------------------------------------------------

class PickCubeFunnelTracker:
    """Monotonic 4-stage PickCube funnel: reached_cube -> grasped_cube -> lifted_cube -> solved."""

    def __init__(self, init_cube_pos: np.ndarray, goal_pos: np.ndarray, init_tcp_pos: np.ndarray):
        self.init_cube_pos = np.asarray(init_cube_pos, dtype=np.float64).copy()
        self.goal_pos = np.asarray(goal_pos, dtype=np.float64).copy()
        self.init_cube_z = float(self.init_cube_pos[2])
        self.init_cube_goal_dist = float(np.linalg.norm(self.init_cube_pos - self.goal_pos))
        self.min_tcp_cube_dist = float(np.linalg.norm(np.asarray(init_tcp_pos, dtype=np.float64) - self.init_cube_pos))
        self.min_cube_goal_dist = self.init_cube_goal_dist
        self.max_cube_lift_m = 0.0

        self.reached_cube = bool(self.min_tcp_cube_dist <= FUNNEL_REACH_DIST_M)
        self.grasped_cube = False
        self.lifted_cube = False
        self.solved = False

    def update(
        self,
        cube_pos: np.ndarray,
        tcp_pos: np.ndarray,
        is_grasped: bool,
        is_success: bool,
    ) -> None:
        cp = np.asarray(cube_pos, dtype=np.float64)
        tp = np.asarray(tcp_pos, dtype=np.float64)
        tcp_cube_d = float(np.linalg.norm(tp - cp))
        cube_goal_d = float(np.linalg.norm(cp - self.goal_pos))
        lift_dz = float(cp[2] - self.init_cube_z)

        self.min_tcp_cube_dist = min(self.min_tcp_cube_dist, tcp_cube_d)
        self.min_cube_goal_dist = min(self.min_cube_goal_dist, cube_goal_d)
        self.max_cube_lift_m = max(self.max_cube_lift_m, lift_dz)

        if tcp_cube_d <= FUNNEL_REACH_DIST_M or is_grasped:
            self.reached_cube = True
        if is_grasped:
            self.grasped_cube = True
        if (self.grasped_cube and lift_dz >= FUNNEL_LIFT_DELTA_Z_M) or is_success:
            self.lifted_cube = True
            self.grasped_cube = True
            self.reached_cube = True
        if is_success:
            self.solved = True

    def summarize(self, seed: int, final_cube_pos: np.ndarray, macro_steps: int) -> Dict[str, Any]:
        final_dist = float(np.linalg.norm(np.asarray(final_cube_pos, dtype=np.float64) - self.goal_pos))
        return {
            "seed": int(seed),
            "success": bool(self.solved),
            "reached_cube": bool(self.reached_cube),
            "grasped_cube": bool(self.grasped_cube),
            "lifted_cube": bool(self.lifted_cube),
            "solved": bool(self.solved),
            "macro_steps": int(macro_steps),
            "init_cube_to_goal_dist_m": round(self.init_cube_goal_dist, 5),
            "final_cube_to_goal_dist_m": round(final_dist, 5),
            "min_cube_to_goal_dist_m": round(self.min_cube_goal_dist, 5),
            "min_tcp_to_cube_dist_m": round(self.min_tcp_cube_dist, 5),
            "max_cube_lift_m": round(self.max_cube_lift_m, 5),
        }


def compute_h4_subgoal_metrics(cube_err_m: float, tcp_err_m: float) -> Tuple[float, bool]:
    """Canonical Phase 3A/Exp B2/Phase 4 H=4 subgoal metric (`c + 0.5*t`; hit `c<=2.5cm & t<=6.0cm`)."""
    combined = float(cube_err_m) + H4_TCP_WEIGHT * float(tcp_err_m)
    hit = bool(cube_err_m <= H4_CUBE_HIT_M and tcp_err_m <= H4_TCP_HIT_M)
    return combined, hit


def aggregate_pickcube_episodes(
    method_name: str,
    domain: str,
    episodes: List[Dict[str, Any]],
    step_latencies_ms: Sequence[float],
    peak_vram_mib: float,
) -> Dict[str, Any]:
    """Summarize closed-loop PickCube-v1 evaluation over blind pool `n=48`."""
    n = len(episodes)
    assert n > 0
    reached = np.array([e["reached_cube"] for e in episodes], dtype=bool)
    grasped = np.array([e["grasped_cube"] for e in episodes], dtype=bool)
    lifted = np.array([e["lifted_cube"] for e in episodes], dtype=bool)
    solved = np.array([e["solved"] for e in episodes], dtype=bool)
    fdist = np.array([e["final_cube_to_goal_dist_m"] for e in episodes], dtype=np.float64)
    idist = np.array([e["init_cube_to_goal_dist_m"] for e in episodes], dtype=np.float64)
    lats = np.asarray(step_latencies_ms, dtype=np.float64) if len(step_latencies_ms) > 0 else np.zeros(1)

    return {
        "method": method_name,
        "domain": domain,
        "num_episodes": n,
        "success_count": int(solved.sum()),
        "success_rate": round(float(solved.mean()), 4),
        "funnel": {
            "reached_cube_count": int(reached.sum()),
            "reached_cube_rate": round(float(reached.mean()), 4),
            "grasped_cube_count": int(grasped.sum()),
            "grasped_cube_rate": round(float(grasped.mean()), 4),
            "lifted_cube_count": int(lifted.sum()),
            "lifted_cube_rate": round(float(lifted.mean()), 4),
            "solved_count": int(solved.sum()),
            "solved_rate": round(float(solved.mean()), 4),
        },
        "mean_final_cube_to_goal_dist_m": round(float(fdist.mean()), 5),
        "median_final_cube_to_goal_dist_m": round(float(np.median(fdist)), 5),
        "mean_dist_reduction_pct": round((1.0 - float(fdist.mean()) / max(float(idist.mean()), 1e-6)) * 100.0, 2),
        "mean_step_latency_ms": round(float(np.mean(lats)), 3),
        "p95_step_latency_ms": round(float(np.percentile(lats, 95)), 3),
        "peak_vram_mib": round(float(peak_vram_mib), 1),
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# Exhaustive Pairwise Statistics (Exact McNemar / Fisher / Paired t / Wilcoxon)
# ---------------------------------------------------------------------------

def paired_stats_pickcube(
    name_a: str,
    name_b: str,
    ep_a: List[Dict[str, Any]],
    ep_b: List[Dict[str, Any]],
    cont_key: str = "final_cube_to_goal_dist_m",
    bin_key: str = "solved",
) -> Dict[str, Any]:
    assert len(ep_a) == len(ep_b) and len(ep_a) > 0
    seeds_a = [int(e["seed"]) for e in ep_a]
    seeds_b = [int(e["seed"]) for e in ep_b]
    assert seeds_a == seeds_b, f"Seed mismatch between {name_a} and {name_b}"

    a = np.array([bool(e[bin_key]) for e in ep_a], dtype=bool)
    b = np.array([bool(e[bin_key]) for e in ep_b], dtype=bool)
    ca = np.array([float(e[cont_key]) for e in ep_a], dtype=np.float64)
    cb = np.array([float(e[cont_key]) for e in ep_b], dtype=np.float64)

    n = len(a)
    tt = int(np.sum(a & b))
    tf_reg = int(np.sum((~a) & b))  # A fail, B win
    ft_gain = int(np.sum(a & (~b)))  # A win, B fail
    ff = int(np.sum((~a) & (~b)))
    disc = ft_gain + tf_reg

    p_mc_2s = float(binomtest(ft_gain, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    p_mc_1s = float(binomtest(ft_gain, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0
    _, p_fi = fisher_exact([[int(a.sum()), n - int(a.sum())], [int(b.sum()), n - int(b.sum())]], alternative="two-sided")

    diff = ca - cb
    if np.allclose(diff, 0.0):
        p_t, p_w = 1.0, 1.0
    else:
        p_t = float(ttest_rel(ca, cb).pvalue)
        try:
            p_w = float(wilcoxon(ca, cb, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_w = 1.0
        if math.isnan(p_t):
            p_t = 1.0
        if math.isnan(p_w):
            p_w = 1.0

    # Funnel stage deltas (A - B, percentage points) + full per-stage exact paired stats (REM-P4-2)
    funnel_diff_pp: Dict[str, float] = {}
    funnel_stage_stats: Dict[str, Dict[str, Any]] = {}
    for stage in ("reached_cube", "grasped_cube", "lifted_cube", "solved"):
        if stage in ep_a[0] and stage in ep_b[0]:
            sa = np.array([bool(e[stage]) for e in ep_a], dtype=bool)
            sb = np.array([bool(e[stage]) for e in ep_b], dtype=bool)
            ra = float(sa.mean())
            rb = float(sb.mean())
            funnel_diff_pp[stage] = round((ra - rb) * 100.0, 2)
            s_tt = int(np.sum(sa & sb))
            s_tf = int(np.sum((~sa) & sb))
            s_ft = int(np.sum(sa & (~sb)))
            s_ff = int(np.sum((~sa) & (~sb)))
            s_disc = s_ft + s_tf
            s_p_mc = float(binomtest(s_ft, s_disc, 0.5, alternative="two-sided").pvalue) if s_disc > 0 else 1.0
            _, s_p_fi = fisher_exact(
                [[int(sa.sum()), n - int(sa.sum())], [int(sb.sum()), n - int(sb.sum())]],
                alternative="two-sided",
            )
            funnel_stage_stats[stage] = {
                "a_rate": round(ra, 4),
                "b_rate": round(rb, 4),
                "diff_pct_pts": round((ra - rb) * 100.0, 2),
                "paired_counts": {"TT": s_tt, "TF_regression": s_tf, "FT_gain": s_ft, "FF": s_ff},
                "mcnemar_exact_p_2sided": s_p_mc,
                "fisher_exact_p_2sided": float(s_p_fi),
                "statistically_significant_p005": bool(s_p_mc < 0.05),
            }

    return {
        "pair": f"{name_a} vs {name_b}",
        "n": n,
        "a_sr": round(float(a.mean()), 4),
        "b_sr": round(float(b.mean()), 4),
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "sr_diff_pct_pts": round(float(a.mean() - b.mean()) * 100.0, 2),
        "paired_counts": {"TT": tt, "TF_regression": tf_reg, "FT_gain": ft_gain, "FF": ff},
        "gain_seeds": [seeds_a[i] for i in range(n) if a[i] and not b[i]],
        "regression_seeds": [seeds_a[i] for i in range(n) if (not a[i]) and b[i]],
        "mcnemar_exact_p_2sided": p_mc_2s,
        "mcnemar_exact_p_1sided_a_gt_b": p_mc_1s,
        "fisher_exact_p_2sided": float(p_fi),
        "sr_statistically_significant_p005": bool(p_mc_2s < 0.05),
        "a_mean_dist_m": round(float(ca.mean()), 5),
        "b_mean_dist_m": round(float(cb.mean()), 5),
        "dist_diff_m_a_minus_b": round(float(ca.mean() - cb.mean()), 5),
        "dist_paired_t_p": p_t,
        "dist_wilcoxon_p": p_w,
        "dist_statistically_significant_p005": bool(p_t < 0.05),
        "funnel_diff_pct_pts": funnel_diff_pp,
        "funnel_stage_stats": funnel_stage_stats,
    }


def compute_all_pairwise_stats(
    results_by_model: Dict[str, Dict[str, Any]],
    model_order: Sequence[str],
    cont_key: str = "final_cube_to_goal_dist_m",
    bin_key: str = "solved",
) -> Dict[str, Dict[str, Any]]:
    """Compute ALL C(M, 2) exhaustive pairwise comparisons (ZERO omissions)."""
    out: Dict[str, Dict[str, Any]] = {}
    names = list(model_order)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            out[f"{a}__vs__{b}"] = paired_stats_pickcube(
                a, b,
                results_by_model[a]["episodes"],
                results_by_model[b]["episodes"],
                cont_key=cont_key,
                bin_key=bin_key,
            )
    return out


# ---------------------------------------------------------------------------
# Neutral-Key 1 Hz Host VRAM Telemetry Summary (Preventing P2-CODE-4)
# ---------------------------------------------------------------------------

def summarize_host_vram_csv(csv_path: Path, out_json: Path) -> Dict[str, Any]:
    g0, g1, g2 = [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                g0.append(int(row["gpu0_mib"]))
                g1.append(int(row["gpu1_mib"]))
                g2.append(int(row["gpu2_mib"]))
            except Exception:
                pass
    summary = {
        "samples": len(g0),
        "gpu0_desktop_peak_mib": max(g0) if g0 else 0,
        "gpu1_peak_mib": max(g1) if g1 else 0,
        "gpu2_peak_mib": max(g2) if g2 else 0,
        "gpu0_under_300mib_ok": (max(g0) < 300) if g0 else False,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    assert summary["gpu0_under_300mib_ok"], f"GPU 0 desktop VRAM exceeded 300 MiB! {summary}"
    return summary
