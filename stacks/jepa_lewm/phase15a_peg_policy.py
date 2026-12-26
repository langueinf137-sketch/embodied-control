#!/usr/bin/env python3
"""Phase 15A Charter v2 (SCI-3): DexPrism + CoWM + LeWM Calibration + Closed-Loop Admittance for PegInsertionSide-v1.

Pure additive Phase 15A module (ZERO edits to Phase 0-14 files or `stacks/stack_b/safety_fsm.py`).
Integrates 3 Dec-2026 frontier mechanisms + closed-loop Cartesian admittance on `PegInsertionSide-v1`:
  1. Scaled Train-Only Demonstrations (`seed < 8000`, `n_train_demos = 160`, max `220` attempts):
       - Reuses crash-free `JacobianImpedancePegExpert` (`uses_mplib=False`, `uses_toppra=False`,
         `local=True + R_tcp`, `-hx` box entrance) from `phase14a_peg_expert.py` (read-only import).
       - Records `base_camera` + `hand_camera` wrist RGB (`robot_uids="panda_wristcam"`, asserting
         `base_rgb != wrist_rgb`), `18D` proprio, real 6-DoF wrist wrench, AND training-only `< 8000`
         future (`t + 8`) visual latents + future peg-to-hole relative state for DexPrism Path 2.
  2. Non-Privileged Dual-View 4x4 Spatial Pooling (`DualViewSpatialFeatureExtractor15A`):
       - Frozen `DINOv2-small` patch tokens `[:, 1:, :]` -> 2D adaptive average pooling `(4, 4)` ->
         fixed orthonormal spatial projection + CLS token for BOTH `base_camera` & `hand_camera`.
  3. DexPrism Decoupled Future Supervision (`arXiv:2612.29869`, `< 8000` training ONLY):
       - Flow-Matching Action Policy (`chunk_size = 8`, `4`-step Euler integration,
         `x_tau = (1 - tau) * A + tau * eps`, velocity `v_theta(x_tau, tau | h_obs)`).
       - Path 1 (Future-Latent Alignment, `lambda_align = 0.1`): training-only query head aligns
         `h_obs` to normalized future `t + 8` visual latent `z_fut`.
       - Path 2 (Multimodal Privileged Flow Distillation, `lambda_res = 1.0`, `lambda_priv = 0.1`):
         same flow network evaluated twice on exact same `(x_tau, tau)` -> causal `v_base` and
         privileged `v_priv(h_obs, c_priv)`. Zero-initialized lightweight causal residual adapter
         `f_res(h_obs.detach(), x_tau, e_tau.detach())` trained via MSE to `sg(v_priv - v_base)`.
       - HARD DEPLOYMENT INVARIANT (`seed >= 8000`): `strip_privileged_modules_for_deploy()` removes
         ALL future queries & privileged encoders before blind eval; `assert_non_privileged_obs`
         enforced every step; deployed velocity is strictly `v_deploy = v_base + f_res(h_obs, x_tau, e_tau)`.
  4. CoWM (`arXiv:2612.28519`) + LeWM (`arXiv:2612.32755`) Budget-Adaptive Inference:
       - Shared-representation Action-Conditioned Latent Head `F_lat(h_obs, clip(A_hat))` trained on
         estimated-action inputs for action coherence.
       - Supports all 3 modes: `prediction` (`K=1`), `selection` (`K=8` parallel clipped candidates
         scored by `F_lat` + LeWM online endpoint-residual calibration `alpha = 0.5`, selecting top-1
         single candidate with NO naive elite averaging), and `refinement` (`2` bounded grad steps).
  5. Closed-Loop Non-Privileged Cartesian Admittance (`CartesianAdmittanceFilter15A`):
       - LPF + `4.0 N` deadband on `noisy_w6`, active inward force damping + compliant retreat +
         gentle spiral dither mapped through robot's own local TCP Jacobian (`local=True + R_tcp`).
  6. 3-Arm Paired Blind Ablation (`seed 8000..8023`, `n = 24`) + exact `scipy.stats.wilcoxon(..., method="exact")`:
       - `vision_flow_base`            : Dual-view spatial Flow base (`CoWM-Prediction`, DexPrism OFF)
       - `dexprism_cowm_vision`        : DexPrism zero-init residual + `CoWM-Selection (K=8)` + LeWM cal
       - `dexprism_cowm_ft_admittance` : `dexprism_cowm_vision` + Noisy-7D-F/T + `CartesianAdmittanceFilter15A`
"""

from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    NoisyWristFTSensor,
    assert_non_privileged_obs,
)
from phase14a_peg_expert import (  # noqa: E402
    JacobianImpedancePegExpert,
    PegExpertConfig,
    PegInsertionStage,
    PegSceneSnapshot,
    PureCPUMockPegEnv,
    _apply_peg_physics_dr,
    _extract_bool_flag,
    _extract_sapien_pq,
    _to_np_1d,
    assert_peg_seed_isolation,
    damped_least_squares_ik_step,
    exact_mcnemar_14a,
    extract_sapien_peg_snapshot,
    fmt_wilson_14a,
    local_link_jacobian_to_world_tcp,
    quat_wxyz_to_rotmat,
    verify_sapien_tcp_jacobian_fd,
    wilson_ci_95_14a,
)

# Strictly isolated train (< 8000), val (< 8000), and blind (>= 8000) seed pools
PEG_TRAIN_SEEDS_15A: List[int] = list(range(4000, 4220))  # max 220 attempts -> target 160 demos (< 8000!)
PEG_VAL_SEEDS_15A: List[int] = list(range(7800, 7816))    # strictly < 8000!
PEG_BLIND_SEEDS_15A: List[int] = list(range(8000, 8048))  # 8000..8023 for n_blind=24 (>= 8000!)

DEFAULT_CHUNK_SIZE_15A: int = 8
DEFAULT_REPLAN_EVERY_15A: int = 4
DEFAULT_SPATIAL_GRID_15A: Tuple[int, int] = (4, 4)
DEFAULT_SPATIAL_PROJ_DIM_15A: int = 32
DEFAULT_LATENT_DIM_15A: int = 128
DEFAULT_PRIV_STATE_DIM_15A: int = 8  # [rel_head_to_hole(3), peg_axis(3), dist(1), is_grasped(1)] (<8000 train ONLY!)
DEFAULT_FLOW_EULER_STEPS_15A: int = 4
DEFAULT_COWM_SELECTION_K_15A: int = 8

DEXPRISM_LAMBDA_ALIGN_15A: float = 0.1
DEXPRISM_LAMBDA_PRIV_15A: float = 0.1
DEXPRISM_LAMBDA_RES_15A: float = 1.0
COWM_LAMBDA_LAT_15A: float = 0.25


# ---------------------------------------------------------------------------
# Phase 14A P2-1 Fix: Exact Paired Wilcoxon Signed-Rank Test
# ---------------------------------------------------------------------------

def exact_wilcoxon_15a(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Exact paired Wilcoxon signed-rank test (`method='exact'`) with clean zero-diff / tie fallback."""
    arr_a = np.asarray(a, dtype=np.float64).reshape(-1)
    arr_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must match in length: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.size == 0:
        return {
            "mean_diff_n": 0.0,
            "median_diff_n": 0.0,
            "n_pairs": 0,
            "n_nonzero": 0,
            "method": "exact",
            "p_value": 1.0,
        }

    diffs = arr_a - arr_b
    nz = diffs[np.abs(diffs) > 1e-12]
    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    if nz.size == 0:
        return {
            "mean_diff_n": round(mean_d, 4),
            "median_diff_n": round(med_d, 4),
            "n_pairs": int(arr_a.size),
            "n_nonzero": 0,
            "method": "exact",
            "p_value": 1.0,
        }

    method_used = "exact"
    try:
        res = stats.wilcoxon(
            arr_a,
            arr_b,
            zero_method="wilcox",
            alternative="two-sided",
            method="exact",
        )
        p_val = float(res.pvalue)
        if not math.isfinite(p_val):
            raise ValueError("Non-finite exact wilcoxon p-value")
    except Exception:
        method_used = "approx_ties_fallback"
        try:
            res = stats.wilcoxon(
                arr_a,
                arr_b,
                zero_method="wilcox",
                alternative="two-sided",
                method="approx",
            )
            p_val = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
        except Exception:
            p_val = 1.0

    return {
        "mean_diff_n": round(mean_d, 4),
        "median_diff_n": round(med_d, 4),
        "n_pairs": int(arr_a.size),
        "n_nonzero": int(nz.size),
        "method": method_used,
        "p_value": round(float(np.clip(p_val, 0.0, 1.0)), 6),
    }


# ---------------------------------------------------------------------------
# Dual-View RGB Extraction & Non-Privileged 4x4 Spatial Feature Extractor
# ---------------------------------------------------------------------------

def _rgb_to_uint8_hwc(raw: Any) -> np.ndarray:
    if hasattr(raw, "detach"):
        arr = raw.detach().cpu().numpy()
    else:
        arr = np.asarray(raw)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.dtype != np.uint8:
        if arr.size > 0 and float(np.max(arr)) <= 1.5:
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3]).copy()


def extract_dual_view_rgb_15a(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, bool, str, str]:
    """Extract `(base_rgb, wrist_rgb, has_distinct_wrist_cam, base_key, wrist_key)` from `obs['sensor_data']`."""
    sd = obs.get("sensor_data", {})
    if not sd:
        raise ValueError("Observation missing 'sensor_data' dictionary")

    cam_keys = list(sd.keys())
    base_key = "base_camera" if "base_camera" in sd else cam_keys[0]
    base_rgb = _rgb_to_uint8_hwc(sd[base_key]["rgb"])

    wrist_key = ""
    if "hand_camera" in sd:
        wrist_key = "hand_camera"
    else:
        for k in cam_keys:
            kl = str(k).lower()
            if k != base_key and ("hand" in kl or "wrist" in kl):
                wrist_key = k
                break

    if wrist_key:
        wrist_rgb = _rgb_to_uint8_hwc(sd[wrist_key]["rgb"])
        has_distinct = bool(wrist_key != base_key and not np.array_equal(base_rgb, wrist_rgb))
        return base_rgb, wrist_rgb, has_distinct, base_key, wrist_key

    return base_rgb, base_rgb.copy(), False, base_key, base_key


def _extract_proprio_18d(obs: Dict[str, Any]) -> np.ndarray:
    agent = obs["agent"]
    qp = agent["qpos"]
    qv = agent["qvel"]
    qpos = _to_np_1d(qp)[:9].astype(np.float32)
    qvel = _to_np_1d(qv)[:9].astype(np.float32)
    if qpos.shape[0] < 9:
        qpos = np.pad(qpos, (0, 9 - qpos.shape[0]))
    if qvel.shape[0] < 9:
        qvel = np.pad(qvel, (0, 9 - qvel.shape[0]))
    return np.concatenate([qpos, qvel], axis=0).astype(np.float32)


class DualViewSpatialFeatureExtractor15A:
    """Extracts `[base_cls, base_4x4_spatial, wrist_cls, wrist_4x4_spatial]` from frozen DINOv2-small
    PLUS a compact L2-normalized visual latent `z_vis (128-d)` for DexPrism Path-1 & CoWM/LeWM!"""

    def __init__(
        self,
        backbone: Any,
        *,
        grid_hw: Tuple[int, int] = DEFAULT_SPATIAL_GRID_15A,
        spatial_proj_dim: int = DEFAULT_SPATIAL_PROJ_DIM_15A,
        latent_dim: int = DEFAULT_LATENT_DIM_15A,
        seed: int = 15001,
    ) -> None:
        self.backbone = backbone
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.token_dim = int(getattr(backbone, "token_dim", 384))
        self.spatial_proj_dim = int(min(int(spatial_proj_dim), self.token_dim))
        self.per_view_spatial_dim = self.grid_hw[0] * self.grid_hw[1] * self.spatial_proj_dim
        self.per_view_dim = self.token_dim + self.per_view_spatial_dim
        self.out_dim = 2 * self.per_view_dim
        self.latent_dim = int(min(int(latent_dim), self.out_dim))

        rng = np.random.default_rng(int(seed))
        raw_mat = rng.standard_normal((self.token_dim, self.spatial_proj_dim)).astype(np.float64)
        q_mat, _ = np.linalg.qr(raw_mat, mode="reduced")
        scale = math.sqrt(float(self.token_dim) / float(max(1, self.spatial_proj_dim)))
        self._w_proj_np = (q_mat * scale).astype(np.float32)

        # Deterministic orthonormal projection from full dual-view spatial feature -> compact visual latent z_vis
        raw_z = rng.standard_normal((self.out_dim, self.latent_dim)).astype(np.float64)
        qz_mat, _ = np.linalg.qr(raw_z, mode="reduced")
        self._w_lat_np = qz_mat.astype(np.float32)

        self._w_proj_cache: Dict[str, Any] = {}

    def _get_w_proj_torch(self, device: Any) -> Any:
        import torch  # type: ignore

        key = str(device)
        if key not in self._w_proj_cache:
            self._w_proj_cache[key] = torch.from_numpy(self._w_proj_np).to(device)
        return self._w_proj_cache[key]

    def project_to_normalized_latent(self, dual_feat: np.ndarray) -> np.ndarray:
        """Project dual-view spatial features `(..., out_dim)` -> L2-normalized latent `(..., latent_dim)`."""
        arr = np.asarray(dual_feat, dtype=np.float32)
        z = arr @ self._w_lat_np
        norm = np.linalg.norm(z, axis=-1, keepdims=True)
        return (z / np.maximum(norm, 1e-8)).astype(np.float32)

    @staticmethod
    def _adaptive_avg_pool2d_np(grid_bchw: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
        """Pure-NumPy exact 2D adaptive average pooling `(B, C, H, W) -> (B, C, out_h, out_w)`."""
        bsz, c_dim, h_in, w_in = grid_bchw.shape
        gh, gw = int(out_hw[0]), int(out_hw[1])
        out = np.empty((bsz, c_dim, gh, gw), dtype=np.float32)
        for ih in range(gh):
            h0 = int(math.floor(ih * h_in / gh))
            h1 = max(h0 + 1, int(math.ceil((ih + 1) * h_in / gh)))
            for iw in range(gw):
                w0 = int(math.floor(iw * w_in / gw))
                w1 = max(w0 + 1, int(math.ceil((iw + 1) * w_in / gw)))
                out[:, :, ih, iw] = grid_bchw[:, :, h0:h1, w0:w1].mean(axis=(2, 3))
        return out

    def _pool_tokens_np(self, tokens: np.ndarray) -> np.ndarray:
        arr = np.asarray(tokens, dtype=np.float32)
        bsz, n_tok, c_dim = arr.shape
        has_cls = bool(getattr(self.backbone, "has_cls_token", True)) and n_tok > 1
        if has_cls:
            cls_tok = arr[:, 0, :]
            patches = arr[:, 1:, :]
        else:
            cls_tok = arr.mean(axis=1)
            patches = arr

        n_p = int(patches.shape[1])
        side = int(round(math.sqrt(n_p)))
        if side * side == n_p:
            h_p, w_p = side, side
        else:
            g_hw = getattr(self.backbone, "grid_hw", (side, max(1, n_p // max(1, side))))
            h_p, w_p = int(g_hw[0]), int(g_hw[1])
            patches = patches[:, : h_p * w_p, :]

        grid = np.transpose(patches, (0, 2, 1)).reshape(bsz, c_dim, h_p, w_p)
        pooled = self._adaptive_avg_pool2d_np(grid, self.grid_hw)
        pooled_seq = np.transpose(pooled.reshape(bsz, c_dim, -1), (0, 2, 1))
        spatial_flat = (pooled_seq @ self._w_proj_np).reshape(bsz, -1)
        return np.concatenate([cls_tok, spatial_flat], axis=-1).astype(np.float32)

    def _pool_tokens_torch(self, tokens: Any, device: Any) -> Any:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        bsz, n_tok, c_dim = tokens.shape
        has_cls = bool(getattr(self.backbone, "has_cls_token", True)) and n_tok > 1
        if has_cls:
            cls_tok = tokens[:, 0, :].float()
            patches = tokens[:, 1:, :].float()
        else:
            cls_tok = tokens.float().mean(dim=1)
            patches = tokens.float()

        n_p = int(patches.shape[1])
        side = int(round(math.sqrt(n_p)))
        if side * side == n_p:
            h_p, w_p = side, side
        else:
            g_hw = getattr(self.backbone, "grid_hw", (side, max(1, n_p // max(1, side))))
            h_p, w_p = int(g_hw[0]), int(g_hw[1])
            patches = patches[:, : h_p * w_p, :]

        grid = patches.transpose(1, 2).reshape(bsz, c_dim, h_p, w_p)
        pooled = F.adaptive_avg_pool2d(grid, self.grid_hw)
        pooled_seq = pooled.flatten(2).transpose(1, 2)
        w_proj = self._get_w_proj_torch(device)
        spatial_flat = (pooled_seq @ w_proj).reshape(bsz, -1)
        return torch.cat([cls_tok, spatial_flat], dim=-1)

    def extract_pair(self, base_rgb: np.ndarray, wrist_rgb: np.ndarray, device: Any = None) -> np.ndarray:
        pair = np.stack([base_rgb, wrist_rgb], axis=0)
        if device is None:
            toks = self.backbone.extract_tokens(pair)
            feats = self._pool_tokens_np(toks)
            return np.concatenate([feats[0], feats[1]], axis=-1).astype(np.float32)
        import torch  # type: ignore

        with torch.no_grad():
            inp = torch.from_numpy(pair).to(device)
            toks = self.backbone.extract_tokens(inp)
            feats = self._pool_tokens_torch(toks, device)
            out = torch.cat([feats[0], feats[1]], dim=-1).cpu().numpy().astype(np.float32)
        return out

    def extract_batch(
        self,
        base_rgbs: Sequence[np.ndarray],
        wrist_rgbs: Sequence[np.ndarray],
        device: Any = None,
        *,
        batch_size: int = 64,
    ) -> np.ndarray:
        n = len(base_rgbs)
        assert n == len(wrist_rgbs)
        if n == 0:
            return np.zeros((0, self.out_dim), dtype=np.float32)

        outs: List[np.ndarray] = []
        bs = max(1, int(batch_size))
        if device is None:
            for i0 in range(0, n, bs):
                b_chunk = np.stack(base_rgbs[i0 : i0 + bs], axis=0)
                w_chunk = np.stack(wrist_rgbs[i0 : i0 + bs], axis=0)
                both = np.concatenate([b_chunk, w_chunk], axis=0)
                toks = self.backbone.extract_tokens(both)
                feats = self._pool_tokens_np(toks)
                m = b_chunk.shape[0]
                outs.append(np.concatenate([feats[:m], feats[m:]], axis=-1).astype(np.float32))
            return np.concatenate(outs, axis=0)

        import torch  # type: ignore

        with torch.no_grad():
            for i0 in range(0, n, bs):
                b_chunk = np.stack(base_rgbs[i0 : i0 + bs], axis=0)
                w_chunk = np.stack(wrist_rgbs[i0 : i0 + bs], axis=0)
                both = np.concatenate([b_chunk, w_chunk], axis=0)
                inp = torch.from_numpy(both).to(device)
                toks = self.backbone.extract_tokens(inp)
                feats = self._pool_tokens_torch(toks, device)
                m = b_chunk.shape[0]
                joined = torch.cat([feats[:m], feats[m:]], dim=-1).cpu().numpy().astype(np.float32)
                outs.append(joined)
        return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# LeWM Online Endpoint-Residual Calibration (`arXiv:2612.32755`)
# ---------------------------------------------------------------------------

class LeWMOnlineResidualCalibrator15A:
    """Online world-model endpoint-residual calibrator (`arXiv:2612.32755`, `alpha = 0.5`).

    Applies directional residual projection:
      `delta_cal = alpha * ((v^T u) / (||u||^2 + 1e-8)) * (z_real_prev - z_hat_prev)`
    where:
      - `e_prev = z_real_prev - z_hat_prev` is the measured previous prediction error,
      - `u = z_hat_prev - z_start_prev` is the previous predicted latent transition,
      - `v = z_hat_cand - z_cur` is the candidate predicted latent transition.
    Cancels systematic directional prediction bias `2 (z - z^g)^T e` without injecting noise
    into orthogonal action candidates!
    """

    def __init__(self, alpha: float = 0.5, max_ratio: float = 2.0) -> None:
        self.alpha = float(alpha)
        self.max_ratio = float(max_ratio)
        self._pending_z_start: Optional[np.ndarray] = None
        self._pending_z_hat: Optional[np.ndarray] = None
        self._pending_queue: deque[Tuple[int, np.ndarray, np.ndarray]] = deque()
        self._u_prev: Optional[np.ndarray] = None
        self._e_prev: Optional[np.ndarray] = None
        self._last_u: Optional[np.ndarray] = None
        self._last_err: Optional[np.ndarray] = None
        self.updates_count: int = 0
        self.applied_steps: int = 0

    def reset(self) -> None:
        self._pending_z_start = None
        self._pending_z_hat = None
        self._pending_queue.clear()
        self._u_prev = None
        self._e_prev = None
        self._last_u = None
        self._last_err = None
        self.updates_count = 0
        self.applied_steps = 0

    @property
    def has_calibration(self) -> bool:
        return (self._u_prev is not None) and (self._e_prev is not None)

    def observe_realized_latent(
        self,
        z_real_now: np.ndarray,
        *,
        step_idx: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Update online error `e_prev = z_real_prev - z_hat_prev` at the horizon-matched step.

        When `step_idx` is provided and predictions were queued with `target_step`, pops the oldest
        pending entry whose `target_step <= step_idx` (e.g., matching `z_8` against `z_hat_{0+8}`
        and NEVER comparing `z_4` against `z_hat_8`). Falls back to legacy single-slot mode when
        `step_idx is None`.
        """
        z_now = np.asarray(z_real_now, dtype=np.float64).reshape(-1)
        if step_idx is not None:
            if not self._pending_queue:
                return None
            if self._pending_queue[0][0] > int(step_idx):
                return None
            _, z_start_due, z_hat_due = self._pending_queue.popleft()
            self._e_prev = z_now - z_hat_due
            self._u_prev = z_hat_due - z_start_due
            self._last_err = self._e_prev
            self._last_u = self._u_prev
            self.updates_count += 1
            return self._e_prev.copy()

        if self._pending_z_hat is not None and self._pending_z_start is not None:
            self._e_prev = z_now - self._pending_z_hat
            self._u_prev = self._pending_z_hat - self._pending_z_start
            self._last_err = self._e_prev
            self._last_u = self._u_prev
            self.updates_count += 1
            return self._e_prev.copy()
        return None

    def record_prediction(
        self,
        z_start: np.ndarray,
        z_hat_selected: np.ndarray,
        *,
        target_step: Optional[int] = None,
    ) -> None:
        """Store selected prediction `(z_start, z_hat)` keyed by `target_step` (or legacy single slot)."""
        zs = np.asarray(z_start, dtype=np.float64).reshape(-1).copy()
        zh = np.asarray(z_hat_selected, dtype=np.float64).reshape(-1).copy()
        if target_step is not None:
            self._pending_queue.append((int(target_step), zs, zh))
        else:
            self._pending_z_start = zs
            self._pending_z_hat = zh

    def compute_correction(
        self,
        v: np.ndarray,
        u: Optional[np.ndarray] = None,
        err_prev: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact `alpha * ((v^T u) / (||u||^2 + 1e-8)) * err_prev`."""
        v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
        u_arr = self._last_u if u is None else np.asarray(u, dtype=np.float64).reshape(-1)
        e_arr = self._last_err if err_prev is None else np.asarray(err_prev, dtype=np.float64).reshape(-1)
        if u_arr is None or e_arr is None:
            return np.zeros_like(v_arr, dtype=np.float64)
        denom = float(np.dot(u_arr, u_arr)) + 1e-8
        ratio = float(np.dot(v_arr, u_arr)) / denom
        ratio = float(np.clip(ratio, -self.max_ratio, self.max_ratio))
        return self.alpha * ratio * e_arr

    def calibrate_candidates(
        self,
        z_cur: np.ndarray,
        z_hat_cands: np.ndarray,
    ) -> np.ndarray:
        """Calibrate `(K, D)` candidate predicted endpoints before CoWM selection."""
        z_cands = np.asarray(z_hat_cands, dtype=np.float64)
        if z_cands.ndim == 1:
            z_cands = z_cands[None, :]
        if not self.has_calibration:
            return z_cands.astype(np.float32)

        z0 = np.asarray(z_cur, dtype=np.float64).reshape(-1)
        u_arr = self._last_u
        e_arr = self._last_err
        assert u_arr is not None and e_arr is not None
        denom = float(np.dot(u_arr, u_arr)) + 1e-8
        vs = z_cands - z0[None, :]  # (K, D)
        ratios = np.clip((vs @ u_arr) / denom, -self.max_ratio, self.max_ratio)
        z_cal = z_cands + (self.alpha * ratios[:, None]) * e_arr[None, :]
        self.applied_steps += 1
        return z_cal.astype(np.float32)


# ---------------------------------------------------------------------------
# DexPrism Flow-Matching Policy + CoWM Action-Conditioned Latent Head
# ---------------------------------------------------------------------------

def _sinusoidal_time_emb_torch(tau: Any, dim: int = 64) -> Any:
    import torch  # type: ignore

    half = dim // 2
    t = tau.reshape(-1, 1).float()
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / float(max(1, half - 1))
    )
    args = t * freqs.unsqueeze(0) * 100.0
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def build_dexprism_cowm_policy_15a(
    in_dim: int,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
    act_dim: int = 8,
    latent_dim: int = DEFAULT_LATENT_DIM_15A,
    priv_state_dim: int = DEFAULT_PRIV_STATE_DIM_15A,
    hidden_dim: int = 384,
    time_dim: int = 64,
    dropout: float = 0.08,
) -> Any:
    """Create `DexPrismCoWMFlowPolicy15A` (ZERO `nn.Tanh()`, exact zero-init `f_res`, deploy stripping)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class _ResBlock(nn.Module):
        def __init__(self, dim: int, drop: float) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(drop)
            self.fc2 = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))

    class DexPrismCoWMFlowPolicy15A(nn.Module):
        """Shared causal encoder + Flow-Matching head + DexPrism zero-init residual + CoWM latent head."""

        def __init__(self) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.chunk_size = int(chunk_size)
            self.act_dim = int(act_dim)
            self.flat_act_dim = self.chunk_size * self.act_dim
            self.latent_dim = int(latent_dim)
            self.priv_state_dim = int(priv_state_dim)
            self.hidden_dim = int(hidden_dim)
            self.time_dim = int(time_dim)
            self.deploy_stripped: bool = False

            # 1) Shared causal observation encoder -> h_obs
            self.obs_encoder = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                _ResBlock(self.hidden_dim, dropout),
            )

            # 2) Shared Flow-Matching velocity network v_theta(x_tau, e_tau, h_cond)
            flow_in = self.hidden_dim + self.flat_act_dim + self.time_dim
            self.flow_stem = nn.Sequential(
                nn.Linear(flow_in, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            self.flow_blocks = nn.ModuleList([_ResBlock(self.hidden_dim, dropout) for _ in range(2)])
            self.flow_out_norm = nn.LayerNorm(self.hidden_dim)
            self.flow_head = nn.Linear(self.hidden_dim, self.flat_act_dim)

            # 3) DexPrism Path 1 (TRAINING ONLY): Future-latent alignment query head Pi_eta(h_obs) -> z_fut
            self.future_align_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.LayerNorm(self.hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(self.hidden_dim // 2, self.latent_dim),
            )

            # 4) DexPrism Path 2 (TRAINING ONLY): Privileged multimodal context encoder [z_fut, priv_rel_state]
            self.priv_encoder: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.latent_dim + self.priv_state_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )

            # 5) DexPrism Path 2 (DEPLOYED CAUSAL): Zero-initialized lightweight residual adapter f_res!
            res_in = self.hidden_dim + self.flat_act_dim + self.time_dim
            self.res_fc1 = nn.Linear(res_in, 192)
            self.res_norm = nn.LayerNorm(192)
            self.res_act = nn.SiLU()
            self.res_out = nn.Linear(192, self.flat_act_dim)
            # STRICT ZERO-INIT: guarantees f_res == 0.0 identically at initialization!
            nn.init.zeros_(self.res_out.weight)
            nn.init.zeros_(self.res_out.bias)

            # 6) CoWM Action-Conditioned Latent Head F_lat(h_obs, clip(A_hat)) -> z_{t+H}
            self.cowm_latent_head = nn.Sequential(
                nn.Linear(self.hidden_dim + self.flat_act_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, self.latent_dim),
            )

            # 7) Causal anticipated goal-progress target head (for blind CoWM selection without privileged goal!)
            self.causal_target_head = nn.Sequential(
                nn.Linear(self.hidden_dim, 192),
                nn.LayerNorm(192),
                nn.SiLU(),
                nn.Linear(192, self.latent_dim),
            )

        def encode_obs(self, x_obs: torch.Tensor) -> torch.Tensor:
            return self.obs_encoder(x_obs)

        def _flow_velocity_core(
            self,
            h_cond: torch.Tensor,
            x_tau_flat: torch.Tensor,
            e_tau: torch.Tensor,
        ) -> torch.Tensor:
            inp = torch.cat([h_cond, x_tau_flat, e_tau], dim=-1)
            h = self.flow_stem(inp)
            for blk in self.flow_blocks:
                h = blk(h)
            return self.flow_head(self.flow_out_norm(h))

        def forward_residual_adapter(
            self,
            h_obs: torch.Tensor,
            x_tau_flat: torch.Tensor,
            e_tau: torch.Tensor,
        ) -> torch.Tensor:
            inp = torch.cat([h_obs, x_tau_flat, e_tau], dim=-1)
            h = self.res_act(self.res_norm(self.res_fc1(inp)))
            return self.res_out(h)

        def predict_next_latent(self, h_obs: torch.Tensor, action_chunk_flat: torch.Tensor) -> torch.Tensor:
            a_clip = torch.clamp(action_chunk_flat, -1.5, 1.5)
            z_raw = self.cowm_latent_head(torch.cat([h_obs, a_clip], dim=-1))
            return F.normalize(z_raw, dim=-1, eps=1e-8)

        def predict_causal_target_latent(self, h_obs: torch.Tensor) -> torch.Tensor:
            return F.normalize(self.causal_target_head(h_obs), dim=-1, eps=1e-8)

        def compute_training_losses(
            self,
            x_obs: torch.Tensor,
            a_gt: torch.Tensor,
            z_fut: torch.Tensor,
            priv_state_fut: torch.Tensor,
            *,
            enable_dexprism: bool = True,
            lambda_align: float = DEXPRISM_LAMBDA_ALIGN_15A,
            lambda_priv: float = DEXPRISM_LAMBDA_PRIV_15A,
            lambda_res: float = DEXPRISM_LAMBDA_RES_15A,
            lambda_cowm_lat: float = COWM_LAMBDA_LAT_15A,
        ) -> Dict[str, torch.Tensor]:
            """Compute DexPrism decoupled future supervision + CoWM action-coherent latent losses (`< 8000` ONLY!)."""
            if self.deploy_stripped:
                raise RuntimeError("Cannot train after strip_privileged_modules_for_deploy()!")
            bsz = int(x_obs.shape[0])
            a_flat = a_gt.reshape(bsz, self.flat_act_dim)
            z_fut_n = F.normalize(z_fut.float(), dim=-1, eps=1e-8)

            h_obs = self.encode_obs(x_obs)
            tau = torch.rand((bsz, 1), device=x_obs.device, dtype=torch.float32)
            eps = torch.randn_like(a_flat)
            x_tau = (1.0 - tau) * a_flat + tau * eps
            u_target = eps - a_flat
            e_tau = _sinusoidal_time_emb_torch(tau, dim=self.time_dim)

            # Causal flow pass
            v_base = self._flow_velocity_core(h_obs, x_tau, e_tau)
            loss_base = F.mse_loss(v_base, u_target)

            # Causal target latent head (trained to anticipate normalized t+H latent from h_obs)
            z_targ_hat = self.predict_causal_target_latent(h_obs.detach())
            loss_targ = F.mse_loss(z_targ_hat, z_fut_n.detach())

            # CoWM action-coherent latent head: trained on BOTH GT and detached estimated actions!
            a_est = torch.clamp(x_tau - tau * v_base.detach(), -1.5, 1.5)
            z_lat_gt = self.predict_next_latent(h_obs.detach(), a_flat)
            z_lat_est = self.predict_next_latent(h_obs.detach(), a_est)
            loss_cowm = 0.5 * F.mse_loss(z_lat_gt, z_fut_n.detach()) + 0.5 * F.mse_loss(z_lat_est, z_fut_n.detach())

            zero = torch.zeros((), device=x_obs.device, dtype=torch.float32)
            loss_align = zero
            loss_priv = zero
            loss_res = zero

            if enable_dexprism:
                assert self.future_align_head is not None and self.priv_encoder is not None
                # Path 1: Future-Latent Alignment
                q_fut = F.normalize(self.future_align_head(h_obs), dim=-1, eps=1e-8)
                loss_align = torch.mean(torch.sum((q_fut - z_fut_n.detach()) ** 2, dim=-1))

                # Path 2: Multimodal Privileged Flow Distillation on EXACT SAME (x_tau, tau)!
                c_priv_in = torch.cat([z_fut_n, priv_state_fut.float()], dim=-1)
                c_priv = self.priv_encoder(c_priv_in)
                v_priv = self._flow_velocity_core(h_obs + c_priv, x_tau, e_tau)
                loss_priv = F.mse_loss(v_priv, u_target)

                # Control-variate residual target with STRICT stop-gradient!
                r_flow = (v_priv - v_base).detach()
                # Residual adapter strictly receives h_obs.detach() and e_tau.detach() (stop-grad isolation!)
                r_pred = self.forward_residual_adapter(h_obs.detach(), x_tau, e_tau.detach())
                loss_res = F.mse_loss(r_pred, r_flow)

            total = (
                loss_base
                + float(lambda_cowm_lat) * (loss_cowm + 0.5 * loss_targ)
                + float(lambda_align) * loss_align
                + float(lambda_priv) * loss_priv
                + float(lambda_res) * loss_res
            )
            return {
                "total": total,
                "loss_base": loss_base.detach(),
                "loss_align": loss_align.detach(),
                "loss_priv": loss_priv.detach(),
                "loss_res": loss_res.detach(),
                "loss_cowm": loss_cowm.detach(),
            }

        def strip_privileged_modules_for_deploy(self) -> None:
            """HARD DEPLOYMENT INVARIANT: Physically remove ALL future query & privileged modules!"""
            self.future_align_head = None
            self.priv_encoder = None
            self.deploy_stripped = True

        def forward_velocity_deploy(
            self,
            h_obs: torch.Tensor,
            x_tau_flat: torch.Tensor,
            tau: torch.Tensor,
            *,
            use_dexprism_res: bool = True,
        ) -> torch.Tensor:
            """Strictly non-privileged deployment velocity: `v_deploy = v_base + f_res(h_obs, x_tau, e_tau)`."""
            e_tau = _sinusoidal_time_emb_torch(tau, dim=self.time_dim)
            v_base = self._flow_velocity_core(h_obs, x_tau_flat, e_tau)
            if use_dexprism_res:
                return v_base + self.forward_residual_adapter(h_obs, x_tau_flat, e_tau)
            return v_base

        @torch.no_grad()
        def sample_flow_candidates(
            self,
            x_obs_1: torch.Tensor,
            *,
            num_candidates: int = 1,
            euler_steps: int = DEFAULT_FLOW_EULER_STEPS_15A,
            use_dexprism_res: bool = True,
            noise_scale: float = 0.35,
            generator: Optional[torch.Generator] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Generate `(K, chunk_size, act_dim)` normalized action chunks via 4-step Euler integration."""
            k = max(1, int(num_candidates))
            h1 = self.encode_obs(x_obs_1)  # (1, hidden_dim)
            hk = h1.expand(k, -1)

            # Candidate 0 is deterministic zero-init mean flow; candidates 1..K-1 sample diverse modes
            x = torch.zeros((k, self.flat_act_dim), device=x_obs_1.device, dtype=torch.float32)
            if k > 1:
                x[1:] = (
                    torch.randn(
                        (k - 1, self.flat_act_dim),
                        device=x_obs_1.device,
                        dtype=torch.float32,
                        generator=generator,
                    )
                    * float(noise_scale)
                )

            n_st = max(1, int(euler_steps))
            dt = 1.0 / float(n_st)
            for si in range(n_st):
                tau_val = 1.0 - float(si) * dt
                tau_t = torch.full((k, 1), tau_val, device=x_obs_1.device, dtype=torch.float32)
                vel = self.forward_velocity_deploy(hk, x, tau_t, use_dexprism_res=use_dexprism_res)
                x = x - dt * vel
            return x.reshape(k, self.chunk_size, self.act_dim), h1

    return DexPrismCoWMFlowPolicy15A()


def clip_relative_chunk_to_action_bounds_15a(
    rel_chunk_h8: np.ndarray,
    *,
    qpos_7: np.ndarray,
    act_low: np.ndarray,
    act_high: np.ndarray,
) -> np.ndarray:
    """LeWM Clip-Before-Score: clip relative action chunk strictly into physical `[act_low, act_high]`."""
    rel = np.asarray(rel_chunk_h8, dtype=np.float32).copy()
    q0 = np.asarray(qpos_7, dtype=np.float32).reshape(7)
    a_lo = np.asarray(act_low, dtype=np.float32).reshape(-1)
    a_hi = np.asarray(act_high, dtype=np.float32).reshape(-1)

    abs_arm = np.clip(q0[None, :] + rel[:, :7], a_lo[None, :7], a_hi[None, :7])
    out = np.empty_like(rel, dtype=np.float32)
    out[:, :7] = abs_arm - q0[None, :]
    if rel.shape[1] >= 8:
        out[:, 7] = np.clip(rel[:, 7], float(a_lo[7]), float(a_hi[7]))
    return out


def cowm_select_top1_candidate_np(
    clipped_rel_list: Sequence[np.ndarray],
    z_pred_np: np.ndarray,
    z_targ_np: np.ndarray,
    z_cur_vis: np.ndarray,
    *,
    calibrator: Optional[LeWMOnlineResidualCalibrator15A] = None,
) -> Tuple[int, np.ndarray, np.ndarray, bool, float]:
    """Shared CoWM-Selection + LeWM online endpoint-residual scoring (STRICT top-1, NO elite averaging!)."""
    calibrated = False
    if calibrator is not None and calibrator.has_calibration:
        z_scored = calibrator.calibrate_candidates(z_cur_vis, z_pred_np)
        calibrated = True
    else:
        z_scored = np.asarray(z_pred_np, dtype=np.float32)

    z_scored_n = z_scored / np.maximum(np.linalg.norm(z_scored, axis=-1, keepdims=True), 1e-8)
    z_t = np.asarray(z_targ_np, dtype=np.float32).reshape(-1)
    z_t = z_t / max(float(np.linalg.norm(z_t)), 1e-8)
    align_scores = z_scored_n @ z_t
    smooth_pen = np.array(
        [0.05 * float(np.mean(np.diff(rc[:, :7], axis=0) ** 2)) for rc in clipped_rel_list],
        dtype=np.float64,
    )
    scores = align_scores.astype(np.float64) - smooth_pen
    best_idx = int(np.argmax(scores))
    return best_idx, clipped_rel_list[best_idx], z_scored, calibrated, float(scores[best_idx])


class PureNumPyDexPrismCoWMModel15A:
    """Pure-NumPy mirror of `DexPrismCoWMFlowPolicy15A` for zero-torch Mac CPU unit testing (`0.00 CU`)."""

    def __init__(
        self,
        in_dim: int,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
        act_dim: int = 8,
        latent_dim: int = 32,
        priv_state_dim: int = DEFAULT_PRIV_STATE_DIM_15A,
        hidden_dim: int = 48,
        time_dim: int = 16,
        seed: int = 1502,
    ) -> None:
        rng = np.random.default_rng(int(seed))
        self.in_dim = int(in_dim)
        self.chunk_size = int(chunk_size)
        self.act_dim = int(act_dim)
        self.flat_act_dim = self.chunk_size * self.act_dim
        self.latent_dim = int(latent_dim)
        self.priv_state_dim = int(priv_state_dim)
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)
        self.deploy_stripped = False

        self.W_obs = rng.normal(0.0, 0.15, size=(self.in_dim, self.hidden_dim)).astype(np.float32)
        self.W_flow = rng.normal(0.0, 0.12, size=(self.hidden_dim + self.flat_act_dim + self.time_dim, self.flat_act_dim)).astype(np.float32)
        self.future_align_head: Optional[np.ndarray] = rng.normal(0.0, 0.15, size=(self.hidden_dim, self.latent_dim)).astype(np.float32)
        self.priv_encoder: Optional[np.ndarray] = rng.normal(0.0, 0.25, size=(self.latent_dim + self.priv_state_dim, self.hidden_dim)).astype(np.float32)
        # STRICT ZERO-INIT residual adapter!
        self.res_W = np.zeros((self.hidden_dim + self.flat_act_dim + self.time_dim, self.flat_act_dim), dtype=np.float32)
        self.res_b = np.zeros((self.flat_act_dim,), dtype=np.float32)
        self.W_cowm_lat = rng.normal(0.0, 0.15, size=(self.hidden_dim + self.flat_act_dim, self.latent_dim)).astype(np.float32)
        self.W_targ = rng.normal(0.0, 0.15, size=(self.hidden_dim, self.latent_dim)).astype(np.float32)

    @staticmethod
    def _sin_time_np(tau: np.ndarray, dim: int) -> np.ndarray:
        half = dim // 2
        t = np.asarray(tau, dtype=np.float32).reshape(-1, 1)
        freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / float(max(1, half - 1)))
        args = t * freqs[None, :] * 100.0
        return np.concatenate([np.sin(args), np.cos(args)], axis=-1).astype(np.float32)

    def encode_obs(self, x_obs: np.ndarray) -> np.ndarray:
        z = np.asarray(x_obs, dtype=np.float32) @ self.W_obs
        return z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))  # SiLU

    def _flow_velocity_core(self, h_cond: np.ndarray, x_tau: np.ndarray, e_tau: np.ndarray) -> np.ndarray:
        return (np.concatenate([h_cond, x_tau, e_tau], axis=-1) @ self.W_flow).astype(np.float32)

    def forward_residual_adapter(self, h_obs: np.ndarray, x_tau: np.ndarray, e_tau: np.ndarray) -> np.ndarray:
        inp = np.concatenate([h_obs, x_tau, e_tau], axis=-1)
        return (inp @ self.res_W + self.res_b[None, :]).astype(np.float32)

    def predict_next_latent(self, h_obs: np.ndarray, act_flat: np.ndarray) -> np.ndarray:
        raw = np.concatenate([h_obs, np.clip(act_flat, -1.5, 1.5)], axis=-1) @ self.W_cowm_lat
        return (raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

    def predict_causal_target_latent(self, h_obs: np.ndarray) -> np.ndarray:
        raw = h_obs @ self.W_targ
        return (raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

    def train_dexprism_residual_step_stopgrad(
        self,
        x_obs: np.ndarray,
        a_gt: np.ndarray,
        z_fut: np.ndarray,
        priv_s: np.ndarray,
        *,
        lr: float = 0.05,
        seed: int = 0,
    ) -> Dict[str, float]:
        """Execute one exact stop-grad DexPrism Path-2 residual update (ONLY `res_W/res_b` updated!)."""
        if self.deploy_stripped or self.priv_encoder is None or self.future_align_head is None:
            raise RuntimeError("Cannot train after strip_privileged_modules_for_deploy()!")
        rng = np.random.default_rng(int(seed))
        bsz = x_obs.shape[0]
        a_flat = a_gt.reshape(bsz, self.flat_act_dim).astype(np.float32)
        z_fut_n = z_fut / np.maximum(np.linalg.norm(z_fut, axis=-1, keepdims=True), 1e-8)

        h_obs = self.encode_obs(x_obs)
        tau = rng.uniform(0.0, 1.0, size=(bsz, 1)).astype(np.float32)
        eps = rng.standard_normal(a_flat.shape).astype(np.float32)
        x_tau = (1.0 - tau) * a_flat + tau * eps
        e_tau = self._sin_time_np(tau, self.time_dim)

        v_base = self._flow_velocity_core(h_obs, x_tau, e_tau)
        c_priv = np.concatenate([z_fut_n, priv_s], axis=-1).astype(np.float32) @ self.priv_encoder
        v_priv = self._flow_velocity_core(h_obs + c_priv, x_tau, e_tau)
        r_flow = (v_priv - v_base).copy()  # stop-grad target!

        inp_res = np.concatenate([h_obs, x_tau, e_tau], axis=-1)
        r_pred = inp_res @ self.res_W + self.res_b[None, :]
        diff = r_pred - r_flow
        loss_res = float(np.mean(diff * diff))
        # Exact stop-grad: update ONLY res_W & res_b (zero grad into W_obs, W_flow, priv_encoder!)
        grad_out = (2.0 / float(diff.size)) * diff
        self.res_W -= float(lr) * (inp_res.T @ grad_out)
        self.res_b -= float(lr) * np.sum(grad_out, axis=0)
        return {"loss_res": loss_res}

    def strip_privileged_modules_for_deploy(self) -> None:
        self.future_align_head = None
        self.priv_encoder = None
        self.deploy_stripped = True

    def forward_velocity_deploy(
        self, h_obs: np.ndarray, x_tau: np.ndarray, tau: np.ndarray, *, use_dexprism_res: bool = True
    ) -> np.ndarray:
        e_tau = self._sin_time_np(tau, self.time_dim)
        v_base = self._flow_velocity_core(h_obs, x_tau, e_tau)
        if use_dexprism_res:
            return v_base + self.forward_residual_adapter(h_obs, x_tau, e_tau)
        return v_base

    def infer_cowm(
        self,
        x_obs_1: np.ndarray,
        *,
        z_cur_vis: np.ndarray,
        qpos_7: np.ndarray,
        delta_scale_7: np.ndarray,
        act_low: np.ndarray,
        act_high: np.ndarray,
        mode: str = "selection",
        use_dexprism_res: bool = True,
        num_candidates: int = DEFAULT_COWM_SELECTION_K_15A,
        euler_steps: int = DEFAULT_FLOW_EULER_STEPS_15A,
        calibrator: Optional[LeWMOnlineResidualCalibrator15A] = None,
        target_step: Optional[int] = None,
        refinement_steps: int = 2,
        refinement_lr: float = 0.03,
        seed: int = 42,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if mode not in ("prediction", "selection", "refinement"):
            raise ValueError(f"Unknown CoWM mode: {mode!r}")
        rng = np.random.default_rng(int(seed))
        k = 1 if mode == "prediction" else max(2, int(num_candidates))
        h1 = self.encode_obs(x_obs_1.reshape(1, -1))
        hk = np.repeat(h1, k, axis=0)
        x = np.zeros((k, self.flat_act_dim), dtype=np.float32)
        if k > 1:
            x[1:] = rng.standard_normal((k - 1, self.flat_act_dim)).astype(np.float32) * 0.35
        dt = 1.0 / float(max(1, int(euler_steps)))
        for si in range(max(1, int(euler_steps))):
            tau_arr = np.full((k, 1), 1.0 - float(si) * dt, dtype=np.float32)
            vel = self.forward_velocity_deploy(hk, x, tau_arr, use_dexprism_res=use_dexprism_res)
            x = x - dt * vel
        cands = x.reshape(k, self.chunk_size, self.act_dim)

        d_scale = np.asarray(delta_scale_7, dtype=np.float32).reshape(7)
        clipped_rel_list: List[np.ndarray] = []
        clipped_norm_list: List[np.ndarray] = []
        for i in range(k):
            rel = cands[i].copy()
            rel[:, :7] *= d_scale[None, :]
            rel[:, 7] = np.clip(rel[:, 7], -1.0, 1.0)
            rc = clip_relative_chunk_to_action_bounds_15a(rel, qpos_7=qpos_7, act_low=act_low, act_high=act_high)
            clipped_rel_list.append(rc)
            nc = rc.copy()
            nc[:, :7] = np.clip(rc[:, :7] / d_scale[None, :], -1.5, 1.5)
            clipped_norm_list.append(nc)

        z_pred_np = self.predict_next_latent(hk, np.stack(clipped_norm_list, axis=0).reshape(k, -1))
        z_targ_np = self.predict_causal_target_latent(h1)[0]

        if mode == "prediction":
            if calibrator is not None:
                calibrator.record_prediction(z_cur_vis, z_pred_np[0], target_step=target_step)
            return clipped_rel_list[0], {"mode": "prediction", "k": 1, "selected_idx": 0, "calibrated": False}

        best_idx, best_rel, z_scored, calibrated, best_sc = cowm_select_top1_candidate_np(
            clipped_rel_list, z_pred_np, z_targ_np, z_cur_vis, calibrator=calibrator
        )
        best_norm = clipped_norm_list[best_idx].reshape(1, -1).copy()
        best_z = z_pred_np[best_idx]

        if mode == "refinement" and int(refinement_steps) > 0:
            # Bounded finite-diff / analytic gradient refinement in latent objective
            w_act = self.W_cowm_lat[self.hidden_dim :, :]  # (flat_act_dim, latent_dim)
            for _ in range(int(refinement_steps)):
                z_cur_r = self.predict_next_latent(h1, best_norm)[0]
                grad_a = 2.0 * ((z_cur_r - z_targ_np) @ w_act.T)
                best_norm = best_norm - float(refinement_lr) * np.clip(grad_a, -1.0, 1.0)[None, :]
                rel_r = best_norm.reshape(self.chunk_size, self.act_dim).copy()
                rel_r[:, :7] *= d_scale[None, :]
                rel_r[:, 7] = np.clip(rel_r[:, 7], -1.0, 1.0)
                best_rel = clip_relative_chunk_to_action_bounds_15a(
                    rel_r, qpos_7=qpos_7, act_low=act_low, act_high=act_high
                )
                nc = best_rel.copy()
                nc[:, :7] = np.clip(best_rel[:, :7] / d_scale[None, :], -1.5, 1.5)
                best_norm = nc.reshape(1, -1)
            best_z = self.predict_next_latent(h1, best_norm)[0]

        if calibrator is not None:
            calibrator.record_prediction(z_cur_vis, best_z, target_step=target_step)
        return best_rel, {
            "mode": mode,
            "k": k,
            "selected_idx": best_idx,
            "best_score": round(best_sc, 5),
            "calibrated": calibrated,
        }


def cowm_infer_action_chunk_15a(
    policy: Any,
    x_obs_1: Any,
    *,
    z_cur_vis: np.ndarray,
    qpos_7: np.ndarray,
    delta_scale_7: np.ndarray,
    act_low: np.ndarray,
    act_high: np.ndarray,
    mode: str = "selection",  # "prediction" | "selection" | "refinement"
    use_dexprism_res: bool = True,
    num_candidates: int = DEFAULT_COWM_SELECTION_K_15A,
    euler_steps: int = DEFAULT_FLOW_EULER_STEPS_15A,
    calibrator: Optional[LeWMOnlineResidualCalibrator15A] = None,
    target_step: Optional[int] = None,
    refinement_steps: int = 2,
    refinement_lr: float = 0.03,
    generator: Optional[Any] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """CoWM Budget-Adaptive Inference (`prediction` / `selection` / `refinement`) with LeWM calibration.

    Enforces:
      - Clip-before-score (`clip_relative_chunk_to_action_bounds_15a`) on EVERY candidate;
      - LeWM online endpoint-residual calibration (`alpha = 0.5`) before scoring;
      - Top-1 single candidate selection (NO naive elite averaging!).
    """
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    if mode not in ("prediction", "selection", "refinement"):
        raise ValueError(f"Unknown CoWM mode: {mode!r}")

    k = 1 if mode == "prediction" else max(2, int(num_candidates))
    cands_norm, h1 = policy.sample_flow_candidates(
        x_obs_1,
        num_candidates=k,
        euler_steps=euler_steps,
        use_dexprism_res=use_dexprism_res,
        generator=generator,
    )  # (K, H, 8)
    cands_norm_np = cands_norm.detach().cpu().numpy()

    # Convert to physical relative chunks & CLIP BEFORE SCORE (LeWM invariant!)
    clipped_rel_list: List[np.ndarray] = []
    clipped_norm_list: List[np.ndarray] = []
    d_scale = np.asarray(delta_scale_7, dtype=np.float32).reshape(7)
    for i in range(k):
        rel = cands_norm_np[i].copy()
        rel[:, :7] = rel[:, :7] * d_scale[None, :]
        rel[:, 7] = np.clip(rel[:, 7], -1.0, 1.0)
        rel_clipped = clip_relative_chunk_to_action_bounds_15a(
            rel, qpos_7=qpos_7, act_low=act_low, act_high=act_high
        )
        clipped_rel_list.append(rel_clipped)
        norm_clipped = rel_clipped.copy()
        norm_clipped[:, :7] = np.clip(rel_clipped[:, :7] / d_scale[None, :], -1.5, 1.5)
        clipped_norm_list.append(norm_clipped)

    clipped_norm_t = torch.from_numpy(np.stack(clipped_norm_list, axis=0)).to(x_obs_1.device)
    hk = h1.expand(k, -1)

    with torch.no_grad():
        z_pred_t = policy.predict_next_latent(hk, clipped_norm_t.reshape(k, -1))
        z_targ_t = policy.predict_causal_target_latent(h1)  # (1, D)
    z_pred_np = z_pred_t.cpu().numpy()
    z_targ_np = z_targ_t.squeeze(0).cpu().numpy()

    if mode == "prediction":
        if calibrator is not None:
            calibrator.record_prediction(z_cur_vis, z_pred_np[0], target_step=target_step)
        return clipped_rel_list[0], {
            "mode": "prediction",
            "k": 1,
            "selected_idx": 0,
            "calibrated": False,
        }

    # Apply LeWM online endpoint-residual calibration (`alpha = 0.5`) & strict top-1 selection!
    best_idx, best_rel, z_scored, calibrated, best_sc = cowm_select_top1_candidate_np(
        clipped_rel_list, z_pred_np, z_targ_np, z_cur_vis, calibrator=calibrator
    )
    best_norm_np = clipped_norm_list[best_idx]
    best_z_pred = z_pred_np[best_idx]

    # Optional bounded CoWM-Refinement (`refinement_steps = 2`) starting from top-1 clipped candidate
    if mode == "refinement" and int(refinement_steps) > 0:
        a_var = torch.from_numpy(best_norm_np.reshape(1, -1)).to(x_obs_1.device).detach().clone().requires_grad_(True)
        h1_det = h1.detach()
        z_t_det = z_targ_t.detach()
        # Include frozen LeWM residual offset as constant shift during refinement if calibrated
        cal_shift_np = (z_scored[best_idx] - z_pred_np[best_idx]).astype(np.float32) if calibrated else np.zeros_like(z_targ_np)
        cal_shift_t = torch.from_numpy(cal_shift_np[None, :]).to(x_obs_1.device)
        for _ in range(int(refinement_steps)):
            z_r = policy.predict_next_latent(h1_det, a_var) + cal_shift_t
            z_r_n = F.normalize(z_r, dim=-1, eps=1e-8)
            obj = torch.sum((z_r_n - z_t_det) ** 2)
            grad = torch.autograd.grad(obj, a_var, create_graph=False)[0]
            with torch.no_grad():
                step_upd = torch.clamp(grad, -1.0, 1.0) * float(refinement_lr)
                a_next = (a_var - step_upd).reshape(policy.chunk_size, policy.act_dim).cpu().numpy()
                rel_r = a_next.copy()
                rel_r[:, :7] = rel_r[:, :7] * d_scale[None, :]
                rel_r[:, 7] = np.clip(rel_r[:, 7], -1.0, 1.0)
                rel_r = clip_relative_chunk_to_action_bounds_15a(
                    rel_r, qpos_7=qpos_7, act_low=act_low, act_high=act_high
                )
                norm_r = rel_r.copy()
                norm_r[:, :7] = np.clip(rel_r[:, :7] / d_scale[None, :], -1.5, 1.5)
                a_var = torch.from_numpy(norm_r.reshape(1, -1)).to(x_obs_1.device).detach().clone().requires_grad_(True)
                best_rel = rel_r
        with torch.no_grad():
            best_z_pred = policy.predict_next_latent(h1_det, a_var.detach()).squeeze(0).cpu().numpy()

    if calibrator is not None:
        calibrator.record_prediction(z_cur_vis, best_z_pred, target_step=target_step)

    return best_rel, {
        "mode": mode,
        "k": k,
        "selected_idx": best_idx,
        "best_score": round(float(best_sc), 5),
        "calibrated": calibrated,
    }


# ---------------------------------------------------------------------------
# Temporal Chunk Ensemble (`chunk_size = 8`, `replan_every = 4`)
# ---------------------------------------------------------------------------

class TemporalChunkEnsemble15A:
    """ACT-style absolute-joint temporal chunk ensemble (`chunk_size = 8`, `replan_every = 4`)."""

    def __init__(
        self,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
        act_low: np.ndarray,
        act_high: np.ndarray,
        k_ema: float = 0.25,
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.act_low = np.asarray(act_low, dtype=np.float32).reshape(-1)
        self.act_high = np.asarray(act_high, dtype=np.float32).reshape(-1)
        self.k_ema = float(k_ema)
        self._buf: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._buf.clear()
        self._last_action = None

    def push_relative_chunk(self, step_t: int, cur_q7: np.ndarray, rel_chunk_h8: np.ndarray) -> None:
        q0 = np.asarray(cur_q7, dtype=np.float32).reshape(7)
        chunk = np.asarray(rel_chunk_h8, dtype=np.float32).reshape(self.chunk_size, -1)
        for k in range(self.chunk_size):
            abs_act = np.empty(chunk.shape[1], dtype=np.float32)
            abs_act[:7] = q0 + chunk[k, :7]
            if chunk.shape[1] >= 8:
                abs_act[7:] = chunk[k, 7:]
            abs_act = np.clip(abs_act, self.act_low, self.act_high).astype(np.float32)
            t_target = int(step_t) + k
            self._buf.setdefault(t_target, []).append((int(step_t), abs_act))

    def get_action(self, step_t: int) -> np.ndarray:
        preds = self._buf.pop(int(step_t), [])
        for old_k in [k for k in self._buf.keys() if k < int(step_t)]:
            self._buf.pop(old_k, None)

        if not preds:
            if self._last_action is not None:
                return self._last_action.copy()
            return np.zeros_like(self.act_low, dtype=np.float32)

        newest_ts = max(ts for ts, _ in preds)
        weights = np.array([math.exp(-self.k_ema * float(newest_ts - ts)) for ts, _ in preds], dtype=np.float64)
        weights /= max(float(np.sum(weights)), 1e-12)

        stacked = np.stack([a for _, a in preds], axis=0).astype(np.float64)
        out = np.sum(stacked * weights[:, None], axis=0).astype(np.float32)
        if out.shape[0] >= 8:
            out[7] = float(preds[-1][1][7])
        out = np.clip(out, self.act_low, self.act_high).astype(np.float32)
        self._last_action = out.copy()
        return out


# ---------------------------------------------------------------------------
# Closed-Loop Non-Privileged Cartesian Admittance / Force-Damping Layer
# ---------------------------------------------------------------------------

@dataclass
class AdmittanceConfig15A:
    alpha_attack: float = 0.65
    alpha_release: float = 0.30
    force_contact_thresh_n: float = 4.0
    force_hard_clamp_n: float = 14.0
    compliance_m_per_n: float = 0.0014
    max_retreat_m: float = 0.016
    dither_amp_m: float = 0.0018
    dither_omega: float = 0.85
    jacobian_damping: float = 0.10
    max_dq_adm_rad: float = 0.075
    max_dq_hard_contact_rad: float = 0.045


class CartesianAdmittanceFilter15A:
    """Closed-loop non-privileged Cartesian admittance & force-damping filter (`local=True + R_tcp`)."""

    def __init__(self, cfg: Optional[AdmittanceConfig15A] = None) -> None:
        self.cfg = cfg or AdmittanceConfig15A()
        self._f_lpf = np.zeros(3, dtype=np.float64)
        self.active_steps: int = 0
        self.total_steps: int = 0
        self.max_f_lpf_n: float = 0.0

    def reset(self) -> None:
        self._f_lpf = np.zeros(3, dtype=np.float64)
        self.active_steps = 0
        self.total_steps = 0
        self.max_f_lpf_n = 0.0

    def filter_action(
        self,
        act_cmd_8: np.ndarray,
        *,
        qpos_7: np.ndarray,
        jacobian_world_6x7: np.ndarray,
        noisy_w6: np.ndarray,
        act_low: np.ndarray,
        act_high: np.ndarray,
        step_idx: int,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        self.total_steps += 1
        act = np.asarray(act_cmd_8, dtype=np.float32).reshape(-1).copy()
        q_cur = np.asarray(qpos_7, dtype=np.float64).reshape(7)
        q_cmd = act[:7].astype(np.float64)
        J = np.asarray(jacobian_world_6x7, dtype=np.float64).reshape(6, 7)

        f_raw = np.asarray(noisy_w6, dtype=np.float64).reshape(6)[:3]
        if not np.all(np.isfinite(f_raw)):
            f_raw = np.zeros(3, dtype=np.float64)

        raw_norm = float(np.linalg.norm(f_raw))
        prev_norm = float(np.linalg.norm(self._f_lpf))
        alpha = self.cfg.alpha_attack if raw_norm > prev_norm else self.cfg.alpha_release
        self._f_lpf = alpha * f_raw + (1.0 - alpha) * self._f_lpf
        f_norm = float(np.linalg.norm(self._f_lpf))
        self.max_f_lpf_n = max(self.max_f_lpf_n, f_norm)

        if f_norm <= float(self.cfg.force_contact_thresh_n):
            clipped = np.clip(act, act_low, act_high).astype(np.float32)
            return clipped, {"f_lpf_n": round(f_norm, 4), "adm_active": 0.0, "dx_adm_norm_m": 0.0}

        self.active_steps += 1
        f_hat = self._f_lpf / max(f_norm, 1e-12)
        f_excess = f_norm - float(self.cfg.force_contact_thresh_n)

        # 1) Active force damping: cancel/attenuate inward wall-pushing component
        dq_cmd = q_cmd - q_cur
        dx_cmd = J[:3, :] @ dq_cmd
        inward_dot = float(np.dot(dx_cmd, f_hat))
        dx_damp_corr = np.zeros(3, dtype=np.float64)
        if inward_dot < 0.0:
            if f_norm >= float(self.cfg.force_hard_clamp_n):
                cancel_frac = 1.0
            else:
                span = max(float(self.cfg.force_hard_clamp_n - self.cfg.force_contact_thresh_n), 1e-6)
                cancel_frac = float(np.clip(0.55 + 0.45 * (f_excess / span), 0.55, 1.0))
            dx_damp_corr = (-inward_dot * cancel_frac) * f_hat

        # 2) Bounded compliant Cartesian retreat along +f_hat
        retreat_mag = min(float(self.cfg.max_retreat_m), f_excess * float(self.cfg.compliance_m_per_n))
        dx_retreat = retreat_mag * f_hat

        # 3) Gentle bounded spiral-search dither orthogonal to contact force
        dx_dither = np.zeros(3, dtype=np.float64)
        if f_norm < float(self.cfg.force_hard_clamp_n) and float(self.cfg.dither_amp_m) > 0.0:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(f_hat, ref))) > 0.9:
                ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            e1 = np.cross(ref, f_hat)
            e1 /= max(float(np.linalg.norm(e1)), 1e-12)
            e2 = np.cross(f_hat, e1)
            phi = float(self.cfg.dither_omega) * float(step_idx)
            dx_dither = float(self.cfg.dither_amp_m) * (math.cos(phi) * e1 + math.sin(phi) * e2)

        dx_adm = dx_damp_corr + dx_retreat + dx_dither
        dq_adm = damped_least_squares_ik_step(
            J,
            dx_adm,
            np.zeros(3, dtype=np.float64),
            damping=self.cfg.jacobian_damping,
            max_pos_step_m=float(self.cfg.max_retreat_m) + 0.015,
            max_dq_rad=self.cfg.max_dq_adm_rad,
        ).astype(np.float64)

        q_out = q_cmd + dq_adm
        if f_norm >= float(self.cfg.force_hard_clamp_n):
            dq_tot = np.clip(
                q_out - q_cur,
                -float(self.cfg.max_dq_hard_contact_rad),
                float(self.cfg.max_dq_hard_contact_rad),
            )
            q_out = q_cur + dq_tot

        act[:7] = q_out.astype(np.float32)
        act = np.clip(act, act_low, act_high).astype(np.float32)
        return act, {
            "f_lpf_n": round(f_norm, 4),
            "adm_active": 1.0,
            "dx_adm_norm_m": round(float(np.linalg.norm(dx_adm)), 6),
        }


# ---------------------------------------------------------------------------
# Pure-CPU Dual-View Mock Env (Verifies Spatial Sensitivity & Admittance Force Clamp!)
# ---------------------------------------------------------------------------

class PureCPUMockDualViewPegEnv(PureCPUMockPegEnv):
    """Deterministic Mac CPU mock of `PegInsertionSide-v1` with distinct `base_camera` + `hand_camera`."""

    def _make_obs(self) -> Dict[str, Any]:
        base_rgb = np.full((28, 28, 3), 90, dtype=np.uint8)
        hand_rgb = np.full((28, 28, 3), 45, dtype=np.uint8)

        head = self._peg_head_pos()
        bx_peg = int(np.clip((head[0] + 0.25) / 0.50 * 24, 1, 25))
        by_peg = int(np.clip((head[1] + 0.15) / 0.30 * 24, 1, 25))
        base_rgb[by_peg - 1 : by_peg + 2, bx_peg - 1 : bx_peg + 2] = [220, 60, 40]

        bx_hole = int(np.clip((self.hole_pos[0] + 0.25) / 0.50 * 24, 1, 25))
        by_hole = int(np.clip((self.hole_pos[1] + 0.15) / 0.30 * 24, 1, 25))
        base_rgb[by_hole - 1 : by_hole + 2, bx_hole - 1 : bx_hole + 2] = [40, 210, 80]

        rel = self.hole_pos - head
        wu = int(np.clip(14 + rel[1] * 220.0, 2, 25))
        wv = int(np.clip(14 + rel[2] * 220.0, 2, 25))
        hand_rgb[wv - 2 : wv + 3, wu - 2 : wu + 3] = [30, 220, 240]
        hand_rgb[12:16, 12:16] = [235, 180, 40]

        return {
            "sensor_data": {
                "base_camera": {"rgb": base_rgb[None, ...]},
                "hand_camera": {"rgb": hand_rgb[None, ...]},
            },
            "agent": {
                "qpos": self.qpos[None, :].astype(np.float32),
                "qvel": self.qvel[None, :].astype(np.float32),
            },
        }

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        obs, rew, term, trunc, info = super().step(action)
        head = self._peg_head_pos()
        hx = float(self.peg_half_sizes[0])
        dx_hole = float(head[0] - self.hole_pos[0])
        lat_err = head[1:3] - self.hole_pos[1:3]
        lat_dist = float(np.linalg.norm(lat_err))
        f_vec = self.wrench_6d[:3].astype(np.float64).copy()
        if dx_hole > -hx and lat_dist > 0.012:
            penetration = dx_hole - (-hx)
            f_vec[0] = -min(120.0, 14.0 + 1800.0 * max(0.0, penetration))
        self.wrench_6d[:3] = f_vec.astype(np.float32)
        return obs, rew, term, trunc, info


# ---------------------------------------------------------------------------
# Trajectory Chunk Dataset Builder (With Training-Only `< 8000` Future Targets!)
# ---------------------------------------------------------------------------

def _extract_train_only_priv_rel_state(snap: PegSceneSnapshot) -> np.ndarray:
    """Strictly `< 8000` training-only future peg-to-hole relative state for DexPrism Path 2."""
    rel = (snap.hole_pos - snap.peg_head_pos).astype(np.float32)
    peg_axis = quat_wxyz_to_rotmat(snap.peg_quat_wxyz)[:, 0].astype(np.float32)
    dist = np.array([float(np.linalg.norm(rel))], dtype=np.float32)
    grasped = np.array([1.0 if snap.is_grasped else 0.0], dtype=np.float32)
    return np.concatenate([rel, peg_axis, dist, grasped], axis=0).astype(np.float32)  # 8D


def build_dexprism_chunk_dataset_15a(
    trajectories: Sequence[Dict[str, np.ndarray]],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
) -> Dict[str, np.ndarray]:
    """Build `(X_vp, X_w, Y_rel, Z_fut, Priv_fut, delta_scale)` strictly from `< 8000` trajectories."""
    xs_vp: List[np.ndarray] = []
    xs_w: List[np.ndarray] = []
    ys_chunk: List[np.ndarray] = []
    zs_fut: List[np.ndarray] = []
    privs_fut: List[np.ndarray] = []

    h = int(chunk_size)
    for traj in trajectories:
        vps = traj["vis_prop"]      # (T, D_vp)
        ws = traj["w7"]             # (T, 7)
        qpos = traj["qpos7"]        # (T, 7)
        acts = traj["actions"]      # (T, 8)
        z_vis = traj["z_vis"]       # (T, D_lat)
        privs = traj["priv_state"]  # (T, 8)  -- strictly < 8000 train ONLY!
        t_len = int(acts.shape[0])
        if t_len == 0:
            continue
        for t in range(t_len):
            idxs = [min(t + k, t_len - 1) for k in range(h)]
            t_fut = min(t + h, t_len - 1)
            a_chunk = acts[idxs].copy()
            rel = np.empty_like(a_chunk, dtype=np.float32)
            rel[:, :7] = a_chunk[:, :7] - qpos[t : t + 1, :7]
            rel[:, 7] = a_chunk[:, 7]
            xs_vp.append(vps[t])
            xs_w.append(ws[t])
            ys_chunk.append(rel)
            zs_fut.append(z_vis[t_fut])
            privs_fut.append(privs[t_fut])

    X_vp = np.asarray(xs_vp, dtype=np.float32)
    X_w = np.asarray(xs_w, dtype=np.float32)
    Y_rel = np.asarray(ys_chunk, dtype=np.float32)
    Z_fut = np.asarray(zs_fut, dtype=np.float32)
    Priv_fut = np.asarray(privs_fut, dtype=np.float32)
    arm_abs = np.abs(Y_rel[:, :, :7])
    delta_scale = np.maximum(np.percentile(arm_abs, 99.5, axis=(0, 1)), 0.05).astype(np.float32)
    return {
        "X_vp": X_vp,
        "X_w": X_w,
        "Y_rel": Y_rel,
        "Z_fut": Z_fut,
        "Priv_fut": Priv_fut,
        "delta_scale": delta_scale,
    }


def _compute_world_tcp_jacobian_non_privileged(env: Any, pmodel: Any, tcp_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute robot's OWN `(qpos_7, J_world_6x7)` via `local=True + R_tcp` (100% non-privileged!)."""
    uw = getattr(env, "unwrapped", env)
    robot = uw.agent.robot
    q_full = _to_np_1d(robot.get_qpos()).astype(np.float64)
    _, tcp_q = _extract_sapien_pq(uw.agent.tcp.pose)
    if hasattr(pmodel, "compute_forward_kinematics"):
        pmodel.compute_forward_kinematics(q_full)
    pmodel.compute_full_jacobian(q_full)
    J_local = np.asarray(pmodel.get_link_jacobian(int(tcp_idx), local=True), dtype=np.float64)[:6, :7]
    J_world = local_link_jacobian_to_world_tcp(J_local, tcp_q)
    return q_full[:7].astype(np.float32), J_world


# ---------------------------------------------------------------------------
# Full 3-Arm Paired Blind Evaluation on `PegInsertionSide-v1` (Charter v2)
# ---------------------------------------------------------------------------

def train_and_eval_peg_insertion_paired_15a(
    *,
    backbone: Any,
    device: Any,
    n_train_demos: int = 160,
    max_demo_attempts: int = 220,
    n_epochs: int = 85,
    n_blind: int = 24,
    chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
    replan_every: int = DEFAULT_REPLAN_EVERY_15A,
    cowm_k: int = DEFAULT_COWM_SELECTION_K_15A,
    max_expert_steps: int = 220,
    max_eval_steps: int = 180,
    render_backend: str = "gpu",
) -> Dict[str, Any]:
    """Phase 15A Charter v2 3-Arm Paired Blind Ablation on `PegInsertionSide-v1` (`seed 8000..8023`)."""
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    n_attempts = max(int(max_demo_attempts), int(n_train_demos))
    train_pool = list(range(4000, 4000 + n_attempts))
    blind_seeds = PEG_BLIND_SEEDS_15A[: int(n_blind)]
    assert_peg_seed_isolation(train_pool, blind_seeds, val_seeds=PEG_VAL_SEEDS_15A)

    base_env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend=render_backend,
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 20,
    )

    class PegDualViewRecorderWrapper15A(gym.Wrapper):
        """Records dual-view RGB, proprio, actions, wrench, AND `< 8000` train-only future states."""

        def __init__(self, inner: Any) -> None:
            super().__init__(inner)
            self.rec_base: List[np.ndarray] = []
            self.rec_wrist: List[np.ndarray] = []
            self.rec_prop: List[np.ndarray] = []
            self.rec_q7: List[np.ndarray] = []
            self.rec_act: List[np.ndarray] = []
            self.rec_w6: List[np.ndarray] = []
            self.rec_priv: List[np.ndarray] = []
            self._last_obs: Any = None
            self._last_w6: np.ndarray = np.zeros(6, dtype=np.float32)
            self._last_priv: np.ndarray = np.zeros(DEFAULT_PRIV_STATE_DIM_15A, dtype=np.float32)
            self.last_success: bool = False
            self.has_distinct_wrist_cam: bool = False
            self.wrist_cam_key: str = ""
            self.base_cam_key: str = ""

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            obs, info = self.env.reset(*args, **kwargs)
            self.rec_base = []
            self.rec_wrist = []
            self.rec_prop = []
            self.rec_q7 = []
            self.rec_act = []
            self.rec_w6 = []
            self.rec_priv = []
            self._last_obs = obs
            self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self._last_priv = np.zeros(DEFAULT_PRIV_STATE_DIM_15A, dtype=np.float32)
            self.last_success = False
            _, _, has_dw, bk, wk = extract_dual_view_rgb_15a(obs)
            self.has_distinct_wrist_cam = bool(has_dw)
            self.base_cam_key = bk
            self.wrist_cam_key = wk
            return obs, info

        def record_train_only_priv(self, priv_8d: np.ndarray) -> None:
            self._last_priv = np.asarray(priv_8d, dtype=np.float32).reshape(DEFAULT_PRIV_STATE_DIM_15A).copy()

        def step(self, action: Any) -> Any:
            a_np = np.asarray(action, dtype=np.float32).reshape(-1)
            obs, rew, term, trunc, info = self.env.step(action)
            if self._last_obs is not None:
                b_rgb, w_rgb, has_dw, _, _ = extract_dual_view_rgb_15a(self._last_obs)
                if has_dw:
                    self.has_distinct_wrist_cam = True
                prop = _extract_proprio_18d(self._last_obs)
                self.rec_base.append(b_rgb)
                self.rec_wrist.append(w_rgb)
                self.rec_prop.append(prop)
                self.rec_q7.append(prop[:7].copy())
                self.rec_act.append(a_np)
                self.rec_w6.append(self._last_w6.copy())
                self.rec_priv.append(self._last_priv.copy())
            self._last_obs = obs
            self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self.last_success = bool(self.last_success or _extract_bool_flag(info, "success"))
            return obs, rew, term, trunc, info

    env = PegDualViewRecorderWrapper15A(base_env)
    obs0, _ = env.reset(seed=int(train_pool[0]))
    b0, w0, has_distinct_wrist, base_cam_key, wrist_cam_key = extract_dual_view_rgb_15a(obs0)
    print(
        f"[p15a_peg] Dual-view camera check: base={base_cam_key!r} wrist={wrist_cam_key!r} "
        f"has_distinct_wrist_cam={has_distinct_wrist}",
        flush=True,
    )
    if wrist_cam_key != base_cam_key:
        assert not np.array_equal(b0, w0), "panda_wristcam hand_camera MUST differ from base_camera!"

    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    link_names = [str(l.name) for l in robot.get_links()]
    tcp_idx = link_names.index(str(uw.agent.tcp.name))
    jacobian_fd_check = verify_sapien_tcp_jacobian_fd(env.env, pmodel, tcp_idx)
    print(f"[p15a_peg] Jacobian FD sanity check: {jacobian_fd_check}", flush=True)
    dr_probe = _apply_peg_physics_dr(env.env, int(train_pool[0]))

    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    feat_extractor = DualViewSpatialFeatureExtractor15A(
        backbone,
        grid_hw=DEFAULT_SPATIAL_GRID_15A,
        spatial_proj_dim=DEFAULT_SPATIAL_PROJ_DIM_15A,
        latent_dim=DEFAULT_LATENT_DIM_15A,
        seed=15001,
    )

    # Stage 1: Collect 160 train-only demos (`seed < 8000`)
    expert = JacobianImpedancePegExpert()
    trajectories: List[Dict[str, np.ndarray]] = []
    demo_attempts = 0
    demo_succ = 0
    demo_peak_forces: List[float] = []
    ft = NoisyWristFTSensor(seed=4000)

    for s in train_pool:
        if demo_succ >= int(n_train_demos):
            break
        demo_attempts += 1
        obs, info = env.reset(seed=int(s))
        _apply_peg_physics_dr(env.env, int(s))
        expert.reset()
        ep_pf = 0.0
        for _ in range(int(max_expert_steps)):
            w6_cur = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
            ep_pf = max(ep_pf, float(np.linalg.norm(w6_cur[:3])))
            grasped_flag = _extract_bool_flag(info, "is_grasped") or _extract_bool_flag(info, "is_peg_grasped")
            if (not grasped_flag) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
                try:
                    g_val = uw.agent.is_grasping(uw.peg)
                    grasped_flag = bool(g_val.any()) if hasattr(g_val, "any") else bool(np.any(g_val))
                except Exception:
                    pass
            snap = extract_sapien_peg_snapshot(
                env.env,
                pmodel,
                tcp_idx,
                wrench_6d=w6_cur,
                is_grasped=grasped_flag,
                is_success=_extract_bool_flag(info, "success"),
            )
            env.record_train_only_priv(_extract_train_only_priv_rel_state(snap))
            act = expert.compute_action(snap)
            obs, _, term, trunc, info = env.step(act)
            if _extract_bool_flag(info, "success"):
                break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
            ):
                break

        demo_peak_forces.append(ep_pf)
        if env.last_success and env.rec_act:
            demo_succ += 1
            vis_feats = feat_extractor.extract_batch(env.rec_base, env.rec_wrist, device, batch_size=64)
            z_vis_seq = feat_extractor.project_to_normalized_latent(vis_feats)
            props = np.asarray(env.rec_prop, dtype=np.float32)
            ft.reset(seed=int(s))
            w7_list: List[np.ndarray] = []
            for idx_st, w6_step in enumerate(env.rec_w6):
                noisy_w6 = ft.measure(w6_step)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                if idx_st == 0:
                    obs_pkg = {
                        "base_rgb": env.rec_base[idx_st],
                        "wrist_rgb": env.rec_wrist[idx_st],
                        "proprio": props[idx_st],
                        "wrench_7d_noisy": w7,
                        "instruction": "Insert the peg into the side hole.",
                        "nominal_camera_meta": {"fovy_deg": 60.0},
                    }
                    assert_non_privileged_obs(obs_pkg)
                w7_list.append(w7)

            trajectories.append(
                {
                    "vis_prop": np.concatenate([vis_feats, props], axis=-1).astype(np.float32),
                    "z_vis": z_vis_seq,
                    "w7": np.asarray(w7_list, dtype=np.float32),
                    "qpos7": np.asarray(env.rec_q7, dtype=np.float32),
                    "actions": np.asarray(env.rec_act, dtype=np.float32),
                    "priv_state": np.asarray(env.rec_priv, dtype=np.float32),
                }
            )
        if demo_attempts % 10 == 0 or demo_succ >= int(n_train_demos):
            print(
                f"[p15a_peg_demo] att={demo_attempts}/{n_attempts} seed={s} succ={int(env.last_success)} "
                f"pf={ep_pf:.2f}N collected={demo_succ}/{n_train_demos}",
                flush=True,
            )

    demo_sr = float(demo_succ) / float(max(1, demo_attempts))
    if demo_succ < max(16, int(0.25 * n_train_demos)) or not trajectories:
        env.close()
        return {
            "task": "PegInsertionSide-v1",
            "status": "HOLD_LOW_DEMO_SR",
            "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
            "uses_mplib": False,
            "uses_toppra": False,
            "has_distinct_wrist_cam": has_distinct_wrist,
            "demo_sr_train_only": round(demo_sr, 4),
            "demo_successes": demo_succ,
            "demo_attempts": demo_attempts,
            "train_seed_max": max(train_pool),
            "blind_seed_min": min(blind_seeds),
        }

    # Stage 2: Build DexPrism + CoWM dataset (`< 8000` ONLY!) & train strictly paired 3 arms
    ds = build_dexprism_chunk_dataset_15a(trajectories, chunk_size=int(chunk_size))
    X_vp_np = ds["X_vp"]
    X_w_np = ds["X_w"]
    Y_rel_np = ds["Y_rel"]
    Z_fut_np = ds["Z_fut"]
    Priv_fut_np = ds["Priv_fut"]
    delta_scale = ds["delta_scale"]
    n_transitions = int(X_vp_np.shape[0])

    vp_mean = X_vp_np.mean(axis=0, keepdims=True)
    vp_std = np.maximum(X_vp_np.std(axis=0, keepdims=True), 1e-4)
    w_mean = X_w_np.mean(axis=0, keepdims=True)
    w_std = np.maximum(X_w_np.std(axis=0, keepdims=True), 1e-4)
    priv_mean = Priv_fut_np.mean(axis=0, keepdims=True)
    priv_std = np.maximum(Priv_fut_np.std(axis=0, keepdims=True), 1e-4)

    X_vp_n = torch.from_numpy(((X_vp_np - vp_mean) / vp_std).astype(np.float32)).to(device)
    X_w_n = torch.from_numpy(((X_w_np - w_mean) / w_std).astype(np.float32)).to(device)
    Z_fut_t = torch.from_numpy(Z_fut_np.astype(np.float32)).to(device)
    Priv_fut_t = torch.from_numpy(((Priv_fut_np - priv_mean) / priv_std).astype(np.float32)).to(device)

    Y_norm_np = Y_rel_np.copy()
    Y_norm_np[:, :, :7] = np.clip(Y_rel_np[:, :, :7] / delta_scale[None, None, :], -1.5, 1.5)
    Y_norm_np[:, :, 7] = np.clip(Y_rel_np[:, :, 7], -1.0, 1.0)
    Y_t = torch.from_numpy(Y_norm_np.astype(np.float32)).to(device)

    def _fit_dexprism_arm(
        *,
        use_force: bool,
        enable_dexprism: bool,
        seed_init: int,
        label: str,
    ) -> Any:
        torch.manual_seed(int(seed_init))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed_init))
        X_in = torch.cat([X_vp_n, X_w_n], dim=-1) if use_force else X_vp_n
        pol = build_dexprism_cowm_policy_15a(
            int(X_in.shape[1]),
            chunk_size=int(chunk_size),
            act_dim=8,
            latent_dim=DEFAULT_LATENT_DIM_15A,
            priv_state_dim=DEFAULT_PRIV_STATE_DIM_15A,
            hidden_dim=384,
            time_dim=64,
            dropout=0.08,
        ).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_epochs)), eta_min=1e-5)
        bs = min(256, n_transitions)
        pol.train()
        for ep in range(int(n_epochs)):
            perm = torch.randperm(n_transitions, device=device)
            ep_tot = 0.0
            ep_res = 0.0
            n_b = 0
            for i0 in range(0, n_transitions, bs):
                idx = perm[i0 : i0 + bs]
                xb = X_in[idx] + 0.01 * torch.randn_like(X_in[idx])
                losses = pol.compute_training_losses(
                    xb,
                    Y_t[idx],
                    Z_fut_t[idx],
                    Priv_fut_t[idx],
                    enable_dexprism=enable_dexprism,
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
                opt.step()
                ep_tot += float(losses["total"].item())
                ep_res += float(losses["loss_res"].item())
                n_b += 1
            sched.step()
            if (ep + 1) in (1, int(n_epochs) // 2, int(n_epochs)):
                print(
                    f"[p15a_peg_train:{label}] ep={ep+1}/{n_epochs} "
                    f"tot={ep_tot/max(1,n_b):.5f} res={ep_res/max(1,n_b):.5f}",
                    flush=True,
                )
        # HARD DEPLOYMENT INVARIANT: Strip ALL future query & privileged modules before blind eval!
        pol.strip_privileged_modules_for_deploy()
        assert pol.deploy_stripped and pol.future_align_head is None and pol.priv_encoder is None
        pol.eval()
        return pol

    pol_base = _fit_dexprism_arm(use_force=False, enable_dexprism=False, seed_init=1501, label="vision_flow_base")
    pol_dp_vis = _fit_dexprism_arm(use_force=False, enable_dexprism=True, seed_init=1501, label="dexprism_cowm_vision")
    pol_dp_ft = _fit_dexprism_arm(
        use_force=True, enable_dexprism=True, seed_init=1501, label="dexprism_cowm_ft_admittance"
    )

    # Stage 3: Strict 3-arm paired blind evaluation (`seed 8000..8023`, 100% non-privileged!)
    results: Dict[str, Dict[str, Any]] = {}
    arm_specs = (
        ("vision_flow_base", pol_base, False, False, "prediction", False),
        ("dexprism_cowm_vision", pol_dp_vis, False, True, "selection", False),
        ("dexprism_cowm_ft_admittance", pol_dp_ft, True, True, "selection", True),
    )

    for arm_name, pol, use_force, use_dexprism_res, cowm_mode, use_admittance in arm_specs:
        assert pol.deploy_stripped, f"Policy {arm_name} MUST strip privileged branches before blind eval!"
        outcomes: List[int] = []
        peak_forces: List[float] = []
        adm_active_ratios: List[float] = []
        lewm_cal_steps = 0

        ensemble = TemporalChunkEnsemble15A(
            chunk_size=int(chunk_size), act_low=act_low, act_high=act_high, k_ema=0.25
        )
        adm_filter = CartesianAdmittanceFilter15A()
        calibrator = LeWMOnlineResidualCalibrator15A(alpha=0.5)

        for s in blind_seeds:
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env.env, int(s))
            ft.reset(seed=int(s))
            ensemble.reset()
            adm_filter.reset()
            calibrator.reset()
            gen = torch.Generator(device=device).manual_seed(155000 + int(s))
            succ = 0
            pf = 0.0

            for step_i in range(int(max_eval_steps)):
                b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
                prop = _extract_proprio_18d(obs)
                true_w6 = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
                noisy_w6 = ft.measure(true_w6)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                f_norm_cur = float(max(np.linalg.norm(true_w6[:3]), np.linalg.norm(noisy_w6[:3])))
                pf = max(pf, f_norm_cur)

                obs_pkg = {
                    "base_rgb": b_rgb,
                    "wrist_rgb": w_rgb,
                    "proprio": prop,
                    "wrench_7d_noisy": w7,
                    "instruction": "Insert the peg into the side hole.",
                    "nominal_camera_meta": {"fovy_deg": 60.0},
                }
                assert_non_privileged_obs(obs_pkg)

                if step_i % int(replan_every) == 0:
                    vis_feat = feat_extractor.extract_pair(b_rgb, w_rgb, device)
                    z_cur_vis = feat_extractor.project_to_normalized_latent(vis_feat)
                    calibrator.observe_realized_latent(z_cur_vis, step_idx=step_i)

                    vp_raw = np.concatenate([vis_feat, prop], axis=0).astype(np.float32)
                    vp_norm = ((vp_raw[None, :] - vp_mean) / vp_std).astype(np.float32)
                    if use_force:
                        w_norm = ((w7[None, :] - w_mean) / w_std).astype(np.float32)
                        inp_np = np.concatenate([vp_norm, w_norm], axis=-1)
                    else:
                        inp_np = vp_norm

                    rel_chunk, _ = cowm_infer_action_chunk_15a(
                        pol,
                        torch.from_numpy(inp_np).to(device),
                        z_cur_vis=z_cur_vis,
                        qpos_7=prop[:7],
                        delta_scale_7=delta_scale,
                        act_low=act_low,
                        act_high=act_high,
                        mode=cowm_mode,
                        use_dexprism_res=use_dexprism_res,
                        num_candidates=int(cowm_k),
                        euler_steps=DEFAULT_FLOW_EULER_STEPS_15A,
                        calibrator=calibrator,
                        target_step=step_i + int(chunk_size),
                        generator=gen,
                    )
                    ensemble.push_relative_chunk(step_i, prop[:7], rel_chunk)

                act_cmd = ensemble.get_action(step_i)

                if use_admittance:
                    q7_cur, J_world = _compute_world_tcp_jacobian_non_privileged(env.env, pmodel, tcp_idx)
                    act_cmd, _ = adm_filter.filter_action(
                        act_cmd,
                        qpos_7=q7_cur,
                        jacobian_world_6x7=J_world,
                        noisy_w6=noisy_w6,
                        act_low=act_low,
                        act_high=act_high,
                        step_idx=step_i,
                    )

                obs, _, term, trunc, info = env.step(act_cmd)
                if _extract_bool_flag(info, "success"):
                    succ = 1
                    break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break

            outcomes.append(succ)
            peak_forces.append(round(pf, 3))
            lewm_cal_steps += int(calibrator.applied_steps)
            if use_admittance:
                adm_active_ratios.append(
                    round(float(adm_filter.active_steps) / float(max(1, adm_filter.total_steps)), 4)
                )
            print(f"[p15a_peg_eval] arm={arm_name} seed={s} succ={succ} peak_f={pf:.2f}N", flush=True)

        arm_entry: Dict[str, Any] = {
            "sr_wilson95": fmt_wilson_14a(outcomes),
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3) if peak_forces else 0.0,
            "median_peak_force_n": round(float(np.median(peak_forces)), 3) if peak_forces else 0.0,
            "peak_forces_n": peak_forces,
            "cowm_mode": cowm_mode,
            "uses_dexprism_res": bool(use_dexprism_res),
            "deploy_privileged_stripped": bool(pol.deploy_stripped),
            "lewm_online_cal_applied_steps": int(lewm_cal_steps),
        }
        if use_admittance:
            arm_entry["admittance_active_step_ratio_mean"] = (
                round(float(np.mean(adm_active_ratios)), 4) if adm_active_ratios else 0.0
            )
        results[arm_name] = arm_entry

    env.close()

    wilcoxon_ft_vs_base = exact_wilcoxon_15a(
        results["dexprism_cowm_ft_admittance"]["peak_forces_n"],
        results["vision_flow_base"]["peak_forces_n"],
    )
    wilcoxon_ft_vs_dpvis = exact_wilcoxon_15a(
        results["dexprism_cowm_ft_admittance"]["peak_forces_n"],
        results["dexprism_cowm_vision"]["peak_forces_n"],
    )

    return {
        "task": "PegInsertionSide-v1",
        "status": "OK",
        "rc": 0,
        "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
        "uses_mplib": False,
        "uses_toppra": False,
        "has_distinct_wrist_cam": has_distinct_wrist,
        "base_cam_key": base_cam_key,
        "wrist_cam_key": wrist_cam_key,
        "dual_view_spatial_dim": feat_extractor.out_dim,
        "spatial_grid_hw": list(DEFAULT_SPATIAL_GRID_15A),
        "chunk_size": int(chunk_size),
        "replan_every": int(replan_every),
        "flow_euler_steps": DEFAULT_FLOW_EULER_STEPS_15A,
        "cowm_selection_k": int(cowm_k),
        "n_epochs": int(n_epochs),
        "dexprism_config": {
            "lambda_align": DEXPRISM_LAMBDA_ALIGN_15A,
            "lambda_priv": DEXPRISM_LAMBDA_PRIV_15A,
            "lambda_res": DEXPRISM_LAMBDA_RES_15A,
            "deploy_privileged_removed": True,
        },
        "jacobian_fd_check": jacobian_fd_check,
        "physics_dr_applied": {
            "mass_applied": bool(dr_probe.get("mass_applied", False)),
            "friction_applied": bool(dr_probe.get("friction_applied", False)),
        },
        "control_mode": "pd_joint_pos",
        "demo_sr_train_only": round(demo_sr, 4),
        "demo_successes": demo_succ,
        "demo_attempts": demo_attempts,
        "demo_mean_peak_force_n": round(float(np.mean(demo_peak_forces)), 3) if demo_peak_forces else 0.0,
        "n_train_transitions": n_transitions,
        "train_seed_max": max(train_pool),
        "blind_seed_min": min(blind_seeds),
        "arms": results,
        "mcnemar_dpvis_vs_base": exact_mcnemar_14a(
            results["dexprism_cowm_vision"]["sr_wilson95"]["outcomes"],
            results["vision_flow_base"]["sr_wilson95"]["outcomes"],
        ),
        "mcnemar_ft_vs_base": exact_mcnemar_14a(
            results["dexprism_cowm_ft_admittance"]["sr_wilson95"]["outcomes"],
            results["vision_flow_base"]["sr_wilson95"]["outcomes"],
        ),
        "mcnemar_ft_vs_dpvis": exact_mcnemar_14a(
            results["dexprism_cowm_ft_admittance"]["sr_wilson95"]["outcomes"],
            results["dexprism_cowm_vision"]["sr_wilson95"]["outcomes"],
        ),
        "wilcoxon_peak_force_ft_vs_base": wilcoxon_ft_vs_base,
        "wilcoxon_peak_force_ft_vs_dpvis": wilcoxon_ft_vs_dpvis,
    }
