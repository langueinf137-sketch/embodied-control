#!/usr/bin/env python3
"""Phase 5A: Explicit Goal-Token Breakthrough on PickCube-v1 (3 Seeds x 3 Zero-Shot Domains, n=144 Pooled).

Directly tests the Phase 4 "Action-Invariant Tiny 3D Goal Bottleneck" root cause across 3 independent seeds
(`101, 202, 303`, `n=48/seed -> n=144 pooled` on untouched blind pool `8000..8047`) x 3 shared zero-shot domains
(`clean_id`, `visual_ood`, `partial_occlusion`, ZERO OOD/occlusion training augmentation):

  Arm 1 (`s1_standalone_19d`):
      22M Frozen DINOv2-Small (Apache-2.0) + S1DINOv2WorldModel (lambda_distill=0) + Equal-SNR (0.0800) Flow
      conditioned on `[z_t_std, proprio_16d, goal_pos(3)]` (19D state parity with Track 1 SmolVLA-450M).
  Arm 2 (`s1_distilled_19d`):
      100% isomorphic 22M S1DINOv2WorldModel (EXACT bit-identical init weights verified via `set_all_seeds`
      BEFORE instantiation, REM-P4-3; zero test-time 1.32B overhead!) distilled offline from verified read-only
      Phase 4B `V-JEPA2-S2-PickCube` (`1.32B` MIT `0b5e3c4b...` + adapter `686beb5a...`) + Equal-SNR 19D Flow.
  Arm 3 (`s1_distilled_visgoal_16d`):
      Uses the SAME distilled 22M S1 encoder + a lightweight Dense Spatial Visual Goal Locator `g_psi(I_t) -> R^3`
      (fused `224x224` GroupNorm CoordConv pyramid + frozen DINOv2 `16x16` patch tokens + SpatialSoftmax readout,
      trained strictly on clean train episodes `0..179`), feeding predicted `g_hat_vis(I_t)` into Equal-SNR Flow.
      STRICT ZERO `goal_pos` AT TEST TIME (structurally enforced by passing `goal_pos=None`!).

Enforces ALL Phase 3/4 hardened guardrails:
  - REM-P4-1: Dual latency output (`mean_step_latency_ms` amortized + `mean_replan_latency_ms` per replan).
  - REM-P4-2: Full 4-stage `funnel_stage_stats` exact McNemar & Fisher p-values via `phase4_eval_contract.py`.
  - REM-P4-3: `set_all_seeds` called BEFORE instantiating both `s1_standalone` & `s1_distilled` with hard
    `torch.equal` assertion across all 129 shared parameter tensors.
  - Zero modification to historical `jepa_v2/`, `jepa_v3_*`, `jepa_v4_*`, or `visual_ood.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow optional isolated `timm` for read-only 1.01B V-JEPA 2 ViT-g teacher extraction
PYDEPS_DIR = Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps")
if PYDEPS_DIR.is_dir() and str(PYDEPS_DIR) not in sys.path:
    sys.path.insert(0, str(PYDEPS_DIR))

from collect_pickcube_phase4 import PickCubeEnvWrapper
from flow_in_jepa_latent import SinusoidalTimeEmb, denorm_q01_q99_torch, norm_q01_q99
from lewm_model import get_lewm_git_sha
from maniskill_fork_jepa import ActionStandardScaler, compute_relative_actions
from phase4_eval_contract import (
    ACTION_DIM,
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
    ENV_ID,
    EVAL_DOMAINS,
    IMG_SIZE,
    PROPRIO_DIM,
    PickCubeFunnelTracker,
    aggregate_pickcube_episodes,
    apply_domain_perturbation,
    apply_domain_to_array,
    assert_no_blind_seed_leakage,
    compute_all_pairwise_stats,
    paired_stats_pickcube,
    sha256_file,
)
from pretrained_jepa_v3 import (
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    module_state_checksum,
)
from vjepa2_s2_s1_phase4b import (
    S1DemoWindowDataset,
    S1DINOv2WorldModel,
    S1ForkDataset,
    encode_images_dinov2_tokens,
    evaluate_3d_physical_probes,
    load_phase4_demos_h5,
    load_phase4_forks_h5,
    train_s1_world_model,
)

DEFAULT_DEMOS_H5 = Path("/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5")
DEFAULT_FORKS_H5 = Path("/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5")
DEFAULT_VJEPA2_CKPT = Path("/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt")
DEFAULT_S2_ADAPTER_CKPT = Path("/scratch/embodied/runs/jepa_v4_s2s1/s2_vjepa2_wm/latest/model.safetensors")

ARM_ORDER: Tuple[str, ...] = (
    "s1_standalone_19d",
    "s1_distilled_19d",
    "s1_distilled_visgoal_16d",
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dense Spatial Visual Goal Locator g_psi(I_t, dino_patches) -> R^3 (Arm 3)
# ---------------------------------------------------------------------------

class SpatialSoftmax2d(nn.Module):
    """Differentiable 2D Spatial Softmax with learnable sharpness returning expected (x, y) in [-1, 1]."""

    def __init__(self, height: int, width: int, init_scale: float = 3.0):
        super().__init__()
        self.height = height
        self.width = width
        self.logit_scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))
        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", xx.reshape(1, 1, height * width))
        self.register_buffer("grid_y", yy.reshape(1, 1, height * width))

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = feat.shape
        scale = self.logit_scale.clamp(0.5, 20.0)
        attn = F.softmax(feat.reshape(B, C, H * W) * scale, dim=-1)
        ex = (attn * self.grid_x).sum(dim=-1)
        ey = (attn * self.grid_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1), attn


class DenseVisualGoalLocator(nn.Module):
    """Lightweight dense spatial 3D goal-sphere locator fusing 224x224 CoordConv + frozen DINOv2 16x16 patches.

    Strictly uses GroupNorm/LayerNorm (zero BatchNorm running-stat shift under OOD/Occlusion!).
    Uses per-image standardized RGB + brightness-invariant RGB chromaticity (pure signal processing,
    zero OOD training augmentation) + CoordConv -> 28x28 SpatialSoftmax + DINOv2 16x16 SpatialSoftmax.
    """

    def __init__(self, dino_dim: int = 384, num_kp: int = 16):
        super().__init__()
        self.dino_dim = dino_dim
        self.num_kp = num_kp

        # High-res pixel branch: [x_norm(3), x_chroma(3), coord_xy(2)] = 8 ch -> 28x28 (8px cell matches 6-8px goal sphere)
        self.pix_conv = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=5, stride=2, padding=2),   # 112x112
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 56x56
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 28x28
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.pix_kp = nn.Conv2d(64, num_kp, kernel_size=1)
        self.pix_ss = SpatialSoftmax2d(28, 28, init_scale=3.0)

        # Frozen DINOv2 16x16 patch fusion branch (strong OOD illumination/contrast invariance)
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_dim + 2, 128, kernel_size=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.dino_kp = nn.Conv2d(64, num_kp, kernel_size=1)
        self.dino_ss = SpatialSoftmax2d(16, 16, init_scale=3.0)

        # Regress 3D goal_xyz from [pix_coords (32), dino_coords (32), pix_pool (64), dino_pool (64)] = 192
        self.head = nn.Sequential(
            nn.LayerNorm(num_kp * 4 + 128),
            nn.Linear(num_kp * 4 + 128, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        # Precomputed CoordConv grids for 224x224 and 16x16
        for sz, name in ((224, "coord_224"), (16, "coord_16")):
            ys = torch.linspace(-1.0, 1.0, sz)
            xs = torch.linspace(-1.0, 1.0, sz)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer(name, torch.stack([xx, yy], dim=0).unsqueeze(0))  # (1, 2, S, S)

    def forward(self, rgb_uint8: torch.Tensor, dino_tokens: torch.Tensor) -> torch.Tensor:
        """rgb_uint8: (B, 224, 224, 3) uint8/float; dino_tokens: (B, 257, C) -> (B, 3) metric goal_xyz."""
        x = rgb_uint8
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        x = x.float()
        if rgb_uint8.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        # Illumination-invariant per-image standardization + brightness-invariant RGB chromaticity (zero OOD aug!)
        x_norm = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-4)
        x_chroma = x / (x.sum(dim=1, keepdim=True) + 1e-3) - (1.0 / 3.0)
        B = x.shape[0]
        c224 = self.coord_224.expand(B, -1, -1, -1).to(dtype=x_norm.dtype)
        pf = self.pix_conv(torch.cat([x_norm, x_chroma, c224], dim=1))  # (B, 64, 28, 28)
        pkp_xy, pattn = self.pix_ss(self.pix_kp(pf))                    # (B, 32), (B, K, 784)
        p_pool = torch.bmm(pattn.mean(dim=1, keepdim=True), pf.flatten(2).transpose(1, 2)).squeeze(1)  # (B, 64)

        # DINOv2 spatial patch tokens 1..256 -> (B, C, 16, 16)
        patches = dino_tokens[:, 1:, :].float().transpose(1, 2).reshape(B, self.dino_dim, 16, 16)
        c16 = self.coord_16.expand(B, -1, -1, -1)
        df = self.dino_proj(torch.cat([patches, c16], dim=1))  # (B, 64, 16, 16)
        dkp_xy, dattn = self.dino_ss(self.dino_kp(df))         # (B, 32), (B, K, 256)
        d_pool = torch.bmm(dattn.mean(dim=1, keepdim=True), df.flatten(2).transpose(1, 2)).squeeze(1)  # (B, 64)

        feat = torch.cat([pkp_xy, dkp_xy, p_pool, d_pool], dim=-1)
        return self.head(feat)


def _r2_3d(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, List[float]]:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2s = [float(1.0 - sr / max(st, 1e-9)) for sr, st in zip(ss_res, ss_tot)]
    return float(np.mean(r2s)), [round(v, 4) for v in r2s]


def train_dense_visual_goal_locator(
    demo_base_px: np.ndarray,
    demo_dino_toks: torch.Tensor,
    demo_goal_xyz: np.ndarray,
    val_px_by_domain: Dict[str, np.ndarray],
    val_toks_by_domain: Dict[str, torch.Tensor],
    split_idx: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[DenseVisualGoalLocator, Dict[str, Any], np.ndarray]:
    """Train g_psi(I_t) strictly on clean train episodes (0..split_idx-1); evaluate zero-shot across 3 domains."""
    set_all_seeds(seed + 700)
    t0 = time.perf_counter()
    tr_px = demo_base_px[:split_idx]
    tr_tk = demo_dino_toks[:split_idx]
    tr_y = demo_goal_xyz[:split_idx].astype(np.float32)
    va_y = demo_goal_xyz[split_idx:].astype(np.float32)

    g_mean = tr_y.mean(axis=0).astype(np.float32)
    g_std = np.maximum(tr_y.std(axis=0).astype(np.float32), 1e-3)
    g_mean_t = torch.from_numpy(g_mean).to(device).view(1, 3)
    g_std_t = torch.from_numpy(g_std).to(device).view(1, 3)

    locator = DenseVisualGoalLocator(dino_dim=int(tr_tk.shape[-1]), num_kp=16).to(device)
    opt = torch.optim.AdamW(locator.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    n_tr = len(tr_px)
    rng = np.random.default_rng(seed + 701)
    best_val_mae = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(1, epochs + 1):
        locator.train()
        perm = rng.permutation(n_tr)
        for i in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[i : i + batch_size]
            px_b = torch.from_numpy(tr_px[idx]).to(device, non_blocking=True)
            tk_b = tr_tk[idx].to(device, non_blocking=True)
            y_b = torch.from_numpy(tr_y[idx]).to(device, non_blocking=True)
            y_norm = (y_b - g_mean_t) / g_std_t

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_norm = locator(px_b, tk_b)
                loss = F.smooth_l1_loss(pred_norm.float(), y_norm, beta=0.25)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(locator.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep in (1, 10, 20, 30, epochs) or ep >= epochs - 5:
            locator.eval()
            preds_va = []
            with torch.no_grad():
                for j in range(0, len(va_y), 64):
                    px_v = torch.from_numpy(val_px_by_domain["clean_id"][j : j + 64]).to(device)
                    tk_v = val_toks_by_domain["clean_id"][j : j + 64].to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        pn = locator(px_v, tk_v).float()
                    preds_va.append((pn * g_std_t + g_mean_t).cpu().numpy())
            p_va = np.concatenate(preds_va, axis=0)
            mae = float(np.mean(np.linalg.norm(p_va - va_y, axis=-1)))
            if mae < best_val_mae:
                best_val_mae = mae
                best_sd = {k: v.detach().cpu().clone() for k, v in locator.state_dict().items()}

    assert best_sd is not None
    locator.load_state_dict(best_sd)
    locator.eval()
    # Attach exact normalization buffers cleanly as attributes / saved metadata
    locator.register_buffer("goal_mean", torch.from_numpy(g_mean).view(1, 3).to(device))
    locator.register_buffer("goal_std", torch.from_numpy(g_std).view(1, 3).to(device))

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in locator.state_dict().items()}, str(ckpt_path))
    ckpt_sha = sha256_file(ckpt_path)

    # Evaluate honest 3-domain validation MAE (cm) & R^2 + collect train predictions for Arm 3 Flow
    def _predict_arr(px_arr: np.ndarray, tk_arr: torch.Tensor) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for j in range(0, len(px_arr), 64):
                px_b = torch.from_numpy(px_arr[j : j + 64]).to(device)
                tk_b = tk_arr[j : j + 64].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pn = locator(px_b, tk_b).float()
                outs.append((pn * locator.goal_std + locator.goal_mean).cpu().numpy())
        return np.concatenate(outs, axis=0)

    dom_metrics: Dict[str, Any] = {}
    for dom in EVAL_DOMAINS:
        pv = _predict_arr(val_px_by_domain[dom], val_toks_by_domain[dom])
        err_3d = np.linalg.norm(pv - va_y, axis=-1)
        r2_m, r2_d = _r2_3d(va_y, pv)
        dom_metrics[dom] = {
            "mae_3d_cm": round(float(np.mean(err_3d)) * 100.0, 3),
            "median_err_3d_cm": round(float(np.median(err_3d)) * 100.0, 3),
            "per_axis_mae_cm": [round(float(v) * 100.0, 3) for v in np.mean(np.abs(pv - va_y), axis=0)],
            "r2_mean": round(r2_m, 4),
            "r2_xyz": r2_d,
        }

    # Predict across all clean demo frames (train split used for Arm 3 Flow training)
    all_pred_clean = _predict_arr(demo_base_px, demo_dino_toks)
    tr_mae_cm = float(np.mean(np.linalg.norm(all_pred_clean[:split_idx] - tr_y, axis=-1))) * 100.0

    report = {
        "params": int(sum(p.numel() for p in locator.parameters())),
        "train_frames_only": int(split_idx),
        "val_frames": int(len(va_y)),
        "zero_blind_leakage": True,
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "train_mae_3d_cm": round(tr_mae_cm, 3),
        "val_by_domain": dom_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
    }
    print(
        f"[p5a:g_psi seed={seed}] Val 3D Goal MAE/R2 | "
        f"ID={dom_metrics['clean_id']['mae_3d_cm']:.2f}cm (R2={dom_metrics['clean_id']['r2_mean']:.3f}) | "
        f"OOD={dom_metrics['visual_ood']['mae_3d_cm']:.2f}cm (R2={dom_metrics['visual_ood']['r2_mean']:.3f}) | "
        f"OCC={dom_metrics['partial_occlusion']['mae_3d_cm']:.2f}cm (R2={dom_metrics['partial_occlusion']['r2_mean']:.3f})",
        flush=True,
    )
    return locator, report, all_pred_clean


# ---------------------------------------------------------------------------
# Causal Proprio-Gated Relative Goal Feature (100% Pure 19D, Zero Privileged Info)
# ---------------------------------------------------------------------------

FINGER_HOLD_MIN_M = 0.008
FINGER_HOLD_MAX_M = 0.032


def compute_causal_goal_feature_np(proprio_16d: np.ndarray, goal_xyz: np.ndarray) -> np.ndarray:
    """Compute 4D causal proprio-gated relative goal feature `[(goal_xyz - tcp_xyz) * gate, gate]`.

    Strictly uses ONLY Panda finger joints `qpos[7:9]` and `tcp_xyz = proprio_16d[9:12]` (100% pure 19D
    state `[qpos(9), tcp_pose(7), goal_pos(3)]`, ZERO privileged `is_grasped` or `cube_pos`):
      - Pre-grasp open (`fw ~ 0.040m`) or empty-closed (`fw ~ 0.000m`) -> `gate = 0.0`, `delta_goal = 0`
        (mathematically prevents static Episode-ID `goal_pos -> cube_pos` memorization during Reach/Grasp!).
      - Holding 4cm cube (`0.008m < fw < 0.032m`, `fw ~ 0.0183m`) -> `gate = 1.0`, `delta_goal = goal - tcp`.
    """
    fw = 0.5 * (proprio_16d[..., 7] + proprio_16d[..., 8])
    gate = ((fw > FINGER_HOLD_MIN_M) & (fw < FINGER_HOLD_MAX_M)).astype(np.float32)[..., None]
    tcp_xyz = proprio_16d[..., 9:12]
    delta_goal = (goal_xyz - tcp_xyz) * gate
    return np.concatenate([delta_goal, gate], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Explicit Goal-Token Equal-SNR (0.0800) Flow Policy (19D Parity with SmolVLA)
# ---------------------------------------------------------------------------

class GoalTokenFlowPolicy(nn.Module):
    """Equal-SNR Rectified Flow policy conditioned on `(z_t_std [192], proprio_16d_norm [16], causal_goal_4d [4])`."""

    def __init__(
        self,
        latent_dim: int = 192,
        proprio_dim: int = PROPRIO_DIM,
        goal_dim: int = 4,
        chunk_size: int = 8,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 512,
        time_dim: int = 64,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.proprio_dim = proprio_dim
        self.goal_dim = goal_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.flat_act_dim = chunk_size * action_dim

        self.time_emb = SinusoidalTimeEmb(time_dim)
        # Compact 32-dim Causal Goal-Token projection (avoids Episode-ID over-parameterization)
        self.goal_embed = nn.Sequential(
            nn.Linear(goal_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.cond_net = nn.Sequential(
            nn.LayerNorm(latent_dim + proprio_dim + 32),
            nn.Linear(latent_dim + proprio_dim + 32, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.in_proj = nn.Linear(self.flat_act_dim + time_dim + hidden_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(0.05),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(4)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, self.flat_act_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        zt: torch.Tensor,
        pn: torch.Tensor,
        gn: torch.Tensor,
    ) -> torch.Tensor:
        ge = self.goal_embed(gn)
        c = self.cond_net(torch.cat([zt, pn, ge], dim=-1))
        te = self.time_emb(t)
        h = F.gelu(self.in_proj(torch.cat([x_t.reshape(x_t.shape[0], -1), te, c], dim=-1)))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_head(self.out_norm(h)).reshape(-1, self.chunk_size, self.action_dim)

    @torch.no_grad()
    def sample_chunks(
        self,
        zt: torch.Tensor,   # (1, D)
        pn: torch.Tensor,   # (1, 16)
        gn: torch.Tensor,   # (1, 3)
        num_samples: int = 1,
        ode_steps: int = 8,
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        zt_e = zt.expand(num_samples, -1)
        pn_e = pn.expand(num_samples, -1)
        gn_e = gn.expand(num_samples, -1)
        x = torch.randn((num_samples, self.chunk_size, self.action_dim), device=zt.device, dtype=torch.float32, generator=generator) * noise_scale
        dt = 1.0 / float(ode_steps)
        for s in range(ode_steps):
            tv = torch.full((num_samples,), (s + 0.5) * dt, device=zt.device, dtype=torch.float32)
            x = x + dt * self.forward(x, tv, zt_e, pn_e, gn_e)
        return x


def build_goal_token_flow_data(
    z_frames: np.ndarray,
    proprio_16d: np.ndarray,
    goal_tokens: np.ndarray,
    actions: np.ndarray,
    qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    chunk_size: int = 8,
    train_frac: float = 0.90,
) -> Dict[str, Any]:
    num_ep = len(ep_starts)
    n_tr_ep = int(num_ep * train_frac)
    causal_goal_4d = compute_causal_goal_feature_np(proprio_16d, goal_tokens)

    def _split(ep_range: range):
        zts, ps, gs, chs = [], [], [], []
        for ep in ep_range:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for lt in range(L):
                idx = s0 + lt
                qt = qpos[idx]
                ch = np.empty((chunk_size, ACTION_DIM), dtype=np.float32)
                for k in range(chunk_size):
                    ik = s0 + min(L - 1, lt + k)
                    ak = actions[ik].copy()
                    ak[:7] = ak[:7] - qt[:7]
                    ch[k] = ak
                zts.append(z_frames[idx])
                ps.append(proprio_16d[idx])
                gs.append(causal_goal_4d[idx])
                chs.append(ch)
        return (
            np.stack(zts).astype(np.float32),
            np.stack(ps).astype(np.float32),
            np.stack(gs).astype(np.float32),
            np.stack(chs).astype(np.float32),
        )

    tr_z, tr_p, tr_g, tr_ch = _split(range(0, n_tr_ep))
    va_z, va_p, va_g, va_ch = _split(range(n_tr_ep, num_ep))

    z_mean = tr_z.mean(0).astype(np.float32)
    z_std_raw = tr_z.std(0).astype(np.float32)
    z_std = np.where(z_std_raw < 1e-4, 1.0, z_std_raw).astype(np.float32)

    p_mean = tr_p.mean(0).astype(np.float32)
    p_std = np.where(tr_p.std(0) < 1e-4, 1.0, tr_p.std(0)).astype(np.float32)

    # Zero-centered scaling on active gated delta_goal so ungated (gate==0) remains EXACT 0.0!
    g_mean = np.zeros(4, dtype=np.float32)
    g_std = np.ones(4, dtype=np.float32)
    active_m = tr_g[:, 3] > 0.5
    if np.any(active_m):
        g_std[:3] = np.maximum(tr_g[active_m, :3].std(axis=0).astype(np.float32), 1e-3)

    flat_tr = tr_ch.reshape(len(tr_ch), -1)
    q01 = np.percentile(flat_tr, 1, axis=0).astype(np.float32)
    q99 = np.percentile(flat_tr, 99, axis=0).astype(np.float32)
    zspan = (q99 - q01) < 1e-4
    q01 = np.where(zspan, -1.0, q01).astype(np.float32)
    q99 = np.where(zspan, 1.0, q99).astype(np.float32)

    return {
        "tr_z": tr_z, "tr_p": tr_p, "tr_g": tr_g, "tr_ch": tr_ch,
        "va_z": va_z, "va_p": va_p, "va_g": va_g, "va_ch": va_ch,
        "z_mean": z_mean, "z_std": z_std, "raw_z_mean_dim_std": float(np.mean(z_std_raw)),
        "p_mean": p_mean, "p_std": p_std,
        "g_mean": g_mean, "g_std": g_std,
        "q01": q01, "q99": q99,
    }


def train_goal_token_equal_snr_flow(
    data: Dict[str, Any],
    chunk_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    latent_noise_std: float,
    goal_noise_std: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[GoalTokenFlowPolicy, Dict[str, Any]]:
    """Train Equal-SNR (`post_std == 1.0000`, `SNR == 0.0800`) GoalTokenFlowPolicy strictly on clean training demos."""
    set_all_seeds(seed + 300)
    tr_zn = (data["tr_z"] - data["z_mean"]) / data["z_std"]
    va_zn = (data["va_z"] - data["z_mean"]) / data["z_std"]
    post_std = float(np.mean(tr_zn.std(axis=0)))
    assert abs(post_std - 1.0) < 0.02, f"Equal-SNR drift: post_std={post_std}"

    tr_pn = (data["tr_p"] - data["p_mean"]) / data["p_std"]
    va_pn = (data["va_p"] - data["p_mean"]) / data["p_std"]
    tr_gn = (data["tr_g"] - data["g_mean"]) / data["g_std"]
    va_gn = (data["va_g"] - data["g_mean"]) / data["g_std"]

    tr_y = norm_q01_q99(data["tr_ch"].reshape(len(data["tr_ch"]), -1), data["q01"], data["q99"]).reshape(-1, chunk_size, ACTION_DIM)
    va_y = norm_q01_q99(data["va_ch"].reshape(len(data["va_ch"]), -1), data["q01"], data["q99"]).reshape(-1, chunk_size, ACTION_DIM)

    tr_ds = TensorDataset(torch.from_numpy(tr_zn), torch.from_numpy(tr_pn), torch.from_numpy(tr_gn), torch.from_numpy(tr_y))
    va_ds = TensorDataset(torch.from_numpy(va_zn), torch.from_numpy(va_pn), torch.from_numpy(va_gn), torch.from_numpy(va_y))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    pol = GoalTokenFlowPolicy(latent_dim=tr_zn.shape[1], proprio_dim=PROPRIO_DIM, goal_dim=int(tr_gn.shape[1]), chunk_size=chunk_size).to(device)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_l1 = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    final_mse = 0.0

    for ep in range(1, epochs + 1):
        pol.train()
        ls = []
        for zb, pb, gb, y1 in tr_loader:
            zb, pb, gb, y1 = zb.to(device), pb.to(device), gb.to(device), y1.to(device)
            if latent_noise_std > 0.0:
                zb = zb + torch.randn_like(zb) * latent_noise_std
            if goal_noise_std > 0.0:
                # Apply mild noise strictly to active gated delta_goal channels (pre-grasp stays exact 0!)
                act_m = (gb[:, 3:4] > 0.5).float()
                noise_g = torch.cat([torch.randn_like(gb[:, :3]) * goal_noise_std * act_m, torch.zeros_like(act_m)], dim=-1)
                gb = gb + noise_g
            y0 = torch.randn_like(y1)
            t = torch.rand((y1.shape[0],), device=device)
            xt = (1.0 - t.view(-1, 1, 1)) * y0 + t.view(-1, 1, 1) * y1
            opt.zero_grad(set_to_none=True)
            vp = pol(xt, t, zb, pb, gb)
            loss = (vp - (y1 - y0)).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            ls.append(float(loss.item()))
        sched.step()
        final_mse = float(np.mean(ls))

        if ep in (1, 40, 80, 120, epochs) or (ep >= epochs - 20 and ep % 5 == 0):
            pol.eval()
            errs = []
            with torch.no_grad():
                gv = torch.Generator(device=device).manual_seed(seed + 888)
                for zb, pb, gb, y1 in va_loader:
                    zb, pb, gb, y1 = zb.to(device), pb.to(device), gb.to(device), y1.to(device)
                    x = torch.randn(y1.shape, device=device, generator=gv)
                    dt = 1.0 / 8.0
                    for k in range(8):
                        tv = torch.full((y1.shape[0],), (k + 0.5) * dt, device=device)
                        x = x + dt * pol(x, tv, zb, pb, gb)
                    errs.append(float((x - y1).abs().mean().item()))
            vl1 = float(np.mean(errs))
            if vl1 < best_l1:
                best_l1 = vl1
                best_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}

    assert best_sd is not None
    pol.load_state_dict(best_sd)
    pol.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save({k: v.contiguous() for k, v in best_sd.items()}, str(ckpt_path))
    ckpt_sha = sha256_file(ckpt_path)

    return pol, {
        "policy_params": int(sum(p.numel() for p in pol.parameters())),
        "chunk_size": int(chunk_size),
        "epochs": int(epochs),
        "latent_noise_std": float(latent_noise_std),
        "goal_noise_std": float(goal_noise_std),
        "equal_snr_standardized_before_noise": True,
        "raw_z_mean_dim_std": round(float(data["raw_z_mean_dim_std"]), 6),
        "post_norm_z_mean_dim_std": round(post_std, 6),
        "effective_relative_noise_snr": round(float(latent_noise_std) / max(post_std, 1e-6), 6),
        "final_train_flow_mse": round(final_mse, 6),
        "best_val_ode_l1": round(best_l1, 6),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
    }


# ---------------------------------------------------------------------------
# Closed-Loop Blind Eval (Strict Zero goal_pos Enforcement for Arm 3 + REM-P4-1 Dual Latency)
# ---------------------------------------------------------------------------

@torch.no_grad()
def infer_action_chunk_no_leak(
    dino_backbone: FrozenPretrainedBackbone,
    s1_wm: S1DINOv2WorldModel,
    flow_pol: GoalTokenFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    base_rgb: np.ndarray,
    proprio_16d: np.ndarray,
    qpos_arm: np.ndarray,
    low_t: torch.Tensor,
    high_t: torch.Tensor,
    *,
    planner_goal_pos: Optional[np.ndarray],
    visual_goal_locator: Optional[DenseVisualGoalLocator],
    prev_vis_goal_ema: Optional[torch.Tensor],
    ode_steps: int,
    generator: torch.Generator,
    device: torch.device,
) -> Tuple[np.ndarray, Optional[torch.Tensor]]:
    """Structurally separates 19D planner goal (Arm 1/2) vs 16D pure-vision goal (Arm 3: planner_goal_pos MUST be None!)."""
    if visual_goal_locator is not None:
        assert planner_goal_pos is None, "CRITICAL LEAKAGE: Arm 3 pure-vision mode must NEVER receive planner_goal_pos!"
    else:
        assert planner_goal_pos is not None, "Arm 1/2 19D mode requires planner_goal_pos!"

    bt = torch.from_numpy(base_rgb).to(device).unsqueeze(0)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        toks = dino_backbone.extract_tokens(bt)                    # (1, 257, 384)
        z_raw = s1_wm.encode_tokens(toks).float()                  # (1, 192)
        if visual_goal_locator is not None:
            g_pred_norm = visual_goal_locator(bt, toks).float()
            g_pred_m = g_pred_norm * visual_goal_locator.goal_std + visual_goal_locator.goal_mean
            # Causal online EMA smoothing across live frames 0..t (zero future leakage, zero privileged coords)
            g_ema = g_pred_m if prev_vis_goal_ema is None else (0.70 * prev_vis_goal_ema + 0.30 * g_pred_m)
            g_t = g_ema
        else:
            g_ema = None
            g_t = torch.from_numpy(planner_goal_pos.astype(np.float32)).to(device).view(1, 3)

    z_std = (z_raw - norm_t["z_mean"]) / norm_t["z_std"]
    p_raw = torch.from_numpy(proprio_16d).to(device).unsqueeze(0)
    p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]
    # Pure 19D causal proprio-gated relative goal feature [(goal - tcp) * gate(qpos[7:9]), gate]
    fw = 0.5 * (p_raw[:, 7:8] + p_raw[:, 8:9])
    g_gate = ((fw > FINGER_HOLD_MIN_M) & (fw < FINGER_HOLD_MAX_M)).float()
    delta_g = (g_t - p_raw[:, 9:12]) * g_gate
    cg_t = torch.cat([delta_g, g_gate], dim=-1)
    g_std = (cg_t - norm_t["g_mean"]) / norm_t["g_std"]

    cand_norm = flow_pol.sample_chunks(z_std, p_std, g_std, num_samples=1, ode_steps=ode_steps, noise_scale=1.0, generator=generator)
    cand_rel = denorm_q01_q99_torch(cand_norm, norm_t["q01"], norm_t["q99"])
    q_arm = torch.from_numpy(qpos_arm).to(device).view(1, 1, 7)
    cand_abs = cand_rel.clone()
    cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_arm
    chunk = torch.clamp(cand_abs, low_t, high_t)[0].detach().cpu().numpy()
    return chunk, g_ema


@torch.no_grad()
def evaluate_p5a_arm_domain(
    arm_name: str,
    domain: str,
    seed_id: int,
    wrapper: PickCubeEnvWrapper,
    dino_backbone: FrozenPretrainedBackbone,
    s1_wm: S1DINOv2WorldModel,
    flow_pol: GoalTokenFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    visual_goal_locator: Optional[DenseVisualGoalLocator],
    test_seeds: List[int],
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    s1_wm.eval()
    flow_pol.eval()
    if visual_goal_locator is not None:
        visual_goal_locator.eval()
    low_t = torch.from_numpy(wrapper.act_low).to(device).view(1, 1, ACTION_DIM)
    high_t = torch.from_numpy(wrapper.act_high).to(device).view(1, 1, ACTION_DIM)
    use_vis_goal = visual_goal_locator is not None

    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    vis_goal_errs_cm: List[float] = []
    torch.cuda.reset_peak_memory_stats(device)

    for ep_seed in test_seeds:
        st = wrapper.reset(seed=ep_seed)
        funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        gen = torch.Generator(device=device).manual_seed(95000 + seed_id * 100 + ep_seed)
        cur_chunk: Optional[np.ndarray] = None
        vis_ema: Optional[torch.Tensor] = None
        cursor = 0
        steps_taken = 0

        for step in range(max_macro_steps):
            if cur_chunk is None or cursor >= replan_every:
                b_rgb = apply_domain_perturbation(st["base_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="base_camera")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                cur_chunk, vis_ema = infer_action_chunk_no_leak(
                    dino_backbone=dino_backbone,
                    s1_wm=s1_wm,
                    flow_pol=flow_pol,
                    norm_t=norm_t,
                    base_rgb=b_rgb,
                    proprio_16d=st["proprio_16d"],
                    qpos_arm=st["qpos"][:7],
                    low_t=low_t,
                    high_t=high_t,
                    planner_goal_pos=None if use_vis_goal else st["goal_pos"],
                    visual_goal_locator=visual_goal_locator,
                    prev_vis_goal_ema=vis_ema,
                    ode_steps=ode_steps,
                    generator=gen,
                    device=device,
                )
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(dt_ms)
                all_step_lats_ms.append(dt_ms)
                if use_vis_goal and vis_ema is not None:
                    g_hat = vis_ema[0].detach().cpu().numpy()
                    vis_goal_errs_cm.append(float(np.linalg.norm(g_hat - st["goal_pos"])) * 100.0)
                cursor = 0
            else:
                all_step_lats_ms.append(0.0)

            act = cur_chunk[min(cursor, len(cur_chunk) - 1)]
            cursor += 1
            st = wrapper.step_action(act, repeat=ACTION_REPEAT)
            steps_taken += 1
            funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if st["is_success"]:
                break

        row = funnel.summarize(seed=ep_seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken)
        row["train_seed"] = int(seed_id)
        ep_rows.append(row)

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    agg = aggregate_pickcube_episodes(f"{arm_name}__s{seed_id}__{domain}", domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    agg["replan_every"] = int(replan_every)
    agg["arm"] = arm_name
    agg["train_seed"] = int(seed_id)
    agg["zero_goal_pos_at_test"] = bool(use_vis_goal)
    if vis_goal_errs_cm:
        agg["online_vis_goal_ema_mae_cm"] = round(float(np.mean(vis_goal_errs_cm)), 3)
    return agg


def compute_pooled_3seed_summary(
    per_seed_eval: Dict[str, Dict[str, Dict[str, Any]]],
    train_seeds: Sequence[int],
) -> Dict[str, Any]:
    """Pool all 3 seeds (n=144 per domain) with exact paired McNemar/Fisher/t/Wilcoxon & 4-stage funnel stats."""
    pooled_by_domain: Dict[str, Any] = {}
    for dom in EVAL_DOMAINS:
        pooled_arm_res: Dict[str, Dict[str, Any]] = {}
        per_seed_srs: Dict[str, List[float]] = {a: [] for a in ARM_ORDER}
        for arm in ARM_ORDER:
            eps_all: List[Dict[str, Any]] = []
            step_lats, rep_lats = [], []
            for s in train_seeds:
                rec = per_seed_eval[str(s)][dom][arm]
                per_seed_srs[arm].append(float(rec["success_rate"]))
                step_lats.append(float(rec["mean_step_latency_ms"]))
                rep_lats.append(float(rec["mean_replan_latency_ms"]))
                for e in rec["episodes"]:
                    # Unique deterministic pair key across (train_seed, blind_ep_seed)
                    e2 = dict(e)
                    e2["seed"] = int(s) * 100000 + int(e["seed"])
                    eps_all.append(e2)
            agg = aggregate_pickcube_episodes(f"{arm}__pooled_{dom}", dom, eps_all, step_lats, 0.0)
            agg["mean_step_latency_ms"] = round(float(np.mean(step_lats)), 3)
            agg["mean_replan_latency_ms"] = round(float(np.mean(rep_lats)), 3)
            agg["per_seed_sr_pct"] = [round(v * 100.0, 2) for v in per_seed_srs[arm]]
            agg["sr_mean_pct"] = round(float(np.mean(per_seed_srs[arm])) * 100.0, 2)
            agg["sr_std_pct"] = round(float(np.std(per_seed_srs[arm], ddof=0)) * 100.0, 2)
            pooled_arm_res[arm] = agg
        pooled_by_domain[dom] = {
            "arms": pooled_arm_res,
            "paired_stats_n144": compute_all_pairwise_stats(pooled_arm_res, ARM_ORDER),
        }
    return pooled_by_domain


# ---------------------------------------------------------------------------
# Read-Only Phase 4B V-JEPA2-S2-PickCube Teacher Extraction (Zero Retraining!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_readonly_s2_teacher_latents(
    demos_base_px: np.ndarray,
    forks_ctx_px: np.ndarray,
    forks_f1_px: np.ndarray,
    forks_f2_px: np.ndarray,
    tr_fork_mask: np.ndarray,
    vjepa2_ckpt: Path,
    s2_adapter_ckpt: Path,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Extract immutable Phase 4B V-JEPA2-S2-PickCube teacher latents strictly read-only."""
    from vjepa2_ac_phase3b import (
        VJEPA2AdaptedWorldModel,
        encode_images_vjepa2,
        encoder_bf16_checksum,
        load_real_vjepa2_ac,
    )

    t0 = time.perf_counter()
    vjepa_sha_file = sha256_file(vjepa2_ckpt)
    adapter_sha_before = sha256_file(s2_adapter_ckpt)

    vjepa_enc, _droid_pred, _vjepa_meta = load_real_vjepa2_ac(vjepa2_ckpt, device)
    enc_sha_before = encoder_bf16_checksum(vjepa_enc)

    s2_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_sd = safetensors_load(str(s2_adapter_ckpt))
    s2_wm.load_state_dict(s2_sd, strict=True)
    s2_wm.eval()
    for p in s2_wm.parameters():
        p.requires_grad_(False)

    def _encode_s2_from_rgb(rgb_arr: np.ndarray) -> np.ndarray:
        grid = encode_images_vjepa2(vjepa_enc, rgb_arr, device, batch_size=16, pool_grid=4)["grid"]
        zs = []
        for i in range(0, len(grid), 256):
            zs.append(s2_wm.encode_grid(torch.from_numpy(grid[i : i + 256]).to(device).float()).cpu().numpy())
        return np.concatenate(zs, axis=0)

    z_s2_demo = _encode_s2_from_rgb(demos_base_px)
    tr_idx = np.where(tr_fork_mask)[0]
    N_tr, H = len(tr_idx), forks_ctx_px.shape[1]
    z_s2_f_ctx = np.stack([_encode_s2_from_rgb(forks_ctx_px[tr_idx, t]) for t in range(H)], axis=1)
    z_s2_f1 = _encode_s2_from_rgb(forks_f1_px[tr_idx])
    z_s2_f2 = _encode_s2_from_rgb(forks_f2_px[tr_idx])

    assert encoder_bf16_checksum(vjepa_enc) == enc_sha_before, "CRITICAL: Frozen 1.01B V-JEPA 2 mutated!"
    assert sha256_file(s2_adapter_ckpt) == adapter_sha_before, "CRITICAL: Read-only S2 adapter mutated!"

    del vjepa_enc, _droid_pred, s2_wm
    torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    print(
        f"[p5a:teacher] Extracted read-only Phase 4B V-JEPA2-S2 teacher latents in {elapsed:.1f}s "
        f"(demo={z_s2_demo.shape}, tr_forks={N_tr}, adapter_sha={adapter_sha_before[:12]})",
        flush=True,
    )
    return z_s2_demo, z_s2_f_ctx, z_s2_f1, z_s2_f2, {
        "vjepa2_ckpt_path": str(vjepa2_ckpt),
        "vjepa2_ckpt_sha256": vjepa_sha_file,
        "vjepa2_encoder_frozen_sha256": enc_sha_before,
        "s2_adapter_ckpt_path": str(s2_adapter_ckpt),
        "s2_adapter_ckpt_sha256": adapter_sha_before,
        "readonly_immutable_verified": True,
        "extract_seconds": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5A: Explicit Goal-Token 3-Seed PickCube-v1 Suite")
    ap.add_argument("--demos-h5", type=Path, default=DEFAULT_DEMOS_H5)
    ap.add_argument("--forks-h5", type=Path, default=DEFAULT_FORKS_H5)
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--vjepa2-ckpt", type=Path, default=DEFAULT_VJEPA2_CKPT)
    ap.add_argument("--s2-adapter-ckpt", type=Path, default=DEFAULT_S2_ADAPTER_CKPT)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v5_goal_3seed"))
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--s1-epochs", type=int, default=35)
    ap.add_argument("--visgoal-epochs", type=int, default=45)
    ap.add_argument("--flow-epochs", type=int, default=180)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--latent-noise-std", type=float, default=0.08)
    ap.add_argument("--max-macro-steps", type=int, default=70)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load verified shared PickCube-v1 HDF5 datasets (strict zero blind leakage!)
    demos = load_phase4_demos_h5(args.demos_h5)
    demo_base_px = demos["base_rgb"]
    demo_acts = demos["actions"]
    demo_qpos = demos["qpos"]
    demo_prop16 = demos["proprio_16d"]
    demo_phys9 = demos["phys_9d"]
    ep_starts = demos["ep_starts"]
    ep_lengths = demos["ep_lengths"]
    ep_seeds = demos["ep_seeds"]
    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
    demo_goal_xyz = demo_phys9[:, 6:9].astype(np.float32)

    forks = load_phase4_forks_h5(args.forks_h5)
    f_ctx_px = forks["ctx_px"]
    f_f1_px = forks["fut1_px"]
    f_f2_px = forks["fut2_px"]
    f_ctx_qpos = forks["ctx_qpos"]
    f_ctx_acts = forks["ctx_acts"]
    f_a1 = forks["act1"]
    f_a2 = forks["act2"]
    f_ep_ids = forks["ep_ids"]
    f_seeds = forks["ep_seeds"]
    assert_no_blind_seed_leakage(f_seeds, enforce_train_range=True)

    num_ep = len(ep_starts)
    n_tr_ep = int(num_ep * 0.90)
    split_idx = int(ep_starts[n_tr_ep])

    uniq_f_eps = np.unique(f_ep_ids)
    tr_f_ep_set = set(uniq_f_eps[: int(len(uniq_f_eps) * 0.78)].tolist())
    tr_f_mask = np.array([e in tr_f_ep_set for e in f_ep_ids], dtype=bool)
    tr_f_idx = np.where(tr_f_mask)[0]

    # Relative action scaling strictly on training split
    demo_rel = compute_relative_actions(demo_acts, demo_qpos)
    f_ctx_rel = compute_relative_actions(f_ctx_acts, f_ctx_qpos[:, :-1, :])
    f_a1_rel = compute_relative_actions(f_a1, f_ctx_qpos[:, -1, :])
    f_a2_rel = compute_relative_actions(f_a2, f_ctx_qpos[:, -1, :])
    scaler = ActionStandardScaler.fit(
        np.concatenate([demo_rel[:split_idx], f_ctx_rel[tr_f_mask].reshape(-1, 8), f_a1_rel[tr_f_mask], f_a2_rel[tr_f_mask]], axis=0)
    )
    demo_rel_norm = scaler.transform(demo_rel)
    f_ctx_norm = scaler.transform(f_ctx_rel)
    f_a1_norm = scaler.transform(f_a1_rel)
    f_a2_norm = scaler.transform(f_a2_rel)

    # 2. Extract read-only Phase 4B V-JEPA2-S2 teacher latents ONCE (zero retraining!)
    z_s2_demo, z_s2_f_ctx_tr, z_s2_f1_tr, z_s2_f2_tr, teacher_audit = extract_readonly_s2_teacher_latents(
        demo_base_px, f_ctx_px, f_f1_px, f_f2_px, tr_f_mask, args.vjepa2_ckpt, args.s2_adapter_ckpt, device
    )
    # Build full-length fork teacher arrays indexed by tr_f_idx for S1ForkDataset compatibility
    N_f, H_f = f_ctx_px.shape[0], f_ctx_px.shape[1]
    z_s2_f_ctx_full = np.zeros((N_f, H_f, 192), dtype=np.float32)
    z_s2_f1_full = np.zeros((N_f, 192), dtype=np.float32)
    z_s2_f2_full = np.zeros((N_f, 192), dtype=np.float32)
    z_s2_f_ctx_full[tr_f_idx] = z_s2_f_ctx_tr
    z_s2_f1_full[tr_f_idx] = z_s2_f1_tr
    z_s2_f2_full[tr_f_idx] = z_s2_f2_tr

    # 3. Pre-extract frozen DINOv2-Small tokens ONCE (100% clean train + 3-domain val for honest probes & g_psi!)
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_bb)
    dino_demo_np = encode_images_dinov2_tokens(dino_bb, demo_base_px, device, batch_size=64)  # fp16 numpy (T, 257, 384)
    dino_demo_clean = torch.from_numpy(dino_demo_np)
    dino_f_ctx_tr = encode_images_dinov2_tokens(
        dino_bb, f_ctx_px[tr_f_idx].reshape(len(tr_f_idx) * H_f, IMG_SIZE, IMG_SIZE, 3), device, batch_size=64
    ).reshape(len(tr_f_idx), H_f, -1, dino_bb.token_dim)
    dino_f1_tr = encode_images_dinov2_tokens(dino_bb, f_f1_px[tr_f_idx], device, batch_size=64)
    dino_f2_tr = encode_images_dinov2_tokens(dino_bb, f_f2_px[tr_f_idx], device, batch_size=64)

    # Full-index placeholder arrays for S1ForkDataset
    dino_f_ctx_full = np.zeros((N_f, H_f, dino_f1_tr.shape[1], dino_bb.token_dim), dtype=np.float16)
    dino_f1_full = np.zeros((N_f, dino_f1_tr.shape[1], dino_bb.token_dim), dtype=np.float16)
    dino_f2_full = np.zeros((N_f, dino_f1_tr.shape[1], dino_bb.token_dim), dtype=np.float16)
    dino_f_ctx_full[tr_f_idx] = dino_f_ctx_tr
    dino_f1_full[tr_f_idx] = dino_f1_tr
    dino_f2_full[tr_f_idx] = dino_f2_tr

    # Deterministic 3-domain held-out val demo frames (ep 180..199)
    va_demo_ep_ids = np.zeros((len(demo_base_px) - split_idx,), dtype=np.int32)
    for ep in range(n_tr_ep, num_ep):
        s0 = int(ep_starts[ep]) - split_idx
        va_demo_ep_ids[s0 : s0 + int(ep_lengths[ep])] = ep
    val_px_by_dom = {
        dom: apply_domain_to_array(demo_base_px[split_idx:], dom, va_demo_ep_ids, camera="base_camera")
        for dom in EVAL_DOMAINS
    }
    val_toks_by_dom = {
        "clean_id": dino_demo_clean[split_idx:],
        "visual_ood": torch.from_numpy(encode_images_dinov2_tokens(dino_bb, val_px_by_dom["visual_ood"], device, batch_size=64)),
        "partial_occlusion": torch.from_numpy(encode_images_dinov2_tokens(dino_bb, val_px_by_dom["partial_occlusion"], device, batch_size=64)),
    }

    # Build shared WM datasets (numpy views for S1DemoWindowDataset / S1ForkDataset)
    s1_std_demo_ds = S1DemoWindowDataset(dino_demo_np, demo_rel_norm, ep_starts, ep_lengths, range(0, n_tr_ep), win_len=7, s2_teacher_z=None)
    s1_std_fork_ds = S1ForkDataset(dino_f_ctx_full, dino_f1_full, dino_f2_full, f_ctx_norm, f_a1_norm, f_a2_norm, tr_f_idx)
    s1_dist_demo_ds = S1DemoWindowDataset(dino_demo_np, demo_rel_norm, ep_starts, ep_lengths, range(0, n_tr_ep), win_len=7, s2_teacher_z=z_s2_demo)
    s1_dist_fork_ds = S1ForkDataset(dino_f_ctx_full, dino_f1_full, dino_f2_full, f_ctx_norm, f_a1_norm, f_a2_norm, tr_f_idx, z_s2_f_ctx_full, z_s2_f1_full, z_s2_f2_full)

    # 4. Run 3 independent random seeds (`101 / 202 / 303`)
    test_seeds = list(BLIND_EVAL_SEEDS)
    wrapper = PickCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=(args.max_macro_steps + 10) * ACTION_REPEAT)
    per_seed_meta: Dict[str, Any] = {}
    per_seed_eval: Dict[str, Dict[str, Dict[str, Any]]] = {}

    try:
        for tseed in args.train_seeds:
            s_key = str(tseed)
            s_dir = args.out_dir / f"seed_{tseed}"
            s_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n==================== PHASE 5A SEED {tseed} ====================", flush=True)

            # Strict REM-P4-3: set_all_seeds BEFORE instantiating BOTH models & verify 129 shared tensors identical!
            set_all_seeds(tseed)
            wm_std = S1DINOv2WorldModel(token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False).to(device)
            init_std_sd = {k: v.detach().cpu().clone() for k, v in wm_std.state_dict().items()}

            set_all_seeds(tseed)
            wm_dist = S1DINOv2WorldModel(token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
            shared_keys = [k for k in init_std_sd.keys() if not k.startswith("s2_align_head.")]
            assert all(torch.equal(init_std_sd[k], wm_dist.state_dict()[k].detach().cpu()) for k in shared_keys), (
                f"REM-P4-3 VIOLATION on seed {tseed}: Standalone vs Distilled init weights differ!"
            )
            assert wm_std.inference_param_count() == wm_dist.inference_param_count()

            std_wm_meta = train_s1_world_model(
                wm_std, s1_std_demo_ds, s1_std_fork_ds, s_dir / "s1_standalone_wm.safetensors",
                epochs=args.s1_epochs, device=device, lambda_distill=0.0, seed=tseed, tag=f"s1_std_s{tseed}",
            )
            dist_wm_meta = train_s1_world_model(
                wm_dist, s1_dist_demo_ds, s1_dist_fork_ds, s_dir / "s1_distilled_wm.safetensors",
                epochs=args.s1_epochs, device=device, lambda_distill=0.35, seed=tseed, tag=f"s1_dist_s{tseed}",
            )

            # Encode demos with frozen WMs & verify immutability
            wm_std.eval()
            wm_dist.eval()
            for p in list(wm_std.parameters()) + list(wm_dist.parameters()):
                p.requires_grad_(False)
            std_sha = module_state_checksum(wm_std)
            dist_sha = module_state_checksum(wm_dist)

            @torch.no_grad()
            def _enc_wm(wm: S1DINOv2WorldModel, toks: torch.Tensor) -> np.ndarray:
                return np.concatenate(
                    [wm.encode_tokens(toks[i : i + 256].to(device).float()).cpu().numpy() for i in range(0, len(toks), 256)],
                    axis=0,
                )

            z_std_clean = _enc_wm(wm_std, dino_demo_clean)
            z_dist_clean = _enc_wm(wm_dist, dino_demo_clean)

            # 3-domain 3D probes for both WMs (val split only perturbed)
            z_std_ood = z_std_clean.copy()
            z_std_occ = z_std_clean.copy()
            z_std_ood[split_idx:] = _enc_wm(wm_std, val_toks_by_dom["visual_ood"])
            z_std_occ[split_idx:] = _enc_wm(wm_std, val_toks_by_dom["partial_occlusion"])
            z_dist_ood = z_dist_clean.copy()
            z_dist_occ = z_dist_clean.copy()
            z_dist_ood[split_idx:] = _enc_wm(wm_dist, val_toks_by_dom["visual_ood"])
            z_dist_occ[split_idx:] = _enc_wm(wm_dist, val_toks_by_dom["partial_occlusion"])

            probes_std = evaluate_3d_physical_probes(z_std_clean, z_std_ood, z_std_occ, demo_phys9, split_idx)
            probes_dist = evaluate_3d_physical_probes(z_dist_clean, z_dist_ood, z_dist_occ, demo_phys9, split_idx)

            # Train Dense Spatial Visual Goal Locator g_psi strictly on clean train episodes 0..179
            vis_loc, vis_loc_rep, pred_goal_all = train_dense_visual_goal_locator(
                demo_base_px, dino_demo_clean, demo_goal_xyz, val_px_by_dom, val_toks_by_dom,
                split_idx=split_idx, epochs=args.visgoal_epochs, batch_size=64, lr=1.5e-3,
                seed=tseed, device=device, ckpt_path=s_dir / "dense_visual_goal_locator.safetensors",
            )

            # Train 3 Equal-SNR (0.0800) Goal-Token Flow policies
            data_a1 = build_goal_token_flow_data(z_std_clean, demo_prop16, demo_goal_xyz, demo_acts, demo_qpos, ep_starts, ep_lengths, args.chunk_size)
            data_a2 = build_goal_token_flow_data(z_dist_clean, demo_prop16, demo_goal_xyz, demo_acts, demo_qpos, ep_starts, ep_lengths, args.chunk_size)
            # Arm 3 trains on predicted visual goal tokens (with mild 0.08 normalized goal jitter for localization robustness, 100% clean frames!)
            data_a3 = build_goal_token_flow_data(z_dist_clean, demo_prop16, pred_goal_all, demo_acts, demo_qpos, ep_starts, ep_lengths, args.chunk_size)

            pol_a1, fl_a1 = train_goal_token_equal_snr_flow(
                data_a1, args.chunk_size, args.flow_epochs, 256, 6e-4, args.latent_noise_std, 0.04, tseed, device, s_dir / "flow_arm1_s1_standalone_19d.safetensors"
            )
            pol_a2, fl_a2 = train_goal_token_equal_snr_flow(
                data_a2, args.chunk_size, args.flow_epochs, 256, 6e-4, args.latent_noise_std, 0.04, tseed, device, s_dir / "flow_arm2_s1_distilled_19d.safetensors"
            )
            pol_a3, fl_a3 = train_goal_token_equal_snr_flow(
                data_a3, args.chunk_size, args.flow_epochs, 256, 6e-4, args.latent_noise_std, 0.08, tseed, device, s_dir / "flow_arm3_s1_distilled_visgoal_16d.safetensors"
            )

            assert module_state_checksum(wm_std) == std_sha and module_state_checksum(wm_dist) == dist_sha
            assert module_state_checksum(dino_bb) == dino_sha_before

            def _to_norm_t(d: Dict[str, Any]) -> Dict[str, torch.Tensor]:
                return {
                    "z_mean": torch.from_numpy(d["z_mean"]).to(device).unsqueeze(0),
                    "z_std": torch.from_numpy(d["z_std"]).to(device).unsqueeze(0),
                    "p_mean": torch.from_numpy(d["p_mean"]).to(device).unsqueeze(0),
                    "p_std": torch.from_numpy(d["p_std"]).to(device).unsqueeze(0),
                    "g_mean": torch.from_numpy(d["g_mean"]).to(device).unsqueeze(0),
                    "g_std": torch.from_numpy(d["g_std"]).to(device).unsqueeze(0),
                    "q01": torch.from_numpy(d["q01"]).to(device).view(1, args.chunk_size, ACTION_DIM),
                    "q99": torch.from_numpy(d["q99"]).to(device).view(1, args.chunk_size, ACTION_DIM),
                }

            arm_cfgs = {
                "s1_standalone_19d": (wm_std, pol_a1, _to_norm_t(data_a1), None),
                "s1_distilled_19d": (wm_dist, pol_a2, _to_norm_t(data_a2), None),
                "s1_distilled_visgoal_16d": (wm_dist, pol_a3, _to_norm_t(data_a3), vis_loc),
            }

            per_seed_eval[s_key] = {dom: {} for dom in EVAL_DOMAINS}
            seed_paired: Dict[str, Any] = {}
            for dom in EVAL_DOMAINS:
                for arm_name in ARM_ORDER:
                    wm_o, pol_o, nt_o, loc_o = arm_cfgs[arm_name]
                    res = evaluate_p5a_arm_domain(
                        arm_name, dom, tseed, wrapper, dino_bb, wm_o, pol_o, nt_o, loc_o,
                        test_seeds, args.max_macro_steps, args.replan_every, args.ode_steps, device,
                    )
                    per_seed_eval[s_key][dom][arm_name] = res
                    fn = res["funnel"]
                    print(
                        f"[p5a:s{tseed}] {arm_name:24s} | {dom:17s} | SR={res['success_count']:2d}/48 ({res['success_rate']*100:5.2f}%) "
                        f"funnel[R={fn['reached_cube_rate']*100:4.0f} G={fn['grasped_cube_rate']*100:4.0f} L={fn['lifted_cube_rate']*100:4.0f} S={fn['solved_rate']*100:4.0f}] "
                        f"d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step={res['mean_step_latency_ms']:4.1f}ms rep={res['mean_replan_latency_ms']:4.1f}ms",
                        flush=True,
                    )
                seed_paired[dom] = compute_all_pairwise_stats(per_seed_eval[s_key][dom], ARM_ORDER)

            per_seed_meta[s_key] = {
                "seed": int(tseed),
                "init_identical_shared_tensors": len(shared_keys),
                "inference_param_count_equal": int(wm_std.inference_param_count()),
                "s1_standalone_wm": std_wm_meta,
                "s1_distilled_wm": dist_wm_meta,
                "probes_s1_standalone": probes_std,
                "probes_s1_distilled": probes_dist,
                "visual_goal_locator": vis_loc_rep,
                "flow_training": {
                    "s1_standalone_19d": fl_a1,
                    "s1_distilled_19d": fl_a2,
                    "s1_distilled_visgoal_16d": fl_a3,
                },
                "paired_stats_n48": seed_paired,
            }
    finally:
        wrapper.close()

    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"
    pooled_3seed = compute_pooled_3seed_summary(per_seed_eval, args.train_seeds)

    print("\n================ PHASE 5A POOLED 3-SEED (n=144) SUMMARY ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (n=144) ---", flush=True)
        for arm in ARM_ORDER:
            a = pooled_3seed[dom]["arms"][arm]
            fn = a["funnel"]
            print(
                f"  {arm:24s} | SR={a['success_count']:3d}/144 ({a['success_rate']*100:5.2f}%, seeds={a['per_seed_sr_pct']}) "
                f"R={fn['reached_cube_rate']*100:4.1f}% G={fn['grasped_cube_rate']*100:4.1f}% L={fn['lifted_cube_rate']*100:4.1f}% "
                f"d={a['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step={a['mean_step_latency_ms']:4.1f}ms rep={a['mean_replan_latency_ms']:4.1f}ms",
                flush=True,
            )
        for pk, pv in pooled_3seed[dom]["paired_stats_n144"].items():
            print(
                f"  PAIR {pk:52s} | ΔSR={pv['sr_diff_pct_pts']:+6.2f}pp McNemar p={pv['mcnemar_exact_p_2sided']:.5g} | "
                f"dist_t_p={pv['dist_paired_t_p']:.5g} grasp_p={pv['funnel_stage_stats']['grasped_cube']['mcnemar_exact_p_2sided']:.5g}",
                flush=True,
            )

    import inspect
    from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
    pickcube_src = inspect.getsource(PickCubeEnv)
    goal_site_hidden_in_sensors = "self._hidden_objects.append(self.goal_site)" in pickcube_src

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": ENV_ID,
        "img_size": IMG_SIZE,
        "action_repeat": ACTION_REPEAT,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "pickcube_goal_site_hidden_in_sensors": bool(goal_site_hidden_in_sensors),
        "causal_goal_gate_mode": "proprio_finger_width_0.008_0.032_relative_delta_goal",
        "train_seeds": [int(s) for s in args.train_seeds],
        "blind_eval_pool": {"seed_start": test_seeds[0], "seed_end": test_seeds[-1], "num_eval_per_seed": len(test_seeds), "pooled_n": len(test_seeds) * len(args.train_seeds)},
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "readonly_s2_teacher_audit": teacher_audit,
        "per_seed_meta": per_seed_meta,
        "per_seed_eval": per_seed_eval,
        "pooled_3seed_n144": pooled_3seed,
    }
    out_json = args.out_dir / "phase5a_goal_cond_3seed_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p5a] Saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
