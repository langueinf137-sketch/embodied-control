#!/usr/bin/env python3
"""Phase 8A: StackCube-v1 Pure-Vision Sub-Centimeter Breakthrough + Dec 2026 Anti-Background-Override Upgrade.

Solves BOTH Phase 7A-2 root causes AND folds Dec 2026 JEPA anti-background-override countermeasures
(`arXiv:2612.26987` + `CALI 2026.12` + `MotionJEPA`) while maintaining 100% Pure Vision (ZERO goal coords,
ZERO privileged inputs, 100% Zero-Aug, commercial-safe MIT/Apache-2.0):

  1. `MotionJEPA` / `DISReg` Frame-to-Frame Frozen DINOv2 Patch Delta (`Delta_phi_t = phi(I_t) - phi(I_{t-1})`):
       - Computes exact episode-local patch delta `Delta_phi_t` (`Delta_phi_0 = 0` at `t=0`) on frozen
         `DINOv2-Small` `16x16 x 384` patch grids, physically subtracting static tabletop background to zero!
       - Feeds `phi(I_t)` AND `Delta_phi_t` into:
           * Full `16x16` `SpatialSoftmax2D` appearance (`32 kp/cam`) + motion (`16 kp/cam`, no per-patch
             LayerNorm so static `Delta_phi=0` stays exact `0` without noise amplification!) keypoints.
           * `80`-token Spatial Cross-Attention grid (`4x4 = 16` base + `8x8 = 64` wrist tokens, `d_model=256`)
             with strict view-dropout masking (`mb`/`mh`) on BOTH `phi` and `Delta_phi` and per-episode
             previous-frame token cache reset at rollout!
  2. `CALI` Pure-Delta Auxiliary Inverse Dynamics `cali_idm_head(h_{t+1} - h_t)` + Explicit `task_token`:
       - Training-only `cali_idm_head` receives ONLY the pure visual-spatial difference `Delta_h = h_{t+1} - h_t`
         (NEVER concatenated `[h_t, h_{t+1}]` and NO proprio shortcut!), eliminating static-background shortcuts.
       - Strictly stripped before saving inference `.safetensors` (`is_cali_training_only_key`) -> ZERO test-time latency!
       - Lightweight explicit `task_token` (`StackCube-v1`) embedding while keeping `causal_goal_4d == [0,0,0,0]`
         hard-asserted train & test (100% pure vision, ZERO goal coords).
  3. `ACT/RTC`-Style Absolute-Joint Temporal Chunk Ensembling (`AbsoluteChunkEnsembleBuffer`):
       - Converts relative joint-delta chunks to absolute joint targets `q_abs(t+k) = q_cur[:7] + chunk[k, :7]`
         BEFORE pushing into the overlapping temporal buffer.
       - Smooth exponential arm weighting (`k_ema = 0.05`, window `8`) + crisp latest-2 gripper recency
         weighting (`k_grip = 0.50`, window `2`) for razor-sharp grasp & release transitions.
  4. Mandatory Anti-Background-Override Audit Probes (ZERO blind-seed leakage):
       - `Act-to-BG SNR` & `Fork-Rank Geometry Preservation under BG-Swap` on held-out val forks of immutable
         `/scratch/embodied/datasets/jepa_ms3_stackcube_forks_p6_224.h5` (seeds `< 8000`), comparing Phase 7A
         Global `192D` (`Standalone-v7`, `SplitDistill-v7`), frozen DINOv2 `phi` vs `Delta_phi`, and Phase 8A
         Motion-Spatial representations (`h_spatial` & `Delta_h_spatial`).
       - `n=24` (`8000..8023`) orthogonal static tabletop/border background-color-swap stress rollout on the
         top spatial arm measuring task retention vs background override!

3-Arm Controlled Experiment (`REM-P4-3` bit-identical init, 100% Zero-Aug, `Equal-SNR = 0.0800`,
`2x` View-Dropout parity, Blind `8000..8047`, `n=48 x 3 domains = 144` eps/arm):
  - Arm 0 (`p8a_spatial_only_v8`):          Motion-Spatial Cross-Attn + Soft-Argmax ONLY (`z_dual = 0`)
  - Arm 1 (`p8a_spatial_standalone_v8`):    Motion-Spatial Cross-Attn + Soft-Argmax + frozen `mt4_dv_standalone_v7` `z_dual`
  - Arm 2 (`p8a_spatial_split_distill_v8`): Motion-Spatial Cross-Attn + Soft-Argmax + frozen `mt4_dv_split_distill_v7` `z_dual`
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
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
from scipy.stats import spearmanr
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_4task_dualview_phase6 import (  # noqa: E402
    DualViewTabletopEnvWrapper,
    verify_stackcube_procedural_apache2,
)
from collect_stackcube_p7_400 import assert_no_blind_seed_leakage_p7  # noqa: E402
from flow_in_jepa_latent import SinusoidalTimeEmb, denorm_q01_q99_torch  # noqa: E402
from lewm_model import get_lewm_git_sha  # noqa: E402
from phase4_eval_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
    EVAL_DOMAINS,
    IMG_SIZE,
    PROPRIO_DIM,
    PickCubeFunnelTracker,
    aggregate_pickcube_episodes,
    apply_domain_perturbation,
    assert_no_blind_seed_leakage,
    compute_all_pairwise_stats,
    paired_stats_pickcube,
    sha256_file,
)
from phase5b_dualview_multitask import (  # noqa: E402
    make_goal_flow_norm_tensors,
    sample_view_dropout_mask,
)
from phase6a_4task_dualview import GOAL_DIM, TASK_TO_IDX  # noqa: E402
from phase7a_splitview_distill import (  # noqa: E402
    EXPECTED_INFERENCE_PARAM_COUNT,
    DualViewSplitDistillS1WorldModel,
)
from phase7a_stackcube_precision import (  # noqa: E402
    ARM_ORDER_P7A2,
    compute_causal_stackcube_sample_weights,
    compute_stackcube_pooled_n144,
)
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    build_2d_sincos_pos_embed,
    module_state_checksum,
)
from vjepa2_ac_phase3b import assert_cuda_le_128, set_all_seeds  # noqa: E402
from vjepa2_s2_s1_phase4b import encode_images_dinov2_tokens, norm_q01_q99_torch  # noqa: E402

ARM_ORDER_P8A: Tuple[str, ...] = (
    "p8a_spatial_only_v8",
    "p8a_spatial_standalone_v8",
    "p8a_spatial_split_distill_v8",
)

ARM_P8A_WM_SOURCE: Dict[str, Optional[str]] = {
    "p8a_spatial_only_v8": None,
    "p8a_spatial_standalone_v8": "mt4_dv_standalone_v7",
    "p8a_spatial_split_distill_v8": "mt4_dv_split_distill_v7",
}

ABLATION_MODES_P8A: Tuple[str, ...] = (
    "replan2_no_ema",
    "replan1_no_ema",
    "replan1_act_ema",
)

STACKCUBE_TASK_IDX: int = int(TASK_TO_IDX["StackCube-v1"])
NUM_TASK_TOKENS: int = 4
BG_SWAP_STRESS_SEEDS: Tuple[int, ...] = tuple(range(8000, 8024))  # n=24

DEFAULT_PHASE7A2_REPORT = Path("/scratch/embodied/runs/jepa_v7_4task/phase7a2_stackcube_precision_report.json")
DEFAULT_STACKCUBE_FORKS_H5 = Path("/scratch/embodied/datasets/jepa_ms3_stackcube_forks_p6_224.h5")

# Clean static matte backdrop colors for orthogonal BG-Swap probes (strictly distinct from visual_ood.py!)
_BG_SWAP_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (46, 86, 144),   # cool slate blue
    (154, 82, 54),   # warm terracotta
    (66, 118, 76),   # matte olive sage
    (108, 64, 126),  # deep plum
    (158, 134, 72),  # warm sand ochre
    (52, 118, 124),  # muted teal
)


def is_cali_training_only_key(key: str) -> bool:
    return key.startswith("cali_idm_")


# ---------------------------------------------------------------------------
# 0. Orthogonal Static Tabletop / Border Background-Swap Operator (for Audits & Stress)
# ---------------------------------------------------------------------------

def apply_bg_swap_perturbation(
    rgb_uint8: np.ndarray,
    bg_seed: int,
    border_frac: float = 0.14,
    border_alpha: float = 0.72,
    table_alpha: float = 0.28,
) -> np.ndarray:
    """Apply clean, static, episode-consistent tabletop & outer-border background color swap.

    Strictly orthogonal to `visual_ood.py`:
      - ZERO gamma/contrast shifts, ZERO directional gradients, ZERO sinusoidal waves,
        ZERO Gaussian readout noise, ZERO random clutter shapes, ZERO temporal flicker!
      - Recolors the outer perimeter border (`border_frac=0.14`, leaving central `[0.14..0.86]`
        workspace cubes/robot completely unoccluded) AND softly tints low-saturation neutral
        tabletop pixels (`chroma < 28`, luminance `[70..235]`) without altering saturated
        red `cubeA` or green `cubeB`!
    """
    assert rgb_uint8.ndim == 3 and rgb_uint8.shape[2] == 3 and rgb_uint8.dtype == np.uint8, (
        f"Expected (H, W, 3) uint8 RGB image, got {rgb_uint8.shape} {rgb_uint8.dtype}"
    )
    h, w, _ = rgb_uint8.shape
    color_rgb = np.array(_BG_SWAP_PALETTE[int(bg_seed) % len(_BG_SWAP_PALETTE)], dtype=np.float32).reshape(1, 1, 3)
    img = rgb_uint8.astype(np.float32)

    # 1. Neutral low-chroma tabletop pixels (excludes saturated red cubeA & green cubeB!)
    c_max = img.max(axis=2)
    c_min = img.min(axis=2)
    chroma = c_max - c_min
    luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    neutral_table = (chroma < 28.0) & (luma >= 70.0) & (luma <= 235.0)

    # 2. Outer perimeter border strip (14% frame margin)
    bh = max(1, int(round(h * float(border_frac))))
    bw = max(1, int(round(w * float(border_frac))))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[h - bh :, :] = True
    border_mask[:, :bw] = True
    border_mask[:, w - bw :] = True

    alpha = np.zeros((h, w, 1), dtype=np.float32)
    alpha[neutral_table, 0] = float(table_alpha)
    alpha[border_mask, 0] = float(border_alpha)

    out = (1.0 - alpha) * img + alpha * color_rgb
    return np.ascontiguousarray(np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8))


def compute_patch_delta_bounded(delta_patches: torch.Tensor) -> torch.Tensor:
    """RMS-bound frame-to-frame patch delta `Delta_phi_t` WITHOUT amplifying static zeros/jitter.

    Divides each image's `(256, C)` delta map by `sqrt(max(mean(d^2), 1.0))` (clamped BEFORE sqrt
    for exact finite zero gradient at `d == 0`!):
      - Static frame (`Delta_phi == 0`): stays EXACT `0.0` with exact `0.0` gradient!
      - Tiny jitter (`rms < 1.0`): NOT amplified!
      - Large motion (`rms > 1.0`): cleanly scaled to `O(1)`!
    """
    d = delta_patches.float()
    rms = d.pow(2).mean(dim=(-2, -1), keepdim=True).clamp(min=1.0).sqrt()
    return d / rms


# ---------------------------------------------------------------------------
# 1. Full 16x16 2D Spatial Soft-Argmax Keypoints (`SpatialSoftmax2D`)
# ---------------------------------------------------------------------------

def spatial_soft_argmax_2d(
    logits: torch.Tensor,
    log_temperature: torch.Tensor,
    pos_u: torch.Tensor,
    pos_v: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 2D expected keypoint coordinates `(u_k, v_k) in [-1, 1]^2` from `(B, K, H, W)` logits."""
    B, K, H, W = logits.shape
    logits_f = logits.float().reshape(B, K, H * W)
    temp = log_temperature.float().exp().clamp(min=0.05, max=20.0)
    attn = F.softmax(logits_f / temp, dim=-1)
    exp_u = (attn * pos_u.float()).sum(dim=-1)  # (B, K)
    exp_v = (attn * pos_v.float()).sum(dim=-1)  # (B, K)
    return torch.stack([exp_u, exp_v], dim=-1).reshape(B, 2 * K)


class SpatialSoftmax2D(nn.Module):
    """Full `16x16` 2D spatial soft-argmax keypoint extractor (`1x1` conv `384 -> K_kp`, learnable temp)."""

    def __init__(
        self,
        in_channels: int = 384,
        num_keypoints: int = 32,
        grid_hw: Tuple[int, int] = (16, 16),
        init_temp: float = 1.0,
        use_patch_layernorm: bool = True,
        use_bias: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_keypoints = int(num_keypoints)
        self.grid_h, self.grid_w = int(grid_hw[0]), int(grid_hw[1])
        self.use_patch_layernorm = bool(use_patch_layernorm)

        self.in_norm: Optional[nn.LayerNorm] = nn.LayerNorm(self.in_channels) if self.use_patch_layernorm else None
        self.logit_conv = nn.Conv2d(self.in_channels, self.num_keypoints, kernel_size=1, bias=bool(use_bias))
        self.log_temperature = nn.Parameter(
            torch.full((1, self.num_keypoints, 1), math.log(float(init_temp)), dtype=torch.float32)
        )

        ys = torch.linspace(-1.0, 1.0, self.grid_h, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, self.grid_w, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("pos_u", xx.reshape(1, 1, self.grid_h * self.grid_w))
        self.register_buffer("pos_v", yy.reshape(1, 1, self.grid_h * self.grid_w))

    def forward(self, patch_tokens_or_fmap: torch.Tensor) -> torch.Tensor:
        """Accept `(B, H*W, C)` patch tokens or `(B, C, H, W)` feature map -> `(B, 2 * K_kp)` coords in [-1, 1]."""
        x = patch_tokens_or_fmap.float()
        if x.ndim == 4:
            B, C, H, W = x.shape
            assert C == self.in_channels and H == self.grid_h and W == self.grid_w, (
                f"Expected (B, {self.in_channels}, {self.grid_h}, {self.grid_w}), got {tuple(x.shape)}"
            )
            tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        elif x.ndim == 3:
            B, N_tok, C = x.shape
            assert C == self.in_channels and N_tok == self.grid_h * self.grid_w, (
                f"Expected (B, {self.grid_h * self.grid_w}, {self.in_channels}), got {tuple(x.shape)}"
            )
            tokens = x
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(x.shape)}")

        normed = self.in_norm(tokens) if self.in_norm is not None else tokens
        fmap = normed.transpose(1, 2).reshape(B, self.in_channels, self.grid_h, self.grid_w)
        logits = self.logit_conv(fmap)
        return spatial_soft_argmax_2d(logits, self.log_temperature, self.pos_u, self.pos_v)


# ---------------------------------------------------------------------------
# 2. AdaLN/FiLM Action-Chunk Cross-Attention Flow Decoder + MotionJEPA + CALI IDM
# ---------------------------------------------------------------------------

def _ada_modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class SpatialFlowDecoderBlock(nn.Module):
    """Action-Chunk Self-Attn + Spatial Cross-Attn (80 KV tokens) + FFN with AdaLN/FiLM conditioning."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.norm1 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(self.d_model, int(num_heads), dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.kv_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = nn.MultiheadAttention(self.d_model, int(num_heads), dropout=dropout, batch_first=True)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_dim), self.d_model),
            nn.Dropout(dropout),
        )

        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.d_model, 9 * self.d_model),
        )
        # Initialize shift=0, scale=0, gate=1 so pre-LN attention is active immediately at step 0
        nn.init.zeros_(self.ada_ln[1].weight)
        init_bias = torch.zeros(9 * self.d_model, dtype=torch.float32)
        init_bias[2 * self.d_model : 3 * self.d_model] = 1.0
        init_bias[5 * self.d_model : 6 * self.d_model] = 1.0
        init_bias[8 * self.d_model : 9 * self.d_model] = 1.0
        with torch.no_grad():
            self.ada_ln[1].bias.copy_(init_bias)

    def forward(
        self,
        x: torch.Tensor,                                 # (B, chunk_size, d_model)
        spatial_kv: torch.Tensor,                        # (B, 80, d_model)
        cond: torch.Tensor,                              # (B, d_model)
        key_padding_mask: Optional[torch.Tensor] = None, # (B, 80) bool True=masked
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_ln(cond).chunk(9, dim=-1)

        q1 = _ada_modulate(self.norm1(x), s1, sc1)
        sa_out, _ = self.self_attn(q1, q1, q1, need_weights=False)
        x = x + g1.unsqueeze(1).to(dtype=sa_out.dtype) * self.drop1(sa_out)

        q2 = _ada_modulate(self.norm2(x), s2, sc2)
        kv = self.kv_norm(spatial_kv).to(dtype=q2.dtype)
        ca_out, _ = self.cross_attn(q2, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + g2.unsqueeze(1).to(dtype=ca_out.dtype) * self.drop2(ca_out)

        q3 = _ada_modulate(self.norm3(x), s3, sc3)
        ff_out = self.ffn(q3)
        x = x + g3.unsqueeze(1).to(dtype=ff_out.dtype) * ff_out
        return x


class SpatialCrossAttnFlowPolicy(nn.Module):
    """Phase 8A Motion-Spatial Cross-Attention + 16x16 Soft-Argmax Keypoints + CALI Pure-Delta IDM Policy.

    Inference architecture is 100% identical across ALL 3 arms for REM-P4-3 bit-identical initialization.
    The training-only `cali_idm_head(h_{t+1} - h_t)` is instantiated strictly LAST (preserving RNG order)
    and stripped via `inference_state_dict()` before saving `.safetensors` -> ZERO test-time overhead!
    """

    def __init__(
        self,
        token_dim: int = 384,
        num_keypoints: int = 32,
        num_motion_keypoints: int = 16,
        d_model: int = 256,
        num_heads: int = 8,
        num_blocks: int = 3,
        ffn_dim: int = 1024,
        embed_dim: int = 192,
        proprio_dim: int = PROPRIO_DIM,
        goal_dim: int = GOAL_DIM,
        num_tasks: int = NUM_TASK_TOKENS,
        task_emb_dim: int = 32,
        chunk_size: int = 8,
        action_dim: int = ACTION_DIM,
        dropout: float = 0.10,
        use_cali_idm: bool = True,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_keypoints = int(num_keypoints)
        self.num_motion_keypoints = int(num_motion_keypoints)
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.proprio_dim = int(proprio_dim)
        self.goal_dim = int(goal_dim)
        self.num_tasks = int(num_tasks)
        self.task_emb_dim = int(task_emb_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.flat_act_dim = self.chunk_size * self.action_dim
        self.num_base_tokens = 16  # 4x4
        self.num_hand_tokens = 64  # 8x8
        self.num_spatial_tokens = self.num_base_tokens + self.num_hand_tokens  # 80

        # Branch 1a: Full 16x16 Appearance 2D Spatial Soft-Argmax Keypoints on BOTH cameras (32 kp/cam)
        self.base_kp = SpatialSoftmax2D(
            token_dim, num_keypoints=num_keypoints, grid_hw=(16, 16),
            init_temp=1.0, use_patch_layernorm=True, use_bias=True,
        )
        self.hand_kp = SpatialSoftmax2D(
            token_dim, num_keypoints=num_keypoints, grid_hw=(16, 16),
            init_temp=1.0, use_patch_layernorm=True, use_bias=True,
        )

        # Branch 1b: Full 16x16 MotionJEPA Patch-Delta 2D Spatial Soft-Argmax Keypoints (16 kp/cam)
        # No per-patch LayerNorm & bias=False so static Delta_phi == 0 produces exact zero logit!
        self.base_motion_kp = SpatialSoftmax2D(
            token_dim, num_keypoints=num_motion_keypoints, grid_hw=(16, 16),
            init_temp=1.0, use_patch_layernorm=False, use_bias=False,
        )
        self.hand_motion_kp = SpatialSoftmax2D(
            token_dim, num_keypoints=num_motion_keypoints, grid_hw=(16, 16),
            init_temp=1.0, use_patch_layernorm=False, use_bias=False,
        )

        # Branch 2: Multi-Token Spatial Cross-Attention Grid (16 base + 64 hand = 80 tokens -> d_model=256)
        self.base_tok_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, d_model),
            nn.Dropout(dropout),
        )
        self.hand_tok_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, d_model),
            nn.Dropout(dropout),
        )
        # Motion delta residual token projections (bias=False -> static Delta_phi == 0 contributes exact 0!)
        self.base_motion_proj = nn.Sequential(
            nn.Linear(token_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )
        self.hand_motion_proj = nn.Sequential(
            nn.Linear(token_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )
        self.register_buffer("base_pos_emb", build_2d_sincos_pos_embed(4, 4, d_model))  # (1, 16, d_model)
        self.register_buffer("hand_pos_emb", build_2d_sincos_pos_embed(8, 8, d_model))  # (1, 64, d_model)
        self.cam_type_emb = nn.Parameter(torch.empty(2, 1, d_model))
        nn.init.trunc_normal_(self.cam_type_emb, std=0.02)

        # Pure visual-spatial state summary `h_spatial` (ZERO proprio/goal shortcut -> trains visual encoder via CALI!)
        kp_total_dim = 4 * num_keypoints + 4 * num_motion_keypoints
        self.spatial_state_proj = nn.Sequential(
            nn.LayerNorm(d_model + kp_total_dim),
            nn.Linear(d_model + kp_total_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Explicit lightweight task_token (`StackCube-v1`) + strict-zero goal_4d contract encoder
        self.task_embedding = nn.Embedding(self.num_tasks, self.task_emb_dim)
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )

        # Global static conditioning
        static_in_dim = proprio_dim + 32 + self.task_emb_dim + kp_total_dim + 2 + embed_dim
        self.static_cond_mlp = nn.Sequential(
            nn.Linear(static_in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.time_emb = SinusoidalTimeEmb(64)
        self.time_proj = nn.Sequential(
            nn.Linear(64, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Action-chunk query embeddings (8 steps x 8 dims -> 8 tokens x d_model)
        self.act_in_proj = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.chunk_pos_emb = nn.Parameter(torch.empty(1, chunk_size, d_model))
        nn.init.trunc_normal_(self.chunk_pos_emb, std=0.02)

        # 3 AdaLN/FiLM Cross-Attention Flow Decoder blocks
        self.blocks = nn.ModuleList([
            SpatialFlowDecoderBlock(d_model=d_model, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(int(num_blocks))
        ])

        # Final AdaLN output head -> velocity field v_theta(y_t, t) of shape (B, chunk_size, action_dim)
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_head = nn.Linear(d_model, action_dim)

        # Training-only CALI pure-delta inverse dynamics head (STRICTLY LAST & stripped at inference!)
        # Takes ONLY Delta_h = h_{t+1} - h_t (d_model), NEVER concatenated [h_t, h_{t+1}]!
        if use_cali_idm:
            self.cali_idm_head: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, action_dim),
            )
        else:
            self.cali_idm_head = None

    def inference_param_count(self) -> int:
        return int(sum(p.numel() for n, p in self.named_parameters() if not is_cali_training_only_key(n)))

    def inference_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not is_cali_training_only_key(k)
        }

    @staticmethod
    def _strip_cls(tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] == 257:
            return tokens[:, 1:, :]
        assert tokens.shape[1] == 256, f"Expected 256 or 257 DINOv2 tokens, got {tuple(tokens.shape)}"
        return tokens

    def encode_spatial_features(
        self,
        base_tokens: torch.Tensor,                  # (B, 257 or 256, 384)
        hand_tokens: torch.Tensor,                  # (B, 257 or 256, 384)
        delta_base_tokens: Optional[torch.Tensor] = None,  # (B, 257 or 256, 384) or None -> zeros
        delta_hand_tokens: Optional[torch.Tensor] = None,  # (B, 257 or 256, 384) or None -> zeros
        view_mask: Optional[torch.Tensor] = None,          # (B, 2) [mb, mh]
    ) -> Dict[str, torch.Tensor]:
        """Compute purely visual-spatial KV tokens, appearance + motion keypoints, and `h_spatial`."""
        bp = self._strip_cls(base_tokens).float()
        hp = self._strip_cls(hand_tokens).float()
        dbp = (
            self._strip_cls(delta_base_tokens).float()
            if delta_base_tokens is not None
            else torch.zeros_like(bp)
        )
        dhp = (
            self._strip_cls(delta_hand_tokens).float()
            if delta_hand_tokens is not None
            else torch.zeros_like(hp)
        )
        B = bp.shape[0]
        dev = bp.device

        if view_mask is None:
            vm = torch.ones((B, 2), device=dev, dtype=torch.float32)
        else:
            vm = view_mask.to(device=dev, dtype=torch.float32)
            assert vm.shape == (B, 2), f"Expected view_mask (B, 2), got {tuple(vm.shape)}"
            assert bool((vm.sum(dim=-1) >= 1.0).all().item()), "At least one camera view must remain active!"

        mb = vm[:, 0]
        mh = vm[:, 1]
        mb_tok = mb.view(B, 1, 1)
        mh_tok = mh.view(B, 1, 1)

        # Mask BOTH appearance phi AND motion delta Delta_phi before projection -> zero dropped-view grad!
        bp_m = bp * mb_tok
        hp_m = hp * mh_tok
        dbp_m = compute_patch_delta_bounded(dbp * mb_tok) * mb_tok
        dhp_m = compute_patch_delta_bounded(dhp * mh_tok) * mh_tok

        # 1a. Full 16x16 Appearance Keypoints (32 kp/cam)
        kp_base = self.base_kp(bp_m) * mb.view(B, 1)
        kp_hand = self.hand_kp(hp_m) * mh.view(B, 1)

        # 1b. Full 16x16 MotionJEPA Patch-Delta Keypoints (16 kp/cam; zeroed on dropped view or static frame!)
        kp_m_base = self.base_motion_kp(dbp_m) * mb.view(B, 1)
        kp_m_hand = self.hand_motion_kp(dhp_m) * mh.view(B, 1)

        # 2. Pooled Multi-Token Spatial Grid: base 4x4 (16 tok) + hand 8x8 (64 tok) = 80 tokens
        b_fmap = bp_m.transpose(1, 2).reshape(B, self.token_dim, 16, 16)
        h_fmap = hp_m.transpose(1, 2).reshape(B, self.token_dim, 16, 16)
        db_fmap = dbp_m.transpose(1, 2).reshape(B, self.token_dim, 16, 16)
        dh_fmap = dhp_m.transpose(1, 2).reshape(B, self.token_dim, 16, 16)

        b_pool = F.avg_pool2d(b_fmap, kernel_size=4, stride=4).flatten(2).transpose(1, 2)   # (B, 16, 384)
        h_pool = F.avg_pool2d(h_fmap, kernel_size=2, stride=2).flatten(2).transpose(1, 2)   # (B, 64, 384)
        db_pool = F.avg_pool2d(db_fmap, kernel_size=4, stride=4).flatten(2).transpose(1, 2) # (B, 16, 384)
        dh_pool = F.avg_pool2d(dh_fmap, kernel_size=2, stride=2).flatten(2).transpose(1, 2) # (B, 64, 384)

        b_proj = self.base_tok_proj(b_pool) + self.base_motion_proj(db_pool)
        h_proj = self.hand_tok_proj(h_pool) + self.hand_motion_proj(dh_pool)

        base_kv = (
            b_proj
            + self.base_pos_emb.to(dtype=b_proj.dtype)
            + self.cam_type_emb[0:1].to(dtype=b_proj.dtype)
        ) * mb_tok.to(dtype=b_proj.dtype)
        hand_kv = (
            h_proj
            + self.hand_pos_emb.to(dtype=h_proj.dtype)
            + self.cam_type_emb[1:2].to(dtype=h_proj.dtype)
        ) * mh_tok.to(dtype=h_proj.dtype)

        spatial_kv = torch.cat([base_kv, hand_kv], dim=1)  # (B, 80, d_model)
        base_pad = (mb < 0.5).unsqueeze(1).expand(B, self.num_base_tokens)
        hand_pad = (mh < 0.5).unsqueeze(1).expand(B, self.num_hand_tokens)
        key_padding_mask = torch.cat([base_pad, hand_pad], dim=1)  # (B, 80) True=ignored

        # 3. Pure visual-spatial summary `h_spatial` (for CALI pure-delta IDM & BG-override audits)
        n_active = (~key_padding_mask).sum(dim=1, keepdim=True).clamp(min=1).float()
        kv_mean = spatial_kv.float().sum(dim=1) / n_active
        h_spatial = self.spatial_state_proj(
            torch.cat([kv_mean, kp_base.float(), kp_hand.float(), kp_m_base.float(), kp_m_hand.float()], dim=-1)
        )

        return {
            "spatial_kv": spatial_kv,
            "key_padding_mask": key_padding_mask,
            "kp_base": kp_base,
            "kp_hand": kp_hand,
            "kp_m_base": kp_m_base,
            "kp_m_hand": kp_m_hand,
            "h_spatial": h_spatial,
            "vm": vm,
        }

    def predict_cali_idm(self, h_spatial_t: torch.Tensor, h_spatial_next: torch.Tensor) -> torch.Tensor:
        """CALI pure-delta IDM: predicts action strictly from `Delta_h = h_{t+1} - h_t` (NO static shortcut!)."""
        assert self.cali_idm_head is not None, "CALI IDM head is training-only and not present in inference mode!"
        delta_h = (h_spatial_next - h_spatial_t).float()
        return self.cali_idm_head(delta_h)

    def encode_visual_context(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        z_dual_std: torch.Tensor,
        prop_norm: torch.Tensor,
        goal_norm: torch.Tensor,
        delta_base_tokens: Optional[torch.Tensor] = None,
        delta_hand_tokens: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Precompute spatial KV tokens, keypoints, `h_spatial`, and static conditioning ONCE before ODE loop."""
        sp = self.encode_spatial_features(
            base_tokens, hand_tokens,
            delta_base_tokens=delta_base_tokens,
            delta_hand_tokens=delta_hand_tokens,
            view_mask=view_mask,
        )
        B = prop_norm.shape[0]
        dev = prop_norm.device
        if task_ids is None:
            tids = torch.full((B,), STACKCUBE_TASK_IDX, device=dev, dtype=torch.long)
        else:
            tids = task_ids.to(device=dev, dtype=torch.long).reshape(B)
        task_emb = self.task_embedding(tids).float()

        static_in = torch.cat(
            [
                prop_norm.float(),
                self.goal_encoder(goal_norm.float()),
                task_emb,
                sp["kp_base"].float(),
                sp["kp_hand"].float(),
                sp["kp_m_base"].float(),
                sp["kp_m_hand"].float(),
                sp["vm"].float(),
                z_dual_std.float(),
            ],
            dim=-1,
        )
        sp["static_cond"] = self.static_cond_mlp(static_in)
        return sp

    def predict_velocity_from_context(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        ctx: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if y_t.ndim == 2:
            y_seq = y_t.view(y_t.shape[0], self.chunk_size, self.action_dim)
        else:
            y_seq = y_t

        cond = ctx["static_cond"] + self.time_proj(self.time_emb(t.float()))
        h_in = self.act_in_proj(y_seq)
        h = h_in + self.chunk_pos_emb.to(dtype=h_in.dtype)
        kv = ctx["spatial_kv"].to(dtype=h.dtype)
        kpm = ctx["key_padding_mask"]
        cond_d = cond.to(dtype=h.dtype)

        for blk in self.blocks:
            h = blk(h, kv, cond_d, key_padding_mask=kpm)

        sh_f, sc_f = self.final_ada(cond_d).chunk(2, dim=-1)
        h = _ada_modulate(self.final_norm(h), sh_f, sc_f)
        return self.out_head(h)

    def forward(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        z_dual_std: torch.Tensor,
        prop_norm: torch.Tensor,
        goal_norm: torch.Tensor,
        delta_base_tokens: Optional[torch.Tensor] = None,
        delta_hand_tokens: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx = self.encode_visual_context(
            base_tokens, hand_tokens, z_dual_std, prop_norm, goal_norm,
            delta_base_tokens=delta_base_tokens,
            delta_hand_tokens=delta_hand_tokens,
            task_ids=task_ids,
            view_mask=view_mask,
        )
        return self.predict_velocity_from_context(y_t, t, ctx)

    @torch.no_grad()
    def sample_chunks(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        z_dual_std: torch.Tensor,
        prop_norm: torch.Tensor,
        goal_norm: torch.Tensor,
        delta_base_tokens: Optional[torch.Tensor] = None,
        delta_hand_tokens: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        ode_steps: int = 10,
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Fast ODE integration caching visual KV context ONCE across all `ode_steps`."""
        B = base_tokens.shape[0]
        dev = base_tokens.device
        ctx = self.encode_visual_context(
            base_tokens, hand_tokens, z_dual_std, prop_norm, goal_norm,
            delta_base_tokens=delta_base_tokens,
            delta_hand_tokens=delta_hand_tokens,
            task_ids=task_ids,
            view_mask=view_mask,
        )
        y = torch.randn((B, self.chunk_size, self.action_dim), device=dev, generator=generator, dtype=torch.float32) * float(noise_scale)
        dt = 1.0 / float(ode_steps)
        for k in range(int(ode_steps)):
            tv = torch.full((B,), (k + 0.5) * dt, device=dev, dtype=torch.float32)
            v = self.predict_velocity_from_context(y, tv, ctx).float()
            y = y + dt * v
        return y


# ---------------------------------------------------------------------------
# 3. ACT/RTC-Style Absolute-Joint Temporal Action Chunk Ensembling Buffer
# ---------------------------------------------------------------------------

class AbsoluteChunkEnsembleBuffer:
    """Mathematically exact ACT/RTC-style absolute-joint temporal chunk ensembler.

    Converts relative joint-delta chunks to absolute joint targets BEFORE pushing into the buffer:
      - Arm joints `[:7]`: smooth `w_arm(age) = exp(-k_ema * age)` across up to `chunk_size` steps.
      - Gripper `[7]`: crisp `w_grip(age) = exp(-k_grip * age)` across latest `grip_window` steps.
    """

    def __init__(
        self,
        chunk_size: int = 8,
        action_dim: int = ACTION_DIM,
        act_low: Optional[np.ndarray] = None,
        act_high: Optional[np.ndarray] = None,
        k_ema: float = 0.05,
        k_grip: float = 0.50,
        grip_window: int = 2,
        use_ema: bool = True,
    ):
        assert chunk_size >= 1 and action_dim == ACTION_DIM
        assert k_ema >= 0.0 and k_grip >= 0.0 and grip_window >= 1
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.k_ema = float(k_ema)
        self.k_grip = float(k_grip)
        self.grip_window = int(grip_window)
        self.use_ema = bool(use_ema)
        self.act_low = np.asarray(act_low, dtype=np.float32).reshape(action_dim) if act_low is not None else None
        self.act_high = np.asarray(act_high, dtype=np.float32).reshape(action_dim) if act_high is not None else None
        self._entries: List[Tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self._entries.clear()

    def push_relative_chunk(
        self,
        step_idx: int,
        q_cur_arm_7d: np.ndarray,
        chunk_rel: np.ndarray,
    ) -> np.ndarray:
        """Convert relative joint-delta chunk -> absolute joint targets and store at `step_idx`."""
        q_arm = np.asarray(q_cur_arm_7d, dtype=np.float32).reshape(7)
        c_rel = np.asarray(chunk_rel, dtype=np.float32)
        assert c_rel.shape == (self.chunk_size, self.action_dim), (
            f"Expected chunk ({self.chunk_size}, {self.action_dim}), got {c_rel.shape}"
        )
        c_abs = np.empty_like(c_rel, dtype=np.float32)
        c_abs[:, :7] = c_rel[:, :7] + q_arm[None, :]
        c_abs[:, 7] = c_rel[:, 7]
        if self.act_low is not None and self.act_high is not None:
            c_abs = np.clip(c_abs, self.act_low[None, :], self.act_high[None, :])
        t_i = int(step_idx)
        self._entries = [(tp, ch) for (tp, ch) in self._entries if (tp + self.chunk_size) > t_i and tp < t_i]
        self._entries.append((t_i, c_abs))
        return c_abs

    def get_action(self, step_idx: int) -> np.ndarray:
        """Return executed absolute 8D action for `step_idx` (ensembled if `use_ema`, else latest chunk)."""
        assert len(self._entries) > 0, "AbsoluteChunkEnsembleBuffer is empty!"
        t_i = int(step_idx)
        if not self.use_ema:
            tp, ch = self._entries[-1]
            k = max(0, min(t_i - tp, self.chunk_size - 1))
            act = ch[k].copy()
            if self.act_low is not None and self.act_high is not None:
                act = np.clip(act, self.act_low, self.act_high)
            return act.astype(np.float32)

        ages: List[int] = []
        preds: List[np.ndarray] = []
        for tp, ch in self._entries:
            age = t_i - tp
            if 0 <= age < self.chunk_size:
                ages.append(age)
                preds.append(ch[age])
        if not preds:
            tp, ch = self._entries[-1]
            act = ch[-1].copy()
            if self.act_low is not None and self.act_high is not None:
                act = np.clip(act, self.act_low, self.act_high)
            return act.astype(np.float32)

        ages_arr = np.asarray(ages, dtype=np.float64)
        preds_arr = np.stack(preds, axis=0).astype(np.float64)

        w_arm = np.exp(-self.k_ema * ages_arr)
        w_arm = w_arm / np.sum(w_arm)
        arm_target = np.sum(w_arm[:, None] * preds_arr[:, :7], axis=0)

        order = np.argsort(ages_arr)[: self.grip_window]
        g_ages = ages_arr[order]
        g_vals = preds_arr[order, 7]
        w_grip = np.exp(-self.k_grip * g_ages)
        w_grip = w_grip / np.sum(w_grip)
        grip_target = float(np.sum(w_grip * g_vals))

        out = np.empty((self.action_dim,), dtype=np.float32)
        out[:7] = arm_target.astype(np.float32)
        out[7] = np.float32(grip_target)
        if self.act_low is not None and self.act_high is not None:
            out = np.clip(out, self.act_low, self.act_high)
        return out


# ---------------------------------------------------------------------------
# 4. Dataset Builder & Equal-SNR + CALI Pure-Delta IDM + Model-EMA Trainer
# ---------------------------------------------------------------------------

def build_spatial_stackcube_dataset(
    z_views_list: Optional[Sequence[np.ndarray]],  # None for Arm 0, else [z_v0, z_v1]
    view_masks_list: Sequence[np.ndarray],         # [(N, 2), (N, 2)] synchronized with z_views_list!
    proprio_16d: np.ndarray,
    actions: np.ndarray,
    qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    train_ep_mask: np.ndarray,
    chunk_size: int = 8,
    embed_dim: int = 192,
) -> Dict[str, Any]:
    """Build synchronized 2x View-Dropout Motion-Spatial Flow + CALI IDM dataset (STRICT ZERO goal_4d!)."""
    num_views = len(view_masks_list)
    assert num_views >= 1
    use_z_dual = z_views_list is not None
    N = len(actions)
    if use_z_dual:
        assert len(z_views_list) == num_views
        embed_dim = int(z_views_list[0].shape[1])

    zero_goal_4d = np.zeros((N, GOAL_DIM), dtype=np.float32)
    frame_weights, weight_stats = compute_causal_stackcube_sample_weights(
        proprio_16d, actions, ep_starts, ep_lengths,
    )
    num_ep = len(ep_starts)

    def _collect(view_idx: int, is_train: bool):
        f_idxs, prev_idxs, next_idxs, has_nexts = [], [], [], []
        zs, vms, ps, gs, chs, ws = [], [], [], [], [], []
        vm_arr = view_masks_list[view_idx]
        z_arr = z_views_list[view_idx] if use_z_dual else None
        for ep in range(num_ep):
            if bool(train_ep_mask[ep]) != bool(is_train):
                continue
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(L):
                idx = s0 + t
                # Episode-local MotionJEPA prev_idx: idx itself at t=0 -> Delta_phi_0 == 0 identically!
                p_idx = idx if t == 0 else (idx - 1)
                # Episode-local CALI next_idx: idx + 1 if t+1 < L else idx (masked out via has_next=0)
                n_idx = (idx + 1) if (t + 1) < L else idx
                hn = 1.0 if (t + 1) < L else 0.0

                q_cur = qpos[idx, :7]
                chunk = np.zeros((chunk_size, ACTION_DIM), dtype=np.float32)
                for k in range(chunk_size):
                    a_k = actions[s0 + min(t + k, L - 1)]
                    chunk[k, :7] = a_k[:7] - q_cur
                    chunk[k, 7] = a_k[7]
                f_idxs.append(idx)
                prev_idxs.append(p_idx)
                next_idxs.append(n_idx)
                has_nexts.append(hn)
                zs.append(z_arr[idx] if z_arr is not None else np.zeros((embed_dim,), dtype=np.float32))
                vms.append(vm_arr[idx])
                ps.append(proprio_16d[idx])
                gs.append(zero_goal_4d[idx])
                chs.append(chunk)
                ws.append(frame_weights[idx])
        return (
            np.asarray(f_idxs, dtype=np.int64),
            np.asarray(prev_idxs, dtype=np.int64),
            np.asarray(next_idxs, dtype=np.int64),
            np.asarray(has_nexts, dtype=np.float32),
            np.asarray(zs, dtype=np.float32),
            np.asarray(vms, dtype=np.float32),
            np.asarray(ps, dtype=np.float32),
            np.asarray(gs, dtype=np.float32),
            np.asarray(chs, dtype=np.float32),
            np.asarray(ws, dtype=np.float64),
        )

    tr_parts = [_collect(vi, True) for vi in range(num_views)]
    tr_fidx = np.concatenate([x[0] for x in tr_parts], axis=0)
    tr_pidx = np.concatenate([x[1] for x in tr_parts], axis=0)
    tr_nidx = np.concatenate([x[2] for x in tr_parts], axis=0)
    tr_hnext = np.concatenate([x[3] for x in tr_parts], axis=0)
    tr_z = np.concatenate([x[4] for x in tr_parts], axis=0)
    tr_vm = np.concatenate([x[5] for x in tr_parts], axis=0)
    tr_p = np.concatenate([x[6] for x in tr_parts], axis=0)
    tr_g = np.concatenate([x[7] for x in tr_parts], axis=0)
    tr_c = np.concatenate([x[8] for x in tr_parts], axis=0)
    tr_w = np.concatenate([x[9] for x in tr_parts], axis=0)

    va_fidx, va_pidx, va_nidx, va_hnext, va_z, va_vm, va_p, va_g, va_c, _ = _collect(0, False)

    assert np.all(tr_g == 0.0) and np.all(va_g == 0.0), "CRITICAL: Non-zero goal coordinate leaked into StackCube!"
    assert bool(np.all(tr_vm.sum(axis=-1) >= 1.0)) and bool(np.all(va_vm.sum(axis=-1) >= 1.0))

    p_mean = tr_p.mean(axis=0).astype(np.float32)
    p_std = np.maximum(tr_p.std(axis=0), 1e-4).astype(np.float32)
    g_mean = np.zeros(GOAL_DIM, dtype=np.float32)
    g_std = np.ones(GOAL_DIM, dtype=np.float32)

    flat_c = tr_c.reshape(-1, ACTION_DIM)
    a_q01 = np.percentile(flat_c, 1.0, axis=0).astype(np.float32)
    a_q99 = np.percentile(flat_c, 99.0, axis=0).astype(np.float32)
    a_q01[7], a_q99[7] = -1.0, 1.0
    a_q99 = a_q01 + np.maximum(a_q99 - a_q01, 1e-3)

    if use_z_dual:
        z_mean = tr_z.mean(axis=0).astype(np.float32)
        z_std = np.maximum(tr_z.std(axis=0), 1e-4).astype(np.float32)
        tr_z_std = ((tr_z - z_mean) / z_std).astype(np.float32)
        va_z_std = ((va_z - z_mean) / z_std).astype(np.float32)
        raw_z_std = float(tr_z.std(axis=0).mean())
        post_std = float(tr_z_std.std(axis=0).mean())
        assert abs(post_std - 1.0) < 0.02, f"Equal-SNR drift: {post_std}"
    else:
        z_mean = np.zeros((embed_dim,), dtype=np.float32)
        z_std = np.ones((embed_dim,), dtype=np.float32)
        tr_z_std = np.zeros_like(tr_z, dtype=np.float32)
        va_z_std = np.zeros_like(va_z, dtype=np.float32)
        raw_z_std = 0.0
        post_std = 0.0

    return {
        "use_z_dual": bool(use_z_dual),
        "tr_fidx": tr_fidx,
        "tr_pidx": tr_pidx,
        "tr_nidx": tr_nidx,
        "tr_hnext": tr_hnext,
        "va_fidx": va_fidx,
        "va_pidx": va_pidx,
        "va_nidx": va_nidx,
        "va_hnext": va_hnext,
        "tr_z_std": tr_z_std,
        "va_z_std": va_z_std,
        "tr_vm": tr_vm.astype(np.float32),
        "va_vm": va_vm.astype(np.float32),
        "tr_p_norm": ((tr_p - p_mean) / p_std).astype(np.float32),
        "va_p_norm": ((va_p - p_mean) / p_std).astype(np.float32),
        "tr_g_norm": tr_g.astype(np.float32),
        "va_g_norm": va_g.astype(np.float32),
        "tr_chunk": tr_c.astype(np.float32),
        "va_chunk": va_c.astype(np.float32),
        "tr_weights": tr_w,
        "weight_audit": weight_stats,
        "z_mean": z_mean,
        "z_std": z_std,
        "p_mean": p_mean,
        "p_std": p_std,
        "g_mean": g_mean,
        "g_std": g_std,
        "a_q01": a_q01,
        "a_q99": a_q99,
        "chunk_size": int(chunk_size),
        "num_train_views_concatenated": int(num_views),
        "num_train_samples_per_epoch": int(len(tr_fidx)),
        "frac_train_view_dropped": round(float((tr_vm.sum(axis=-1) < 1.5).mean()), 4),
        "raw_z_mean_dim_std": round(raw_z_std, 5),
        "post_norm_z_mean_dim_std": round(post_std, 5),
        "zero_goal_coords_hard_asserted": True,
    }


def _update_ema(ema_model: nn.Module, online_model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_on in zip(ema_model.parameters(), online_model.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)
        for b_ema, b_on in zip(ema_model.buffers(), online_model.buffers()):
            b_ema.data.copy_(b_on.data)


def train_spatial_stackcube_flow(
    data: Dict[str, Any],
    base_patches_bank: torch.Tensor,   # (N_frames, 256, 384) fp16 on GPU (or CPU for unit test)
    hand_patches_bank: torch.Tensor,   # (N_frames, 256, 384) fp16 on GPU (or CPU for unit test)
    pol: SpatialCrossAttnFlowPolicy,
    epochs: int,
    batch_size: int,
    lr: float,
    latent_noise_std: float,
    ode_steps: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    tag: str,
    ema_decay: float = 0.995,
    lambda_cali_idm: float = 0.15,
) -> Tuple[SpatialCrossAttnFlowPolicy, Dict[str, Any]]:
    """Train pre-initialized (REM-P4-3 verified!) Motion-Spatial Flow + CALI Pure-Delta IDM + Model-EMA.

    Saves inference-only `.safetensors` with training-only `cali_idm_*` keys stripped (ZERO test-time cost!).
    """
    set_all_seeds(seed)
    cs = int(data["chunk_size"])
    use_z_dual = bool(data["use_z_dual"])
    q01_f = np.tile(data["a_q01"], cs).astype(np.float32)
    q99_f = np.tile(data["a_q99"], cs).astype(np.float32)
    q01_t = torch.from_numpy(q01_f).to(device).unsqueeze(0)
    q99_t = torch.from_numpy(q99_f).to(device).unsqueeze(0)

    tr_y_flat = torch.from_numpy(data["tr_chunk"].reshape(len(data["tr_chunk"]), -1))
    va_y_flat = torch.from_numpy(data["va_chunk"].reshape(len(data["va_chunk"]), -1))
    tr_y_n = norm_q01_q99_torch(tr_y_flat.to(device), q01_t, q99_t).cpu().view(-1, cs, ACTION_DIM)
    va_y_n = norm_q01_q99_torch(va_y_flat.to(device), q01_t, q99_t).cpu().view(-1, cs, ACTION_DIM)

    assert float(np.abs(data["tr_g_norm"]).max()) == 0.0
    assert float(np.abs(data["va_g_norm"]).max()) == 0.0

    tr_ds = TensorDataset(
        torch.from_numpy(data["tr_fidx"]),
        torch.from_numpy(data["tr_pidx"]),
        torch.from_numpy(data["tr_nidx"]),
        torch.from_numpy(data["tr_hnext"]),
        torch.from_numpy(data["tr_z_std"]),
        torch.from_numpy(data["tr_vm"]),
        torch.from_numpy(data["tr_p_norm"]),
        torch.from_numpy(data["tr_g_norm"]),
        tr_y_n,
    )
    va_ds = TensorDataset(
        torch.from_numpy(data["va_fidx"]),
        torch.from_numpy(data["va_pidx"]),
        torch.from_numpy(data["va_z_std"]),
        torch.from_numpy(data["va_vm"]),
        torch.from_numpy(data["va_p_norm"]),
        torch.from_numpy(data["va_g_norm"]),
        va_y_n,
    )
    samp_gen = torch.Generator().manual_seed(seed + 41)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(data["tr_weights"]),
        num_samples=len(tr_ds),
        replacement=True,
        generator=samp_gen,
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    warmup_ep = min(5, max(1, epochs // 20))

    def _lr_lambda(ep_idx: int) -> float:
        e = ep_idx + 1
        if e <= warmup_ep:
            return float(e) / float(warmup_ep)
        prog = float(e - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema_pol = copy.deepcopy(pol).to(device)
    ema_pol.eval()
    for p in ema_pol.parameters():
        p.requires_grad_(False)

    amp_ok = device.type == "cuda"
    bank_on_dev = base_patches_bank.device == device
    t0 = time.perf_counter()
    best_l1 = float("inf")
    best_source = "ema"
    best_epoch = 0
    best_inf_sd: Optional[Dict[str, torch.Tensor]] = None
    last_flow_mse = 0.0
    last_cali_mse = 0.0
    global_step = 0

    def _fetch(idx_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ib = idx_t.to(device) if bank_on_dev else idx_t
        return (
            base_patches_bank.index_select(0, ib).to(device, non_blocking=True),
            hand_patches_bank.index_select(0, ib).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def _eval_val_ode_l1(model_eval: SpatialCrossAttnFlowPolicy) -> float:
        model_eval.eval()
        errs = []
        gv = torch.Generator(device=device).manual_seed(seed + 777)
        for fi, pi, zb, vmb, pb, gb, y1 in va_loader:
            bt, ht = _fetch(fi)
            bt_prev, ht_prev = _fetch(pi)
            dbt = bt.float() - bt_prev.float()
            dht = ht.float() - ht_prev.float()
            zb = zb.to(device, non_blocking=True)
            vmb = vmb.to(device, non_blocking=True)
            pb = pb.to(device, non_blocking=True)
            gb = gb.to(device, non_blocking=True)
            y1 = y1.to(device, non_blocking=True)
            tids = torch.full((y1.shape[0],), STACKCUBE_TASK_IDX, device=device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                yp = model_eval.sample_chunks(
                    bt, ht, zb, pb, gb,
                    delta_base_tokens=dbt, delta_hand_tokens=dht,
                    task_ids=tids, view_mask=vmb, ode_steps=ode_steps, generator=gv,
                )
            errs.append(float((yp.float() - y1.float()).abs().mean().item()))
        return float(np.mean(errs))

    for ep in range(1, epochs + 1):
        pol.train()
        ls_flow, ls_cali = [], []
        for fi, pi, ni, hnext, zb, vmb, pb, gb, y1 in tr_loader:
            bt, ht = _fetch(fi)
            bt_prev, ht_prev = _fetch(pi)
            dbt = bt.float() - bt_prev.float()
            dht = ht.float() - ht_prev.float()

            hnext = hnext.to(device, non_blocking=True)
            zb = zb.to(device, non_blocking=True)
            vmb = vmb.to(device, non_blocking=True)
            pb = pb.to(device, non_blocking=True)
            gb = gb.to(device, non_blocking=True)
            y1 = y1.to(device, non_blocking=True)
            tids = torch.full((y1.shape[0],), STACKCUBE_TASK_IDX, device=device, dtype=torch.long)

            if use_z_dual and latent_noise_std > 0.0:
                zb = zb + torch.randn_like(zb) * float(latent_noise_std)
            y0 = torch.randn_like(y1)
            t = torch.rand((y1.shape[0],), device=device)
            yt = (1.0 - t.view(-1, 1, 1)) * y0 + t.view(-1, 1, 1) * y1

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                ctx_t = pol.encode_visual_context(
                    bt, ht, zb, pb, gb,
                    delta_base_tokens=dbt, delta_hand_tokens=dht,
                    task_ids=tids, view_mask=vmb,
                )
                vp = pol.predict_velocity_from_context(yt, t, ctx_t)
                loss_flow = (vp.float() - (y1 - y0).float()).pow(2).mean()

                loss_cali = torch.tensor(0.0, device=device, dtype=torch.float32)
                if lambda_cali_idm > 0.0 and pol.cali_idm_head is not None:
                    valid_idx = torch.nonzero(hnext > 0.5, as_tuple=False).squeeze(-1)
                    if valid_idx.numel() > 0:
                        bt_n, ht_n = _fetch(ni)
                        bt_nv = bt_n.index_select(0, valid_idx)
                        ht_nv = ht_n.index_select(0, valid_idx)
                        bt_cv = bt.index_select(0, valid_idx)
                        ht_cv = ht.index_select(0, valid_idx)
                        dbt_nv = bt_nv.float() - bt_cv.float()
                        dht_nv = ht_nv.float() - ht_cv.float()
                        sp_next = pol.encode_spatial_features(
                            bt_nv, ht_nv,
                            delta_base_tokens=dbt_nv, delta_hand_tokens=dht_nv,
                            view_mask=vmb.index_select(0, valid_idx),
                        )
                        h_t_v = ctx_t["h_spatial"].index_select(0, valid_idx)
                        cali_pred = pol.predict_cali_idm(h_t_v, sp_next["h_spatial"])
                        act_tgt = y1.index_select(0, valid_idx)[:, 0, :].float()
                        loss_cali = (cali_pred.float() - act_tgt).pow(2).mean()

                loss = loss_flow + float(lambda_cali_idm) * loss_cali

            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()

            global_step += 1
            eff_decay = min(float(ema_decay), float(1 + global_step) / float(10 + global_step))
            _update_ema(ema_pol, pol, eff_decay)
            ls_flow.append(float(loss_flow.item()))
            ls_cali.append(float(loss_cali.item()))

        sched.step()
        last_flow_mse = float(np.mean(ls_flow))
        last_cali_mse = float(np.mean(ls_cali))

        check_ep = (
            ep in (1, epochs // 2, epochs)
            or (ep % 20 == 0)
            or (ep >= max(1, epochs - 40) and ep % 5 == 0)
        )
        if check_ep:
            vl1_ema = _eval_val_ode_l1(ema_pol)
            vl1_on = _eval_val_ode_l1(pol)
            if vl1_ema <= vl1_on:
                vl1, cand_src, cand_mod = vl1_ema, "ema", ema_pol
            else:
                vl1, cand_src, cand_mod = vl1_on, "online", pol
            if vl1 < best_l1:
                best_l1 = vl1
                best_source = cand_src
                best_epoch = ep
                best_inf_sd = cand_mod.inference_state_dict()
            if ep in (1, 40, 100, 160, epochs):
                print(
                    f"[{tag}] ep={ep:03d}/{epochs} flow_mse={last_flow_mse:.5f} cali_idm={last_cali_mse:.5f} "
                    f"val_ode_l1_ema={vl1_ema:.4f} on={vl1_on:.4f} best={best_l1:.4f}@{best_epoch}({best_source}) "
                    f"({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    assert best_inf_sd is not None
    assert not any(is_cali_training_only_key(k) for k in best_inf_sd.keys()), "Leaked cali_idm_* key into inference ckpt!"

    # Build clean inference-only policy (ZERO cali_idm_head test-time overhead!)
    inf_pol = SpatialCrossAttnFlowPolicy(
        token_dim=pol.token_dim,
        num_keypoints=pol.num_keypoints,
        num_motion_keypoints=pol.num_motion_keypoints,
        d_model=pol.d_model,
        num_heads=pol.blocks[0].self_attn.num_heads,
        num_blocks=len(pol.blocks),
        ffn_dim=pol.blocks[0].ffn[0].out_features,
        embed_dim=pol.embed_dim,
        proprio_dim=pol.proprio_dim,
        goal_dim=pol.goal_dim,
        num_tasks=pol.num_tasks,
        task_emb_dim=pol.task_emb_dim,
        chunk_size=pol.chunk_size,
        action_dim=pol.action_dim,
        dropout=0.10,
        use_cali_idm=False,
    ).to(device)
    inf_pol.load_state_dict(best_inf_sd, strict=True)
    inf_pol.eval()

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    safetensors_save(best_inf_sd, str(tmp))
    tmp.replace(ckpt_path)

    eff_snr = (
        round(float(latent_noise_std) / max(float(data["post_norm_z_mean_dim_std"]), 1e-6), 6)
        if use_z_dual
        else 0.0
    )
    print(
        f"[{tag}] Motion-Spatial+CALI Flow trained {epochs}ep | best_val_ode_l1={best_l1:.4f}@{best_epoch}({best_source}) | "
        f"inf_params={inf_pol.inference_param_count():,} (cali_idm stripped!) ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return inf_pol, {
        "inference_policy_params": int(inf_pol.inference_param_count()),
        "saved_tensor_count": int(len(best_inf_sd)),
        "cali_idm_stripped_for_inference": True,
        "lambda_cali_idm": float(lambda_cali_idm),
        "use_z_dual": use_z_dual,
        "epochs": int(epochs),
        "chunk_size": cs,
        "ode_steps": int(ode_steps),
        "ema_decay": float(ema_decay),
        "best_ckpt_source": best_source,
        "best_ckpt_epoch": int(best_epoch),
        "num_train_views_concatenated": int(data["num_train_views_concatenated"]),
        "num_train_samples_per_epoch": int(data["num_train_samples_per_epoch"]),
        "frac_train_view_dropped": float(data["frac_train_view_dropped"]),
        "latent_noise_std": float(latent_noise_std) if use_z_dual else 0.0,
        "post_norm_z_mean_dim_std": float(data["post_norm_z_mean_dim_std"]),
        "effective_relative_noise_snr": eff_snr,
        "causal_contact_weight_audit": data["weight_audit"],
        "zero_goal_coords_hard_asserted": True,
        "final_train_flow_mse": round(last_flow_mse, 6),
        "final_train_cali_idm_mse": round(last_cali_mse, 6),
        "best_val_ode_l1": round(best_l1, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


# ---------------------------------------------------------------------------
# 5. Pure-Vision Closed-Loop Blind Evaluator (Supports Clean / OOD / Occ / BG-Swap)
# ---------------------------------------------------------------------------

def _apply_eval_perturbation_p8a(
    rgb_uint8: np.ndarray,
    domain: str,
    ep_seed: int,
    step_idx: int,
    camera: str,
) -> np.ndarray:
    if domain == "bg_swap_stress":
        return apply_bg_swap_perturbation(rgb_uint8, bg_seed=int(ep_seed))
    return apply_domain_perturbation(rgb_uint8, domain=domain, ep_seed=ep_seed, step_idx=step_idx, camera=camera)


@torch.no_grad()
def evaluate_spatial_stackcube_domain(
    arm_name: str,
    domain: str,
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    wm: Optional[DualViewSplitDistillS1WorldModel],
    pol: SpatialCrossAttnFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    use_ema: bool,
    k_ema: float,
    k_grip: float,
    grip_window: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Closed-loop blind StackCube-v1 evaluator (STRICT ZERO goal coords, pure-model CUDA timing!)."""
    if wm is not None:
        wm.eval()
    pol.eval()
    assert pol.cali_idm_head is None, "Training-only cali_idm_head must be stripped during evaluation!"
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
    zero_z_t = torch.zeros((1, pol.embed_dim), device=device, dtype=torch.float32)
    task_id_t = torch.full((1,), STACKCUBE_TASK_IDX, device=device, dtype=torch.long)
    amp_ok = device.type == "cuda"

    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=pol.chunk_size,
        action_dim=ACTION_DIM,
        act_low=wrapper.act_low,
        act_high=wrapper.act_high,
        k_ema=k_ema,
        k_grip=k_grip,
        grip_window=grip_window,
        use_ema=use_ema,
    )

    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    nonzero_goal_count = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep_seed in test_seeds:
        st = wrapper.reset(seed=ep_seed)
        funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        gen = torch.Generator(device=device).manual_seed(770000 + ep_seed)
        buf.reset()
        # Reset MotionJEPA previous-frame patch cache cleanly per episode!
        prev_base_patches: Optional[torch.Tensor] = None
        prev_hand_patches: Optional[torch.Tensor] = None
        steps_taken = 0

        for step in range(max_macro_steps):
            need_replan = (step % replan_every == 0)
            if need_replan:
                # Strictly apply CPU domain perturbation BEFORE pure-model GPU timer t0!
                b_rgb = _apply_eval_perturbation_p8a(st["base_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="base_camera")
                h_rgb = _apply_eval_perturbation_p8a(st["hand_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="hand_camera")

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                bt_img = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
                ht_img = torch.from_numpy(h_rgb).to(device).unsqueeze(0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                    both_toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img], dim=0))
                    base_tok = both_toks[0:1]
                    hand_tok = both_toks[1:2]
                    base_p = base_tok[:, 1:, :].float()
                    hand_p = hand_tok[:, 1:, :].float()
                    if prev_base_patches is None or prev_hand_patches is None:
                        delta_b = torch.zeros_like(base_p)
                        delta_h = torch.zeros_like(hand_p)
                    else:
                        delta_b = base_p - prev_base_patches
                        delta_h = hand_p - prev_hand_patches
                    prev_base_patches = base_p
                    prev_hand_patches = hand_p

                    if wm is not None:
                        z_raw = wm.encode_dual_tokens(base_tok, hand_tok, view_mask=None).float()
                        z_std = (z_raw - norm_t["z_mean"]) / norm_t["z_std"]
                    else:
                        z_std = zero_z_t

                    p_raw = torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0)
                    p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]
                    cg_t = zero_cg_t
                    if float(cg_t.abs().max().item()) > 0.0:
                        nonzero_goal_count += 1

                    cand_n = pol.sample_chunks(
                        base_tok, hand_tok, z_std, p_std, cg_t,
                        delta_base_tokens=delta_b, delta_hand_tokens=delta_h,
                        task_ids=task_id_t, view_mask=None,
                        ode_steps=ode_steps, generator=gen,
                    )

                cand_rel = denorm_q01_q99_torch(
                    cand_n.float().reshape(1, -1), norm_t["q01_f"].unsqueeze(0), norm_t["q99_f"].unsqueeze(0)
                ).reshape(pol.chunk_size, ACTION_DIM).detach().cpu().numpy()

                buf.push_relative_chunk(step, st["qpos"][:7], cand_rel)
                act = buf.get_action(step)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(dt_ms)
                all_step_lats_ms.append(dt_ms)
            else:
                act = buf.get_action(step)
                all_step_lats_ms.append(0.0)

            st = wrapper.step_action(act, repeat=ACTION_REPEAT)
            steps_taken += 1
            funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if st["is_success"]:
                break

        row = funnel.summarize(seed=ep_seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken)
        row["task_id"] = "StackCube-v1"
        row["near_stack_under_3cm"] = bool(row["min_cube_to_goal_dist_m"] <= 0.03)
        ep_rows.append(row)

    assert nonzero_goal_count == 0, "CRITICAL: StackCube-v1 leaked non-zero goal coordinate!"
    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    agg = aggregate_pickcube_episodes(f"{arm_name}__StackCube-v1__{domain}", domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    agg["near_stack_under_3cm_count"] = int(sum(1 for e in ep_rows if e["near_stack_under_3cm"]))
    agg["near_stack_under_3cm_rate"] = round(float(np.mean([e["near_stack_under_3cm"] for e in ep_rows])), 4)
    agg["replan_every"] = int(replan_every)
    agg["use_ema"] = bool(use_ema)
    agg["k_ema"] = float(k_ema) if use_ema else 0.0
    agg["k_grip"] = float(k_grip) if use_ema else 0.0
    agg["grip_window"] = int(grip_window) if use_ema else 1
    agg["ode_steps"] = int(ode_steps)
    agg["arm"] = arm_name
    agg["task_id"] = "StackCube-v1"
    agg["zero_goal_pos_enforced"] = True
    return agg


# ---------------------------------------------------------------------------
# 6. Mandatory Anti-Background-Override Audit Probes (`Act-to-BG SNR` + `Fork-Rank`)
# ---------------------------------------------------------------------------

def compute_bg_override_metrics_from_embeddings(
    h_f1_clean: np.ndarray,  # (M, D)
    h_f2_clean: np.ndarray,  # (M, D)
    h_f1_bg1: np.ndarray,    # (M, D)
    h_f2_bg1: np.ndarray,    # (M, D)
    h_f1_bg2: np.ndarray,    # (M, D)
    h_f2_bg2: np.ndarray,    # (M, D)
) -> Dict[str, Any]:
    """Compute exact `Act-to-BG SNR` and `Fork-Rank Geometry Preservation under BG-Swap`.

    Metrics:
      - `act_disp_clean`: mean `||h(s_a, bg0) - h(s_b, bg0)||_2`
      - `act_disp_bg1`:   mean `||h(s_a, bg1) - h(s_b, bg1)||_2`
      - `bg_disp_12`:     mean `0.5 * (||h(s_a, bg1) - h(s_a, bg2)||_2 + ||h(s_b, bg1) - h(s_b, bg2)||_2)`
      - `bg_disp_01`:     mean `0.5 * (||h(s_a, bg0) - h(s_a, bg1)||_2 + ||h(s_b, bg0) - h(s_b, bg1)||_2)`
      - `act_to_bg_snr_bg12`: `act_disp_bg1 / max(bg_disp_12, 1e-8)` (primary Act-to-BG SNR)
      - `act_to_bg_snr_clean_vs_bg1`: `act_disp_clean / max(bg_disp_01, 1e-8)`
      - `median_per_fork_snr_bg12`: median of `d_act_bg1[i] / max(d_bg_12[i], 1e-8)`
      - `cross_bg_within_fork_match_rate`: fraction of counterfactual branches (`2*M`) where
        same-action cross-BG distance `||h(s_a, bg1) - h(s_a, bg2)||_2 < ||h(s_a, bg1) - h(s_b, bg2)||_2`
      - `fork_dist_spearman_clean_vs_bg1`: Spearman rank correlation of per-fork action distances `D_clean` vs `D_bg1`
      - `fork_dist_spearman_bg1_vs_bg2`: Spearman rank correlation of per-fork action distances `D_bg1` vs `D_bg2`
      - `fork_rank_flip_rate_clean_vs_bg1`: fraction of all `C(M, 2)` fork pairs whose distance order flips under BG swap
      - `fork_rank_flip_rate_bg1_vs_bg2`: fraction of all `C(M, 2)` fork pairs whose distance order flips between `bg1` and `bg2`
    """
    a0, b0 = np.asarray(h_f1_clean, dtype=np.float64), np.asarray(h_f2_clean, dtype=np.float64)
    a1, b1 = np.asarray(h_f1_bg1, dtype=np.float64), np.asarray(h_f2_bg1, dtype=np.float64)
    a2, b2 = np.asarray(h_f1_bg2, dtype=np.float64), np.asarray(h_f2_bg2, dtype=np.float64)
    M = len(a0)
    assert M >= 2 and a0.shape == b0.shape == a1.shape == b1.shape == a2.shape == b2.shape

    d_act_0 = np.linalg.norm(a0 - b0, axis=-1)
    d_act_1 = np.linalg.norm(a1 - b1, axis=-1)
    d_act_2 = np.linalg.norm(a2 - b2, axis=-1)

    d_bg_a12 = np.linalg.norm(a1 - a2, axis=-1)
    d_bg_b12 = np.linalg.norm(b1 - b2, axis=-1)
    d_bg_12 = 0.5 * (d_bg_a12 + d_bg_b12)

    d_bg_a01 = np.linalg.norm(a0 - a1, axis=-1)
    d_bg_b01 = np.linalg.norm(b0 - b1, axis=-1)
    d_bg_01 = 0.5 * (d_bg_a01 + d_bg_b01)

    # Cross-BG counterfactual within-fork top-1 retrieval (does action dominate BG swap?)
    d_cross_ab = np.linalg.norm(a1 - b2, axis=-1)
    d_cross_ba = np.linalg.norm(b1 - a2, axis=-1)
    match_a = d_bg_a12 < d_cross_ab
    match_b = d_bg_b12 < d_cross_ba
    cross_bg_match = float(0.5 * (match_a.mean() + match_b.mean()))

    # Pairwise fork-distance rank preservation across all C(M, 2) fork pairs
    def _rank_stats(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            rho = 1.0 if np.allclose(x, y) else 0.0
        else:
            r_val = float(spearmanr(x, y).statistic)
            rho = 0.0 if math.isnan(r_val) else r_val
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        iu = np.triu_indices(M, k=1)
        prod = dx[iu] * dy[iu]
        strict_pairs = np.abs(dx[iu]) > 1e-12
        flips = int(np.sum(prod[strict_pairs] < 0.0))
        denom = int(np.sum(strict_pairs))
        flip_rate = float(flips) / float(max(denom, 1))
        return rho, flip_rate

    rho_01, flip_01 = _rank_stats(d_act_0, d_act_1)
    rho_12, flip_12 = _rank_stats(d_act_1, d_act_2)

    mean_act_0 = float(d_act_0.mean())
    mean_act_1 = float(d_act_1.mean())
    mean_bg_12 = float(d_bg_12.mean())
    mean_bg_01 = float(d_bg_01.mean())
    snr_12 = mean_act_1 / max(mean_bg_12, 1e-8)
    snr_01 = mean_act_0 / max(mean_bg_01, 1e-8)
    med_snr_12 = float(np.median(d_act_1 / np.maximum(d_bg_12, 1e-8)))

    return {
        "num_val_forks": int(M),
        "mean_act_disp_clean": round(mean_act_0, 5),
        "mean_act_disp_bg1": round(mean_act_1, 5),
        "mean_bg_disp_12": round(mean_bg_12, 5),
        "mean_bg_disp_01": round(mean_bg_01, 5),
        "act_to_bg_snr_bg12": round(snr_12, 4),
        "act_to_bg_snr_clean_vs_bg1": round(snr_01, 4),
        "median_per_fork_snr_bg12": round(med_snr_12, 4),
        "cross_bg_within_fork_match_rate": round(cross_bg_match, 4),
        "fork_dist_spearman_clean_vs_bg1": round(rho_01, 4),
        "fork_dist_spearman_bg1_vs_bg2": round(rho_12, 4),
        "fork_rank_flip_rate_clean_vs_bg1": round(flip_01, 4),
        "fork_rank_flip_rate_bg1_vs_bg2": round(flip_12, 4),
    }


@torch.no_grad()
def run_anti_bg_override_fork_audit(
    forks_h5: Path,
    dino_bb: FrozenPretrainedBackbone,
    wms: Dict[str, Optional[DualViewSplitDistillS1WorldModel]],
    arm_policies: Dict[str, SpatialCrossAttnFlowPolicy],
    device: torch.device,
) -> Dict[str, Any]:
    """Run mandatory `Act-to-BG SNR` & `Fork-Rank Geometry Preservation` audit on held-out StackCube val forks.

    Strictly uses held-out 20% val forks from immutable `jepa_ms3_stackcube_forks_p6_224.h5` (seeds < 8000,
    ZERO blind-test seed leakage!).
    """
    assert forks_h5.is_file(), f"Missing immutable StackCube forks HDF5: {forks_h5}"
    forks_sha = sha256_file(forks_h5)
    with h5py.File(forks_h5, "r") as ff:
        ep_seeds = ff["ep_seeds"][:].astype(np.int64)
        assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
        ep_ids = ff["episode_id"][:].astype(np.int64)
        uep = np.unique(ep_ids)
        cut = int(uep[int(len(uep) * 0.80)])
        val_idx = np.where(ep_ids >= cut)[0]

        ctx_b = ff["ctx_base_pixels"][val_idx, -1]  # (M, 224, 224, 3) last ctx frame I_{t-1}
        ctx_h = ff["ctx_hand_pixels"][val_idx, -1]
        f1_b = ff["fut1_base_pixels"][val_idx]
        f1_h = ff["fut1_hand_pixels"][val_idx]
        f2_b = ff["fut2_base_pixels"][val_idx]
        f2_h = ff["fut2_hand_pixels"][val_idx]
        val_seeds = ep_seeds[val_idx]

    M = len(val_idx)
    print(
        f"[p8a:bg_audit] Running Act-to-BG SNR & Fork-Rank BG-Swap audit on {M} held-out StackCube val forks "
        f"(seeds={int(val_seeds.min())}..{int(val_seeds.max())}, sha={forks_sha[:12]})",
        flush=True,
    )

    def _swap_arr(arr: np.ndarray, variant_id: int) -> np.ndarray:
        out = np.empty_like(arr)
        for i in range(len(arr)):
            out[i] = apply_bg_swap_perturbation(arr[i], bg_seed=variant_id)
        return out

    # Three backgrounds: clean (bg0), cool slate blue (bg1=variant 0), warm terracotta (bg2=variant 1)
    pix_by_bg = {
        "bg0": (ctx_b, ctx_h, f1_b, f1_h, f2_b, f2_h),
        "bg1": (
            _swap_arr(ctx_b, 0), _swap_arr(ctx_h, 0),
            _swap_arr(f1_b, 0), _swap_arr(f1_h, 0),
            _swap_arr(f2_b, 0), _swap_arr(f2_h, 0),
        ),
        "bg2": (
            _swap_arr(ctx_b, 1), _swap_arr(ctx_h, 1),
            _swap_arr(f1_b, 1), _swap_arr(f1_h, 1),
            _swap_arr(f2_b, 1), _swap_arr(f2_h, 1),
        ),
    }

    toks_by_bg: Dict[str, Dict[str, np.ndarray]] = {}
    for bg_k, (cb, ch, b1, h1, b2, h2) in pix_by_bg.items():
        toks_by_bg[bg_k] = {
            "ctx_b": encode_images_dinov2_tokens(dino_bb, cb, device, batch_size=32),
            "ctx_h": encode_images_dinov2_tokens(dino_bb, ch, device, batch_size=32),
            "f1_b": encode_images_dinov2_tokens(dino_bb, b1, device, batch_size=32),
            "f1_h": encode_images_dinov2_tokens(dino_bb, h1, device, batch_size=32),
            "f2_b": encode_images_dinov2_tokens(dino_bb, b2, device, batch_size=32),
            "f2_h": encode_images_dinov2_tokens(dino_bb, h2, device, batch_size=32),
        }

    reps: Dict[str, Dict[str, Any]] = {}

    # 1. Raw Frozen DINOv2-Small Appearance `phi` vs MotionJEPA Patch Delta `Delta_phi` (flat pooled comparison)
    def _eval_rep(name: str, fn_extract):
        emb = {}
        for bg_k in ("bg0", "bg1", "bg2"):
            tk = toks_by_bg[bg_k]
            e1, e2 = fn_extract(tk)
            emb[bg_k] = (e1, e2)
        reps[name] = compute_bg_override_metrics_from_embeddings(
            emb["bg0"][0], emb["bg0"][1],
            emb["bg1"][0], emb["bg1"][1],
            emb["bg2"][0], emb["bg2"][1],
        )

    def _raw_phi(tk: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        e1 = np.concatenate([tk["f1_b"][:, 1:].astype(np.float32).reshape(M, -1), tk["f1_h"][:, 1:].astype(np.float32).reshape(M, -1)], axis=-1)
        e2 = np.concatenate([tk["f2_b"][:, 1:].astype(np.float32).reshape(M, -1), tk["f2_h"][:, 1:].astype(np.float32).reshape(M, -1)], axis=-1)
        return e1, e2

    def _raw_delta_phi(tk: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        d1b = (tk["f1_b"][:, 1:].astype(np.float32) - tk["ctx_b"][:, 1:].astype(np.float32)).reshape(M, -1)
        d1h = (tk["f1_h"][:, 1:].astype(np.float32) - tk["ctx_h"][:, 1:].astype(np.float32)).reshape(M, -1)
        d2b = (tk["f2_b"][:, 1:].astype(np.float32) - tk["ctx_b"][:, 1:].astype(np.float32)).reshape(M, -1)
        d2h = (tk["f2_h"][:, 1:].astype(np.float32) - tk["ctx_h"][:, 1:].astype(np.float32)).reshape(M, -1)
        return np.concatenate([d1b, d1h], axis=-1), np.concatenate([d2b, d2h], axis=-1)

    _eval_rep("dinov2_raw_phi_appearance", _raw_phi)
    _eval_rep("dinov2_raw_delta_phi_motion", _raw_delta_phi)

    # 2. Phase 7A Global 192D Dual-View WMs (`Standalone-v7`, `SplitDistill-v7`)
    for wm_label, arm_k in (
        ("p7a_global192d_standalone_v7", "p8a_spatial_standalone_v8"),
        ("p7a_global192d_split_distill_v7", "p8a_spatial_split_distill_v8"),
    ):
        wmo = wms[arm_k]
        if wmo is None:
            continue

        def _enc_wm(tk: Dict[str, np.ndarray], _w=wmo) -> Tuple[np.ndarray, np.ndarray]:
            b1 = torch.from_numpy(tk["f1_b"]).to(device)
            h1 = torch.from_numpy(tk["f1_h"]).to(device)
            b2 = torch.from_numpy(tk["f2_b"]).to(device)
            h2 = torch.from_numpy(tk["f2_h"]).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z1 = _w.encode_dual_tokens(b1, h1, view_mask=None).float().cpu().numpy()
                z2 = _w.encode_dual_tokens(b2, h2, view_mask=None).float().cpu().numpy()
            return z1, z2

        _eval_rep(wm_label, _enc_wm)

    # 3. Phase 8A Learned Motion-Spatial Encoder `h_spatial(phi, Delta_phi)` AND CALI pure-delta `Delta_h_spatial`
    for arm_name, pol in arm_policies.items():
        pol.eval()

        def _enc_p8_state(tk: Dict[str, np.ndarray], _p=pol) -> Tuple[np.ndarray, np.ndarray]:
            cb = torch.from_numpy(tk["ctx_b"][:, 1:]).to(device).float()
            ch = torch.from_numpy(tk["ctx_h"][:, 1:]).to(device).float()
            b1 = torch.from_numpy(tk["f1_b"][:, 1:]).to(device).float()
            h1 = torch.from_numpy(tk["f1_h"][:, 1:]).to(device).float()
            b2 = torch.from_numpy(tk["f2_b"][:, 1:]).to(device).float()
            h2 = torch.from_numpy(tk["f2_h"][:, 1:]).to(device).float()
            sp1 = _p.encode_spatial_features(b1, h1, delta_base_tokens=b1 - cb, delta_hand_tokens=h1 - ch)
            sp2 = _p.encode_spatial_features(b2, h2, delta_base_tokens=b2 - cb, delta_hand_tokens=h2 - ch)
            return sp1["h_spatial"].float().cpu().numpy(), sp2["h_spatial"].float().cpu().numpy()

        def _enc_p8_cali_delta(tk: Dict[str, np.ndarray], _p=pol) -> Tuple[np.ndarray, np.ndarray]:
            cb = torch.from_numpy(tk["ctx_b"][:, 1:]).to(device).float()
            ch = torch.from_numpy(tk["ctx_h"][:, 1:]).to(device).float()
            b1 = torch.from_numpy(tk["f1_b"][:, 1:]).to(device).float()
            h1 = torch.from_numpy(tk["f1_h"][:, 1:]).to(device).float()
            b2 = torch.from_numpy(tk["f2_b"][:, 1:]).to(device).float()
            h2 = torch.from_numpy(tk["f2_h"][:, 1:]).to(device).float()
            sp0 = _p.encode_spatial_features(cb, ch, delta_base_tokens=torch.zeros_like(cb), delta_hand_tokens=torch.zeros_like(ch))
            sp1 = _p.encode_spatial_features(b1, h1, delta_base_tokens=b1 - cb, delta_hand_tokens=h1 - ch)
            sp2 = _p.encode_spatial_features(b2, h2, delta_base_tokens=b2 - cb, delta_hand_tokens=h2 - ch)
            dh1 = (sp1["h_spatial"] - sp0["h_spatial"]).float().cpu().numpy()
            dh2 = (sp2["h_spatial"] - sp0["h_spatial"]).float().cpu().numpy()
            return dh1, dh2

        _eval_rep(f"{arm_name}__h_spatial", _enc_p8_state)
        _eval_rep(f"{arm_name}__cali_delta_h", _enc_p8_cali_delta)

    for rk, rv in reps.items():
        print(
            f"[p8a:bg_audit] {rk:44s} | Act/BG SNR(bg12)={rv['act_to_bg_snr_bg12']:6.2f}x "
            f"(clean/bg1={rv['act_to_bg_snr_clean_vs_bg1']:6.2f}x) | "
            f"CrossBG Match={rv['cross_bg_within_fork_match_rate']*100:5.1f}% | "
            f"ForkRank rho={rv['fork_dist_spearman_clean_vs_bg1']:.3f} flip={rv['fork_rank_flip_rate_clean_vs_bg1']*100:4.1f}%",
            flush=True,
        )

    return {
        "forks_h5": str(forks_h5),
        "forks_sha256": forks_sha,
        "num_val_forks": int(M),
        "val_seed_range": [int(val_seeds.min()), int(val_seeds.max())],
        "zero_blind_leakage": True,
        "bg_swap_orthogonal_to_visual_ood": True,
        "representations": reps,
    }


# ---------------------------------------------------------------------------
# 7. Pooled Statistics & Phase 7A-2 Cross-Comparison Helpers
# ---------------------------------------------------------------------------

def _augment_pooled_with_near3cm(pooled: Dict[str, Any], arm_order: Sequence[str]) -> Dict[str, Any]:
    arms = pooled["arms"]
    for arm in arm_order:
        eps = arms[arm]["episodes"]
        n3 = int(sum(1 for e in eps if bool(e.get("near_stack_under_3cm", False))))
        arms[arm]["near_stack_under_3cm_count"] = n3
        arms[arm]["near_stack_under_3cm_rate"] = round(float(n3) / float(len(eps)), 4)
    pooled["near_stack_under_3cm_paired_stats_n144"] = compute_all_pairwise_stats(
        arms, arm_order, bin_key="near_stack_under_3cm",
    )
    return pooled


def compute_ablation_pooled_n96(
    ablation_by_domain: Dict[str, Dict[str, Any]],
    domains: Sequence[str] = ("clean_id", "partial_occlusion"),
    mode_order: Sequence[str] = ABLATION_MODES_P8A,
) -> Dict[str, Any]:
    pooled_modes: Dict[str, Any] = {}
    for mode in mode_order:
        eps_all, step_ls, rep_ls = [], [], []
        per_dom_sr = {}
        for d_idx, dom in enumerate(domains):
            rec = ablation_by_domain[dom][mode]
            per_dom_sr[dom] = round(float(rec["success_rate"]) * 100.0, 2)
            step_ls.append(float(rec["mean_step_latency_ms"]))
            rep_ls.append(float(rec["mean_replan_latency_ms"]))
            for e in rec["episodes"]:
                e2 = dict(e)
                e2["seed"] = d_idx * 100000 + int(e["seed"])
                eps_all.append(e2)
        agg = aggregate_pickcube_episodes(f"{mode}__pooled2dom_n96", "clean_id+partial_occlusion", eps_all, step_ls, 0.0)
        agg["mean_step_latency_ms"] = round(float(np.mean(step_ls)), 3)
        agg["mean_replan_latency_ms"] = round(float(np.mean(rep_ls)), 3)
        agg["per_domain_sr_pct"] = per_dom_sr
        n3 = int(sum(1 for e in eps_all if bool(e.get("near_stack_under_3cm", False))))
        agg["near_stack_under_3cm_count"] = n3
        agg["near_stack_under_3cm_rate"] = round(float(n3) / float(len(eps_all)), 4)
        pooled_modes[mode] = agg
    return {
        "modes": pooled_modes,
        "paired_stats_n96": compute_all_pairwise_stats(pooled_modes, mode_order),
        "near_stack_under_3cm_paired_stats_n96": compute_all_pairwise_stats(
            pooled_modes, mode_order, bin_key="near_stack_under_3cm",
        ),
    }


def compute_phase8a_vs_phase7a2_comparison(
    eval_by_domain_p8a: Dict[str, Dict[str, Any]],
    pooled_p8a_n144: Dict[str, Any],
    p7a2_report_path: Path,
) -> Optional[Dict[str, Any]]:
    if not p7a2_report_path.is_file():
        return None
    r7 = json.loads(p7a2_report_path.read_text(encoding="utf-8"))
    by_dom: Dict[str, Dict[str, Any]] = {}
    for dom in EVAL_DOMAINS:
        by_dom[dom] = {}
        for a8 in ARM_ORDER_P8A:
            ep8 = eval_by_domain_p8a[dom][a8]["episodes"]
            for a7 in ARM_ORDER_P7A2:
                ep7 = r7["eval_by_domain_n48"][dom][a7]["episodes"]
                by_dom[dom][f"{a8}__vs__{a7}"] = paired_stats_pickcube(a8, a7, ep8, ep7)

    pooled_cmp: Dict[str, Any] = {}
    for a8 in ARM_ORDER_P8A:
        ep8 = pooled_p8a_n144["arms"][a8]["episodes"]
        for a7 in ARM_ORDER_P7A2:
            ep7 = r7["pooled_3domains_n144"]["arms"][a7]["episodes"]
            pooled_cmp[f"{a8}__vs__{a7}"] = paired_stats_pickcube(a8, a7, ep8, ep7)

    p7_summary = {
        "report_path": str(p7a2_report_path),
        "report_sha256": sha256_file(p7a2_report_path),
        "by_domain_n48": {
            dom: {
                a7: {
                    "success_count": r7["eval_by_domain_n48"][dom][a7]["success_count"],
                    "success_rate": r7["eval_by_domain_n48"][dom][a7]["success_rate"],
                    "funnel": r7["eval_by_domain_n48"][dom][a7]["funnel"],
                    "near_stack_under_3cm_rate": r7["eval_by_domain_n48"][dom][a7]["near_stack_under_3cm_rate"],
                    "mean_final_cube_to_goal_dist_m": r7["eval_by_domain_n48"][dom][a7]["mean_final_cube_to_goal_dist_m"],
                    "mean_step_latency_ms": r7["eval_by_domain_n48"][dom][a7]["mean_step_latency_ms"],
                    "mean_replan_latency_ms": r7["eval_by_domain_n48"][dom][a7]["mean_replan_latency_ms"],
                }
                for a7 in ARM_ORDER_P7A2
            }
            for dom in EVAL_DOMAINS
        },
        "pooled_n144": {
            a7: {
                "success_count": r7["pooled_3domains_n144"]["arms"][a7]["success_count"],
                "success_rate": r7["pooled_3domains_n144"]["arms"][a7]["success_rate"],
                "funnel": r7["pooled_3domains_n144"]["arms"][a7]["funnel"],
                "mean_final_cube_to_goal_dist_m": r7["pooled_3domains_n144"]["arms"][a7]["mean_final_cube_to_goal_dist_m"],
                "mean_step_latency_ms": r7["pooled_3domains_n144"]["arms"][a7]["mean_step_latency_ms"],
                "mean_replan_latency_ms": r7["pooled_3domains_n144"]["arms"][a7]["mean_replan_latency_ms"],
            }
            for a7 in ARM_ORDER_P7A2
        },
    }
    return {
        "phase7a2_reference": p7_summary,
        "paired_by_domain_n48": by_dom,
        "paired_pooled_n144": pooled_cmp,
    }


# ---------------------------------------------------------------------------
# 8. End-to-End Main Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 8A: StackCube-v1 Motion-Spatial + CALI IDM + ACT-EMA")
    ap.add_argument("--stackcube-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_stackcube_demos_p7_400_224.h5"))
    ap.add_argument("--stackcube-forks-h5", type=Path, default=DEFAULT_STACKCUBE_FORKS_H5)
    ap.add_argument("--wm-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v7_4task/wm_models"))
    ap.add_argument("--phase7a2-report", type=Path, default=DEFAULT_PHASE7A2_REPORT)
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v8_stackcube"))
    ap.add_argument("--flow-epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--ode-steps", type=int, default=10)
    ap.add_argument("--replan-every", type=int, default=1)
    ap.add_argument("--k-ema", type=float, default=0.05)
    ap.add_argument("--k-grip", type=float, default=0.50)
    ap.add_argument("--grip-window", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lambda-cali-idm", type=float, default=0.15)
    ap.add_argument("--num-keypoints", type=int, default=32)
    ap.add_argument("--num-motion-keypoints", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-blocks", type=int, default=3)
    ap.add_argument("--max-macro-steps", type=int, default=100)
    ap.add_argument("--latent-noise-std", type=float, default=0.08)
    ap.add_argument("--view-dropout-p", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=8200)
    ap.add_argument("--reuse-trained-ckpts", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    t_start_all = time.perf_counter()
    assert_cuda_le_128()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hc6_stack = verify_stackcube_procedural_apache2()

    # 1. Load 400 Procedural Apache-2.0 StackCube-v1 Dual-View Demos (strictly zero blind leakage!)
    assert args.stackcube_h5.is_file(), f"Missing 400-demo StackCube HDF5: {args.stackcube_h5}"
    ds_sha = sha256_file(args.stackcube_h5)
    with h5py.File(args.stackcube_h5, "r") as fd:
        ep_seeds = fd["ep_seeds"][:].astype(np.int64)
        assert_no_blind_seed_leakage_p7(ep_seeds)
        assert "base_pixels" in fd and "hand_pixels" in fd
        base_rgb = fd["base_pixels"][:]
        hand_rgb = fd["hand_pixels"][:]
        actions = fd["actions"][:].astype(np.float32)
        qpos = fd["qpos"][:].astype(np.float32)
        proprio_16d = fd["proprio_16d"][:].astype(np.float32)
        ep_starts = fd["ep_starts"][:].astype(np.int64)
        ep_lengths = fd["ep_lengths"][:].astype(np.int64)

    n_ep = len(ep_starts)
    n_tr = int(n_ep * 0.90)
    train_ep_mask = np.zeros(n_ep, dtype=bool)
    train_ep_mask[:n_tr] = True
    N_frames = int(len(actions))
    print(
        f"[p8a] Loaded {n_ep} StackCube-v1 Dual-View demos ({N_frames} frames, train={n_tr}/val={n_ep-n_tr}, "
        f"seeds={int(ep_seeds.min())}..{int(ep_seeds.max())}, sha={ds_sha[:12]})",
        flush=True,
    )

    # 2. Extract Frozen 22M Apache-2.0 DINOv2-Small Dual-View Tokens (100% Clean, Zero-Aug!)
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_bb)
    t_d = time.perf_counter()
    dino_base = encode_images_dinov2_tokens(dino_bb, base_rgb, device, batch_size=64)
    dino_hand = encode_images_dinov2_tokens(dino_bb, hand_rgb, device, batch_size=64)
    del base_rgb, hand_rgb
    gc.collect()
    print(
        f"[p8a:dino] Encoded {N_frames} clean Dual-View DINOv2 tokens "
        f"({dino_base.nbytes / 1e9:.2f} GB x 2 fp16) in {time.perf_counter()-t_d:.1f}s",
        flush=True,
    )

    # 3. Load & Freeze Immutable Phase 7A Dual-View WMs (Arms 1 & 2; Arm 0 uses NO WM!)
    wms: Dict[str, Optional[DualViewSplitDistillS1WorldModel]] = {}
    wm_shas_before: Dict[str, str] = {}
    wm_ckpt_audit: Dict[str, Dict[str, Any]] = {}
    for arm_name in ARM_ORDER_P8A:
        wm_src = ARM_P8A_WM_SOURCE[arm_name]
        if wm_src is None:
            wms[arm_name] = None
            wm_ckpt_audit[arm_name] = {"wm_source_arm": None, "uses_global_jepa_z_dual": False}
            continue
        wm_file = args.wm_dir / f"{wm_src}.safetensors"
        assert wm_file.is_file(), f"Missing frozen Phase 7A WM checkpoint: {wm_file}"
        wmo = DualViewSplitDistillS1WorldModel(
            token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=False,
        ).to(device)
        wmo.load_state_dict(safetensors_load(str(wm_file)), strict=True)
        assert wmo.inference_param_count() == EXPECTED_INFERENCE_PARAM_COUNT
        wmo.eval()
        for p in wmo.parameters():
            p.requires_grad_(False)
        wms[arm_name] = wmo
        wm_shas_before[arm_name] = module_state_checksum(wmo)
        wm_ckpt_audit[arm_name] = {
            "wm_source_arm": wm_src,
            "uses_global_jepa_z_dual": True,
            "wm_checkpoint_path": str(wm_file),
            "wm_checkpoint_sha256": sha256_file(wm_file),
            "inference_param_count": wmo.inference_param_count(),
        }

    # Synchronized 2x View-Dropout masks shared across ALL 3 arms
    vm_view0 = np.ones((N_frames, 2), dtype=np.float32)
    vm_gen = torch.Generator(device="cpu").manual_seed(args.seed + 102)
    vm_view1 = sample_view_dropout_mask(N_frames, p_drop=args.view_dropout_p, device=torch.device("cpu"), generator=vm_gen).numpy()
    view_masks_2x = [vm_view0, vm_view1]

    @torch.no_grad()
    def _encode_dual_with_mask(wmo: DualViewSplitDistillS1WorldModel, vm_np: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(0, N_frames, 256):
            bb = torch.from_numpy(dino_base[i : i + 256]).to(device)
            hh = torch.from_numpy(dino_hand[i : i + 256]).to(device)
            vm_b = torch.from_numpy(vm_np[i : i + 256]).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
                z_b = wmo.encode_dual_tokens(bb, hh, view_mask=vm_b).float()
            outs.append(z_b.cpu().numpy())
        return np.concatenate(outs, axis=0)

    z_views_by_arm: Dict[str, Optional[List[np.ndarray]]] = {}
    for arm_name in ARM_ORDER_P8A:
        wmo = wms[arm_name]
        if wmo is None:
            z_views_by_arm[arm_name] = None
        else:
            z_views_by_arm[arm_name] = [
                _encode_dual_with_mask(wmo, vm_view0),
                _encode_dual_with_mask(wmo, vm_view1),
            ]

    # Move compact 16x16 fp16 patch banks (~5.26 GB total) onto GPU 2 (ZERO memory duplication for Delta_phi!)
    base_patches_gpu = torch.from_numpy(np.ascontiguousarray(dino_base[:, 1:, :])).to(device)
    hand_patches_gpu = torch.from_numpy(np.ascontiguousarray(dino_hand[:, 1:, :])).to(device)
    del dino_base, dino_hand
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[p8a:mem] Loaded fp16 patch banks on GPU 2: allocated={torch.cuda.memory_allocated(device)/1e6:.0f} MiB",
        flush=True,
    )

    # 4. Train 3 REM-P4-3 Bit-Identical Initialized Motion-Spatial + CALI IDM Flow Policies!
    fl_dir = args.out_dir / "spatial_flow_models"
    flow_meta: Dict[str, Any] = {}
    arm_objs: Dict[str, Tuple[Optional[DualViewSplitDistillS1WorldModel], SpatialCrossAttnFlowPolicy, Dict[str, torch.Tensor]]] = {}
    flow_init_ref: Optional[Dict[str, torch.Tensor]] = None
    flow_init_tensors_equal = 0

    for arm_name in ARM_ORDER_P8A:
        fdata = build_spatial_stackcube_dataset(
            z_views_by_arm[arm_name],
            view_masks_2x,
            proprio_16d,
            actions,
            qpos,
            ep_starts,
            ep_lengths,
            train_ep_mask,
            chunk_size=args.chunk_size,
            embed_dim=192,
        )
        set_all_seeds(args.seed + 700)
        pol_train = SpatialCrossAttnFlowPolicy(
            token_dim=dino_bb.token_dim,
            num_keypoints=args.num_keypoints,
            num_motion_keypoints=args.num_motion_keypoints,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_blocks=args.num_blocks,
            ffn_dim=args.d_model * 4,
            embed_dim=192,
            proprio_dim=PROPRIO_DIM,
            goal_dim=GOAL_DIM,
            num_tasks=NUM_TASK_TOKENS,
            task_emb_dim=32,
            chunk_size=args.chunk_size,
            action_dim=ACTION_DIM,
            dropout=0.10,
            use_cali_idm=True,
        ).to(device)
        if flow_init_ref is None:
            flow_init_ref = {k: v.detach().cpu().clone() for k, v in pol_train.state_dict().items()}
            flow_init_tensors_equal = len(flow_init_ref)
        else:
            assert all(torch.equal(flow_init_ref[k], pol_train.state_dict()[k].detach().cpu()) for k in flow_init_ref), (
                f"REM-P4-3 Motion-Spatial Flow init mismatch on {arm_name}!"
            )

        fp = fl_dir / f"flow_{arm_name}.safetensors"
        if args.reuse_trained_ckpts and fp.is_file():
            pol_inf = SpatialCrossAttnFlowPolicy(
                token_dim=dino_bb.token_dim,
                num_keypoints=args.num_keypoints,
                num_motion_keypoints=args.num_motion_keypoints,
                d_model=args.d_model,
                num_heads=args.num_heads,
                num_blocks=args.num_blocks,
                ffn_dim=args.d_model * 4,
                embed_dim=192,
                proprio_dim=PROPRIO_DIM,
                goal_dim=GOAL_DIM,
                num_tasks=NUM_TASK_TOKENS,
                task_emb_dim=32,
                chunk_size=args.chunk_size,
                action_dim=ACTION_DIM,
                dropout=0.10,
                use_cali_idm=False,
            ).to(device)
            sd_loaded = safetensors_load(str(fp))
            assert not any(is_cali_training_only_key(k) for k in sd_loaded.keys())
            pol_inf.load_state_dict(sd_loaded, strict=True)
            pol_inf.eval()
            use_z = bool(fdata["use_z_dual"])
            fm = {
                "reused_from_disk": True,
                "inference_policy_params": int(pol_inf.inference_param_count()),
                "saved_tensor_count": int(len(sd_loaded)),
                "cali_idm_stripped_for_inference": True,
                "lambda_cali_idm": float(args.lambda_cali_idm),
                "use_z_dual": use_z,
                "epochs": int(args.flow_epochs),
                "chunk_size": int(args.chunk_size),
                "ode_steps": int(args.ode_steps),
                "num_train_views_concatenated": int(fdata["num_train_views_concatenated"]),
                "num_train_samples_per_epoch": int(fdata["num_train_samples_per_epoch"]),
                "frac_train_view_dropped": float(fdata["frac_train_view_dropped"]),
                "latent_noise_std": float(args.latent_noise_std) if use_z else 0.0,
                "post_norm_z_mean_dim_std": float(fdata["post_norm_z_mean_dim_std"]),
                "effective_relative_noise_snr": (
                    round(float(args.latent_noise_std) / max(float(fdata["post_norm_z_mean_dim_std"]), 1e-6), 6)
                    if use_z else 0.0
                ),
                "causal_contact_weight_audit": fdata["weight_audit"],
                "zero_goal_coords_hard_asserted": True,
                "checkpoint_path": str(fp),
                "checkpoint_sha256": sha256_file(fp),
            }
            print(f"[p8a:flow] Loaded trained {fp.name} ({fm['checkpoint_sha256'][:12]})", flush=True)
        else:
            pol_inf, fm = train_spatial_stackcube_flow(
                fdata,
                base_patches_gpu,
                hand_patches_gpu,
                pol_train,
                epochs=args.flow_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                latent_noise_std=args.latent_noise_std,
                ode_steps=args.ode_steps,
                seed=args.seed + 700,
                device=device,
                ckpt_path=fp,
                tag=f"flow_{arm_name}",
                ema_decay=args.ema_decay,
                lambda_cali_idm=args.lambda_cali_idm,
            )
        del pol_train
        flow_meta[arm_name] = fm
        arm_objs[arm_name] = (wms[arm_name], pol_inf, make_goal_flow_norm_tensors(fdata, device))

    del base_patches_gpu, hand_patches_gpu, z_views_by_arm
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[p8a:init] REM-P4-3 Motion-Spatial Flow init VERIFIED: {flow_init_tensors_equal}/{flow_init_tensors_equal} "
        f"bit-identical tensors across ALL 3 arms | post-train GPU alloc={torch.cuda.memory_allocated(device)/1e6:.0f} MiB",
        flush=True,
    )

    # 5. Mandatory Anti-Background-Override Audit Probes (`Act-to-BG SNR` + `Fork-Rank BG-Swap`, val forks < 8000!)
    bg_fork_audit = run_anti_bg_override_fork_audit(
        forks_h5=args.stackcube_forks_h5,
        dino_bb=dino_bb,
        wms=wms,
        arm_policies={a: arm_objs[a][1] for a in ARM_ORDER_P8A},
        device=device,
    )
    torch.cuda.empty_cache()

    # 6. Blind Closed-Loop Evaluation (`8000..8047`, n=48 x 3 domains = 144/arm, replan=1 + ACT-EMA)
    test_seeds = list(BLIND_EVAL_SEEDS)
    eval_by_domain: Dict[str, Dict[str, Any]] = {dom: {} for dom in EVAL_DOMAINS}
    pairwise_by_domain: Dict[str, Dict[str, Any]] = {}
    near3cm_pairwise_by_domain: Dict[str, Dict[str, Any]] = {}

    wrapper = DualViewTabletopEnvWrapper(
        "StackCube-v1", img_size=IMG_SIZE, max_episode_steps=(args.max_macro_steps + 15) * ACTION_REPEAT,
    )
    try:
        for dom in EVAL_DOMAINS:
            for arm_name in ARM_ORDER_P8A:
                wmo, pol, nt = arm_objs[arm_name]
                res = evaluate_spatial_stackcube_domain(
                    arm_name=arm_name,
                    domain=dom,
                    wrapper=wrapper,
                    dino_bb=dino_bb,
                    wm=wmo,
                    pol=pol,
                    norm_t=nt,
                    test_seeds=test_seeds,
                    max_macro_steps=args.max_macro_steps,
                    replan_every=args.replan_every,
                    ode_steps=args.ode_steps,
                    use_ema=True,
                    k_ema=args.k_ema,
                    k_grip=args.k_grip,
                    grip_window=args.grip_window,
                    device=device,
                )
                eval_by_domain[dom][arm_name] = res
                fn = res["funnel"]
                print(
                    f"[p8a:eval] StackCube-v1 | {dom:17s} | {arm_name:29s} | "
                    f"SR={res['success_count']:2d}/48 ({res['success_rate']*100:5.2f}%) "
                    f"R={fn['reached_cube_rate']*100:5.1f}% G={fn['grasped_cube_rate']*100:5.1f}% "
                    f"L={fn['lifted_cube_rate']*100:5.1f}% <3cm={res['near_stack_under_3cm_rate']*100:5.1f}% "
                    f"d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm "
                    f"step={res['mean_step_latency_ms']:4.1f}ms rep={res['mean_replan_latency_ms']:4.1f}ms",
                    flush=True,
                )
            pairwise_by_domain[dom] = compute_all_pairwise_stats(eval_by_domain[dom], ARM_ORDER_P8A)
            near3cm_pairwise_by_domain[dom] = compute_all_pairwise_stats(
                eval_by_domain[dom], ARM_ORDER_P8A, bin_key="near_stack_under_3cm",
            )

        pooled_n144 = _augment_pooled_with_near3cm(
            compute_stackcube_pooled_n144(eval_by_domain, ARM_ORDER_P8A), ARM_ORDER_P8A,
        )

        # 7. Controlled Inference Ablation on Best Arm (`Clean ID n=48` + `Partial Occlusion n=48`)
        best_arm = max(
            ARM_ORDER_P8A,
            key=lambda a: (
                int(pooled_n144["arms"][a]["success_count"]),
                int(eval_by_domain["clean_id"][a]["success_count"]),
                -float(pooled_n144["arms"][a]["mean_final_cube_to_goal_dist_m"]),
            ),
        )
        wmo_b, pol_b, nt_b = arm_objs[best_arm]
        ablation_domains = ("clean_id", "partial_occlusion")
        ablation_by_domain: Dict[str, Dict[str, Any]] = {}
        ablation_pairwise_by_domain: Dict[str, Dict[str, Any]] = {}

        print(f"\n[p8a:ablation] Running 3-mode inference ablation on Best Arm = {best_arm} (Clean ID + Partial Occlusion)", flush=True)
        for dom in ablation_domains:
            res_rep2 = evaluate_spatial_stackcube_domain(
                arm_name=f"{best_arm}__replan2_no_ema",
                domain=dom,
                wrapper=wrapper,
                dino_bb=dino_bb,
                wm=wmo_b,
                pol=pol_b,
                norm_t=nt_b,
                test_seeds=test_seeds,
                max_macro_steps=args.max_macro_steps,
                replan_every=2,
                ode_steps=args.ode_steps,
                use_ema=False,
                k_ema=0.0,
                k_grip=0.0,
                grip_window=1,
                device=device,
            )
            res_rep1_no_ema = evaluate_spatial_stackcube_domain(
                arm_name=f"{best_arm}__replan1_no_ema",
                domain=dom,
                wrapper=wrapper,
                dino_bb=dino_bb,
                wm=wmo_b,
                pol=pol_b,
                norm_t=nt_b,
                test_seeds=test_seeds,
                max_macro_steps=args.max_macro_steps,
                replan_every=1,
                ode_steps=args.ode_steps,
                use_ema=False,
                k_ema=0.0,
                k_grip=0.0,
                grip_window=1,
                device=device,
            )
            res_rep1_ema = eval_by_domain[dom][best_arm]
            ablation_by_domain[dom] = {
                "replan2_no_ema": res_rep2,
                "replan1_no_ema": res_rep1_no_ema,
                "replan1_act_ema": res_rep1_ema,
            }
            ablation_pairwise_by_domain[dom] = compute_all_pairwise_stats(ablation_by_domain[dom], ABLATION_MODES_P8A)
            for mk in ABLATION_MODES_P8A:
                r = ablation_by_domain[dom][mk]
                fn = r["funnel"]
                print(
                    f"[p8a:ablation] {dom:17s} | {mk:16s} | "
                    f"SR={r['success_count']:2d}/48 ({r['success_rate']*100:5.2f}%) "
                    f"R={fn['reached_cube_rate']*100:5.1f}% G={fn['grasped_cube_rate']*100:5.1f}% "
                    f"L={fn['lifted_cube_rate']*100:5.1f}% <3cm={r['near_stack_under_3cm_rate']*100:5.1f}% "
                    f"d={r['mean_final_cube_to_goal_dist_m']*100:5.2f}cm "
                    f"step={r['mean_step_latency_ms']:4.1f}ms rep={r['mean_replan_latency_ms']:4.1f}ms",
                    flush=True,
                )
        ablation_pooled_n96 = compute_ablation_pooled_n96(ablation_by_domain, ablation_domains, ABLATION_MODES_P8A)

        # 8. Distractor / Background-Override Stress Probe (`n=24`, blind seeds `8000..8023` on Best Arm!)
        bg_seeds = list(BG_SWAP_STRESS_SEEDS)
        res_bg_stress = evaluate_spatial_stackcube_domain(
            arm_name=f"{best_arm}__bg_swap_stress",
            domain="bg_swap_stress",
            wrapper=wrapper,
            dino_bb=dino_bb,
            wm=wmo_b,
            pol=pol_b,
            norm_t=nt_b,
            test_seeds=bg_seeds,
            max_macro_steps=args.max_macro_steps,
            replan_every=args.replan_every,
            ode_steps=args.ode_steps,
            use_ema=True,
            k_ema=args.k_ema,
            k_grip=args.k_grip,
            grip_window=args.grip_window,
            device=device,
        )
        clean_24_eps = [e for e in eval_by_domain["clean_id"][best_arm]["episodes"] if int(e["seed"]) in set(bg_seeds)]
        bg_stress_paired_n24 = paired_stats_pickcube(
            f"{best_arm}_bg_swap_n24", f"{best_arm}_clean_n24", res_bg_stress["episodes"], clean_24_eps,
        )
        clean_24_sr = float(np.mean([e["solved"] for e in clean_24_eps]))
        bg_24_sr = float(res_bg_stress["success_rate"])
        retention_pct = round(100.0 * bg_24_sr / max(clean_24_sr, 1e-6), 2) if clean_24_sr > 0 else 0.0
        fn_bg = res_bg_stress["funnel"]
        print(
            f"\n[p8a:bg_stress] Best Arm={best_arm} | BG-Swap Stress (n=24, 8000..8023): "
            f"SR={res_bg_stress['success_count']}/24 ({bg_24_sr*100:.2f}%) vs Clean n=24 ({clean_24_sr*100:.2f}%) | "
            f"Retention={retention_pct:.1f}% | R={fn_bg['reached_cube_rate']*100:.1f}% G={fn_bg['grasped_cube_rate']*100:.1f}% "
            f"L={fn_bg['lifted_cube_rate']*100:.1f}% <3cm={res_bg_stress['near_stack_under_3cm_rate']*100:.1f}% | "
            f"mc_p={bg_stress_paired_n24['mcnemar_exact_p_2sided']:.5g} dist_t={bg_stress_paired_n24['dist_paired_t_p']:.5g}",
            flush=True,
        )
    finally:
        wrapper.close()

    # Verify frozen encoders remained 100% immutable!
    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"
    for arm_name, sha_ref in wm_shas_before.items():
        wmo = wms[arm_name]
        assert wmo is not None and module_state_checksum(wmo) == sha_ref, f"CRITICAL: Frozen WM {arm_name} mutated!"

    vs_p7a2 = compute_phase8a_vs_phase7a2_comparison(eval_by_domain, pooled_n144, args.phase7a2_report)

    print("\n================ PHASE 8A STACKCUBE-V1 MOTION-SPATIAL + CALI + ACT-EMA SUMMARY ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (n=48) ---", flush=True)
        for arm in ARM_ORDER_P8A:
            r = eval_by_domain[dom][arm]
            fn = r["funnel"]
            print(
                f"  {arm:30s} | SR={r['success_count']:2d}/48 ({r['success_rate']*100:5.2f}%) "
                f"R={fn['reached_cube_rate']*100:5.1f}% G={fn['grasped_cube_rate']*100:5.1f}% "
                f"L={fn['lifted_cube_rate']*100:5.1f}% <3cm={r['near_stack_under_3cm_rate']*100:5.1f}% "
                f"d={r['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step/rep={r['mean_step_latency_ms']:.1f}/{r['mean_replan_latency_ms']:.1f}ms",
                flush=True,
            )
    print("--- POOLED ALL 3 DOMAINS (n=144/arm) ---", flush=True)
    for arm in ARM_ORDER_P8A:
        a = pooled_n144["arms"][arm]
        fn = a["funnel"]
        print(
            f"  {arm:30s} | SR={a['success_count']:3d}/144 ({a['success_rate']*100:5.2f}%) "
            f"R={fn['reached_cube_rate']*100:5.1f}% G={fn['grasped_cube_rate']*100:5.1f}% "
            f"L={fn['lifted_cube_rate']*100:5.1f}% <3cm={a['near_stack_under_3cm_rate']*100:5.1f}% "
            f"by_dom={a['per_domain_sr_pct']} step={a['mean_step_latency_ms']:.1f}ms",
            flush=True,
        )
    for pk, pv in pooled_n144["paired_stats_n144"].items():
        print(
            f"  PAIR {pk:64s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp "
            f"mc_p={pv['mcnemar_exact_p_2sided']:.5g} fi_p={pv['fisher_exact_p_2sided']:.5g} "
            f"dist_t={pv['dist_paired_t_p']:.5g}",
            flush=True,
        )

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "8A",
        "task_id": "StackCube-v1",
        "license_tier": "commercial_safe",
        "arms": list(ARM_ORDER_P8A),
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": torch.cuda.get_device_name(device),
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "hc6_stackcube_audit": hc6_stack,
        "dataset_audit": {
            "demos_path": str(args.stackcube_h5),
            "demos_sha256": ds_sha,
            "num_demos": int(n_ep),
            "num_train_demos": int(n_tr),
            "num_val_demos": int(n_ep - n_tr),
            "num_frames": N_frames,
            "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
            "zero_blind_leakage": True,
            "training_frames_ood_augmented": False,
            "training_frames_occluded": False,
        },
        "blind_eval_pool": {
            "seed_start": test_seeds[0],
            "seed_end": test_seeds[-1],
            "n_per_domain": len(test_seeds),
            "n_pooled_3domains": len(test_seeds) * len(EVAL_DOMAINS),
        },
        "architecture_and_contract": {
            "causal_goal_4d_strict_zero_train_and_test": True,
            "zero_privileged_coords_in_sampling_weights": True,
            "zero_aug_all_3_arms": True,
            "motion_jepa_patch_delta_enabled": True,
            "cali_pure_delta_idm_training_only": True,
            "lambda_cali_idm": float(args.lambda_cali_idm),
            "explicit_task_token_stackcube": True,
            "spatial_softmax_appearance_keypoints_per_cam": int(args.num_keypoints),
            "spatial_softmax_motion_keypoints_per_cam": int(args.num_motion_keypoints),
            "spatial_tokens_base": 16,
            "spatial_tokens_hand": 64,
            "spatial_tokens_total": 80,
            "d_model": int(args.d_model),
            "num_heads": int(args.num_heads),
            "num_blocks": int(args.num_blocks),
            "chunk_size": int(args.chunk_size),
            "ode_steps": int(args.ode_steps),
            "replan_every_main": int(args.replan_every),
            "act_ema_enabled_main": True,
            "act_ema_k_arm": float(args.k_ema),
            "act_ema_k_grip": float(args.k_grip),
            "act_ema_grip_window": int(args.grip_window),
            "view_dropout_p": float(args.view_dropout_p),
            "equal_snr_target_arms_1_2": float(args.latent_noise_std),
        },
        "rem_p4_3_identical_init": {
            "spatial_flow_tensors_equal_across_all_3_arms": int(flow_init_tensors_equal),
        },
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "frozen_wm_encoders": wm_ckpt_audit,
        "frozen_wm_checksums_unchanged": True,
        "flow_training": flow_meta,
        "anti_bg_override_fork_audit": bg_fork_audit,
        "eval_by_domain_n48": eval_by_domain,
        "pairwise_by_domain_n48": pairwise_by_domain,
        "near_stack_under_3cm_pairwise_by_domain_n48": near3cm_pairwise_by_domain,
        "pooled_3domains_n144": pooled_n144,
        "inference_ablation_best_arm": {
            "best_arm": best_arm,
            "domains": list(ablation_domains),
            "modes": list(ABLATION_MODES_P8A),
            "by_domain_n48": ablation_by_domain,
            "pairwise_by_domain_n48": ablation_pairwise_by_domain,
            "pooled_clean_plus_occ_n96": ablation_pooled_n96,
        },
        "bg_swap_stress_probe_n24": {
            "best_arm": best_arm,
            "seed_range": [bg_seeds[0], bg_seeds[-1]],
            "n": len(bg_seeds),
            "clean_id_n24_sr": round(clean_24_sr, 4),
            "bg_swap_stress_n24": res_bg_stress,
            "task_retention_vs_clean_pct": retention_pct,
            "paired_stats_bg_swap_vs_clean_n24": bg_stress_paired_n24,
        },
        "vs_phase7a2_global192d": vs_p7a2,
        "total_elapsed_s": round(time.perf_counter() - t_start_all, 2),
    }
    out_json = args.out_dir / "phase8a_spatial_stackcube_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p8a] Saved {out_json} (total={report['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
