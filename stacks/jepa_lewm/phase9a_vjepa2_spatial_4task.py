#!/usr/bin/env python3
"""Phase 9A: 4-Task Real-Time Motion-Spatial Generalist + Official MIT V-JEPA 2-AC Dense 80-Token Distillation.

Unifies all 4 commercial-safe procedural ManiSkill 3 tabletop tasks (`PushCube-v1`, `PullCube-v1`,
`PickCube-v1`, `StackCube-v1`, `29,625` verified demo frames) in a single ultra-fast `< 15-20 ms`
KV-cached `SpatialCrossAttnFlowPolicyV9` with:

  1. Real Official MIT `V-JEPA 2-AC ViT-g` (`1.32B`, SHA-256 `0b5e3c4b...`) Dense `80`-Token Split-View
     Teacher Extraction (`4x4 = 16` base tokens + `8x8 = 64` hand tokens = `80 x 1408-D` fp16),
     asserting exact checkpoint SHA-256 and identical pre-/post-encoding frozen parameter checksum,
     caching cleanly under `--cache-dir`, and immediately freeing the 1.32B teacher before policy training!
  2. Fast Real-Time `SpatialCrossAttnFlowPolicyV9`:
       - `FastSpatialFlowDecoderBlockV9`: pre-projects static cross-attention `K, V` ONCE per replan
         (`precompute_kv(spatial_kv)`), runs fused `F.scaled_dot_product_attention` with NaN-safe
         dropped-view boolean masking, and integrates velocity with a 4-step Midpoint / RK2 ODE solver.
       - Inference-safe `PatchSpatialRMSNorm` (`patch_inst_norm`, per-image channel-spatial RMS/Instance
         norm blended via learnable `sigmoid(logit)` initialized ~0.5) on appearance patches `bp_m`/`hp_m`
         BEFORE `SpatialSoftmax2D` & token projections (attenuating extreme `visual_ood` illumination/contrast
         shifts while keeping static `Delta_phi == 0` exact zero!).
       - Training-only Dense `80`-Token Split-View `V-JEPA 2-AC` spatial & motion distillation heads
         (`vjepa2_spatial_distill_head`, `vjepa2_motion_distill_head`), instantiated strictly LAST after
         `cali_idm_head` (preserving exact `REM-P4-3` RNG init order for all inference tensors!) and
         100% stripped at inference via `is_p9a_training_only_key(k)` -> ZERO test-time `1.32B` overhead!
  3. Strictly Zero-Leakage Orthogonal Photometric & Motion-Gated Token Regularization:
       - `apply_orthogonal_global_photometric_jitter(rgb_uint8, rng)`: purely global per-channel scalar
         transform ONLY (brightness, contrast, saturation, warm/cool channel balance, 10% subtle desat).
         ZERO sinusoidal waves, ZERO directional gradients, ZERO Gaussian sensor noise, ZERO outer-margin
         geometric distractors, ZERO `_BG_SWAP_PALETTE` colors or chroma border masking!
       - `perturb_static_background_tokens(bp, hp, dbp, dhp, rng_or_generator)`: purely unsupervised via
         `||Delta_phi_t||` (zero privileged masks!), applying independent random unit-sphere affine shifts
         to low-motion static patches (`m_i < median(m)`) ONLY + global token-space style affine jitter
         (`scale ~ U[0.88, 1.12]`, `shift ~ N(0, 0.10)`) + `10%` spatial patch feature dropout, paired with
         CALI Cross-Perturbation Invariance Loss `L_invar = (1 - cos(h_spatial_pert, h_spatial_clean.detach())).mean()`.
  4. Fair 3-Arm 4-Task Controlled Experiment (`REM-P4-3` bit-identical inference init across ALL 3 arms,
     equal `2x` View-Dropout sample budget per epoch, 1:1:1:1 task balance + causal contact weighting on
     `StackCube-v1`, tightened `0.012..0.032 m` PickCube-only causal goal gate, `0.000%` goal coords on
     `PushCube-v1` / `PullCube-v1` / `StackCube-v1`, pure spatial `embed_dim=0`):
       - Arm 0 (`p9a_spatial_zeroaug_v9`):       Motion-Spatial + CALI, Zero-Aug (`use_orthoreg=False, lambda_vjepa2=0.0`)
       - Arm 1 (`p9a_spatial_orthoreg_v9`):      Motion-Spatial + CALI + Zero-Leakage OrthoReg (`use_orthoreg=True, lambda_invar=0.25, lambda_vjepa2=0.0`)
       - Arm 2 (`p9a_spatial_vjepa2_distill_v9`): Motion-Spatial + CALI + OrthoReg + Dense 80-Tok V-JEPA2-AC Distill (`use_orthoreg=True, lambda_invar=0.25, lambda_vjepa2=0.35`)
  5. Apples-to-Apples `stride=1` `MotionJEPA Delta_phi` Temporal Stride Alignment across `replan2_no_ema`,
     `replan1_no_ema`, and `replan1_act_ema` + Full 4-Task Blind Eval (`1,728` eps), `StackCube-v1` BG-Swap
     Stress across ALL 3 arms (`72` eps), Stride-Aligned Ablation (`48` eps), and 4-Task Held-Out Val Fork
     Anti-BG-Override Audits (`seeds < 8000`)!
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path("/content/embodied-workspace/stacks/jepa_lewm"),
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_4task_dualview_phase6 import (  # noqa: E402
    COMMERCIAL_SAFE_PHASE6_TASKS,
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
from phase6a_4task_dualview import (  # noqa: E402
    DEFAULT_VJEPA2_CKPT,
    FINGER_HOLD_MAX_M_P6,
    FINGER_HOLD_MIN_M_P6,
    FOUR_TASKS,
    GOAL_DIM,
    TASK_TO_IDX,
    compute_causal_goal_feature_p6_np,
)
from phase7a_stackcube_precision import (  # noqa: E402
    compute_causal_stackcube_sample_weights,
    compute_stackcube_pooled_n144,
)
from phase8a_spatial_stackcube import (  # noqa: E402
    ABLATION_MODES_P8A,
    BG_SWAP_STRESS_SEEDS,
    AbsoluteChunkEnsembleBuffer,
    SpatialSoftmax2D,
    _ada_modulate,
    apply_bg_swap_perturbation,
    compute_bg_override_metrics_from_embeddings,
    compute_patch_delta_bounded,
)
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    build_2d_sincos_pos_embed,
    module_state_checksum,
)
from vjepa2_ac_phase3b import (  # noqa: E402
    assert_cuda_le_128,
    encode_images_vjepa2,
    encoder_bf16_checksum,
    load_real_vjepa2_ac,
    set_all_seeds,
)
from vjepa2_s2_s1_phase4b import encode_images_dinov2_tokens, norm_q01_q99_torch  # noqa: E402

# ---------------------------------------------------------------------------
# Phase 9A Canonical Constants & Arm Specifications
# ---------------------------------------------------------------------------

EXPECTED_VJEPA2_CKPT_SHA256 = "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b"
EXPECTED_DINOV2_MODEL_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
VJEPA2_EMBED_DIM = 1408
NUM_BASE_SPATIAL_TOKENS = 16   # 4x4
NUM_HAND_SPATIAL_TOKENS = 64   # 8x8
NUM_TOTAL_SPATIAL_TOKENS = NUM_BASE_SPATIAL_TOKENS + NUM_HAND_SPATIAL_TOKENS  # 80
NUM_TASK_TOKENS = len(FOUR_TASKS)  # 4

ARM_ORDER_P9A: Tuple[str, ...] = (
    "p9a_spatial_zeroaug_v9",
    "p9a_spatial_orthoreg_v9",
    "p9a_spatial_vjepa2_distill_v9",
)

ARM_CONFIGS_P9A: Dict[str, Dict[str, Any]] = {
    "p9a_spatial_zeroaug_v9": {
        "use_orthoreg": False,
        "lambda_invar": 0.0,
        "lambda_vjepa2": 0.0,
        "label": "Arm 0: 4-Task Motion-Spatial + CALI (Zero-Aug)",
    },
    "p9a_spatial_orthoreg_v9": {
        "use_orthoreg": True,
        "lambda_invar": 0.25,
        "lambda_vjepa2": 0.0,
        "label": "Arm 1: + Zero-Leakage Ortho Global-Photo & Motion-Gated BG Reg",
    },
    "p9a_spatial_vjepa2_distill_v9": {
        "use_orthoreg": True,
        "lambda_invar": 0.25,
        "lambda_vjepa2": 0.35,
        "label": "Arm 2: + Dense 80-Tok Split-View V-JEPA 2-AC ViT-g Distill",
    },
}

ABLATION_MODES_P9A: Tuple[str, ...] = ABLATION_MODES_P8A

TASK_MAX_MACRO_STEPS_P9A: Dict[str, int] = {
    "PushCube-v1": 65,
    "PullCube-v1": 65,
    "PickCube-v1": 80,
    "StackCube-v1": 100,
}

DEFAULT_4TASK_DEMO_FILES: Dict[str, str] = {
    "PushCube-v1": "jepa_ms3_pushcube_demos_p6_dv_224.h5",
    "PullCube-v1": "jepa_ms3_pullcube_demos_p6_dv_224.h5",
    "PickCube-v1": "jepa_ms3_pickcube_demos_p4_224.h5",
    "StackCube-v1": "jepa_ms3_stackcube_demos_p7_400_224.h5",
}

DEFAULT_4TASK_FORK_FILES: Dict[str, str] = {
    "PushCube-v1": "jepa_ms3_pushcube_forks_p6_dv_224.h5",
    "PullCube-v1": "jepa_ms3_pullcube_forks_p6_dv_224.h5",
    "PickCube-v1": "jepa_ms3_pickcube_forks_p4_224.h5",
    "StackCube-v1": "jepa_ms3_stackcube_forks_p6_224.h5",
}


def is_p9a_training_only_key(key: str) -> bool:
    """Return True iff state_dict key belongs to a training-only head (100% stripped at inference)."""
    return key.startswith(("cali_idm_", "vjepa2_spatial_distill_", "vjepa2_motion_distill_"))


def inference_state_checksum(sd: Dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over sorted inference-only tensors."""
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        if is_p9a_training_only_key(k):
            continue
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Strictly Zero-Leakage Orthogonal Photometric & Motion-Gated Token Reg
# ---------------------------------------------------------------------------

def sample_orthogonal_photometric_params(rng: np.random.Generator) -> Dict[str, Any]:
    """Sample strictly global per-channel scalar photometric parameters.

    HARD ZERO-LEAKAGE GUARANTEE (orthogonal to `visual_ood.py` & `apply_bg_swap_perturbation`):
      - Global brightness `[0.78, 1.24]`
      - Global contrast `[0.80, 1.24]`
      - Global saturation `[0.75, 1.25]`
      - Subtle warm/cool per-channel balance `[0.92, 1.08]`
      - 10% probability subtle desaturation mix (`mix ~ U[0.15, 0.35]`)
      - ZERO sinusoidal `sin/cos` texture waves
      - ZERO directional linear spatial gradients
      - ZERO Gaussian sensor noise
      - ZERO outer-margin geometric shapes (rects/circles) or occluders
      - ZERO `_BG_SWAP_PALETTE` colors or chroma/border masking
    """
    brightness = float(rng.uniform(0.78, 1.24))
    contrast = float(rng.uniform(0.80, 1.24))
    saturation = float(rng.uniform(0.75, 1.25))
    # Subtle warm/cool channel balance strictly within [0.92, 1.08]
    warm_shift = float(rng.uniform(-0.08, 0.08))
    g_shift = float(rng.uniform(-0.04, 0.04))
    ch_balance = (
        float(np.clip(1.0 + warm_shift, 0.92, 1.08)),
        float(np.clip(1.0 + g_shift, 0.92, 1.08)),
        float(np.clip(1.0 - warm_shift, 0.92, 1.08)),
    )
    desat_mix = float(rng.uniform(0.15, 0.35)) if float(rng.random()) < 0.10 else 0.0
    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "channel_balance": ch_balance,
        "desat_mix": desat_mix,
    }


def apply_orthogonal_global_photometric_jitter(
    rgb_uint8: np.ndarray,
    rng: np.random.Generator,
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Apply strictly global per-channel scalar photometric jitter to a `(H, W, 3)` uint8 image.

    Mathematically pixel-position independent (`f(r, g, b)` depends ONLY on global image statistics
    and channel scalars — NEVER on `(x, y)` coordinates, NEVER adds noise, NEVER draws shapes,
    NEVER uses `_BG_SWAP_PALETTE` or chroma masks).
    """
    assert rgb_uint8.ndim == 3 and rgb_uint8.shape[2] == 3 and rgb_uint8.dtype == np.uint8, (
        f"Expected (H, W, 3) uint8 RGB image, got {rgb_uint8.shape} {rgb_uint8.dtype}"
    )
    p = params if params is not None else sample_orthogonal_photometric_params(rng)
    img = rgb_uint8.astype(np.float32) / 255.0

    # 1. Global brightness scalar
    img = img * float(p["brightness"])
    # 2. Global contrast around global spatial-channel mean
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * float(p["contrast"]) + mean_rgb
    # 3. Global saturation around Rec.601 luminance
    gray = (0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2])[..., None]
    img = (img - gray) * float(p["saturation"]) + gray
    # 4. Subtle warm/cool per-channel balance [0.92, 1.08]
    bal = np.asarray(p["channel_balance"], dtype=np.float32).reshape(1, 1, 3)
    img = img * bal
    # 5. Optional 10%-chance subtle global desaturation mix
    dm = float(p.get("desat_mix", 0.0))
    if dm > 0.0:
        gray2 = (0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2])[..., None]
        img = (1.0 - dm) * img + dm * gray2

    out = np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out)


def make_orthogonal_photojitter_copy_array(
    pixels_uint8: np.ndarray,
    seed: int,
    ep_starts: Optional[np.ndarray] = None,
    ep_lengths: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create episode-consistent orthogonal global photometric jitter copy of `(N, H, W, 3)` uint8 frames.

    Applying one sampled global photometric profile per episode keeps consecutive frames `(I_{t-1}, I_t)`
    temporally coherent so `MotionJEPA Delta_phi` continues to cancel static background cleanly!
    """
    rng = np.random.default_rng(int(seed))
    out = np.empty_like(pixels_uint8)
    if ep_starts is not None and ep_lengths is not None:
        for s0, L in zip(ep_starts, ep_lengths):
            s0_i, L_i = int(s0), int(L)
            ep_params = sample_orthogonal_photometric_params(rng)
            for t in range(L_i):
                out[s0_i + t] = apply_orthogonal_global_photometric_jitter(
                    pixels_uint8[s0_i + t], rng=rng, params=ep_params,
                )
    else:
        for i in range(len(pixels_uint8)):
            out[i] = apply_orthogonal_global_photometric_jitter(pixels_uint8[i], rng=rng)
    return out


def _rand_uniform_tensor(
    shape: Tuple[int, ...],
    low: float,
    high: float,
    device: torch.device,
    rng_or_generator: Any = None,
) -> torch.Tensor:
    if isinstance(rng_or_generator, np.random.Generator):
        arr = rng_or_generator.uniform(low, high, size=shape).astype(np.float32)
        return torch.from_numpy(arr).to(device=device)
    gen = rng_or_generator if isinstance(rng_or_generator, torch.Generator) else None
    u = torch.rand(shape, device=device, dtype=torch.float32, generator=gen)
    return float(low) + (float(high) - float(low)) * u


def _randn_tensor(
    shape: Tuple[int, ...],
    device: torch.device,
    rng_or_generator: Any = None,
) -> torch.Tensor:
    if isinstance(rng_or_generator, np.random.Generator):
        arr = rng_or_generator.standard_normal(size=shape).astype(np.float32)
        return torch.from_numpy(arr).to(device=device)
    gen = rng_or_generator if isinstance(rng_or_generator, torch.Generator) else None
    return torch.randn(shape, device=device, dtype=torch.float32, generator=gen)


def perturb_static_background_tokens(
    bp: torch.Tensor,                      # (B, 256, C) base appearance patch tokens
    hp: torch.Tensor,                      # (B, 256, C) hand appearance patch tokens
    dbp: torch.Tensor,                     # (B, 256, C) base frame-to-frame patch delta Delta_phi
    dhp: torch.Tensor,                     # (B, 256, C) hand frame-to-frame patch delta Delta_phi
    rng_or_generator: Any = None,
    *,
    style_scale_range: Tuple[float, float] = (0.88, 1.12),
    style_shift_std: float = 0.10,
    bg_shift_amp_range: Tuple[float, float] = (0.12, 0.38),
    bg_scale_range: Tuple[float, float] = (0.86, 1.14),
    patch_dropout_p: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Purely unsupervised motion-gated static-background token regularization (ZERO privileged masks!).

    For each camera independently:
      1. Computes per-patch motion magnitude `m_i = ||Delta_phi_i||_2` (strictly from observable `Delta_phi`).
      2. Masks low-motion static patches (`m_i < median(m)` when frame has non-zero motion) and applies
         an independent random unit-sphere affine shift ONLY to those static background patches.
      3. Applies global token-space style affine jitter (`scale ~ U[0.88, 1.12]`, `shift ~ N(0, 0.10)`).
      4. Applies `10%` spatial patch feature dropout.
    """
    def _perturb_view(p: torch.Tensor, dp: torch.Tensor) -> torch.Tensor:
        orig_dtype = p.dtype
        pf = p.float()
        dpf = dp.float()
        B, N_p, C = pf.shape
        dev = pf.device

        # 1. Purely unsupervised motion magnitude m_i = ||Delta_phi_i||_2
        m = dpf.norm(dim=-1)  # (B, N_p)
        med = m.median(dim=-1, keepdim=True).values  # (B, 1)
        m_max = m.max(dim=-1, keepdim=True).values  # (B, 1)
        has_motion = (m_max > 1e-6)  # (B, 1)
        # Mask low-motion static patches (`m <= med` and strictly below peak motion so ties at m==0 are properly masked!)
        static_mask = ((m <= med) & (m < m_max) & has_motion).float().unsqueeze(-1)  # (B, N_p, 1)

        # 2. Independent random unit-sphere affine shift on static background patches ONLY
        u_dir = F.normalize(_randn_tensor((B, 1, C), dev, rng_or_generator), dim=-1, eps=1e-6)
        tok_norm = pf.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp(min=1e-3)
        bg_amp = _rand_uniform_tensor((B, 1, 1), bg_shift_amp_range[0], bg_shift_amp_range[1], dev, rng_or_generator)
        bg_scale = _rand_uniform_tensor((B, 1, 1), bg_scale_range[0], bg_scale_range[1], dev, rng_or_generator)
        pf_bg = pf * (1.0 + static_mask * (bg_scale - 1.0)) + static_mask * (u_dir * tok_norm * bg_amp)

        # 3. Global token-space style affine jitter: scale ~ U[0.88, 1.12], shift ~ N(0, 0.10)
        if style_scale_range[0] != 1.0 or style_scale_range[1] != 1.0:
            g_scale = _rand_uniform_tensor((B, 1, C), style_scale_range[0], style_scale_range[1], dev, rng_or_generator)
        else:
            g_scale = torch.ones((B, 1, C), device=dev, dtype=torch.float32)
        if style_shift_std > 0.0:
            g_shift = _randn_tensor((B, 1, C), dev, rng_or_generator) * float(style_shift_std)
        else:
            g_shift = torch.zeros((B, 1, C), device=dev, dtype=torch.float32)
        pf_styled = pf_bg * g_scale + g_shift

        # 4. Spatial patch feature dropout (10%)
        if patch_dropout_p > 0.0:
            keep = (_rand_uniform_tensor((B, N_p, 1), 0.0, 1.0, dev, rng_or_generator) >= float(patch_dropout_p)).float()
            pf_out = pf_styled * keep
        else:
            pf_out = pf_styled

        return pf_out.to(dtype=orig_dtype)

    return _perturb_view(bp, dbp), _perturb_view(hp, dhp)


# ---------------------------------------------------------------------------
# 2. Fast Real-Time SpatialCrossAttnFlowPolicyV9 (KV-Cached SDPA + RK2-4 + PatchRMSNorm)
# ---------------------------------------------------------------------------

class PatchSpatialRMSNorm(nn.Module):
    """Inference-safe per-image channel-spatial RMS/Instance norm blended via learnable gate (~0.5 init).

    Normalizes each image's `(N_patches, C)` patch grid per channel over spatial patches (`dim=1`),
    blending `(1 - g) * x + g * norm(x)` with `g = sigmoid(gate_logit)` initialized at `0.5`.
    Preserves exact `0` on dropped camera views (`x == 0 -> out == 0` identically).
    """

    def __init__(self, dim: int, eps: float = 1e-5, init_gate_logit: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.scale = nn.Parameter(torch.ones(1, 1, self.dim, dtype=torch.float32))
        self.gate_logit = nn.Parameter(torch.full((1, 1, self.dim), float(init_gate_logit), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mu = xf.mean(dim=1, keepdim=True)
        xc = xf - mu
        rms = xc.pow(2).mean(dim=1, keepdim=True).add(self.eps).sqrt()
        x_norm = (xc / rms) * self.scale.float()
        gate = torch.sigmoid(self.gate_logit.float())
        out = (1.0 - gate) * xf + gate * x_norm
        return out.to(dtype=x.dtype)


class FastSpatialFlowDecoderBlockV9(nn.Module):
    """Fast KV-cached AdaLN/FiLM Action-Chunk Self-Attn + Spatial Cross-Attn (SDPA) + FFN block.

    Upgrades Phase 8A `SpatialFlowDecoderBlock`:
      - Pre-projects static cross-attention `K, V` ONCE per replan via `precompute_kv(spatial_kv)`.
      - Runs fused `F.scaled_dot_product_attention` with NaN-safe dropped-view boolean masking
        (passing `attn_mask=None` when all camera views are active for peak Flash/SDPA throughput!).
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.10,
    ):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model={d_model} must be divisible by num_heads={num_heads}"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.dropout_p = float(dropout)

        # Action-chunk self-attention (fused SDPA)
        self.norm1 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.sa_qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.sa_out = nn.Linear(self.d_model, self.d_model)
        self.drop1 = nn.Dropout(dropout)

        # Static-KV spatial cross-attention (precomputable K, V + fused SDPA)
        self.norm2 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.kv_norm = nn.LayerNorm(self.d_model)
        self.ca_q = nn.Linear(self.d_model, self.d_model)
        self.ca_kv = nn.Linear(self.d_model, 2 * self.d_model)
        self.ca_out = nn.Linear(self.d_model, self.d_model)
        self.drop2 = nn.Dropout(dropout)

        # FFN
        self.norm3 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_dim), self.d_model),
            nn.Dropout(dropout),
        )

        # AdaLN/FiLM modulation (shift=0, scale=0, gate=1 at step 0)
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.d_model, 9 * self.d_model),
        )
        nn.init.zeros_(self.ada_ln[1].weight)
        init_bias = torch.zeros(9 * self.d_model, dtype=torch.float32)
        init_bias[2 * self.d_model : 3 * self.d_model] = 1.0
        init_bias[5 * self.d_model : 6 * self.d_model] = 1.0
        init_bias[8 * self.d_model : 9 * self.d_model] = 1.0
        with torch.no_grad():
            self.ada_ln[1].bias.copy_(init_bias)

    def precompute_kv(self, spatial_kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project static `(B, 80, d_model)` spatial tokens into `(k, v)` of shape `(B, H, 80, Dh)` ONCE per replan."""
        B, S, _D = spatial_kv.shape
        kv_n = self.kv_norm(spatial_kv)
        kv_proj = self.ca_kv(kv_n)
        k, v = kv_proj.chunk(2, dim=-1)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def forward(
        self,
        x: torch.Tensor,                                              # (B, L, d_model)
        spatial_kv: Optional[torch.Tensor],                           # (B, 80, d_model) or None if precomputed_kv given
        cond: torch.Tensor,                                           # (B, d_model)
        key_padding_mask: Optional[torch.Tensor] = None,              # (B, 80) bool True=masked/ignored
        precomputed_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sdpa_attn_mask: Optional[torch.Tensor] = None,                # (B, 1, 1, 80) bool True=attend
    ) -> torch.Tensor:
        B, L, _D = x.shape
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_ln(cond).chunk(9, dim=-1)
        drop_p = self.dropout_p if self.training else 0.0

        # 1. Action-chunk Self-Attention via fused SDPA
        q1_in = _ada_modulate(self.norm1(x), s1, sc1)
        qkv = self.sa_qkv(q1_in).view(B, L, 3, self.num_heads, self.head_dim)
        sa_q = qkv[:, :, 0].transpose(1, 2)
        sa_k = qkv[:, :, 1].transpose(1, 2)
        sa_v = qkv[:, :, 2].transpose(1, 2)
        sa_ctx = F.scaled_dot_product_attention(sa_q, sa_k, sa_v, attn_mask=None, dropout_p=drop_p)
        sa_out = self.sa_out(sa_ctx.transpose(1, 2).reshape(B, L, self.d_model))
        x = x + g1.unsqueeze(1).to(dtype=sa_out.dtype) * self.drop1(sa_out)

        # 2. Static-KV Spatial Cross-Attention via fused SDPA
        q2_in = _ada_modulate(self.norm2(x), s2, sc2)
        ca_q = self.ca_q(q2_in).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        if precomputed_kv is not None:
            ca_k, ca_v = precomputed_kv
            if ca_k.dtype != ca_q.dtype:
                ca_k = ca_k.to(dtype=ca_q.dtype)
                ca_v = ca_v.to(dtype=ca_q.dtype)
        else:
            assert spatial_kv is not None, "Either spatial_kv or precomputed_kv must be provided!"
            ca_k, ca_v = self.precompute_kv(spatial_kv.to(dtype=ca_q.dtype))

        attn_mask: Optional[torch.Tensor] = sdpa_attn_mask
        if attn_mask is None and key_padding_mask is not None:
            # PyTorch SDPA bool mask: True = attend, False = ignore (inverse of MHA key_padding_mask!)
            attn_mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)
        ca_ctx = F.scaled_dot_product_attention(ca_q, ca_k, ca_v, attn_mask=attn_mask, dropout_p=drop_p)
        ca_out = self.ca_out(ca_ctx.transpose(1, 2).reshape(B, L, self.d_model))
        x = x + g2.unsqueeze(1).to(dtype=ca_out.dtype) * self.drop2(ca_out)

        # 3. FFN
        q3_in = _ada_modulate(self.norm3(x), s3, sc3)
        ff_out = self.ffn(q3_in)
        x = x + g3.unsqueeze(1).to(dtype=ff_out.dtype) * ff_out
        return x


class SpatialCrossAttnFlowPolicyV9(nn.Module):
    """Phase 9A Fast 4-Task Motion-Spatial Cross-Attention Policy with KV-Cached SDPA, RK2-4 ODE,
    PatchSpatialRMSNorm, CALI Pure-Delta IDM, & Training-Only Dense 80-Token V-JEPA 2-AC Distillation.

    All inference tensors are 100% identical across Arms 0, 1, and 2 (`REM-P4-3` bit-identical init).
    Training-only heads (`cali_idm_head`, `vjepa2_spatial_distill_head`, `vjepa2_motion_distill_head`)
    are instantiated strictly LAST and 100% stripped at inference via `is_p9a_training_only_key(k)`.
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
        embed_dim: int = 0,
        proprio_dim: int = PROPRIO_DIM,
        goal_dim: int = GOAL_DIM,
        num_tasks: int = NUM_TASK_TOKENS,
        task_emb_dim: int = 32,
        chunk_size: int = 8,
        action_dim: int = ACTION_DIM,
        dropout: float = 0.10,
        use_cali_idm: bool = True,
        use_vjepa2_distill: bool = False,
        vjepa2_dim: int = VJEPA2_EMBED_DIM,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_keypoints = int(num_keypoints)
        self.num_motion_keypoints = int(num_motion_keypoints)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_blocks = int(num_blocks)
        self.ffn_dim = int(ffn_dim)
        self.embed_dim = int(embed_dim)
        self.proprio_dim = int(proprio_dim)
        self.goal_dim = int(goal_dim)
        self.num_tasks = int(num_tasks)
        self.task_emb_dim = int(task_emb_dim)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.flat_act_dim = self.chunk_size * self.action_dim
        self.num_base_tokens = NUM_BASE_SPATIAL_TOKENS   # 16 (4x4)
        self.num_hand_tokens = NUM_HAND_SPATIAL_TOKENS   # 64 (8x8)
        self.num_spatial_tokens = NUM_TOTAL_SPATIAL_TOKENS  # 80
        self.vjepa2_dim = int(vjepa2_dim)

        # Inference-safe Patch-Token Spatial RMS/Instance Norm (gate init ~0.5) on appearance patches ONLY
        self.patch_inst_norm = PatchSpatialRMSNorm(self.token_dim, eps=1e-5, init_gate_logit=0.0)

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

        # Pure visual-spatial state summary `h_spatial` (ZERO proprio/goal shortcut!)
        kp_total_dim = 4 * num_keypoints + 4 * num_motion_keypoints
        self.spatial_state_proj = nn.Sequential(
            nn.LayerNorm(d_model + kp_total_dim),
            nn.Linear(d_model + kp_total_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Explicit 4-task embedding + causal goal_4d contract encoder
        self.task_embedding = nn.Embedding(self.num_tasks, self.task_emb_dim)
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )

        # Global static conditioning (clean pure spatial: embed_dim=0 by default!)
        static_in_dim = proprio_dim + 32 + self.task_emb_dim + kp_total_dim + 2 + self.embed_dim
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

        # Fast KV-cached SDPA AdaLN/FiLM Cross-Attention Flow Decoder blocks
        self.blocks = nn.ModuleList([
            FastSpatialFlowDecoderBlockV9(d_model=d_model, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(self.num_blocks)
        ])

        # Final AdaLN output head -> velocity field v_theta(y_t, t) of shape (B, chunk_size, action_dim)
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_head = nn.Linear(d_model, action_dim)

        # ---------------- TRAINING-ONLY HEADS (STRICTLY LAST; 100% STRIPPED AT INFERENCE!) ----------------
        # 1. CALI pure-delta inverse dynamics head (takes ONLY Delta_h = h_{t+1} - h_t)
        if use_cali_idm:
            self.cali_idm_head: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, action_dim),
            )
        else:
            self.cali_idm_head = None

        # 2. Dense 80-token Split-View V-JEPA 2-AC Spatial & Motion Distillation Heads (STRICTLY AFTER cali_idm!)
        if use_vjepa2_distill:
            self.vjepa2_spatial_distill_head: Optional[nn.Linear] = nn.Linear(d_model, self.vjepa2_dim)
            self.vjepa2_motion_distill_head: Optional[nn.Linear] = nn.Linear(d_model, self.vjepa2_dim)
        else:
            self.vjepa2_spatial_distill_head = None
            self.vjepa2_motion_distill_head = None

    def inference_param_count(self) -> int:
        return int(sum(p.numel() for n, p in self.named_parameters() if not is_p9a_training_only_key(n)))

    def inference_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not is_p9a_training_only_key(k)
        }

    @staticmethod
    def _strip_cls(tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] == 257:
            return tokens[:, 1:, :]
        assert tokens.shape[1] == 256, f"Expected 256 or 257 DINOv2 tokens, got {tuple(tokens.shape)}"
        return tokens

    def encode_spatial_features(
        self,
        base_tokens: torch.Tensor,                         # (B, 257 or 256, 384)
        hand_tokens: torch.Tensor,                         # (B, 257 or 256, 384)
        delta_base_tokens: Optional[torch.Tensor] = None,  # (B, 257 or 256, 384) or None -> zeros
        delta_hand_tokens: Optional[torch.Tensor] = None,  # (B, 257 or 256, 384) or None -> zeros
        view_mask: Optional[torch.Tensor] = None,          # (B, 2) [mb, mh]
    ) -> Dict[str, Any]:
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

        all_views_active = view_mask is None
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

        # Mask BOTH appearance phi AND motion delta Delta_phi before normalization/projection -> zero dropped-view grad!
        bp_m = self.patch_inst_norm(bp * mb_tok) * mb_tok
        hp_m = self.patch_inst_norm(hp * mh_tok) * mh_tok
        dbp_m = compute_patch_delta_bounded(dbp * mb_tok) * mb_tok
        dhp_m = compute_patch_delta_bounded(dhp * mh_tok) * mh_tok

        # 1a. Full 16x16 Appearance Keypoints (32 kp/cam)
        kp_base = self.base_kp(bp_m) * mb.view(B, 1)
        kp_hand = self.hand_kp(hp_m) * mh.view(B, 1)

        # 1b. Full 16x16 MotionJEPA Patch-Delta Keypoints (16 kp/cam; exact zero on static Delta_phi == 0!)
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
        # Fast-path: pass None to SDPA when all views are active (zero mask overhead, zero NaN!)
        sdpa_attn_mask = None if all_views_active else (~key_padding_mask).unsqueeze(1).unsqueeze(2)

        # 3. Pure visual-spatial summary `h_spatial` (for CALI pure-delta IDM, OrthoReg L_invar, & BG-override audits)
        n_active = (~key_padding_mask).sum(dim=1, keepdim=True).clamp(min=1).float()
        kv_mean = spatial_kv.float().sum(dim=1) / n_active
        h_spatial = self.spatial_state_proj(
            torch.cat([kv_mean, kp_base.float(), kp_hand.float(), kp_m_base.float(), kp_m_hand.float()], dim=-1)
        )

        return {
            "spatial_kv": spatial_kv,
            "key_padding_mask": key_padding_mask,
            "sdpa_attn_mask": sdpa_attn_mask,
            "all_views_active": all_views_active,
            "kp_base": kp_base,
            "kp_hand": kp_hand,
            "kp_m_base": kp_m_base,
            "kp_m_hand": kp_m_hand,
            "h_spatial": h_spatial,
            "vm": vm,
        }

    def predict_cali_idm(self, h_spatial_t: torch.Tensor, h_spatial_next: torch.Tensor) -> torch.Tensor:
        """CALI pure-delta IDM: predicts action strictly from `Delta_h = h_{t+1} - h_t` (NO static shortcut!)."""
        assert self.cali_idm_head is not None, "CALI IDM head is training-only and stripped in inference mode!"
        delta_h = (h_spatial_next - h_spatial_t).float()
        return self.cali_idm_head(delta_h)

    def encode_visual_context(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        prop_norm: torch.Tensor,
        goal_norm: torch.Tensor,
        delta_base_tokens: Optional[torch.Tensor] = None,
        delta_hand_tokens: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        z_dual_std: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Precompute spatial KV tokens, per-block K/V projections, keypoints, `h_spatial`, and static cond ONCE."""
        sp = self.encode_spatial_features(
            base_tokens,
            hand_tokens,
            delta_base_tokens=delta_base_tokens,
            delta_hand_tokens=delta_hand_tokens,
            view_mask=view_mask,
        )
        B = prop_norm.shape[0]
        dev = prop_norm.device
        if task_ids is None:
            tids = torch.zeros((B,), device=dev, dtype=torch.long)
        else:
            tids = task_ids.to(device=dev, dtype=torch.long).reshape(B)
        task_emb = self.task_embedding(tids).float()

        parts = [
            prop_norm.float(),
            self.goal_encoder(goal_norm.float()),
            task_emb,
            sp["kp_base"].float(),
            sp["kp_hand"].float(),
            sp["kp_m_base"].float(),
            sp["kp_m_hand"].float(),
            sp["vm"].float(),
        ]
        if self.embed_dim > 0:
            if z_dual_std is None:
                parts.append(torch.zeros((B, self.embed_dim), device=dev, dtype=torch.float32))
            else:
                parts.append(z_dual_std.float())

        sp["static_cond"] = self.static_cond_mlp(torch.cat(parts, dim=-1))
        # Pre-project static cross-attention K, V ONCE per replan across all blocks!
        sp["precomputed_kvs"] = [blk.precompute_kv(sp["spatial_kv"]) for blk in self.blocks]
        return sp

    def predict_velocity_from_context(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        ctx: Dict[str, Any],
    ) -> torch.Tensor:
        if y_t.ndim == 2:
            y_seq = y_t.view(y_t.shape[0], self.chunk_size, self.action_dim)
        else:
            y_seq = y_t

        cond = ctx["static_cond"] + self.time_proj(self.time_emb(t.float()))
        h_in = self.act_in_proj(y_seq)
        h = h_in + self.chunk_pos_emb.to(dtype=h_in.dtype)
        cond_d = cond.to(dtype=h.dtype)
        pre_kvs = ctx.get("precomputed_kvs")
        sdpa_mask = ctx.get("sdpa_attn_mask")
        kpm = None if (ctx.get("all_views_active", False) or sdpa_mask is not None) else ctx.get("key_padding_mask")
        spatial_kv = None if pre_kvs is not None else ctx["spatial_kv"].to(dtype=h.dtype)

        for idx, blk in enumerate(self.blocks):
            pkv = pre_kvs[idx] if pre_kvs is not None else None
            h = blk(
                h,
                spatial_kv,
                cond_d,
                key_padding_mask=kpm,
                precomputed_kv=pkv,
                sdpa_attn_mask=sdpa_mask,
            )

        sh_f, sc_f = self.final_ada(cond_d).chunk(2, dim=-1)
        h = _ada_modulate(self.final_norm(h), sh_f, sc_f)
        return self.out_head(h)

    def forward(
        self,
        y_t: torch.Tensor,
        t: torch.Tensor,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        prop_norm: torch.Tensor,
        goal_norm: torch.Tensor,
        delta_base_tokens: Optional[torch.Tensor] = None,
        delta_hand_tokens: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        z_dual_std: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx = self.encode_visual_context(
            base_tokens,
            hand_tokens,
            prop_norm,
            goal_norm,
            delta_base_tokens=delta_base_tokens,
            delta_hand_tokens=delta_hand_tokens,
            task_ids=task_ids,
            view_mask=view_mask,
            z_dual_std=z_dual_std,
        )
        return self.predict_velocity_from_context(y_t, t, ctx)

    @torch.no_grad()
    def sample_chunks(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        prop_norm: torch.Tensor,
        goal_norm: torch.Tensor,
        delta_base_tokens: Optional[torch.Tensor] = None,
        delta_hand_tokens: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
        view_mask: Optional[torch.Tensor] = None,
        z_dual_std: Optional[torch.Tensor] = None,
        ode_steps: int = 4,
        ode_solver: str = "rk2",
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Fast KV-cached ODE integration (default: 4-step Midpoint / RK2 solver)."""
        B = base_tokens.shape[0]
        dev = base_tokens.device
        ctx = self.encode_visual_context(
            base_tokens,
            hand_tokens,
            prop_norm,
            goal_norm,
            delta_base_tokens=delta_base_tokens,
            delta_hand_tokens=delta_hand_tokens,
            task_ids=task_ids,
            view_mask=view_mask,
            z_dual_std=z_dual_std,
        )
        y = torch.randn(
            (B, self.chunk_size, self.action_dim),
            device=dev,
            generator=generator,
            dtype=torch.float32,
        ) * float(noise_scale)
        n_steps = max(1, int(ode_steps))
        dt = 1.0 / float(n_steps)

        if ode_solver == "rk2":
            for k in range(n_steps):
                t0 = torch.full((B,), k * dt, device=dev, dtype=torch.float32)
                v1 = self.predict_velocity_from_context(y, t0, ctx).float()
                y_mid = y + 0.5 * dt * v1
                t_mid = torch.full((B,), (k + 0.5) * dt, device=dev, dtype=torch.float32)
                v_mid = self.predict_velocity_from_context(y_mid, t_mid, ctx).float()
                y = y + dt * v_mid
        elif ode_solver == "euler":
            for k in range(n_steps):
                tv = torch.full((B,), (k + 0.5) * dt, device=dev, dtype=torch.float32)
                v = self.predict_velocity_from_context(y, tv, ctx).float()
                y = y + dt * v
        else:
            raise ValueError(f"Unsupported ode_solver={ode_solver!r}; expected 'rk2' or 'euler'")
        return y


# ---------------------------------------------------------------------------
# 3. Dense 80-Token Split-View Masked V-JEPA 2-AC Distillation Loss
# ---------------------------------------------------------------------------

def _split_view_masked_token_align_loss(
    pred_tok: torch.Tensor,  # (B, 80, 1408)
    tgt_tok: torch.Tensor,   # (B, 80, 1408)
    mb: torch.Tensor,        # (B, 16) float {0, 1}
    mh: torch.Tensor,        # (B, 64) float {0, 1}
    l1_weight: float = 0.25,
) -> torch.Tensor:
    """Compute view-balanced masked `(1 - cos) + 0.25 * smooth_l1` on L2-normalized dense tokens.

    Guarantees EXACT ZERO gradient on any dropped camera view (`mb == 0` or `mh == 0`) and
    balances `base` (16 tokens) and `hand` (64 tokens) 50/50 when both views are active!
    """
    p_n = F.normalize(pred_tok.float(), dim=-1, eps=1e-6)
    t_n = F.normalize(tgt_tok.detach().float(), dim=-1, eps=1e-6)
    cos_err = 1.0 - (p_n * t_n).sum(dim=-1)  # (B, 80)
    sl1_err = F.smooth_l1_loss(p_n, t_n, reduction="none", beta=0.1).mean(dim=-1)  # (B, 80)
    per_tok = cos_err + float(l1_weight) * sl1_err  # (B, 80)

    err_b = per_tok[:, :NUM_BASE_SPATIAL_TOKENS] * mb
    err_h = per_tok[:, NUM_BASE_SPATIAL_TOKENS:] * mh

    cnt_b = mb.sum()
    cnt_h = mh.sum()
    has_b = (cnt_b > 0.5).float()
    has_h = (cnt_h > 0.5).float()
    loss_b = (err_b.sum() / cnt_b.clamp(min=1.0)) * has_b
    loss_h = (err_h.sum() / cnt_h.clamp(min=1.0)) * has_h
    denom = (has_b + has_h).clamp(min=1.0)
    return (loss_b + loss_h) / denom


def compute_dense_vjepa2_spatial_distill_loss(
    pol: SpatialCrossAttnFlowPolicyV9,
    student_kv_t: torch.Tensor,                        # (B, 80, d_model)
    teacher_tok_t: torch.Tensor,                       # (B, 80, 1408)
    view_mask: torch.Tensor,                           # (B, 2) [mb, mh]
    *,
    student_kv_next: Optional[torch.Tensor] = None,    # (B, 80, d_model)
    teacher_tok_next: Optional[torch.Tensor] = None,   # (B, 80, 1408)
    has_next: Optional[torch.Tensor] = None,           # (B,) float {0, 1}
    motion_weight: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Dense 80-token Split-View Masked V-JEPA 2-AC spatial & motion-delta distillation loss.

    - Aligns static spatial tokens `student_kv_t` -> `teacher_tok_t` strictly masked by
      `view_mask[:, 0]` on `base` tokens `[:, :16, :]` and `view_mask[:, 1]` on `hand` tokens `[:, 16:, :]`.
    - Aligns motion-delta spatial tokens `student_kv_{t+1} - student_kv_t` -> `teacher_tok_{t+1} - teacher_tok_t`
      masked by BOTH `view_mask` AND `has_next`!
    - Strictly prevents Phase 6A's view-mismatch trap (ZERO gradient on dropped camera views!).
    """
    assert pol.vjepa2_spatial_distill_head is not None and pol.vjepa2_motion_distill_head is not None, (
        "V-JEPA 2-AC distillation heads are training-only and not present in inference mode!"
    )
    B, S, _D = student_kv_t.shape
    assert S == NUM_TOTAL_SPATIAL_TOKENS, f"Expected 80 spatial tokens, got {S}"
    vm = view_mask.to(device=student_kv_t.device, dtype=torch.float32)
    mb = vm[:, 0:1].expand(B, NUM_BASE_SPATIAL_TOKENS)
    mh = vm[:, 1:2].expand(B, NUM_HAND_SPATIAL_TOKENS)
    tok_mask = torch.cat([mb, mh], dim=1).unsqueeze(-1)  # (B, 80, 1)

    # Static spatial alignment (mask student input AND per-token loss -> exact 0 grad on dropped view!)
    stu_t_m = student_kv_t.float() * tok_mask
    pred_static = pol.vjepa2_spatial_distill_head(stu_t_m)
    loss_static = _split_view_masked_token_align_loss(pred_static, teacher_tok_t, mb, mh, l1_weight=0.25)

    # Motion-delta spatial alignment (masked by BOTH view_mask AND has_next!)
    loss_motion = torch.tensor(0.0, device=student_kv_t.device, dtype=torch.float32)
    if (
        student_kv_next is not None
        and teacher_tok_next is not None
        and float(motion_weight) > 0.0
    ):
        hn = (
            has_next.to(device=student_kv_t.device, dtype=torch.float32).view(B, 1)
            if has_next is not None
            else torch.ones((B, 1), device=student_kv_t.device, dtype=torch.float32)
        )
        mb_m = mb * hn
        mh_m = mh * hn
        tok_mask_m = torch.cat([mb_m, mh_m], dim=1).unsqueeze(-1)
        delta_stu = (student_kv_next.float() - student_kv_t.float()) * tok_mask_m
        delta_tgt = teacher_tok_next.detach().float() - teacher_tok_t.detach().float()
        pred_motion = pol.vjepa2_motion_distill_head(delta_stu)
        loss_motion = _split_view_masked_token_align_loss(pred_motion, delta_tgt, mb_m, mh_m, l1_weight=0.25)

    total = loss_static + float(motion_weight) * loss_motion
    return total, {
        "static_loss": float(loss_static.detach().item()),
        "motion_loss": float(loss_motion.detach().item()),
    }


# ---------------------------------------------------------------------------
# 4. Real MIT V-JEPA 2-AC ViT-g Dense 80-Token Extraction & Caching
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_vjepa2_dense80_splitview_tokens(
    encoder: nn.Module,
    base_rgb: np.ndarray,   # (N, 224, 224, 3) uint8
    hand_rgb: np.ndarray,   # (N, 224, 224, 3) uint8
    device: torch.device,
    batch_size: int = 32,
    chunk_frames: int = 2048,
    out_array: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract dense `80 x 1408-D` fp16 split-view V-JEPA 2-AC tokens (`16` base 4x4 + `64` hand 8x8)."""
    N = int(len(base_rgb))
    assert len(hand_rgb) == N, f"Mismatched base ({N}) vs hand ({len(hand_rgb)}) frame counts!"
    out = (
        out_array
        if out_array is not None
        else np.empty((N, NUM_TOTAL_SPATIAL_TOKENS, VJEPA2_EMBED_DIM), dtype=np.float16)
    )
    t0 = time.perf_counter()
    for i in range(0, N, chunk_frames):
        j = min(N, i + chunk_frames)
        b_grid = encode_images_vjepa2(encoder, base_rgb[i:j], device=device, batch_size=batch_size, pool_grid=4)["grid"]
        h_grid = encode_images_vjepa2(encoder, hand_rgb[i:j], device=device, batch_size=batch_size, pool_grid=8)["grid"]
        assert b_grid.shape == (j - i, NUM_BASE_SPATIAL_TOKENS, VJEPA2_EMBED_DIM)
        assert h_grid.shape == (j - i, NUM_HAND_SPATIAL_TOKENS, VJEPA2_EMBED_DIM)
        out[i:j, :NUM_BASE_SPATIAL_TOKENS, :] = b_grid
        out[i:j, NUM_BASE_SPATIAL_TOKENS:, :] = h_grid
        if isinstance(out, np.memmap):
            out.flush()
        print(
            f"[p9a:vjepa2] Extracted dense 80-tok split-view {j}/{N} frames "
            f"({100.0 * j / N:5.1f}%, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return out


def load_or_extract_vjepa2_dense80_bank(
    vjepa2_ckpt: Path,
    base_rgb: np.ndarray,
    hand_rgb: np.ndarray,
    dataset_signature: str,
    cache_dir: Optional[Path],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load cached or extract real official MIT V-JEPA 2-AC ViT-g dense 80-token bank (memmap-backed) & free 1.32B VRAM."""
    N = int(len(base_rgb))
    cache_npy = (cache_dir / "vjepa2_dense80_4task_fp16.npy") if cache_dir is not None else None
    cache_meta = (cache_dir / "vjepa2_dense80_4task_fp16.meta.json") if cache_dir is not None else None

    if cache_npy is not None and cache_meta is not None and cache_npy.is_file() and cache_meta.is_file():
        try:
            cm = json.loads(cache_meta.read_text(encoding="utf-8"))
            if (
                cm.get("ckpt_sha256") == EXPECTED_VJEPA2_CKPT_SHA256
                and cm.get("dataset_signature") == dataset_signature
                and int(cm.get("num_frames", -1)) == N
            ):
                arr = np.load(str(cache_npy), mmap_mode="r")
                if arr.shape == (N, NUM_TOTAL_SPATIAL_TOKENS, VJEPA2_EMBED_DIM) and arr.dtype == np.float16:
                    print(
                        f"[p9a:vjepa2] Loaded memmap cached dense 80-tok V-JEPA2-AC teacher bank from {cache_npy} "
                        f"({arr.nbytes / 1e9:.2f} GB fp16, sha={EXPECTED_VJEPA2_CKPT_SHA256[:12]})",
                        flush=True,
                    )
                    return arr, {**cm, "loaded_from_cache": True}
        except Exception as exc:
            print(f"[p9a:vjepa2] Cache invalid ({exc}); re-extracting cleanly...", flush=True)

    t0 = time.perf_counter()
    encoder, predictor, vjepa_meta = load_real_vjepa2_ac(vjepa2_ckpt, device=device)
    assert vjepa_meta["ckpt_sha256"] == EXPECTED_VJEPA2_CKPT_SHA256, (
        f"CRITICAL: V-JEPA 2-AC checkpoint SHA-256 mismatch! "
        f"got={vjepa_meta['ckpt_sha256']} expected={EXPECTED_VJEPA2_CKPT_SHA256}"
    )
    enc_sha_before = encoder_bf16_checksum(encoder)
    tmp_npy: Optional[Path] = None
    out_arr: Optional[np.ndarray] = None
    if cache_npy is not None:
        cache_npy.parent.mkdir(parents=True, exist_ok=True)
        tmp_npy = cache_npy.with_suffix(".tmp.npy")
        out_arr = np.lib.format.open_memmap(
            str(tmp_npy),
            mode="w+",
            dtype=np.float16,
            shape=(N, NUM_TOTAL_SPATIAL_TOKENS, VJEPA2_EMBED_DIM),
        )
    bank = extract_vjepa2_dense80_splitview_tokens(
        encoder, base_rgb, hand_rgb, device=device, batch_size=batch_size, out_array=out_arr,
    )
    enc_sha_after = encoder_bf16_checksum(encoder)
    assert enc_sha_after == enc_sha_before, "CRITICAL: 1.01B V-JEPA 2-AC frozen encoder mutated during extraction!"

    # Immediately free 1.32B V-JEPA 2-AC encoder + predictor from VRAM!
    del encoder, predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bank_nbytes = int(bank.nbytes)
    meta_out = {
        "backbone_mode": vjepa_meta["backbone_mode"],
        "license": "MIT",
        "license_tier": "commercial_safe",
        "ckpt_path": str(vjepa2_ckpt),
        "ckpt_sha256": vjepa_meta["ckpt_sha256"],
        "ckpt_sha256_verified": True,
        "encoder_params": int(vjepa_meta["encoder_params"]),
        "predictor_params": int(vjepa_meta["predictor_params"]),
        "total_params": int(vjepa_meta["total_params"]),
        "encoder_frozen_sha256_before": enc_sha_before,
        "encoder_frozen_sha256_after": enc_sha_after,
        "encoder_frozen_checksum_unchanged": True,
        "freed_before_policy_training": True,
        "dataset_signature": dataset_signature,
        "num_frames": N,
        "token_shape": [N, NUM_TOTAL_SPATIAL_TOKENS, VJEPA2_EMBED_DIM],
        "base_grid": "4x4=16",
        "hand_grid": "8x8=64",
        "dtype": "float16",
        "bank_gb": round(bank_nbytes / 1e9, 3),
        "extract_s": round(time.perf_counter() - t0, 2),
        "loaded_from_cache": False,
    }
    if cache_npy is not None and cache_meta is not None and tmp_npy is not None:
        if isinstance(bank, np.memmap):
            bank.flush()
        del bank, out_arr
        gc.collect()
        tmp_npy.replace(cache_npy)
        cache_meta.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        print(f"[p9a:vjepa2] Cached memmap dense 80-tok teacher bank to {cache_npy} ({meta_out['bank_gb']} GB)", flush=True)
        bank = np.load(str(cache_npy), mmap_mode="r")
    return bank, meta_out


@torch.no_grad()
def extract_dinov2_patches_to_memmap(
    dino_bb: FrozenPretrainedBackbone,
    rgb_uint8: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 64,
    chunk_frames: int = 2048,
    cache_npy: Optional[Path] = None,
    photojitter_seed: Optional[int] = None,
    ep_starts: Optional[np.ndarray] = None,
    ep_lengths: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Stream `(N, 224, 224, 3)` uint8 frames through frozen DINOv2-Small into a disk-backed fp16 memmap `(N, 256, 384)`.

    Eliminates peak RAM spikes on 53 GiB Colab L4 VMs while remaining 100% bit-exact with
    `make_orthogonal_photojitter_copy_array` when `photojitter_seed` is provided!
    """
    N = int(len(rgb_uint8))
    tdim = int(dino_bb.token_dim)
    tmp_npy: Optional[Path] = None
    if cache_npy is not None:
        cache_npy.parent.mkdir(parents=True, exist_ok=True)
        tmp_npy = cache_npy.with_suffix(".tmp.npy")
        out: np.ndarray = np.lib.format.open_memmap(
            str(tmp_npy), mode="w+", dtype=np.float16, shape=(N, 256, tdim),
        )
    else:
        out = np.empty((N, 256, tdim), dtype=np.float16)

    # Pre-sample per-episode photometric parameters in exact episode order (zero RNG drift vs full-array copy!)
    frame_ep_params: Optional[List[Dict[str, Any]]] = None
    pj_rng: Optional[np.random.Generator] = None
    if photojitter_seed is not None:
        pj_rng = np.random.default_rng(int(photojitter_seed))
        if ep_starts is not None and ep_lengths is not None:
            frame_ep_params = [{}] * N
            for s0, L in zip(ep_starts, ep_lengths):
                s0_i, L_i = int(s0), int(L)
                ep_p = sample_orthogonal_photometric_params(pj_rng)
                for t in range(L_i):
                    frame_ep_params[s0_i + t] = ep_p

    for i in range(0, N, chunk_frames):
        j = min(N, i + chunk_frames)
        if photojitter_seed is not None:
            assert pj_rng is not None
            chunk_px = np.empty((j - i,) + rgb_uint8.shape[1:], dtype=np.uint8)
            for k in range(i, j):
                p_k = frame_ep_params[k] if frame_ep_params is not None else None
                chunk_px[k - i] = apply_orthogonal_global_photometric_jitter(
                    rgb_uint8[k], rng=pj_rng, params=p_k,
                )
        else:
            chunk_px = rgb_uint8[i:j]
        toks = encode_images_dinov2_tokens(dino_bb, chunk_px, device, batch_size=batch_size)
        out[i:j] = toks[:, 1:, :]
        del toks
        if photojitter_seed is not None:
            del chunk_px
        if isinstance(out, np.memmap):
            out.flush()

    if cache_npy is not None and tmp_npy is not None:
        if isinstance(out, np.memmap):
            out.flush()
        del out
        gc.collect()
        tmp_npy.replace(cache_npy)
        return np.load(str(cache_npy), mmap_mode="r")
    return out


# ---------------------------------------------------------------------------
# 5. 4-Task Dataset Loader, Builder (1:1:1:1 Balance + Causal Weights), & Trainer
# ---------------------------------------------------------------------------

def load_4task_demo_datasets(
    ds_dir: Path,
    stackcube_h5_override: Optional[Path] = None,
    max_eps_per_task: Optional[int] = None,
) -> Dict[str, Any]:
    """Load & merge all 4 commercial-safe Dual-View demo HDF5s with zero-concat preallocation & strict zero-leakage checks."""
    demo_paths: Dict[str, Path] = {
        tid: (stackcube_h5_override if (tid == "StackCube-v1" and stackcube_h5_override is not None) else (ds_dir / fname))
        for tid, fname in DEFAULT_4TASK_DEMO_FILES.items()
    }

    # Pass 1 (headers only): determine exact frame counts & image shape so we NEVER double RAM via np.concatenate!
    plan: List[Tuple[str, Path, int, int]] = []
    total_frames = 0
    img_shape: Optional[Tuple[int, ...]] = None
    for tid in FOUR_TASKS:
        dp = demo_paths[tid]
        assert dp.is_file(), f"Missing 4-task demo HDF5 for {tid}: {dp}"
        with h5py.File(dp, "r") as fd:
            assert "base_pixels" in fd and "hand_pixels" in fd, f"Missing Dual-View pixels in {dp}"
            ep_starts_raw = fd["ep_starts"][:].astype(np.int64)
            ep_lengths_raw = fd["ep_lengths"][:].astype(np.int64)
            n_ep_full = len(ep_starts_raw)
            n_ep = min(n_ep_full, int(max_eps_per_task)) if max_eps_per_task is not None else n_ep_full
            n_frames = int(ep_starts_raw[n_ep - 1] + ep_lengths_raw[n_ep - 1]) if n_ep < n_ep_full else int(len(fd["actions"]))
            if img_shape is None:
                img_shape = tuple(int(x) for x in fd["base_pixels"].shape[1:])
            plan.append((tid, dp, n_ep, n_frames))
            total_frames += n_frames

    assert img_shape is not None
    all_base = np.empty((total_frames,) + img_shape, dtype=np.uint8)
    all_hand = np.empty((total_frames,) + img_shape, dtype=np.uint8)
    m_act, m_qpos, m_prop, m_phys, m_ispick = [], [], [], [], []
    m_ep_starts, m_ep_lengths, m_ep_tids, m_train_ep_mask = [], [], [], []
    dataset_audit: Dict[str, Any] = {}
    sig_hash = hashlib.sha256()
    frame_off = 0

    for tid, dp, n_ep, n_frames in plan:
        d_sha = sha256_file(dp)
        sig_hash.update(f"{tid}:{d_sha}:".encode("utf-8"))
        with h5py.File(dp, "r") as fd:
            ep_seeds = fd["ep_seeds"][:].astype(np.int64)
            # StackCube p7 400 demos spans [3000..3699]; other tasks span [3000..3499] — BOTH disjoint from 8000..8999!
            if tid == "StackCube-v1" and int(ep_seeds.max()) > 3499:
                assert_no_blind_seed_leakage_p7(ep_seeds)
            else:
                assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
            ep_starts_raw = fd["ep_starts"][:].astype(np.int64)
            ep_lengths_raw = fd["ep_lengths"][:].astype(np.int64)

            all_base[frame_off : frame_off + n_frames] = fd["base_pixels"][:n_frames]
            all_hand[frame_off : frame_off + n_frames] = fd["hand_pixels"][:n_frames]
            acts = fd["actions"][:n_frames].astype(np.float32)
            qpos = fd["qpos"][:n_frames].astype(np.float32)
            prop = fd["proprio_16d"][:n_frames].astype(np.float32)
            phys = fd["phys_9d"][:n_frames].astype(np.float32)
            ep_s = ep_starts_raw[:n_ep]
            ep_l = ep_lengths_raw[:n_ep]
            ep_sd = ep_seeds[:n_ep]

        t_idx = TASK_TO_IDX[tid]
        n_tr = max(1, int(n_ep * 0.90))
        if n_ep > 1 and n_tr == n_ep:
            n_tr = n_ep - 1
        for i in range(n_ep):
            m_ep_starts.append(frame_off + int(ep_s[i]))
            m_ep_lengths.append(int(ep_l[i]))
            m_ep_tids.append(t_idx)
            m_train_ep_mask.append(i < n_tr)
        m_act.append(acts)
        m_qpos.append(qpos)
        m_prop.append(prop)
        m_phys.append(phys)
        m_ispick.append(np.full((n_frames,), tid == "PickCube-v1", dtype=bool))
        frame_off += n_frames

        dataset_audit[tid] = {
            "demos_path": str(dp),
            "demos_sha256": d_sha,
            "num_demos": int(n_ep),
            "num_train_demos": int(n_tr),
            "num_val_demos": int(n_ep - n_tr),
            "num_frames": int(n_frames),
            "seed_range": [int(ep_sd.min()), int(ep_sd.max())],
            "zero_blind_leakage": True,
        }

    all_act = np.concatenate(m_act, axis=0)
    all_qpos = np.concatenate(m_qpos, axis=0)
    all_prop = np.concatenate(m_prop, axis=0)
    all_phys = np.concatenate(m_phys, axis=0)
    all_goal = all_phys[:, 6:9].astype(np.float32)
    all_ispick = np.concatenate(m_ispick, axis=0)
    ep_starts = np.asarray(m_ep_starts, dtype=np.int64)
    ep_lengths = np.asarray(m_ep_lengths, dtype=np.int64)
    ep_tids = np.asarray(m_ep_tids, dtype=np.int64)
    train_ep_mask = np.asarray(m_train_ep_mask, dtype=bool)
    sig_hash.update(f"N={len(all_act)}".encode("utf-8"))

    return {
        "base_rgb": all_base,
        "hand_rgb": all_hand,
        "actions": all_act,
        "qpos": all_qpos,
        "proprio_16d": all_prop,
        "phys_9d": all_phys,
        "goal_pos_3d": all_goal,
        "frame_is_pickcube": all_ispick,
        "ep_starts": ep_starts,
        "ep_lengths": ep_lengths,
        "ep_tids": ep_tids,
        "train_ep_mask": train_ep_mask,
        "dataset_audit": dataset_audit,
        "dataset_signature": sig_hash.hexdigest()[:24],
    }


def build_spatial_4task_dataset(
    view_masks_list: Sequence[np.ndarray],  # [(N, 2), (N, 2)] shared across ALL 3 arms!
    proprio_16d: np.ndarray,
    goal_pos_3d: np.ndarray,
    frame_is_pickcube: np.ndarray,
    actions: np.ndarray,
    qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_tids: np.ndarray,
    train_ep_mask: np.ndarray,
    chunk_size: int = 8,
) -> Dict[str, Any]:
    """Build task-balanced 1:1:1:1 4-task Motion-Spatial + CALI dataset with tightened causal goal contract.

    - `PickCube-v1`: causal proprio-gated relative goal (`0.012 < fw < 0.032`).
    - `PushCube-v1`, `PullCube-v1`, AND `StackCube-v1`: HARD-ASSERT `causal_goal_4d == [0, 0, 0, 0]` (`0.000%`!).
    - Within `StackCube-v1`: purely causal observable contact/placement weighting (ZERO privileged coords!).
    - Across all 4 tasks: exact `25.0% / 25.0% / 25.0% / 25.0%` sampling mass (`1:1:1:1`).
    """
    num_views = len(view_masks_list)
    assert num_views >= 1
    N = len(actions)
    causal_goal_4d = compute_causal_goal_feature_p6_np(proprio_16d, goal_pos_3d, frame_is_pickcube)

    # Hard-verify 0.000% non-PickCube goal coordinates!
    non_pick_mask = ~np.asarray(frame_is_pickcube, dtype=bool)
    if np.any(non_pick_mask):
        assert float(np.abs(causal_goal_4d[non_pick_mask]).max()) == 0.0, (
            "CRITICAL: Non-PickCube task leaked non-zero causal goal coords!"
        )

    # Compute per-frame raw weights: 1.0 on Push/Pull/Pick; purely causal contact weights on StackCube!
    raw_frame_weights = np.ones((N,), dtype=np.float64)
    sc_tid = TASK_TO_IDX["StackCube-v1"]
    sc_ep_idx = [ep for ep in range(len(ep_starts)) if int(ep_tids[ep]) == sc_tid]
    sc_weight_audit: Dict[str, Any] = {"zero_privileged_inputs": True, "stackcube_present": False}
    if sc_ep_idx:
        # Build local contiguous slice view for StackCube episodes (purely causal: proprio, actions, starts, lengths)
        sc_props, sc_acts, sc_starts, sc_lens, sc_global_slices = [], [], [], [], []
        off = 0
        for ep in sc_ep_idx:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            sc_props.append(proprio_16d[s0 : s0 + L])
            sc_acts.append(actions[s0 : s0 + L])
            sc_starts.append(off)
            sc_lens.append(L)
            sc_global_slices.append((s0, L, off))
            off += L
        sc_w, sc_stats = compute_causal_stackcube_sample_weights(
            np.concatenate(sc_props, axis=0),
            np.concatenate(sc_acts, axis=0),
            np.asarray(sc_starts, dtype=np.int64),
            np.asarray(sc_lens, dtype=np.int64),
        )
        for s0, L, off_i in sc_global_slices:
            raw_frame_weights[s0 : s0 + L] = sc_w[off_i : off_i + L]
        sc_weight_audit = {"stackcube_present": True, **sc_stats}

    num_ep = len(ep_starts)

    def _collect(view_idx: int, is_train: bool):
        f_idxs, prev_idxs, next_idxs, has_nexts = [], [], [], []
        vms, ps, gs, tids, chs, ws = [], [], [], [], [], []
        vm_arr = view_masks_list[view_idx]
        for ep in range(num_ep):
            if bool(train_ep_mask[ep]) != bool(is_train):
                continue
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            tid = int(ep_tids[ep])
            for t in range(L):
                idx = s0 + t
                p_idx = idx if t == 0 else (idx - 1)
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
                vms.append(vm_arr[idx])
                ps.append(proprio_16d[idx])
                gs.append(causal_goal_4d[idx])
                tids.append(tid)
                chs.append(chunk)
                ws.append(raw_frame_weights[idx])
        return (
            np.asarray(f_idxs, dtype=np.int64),
            np.asarray(prev_idxs, dtype=np.int64),
            np.asarray(next_idxs, dtype=np.int64),
            np.asarray(has_nexts, dtype=np.float32),
            np.asarray(vms, dtype=np.float32),
            np.asarray(ps, dtype=np.float32),
            np.asarray(gs, dtype=np.float32),
            np.asarray(tids, dtype=np.int64),
            np.asarray(chs, dtype=np.float32),
            np.asarray(ws, dtype=np.float64),
        )

    tr_parts = [_collect(vi, True) for vi in range(num_views)]
    tr_fidx = np.concatenate([x[0] for x in tr_parts], axis=0)
    tr_pidx = np.concatenate([x[1] for x in tr_parts], axis=0)
    tr_nidx = np.concatenate([x[2] for x in tr_parts], axis=0)
    tr_hnext = np.concatenate([x[3] for x in tr_parts], axis=0)
    tr_vm = np.concatenate([x[4] for x in tr_parts], axis=0)
    tr_p = np.concatenate([x[5] for x in tr_parts], axis=0)
    tr_g = np.concatenate([x[6] for x in tr_parts], axis=0)
    tr_tid = np.concatenate([x[7] for x in tr_parts], axis=0)
    tr_c = np.concatenate([x[8] for x in tr_parts], axis=0)
    tr_w_raw = np.concatenate([x[9] for x in tr_parts], axis=0)

    va_fidx, va_pidx, va_nidx, va_hnext, va_vm, va_p, va_g, va_tid, va_c, _ = _collect(0, False)

    assert bool(np.all(tr_vm.sum(axis=-1) >= 1.0)) and bool(np.all(va_vm.sum(axis=-1) >= 1.0))

    # Normalize sampling weights to exact 1:1:1:1 task balance while preserving StackCube contact ratios!
    present_tids = sorted(set(tr_tid.tolist()))
    tr_w = np.zeros_like(tr_w_raw, dtype=np.float64)
    task_mass_share: Dict[str, float] = {}
    target_share = 1.0 / float(max(1, len(present_tids)))
    for tid_i in present_tids:
        m = tr_tid == tid_i
        s = float(tr_w_raw[m].sum())
        assert s > 0.0
        tr_w[m] = tr_w_raw[m] * (target_share / s)
        task_mass_share[FOUR_TASKS[tid_i]] = round(float(tr_w[m].sum()), 6)
    assert abs(float(tr_w.sum()) - 1.0) < 1e-6

    # Hard-assert Push/Pull/Stack goal == 0.000% in train & val!
    pick_tid = TASK_TO_IDX["PickCube-v1"]
    gate_audit_by_task: Dict[str, float] = {}
    for tid_name, tid_i in TASK_TO_IDX.items():
        m_tr = tr_tid == tid_i
        m_va = va_tid == tid_i
        rate = float(np.mean(tr_g[m_tr, 3] > 0.5)) if np.any(m_tr) else 0.0
        gate_audit_by_task[tid_name] = round(rate, 5)
        if tid_i != pick_tid:
            if np.any(m_tr):
                assert float(np.abs(tr_g[m_tr]).max()) == 0.0, f"CRITICAL: {tid_name} leaked train goal coords!"
            if np.any(m_va):
                assert float(np.abs(va_g[m_va]).max()) == 0.0, f"CRITICAL: {tid_name} leaked val goal coords!"

    p_mean = tr_p.mean(axis=0).astype(np.float32)
    p_std = np.maximum(tr_p.std(axis=0), 1e-4).astype(np.float32)

    g_mean = np.zeros(GOAL_DIM, dtype=np.float32)
    g_std = np.ones(GOAL_DIM, dtype=np.float32)
    act_m = tr_g[:, 3] > 0.5
    if np.any(act_m):
        g_std[:3] = np.maximum(tr_g[act_m, :3].std(axis=0).astype(np.float32), 1e-3)

    flat_c = tr_c.reshape(-1, ACTION_DIM)
    a_q01 = np.percentile(flat_c, 1.0, axis=0).astype(np.float32)
    a_q99 = np.percentile(flat_c, 99.0, axis=0).astype(np.float32)
    a_q01[7], a_q99[7] = -1.0, 1.0
    a_q99 = a_q01 + np.maximum(a_q99 - a_q01, 1e-3)

    tr_g_norm = ((tr_g - g_mean) / g_std).astype(np.float32)
    va_g_norm = ((va_g - g_mean) / g_std).astype(np.float32)
    for tid_name, tid_i in TASK_TO_IDX.items():
        if tid_i != pick_tid:
            if np.any(tr_tid == tid_i):
                assert float(np.abs(tr_g_norm[tr_tid == tid_i]).max()) == 0.0
            if np.any(va_tid == tid_i):
                assert float(np.abs(va_g_norm[va_tid == tid_i]).max()) == 0.0

    return {
        "tr_fidx": tr_fidx,
        "tr_pidx": tr_pidx,
        "tr_nidx": tr_nidx,
        "tr_hnext": tr_hnext,
        "tr_vm": tr_vm.astype(np.float32),
        "tr_p_norm": ((tr_p - p_mean) / p_std).astype(np.float32),
        "tr_g_norm": tr_g_norm,
        "tr_tid": tr_tid,
        "tr_chunk": tr_c.astype(np.float32),
        "tr_weights": tr_w,
        "va_fidx": va_fidx,
        "va_pidx": va_pidx,
        "va_nidx": va_nidx,
        "va_hnext": va_hnext,
        "va_vm": va_vm.astype(np.float32),
        "va_p_norm": ((va_p - p_mean) / p_std).astype(np.float32),
        "va_g_norm": va_g_norm,
        "va_tid": va_tid,
        "va_chunk": va_c.astype(np.float32),
        # Pure spatial (embed_dim=0); dummy scalar z_mean/z_std retained only for helper compatibility
        "z_mean": np.zeros((1,), dtype=np.float32),
        "z_std": np.ones((1,), dtype=np.float32),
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
        "task_sampling_mass_share": task_mass_share,
        "stackcube_causal_weight_audit": sc_weight_audit,
        "train_gate_active_rate_by_task": gate_audit_by_task,
        "push_pull_stack_zero_goal_hard_asserted": True,
    }


def _update_ema(ema_model: nn.Module, online_model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_on in zip(ema_model.parameters(), online_model.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)
        for b_ema, b_on in zip(ema_model.buffers(), online_model.buffers()):
            b_ema.data.copy_(b_on.data)


def train_spatial_4task_flow_v9(
    data: Dict[str, Any],
    base_patches_bank: torch.Tensor,                      # (N, 256, 384) fp16
    hand_patches_bank: torch.Tensor,                      # (N, 256, 384) fp16
    pol: SpatialCrossAttnFlowPolicyV9,
    epochs: int,
    batch_size: int,
    lr: float,
    ode_steps: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    tag: str,
    *,
    use_orthoreg: bool = False,
    pj_base_patches_bank: Optional[torch.Tensor] = None,  # (N, 256, 384) fp16 orthogonal global photojitter
    pj_hand_patches_bank: Optional[torch.Tensor] = None,  # (N, 256, 384) fp16 orthogonal global photojitter
    vjepa2_dense80_bank: Optional[torch.Tensor] = None,   # (N, 80, 1408) fp16 real V-JEPA 2-AC dense tokens
    ema_decay: float = 0.995,
    lambda_cali_idm: float = 0.15,
    lambda_invar: float = 0.25,
    lambda_vjepa2: float = 0.0,
    vjepa2_motion_weight: float = 0.50,
    goal_noise_std: float = 0.04,
    ode_solver: str = "rk2",
) -> Tuple[SpatialCrossAttnFlowPolicyV9, Dict[str, Any]]:
    """Train pre-initialized (REM-P4-3 verified!) Phase 9A 4-task Motion-Spatial Flow policy.

    Strips ALL training-only heads (`cali_idm_*`, `vjepa2_spatial_distill_*`, `vjepa2_motion_distill_*`)
    before writing inference-only `.safetensors` -> 100% param parity & ZERO 1.32B test-time cost!
    """
    set_all_seeds(seed)
    cs = int(data["chunk_size"])
    q01_f = np.tile(data["a_q01"], cs).astype(np.float32)
    q99_f = np.tile(data["a_q99"], cs).astype(np.float32)
    q01_t = torch.from_numpy(q01_f).to(device).unsqueeze(0)
    q99_t = torch.from_numpy(q99_f).to(device).unsqueeze(0)

    tr_y_flat = torch.from_numpy(data["tr_chunk"].reshape(len(data["tr_chunk"]), -1))
    va_y_flat = torch.from_numpy(data["va_chunk"].reshape(len(data["va_chunk"]), -1))
    tr_y_n = norm_q01_q99_torch(tr_y_flat.to(device), q01_t, q99_t).cpu().view(-1, cs, ACTION_DIM)
    va_y_n = norm_q01_q99_torch(va_y_flat.to(device), q01_t, q99_t).cpu().view(-1, cs, ACTION_DIM)

    tr_ds = TensorDataset(
        torch.from_numpy(data["tr_fidx"]),
        torch.from_numpy(data["tr_pidx"]),
        torch.from_numpy(data["tr_nidx"]),
        torch.from_numpy(data["tr_hnext"]),
        torch.from_numpy(data["tr_vm"]),
        torch.from_numpy(data["tr_p_norm"]),
        torch.from_numpy(data["tr_g_norm"]),
        torch.from_numpy(data["tr_tid"]),
        tr_y_n,
    )
    va_ds = TensorDataset(
        torch.from_numpy(data["va_fidx"]),
        torch.from_numpy(data["va_pidx"]),
        torch.from_numpy(data["va_vm"]),
        torch.from_numpy(data["va_p_norm"]),
        torch.from_numpy(data["va_g_norm"]),
        torch.from_numpy(data["va_tid"]),
        va_y_n,
    )
    eff_bs = min(int(batch_size), max(1, len(tr_ds)))
    samp_gen = torch.Generator().manual_seed(seed + 41)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(data["tr_weights"]),
        num_samples=len(tr_ds),
        replacement=True,
        generator=samp_gen,
    )
    tr_loader = DataLoader(tr_ds, batch_size=eff_bs, sampler=sampler, drop_last=(len(tr_ds) >= eff_bs))
    va_loader = DataLoader(va_ds, batch_size=min(256, max(1, len(va_ds))), shuffle=False)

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
    bank_on_dev = isinstance(base_patches_bank, torch.Tensor) and (base_patches_bank.device == device)
    pj_avail = bool(use_orthoreg and pj_base_patches_bank is not None and pj_hand_patches_bank is not None)
    pj_on_dev = bool(
        pj_avail
        and isinstance(pj_base_patches_bank, torch.Tensor)
        and pj_base_patches_bank.device == device
    )
    vj_avail = bool(lambda_vjepa2 > 0.0 and vjepa2_dense80_bank is not None and pol.vjepa2_spatial_distill_head is not None)
    vj_on_dev = bool(
        vj_avail
        and isinstance(vjepa2_dense80_bank, torch.Tensor)
        and vjepa2_dense80_bank.device == device
    )

    def _fetch_one(bank: Any, idx_t: torch.Tensor, on_dev: bool) -> torch.Tensor:
        if isinstance(bank, torch.Tensor):
            ib = idx_t.to(device) if on_dev else idx_t
            return bank.index_select(0, ib).to(device, non_blocking=True)
        idx_np = idx_t.detach().cpu().numpy()
        return torch.from_numpy(np.array(bank[idx_np], copy=True)).to(device, non_blocking=True)

    def _fetch_pair(b_bank: Any, h_bank: Any, idx_t: torch.Tensor, on_dev: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        return _fetch_one(b_bank, idx_t, on_dev), _fetch_one(h_bank, idx_t, on_dev)

    def _fetch_vj(idx_t: torch.Tensor) -> torch.Tensor:
        assert vjepa2_dense80_bank is not None
        return _fetch_one(vjepa2_dense80_bank, idx_t, vj_on_dev)

    @torch.no_grad()
    def _eval_val_ode_l1(model_eval: SpatialCrossAttnFlowPolicyV9) -> float:
        model_eval.eval()
        errs = []
        gv = torch.Generator(device=device).manual_seed(seed + 777)
        for fi, pi, vmb, pb, gb, tb, y1 in va_loader:
            bt, ht = _fetch_pair(base_patches_bank, hand_patches_bank, fi, bank_on_dev)
            bt_prev, ht_prev = _fetch_pair(base_patches_bank, hand_patches_bank, pi, bank_on_dev)
            dbt = bt.float() - bt_prev.float()
            dht = ht.float() - ht_prev.float()
            vmb = vmb.to(device, non_blocking=True)
            pb = pb.to(device, non_blocking=True)
            gb = gb.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            y1 = y1.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                yp = model_eval.sample_chunks(
                    bt, ht, pb, gb,
                    delta_base_tokens=dbt, delta_hand_tokens=dht,
                    task_ids=tb, view_mask=vmb,
                    ode_steps=ode_steps, ode_solver=ode_solver, generator=gv,
                )
            errs.append(float((yp.float() - y1.float()).abs().mean().item()))
        return float(np.mean(errs))

    t0 = time.perf_counter()
    best_l1 = float("inf")
    best_source = "ema"
    best_epoch = 0
    best_inf_sd: Optional[Dict[str, torch.Tensor]] = None
    last_flow_mse = 0.0
    last_cali_mse = 0.0
    last_invar = 0.0
    last_vjepa2 = 0.0
    global_step = 0
    pert_gen = torch.Generator(device=device).manual_seed(seed + 909)

    for ep in range(1, epochs + 1):
        pol.train()
        ls_flow, ls_cali, ls_invar, ls_vj = [], [], [], []
        for fi, pi, ni, hnext, vmb, pb, gb, tb, y1 in tr_loader:
            bt_clean, ht_clean = _fetch_pair(base_patches_bank, hand_patches_bank, fi, bank_on_dev)
            bt_prev_c, ht_prev_c = _fetch_pair(base_patches_bank, hand_patches_bank, pi, bank_on_dev)
            dbt_clean = bt_clean.float() - bt_prev_c.float()
            dht_clean = ht_clean.float() - ht_prev_c.float()

            hnext = hnext.to(device, non_blocking=True)
            vmb = vmb.to(device, non_blocking=True)
            pb = pb.to(device, non_blocking=True)
            gb = gb.to(device, non_blocking=True)
            tb = tb.to(device, non_blocking=True)
            y1 = y1.to(device, non_blocking=True)
            B = y1.shape[0]

            # Add mild PickCube-only goal noise strictly where gate > 0.5 (never touches Push/Pull/Stack 0s!)
            if goal_noise_std > 0.0:
                act_m = (gb[:, 3:4] > 0.5).float()
                gb = gb + torch.cat(
                    [torch.randn_like(gb[:, :3]) * float(goal_noise_std) * act_m, torch.zeros_like(act_m)],
                    dim=-1,
                )

            # Build flow input tokens: clean (Arm 0) vs 50% clean + 50% Zero-Leakage OrthoReg (Arms 1 & 2)
            use_pert_mask: Optional[torch.Tensor] = None
            if use_orthoreg:
                use_pert_mask = torch.rand((B,), device=device, generator=pert_gen) < 0.50
                bt_src = bt_clean.clone()
                ht_src = ht_clean.clone()
                dbt_src = dbt_clean.clone()
                dht_src = dht_clean.clone()
                if pj_avail and pj_base_patches_bank is not None and pj_hand_patches_bank is not None:
                    bt_pj, ht_pj = _fetch_pair(pj_base_patches_bank, pj_hand_patches_bank, fi, pj_on_dev)
                    bt_prev_pj, ht_prev_pj = _fetch_pair(pj_base_patches_bank, pj_hand_patches_bank, pi, pj_on_dev)
                    m3 = use_pert_mask.view(B, 1, 1)
                    bt_src = torch.where(m3, bt_pj, bt_src)
                    ht_src = torch.where(m3, ht_pj, ht_src)
                    dbt_src = torch.where(m3, bt_pj.float() - bt_prev_pj.float(), dbt_src)
                    dht_src = torch.where(m3, ht_pj.float() - ht_prev_pj.float(), dht_src)
                bt_pert_all, ht_pert_all = perturb_static_background_tokens(
                    bt_src, ht_src, dbt_src, dht_src, rng_or_generator=pert_gen,
                )
                m3 = use_pert_mask.view(B, 1, 1)
                bt_in = torch.where(m3, bt_pert_all, bt_clean)
                ht_in = torch.where(m3, ht_pert_all, ht_clean)
                dbt_in = dbt_src
                dht_in = dht_src
            else:
                bt_src, ht_src = bt_clean, ht_clean
                bt_in, ht_in = bt_clean, ht_clean
                dbt_in, dht_in = dbt_clean, dht_clean

            y0 = torch.randn_like(y1)
            t_flow = torch.rand((B,), device=device)
            yt = (1.0 - t_flow.view(-1, 1, 1)) * y0 + t_flow.view(-1, 1, 1) * y1

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                ctx_t = pol.encode_visual_context(
                    bt_in, ht_in, pb, gb,
                    delta_base_tokens=dbt_in, delta_hand_tokens=dht_in,
                    task_ids=tb, view_mask=vmb,
                )
                vp = pol.predict_velocity_from_context(yt, t_flow, ctx_t)
                loss_flow = (vp.float() - (y1 - y0).float()).pow(2).mean()

                # CALI Cross-Perturbation Invariance Loss: L_invar = (1 - cos(h_pert, h_clean.detach())).mean()
                loss_invar = torch.tensor(0.0, device=device, dtype=torch.float32)
                if use_orthoreg and lambda_invar > 0.0 and use_pert_mask is not None and bool(use_pert_mask.any().item()):
                    p_idx = torch.nonzero(use_pert_mask, as_tuple=False).squeeze(-1)
                    with torch.no_grad():
                        sp_c = pol.encode_spatial_features(
                            bt_clean.index_select(0, p_idx),
                            ht_clean.index_select(0, p_idx),
                            delta_base_tokens=dbt_clean.index_select(0, p_idx),
                            delta_hand_tokens=dht_clean.index_select(0, p_idx),
                            view_mask=vmb.index_select(0, p_idx),
                        )
                    h_pert_sub = ctx_t["h_spatial"].index_select(0, p_idx).float()
                    h_clean_sub = sp_c["h_spatial"].detach().float()
                    loss_invar = (1.0 - F.cosine_similarity(h_pert_sub, h_clean_sub, dim=-1, eps=1e-6)).mean()

                # Encode t+1 spatial features ONCE (shared by CALI pure-delta IDM AND V-JEPA 2-AC motion distill!)
                need_next = (lambda_cali_idm > 0.0 and pol.cali_idm_head is not None) or vj_avail
                sp_next_full: Optional[Dict[str, Any]] = None
                valid_idx = torch.nonzero(hnext > 0.5, as_tuple=False).squeeze(-1)
                if need_next and valid_idx.numel() > 0:
                    bt_n, ht_n = _fetch_pair(base_patches_bank, hand_patches_bank, ni, bank_on_dev)
                    if use_orthoreg and pj_avail and use_pert_mask is not None and pj_base_patches_bank is not None and pj_hand_patches_bank is not None:
                        bt_n_pj, ht_n_pj = _fetch_pair(pj_base_patches_bank, pj_hand_patches_bank, ni, pj_on_dev)
                        m3 = use_pert_mask.view(B, 1, 1)
                        bt_n = torch.where(m3, bt_n_pj, bt_n)
                        ht_n = torch.where(m3, ht_n_pj, ht_n)
                    bt_nv = bt_n.index_select(0, valid_idx)
                    ht_nv = ht_n.index_select(0, valid_idx)
                    bt_cv = bt_src.index_select(0, valid_idx)
                    ht_cv = ht_src.index_select(0, valid_idx)
                    dbt_nv = bt_nv.float() - bt_cv.float()
                    dht_nv = ht_nv.float() - ht_cv.float()
                    sp_next_full = pol.encode_spatial_features(
                        bt_nv, ht_nv,
                        delta_base_tokens=dbt_nv, delta_hand_tokens=dht_nv,
                        view_mask=vmb.index_select(0, valid_idx),
                    )

                # CALI pure-delta IDM loss
                loss_cali = torch.tensor(0.0, device=device, dtype=torch.float32)
                if lambda_cali_idm > 0.0 and pol.cali_idm_head is not None and sp_next_full is not None:
                    h_t_v = ctx_t["h_spatial"].index_select(0, valid_idx)
                    cali_pred = pol.predict_cali_idm(h_t_v, sp_next_full["h_spatial"])
                    act_tgt = y1.index_select(0, valid_idx)[:, 0, :].float()
                    loss_cali = (cali_pred.float() - act_tgt).pow(2).mean()

                # Dense 80-Token Split-View Masked V-JEPA 2-AC Spatial & Motion Distillation Loss (Arm 2)
                loss_vj = torch.tensor(0.0, device=device, dtype=torch.float32)
                if vj_avail:
                    s2_t = _fetch_vj(fi)
                    if sp_next_full is not None:
                        # Scatter valid t+1 student spatial_kv into full-batch tensor (invalid rows masked by has_next=0)
                        stu_next_b = ctx_t["spatial_kv"].detach().clone()
                        stu_next_b[valid_idx] = sp_next_full["spatial_kv"].to(dtype=stu_next_b.dtype)
                        s2_next = _fetch_vj(ni)
                    else:
                        stu_next_b = None
                        s2_next = None
                    loss_vj, _ = compute_dense_vjepa2_spatial_distill_loss(
                        pol,
                        ctx_t["spatial_kv"],
                        s2_t,
                        vmb,
                        student_kv_next=stu_next_b,
                        teacher_tok_next=s2_next,
                        has_next=hnext,
                        motion_weight=vjepa2_motion_weight,
                    )

                loss = (
                    loss_flow
                    + float(lambda_cali_idm) * loss_cali
                    + float(lambda_invar if use_orthoreg else 0.0) * loss_invar
                    + float(lambda_vjepa2 if vj_avail else 0.0) * loss_vj
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()

            global_step += 1
            eff_decay = min(float(ema_decay), float(1 + global_step) / float(10 + global_step))
            _update_ema(ema_pol, pol, eff_decay)
            ls_flow.append(float(loss_flow.item()))
            ls_cali.append(float(loss_cali.item()))
            ls_invar.append(float(loss_invar.item()))
            ls_vj.append(float(loss_vj.item()))

        sched.step()
        last_flow_mse = float(np.mean(ls_flow))
        last_cali_mse = float(np.mean(ls_cali))
        last_invar = float(np.mean(ls_invar))
        last_vjepa2 = float(np.mean(ls_vj))

        check_ep = (
            ep in (1, max(1, epochs // 2), epochs)
            or (ep % 10 == 0)
            or (ep >= max(1, epochs - 20) and ep % 5 == 0)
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
            if ep == 1 or (ep % 10 == 0) or ep == epochs:
                print(
                    f"[{tag}] ep={ep:03d}/{epochs} flow={last_flow_mse:.5f} cali={last_cali_mse:.5f} "
                    f"inv={last_invar:.4f} vj2={last_vjepa2:.4f} val_ode_l1={vl1:.4f} "
                    f"best={best_l1:.4f}@{best_epoch}({best_source}) ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    assert best_inf_sd is not None
    assert not any(is_p9a_training_only_key(k) for k in best_inf_sd.keys()), (
        "CRITICAL: Leaked training-only key into Phase 9A inference checkpoint!"
    )

    inf_pol = SpatialCrossAttnFlowPolicyV9(
        token_dim=pol.token_dim,
        num_keypoints=pol.num_keypoints,
        num_motion_keypoints=pol.num_motion_keypoints,
        d_model=pol.d_model,
        num_heads=pol.num_heads,
        num_blocks=pol.num_blocks,
        ffn_dim=pol.ffn_dim,
        embed_dim=pol.embed_dim,
        proprio_dim=pol.proprio_dim,
        goal_dim=pol.goal_dim,
        num_tasks=pol.num_tasks,
        task_emb_dim=pol.task_emb_dim,
        chunk_size=pol.chunk_size,
        action_dim=pol.action_dim,
        dropout=0.10,
        use_cali_idm=False,
        use_vjepa2_distill=False,
    ).to(device)
    inf_pol.load_state_dict(best_inf_sd, strict=True)
    inf_pol.eval()

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    safetensors_save(best_inf_sd, str(tmp))
    tmp.replace(ckpt_path)

    print(
        f"[{tag}] Trained {epochs}ep | best_val_ode_l1={best_l1:.4f}@{best_epoch}({best_source}) | "
        f"inf_params={inf_pol.inference_param_count():,} (ALL training-only heads stripped!) ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return inf_pol, {
        "inference_policy_params": int(inf_pol.inference_param_count()),
        "saved_tensor_count": int(len(best_inf_sd)),
        "training_only_heads_stripped": True,
        "use_orthoreg": bool(use_orthoreg),
        "lambda_cali_idm": float(lambda_cali_idm),
        "lambda_invar": float(lambda_invar if use_orthoreg else 0.0),
        "lambda_vjepa2": float(lambda_vjepa2 if vj_avail else 0.0),
        "vjepa2_motion_weight": float(vjepa2_motion_weight if vj_avail else 0.0),
        "epochs": int(epochs),
        "batch_size": int(eff_bs),
        "chunk_size": cs,
        "ode_steps": int(ode_steps),
        "ode_solver": ode_solver,
        "ema_decay": float(ema_decay),
        "best_ckpt_source": best_source,
        "best_ckpt_epoch": int(best_epoch),
        "num_train_views_concatenated": int(data["num_train_views_concatenated"]),
        "num_train_samples_per_epoch": int(data["num_train_samples_per_epoch"]),
        "frac_train_view_dropped": float(data["frac_train_view_dropped"]),
        "task_sampling_mass_share": data["task_sampling_mass_share"],
        "final_train_flow_mse": round(last_flow_mse, 6),
        "final_train_cali_idm_mse": round(last_cali_mse, 6),
        "final_train_invar_loss": round(last_invar, 6),
        "final_train_vjepa2_distill_loss": round(last_vjepa2, 6),
        "best_val_ode_l1": round(best_l1, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


# ---------------------------------------------------------------------------
# 6. Stride-1 Aligned 4-Task Closed-Loop Evaluator (Pure-Model GPU Timing!)
# ---------------------------------------------------------------------------

def _apply_eval_perturbation_p9a(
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
def evaluate_spatial_4task_domain(
    arm_name: str,
    task_id: str,
    domain: str,
    wrapper: Any,
    dino_bb: Any,
    pol: SpatialCrossAttnFlowPolicyV9,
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
    ode_solver: str = "rk2",
) -> Dict[str, Any]:
    """Closed-loop blind 4-task evaluator with exact `stride = 1` macro-step MotionJEPA `Delta_phi` alignment!

    Maintains `prev_step_base_rgb` and `prev_step_hand_rgb` at EVERY macro-step `step`, so even when
    `replan_every > 1` (e.g., `replan_every=2`), replanning at step `step >= 1` computes exact
    `Delta_phi_t = phi(I_t) - phi(I_{t-1})` (`delta_stride_macro_steps == 1`!).
    CPU domain perturbations run strictly BEFORE `torch.cuda.synchronize(); t0 = time.perf_counter()`.
    """
    pol.eval()
    assert pol.cali_idm_head is None and pol.vjepa2_spatial_distill_head is None and pol.vjepa2_motion_distill_head is None, (
        "All training-only heads must be stripped during inference evaluation!"
    )
    is_pickcube = (task_id == "PickCube-v1")
    tid_idx = TASK_TO_IDX[task_id]
    task_id_t = torch.full((1,), tid_idx, device=device, dtype=torch.long)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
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
    observed_delta_strides: List[int] = []
    non_pickcube_nonzero_goal_count = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep_seed in test_seeds:
        st = wrapper.reset(seed=ep_seed)
        funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        gen = torch.Generator(device=device).manual_seed(910000 + tid_idx * 10000 + ep_seed)
        buf.reset()

        # Stride-1 tracking state (reset cleanly at every episode start!)
        prev_step_base_rgb: Optional[np.ndarray] = None
        prev_step_hand_rgb: Optional[np.ndarray] = None
        prev_rgb_step: int = -1
        prev_encoded_base_p: Optional[torch.Tensor] = None
        prev_encoded_hand_p: Optional[torch.Tensor] = None
        prev_encoded_step: int = -1
        steps_taken = 0

        for step in range(max_macro_steps):
            # Strictly apply CPU domain perturbation BEFORE pure-model GPU timer t0 on EVERY macro-step!
            b_rgb = _apply_eval_perturbation_p9a(st["base_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="base_camera")
            h_rgb = _apply_eval_perturbation_p9a(st["hand_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="hand_camera")

            need_replan = (step % replan_every == 0)
            if need_replan:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                bt_img = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
                ht_img = torch.from_numpy(h_rgb).to(device).unsqueeze(0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                    if step == 0 or prev_step_base_rgb is None or prev_step_hand_rgb is None:
                        toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img], dim=0))
                        base_tok = toks[0:1]
                        hand_tok = toks[1:2]
                        base_p = base_tok[:, 1:, :].float()
                        hand_p = hand_tok[:, 1:, :].float()
                        delta_b = torch.zeros_like(base_p)
                        delta_h = torch.zeros_like(hand_p)
                    elif prev_encoded_step == (step - 1) and prev_encoded_base_p is not None and prev_encoded_hand_p is not None:
                        toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img], dim=0))
                        base_tok = toks[0:1]
                        hand_tok = toks[1:2]
                        base_p = base_tok[:, 1:, :].float()
                        hand_p = hand_tok[:, 1:, :].float()
                        delta_b = base_p - prev_encoded_base_p
                        delta_h = hand_p - prev_encoded_hand_p
                        observed_delta_strides.append(step - prev_encoded_step)
                    else:
                        # replan_every > 1: encode I_{step-1} alongside I_step for exact stride=1 Delta_phi!
                        assert prev_rgb_step == (step - 1), f"Stride-1 alignment broke: prev_rgb_step={prev_rgb_step} vs step={step}"
                        pb_img = torch.from_numpy(prev_step_base_rgb).to(device).unsqueeze(0)
                        ph_img = torch.from_numpy(prev_step_hand_rgb).to(device).unsqueeze(0)
                        toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img, pb_img, ph_img], dim=0))
                        base_tok = toks[0:1]
                        hand_tok = toks[1:2]
                        base_p = base_tok[:, 1:, :].float()
                        hand_p = hand_tok[:, 1:, :].float()
                        delta_b = base_p - toks[2:3, 1:, :].float()
                        delta_h = hand_p - toks[3:4, 1:, :].float()
                        observed_delta_strides.append(step - prev_rgb_step)

                    prev_encoded_base_p = base_p
                    prev_encoded_hand_p = hand_p
                    prev_encoded_step = step

                    p_raw = torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0)
                    p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]

                    if is_pickcube:
                        fw = 0.5 * (p_raw[:, 7:8] + p_raw[:, 8:9])
                        g_gate = ((fw > FINGER_HOLD_MIN_M_P6) & (fw < FINGER_HOLD_MAX_M_P6)).float()
                        g_pos_t = torch.from_numpy(st["goal_pos"].astype(np.float32)).to(device).view(1, 3)
                        cg_t = torch.cat([(g_pos_t - p_raw[:, 9:12]) * g_gate, g_gate], dim=-1)
                    else:
                        # STRICT ZERO goal_pos on PushCube-v1 / PullCube-v1 / StackCube-v1!
                        cg_t = zero_cg_t
                        if float(cg_t.abs().max().item()) > 0.0:
                            non_pickcube_nonzero_goal_count += 1
                    g_std = (cg_t - norm_t["g_mean"]) / norm_t["g_std"]

                    cand_n = pol.sample_chunks(
                        base_tok, hand_tok, p_std, g_std,
                        delta_base_tokens=delta_b, delta_hand_tokens=delta_h,
                        task_ids=task_id_t, view_mask=None,
                        ode_steps=ode_steps, ode_solver=ode_solver, generator=gen,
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

            # Always record current step's perturbed RGB for exact stride=1 Delta_phi on future replans!
            prev_step_base_rgb = b_rgb
            prev_step_hand_rgb = h_rgb
            prev_rgb_step = step

            st = wrapper.step_action(act, repeat=ACTION_REPEAT)
            steps_taken += 1
            funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if st["is_success"]:
                break

        row = funnel.summarize(seed=ep_seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken)
        row["task_id"] = task_id
        if task_id == "StackCube-v1":
            row["near_stack_under_3cm"] = bool(row["min_cube_to_goal_dist_m"] <= 0.03)
        ep_rows.append(row)

    assert non_pickcube_nonzero_goal_count == 0, f"CRITICAL: {task_id} leaked non-zero goal coordinates!"
    if observed_delta_strides:
        assert all(s == 1 for s in observed_delta_strides), (
            f"CRITICAL: Non-stride-1 Delta_phi observed: {set(observed_delta_strides)}"
        )

    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    agg = aggregate_pickcube_episodes(f"{arm_name}__{task_id}__{domain}", domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    if task_id == "StackCube-v1":
        agg["near_stack_under_3cm_count"] = int(sum(1 for e in ep_rows if e.get("near_stack_under_3cm", False)))
        agg["near_stack_under_3cm_rate"] = round(float(np.mean([e.get("near_stack_under_3cm", False) for e in ep_rows])), 4)
    agg["replan_every"] = int(replan_every)
    agg["delta_stride_macro_steps"] = 1
    agg["delta_stride_verified_all_eq_1"] = True
    agg["delta_stride_samples_checked"] = int(len(observed_delta_strides))
    agg["use_ema"] = bool(use_ema)
    agg["k_ema"] = float(k_ema) if use_ema else 0.0
    agg["k_grip"] = float(k_grip) if use_ema else 0.0
    agg["grip_window"] = int(grip_window) if use_ema else 1
    agg["ode_steps"] = int(ode_steps)
    agg["ode_solver"] = ode_solver
    agg["arm"] = arm_name
    agg["task_id"] = task_id
    agg["zero_goal_pos_enforced"] = not is_pickcube
    return agg


# ---------------------------------------------------------------------------
# 7. 4-Task Held-Out Val Fork Anti-BG-Override Audit (`seeds < 8000`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_4task_anti_bg_override_fork_audit(
    ds_dir: Path,
    dino_bb: FrozenPretrainedBackbone,
    arm_policies: Dict[str, SpatialCrossAttnFlowPolicyV9],
    device: torch.device,
    max_val_forks_per_task: Optional[int] = None,
) -> Dict[str, Any]:
    """Run held-out Val Fork `Act-to-BG SNR` & `Fork-Rank BG-Swap` audits across ALL 4 tasks (`seeds < 8000`)."""
    per_task: Dict[str, Any] = {}
    rep_keys_all: List[str] = []

    def _swap_arr(arr: np.ndarray, variant_id: int) -> np.ndarray:
        out = np.empty_like(arr)
        for i in range(len(arr)):
            out[i] = apply_bg_swap_perturbation(arr[i], bg_seed=variant_id)
        return out

    for tid in FOUR_TASKS:
        forks_h5 = ds_dir / DEFAULT_4TASK_FORK_FILES[tid]
        assert forks_h5.is_file(), f"Missing immutable forks HDF5 for {tid}: {forks_h5}"
        forks_sha = sha256_file(forks_h5)
        with h5py.File(forks_h5, "r") as ff:
            ep_seeds = ff["ep_seeds"][:].astype(np.int64)
            assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
            ep_ids = ff["episode_id"][:].astype(np.int64)
            uep = np.unique(ep_ids)
            cut = int(uep[int(len(uep) * 0.80)])
            val_idx = np.where(ep_ids >= cut)[0]
            if max_val_forks_per_task is not None and len(val_idx) > int(max_val_forks_per_task):
                val_idx = val_idx[: int(max_val_forks_per_task)]

            ctx_b = ff["ctx_base_pixels"][val_idx, -1]
            ctx_h = ff["ctx_hand_pixels"][val_idx, -1]
            f1_b = ff["fut1_base_pixels"][val_idx]
            f1_h = ff["fut1_hand_pixels"][val_idx]
            f2_b = ff["fut2_base_pixels"][val_idx]
            f2_h = ff["fut2_hand_pixels"][val_idx]
            val_seeds = ep_seeds[val_idx]

        M = len(val_idx)
        print(
            f"[p9a:bg_audit] {tid:12s} | M={M} held-out val forks "
            f"(seeds={int(val_seeds.min())}..{int(val_seeds.max())}, sha={forks_sha[:12]})",
            flush=True,
        )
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

        def _eval_rep(name: str, fn_extract):
            emb = {bg_k: fn_extract(toks_by_bg[bg_k]) for bg_k in ("bg0", "bg1", "bg2")}
            reps[name] = compute_bg_override_metrics_from_embeddings(
                emb["bg0"][0], emb["bg0"][1],
                emb["bg1"][0], emb["bg1"][1],
                emb["bg2"][0], emb["bg2"][1],
            )
            if name not in rep_keys_all:
                rep_keys_all.append(name)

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

        for arm_name, pol in arm_policies.items():
            pol.eval()

            def _enc_state(tk: Dict[str, np.ndarray], _p=pol) -> Tuple[np.ndarray, np.ndarray]:
                cb = torch.from_numpy(tk["ctx_b"][:, 1:]).to(device).float()
                ch = torch.from_numpy(tk["ctx_h"][:, 1:]).to(device).float()
                b1 = torch.from_numpy(tk["f1_b"][:, 1:]).to(device).float()
                h1 = torch.from_numpy(tk["f1_h"][:, 1:]).to(device).float()
                b2 = torch.from_numpy(tk["f2_b"][:, 1:]).to(device).float()
                h2 = torch.from_numpy(tk["f2_h"][:, 1:]).to(device).float()
                sp1 = _p.encode_spatial_features(b1, h1, delta_base_tokens=b1 - cb, delta_hand_tokens=h1 - ch)
                sp2 = _p.encode_spatial_features(b2, h2, delta_base_tokens=b2 - cb, delta_hand_tokens=h2 - ch)
                return sp1["h_spatial"].float().cpu().numpy(), sp2["h_spatial"].float().cpu().numpy()

            def _enc_cali_delta(tk: Dict[str, np.ndarray], _p=pol) -> Tuple[np.ndarray, np.ndarray]:
                cb = torch.from_numpy(tk["ctx_b"][:, 1:]).to(device).float()
                ch = torch.from_numpy(tk["ctx_h"][:, 1:]).to(device).float()
                b1 = torch.from_numpy(tk["f1_b"][:, 1:]).to(device).float()
                h1 = torch.from_numpy(tk["f1_h"][:, 1:]).to(device).float()
                b2 = torch.from_numpy(tk["f2_b"][:, 1:]).to(device).float()
                h2 = torch.from_numpy(tk["f2_h"][:, 1:]).to(device).float()
                sp0 = _p.encode_spatial_features(cb, ch, delta_base_tokens=torch.zeros_like(cb), delta_hand_tokens=torch.zeros_like(ch))
                sp1 = _p.encode_spatial_features(b1, h1, delta_base_tokens=b1 - cb, delta_hand_tokens=h1 - ch)
                sp2 = _p.encode_spatial_features(b2, h2, delta_base_tokens=b2 - cb, delta_hand_tokens=h2 - ch)
                return (
                    (sp1["h_spatial"] - sp0["h_spatial"]).float().cpu().numpy(),
                    (sp2["h_spatial"] - sp0["h_spatial"]).float().cpu().numpy(),
                )

            _eval_rep(f"{arm_name}__h_spatial", _enc_state)
            _eval_rep(f"{arm_name}__cali_delta_h", _enc_cali_delta)

        per_task[tid] = {
            "forks_h5": str(forks_h5),
            "forks_sha256": forks_sha,
            "num_val_forks": int(M),
            "val_seed_range": [int(val_seeds.min()), int(val_seeds.max())],
            "zero_blind_leakage": True,
            "representations": reps,
        }
        del pix_by_bg, toks_by_bg
        gc.collect()

    # 4-task macro-averaged representation summary
    macro_4task: Dict[str, Dict[str, Any]] = {}
    for rk in rep_keys_all:
        rows = [per_task[tid]["representations"][rk] for tid in FOUR_TASKS if rk in per_task[tid]["representations"]]
        macro_4task[rk] = {
            "num_tasks": len(rows),
            "mean_act_to_bg_snr_bg12": round(float(np.mean([r["act_to_bg_snr_bg12"] for r in rows])), 4),
            "mean_act_to_bg_snr_clean_vs_bg1": round(float(np.mean([r["act_to_bg_snr_clean_vs_bg1"] for r in rows])), 4),
            "mean_cross_bg_within_fork_match_rate": round(float(np.mean([r["cross_bg_within_fork_match_rate"] for r in rows])), 4),
            "mean_fork_dist_spearman_clean_vs_bg1": round(float(np.mean([r["fork_dist_spearman_clean_vs_bg1"] for r in rows])), 4),
            "mean_fork_rank_flip_rate_clean_vs_bg1": round(float(np.mean([r["fork_rank_flip_rate_clean_vs_bg1"] for r in rows])), 4),
        }
        print(
            f"[p9a:bg_audit:4task_avg] {rk:46s} | SNR(bg12)={macro_4task[rk]['mean_act_to_bg_snr_bg12']:6.2f}x "
            f"| CrossBG={macro_4task[rk]['mean_cross_bg_within_fork_match_rate']*100:5.1f}% "
            f"| ForkRank rho={macro_4task[rk]['mean_fork_dist_spearman_clean_vs_bg1']:.3f}",
            flush=True,
        )

    return {
        "tasks": list(FOUR_TASKS),
        "zero_blind_leakage": True,
        "bg_swap_orthogonal_to_visual_ood": True,
        "per_task": per_task,
        "macro_4task_avg": macro_4task,
    }


# ---------------------------------------------------------------------------
# 8. 4-Task Pooled Statistics & Manifest Helpers
# ---------------------------------------------------------------------------

def compute_4task_pooled_summaries_p9a(
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]],
    arm_order: Sequence[str] = ARM_ORDER_P9A,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute per-domain pooled (`n=192`) and grand-pooled (`n=576`) summaries with exhaustive `C(3,2)` stats."""
    pooled_by_domain: Dict[str, Any] = {}
    for dom in EVAL_DOMAINS:
        dom_arms: Dict[str, Any] = {}
        for arm in arm_order:
            eps_all, step_ls, rep_ls = [], [], []
            per_task_sr = {}
            for t_idx, tid in enumerate(FOUR_TASKS):
                rec = eval_matrix[tid][dom][arm]
                per_task_sr[tid] = round(float(rec["success_rate"]) * 100.0, 2)
                step_ls.append(float(rec["mean_step_latency_ms"]))
                rep_ls.append(float(rec["mean_replan_latency_ms"]))
                for e in rec["episodes"]:
                    e2 = dict(e)
                    e2["seed"] = t_idx * 100000 + int(e["seed"])
                    eps_all.append(e2)
            agg = aggregate_pickcube_episodes(f"{arm}__pooled4_{dom}", dom, eps_all, step_ls, 0.0)
            agg["mean_step_latency_ms"] = round(float(np.mean(step_ls)), 3)
            agg["mean_replan_latency_ms"] = round(float(np.mean(rep_ls)), 3)
            agg["per_task_sr_pct"] = per_task_sr
            dom_arms[arm] = agg
        pooled_by_domain[dom] = {
            "arms": dom_arms,
            "paired_stats_n192": compute_all_pairwise_stats(dom_arms, arm_order),
        }

    grand_arms: Dict[str, Any] = {}
    for arm in arm_order:
        eps_g, step_g, rep_g = [], [], []
        per_dom_sr = {}
        for d_idx, dom in enumerate(EVAL_DOMAINS):
            per_dom_sr[dom] = round(float(pooled_by_domain[dom]["arms"][arm]["success_rate"]) * 100.0, 2)
            for t_idx, tid in enumerate(FOUR_TASKS):
                rec = eval_matrix[tid][dom][arm]
                step_g.append(float(rec["mean_step_latency_ms"]))
                rep_g.append(float(rec["mean_replan_latency_ms"]))
                for e in rec["episodes"]:
                    e2 = dict(e)
                    e2["seed"] = (d_idx * 10 + t_idx) * 100000 + int(e["seed"])
                    eps_g.append(e2)
        agg = aggregate_pickcube_episodes(f"{arm}__grand_n576", "all_3_domains", eps_g, step_g, 0.0)
        agg["mean_step_latency_ms"] = round(float(np.mean(step_g)), 3)
        agg["mean_replan_latency_ms"] = round(float(np.mean(rep_g)), 3)
        agg["per_domain_sr_pct"] = per_dom_sr
        grand_arms[arm] = agg
    grand_pooled = {
        "arms": grand_arms,
        "paired_stats_n576": compute_all_pairwise_stats(grand_arms, arm_order),
    }
    return pooled_by_domain, grand_pooled


def write_phase9a_manifest(out_dir: Path, files: Sequence[Path]) -> Path:
    """Write `phase9a_manifest.sha256.json` covering all Phase 9A artifacts."""
    entries: Dict[str, Dict[str, Any]] = {}
    for fp in files:
        if fp.is_file():
            rel = str(fp.relative_to(out_dir)) if fp.is_relative_to(out_dir) else fp.name
            entries[rel] = {
                "bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            }
    manifest = {
        "schema": "phase9a_manifest_sha256_v1",
        "phase": "9A",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
    }
    mpath = out_dir / "phase9a_manifest.sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


# ---------------------------------------------------------------------------
# 9. End-to-End Phase 9A Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Phase 9A: 4-Task Real-Time Motion-Spatial Generalist + Official MIT V-JEPA 2-AC Dense 80-Token Distillation",
    )
    ap.add_argument("--ds-dir", type=Path, default=Path("/scratch/embodied/datasets"))
    ap.add_argument("--stackcube-h5", type=Path, default=None, help="Optional override path for StackCube-v1 demos HDF5")
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--vjepa2-ckpt", type=Path, default=DEFAULT_VJEPA2_CKPT)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/scratch/p9a_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v9_4task"))
    ap.add_argument("--flow-epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--ode-steps", type=int, default=4)
    ap.add_argument("--ode-solver", type=str, default="rk2", choices=("rk2", "euler"))
    ap.add_argument("--replan-every", type=int, default=1)
    ap.add_argument("--k-ema", type=float, default=0.05)
    ap.add_argument("--k-grip", type=float, default=0.50)
    ap.add_argument("--grip-window", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lambda-cali-idm", type=float, default=0.15)
    ap.add_argument("--lambda-invar", type=float, default=0.25)
    ap.add_argument("--lambda-vjepa2", type=float, default=0.35)
    ap.add_argument("--vjepa2-motion-weight", type=float, default=0.50)
    ap.add_argument("--vjepa2-batch-size", type=int, default=32)
    ap.add_argument("--dino-batch-size", type=int, default=64)
    ap.add_argument("--num-keypoints", type=int, default=32)
    ap.add_argument("--num-motion-keypoints", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-blocks", type=int, default=3)
    ap.add_argument("--view-dropout-p", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=9200)
    ap.add_argument("--reuse-trained-ckpts", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Fast smoke run (4 eps/task, 4 epochs, 4 blind seeds)")
    args = ap.parse_args()

    if args.quick:
        args.flow_epochs = min(args.flow_epochs, 4)

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    t_start_all = time.perf_counter()
    assert_cuda_le_128()
    assert torch.cuda.is_available(), "CUDA GPU required for Phase 9A!"
    device = torch.device("cuda:0")
    gpu_total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    hc6_stack = verify_stackcube_procedural_apache2()

    # 1. Load & Merge ALL 4 Commercial-Safe Dual-View Demo Datasets (Zero Blind-Seed Leakage!)
    ds = load_4task_demo_datasets(
        args.ds_dir,
        stackcube_h5_override=args.stackcube_h5,
        max_eps_per_task=(6 if args.quick else None),
    )
    all_base = ds["base_rgb"]
    all_hand = ds["hand_rgb"]
    all_act = ds["actions"]
    all_qpos = ds["qpos"]
    all_prop = ds["proprio_16d"]
    all_goal = ds["goal_pos_3d"]
    all_ispick = ds["frame_is_pickcube"]
    ep_starts = ds["ep_starts"]
    ep_lengths = ds["ep_lengths"]
    ep_tids = ds["ep_tids"]
    train_ep_mask = ds["train_ep_mask"]
    N_frames = int(len(all_act))
    print(
        f"[p9a] Loaded 4 tasks: {len(ep_starts)} demos, {N_frames} total frames "
        f"(sig={ds['dataset_signature']}, GPU={torch.cuda.get_device_name(device)}, "
        f"VRAM={gpu_total_bytes / (1024**3):.1f} GiB)",
        flush=True,
    )

    # 2. Extract Real Official MIT V-JEPA 2-AC ViT-g (1.32B) Dense 80-Token Teacher Bank & Free 1.32B Immediately!
    vjepa2_dense80_np, vjepa2_meta = load_or_extract_vjepa2_dense80_bank(
        vjepa2_ckpt=args.vjepa2_ckpt,
        base_rgb=all_base,
        hand_rgb=all_hand,
        dataset_signature=ds["dataset_signature"],
        cache_dir=args.cache_dir,
        device=device,
        batch_size=args.vjepa2_batch_size,
    )

    # 3. Extract Frozen Apache-2.0 DINOv2-Small Clean + Orthogonal Global-PhotoJitter Patch Banks (memmap-streamed!)
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    assert dino_bb.weights_sha256 == EXPECTED_DINOV2_MODEL_SHA256, (
        f"CRITICAL: DINOv2-Small SHA-256 mismatch: {dino_bb.weights_sha256} != {EXPECTED_DINOV2_MODEL_SHA256}"
    )
    dino_sha_before = module_state_checksum(dino_bb)
    t_d = time.perf_counter()
    dino_cache_dir = args.cache_dir if args.cache_dir is not None else (args.out_dir / "_memmap_cache")
    dino_cache_dir.mkdir(parents=True, exist_ok=True)
    sig_tag = ds["dataset_signature"][:12]

    base_patches_np = extract_dinov2_patches_to_memmap(
        dino_bb, all_base, device, batch_size=args.dino_batch_size,
        cache_npy=dino_cache_dir / f"dino_base_clean_{sig_tag}.npy",
    )
    pj_base_patches_np = extract_dinov2_patches_to_memmap(
        dino_bb, all_base, device, batch_size=args.dino_batch_size,
        cache_npy=dino_cache_dir / f"dino_base_pj_{sig_tag}.npy",
        photojitter_seed=args.seed + 501, ep_starts=ep_starts, ep_lengths=ep_lengths,
    )
    # Free base RGB (4.46 GB) BEFORE processing hand RGB!
    ds["base_rgb"] = None
    del all_base
    gc.collect()

    hand_patches_np = extract_dinov2_patches_to_memmap(
        dino_bb, all_hand, device, batch_size=args.dino_batch_size,
        cache_npy=dino_cache_dir / f"dino_hand_clean_{sig_tag}.npy",
    )
    pj_hand_patches_np = extract_dinov2_patches_to_memmap(
        dino_bb, all_hand, device, batch_size=args.dino_batch_size,
        cache_npy=dino_cache_dir / f"dino_hand_pj_{sig_tag}.npy",
        photojitter_seed=args.seed + 502, ep_starts=ep_starts, ep_lengths=ep_lengths,
    )
    # Free hand RGB (4.46 GB) immediately!
    ds["hand_rgb"] = None
    del all_hand
    gc.collect()
    print(
        f"[p9a:dino] Streamed clean + orthogonal-photojitter 16x16 fp16 memmap patch banks ({N_frames} frames) "
        f"in {time.perf_counter() - t_d:.1f}s",
        flush=True,
    )

    # 4. Build Shared Synchronized 2x View-Dropout 4-Task Dataset (Equal Budget Across ALL 3 Arms!)
    vm_view0 = np.ones((N_frames, 2), dtype=np.float32)
    vm_gen = torch.Generator(device="cpu").manual_seed(args.seed + 102)
    vm_view1 = sample_view_dropout_mask(
        N_frames, p_drop=args.view_dropout_p, device=torch.device("cpu"), generator=vm_gen,
    ).numpy()
    fdata = build_spatial_4task_dataset(
        view_masks_list=[vm_view0, vm_view1],
        proprio_16d=all_prop,
        goal_pos_3d=all_goal,
        frame_is_pickcube=all_ispick,
        actions=all_act,
        qpos=all_qpos,
        ep_starts=ep_starts,
        ep_lengths=ep_lengths,
        ep_tids=ep_tids,
        train_ep_mask=train_ep_mask,
        chunk_size=args.chunk_size,
    )
    norm_t_shared = make_goal_flow_norm_tensors(fdata, device)

    # Smart VRAM/RAM staging AFTER freeing raw RGB (0 GB RGB left!):
    #   - >= 60 GiB VRAM (A100/H100 80GB): keep ALL 5 fp16 banks (~30 GB) directly in GPU VRAM.
    #   - 20..59 GiB VRAM (L4 22GB / RTX 4090 24GB): keep shared clean `base+hand` (11.66 GB) in GPU VRAM
    #     for ~35x faster Arm 0-2 training, and materialize optional `pj`/`vjepa2` lazily as contiguous CPU
    #     torch.Tensors (11.66 / 18.33 GB << 53 GiB RAM) for fast multi-threaded index_select (zero disk seeks!).
    #   - < 20 GiB VRAM: keep read-only memmap streaming.
    keep_all_banks_on_gpu = bool(gpu_total_bytes >= int(60.0 * (1024 ** 3)))
    keep_clean_on_gpu = bool(gpu_total_bytes >= int(20.0 * (1024 ** 3)))
    base_patches_bank: Any = (
        torch.from_numpy(np.array(base_patches_np, copy=True)).to(device)
        if keep_clean_on_gpu
        else base_patches_np
    )
    hand_patches_bank: Any = (
        torch.from_numpy(np.array(hand_patches_np, copy=True)).to(device)
        if keep_clean_on_gpu
        else hand_patches_np
    )
    if keep_clean_on_gpu:
        base_patches_np = hand_patches_np = None
        gc.collect()

    # 5. Train 3 REM-P4-3 Bit-Identical Initialized 4-Task Arms!
    fl_dir = args.out_dir / "spatial_flow_models"
    fl_dir.mkdir(parents=True, exist_ok=True)
    flow_meta: Dict[str, Any] = {}
    arm_policies: Dict[str, SpatialCrossAttnFlowPolicyV9] = {}
    ckpt_paths: List[Path] = []
    inf_init_ref: Optional[Dict[str, torch.Tensor]] = None
    inf_init_sha: str = ""
    inf_init_tensor_count: int = 0
    inf_param_count_ref: Optional[int] = None

    pj_base_bank: Any = None
    pj_hand_bank: Any = None
    vj_bank: Any = None

    for arm_name in ARM_ORDER_P9A:
        cfg = ARM_CONFIGS_P9A[arm_name]
        use_orthoreg = bool(cfg["use_orthoreg"])
        lam_inv = float(args.lambda_invar if use_orthoreg else 0.0)
        lam_vj = float(args.lambda_vjepa2 if cfg["lambda_vjepa2"] > 0.0 else 0.0)
        use_vj_head = bool(lam_vj > 0.0)

        # Stage optional banks onto GPU (80GB) or contiguous CPU RAM torch.Tensor (20-24GB, zero disk seeks!)
        if use_orthoreg and pj_base_bank is None:
            if keep_all_banks_on_gpu:
                pj_base_bank = torch.from_numpy(np.array(pj_base_patches_np, copy=True)).to(device)
                pj_hand_bank = torch.from_numpy(np.array(pj_hand_patches_np, copy=True)).to(device)
            elif keep_clean_on_gpu:
                pj_base_bank = torch.from_numpy(np.array(pj_base_patches_np, copy=True))
                pj_hand_bank = torch.from_numpy(np.array(pj_hand_patches_np, copy=True))
            else:
                pj_base_bank = pj_base_patches_np
                pj_hand_bank = pj_hand_patches_np
            if keep_clean_on_gpu:
                pj_base_patches_np = pj_hand_patches_np = None
                gc.collect()
        if use_vj_head and vj_bank is None:
            if keep_all_banks_on_gpu:
                vj_bank = torch.from_numpy(np.array(vjepa2_dense80_np, copy=True)).to(device)
            elif keep_clean_on_gpu:
                vj_bank = torch.from_numpy(np.array(vjepa2_dense80_np, copy=True))
            else:
                vj_bank = vjepa2_dense80_np
            if keep_clean_on_gpu:
                vjepa2_dense80_np = None
                gc.collect()

        set_all_seeds(args.seed + 700)
        pol_train = SpatialCrossAttnFlowPolicyV9(
            token_dim=dino_bb.token_dim,
            num_keypoints=args.num_keypoints,
            num_motion_keypoints=args.num_motion_keypoints,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_blocks=args.num_blocks,
            ffn_dim=args.d_model * 4,
            embed_dim=0,
            proprio_dim=PROPRIO_DIM,
            goal_dim=GOAL_DIM,
            num_tasks=NUM_TASK_TOKENS,
            task_emb_dim=32,
            chunk_size=args.chunk_size,
            action_dim=ACTION_DIM,
            dropout=0.10,
            use_cali_idm=True,
            use_vjepa2_distill=use_vj_head,
            vjepa2_dim=VJEPA2_EMBED_DIM,
        ).to(device)

        cur_inf_sd = pol_train.inference_state_dict()
        cur_inf_sha = inference_state_checksum(cur_inf_sd)
        cur_inf_params = pol_train.inference_param_count()
        if inf_init_ref is None:
            inf_init_ref = {k: v.clone() for k, v in cur_inf_sd.items()}
            inf_init_sha = cur_inf_sha
            inf_init_tensor_count = len(inf_init_ref)
            inf_param_count_ref = cur_inf_params
        else:
            assert list(cur_inf_sd.keys()) == list(inf_init_ref.keys()), f"REM-P4-3 key mismatch on {arm_name}!"
            assert all(torch.equal(inf_init_ref[k], cur_inf_sd[k]) for k in inf_init_ref), (
                f"REM-P4-3 bit-identical init mismatch on {arm_name}!"
            )
            assert cur_inf_sha == inf_init_sha and cur_inf_params == inf_param_count_ref

        fp = fl_dir / f"flow_{arm_name}.safetensors"
        ckpt_paths.append(fp)
        if args.reuse_trained_ckpts and fp.is_file():
            pol_inf = SpatialCrossAttnFlowPolicyV9(
                token_dim=dino_bb.token_dim,
                num_keypoints=args.num_keypoints,
                num_motion_keypoints=args.num_motion_keypoints,
                d_model=args.d_model,
                num_heads=args.num_heads,
                num_blocks=args.num_blocks,
                ffn_dim=args.d_model * 4,
                embed_dim=0,
                proprio_dim=PROPRIO_DIM,
                goal_dim=GOAL_DIM,
                num_tasks=NUM_TASK_TOKENS,
                task_emb_dim=32,
                chunk_size=args.chunk_size,
                action_dim=ACTION_DIM,
                dropout=0.10,
                use_cali_idm=False,
                use_vjepa2_distill=False,
            ).to(device)
            sd_loaded = safetensors_load(str(fp))
            assert not any(is_p9a_training_only_key(k) for k in sd_loaded.keys())
            pol_inf.load_state_dict(sd_loaded, strict=True)
            pol_inf.eval()
            fm = {
                "reused_from_disk": True,
                "inference_policy_params": int(pol_inf.inference_param_count()),
                "saved_tensor_count": int(len(sd_loaded)),
                "training_only_heads_stripped": True,
                "use_orthoreg": use_orthoreg,
                "lambda_cali_idm": float(args.lambda_cali_idm),
                "lambda_invar": lam_inv,
                "lambda_vjepa2": lam_vj,
                "epochs": int(args.flow_epochs),
                "chunk_size": int(args.chunk_size),
                "ode_steps": int(args.ode_steps),
                "ode_solver": args.ode_solver,
                "num_train_samples_per_epoch": int(fdata["num_train_samples_per_epoch"]),
                "checkpoint_path": str(fp),
                "checkpoint_sha256": sha256_file(fp),
            }
            print(f"[p9a:flow] Reused {fp.name} (sha={fm['checkpoint_sha256'][:12]})", flush=True)
        else:
            pol_inf, fm = train_spatial_4task_flow_v9(
                fdata,
                base_patches_bank,
                hand_patches_bank,
                pol_train,
                epochs=args.flow_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                ode_steps=args.ode_steps,
                seed=args.seed + 700,
                device=device,
                ckpt_path=fp,
                tag=f"flow_{arm_name}",
                use_orthoreg=use_orthoreg,
                pj_base_patches_bank=pj_base_bank if use_orthoreg else None,
                pj_hand_patches_bank=pj_hand_bank if use_orthoreg else None,
                vjepa2_dense80_bank=vj_bank if use_vj_head else None,
                ema_decay=args.ema_decay,
                lambda_cali_idm=args.lambda_cali_idm,
                lambda_invar=lam_inv,
                lambda_vjepa2=lam_vj,
                vjepa2_motion_weight=args.vjepa2_motion_weight,
                ode_solver=args.ode_solver,
            )
        del pol_train
        flow_meta[arm_name] = fm
        arm_policies[arm_name] = pol_inf

    # Free ALL training token banks before fork audit & ManiSkill 3 rollout evaluation!
    base_patches_bank = hand_patches_bank = pj_base_bank = pj_hand_bank = vj_bank = None
    base_patches_np = hand_patches_np = pj_base_patches_np = pj_hand_patches_np = vjepa2_dense80_np = None
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[p9a:init] REM-P4-3 VERIFIED: {inf_init_tensor_count}/{inf_init_tensor_count} bit-identical inference "
        f"tensors across ALL 3 arms (sha={inf_init_sha[:12]}, inf_params={inf_param_count_ref:,}) | "
        f"post-train GPU alloc={torch.cuda.memory_allocated(device)/1e6:.0f} MiB",
        flush=True,
    )

    # 6. Held-Out Val Fork Anti-BG-Override Audits across ALL 4 Tasks (seeds < 8000!)
    bg_fork_audit_4task = run_4task_anti_bg_override_fork_audit(
        ds_dir=args.ds_dir,
        dino_bb=dino_bb,
        arm_policies=arm_policies,
        device=device,
        max_val_forks_per_task=(16 if args.quick else None),
    )
    torch.cuda.empty_cache()

    # 7. Full 4-Task Blind Closed-Loop Evaluation (`4 tasks x 3 domains x 48 seeds x 3 arms = 1,728` eps!)
    test_seeds = list(BLIND_EVAL_SEEDS[:4]) if args.quick else list(BLIND_EVAL_SEEDS)
    bg_seeds = list(BG_SWAP_STRESS_SEEDS[:4]) if args.quick else list(BG_SWAP_STRESS_SEEDS)

    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {tid: {dom: {} for dom in EVAL_DOMAINS} for tid in FOUR_TASKS}
    pairwise_per_task_domain: Dict[str, Dict[str, Any]] = {tid: {} for tid in FOUR_TASKS}
    bg_swap_stress_all_arms: Dict[str, Any] = {}
    bg_swap_vs_clean_by_arm: Dict[str, Any] = {}
    ablation_clean_id: Dict[str, Any] = {}
    ablation_pairwise_clean_id: Dict[str, Any] = {}
    best_arm: str = ARM_ORDER_P9A[-1]

    for tid in FOUR_TASKS:
        max_steps = TASK_MAX_MACRO_STEPS_P9A[tid]
        wrapper = DualViewTabletopEnvWrapper(tid, img_size=IMG_SIZE, max_episode_steps=(max_steps + 15) * ACTION_REPEAT)
        try:
            for dom in EVAL_DOMAINS:
                for arm_name in ARM_ORDER_P9A:
                    res = evaluate_spatial_4task_domain(
                        arm_name=arm_name,
                        task_id=tid,
                        domain=dom,
                        wrapper=wrapper,
                        dino_bb=dino_bb,
                        pol=arm_policies[arm_name],
                        norm_t=norm_t_shared,
                        test_seeds=test_seeds,
                        max_macro_steps=max_steps,
                        replan_every=args.replan_every,
                        ode_steps=args.ode_steps,
                        use_ema=True,
                        k_ema=args.k_ema,
                        k_grip=args.k_grip,
                        grip_window=args.grip_window,
                        device=device,
                        ode_solver=args.ode_solver,
                    )
                    eval_matrix[tid][dom][arm_name] = res
                    fn = res["funnel"]
                    print(
                        f"[p9a:eval] {tid:12s} | {dom:17s} | {arm_name:30s} | "
                        f"SR={res['success_count']:2d}/{len(test_seeds)} ({res['success_rate']*100:5.2f}%) "
                        f"R={fn['reached_cube_rate']*100:4.0f}% G={fn['grasped_cube_rate']*100:4.0f}% "
                        f"L={fn['lifted_cube_rate']*100:4.0f}% d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm "
                        f"step={res['mean_step_latency_ms']:4.1f}ms rep={res['mean_replan_latency_ms']:4.1f}ms "
                        f"stride={res['delta_stride_macro_steps']}",
                        flush=True,
                    )
                pairwise_per_task_domain[tid][dom] = compute_all_pairwise_stats(eval_matrix[tid][dom], ARM_ORDER_P9A)

            # On StackCube-v1, ALSO run:
            #   (a) Orthogonal BG-Swap Stress (n=24, 8000..8023) across ALL 3 arms (72 eps!)
            #   (b) Stride-Aligned Ablation (`replan2_no_ema`, `replan1_no_ema`, `replan1_act_ema`) on Clean ID!
            if tid == "StackCube-v1":
                bg_seed_set = set(bg_seeds)
                for arm_name in ARM_ORDER_P9A:
                    res_bg = evaluate_spatial_4task_domain(
                        arm_name=arm_name,
                        task_id="StackCube-v1",
                        domain="bg_swap_stress",
                        wrapper=wrapper,
                        dino_bb=dino_bb,
                        pol=arm_policies[arm_name],
                        norm_t=norm_t_shared,
                        test_seeds=bg_seeds,
                        max_macro_steps=max_steps,
                        replan_every=args.replan_every,
                        ode_steps=args.ode_steps,
                        use_ema=True,
                        k_ema=args.k_ema,
                        k_grip=args.k_grip,
                        grip_window=args.grip_window,
                        device=device,
                        ode_solver=args.ode_solver,
                    )
                    bg_swap_stress_all_arms[arm_name] = res_bg
                    clean_sub = [e for e in eval_matrix["StackCube-v1"]["clean_id"][arm_name]["episodes"] if int(e["seed"]) in bg_seed_set]
                    clean_sub_sr = float(np.mean([e["solved"] for e in clean_sub]))
                    bg_sr = float(res_bg["success_rate"])
                    ret_pct = round(100.0 * bg_sr / max(clean_sub_sr, 1e-6), 2) if clean_sub_sr > 0.0 else 0.0
                    bg_swap_vs_clean_by_arm[arm_name] = {
                        "clean_n24_sr": round(clean_sub_sr, 4),
                        "bg_swap_n24_sr": round(bg_sr, 4),
                        "task_retention_vs_clean_pct": ret_pct,
                        "paired_stats_vs_clean": paired_stats_pickcube(
                            f"{arm_name}_bg_swap", f"{arm_name}_clean", res_bg["episodes"], clean_sub,
                        ),
                    }
                    print(
                        f"[p9a:bg_stress] StackCube-v1 | {arm_name:30s} | "
                        f"BG-Swap={res_bg['success_count']:2d}/{len(bg_seeds)} ({bg_sr*100:5.2f}%) "
                        f"vs Clean={clean_sub_sr*100:5.2f}% (Ret={ret_pct:5.1f}%)",
                        flush=True,
                    )
                bg_swap_pairwise_n24 = compute_all_pairwise_stats(bg_swap_stress_all_arms, ARM_ORDER_P9A)

                # Select top arm across ALL 4 tasks x 3 domains (grand pooled) for Stride-Aligned Ablation
                _tmp_dom, _tmp_grand = compute_4task_pooled_summaries_p9a(eval_matrix, ARM_ORDER_P9A)
                best_arm = max(
                    ARM_ORDER_P9A,
                    key=lambda a: (
                        int(_tmp_grand["arms"][a]["success_count"]),
                        int(eval_matrix["StackCube-v1"]["clean_id"][a]["success_count"]),
                        -float(_tmp_grand["arms"][a]["mean_final_cube_to_goal_dist_m"]),
                    ),
                )
                pol_b = arm_policies[best_arm]
                print(f"[p9a:ablation] Stride-1 Aligned Ablation on StackCube-v1 Clean ID | Top Arm = {best_arm}", flush=True)
                res_rep2 = evaluate_spatial_4task_domain(
                    arm_name=f"{best_arm}__replan2_no_ema",
                    task_id="StackCube-v1",
                    domain="clean_id",
                    wrapper=wrapper,
                    dino_bb=dino_bb,
                    pol=pol_b,
                    norm_t=norm_t_shared,
                    test_seeds=test_seeds,
                    max_macro_steps=max_steps,
                    replan_every=2,
                    ode_steps=args.ode_steps,
                    use_ema=False,
                    k_ema=0.0,
                    k_grip=0.0,
                    grip_window=1,
                    device=device,
                    ode_solver=args.ode_solver,
                )
                res_rep1_no_ema = evaluate_spatial_4task_domain(
                    arm_name=f"{best_arm}__replan1_no_ema",
                    task_id="StackCube-v1",
                    domain="clean_id",
                    wrapper=wrapper,
                    dino_bb=dino_bb,
                    pol=pol_b,
                    norm_t=norm_t_shared,
                    test_seeds=test_seeds,
                    max_macro_steps=max_steps,
                    replan_every=1,
                    ode_steps=args.ode_steps,
                    use_ema=False,
                    k_ema=0.0,
                    k_grip=0.0,
                    grip_window=1,
                    device=device,
                    ode_solver=args.ode_solver,
                )
                res_rep1_ema = eval_matrix["StackCube-v1"]["clean_id"][best_arm]
                ablation_clean_id = {
                    "replan2_no_ema": res_rep2,
                    "replan1_no_ema": res_rep1_no_ema,
                    "replan1_act_ema": res_rep1_ema,
                }
                for mk in ABLATION_MODES_P9A:
                    assert ablation_clean_id[mk]["delta_stride_macro_steps"] == 1
                    r_m = ablation_clean_id[mk]
                    print(
                        f"[p9a:ablation] StackCube-v1 clean_id | {mk:16s} | "
                        f"SR={r_m['success_count']:2d}/{len(test_seeds)} ({r_m['success_rate']*100:5.2f}%) "
                        f"step={r_m['mean_step_latency_ms']:4.1f}ms rep={r_m['mean_replan_latency_ms']:4.1f}ms "
                        f"stride={r_m['delta_stride_macro_steps']}",
                        flush=True,
                    )
                ablation_pairwise_clean_id = compute_all_pairwise_stats(ablation_clean_id, ABLATION_MODES_P9A)
        finally:
            wrapper.close()

    # Assert frozen DINOv2-Small remained 100% immutable!
    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"

    pooled_by_domain, grand_pooled = compute_4task_pooled_summaries_p9a(eval_matrix, ARM_ORDER_P9A)
    stackcube_pooled_n144 = compute_stackcube_pooled_n144(eval_matrix["StackCube-v1"], ARM_ORDER_P9A)

    print("\n================ PHASE 9A 4-TASK V-JEPA 2-AC SPATIAL SUMMARY ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (pooled n={len(test_seeds)*len(FOUR_TASKS)} across 4 tasks) ---", flush=True)
        for arm in ARM_ORDER_P9A:
            a = pooled_by_domain[dom]["arms"][arm]
            print(
                f"  {arm:32s} | SR={a['success_count']:3d}/{a['num_episodes']} ({a['success_rate']*100:5.2f}%) "
                f"tasks={a['per_task_sr_pct']} | step={a['mean_step_latency_ms']:5.2f}ms rep={a['mean_replan_latency_ms']:5.2f}ms",
                flush=True,
            )
    print(f"--- GRAND POOLED (n={len(test_seeds)*len(FOUR_TASKS)*len(EVAL_DOMAINS)}/arm) ---", flush=True)
    for arm in ARM_ORDER_P9A:
        a = grand_pooled["arms"][arm]
        print(
            f"  {arm:32s} | SR={a['success_count']:3d}/{a['num_episodes']} ({a['success_rate']*100:5.2f}%) "
            f"doms={a['per_domain_sr_pct']} | step={a['mean_step_latency_ms']:5.2f}ms rep={a['mean_replan_latency_ms']:5.2f}ms",
            flush=True,
        )
    for pk, pv in grand_pooled["paired_stats_n576"].items():
        print(
            f"  PAIR {pk:64s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp "
            f"mc_p={pv['mcnemar_exact_p_2sided']:.5g} fi_p={pv['fisher_exact_p_2sided']:.5g} "
            f"dist_t={pv['dist_paired_t_p']:.5g}",
            flush=True,
        )

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "9A",
        "license_tier": "commercial_safe",
        "quick_mode": bool(args.quick),
        "tasks": list(FOUR_TASKS),
        "arms": list(ARM_ORDER_P9A),
        "arm_configs": ARM_CONFIGS_P9A,
        "best_arm": best_arm,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_vram_gib": round(gpu_total_bytes / (1024.0 ** 3), 2),
        "hc6_stackcube_audit": hc6_stack,
        "dataset_audit": ds["dataset_audit"],
        "total_demo_frames": N_frames,
        "blind_eval_pool": {
            "seed_start": test_seeds[0],
            "seed_end": test_seeds[-1],
            "n_per_task": len(test_seeds),
            "n_pooled_domain": len(test_seeds) * len(FOUR_TASKS),
            "n_grand_pooled": len(test_seeds) * len(FOUR_TASKS) * len(EVAL_DOMAINS),
        },
        "architecture_and_contract": {
            "policy_class": "SpatialCrossAttnFlowPolicyV9",
            "decoder_block_class": "FastSpatialFlowDecoderBlockV9",
            "kv_cache_precompute_once_per_replan": True,
            "fused_sdpa_enabled": True,
            "ode_solver": args.ode_solver,
            "ode_steps": int(args.ode_steps),
            "patch_inst_norm_enabled": True,
            "embed_dim_z_dual": 0,
            "pure_spatial_no_phase7_192d_concat": True,
            "motion_jepa_delta_phi_stride1_aligned": True,
            "cali_pure_delta_idm_training_only": True,
            "vjepa2_dense80_splitview_distill_training_only": True,
            "zero_test_time_132b_overhead": True,
            "causal_goal_gate_contract": {
                "finger_hold_min_m": FINGER_HOLD_MIN_M_P6,
                "finger_hold_max_m": FINGER_HOLD_MAX_M_P6,
                "pickcube_only_19d": True,
                "push_pull_stack_zero_goal_hard_asserted": True,
                "train_gate_active_rate_by_task": fdata["train_gate_active_rate_by_task"],
            },
            "task_sampling_mass_share": fdata["task_sampling_mass_share"],
            "stackcube_causal_weight_audit": fdata["stackcube_causal_weight_audit"],
            "d_model": int(args.d_model),
            "num_heads": int(args.num_heads),
            "num_blocks": int(args.num_blocks),
            "num_keypoints": int(args.num_keypoints),
            "num_motion_keypoints": int(args.num_motion_keypoints),
            "spatial_tokens_base": NUM_BASE_SPATIAL_TOKENS,
            "spatial_tokens_hand": NUM_HAND_SPATIAL_TOKENS,
            "spatial_tokens_total": NUM_TOTAL_SPATIAL_TOKENS,
            "chunk_size": int(args.chunk_size),
            "replan_every_main": int(args.replan_every),
            "act_ema_enabled_main": True,
            "act_ema_k_arm": float(args.k_ema),
            "act_ema_k_grip": float(args.k_grip),
            "act_ema_grip_window": int(args.grip_window),
            "view_dropout_p": float(args.view_dropout_p),
        },
        "rem_p4_3_identical_init": {
            "inference_tensors_equal_across_all_3_arms": int(inf_init_tensor_count),
            "inference_init_sha256": inf_init_sha,
            "inference_param_count_equal_across_all_3_arms": int(inf_param_count_ref or 0),
        },
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "vjepa2_ac_dense80_teacher": vjepa2_meta,
        "flow_training": flow_meta,
        "anti_bg_override_fork_audit_4task": bg_fork_audit_4task,
        "eval_matrix": eval_matrix,
        "pairwise_per_task_domain_n48": pairwise_per_task_domain,
        "pooled_by_domain_n192": pooled_by_domain,
        "grand_pooled_n576": grand_pooled,
        "stackcube_pooled_3domains_n144": stackcube_pooled_n144,
        "stackcube_bg_swap_stress_all_3_arms_n24": {
            "seed_range": [bg_seeds[0], bg_seeds[-1]],
            "n_per_arm": len(bg_seeds),
            "arms": bg_swap_stress_all_arms,
            "vs_clean_n24_by_arm": bg_swap_vs_clean_by_arm,
            "pairwise_arms_n24": bg_swap_pairwise_n24,
        },
        "stride1_aligned_ablation_stackcube_clean_id": {
            "best_arm": best_arm,
            "modes": list(ABLATION_MODES_P9A),
            "all_modes_delta_stride_eq_1": True,
            "by_mode": ablation_clean_id,
            "pairwise_modes": ablation_pairwise_clean_id,
        },
        "total_elapsed_s": round(time.perf_counter() - t_start_all, 2),
    }

    out_json = args.out_dir / "phase9a_4task_vjepa2_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mpath = write_phase9a_manifest(args.out_dir, [out_json, *ckpt_paths])
    print(f"[p9a] Saved {out_json} + manifest {mpath} (total={report['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
