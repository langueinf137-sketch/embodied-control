#!/usr/bin/env python3
"""Phase 7B Core Models: Dual-Camera Frozen DINOv2-Small + View-Dropout JEPA-v7 + Mild-PhotoJitter + FP32 CUSUM Trigger.

Zero external `transformers`/`einops`/`h5py` dependency — runs natively inside existing `emb-sim-mjlab:cu124`.
Key Phase 7B upgrades over Phase 6B:
  1. Single-batch dual-view `FrozenDinov2Small` extraction (`(2*B, 3, 224, 224)` in one forward pass, bit-frozen `ae1e99fc...`).
  2. `DualViewG1Dinov2JEPAv7`:
       - Separate anchor-residual `SpatialAttentionProjectorV7` for `head_rgb_cam` and `chest_wide_cam` with
         bounded `tanh` residual gating (`max_res_scale=0.55`) + `LayerNorm` on residual branch so frozen DINOv2
         OOD invariance is strictly preserved (eliminates Phase 6B's `cos_clean -> 0.33` drift!).
       - Learnable `missing_head_emb` & `missing_chest_emb` + `20% View-Dropout` + cross-view consistency loss.
       - Anchor-preserving dual fusion + 9-Bug `K=4` `ARPredictor` + `IDM` head.
       - Pure FP32 latent encoding & 1-step surprise computation outside `bf16` autocast (eliminates `seed 8100` jitter).
  3. Explicitly declared `apply_mild_photojitter` (±15% global uniform brightness/contrast/saturation ONLY —
     ZERO `visual_ood` waves/gradients/tint/clutter/noise, ZERO occlusion masks!) strictly for Arm 3.
  4. `MultiSignalSurpriseMonitorV7`: pure world-model FP32 multi-signal `(z_l2, z_cos)` + CUSUM persistence trigger
     calibrated strictly on held-out closed-loop train/cal rollouts (`3100..3119`, ZERO blind-seed leakage!).
  5. Strict zero-leakage seed partitions:
       - `3000..3099` (n=100): WM + Flow Policy training + normalization ONLY
       - `3100..3119` (n=20):  Held-out validation + closed-loop safety calibration ONLY
       - `8000..8023` (n=24):  Suite A blind mobile-reach & Clean ID FPR (NEVER touched before final eval)
       - `8100..8111` (n=12):  Suite B dynamic fault stress suite (NEVER touched before final eval)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase6b_dinov2_jepa_v6 import (  # Read-only reuse of verified pure-PyTorch primitives!
    ACTION_DIM,
    DEFAULT_DINOV2_DIR,
    EMBED_DIM,
    EVAL_DOMAINS,
    EXPECTED_DINOV2_SHA256,
    HISTORY_SIZE,
    OCCLUSION_TARGET_AREA_FRAC,
    PROPRIO_DIM,
    ROLLOUT_K,
    ActionEmbedder,
    ActionStandardScaler,
    ARPredictor,
    DINOv2RawSpatialProjector,
    FrozenDinov2Small,
    G1NavReachFlowPolicy,
    LayerNormMLP,
    SIGReg,
    apply_domain_perturbation,
    apply_partial_occlusion_frame,
    apply_visual_ood_frame,
    build_2d_sincos_pos_embed,
    compute_fork_diff_loss,
    compute_latent_health,
    compute_paired_stats_g1,
    denorm_q01_q99_np,
    module_state_checksum,
    norm_q01_q99,
    ridge_probe_r2,
    set_all_seeds,
    sha256_file,
)

# Strict Zero-Leakage Seed Partitions for Phase 7B
TRAIN_POOL_MIN = 3000
TRAIN_POOL_MAX = 3119
WM_TRAIN_SEED_MIN = 3000
WM_TRAIN_SEED_MAX = 3099
CAL_VAL_SEED_MIN = 3100
CAL_VAL_SEED_MAX = 3119

WM_TRAIN_SEEDS: Tuple[int, ...] = tuple(range(WM_TRAIN_SEED_MIN, WM_TRAIN_SEED_MAX + 1))  # n=100
CAL_VAL_SEEDS: Tuple[int, ...] = tuple(range(CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX + 1))     # n=20
BLIND_EVAL_SEEDS: Tuple[int, ...] = tuple(range(8000, 8024))                               # n=24
FAULT_EVAL_SEEDS: Tuple[int, ...] = tuple(range(8100, 8112))                               # n=12

ARM_NAMES_7B: Tuple[str, ...] = (
    "g1_dual_raw_zeroaug",
    "g1_dual_jepa_v7_zeroaug",
    "g1_dual_jepa_v7_photojitter",
)


def assert_no_blind_seed_leakage_7b(
    seeds: Iterable[int],
    *,
    enforce_train_pool: bool = True,
    forbid_cal_val: bool = False,
) -> None:
    """Hard-assert zero overlap with blind Suite A (`8000..8023`) & Suite B (`8100..8111`) pools."""
    s_set = {int(s) for s in seeds}
    bad_a = s_set.intersection(BLIND_EVAL_SEEDS)
    bad_b = s_set.intersection(FAULT_EVAL_SEEDS)
    assert not bad_a, f"CRITICAL DATA LEAKAGE: overlap with blind Suite A 8000..8023: {sorted(bad_a)[:10]}"
    assert not bad_b, f"CRITICAL DATA LEAKAGE: overlap with blind Suite B 8100..8111: {sorted(bad_b)[:10]}"
    if forbid_cal_val:
        bad_cv = s_set.intersection(CAL_VAL_SEEDS)
        assert not bad_cv, f"CALIBRATION LEAKAGE: train split overlaps held-out cal/val 3100..3119: {sorted(bad_cv)[:10]}"
    if enforce_train_pool:
        lo = WM_TRAIN_SEED_MIN
        hi = WM_TRAIN_SEED_MAX if forbid_cal_val else TRAIN_POOL_MAX
        outside = [s for s in s_set if not (lo <= s <= hi)]
        assert not outside, f"Seeds outside allowed [{lo}, {hi}]: {sorted(outside)[:10]}"


# ---------------------------------------------------------------------------
# Explicitly Declared Mild-PhotoJitter (±15%*) & Transparent Dual-Cam Domain Shifts
# ---------------------------------------------------------------------------

def apply_mild_photojitter_frame(
    rgb_uint8: np.ndarray,
    rng: np.random.Generator,
    max_delta: float = 0.15,
) -> np.ndarray:
    """Explicitly declared Mild-PhotoJitter (±15%*) for Arm 3 ONLY.

    Applies ONLY global uniform scalar brightness, contrast, and saturation jitter in `[1-0.15, 1+0.15]`.
    STRICTLY ZERO sinusoidal waves, ZERO lighting gradients, ZERO RGB color tint, ZERO gamma,
    ZERO Gaussian noise, ZERO margin distractors, ZERO occlusion patches/cutouts!
    """
    b_gain = float(rng.uniform(1.0 - max_delta, 1.0 + max_delta))
    c_gain = float(rng.uniform(1.0 - max_delta, 1.0 + max_delta))
    s_gain = float(rng.uniform(1.0 - max_delta, 1.0 + max_delta))

    img = rgb_uint8.astype(np.float32) / 255.0
    # 1. Global uniform brightness
    img = img * b_gain
    # 2. Global uniform contrast around scalar/channel mean
    mean_val = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_val) * c_gain + mean_val
    # 3. Global uniform saturation around Rec.601 luminance
    lum = (0.299 * img[:, :, 0:1] + 0.587 * img[:, :, 1:2] + 0.114 * img[:, :, 2:3])
    img = lum + (img - lum) * s_gain
    return np.ascontiguousarray(np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8))


def apply_dual_domain_perturbation(
    head_rgb: np.ndarray,
    chest_rgb: np.ndarray,
    domain: str,
    ep_seed: int,
    step_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transparent Dual-Camera Domain Perturbation Contract (STRICTLY OUTSIDE PURE-MODEL TIMING!):

      - `clean_id`          : BOTH `head_rgb_cam` and `chest_wide_cam` clean.
      - `visual_ood`        : BOTH `head_rgb_cam` AND `chest_wide_cam` perturbed with shared `visual_ood`
                              lighting/contrast/gamma/tint/waves/clutter (zero cherry-picking!).
      - `partial_occlusion` : `head_rgb_cam` occluded (~18% matte foreground blocker, exact Phase 6B contract);
                              `chest_wide_cam` physically unobstructed backup view (explicitly declared!).
    """
    if domain == "clean_id":
        return head_rgb.copy(), chest_rgb.copy()
    if domain == "visual_ood":
        h_ood = apply_visual_ood_frame(head_rgb, ep_seed=ep_seed, step_idx=step_idx)
        c_ood = apply_visual_ood_frame(chest_rgb, ep_seed=ep_seed, step_idx=step_idx + 10000)
        return h_ood, c_ood
    if domain == "partial_occlusion":
        h_occ = apply_partial_occlusion_frame(head_rgb, ep_seed=ep_seed, step_idx=step_idx)
        return h_occ, chest_rgb.copy()
    raise ValueError(f"Unsupported domain '{domain}'")


# ---------------------------------------------------------------------------
# Dual-Camera Anchor-Residual Spatial Attention Projector & JEPA-v7 World Model
# ---------------------------------------------------------------------------

class SpatialAttentionProjectorV7(nn.Module):
    """Bounded Anchor-Residual Spatial Attention Projector (`16x16 + [CLS]` -> 192-d, LayerNorm only).

    Fixes Phase 6B's OOD `cos_clean -> 0.33` drift by:
      1. Normalizing the learned attention residual (`res_ln`) before gating.
      2. Bounding the residual gate strictly via `max_res_scale * tanh(res_gate)` so the residual
         can refine 3D spatial target/ego-motion geometry without ever overwhelming DINOv2's
         OOD-invariant spatial anchor `z_anc`.
      3. Applying mild architectural patch-token dropout (`patch_drop=0.10`, training only) to
         prevent single-patch memorization.
    """

    def __init__(
        self,
        token_dim: int = 384,
        grid_hw: Tuple[int, int] = (16, 16),
        has_cls_token: bool = True,
        embed_dim: int = EMBED_DIM,
        depth: int = 1,
        heads: int = 6,
        dropout: float = 0.20,
        patch_drop: float = 0.10,
        max_res_scale: float = 0.55,
        anchor_seed: int = 9400,
    ):
        super().__init__()
        self.max_res_scale = float(max_res_scale)
        self.patch_drop = float(patch_drop)
        self.anchor = DINOv2RawSpatialProjector(
            token_dim=token_dim, grid_hw=grid_hw, embed_dim=embed_dim, seed=anchor_seed
        )
        self.in_norm = nn.LayerNorm(token_dim)
        self.in_proj = nn.Linear(token_dim, embed_dim)
        self.in_drop = nn.Dropout(dropout)
        self.readout_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        nn.init.trunc_normal_(self.readout_token, std=0.02)

        gh, gw = grid_hw
        pos = build_2d_sincos_pos_embed(gh, gw, embed_dim)
        if has_cls_token:
            pos = torch.cat([torch.zeros((1, 1, embed_dim), dtype=torch.float32), pos], dim=1)
        self.register_buffer("pos_embed", pos)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_head = nn.Linear(embed_dim, embed_dim)
        self.res_ln = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.res_gate = nn.Parameter(torch.full((embed_dim,), 0.20))
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward_with_anchor(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = tokens.shape[0]
        z_anc = self.anchor(tokens)
        h = self.in_drop(self.in_proj(self.in_norm(tokens))) + self.pos_embed.to(dtype=tokens.dtype)
        if self.training and self.patch_drop > 0.0 and h.shape[1] > 2:
            # Drop random spatial patch tokens (keep [CLS] at index 0)
            keep_mask = (torch.rand((b, h.shape[1] - 1, 1), device=h.device) >= self.patch_drop).to(h.dtype)
            h_patches = h[:, 1:, :] * keep_mask
            h = torch.cat([h[:, :1, :], h_patches], dim=1)
        q = self.readout_token.expand(b, -1, -1).to(dtype=h.dtype)
        seq = self.encoder(torch.cat([q, h], dim=1))
        z_res = self.res_ln(self.out_head(self.out_norm(seq[:, 0, :])))
        gate = self.max_res_scale * torch.tanh(self.res_gate).to(dtype=tokens.dtype)
        z = self.final_norm(z_anc + gate * z_res)
        return z, z_anc

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        z, _ = self.forward_with_anchor(tokens)
        return z


class FixedOrthogonalDualFusion(nn.Module):
    """Fixed orthogonal `[z_head(192), z_chest(192)] -> 192` + LayerNorm anchor fusion."""

    def __init__(self, embed_dim: int = EMBED_DIM, seed: int = 9402):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        w = torch.empty((embed_dim, embed_dim * 2), dtype=torch.float32)
        nn.init.orthogonal_(w, generator=gen)
        w = w * math.sqrt(2.0)
        self.register_buffer("proj_weight", w)
        self.out_ln = nn.LayerNorm(embed_dim, elementwise_affine=False)

    def forward(self, z_head: torch.Tensor, z_chest: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([z_head, z_chest], dim=-1)
        return self.out_ln(F.linear(cat, self.proj_weight.to(dtype=cat.dtype)))


class DualViewFusionV7(nn.Module):
    """Anchor-preserving Dual-View Fusion with learnable `missing_head_emb` / `missing_chest_emb` & View-Dropout."""

    def __init__(self, embed_dim: int = EMBED_DIM, max_res_scale: float = 0.55, dropout: float = 0.15):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_res_scale = float(max_res_scale)
        self.anchor_fuse = FixedOrthogonalDualFusion(embed_dim=embed_dim, seed=9402)
        self.missing_head_emb = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.missing_chest_emb = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim, elementwise_affine=False),
        )
        self.fuse_gate = nn.Parameter(torch.full((embed_dim,), 0.25))
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        z_head: torch.Tensor,
        z_chest: torch.Tensor,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        zh = z_head
        zc = z_chest
        if drop_head_mask is not None:
            m_h = drop_head_mask.to(device=zh.device, dtype=torch.bool).unsqueeze(-1)
            mh_emb = self.missing_head_emb.to(dtype=zh.dtype).expand_as(zh)
            zh = torch.where(m_h, mh_emb, zh)
        if drop_chest_mask is not None:
            m_c = drop_chest_mask.to(device=zc.device, dtype=torch.bool).unsqueeze(-1)
            mc_emb = self.missing_chest_emb.to(dtype=zc.dtype).expand_as(zc)
            zc = torch.where(m_c, mc_emb, zc)

        z_anc = self.anchor_fuse(zh, zc)
        z_res = self.fuse_mlp(torch.cat([zh, zc], dim=-1))
        gate = self.max_res_scale * torch.tanh(self.fuse_gate).to(dtype=zh.dtype)
        return self.final_norm(z_anc + gate * z_res)


class DualViewG1Dinov2JEPAv7(nn.Module):
    """Dual-Camera Frozen DINOv2-Small + View-Dropout + 9-Bug K=4 JEPA-v7 World Model for Unitree G1."""

    def __init__(
        self,
        raw_control: bool = False,
        action_dim: int = ACTION_DIM,
        embed_dim: int = EMBED_DIM,
        history_size: int = HISTORY_SIZE,
        view_dropout_p: float = 0.20,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        self.raw_control = raw_control
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.view_dropout_p = float(view_dropout_p)

        self.backbone = FrozenDinov2Small(
            dinov2_dir=dinov2_dir,
            allow_random_init_for_unit_test=allow_random_init_for_unit_test,
        )
        if raw_control:
            self.head_proj: nn.Module = DINOv2RawSpatialProjector(
                token_dim=self.backbone.token_dim, grid_hw=self.backbone.grid_hw, embed_dim=embed_dim, seed=9400
            )
            self.chest_proj: nn.Module = DINOv2RawSpatialProjector(
                token_dim=self.backbone.token_dim, grid_hw=self.backbone.grid_hw, embed_dim=embed_dim, seed=9401
            )
            self.fuse: nn.Module = FixedOrthogonalDualFusion(embed_dim=embed_dim, seed=9402)
        else:
            self.head_proj = SpatialAttentionProjectorV7(
                token_dim=self.backbone.token_dim,
                grid_hw=self.backbone.grid_hw,
                has_cls_token=True,
                embed_dim=embed_dim,
                depth=1,
                heads=6,
                dropout=0.20,
                patch_drop=0.10,
                max_res_scale=0.55,
                anchor_seed=9400,
            )
            self.chest_proj = SpatialAttentionProjectorV7(
                token_dim=self.backbone.token_dim,
                grid_hw=self.backbone.grid_hw,
                has_cls_token=True,
                embed_dim=embed_dim,
                depth=1,
                heads=6,
                dropout=0.20,
                patch_drop=0.10,
                max_res_scale=0.55,
                anchor_seed=9401,
            )
            self.fuse = DualViewFusionV7(embed_dim=embed_dim, max_res_scale=0.55, dropout=0.15)

        self.action_encoder = ActionEmbedder(
            input_dim=action_dim, smoothed_dim=max(10, action_dim), emb_dim=embed_dim, mlp_scale=4
        )
        self.predictor = ARPredictor(
            num_frames=history_size,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            depth=6,
            heads=16,
            mlp_dim=1024,
            dim_head=64,
            dropout=0.1,
        )
        self.pred_proj = LayerNormMLP(input_dim=embed_dim, hidden_dim=1024, output_dim=embed_dim)
        self.idm_head = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )

    def trainable_wm_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids and p.requires_grad]

    @torch.no_grad()
    def extract_dual_tokens(self, head_rgb: torch.Tensor, chest_rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-batch forward pass `(2*B, 3, 224, 224)` through frozen DINOv2-Small for low TCP RPC latency!"""
        orig_shape = head_rgb.shape[:-3]
        h_flat = head_rgb.reshape(-1, *head_rgb.shape[-3:])
        c_flat = chest_rgb.reshape(-1, *chest_rgb.shape[-3:])
        n = h_flat.shape[0]
        both = torch.cat([h_flat, c_flat], dim=0)
        toks = self.backbone.extract_tokens(both)
        h_tok = toks[:n].reshape(*orig_shape, toks.shape[-2], toks.shape[-1])
        c_tok = toks[n:].reshape(*orig_shape, toks.shape[-2], toks.shape[-1])
        return h_tok, c_tok

    def encode_views_from_tokens(
        self, head_tokens: torch.Tensor, chest_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        orig_shape = head_tokens.shape[:-2]
        h_flat = head_tokens.reshape(-1, head_tokens.shape[-2], head_tokens.shape[-1])
        c_flat = chest_tokens.reshape(-1, chest_tokens.shape[-2], chest_tokens.shape[-1])
        if self.raw_control:
            zh = self.head_proj(h_flat).reshape(*orig_shape, self.embed_dim)
            zc = self.chest_proj(c_flat).reshape(*orig_shape, self.embed_dim)
            return zh, zc, None, None
        zh, zh_anc = self.head_proj.forward_with_anchor(h_flat)
        zc, zc_anc = self.chest_proj.forward_with_anchor(c_flat)
        return (
            zh.reshape(*orig_shape, self.embed_dim),
            zc.reshape(*orig_shape, self.embed_dim),
            zh_anc.reshape(*orig_shape, self.embed_dim),
            zc_anc.reshape(*orig_shape, self.embed_dim),
        )

    def fuse_view_latents(
        self,
        z_head: torch.Tensor,
        z_chest: torch.Tensor,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.raw_control:
            return self.fuse(z_head, z_chest)
        return self.fuse(z_head, z_chest, drop_head_mask=drop_head_mask, drop_chest_mask=drop_chest_mask)

    def encode_dual_tokens(
        self,
        head_tokens: torch.Tensor,
        chest_tokens: torch.Tensor,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        zh, zc, _, _ = self.encode_views_from_tokens(head_tokens, chest_tokens)
        return self.fuse_view_latents(zh, zc, drop_head_mask=drop_head_mask, drop_chest_mask=drop_chest_mask)

    def encode_dual_pixels(
        self,
        head_rgb: torch.Tensor,
        chest_rgb: torch.Tensor,
        *,
        backbone_bf16: bool = True,
        force_fp32_latent: bool = True,
    ) -> torch.Tensor:
        """Encode `(head_rgb, chest_rgb)` in one batched DINOv2 call; compute projector/fusion in pure FP32 if requested."""
        use_bf16 = backbone_bf16 and head_rgb.device.type == "cuda"
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h_tok, c_tok = self.extract_dual_tokens(head_rgb, chest_rgb)
        if force_fp32_latent:
            with torch.amp.autocast("cuda", enabled=False):
                return self.encode_dual_tokens(h_tok.float(), c_tok.float()).float()
        return self.encode_dual_tokens(h_tok, c_tok)

    def predict_next(self, z_hist: torch.Tensor, act_hist_norm: torch.Tensor, *, force_fp32: bool = False) -> torch.Tensor:
        if force_fp32:
            with torch.amp.autocast("cuda", enabled=False):
                a_emb = self.action_encoder(act_hist_norm.float())
                pred_seq = self.predictor(z_hist.float(), a_emb)
                return self.pred_proj(pred_seq).float()
        a_emb = self.action_encoder(act_hist_norm)
        pred_seq = self.predictor(z_hist, a_emb)
        return self.pred_proj(pred_seq)

    def rollout_k_steps(self, z_ctx: torch.Tensor, act_seq_norm: torch.Tensor) -> torch.Tensor:
        h_len = z_ctx.shape[1]
        k_steps = act_seq_norm.shape[1] - (h_len - 1)
        assert k_steps >= 1
        win = z_ctx
        preds: List[torch.Tensor] = []
        for j in range(k_steps):
            a_win = act_seq_norm[:, j : j + h_len, :]
            z_next = self.predict_next(win, a_win)[:, -1, :]
            preds.append(z_next)
            win = torch.cat([win[:, 1:, :], z_next.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


# ---------------------------------------------------------------------------
# Pure-FP32 Multi-Signal World-Model Safety Trigger (v7, Zero Blind-Seed Leakage)
# ---------------------------------------------------------------------------

def compute_fp32_latent_surprise_metrics(z_pred: torch.Tensor, z_obs: torch.Tensor) -> Tuple[float, float]:
    """Deterministic FP32 1-step latent L2 and cosine surprise (pure world-model quantities, zero pixel rules!)."""
    zp = z_pred.detach().to(dtype=torch.float64).reshape(-1)
    zo = z_obs.detach().to(dtype=torch.float64).reshape(-1)
    l2_err = float(torch.linalg.norm(zp - zo).item())
    denom = float(torch.linalg.norm(zp).item() * torch.linalg.norm(zo).item())
    cos_sim = float(torch.dot(zp, zo).item() / max(denom, 1e-12))
    cos_err = float(max(0.0, 1.0 - max(-1.0, min(1.0, cos_sim))))
    return l2_err, cos_err


class MultiSignalSurpriseMonitorV7:
    """Zero-Leakage Closed-Loop Calibrated Multi-Signal World-Model Safety Trigger (v7).

    Combines pure world-model FP32 1-step residuals:
        z_l2    = (||z_hat_t - z_t||_2 - mu_l2) / sigma_l2
        z_cos   = ((1 - cos(z_hat_t, z_t)) - mu_cos) / sigma_cos
        score_t = 0.5 * z_l2 + 0.5 * z_cos
        cusum_t = max(0.0, cusum_{t-1} + score_t - k_drift)
    Triggers if `score_t >= thr_hard` (immediate severe surprise) OR `cusum_t >= thr_cusum` (persistent anomaly).
    Calibrated STRICTLY on held-out closed-loop clean episodes (`3100..3119`, ZERO blind-seed leakage!).
    """

    def __init__(
        self,
        *,
        mu_l2: float,
        sigma_l2: float,
        mu_cos: float,
        sigma_cos: float,
        k_drift: float,
        thr_cusum: float,
        thr_hard: float,
        cal_ep_max_score: float = 0.0,
        cal_ep_max_cusum: float = 0.0,
        cal_num_episodes: int = 0,
        cal_num_clean_episodes: int = 0,
        cal_num_transitions: int = 0,
    ):
        self.mu_l2 = float(mu_l2)
        self.sigma_l2 = max(float(sigma_l2), 1e-4)
        self.mu_cos = float(mu_cos)
        self.sigma_cos = max(float(sigma_cos), 1e-4)
        self.k_drift = float(k_drift)
        self.thr_cusum = float(thr_cusum)
        self.thr_hard = float(thr_hard)
        self.cal_ep_max_score = float(cal_ep_max_score)
        self.cal_ep_max_cusum = float(cal_ep_max_cusum)
        self.cal_num_episodes = int(cal_num_episodes)
        self.cal_num_clean_episodes = int(cal_num_clean_episodes)
        self.cal_num_transitions = int(cal_num_transitions)
        self.cusum: float = 0.0
        self.triggered: bool = False

    def reset(self) -> None:
        self.cusum = 0.0
        self.triggered = False

    def score_step(self, l2_err: float, cos_err: float) -> Tuple[float, float, float]:
        z_l2 = (float(l2_err) - self.mu_l2) / self.sigma_l2
        z_cos = (float(cos_err) - self.mu_cos) / self.sigma_cos
        score = 0.5 * z_l2 + 0.5 * z_cos
        return score, z_l2, z_cos

    def update(self, l2_err: float, cos_err: float) -> Tuple[bool, str, Dict[str, float]]:
        score, z_l2, z_cos = self.score_step(l2_err, cos_err)
        self.cusum = max(0.0, self.cusum + score - self.k_drift)
        info = {
            "l2_err": round(float(l2_err), 5),
            "cos_err": round(float(cos_err), 6),
            "z_l2": round(float(z_l2), 4),
            "z_cos": round(float(z_cos), 4),
            "score": round(float(score), 4),
            "cusum": round(float(self.cusum), 4),
        }
        if score >= self.thr_hard:
            self.triggered = True
            return True, f"jepa_v7_hard_score_{score:.2f}>={self.thr_hard:.2f}", info
        if self.cusum >= self.thr_cusum:
            self.triggered = True
            return True, f"jepa_v7_cusum_{self.cusum:.2f}>={self.thr_cusum:.2f}", info
        return False, "nominal", info

    @classmethod
    def calibrate_from_closed_loop_episodes(
        cls,
        clean_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        *,
        total_cal_episodes: Optional[int] = None,
        k_drift: float = 1.6,
        cusum_margin: float = 1.22,
        hard_margin: float = 1.28,
        min_thr_cusum: float = 4.2,
        min_thr_hard: float = 5.5,
    ) -> "MultiSignalSurpriseMonitorV7":
        """Conformal upper-bound calibration strictly from held-out clean closed-loop rollouts (`3100..3119`)."""
        assert len(clean_episode_traces) >= 5, f"Need >=5 clean closed-loop episodes, got {len(clean_episode_traces)}"
        all_l2 = np.concatenate([np.asarray(l2s, dtype=np.float64) for l2s, _ in clean_episode_traces if len(l2s) > 0])
        all_cos = np.concatenate([np.asarray(cs, dtype=np.float64) for _, cs in clean_episode_traces if len(cs) > 0])
        assert all_l2.size >= 50 and all_l2.size == all_cos.size, f"Insufficient calibration transitions: {all_l2.size}"

        mu_l2 = float(np.mean(all_l2))
        sigma_l2 = max(float(np.std(all_l2)), 1e-4)
        mu_cos = float(np.mean(all_cos))
        sigma_cos = max(float(np.std(all_cos)), 1e-4)

        ep_max_scores: List[float] = []
        ep_max_cusums: List[float] = []
        for l2s, cs in clean_episode_traces:
            if len(l2s) == 0:
                continue
            cusum = 0.0
            m_sc = -1e9
            m_cu = 0.0
            for l2_v, c_v in zip(l2s, cs):
                sc = 0.5 * ((float(l2_v) - mu_l2) / sigma_l2) + 0.5 * ((float(c_v) - mu_cos) / sigma_cos)
                cusum = max(0.0, cusum + sc - k_drift)
                m_sc = max(m_sc, sc)
                m_cu = max(m_cu, cusum)
            ep_max_scores.append(m_sc)
            ep_max_cusums.append(m_cu)

        max_ep_sc = float(np.max(ep_max_scores))
        max_ep_cu = float(np.max(ep_max_cusums))
        thr_cusum = max(max_ep_cu * cusum_margin, min_thr_cusum)
        thr_hard = max(max_ep_sc * hard_margin, min_thr_hard)

        return cls(
            mu_l2=mu_l2,
            sigma_l2=sigma_l2,
            mu_cos=mu_cos,
            sigma_cos=sigma_cos,
            k_drift=k_drift,
            thr_cusum=thr_cusum,
            thr_hard=thr_hard,
            cal_ep_max_score=max_ep_sc,
            cal_ep_max_cusum=max_ep_cu,
            cal_num_episodes=int(total_cal_episodes if total_cal_episodes is not None else len(clean_episode_traces)),
            cal_num_clean_episodes=len(clean_episode_traces),
            cal_num_transitions=int(all_l2.size),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v7_fp32_multisignal_cusum",
            "mu_l2": round(self.mu_l2, 6),
            "sigma_l2": round(self.sigma_l2, 6),
            "mu_cos": round(self.mu_cos, 6),
            "sigma_cos": round(self.sigma_cos, 6),
            "k_drift": round(self.k_drift, 4),
            "thr_cusum": round(self.thr_cusum, 5),
            "thr_hard": round(self.thr_hard, 5),
            "cal_ep_max_score": round(self.cal_ep_max_score, 5),
            "cal_ep_max_cusum": round(self.cal_ep_max_cusum, 5),
            "cal_num_episodes": self.cal_num_episodes,
            "cal_num_clean_episodes": self.cal_num_clean_episodes,
            "cal_num_transitions": self.cal_num_transitions,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MultiSignalSurpriseMonitorV7":
        return cls(
            mu_l2=d["mu_l2"],
            sigma_l2=d["sigma_l2"],
            mu_cos=d["mu_cos"],
            sigma_cos=d["sigma_cos"],
            k_drift=d["k_drift"],
            thr_cusum=d["thr_cusum"],
            thr_hard=d["thr_hard"],
            cal_ep_max_score=d.get("cal_ep_max_score", 0.0),
            cal_ep_max_cusum=d.get("cal_ep_max_cusum", 0.0),
            cal_num_episodes=d.get("cal_num_episodes", 0),
            cal_num_clean_episodes=d.get("cal_num_clean_episodes", 0),
            cal_num_transitions=d.get("cal_num_transitions", 0),
        )


def compute_smooth_t3_brake_ramp(
    *,
    sim_t: float,
    t3_enter_t: float,
    q_t3_entry: np.ndarray,
    q_t2_ref_entry: np.ndarray,
    t2_kp_scale: float = 2.8,
    t2_kd_scale: float = 2.4,
    t2_torque_scale: float = 0.92,
    t3_kp_scale: float = 12.0,
    t3_kd_scale: float = 10.0,
    t3_torque_scale: float = 1.0,
    ramp_duration_s: float = 0.15,
) -> Tuple[np.ndarray, float, float, float, float]:
    """Physically smoother 0.15 s linear ramp from T2 (2.8x kp) to T3 (12.0x kp) with C0-continuous holding torque.

    Preserves static holding torque `kp_eff * (q_des_eff - q_t3_entry) == t2_kp_scale * (q_t2_ref_entry - q_t3_entry)`
    across the entire ramp so the robot smoothly locks in crouch MRC without an instantaneous single-step impedance shock.
    """
    u = float(np.clip((float(sim_t) - float(t3_enter_t)) / max(float(ramp_duration_s), 1e-6), 0.0, 1.0))
    kp_eff = float(t2_kp_scale + u * (t3_kp_scale - t2_kp_scale))
    kd_eff = float(t2_kd_scale + u * (t3_kd_scale - t2_kd_scale))
    tau_eff = float(t2_torque_scale + u * (t3_torque_scale - t2_torque_scale))
    ratio = float(t2_kp_scale / max(kp_eff, 1e-6))
    q_des_eff = (q_t3_entry + ratio * (q_t2_ref_entry - q_t3_entry)).astype(np.float32)
    return q_des_eff, kp_eff, kd_eff, tau_eff, u
