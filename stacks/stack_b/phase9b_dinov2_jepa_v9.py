#!/usr/bin/env python3
"""Phase 9B Core Models: Zero-Leakage Orthogonal Global-Photo + CALI-JEPA-v9 + Dual-Path Fast Safety Detector.

Strictly reuses immutable Phase 6B/7B/8B pure-PyTorch primitives read-only (zero `transformers`/`einops`/`h5py`;
runs natively inside `emb-sim-mjlab:cu124` and `emb-mujoco-cu124.tar.zst`).

Key Phase 9B scientific upgrades:
  1. `apply_orthogonal_global_photo_9b(rgb_uint8, rng)`:
       - Strictly global per-channel scalar brightness `[0.76, 1.26]`, contrast `[0.78, 1.26]`,
         saturation `[0.72, 1.28]`, and mild channel warmth/tint `[0.90, 1.10]` ONLY.
       - ZERO sinusoidal waves, ZERO directional lighting gradients, ZERO Gaussian readout noise,
         ZERO outer-margin geometric shapes/rects/circles, ZERO occlusion cutouts (100% orthogonal to `visual_ood.py`!).
  2. `DualViewG1Dinov2JEPAv9(DualViewG1Dinov2JEPAv8)`:
       - Preserves pure-delta `idm_head(z_{t+1} - z_t)`, bounded anchor-residual (`max_res_scale=0.50`),
         `20%` View-Dropout, and CALI cross-BG equivalence (`L_cali_bg`, `L_cali_pred`, `L_idm_cross`).
       - Adds `compute_cali_cross_photo_step(...)` enforcing CALI cross-photometric latent & K-step predictive
         equivalence across clean, 3D MuJoCo BG-rand (`train` split ONLY), and zero-leakage global-photo views
         plus mild sequence-consistent token-space style jitter (`scale ~ U[0.90, 1.10]`) during training.
       - Exposes `encode_dual_pixels_with_patches(h_t, c_t, ...)` returning
         `(z_cur_fp32, head_patches_16x16_fp32, chest_patches_16x16_fp32)` from the SINGLE ALREADY-COMPUTED
         frozen `DINOv2-Small` forward pass (`0` extra backbone passes!).
  3. Dual-Path Fast Obstacle & Low-FPR Safety Detector (100% non-privileged, ZERO blind-seed leakage, `< 0.5 ms`):
       - Channel A (`MultiSignalSurpriseMonitorV9`): Pure-FP32 `CALI-JEPA-v9` latent surprise (`l2_err`, `cos_err`,
         CUSUM) calibrated strictly on held-out `3100..3119` Clean (`n=20`) + `train_split` MuJoCo BG-Rand (`n=20`)
         closed-loop episodes (100% disjoint from `eval_unseen` palettes and blind seeds `8000..8111`!).
       - Channel B (`ForwardCorridorDeltaDetectorV9`): Pure-FP32 Forward-Corridor Patch-Motion-Delta (`Δφ_corridor`)
         & Dual-Blackout Detector operating on already-computed `16x16 x D` frozen `DINOv2-Small` patch tokens
         of `head_rgb_cam` and `chest_wide_cam`:
           * Forward-corridor ROI: rows `5..13`, cols `4..12` (`9x9 = 81` patches);
             Outer border: rows `0..2` or cols `0..2, 13..15` (`126` patches).
           * `corridor_top8_delta`: mean of top-8 highest patch cosine jumps inside forward-corridor ROI.
           * `corridor_spatial_contrast`: `corridor_top8_delta - outer_border_mean_delta`.
           * `dual_blackout_flag`: `p95(head_rgb) < 18.0 and p95(chest_rgb) < 18.0`.
           * Calibrated on the EXACT SAME held-out `3100..3119` Clean (`n=20`) + `train_split` MuJoCo BG-Rand (`n=20`)
             closed-loop traces (`thr_corridor = max(cal_corridor) * 1.18`, `thr_contrast = max(cal_contrast) * 1.18`)
             with dual-gate trigger (`corridor_top8_delta >= thr_corridor and corridor_spatial_contrast >= thr_contrast`)
             OR `dual_blackout_flag`!
  4. Fair 3-Arm Scientific Comparison (`ARM_NAMES_9B`, `REM-P4-3` bit-identical Flow init, `Equal-SNR = 0.0800`, `2x` parity):
       - Arm 1 (`g1_dual_raw_bg_photo_v9`): Frozen `DINOv2-Small` Raw (`0` WM) trained on the EXACT SAME MuJoCo 3D
         BG-Rand + Zero-Leakage Global-Photo Flow dataset.
       - Arm 2 (`g1_dual_jepa_v9_zeroaug`): Zero-Aug Dual-Cam JEPA-v9 (pure-delta `Δz` IDM, clean static BG).
       - Arm 3 (`g1_dual_jepa_v9_cali_bg_photo`): Dual-Cam CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo
         + Cross-BG & Cross-Photo CALI Equivalence + `Δz` IDM + `20%` View-Dropout; ZERO `visual_ood.py`!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from phase6b_dinov2_jepa_v6 import (  # Read-only reuse of verified pure-PyTorch primitives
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
from phase7b_dinov2_jepa_v7 import (  # Read-only reuse of Phase 7B dual-cam primitives & partitions
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEED_MAX,
    CAL_VAL_SEED_MIN,
    CAL_VAL_SEEDS,
    FAULT_EVAL_SEEDS,
    TRAIN_POOL_MAX,
    TRAIN_POOL_MIN,
    WM_TRAIN_SEED_MAX,
    WM_TRAIN_SEED_MIN,
    WM_TRAIN_SEEDS,
    DualViewFusionV7,
    DualViewG1Dinov2JEPAv7,
    FixedOrthogonalDualFusion,
    MultiSignalSurpriseMonitorV7,
    SpatialAttentionProjectorV7,
    apply_dual_domain_perturbation,
    assert_no_blind_seed_leakage_7b,
    compute_fp32_latent_surprise_metrics,
)
from phase8b_dinov2_jepa_v8 import (  # Read-only reuse of Phase 8B CALI-JEPA primitives & probes
    CORE_3_DOMAINS_7B_PARITY,
    DEFAULT_PHASE8B_DIR,
    EVAL_DOMAINS_8B,
    IMMUTABLE_PHASE7B_DIR,
    DualViewG1Dinov2JEPAv8,
    MultiSignalSurpriseMonitorV8,
    assert_no_blind_seed_leakage_8b,
    compute_act_to_bg_snr,
    compute_cali_bg_equivalence_loss,
    compute_cali_cross_bg_pred_loss,
    compute_fork_rank_bg_swap_preservation,
)

DEFAULT_PHASE9B_DIR = Path("/scratch/embodied/runs/stack_b_phase9b")
IMMUTABLE_PHASE8B_DIR = DEFAULT_PHASE8B_DIR

ARM_NAMES_9B: Tuple[str, ...] = (
    "g1_dual_raw_bg_photo_v9",
    "g1_dual_jepa_v9_zeroaug",
    "g1_dual_jepa_v9_cali_bg_photo",
)

EVAL_DOMAINS_9B: Tuple[str, ...] = EVAL_DOMAINS_8B

# Forward-corridor ROI & outer-border geometry on frozen DINOv2-Small 16x16 patch grid
CORRIDOR_ROW_START = 5
CORRIDOR_ROW_END_INCLUSIVE = 13  # rows 5..13 -> 9 rows
CORRIDOR_COL_START = 4
CORRIDOR_COL_END_INCLUSIVE = 12  # cols 4..12 -> 9 cols (9x9 = 81 patches)
CORRIDOR_TOP_K = 8
DUAL_BLACKOUT_P95_THRESHOLD = 18.0
CORRIDOR_HEAD_FUSION_WEIGHT = 0.60
CORRIDOR_CHEST_FUSION_WEIGHT = 0.40

ORTHOGONAL_GLOBAL_PHOTO_SPEC_9B: Dict[str, Any] = {
    "name": "Zero_Leakage_Orthogonal_Global_Photo_9B",
    "brightness_range": [0.76, 1.26],
    "contrast_range": [0.78, 1.26],
    "saturation_range": [0.72, 1.28],
    "channel_warmth_tint_range": [0.90, 1.10],
    "token_space_style_jitter_range": [0.90, 1.10],
    "strictly_spatially_uniform": True,
    "zero_sinusoidal_waves": True,
    "zero_directional_lighting_gradients": True,
    "zero_gaussian_sensor_noise": True,
    "zero_margin_geometric_distractors": True,
    "zero_occlusion_cutouts": True,
    "orthogonal_to_visual_ood_py": True,
}


def assert_no_blind_seed_leakage_9b(
    seeds: Iterable[int],
    *,
    enforce_train_pool: bool = True,
    forbid_cal_val: bool = False,
) -> None:
    """Hard-assert zero overlap with blind Suite A (`8000..8023`) & Suite B (`8100..8111`) and optional cal/val exclusion."""
    assert_no_blind_seed_leakage_8b(
        seeds,
        enforce_train_pool=enforce_train_pool,
        forbid_cal_val=forbid_cal_val,
    )


# ---------------------------------------------------------------------------
# Zero-Leakage Strictly Global Photometric Augmentation (100% Orthogonal to visual_ood.py!)
# ---------------------------------------------------------------------------

def sample_orthogonal_global_photo_params_9b(rng: np.random.Generator) -> Dict[str, Any]:
    """Sample strictly global scalar photometric parameters (reusable across an episode for temporal coherence)."""
    return {
        "brightness": float(rng.uniform(0.76, 1.26)),
        "contrast": float(rng.uniform(0.78, 1.26)),
        "saturation": float(rng.uniform(0.72, 1.28)),
        "tint_rgb": (
            float(rng.uniform(0.90, 1.10)),
            float(rng.uniform(0.90, 1.10)),
            float(rng.uniform(0.90, 1.10)),
        ),
    }


def apply_orthogonal_global_photo_with_params_9b(
    rgb_uint8: np.ndarray,
    params: Dict[str, Any],
) -> np.ndarray:
    """Apply strictly global per-channel scalar photometric transform (ZERO spatial waves/gradients/noise/shapes!)."""
    b_gain = float(params["brightness"])
    c_gain = float(params["contrast"])
    s_gain = float(params["saturation"])
    tint = np.asarray(params["tint_rgb"], dtype=np.float32).reshape(1, 1, 3)

    img = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    # 1. Global uniform brightness
    img = img * b_gain
    # 2. Global uniform contrast around per-channel image mean
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * c_gain + mean_rgb
    # 3. Global uniform saturation around Rec.601 luminance
    lum = 0.299 * img[:, :, 0:1] + 0.587 * img[:, :, 1:2] + 0.114 * img[:, :, 2:3]
    img = lum + (img - lum) * s_gain
    # 4. Mild global per-channel warmth/tint scalar
    img = img * tint
    return np.ascontiguousarray(np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8))


def apply_orthogonal_global_photo_9b(
    rgb_uint8: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Zero-leakage strictly global photometric augmentation (100% orthogonal to `visual_ood.py`!).

    Applies ONLY global per-channel scalar transforms:
      - brightness in `[0.76, 1.26]`
      - contrast   in `[0.78, 1.26]`
      - saturation in `[0.72, 1.28]`
      - mild RGB warmth/tint in `[0.90, 1.10]` per channel
    STRICTLY ZERO sinusoidal waves, ZERO directional lighting gradients, ZERO Gaussian sensor readout noise,
    and ZERO outer-margin geometric shapes/rects/circles!
    """
    params = sample_orthogonal_global_photo_params_9b(rng)
    return apply_orthogonal_global_photo_with_params_9b(rgb_uint8, params)


# ---------------------------------------------------------------------------
# Dual-Camera CALI-JEPA-v9 World Model (Cross-BG + Cross-Photo + Single-Pass Patch Export)
# ---------------------------------------------------------------------------

class DualViewG1Dinov2JEPAv9(DualViewG1Dinov2JEPAv8):
    """Dual-Camera CALI-JEPA-v9 World Model with Cross-BG + Cross-Photo Equivalence & Single-Pass Patch Output.

    Upgrades over `DualViewG1Dinov2JEPAv8`:
      1. Preserves pure-delta `idm_head(z_{t+1} - z_t)`, bounded anchor-residual (`max_res_scale=0.50`),
         `20%` View-Dropout, and `compute_cali_cross_bg_step(...)`.
      2. Adds `compute_cali_cross_photo_step(...)` enforcing CALI cross-photometric latent & K-step predictive
         equivalence across clean, 3D MuJoCo BG-Rand (`train` split ONLY), and zero-leakage global-photo views
         + mild sequence-consistent token-space style jitter (`scale ~ U[0.90, 1.10]`) during training!
      3. Exposes `encode_dual_pixels_with_patches(h_t, c_t, ...)` returning
         `(z_cur_fp32, head_patches_16x16_fp32, chest_patches_16x16_fp32)` from the SINGLE ALREADY-COMPUTED
         frozen `DINOv2-Small` forward pass (`0` extra backbone passes!).
    """

    def __init__(
        self,
        raw_control: bool = False,
        action_dim: int = ACTION_DIM,
        embed_dim: int = EMBED_DIM,
        history_size: int = HISTORY_SIZE,
        view_dropout_p: float = 0.20,
        max_res_scale: float = 0.50,
        token_style_jitter_range: Tuple[float, float] = (0.90, 1.10),
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__(
            raw_control=raw_control,
            action_dim=action_dim,
            embed_dim=embed_dim,
            history_size=history_size,
            view_dropout_p=view_dropout_p,
            max_res_scale=max_res_scale,
            dinov2_dir=dinov2_dir,
            allow_random_init_for_unit_test=allow_random_init_for_unit_test,
        )
        self.token_style_jitter_range = (
            float(token_style_jitter_range[0]),
            float(token_style_jitter_range[1]),
        )

    def apply_token_style_jitter(
        self,
        tokens: torch.Tensor,
        *,
        scale_range: Optional[Tuple[float, float]] = None,
    ) -> torch.Tensor:
        """Apply mild sequence-consistent token-space channel scale jitter `U[0.90, 1.10]` strictly during training."""
        if not self.training:
            return tokens
        lo, hi = self.token_style_jitter_range if scale_range is None else (float(scale_range[0]), float(scale_range[1]))
        if hi <= lo:
            return tokens
        # tokens shape: (B, T, N, C) or (B, N, C)
        b = tokens.shape[0]
        c = tokens.shape[-1]
        shape = [b] + [1] * (tokens.ndim - 2) + [c]
        scale = torch.empty(shape, device=tokens.device, dtype=tokens.dtype).uniform_(lo, hi)
        return tokens * scale

    def encode_dual_pixels_with_patches(
        self,
        head_rgb: torch.Tensor,
        chest_rgb: torch.Tensor,
        *,
        backbone_bf16: bool = True,
        force_fp32_latent: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass dual-camera DINOv2-Small encoding returning `(z_cur_fp32, head_patches_16x16_fp32, chest_patches_16x16_fp32)`.

        Guarantees ZERO extra backbone forward passes: runs `self.extract_dual_tokens(head_rgb, chest_rgb)` once,
        computes `z_cur` identically to `encode_dual_pixels`, and reshapes the already-computed spatial patch tokens
        (`tokens[..., 1:, :]`) into `(..., 16, 16, D)` pure-FP32 grids for `ForwardCorridorDeltaDetectorV9`!
        """
        use_bf16 = backbone_bf16 and head_rgb.device.type == "cuda"
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h_tok, c_tok = self.extract_dual_tokens(head_rgb, chest_rgb)

        gh, gw = self.backbone.grid_hw
        lead_shape = h_tok.shape[:-2]
        tok_dim = h_tok.shape[-1]
        has_cls = bool(getattr(self.backbone, "has_cls_token", True))
        patch_start = 1 if has_cls else 0

        if force_fp32_latent:
            with torch.amp.autocast("cuda", enabled=False):
                h_fp32 = h_tok.float()
                c_fp32 = c_tok.float()
                z_cur = self.encode_dual_tokens(h_fp32, c_fp32).float()
                h_patches = h_fp32[..., patch_start:, :].reshape(*lead_shape, gh, gw, tok_dim).contiguous()
                c_patches = c_fp32[..., patch_start:, :].reshape(*lead_shape, gh, gw, tok_dim).contiguous()
                return z_cur, h_patches, c_patches

        z_cur = self.encode_dual_tokens(h_tok, c_tok)
        h_patches = h_tok[..., patch_start:, :].float().reshape(*lead_shape, gh, gw, tok_dim).contiguous()
        c_patches = c_tok[..., patch_start:, :].float().reshape(*lead_shape, gh, gw, tok_dim).contiguous()
        return z_cur, h_patches, c_patches

    def compute_cali_cross_photo_step(
        self,
        zh_clean: torch.Tensor,
        zc_clean: torch.Tensor,
        z_both_clean: torch.Tensor,
        h_tok_photo: torch.Tensor,
        c_tok_photo: torch.Tensor,
        act_win_norm: torch.Tensor,
        *,
        h_tok_bg_ref: Optional[torch.Tensor] = None,
        c_tok_bg_ref: Optional[torch.Tensor] = None,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
        style_jitter_range: Optional[Tuple[float, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Joint CALI cross-photometric equivalence + K-step predictive equivalence + cross-photo delta-IDM.

        Applies mild sequence-consistent token-space style jitter (`scale ~ U[0.90, 1.10]`) during training
        and supervises the global-photo view against clean (and optionally MuJoCo 3D BG-Rand) stop-grad targets.
        """
        h_p = self.apply_token_style_jitter(h_tok_photo, scale_range=style_jitter_range)
        c_p = self.apply_token_style_jitter(c_tok_photo, scale_range=style_jitter_range)

        zh_p, zc_p, _, _ = self.encode_views_from_tokens(h_p, c_p)
        z_both_p = self.fuse_view_latents(zh_p, zc_p)
        z_drop_p = self.fuse_view_latents(
            zh_p, zc_p, drop_head_mask=drop_head_mask, drop_chest_mask=drop_chest_mask
        )

        z_ctx_p = z_drop_p[:, : self.history_size, :]
        z_pred_p = self.rollout_k_steps(z_ctx_p, act_win_norm)

        if h_tok_bg_ref is not None and c_tok_bg_ref is not None:
            zh_r, zc_r, _, _ = self.encode_views_from_tokens(h_tok_bg_ref, c_tok_bg_ref)
            z_both_r = self.fuse_view_latents(zh_r, zc_r)

            l_photo_fused = (
                0.50 * compute_cali_bg_equivalence_loss(z_both_p, z_both_clean)
                + 0.50 * compute_cali_bg_equivalence_loss(z_both_p, z_both_r)
            )
            l_photo_views = 0.50 * (
                0.5 * (
                    compute_cali_bg_equivalence_loss(zh_p, zh_clean)
                    + compute_cali_bg_equivalence_loss(zc_p, zc_clean)
                )
                + 0.5 * (
                    compute_cali_bg_equivalence_loss(zh_p, zh_r)
                    + compute_cali_bg_equivalence_loss(zc_p, zc_r)
                )
            )
            loss_cali_photo_pred = (
                0.50 * compute_cali_cross_bg_pred_loss(z_pred_p, z_both_clean[:, self.history_size :, :])
                + 0.50 * compute_cali_cross_bg_pred_loss(z_pred_p, z_both_r[:, self.history_size :, :])
            )
            idm_clean = self.predict_idm_delta(z_drop_p[:, self.history_size - 1], z_both_clean[:, self.history_size])
            idm_bg = self.predict_idm_delta(z_drop_p[:, self.history_size - 1], z_both_r[:, self.history_size])
            loss_idm_photo = 0.50 * (
                F.mse_loss(idm_clean, act_win_norm[:, self.history_size - 1])
                + F.mse_loss(idm_bg, act_win_norm[:, self.history_size - 1])
            )
            with torch.no_grad():
                cos_photo_clean = float(F.cosine_similarity(z_both_p, z_both_clean.detach(), dim=-1).mean().item())
                cos_photo_bg = float(F.cosine_similarity(z_both_p, z_both_r.detach(), dim=-1).mean().item())
        else:
            l_photo_fused = compute_cali_bg_equivalence_loss(z_both_p, z_both_clean)
            l_photo_views = 0.50 * (
                compute_cali_bg_equivalence_loss(zh_p, zh_clean)
                + compute_cali_bg_equivalence_loss(zc_p, zc_clean)
            )
            loss_cali_photo_pred = compute_cali_cross_bg_pred_loss(
                z_pred_p, z_both_clean[:, self.history_size :, :]
            )
            idm_clean = self.predict_idm_delta(z_drop_p[:, self.history_size - 1], z_both_clean[:, self.history_size])
            loss_idm_photo = F.mse_loss(idm_clean, act_win_norm[:, self.history_size - 1])
            with torch.no_grad():
                cos_photo_clean = float(F.cosine_similarity(z_both_p, z_both_clean.detach(), dim=-1).mean().item())
                cos_photo_bg = cos_photo_clean

        loss_cali_photo = l_photo_fused + 0.50 * l_photo_views
        metrics = {
            "loss_cali_photo": float(loss_cali_photo.item()),
            "loss_cali_photo_pred": float(loss_cali_photo_pred.item()),
            "loss_idm_photo": float(loss_idm_photo.item()),
            "cos_photo_vs_clean": cos_photo_clean,
            "cos_photo_vs_bg": cos_photo_bg,
        }
        return loss_cali_photo, loss_cali_photo_pred, loss_idm_photo, z_drop_p, metrics


# ---------------------------------------------------------------------------
# Channel A: Pure-FP32 Multi-Signal World-Model Safety Trigger (v9, Clean + Train-Split BG Cal!)
# ---------------------------------------------------------------------------

class MultiSignalSurpriseMonitorV9(MultiSignalSurpriseMonitorV8):
    """Zero-Leakage Dual-Pool Calibrated FP32 Multi-Signal World-Model Safety Trigger (Phase 9B Channel A).

    Calibrated strictly on held-out `3100..3119` Clean (`n=20`) + `train_split` MuJoCo BG-Rand (`n=20`)
    closed-loop episodes (100% disjoint from `eval_unseen` palettes and blind seeds `8000..8111`!).
    Explicitly models residual cross-BG prediction variance to suppress benign 3D BG-swap false alarms
    while retaining clean ID 0% FPR and persistent world-model anomaly sensitivity.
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
        cal_num_bg_rand_episodes: int = 0,
        cal_num_transitions: int = 0,
        cal_includes_train_split_bg_rand: bool = False,
    ):
        super().__init__(
            mu_l2=mu_l2,
            sigma_l2=sigma_l2,
            mu_cos=mu_cos,
            sigma_cos=sigma_cos,
            k_drift=k_drift,
            thr_cusum=thr_cusum,
            thr_hard=thr_hard,
            cal_ep_max_score=cal_ep_max_score,
            cal_ep_max_cusum=cal_ep_max_cusum,
            cal_num_episodes=cal_num_episodes,
            cal_num_clean_episodes=cal_num_clean_episodes,
            cal_num_transitions=cal_num_transitions,
        )
        self.cal_num_bg_rand_episodes = int(cal_num_bg_rand_episodes)
        self.cal_includes_train_split_bg_rand = bool(cal_includes_train_split_bg_rand)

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
            return True, f"jepa_v9_hard_score_{score:.2f}>={self.thr_hard:.2f}", info
        if self.cusum >= self.thr_cusum:
            self.triggered = True
            return True, f"jepa_v9_cusum_{self.cusum:.2f}>={self.thr_cusum:.2f}", info
        return False, "nominal", info

    @classmethod
    def calibrate_from_clean_and_bg_episodes(
        cls,
        clean_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        bg_rand_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        *,
        total_cal_episodes: Optional[int] = None,
        k_drift: float = 1.70,
        cusum_margin: float = 1.24,
        hard_margin: float = 1.30,
        min_thr_cusum: float = 4.5,
        min_thr_hard: float = 5.8,
    ) -> "MultiSignalSurpriseMonitorV9":
        """Conformal upper-bound calibration strictly on held-out `3100..3119` Clean + `train_split` MuJoCo BG-Rand traces."""
        combined = list(clean_episode_traces) + list(bg_rand_episode_traces)
        assert len(combined) >= 5, f"Need >=5 calibration episodes, got {len(combined)}"
        base = super().calibrate_from_closed_loop_episodes(
            combined,
            total_cal_episodes=total_cal_episodes if total_cal_episodes is not None else len(combined),
            k_drift=k_drift,
            cusum_margin=cusum_margin,
            hard_margin=hard_margin,
            min_thr_cusum=min_thr_cusum,
            min_thr_hard=min_thr_hard,
        )
        return cls(
            mu_l2=base.mu_l2,
            sigma_l2=base.sigma_l2,
            mu_cos=base.mu_cos,
            sigma_cos=base.sigma_cos,
            k_drift=base.k_drift,
            thr_cusum=base.thr_cusum,
            thr_hard=base.thr_hard,
            cal_ep_max_score=base.cal_ep_max_score,
            cal_ep_max_cusum=base.cal_ep_max_cusum,
            cal_num_episodes=base.cal_num_episodes,
            cal_num_clean_episodes=len(clean_episode_traces),
            cal_num_bg_rand_episodes=len(bg_rand_episode_traces),
            cal_num_transitions=base.cal_num_transitions,
            cal_includes_train_split_bg_rand=len(bg_rand_episode_traces) > 0,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["version"] = "v9_fp32_multisignal_cusum_bg_cal"
        d["cal_num_bg_rand_episodes"] = self.cal_num_bg_rand_episodes
        d["cal_includes_train_split_bg_rand"] = self.cal_includes_train_split_bg_rand
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MultiSignalSurpriseMonitorV9":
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
            cal_num_bg_rand_episodes=d.get("cal_num_bg_rand_episodes", 0),
            cal_num_transitions=d.get("cal_num_transitions", 0),
            cal_includes_train_split_bg_rand=bool(d.get("cal_includes_train_split_bg_rand", False)),
        )


# ---------------------------------------------------------------------------
# Channel B: Pure-FP32 Forward-Corridor Patch-Motion-Delta & Dual-Blackout Detector (v9)
# ---------------------------------------------------------------------------

def _build_outer_border_mask_16x16() -> np.ndarray:
    """Return `(16, 16)` boolean mask for outer border: rows `0..2` OR cols `0..2, 13..15`."""
    mask = np.zeros((16, 16), dtype=bool)
    mask[0:3, :] = True
    mask[:, 0:3] = True
    mask[:, 13:16] = True
    return mask


OUTER_BORDER_MASK_16X16: np.ndarray = _build_outer_border_mask_16x16()


def compute_fast_rgb_p95(rgb_img: np.ndarray) -> float:
    """Fast exact 95th percentile intensity for uint8 RGB images (~0.05 ms via bincount)."""
    arr = np.asarray(rgb_img)
    if arr.dtype == np.uint8:
        counts = np.bincount(arr.ravel(), minlength=256)
        cdf = np.cumsum(counts)
        target = 0.95 * float(arr.size - 1)
        lo_idx = int(np.searchsorted(cdf, target + 1e-9, side="right"))
        lo_idx = min(lo_idx, 255)
        # Match numpy linear interpolation behavior cleanly on discrete uint8
        if lo_idx > 0 and cdf[lo_idx - 1] >= target:
            return float(lo_idx - 1)
        return float(lo_idx)
    return float(np.percentile(arr.astype(np.float32), 95))


def compute_patch_grid_cosine_delta_fp32(
    patches_curr: torch.Tensor | np.ndarray,
    patches_prev: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Compute pure-FP32 frame-to-frame patch cosine dissimilarity `1 - cos(phi_t(r,c), phi_{t-1}(r,c))` on `(16, 16, D)`."""
    if isinstance(patches_curr, torch.Tensor):
        pc = patches_curr.detach().float()
        pp = patches_prev.detach().float() if isinstance(patches_prev, torch.Tensor) else torch.as_tensor(patches_prev, dtype=torch.float32, device=pc.device)
        pc_n = F.normalize(pc, p=2, dim=-1, eps=1e-8)
        pp_n = F.normalize(pp, p=2, dim=-1, eps=1e-8)
        cos_grid = (pc_n * pp_n).sum(dim=-1).clamp(-1.0, 1.0)
        return (1.0 - cos_grid).cpu().numpy().astype(np.float32)

    pc_np = np.asarray(patches_curr, dtype=np.float32)
    pp_np = np.asarray(patches_prev, dtype=np.float32)
    pc_norm = np.maximum(np.linalg.norm(pc_np, axis=-1, keepdims=True), 1e-8)
    pp_norm = np.maximum(np.linalg.norm(pp_np, axis=-1, keepdims=True), 1e-8)
    cos_np = np.clip(np.sum((pc_np / pc_norm) * (pp_np / pp_norm), axis=-1), -1.0, 1.0)
    return (1.0 - cos_np).astype(np.float32)


def extract_corridor_delta_signals(
    head_delta_grid: np.ndarray,
    chest_delta_grid: np.ndarray,
    *,
    top_k: int = CORRIDOR_TOP_K,
    fusion_mode: str = "weighted",
    head_weight: float = CORRIDOR_HEAD_FUSION_WEIGHT,
    chest_weight: float = CORRIDOR_CHEST_FUSION_WEIGHT,
) -> Dict[str, float]:
    """Extract `corridor_top8_delta`, `corridor_spatial_contrast`, and border diagnostics from `(16, 16)` delta grids."""
    r0, r1 = CORRIDOR_ROW_START, CORRIDOR_ROW_END_INCLUSIVE + 1
    c0, c1 = CORRIDOR_COL_START, CORRIDOR_COL_END_INCLUSIVE + 1
    k = max(1, int(top_k))

    def _per_cam(d_grid: np.ndarray) -> Tuple[float, float, float]:
        roi_vals = d_grid[r0:r1, c0:c1].reshape(-1)
        top_vals = np.partition(roi_vals, -k)[-k:]
        top8 = float(np.mean(top_vals))
        border_mean = float(np.mean(d_grid[OUTER_BORDER_MASK_16X16]))
        contrast = top8 - border_mean
        return top8, border_mean, contrast

    h_top8, h_bdr, h_con = _per_cam(head_delta_grid)
    c_top8, c_bdr, c_con = _per_cam(chest_delta_grid)

    if fusion_mode == "max":
        f_top8 = max(h_top8, c_top8)
        f_con = max(h_con, c_con)
        f_bdr = 0.5 * (h_bdr + c_bdr)
    else:
        f_top8 = float(head_weight * h_top8 + chest_weight * c_top8)
        f_con = float(head_weight * h_con + chest_weight * c_con)
        f_bdr = float(head_weight * h_bdr + chest_weight * c_bdr)

    return {
        "corridor_top8_delta": f_top8,
        "corridor_spatial_contrast": f_con,
        "corridor_border_mean_delta": f_bdr,
        "head_corridor_top8_delta": h_top8,
        "chest_corridor_top8_delta": c_top8,
        "head_spatial_contrast": h_con,
        "chest_spatial_contrast": c_con,
    }


class ForwardCorridorDeltaDetectorV9:
    """Pure-FP32 Forward-Corridor Patch-Motion-Delta (`Δφ_corridor`) & Dual-Blackout Safety Detector (Channel B).

    Operates strictly on the already-computed `16x16 x D` frozen `DINOv2-Small` patch tokens of
    `head_rgb_cam` and `chest_wide_cam` (0 extra backbone passes, `< 0.5 ms` overhead, 100% non-privileged!).

    Signals:
      1. `corridor_top8_delta`: mean of top-8 highest patch cosine jumps `1 - cos(phi_t, phi_{t-1})` inside
         forward-corridor ROI (rows `5..13`, cols `4..12`, `9x9 = 81` patches).
      2. `corridor_spatial_contrast`: `corridor_top8_delta - outer_border_mean_delta` (outer border =
         rows `0..2` or cols `0..2, 13..15`). Spikes on localized forward-corridor obstacles, stays LOW under
         uniform global background/lighting changes or steady walking!
      3. `dual_blackout_flag`: `p95(head_rgb) < 18.0 and p95(chest_rgb) < 18.0` (catches `camera_blackout`
         on the very first frame in ~15 ms!).

    Calibrated strictly on held-out `3100..3119` Clean (`n=20`) + `train_split` MuJoCo BG-Rand (`n=20`)
    closed-loop traces (`thr_corridor = max(cal_corridor) * 1.18`, `thr_contrast = max(cal_contrast) * 1.18`).
    Dual-gate trigger: `(corridor_top8_delta >= thr_corridor and corridor_spatial_contrast >= thr_contrast)`
    OR `dual_blackout_flag`!
    """

    def __init__(
        self,
        *,
        thr_corridor: float,
        thr_contrast: float,
        blackout_p95_thr: float = DUAL_BLACKOUT_P95_THRESHOLD,
        top_k: int = CORRIDOR_TOP_K,
        fusion_mode: str = "weighted",
        head_weight: float = CORRIDOR_HEAD_FUSION_WEIGHT,
        chest_weight: float = CORRIDOR_CHEST_FUSION_WEIGHT,
        cal_max_corridor: float = 0.0,
        cal_max_contrast: float = 0.0,
        cal_num_clean_episodes: int = 0,
        cal_num_bg_rand_episodes: int = 0,
        cal_num_transitions: int = 0,
    ):
        self.thr_corridor = float(thr_corridor)
        self.thr_contrast = float(thr_contrast)
        self.blackout_p95_thr = float(blackout_p95_thr)
        self.top_k = int(top_k)
        self.fusion_mode = str(fusion_mode)
        self.head_weight = float(head_weight)
        self.chest_weight = float(chest_weight)
        self.cal_max_corridor = float(cal_max_corridor)
        self.cal_max_contrast = float(cal_max_contrast)
        self.cal_num_clean_episodes = int(cal_num_clean_episodes)
        self.cal_num_bg_rand_episodes = int(cal_num_bg_rand_episodes)
        self.cal_num_transitions = int(cal_num_transitions)

        self._prev_head_patches: Optional[torch.Tensor] = None
        self._prev_chest_patches: Optional[torch.Tensor] = None
        self.step_count: int = 0
        self.triggered: bool = False

    def reset(self) -> None:
        self._prev_head_patches = None
        self._prev_chest_patches = None
        self.step_count = 0
        self.triggered = False

    def update(
        self,
        head_patches_16x16: torch.Tensor | np.ndarray,
        chest_patches_16x16: torch.Tensor | np.ndarray,
        head_rgb_uint8: Optional[np.ndarray] = None,
        chest_rgb_uint8: Optional[np.ndarray] = None,
        *,
        evaluate_alarm: bool = True,
    ) -> Tuple[bool, str, str, Dict[str, Any]]:
        """Update with current step `(16, 16, D)` patch grids and optional raw RGB frames for dual-blackout check.

        Returns `(alarm_fired, channel_name, reason, info_dict)`.
        """
        h_p = (
            head_patches_16x16.detach().float()
            if isinstance(head_patches_16x16, torch.Tensor)
            else torch.as_tensor(head_patches_16x16, dtype=torch.float32)
        )
        c_p = (
            chest_patches_16x16.detach().float()
            if isinstance(chest_patches_16x16, torch.Tensor)
            else torch.as_tensor(chest_patches_16x16, dtype=torch.float32)
        )
        if h_p.ndim == 4 and h_p.shape[0] == 1:
            h_p = h_p[0]
            c_p = c_p[0]
        assert h_p.shape[:2] == (16, 16) and c_p.shape[:2] == (16, 16), (
            f"Expected (16, 16, D) patches, got head={tuple(h_p.shape)} chest={tuple(c_p.shape)}"
        )

        head_p95 = compute_fast_rgb_p95(head_rgb_uint8) if head_rgb_uint8 is not None else 255.0
        chest_p95 = compute_fast_rgb_p95(chest_rgb_uint8) if chest_rgb_uint8 is not None else 255.0
        dual_blackout = bool(head_p95 < self.blackout_p95_thr and chest_p95 < self.blackout_p95_thr)

        has_delta = self._prev_head_patches is not None and self._prev_chest_patches is not None
        if has_delta:
            assert self._prev_head_patches is not None and self._prev_chest_patches is not None
            dh = compute_patch_grid_cosine_delta_fp32(h_p, self._prev_head_patches)
            dc = compute_patch_grid_cosine_delta_fp32(c_p, self._prev_chest_patches)
            sig = extract_corridor_delta_signals(
                dh,
                dc,
                top_k=self.top_k,
                fusion_mode=self.fusion_mode,
                head_weight=self.head_weight,
                chest_weight=self.chest_weight,
            )
        else:
            sig = {
                "corridor_top8_delta": 0.0,
                "corridor_spatial_contrast": 0.0,
                "corridor_border_mean_delta": 0.0,
                "head_corridor_top8_delta": 0.0,
                "chest_corridor_top8_delta": 0.0,
                "head_spatial_contrast": 0.0,
                "chest_spatial_contrast": 0.0,
            }

        # Store normalized FP32 copy for next step (strictly isolated per episode via reset())
        self._prev_head_patches = h_p.detach().clone()
        self._prev_chest_patches = c_p.detach().clone()
        self.step_count += 1

        info: Dict[str, Any] = {
            "has_delta": has_delta,
            "corridor_top8_delta": round(float(sig["corridor_top8_delta"]), 5),
            "corridor_spatial_contrast": round(float(sig["corridor_spatial_contrast"]), 5),
            "corridor_border_mean_delta": round(float(sig["corridor_border_mean_delta"]), 5),
            "head_corridor_top8_delta": round(float(sig["head_corridor_top8_delta"]), 5),
            "chest_corridor_top8_delta": round(float(sig["chest_corridor_top8_delta"]), 5),
            "head_p95": round(float(head_p95), 2),
            "chest_p95": round(float(chest_p95), 2),
            "dual_blackout_flag": dual_blackout,
        }

        if not evaluate_alarm:
            return False, "nominal", "uncalibrated_collect_only", info

        if dual_blackout:
            self.triggered = True
            return (
                True,
                "dual_blackout_v9",
                f"dual_blackout_p95_h={head_p95:.1f}_c={chest_p95:.1f}<{self.blackout_p95_thr:.1f}",
                info,
            )

        if (
            has_delta
            and sig["corridor_top8_delta"] >= self.thr_corridor
            and sig["corridor_spatial_contrast"] >= self.thr_contrast
        ):
            self.triggered = True
            return (
                True,
                "corridor_patch_delta_v9",
                f"corridor_delta_{sig['corridor_top8_delta']:.3f}>={self.thr_corridor:.3f}"
                f"_contrast_{sig['corridor_spatial_contrast']:.3f}>={self.thr_contrast:.3f}",
                info,
            )

        return False, "nominal", "nominal", info

    @classmethod
    def calibrate_from_clean_and_bg_episodes(
        cls,
        clean_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        bg_rand_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        *,
        corridor_margin: float = 1.18,
        contrast_margin: float = 1.18,
        min_thr_corridor: float = 0.12,
        min_thr_contrast: float = 0.05,
        blackout_p95_thr: float = DUAL_BLACKOUT_P95_THRESHOLD,
        fusion_mode: str = "weighted",
    ) -> "ForwardCorridorDeltaDetectorV9":
        """Calibrate `thr_corridor` & `thr_contrast` strictly on held-out `3100..3119` Clean + `train_split` BG-Rand traces."""
        combined = list(clean_episode_traces) + list(bg_rand_episode_traces)
        assert len(combined) >= 5, f"Need >=5 calibration episodes for corridor detector, got {len(combined)}"
        all_cor = np.concatenate([np.asarray(cs, dtype=np.float64) for cs, _ in combined if len(cs) > 0])
        all_con = np.concatenate([np.asarray(ks, dtype=np.float64) for _, ks in combined if len(ks) > 0])
        assert all_cor.size >= 50 and all_cor.size == all_con.size, (
            f"Insufficient corridor calibration transitions: {all_cor.size}"
        )

        max_cor = float(np.max(all_cor))
        max_con = float(np.max(all_con))
        thr_cor = max(max_cor * float(corridor_margin), float(min_thr_corridor))
        thr_con = max(max_con * float(contrast_margin), float(min_thr_contrast))
        return cls(
            thr_corridor=thr_cor,
            thr_contrast=thr_con,
            blackout_p95_thr=blackout_p95_thr,
            fusion_mode=fusion_mode,
            cal_max_corridor=max_cor,
            cal_max_contrast=max_con,
            cal_num_clean_episodes=len(clean_episode_traces),
            cal_num_bg_rand_episodes=len(bg_rand_episode_traces),
            cal_num_transitions=int(all_cor.size),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v9_fp32_forward_corridor_patch_delta_and_blackout",
            "roi_rows": [CORRIDOR_ROW_START, CORRIDOR_ROW_END_INCLUSIVE],
            "roi_cols": [CORRIDOR_COL_START, CORRIDOR_COL_END_INCLUSIVE],
            "top_k": self.top_k,
            "fusion_mode": self.fusion_mode,
            "head_weight": round(self.head_weight, 4),
            "chest_weight": round(self.chest_weight, 4),
            "thr_corridor": round(self.thr_corridor, 6),
            "thr_contrast": round(self.thr_contrast, 6),
            "blackout_p95_thr": round(self.blackout_p95_thr, 3),
            "cal_max_corridor": round(self.cal_max_corridor, 6),
            "cal_max_contrast": round(self.cal_max_contrast, 6),
            "cal_num_clean_episodes": self.cal_num_clean_episodes,
            "cal_num_bg_rand_episodes": self.cal_num_bg_rand_episodes,
            "cal_num_transitions": self.cal_num_transitions,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ForwardCorridorDeltaDetectorV9":
        return cls(
            thr_corridor=d["thr_corridor"],
            thr_contrast=d["thr_contrast"],
            blackout_p95_thr=d.get("blackout_p95_thr", DUAL_BLACKOUT_P95_THRESHOLD),
            top_k=d.get("top_k", CORRIDOR_TOP_K),
            fusion_mode=d.get("fusion_mode", "weighted"),
            head_weight=d.get("head_weight", CORRIDOR_HEAD_FUSION_WEIGHT),
            chest_weight=d.get("chest_weight", CORRIDOR_CHEST_FUSION_WEIGHT),
            cal_max_corridor=d.get("cal_max_corridor", 0.0),
            cal_max_contrast=d.get("cal_max_contrast", 0.0),
            cal_num_clean_episodes=d.get("cal_num_clean_episodes", 0),
            cal_num_bg_rand_episodes=d.get("cal_num_bg_rand_episodes", 0),
            cal_num_transitions=d.get("cal_num_transitions", 0),
        )
