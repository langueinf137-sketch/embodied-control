#!/usr/bin/env python3
"""Phase 8B Core Models: CALI-JEPA-v8 (arXiv:2612.26987 + CALI 2026.12) + Pure-Delta IDM + Anti-BG-Override Probes.

Strictly reuses immutable Phase 6B/7B pure-PyTorch primitives read-only (zero `transformers`/`einops`/`h5py`;
runs natively inside commercial-safe `emb-sim-mjlab:cu124`).

Key Phase 8B scientific upgrades (incorporating arXiv:2612.26987 + CALI 2026.12):
  1. `DualViewG1Dinov2JEPAv8`:
       - **CALI Pure-Delta Inverse Dynamics (`idm_head(z_{t+1} - z_t)`)**:
         Replaces concatenated `[z_t, z_{t+1}]` (`2*D`) with pure latent displacement `z_{t+1} - z_t` (`D=192`),
         eliminating static-background shortcuts with zero inference overhead!
       - **CALI Cross-Background Predictive Equivalence (`L_cali_pred`)**:
         Rolls out `K=4` steps from context encoded under MuJoCo arena background `bg_1` and predicts future
         latents encoded under a DIFFERENT MuJoCo arena background `bg_2`:
             ||predict(z(s_t, bg_1), a_t) - z(s_{t+1}, bg_2).detach()||_2^2
         Mathematically breaks `arXiv:2612.26987`'s stationary-background assumption so the global optimum MUST
         discard arena floor/rail/lighting background and encode relative beacon/obstacle geometry!
       - **CALI Cross-Background Same-State Latent Equivalence (`L_cali_bg`)**:
         Cosine + L2 equivalence `(1 - cos(z(s, bg_a), z(s, bg_b).detach())).mean() + 0.25 * MSE(...)` across both
         fused and per-view latents, with stop-grad on targets to prevent representation collapse (`SIGReg = 0.010`).
       - Preserves `20%` View-Dropout, cross-view consistency, bounded anchor-residual (`max_res_scale=0.50`),
         and pure-FP32 deterministic inference & surprise computation outside `bf16` autocast.
  2. Fair 3-Arm Scientific Comparison (`REM-P4-3` bit-identical Flow init, `Equal-SNR = 0.0800`, `2x` sample parity):
       - Arm 1 (`g1_dual_raw_bg_rand_v8`): Frozen `DINOv2-Small` Raw (0 WM) trained on the EXACT SAME MuJoCo
         procedural BG-randomized + clean Flow dataset (gold-standard fair control isolating CALI-JEPA-v8 over BG-rand alone!).
       - Arm 2 (`g1_dual_jepa_v8_zeroaug`): Zero-Aug Dual-Cam JEPA-v8 (pure-delta `Δz` IDM, clean static BG — direct ablation!).
       - Arm 3 (`g1_dual_jepa_v8_cali_bg`): Dual-Cam CALI-JEPA-v8 (MuJoCo procedural BG-rand + CALI cross-BG predictive
         equivalence + `L_cali_bg` + pure-delta `Δz` IDM + `20%` View-Dropout; ZERO `visual_ood.py` 2D waves/clutter/occlusion!).
  3. Mandatory Anti-Background-Override Verification Probes (strictly on held-out `3100..3119`, ZERO blind leakage!):
       - `compute_act_to_bg_snr`: `||z(s_a) - z(s_b)||_2 / ||z(s, bg_1) - z(s, bg_2)||_2` across all 3 arms.
       - `compute_fork_rank_bg_swap_preservation`: Representation-space pairwise distance Spearman/Kendall rank
         preservation, cross-BG same-state retrieval Top-1, and world-model cross-BG counterfactual fork ranking
         consistency — directly closing `CALI (2026.12)`'s linear-probe `R^2` blind spot!
  4. Suite A 4-Domain Separation (`EVAL_DOMAINS_8B`):
       `clean_id`, `unseen_mujoco_bg_swap` (3D physical BG shift, disjoint palette!), `visual_ood` (2D sensor waves+clutter),
       `partial_occlusion` (Head ~18% occluded, Chest clean backup).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr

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

DEFAULT_PHASE8B_DIR = Path("/scratch/embodied/runs/stack_b_phase8b")
IMMUTABLE_PHASE7B_DIR = Path("/scratch/embodied/runs/stack_b_phase7b")

ARM_NAMES_8B: Tuple[str, ...] = (
    "g1_dual_raw_bg_rand_v8",
    "g1_dual_jepa_v8_zeroaug",
    "g1_dual_jepa_v8_cali_bg",
)

# 4 Suite A Domains separating 3D physical MuJoCo BG override from 2D sensor-wave OOD & partial occlusion!
EVAL_DOMAINS_8B: Tuple[str, ...] = (
    "clean_id",
    "unseen_mujoco_bg_swap",
    "visual_ood",
    "partial_occlusion",
)
CORE_3_DOMAINS_7B_PARITY: Tuple[str, ...] = ("clean_id", "visual_ood", "partial_occlusion")


def assert_no_blind_seed_leakage_8b(
    seeds: Iterable[int],
    *,
    enforce_train_pool: bool = True,
    forbid_cal_val: bool = False,
) -> None:
    """Hard-assert zero overlap with blind Suite A (`8000..8023`) & Suite B (`8100..8111`) and optional cal/val exclusion."""
    assert_no_blind_seed_leakage_7b(
        seeds,
        enforce_train_pool=enforce_train_pool,
        forbid_cal_val=forbid_cal_val,
    )


# ---------------------------------------------------------------------------
# CALI Cross-Background Latent Equivalence & Predictive Equivalence Losses
# ---------------------------------------------------------------------------

def compute_cali_bg_equivalence_loss(z_bg_a: torch.Tensor, z_bg_b: torch.Tensor) -> torch.Tensor:
    """CALI Cross-Background Same-State Latent Equivalence Loss (stop-grad on `z_bg_b` prevents collapse!).

    Exact formulation:
        L_cali_bg = (1 - cos(z_bg_a, z_bg_b.detach())).mean() + 0.25 * MSE(z_bg_a, z_bg_b.detach())
    """
    z_tgt = z_bg_b.detach()
    cos_term = (1.0 - F.cosine_similarity(z_bg_a, z_tgt, dim=-1)).mean()
    mse_term = F.mse_loss(z_bg_a, z_tgt)
    return cos_term + 0.25 * mse_term


def compute_cali_cross_bg_pred_loss(z_pred_from_bg1: torch.Tensor, z_tgt_under_bg2: torch.Tensor) -> torch.Tensor:
    """CALI Cross-Background Predictive Equivalence Loss (`arXiv:2612.26987` + `CALI 2026.12`).

    Supervises K-step rollout starting from `(s_t, bg_1)` against future states encoded under a DIFFERENT
    MuJoCo background `(s_{t+k}, bg_2)`:
        ||predict(z(s_t, bg_1), a_t) - z(s_{t+1}, bg_2).detach()||_2^2
    Breaks the stationary-background assumption so the unique global optimum MUST discard arena background!
    """
    return F.mse_loss(z_pred_from_bg1, z_tgt_under_bg2.detach())


class DualViewG1Dinov2JEPAv8(DualViewG1Dinov2JEPAv7):
    """Dual-Camera CALI-JEPA-v8 World Model with Pure-Delta `idm_head(z_{t+1} - z_t)` & Cross-BG Equivalence.

    Upgrades over `DualViewG1Dinov2JEPAv7`:
      1. Pure-Delta Inverse Dynamics `idm_head(z_{t+1} - z_t)` (`embed_dim -> 256 -> action_dim`, zero static-BG shortcut!).
      2. Bounded anchor-residual (`max_res_scale = 0.50`) preserving frozen DINOv2-Small geometry.
      3. `compute_cali_cross_bg_step(...)` jointly computing:
           - Cross-BG same-state latent equivalence (`L_cali_bg`) across fused + per-view latents,
           - Cross-BG K-step predictive equivalence (`||predict(z(s_t, bg_1), a_t) - z(s_{t+1}, bg_2).detach()||_2^2`),
           - Cross-BG pure-delta IDM loss (`idm_head(z(s_{t+1}, bg_2) - z(s_t, bg_1))`).
    """

    def __init__(
        self,
        raw_control: bool = False,
        action_dim: int = ACTION_DIM,
        embed_dim: int = EMBED_DIM,
        history_size: int = HISTORY_SIZE,
        view_dropout_p: float = 0.20,
        max_res_scale: float = 0.50,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__(
            raw_control=raw_control,
            action_dim=action_dim,
            embed_dim=embed_dim,
            history_size=history_size,
            view_dropout_p=view_dropout_p,
            dinov2_dir=dinov2_dir,
            allow_random_init_for_unit_test=allow_random_init_for_unit_test,
        )
        if not raw_control:
            self.head_proj.max_res_scale = float(max_res_scale)
            self.chest_proj.max_res_scale = float(max_res_scale)
            self.fuse.max_res_scale = float(max_res_scale)

        # CALI Pure-Delta Inverse Dynamics Head: strictly takes `z_{t+1} - z_t` (dim = embed_dim, NOT 2*embed_dim!)
        self.idm_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )

    def predict_idm_delta(self, z_t: torch.Tensor, z_t1: torch.Tensor) -> torch.Tensor:
        """CALI pure-delta inverse dynamics prediction `idm_head(z_{t+1} - z_t)` (zero static-BG shortcut!)."""
        return self.idm_head(z_t1 - z_t)

    def compute_cali_cross_bg_step(
        self,
        zh_clean: torch.Tensor,
        zc_clean: torch.Tensor,
        z_both_clean: torch.Tensor,
        h_tok_bg1: torch.Tensor,
        c_tok_bg1: torch.Tensor,
        h_tok_bg2: torch.Tensor,
        c_tok_bg2: torch.Tensor,
        act_win_norm: torch.Tensor,
        *,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Joint CALI cross-background equivalence + cross-background K-step predictive equivalence + cross-BG delta-IDM."""
        zh_1, zc_1, _, _ = self.encode_views_from_tokens(h_tok_bg1, c_tok_bg1)
        z_both_1 = self.fuse_view_latents(zh_1, zc_1)
        z_drop_1 = self.fuse_view_latents(zh_1, zc_1, drop_head_mask=drop_head_mask, drop_chest_mask=drop_chest_mask)

        zh_2, zc_2, _, _ = self.encode_views_from_tokens(h_tok_bg2, c_tok_bg2)
        z_both_2 = self.fuse_view_latents(zh_2, zc_2)

        # 1. Cross-BG same-state latent equivalence (bg1 -> clean, bg2 -> clean, and bg1 <-> bg2, stop-grad targets!)
        l_bg_fused = (
            0.40 * compute_cali_bg_equivalence_loss(z_both_1, z_both_clean)
            + 0.30 * compute_cali_bg_equivalence_loss(z_both_2, z_both_clean)
            + 0.30 * compute_cali_bg_equivalence_loss(z_both_1, z_both_2)
        )
        l_bg_views = 0.50 * (
            0.5 * (compute_cali_bg_equivalence_loss(zh_1, zh_clean) + compute_cali_bg_equivalence_loss(zc_1, zc_clean))
            + 0.5 * (compute_cali_bg_equivalence_loss(zh_1, zh_2) + compute_cali_bg_equivalence_loss(zc_1, zc_2))
        )
        loss_cali_bg = l_bg_fused + 0.50 * l_bg_views

        # 2. Cross-BG Predictive Equivalence: predict (s_{H..H+K-1}, bg_2) from context (s_{0..H-1}, bg_1)!
        z_ctx_bg1 = z_drop_1[:, : self.history_size, :]
        z_tgt_bg2 = z_both_2[:, self.history_size :, :]
        z_pred_cross = self.rollout_k_steps(z_ctx_bg1, act_win_norm)
        loss_cali_pred = compute_cali_cross_bg_pred_loss(z_pred_cross, z_tgt_bg2)

        # 3. Cross-BG Pure-Delta IDM: predict action from `z(s_H, bg_2) - z(s_{H-1}, bg_1)`!
        idm_cross = self.predict_idm_delta(z_drop_1[:, self.history_size - 1], z_both_2[:, self.history_size])
        loss_idm_cross = F.mse_loss(idm_cross, act_win_norm[:, self.history_size - 1])

        with torch.no_grad():
            cos_bg1_clean = float(F.cosine_similarity(z_both_1, z_both_clean.detach(), dim=-1).mean().item())
            cos_bg1_bg2 = float(F.cosine_similarity(z_both_1, z_both_2.detach(), dim=-1).mean().item())
        metrics = {
            "loss_cali_bg": float(loss_cali_bg.item()),
            "loss_cali_pred": float(loss_cali_pred.item()),
            "loss_idm_cross": float(loss_idm_cross.item()),
            "cos_bg1_vs_clean": cos_bg1_clean,
            "cos_bg1_vs_bg2": cos_bg1_bg2,
        }
        return loss_cali_bg, loss_cali_pred, loss_idm_cross, z_drop_1, metrics


# ---------------------------------------------------------------------------
# Mandatory Anti-Background-Override Verification Probes (arXiv:2612.26987 + CALI)
# ---------------------------------------------------------------------------

def compute_act_to_bg_snr(
    z_a_clean: np.ndarray,
    z_b_clean: np.ndarray,
    z_a_bg1: np.ndarray,
    z_a_bg2: np.ndarray,
    z_b_bg1: np.ndarray,
    z_b_bg2: np.ndarray,
) -> Dict[str, Any]:
    """Compute Action-to-Background Signal-to-Noise Ratio on held-out counterfactual val forks (`3100..3119`).

    Inputs have shape `(N, K, D)` or `(N, D)`:
      - Signal (`act_l2`): `||z(s_a, bg) - z(s_b, bg)||_2` (how strongly latent separates different action outcomes)
      - Nuisance (`bg_l2`): `||z(s, bg_u) - z(s, bg_v)||_2` (how much latent shifts for SAME state across unseen MuJoCo BGs)
      - `Act-to-BG SNR = ||z(s_a) - z(s_b)||_2 / ||z(s, bg_1) - z(s, bg_2)||_2` (higher = stronger BG invariance!).
    """
    za0 = np.asarray(z_a_clean, dtype=np.float64)
    zb0 = np.asarray(z_b_clean, dtype=np.float64)
    za1 = np.asarray(z_a_bg1, dtype=np.float64)
    za2 = np.asarray(z_a_bg2, dtype=np.float64)
    zb1 = np.asarray(z_b_bg1, dtype=np.float64)
    zb2 = np.asarray(z_b_bg2, dtype=np.float64)
    assert za0.shape == zb0.shape == za1.shape == za2.shape == zb1.shape == zb2.shape

    # Evaluate across all rollout steps (flatten leading N*K dimensions if 3D)
    if za0.ndim == 3:
        za0 = za0.reshape(-1, za0.shape[-1])
        zb0 = zb0.reshape(-1, zb0.shape[-1])
        za1 = za1.reshape(-1, za1.shape[-1])
        za2 = za2.reshape(-1, za2.shape[-1])
        zb1 = zb1.reshape(-1, zb1.shape[-1])
        zb2 = zb2.reshape(-1, zb2.shape[-1])

    act_d0 = np.linalg.norm(za0 - zb0, axis=-1)
    act_d1 = np.linalg.norm(za1 - zb1, axis=-1)
    act_d2 = np.linalg.norm(za2 - zb2, axis=-1)
    act_dist = (act_d0 + act_d1 + act_d2) / 3.0

    # Same-state cross-background L2 shifts (both unseen-vs-clean AND unseen1-vs-unseen2!)
    bg_a_01 = np.linalg.norm(za0 - za1, axis=-1)
    bg_a_12 = np.linalg.norm(za1 - za2, axis=-1)
    bg_b_01 = np.linalg.norm(zb0 - zb1, axis=-1)
    bg_b_12 = np.linalg.norm(zb1 - zb2, axis=-1)
    bg_dist_all = 0.25 * (bg_a_01 + bg_a_12 + bg_b_01 + bg_b_12)
    bg_dist_unseen_pair = 0.50 * (bg_a_12 + bg_b_12)

    snr_all = act_dist / np.maximum(bg_dist_all, 1e-8)
    snr_unseen = act_dist / np.maximum(bg_dist_unseen_pair, 1e-8)

    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        den = np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-8)
        return float(np.mean(np.sum(u * v, axis=-1) / den))

    return {
        "n_state_pairs": int(len(act_dist)),
        "mean_act_l2": round(float(np.mean(act_dist)), 5),
        "mean_bg_l2_all": round(float(np.mean(bg_dist_all)), 5),
        "mean_bg_l2_unseen_pair": round(float(np.mean(bg_dist_unseen_pair)), 5),
        "ratio_of_means_act_to_bg_snr": round(float(np.mean(act_dist) / max(float(np.mean(bg_dist_all)), 1e-8)), 4),
        "mean_per_sample_act_to_bg_snr": round(float(np.mean(snr_all)), 4),
        "median_per_sample_act_to_bg_snr": round(float(np.median(snr_all)), 4),
        "unseen_pair_act_to_bg_snr": round(float(np.mean(act_dist) / max(float(np.mean(bg_dist_unseen_pair)), 1e-8)), 4),
        "mean_same_state_bg_cos_clean_vs_unseen": round(0.5 * (_cos(za0, za1) + _cos(zb0, zb1)), 4),
        "mean_same_state_bg_cos_unseen1_vs_unseen2": round(0.5 * (_cos(za1, za2) + _cos(zb1, zb2)), 4),
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = float(spearmanr(x, y).statistic)
    return 0.0 if math.isnan(val) else val


def _safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = float(kendalltau(x, y).statistic)
    return 0.0 if math.isnan(val) else val


def compute_fork_rank_bg_swap_preservation(
    z_ctx_clean: np.ndarray,
    z_a_clean: np.ndarray,
    z_b_clean: np.ndarray,
    z_ctx_bg1: np.ndarray,
    z_a_bg1: np.ndarray,
    z_b_bg1: np.ndarray,
    z_a_bg2: np.ndarray,
    z_b_bg2: np.ndarray,
    *,
    pred_a_clean: Optional[np.ndarray] = None,
    pred_b_clean: Optional[np.ndarray] = None,
    pred_a_bg1: Optional[np.ndarray] = None,
    pred_b_bg1: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fork-Rank Geometry Preservation under Held-Out MuJoCo BG-Swap (closes CALI linear-probe R^2 blind spot!).

    Measures BOTH:
      1. Representation-space geometry preservation (ALL 3 arms):
         - Pairwise endpoint distance matrix Spearman `rho` & Kendall `tau` (clean vs unseen `bg1`, AND cross-BG `clean` vs `bg1`).
         - Cross-BG same-state branch discrimination (`z(s_a, bg1)` closer to `z(s_a, clean)` than `z(s_b, clean)` & vice versa).
         - Cross-BG Top-1 exact-state retrieval across all `2*N` fork endpoints (`bg1` querying `bg2`!).
      2. World-model counterfactual action-fork ranking consistency (JEPA arms with rollouts):
         - Same-unseen-BG fork match (`pred(ctx_bg1)` vs `z_bg1`).
         - Cross-BG fork match (`pred(ctx_bg1)` matching `z_clean` AND `z_bg2` — breaks BG-copy shortcuts!).
         - Counterfactual cost-margin Spearman `rho` between clean margin `(d_ab - d_aa)` and BG-swapped margin!
    """
    # Take terminal rollout step k = K-1 for endpoint geometry ranking
    za0 = np.asarray(z_a_clean[:, -1] if z_a_clean.ndim == 3 else z_a_clean, dtype=np.float64)
    zb0 = np.asarray(z_b_clean[:, -1] if z_b_clean.ndim == 3 else z_b_clean, dtype=np.float64)
    za1 = np.asarray(z_a_bg1[:, -1] if z_a_bg1.ndim == 3 else z_a_bg1, dtype=np.float64)
    zb1 = np.asarray(z_b_bg1[:, -1] if z_b_bg1.ndim == 3 else z_b_bg1, dtype=np.float64)
    za2 = np.asarray(z_a_bg2[:, -1] if z_a_bg2.ndim == 3 else z_a_bg2, dtype=np.float64)
    zb2 = np.asarray(z_b_bg2[:, -1] if z_b_bg2.ndim == 3 else z_b_bg2, dtype=np.float64)
    n = len(za0)

    # 1A. Pairwise distance matrix rank preservation across all 2*N fork endpoints
    e0 = np.concatenate([za0, zb0], axis=0)  # (2N, D)
    e1 = np.concatenate([za1, zb1], axis=0)  # (2N, D)
    e2 = np.concatenate([za2, zb2], axis=0)  # (2N, D)
    triu = np.triu_indices(len(e0), k=1)

    dmat_0 = np.linalg.norm(e0[:, None, :] - e0[None, :, :], axis=-1)
    dmat_1 = np.linalg.norm(e1[:, None, :] - e1[None, :, :], axis=-1)
    dmat_12 = np.linalg.norm(e1[:, None, :] - e2[None, :, :], axis=-1)

    rho_within = _safe_spearman(dmat_0[triu], dmat_1[triu])
    tau_within = _safe_kendall(dmat_0[triu], dmat_1[triu])
    rho_cross = _safe_spearman(dmat_0[triu], dmat_12[triu])

    # 1B. Cross-BG same-state branch discrimination (is z(s_a, bg1) closer to z(s_a, bg2) than z(s_b, bg2)?)
    d_aa_12 = np.linalg.norm(za1 - za2, axis=-1)
    d_ab_12 = np.linalg.norm(za1 - zb2, axis=-1)
    d_bb_12 = np.linalg.norm(zb1 - zb2, axis=-1)
    d_ba_12 = np.linalg.norm(zb1 - za2, axis=-1)
    cross_bg_branch_disc_acc = float(np.mean((d_aa_12 + d_bb_12) < (d_ab_12 + d_ba_12)))

    # 1C. Cross-BG Top-1 retrieval among all 2*N endpoints (query e1 against gallery e2)
    nn_idx = np.argmin(dmat_12, axis=1)
    cross_bg_top1_retrieval = float(np.mean(nn_idx == np.arange(len(e0))))

    out: Dict[str, Any] = {
        "n_forks": int(n),
        "repr_pairwise_dist_spearman_clean_vs_unseen_bg1": round(rho_within, 4),
        "repr_pairwise_dist_kendall_clean_vs_unseen_bg1": round(tau_within, 4),
        "repr_pairwise_dist_spearman_cross_bg1_vs_bg2": round(rho_cross, 4),
        "cross_bg_same_state_branch_disc_acc": round(cross_bg_branch_disc_acc, 4),
        "cross_bg_2n_top1_retrieval_acc": round(cross_bg_top1_retrieval, 4),
    }

    # 2. World-Model Counterfactual Rollout Ranking Consistency across BG swaps
    if pred_a_clean is not None and pred_b_clean is not None and pred_a_bg1 is not None and pred_b_bg1 is not None:
        pa0 = np.asarray(pred_a_clean, dtype=np.float64)
        pb0 = np.asarray(pred_b_clean, dtype=np.float64)
        pa1 = np.asarray(pred_a_bg1, dtype=np.float64)
        pb1 = np.asarray(pred_b_bg1, dtype=np.float64)
        ta0 = np.asarray(z_a_clean, dtype=np.float64)
        tb0 = np.asarray(z_b_clean, dtype=np.float64)
        ta1 = np.asarray(z_a_bg1, dtype=np.float64)
        tb1 = np.asarray(z_b_bg1, dtype=np.float64)
        ta2 = np.asarray(z_a_bg2, dtype=np.float64)
        tb2 = np.asarray(z_b_bg2, dtype=np.float64)

        def _fork_margins(pa: np.ndarray, pb: np.ndarray, ta: np.ndarray, tb: np.ndarray) -> Tuple[float, float, np.ndarray]:
            axes = tuple(range(1, pa.ndim))
            daa = np.mean((pa - ta) ** 2, axis=axes)
            dab = np.mean((pa - tb) ** 2, axis=axes)
            dbb = np.mean((pb - tb) ** 2, axis=axes)
            dba = np.mean((pb - ta) ** 2, axis=axes)
            pair_acc = float(np.mean((daa + dbb) < (dab + dba)))
            strict_acc = float(np.mean((daa < dab) & (dbb < dba)))
            margin = (dab + dba) - (daa + dbb)  # positive = correct counterfactual branch ranking!
            return pair_acc, strict_acc, margin

        acc_clean, strict_clean, marg_clean = _fork_margins(pa0, pb0, ta0, tb0)
        acc_same_bg1, strict_same_bg1, marg_same_bg1 = _fork_margins(pa1, pb1, ta1, tb1)
        acc_cross_bg1_to_clean, strict_cross_clean, marg_cross_clean = _fork_margins(pa1, pb1, ta0, tb0)
        acc_cross_bg1_to_bg2, strict_cross_bg2, marg_cross_bg2 = _fork_margins(pa1, pb1, ta2, tb2)

        # CALI Asymmetric Cross-BG Action-vs-Background Test (exact arXiv:2612.26987 failure detector!):
        # Does `pred(ctx_bg1, a)` match TRUE action on DIFFERENT bg `z(s_a, bg2)` closer than
        # WRONG action on SAME bg `z(s_b, bg1)`? (0% if BG-overridden, 100% if truly BG-invariant!)
        axes = tuple(range(1, pa1.ndim))
        d_true_diff_bg_a = np.mean((pa1 - ta2) ** 2, axis=axes)
        d_wrong_same_bg_a = np.mean((pa1 - tb1) ** 2, axis=axes)
        d_true_diff_bg_b = np.mean((pb1 - tb2) ** 2, axis=axes)
        d_wrong_same_bg_b = np.mean((pb1 - ta1) ** 2, axis=axes)
        asym_action_beats_bg_acc = float(
            0.5 * (np.mean(d_true_diff_bg_a < d_wrong_same_bg_a) + np.mean(d_true_diff_bg_b < d_wrong_same_bg_b))
        )
        asym_margin = (d_wrong_same_bg_a + d_wrong_same_bg_b) - (d_true_diff_bg_a + d_true_diff_bg_b)
        cross_bg2_err = np.mean((pa1 - ta2) ** 2, axis=axes) + np.mean((pb1 - tb2) ** 2, axis=axes)
        norm_cross_margin = float(np.mean(marg_cross_bg2 / np.maximum(cross_bg2_err, 1e-8)))

        out["wm_rollout_fork_ranking"] = {
            "clean_fork_pair_acc": round(acc_clean, 4),
            "clean_fork_strict_both_acc": round(strict_clean, 4),
            "unseen_bg1_same_bg_fork_pair_acc": round(acc_same_bg1, 4),
            "unseen_bg1_same_bg_fork_strict_both_acc": round(strict_same_bg1, 4),
            "cross_bg1_to_clean_fork_pair_acc": round(acc_cross_bg1_to_clean, 4),
            "cross_bg1_to_clean_fork_strict_both_acc": round(strict_cross_clean, 4),
            "cross_bg1_to_unseen_bg2_fork_pair_acc": round(acc_cross_bg1_to_bg2, 4),
            "cross_bg1_to_unseen_bg2_fork_strict_both_acc": round(strict_cross_bg2, 4),
            "asymmetric_action_beats_same_bg_acc": round(asym_action_beats_bg_acc, 4),
            "normalized_cross_bg2_margin_snr": round(norm_cross_margin, 4),
            "margin_rank_spearman_clean_vs_same_bg1": round(_safe_spearman(marg_clean, marg_same_bg1), 4),
            "margin_rank_spearman_clean_vs_cross_bg2": round(_safe_spearman(marg_clean, marg_cross_bg2), 4),
            "margin_rank_spearman_clean_vs_asymmetric_bg": round(_safe_spearman(marg_clean, asym_margin), 4),
        }

    return out


# ---------------------------------------------------------------------------
# Pure-FP32 Multi-Signal World-Model Safety Trigger (v8, Zero Blind-Seed Leakage)
# ---------------------------------------------------------------------------

class MultiSignalSurpriseMonitorV8(MultiSignalSurpriseMonitorV7):
    """Zero-Leakage Closed-Loop Calibrated FP32 Multi-Signal World-Model Safety Trigger (Phase 8B v8)."""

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
            return True, f"jepa_v8_hard_score_{score:.2f}>={self.thr_hard:.2f}", info
        if self.cusum >= self.thr_cusum:
            self.triggered = True
            return True, f"jepa_v8_cusum_{self.cusum:.2f}>={self.thr_cusum:.2f}", info
        return False, "nominal", info

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["version"] = "v8_fp32_multisignal_cusum"
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MultiSignalSurpriseMonitorV8":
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
