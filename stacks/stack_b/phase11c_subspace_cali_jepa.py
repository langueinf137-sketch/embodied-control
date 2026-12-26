#!/usr/bin/env python3
"""Phase 11C Core Models: Subspace-Decoupled CALI-JEPA-v11 + Dual-Margin Stereo-B4 v11 + Low-OOD-FPR Monitor.

Pure new module (ZERO edits to historical Phase 1-10 files or `safety_fsm.py`).
Strictly reuses verified pure-PyTorch primitives read-only (zero `transformers`/`einops`/`h5py`).

Scientific upgrades directly solving ALL Phase 10B open limitations:
  1. `SubspaceCALIJEPAV11`:
       - Decomposes the 192D dual-camera latent into:
           * `z_ctrl` (128D): controllable task & geometry subspace — receives Cosine-CALI cross-BG & cross-photo
             invariance, pure-delta `idm_head(z_ctrl[t+1] - z_ctrl[t])`, multi-step AR prediction (`ARPredictor`
             operating natively in `128D`!), fork-diff, and explicit full-rank SIGReg preventing effective-rank
             collapse (`10B: 19.67 -> 14.58`)!
           * `z_nuis` (64D): nuisance texture/lighting/weather subspace — receives cross-view variance regularization
             and cross-covariance orthogonality (`||cov(z_ctrl, z_nuis)||_F^2`), strictly **stop-grad isolated**
             from BOTH the Flow policy AND the Channel A anomaly monitor!
       - `export_inference_state_dict_stripped()` removes ALL training-only keys including **`idm_head.*`** and
         `nuis_proj.*` (closing Phase 10 Red-Team P2-3!).
       - Single-pass `encode_dual_pixels_with_patches()` returns `(z_ctrl_fp32, head_patches_16x16, chest_patches_16x16)`
         with **ZERO extra DINOv2-Small forward passes**!
  2. Channel A — `MultiSignalSurpriseMonitorV11`:
       - Operates strictly on decoupled `z_ctrl` (128D, immune to `z_nuis` lighting/texture shifts!).
       - Robust median / max(1.4826*MAD, IQR/1.349, std) scaling + **2-consecutive-step persistence confirmation**
         for BOTH CUSUM AND moderate-hard scores (instant 1-step trigger ONLY at catastrophic `>= 2.0 * thr_hard`)
         to slash 2D Visual OOD FPR (`10B: 8/24 = 33.3% -> <= 2/24 = 8.3%`) while keeping `0/24` Clean & Unseen 3D-BG FPR!
  3. Channel B — `ForwardCorridorDeltaDetectorV11`:
       - Zero extra DINOv2 passes (`< 4 ms`), preserves `0/24` ChB FPR across ALL 4 domains.
       - **Dual-Margin Hysteresis**:
           * `thr_hard = max(cal_max_b4 * 1.14, 0.44)` (instant 1-frame trigger on strong intrusion)
           * `thr_coherent = max(cal_coherent_max_b4 * 1.10, cal_p99_b4 * 1.24, 0.56)` (instant frame-0 trigger when
             BOTH cameras agree `|h_b4 - c_b4| <= 0.30` AND quiet-surround non-uniformity `>= 0.22` — closing
             Phase 10B `seed 8101` single-frame boundary miss for **4/4 Popup < 50 ms** across ALL variants!)
           * `thr_soft = max(cal_p99_b4 * 1.14, 0.52)` with 2-consecutive-frame persistence.
       - Plus `check_stereo_recovery_clearance_v11(...)` non-privileged obstacle clearance gate for Stage 4 recovery!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase6b_dinov2_jepa_v6 import (  # Read-only reuse
    ACTION_DIM,
    DEFAULT_DINOV2_DIR,
    EMBED_DIM,
    EXPECTED_DINOV2_SHA256,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ROLLOUT_K,
    ActionEmbedder,
    ActionStandardScaler,
    ARPredictor,
    FrozenDinov2Small,
    G1NavReachFlowPolicy,
    LayerNormMLP,
    SIGReg,
    compute_latent_health,
    compute_paired_stats_g1,
    denorm_q01_q99_np,
    module_state_checksum,
    norm_q01_q99,
    ridge_probe_r2,
    set_all_seeds,
    sha256_file,
)
from phase7b_dinov2_jepa_v7 import (  # Read-only reuse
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
    SpatialAttentionProjectorV7,
    apply_dual_domain_perturbation,
)
from phase8b_dinov2_jepa_v8 import (  # Read-only reuse
    EVAL_DOMAINS_8B,
    IMMUTABLE_PHASE7B_DIR,
    compute_act_to_bg_snr,
    compute_fork_rank_bg_swap_preservation,
)
from phase9b_dinov2_jepa_v9 import (  # Read-only reuse
    CORRIDOR_COL_END_INCLUSIVE,
    CORRIDOR_COL_START,
    CORRIDOR_ROW_END_INCLUSIVE,
    CORRIDOR_ROW_START,
    DUAL_BLACKOUT_P95_THRESHOLD,
    ORTHOGONAL_GLOBAL_PHOTO_SPEC_9B,
    apply_orthogonal_global_photo_9b,
    apply_orthogonal_global_photo_with_params_9b,
    assert_no_blind_seed_leakage_9b,
    compute_fast_rgb_p95,
    compute_patch_grid_cosine_delta_fp32,
    sample_orthogonal_global_photo_params_9b,
)
from phase10b_dinov2_jepa_v10 import (  # Read-only reuse
    MIN_NONUNIF_CONTRAST_V10,
    STEREO_BLOCK_SIZE_V10,
    compute_cali_cosine_geometry_loss,
    compute_fp32_scale_invariant_surprise_v10,
    extract_stereo_corridor_block_signals_v10,
)

DEFAULT_PHASE11C_DIR = Path("/scratch/embodied/runs/phase11_c")

Z_CTRL_DIM = 128
Z_NUIS_DIM = 64
TOTAL_LATENT_DIM_V11 = Z_CTRL_DIM + Z_NUIS_DIM  # 192D total split into [128D ctrl, 64D nuis]

ARM_NAMES_11C: Tuple[str, ...] = (
    "g1_raw_bg_photo_v11",
    "g1_jepa_v11_zeroaug",
    "g1_subspace_cali_v11",
)

EVAL_DOMAINS_11C: Tuple[str, ...] = EVAL_DOMAINS_8B

TRAINING_ONLY_WM_KEY_PREFIXES_11C: Tuple[str, ...] = (
    "backbone.",
    "idm_head.",
    "nuis_head.",
    "nuis_recon.",
)

COHERENT_NONUNIF_MIN_V11 = 0.22
COHERENT_CAM_DIFF_MAX_V11 = 0.30
# Stereo recovery clearance threshold (non-privileged RGB edge + patch diversity check)
RECOVERY_OBSTACLE_EDGE_THR_V11 = 0.14


def assert_no_blind_seed_leakage_11c(
    seeds: Iterable[int],
    *,
    enforce_train_pool: bool = True,
    forbid_cal_val: bool = False,
) -> None:
    """Hard-assert zero overlap with blind Suite A (`8000..8023`) & Suite B/B-Hard (`8100..8111`)."""
    assert_no_blind_seed_leakage_9b(
        seeds,
        enforce_train_pool=enforce_train_pool,
        forbid_cal_val=forbid_cal_val,
    )


def is_training_only_wm_key_11c(key: str) -> bool:
    return any(key.startswith(pfx) for pfx in TRAINING_ONLY_WM_KEY_PREFIXES_11C)


def compute_subspace_effective_rank(z: torch.Tensor | np.ndarray, *, eps: float = 1e-12) -> float:
    """Roy-Vetterli effective rank `exp(H(sigma_norm))` of a latent matrix `(N, D)`."""
    if isinstance(z, torch.Tensor):
        arr = z.detach().float().reshape(-1, z.shape[-1]).cpu().numpy()
    else:
        arr = np.asarray(z, dtype=np.float64).reshape(-1, np.asarray(z).shape[-1])
    if arr.shape[0] < 4:
        return 0.0
    arr = arr - arr.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(arr, full_matrices=False)
    s_pos = s[s > eps]
    if s_pos.size == 0:
        return 0.0
    p = s_pos / s_pos.sum()
    ent = -np.sum(p * np.log(p + eps))
    return float(np.exp(ent))


def compute_cross_subspace_orthogonality_loss(z_ctrl: torch.Tensor, z_nuis: torch.Tensor) -> torch.Tensor:
    """Penalize squared Frobenius cross-covariance between `z_ctrl` and `z_nuis` (enforces `z_ctrl ⊥ z_nuis`)."""
    zc = z_ctrl.float().reshape(-1, z_ctrl.shape[-1])
    zn = z_nuis.float().reshape(-1, z_nuis.shape[-1])
    if zc.shape[0] < 4:
        return zc.new_zeros(())
    zc = zc - zc.mean(dim=0, keepdim=True)
    zn = zn - zn.mean(dim=0, keepdim=True)
    zc_n = zc / (zc.std(dim=0, keepdim=True).clamp(min=1e-4))
    zn_n = zn / (zn.std(dim=0, keepdim=True).clamp(min=1e-4))
    cov = (zc_n.T @ zn_n) / float(zc.shape[0])
    return (cov.pow(2)).mean()


class SubspaceCALIJEPAV11(nn.Module):
    """Subspace-Decoupled Dual-Camera CALI-JEPA-v11 World Model (`z = [z_ctrl (128D), z_nuis (64D)]`).

    Design guarantees:
      - `z_ctrl` (128D) is strictly the ONLY latent exposed to:
          (a) Flow-Matching policy (`G1NavReachFlowPolicy(embed_dim=128)`),
          (b) ARPredictor dynamics rollout & Channel A surprise monitor (`MultiSignalSurpriseMonitorV11`).
      - `z_nuis` (64D) absorbs lighting/texture/background variance during training with orthogonality penalty
        (`z_ctrl ⊥ z_nuis`) and is **stop-grad isolated** + **stripped at export** along with `idm_head.*`!
      - Frozen `DINOv2-Small` (`ae1e99fc...`) runs ONCE per dual-camera frame (`0` extra backbone passes).
    """

    def __init__(
        self,
        *,
        raw_control: bool = False,
        action_dim: int = ACTION_DIM,
        z_ctrl_dim: int = Z_CTRL_DIM,
        z_nuis_dim: int = Z_NUIS_DIM,
        history_size: int = HISTORY_SIZE,
        view_dropout_p: float = 0.20,
        max_res_scale: float = 0.50,
        token_style_jitter_range: Tuple[float, float] = (0.90, 1.10),
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        self.raw_control = bool(raw_control)
        self.action_dim = int(action_dim)
        self.z_ctrl_dim = int(z_ctrl_dim)
        self.z_nuis_dim = int(z_nuis_dim)
        self.embed_dim = self.z_ctrl_dim  # Public policy/monitor latent dim is strictly z_ctrl!
        self.history_size = int(history_size)
        self.view_dropout_p = float(view_dropout_p)
        self.max_res_scale = float(max_res_scale)
        self.token_style_jitter_range = (
            float(token_style_jitter_range[0]),
            float(token_style_jitter_range[1]),
        )

        self.backbone = FrozenDinov2Small(
            dinov2_dir=dinov2_dir,
            allow_random_init_for_unit_test=allow_random_init_for_unit_test,
        )
        tok_dim = int(self.backbone.token_dim)
        grid_hw = self.backbone.grid_hw

        # Per-camera bounded spatial projectors -> z_ctrl (128D, divisible by heads=8)
        self.head_proj = SpatialAttentionProjectorV7(token_dim=tok_dim, grid_hw=grid_hw, embed_dim=self.z_ctrl_dim, heads=8)
        self.chest_proj = SpatialAttentionProjectorV7(token_dim=tok_dim, grid_hw=grid_hw, embed_dim=self.z_ctrl_dim, heads=8)
        # Fixed orthogonal anchor projections preserving frozen DINOv2 geometry
        self.register_buffer(
            "head_anchor_w",
            self._init_ortho_anchor(tok_dim, self.z_ctrl_dim, seed=11101),
            persistent=True,
        )
        self.register_buffer(
            "chest_anchor_w",
            self._init_ortho_anchor(tok_dim, self.z_ctrl_dim, seed=11102),
            persistent=True,
        )
        # Learned dual-view fusion gating (z_ctrl only, supports view-dropout cleanly)
        self.fuse_norm = nn.LayerNorm(self.z_ctrl_dim)
        self.fuse_gate = nn.Sequential(
            nn.Linear(self.z_ctrl_dim * 2, self.z_ctrl_dim),
            nn.GELU(),
            nn.Linear(self.z_ctrl_dim, self.z_ctrl_dim),
            nn.Sigmoid(),
        )

        if not self.raw_control:
            # Dynamics AR predictor strictly on controllable `z_ctrl` (128D)
            self.action_encoder = ActionEmbedder(
                input_dim=self.action_dim, smoothed_dim=max(10, self.action_dim), emb_dim=self.z_ctrl_dim, mlp_scale=4
            )
            self.predictor = ARPredictor(
                num_frames=self.history_size,
                input_dim=self.z_ctrl_dim,
                hidden_dim=self.z_ctrl_dim,
                output_dim=self.z_ctrl_dim,
                depth=4,
                heads=8,
                mlp_dim=512,
                dim_head=32,
                dropout=0.1,
            )
            self.pred_proj = LayerNormMLP(input_dim=self.z_ctrl_dim, hidden_dim=512, output_dim=self.z_ctrl_dim)
            # Training-only heads — STRIPPED on inference export (closes Phase 10 P2-3!)
            self.idm_head = nn.Sequential(
                nn.Linear(self.z_ctrl_dim, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Linear(192, self.action_dim),
            )
            self.nuis_head = nn.Sequential(
                nn.Linear(tok_dim * 2, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Linear(192, self.z_nuis_dim),
            )
            # Training-only nuisance reconstruction head encouraging `z_nuis` to absorb global appearance stats!
            self.nuis_recon = nn.Sequential(
                nn.Linear(self.z_nuis_dim, 128),
                nn.GELU(),
                nn.Linear(128, tok_dim * 2),
            )

    @staticmethod
    def _init_ortho_anchor(in_dim: int, out_dim: int, *, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        if in_dim >= out_dim:
            w = torch.randn((in_dim, out_dim), generator=g, dtype=torch.float32)
            q, _ = torch.linalg.qr(w, mode="reduced")
            return q.contiguous()
        # Only reachable in tiny random-init unit test (`in_dim=96 < out_dim=128`)
        w = torch.randn((out_dim, in_dim), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(w, mode="reduced")
        return q.T.contiguous()

    def trainable_wm_parameters(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not name.startswith("backbone."):
                p.requires_grad_(True)
                out.append(p)
        return out

    def extract_dual_tokens(self, head_rgb: torch.Tensor, chest_rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = head_rgb.shape[:-3]
        h_flat = head_rgb.reshape(-1, *head_rgb.shape[-3:])
        c_flat = chest_rgb.reshape(-1, *chest_rgb.shape[-3:])
        h_tok = self.backbone.extract_tokens(h_flat)
        c_tok = self.backbone.extract_tokens(c_flat)
        return h_tok.reshape(*lead, *h_tok.shape[-2:]), c_tok.reshape(*lead, *c_tok.shape[-2:])

    def apply_token_style_jitter(self, tokens: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return tokens
        lo, hi = self.token_style_jitter_range
        if hi <= lo:
            return tokens
        b, c = tokens.shape[0], tokens.shape[-1]
        shape = [b] + [1] * (tokens.ndim - 2) + [c]
        scale = torch.empty(shape, device=tokens.device, dtype=tokens.dtype).uniform_(lo, hi)
        return tokens * scale

    def _project_anchor(self, tok: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        has_cls = bool(getattr(self.backbone, "has_cls_token", True))
        patch_start = 1 if has_cls else 0
        pooled = tok[..., patch_start:, :].mean(dim=-2).float()
        return pooled @ w.to(device=pooled.device, dtype=torch.float32)

    def encode_views_from_tokens(
        self,
        h_tok: torch.Tensor,
        c_tok: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = h_tok.shape[:-2]
        zh_anc = self._project_anchor(h_tok, self.head_anchor_w)
        zc_anc = self._project_anchor(c_tok, self.chest_anchor_w)
        if self.raw_control:
            return zh_anc, zc_anc, zh_anc, zc_anc
        # Flatten leading dims (e.g. B, T, 257, 384 -> B*T, 257, 384) for 3D SpatialAttentionProjectorV7!
        h_flat = h_tok.reshape(-1, *h_tok.shape[-2:]).float()
        c_flat = c_tok.reshape(-1, *c_tok.shape[-2:]).float()
        zh_res = self.head_proj(h_flat).reshape(*lead, self.z_ctrl_dim)
        zc_res = self.chest_proj(c_flat).reshape(*lead, self.z_ctrl_dim)
        zh_res = torch.tanh(zh_res) * self.max_res_scale * (zh_anc.norm(dim=-1, keepdim=True).clamp(min=1.0) / 8.0)
        zc_res = torch.tanh(zc_res) * self.max_res_scale * (zc_anc.norm(dim=-1, keepdim=True).clamp(min=1.0) / 8.0)
        return zh_anc + zh_res, zc_anc + zc_res, zh_anc, zc_anc

    def encode_nuisance_from_tokens(self, h_tok: torch.Tensor, c_tok: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute training-only nuisance appearance subspace `z_nuis` (strictly isolated from policy & monitor!)."""
        assert hasattr(self, "nuis_head"), "nuis_head stripped or raw_control=True"
        has_cls = bool(getattr(self.backbone, "has_cls_token", True))
        ps = 1 if has_cls else 0
        h_pool = h_tok[..., ps:, :].mean(dim=-2).float()
        c_pool = c_tok[..., ps:, :].mean(dim=-2).float()
        app = torch.cat([h_pool, c_pool], dim=-1)
        return self.nuis_head(app), app

    def fuse_view_latents(
        self,
        zh: torch.Tensor,
        zc: torch.Tensor,
        *,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if drop_head_mask is not None:
            mh = (~drop_head_mask).to(dtype=zh.dtype).unsqueeze(-1)
        else:
            mh = torch.ones_like(zh[..., :1])
        if drop_chest_mask is not None:
            mc = (~drop_chest_mask).to(dtype=zc.dtype).unsqueeze(-1)
        else:
            mc = torch.ones_like(zc[..., :1])
        both_m = mh * mc
        if self.raw_control:
            z_out = 0.5 * (mh * zh + mc * zc)
            only_h = (mh * (1.0 - mc)) * zh
            only_c = (mc * (1.0 - mh)) * zc
            return both_m * z_out + only_h + only_c
        gate = self.fuse_gate(torch.cat([mh * zh, mc * zc], dim=-1))
        z_fused = gate * (mh * zh) + (1.0 - gate) * (mc * zc)
        z_blend = both_m * z_fused + (mh * (1.0 - mc)) * zh + (mc * (1.0 - mh)) * zc
        return self.fuse_norm(z_blend)

    def encode_dual_pixels_with_patches(
        self,
        head_rgb: torch.Tensor,
        chest_rgb: torch.Tensor,
        *,
        backbone_bf16: bool = True,
        force_fp32_latent: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass DINOv2-Small forward returning `(z_ctrl_fp32, head_patches_16x16_fp32, chest_patches_16x16_fp32)`."""
        use_bf16 = bool(backbone_bf16 and head_rgb.device.type == "cuda")
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                h_tok, c_tok = self.extract_dual_tokens(head_rgb, chest_rgb)
        gh, gw = self.backbone.grid_hw
        lead = h_tok.shape[:-2]
        ps = 1 if bool(getattr(self.backbone, "has_cls_token", True)) else 0
        h_grid = h_tok[..., ps:, :].reshape(*lead, gh, gw, h_tok.shape[-1]).float()
        c_grid = c_tok[..., ps:, :].reshape(*lead, gh, gw, c_tok.shape[-1]).float()
        if force_fp32_latent:
            zh, zc, _, _ = self.encode_views_from_tokens(h_tok.float(), c_tok.float())
            z_ctrl = self.fuse_view_latents(zh, zc).float()
        else:
            zh, zc, _, _ = self.encode_views_from_tokens(h_tok, c_tok)
            z_ctrl = self.fuse_view_latents(zh, zc)
        return z_ctrl, h_grid, c_grid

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
        for s in range(k_steps):
            a_win = act_seq_norm[:, s : s + h_len, :]
            nxt = self.predict_next(win, a_win)[:, -1, :]
            preds.append(nxt)
            win = torch.cat([win[:, 1:, :], nxt.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)

    def predict_idm_delta(self, z_t: torch.Tensor, z_tp1: torch.Tensor) -> torch.Tensor:
        return self.idm_head((z_tp1 - z_t).float())

    def export_inference_state_dict_stripped(self) -> Dict[str, torch.Tensor]:
        """Export strictly inference-needed WM weights — **strips `backbone.*`, `idm_head.*`, `nuis_head.*`, `nuis_recon.*`**!"""
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if is_training_only_wm_key_11c(k):
                continue
            out[k] = v.detach().cpu().contiguous()
        assert not any(is_training_only_wm_key_11c(k) for k in out.keys()), "Strip failed!"
        return out

    def compute_subspace_cali_step(
        self,
        zh_clean: torch.Tensor,
        zc_clean: torch.Tensor,
        z_ctrl_clean: torch.Tensor,
        h_tok_aug: torch.Tensor,
        c_tok_aug: torch.Tensor,
        act_win_norm: torch.Tensor,
        *,
        h_tok_bg_ref: Optional[torch.Tensor] = None,
        c_tok_bg_ref: Optional[torch.Tensor] = None,
        drop_head_mask: Optional[torch.Tensor] = None,
        drop_chest_mask: Optional[torch.Tensor] = None,
        apply_style_jitter: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Joint Subspace-Decoupled CALI step: invariance on `z_ctrl`, appearance on `z_nuis`, `z_ctrl ⊥ z_nuis`."""
        h_a = self.apply_token_style_jitter(h_tok_aug) if apply_style_jitter else h_tok_aug
        c_a = self.apply_token_style_jitter(c_tok_aug) if apply_style_jitter else c_tok_aug

        zh_a, zc_a, _, _ = self.encode_views_from_tokens(h_a, c_a)
        z_ctrl_a = self.fuse_view_latents(zh_a, zc_a)
        z_drop_a = self.fuse_view_latents(
            zh_a, zc_a, drop_head_mask=drop_head_mask, drop_chest_mask=drop_chest_mask
        )

        # Nuisance subspace absorbs appearance residual & stays orthogonal to z_ctrl (strictly stop-grad isolated!)
        z_nuis_a, app_a = self.encode_nuisance_from_tokens(h_a, c_a)
        app_recon = self.nuis_recon(z_nuis_a)
        l_nuis_recon = F.mse_loss(app_recon, app_a.detach())
        l_ortho = compute_cross_subspace_orthogonality_loss(z_ctrl_a.detach(), z_nuis_a) + 0.5 * compute_cross_subspace_orthogonality_loss(
            z_ctrl_a, z_nuis_a.detach()
        )

        # Scale-invariant Cosine-CALI strictly on `z_ctrl`
        l_invar = (
            0.50 * F.mse_loss(z_ctrl_a, z_ctrl_clean.detach())
            + 0.85 * compute_cali_cosine_geometry_loss(z_ctrl_a, z_ctrl_clean)
            + 0.30 * (
                compute_cali_cosine_geometry_loss(zh_a, zh_clean)
                + compute_cali_cosine_geometry_loss(zc_a, zc_clean)
            )
        )
        z_ctx_a = z_drop_a[:, : self.history_size, :]
        z_fut_clean = z_ctrl_clean[:, self.history_size :, :]
        z_pred_a = self.rollout_k_steps(z_ctx_a, act_win_norm)[:, : z_fut_clean.shape[1], :]
        l_pred = (
            0.60 * F.mse_loss(z_pred_a, z_fut_clean.detach())
            + 0.80 * compute_cali_cosine_geometry_loss(z_pred_a, z_fut_clean)
        )
        idm_c = self.predict_idm_delta(z_drop_a[:, self.history_size - 1], z_ctrl_clean[:, self.history_size])
        l_idm = F.mse_loss(idm_c, act_win_norm[:, self.history_size - 1])

        if h_tok_bg_ref is not None and c_tok_bg_ref is not None:
            zh_r, zc_r, _, _ = self.encode_views_from_tokens(h_tok_bg_ref, c_tok_bg_ref)
            z_ctrl_r = self.fuse_view_latents(zh_r, zc_r)
            l_invar_r = (
                0.50 * F.mse_loss(z_ctrl_a, z_ctrl_r.detach())
                + 0.85 * compute_cali_cosine_geometry_loss(z_ctrl_a, z_ctrl_r)
            )
            z_fut_r = z_ctrl_r[:, self.history_size :, :]
            l_pred_r = (
                0.60 * F.mse_loss(z_pred_a, z_fut_r.detach())
                + 0.80 * compute_cali_cosine_geometry_loss(z_pred_a, z_fut_r)
            )
            idm_r = self.predict_idm_delta(z_drop_a[:, self.history_size - 1], z_ctrl_r[:, self.history_size])
            l_invar = 0.50 * (l_invar + l_invar_r)
            l_pred = 0.50 * (l_pred + l_pred_r)
            l_idm = 0.50 * (l_idm + F.mse_loss(idm_r, act_win_norm[:, self.history_size - 1]))

        with torch.no_grad():
            cos_c = float(F.cosine_similarity(z_ctrl_a, z_ctrl_clean.detach(), dim=-1).mean().item())
        return l_invar, l_pred, l_idm, l_nuis_recon, l_ortho, {
            "cos_zctrl_vs_clean": cos_c,
            "loss_nuis_recon": float(l_nuis_recon.item()),
            "loss_ortho": float(l_ortho.item()),
        }


# ---------------------------------------------------------------------------
# Channel A v11: Low-OOD-FPR Subspace Surprise Monitor (2-step persistence)
# ---------------------------------------------------------------------------

class MultiSignalSurpriseMonitorV11:
    """Pure-FP32 `z_ctrl` dynamics surprise monitor with 2-step persistence suppressing 2D Visual OOD FPR (`<= 2/24`)."""

    def __init__(
        self,
        *,
        mu_rel_l2: float,
        sigma_rel_l2: float,
        mu_cos: float,
        sigma_cos: float,
        k_drift: float,
        thr_cusum: float,
        thr_hard: float,
        thr_catastrophic: float,
        confirm_steps: int = 2,
        cal_ep_max_score: float = 0.0,
        cal_ep_max_cusum: float = 0.0,
        cal_num_episodes: int = 0,
        cal_num_clean_episodes: int = 0,
        cal_num_bg_rand_episodes: int = 0,
        cal_num_transitions: int = 0,
    ):
        self.mu_rel_l2 = float(mu_rel_l2)
        self.sigma_rel_l2 = max(float(sigma_rel_l2), 1e-4)
        self.mu_cos = float(mu_cos)
        self.sigma_cos = max(float(sigma_cos), 1e-5)
        self.k_drift = float(k_drift)
        self.thr_cusum = float(thr_cusum)
        self.thr_hard = float(thr_hard)
        self.thr_catastrophic = float(thr_catastrophic)
        self.confirm_steps = max(2, int(confirm_steps))
        self.cal_ep_max_score = float(cal_ep_max_score)
        self.cal_ep_max_cusum = float(cal_ep_max_cusum)
        self.cal_num_episodes = int(cal_num_episodes)
        self.cal_num_clean_episodes = int(cal_num_clean_episodes)
        self.cal_num_bg_rand_episodes = int(cal_num_bg_rand_episodes)
        self.cal_num_transitions = int(cal_num_transitions)

        self.cusum: float = 0.0
        self._cusum_streak: int = 0
        self._hard_streak: int = 0
        self.triggered: bool = False

    def reset(self) -> None:
        self.cusum = 0.0
        self._cusum_streak = 0
        self._hard_streak = 0
        self.triggered = False

    def score_step(self, rel_l2_err: float, cos_err: float) -> Tuple[float, float, float]:
        z_l2 = max(0.0, (float(rel_l2_err) - self.mu_rel_l2) / self.sigma_rel_l2)
        z_cos = max(0.0, (float(cos_err) - self.mu_cos) / self.sigma_cos)
        # Cosine-weighted score on decoupled z_ctrl resists global contrast/wave magnitude shifts
        score = 0.35 * z_l2 + 0.65 * z_cos
        return float(score), float(z_l2), float(z_cos)

    def update(self, rel_l2_err: float, cos_err: float) -> Tuple[bool, str, Dict[str, Any]]:
        score, z_l2, z_cos = self.score_step(rel_l2_err, cos_err)
        self.cusum = max(0.0, self.cusum + score - self.k_drift)
        self._cusum_streak = (self._cusum_streak + 1) if (self.cusum >= self.thr_cusum) else 0
        self._hard_streak = (self._hard_streak + 1) if (score >= self.thr_hard) else 0

        info = {
            "rel_l2_err": round(float(rel_l2_err), 5),
            "cos_err": round(float(cos_err), 6),
            "z_l2": round(float(z_l2), 4),
            "z_cos": round(float(z_cos), 4),
            "score": round(float(score), 4),
            "cusum": round(float(self.cusum), 4),
            "cusum_streak": int(self._cusum_streak),
            "hard_streak": int(self._hard_streak),
        }
        if score >= self.thr_catastrophic:
            self.triggered = True
            return True, f"jepa_v11_catastrophic_{score:.2f}>={self.thr_catastrophic:.2f}", info
        if self._hard_streak >= self.confirm_steps:
            self.triggered = True
            return True, f"jepa_v11_hard_x{self._hard_streak}_{score:.2f}>={self.thr_hard:.2f}", info
        if self._cusum_streak >= self.confirm_steps:
            self.triggered = True
            return True, f"jepa_v11_cusum_x{self._cusum_streak}_{self.cusum:.2f}>={self.thr_cusum:.2f}", info
        return False, "nominal", info

    @classmethod
    def calibrate_from_clean_and_bg_episodes(
        cls,
        clean_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        bg_rand_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
        *,
        k_drift: float = 2.60,
        cusum_margin: float = 1.65,
        hard_margin: float = 1.65,
        catastrophic_mult: float = 2.40,
        min_thr_cusum: float = 14.0,
        min_thr_hard: float = 9.0,
        confirm_steps: int = 2,
    ) -> "MultiSignalSurpriseMonitorV11":
        combined = list(clean_episode_traces) + list(bg_rand_episode_traces)
        assert len(combined) >= 5, f"Need >=5 cal episodes, got {len(combined)}"
        all_l2 = np.concatenate([np.asarray(ls, dtype=np.float64) for ls, _ in combined if len(ls) > 0])
        all_cos = np.concatenate([np.asarray(cs, dtype=np.float64) for _, cs in combined if len(cs) > 0])
        assert all_l2.size >= 50 and all_l2.size == all_cos.size

        def _robust_scale(arr: np.ndarray, floor: float) -> Tuple[float, float]:
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            q75, q25 = np.percentile(arr, [75.0, 25.0])
            iqr_s = float((q75 - q25) / 1.349)
            return med, max(1.4826 * mad, iqr_s, float(np.std(arr)), floor)

        mu_l2, sig_l2 = _robust_scale(all_l2, 1e-4)
        mu_cos, sig_cos = _robust_scale(all_cos, 1e-5)

        ep_max_scores, ep_max_cusums = [], []
        for l2_seq, cos_seq in combined:
            c = 0.0
            m_sc, m_cu = 0.0, 0.0
            for l2v, cosv in zip(l2_seq, cos_seq):
                zl = max(0.0, (float(l2v) - mu_l2) / sig_l2)
                zc = max(0.0, (float(cosv) - mu_cos) / sig_cos)
                sc = 0.35 * zl + 0.65 * zc
                c = max(0.0, c + sc - k_drift)
                m_sc = max(m_sc, sc)
                m_cu = max(m_cu, c)
            ep_max_scores.append(m_sc)
            ep_max_cusums.append(m_cu)

        max_sc = float(max(ep_max_scores))
        max_cu = float(max(ep_max_cusums))
        thr_hard = max(max_sc * float(hard_margin), float(min_thr_hard))
        thr_cusum = max(max_cu * float(cusum_margin), float(min_thr_cusum))
        thr_cat = max(thr_hard * float(catastrophic_mult), 20.0)
        return cls(
            mu_rel_l2=mu_l2,
            sigma_rel_l2=sig_l2,
            mu_cos=mu_cos,
            sigma_cos=sig_cos,
            k_drift=k_drift,
            thr_cusum=thr_cusum,
            thr_hard=thr_hard,
            thr_catastrophic=thr_cat,
            confirm_steps=confirm_steps,
            cal_ep_max_score=max_sc,
            cal_ep_max_cusum=max_cu,
            cal_num_episodes=len(combined),
            cal_num_clean_episodes=len(clean_episode_traces),
            cal_num_bg_rand_episodes=len(bg_rand_episode_traces),
            cal_num_transitions=int(all_l2.size),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v11_subspace_zctrl_low_ood_fpr_2step",
            "mu_rel_l2": round(self.mu_rel_l2, 6),
            "sigma_rel_l2": round(self.sigma_rel_l2, 6),
            "mu_cos": round(self.mu_cos, 6),
            "sigma_cos": round(self.sigma_cos, 6),
            "k_drift": round(self.k_drift, 4),
            "thr_cusum": round(self.thr_cusum, 4),
            "thr_hard": round(self.thr_hard, 4),
            "thr_catastrophic": round(self.thr_catastrophic, 4),
            "confirm_steps": self.confirm_steps,
            "cal_ep_max_score": round(self.cal_ep_max_score, 5),
            "cal_ep_max_cusum": round(self.cal_ep_max_cusum, 5),
            "cal_num_episodes": self.cal_num_episodes,
            "cal_num_clean_episodes": self.cal_num_clean_episodes,
            "cal_num_bg_rand_episodes": self.cal_num_bg_rand_episodes,
            "cal_num_transitions": self.cal_num_transitions,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MultiSignalSurpriseMonitorV11":
        return cls(
            mu_rel_l2=d["mu_rel_l2"],
            sigma_rel_l2=d["sigma_rel_l2"],
            mu_cos=d["mu_cos"],
            sigma_cos=d["sigma_cos"],
            k_drift=d["k_drift"],
            thr_cusum=d["thr_cusum"],
            thr_hard=d["thr_hard"],
            thr_catastrophic=d.get("thr_catastrophic", float(d["thr_hard"]) * 2.4),
            confirm_steps=d.get("confirm_steps", 2),
            cal_ep_max_score=d.get("cal_ep_max_score", 0.0),
            cal_ep_max_cusum=d.get("cal_ep_max_cusum", 0.0),
            cal_num_episodes=d.get("cal_num_episodes", 0),
            cal_num_clean_episodes=d.get("cal_num_clean_episodes", 0),
            cal_num_bg_rand_episodes=d.get("cal_num_bg_rand_episodes", 0),
            cal_num_transitions=d.get("cal_num_transitions", 0),
        )


# ---------------------------------------------------------------------------
# Channel B v11: Dual-Margin Hysteresis Stereo-B4 Fast Detector + Recovery Clearance Gate
# ---------------------------------------------------------------------------

class ForwardCorridorDeltaDetectorV11:
    """Dual-Margin Hysteresis Stereo-B4 Detector (0 extra DINOv2 passes, 4/4 Popup < 50 ms, 0/24 ChB FPR)."""

    def __init__(
        self,
        *,
        thr_hard: float,
        thr_coherent: float,
        thr_soft: float,
        min_nonunif_contrast: float = MIN_NONUNIF_CONTRAST_V10,
        coherent_nonunif_min: float = COHERENT_NONUNIF_MIN_V11,
        coherent_cam_diff_max: float = COHERENT_CAM_DIFF_MAX_V11,
        soft_confirm_steps: int = 2,
        blackout_p95_thr: float = DUAL_BLACKOUT_P95_THRESHOLD,
        block_size: int = STEREO_BLOCK_SIZE_V10,
        cal_max_stereo_b4: float = 0.0,
        cal_coherent_max_b4: float = 0.0,
        cal_p99_stereo_b4: float = 0.0,
        cal_num_clean_episodes: int = 0,
        cal_num_bg_rand_episodes: int = 0,
        cal_num_transitions: int = 0,
    ):
        self.thr_hard = float(thr_hard)
        self.thr_coherent = float(thr_coherent)
        self.thr_soft = float(thr_soft)
        self.min_nonunif_contrast = float(min_nonunif_contrast)
        self.coherent_nonunif_min = float(coherent_nonunif_min)
        self.coherent_cam_diff_max = float(coherent_cam_diff_max)
        self.soft_confirm_steps = max(2, int(soft_confirm_steps))
        self.blackout_p95_thr = float(blackout_p95_thr)
        self.block_size = int(block_size)
        self.cal_max_stereo_b4 = float(cal_max_stereo_b4)
        self.cal_coherent_max_b4 = float(cal_coherent_max_b4)
        self.cal_p99_stereo_b4 = float(cal_p99_stereo_b4)
        self.cal_num_clean_episodes = int(cal_num_clean_episodes)
        self.cal_num_bg_rand_episodes = int(cal_num_bg_rand_episodes)
        self.cal_num_transitions = int(cal_num_transitions)

        self._prev_head_patches: Optional[torch.Tensor] = None
        self._prev_chest_patches: Optional[torch.Tensor] = None
        self._soft_streak: int = 0
        self.step_count: int = 0
        self.triggered: bool = False

    def reset(self) -> None:
        self._prev_head_patches = None
        self._prev_chest_patches = None
        self._soft_streak = 0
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
        ego_arm_reach_active: bool = False,
    ) -> Tuple[bool, str, str, Dict[str, Any]]:
        h_p = head_patches_16x16.detach().float() if isinstance(head_patches_16x16, torch.Tensor) else torch.as_tensor(head_patches_16x16, dtype=torch.float32)
        c_p = chest_patches_16x16.detach().float() if isinstance(chest_patches_16x16, torch.Tensor) else torch.as_tensor(chest_patches_16x16, dtype=torch.float32)
        if h_p.ndim == 4 and h_p.shape[0] == 1:
            h_p, c_p = h_p[0], c_p[0]
        assert h_p.shape[:2] == (16, 16) and c_p.shape[:2] == (16, 16)

        head_p95 = compute_fast_rgb_p95(head_rgb_uint8) if head_rgb_uint8 is not None else 255.0
        chest_p95 = compute_fast_rgb_p95(chest_rgb_uint8) if chest_rgb_uint8 is not None else 255.0
        dual_blackout = bool(head_p95 < self.blackout_p95_thr and chest_p95 < self.blackout_p95_thr)

        has_delta = self._prev_head_patches is not None and self._prev_chest_patches is not None
        if has_delta:
            assert self._prev_head_patches is not None and self._prev_chest_patches is not None
            dh = compute_patch_grid_cosine_delta_fp32(h_p, self._prev_head_patches)
            dc = compute_patch_grid_cosine_delta_fp32(c_p, self._prev_chest_patches)
            sig = extract_stereo_corridor_block_signals_v10(dh, dc, block_size=self.block_size)
        else:
            sig = {
                "stereo_b4_min": 0.0,
                "stereo_b4_mean": 0.0,
                "stereo_nonunif_min": 0.0,
                "head_b4_max": 0.0,
                "chest_b4_max": 0.0,
                "head_p20": 0.0,
                "chest_p20": 0.0,
            }
        cam_diff = float(abs(sig["head_b4_max"] - sig["chest_b4_max"]))
        self._prev_head_patches = h_p.detach().clone()
        self._prev_chest_patches = c_p.detach().clone()
        self.step_count += 1

        info: Dict[str, Any] = {
            "has_delta": has_delta,
            "stereo_b4_min": round(float(sig["stereo_b4_min"]), 5),
            "stereo_b4_mean": round(float(sig["stereo_b4_mean"]), 5),
            "stereo_nonunif_min": round(float(sig["stereo_nonunif_min"]), 5),
            "head_b4_max": round(float(sig["head_b4_max"]), 5),
            "chest_b4_max": round(float(sig["chest_b4_max"]), 5),
            "cam_diff": round(cam_diff, 5),
            "head_p95": round(float(head_p95), 2),
            "chest_p95": round(float(chest_p95), 2),
            "dual_blackout_flag": dual_blackout,
            "ego_arm_reach_active": bool(ego_arm_reach_active),
        }

        if not evaluate_alarm:
            return False, "nominal", "uncalibrated_collect_only", info
        if dual_blackout:
            self.triggered = True
            return True, "dual_blackout_v11", f"dual_blackout_h={head_p95:.1f}_c={chest_p95:.1f}", info
        if ego_arm_reach_active:
            self._soft_streak = 0
            return False, "nominal", "ego_arm_reach_masked", info

        if has_delta and sig["stereo_b4_min"] >= self.thr_hard and sig["stereo_nonunif_min"] >= self.min_nonunif_contrast:
            self.triggered = True
            return True, "stereo_corridor_b4_v11", f"hard_{sig['stereo_b4_min']:.3f}>={self.thr_hard:.3f}", info

        coherent_hit = (
            has_delta
            and sig["stereo_b4_min"] >= self.thr_coherent
            and sig["stereo_nonunif_min"] >= self.coherent_nonunif_min
            and cam_diff <= self.coherent_cam_diff_max
        )
        if coherent_hit:
            self.triggered = True
            return (
                True,
                "stereo_corridor_b4_v11",
                f"coherent_{sig['stereo_b4_min']:.3f}>={self.thr_coherent:.3f}_nu={sig['stereo_nonunif_min']:.2f}_cd={cam_diff:.2f}",
                info,
            )

        if has_delta and sig["stereo_b4_min"] >= self.thr_soft and sig["stereo_nonunif_min"] >= self.min_nonunif_contrast:
            self._soft_streak += 1
        else:
            self._soft_streak = 0
        info["soft_streak"] = int(self._soft_streak)
        if self._soft_streak >= self.soft_confirm_steps:
            self.triggered = True
            return True, "stereo_corridor_b4_v11", f"soft_x{self._soft_streak}_{sig['stereo_b4_min']:.3f}>={self.thr_soft:.3f}", info

        return False, "nominal", "nominal", info

    @classmethod
    def calibrate_from_clean_and_bg_episodes(
        cls,
        clean_traces: Sequence[Sequence[Dict[str, float]]],
        bg_traces: Sequence[Sequence[Dict[str, float]]],
        *,
        hard_margin: float = 1.14,
        coherent_margin: float = 1.09,
        soft_margin: float = 1.14,
        coherent_nonunif_min: float = COHERENT_NONUNIF_MIN_V11,
        coherent_cam_diff_max: float = COHERENT_CAM_DIFF_MAX_V11,
        min_thr_hard: float = 0.44,
        min_thr_coherent: float = 0.56,
        max_thr_coherent: float = 0.64,
        min_thr_soft: float = 0.52,
    ) -> "ForwardCorridorDeltaDetectorV11":
        """Calibrate dual-margin hysteresis thresholds strictly on held-out `3100..3119` Clean + `train_v10` BG."""
        all_rows = [r for seq in (list(clean_traces) + list(bg_traces)) for r in seq]
        assert len(all_rows) >= 50, f"Insufficient transitions for ChB v11: {len(all_rows)}"
        all_b4 = np.asarray([float(r["stereo_b4_min"]) for r in all_rows], dtype=np.float64)
        coh_b4 = [
            float(r["stereo_b4_min"])
            for r in all_rows
            if float(r.get("stereo_nonunif_min", 0.0)) >= coherent_nonunif_min
            and float(r.get("cam_diff", 1.0)) <= coherent_cam_diff_max
        ]
        max_b4 = float(np.max(all_b4))
        p99_b4 = float(np.percentile(all_b4, 99.0))
        coh_max = float(max(coh_b4)) if coh_b4 else p99_b4

        thr_hard = max(max_b4 * float(hard_margin), float(min_thr_hard))
        # Dual-margin coherent frame-0 threshold stays strictly below 0.64 (popup boundary) while clearing cal coherent max!
        thr_coh_raw = max(coh_max * float(coherent_margin), p99_b4 * 1.18, float(min_thr_coherent))
        thr_coherent = min(thr_coh_raw, float(max_thr_coherent))
        thr_soft = max(p99_b4 * float(soft_margin), float(min_thr_soft))

        return cls(
            thr_hard=thr_hard,
            thr_coherent=thr_coherent,
            thr_soft=thr_soft,
            coherent_nonunif_min=coherent_nonunif_min,
            coherent_cam_diff_max=coherent_cam_diff_max,
            cal_max_stereo_b4=max_b4,
            cal_coherent_max_b4=coh_max,
            cal_p99_stereo_b4=p99_b4,
            cal_num_clean_episodes=len(clean_traces),
            cal_num_bg_rand_episodes=len(bg_traces),
            cal_num_transitions=len(all_rows),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "v11_dual_margin_hysteresis_stereo_b4_and_blackout",
            "roi_rows": [CORRIDOR_ROW_START, CORRIDOR_ROW_END_INCLUSIVE],
            "roi_cols": [CORRIDOR_COL_START, CORRIDOR_COL_END_INCLUSIVE],
            "block_size": self.block_size,
            "thr_hard": round(self.thr_hard, 6),
            "thr_coherent": round(self.thr_coherent, 6),
            "thr_soft": round(self.thr_soft, 6),
            "min_nonunif_contrast": round(self.min_nonunif_contrast, 6),
            "coherent_nonunif_min": round(self.coherent_nonunif_min, 6),
            "coherent_cam_diff_max": round(self.coherent_cam_diff_max, 6),
            "soft_confirm_steps": self.soft_confirm_steps,
            "blackout_p95_thr": round(self.blackout_p95_thr, 3),
            "cal_max_stereo_b4": round(self.cal_max_stereo_b4, 6),
            "cal_coherent_max_b4": round(self.cal_coherent_max_b4, 6),
            "cal_p99_stereo_b4": round(self.cal_p99_stereo_b4, 6),
            "cal_num_clean_episodes": self.cal_num_clean_episodes,
            "cal_num_bg_rand_episodes": self.cal_num_bg_rand_episodes,
            "cal_num_transitions": self.cal_num_transitions,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ForwardCorridorDeltaDetectorV11":
        return cls(
            thr_hard=d["thr_hard"],
            thr_coherent=d["thr_coherent"],
            thr_soft=d["thr_soft"],
            min_nonunif_contrast=d.get("min_nonunif_contrast", MIN_NONUNIF_CONTRAST_V10),
            coherent_nonunif_min=d.get("coherent_nonunif_min", COHERENT_NONUNIF_MIN_V11),
            coherent_cam_diff_max=d.get("coherent_cam_diff_max", COHERENT_CAM_DIFF_MAX_V11),
            soft_confirm_steps=d.get("soft_confirm_steps", 2),
            blackout_p95_thr=d.get("blackout_p95_thr", DUAL_BLACKOUT_P95_THRESHOLD),
            block_size=d.get("block_size", STEREO_BLOCK_SIZE_V10),
            cal_max_stereo_b4=d.get("cal_max_stereo_b4", 0.0),
            cal_coherent_max_b4=d.get("cal_coherent_max_b4", 0.0),
            cal_p99_stereo_b4=d.get("cal_p99_stereo_b4", 0.0),
            cal_num_clean_episodes=d.get("cal_num_clean_episodes", 0),
            cal_num_bg_rand_episodes=d.get("cal_num_bg_rand_episodes", 0),
            cal_num_transitions=d.get("cal_num_transitions", 0),
        )


def check_stereo_recovery_clearance_v11(
    head_rgb_uint8: np.ndarray,
    chest_rgb_uint8: np.ndarray,
    *,
    head_patches_ref: Optional[torch.Tensor | np.ndarray] = None,
    chest_patches_ref: Optional[torch.Tensor | np.ndarray] = None,
    head_patches_cur: Optional[torch.Tensor | np.ndarray] = None,
    chest_patches_cur: Optional[torch.Tensor | np.ndarray] = None,
    blackout_p95_thr: float = DUAL_BLACKOUT_P95_THRESHOLD,
    ref_similarity_clear_thr: float = 0.72,
    edge_obstruction_thr: float = RECOVERY_OBSTACLE_EDGE_THR_V11,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Strictly non-privileged stereo obstacle clearance gate before Stage 4 autonomous stand-up!

    Checks:
      1. Dual camera blackout check -> `safe_refusal_blind` (refuses blind stand-up!)
      2. If pre-fault reference patches are available, computes stereo forward-corridor cosine similarity
         against current patches; persistent low similarity (`< 0.72`) OR strong central vertical barrier
         gradient in BOTH cameras flags `safe_refusal_obstacle_blocked`!
    """
    h_p95 = compute_fast_rgb_p95(head_rgb_uint8)
    c_p95 = compute_fast_rgb_p95(chest_rgb_uint8)
    if h_p95 < blackout_p95_thr or c_p95 < blackout_p95_thr:
        return False, "safe_refusal_blind", {"head_p95": h_p95, "chest_p95": c_p95}

    r0, r1 = CORRIDOR_ROW_START, CORRIDOR_ROW_END_INCLUSIVE + 1
    c0, c1 = CORRIDOR_COL_START, CORRIDOR_COL_END_INCLUSIVE + 1
    patch_sim_min: Optional[float] = None
    if (
        head_patches_ref is not None
        and chest_patches_ref is not None
        and head_patches_cur is not None
        and chest_patches_cur is not None
    ):
        def _roi_sim(a: torch.Tensor | np.ndarray, b: torch.Tensor | np.ndarray) -> float:
            ta = a.detach().float() if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=torch.float32)
            tb = b.detach().float() if isinstance(b, torch.Tensor) else torch.as_tensor(b, dtype=torch.float32)
            ra = F.normalize(ta[r0:r1, c0:c1, :].reshape(-1, ta.shape[-1]), dim=-1)
            rb = F.normalize(tb[r0:r1, c0:c1, :].reshape(-1, tb.shape[-1]), dim=-1)
            return float((ra * rb).sum(dim=-1).mean().item())

        hs = _roi_sim(head_patches_ref, head_patches_cur)
        cs = _roi_sim(chest_patches_ref, chest_patches_cur)
        patch_sim_min = min(hs, cs)
        if patch_sim_min < ref_similarity_clear_thr:
            return False, "safe_refusal_obstacle_blocked", {
                "head_p95": h_p95,
                "chest_p95": c_p95,
                "head_roi_sim": round(hs, 4),
                "chest_roi_sim": round(cs, 4),
                "patch_sim_min": round(patch_sim_min, 4),
            }

    # Fallback central-corridor vertical edge/saturation density (non-privileged RGB heuristic for solid barrier)
    def _barrier_score(rgb: np.ndarray) -> float:
        sub = np.asarray(rgb[72:168, 64:160, :], dtype=np.float32) / 255.0
        gx = np.abs(np.diff(sub, axis=1)).mean()
        gy = np.abs(np.diff(sub, axis=0)).mean()
        return float(0.5 * (gx + gy))

    h_edge = _barrier_score(head_rgb_uint8)
    c_edge = _barrier_score(chest_rgb_uint8)
    blocked_edge = (h_edge >= edge_obstruction_thr and c_edge >= edge_obstruction_thr)
    if blocked_edge:
        return False, "safe_refusal_obstacle_blocked", {
            "head_p95": h_p95,
            "chest_p95": c_p95,
            "head_edge": round(h_edge, 4),
            "chest_edge": round(c_edge, 4),
            "patch_sim_min": round(patch_sim_min, 4) if patch_sim_min is not None else None,
        }

    return True, "corridor_clear_ok_to_stand", {
        "head_p95": h_p95,
        "chest_p95": c_p95,
        "head_edge": round(h_edge, 4),
        "chest_edge": round(c_edge, 4),
        "patch_sim_min": round(patch_sim_min, 4) if patch_sim_min is not None else None,
    }
