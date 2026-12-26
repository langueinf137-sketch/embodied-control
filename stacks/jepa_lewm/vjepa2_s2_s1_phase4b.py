#!/usr/bin/env python3
"""Phase 4B: Real MIT V-JEPA 2-AC (1.32B) System 2 -> System 1 (22M DINOv2) Distillation & Async Dual-Rate Hierarchy on PickCube-v1.

Strictly enforces the Phase 4 Global Contract (#248):
  - Commercial-safe MIT/Apache-2.0 only (`facebookresearch/vjepa2@204698b4` MIT `vjepa2-ac-vitg.pt` SHA `0b5e3c4b...`,
    `facebook/dinov2-small` Apache-2.0 SHA `ae1e99fc...`, `lucas-maes/le-wm@8edfeb33` MIT, ManiSkill 3 `PickCube-v1`).
  - Zero privileged coordinates & zero oracle goal image fed to ANY policy or planner:
    main arms consume ONLY `base_camera (224x224)` RGB + pure `16D` proprio `[qpos(9), tcp_pose(7)]`.
  - 100% clean unaugmented training (seeds `3000..3499`); zero-shot blind evaluation on untouched seeds `8000..8047` (n=48)
    across THREE shared deterministic domains imported from `phase4_eval_contract.py`:
      (1) Clean ID, (2) Shared Visual OOD (`visual_ood.py`), (3) Shared Partial Occlusion (~18% deterministic mask).
  - Hard-freezes BOTH the 1.01B V-JEPA 2 ViT-g encoder AND the 22M DINOv2-Small encoder (bit-exact SHA-256 asserted before/after).
  - Evaluates:
      * 4B-1: Zero-Shot Meta DROID 305M Predictor on 3D PickCube forks (camera_extrinsic vs world_frame, all & grasp-contact),
              9D 3D physical probes (`cube_xyz` incl. true non-degenerate `cube_z`, `tcp_xyz`, `goal_xyz`) across all 3 domains,
              and `V-JEPA2-S2-PickCube` (9.91M 9-Bug multi-step adapter with `RESUME=auto` verification).
      * 4B-2: Clean 4-arm factorial evaluation on blind `8000..8047` (n=48) x 3 domains (18 paired tests, ZERO omissions):
              (1) `S1-Standalone`   : 22M DINOv2-Small JEPA-v4 + Equal-SNR Flow (fast ~25 ms/step)
              (2) `S1-Distilled-v4` : Mechanism 4B-1 offline S2->S1 relational+dynamics distilled 22M DINOv2 + Flow (0 test-time S2 cost)
              (3) `S2-Guided-S1`    : Mechanism 4B-2 async dual-rate S1 actor + slow 1.32B V-JEPA2-S2 + calibrated V_S2 progress critic
              (4) `S2-Standalone`   : 1.32B V-JEPA2-S2 directly driving Equal-SNR Flow (slow ~94 ms/step)
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from scipy.stats import binomtest, fisher_exact, ttest_rel, wilcoxon
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Read-only imports from synced workspace, isolated pydeps (timm), & upstream MIT repos
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
STACK_DIR = Path(__file__).resolve().parent
if STACK_DIR.is_dir() and str(STACK_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_DIR))
PYDEPS_DIR = Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps")
if PYDEPS_DIR.is_dir() and str(PYDEPS_DIR) not in sys.path:
    sys.path.insert(0, str(PYDEPS_DIR))
LEWM_DIR = Path("/scratch/embodied/repos/le-wm")
if LEWM_DIR.is_dir() and str(LEWM_DIR) not in sys.path:
    sys.path.insert(0, str(LEWM_DIR))
VJEPA2_DIR = Path("/scratch/embodied/repos/vjepa2")
if VJEPA2_DIR.is_dir() and str(VJEPA2_DIR) not in sys.path:
    sys.path.insert(0, str(VJEPA2_DIR))

from exp_b_worldmodel_eval import (  # noqa: E402
    abs_chunk_to_step_rel_norm,
    paired_binary_and_continuous_stats,
)
from flow_in_jepa_latent import (  # noqa: E402
    SinusoidalTimeEmb,
    denorm_q01_q99_torch,
    sha256_file,
)


def norm_q01_q99_torch(x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    return 2.0 * (x - q01) / (q99 - q01) - 1.0
from lewm_model import compute_latent_health_metrics, get_lewm_git_sha, ridge_probe_r2  # noqa: E402
from maniskill_fork_jepa import (  # noqa: E402
    ActionStandardScaler,
    compute_fork_diff_loss,
    compute_relative_actions,
    exact_paired_binary_stats,
)
from module import ARPredictor, Embedder, SIGReg  # noqa: E402
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    SpatialAttentionProjector,
    module_state_checksum,
)
from visual_ood import apply_visual_ood  # noqa: E402
from vjepa2_ac_phase3b import (  # noqa: E402
    BACKBONE_MODE_REAL_MIT,
    DemoWindowGridDataset,
    ForkGridDataset,
    VJEPA2AdaptedWorldModel,
    assert_cuda_le_128,
    droid_pose_diff_7d,
    encode_images_vjepa2,
    encode_single_rgb_vjepa2,
    encoder_bf16_checksum,
    evaluate_zeroshot_droid_predictor_on_forks,
    load_real_vjepa2_ac,
    ms3_tcp_to_droid_pose7,
    save_adapter_checkpoint,
    set_all_seeds,
    train_vjepa2_adapted_v3,
)

# ---------------------------------------------------------------------------
# Phase 4 Shared Eval Contract Dynamic Loader (100% aligned with Phase 4A)
# ---------------------------------------------------------------------------

FOUR_ARMS = ("s1_standalone", "s1_distilled_v4", "s2_guided_s1", "s2_standalone")
THREE_DOMAINS = ("clean_id", "visual_ood", "partial_occlusion")


def load_phase4_contract(allow_fallback_for_unit_test: bool = False) -> Any:
    """Import shared `phase4_eval_contract` authored in Step 4A-0; strict fail-closed in real runs."""
    try:
        import phase4_eval_contract as p4c  # type: ignore
        return p4c
    except ImportError:
        if not allow_fallback_for_unit_test:
            raise ImportError(
                "Missing shared stacks/jepa_lewm/phase4_eval_contract.py! "
                "Wait for Step 4A-0 contract sync before running real Phase 4B GPU experiments."
            )
        return None


def apply_domain_transform(
    rgb_uint8: np.ndarray,
    domain: str,
    ep_seed: int,
    step_idx: int,
    contract_mod: Any = None,
) -> np.ndarray:
    """Apply shared deterministic Phase 4 domain transform (`clean_id` | `visual_ood` | `partial_occlusion`)."""
    if domain == "clean_id":
        return rgb_uint8.copy()
    if contract_mod is not None:
        if hasattr(contract_mod, "apply_domain_perturbation"):
            return contract_mod.apply_domain_perturbation(
                rgb_uint8, domain=domain, ep_seed=ep_seed, step_idx=step_idx, camera="base_camera"
            )
        if hasattr(contract_mod, "apply_eval_domain"):
            return contract_mod.apply_eval_domain(rgb_uint8, domain=domain, ep_seed=ep_seed, step_idx=step_idx)
        if domain == "visual_ood":
            return apply_visual_ood(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
        if domain == "partial_occlusion":
            for fn_name in ("apply_partial_occlusion", "apply_shared_occlusion", "apply_occlusion"):
                if hasattr(contract_mod, fn_name):
                    return getattr(contract_mod, fn_name)(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
    if domain == "visual_ood":
        return apply_visual_ood(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
    if domain == "partial_occlusion":
        # Deterministic ~18% occlusion fallback ONLY for offline unit testing prior to contract sync
        out = rgb_uint8.copy()
        H, W, _ = out.shape
        rng = np.random.default_rng((ep_seed * 10007 + step_idx * 31) & 0xFFFFFFFF)
        occ_h = int(round(H * 0.42))
        occ_w = int(round(W * 0.43))
        y0 = int(rng.integers(int(H * 0.12), max(int(H * 0.13), H - occ_h - int(H * 0.08))))
        x0 = int(rng.integers(int(W * 0.12), max(int(W * 0.13), W - occ_w - int(W * 0.08))))
        out[y0 : y0 + occ_h, x0 : x0 + occ_w] = 48
        return out
    raise ValueError(f"Unsupported Phase 4 domain: {domain}")


# ---------------------------------------------------------------------------
# True 3D Non-Degenerate Physical Probes (Clean-fit -> Clean / OOD / Occlusion)
# ---------------------------------------------------------------------------

def evaluate_3d_physical_probes(
    z_clean: np.ndarray,
    z_ood: np.ndarray,
    z_occ: np.ndarray,
    phys_9d: np.ndarray,  # [cube_x, cube_y, cube_z, tcp_x, tcp_y, tcp_z, goal_x, goal_y, goal_z]
    tr_end: int,
) -> Dict[str, Any]:
    """Fit Ridge probes strictly on Clean train split (0..tr_end), evaluate on Clean ID, Visual OOD & Partial Occlusion."""
    va = slice(tr_end, len(phys_9d))
    z_tr = z_clean[:tr_end].astype(np.float32)
    z_va = {"clean_id": z_clean[va].astype(np.float32), "visual_ood": z_ood[va].astype(np.float32), "partial_occlusion": z_occ[va].astype(np.float32)}

    groups = {
        "9d_full_3d": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "6d_cube_tcp_3d": [0, 1, 2, 3, 4, 5],
        "3d_cube_xyz": [0, 1, 2],
        "1d_cube_z": [2],
        "3d_tcp_xyz": [3, 4, 5],
        "3d_goal_xyz": [6, 7, 8],
    }
    out: Dict[str, Any] = {}
    for gname, cols in groups.items():
        y_tr = phys_9d[:tr_end, cols]
        y_va = phys_9d[va, cols]
        out[gname] = {}
        for dom in THREE_DOMAINS:
            out[gname][dom] = ridge_probe_r2(z_tr, y_tr, z_va[dom], y_va)

    zc_t = torch.from_numpy(z_va["clean_id"])
    out["clean_ood_cosine"] = round(float(F.cosine_similarity(zc_t, torch.from_numpy(z_va["visual_ood"]), dim=-1).mean().item()), 4)
    out["clean_occ_cosine"] = round(float(F.cosine_similarity(zc_t, torch.from_numpy(z_va["partial_occlusion"]), dim=-1).mean().item()), 4)
    return out


# ---------------------------------------------------------------------------
# Mechanism 4B-1: S1 (22M Frozen DINOv2-Small) Standalone & S2->S1 Distilled WM
# ---------------------------------------------------------------------------

class S1DINOv2WorldModel(nn.Module):
    """22M Frozen DINOv2-Small + SpatialAttentionProjector + 9-Bug le-wm ARPredictor (+ optional training-only S2 aligner)."""

    def __init__(
        self,
        token_dim: int = 384,
        grid_hw: Tuple[int, int] = (16, 16),
        has_cls_token: bool = True,
        embed_dim: int = 192,
        action_dim: int = 8,
        history_size: int = 3,
        use_s2_distill_head: bool = False,
        s2_dim: int = 192,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.projector = SpatialAttentionProjector(
            token_dim=token_dim,
            grid_hw=grid_hw,
            has_cls_token=has_cls_token,
            embed_dim=embed_dim,
            depth=2,
            heads=6,
            dropout=0.10,
        )
        self.action_encoder = Embedder(
            input_dim=action_dim,
            smoothed_dim=max(10, action_dim),
            emb_dim=embed_dim,
            mlp_scale=4,
        )
        self.predictor = ARPredictor(
            num_frames=history_size,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            depth=6,
            heads=12,
            mlp_dim=1024,
            dim_head=64,
            dropout=0.1,
            emb_dropout=0.0,
        )
        self.pred_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )
        self.idm_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )
        # Training-only alignment head dropped at inference -> exact 0 test-time overhead
        self.s2_align_head = (
            nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, s2_dim))
            if use_s2_distill_head
            else None
        )

    def encode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (..., N_tok, C_tok) -> (..., embed_dim)."""
        orig = tokens.shape[:-2]
        N_tok, C_tok = tokens.shape[-2], tokens.shape[-1]
        z = self.projector(tokens.reshape(-1, N_tok, C_tok).float())
        return z.reshape(*orig, self.embed_dim)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        B, T, D = emb.shape
        p = self.predictor(emb, act_emb)
        return self.pred_proj(p.reshape(B * T, D)).reshape(B, T, D)

    def inference_param_count(self) -> int:
        return int(sum(p.numel() for n, p in self.named_parameters() if not n.startswith("s2_align_head.")))


def compute_s2_to_s1_distill_losses(
    z_s1: torch.Tensor,            # (B, T, D)
    pred_s1_steps: List[torch.Tensor],  # list of K tensors (B, 1, D)
    z_s2_teacher: torch.Tensor,    # (B, T, D_s2) detached teacher
    s2_align_head: nn.Module,
    history_size: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Basis-invariant relational cosine Gram distillation + aligned multi-step dynamics displacement distillation."""
    t_s2 = z_s2_teacher.detach().float()
    # 1. Relational Geometry Distillation (batch pairwise cosine Gram matrix across flattened (B*T) states)
    flat_s1 = F.normalize(z_s1.float().reshape(-1, z_s1.shape[-1]), dim=-1, eps=1e-6)
    flat_s2 = F.normalize(t_s2.reshape(-1, t_s2.shape[-1]), dim=-1, eps=1e-6)
    gram_s1 = flat_s1 @ flat_s1.T
    gram_s2 = flat_s2 @ flat_s2.T
    l_rel = (gram_s1 - gram_s2).pow(2).mean()

    # 2. Linear-probe-aligned feature + multi-step dynamics displacement alignment (k = 1..K)
    aligned_s1 = s2_align_head(z_s1.float())
    l_feat = (aligned_s1 - t_s2).pow(2).mean()

    z0_s1_al = aligned_s1[:, history_size - 1]  # anchor state at end of context
    z0_s2 = t_s2[:, history_size - 1]
    dyn_terms = []
    for k, pk in enumerate(pred_s1_steps):
        pk_al = s2_align_head(pk[:, 0].float())
        tgt_k = t_s2[:, history_size + k]
        delta_pred = pk_al - z0_s1_al
        delta_tgt = tgt_k - z0_s2
        mse_d = (delta_pred - delta_tgt).pow(2).mean()
        cos_d = (1.0 - F.cosine_similarity(delta_pred, delta_tgt, dim=-1, eps=1e-6)).mean()
        dyn_terms.append(mse_d + 0.25 * cos_d)
    l_dyn = torch.stack(dyn_terms).mean() if dyn_terms else torch.tensor(0.0, device=z_s1.device)
    total_distill = 1.0 * l_rel + 0.35 * l_feat + 0.50 * l_dyn
    return total_distill, l_rel.detach(), l_dyn.detach()


class S1DemoWindowDataset(Dataset):
    def __init__(
        self,
        dino_tokens: np.ndarray,
        rel_act_norm: np.ndarray,
        ep_starts: np.ndarray,
        ep_lengths: np.ndarray,
        ep_indices: range,
        win_len: int,
        s2_teacher_z: Optional[np.ndarray] = None,
    ):
        self.tokens = dino_tokens
        self.act = rel_act_norm
        self.s2_z = s2_teacher_z
        self.samples: List[Tuple[int, int]] = []
        for ep in ep_indices:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            if L >= win_len:
                for off in range(L - win_len + 1):
                    self.samples.append((s0 + off, win_len))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, w = self.samples[idx]
        tok = torch.from_numpy(self.tokens[s : s + w])
        act = torch.from_numpy(self.act[s : s + w])
        if self.s2_z is not None:
            tz = torch.from_numpy(self.s2_z[s : s + w])
        else:
            tz = torch.empty((0,), dtype=torch.float32)
        return tok, act, tz


class S1ForkDataset(Dataset):
    def __init__(
        self,
        ctx_tok: np.ndarray,
        f1_tok: np.ndarray,
        f2_tok: np.ndarray,
        ctx_a: np.ndarray,
        a1: np.ndarray,
        a2: np.ndarray,
        indices: np.ndarray,
        s2_f_ctx: Optional[np.ndarray] = None,
        s2_f1: Optional[np.ndarray] = None,
        s2_f2: Optional[np.ndarray] = None,
    ):
        self.ctx_tok = ctx_tok[indices]
        self.f1_tok = f1_tok[indices]
        self.f2_tok = f2_tok[indices]
        self.ctx_a = ctx_a[indices]
        self.a1 = a1[indices]
        self.a2 = a2[indices]
        self.has_s2 = s2_f_ctx is not None
        if self.has_s2:
            assert s2_f1 is not None and s2_f2 is not None
            self.s2_ctx = s2_f_ctx[indices]
            self.s2_f1 = s2_f1[indices]
            self.s2_f2 = s2_f2[indices]

    def __len__(self) -> int:
        return len(self.a1)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        out = {
            "ctx_tok": torch.from_numpy(self.ctx_tok[idx]),
            "f1_tok": torch.from_numpy(self.f1_tok[idx]),
            "f2_tok": torch.from_numpy(self.f2_tok[idx]),
            "ctx_a": torch.from_numpy(self.ctx_a[idx]),
            "a1": torch.from_numpy(self.a1[idx]),
            "a2": torch.from_numpy(self.a2[idx]),
        }
        if self.has_s2:
            out["s2_ctx"] = torch.from_numpy(self.s2_ctx[idx])
            out["s2_f1"] = torch.from_numpy(self.s2_f1[idx])
            out["s2_f2"] = torch.from_numpy(self.s2_f2[idx])
        return out


def train_s1_world_model(
    model: S1DINOv2WorldModel,
    demo_ds: S1DemoWindowDataset,
    fork_ds: S1ForkDataset,
    out_ckpt: Path,
    epochs: int,
    device: torch.device,
    lambda_distill: float = 0.0,
    lr: float = 3e-4,
    alpha_fork: float = 0.25,
    fork_cos_weight: float = 0.15,
    idm_weight: float = 0.50,
    sigreg_weight: float = 0.04,
    history_size: int = 3,
    rollout_steps: int = 4,
    seed: int = 9401,
    tag: str = "s1_standalone",
) -> Dict[str, Any]:
    """Train 22M DINOv2-Small S1 adapter with identical 9-Bug objective (lambda_distill=0 vs >0)."""
    set_all_seeds(seed)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    demo_loader = DataLoader(demo_ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0)
    fork_loader = DataLoader(fork_ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)

    t0 = time.perf_counter()
    hist: List[Dict[str, float]] = []
    amp_ok = device.type == "cuda"

    for ep in range(1, epochs + 1):
        model.train()
        f_iter = iter(fork_loader)
        ep_tot, ep_bptt, ep_fdiff, ep_idm, ep_sig, ep_dist = [], [], [], [], [], []
        for d_tok, d_a, d_s2 in demo_loader:
            try:
                fb = next(f_iter)
            except StopIteration:
                f_iter = iter(fork_loader)
                fb = next(f_iter)

            d_tok = d_tok.to(device, non_blocking=True).float()
            d_a = d_a.to(device, non_blocking=True).float()
            f_ctx_tok = fb["ctx_tok"].to(device, non_blocking=True).float()
            f_z1_tok = fb["f1_tok"].to(device, non_blocking=True).float()
            f_z2_tok = fb["f2_tok"].to(device, non_blocking=True).float()
            f_ctx_a = fb["ctx_a"].to(device, non_blocking=True).float()
            f_a1 = fb["a1"].to(device, non_blocking=True).float()
            f_a2 = fb["a2"].to(device, non_blocking=True).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                d_emb = model.encode_tokens(d_tok)  # (B, H+K, 192)
                d_aemb = model.action_encoder(d_a)
                roll = d_emb[:, :history_size]
                bptt_losses = []
                pred_steps: List[torch.Tensor] = []
                for k in range(rollout_steps):
                    ctx_e = roll[:, -history_size:]
                    ctx_a = d_aemb[:, k : k + history_size]
                    pred_next = model.predict(ctx_e, ctx_a)[:, -1:]
                    pred_steps.append(pred_next)
                    tgt_next = d_emb[:, history_size + k : history_size + k + 1].detach()
                    bptt_losses.append((pred_next.float() - tgt_next.float()).pow(2).mean())
                    roll = torch.cat([roll, pred_next], dim=1)
                bptt_loss = torch.stack(bptt_losses).mean()

                d_idm_pred = model.idm_head(torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1))
                idm_demo = (d_idm_pred - d_a[:, :-1].float()).pow(2).mean()

                all_ftok = torch.cat([f_ctx_tok, f_z1_tok.unsqueeze(1), f_z2_tok.unsqueeze(1)], dim=1)
                f_emb = model.encode_tokens(all_ftok)
                f_ctx = f_emb[:, :history_size]
                z1, z2 = f_emb[:, history_size], f_emb[:, history_size + 1]
                seq_a1 = torch.cat([f_ctx_a, f_a1.unsqueeze(1)], dim=1)
                seq_a2 = torch.cat([f_ctx_a, f_a2.unsqueeze(1)], dim=1)
                p1_last = model.predict(f_ctx, model.action_encoder(seq_a1))[:, -1]
                p2_last = model.predict(f_ctx, model.action_encoder(seq_a2))[:, -1]

                aux_pred = 0.5 * (
                    (p1_last.float() - z1.float().detach()).pow(2).mean()
                    + (p2_last.float() - z2.float().detach()).pow(2).mean()
                )
                fork_diff_l, _, _ = compute_fork_diff_loss(p1_last, p2_last, z1, z2, cos_weight=fork_cos_weight)
                idm_f1 = model.idm_head(torch.cat([f_ctx[:, -1].float(), z1.float()], dim=-1))
                idm_f2 = model.idm_head(torch.cat([f_ctx[:, -1].float(), z2.float()], dim=-1))
                idm_fork = 0.5 * ((idm_f1 - f_a1).pow(2).mean() + (idm_f2 - f_a2).pow(2).mean())
                idm_loss = 0.5 * (idm_demo + idm_fork)

            demo_sig = sigreg(d_emb.float().transpose(0, 1))
            aux_sig = sigreg(torch.cat([z1.float(), z2.float()], dim=0).unsqueeze(0))
            sig_loss = 0.5 * (demo_sig + aux_sig)

            distill_loss = torch.tensor(0.0, device=device)
            if lambda_distill > 0.0 and model.s2_align_head is not None and d_s2.numel() > 0:
                d_s2_dev = d_s2.to(device, non_blocking=True).float()
                l_d_demo, _, _ = compute_s2_to_s1_distill_losses(d_emb, pred_steps, d_s2_dev, model.s2_align_head, history_size)
                # Also align counterfactual fork delta geometry (z1-z2) to teacher S2 fork delta!
                if "s2_f1" in fb:
                    s2_f1 = fb["s2_f1"].to(device, non_blocking=True).float().detach()
                    s2_f2 = fb["s2_f2"].to(device, non_blocking=True).float().detach()
                    s1_df_al = model.s2_align_head(z1.float()) - model.s2_align_head(z2.float())
                    s2_df = s2_f1 - s2_f2
                    l_d_fork = (s1_df_al - s2_df).pow(2).mean() + 0.25 * (
                        1.0 - F.cosine_similarity(s1_df_al, s2_df, dim=-1, eps=1e-6)
                    ).mean()
                    distill_loss = l_d_demo + 0.35 * l_d_fork
                else:
                    distill_loss = l_d_demo

            total = (
                bptt_loss
                + 0.5 * aux_pred
                + alpha_fork * fork_diff_l
                + idm_weight * idm_loss
                + sigreg_weight * sig_loss
                + lambda_distill * distill_loss
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_tot.append(float(total.item()))
            ep_bptt.append(float(bptt_loss.item()))
            ep_fdiff.append(float(fork_diff_l.item()))
            ep_idm.append(float(idm_loss.item()))
            ep_sig.append(float(sig_loss.item()))
            ep_dist.append(float(distill_loss.item()))

        sched.step()
        row = {
            "epoch": ep,
            "total_loss": round(float(np.mean(ep_tot)), 5),
            "bptt_loss": round(float(np.mean(ep_bptt)), 5),
            "fork_diff": round(float(np.mean(ep_fdiff)), 5),
            "idm_loss": round(float(np.mean(ep_idm)), 5),
            "sigreg_loss": round(float(np.mean(ep_sig)), 5),
            "distill_loss": round(float(np.mean(ep_dist)), 5),
        }
        hist.append(row)
        if ep % 15 == 0 or ep == epochs:
            print(
                f"[{tag}] ep={ep}/{epochs} tot={row['total_loss']:.4f} bptt={row['bptt_loss']:.4f} "
                f"fdiff={row['fork_diff']:.4f} idm={row['idm_loss']:.4f} dist={row['distill_loss']:.4f}",
                flush=True,
            )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    # Save inference weights cleanly (strictly excluding training-only s2_align_head!)
    inf_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if not k.startswith("s2_align_head.")}
    tmp = out_ckpt.with_suffix(out_ckpt.suffix + ".tmp")
    safetensors_save(inf_sd, str(tmp))
    tmp.replace(out_ckpt)
    ckpt_sha = sha256_file(out_ckpt)
    return {
        "tag": tag,
        "epochs": epochs,
        "lambda_distill": lambda_distill,
        "inference_params": model.inference_param_count(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "initial_loss": hist[0]["total_loss"],
        "final_loss": hist[-1]["total_loss"],
        "final_distill_loss": hist[-1]["distill_loss"],
        "checkpoint_path": str(out_ckpt),
        "checkpoint_sha256": ckpt_sha,
    }


# ---------------------------------------------------------------------------
# Mechanism 4B-2: Calibrated System 2 Latent Progress Critic V_S2(z_{t+4}, z_t)
# ---------------------------------------------------------------------------

class System2ProgressCritic(nn.Module):
    """Calibrated System 2 progress critic V_S2(z_fut, z_cur) trained strictly on clean training demos."""

    def __init__(self, embed_dim: int = 192, hidden_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z_fut: torch.Tensor, z_cur: torch.Tensor) -> torch.Tensor:
        """z_fut, z_cur: (B, D) -> scalar progress logit (B,)."""
        feat = torch.cat([z_cur.float(), z_fut.float(), z_fut.float() - z_cur.float(), z_cur.float() * z_fut.float()], dim=-1)
        return self.net(feat).squeeze(-1)


def compute_binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Pure-NumPy exact Mann-Whitney U AUROC (no sklearn dependency)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def train_s2_progress_critic(
    s2_wm: VJEPA2AdaptedWorldModel,
    z_s2_frames: np.ndarray,       # (N, 192) clean demo latents from V-JEPA2-S2
    demo_rel_act_norm: np.ndarray, # (N, 8)
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    n_train_ep: int,
    device: torch.device,
    out_ckpt: Path,
    horizon: int = 4,
    history_size: int = 3,
    epochs: int = 60,
    seed: int = 9402,
) -> Tuple[System2ProgressCritic, Dict[str, Any]]:
    """Train calibrated V_S2(z_{t+4}, z_t) strictly on clean train episodes 0..n_train_ep-1; validate on n_train_ep..end."""
    set_all_seeds(seed)
    s2_wm.eval()
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def build_pairs(ep_range: range) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zc_list, zf_pos_list, zf_neg_list = [], [], []
        # Collect valid (ctx, act_window, z_cur, z_fut_gt, z_prev) windows
        ctx_z_b, ctx_a_b, z_cur_b, z_gt_b, z_prev_b = [], [], [], [], []
        for ep in ep_range:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            if L < history_size + horizon:
                continue
            for lt in range(history_size - 1, L - horizon):
                idx = s0 + lt
                ctx_z_b.append(z_s2_frames[idx - history_size + 1 : idx + 1])
                ctx_a_b.append(demo_rel_act_norm[idx - history_size + 1 : idx + horizon])
                z_cur_b.append(z_s2_frames[idx])
                z_gt_b.append(z_s2_frames[idx + horizon])
                z_prev_b.append(z_s2_frames[s0 + max(0, lt - horizon)])

        ctx_z_arr = np.stack(ctx_z_b, axis=0).astype(np.float32)
        ctx_a_arr = np.stack(ctx_a_b, axis=0).astype(np.float32)
        z_cur_arr = np.stack(z_cur_b, axis=0).astype(np.float32)
        z_gt_arr = np.stack(z_gt_b, axis=0).astype(np.float32)
        z_prev_arr = np.stack(z_prev_b, axis=0).astype(np.float32)

        # Roll out expert actions AND perturbed negative actions through frozen V-JEPA2-S2 ARPredictor!
        M = len(z_cur_arr)
        z_roll_exp = np.empty_like(z_gt_arr)
        z_roll_bad = np.empty_like(z_gt_arr)
        for i in range(0, M, 128):
            j = min(M, i + 128)
            zc_t = torch.from_numpy(ctx_z_arr[i:j]).to(device)
            ac_t = torch.from_numpy(ctx_a_arr[i:j]).to(device)
            noise = torch.from_numpy(rng.normal(0.0, 1.35, size=ctx_a_arr[i:j].shape).astype(np.float32)).to(device)
            ac_bad = ac_t.clone()
            ac_bad[:, history_size - 1 :] = ac_bad[:, history_size - 1 :] + noise[:, history_size - 1 :]

            def _roll_final_h1(a_fut_4: torch.Tensor) -> np.ndarray:
                # Exact H_ctx=1 rollout matching async S2 wakeup (encodes only current frame z_t -> rolls K=4!)
                emb = zc_t[:, -1:, :]  # (B, 1, 192)
                a_e = s2_wm.action_encoder(a_fut_4)  # (B, horizon, 192)
                for k in range(horizon):
                    ce = emb[:, -history_size:]
                    tw = ce.shape[1]
                    ae = k + 1  # H_ctx == 1 -> (1 - 1) + k + 1
                    ca = a_e[:, ae - tw : ae]
                    pn = s2_wm.predict(ce, ca)[:, -1:]
                    emb = torch.cat([emb, pn], dim=1)
                return emb[:, -1].float().cpu().numpy()

            z_roll_exp[i:j] = _roll_final_h1(ac_t[:, history_size - 1 :])
            z_roll_bad[i:j] = _roll_final_h1(ac_bad[:, history_size - 1 :])

        # Build balanced positive/negative pairs (paired per anchor for exact ranking evaluation!)
        # Pair 1: expert rolled-out future vs perturbed rolled-out future
        # Pair 2: GT forward future vs stalled/backward future
        zc_all = np.concatenate([z_cur_arr, z_cur_arr], axis=0)
        zp_all = np.concatenate([z_roll_exp, z_gt_arr], axis=0)
        zn_all = np.concatenate([z_roll_bad, z_prev_arr], axis=0)
        return zc_all, zp_all, zn_all, z_roll_exp

    tr_zc, tr_zp, tr_zn, _ = build_pairs(range(0, n_train_ep))
    va_zc, va_zp, va_zn, _ = build_pairs(range(n_train_ep, len(ep_starts)))

    critic = System2ProgressCritic(embed_dim=s2_wm.embed_dim, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)

    tr_zc_t = torch.from_numpy(tr_zc).to(device)
    tr_zp_t = torch.from_numpy(tr_zp).to(device)
    tr_zn_t = torch.from_numpy(tr_zn).to(device)
    N_tr = len(tr_zc)
    t0 = time.perf_counter()

    for _ in range(epochs):
        critic.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, 256):
            idx = perm[i : i + 256]
            s_pos = critic(tr_zp_t[idx], tr_zc_t[idx])
            s_neg = critic(tr_zn_t[idx], tr_zc_t[idx])
            bce = 0.5 * (
                F.binary_cross_entropy_with_logits(s_pos, torch.ones_like(s_pos))
                + F.binary_cross_entropy_with_logits(s_neg, torch.zeros_like(s_neg))
            )
            # Pairwise Bradley-Terry ranking margin loss
            rank_l = F.softplus(-(s_pos - s_neg)).mean()
            loss = bce + 0.5 * rank_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
        sched.step()

    critic.eval()
    with torch.no_grad():
        va_pos = critic(torch.from_numpy(va_zp).to(device), torch.from_numpy(va_zc).to(device)).cpu().numpy()
        va_neg = critic(torch.from_numpy(va_zn).to(device), torch.from_numpy(va_zc).to(device)).cpu().numpy()
    val_scores = np.concatenate([va_pos, va_neg], axis=0)
    val_labels = np.concatenate([np.ones_like(va_pos), np.zeros_like(va_neg)], axis=0)
    val_auroc = compute_binary_auroc(val_scores, val_labels)
    val_rank_acc = float(np.mean(va_pos > va_neg))
    # Also separate rollout-only ranking accuracy (first half of val pairs)
    half = len(va_pos) // 2
    val_rollout_rank_acc = float(np.mean(va_pos[:half] > va_neg[:half])) if half > 0 else val_rank_acc

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ckpt.with_suffix(out_ckpt.suffix + ".tmp")
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in critic.state_dict().items()}, str(tmp))
    tmp.replace(out_ckpt)
    ckpt_sha = sha256_file(out_ckpt)
    meta = {
        "train_pairs": int(N_tr),
        "val_pairs": int(len(va_pos)),
        "val_auroc": round(val_auroc, 4),
        "val_rank_acc_all": round(val_rank_acc, 4),
        "val_rank_acc_rollout_only": round(val_rollout_rank_acc, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(out_ckpt),
        "checkpoint_sha256": ckpt_sha,
    }
    print(
        f"[V_S2_critic] val_auroc={meta['val_auroc']:.4f} rank_all={meta['val_rank_acc_all']*100:.1f}% "
        f"rank_rollout={meta['val_rank_acc_rollout_only']*100:.1f}% sha={ckpt_sha[:12]}",
        flush=True,
    )
    return critic, meta


# ---------------------------------------------------------------------------
# Pure Visual + 16D Proprio Equal-SNR Flow Policy (ZERO Goal Image, ZERO Privileged Coords!)
# ---------------------------------------------------------------------------

class PickCubeFlowPolicy(nn.Module):
    """Equal-SNR Conditional Flow Matching policy taking ONLY (z_t_std, proprio_16d_std) — zero goal image/privileged coords."""

    def __init__(
        self,
        latent_dim: int,
        proprio_dim: int = 16,
        chunk_size: int = 8,
        action_dim: int = 8,
        hidden_dim: int = 512,
        time_dim: int = 64,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.proprio_dim = proprio_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.flat_act_dim = chunk_size * action_dim

        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.cond_net = nn.Sequential(
            nn.LayerNorm(latent_dim + proprio_dim),
            nn.Linear(latent_dim + proprio_dim, hidden_dim),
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

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, zt: torch.Tensor, pn: torch.Tensor) -> torch.Tensor:
        c = self.cond_net(torch.cat([zt, pn], dim=-1))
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
        num_samples: int = 1,
        ode_steps: int = 8,
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        zt_e = zt.expand(num_samples, -1)
        pn_e = pn.expand(num_samples, -1)
        x = torch.randn((num_samples, self.chunk_size, self.action_dim), device=zt.device, dtype=torch.float32, generator=generator) * noise_scale
        dt = 1.0 / float(ode_steps)
        for s in range(ode_steps):
            t_cur = torch.full((num_samples,), (s + 0.5) * dt, device=zt.device, dtype=torch.float32)
            v = self.forward(x, t_cur, zt_e, pn_e)
            x = x + dt * v
        return x


def build_pickcube_equal_snr_flow_data(
    z_frames: np.ndarray,     # (N, D)
    proprio_16d: np.ndarray,  # (N, 16) [qpos(9), tcp_pose(7)]
    actions: np.ndarray,      # (N, 8)
    qpos: np.ndarray,         # (N, 9)
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    chunk_size: int = 8,
    train_frac: float = 0.90,
) -> Dict[str, Any]:
    """Build pure-visual + 16D proprio Equal-SNR Flow dataset (ZERO goal image, ZERO privileged coords!)."""
    assert proprio_16d.shape[-1] == 16, f"Expected pure 16D proprio, got {proprio_16d.shape}"
    num_ep = len(ep_starts)
    n_train_ep = int(num_ep * train_frac)

    def _split(ep_range: range):
        zts, ps, chunks = [], [], []
        for ep in ep_range:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for lt in range(L):
                idx = s0 + lt
                qt = qpos[idx]
                ch = np.empty((chunk_size, 8), dtype=np.float32)
                for k in range(chunk_size):
                    ik = s0 + min(L - 1, lt + k)
                    ak = actions[ik].copy()
                    ak[:7] = ak[:7] - qt[:7]  # relative arm joint targets; dim 7 stays absolute gripper [-1, +1]
                    ch[k] = ak
                zts.append(z_frames[idx])
                ps.append(proprio_16d[idx])
                chunks.append(ch)
        return (
            np.stack(zts, axis=0).astype(np.float32),
            np.stack(ps, axis=0).astype(np.float32),
            np.stack(chunks, axis=0).astype(np.float32),
        )

    tr_zt, tr_p, tr_ch = _split(range(0, n_train_ep))
    va_zt, va_p, va_ch = _split(range(n_train_ep, num_ep))
    zt_mean = tr_zt.mean(axis=0).astype(np.float32)
    zt_std_raw = tr_zt.std(axis=0).astype(np.float32)
    zt_std = np.where(zt_std_raw < 1e-4, 1.0, zt_std_raw).astype(np.float32)
    p_mean = tr_p.mean(axis=0).astype(np.float32)
    p_std_raw = tr_p.std(axis=0).astype(np.float32)
    p_std = np.where(p_std_raw < 1e-4, 1.0, p_std_raw).astype(np.float32)

    flat_tr = tr_ch.reshape(tr_ch.shape[0], -1)
    q01 = np.percentile(flat_tr, 1, axis=0).astype(np.float32)
    q99 = np.percentile(flat_tr, 99, axis=0).astype(np.float32)
    zero_span = (q99 - q01) < 1e-4
    q01 = np.where(zero_span, -1.0, q01).astype(np.float32)
    q99 = np.where(zero_span, 1.0, q99).astype(np.float32)

    return {
        "tr_zt": tr_zt, "tr_p": tr_p, "tr_ch": tr_ch,
        "va_zt": va_zt, "va_p": va_p, "va_ch": va_ch,
        "zt_mean": zt_mean, "zt_std": zt_std, "zt_raw_mean_dim_std": float(np.mean(zt_std_raw)),
        "p_mean": p_mean, "p_std": p_std,
        "q01": q01, "q99": q99,
        "n_train_ep": n_train_ep, "n_val_ep": num_ep - n_train_ep,
    }


def train_pickcube_equal_snr_flow(
    data: Dict[str, Any],
    chunk_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    latent_noise_std: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    tag: str = "flow",
) -> Tuple[PickCubeFlowPolicy, Dict[str, Any]]:
    """Train Equal-SNR PickCubeFlowPolicy (exact std==1.000 BEFORE latent_noise_std injection)."""
    set_all_seeds(seed)
    tr_zt_norm = (data["tr_zt"] - data["zt_mean"]) / data["zt_std"]
    va_zt_norm = (data["va_zt"] - data["zt_mean"]) / data["zt_std"]
    tr_p_norm = (data["tr_p"] - data["p_mean"]) / data["p_std"]
    va_p_norm = (data["va_p"] - data["p_mean"]) / data["p_std"]
    post_std = float(tr_zt_norm.std(axis=0).mean())
    assert abs(post_std - 1.0) < 0.05, f"Equal-SNR standardization invariant broken: std={post_std}"

    q01_t = torch.from_numpy(data["q01"]).to(device).view(1, chunk_size, 8)
    q99_t = torch.from_numpy(data["q99"]).to(device).view(1, chunk_size, 8)

    tr_zt_t = torch.from_numpy(tr_zt_norm).to(device)
    tr_p_t = torch.from_numpy(tr_p_norm).to(device)
    tr_ch_t = norm_q01_q99_torch(torch.from_numpy(data["tr_ch"]).to(device), q01_t, q99_t)
    va_zt_t = torch.from_numpy(va_zt_norm).to(device)
    va_p_t = torch.from_numpy(va_p_norm).to(device)
    va_ch_t = norm_q01_q99_torch(torch.from_numpy(data["va_ch"]).to(device), q01_t, q99_t)

    policy = PickCubeFlowPolicy(
        latent_dim=int(tr_zt_norm.shape[-1]),
        proprio_dim=16,
        chunk_size=chunk_size,
        action_dim=8,
        hidden_dim=512,
    ).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    N_tr = len(tr_zt_t)
    t0 = time.perf_counter()
    best_val = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(1, epochs + 1):
        policy.train()
        perm = torch.randperm(N_tr, device=device)
        tr_losses = []
        for i in range(0, N_tr, batch_size):
            idx = perm[i : i + batch_size]
            zt_b = tr_zt_t[idx]
            if latent_noise_std > 0.0:
                zt_b = zt_b + torch.randn_like(zt_b) * latent_noise_std
            p_b = tr_p_t[idx]
            x1 = tr_ch_t[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand((len(idx),), device=device)
            t_view = t.view(-1, 1, 1)
            xt = (1.0 - t_view) * x0 + t_view * x1
            v_tgt = x1 - x0
            v_pred = policy(xt, t, zt_b, p_b)
            loss = (v_pred - v_tgt).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        if ep % 20 == 0 or ep == epochs or ep == 1:
            policy.eval()
            with torch.no_grad():
                x0_v = torch.randn_like(va_ch_t)
                t_v = torch.full((len(va_ch_t),), 0.5, device=device)
                xt_v = 0.5 * x0_v + 0.5 * va_ch_t
                v_mse = float((policy(xt_v, t_v, va_zt_t, va_p_t) - (va_ch_t - x0_v)).pow(2).mean().item())
            if v_mse < best_val:
                best_val = v_mse
                best_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            if ep % 40 == 0 or ep == epochs:
                print(f"[{tag}] ep={ep:03d}/{epochs} tr_mse={np.mean(tr_losses):.5f} va_mse={v_mse:.5f}", flush=True)

    if best_sd is not None:
        policy.load_state_dict(best_sd)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}, str(tmp))
    tmp.replace(ckpt_path)
    sha = sha256_file(ckpt_path)

    return policy, {
        "tag": tag,
        "policy_params": int(sum(p.numel() for p in policy.parameters())),
        "chunk_size": chunk_size,
        "epochs": epochs,
        "latent_noise_std": latent_noise_std,
        "equal_snr_standardized_before_noise": True,
        "raw_zt_mean_dim_std": round(float(data["zt_raw_mean_dim_std"]), 6),
        "post_norm_zt_mean_dim_std": round(post_std, 6),
        "effective_relative_noise_snr_zt": round(latent_noise_std / max(post_std, 1e-6), 6),
        "best_val_flow_mse": round(best_val, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha,
    }


def make_pickcube_norm_tensors(data: Dict[str, Any], chunk_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "zt_mean": torch.from_numpy(data["zt_mean"]).to(device).unsqueeze(0),
        "zt_std": torch.from_numpy(data["zt_std"]).to(device).unsqueeze(0),
        "p_mean": torch.from_numpy(data["p_mean"]).to(device).unsqueeze(0),
        "p_std": torch.from_numpy(data["p_std"]).to(device).unsqueeze(0),
        "q01": torch.from_numpy(data["q01"]).to(device).view(1, chunk_size, 8),
        "q99": torch.from_numpy(data["q99"]).to(device).view(1, chunk_size, 8),
    }


# ---------------------------------------------------------------------------
# Async Dual-Rate S2-Guided-S1 Decision Helper (Cleanly Unit-Testable!)
# ---------------------------------------------------------------------------

def should_trigger_s2(
    replan_idx: int,
    cand_dispersion: float,
    vis_jump: float,
    k_s2: int = 8,
    disp_thresh: float = 0.085,
    jump_thresh: float = 0.25,
) -> Tuple[bool, str]:
    """Deterministic async trigger policy for System 2 (1.32B V-JEPA 2-S2) intervention."""
    if replan_idx % max(1, k_s2) == 0:
        return True, "periodic_k8"
    if cand_dispersion > disp_thresh:
        return True, "high_dispersion"
    if vis_jump > jump_thresh:
        return True, "visual_jump"
    return False, "s1_fast_only"


# ---------------------------------------------------------------------------
# Complete 4-Arm x 3-Domain Pairwise Statistics Matrix (C(4,2)=6 x 3 = 18 pairs)
# ---------------------------------------------------------------------------

def compute_phase4b_complete_paired_stats(
    eval_results: Dict[str, Dict[str, Any]],  # eval_results[domain][arm]
    seeds: List[int],
    arms: Tuple[str, ...] = FOUR_ARMS,
    domains: Tuple[str, ...] = THREE_DOMAINS,
) -> Dict[str, Any]:
    """Compute ALL pairwise Exact McNemar / Fisher / paired-t / Wilcoxon across all 4 arms x 3 domains (18 pairs)."""
    out: Dict[str, Any] = {}
    total_pairs = 0
    for dom in domains:
        if dom not in eval_results:
            continue
        out[dom] = {}
        for a_name, b_name in itertools.combinations(arms, 2):
            if a_name not in eval_results[dom] or b_name not in eval_results[dom]:
                continue
            ra = eval_results[dom][a_name]
            rb = eval_results[dom][b_name]
            stats = paired_binary_and_continuous_stats(
                f"{a_name}__{dom}",
                f"{b_name}__{dom}",
                np.array([bool(e["solved"]) for e in ra["episodes"]], dtype=bool),
                np.array([bool(e["solved"]) for e in rb["episodes"]], dtype=bool),
                np.array([float(e["final_cube_to_goal_dist_m"]) for e in ra["episodes"]], dtype=np.float64),
                np.array([float(e["final_cube_to_goal_dist_m"]) for e in rb["episodes"]], dtype=np.float64),
                seeds,
            )
            # Also include grasp-stage & lift-stage paired McNemar stats for funnel diagnostics!
            for stage_key in ("grasped_cube", "lifted_cube"):
                sa = np.array([bool(e[stage_key]) for e in ra["episodes"]], dtype=bool)
                sb = np.array([bool(e[stage_key]) for e in rb["episodes"]], dtype=bool)
                stats[f"{stage_key}_stats"] = exact_paired_binary_stats(sa, sb)
            out[dom][f"{a_name}__vs__{b_name}"] = stats
            total_pairs += 1
    return {"num_pairs_total": total_pairs, "by_domain": out}


# ---------------------------------------------------------------------------
# Flexible HDF5 Schema Reader (adapts smoothly to Step 4A-0 schema)
# ---------------------------------------------------------------------------

def _pick_key(f: h5py.File, candidates: Tuple[str, ...]) -> str:
    for k in candidates:
        if k in f:
            return k
    raise KeyError(f"None of {candidates} found in {f.filename}; available keys: {list(f.keys())}")


def load_phase4_demos_h5(demos_h5: Path) -> Dict[str, Any]:
    with h5py.File(demos_h5, "r") as f:
        px_k = _pick_key(f, ("base_rgb", "base_pixels", "pixels", "base_camera_rgb"))
        act_k = _pick_key(f, ("actions", "action"))
        qpos_k = _pick_key(f, ("qpos",))
        ep_s_k = _pick_key(f, ("ep_starts",))
        ep_l_k = _pick_key(f, ("ep_lengths",))
        seeds_k = _pick_key(f, ("ep_seeds", "seeds"))

        base_rgb = f[px_k][:]
        actions = f[act_k][:].astype(np.float32)
        qpos = f[qpos_k][:].astype(np.float32)
        ep_starts = f[ep_s_k][:].astype(np.int64)
        ep_lengths = f[ep_l_k][:].astype(np.int64)
        ep_seeds = f[seeds_k][:].astype(np.int64)

        if "proprio_16d" in f:
            proprio_16d = f["proprio_16d"][:].astype(np.float32)
        elif "proprio" in f and f["proprio"].shape[-1] == 16:
            proprio_16d = f["proprio"][:].astype(np.float32)
        else:
            tcp_k = _pick_key(f, ("tcp_pose", "tcp_pose_7d"))
            tcp = f[tcp_k][:].astype(np.float32)
            proprio_16d = np.concatenate([qpos, tcp], axis=-1).astype(np.float32)

        # Offline-only 9D physical state [cube_xyz(3), tcp_xyz(3), goal_xyz(3)] for Ridge probe diagnostics ONLY!
        if "phys_9d" in f:
            phys_9d = f["phys_9d"][:].astype(np.float32)
        elif "cube_pos" in f and "goal_pos" in f:
            cube_p = f["cube_pos"][:].astype(np.float32)
            goal_p = f["goal_pos"][:].astype(np.float32)
            tcp_p = proprio_16d[:, 9:12]
            phys_9d = np.concatenate([cube_p[:, :3], tcp_p, goal_p[:, :3]], axis=-1).astype(np.float32)
        elif "phys_state" in f and f["phys_state"].shape[-1] >= 9:
            phys_9d = f["phys_state"][:, :9].astype(np.float32)
        else:
            raise KeyError(f"Cannot build 9D probe state from keys {list(f.keys())}")

        cam_ext = None
        for ck in ("cam_extrinsics_base", "camera_extrinsic_cv", "cam_extrinsics", "base_cam_extrinsic_cv", "base_camera_extrinsic_cv"):
            if ck in f:
                arr = f[ck][:]
                cam_ext = arr[0] if arr.ndim == 3 else arr
                break
        if cam_ext is not None:
            cam_ext = cam_ext.astype(np.float32)

    return {
        "base_rgb": base_rgb,
        "actions": actions,
        "qpos": qpos,
        "proprio_16d": proprio_16d,
        "phys_9d": phys_9d,
        "ep_starts": ep_starts,
        "ep_lengths": ep_lengths,
        "ep_seeds": ep_seeds,
        "cam_extrinsic_cv": cam_ext,
    }


def load_phase4_forks_h5(forks_h5: Path) -> Dict[str, Any]:
    with h5py.File(forks_h5, "r") as f:
        ctx_px_k = _pick_key(f, ("ctx_base_rgb", "ctx_pixels", "ctx_base_pixels"))
        f1_px_k = _pick_key(f, ("fut1_base_rgb", "fut1_pixels", "fut1_base_pixels"))
        f2_px_k = _pick_key(f, ("fut2_base_rgb", "fut2_pixels", "fut2_base_pixels"))
        ctx_q_k = _pick_key(f, ("ctx_qpos",))
        ctx_a_k = _pick_key(f, ("ctx_actions",))
        a1_k = _pick_key(f, ("act1",))
        a2_k = _pick_key(f, ("act2",))
        ep_id_k = _pick_key(f, ("episode_id", "ep_id"))
        ep_seed_k = _pick_key(f, ("ep_seeds", "ep_seed", "seed"))

        ctx_px = f[ctx_px_k][:]
        fut1_px = f[f1_px_k][:]
        fut2_px = f[f2_px_k][:]
        ctx_qpos = f[ctx_q_k][:].astype(np.float32)
        ctx_acts = f[ctx_a_k][:].astype(np.float32)
        act1 = f[a1_k][:].astype(np.float32)
        act2 = f[a2_k][:].astype(np.float32)
        ep_ids = f[ep_id_k][:].astype(np.int64)
        ep_seeds = f[ep_seed_k][:].astype(np.int64)

        ctx_tcp = f[_pick_key(f, ("ctx_tcp_pose", "ctx_tcp_pose_7d"))][:].astype(np.float32)
        fut1_tcp = f[_pick_key(f, ("fut1_tcp_pose", "fut1_tcp_pose_7d"))][:].astype(np.float32)
        fut2_tcp = f[_pick_key(f, ("fut2_tcp_pose", "fut2_tcp_pose_7d"))][:].astype(np.float32)

        if "fut1_phys_9d" in f and "fut2_phys_9d" in f:
            cube_div = np.linalg.norm(f["fut2_phys_9d"][:, :3] - f["fut1_phys_9d"][:, :3], axis=-1).astype(np.float32)
        elif "fut1_cube_pos" in f and "fut2_cube_pos" in f:
            cube_div = np.linalg.norm(f["fut2_cube_pos"][:, :3] - f["fut1_cube_pos"][:, :3], axis=-1).astype(np.float32)
        elif "fut1_phys" in f and "fut2_phys" in f:
            cube_div = np.linalg.norm(f["fut2_phys"][:, :3] - f["fut1_phys"][:, :3], axis=-1).astype(np.float32)
        elif "cube_div_m" in f:
            cube_div = f["cube_div_m"][:].astype(np.float32)
        else:
            cube_div = np.linalg.norm(fut2_tcp[:, :3] - fut1_tcp[:, :3], axis=-1).astype(np.float32)

        grasp_flip = (
            (f["fut1_is_grasped"][:].astype(bool) != f["fut2_is_grasped"][:].astype(bool))
            if ("fut1_is_grasped" in f and "fut2_is_grasped" in f)
            else np.zeros((len(act1),), dtype=bool)
        )
        # Active grasp/contact subset matches Phase 4A: cube moved > 2mm OR grasp state flipped!
        active_contact_div = np.where(grasp_flip, np.maximum(cube_div, 0.01), cube_div).astype(np.float32)

        cam_ext = None
        for ck in ("cam_extrinsics_base", "camera_extrinsic_cv", "cam_extrinsics", "base_cam_extrinsic_cv", "base_camera_extrinsic_cv"):
            if ck in f:
                arr = f[ck][:]
                cam_ext = arr[0] if arr.ndim == 3 else arr
                break
        if cam_ext is not None:
            cam_ext = cam_ext.astype(np.float32)

    return {
        "ctx_px": ctx_px,
        "fut1_px": fut1_px,
        "fut2_px": fut2_px,
        "ctx_qpos": ctx_qpos,
        "ctx_acts": ctx_acts,
        "act1": act1,
        "act2": act2,
        "ctx_tcp": ctx_tcp,
        "fut1_tcp": fut1_tcp,
        "fut2_tcp": fut2_tcp,
        "cube_div": active_contact_div,
        "raw_cube_div": cube_div,
        "grasp_flip": grasp_flip,
        "ep_ids": ep_ids,
        "ep_seeds": ep_seeds,
        "cam_extrinsic_cv": cam_ext,
    }


# ---------------------------------------------------------------------------
# DINOv2-Small Batch Token Extractor (Frozen 22M, fp16 cached)
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_images_dinov2_tokens(
    backbone: FrozenPretrainedBackbone,
    rgb_uint8_batch: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    backbone.eval()
    outs = []
    N = int(rgb_uint8_batch.shape[0])
    for i in range(0, N, batch_size):
        chunk = torch.from_numpy(rgb_uint8_batch[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            tok = backbone.extract_tokens(chunk)
        outs.append(tok.to(torch.float16).cpu().numpy())
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Closed-Loop PickCube-v1 Evaluator for ALL 4 Arms x 3 Shared Domains (n=48)
# ---------------------------------------------------------------------------

def _to_np_scalar(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


@torch.no_grad()
def evaluate_pickcube_arm_on_domain(
    arm_name: str,
    domain: str,
    env: Any,
    contract_mod: Any,
    test_seeds: List[int],
    action_repeat: int,
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
    # S1 components (used by s1_standalone, s1_distilled_v4, s2_guided_s1)
    dino_backbone: Optional[FrozenPretrainedBackbone] = None,
    s1_wm: Optional[S1DINOv2WorldModel] = None,
    s1_flow: Optional[PickCubeFlowPolicy] = None,
    s1_norm: Optional[Dict[str, torch.Tensor]] = None,
    # S2 components (used by s2_guided_s1, s2_standalone)
    vjepa_encoder: Optional[nn.Module] = None,
    s2_wm: Optional[VJEPA2AdaptedWorldModel] = None,
    s2_flow: Optional[PickCubeFlowPolicy] = None,
    s2_norm: Optional[Dict[str, torch.Tensor]] = None,
    s2_scaler: Optional[ActionStandardScaler] = None,
    s2_critic: Optional[System2ProgressCritic] = None,
    k_s2: int = 8,
    s2_num_candidates: int = 8,
    disp_thresh: float = 0.085,
    jump_thresh: float = 0.25,
) -> Dict[str, Any]:
    """Closed-loop zero-privileged-coord evaluation of one Phase 4B arm on blind seeds 8000..8047."""
    u = env.unwrapped
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    low_t = torch.from_numpy(act_low).to(device).view(1, 1, 8)
    high_t = torch.from_numpy(act_high).to(device).view(1, 1, 8)

    all_step_lat_ms: List[float] = []
    replan_lat_ms: List[float] = []
    s2_trigger_counts = {"periodic_k8": 0, "high_dispersion": 0, "visual_jump": 0, "s1_fast_only": 0}
    ep_rows: List[Dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for seed in test_seeds:
        obs, _ = env.reset(seed=int(seed))
        init_cube_p = _to_np_scalar(u.cube.pose.p).astype(np.float32).reshape(-1)
        init_tcp_p = _to_np_scalar(u.agent.tcp.pose.p).astype(np.float32).reshape(-1)
        goal_pos = _to_np_scalar(u.goal_site.pose.p).astype(np.float32).reshape(-1)
        tracker = contract_mod.PickCubeFunnelTracker(init_cube_p, goal_pos, init_tcp_p)

        gen = torch.Generator(device=device).manual_seed(94000 + int(seed))
        cur_chunk: Optional[np.ndarray] = None
        cursor = 0
        replan_idx = 0

        # State tracking for async S2-Guided-S1
        prev_z_s1: Optional[torch.Tensor] = None
        z_s2_hist: List[torch.Tensor] = []
        steps_taken = 0

        for step in range(max_macro_steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_step0 = time.perf_counter()

            if cur_chunk is None or cursor >= replan_every:
                t_rep0 = time.perf_counter()
                rgb_raw = _to_np_scalar(obs["sensor_data"]["base_camera"]["rgb"])
                if rgb_raw.dtype != np.uint8:
                    rgb_raw = np.clip(rgb_raw, 0, 255).astype(np.uint8)
                rgb_cur = np.ascontiguousarray(rgb_raw[..., :3])
                rgb_in = apply_domain_transform(rgb_cur, domain=domain, ep_seed=int(seed), step_idx=step, contract_mod=contract_mod)

                q_cur = _to_np_scalar(obs["agent"]["qpos"]).astype(np.float32).reshape(-1)
                tcp_cur = _to_np_scalar(obs["extra"]["tcp_pose"]).astype(np.float32).reshape(-1)
                prop16 = np.concatenate([q_cur, tcp_cur], axis=0).astype(np.float32)
                assert prop16.shape == (16,)
                p_t = torch.from_numpy(prop16).to(device).unsqueeze(0)
                q_arm_t = torch.from_numpy(q_cur[:7]).to(device).unsqueeze(0)

                if arm_name == "s2_standalone":
                    assert vjepa_encoder is not None and s2_wm is not None and s2_flow is not None and s2_norm is not None
                    _, c_grid, _ = encode_single_rgb_vjepa2(vjepa_encoder, rgb_in, device)
                    z_cur = s2_wm.encode_grid(c_grid)
                    z_std = (z_cur - s2_norm["zt_mean"]) / s2_norm["zt_std"]
                    p_std = (p_t - s2_norm["p_mean"]) / s2_norm["p_std"]
                    cand_norm = s2_flow.sample_chunks(z_std, p_std, num_samples=1, ode_steps=ode_steps, noise_scale=1.0, generator=gen)
                    cand_rel = denorm_q01_q99_torch(cand_norm, s2_norm["q01"], s2_norm["q99"])
                    cand_abs = cand_rel.clone()
                    cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_arm_t.unsqueeze(1)
                    cand_abs = torch.clamp(cand_abs, low_t, high_t)
                    cur_chunk = cand_abs[0].detach().cpu().numpy()
                else:
                    assert dino_backbone is not None and s1_wm is not None and s1_flow is not None and s1_norm is not None
                    rgb_t = torch.from_numpy(rgb_in).to(device).unsqueeze(0)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        d_tok = dino_backbone.extract_tokens(rgb_t)
                    z_s1 = s1_wm.encode_tokens(d_tok).float()
                    z_std = (z_s1 - s1_norm["zt_mean"]) / s1_norm["zt_std"]
                    p_std = (p_t - s1_norm["p_mean"]) / s1_norm["p_std"]

                    n_samp = s2_num_candidates if arm_name == "s2_guided_s1" else 1
                    cand_norm = s1_flow.sample_chunks(z_std, p_std, num_samples=n_samp, ode_steps=ode_steps, noise_scale=1.0, generator=gen)
                    cand_rel = denorm_q01_q99_torch(cand_norm, s1_norm["q01"], s1_norm["q99"])
                    cand_abs = cand_rel.clone()
                    cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_arm_t.unsqueeze(1)
                    cand_abs = torch.clamp(cand_abs, low_t, high_t)

                    if arm_name != "s2_guided_s1":
                        cur_chunk = cand_abs[0].detach().cpu().numpy()
                    else:
                        assert (
                            vjepa_encoder is not None
                            and s2_wm is not None
                            and s2_scaler is not None
                            and s2_critic is not None
                        )
                        cand_disp = float(cand_abs[:, :4, :7].std(dim=0).mean().item())
                        vis_jump = (
                            float(1.0 - F.cosine_similarity(z_s1, prev_z_s1, dim=-1).item())
                            if prev_z_s1 is not None
                            else 0.0
                        )
                        prev_z_s1 = z_s1.detach()
                        trig, reason = should_trigger_s2(
                            replan_idx=replan_idx,
                            cand_dispersion=cand_disp,
                            vis_jump=vis_jump,
                            k_s2=k_s2,
                            disp_thresh=disp_thresh,
                            jump_thresh=jump_thresh,
                        )
                        s2_trigger_counts[reason] = s2_trigger_counts.get(reason, 0) + 1
                        if not trig:
                            cur_chunk = cand_abs[0].detach().cpu().numpy()
                        else:
                            # Async slow System 2 (1.32B V-JEPA 2-S2) rollout + calibrated V_S2 candidate selection!
                            _, c_grid, _ = encode_single_rgb_vjepa2(vjepa_encoder, rgb_in, device)
                            z_s2_cur = s2_wm.encode_grid(c_grid).float()  # (1, 192)
                            z_s2_hist.append(z_s2_cur)
                            # Use H_ctx=1 single-frame anchor (cleanly aligned via REM-P3-2 rollout_cost fix!)
                            z_ctx_exp = z_s2_cur.unsqueeze(1).expand(n_samp, 1, -1)  # (N, 1, 192)
                            h_roll = min(4, cand_abs.shape[1])
                            cand_step_n = abs_chunk_to_step_rel_norm(cand_abs[:, :h_roll, :], q_arm_t, s2_scaler)
                            # Roll out all N candidates in parallel through V-JEPA2-S2 ARPredictor
                            emb_r = z_ctx_exp
                            a_e_all = s2_wm.action_encoder(cand_step_n)
                            for k_r in range(h_roll):
                                ce = emb_r[:, -s2_wm.history_size :]
                                tw = ce.shape[1]
                                ae = k_r + 1  # H_ctx == 1 -> (1 - 1) + k_r + 1
                                ca = a_e_all[:, ae - tw : ae]
                                pn = s2_wm.predict(ce, ca)[:, -1:]
                                emb_r = torch.cat([emb_r, pn], dim=1)
                            z_fut_n = emb_r[:, -1].float()  # (N, 192)
                            scores = s2_critic(z_fut_n, z_s2_cur.expand(n_samp, -1))
                            best_i = int(torch.argmax(scores).item())
                            cur_chunk = cand_abs[best_i].detach().cpu().numpy()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                replan_lat_ms.append((time.perf_counter() - t_rep0) * 1000.0)
                cursor = 0
                replan_idx += 1

            act_exec = np.clip(cur_chunk[min(cursor, len(cur_chunk) - 1)], act_low, act_high)
            cursor += 1

            # Record amortized control latency BEFORE sim physics step (pure inference/planning latency per env macro-step!)
            if device.type == "cuda":
                torch.cuda.synchronize()
            all_step_lat_ms.append((time.perf_counter() - t_step0) * 1000.0)

            info: Dict[str, Any] = {}
            for _ in range(action_repeat):
                obs, _, _, _, info = env.step(act_exec)
                cube_p = _to_np_scalar(u.cube.pose.p).astype(np.float32).reshape(-1)
                tcp_p = _to_np_scalar(u.agent.tcp.pose.p).astype(np.float32).reshape(-1)
                g_flag = info.get("is_grasped", None)
                if g_flag is None:
                    g_flag = u.agent.is_grasping(u.cube)
                is_g = bool(g_flag.item() if torch.is_tensor(g_flag) else g_flag)
                s_val = info.get("success", False)
                is_s = bool(s_val.item() if torch.is_tensor(s_val) else s_val)
                tracker.update(cube_p, tcp_p, is_grasped=is_g, is_success=is_s)
                if is_s:
                    break
            steps_taken += 1
            if tracker.solved:
                break

        final_cube = _to_np_scalar(u.cube.pose.p).astype(np.float32).reshape(-1)
        ep_rows.append(tracker.summarize(seed=int(seed), final_cube_pos=final_cube, macro_steps=int(steps_taken)))

    total_replans = max(1, sum(s2_trigger_counts.values()))
    s2_triggered = s2_trigger_counts["periodic_k8"] + s2_trigger_counts["high_dispersion"] + s2_trigger_counts["visual_jump"]
    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    agg = contract_mod.aggregate_pickcube_episodes(arm_name, domain, ep_rows, all_step_lat_ms, peak_mib)
    agg["arm"] = arm_name
    agg["mean_replan_latency_ms"] = round(float(np.mean(replan_lat_ms)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(replan_lat_ms, 95)), 3)
    agg["s2_trigger_rate_pct"] = (
        round(100.0 * s2_triggered / float(total_replans), 2)
        if arm_name == "s2_guided_s1"
        else (100.0 if arm_name == "s2_standalone" else 0.0)
    )
    agg["s2_trigger_breakdown"] = dict(s2_trigger_counts) if arm_name == "s2_guided_s1" else {}
    return agg


# ---------------------------------------------------------------------------
# Main Phase 4B End-to-End Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4B: V-JEPA 2-AC (1.32B) S2->S1 Distillation & Dual-Rate Hierarchy on PickCube-v1")
    ap.add_argument("--vjepa2-ckpt", type=Path, default=Path("/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt"))
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"))
    ap.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v4_s2s1"))
    ap.add_argument("--s2-epochs-mid", type=int, default=25)
    ap.add_argument("--s2-epochs-end", type=int, default=50)
    ap.add_argument("--s1-epochs", type=int, default=50)
    ap.add_argument("--critic-epochs", type=int, default=60)
    ap.add_argument("--flow-epochs", type=int, default=180)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--action-repeat", type=int, default=2)
    ap.add_argument("--max-macro-steps", type=int, default=80)
    ap.add_argument("--k-s2", type=int, default=8)
    ap.add_argument("--num-eval", type=int, default=48)
    ap.add_argument("--eval-seed-start", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=9400)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    cuda_ver = assert_cuda_le_128()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Enforce strict shared Phase 4 eval contract import & constants
    p4c = load_phase4_contract(allow_fallback_for_unit_test=False)
    assert args.action_repeat == p4c.ACTION_REPEAT, f"Contract mismatch: action_repeat {args.action_repeat} != {p4c.ACTION_REPEAT}"

    # 1. Load datasets & verify zero seed leakage vs blind pool 8000..8047
    demos = load_phase4_demos_h5(args.demos_h5)
    forks = load_phase4_forks_h5(args.forks_h5)
    p4c.assert_no_blind_seed_leakage(demos["ep_seeds"], enforce_train_range=True)
    p4c.assert_no_blind_seed_leakage(forks["ep_seeds"], enforce_train_range=True)
    test_seeds = list(p4c.BLIND_EVAL_SEEDS[: args.num_eval])

    demos_sha = sha256_file(args.demos_h5)
    forks_sha = sha256_file(args.forks_h5)
    print(
        f"[phase4b] Loaded PickCube datasets: demos={len(demos['ep_starts'])} eps ({len(demos['base_rgb'])} frames, sha={demos_sha[:12]}), "
        f"forks={len(forks['act1'])} pairs (sha={forks_sha[:12]}), 0 overlap with 8000..8047.",
        flush=True,
    )

    # 2. Load 100% real MIT V-JEPA 2-AC (1.32B) & Frozen Apache-2.0 DINOv2-Small (22M)
    vjepa_encoder, droid_predictor, vjepa_meta = load_real_vjepa2_ac(args.vjepa2_ckpt, device=device)
    dino_backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_backbone)
    print(
        f"[phase4b] Backbones ready: V-JEPA2 ({vjepa_meta['total_params']:,}, sha={vjepa_meta['ckpt_sha256'][:12]}) + "
        f"DINOv2-Small (sha={dino_backbone.weights_sha256[:12]})",
        flush=True,
    )

    # 3. Generate deterministic Visual OOD & Partial Occlusion demo frames (for eval probes ONLY — NEVER training!)
    n_train_ep = int(len(demos["ep_starts"]) * 0.90)
    tr_end = int(demos["ep_starts"][n_train_ep])
    demo_px = demos["base_rgb"]
    demo_px_ood = np.empty_like(demo_px)
    demo_px_occ = np.empty_like(demo_px)
    for ep_i in range(len(demos["ep_starts"])):
        s0, L = int(demos["ep_starts"][ep_i]), int(demos["ep_lengths"][ep_i])
        es = int(demos["ep_seeds"][ep_i])
        for lt in range(L):
            demo_px_ood[s0 + lt] = apply_domain_transform(demo_px[s0 + lt], "visual_ood", es, lt, contract_mod=p4c)
            demo_px_occ[s0 + lt] = apply_domain_transform(demo_px[s0 + lt], "partial_occlusion", es, lt, contract_mod=p4c)

    # Pre-encode demos through BOTH frozen 1.01B V-JEPA 2 ViT-g AND frozen 22M DINOv2-Small
    t_enc = time.perf_counter()
    s2_demo_clean = encode_images_vjepa2(vjepa_encoder, demo_px, device, batch_size=16, pool_grid=4)
    s2_demo_ood = encode_images_vjepa2(vjepa_encoder, demo_px_ood, device, batch_size=16, pool_grid=4)
    s2_demo_occ = encode_images_vjepa2(vjepa_encoder, demo_px_occ, device, batch_size=16, pool_grid=4)

    dino_demo_clean = encode_images_dinov2_tokens(dino_backbone, demo_px, device, batch_size=64)
    dino_demo_ood = encode_images_dinov2_tokens(dino_backbone, demo_px_ood, device, batch_size=64)
    dino_demo_occ = encode_images_dinov2_tokens(dino_backbone, demo_px_occ, device, batch_size=64)
    del demo_px, demo_px_ood, demo_px_occ

    # Episode-level fork split (~80% train / ~20% held-out val by episode_id)
    uniq_f_eps = np.unique(forks["ep_ids"])
    cut_ep = int(uniq_f_eps[int(len(uniq_f_eps) * 0.78)])
    val_mask = forks["ep_ids"] >= cut_ep
    tr_f_idx = np.where(~val_mask)[0]
    va_f_idx = np.where(val_mask)[0]

    N_f = len(forks["act1"])
    H_f = int(forks["ctx_px"].shape[1])
    s2_f_ctx_g = np.empty((N_f, H_f, 16, 1408), dtype=np.float16)
    s2_f_f1_g = np.empty((N_f, 16, 1408), dtype=np.float16)
    s2_f_f2_g = np.empty((N_f, 16, 1408), dtype=np.float16)
    val_ctx_full = np.empty((len(va_f_idx), H_f, 256, 1408), dtype=np.float16)
    val_f1_full = np.empty((len(va_f_idx), 256, 1408), dtype=np.float16)
    val_f2_full = np.empty((len(va_f_idx), 256, 1408), dtype=np.float16)
    val_ctx_g_ood = np.empty((len(va_f_idx), H_f, 16, 1408), dtype=np.float16)
    val_f1_g_ood = np.empty((len(va_f_idx), 16, 1408), dtype=np.float16)
    val_f2_g_ood = np.empty((len(va_f_idx), 16, 1408), dtype=np.float16)
    val_ctx_g_occ = np.empty((len(va_f_idx), H_f, 16, 1408), dtype=np.float16)
    val_f1_g_occ = np.empty((len(va_f_idx), 16, 1408), dtype=np.float16)
    val_f2_g_occ = np.empty((len(va_f_idx), 16, 1408), dtype=np.float16)

    n_dtok = dino_demo_clean.shape[1]
    c_dtok = dino_demo_clean.shape[2]
    dino_f_ctx = np.empty((N_f, H_f, n_dtok, c_dtok), dtype=np.float16)
    dino_f_f1 = np.empty((N_f, n_dtok, c_dtok), dtype=np.float16)
    dino_f_f2 = np.empty((N_f, n_dtok, c_dtok), dtype=np.float16)

    for ti in range(H_f):
        s2_f_ctx_g[:, ti] = encode_images_vjepa2(vjepa_encoder, forks["ctx_px"][:, ti], device, batch_size=16, pool_grid=4)["grid"]
        val_ctx_full[:, ti] = encode_images_vjepa2(vjepa_encoder, forks["ctx_px"][va_f_idx, ti], device, batch_size=16, pool_grid=4, return_full_tokens=True)["full"]
        dino_f_ctx[:, ti] = encode_images_dinov2_tokens(dino_backbone, forks["ctx_px"][:, ti], device, batch_size=64)
        ood_px = np.stack([apply_domain_transform(forks["ctx_px"][idx, ti], "visual_ood", int(forks["ep_seeds"][idx]), ti, p4c) for idx in va_f_idx])
        occ_px = np.stack([apply_domain_transform(forks["ctx_px"][idx, ti], "partial_occlusion", int(forks["ep_seeds"][idx]), ti, p4c) for idx in va_f_idx])
        val_ctx_g_ood[:, ti] = encode_images_vjepa2(vjepa_encoder, ood_px, device, batch_size=16, pool_grid=4)["grid"]
        val_ctx_g_occ[:, ti] = encode_images_vjepa2(vjepa_encoder, occ_px, device, batch_size=16, pool_grid=4)["grid"]

    s2_f_f1_g[:] = encode_images_vjepa2(vjepa_encoder, forks["fut1_px"], device, batch_size=16, pool_grid=4)["grid"]
    val_f1_full[:] = encode_images_vjepa2(vjepa_encoder, forks["fut1_px"][va_f_idx], device, batch_size=16, pool_grid=4, return_full_tokens=True)["full"]
    dino_f_f1[:] = encode_images_dinov2_tokens(dino_backbone, forks["fut1_px"], device, batch_size=64)
    val_f1_g_ood[:] = encode_images_vjepa2(vjepa_encoder, np.stack([apply_domain_transform(forks["fut1_px"][idx], "visual_ood", int(forks["ep_seeds"][idx]), 3, p4c) for idx in va_f_idx]), device, batch_size=16, pool_grid=4)["grid"]
    val_f1_g_occ[:] = encode_images_vjepa2(vjepa_encoder, np.stack([apply_domain_transform(forks["fut1_px"][idx], "partial_occlusion", int(forks["ep_seeds"][idx]), 3, p4c) for idx in va_f_idx]), device, batch_size=16, pool_grid=4)["grid"]

    s2_f_f2_g[:] = encode_images_vjepa2(vjepa_encoder, forks["fut2_px"], device, batch_size=16, pool_grid=4)["grid"]
    val_f2_full[:] = encode_images_vjepa2(vjepa_encoder, forks["fut2_px"][va_f_idx], device, batch_size=16, pool_grid=4, return_full_tokens=True)["full"]
    dino_f_f2[:] = encode_images_dinov2_tokens(dino_backbone, forks["fut2_px"], device, batch_size=64)
    val_f2_g_ood[:] = encode_images_vjepa2(vjepa_encoder, np.stack([apply_domain_transform(forks["fut2_px"][idx], "visual_ood", int(forks["ep_seeds"][idx]), 3, p4c) for idx in va_f_idx]), device, batch_size=16, pool_grid=4)["grid"]
    val_f2_g_occ[:] = encode_images_vjepa2(vjepa_encoder, np.stack([apply_domain_transform(forks["fut2_px"][idx], "partial_occlusion", int(forks["ep_seeds"][idx]), 3, p4c) for idx in va_f_idx]), device, batch_size=16, pool_grid=4)["grid"]

    del forks["ctx_px"], forks["fut1_px"], forks["fut2_px"]
    torch.cuda.empty_cache()
    enc_s = round(time.perf_counter() - t_enc, 2)
    print(f"[phase4b] Pre-encoding complete in {enc_s}s (val forks n={len(va_f_idx)}).", flush=True)

    # =========================================================================
    # 4B-1a: Zero-Shot 3D Probes & Unmodified DROID Predictor on PickCube-v1
    # =========================================================================
    raw_3d_probes_pooled = evaluate_3d_physical_probes(
        s2_demo_clean["pooled"].astype(np.float32),
        s2_demo_ood["pooled"].astype(np.float32),
        s2_demo_occ["pooled"].astype(np.float32),
        demos["phys_9d"],
        tr_end,
    )
    cam_ext = forks["cam_extrinsic_cv"] if forks["cam_extrinsic_cv"] is not None else demos["cam_extrinsic_cv"]
    assert cam_ext is not None, "Missing base_camera extrinsic matrix in Phase 4 datasets!"

    val_cube_div = forks["cube_div"][va_f_idx]
    droid_eval = evaluate_zeroshot_droid_predictor_on_forks(
        predictor=droid_predictor,
        val_ctx_full=val_ctx_full,
        val_fut1_full=val_f1_full,
        val_fut2_full=val_f2_full,
        val_ctx_tcp=forks["ctx_tcp"][va_f_idx],
        val_fut1_tcp=forks["fut1_tcp"][va_f_idx],
        val_fut2_tcp=forks["fut2_tcp"][va_f_idx],
        val_ctx_acts=forks["ctx_acts"][va_f_idx],
        val_act1=forks["act1"][va_f_idx],
        val_act2=forks["act2"][va_f_idx],
        val_cube_div=val_cube_div,
        cam_ext_cv=cam_ext,
        device=device,
    )
    cam_vs_world_stats = exact_paired_binary_stats(
        np.array(droid_eval["camera_extrinsic_cv__ctx1"]["hits_l1_vec"], dtype=bool),
        np.array(droid_eval["world_frame__ctx1"]["hits_l1_vec"], dtype=bool),
    )
    del val_ctx_full, val_f1_full, val_f2_full
    torch.cuda.empty_cache()
    print(
        f"[phase4b:4B-1a] Raw V-JEPA2 9D/cube_z Clean={raw_3d_probes_pooled['9d_full_3d']['clean_id']['r2_mean']}/"
        f"{raw_3d_probes_pooled['1d_cube_z']['clean_id']['r2_mean']} | "
        f"ZeroShot DROID cam(ctx1)={droid_eval['camera_extrinsic_cv__ctx1']['branch_match_l1_all']*100:.1f}% "
        f"(contact={droid_eval['camera_extrinsic_cv__ctx1']['branch_match_l1_contact']*100:.1f}%) vs world "
        f"{droid_eval['world_frame__ctx1']['branch_match_l1_all']*100:.1f}% (McNemar p={cam_vs_world_stats['mcnemar_exact_p_2sided']:.4f})",
        flush=True,
    )

    # =========================================================================
    # 4B-1b: Train V-JEPA2-S2-PickCube (9-Bug Adapter + RESUME=auto ep 0->25->50)
    # =========================================================================
    demo_rel_act = compute_relative_actions(demos["actions"], demos["qpos"])
    f_ctx_rel = compute_relative_actions(forks["ctx_acts"], forks["ctx_qpos"][:, :-1, :])
    f_a1_rel = compute_relative_actions(forks["act1"], forks["ctx_qpos"][:, -1, :])
    f_a2_rel = compute_relative_actions(forks["act2"], forks["ctx_qpos"][:, -1, :])

    tr_acts_all = np.concatenate(
        [demo_rel_act[:tr_end], f_ctx_rel[tr_f_idx].reshape(-1, 8), f_a1_rel[tr_f_idx], f_a2_rel[tr_f_idx]],
        axis=0,
    )
    scaler = ActionStandardScaler.fit(tr_acts_all)
    demo_rel_norm = scaler.transform(demo_rel_act)
    f_ctx_a_norm = scaler.transform(f_ctx_rel)
    f_a1_norm = scaler.transform(f_a1_rel)
    f_a2_norm = scaler.transform(f_a2_rel)

    s2_demo_ds = DemoWindowGridDataset(s2_demo_clean["grid"], demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], range(0, n_train_ep), win_len=7)
    s2_fork_ds = ForkGridDataset(s2_f_ctx_g, s2_f_f1_g, s2_f_f2_g, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx)
    s2_dir = args.out_dir / "s2_vjepa2_wm"
    s2_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_tr_p1 = train_vjepa2_adapted_v3(s2_wm, s2_demo_ds, s2_fork_ds, scaler, s2_dir, epochs=args.s2_epochs_mid, resume_mode="none", device=device, seed=args.seed)
    s2_mid_sha = s2_tr_p1["checkpoint_meta"]["model_sha256"]
    s2_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_tr_p2 = train_vjepa2_adapted_v3(s2_wm, s2_demo_ds, s2_fork_ds, scaler, s2_dir, epochs=args.s2_epochs_end, resume_mode="auto", device=device, seed=args.seed + 1)
    s2_final_sha = s2_tr_p2["checkpoint_meta"]["model_sha256"]
    assert s2_tr_p2["resumed_from_epoch"] == args.s2_epochs_mid and s2_final_sha != s2_mid_sha
    assert encoder_bf16_checksum(vjepa_encoder) == vjepa_meta["encoder_frozen_param_sha256"], "V-JEPA2 ViT-g mutated!"

    # Extract teacher S2 latents across demos (Clean/OOD/Occ) & forks (train/val)
    s2_wm.eval()
    with torch.no_grad():
        def _enc_s2(grid_arr: np.ndarray) -> np.ndarray:
            return np.concatenate(
                [s2_wm.encode_grid(torch.from_numpy(grid_arr[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(grid_arr), 256)],
                axis=0,
            )

        z_s2_clean = _enc_s2(s2_demo_clean["grid"])
        z_s2_ood = _enc_s2(s2_demo_ood["grid"])
        z_s2_occ = _enc_s2(s2_demo_occ["grid"])
        z_s2_f_ctx = np.stack([_enc_s2(s2_f_ctx_g[:, t]) for t in range(H_f)], axis=1)
        z_s2_f1 = _enc_s2(s2_f_f1_g)
        z_s2_f2 = _enc_s2(s2_f_f2_g)

    s2_3d_probes = evaluate_3d_physical_probes(z_s2_clean, z_s2_ood, z_s2_occ, demos["phys_9d"], tr_end)

    # Evaluate S2 branch match across ALL 3 domains on val forks
    @torch.no_grad()
    def _eval_s2_forks(cg, f1g, f2g):
        fc = s2_wm.encode_grid(torch.from_numpy(cg).to(device).float())
        z1 = s2_wm.encode_grid(torch.from_numpy(f1g).to(device).float())
        z2 = s2_wm.encode_grid(torch.from_numpy(f2g).to(device).float())
        sa1 = torch.cat([torch.from_numpy(f_ctx_a_norm[va_f_idx]).to(device), torch.from_numpy(f_a1_norm[va_f_idx]).to(device).unsqueeze(1)], dim=1)
        sa2 = torch.cat([torch.from_numpy(f_ctx_a_norm[va_f_idx]).to(device), torch.from_numpy(f_a2_norm[va_f_idx]).to(device).unsqueeze(1)], dim=1)
        p1 = s2_wm.predict(fc, s2_wm.action_encoder(sa1))[:, -1].float()
        p2 = s2_wm.predict(fc, s2_wm.action_encoder(sa2))[:, -1].float()
        h = (((p1 - z1.float()).pow(2).mean(-1) + (p2 - z2.float()).pow(2).mean(-1)) < ((p1 - z2.float()).pow(2).mean(-1) + (p2 - z1.float()).pow(2).mean(-1))).cpu().numpy().astype(bool)
        cm = val_cube_div > 0.002
        return {
            "n_all": int(len(h)), "n_contact": int(np.sum(cm)),
            "match_all": round(float(np.mean(h)), 4), "match_all_hits": int(np.sum(h)),
            "match_contact": round(float(np.mean(h[cm])), 4) if np.any(cm) else 0.0,
            "match_contact_hits": int(np.sum(h[cm])) if np.any(cm) else 0,
            "hits_vec": [int(v) for v in h],
        }

    s2_fork_diag = {
        "clean_id": _eval_s2_forks(s2_f_ctx_g[va_f_idx], s2_f_f1_g[va_f_idx], s2_f_f2_g[va_f_idx]),
        "visual_ood": _eval_s2_forks(val_ctx_g_ood, val_f1_g_ood, val_f2_g_ood),
        "partial_occlusion": _eval_s2_forks(val_ctx_g_occ, val_f1_g_occ, val_f2_g_occ),
    }
    s2_vs_droid_stats = exact_paired_binary_stats(
        np.array(s2_fork_diag["clean_id"]["hits_vec"], dtype=bool),
        np.array(droid_eval["camera_extrinsic_cv__ctx1"]["hits_l1_vec"], dtype=bool),
    )

    # =========================================================================
    # 4B-2: Train S1-Standalone, S1-Distilled-v4 (Mech 4B-1), & V_S2 Critic (Mech 4B-2)
    # =========================================================================
    s1_std_demo_ds = S1DemoWindowDataset(dino_demo_clean, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], range(0, n_train_ep), win_len=7, s2_teacher_z=None)
    s1_std_fork_ds = S1ForkDataset(dino_f_ctx, dino_f_f1, dino_f_f2, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx)
    s1_dist_demo_ds = S1DemoWindowDataset(dino_demo_clean, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], range(0, n_train_ep), win_len=7, s2_teacher_z=z_s2_clean)
    s1_dist_fork_ds = S1ForkDataset(dino_f_ctx, dino_f_f1, dino_f_f2, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx, z_s2_f_ctx, z_s2_f1, z_s2_f2)

    s1_dir = args.out_dir / "s1_models"
    set_all_seeds(args.seed + 10)
    s1_standalone_wm = S1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False).to(device)
    s1_std_meta = train_s1_world_model(
        s1_standalone_wm, s1_std_demo_ds, s1_std_fork_ds, s1_dir / "s1_standalone_wm.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.0, seed=args.seed + 10, tag="s1_standalone",
    )
    set_all_seeds(args.seed + 10)
    s1_distilled_wm = S1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
    s1_dist_meta = train_s1_world_model(
        s1_distilled_wm, s1_dist_demo_ds, s1_dist_fork_ds, s1_dir / "s1_distilled_v4_wm.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.35, seed=args.seed + 10, tag="s1_distilled_v4",
    )
    assert module_state_checksum(dino_backbone) == dino_sha_before, "Frozen DINOv2-Small mutated!"

    @torch.no_grad()
    def _enc_s1(wm_obj: S1DINOv2WorldModel, tok_arr: np.ndarray) -> np.ndarray:
        wm_obj.eval()
        return np.concatenate(
            [wm_obj.encode_tokens(torch.from_numpy(tok_arr[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(tok_arr), 256)],
            axis=0,
        )

    z_s1_std_clean = _enc_s1(s1_standalone_wm, dino_demo_clean)
    z_s1_std_ood = _enc_s1(s1_standalone_wm, dino_demo_ood)
    z_s1_std_occ = _enc_s1(s1_standalone_wm, dino_demo_occ)
    z_s1_dist_clean = _enc_s1(s1_distilled_wm, dino_demo_clean)
    z_s1_dist_ood = _enc_s1(s1_distilled_wm, dino_demo_ood)
    z_s1_dist_occ = _enc_s1(s1_distilled_wm, dino_demo_occ)

    s1_std_3d_probes = evaluate_3d_physical_probes(z_s1_std_clean, z_s1_std_ood, z_s1_std_occ, demos["phys_9d"], tr_end)
    s1_dist_3d_probes = evaluate_3d_physical_probes(z_s1_dist_clean, z_s1_dist_ood, z_s1_dist_occ, demos["phys_9d"], tr_end)

    # Train calibrated System 2 latent progress critic V_S2 strictly on clean train episodes (0..n_train_ep-1)
    s2_critic, critic_meta = train_s2_progress_critic(
        s2_wm=s2_wm,
        z_s2_frames=z_s2_clean,
        demo_rel_act_norm=demo_rel_norm,
        ep_starts=demos["ep_starts"],
        ep_lengths=demos["ep_lengths"],
        n_train_ep=n_train_ep,
        device=device,
        out_ckpt=args.out_dir / "s2_progress_critic.safetensors",
        horizon=4,
        history_size=3,
        epochs=args.critic_epochs,
        seed=args.seed + 20,
    )

    # Train Equal-SNR (0.0800) PickCubeFlowPolicy heads for S1-Standalone, S1-Distilled-v4, & S2-Standalone
    flow_dir = args.out_dir / "flow_policies"
    fd_s1_std = build_pickcube_equal_snr_flow_data(z_s1_std_clean, demos["proprio_16d"], demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], chunk_size=args.chunk_size)
    fd_s1_dist = build_pickcube_equal_snr_flow_data(z_s1_dist_clean, demos["proprio_16d"], demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], chunk_size=args.chunk_size)
    fd_s2 = build_pickcube_equal_snr_flow_data(z_s2_clean, demos["proprio_16d"], demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], chunk_size=args.chunk_size)

    flow_s1_std, flow_s1_std_meta = train_pickcube_equal_snr_flow(fd_s1_std, args.chunk_size, args.flow_epochs, 256, 6e-4, 0.08, args.seed + 30, device, flow_dir / "flow_s1_standalone.safetensors", "flow_s1_std")
    flow_s1_dist, flow_s1_dist_meta = train_pickcube_equal_snr_flow(fd_s1_dist, args.chunk_size, args.flow_epochs, 256, 6e-4, 0.08, args.seed + 30, device, flow_dir / "flow_s1_distilled_v4.safetensors", "flow_s1_dist")
    flow_s2, flow_s2_meta = train_pickcube_equal_snr_flow(fd_s2, args.chunk_size, args.flow_epochs, 256, 6e-4, 0.08, args.seed + 30, device, flow_dir / "flow_s2_standalone.safetensors", "flow_s2")

    nt_s1_std = make_pickcube_norm_tensors(fd_s1_std, args.chunk_size, device)
    nt_s1_dist = make_pickcube_norm_tensors(fd_s1_dist, args.chunk_size, device)
    nt_s2 = make_pickcube_norm_tensors(fd_s2, args.chunk_size, device)

    # Calibrate dispersion threshold strictly on Clean validation split (85th percentile — zero test leakage!)
    flow_s1_std.eval()
    va_disps = []
    with torch.no_grad():
        va_zt_n = torch.from_numpy((fd_s1_std["va_zt"] - fd_s1_std["zt_mean"]) / fd_s1_std["zt_std"]).to(device)
        va_p_n = torch.from_numpy((fd_s1_std["va_p"] - fd_s1_std["p_mean"]) / fd_s1_std["p_std"]).to(device)
        g_cal = torch.Generator(device=device).manual_seed(args.seed + 99)
        for vi in range(0, min(len(va_zt_n), 200), 2):
            cn = flow_s1_std.sample_chunks(va_zt_n[vi : vi + 1], va_p_n[vi : vi + 1], num_samples=8, ode_steps=8, noise_scale=1.0, generator=g_cal)
            cr = denorm_q01_q99_torch(cn, nt_s1_std["q01"], nt_s1_std["q99"])
            va_disps.append(float(cr[:, :4, :7].std(dim=0).mean().item()))
    cal_disp_thresh = float(np.percentile(va_disps, 85))
    print(f"[phase4b] Calibrated S2 dispersion threshold (85th pct on val split) = {cal_disp_thresh:.5f}", flush=True)

    # =========================================================================
    # Closed-Loop Blind Evaluation: 4 Arms x 3 Shared Domains on seeds 8000..8047
    # =========================================================================
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    env = gym.make(
        "PickCube-v1",
        num_envs=1,
        obs_mode="rgbd",
        robot_uids="panda_wristcam",
        control_mode="pd_joint_pos",
        sim_backend="cpu",
        render_backend="gpu",
        sensor_configs=dict(width=224, height=224),
        max_episode_steps=args.max_macro_steps * args.action_repeat + 20,
    )

    eval_matrix: Dict[str, Dict[str, Any]] = {dom: {} for dom in THREE_DOMAINS}
    for dom in THREE_DOMAINS:
        for arm in FOUR_ARMS:
            print(f"[phase4b:eval] domain={dom} arm={arm} (seeds {test_seeds[0]}..{test_seeds[-1]})...", flush=True)
            if arm == "s1_standalone":
                res = evaluate_pickcube_arm_on_domain(
                    arm, dom, env, p4c, test_seeds, args.action_repeat, args.max_macro_steps, args.replan_every, 8, device,
                    dino_backbone=dino_backbone, s1_wm=s1_standalone_wm, s1_flow=flow_s1_std, s1_norm=nt_s1_std,
                )
            elif arm == "s1_distilled_v4":
                res = evaluate_pickcube_arm_on_domain(
                    arm, dom, env, p4c, test_seeds, args.action_repeat, args.max_macro_steps, args.replan_every, 8, device,
                    dino_backbone=dino_backbone, s1_wm=s1_distilled_wm, s1_flow=flow_s1_dist, s1_norm=nt_s1_dist,
                )
            elif arm == "s2_guided_s1":
                res = evaluate_pickcube_arm_on_domain(
                    arm, dom, env, p4c, test_seeds, args.action_repeat, args.max_macro_steps, args.replan_every, 8, device,
                    dino_backbone=dino_backbone, s1_wm=s1_standalone_wm, s1_flow=flow_s1_std, s1_norm=nt_s1_std,
                    vjepa_encoder=vjepa_encoder, s2_wm=s2_wm, s2_scaler=scaler, s2_critic=s2_critic,
                    k_s2=args.k_s2, s2_num_candidates=8, disp_thresh=cal_disp_thresh, jump_thresh=0.25,
                )
            else:
                res = evaluate_pickcube_arm_on_domain(
                    arm, dom, env, p4c, test_seeds, args.action_repeat, args.max_macro_steps, args.replan_every, 8, device,
                    vjepa_encoder=vjepa_encoder, s2_wm=s2_wm, s2_flow=flow_s2, s2_norm=nt_s2,
                )
            eval_matrix[dom][arm] = res
            print(
                f"  -> {dom}/{arm}: SR={res['success_rate']*100:.2f}% ({res['success_count']}/{len(test_seeds)}) "
                f"funnel=[R:{res['funnel']['reached_cube_rate']*100:.0f}% G:{res['funnel']['grasped_cube_rate']*100:.0f}% "
                f"L:{res['funnel']['lifted_cube_rate']*100:.0f}% S:{res['funnel']['solved_rate']*100:.0f}%] "
                f"dist={res['mean_final_cube_to_goal_dist_m']*100:.2f}cm lat={res['mean_step_latency_ms']:.2f}ms "
                f"s2_trig={res['s2_trigger_rate_pct']:.1f}%",
                flush=True,
            )
    env.close()

    # Complete 18-pair statistics matrix (ZERO omissions!)
    paired_stats = compute_phase4b_complete_paired_stats(eval_matrix, test_seeds)
    assert paired_stats["num_pairs_total"] == 18

    # Final frozen backbone bit-exact verification
    assert encoder_bf16_checksum(vjepa_encoder) == vjepa_meta["encoder_frozen_param_sha256"]
    assert module_state_checksum(dino_backbone) == dino_sha_before

    report = {
        "status": "PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "task": "PickCube-v1",
        "observation_contract": "base_camera_224x224_plus_pure_16d_proprio_zero_goal_image_zero_privileged_coords",
        "blind_test_seeds": [test_seeds[0], test_seeds[-1]],
        "num_eval": len(test_seeds),
        "datasets": {
            "demos_h5": str(args.demos_h5),
            "demos_sha256": demos_sha,
            "forks_h5": str(args.forks_h5),
            "forks_sha256": forks_sha,
        },
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch_version": torch.__version__,
            "torch_cuda": cuda_ver,
        },
        "backbones": {
            "vjepa2_s2": vjepa_meta,
            "dinov2_s1_weights_sha256": dino_backbone.weights_sha256,
            "dinov2_s1_frozen_param_sha256": dino_sha_before,
            "both_backbones_frozen_verified": True,
        },
        "exp_4b1_zeroshot_and_s2": {
            "raw_vjepa2_3d_probes": raw_3d_probes_pooled,
            "zeroshot_droid_forks": {k: {kk: vv for kk, vv in v.items() if kk != "hits_l1_vec"} for k, v in droid_eval.items()},
            "zeroshot_droid_cam_vs_world_stats": cam_vs_world_stats,
            "s2_train_phase1": s2_tr_p1,
            "s2_train_phase2_resume": s2_tr_p2,
            "s2_resume_auto_verified": True,
            "s2_3d_probes": s2_3d_probes,
            "s2_fork_diagnostics": {d: {kk: vv for kk, vv in v.items() if kk != "hits_vec"} for d, v in s2_fork_diag.items()},
            "s2_vs_zeroshot_droid_stats": s2_vs_droid_stats,
        },
        "exp_4b2_training": {
            "s1_standalone_wm": s1_std_meta,
            "s1_distilled_v4_wm": s1_dist_meta,
            "s1_standalone_3d_probes": s1_std_3d_probes,
            "s1_distilled_v4_3d_probes": s1_dist_3d_probes,
            "s2_progress_critic": critic_meta,
            "calibrated_s2_disp_thresh": round(cal_disp_thresh, 6),
            "flow_s1_standalone": flow_s1_std_meta,
            "flow_s1_distilled_v4": flow_s1_dist_meta,
            "flow_s2_standalone": flow_s2_meta,
        },
        "exp_4b2_closed_loop_matrix": eval_matrix,
        "exp_4b2_paired_stats_18": paired_stats,
        "checkpoints_sha256": {
            "vjepa2_ac_vitg_official_pt": vjepa_meta["ckpt_sha256"],
            "dinov2_small_safetensors": dino_backbone.weights_sha256,
            "s2_vjepa2_pickcube_ep50_safetensors": s2_final_sha,
            "s1_standalone_wm_safetensors": s1_std_meta["checkpoint_sha256"],
            "s1_distilled_v4_wm_safetensors": s1_dist_meta["checkpoint_sha256"],
            "s2_progress_critic_safetensors": critic_meta["checkpoint_sha256"],
            "flow_s1_standalone_safetensors": flow_s1_std_meta["checkpoint_sha256"],
            "flow_s1_distilled_v4_safetensors": flow_s1_dist_meta["checkpoint_sha256"],
            "flow_s2_standalone_safetensors": flow_s2_meta["checkpoint_sha256"],
        },
    }
    out_json = args.out_dir / "phase4b_s2s1_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[phase4b] ALL DONE in {report['elapsed_total_s']}s -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
