#!/usr/bin/env python3
"""Phase 4A Stage 1: Frozen Pretrained Backbones (DINOv2-Small / ResNet-18) x Multi-Step JEPA-v4 on PickCube-v1.

Commercial Compliance (HC-6):
  - DINOv2-Small (`facebook/dinov2-small`, Apache-2.0, `/scratch/embodied/hf_cache/dinov2-small`)
  - ResNet-18 (`torchvision` BSD-3-Clause / `timm` Apache-2.0, `/scratch/embodied/torch_cache/hub/checkpoints/resnet18_tv_in1k.pth`)
  - Upstream `lucas-maes/le-wm` (`ARPredictor`, `Embedder`, `MLP`, `SIGReg`, MIT @ `8edfeb33`)

Models trained/evaluated under 100% clean unaugmented frames (`training_frames_ood_augmented=False`,
`training_frames_occluded=False`) and zero blind-seed overlap (`3000..3499` vs `8000..8047`):
  1. `dinov2_fork_p4`          : Frozen DINOv2-Small + Spatial JEPA-v4 + Fork-Diff (`base_camera`)
  2. `dinov2_passive_p4`       : Equal-budget, equal-batch SIGReg Passive JEPA-v4 (`base_camera`, `alpha_fork=0`)
  3. `resnet18_fork_p4`        : Frozen ResNet-18 (7x7) + Spatial JEPA-v4 + Fork-Diff (`base_camera`)
  4. `dinov2_raw_p4`           : Non-strawman zero-WM-training orthogonal projection control (`base_camera`)
  5. `dinov2_dualview_fork_p4` : Explicit engineering gain arm — shared frozen DINOv2-Small on `base_camera + hand_camera`

Evaluates ALL 5 models across ALL 3 shared zero-shot domains (`clean_id`, `visual_ood`, `partial_occlusion`):
  - Counterfactual fork branch match (all val forks + active grasp/contact subset + per-stage approach/grasp/lift)
  - K=1..4 autoregressive rollout MSE
  - Latent health (`eff_rank`, Clean<->OOD & Clean<->Occ cosine stability)
  - Non-degenerate TRUE 3D physical Ridge probes (`cube_xyz` incl. true `cube_z`, `tcp_xyz`, `goal_xyz`) fit strictly
    on Clean training demos and evaluated zero-shot on Clean ID / Visual OOD / Partial Occlusion val demos.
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
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lewm_model import (
    LEWM_REPO_PATH,
    compute_latent_health_metrics,
    get_lewm_git_sha,
    ridge_probe_r2,
)
from maniskill_fork_jepa import (
    ActionStandardScaler,
    build_equal_batch_aux_sigreg_tensor,
    compute_fork_diff_loss,
    compute_relative_actions,
    exact_paired_binary_stats,
)
from phase4_eval_contract import (
    ACTION_DIM,
    ACTION_REPEAT,
    ENV_ID,
    EVAL_DOMAINS,
    IMG_SIZE,
    PHYS_9D_NAMES,
    apply_domain_to_array,
    assert_no_blind_seed_leakage,
    sha256_file,
)
from pretrained_jepa_v3 import (
    DEFAULT_DINOV2_DIR,
    DEFAULT_RESNET18_PATH,
    DINOv2RawSpatialProjector,
    FrozenPretrainedBackbone,
    SpatialAttentionProjector,
    module_state_checksum,
    preextract_backbone_tokens,
)

if str(LEWM_REPO_PATH) not in sys.path:
    sys.path.insert(0, str(LEWM_REPO_PATH))
from module import ARPredictor, Embedder, MLP, SIGReg  # noqa: E402


MODEL_SPECS_P4: Tuple[Tuple[str, str, bool, bool, bool], ...] = (
    # (name, backbone_type, use_fork, raw_control, dual_view)
    ("dinov2_fork_p4", "dinov2_small", True, False, False),
    ("dinov2_passive_p4", "dinov2_small", False, False, False),
    ("resnet18_fork_p4", "resnet18", True, False, False),
    ("dinov2_raw_p4", "dinov2_small", False, True, False),
    ("dinov2_dualview_fork_p4", "dinov2_small", True, False, True),
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dual-View Spatial Attention Fusion Projector (Full 16x16 on BOTH Cameras)
# ---------------------------------------------------------------------------

class DualViewSpatialFusionProjector(nn.Module):
    """Fuses full-resolution spatial-grid tokens from `base_camera` + `hand_camera` into 192-d latent (LayerNorm only)."""

    def __init__(
        self,
        token_dim: int,
        grid_hw: Tuple[int, int],
        has_cls_token: bool,
        embed_dim: int = 192,
        depth: int = 2,
        heads: int = 6,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.base_proj = SpatialAttentionProjector(
            token_dim=token_dim, grid_hw=grid_hw, has_cls_token=has_cls_token,
            embed_dim=embed_dim, depth=depth, heads=heads, dropout=dropout,
        )
        self.hand_proj = SpatialAttentionProjector(
            token_dim=token_dim, grid_hw=grid_hw, has_cls_token=has_cls_token,
            embed_dim=embed_dim, depth=depth, heads=heads, dropout=dropout,
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, base_tokens: torch.Tensor, hand_tokens: torch.Tensor) -> torch.Tensor:
        zb = self.base_proj(base_tokens)
        zh = self.hand_proj(hand_tokens)
        return self.fuse(torch.cat([zb, zh], dim=-1)) + 0.5 * (zb + zh)


class PretrainedJEPAv4(nn.Module):
    """Phase 4A Frozen Pretrained Visual Backbone + Single/Dual-View Spatial JEPA-v4 (Zero BatchNorm1d)."""

    def __init__(
        self,
        backbone_type: str,
        raw_control: bool = False,
        dual_view: bool = False,
        action_dim: int = ACTION_DIM,
        embed_dim: int = 192,
        history_size: int = 3,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        resnet18_path: Optional[Path] = DEFAULT_RESNET18_PATH,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.raw_control = raw_control
        self.dual_view = dual_view
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.history_size = history_size

        self.backbone = FrozenPretrainedBackbone(
            backbone_type=backbone_type,
            dinov2_dir=dinov2_dir,
            resnet18_path=resnet18_path,
            allow_random_init_for_unit_test=allow_random_init_for_unit_test,
        )
        if raw_control:
            assert backbone_type == "dinov2_small" and not dual_view
            self.projector: nn.Module = DINOv2RawSpatialProjector(
                token_dim=self.backbone.token_dim, grid_hw=self.backbone.grid_hw, embed_dim=embed_dim, seed=9400
            )
        elif dual_view:
            self.projector = DualViewSpatialFusionProjector(
                token_dim=self.backbone.token_dim,
                grid_hw=self.backbone.grid_hw,
                has_cls_token=self.backbone.has_cls_token,
                embed_dim=embed_dim,
                depth=2,
                heads=6,
                dropout=0.10,
            )
        else:
            self.projector = SpatialAttentionProjector(
                token_dim=self.backbone.token_dim,
                grid_hw=self.backbone.grid_hw,
                has_cls_token=self.backbone.has_cls_token,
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
            heads=16,
            mlp_dim=1024,
            dim_head=64,
            dropout=0.1,
            emb_dropout=0.0,
        )
        # Bug #4 Hygiene: LayerNorm pred_proj (zero BatchNorm1d)
        self.pred_proj = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=nn.LayerNorm,
        )

    def trainable_wm_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids and p.requires_grad]

    def encode_from_tokens(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = base_tokens.shape[:-2]
        flat_b = base_tokens.reshape(-1, base_tokens.shape[-2], base_tokens.shape[-1])
        if self.dual_view:
            assert hand_tokens is not None, "dual_view model requires hand_tokens"
            flat_h = hand_tokens.reshape(-1, hand_tokens.shape[-2], hand_tokens.shape[-1])
            emb = self.projector(flat_b, flat_h)
        else:
            emb = self.projector(flat_b)
        return emb.reshape(*orig_shape, self.embed_dim)

    def encode_pixels(
        self,
        base_rgb: torch.Tensor,
        hand_rgb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if base_rgb.ndim == 5:
            B, T = base_rgb.shape[:2]
            tok_b = self.backbone.extract_tokens(base_rgb.reshape(B * T, *base_rgb.shape[2:]))
            if self.dual_view:
                assert hand_rgb is not None, "dual_view model requires hand_rgb"
                tok_h = self.backbone.extract_tokens(hand_rgb.reshape(B * T, *hand_rgb.shape[2:]))
                return self.encode_from_tokens(tok_b, tok_h).reshape(B, T, self.embed_dim)
            return self.encode_from_tokens(tok_b).reshape(B, T, self.embed_dim)
        tok_b = self.backbone.extract_tokens(base_rgb)
        if self.dual_view:
            assert hand_rgb is not None, "dual_view model requires hand_rgb"
            tok_h = self.backbone.extract_tokens(hand_rgb)
            return self.encode_from_tokens(tok_b, tok_h)
        return self.encode_from_tokens(tok_b)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        B, T, D = emb.shape
        preds = self.predictor(emb, act_emb)
        return self.pred_proj(preds.reshape(B * T, D)).reshape(B, T, D)

    def rollout_from_latents(self, z_ctx: torch.Tensor, full_actions_norm: torch.Tensor) -> torch.Tensor:
        H_ctx = z_ctx.shape[1]
        H_plan = full_actions_norm.shape[1] - (H_ctx - 1)
        assert H_plan >= 1
        a_emb = self.action_encoder(full_actions_norm)
        emb = z_ctx
        for k in range(H_plan):
            emb_win = emb[:, -self.history_size :]
            t_win = emb_win.shape[1]
            a_end = (H_ctx - 1) + k + 1
            a_start = a_end - t_win
            pred_next = self.predict(emb_win, a_emb[:, a_start:a_end])[:, -1:]
            emb = torch.cat([emb, pred_next], dim=1)
        return emb[:, -1, :]

    def save_adapter_safetensors(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("backbone.")
        }
        safetensors_save(sd, str(path))
        return sha256_file(path)

    def load_adapter_safetensors(self, path: Path, strict: bool = True) -> None:
        sd = safetensors_load(str(path))
        missing, unexpected = self.load_state_dict(sd, strict=False)
        if strict:
            bad_missing = [k for k in missing if not k.startswith("backbone.")]
            assert not bad_missing and not unexpected, f"Adapter mismatch: missing={bad_missing}, unexpected={unexpected}"


# ---------------------------------------------------------------------------
# Pre-Extracted Token Datasets (Single-View & Dual-View)
# ---------------------------------------------------------------------------

class P4TokenDemoDataset(Dataset):
    def __init__(
        self,
        base_toks: torch.Tensor,
        hand_toks: Optional[torch.Tensor],
        norm_acts: np.ndarray,
        ep_starts: np.ndarray,
        ep_lengths: np.ndarray,
        history_size: int,
        rollout_steps: int,
        train_frac: float = 0.90,
    ):
        self.base_toks = base_toks
        self.hand_toks = hand_toks
        self.norm_acts = norm_acts.astype(np.float32)
        self.W = history_size + rollout_steps
        n_tr = int(len(ep_starts) * train_frac)
        self.indices: List[int] = []
        for ep in range(0, n_tr):
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(0, max(0, L - self.W + 1)):
                self.indices.append(s0 + t)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.indices[idx]
        item = {
            "base_tokens": self.base_toks[s : s + self.W],
            "actions": torch.from_numpy(self.norm_acts[s : s + self.W]),
        }
        if self.hand_toks is not None:
            item["hand_tokens"] = self.hand_toks[s : s + self.W]
        return item


class P4TokenForkDataset(Dataset):
    def __init__(
        self,
        ctx_b: torch.Tensor, f1_b: torch.Tensor, f2_b: torch.Tensor,
        ctx_h: Optional[torch.Tensor], f1_h: Optional[torch.Tensor], f2_h: Optional[torch.Tensor],
        ctx_act: np.ndarray, act1: np.ndarray, act2: np.ndarray,
    ):
        self.ctx_b, self.f1_b, self.f2_b = ctx_b, f1_b, f2_b
        self.ctx_h, self.f1_h, self.f2_h = ctx_h, f1_h, f2_h
        self.ctx_act = ctx_act.astype(np.float32)
        self.act1 = act1.astype(np.float32)
        self.act2 = act2.astype(np.float32)

    def __len__(self) -> int:
        return self.ctx_b.shape[0]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        out = {
            "ctx_base": self.ctx_b[i], "f1_base": self.f1_b[i], "f2_base": self.f2_b[i],
            "ctx_act": torch.from_numpy(self.ctx_act[i]),
            "act1": torch.from_numpy(self.act1[i]),
            "act2": torch.from_numpy(self.act2[i]),
        }
        if self.ctx_h is not None:
            out["ctx_hand"] = self.ctx_h[i]
            out["f1_hand"] = self.f1_h[i]
            out["f2_hand"] = self.f2_h[i]
        return out


class P4TokenPassiveDataset(Dataset):
    def __init__(
        self,
        ctx_b: torch.Tensor, f1_b: torch.Tensor, f2_b: torch.Tensor,
        ctx_act: np.ndarray, act1: np.ndarray, act2: np.ndarray,
    ):
        self.ctx_b = torch.cat([ctx_b, ctx_b], dim=0)
        self.fut_b = torch.cat([f1_b, f2_b], dim=0)
        self.ctx_act = np.concatenate([ctx_act, ctx_act], axis=0).astype(np.float32)
        self.act = np.concatenate([act1, act2], axis=0).astype(np.float32)

    def __len__(self) -> int:
        return self.ctx_b.shape[0]

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_base": self.ctx_b[i],
            "fut_base": self.fut_b[i],
            "ctx_act": torch.from_numpy(self.ctx_act[i]),
            "act": torch.from_numpy(self.act[i]),
        }


# ---------------------------------------------------------------------------
# End-to-End Pixel Evaluation across All 3 Domains (Clean ID / Visual OOD / Partial Occlusion)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_p4_forks_domain(
    model: PretrainedJEPAv4,
    sigreg: SIGReg,
    fork_dict: Dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[Dict[str, Any], np.ndarray, torch.Tensor]:
    model.eval()
    ctx_b = fork_dict["ctx_base"]
    f1_b, f2_b = fork_dict["f1_base"], fork_dict["f2_base"]
    ctx_h = fork_dict["ctx_hand"]
    f1_h, f2_h = fork_dict["f1_hand"], fork_dict["f2_hand"]
    ctx_act, act1, act2 = fork_dict["ctx_act"], fork_dict["act1"], fork_dict["act2"]
    f1_p9, f2_p9 = fork_dict["f1_phys_9d"], fork_dict["f2_phys_9d"]
    f1_gr, f2_gr = fork_dict["f1_grasped"], fork_dict["f2_grasped"]
    stages = fork_dict["fork_stage"]

    N, H = ctx_b.shape[0], ctx_b.shape[1]
    pred_mses, diff_mses, diff_coss, hits_l, cmask_l, z_l = [], [], [], [], [], []

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        cb = torch.from_numpy(ctx_b[i:j]).to(device)
        b1 = torch.from_numpy(f1_b[i:j]).to(device)
        b2 = torch.from_numpy(f2_b[i:j]).to(device)
        all_b = torch.cat([cb, b1.unsqueeze(1), b2.unsqueeze(1)], dim=1)
        all_h = None
        if model.dual_view:
            ch = torch.from_numpy(ctx_h[i:j]).to(device)
            h1 = torch.from_numpy(f1_h[i:j]).to(device)
            h2 = torch.from_numpy(f2_h[i:j]).to(device)
            all_h = torch.cat([ch, h1.unsqueeze(1), h2.unsqueeze(1)], dim=1)

        ca = torch.from_numpy(ctx_act[i:j]).to(device)
        a1 = torch.from_numpy(act1[i:j]).to(device)
        a2 = torch.from_numpy(act2[i:j]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.encode_pixels(all_b, all_h)
            c_emb, z1, z2 = emb[:, :H], emb[:, H].float(), emb[:, H + 1].float()
            p1 = model.predict(c_emb, model.action_encoder(torch.cat([ca, a1.unsqueeze(1)], dim=1)))[:, -1].float()
            p2 = model.predict(c_emb, model.action_encoder(torch.cat([ca, a2.unsqueeze(1)], dim=1)))[:, -1].float()

        pred_mses.append(float((0.5 * ((p1 - z1).pow(2).mean() + (p2 - z2).pow(2).mean())).item()))
        p_d, t_d = p1 - p2, z1 - z2
        diff_mses.append(float((p_d - t_d).pow(2).mean().item()))
        diff_coss.append(F.cosine_similarity(p_d, t_d, dim=-1).cpu().numpy())
        d_ok = (p1 - z1).pow(2).sum(dim=-1) + (p2 - z2).pow(2).sum(dim=-1)
        d_sw = (p1 - z2).pow(2).sum(dim=-1) + (p2 - z1).pow(2).sum(dim=-1)
        hits_l.append((d_ok < d_sw).cpu().numpy().astype(bool))
        cdiv = np.linalg.norm(f2_p9[i:j, :3] - f1_p9[i:j, :3], axis=-1)
        gflip = f1_gr[i:j] != f2_gr[i:j]
        cmask_l.append((cdiv > 0.002) | gflip)
        z_l.append(torch.cat([z1, z2], dim=0).cpu())

    z_all = torch.cat(z_l, dim=0)
    hits_vec = np.concatenate(hits_l)
    cos_vec = np.concatenate(diff_coss)
    cmask = np.concatenate(cmask_l)

    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(z_all.shape[0], generator=gen)
    health = compute_latent_health_metrics(z_all[perm], sigreg_module=sigreg, sigreg_batch_size=128)
    per_stage = {}
    for s_id, s_name in ((0, "approach"), (1, "grasp_contact"), (2, "lift_transport")):
        sm = stages == s_id
        per_stage[s_name] = {
            "count": int(np.sum(sm)),
            "match_acc": round(float(np.mean(hits_vec[sm])), 4) if np.any(sm) else 0.0,
        }
    return {
        "val_pred_mse": round(float(np.mean(pred_mses)), 6),
        "val_fork_diff_mse": round(float(np.mean(diff_mses)), 6),
        "val_fork_diff_cos": round(float(np.mean(cos_vec)), 4),
        "val_branch_match_acc": round(float(np.mean(hits_vec)), 4),
        "val_branch_match_hits": int(np.sum(hits_vec)),
        "val_total_forks": int(len(hits_vec)),
        "val_contact_fork_count": int(np.sum(cmask)),
        "val_contact_branch_match_hits": int(np.sum(hits_vec[cmask])) if np.any(cmask) else 0,
        "val_contact_branch_match_acc": round(float(np.mean(hits_vec[cmask])), 4) if np.any(cmask) else 0.0,
        "val_contact_fork_diff_cos": round(float(np.mean(cos_vec[cmask])), 4) if np.any(cmask) else 0.0,
        "per_stage_match": per_stage,
        **health,
    }, hits_vec, z_all


@torch.no_grad()
def eval_p4_rollout_domain(
    model: PretrainedJEPAv4,
    base_px: np.ndarray,
    hand_px: np.ndarray,
    norm_acts: np.ndarray,
    val_indices: List[int],
    history_size: int,
    rollout_steps: int,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    model.eval()
    W = history_size + rollout_steps
    per_k = [[] for _ in range(rollout_steps)]
    for i in range(0, len(val_indices), batch_size):
        idxs = val_indices[i : i + batch_size]
        b_arr = np.stack([base_px[s : s + W] for s in idxs], axis=0)
        a_arr = np.stack([norm_acts[s : s + W] for s in idxs], axis=0)
        b_t = torch.from_numpy(b_arr).to(device)
        h_t = torch.from_numpy(np.stack([hand_px[s : s + W] for s in idxs], axis=0)).to(device) if model.dual_view else None
        a_t = torch.from_numpy(a_arr).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.encode_pixels(b_t, h_t)
            aemb = model.action_encoder(a_t)
            roll = emb[:, :history_size]
            for k in range(rollout_steps):
                pred_k = model.predict(roll[:, -history_size:], aemb[:, k : k + history_size])[:, -1:]
                tgt_k = emb[:, history_size + k : history_size + k + 1]
                per_k[k].append(float((pred_k.float() - tgt_k.float()).pow(2).mean().item()))
                roll = torch.cat([roll, pred_k], dim=1)
    by_k = {f"k{k+1}": round(float(np.mean(per_k[k])), 6) for k in range(rollout_steps)}
    return {"val_rollout_mse_by_step": by_k, "val_rollout_mse_k4": by_k[f"k{rollout_steps}"]}


@torch.no_grad()
def eval_p4_3d_probes_three_domains(
    model: PretrainedJEPAv4,
    demo_base_px: np.ndarray,
    demo_hand_px: np.ndarray,
    val_base_by_domain: Dict[str, np.ndarray],
    val_hand_by_domain: Dict[str, np.ndarray],
    demo_phys_9d: np.ndarray,
    split_idx: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Fit Ridge strictly on Clean training demos; test zero-shot across Clean ID / Visual OOD / Partial Occlusion."""
    model.eval()

    def encode_all(b_arr: np.ndarray, h_arr: Optional[np.ndarray]) -> np.ndarray:
        zs = []
        for i in range(0, len(b_arr), 64):
            bt = torch.from_numpy(b_arr[i : i + 64]).to(device)
            ht = torch.from_numpy(h_arr[i : i + 64]).to(device) if (model.dual_view and h_arr is not None) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zs.append(model.encode_pixels(bt, ht).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    z_tr = encode_all(demo_base_px[:split_idx], demo_hand_px[:split_idx])
    y_tr = demo_phys_9d[:split_idx]
    y_va = demo_phys_9d[split_idx:]

    z_va_map = {
        dom: encode_all(val_base_by_domain[dom], val_hand_by_domain[dom])
        for dom in EVAL_DOMAINS
    }
    z_clean = torch.from_numpy(z_va_map["clean_id"])

    out: Dict[str, Any] = {
        "train_frames": int(split_idx),
        "val_frames": int(len(y_va)),
        "domains": {},
    }
    for dom in EVAL_DOMAINS:
        ze = z_va_map[dom]
        cos_sim = F.cosine_similarity(z_clean, torch.from_numpy(ze), dim=-1).numpy()
        p9 = ridge_probe_r2(z_tr, y_tr, ze, y_va, alpha=10.0)
        p9["per_dim_named"] = {n: v for n, v in zip(PHYS_9D_NAMES, p9["r2_per_dim"])}
        p6 = ridge_probe_r2(z_tr, y_tr[:, :6], ze, y_va[:, :6], alpha=10.0)
        p_cube = ridge_probe_r2(z_tr, y_tr[:, :3], ze, y_va[:, :3], alpha=10.0)
        p_goal = ridge_probe_r2(z_tr, y_tr[:, 6:9], ze, y_va[:, 6:9], alpha=10.0)
        out["domains"][dom] = {
            "clean_to_domain_cos_mean": round(float(np.mean(cos_sim)), 4),
            "clean_to_domain_cos_p10": round(float(np.percentile(cos_sim, 10)), 4),
            "probe_9d_full_3d": p9,
            "probe_6d_cube_tcp_3d": p6,
            "probe_3d_cube_xyz": p_cube,
            "probe_3d_goal_xyz": p_goal,
            "cube_z_r2": p9["per_dim_named"]["cube_z"],
        }
    return out


# ---------------------------------------------------------------------------
# Training Loop (Strict Equal Budget, 9-Bug Fixed, Frozen Backbone Checksum)
# ---------------------------------------------------------------------------

def train_p4_world_model(
    model_name: str,
    backbone_type: str,
    use_fork: bool,
    raw_control: bool,
    dual_view: bool,
    demo_ds: P4TokenDemoDataset,
    fork_ds: P4TokenForkDataset,
    passive_ds: P4TokenPassiveDataset,
    val_forks_by_domain: Dict[str, Dict[str, Any]],
    demo_base_px: np.ndarray,
    demo_hand_px: np.ndarray,
    val_demo_base_by_domain: Dict[str, np.ndarray],
    val_demo_hand_by_domain: Dict[str, np.ndarray],
    demo_norm_acts: np.ndarray,
    demo_phys_9d: np.ndarray,
    split_idx: int,
    val_demo_indices: List[int],
    history_size: int,
    rollout_steps: int,
    epochs: int,
    demo_batch_size: int,
    fork_batch_size: int,
    lr: float,
    alpha_fork: float,
    fork_cos_weight: float,
    idm_weight: float,
    sigreg_weight: float,
    seed: int,
    dinov2_dir: Path,
    resnet18_path: Path,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    set_all_seeds(seed)
    model = PretrainedJEPAv4(
        backbone_type=backbone_type,
        raw_control=raw_control,
        dual_view=dual_view,
        action_dim=ACTION_DIM,
        embed_dim=192,
        history_size=history_size,
        dinov2_dir=dinov2_dir,
        resnet18_path=resnet18_path,
    ).to(device)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    idm_head = nn.Sequential(
        nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, ACTION_DIM)
    ).to(device)

    bb_sha_before = module_state_checksum(model.backbone)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    total_future_seen = 0
    verified_aux_sig_shape: Optional[List[int]] = None
    history: List[Dict[str, float]] = []

    if not raw_control:
        demo_loader = DataLoader(demo_ds, batch_size=demo_batch_size, shuffle=True, drop_last=True, num_workers=0)
        aux_loader = DataLoader(
            fork_ds if use_fork else passive_ds,
            batch_size=fork_batch_size if use_fork else fork_batch_size * 2,
            shuffle=True, drop_last=True, num_workers=0,
        )
        train_params = model.trainable_wm_parameters() + list(idm_head.parameters())
        optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-4)
        total_steps = max(1, epochs * len(demo_loader))
        warmup_steps = max(1, int(0.08 * total_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        global_step = 0
        H = history_size
        K = rollout_steps

        for epoch in range(1, epochs + 1):
            model.train()
            assert not model.backbone.training and not model.backbone.net.training
            idm_head.train()
            aux_iter = iter(aux_loader)
            l_tot, l_bptt, l_aux, l_diff, l_sig, l_idm_d, l_idm_a = [], [], [], [], [], [], []
            eff_alpha = (alpha_fork * min(1.0, epoch / 6.0)) if use_fork else 0.0

            for demo_b in demo_loader:
                try:
                    aux_b = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_loader)
                    aux_b = next(aux_iter)

                d_base = demo_b["base_tokens"].to(device, non_blocking=True)
                d_hand = demo_b["hand_tokens"].to(device, non_blocking=True) if dual_view else None
                d_act = demo_b["actions"].to(device, non_blocking=True)
                ctx_act = aux_b["ctx_act"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_emb = model.encode_from_tokens(d_base, d_hand)
                    d_aemb = model.action_encoder(d_act)

                    # Bug #4: Teacher-forcing-free K=4 multi-step BPTT rollout
                    roll = d_emb[:, :H]
                    bptt_l = []
                    for k in range(K):
                        p_k = model.predict(roll[:, -H:], d_aemb[:, k : k + H])[:, -1:]
                        t_k = d_emb[:, H + k : H + k + 1].detach()
                        bptt_l.append((p_k.float() - t_k.float()).pow(2).mean())
                        roll = torch.cat([roll, p_k], dim=1)
                    demo_bptt_loss = torch.stack(bptt_l).mean()

                    idm_demo_loss = (
                        idm_head(torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1)) - d_act[:, :-1].float()
                    ).pow(2).mean()

                    if use_fork:
                        cb = aux_b["ctx_base"].to(device, non_blocking=True)
                        f1b = aux_b["f1_base"].to(device, non_blocking=True)
                        f2b = aux_b["f2_base"].to(device, non_blocking=True)
                        aux_b_tok = torch.cat([cb, f1b.unsqueeze(1), f2b.unsqueeze(1)], dim=1)
                        aux_h_tok = None
                        if dual_view:
                            ch = aux_b["ctx_hand"].to(device, non_blocking=True)
                            f1h = aux_b["f1_hand"].to(device, non_blocking=True)
                            f2h = aux_b["f2_hand"].to(device, non_blocking=True)
                            aux_h_tok = torch.cat([ch, f1h.unsqueeze(1), f2h.unsqueeze(1)], dim=1)
                        a1 = aux_b["act1"].to(device, non_blocking=True)
                        a2 = aux_b["act2"].to(device, non_blocking=True)
                        f_emb = model.encode_from_tokens(aux_b_tok, aux_h_tok)
                        f_ctx, z1, z2 = f_emb[:, :H], f_emb[:, H], f_emb[:, H + 1]
                        p1_f = model.predict(f_ctx, model.action_encoder(torch.cat([ctx_act, a1.unsqueeze(1)], dim=1)))[:, -1]
                        p2_f = model.predict(f_ctx, model.action_encoder(torch.cat([ctx_act, a2.unsqueeze(1)], dim=1)))[:, -1]
                        aux_pred_loss = 0.5 * (
                            (p1_f.float() - z1.float().detach()).pow(2).mean()
                            + (p2_f.float() - z2.float().detach()).pow(2).mean()
                        )
                        idm_aux_loss = 0.5 * (
                            (idm_head(torch.cat([f_ctx[:, -1].float(), z1.float()], dim=-1)) - a1.float()).pow(2).mean()
                            + (idm_head(torch.cat([f_ctx[:, -1].float(), z2.float()], dim=-1)) - a2.float()).pow(2).mean()
                        )
                        fork_diff_loss, _, _ = compute_fork_diff_loss(p1_f, p2_f, z1, z2, cos_weight=fork_cos_weight)
                        aux_sig_in = build_equal_batch_aux_sigreg_tensor(use_fork=True, z1=z1, z2=z2)
                        total_future_seen += int(cb.shape[0] * 2)
                    else:
                        cb = aux_b["ctx_base"].to(device, non_blocking=True)
                        fb = aux_b["fut_base"].to(device, non_blocking=True)
                        au = aux_b["act"].to(device, non_blocking=True)
                        f_emb = model.encode_from_tokens(torch.cat([cb, fb.unsqueeze(1)], dim=1))
                        f_ctx, z_fut = f_emb[:, :H], f_emb[:, H]
                        pu_f = model.predict(f_ctx, model.action_encoder(torch.cat([ctx_act, au.unsqueeze(1)], dim=1)))[:, -1]
                        aux_pred_loss = (pu_f.float() - z_fut.float().detach()).pow(2).mean()
                        idm_aux_loss = (
                            idm_head(torch.cat([f_ctx[:, -1].float(), z_fut.float()], dim=-1)) - au.float()
                        ).pow(2).mean()
                        fork_diff_loss = torch.zeros((), device=device, dtype=torch.float32)
                        aux_sig_in = build_equal_batch_aux_sigreg_tensor(use_fork=False, z_fut=z_fut)
                        total_future_seen += int(cb.shape[0])

                if verified_aux_sig_shape is None:
                    verified_aux_sig_shape = list(aux_sig_in.shape)
                    assert aux_sig_in.shape[1] == fork_batch_size * 2

                demo_sig_loss = sigreg(d_emb.float().transpose(0, 1))
                aux_sig_loss = sigreg(aux_sig_in)
                pred_loss = 0.5 * (demo_bptt_loss + aux_pred_loss)
                idm_loss = 0.5 * (idm_demo_loss + idm_aux_loss)
                sig_loss = 0.5 * (demo_sig_loss + aux_sig_loss)
                total_loss = pred_loss + eff_alpha * fork_diff_loss + sigreg_weight * sig_loss + idm_weight * idm_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                optimizer.step()
                scheduler.step()

                l_tot.append(float(total_loss.item()))
                l_bptt.append(float(demo_bptt_loss.item()))
                l_aux.append(float(aux_pred_loss.item()))
                l_diff.append(float(fork_diff_loss.item()))
                l_sig.append(float(sig_loss.item()))
                l_idm_d.append(float(idm_demo_loss.item()))
                l_idm_a.append(float(idm_aux_loss.item()))
                global_step += 1

            tot_m, sig_m = float(np.mean(l_tot)), float(np.mean(l_sig))
            row = {
                "epoch": epoch,
                "train_total_loss": round(tot_m, 5),
                "train_bptt_loss": round(float(np.mean(l_bptt)), 5),
                "train_aux_pred_loss": round(float(np.mean(l_aux)), 5),
                "train_fork_diff_loss": round(float(np.mean(l_diff)), 5),
                "train_sigreg_loss": round(sig_m, 5),
                "train_sigreg_share_pct": round((sigreg_weight * sig_m / max(tot_m, 1e-8)) * 100.0, 2),
                "train_idm_demo": round(float(np.mean(l_idm_d)), 4),
                "train_idm_aux": round(float(np.mean(l_idm_a)), 4),
            }
            history.append(row)
            if epoch in (1, 15, 30, epochs):
                print(
                    f"[p4_wm:{model_name}] ep={epoch:02d}/{epochs} tot={tot_m:.4f} bptt={row['train_bptt_loss']:.4f} "
                    f"fdiff={row['train_fork_diff_loss']:.4f} idm={row['train_idm_demo']:.3f}/{row['train_idm_aux']:.3f} "
                    f"sig={sig_m:.3f} ({row['train_sigreg_share_pct']:.1f}%)",
                    flush=True,
                )

    bb_sha_after = module_state_checksum(model.backbone)
    assert bb_sha_before == bb_sha_after, f"CRITICAL: Frozen backbone {backbone_type} mutated!"
    train_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    # Evaluate across ALL 3 domains from raw pixels
    fork_eval_by_domain: Dict[str, Any] = {}
    roll_eval_by_domain: Dict[str, Any] = {}
    hits_by_domain: Dict[str, np.ndarray] = {}

    for dom in EVAL_DOMAINS:
        fv, hv, _ = eval_p4_forks_domain(model, sigreg, val_forks_by_domain[dom], device)
        fork_eval_by_domain[dom] = fv
        hits_by_domain[dom] = hv

        # Assemble val demo full array view for rollout eval
        b_full = demo_base_px.copy()
        b_full[split_idx:] = val_demo_base_by_domain[dom]
        h_full = demo_hand_px.copy()
        h_full[split_idx:] = val_demo_hand_by_domain[dom]
        roll_eval_by_domain[dom] = eval_p4_rollout_domain(
            model, b_full, h_full, demo_norm_acts, val_demo_indices, history_size, rollout_steps, device
        )

    probes = eval_p4_3d_probes_three_domains(
        model, demo_base_px, demo_hand_px, val_demo_base_by_domain, val_demo_hand_by_domain, demo_phys_9d, split_idx, device
    )
    ckpt_sha = model.save_adapter_safetensors(ckpt_path)

    print(
        f"[p4_wm:{model_name}] EVAL | "
        f"ID bm={fork_eval_by_domain['clean_id']['val_branch_match_acc']*100:.1f}% 9D={probes['domains']['clean_id']['probe_9d_full_3d']['r2_mean']:.3f} (cube_z={probes['domains']['clean_id']['cube_z_r2']:.3f}) | "
        f"OOD bm={fork_eval_by_domain['visual_ood']['val_branch_match_acc']*100:.1f}% 9D={probes['domains']['visual_ood']['probe_9d_full_3d']['r2_mean']:.3f} | "
        f"OCC bm={fork_eval_by_domain['partial_occlusion']['val_branch_match_acc']*100:.1f}% 9D={probes['domains']['partial_occlusion']['probe_9d_full_3d']['r2_mean']:.3f} | "
        f"rank={fork_eval_by_domain['clean_id']['effective_rank']:.1f}",
        flush=True,
    )

    return {
        "model_name": model_name,
        "backbone_type": backbone_type,
        "backbone_license": model.backbone.license_spdx,
        "backbone_weights_sha256": model.backbone.weights_sha256,
        "backbone_checksum_before": bb_sha_before,
        "backbone_checksum_after": bb_sha_after,
        "backbone_frozen_unchanged": True,
        "dual_view": bool(dual_view),
        "raw_control": bool(raw_control),
        "use_fork": bool(use_fork),
        "epochs": 0 if raw_control else epochs,
        "future_transitions_seen": total_future_seen,
        "verified_aux_sigreg_shape": verified_aux_sig_shape,
        "final_train_sigreg_share_pct": history[-1]["train_sigreg_share_pct"] if history else 0.0,
        "train_seconds": round(train_s, 2),
        "peak_vram_mib": round(peak_mib, 1),
        "adapter_checkpoint_path": str(ckpt_path),
        "adapter_checkpoint_sha256": ckpt_sha,
        "fork_eval_by_domain": fork_eval_by_domain,
        "rollout_eval_by_domain": roll_eval_by_domain,
        "physical_3d_probes": probes,
        "history_tail": history[-5:],
    }, hits_by_domain


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4A Stage 1: PickCube-v1 Pretrained Backbone JEPA-v4")
    ap.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"))
    ap.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5"))
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--resnet18-path", type=Path, default=DEFAULT_RESNET18_PATH)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v4_local/stage1_wm"))
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--rollout-steps", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--demo-batch-size", type=int, default=48)
    ap.add_argument("--fork-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--alpha-fork", type=float, default=0.25)
    ap.add_argument("--fork-cos-weight", type=float, default=0.15)
    ap.add_argument("--idm-weight", type=float, default=0.50)
    ap.add_argument("--sigreg-weight", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=9400)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.demos_h5, "r") as f:
        demo_base_px = f["base_pixels"][:]
        demo_hand_px = f["hand_pixels"][:]
        demo_act_raw = f["actions"][:]
        demo_qpos = f["qpos"][:]
        demo_phys_9d = f["phys_9d"][:]
        ep_starts = f["ep_starts"][:]
        ep_lengths = f["ep_lengths"][:]
        ep_seeds = f["ep_seeds"][:]
        action_repeat = int(f.attrs.get("action_repeat", ACTION_REPEAT))
    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)

    with h5py.File(args.forks_h5, "r") as f:
        ctx_base = f["ctx_base_pixels"][:]
        ctx_hand = f["ctx_hand_pixels"][:]
        f1_base = f["fut1_base_pixels"][:]
        f2_base = f["fut2_base_pixels"][:]
        f1_hand = f["fut1_hand_pixels"][:]
        f2_hand = f["fut2_hand_pixels"][:]
        ctx_qpos = f["ctx_qpos"][:]
        ctx_act_raw = f["ctx_actions"][:]
        act1_raw = f["act1"][:]
        act2_raw = f["act2"][:]
        f1_phys_9d = f["fut1_phys_9d"][:]
        f2_phys_9d = f["fut2_phys_9d"][:]
        f1_grasped = f["fut1_is_grasped"][:]
        f2_grasped = f["fut2_is_grasped"][:]
        fork_stage = f["fork_stage"][:]
        fork_ep_ids = f["episode_id"][:]
        fork_seeds = f["ep_seeds"][:]
    assert_no_blind_seed_leakage(fork_seeds, enforce_train_range=True)

    # Bug #3: Relative joint deltas + training-split-only ActionStandardScaler
    demo_rel = compute_relative_actions(demo_act_raw, demo_qpos)
    ctx_rel = compute_relative_actions(ctx_act_raw, ctx_qpos[:, :-1, :])
    act1_rel = compute_relative_actions(act1_raw, ctx_qpos[:, -1, :])
    act2_rel = compute_relative_actions(act2_raw, ctx_qpos[:, -1, :])

    unique_eps = np.unique(fork_ep_ids)
    n_tr_fork_eps = int(len(unique_eps) * 0.78)
    tr_ep_set = set(unique_eps[:n_tr_fork_eps].tolist())
    tr_mask = np.array([e in tr_ep_set for e in fork_ep_ids], dtype=bool)
    va_mask = ~tr_mask

    n_tr_demo_ep = int(len(ep_starts) * 0.90)
    split_idx = int(ep_starts[n_tr_demo_ep])
    tr_rel_pool = np.concatenate(
        [demo_rel[:split_idx], ctx_rel[tr_mask].reshape(-1, ACTION_DIM), act1_rel[tr_mask], act2_rel[tr_mask]], axis=0
    )
    scaler = ActionStandardScaler.fit(tr_rel_pool)
    (args.out_dir / "action_scaler.json").write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")

    demo_norm = scaler.transform(demo_rel)
    ctx_norm = scaler.transform(ctx_rel)
    act1_norm = scaler.transform(act1_rel)
    act2_norm = scaler.transform(act2_rel)

    W = args.history_size + args.rollout_steps
    val_demo_indices = []
    for ep in range(n_tr_demo_ep, len(ep_starts)):
        s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
        for t in range(0, max(0, L - W + 1)):
            val_demo_indices.append(s0 + t)

    # Build deterministic 3-domain validation arrays (Clean ID / Visual OOD / Partial Occlusion)
    va_fork_ep = fork_ep_ids[va_mask]
    val_forks_by_domain: Dict[str, Dict[str, Any]] = {}
    for dom in EVAL_DOMAINS:
        val_forks_by_domain[dom] = {
            "ctx_base": apply_domain_to_array(ctx_base[va_mask], dom, va_fork_ep, camera="base_camera"),
            "f1_base": apply_domain_to_array(f1_base[va_mask], dom, va_fork_ep, camera="base_camera"),
            "f2_base": apply_domain_to_array(f2_base[va_mask], dom, va_fork_ep, camera="base_camera"),
            "ctx_hand": apply_domain_to_array(ctx_hand[va_mask], dom, va_fork_ep, camera="hand_camera"),
            "f1_hand": apply_domain_to_array(f1_hand[va_mask], dom, va_fork_ep, camera="hand_camera"),
            "f2_hand": apply_domain_to_array(f2_hand[va_mask], dom, va_fork_ep, camera="hand_camera"),
            "ctx_act": ctx_norm[va_mask], "act1": act1_norm[va_mask], "act2": act2_norm[va_mask],
            "f1_phys_9d": f1_phys_9d[va_mask], "f2_phys_9d": f2_phys_9d[va_mask],
            "f1_grasped": f1_grasped[va_mask], "f2_grasped": f2_grasped[va_mask],
            "fork_stage": fork_stage[va_mask],
        }

    va_demo_ep_ids = np.zeros((len(demo_base_px) - split_idx,), dtype=np.int32)
    for ep in range(n_tr_demo_ep, len(ep_starts)):
        s0 = int(ep_starts[ep]) - split_idx
        L = int(ep_lengths[ep])
        va_demo_ep_ids[s0 : s0 + L] = ep

    val_demo_base_by_domain = {
        dom: apply_domain_to_array(demo_base_px[split_idx:], dom, va_demo_ep_ids, camera="base_camera")
        for dom in EVAL_DOMAINS
    }
    val_demo_hand_by_domain = {
        dom: apply_domain_to_array(demo_hand_px[split_idx:], dom, va_demo_ep_ids, camera="hand_camera")
        for dom in EVAL_DOMAINS
    }

    # Pre-extract 100% clean frozen tokens once per backbone (DINOv2 base+hand, ResNet18 base)
    N_tr = int(np.sum(tr_mask))
    H = ctx_base.shape[1]
    token_cache: Dict[str, Dict[str, Any]] = {}

    for bb_type, need_hand in (("dinov2_small", True), ("resnet18", False)):
        t_ext = time.perf_counter()
        bb = FrozenPretrainedBackbone(bb_type, dinov2_dir=args.dinov2_dir, resnet18_path=args.resnet18_path)
        db = preextract_backbone_tokens(bb, demo_base_px, device, batch_size=64)
        cb = preextract_backbone_tokens(bb, ctx_base[tr_mask].reshape(N_tr * H, IMG_SIZE, IMG_SIZE, 3), device, batch_size=64).reshape(N_tr, H, -1, bb.token_dim)
        f1b = preextract_backbone_tokens(bb, f1_base[tr_mask], device, batch_size=64)
        f2b = preextract_backbone_tokens(bb, f2_base[tr_mask], device, batch_size=64)
        dh = ch = f1h = f2h = None
        if need_hand:
            dh = preextract_backbone_tokens(bb, demo_hand_px, device, batch_size=64)
            ch = preextract_backbone_tokens(bb, ctx_hand[tr_mask].reshape(N_tr * H, IMG_SIZE, IMG_SIZE, 3), device, batch_size=64).reshape(N_tr, H, -1, bb.token_dim)
            f1h = preextract_backbone_tokens(bb, f1_hand[tr_mask], device, batch_size=64)
            f2h = preextract_backbone_tokens(bb, f2_hand[tr_mask], device, batch_size=64)

        token_cache[bb_type] = {
            "demo_ds_single": P4TokenDemoDataset(db, None, demo_norm, ep_starts, ep_lengths, args.history_size, args.rollout_steps, 0.90),
            "fork_ds_single": P4TokenForkDataset(cb, f1b, f2b, None, None, None, ctx_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask]),
            "passive_ds_single": P4TokenPassiveDataset(cb, f1b, f2b, ctx_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask]),
        }
        if need_hand:
            token_cache[bb_type]["demo_ds_dual"] = P4TokenDemoDataset(db, dh, demo_norm, ep_starts, ep_lengths, args.history_size, args.rollout_steps, 0.90)
            token_cache[bb_type]["fork_ds_dual"] = P4TokenForkDataset(cb, f1b, f2b, ch, f1h, f2h, ctx_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask])
        print(
            f"[p4_wm] Pre-extracted frozen {bb_type} tokens (hand={need_hand}) in {time.perf_counter()-t_ext:.1f}s "
            f"(demo_wins={len(token_cache[bb_type]['demo_ds_single'])}, tr_forks={N_tr})",
            flush=True,
        )
        del bb
        torch.cuda.empty_cache()

    models_out: Dict[str, Any] = {}
    hits_by_model_domain: Dict[str, Dict[str, np.ndarray]] = {}

    for m_name, bb_type, use_fork, raw_ctrl, dual_view in MODEL_SPECS_P4:
        d_ds = token_cache[bb_type]["demo_ds_dual"] if dual_view else token_cache[bb_type]["demo_ds_single"]
        f_ds = token_cache[bb_type]["fork_ds_dual"] if dual_view else token_cache[bb_type]["fork_ds_single"]
        p_ds = token_cache[bb_type]["passive_ds_single"]

        res, hmap = train_p4_world_model(
            model_name=m_name,
            backbone_type=bb_type,
            use_fork=use_fork,
            raw_control=raw_ctrl,
            dual_view=dual_view,
            demo_ds=d_ds,
            fork_ds=f_ds,
            passive_ds=p_ds,
            val_forks_by_domain=val_forks_by_domain,
            demo_base_px=demo_base_px,
            demo_hand_px=demo_hand_px,
            val_demo_base_by_domain=val_demo_base_by_domain,
            val_demo_hand_by_domain=val_demo_hand_by_domain,
            demo_norm_acts=demo_norm,
            demo_phys_9d=demo_phys_9d,
            split_idx=split_idx,
            val_demo_indices=val_demo_indices,
            history_size=args.history_size,
            rollout_steps=args.rollout_steps,
            epochs=args.epochs,
            demo_batch_size=args.demo_batch_size,
            fork_batch_size=args.fork_batch_size,
            lr=args.lr,
            alpha_fork=args.alpha_fork,
            fork_cos_weight=args.fork_cos_weight,
            idm_weight=args.idm_weight,
            sigreg_weight=args.sigreg_weight,
            seed=args.seed,
            dinov2_dir=args.dinov2_dir,
            resnet18_path=args.resnet18_path,
            device=device,
            ckpt_path=args.out_dir / f"{m_name}.safetensors",
        )
        models_out[m_name] = res
        hits_by_model_domain[m_name] = hmap

    # Verify exact equal budget & equal SIGReg batch across all 4 trained models
    assert models_out["dinov2_fork_p4"]["future_transitions_seen"] == models_out["dinov2_passive_p4"]["future_transitions_seen"]
    assert models_out["dinov2_fork_p4"]["verified_aux_sigreg_shape"] == models_out["dinov2_passive_p4"]["verified_aux_sigreg_shape"]

    # Exhaustive C(5,2)=10 branch-match paired stats per domain
    names = [s[0] for s in MODEL_SPECS_P4]
    branch_stats: Dict[str, Dict[str, Any]] = {dom: {} for dom in EVAL_DOMAINS}
    for dom in EVAL_DOMAINS:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                branch_stats[dom][f"{a}__vs__{b}"] = exact_paired_binary_stats(
                    hits_by_model_domain[a][dom], hits_by_model_domain[b][dom]
                )

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": ENV_ID,
        "img_size": IMG_SIZE,
        "unified_action_repeat": action_repeat,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "action_scaler": scaler.to_dict(),
        "split": {
            "demo_train_episodes": n_tr_demo_ep,
            "demo_val_episodes": int(len(ep_starts) - n_tr_demo_ep),
            "demo_seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
            "train_forks": int(np.sum(tr_mask)),
            "val_forks": int(np.sum(va_mask)),
            "fork_seed_range": [int(fork_seeds.min()), int(fork_seeds.max())],
            "equal_future_frame_budget": True,
            "equal_sigreg_batch": True,
        },
        "models": models_out,
        "branch_match_paired_stats_by_domain": branch_stats,
    }
    out_json = args.out_dir / "phase4a_stage1_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p4_wm] Saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
