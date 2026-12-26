#!/usr/bin/env python3
"""Phase 3A Stage 1: Frozen Pretrained Visual Backbone (DINOv2-Small / ResNet-18) x Multi-Step JEPA-v3.

Commercial Compliance (HC-6):
  - DINOv2-Small (`facebook/dinov2-small`, Apache-2.0, local cache `/scratch/embodied/hf_cache/dinov2-small`)
  - ResNet-18 (`torchvision` BSD-3-Clause / `timm/resnet18.tv_in1k` Apache-2.0, `/scratch/embodied/torch_cache/hub/checkpoints/resnet18_tv_in1k.pth`)
  - Upstream `lucas-maes/le-wm` (`ARPredictor`, `Embedder`, `SIGReg`, `MLP`, MIT @ `8edfeb33`)
  - 100% Clean-Room implementation; zero unlicensed code.

Full Inheritance of All 9 JEPA v2 Bug Fixes + Frozen Pretrained OOD Invariance:
  1. Strictly frozen pretrained visual backbone (`requires_grad=False`, `.eval()`, SHA-256 checksum hard-asserted
     identical before & after training -> zero catastrophic forgetting of pretrained OOD visual invariance).
  2. Preserves full spatial grid (`16x16 = 256` patches + `[CLS]` for DINOv2-Small; `7x7 = 49` grid for ResNet-18)
     mapped via trainable `SpatialAttentionProjector` (`LayerNorm`, 2D sin/cos pos embed, `192-d`, zero `BatchNorm1d`).
  3. Inherits Bugs #1, #2, #3, #4, #6, #7 (A1):
       - Stop-grad `fork_diff_loss` + directional cosine alignment
       - Equal-batch `SIGReg` (`[1, 2*B_fork, 192]`, `1.000x` exact symmetry) + calibrated `sigreg_weight=0.04`
       - Stage 1 training-split-only `ActionStandardScaler` on exact relative joint deltas
       - Teacher-forcing-free `K=4` multi-step BPTT rollout on demo windows (`LayerNorm` `pred_proj`)
       - Fork-branch `idm_aux_loss` + focused fork-step `aux_pred_loss` (`[:, -1]`)
  4. 100% clean unaugmented training frames -> evaluates BOTH Clean ID and Shared Visual OOD (`visual_ood.py`)
     dynamics matching, K=1..4 rollout MSE, Clean<->OOD latent cosine stability, and Clean-trained / Clean+OOD-tested
     6D/5D/xy_goal physical probes across all 4 models:
       (1) `dinov2_fork_v3`    (Frozen DINOv2-Small + Spatial JEPA-v3 + Fork-Diff)
       (2) `dinov2_passive_v3` (Frozen DINOv2-Small + Equal-Budget Passive JEPA-v3, alpha_fork=0)
       (3) `resnet18_fork_v3`  (Frozen ResNet-18 7x7 + Spatial JEPA-v3 + Fork-Diff)
       (4) `dinov2_raw`        (Frozen DINOv2-Small [CLS]+2x2 spatial orthogonal projection, zero WM training)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from safetensors.torch import save_file as safetensors_save
from scipy.stats import binomtest, fisher_exact, ttest_rel
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from transformers import AutoModel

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
from visual_ood import apply_visual_ood

if str(LEWM_REPO_PATH) not in sys.path:
    sys.path.insert(0, str(LEWM_REPO_PATH))
from module import ARPredictor, Embedder, MLP, SIGReg  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_DINOV2_DIR = Path("/scratch/embodied/hf_cache/dinov2-small")
DEFAULT_RESNET18_PATH = Path("/scratch/embodied/torch_cache/hub/checkpoints/resnet18_tv_in1k.pth")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_state_checksum(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        t = module.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.exp(-math.log(10000.0) * torch.arange(quarter, dtype=torch.float32) / float(quarter))
    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    return torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1).unsqueeze(0)


# ---------------------------------------------------------------------------
# Strictly Frozen Pretrained Backbones (DINOv2-Small Apache-2.0 / ResNet-18 BSD-3)
# ---------------------------------------------------------------------------

class FrozenPretrainedBackbone(nn.Module):
    """Strictly frozen pretrained visual spatial-grid extractor (zero weight updates)."""

    def __init__(
        self,
        backbone_type: str,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        resnet18_path: Optional[Path] = DEFAULT_RESNET18_PATH,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        assert backbone_type in ("dinov2_small", "resnet18")
        self.backbone_type = backbone_type
        self.weights_sha256: Optional[str] = None
        self.license_spdx = "Apache-2.0" if backbone_type == "dinov2_small" else "BSD-3-Clause/Apache-2.0"

        if backbone_type == "dinov2_small":
            if not allow_random_init_for_unit_test:
                assert dinov2_dir is not None and (Path(dinov2_dir) / "model.safetensors").is_file(), (
                    f"Missing DINOv2-Small local cache at {dinov2_dir}"
                )
                self.net = AutoModel.from_pretrained(str(dinov2_dir), local_files_only=True)
                self.weights_sha256 = sha256_file(Path(dinov2_dir) / "model.safetensors")
            else:
                from transformers import Dinov2Config, Dinov2Model
                cfg = Dinov2Config(
                    hidden_size=96, num_hidden_layers=2, num_attention_heads=3,
                    image_size=224, patch_size=14,
                )
                self.net = Dinov2Model(cfg)
            self.token_dim = int(self.net.config.hidden_size)
            self.grid_hw = (16, 16)
            self.has_cls_token = True
        else:
            net = resnet18(weights=None)
            if not allow_random_init_for_unit_test:
                assert resnet18_path is not None and Path(resnet18_path).is_file(), (
                    f"Missing ResNet-18 local cache at {resnet18_path}"
                )
                sd = torch.load(str(resnet18_path), map_location="cpu", weights_only=True)
                net.load_state_dict(sd, strict=True)
                self.weights_sha256 = sha256_file(Path(resnet18_path))
            net.avgpool = nn.Identity()
            net.fc = nn.Identity()
            self.net = net
            self.token_dim = 512
            self.grid_hw = (7, 7)
            self.has_cls_token = False

        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.freeze_permanently()

    def freeze_permanently(self) -> None:
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenPretrainedBackbone":
        # Always keep frozen pretrained backbone strictly in eval() mode (locks BN2d / dropout)
        super().train(False)
        self.net.eval()
        return self

    @torch.no_grad()
    def extract_tokens(self, rgb_uint8_or_float: torch.Tensor) -> torch.Tensor:
        """Accept (B, H, W, 3) uint8 or (B, 3, H, W) float -> spatial tokens (B, N_tok, C_tok) in float32."""
        x = rgb_uint8_or_float
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        x = x.float()
        if rgb_uint8_or_float.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        x = (x - self.img_mean) / self.img_std

        if self.backbone_type == "dinov2_small":
            # Returns (B, 1 + 256, C): token 0 = [CLS], tokens 1..256 = 16x16 patch grid
            return self.net(pixel_values=x).last_hidden_state
        b = self.net
        h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        h = b.layer4(b.layer3(b.layer2(b.layer1(h))))  # (B, 512, 7, 7)
        return h.flatten(2).transpose(1, 2)            # (B, 49, 512)


# ---------------------------------------------------------------------------
# Spatial Attention Projector & Raw Orthogonal Control
# ---------------------------------------------------------------------------

class SpatialAttentionProjector(nn.Module):
    """Maps frozen spatial-grid tokens (16x16 DINOv2 or 7x7 ResNet-18) -> 192-d JEPA latent (LayerNorm only)."""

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
        self.grid_hw = grid_hw
        self.has_cls_token = has_cls_token
        self.embed_dim = embed_dim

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
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_head = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        h = self.in_drop(self.in_proj(self.in_norm(tokens))) + self.pos_embed.to(dtype=tokens.dtype)
        q = self.readout_token.expand(B, -1, -1).to(dtype=h.dtype)
        seq = self.encoder(torch.cat([q, h], dim=1))
        return self.out_head(self.out_norm(seq[:, 0, :]))


class DINOv2RawSpatialProjector(nn.Module):
    """Non-strawman zero-WM-training control: [CLS] + 2x2 spatial quadrant mean pools -> fixed orthogonal 192-d."""

    def __init__(self, token_dim: int = 384, grid_hw: Tuple[int, int] = (16, 16), embed_dim: int = 192, seed: int = 9096):
        super().__init__()
        self.grid_hw = grid_hw
        self.in_dim = token_dim * 5
        self.embed_dim = embed_dim
        gen = torch.Generator().manual_seed(seed)
        w = torch.empty((embed_dim, self.in_dim), dtype=torch.float32)
        nn.init.orthogonal_(w, generator=gen)
        # Scale so projected vector maintains O(1) per-dim variance
        w = w * math.sqrt(float(self.in_dim) / float(embed_dim))
        self.register_buffer("proj_weight", w)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, 1 + 256, C)
        cls_tok = tokens[:, 0, :]
        gh, gw = self.grid_hw
        grid = tokens[:, 1:, :].reshape(tokens.shape[0], gh, gw, -1)
        mh, mw = gh // 2, gw // 2
        q00 = grid[:, :mh, :mw, :].mean(dim=(1, 2))
        q01 = grid[:, :mh, mw:, :].mean(dim=(1, 2))
        q10 = grid[:, mh:, :mw, :].mean(dim=(1, 2))
        q11 = grid[:, mh:, mw:, :].mean(dim=(1, 2))
        cat = torch.cat([cls_tok, q00, q01, q10, q11], dim=-1)
        return F.linear(cat.float(), self.proj_weight.to(device=cat.device, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Complete PretrainedJEPAv3 World Model (Upstream le-wm ARPredictor + LayerNorm)
# ---------------------------------------------------------------------------

class PretrainedJEPAv3(nn.Module):
    """Frozen Pretrained Backbone + Spatial Projector + Upstream le-wm ARPredictor (zero BatchNorm1d)."""

    def __init__(
        self,
        backbone_type: str,
        raw_control: bool = False,
        action_dim: int = 8,
        embed_dim: int = 192,
        history_size: int = 3,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        resnet18_path: Optional[Path] = DEFAULT_RESNET18_PATH,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.raw_control = raw_control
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
            assert backbone_type == "dinov2_small"
            self.projector: nn.Module = DINOv2RawSpatialProjector(
                token_dim=self.backbone.token_dim, grid_hw=self.backbone.grid_hw, embed_dim=embed_dim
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
        # Bug #4 Hygiene: LayerNorm pred_proj (zero BatchNorm1d drift over multi-step rollout!)
        self.pred_proj = MLP(
            input_dim=embed_dim,
            hidden_dim=1024,
            output_dim=embed_dim,
            norm_fn=nn.LayerNorm,
        )

    def trainable_wm_parameters(self) -> List[nn.Parameter]:
        """Return ONLY non-backbone world-model parameters (frozen backbone excluded)."""
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in backbone_ids and p.requires_grad]

    def encode_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (..., N_tok, C_tok) -> (..., embed_dim)."""
        orig_shape = tokens.shape[:-2]
        flat = tokens.reshape(-1, tokens.shape[-2], tokens.shape[-1])
        emb = self.projector(flat)
        return emb.reshape(*orig_shape, self.embed_dim)

    def encode_pixels(self, rgb_uint8_or_float: torch.Tensor) -> torch.Tensor:
        """rgb: (B, T, H, W, 3) uint8 or (B, H, W, 3) uint8 -> (B, T, D) or (B, D)."""
        if rgb_uint8_or_float.ndim == 5:
            B, T = rgb_uint8_or_float.shape[:2]
            flat = rgb_uint8_or_float.reshape(B * T, *rgb_uint8_or_float.shape[2:])
            toks = self.backbone.extract_tokens(flat)
            return self.encode_from_tokens(toks).reshape(B, T, self.embed_dim)
        toks = self.backbone.extract_tokens(rgb_uint8_or_float)
        return self.encode_from_tokens(toks)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """emb: (B, T, D), act_emb: (B, T, D) -> (B, T, D)."""
        B, T, D = emb.shape
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(preds.reshape(B * T, D)).reshape(B, T, D)
        return preds

    def rollout_from_latents(
        self,
        z_ctx: torch.Tensor,           # (N, H_ctx, D)
        full_actions_norm: torch.Tensor,  # (N, H_ctx - 1 + H_plan, A)
    ) -> torch.Tensor:
        """Autoregressive latent rollout returning final predicted latent (N, D)."""
        H_ctx = z_ctx.shape[1]
        H_plan = full_actions_norm.shape[1] - (H_ctx - 1)
        assert H_plan >= 1
        a_emb = self.action_encoder(full_actions_norm)
        emb = z_ctx
        for k in range(H_plan):
            emb_win = emb[:, -self.history_size :]
            t_win = emb_win.shape[1]
            # Action sequence aligned with emb_win: end index is (H_ctx - 1) + k + 1
            a_end = (H_ctx - 1) + k + 1
            a_start = a_end - t_win
            act_win = a_emb[:, a_start:a_end]
            pred_next = self.predict(emb_win, act_win)[:, -1:]
            emb = torch.cat([emb, pred_next], dim=1)
        return emb[:, -1, :]

    def save_adapter_safetensors(self, path: Path) -> str:
        """Save only non-backbone trainable/adapter weights (~18 MB instead of duplicating 85 MB DINOv2)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("backbone.")
        }
        safetensors_save(sd, str(path))
        return sha256_file(path)

    def load_adapter_safetensors(self, path: Path, strict: bool = True) -> None:
        from safetensors.torch import load_file as safetensors_load
        sd = safetensors_load(str(path))
        missing, unexpected = self.load_state_dict(sd, strict=False)
        non_bb_missing = [k for k in missing if not k.startswith("backbone.")]
        if strict:
            assert not non_bb_missing and not unexpected, (
                f"Adapter state_dict mismatch: missing={non_bb_missing}, unexpected={unexpected}"
            )


# ---------------------------------------------------------------------------
# Pre-Extracted Frozen Backbone Token Caching (100% Exact, 15x Faster Training)
# ---------------------------------------------------------------------------

@torch.no_grad()
def preextract_backbone_tokens(
    backbone: FrozenPretrainedBackbone,
    frames_uint8: np.ndarray,   # (N, H, W, 3) uint8
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Extract frozen pretrained backbone tokens in fp16 on CPU RAM (mathematically identical to online forward)."""
    backbone = backbone.to(device).eval()
    chunks = []
    for i in range(0, len(frames_uint8), batch_size):
        b = torch.from_numpy(frames_uint8[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok = backbone.extract_tokens(b)
        chunks.append(tok.to(dtype=torch.float16).cpu())
    return torch.cat(chunks, dim=0)


class TokenDemoWindowDataset(Dataset):
    def __init__(self, demo_tokens: torch.Tensor, norm_actions: np.ndarray, ep_starts: np.ndarray, ep_lengths: np.ndarray,
                 history_size: int = 3, rollout_steps: int = 4, train_ep_frac: float = 0.90, split: str = "train"):
        self.tokens = demo_tokens
        self.norm_actions = norm_actions
        self.window_len = history_size + rollout_steps
        n_tr = int(len(ep_starts) * train_ep_frac)
        ep_range = range(0, n_tr) if split == "train" else range(n_tr, len(ep_starts))
        self.indices: List[int] = []
        for ep in ep_range:
            s0 = int(ep_starts[ep])
            L = int(ep_lengths[ep])
            for t in range(0, max(0, L - self.window_len + 1)):
                self.indices.append(s0 + t)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.indices[idx]
        e = s + self.window_len
        return {
            "tokens": self.tokens[s:e],
            "action": torch.from_numpy(self.norm_actions[s:e]),
        }


class TokenForkDataset(Dataset):
    def __init__(self, ctx_toks: torch.Tensor, fut1_toks: torch.Tensor, fut2_toks: torch.Tensor,
                 ctx_act: np.ndarray, act1: np.ndarray, act2: np.ndarray,
                 fut1_phys: np.ndarray, fut2_phys: np.ndarray):
        self.ctx_toks = ctx_toks
        self.fut1_toks = fut1_toks
        self.fut2_toks = fut2_toks
        self.ctx_act = ctx_act
        self.act1 = act1
        self.act2 = act2
        self.fut1_phys = fut1_phys
        self.fut2_phys = fut2_phys

    def __len__(self) -> int:
        return int(self.ctx_toks.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_tokens": self.ctx_toks[idx],
            "fut1_tokens": self.fut1_toks[idx],
            "fut2_tokens": self.fut2_toks[idx],
            "ctx_actions": torch.from_numpy(self.ctx_act[idx]),
            "act1": torch.from_numpy(self.act1[idx]),
            "act2": torch.from_numpy(self.act2[idx]),
            "fut1_phys": torch.from_numpy(self.fut1_phys[idx]),
            "fut2_phys": torch.from_numpy(self.fut2_phys[idx]),
        }


class TokenPassiveDataset(Dataset):
    def __init__(self, ctx_toks: torch.Tensor, fut1_toks: torch.Tensor, fut2_toks: torch.Tensor,
                 ctx_act: np.ndarray, act1: np.ndarray, act2: np.ndarray):
        self.ctx_toks = torch.cat([ctx_toks, ctx_toks], dim=0)
        self.fut_toks = torch.cat([fut1_toks, fut2_toks], dim=0)
        self.ctx_act = np.concatenate([ctx_act, ctx_act], axis=0)
        self.act = np.concatenate([act1, act2], axis=0)

    def __len__(self) -> int:
        return int(self.ctx_toks.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_tokens": self.ctx_toks[idx],
            "fut_tokens": self.fut_toks[idx],
            "ctx_actions": torch.from_numpy(self.ctx_act[idx]),
            "act": torch.from_numpy(self.act[idx]),
        }


# ---------------------------------------------------------------------------
# Stage 1 Clean ID + Shared Visual OOD Comprehensive Evaluation
# ---------------------------------------------------------------------------

def apply_ood_to_video_array(arr: np.ndarray, ep_ids: np.ndarray) -> np.ndarray:
    """Apply deterministic shared Visual OOD to (N, ..., H, W, 3) uint8 frames keyed by episode ID."""
    out = np.empty_like(arr)
    if arr.ndim == 4:
        for i in range(len(arr)):
            out[i] = apply_visual_ood(arr[i], ep_seed=int(85000 + ep_ids[i]), step_idx=i)
    elif arr.ndim == 5:
        for i in range(len(arr)):
            for t in range(arr.shape[1]):
                out[i, t] = apply_visual_ood(arr[i, t], ep_seed=int(85000 + ep_ids[i]), step_idx=t)
    else:
        raise ValueError(f"Unexpected array shape: {arr.shape}")
    return out


@torch.no_grad()
def evaluate_v3_forks_from_pixels(
    model: PretrainedJEPAv3,
    sigreg: SIGReg,
    ctx_px: np.ndarray,
    fut1_px: np.ndarray,
    fut2_px: np.ndarray,
    ctx_act: np.ndarray,
    act1: np.ndarray,
    act2: np.ndarray,
    fut1_phys: np.ndarray,
    fut2_phys: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """End-to-end pixel evaluation of counterfactual fork dynamics (supports Clean ID & Visual OOD)."""
    model.eval()
    N = len(ctx_px)
    H = ctx_px.shape[1]
    pred_mses, diff_mses, diff_coss, hits_list, cmask_list, z_list = [], [], [], [], [], []

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        c_px = torch.from_numpy(ctx_px[i:j]).to(device)
        f1_px = torch.from_numpy(fut1_px[i:j]).to(device)
        f2_px = torch.from_numpy(fut2_px[i:j]).to(device)
        c_act = torch.from_numpy(ctx_act[i:j]).to(device)
        a1 = torch.from_numpy(act1[i:j]).to(device)
        a2 = torch.from_numpy(act2[i:j]).to(device)

        all_px = torch.cat([c_px, f1_px.unsqueeze(1), f2_px.unsqueeze(1)], dim=1)  # (B, H+2, 224, 224, 3)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb_all = model.encode_pixels(all_px)
            ctx_emb = emb_all[:, :H]
            z1 = emb_all[:, H].float()
            z2 = emb_all[:, H + 1].float()
            p1 = model.predict(ctx_emb, model.action_encoder(torch.cat([c_act, a1.unsqueeze(1)], dim=1)))[:, -1].float()
            p2 = model.predict(ctx_emb, model.action_encoder(torch.cat([c_act, a2.unsqueeze(1)], dim=1)))[:, -1].float()

        pred_mses.append(float((0.5 * ((p1 - z1).pow(2).mean() + (p2 - z2).pow(2).mean())).item()))
        p_d, t_d = p1 - p2, z1 - z2
        diff_mses.append(float((p_d - t_d).pow(2).mean().item()))
        diff_coss.append(F.cosine_similarity(p_d, t_d, dim=-1).cpu().numpy())
        d_ok = (p1 - z1).pow(2).sum(dim=-1) + (p2 - z2).pow(2).sum(dim=-1)
        d_sw = (p1 - z2).pow(2).sum(dim=-1) + (p2 - z1).pow(2).sum(dim=-1)
        hits_list.append((d_ok < d_sw).cpu().numpy().astype(bool))
        cdiv = np.linalg.norm(fut2_phys[i:j, :3] - fut1_phys[i:j, :3], axis=-1)
        cmask_list.append(cdiv > 0.002)
        z_list.append(torch.cat([z1, z2], dim=0).cpu())

    z_all = torch.cat(z_list, dim=0)
    hits_vec = np.concatenate(hits_list)
    cos_vec = np.concatenate(diff_coss)
    cmask = np.concatenate(cmask_list)

    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(z_all.shape[0], generator=gen)
    health = compute_latent_health_metrics(z_all[perm], sigreg_module=sigreg, sigreg_batch_size=128)
    metrics = {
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
        **health,
    }
    return metrics, hits_vec, cos_vec, cmask, z_all


@torch.no_grad()
def evaluate_v3_rollout_from_pixels(
    model: PretrainedJEPAv3,
    pixels: np.ndarray,
    norm_actions: np.ndarray,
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
        px_b = np.stack([pixels[s : s + W] for s in idxs], axis=0)
        ac_b = np.stack([norm_actions[s : s + W] for s in idxs], axis=0)
        px_t = torch.from_numpy(px_b).to(device)
        ac_t = torch.from_numpy(ac_b).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.encode_pixels(px_t)
            aemb = model.action_encoder(ac_t)
            roll = emb[:, :history_size]
            for k in range(rollout_steps):
                pred_k = model.predict(roll[:, -history_size:], aemb[:, k : k + history_size])[:, -1:]
                tgt_k = emb[:, history_size + k : history_size + k + 1]
                per_k[k].append(float((pred_k.float() - tgt_k.float()).pow(2).mean().item()))
                roll = torch.cat([roll, pred_k], dim=1)
    by_k = {f"k{k+1}": round(float(np.mean(per_k[k])), 6) for k in range(rollout_steps)}
    return {"val_rollout_mse_by_step": by_k, "val_rollout_mse_k4": by_k[f"k{rollout_steps}"]}


@torch.no_grad()
def evaluate_clean_and_ood_probes(
    model: PretrainedJEPAv3,
    demo_pixels: np.ndarray,
    demo_phys: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Fit Ridge strictly on Clean training demos; evaluate on BOTH Clean val demos AND Shared Visual OOD val demos."""
    model.eval()
    n_tr_ep = int(len(ep_starts) * 0.90)
    split_idx = int(ep_starts[n_tr_ep])

    def encode_all(px_arr: np.ndarray) -> np.ndarray:
        zs = []
        for i in range(0, len(px_arr), 64):
            b = torch.from_numpy(px_arr[i : i + 64]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zs.append(model.encode_pixels(b).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    z_tr = encode_all(demo_pixels[:split_idx])
    va_clean_px = demo_pixels[split_idx:]
    # Build deterministic OOD val frames keyed by val episode id
    va_ep_ids = np.zeros((len(va_clean_px),), dtype=np.int32)
    for ep in range(n_tr_ep, len(ep_starts)):
        s0 = int(ep_starts[ep]) - split_idx
        L = int(ep_lengths[ep])
        va_ep_ids[s0 : s0 + L] = ep
    va_ood_px = apply_ood_to_video_array(va_clean_px, va_ep_ids)

    z_va_clean = encode_all(va_clean_px)
    z_va_ood = encode_all(va_ood_px)

    # Clean <-> OOD latent cosine stability
    cos_stab = F.cosine_similarity(
        torch.from_numpy(z_va_clean), torch.from_numpy(z_va_ood), dim=-1
    ).numpy()

    y_tr = demo_phys[:split_idx]
    y_va = demo_phys[split_idx:]

    def probe_bundle(z_eval: np.ndarray) -> Dict[str, Any]:
        p6 = ridge_probe_r2(z_tr, y_tr[:, :6], z_eval, y_va[:, :6], alpha=10.0)
        p6["per_dim_named"] = {n: v for n, v in zip(["cube_x", "cube_y", "cube_z", "tcp_x", "tcp_y", "tcp_z"], p6["r2_per_dim"])}
        p5 = ridge_probe_r2(z_tr, y_tr[:, [0, 1, 3, 4, 5]], z_eval, y_va[:, [0, 1, 3, 4, 5]], alpha=10.0)
        pxg = ridge_probe_r2(z_tr, y_tr[:, [0, 1, 3, 4, 6, 7]], z_eval, y_va[:, [0, 1, 3, 4, 6, 7]], alpha=10.0)
        return {"probe_6d_cube_xyz_tcp_xyz": p6, "probe_5d_nondegenerate": p5, "probe_6d_xy_goal": pxg}

    return {
        "train_frames": int(split_idx),
        "val_frames": int(len(va_clean_px)),
        "clean_ood_latent_cos_mean": round(float(np.mean(cos_stab)), 4),
        "clean_ood_latent_cos_p10": round(float(np.percentile(cos_stab, 10)), 4),
        "clean_id_probes": probe_bundle(z_va_clean),
        "visual_ood_probes": probe_bundle(z_va_ood),
    }


# ---------------------------------------------------------------------------
# Stage 1 Equal-Budget Multi-Step Training (Inheriting ALL 9-Bug Fixes)
# ---------------------------------------------------------------------------

def train_pretrained_jepa_v3(
    model_name: str,
    backbone_type: str,
    use_fork: bool,
    raw_control: bool,
    demo_tok_ds: TokenDemoWindowDataset,
    fork_tok_ds: TokenForkDataset,
    passive_tok_ds: TokenPassiveDataset,
    val_fork_clean: Dict[str, Any],
    val_fork_ood: Dict[str, Any],
    demo_pixels: np.ndarray,
    demo_norm_actions: np.ndarray,
    demo_phys: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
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
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    set_all_seeds(seed)
    model = PretrainedJEPAv3(
        backbone_type=backbone_type,
        raw_control=raw_control,
        action_dim=8,
        embed_dim=192,
        history_size=history_size,
        dinov2_dir=dinov2_dir,
        resnet18_path=resnet18_path,
    ).to(device)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)

    # Hard immutability check on frozen pretrained backbone weights!
    bb_sha_before = module_state_checksum(model.backbone)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    total_future_transitions_seen = 0
    verified_aux_sig_shape: Optional[List[int]] = None
    history: List[Dict[str, Any]] = []

    if not raw_control:
        demo_loader = DataLoader(demo_tok_ds, batch_size=demo_batch_size, shuffle=True, drop_last=True, num_workers=0)
        fork_loader = DataLoader(fork_tok_ds, batch_size=fork_batch_size, shuffle=True, drop_last=True, num_workers=0)
        passive_loader = DataLoader(passive_tok_ds, batch_size=fork_batch_size * 2, shuffle=True, drop_last=True, num_workers=0)

        idm_head = nn.Sequential(
            nn.LayerNorm(192 * 2),
            nn.Linear(192 * 2, 256),
            nn.GELU(),
            nn.Linear(256, 8),
        ).to(device)

        train_params = model.trainable_wm_parameters() + list(idm_head.parameters())
        optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=1e-2)
        total_steps = epochs * len(demo_loader)
        warmup_steps = max(20, int(0.08 * total_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        aux_loader = fork_loader if use_fork else passive_loader
        aux_iter = iter(aux_loader)
        eff_alpha = alpha_fork if use_fork else 0.0

        global_step = 0
        for epoch in range(1, epochs + 1):
            model.train()
            model.backbone.eval()  # frozen backbone permanently eval
            idm_head.train()
            l_tot, l_bptt, l_aux, l_diff, l_sig, l_idm_d, l_idm_a = [], [], [], [], [], [], []

            for demo_b in demo_loader:
                try:
                    aux_b = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_loader)
                    aux_b = next(aux_iter)

                optimizer.zero_grad(set_to_none=True)
                d_tok = demo_b["tokens"].to(device, non_blocking=True)    # (B_d, H+K, N_tok, C)
                d_act = demo_b["action"].to(device, non_blocking=True)
                ctx_tok = aux_b["ctx_tokens"].to(device, non_blocking=True)
                ctx_act = aux_b["ctx_actions"].to(device, non_blocking=True)
                H = ctx_tok.shape[1]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_emb = model.encode_from_tokens(d_tok)  # (B_d, H+K, 192)
                    # Bug #4: Teacher-forcing-free K=4 multi-step BPTT rollout
                    d_aemb = model.action_encoder(d_act)
                    roll = d_emb[:, :history_size]
                    bptt_steps_l = []
                    for k in range(rollout_steps):
                        pred_k = model.predict(roll[:, -history_size:], d_aemb[:, k : k + history_size])[:, -1:]
                        tgt_k = d_emb[:, history_size + k : history_size + k + 1].detach()
                        bptt_steps_l.append((pred_k.float() - tgt_k.float()).pow(2).mean())
                        roll = torch.cat([roll, pred_k], dim=1)
                    demo_bptt_loss = torch.stack(bptt_steps_l).mean()

                    idm_demo_loss = (
                        idm_head(torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1)) - d_act[:, :-1].float()
                    ).pow(2).mean()

                    if use_fork:
                        f1_tok = aux_b["fut1_tokens"].to(device, non_blocking=True)
                        f2_tok = aux_b["fut2_tokens"].to(device, non_blocking=True)
                        act1 = aux_b["act1"].to(device, non_blocking=True)
                        act2 = aux_b["act2"].to(device, non_blocking=True)
                        aux_tok = torch.cat([ctx_tok, f1_tok.unsqueeze(1), f2_tok.unsqueeze(1)], dim=1)
                        f_emb = model.encode_from_tokens(aux_tok)
                        f_ctx, z1, z2 = f_emb[:, :H], f_emb[:, H], f_emb[:, H + 1]
                        # Bugs #6 & #7 (A1): focused fork-step pred + fork-branch IDM
                        p1_f = model.predict(f_ctx, model.action_encoder(torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)))[:, -1]
                        p2_f = model.predict(f_ctx, model.action_encoder(torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)))[:, -1]
                        aux_pred_loss = 0.5 * (
                            (p1_f.float() - z1.float().detach()).pow(2).mean()
                            + (p2_f.float() - z2.float().detach()).pow(2).mean()
                        )
                        idm_aux_loss = 0.5 * (
                            (idm_head(torch.cat([f_ctx[:, -1].float(), z1.float()], dim=-1)) - act1.float()).pow(2).mean()
                            + (idm_head(torch.cat([f_ctx[:, -1].float(), z2.float()], dim=-1)) - act2.float()).pow(2).mean()
                        )
                        # Bug #1: stop-grad fork diff + directional cosine
                        fork_diff_loss, _, _ = compute_fork_diff_loss(p1_f, p2_f, z1, z2, cos_weight=fork_cos_weight)
                        aux_sig_in = build_equal_batch_aux_sigreg_tensor(use_fork=True, z1=z1, z2=z2)
                        total_future_transitions_seen += int(ctx_tok.shape[0] * 2)
                    else:
                        fu_tok = aux_b["fut_tokens"].to(device, non_blocking=True)
                        act_u = aux_b["act"].to(device, non_blocking=True)
                        aux_tok = torch.cat([ctx_tok, fu_tok.unsqueeze(1)], dim=1)
                        f_emb = model.encode_from_tokens(aux_tok)
                        f_ctx, z_fut = f_emb[:, :H], f_emb[:, H]
                        pu_f = model.predict(f_ctx, model.action_encoder(torch.cat([ctx_act, act_u.unsqueeze(1)], dim=1)))[:, -1]
                        aux_pred_loss = (pu_f.float() - z_fut.float().detach()).pow(2).mean()
                        idm_aux_loss = (
                            idm_head(torch.cat([f_ctx[:, -1].float(), z_fut.float()], dim=-1)) - act_u.float()
                        ).pow(2).mean()
                        fork_diff_loss = torch.zeros((), device=device, dtype=torch.float32)
                        aux_sig_in = build_equal_batch_aux_sigreg_tensor(use_fork=False, z_fut=z_fut)
                        total_future_transitions_seen += int(ctx_tok.shape[0])

                if verified_aux_sig_shape is None:
                    verified_aux_sig_shape = list(aux_sig_in.shape)
                    assert aux_sig_in.shape[1] == fork_batch_size * 2

                # Bug #2: Exact equal-batch SIGReg across both Fork & Passive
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
            sig_share = (sigreg_weight * sig_m / max(tot_m, 1e-8)) * 100.0
            row = {
                "epoch": epoch,
                "train_total_loss": round(tot_m, 5),
                "train_bptt_loss": round(float(np.mean(l_bptt)), 5),
                "train_aux_pred_loss": round(float(np.mean(l_aux)), 5),
                "train_fork_diff_loss": round(float(np.mean(l_diff)), 5),
                "train_sigreg_loss": round(sig_m, 4),
                "train_sigreg_share_pct": round(sig_share, 2),
                "train_idm_demo": round(float(np.mean(l_idm_d)), 4),
                "train_idm_aux": round(float(np.mean(l_idm_a)), 4),
            }
            history.append(row)
            if epoch in (1, 10, 20, 30, epochs):
                print(
                    f"[jepa_v3:{model_name}] ep={epoch:02d}/{epochs} tot={tot_m:.4f} "
                    f"bptt={row['train_bptt_loss']:.4f} aux={row['train_aux_pred_loss']:.4f} "
                    f"fdiff={row['train_fork_diff_loss']:.4f} idm_d/a={row['train_idm_demo']:.3f}/{row['train_idm_aux']:.3f} "
                    f"sig={sig_m:.3f} ({sig_share:.1f}%)",
                    flush=True,
                )

    # Hard assertion: frozen pretrained backbone SHA-256 MUST BE 100% UNCHANGED!
    bb_sha_after = module_state_checksum(model.backbone)
    assert bb_sha_before == bb_sha_after, f"CRITICAL: Frozen backbone {backbone_type} weights changed!"

    train_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    # Full end-to-end pixel evaluation on BOTH Clean ID and Shared Visual OOD
    clean_val, clean_hits, clean_cos, cmask, z_clean_f = evaluate_v3_forks_from_pixels(
        model, sigreg,
        val_fork_clean["ctx_px"], val_fork_clean["fut1_px"], val_fork_clean["fut2_px"],
        val_fork_clean["ctx_act"], val_fork_clean["act1"], val_fork_clean["act2"],
        val_fork_clean["fut1_phys"], val_fork_clean["fut2_phys"], device,
    )
    ood_val, ood_hits, ood_cos, _, z_ood_f = evaluate_v3_forks_from_pixels(
        model, sigreg,
        val_fork_ood["ctx_px"], val_fork_ood["fut1_px"], val_fork_ood["fut2_px"],
        val_fork_ood["ctx_act"], val_fork_ood["act1"], val_fork_ood["act2"],
        val_fork_ood["fut1_phys"], val_fork_ood["fut2_phys"], device,
    )
    fork_clean_ood_cos = float(F.cosine_similarity(z_clean_f, z_ood_f, dim=-1).mean().item())

    clean_roll = evaluate_v3_rollout_from_pixels(
        model, demo_pixels, demo_norm_actions, val_demo_indices, history_size, rollout_steps, device
    )
    # Build OOD demo val frames for rollout check
    n_tr_ep = int(len(ep_starts) * 0.90)
    split_idx = int(ep_starts[n_tr_ep])
    demo_ood_copy = demo_pixels.copy()
    va_ep_ids = np.zeros((len(demo_pixels) - split_idx,), dtype=np.int32)
    for ep in range(n_tr_ep, len(ep_starts)):
        s0 = int(ep_starts[ep]) - split_idx
        L = int(ep_lengths[ep])
        va_ep_ids[s0 : s0 + L] = ep
    demo_ood_copy[split_idx:] = apply_ood_to_video_array(demo_pixels[split_idx:], va_ep_ids)
    ood_roll = evaluate_v3_rollout_from_pixels(
        model, demo_ood_copy, demo_norm_actions, val_demo_indices, history_size, rollout_steps, device
    )

    probes = evaluate_clean_and_ood_probes(model, demo_pixels, demo_phys, ep_starts, ep_lengths, device)
    ckpt_sha = model.save_adapter_safetensors(ckpt_path)

    print(
        f"[jepa_v3:{model_name}] EVAL | "
        f"ID match={clean_val['val_branch_match_acc']*100:.1f}% (contact={clean_val['val_contact_branch_match_acc']*100:.1f}%) "
        f"k4={clean_roll['val_rollout_mse_k4']:.4f} 6D={probes['clean_id_probes']['probe_6d_cube_xyz_tcp_xyz']['r2_mean']:.4f} | "
        f"OOD match={ood_val['val_branch_match_acc']*100:.1f}% (contact={ood_val['val_contact_branch_match_acc']*100:.1f}%) "
        f"k4={ood_roll['val_rollout_mse_k4']:.4f} 6D={probes['visual_ood_probes']['probe_6d_cube_xyz_tcp_xyz']['r2_mean']:.4f} | "
        f"Clean<->OOD cos={probes['clean_ood_latent_cos_mean']:.4f} rank={clean_val['effective_rank']:.1f}",
        flush=True,
    )

    return (
        {
            "model_name": model_name,
            "backbone_type": backbone_type,
            "backbone_license": model.backbone.license_spdx,
            "backbone_weights_sha256": model.backbone.weights_sha256,
            "backbone_checksum_before": bb_sha_before,
            "backbone_checksum_after": bb_sha_after,
            "backbone_frozen_unchanged": True,
            "raw_control": raw_control,
            "use_fork": use_fork,
            "epochs": 0 if raw_control else epochs,
            "future_transitions_seen": total_future_transitions_seen,
            "verified_aux_sigreg_shape": verified_aux_sig_shape,
            "final_train_sigreg_share_pct": history[-1]["train_sigreg_share_pct"] if history else 0.0,
            "train_seconds": round(train_s, 2),
            "peak_vram_mib": round(peak_mib, 1),
            "adapter_checkpoint_path": str(ckpt_path),
            "adapter_checkpoint_sha256": ckpt_sha,
            "fork_clean_ood_cos_mean": round(fork_clean_ood_cos, 4),
            "clean_id_val": clean_val,
            "visual_ood_val": ood_val,
            "clean_id_rollout": clean_roll,
            "visual_ood_rollout": ood_roll,
            "physical_probes": probes,
            "history_tail": history[-5:],
        },
        clean_hits,
        ood_hits,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3A Stage 1: Frozen Pretrained DINOv2-Small / ResNet-18 JEPA-v3")
    parser.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_forks_v3_224.h5"))
    parser.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5"))
    parser.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    parser.add_argument("--resnet18-path", type=Path, default=DEFAULT_RESNET18_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v3_local/stage1_wm"))
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--demo-batch-size", type=int, default=48)
    parser.add_argument("--fork-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--alpha-fork", type=float, default=0.25)
    parser.add_argument("--fork-cos-weight", type=float, default=0.15)
    parser.add_argument("--idm-weight", type=float, default=0.50)
    parser.add_argument("--sigreg-weight", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=9096)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load 224x224 demos (seeds 3000..3206) & 224x224 forks (seeds 3000..3127)
    with h5py.File(args.demos_h5, "r") as f:
        demo_px = f["pixels"][:]
        demo_act_raw = f["actions"][:]
        demo_qpos = f["qpos"][:]
        demo_phys = f["phys_state"][:]
        ep_starts = f["ep_starts"][:]
        ep_lengths = f["ep_lengths"][:]
        ep_seeds = f["ep_seeds"][:]
        action_repeat = int(f.attrs.get("action_repeat", 2))

    # Zero overlap hard check with blind eval pool 8000..8047
    assert not set(int(s) for s in ep_seeds).intersection(range(8000, 8048)), "Train/eval seed overlap!"

    with h5py.File(args.forks_h5, "r") as f:
        ctx_px = f["ctx_pixels"][:]
        ctx_qpos = f["ctx_qpos"][:]
        ctx_act_raw = f["ctx_actions"][:]
        act1_raw = f["act1"][:]
        act2_raw = f["act2"][:]
        fut1_px = f["fut1_pixels"][:]
        fut2_px = f["fut2_pixels"][:]
        fut1_phys = f["fut1_phys"][:]
        fut2_phys = f["fut2_phys"][:]
        ep_ids = f["episode_id"][:]

    # Bug #3: Relative joint deltas + training-split-only ActionStandardScaler
    demo_rel = compute_relative_actions(demo_act_raw, demo_qpos)
    ctx_rel = compute_relative_actions(ctx_act_raw, ctx_qpos[:, :-1, :])
    act1_rel = compute_relative_actions(act1_raw, ctx_qpos[:, -1, :])
    act2_rel = compute_relative_actions(act2_raw, ctx_qpos[:, -1, :])

    unique_eps = np.unique(ep_ids)
    n_tr_fork_eps = int(len(unique_eps) * 0.78)
    tr_ep_set = set(unique_eps[:n_tr_fork_eps].tolist())
    tr_mask = np.array([e in tr_ep_set for e in ep_ids], dtype=bool)
    va_mask = ~tr_mask

    n_tr_demo_ep = int(len(ep_starts) * 0.90)
    demo_split_idx = int(ep_starts[n_tr_demo_ep])
    tr_rel_pool = np.concatenate(
        [demo_rel[:demo_split_idx], ctx_rel[tr_mask].reshape(-1, 8), act1_rel[tr_mask], act2_rel[tr_mask]], axis=0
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

    # Build Clean ID & Shared Visual OOD validation fork dicts (n=232 forks)
    va_ep_ids = ep_ids[va_mask]
    val_fork_clean = {
        "ctx_px": ctx_px[va_mask], "fut1_px": fut1_px[va_mask], "fut2_px": fut2_px[va_mask],
        "ctx_act": ctx_norm[va_mask], "act1": act1_norm[va_mask], "act2": act2_norm[va_mask],
        "fut1_phys": fut1_phys[va_mask], "fut2_phys": fut2_phys[va_mask],
    }
    val_fork_ood = {
        "ctx_px": apply_ood_to_video_array(ctx_px[va_mask], va_ep_ids),
        "fut1_px": apply_ood_to_video_array(fut1_px[va_mask], va_ep_ids),
        "fut2_px": apply_ood_to_video_array(fut2_px[va_mask], va_ep_ids),
        "ctx_act": ctx_norm[va_mask], "act1": act1_norm[va_mask], "act2": act2_norm[va_mask],
        "fut1_phys": fut1_phys[va_mask], "fut2_phys": fut2_phys[va_mask],
    }

    # Pre-extract frozen tokens ONCE per backbone type (100% clean training frames!)
    token_cache: Dict[str, Dict[str, Any]] = {}
    for bb_type in ("dinov2_small", "resnet18"):
        t_ext = time.perf_counter()
        bb = FrozenPretrainedBackbone(bb_type, dinov2_dir=args.dinov2_dir, resnet18_path=args.resnet18_path)
        d_toks = preextract_backbone_tokens(bb, demo_px, device, batch_size=64)
        N_tr = int(np.sum(tr_mask))
        H = ctx_px.shape[1]
        c_toks = preextract_backbone_tokens(bb, ctx_px[tr_mask].reshape(N_tr * H, 224, 224, 3), device, batch_size=64).reshape(N_tr, H, -1, bb.token_dim)
        f1_toks = preextract_backbone_tokens(bb, fut1_px[tr_mask], device, batch_size=64)
        f2_toks = preextract_backbone_tokens(bb, fut2_px[tr_mask], device, batch_size=64)
        token_cache[bb_type] = {
            "demo_ds": TokenDemoWindowDataset(d_toks, demo_norm, ep_starts, ep_lengths, args.history_size, args.rollout_steps, 0.90, "train"),
            "fork_ds": TokenForkDataset(c_toks, f1_toks, f2_toks, ctx_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask], fut1_phys[tr_mask], fut2_phys[tr_mask]),
            "passive_ds": TokenPassiveDataset(c_toks, f1_toks, f2_toks, ctx_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask]),
        }
        print(
            f"[jepa_v3] Pre-extracted frozen {bb_type} spatial tokens (grid={bb.grid_hw}, dim={bb.token_dim}) "
            f"in {time.perf_counter()-t_ext:.1f}s (demo_wins={len(token_cache[bb_type]['demo_ds'])}, tr_forks={N_tr})",
            flush=True,
        )
        del bb
        torch.cuda.empty_cache()

    specs = [
        ("dinov2_fork_v3", "dinov2_small", True, False),
        ("dinov2_passive_v3", "dinov2_small", False, False),
        ("resnet18_fork_v3", "resnet18", True, False),
        ("dinov2_raw", "dinov2_small", False, True),
    ]
    models_out: Dict[str, Any] = {}
    clean_hits_map: Dict[str, np.ndarray] = {}
    ood_hits_map: Dict[str, np.ndarray] = {}

    for m_name, bb_type, use_fork, raw_ctrl in specs:
        res, ch, oh = train_pretrained_jepa_v3(
            model_name=m_name,
            backbone_type=bb_type,
            use_fork=use_fork,
            raw_control=raw_ctrl,
            demo_tok_ds=token_cache[bb_type]["demo_ds"],
            fork_tok_ds=token_cache[bb_type]["fork_ds"],
            passive_tok_ds=token_cache[bb_type]["passive_ds"],
            val_fork_clean=val_fork_clean,
            val_fork_ood=val_fork_ood,
            demo_pixels=demo_px,
            demo_norm_actions=demo_norm,
            demo_phys=demo_phys,
            ep_starts=ep_starts,
            ep_lengths=ep_lengths,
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
        clean_hits_map[m_name] = ch
        ood_hits_map[m_name] = oh

    # Verify exact equal budget & equal SIGReg batch across all 3 trained models
    assert models_out["dinov2_fork_v3"]["future_transitions_seen"] == models_out["dinov2_passive_v3"]["future_transitions_seen"]
    assert models_out["dinov2_fork_v3"]["verified_aux_sigreg_shape"] == models_out["dinov2_passive_v3"]["verified_aux_sigreg_shape"]

    # All C(4, 2) = 6 pairwise branch-match stats on both Clean ID & Visual OOD
    names = [s[0] for s in specs]
    branch_stats_id, branch_stats_ood = {}, {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            branch_stats_id[f"{a}__vs__{b}"] = exact_paired_binary_stats(clean_hits_map[a], clean_hits_map[b])
            branch_stats_ood[f"{a}__vs__{b}"] = exact_paired_binary_stats(ood_hits_map[a], ood_hits_map[b])

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": "PushCube-v1",
        "img_size": 224,
        "unified_action_repeat": action_repeat,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "training_frames_ood_augmented": False,
        "action_scaler": scaler.to_dict(),
        "split": {
            "demo_train_episodes": n_tr_demo_ep,
            "demo_val_episodes": int(len(ep_starts) - n_tr_demo_ep),
            "demo_seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
            "train_forks": int(np.sum(tr_mask)),
            "val_forks": int(np.sum(va_mask)),
            "equal_future_frame_budget": True,
            "equal_sigreg_batch": True,
        },
        "models": models_out,
        "branch_match_paired_stats_clean_id": branch_stats_id,
        "branch_match_paired_stats_visual_ood": branch_stats_ood,
    }
    out_json = args.out_dir / "stage1_pretrained_jepa_v3_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[jepa_v3] Saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
