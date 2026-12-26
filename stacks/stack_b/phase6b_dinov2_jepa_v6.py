#!/usr/bin/env python3
"""Phase 6B Core Models: Pure-PyTorch Frozen DINOv2-Small + 9-Bug K=4 JEPA-v6 + Equal-SNR Policy + Latent-Surprise.

Zero external `transformers`/`einops`/`h5py` dependency so it runs natively inside `emb-sim-mjlab:cu124`
without rebuilding any base image!
  - `FrozenDinov2Small`: Pure-PyTorch exact ViT-S/14 matching `facebook/dinov2-small` (`model.safetensors`
    SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`, Apache-2.0) to `< 1e-5`.
  - Pure-PyTorch `SIGReg`, `ARPredictor`, `Embedder`, `MLP` mathematically identical to `lucas-maes/le-wm`
    (MIT @ `8edfeb33`, zero `BatchNorm1d`).
  - Full 9-Bug Multi-Step `K=4` Action-Conditioned JEPA-v6 World Model (`SpatialAttentionProjector`,
    stop-grad `fork_diff_loss` + cosine alignment, equal-batch `SIGReg`, training-only `ActionStandardScaler`,
    teacher-forcing-free `K=4` BPTT rollout, `idm_aux_loss` + focused fork-step `aux_pred_loss`).
  - `DINOv2RawSpatialProjector`: Non-strawman Arm 1 zero-WM control (`[CLS]` + 2x2 spatial quadrant pools -> 192-d).
  - `G1NavReachFlowPolicy`: Equal-SNR (`post_norm_std == 1.0`, `SNR == 0.08`) Rectified Flow action-chunk
    policy conditioned strictly on `(z_{t-1}, z_t, proprio_14d)` (ZERO privileged target/obstacle coords!),
    supporting strict `REM-P4-3` identical initial weights across Arm 1 & Arm 2.
  - `LatentSurpriseMonitor`: Online 1-step JEPA prediction residual `||z_pred - z_obs||_2` calibrated
    strictly on clean training normal trajectories (zero blind-test leakage).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from scipy.stats import binomtest, fisher_exact, ttest_rel, wilcoxon

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_DINOV2_DIR = Path("/scratch/embodied/hf_cache/dinov2-small")
EXPECTED_DINOV2_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"

TRAIN_SEED_MIN = 3000
TRAIN_SEED_MAX = 3119
BLIND_EVAL_SEED_START = 8000
BLIND_EVAL_NUM = 24
BLIND_EVAL_SEEDS: Tuple[int, ...] = tuple(range(BLIND_EVAL_SEED_START, BLIND_EVAL_SEED_START + BLIND_EVAL_NUM))
EVAL_DOMAINS: Tuple[str, ...] = ("clean_id", "visual_ood", "partial_occlusion")

PROPRIO_DIM = 14   # [ang_vel_b(3), proj_grav(3), right_arm_q(4), prev_cmd(4)] — ZERO privileged world/target coords!
ACTION_DIM = 4     # [vx_cmd, vy_cmd, vyaw_cmd, reach_alpha]
IMG_SIZE = 224
EMBED_DIM = 192
HISTORY_SIZE = 3
ROLLOUT_K = 4
OCCLUSION_TARGET_AREA_FRAC = 0.18


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_state_checksum(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        t = module.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def assert_no_blind_seed_leakage(train_seeds: Iterable[int], *, enforce_train_range: bool = True) -> None:
    s_set = {int(s) for s in train_seeds}
    overlap = s_set.intersection(BLIND_EVAL_SEEDS)
    assert not overlap, f"CRITICAL DATA LEAKAGE: overlap with blind pool 8000..8023: {sorted(overlap)[:10]}"
    if enforce_train_range:
        bad = [s for s in s_set if not (TRAIN_SEED_MIN <= s <= TRAIN_SEED_MAX)]
        assert not bad, f"Training seeds outside [{TRAIN_SEED_MIN}, {TRAIN_SEED_MAX}]: {sorted(bad)[:10]}"


# ---------------------------------------------------------------------------
# Pure-PyTorch Exact DINOv2-Small (`facebook/dinov2-small`, Apache-2.0)
# ---------------------------------------------------------------------------

class _Dinov2SelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size, bias=True)
        self.key = nn.Linear(hidden_size, hidden_size, bias=True)
        self.value = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q = self.query(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return out.transpose(1, 2).reshape(b, n, c)


class _Dinov2AttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.attention = _Dinov2SelfAttention(hidden_size, num_heads)
        self.output = nn.Module()
        self.output.dense = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.attention(x))


class _Dinov2LayerScale(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class _Dinov2MLP(nn.Module):
    def __init__(self, hidden_size: int, mlp_ratio: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size * mlp_ratio, bias=True)
        self.fc2 = nn.Linear(hidden_size * mlp_ratio, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Dinov2Layer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: int = 4, ln_eps: float = 1e-6):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=ln_eps)
        self.attention = _Dinov2AttentionBlock(hidden_size, num_heads)
        self.layer_scale1 = _Dinov2LayerScale(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size, eps=ln_eps)
        self.mlp = _Dinov2MLP(hidden_size, mlp_ratio=mlp_ratio)
        self.layer_scale2 = _Dinov2LayerScale(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class _Dinov2Embeddings(nn.Module):
    def __init__(self, hidden_size: int = 384, image_size: int = 518, patch_size: int = 14):
        super().__init__()
        self.hidden_size = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.mask_token = nn.Parameter(torch.zeros(1, hidden_size))
        self.patch_embeddings = nn.Module()
        self.patch_embeddings.projection = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size, bias=True)
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_patches + 1, hidden_size))

    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1
        if num_patches == num_positions and height == width:
            return self.position_embeddings
        cls_pos = self.position_embeddings[:, :1]
        patch_pos = self.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]
        new_h = height // self.patch_size
        new_w = width // self.patch_size
        sqrt_n = int(math.sqrt(num_positions))
        patch_pos = patch_pos.reshape(1, sqrt_n, sqrt_n, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos.float(),
            size=(new_h, new_w),
            mode="bicubic",
            align_corners=False,
        ).to(dtype=embeddings.dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b, _, h, w = pixel_values.shape
        patches = self.patch_embeddings.projection(pixel_values).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        emb = torch.cat([cls, patches], dim=1)
        return emb + self.interpolate_pos_encoding(emb, h, w)


class PureTorchDinov2Model(nn.Module):
    """Exact pure-PyTorch mirror of HuggingFace `Dinov2Model` matching `model.safetensors` keys 1:1."""

    def __init__(
        self,
        hidden_size: int = 384,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 6,
        image_size: int = 518,
        patch_size: int = 14,
        mlp_ratio: int = 4,
        layer_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.embeddings = _Dinov2Embeddings(hidden_size, image_size, patch_size)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            [_Dinov2Layer(hidden_size, num_attention_heads, mlp_ratio, layer_norm_eps) for _ in range(num_hidden_layers)]
        )
        self.layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values)
        for blk in self.encoder.layer:
            x = blk(x)
        return self.layernorm(x)


class FrozenDinov2Small(nn.Module):
    """Strictly frozen Apache-2.0 DINOv2-Small backbone (`ae1e99fc...` verified bit-exact)."""

    def __init__(
        self,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        self.license_spdx = "Apache-2.0"
        self.weights_sha256: Optional[str] = None
        self.grid_hw = (16, 16)
        self.has_cls_token = True

        if not allow_random_init_for_unit_test:
            dpath = Path(dinov2_dir) if dinov2_dir is not None else DEFAULT_DINOV2_DIR
            st_path = dpath / "model.safetensors"
            cfg_path = dpath / "config.json"
            assert st_path.is_file(), f"Missing DINOv2-Small weights at {st_path}"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.weights_sha256 = sha256_file(st_path)
            assert self.weights_sha256 == EXPECTED_DINOV2_SHA256, (
                f"DINOv2-Small SHA-256 mismatch: {self.weights_sha256} != {EXPECTED_DINOV2_SHA256}"
            )
            self.net = PureTorchDinov2Model(
                hidden_size=int(cfg["hidden_size"]),
                num_hidden_layers=int(cfg["num_hidden_layers"]),
                num_attention_heads=int(cfg["num_attention_heads"]),
                image_size=int(cfg["image_size"]),
                patch_size=int(cfg["patch_size"]),
                mlp_ratio=int(cfg.get("mlp_ratio", 4)),
                layer_norm_eps=float(cfg.get("layer_norm_eps", 1e-6)),
            )
            sd = safetensors_load(str(st_path), device="cpu")
            missing, unexpected = self.net.load_state_dict(sd, strict=True)
            assert not missing and not unexpected, f"DINOv2 key mismatch: missing={missing}, unexpected={unexpected}"
            self.token_dim = int(cfg["hidden_size"])
        else:
            self.net = PureTorchDinov2Model(
                hidden_size=96, num_hidden_layers=2, num_attention_heads=3, image_size=224, patch_size=14
            )
            self.token_dim = 96

        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.freeze_permanently()

    def freeze_permanently(self) -> None:
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenDinov2Small":
        super().train(False)
        self.net.eval()
        return self

    @torch.no_grad()
    def extract_tokens(self, rgb_uint8_or_float: torch.Tensor) -> torch.Tensor:
        x = rgb_uint8_or_float
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        x = x.float()
        if rgb_uint8_or_float.dtype == torch.uint8 or x.max() > 1.5:
            x = x / 255.0
        x = (x - self.img_mean) / self.img_std
        return self.net(x)  # (B, 257, 384)


# ---------------------------------------------------------------------------
# Pure-PyTorch `le-wm` Primitives (MIT @ 8edfeb33, Zero `einops`, Zero BatchNorm1d)
# ---------------------------------------------------------------------------

def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (exact mirror of `lucas-maes/le-wm` MIT)."""

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        # proj: (T, B, D)
        a = torch.randn(proj.size(-1), self.num_proj, device=proj.device, dtype=proj.dtype)
        a = a.div_(a.norm(p=2, dim=0).clamp_min(1e-8))
        x_t = (proj @ a).unsqueeze(-1) * self.t.to(dtype=proj.dtype)
        err = (x_t.cos().mean(-3) - self.phi.to(dtype=proj.dtype)).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights.to(dtype=proj.dtype)) * proj.size(-2)
        return statistic.mean()


class _CausalAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 16, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        b, t, _ = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = out.transpose(1, 2).reshape(b, t, self.heads * self.dim_head)
        return self.to_out(out)


class _AdaLNBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        self.attn = _CausalAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0.0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0.0)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + g_msa * self.attn(_modulate(self.norm1(x), s_msa, sc_msa), causal=True)
        x = x + g_mlp * self.mlp(_modulate(self.norm2(x), s_mlp, sc_mlp))
        return x


class ARPredictor(nn.Module):
    """Autoregressive AdaLN-Zero world-model predictor (pure PyTorch mirror of `le-wm`)."""

    def __init__(
        self,
        *,
        num_frames: int = HISTORY_SIZE,
        depth: int = 6,
        heads: int = 16,
        mlp_dim: int = 1024,
        input_dim: int = EMBED_DIM,
        hidden_dim: int = EMBED_DIM,
        output_dim: int = EMBED_DIM,
        dim_head: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim) * 0.02)
        self.layers = nn.ModuleList(
            [_AdaLNBlock(hidden_dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        x = x + self.pos_embedding[:, :t]
        for blk in self.layers:
            x = blk(x, c)
        return self.norm(x)


class ActionEmbedder(nn.Module):
    def __init__(self, input_dim: int = ACTION_DIM, smoothed_dim: int = 10, emb_dim: int = EMBED_DIM, mlp_scale: int = 4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x.float().permute(0, 2, 1)).permute(0, 2, 1)
        return self.embed(h)


class LayerNormMLP(nn.Module):
    def __init__(self, input_dim: int = EMBED_DIM, hidden_dim: int = 1024, output_dim: int = EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Spatial Projectors & 9-Bug JEPA-v6 World Model
# ---------------------------------------------------------------------------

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


class SpatialAttentionProjector(nn.Module):
    """Residual Pretrained-Anchored Spatial Attention Projector (`16x16 + [CLS]` -> 192-d, LayerNorm only).

    Preserves frozen DINOv2-Small's pretrained OOD invariance via an orthogonal spatial anchor while
    learning action-conditioned spatial attention residuals from 9-Bug K=4 JEPA + counterfactual forks.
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
    ):
        super().__init__()
        self.anchor = DINOv2RawSpatialProjector(token_dim=token_dim, grid_hw=grid_hw, embed_dim=embed_dim, seed=9400)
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
        self.res_gate = nn.Parameter(torch.full((embed_dim,), 0.35))
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        z_anc = self.anchor(tokens)
        h = self.in_drop(self.in_proj(self.in_norm(tokens))) + self.pos_embed.to(dtype=tokens.dtype)
        q = self.readout_token.expand(b, -1, -1).to(dtype=h.dtype)
        seq = self.encoder(torch.cat([q, h], dim=1))
        z_res = self.out_head(self.out_norm(seq[:, 0, :]))
        return self.final_norm(z_anc + self.res_gate.to(dtype=tokens.dtype) * z_res)


class DINOv2RawSpatialProjector(nn.Module):
    """Non-strawman Arm 1 zero-WM control: [CLS] + 2x2 spatial quadrant mean pools -> fixed orthogonal 192-d + LayerNorm."""

    def __init__(self, token_dim: int = 384, grid_hw: Tuple[int, int] = (16, 16), embed_dim: int = EMBED_DIM, seed: int = 9400):
        super().__init__()
        self.grid_hw = grid_hw
        self.in_dim = token_dim * 5
        self.embed_dim = embed_dim
        gen = torch.Generator().manual_seed(seed)
        w = torch.empty((embed_dim, self.in_dim), dtype=torch.float32)
        nn.init.orthogonal_(w, generator=gen)
        w = w * math.sqrt(float(self.in_dim) / float(embed_dim))
        self.register_buffer("proj_weight", w)
        self.out_ln = nn.LayerNorm(embed_dim, elementwise_affine=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        cls_tok = tokens[:, 0, :]
        gh, gw = self.grid_hw
        grid = tokens[:, 1:, :].reshape(tokens.shape[0], gh, gw, -1)
        mh, mw = gh // 2, gw // 2
        q00 = grid[:, :mh, :mw, :].mean(dim=(1, 2))
        q01 = grid[:, :mh, mw:, :].mean(dim=(1, 2))
        q10 = grid[:, mh:, :mw, :].mean(dim=(1, 2))
        q11 = grid[:, mh:, mw:, :].mean(dim=(1, 2))
        feat = torch.cat([cls_tok, q00, q01, q10, q11], dim=-1)
        return self.out_ln(F.linear(feat, self.proj_weight.to(dtype=feat.dtype)))


class G1Dinov2JEPAv6(nn.Module):
    """Frozen DINOv2-Small + 9-Bug Multi-Step K=4 Action-Conditioned JEPA-v6 World Model for Unitree G1."""

    def __init__(
        self,
        raw_control: bool = False,
        action_dim: int = ACTION_DIM,
        embed_dim: int = EMBED_DIM,
        history_size: int = HISTORY_SIZE,
        dinov2_dir: Optional[Path] = DEFAULT_DINOV2_DIR,
        allow_random_init_for_unit_test: bool = False,
    ):
        super().__init__()
        self.raw_control = raw_control
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.history_size = history_size

        self.backbone = FrozenDinov2Small(
            dinov2_dir=dinov2_dir,
            allow_random_init_for_unit_test=allow_random_init_for_unit_test,
        )
        if raw_control:
            self.projector: nn.Module = DINOv2RawSpatialProjector(
                token_dim=self.backbone.token_dim, grid_hw=self.backbone.grid_hw, embed_dim=embed_dim, seed=9400
            )
        else:
            self.projector = SpatialAttentionProjector(
                token_dim=self.backbone.token_dim,
                grid_hw=self.backbone.grid_hw,
                has_cls_token=True,
                embed_dim=embed_dim,
                depth=1,
                heads=6,
                dropout=0.20,
            )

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
        # Bug #6/#7: Auxiliary IDM head predicting action from (z_t, z_{t+1})
        self.idm_head = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )

    def trainable_wm_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids and p.requires_grad]

    def encode_from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        orig_shape = tokens.shape[:-2]
        flat = tokens.reshape(-1, tokens.shape[-2], tokens.shape[-1])
        emb = self.projector(flat)
        return emb.reshape(*orig_shape, self.embed_dim)

    def encode_pixels(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim == 5:
            b, t = rgb.shape[:2]
            toks = self.backbone.extract_tokens(rgb.reshape(b * t, *rgb.shape[2:]))
            return self.encode_from_tokens(toks).reshape(b, t, self.embed_dim)
        toks = self.backbone.extract_tokens(rgb)
        return self.encode_from_tokens(toks)

    def predict_next(self, z_hist: torch.Tensor, act_hist_norm: torch.Tensor) -> torch.Tensor:
        """Predict next latent embedding sequence given history `(B, T, D)` and normalized actions `(B, T, A)`."""
        a_emb = self.action_encoder(act_hist_norm)
        pred_seq = self.predictor(z_hist, a_emb)
        return self.pred_proj(pred_seq)

    def rollout_k_steps(self, z_ctx: torch.Tensor, act_seq_norm: torch.Tensor) -> torch.Tensor:
        """Teacher-forcing-free autoregressive K-step rollout (Bug #4).

        z_ctx: (B, H, D) context latents [z_{t-H+1}, ..., z_t]
        act_seq_norm: (B, H - 1 + K, A) actions aligned so step j uses actions [j : j+H] -> predicts z_{t+1+j}
        Returns: (B, K, D) predicted future latents [z_hat_{t+1}, ..., z_hat_{t+K}]
        """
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
# Action Standard Scaler (Bug #3: Fit Strictly on Training Split) & 9-Bug Losses
# ---------------------------------------------------------------------------

class ActionStandardScaler:
    def __init__(self, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
        self.mean = mean.astype(np.float32) if mean is not None else None
        self.std = std.astype(np.float32) if std is not None else None

    def fit(self, actions: np.ndarray) -> "ActionStandardScaler":
        flat = actions.reshape(-1, actions.shape[-1]).astype(np.float64)
        self.mean = flat.mean(axis=0).astype(np.float32)
        s = flat.std(axis=0).astype(np.float32)
        self.std = np.where(s < 1e-4, 1.0, s).astype(np.float32)
        return self

    def transform(self, actions: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return ((actions.astype(np.float32) - self.mean) / self.std).astype(np.float32)

    def transform_torch(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.mean is not None and self.std is not None
        m = torch.as_tensor(self.mean, device=actions.device, dtype=actions.dtype)
        s = torch.as_tensor(self.std, device=actions.device, dtype=actions.dtype)
        return (actions - m) / s

    def to_dict(self) -> Dict[str, List[float]]:
        assert self.mean is not None and self.std is not None
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ActionStandardScaler":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def compute_fork_diff_loss(
    pred_a: torch.Tensor,
    pred_b: torch.Tensor,
    target_a: torch.Tensor,
    target_b: torch.Tensor,
) -> torch.Tensor:
    """Bug #1 Fix: Stop-grad counterfactual difference MSE + directional cosine alignment."""
    pred_diff = pred_a - pred_b
    tgt_diff = (target_a - target_b).detach()
    mse = F.mse_loss(pred_diff, tgt_diff)
    p_norm = F.normalize(pred_diff.reshape(-1, pred_diff.shape[-1]), dim=-1, eps=1e-6)
    t_norm = F.normalize(tgt_diff.reshape(-1, tgt_diff.shape[-1]), dim=-1, eps=1e-6)
    cos_loss = (1.0 - (p_norm * t_norm).sum(dim=-1)).mean()
    return mse + 0.25 * cos_loss


# ---------------------------------------------------------------------------
# Equal-SNR Rectified Flow Navigation + Reach Policy (REM-P4-3 Same-Init Ready)
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class G1NavReachFlowPolicy(nn.Module):
    """Equal-SNR Rectified Flow policy conditioned strictly on `(z_{t-1}, z_t, proprio_14d)` (ZERO privileged coords!)."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        proprio_dim: int = PROPRIO_DIM,
        chunk_size: int = 4,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 384,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proprio_dim = proprio_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.flat_act_dim = chunk_size * action_dim

        self.time_emb = SinusoidalTimeEmbed(64)
        in_dim = self.flat_act_dim + embed_dim * 2 + proprio_dim + 64
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResMLPBlock(hidden_dim, dropout=0.08) for _ in range(num_blocks)])
        self.out_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.flat_act_dim))

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        z_prev_std: torch.Tensor,
        z_cur_std: torch.Tensor,
        prop_norm: torch.Tensor,
    ) -> torch.Tensor:
        te = self.time_emb(t)
        h = self.in_proj(torch.cat([x_t, z_prev_std, z_cur_std, prop_norm, te], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(h)

    @torch.no_grad()
    def sample_chunk(
        self,
        z_prev_std: torch.Tensor,
        z_cur_std: torch.Tensor,
        prop_norm: torch.Tensor,
        ode_steps: int = 8,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        dev = z_cur_std.device
        x = torch.randn((1, self.flat_act_dim), device=dev, generator=generator)
        dt = 1.0 / float(ode_steps)
        for k in range(ode_steps):
            t_val = torch.full((1,), (k + 0.5) * dt, device=dev, dtype=torch.float32)
            v = self.forward(x, t_val, z_prev_std, z_cur_std, prop_norm)
            x = x + dt * v
        return x.view(self.chunk_size, self.action_dim)


def norm_q01_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    span = np.maximum(q99 - q01, 1e-4)
    return (2.0 * (x - q01) / span - 1.0).astype(np.float32)


def denorm_q01_q99_np(x_norm: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    span = np.maximum(q99 - q01, 1e-4)
    return (0.5 * (x_norm + 1.0) * span + q01).astype(np.float32)


# ---------------------------------------------------------------------------
# Latent-Surprise Online Anomaly Calibrator & Trigger (Arm 3, Zero Blind Leakage)
# ---------------------------------------------------------------------------

class LatentSurpriseMonitor:
    """Calibrates & monitors JEPA 1-step prediction residual `||z_pred - z_obs||_2` (strictly train-only)."""

    def __init__(
        self,
        threshold_soft: float,
        threshold_hard: float,
        consecutive_needed: int = 2,
        train_mean: float = 0.0,
        train_std: float = 1.0,
        train_q99: float = 0.0,
        train_q995: float = 0.0,
        train_max: float = 0.0,
    ):
        self.threshold_soft = float(threshold_soft)
        self.threshold_hard = float(threshold_hard)
        self.consecutive_needed = int(consecutive_needed)
        self.train_mean = float(train_mean)
        self.train_std = float(train_std)
        self.train_q99 = float(train_q99)
        self.train_q995 = float(train_q995)
        self.train_max = float(train_max)
        self._consec_hits = 0
        self.triggered = False

    def reset(self) -> None:
        self._consec_hits = 0
        self.triggered = False

    def update(self, residual_l2: float) -> Tuple[bool, str]:
        """Return `(alarm_triggered, reason)` on current 1-step JEPA prediction error."""
        r = float(residual_l2)
        if r >= self.threshold_hard:
            self._consec_hits += 1
            self.triggered = True
            return True, f"jepa_surprise_hard_{r:.3f}>={self.threshold_hard:.3f}"
        if r >= self.threshold_soft:
            self._consec_hits += 1
            if self._consec_hits >= self.consecutive_needed:
                self.triggered = True
                return True, f"jepa_surprise_persist_{r:.3f}>={self.threshold_soft:.3f}_x{self._consec_hits}"
            return False, f"jepa_surprise_warn_{r:.3f}"
        self._consec_hits = 0
        return False, "nominal"

    @classmethod
    def calibrate_from_train_residuals(
        cls,
        residuals: np.ndarray,
        *,
        soft_quantile: float = 0.995,
        soft_margin: float = 1.28,
        hard_margin: float = 1.52,
        consecutive_needed: int = 2,
    ) -> "LatentSurpriseMonitor":
        arr = np.asarray(residuals, dtype=np.float64)
        assert arr.size >= 50, f"Need >=50 clean training residuals to calibrate surprise, got {arr.size}"
        q99 = float(np.quantile(arr, 0.99))
        q995 = float(np.quantile(arr, soft_quantile))
        rmax = float(np.max(arr))
        thr_soft = max(q995 * soft_margin, float(np.mean(arr) + 4.0 * np.std(arr)))
        thr_hard = max(rmax * 1.28, q995 * hard_margin)
        return cls(
            threshold_soft=thr_soft,
            threshold_hard=thr_hard,
            consecutive_needed=consecutive_needed,
            train_mean=float(np.mean(arr)),
            train_std=float(np.std(arr)),
            train_q99=q99,
            train_q995=q995,
            train_max=rmax,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threshold_soft": round(self.threshold_soft, 5),
            "threshold_hard": round(self.threshold_hard, 5),
            "consecutive_needed": self.consecutive_needed,
            "train_mean": round(self.train_mean, 5),
            "train_std": round(self.train_std, 5),
            "train_q99": round(self.train_q99, 5),
            "train_q995": round(self.train_q995, 5),
            "train_max": round(self.train_max, 5),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LatentSurpriseMonitor":
        return cls(
            threshold_soft=d["threshold_soft"],
            threshold_hard=d["threshold_hard"],
            consecutive_needed=d.get("consecutive_needed", 2),
            train_mean=d.get("train_mean", 0.0),
            train_std=d.get("train_std", 1.0),
            train_q99=d.get("train_q99", 0.0),
            train_q995=d.get("train_q995", 0.0),
            train_max=d.get("train_max", 0.0),
        )


# ---------------------------------------------------------------------------
# Shared Visual OOD + ~18% Partial Occlusion (Mirrors `visual_ood.py` & Phase 4 Contract)
# ---------------------------------------------------------------------------

def apply_visual_ood_frame(rgb_uint8: np.ndarray, ep_seed: int, step_idx: int = 0) -> np.ndarray:
    """Deterministic lighting/contrast/tint/texture/margin-distractor shift (exact `visual_ood.py` spec)."""
    rng = np.random.default_rng(70000 + int(ep_seed))
    brightness_gain = float(rng.uniform(0.74, 1.28))
    contrast_gain = float(rng.uniform(0.80, 1.26))
    gamma = float(rng.uniform(0.82, 1.24))
    rgb_tint = (float(rng.uniform(0.86, 1.15)), float(rng.uniform(0.86, 1.15)), float(rng.uniform(0.86, 1.15)))
    grad_angle = float(rng.uniform(0.0, 2.0 * np.pi))
    grad_amp = float(rng.uniform(14.0, 26.0))
    tex_freq_x = float(rng.uniform(2.5, 6.0))
    tex_freq_y = float(rng.uniform(2.5, 6.0))
    tex_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    tex_amp = float(rng.uniform(9.0, 16.0))
    margin_zones = [
        (0.02, 0.02, 0.16, 0.16),
        (0.82, 0.02, 0.16, 0.16),
        (0.02, 0.82, 0.16, 0.16),
        (0.82, 0.82, 0.16, 0.16),
        (0.35, 0.02, 0.30, 0.14),
    ]
    chosen_idx = rng.choice(len(margin_zones), size=3, replace=False)
    distractors = []
    for idx in chosen_idx:
        zx, zy, zw, zh = margin_zones[int(idx)]
        w_f = float(rng.uniform(0.06, min(0.13, zw)))
        h_f = float(rng.uniform(0.06, min(0.13, zh)))
        x0_f = float(rng.uniform(zx, zx + max(0.005, zw - w_f)))
        y0_f = float(rng.uniform(zy, zy + max(0.005, zh - h_f)))
        color = (int(rng.integers(30, 240)), int(rng.integers(30, 240)), int(rng.integers(30, 240)))
        kind = "circle" if float(rng.random()) < 0.5 else "rect"
        distractors.append((kind, x0_f, y0_f, w_f, h_f, color))
    noise_seed = int(rng.integers(1, 2**31 - 1))

    h, w, _ = rgb_uint8.shape
    img = rgb_uint8.astype(np.float32) / 255.0
    img = np.power(np.clip(img, 1e-5, 1.0), gamma)
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * contrast_gain + mean_rgb
    img = img * brightness_gain * np.array(rgb_tint, dtype=np.float32).reshape(1, 1, 3) * 255.0
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    grad = (xs * np.cos(grad_angle) + ys * np.sin(grad_angle)) * grad_amp
    tex = np.sin(tex_freq_x * np.pi * xs + tex_phase) * np.cos(tex_freq_y * np.pi * ys) * tex_amp
    img = img + (grad + tex)[:, :, None]
    noise_rng = np.random.default_rng(noise_seed + int(step_idx) * 997)
    img = img + noise_rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
    out = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)
    yy, xx = np.ogrid[:h, :w]
    for kind, x0f, y0f, wf, hf, (r, g, b) in distractors:
        x0 = int(round(x0f * w))
        y0 = int(round(y0f * h))
        x1 = max(x0 + 2, min(w, int(round((x0f + wf) * w))))
        y1 = max(y0 + 2, min(h, int(round((y0f + hf) * h))))
        if kind == "rect":
            out[y0:y1, x0:x1, 0], out[y0:y1, x0:x1, 1], out[y0:y1, x0:x1, 2] = r, g, b
        else:
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            rx, ry = max(1.0, 0.5 * (x1 - x0)), max(1.0, 0.5 * (y1 - y0))
            mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            out[mask, 0], out[mask, 1], out[mask, 2] = r, g, b
    return np.ascontiguousarray(out)


def apply_partial_occlusion_frame(rgb_uint8: np.ndarray, ep_seed: int, step_idx: int = 0) -> np.ndarray:
    """Deterministic ~18% area foreground matte occluder (exact Phase 4 contract)."""
    h, w, _ = rgb_uint8.shape
    rng = np.random.default_rng(94000 + int(ep_seed))
    w_frac = float(rng.uniform(0.28, 0.38)) if float(rng.random()) < 0.5 else float(rng.uniform(0.42, 0.56))
    h_frac = OCCLUSION_TARGET_AREA_FRAC / w_frac
    box_w = max(1, int(round(w_frac * w)))
    box_h = max(1, int(round(h_frac * h)))
    cx = float(rng.uniform(0.26, 0.74)) * w
    cy = float(rng.uniform(0.24, 0.76)) * h
    x0 = max(0, min(w - box_w, int(round(cx - box_w / 2.0))))
    y0 = max(0, min(h - box_h, int(round(cy - box_h / 2.0))))
    x1, y1 = x0 + box_w, y0 + box_h

    rng2 = np.random.default_rng(94500 + int(ep_seed))
    base_color = rng2.integers(32, 96, size=(1, 1, 3), dtype=np.int32)
    tex = rng2.integers(-10, 11, size=(y1 - y0, x1 - x0, 1), dtype=np.int32)
    patch = np.clip(base_color + tex, 18, 120).astype(np.uint8)
    patch[:2, :, :] = np.clip(patch[:2, :, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    patch[-2:, :, :] = np.clip(patch[-2:, :, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    patch[:, :2, :] = np.clip(patch[:, :2, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    patch[:, -2:, :] = np.clip(patch[:, -2:, :].astype(np.int32) - 18, 0, 255).astype(np.uint8)
    out = rgb_uint8.copy()
    out[y0:y1, x0:x1, :] = patch
    return out


def apply_domain_perturbation(rgb_uint8: np.ndarray, domain: str, ep_seed: int, step_idx: int = 0) -> np.ndarray:
    if domain == "clean_id":
        return rgb_uint8.copy()
    if domain == "visual_ood":
        return apply_visual_ood_frame(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
    if domain == "partial_occlusion":
        return apply_partial_occlusion_frame(rgb_uint8, ep_seed=ep_seed, step_idx=step_idx)
    raise ValueError(f"Unsupported domain '{domain}'")


# ---------------------------------------------------------------------------
# Latent Health, Ridge 3D Probe & Exhaustive Paired Statistics
# ---------------------------------------------------------------------------

def compute_latent_health(z_np: np.ndarray) -> Dict[str, float]:
    z = np.asarray(z_np, dtype=np.float64)
    z_c = z - z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(z_c, full_matrices=False)
    var = (s ** 2) / max(len(z) - 1, 1)
    p = var / max(var.sum(), 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))))
    return {
        "effective_rank": round(eff_rank, 2),
        "mean_dim_std": round(float(z.std(axis=0).mean()), 5),
        "min_dim_std": round(float(z.std(axis=0).min()), 5),
    }


def ridge_probe_r2(z_train: np.ndarray, y_train: np.ndarray, z_eval: np.ndarray, y_eval: np.ndarray, alpha: float = 10.0) -> Dict[str, Any]:
    """Fit Ridge probe strictly on Clean train latents, evaluate zero-shot on target domain."""
    zt = np.asarray(z_train, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)
    ze = np.asarray(z_eval, dtype=np.float64)
    ye = np.asarray(y_eval, dtype=np.float64)

    zm, zs = zt.mean(axis=0, keepdims=True), np.maximum(zt.std(axis=0, keepdims=True), 1e-6)
    xtr = np.hstack([(zt - zm) / zs, np.ones((len(zt), 1))])
    xev = np.hstack([(ze - zm) / zs, np.ones((len(ze), 1))])
    reg = np.eye(xtr.shape[1]) * alpha
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ yt)
    pred = xev @ w
    ss_res = np.sum((ye - pred) ** 2, axis=0)
    ss_tot = np.maximum(np.sum((ye - ye.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-12)
    r2_per_dim = 1.0 - ss_res / ss_tot
    rmse_per_dim = np.sqrt(np.mean((ye - pred) ** 2, axis=0))
    return {
        "mean_r2": round(float(np.mean(r2_per_dim)), 4),
        "per_dim_r2": [round(float(v), 4) for v in r2_per_dim],
        "mean_rmse": round(float(np.mean(rmse_per_dim)), 5),
        "per_dim_rmse": [round(float(v), 5) for v in rmse_per_dim],
    }


def compute_paired_stats_g1(
    name_a: str,
    name_b: str,
    ep_a: List[Dict[str, Any]],
    ep_b: List[Dict[str, Any]],
    *,
    bin_key: str = "goal_reached_clean",
    cont_key: str = "final_hand_to_beacon_dist_m",
    funnel_stages: Sequence[str] = ("approached_corridor", "cleared_obstacles_clean", "entered_reach_zone", "goal_reached_clean"),
) -> Dict[str, Any]:
    assert len(ep_a) == len(ep_b) and len(ep_a) > 0
    seeds_a = [int(e["seed"]) for e in ep_a]
    seeds_b = [int(e["seed"]) for e in ep_b]
    assert seeds_a == seeds_b, f"Seed mismatch: {seeds_a[:5]} vs {seeds_b[:5]}"

    a = np.array([bool(e[bin_key]) for e in ep_a], dtype=bool)
    b = np.array([bool(e[bin_key]) for e in ep_b], dtype=bool)
    ca = np.array([float(e[cont_key]) for e in ep_a], dtype=np.float64)
    cb = np.array([float(e[cont_key]) for e in ep_b], dtype=np.float64)
    n = len(a)
    tt = int(np.sum(a & b))
    tf_reg = int(np.sum((~a) & b))
    ft_gain = int(np.sum(a & (~b)))
    ff = int(np.sum((~a) & (~b)))
    disc = ft_gain + tf_reg

    p_mc_2s = float(binomtest(ft_gain, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    p_mc_1s = float(binomtest(ft_gain, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0
    _, p_fi = fisher_exact([[int(a.sum()), n - int(a.sum())], [int(b.sum()), n - int(b.sum())]], alternative="two-sided")

    diff = ca - cb
    if np.allclose(diff, 0.0):
        p_t, p_w = 1.0, 1.0
    else:
        p_t = float(ttest_rel(ca, cb).pvalue)
        try:
            p_w = float(wilcoxon(ca, cb, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_w = 1.0
        p_t = 1.0 if math.isnan(p_t) else p_t
        p_w = 1.0 if math.isnan(p_w) else p_w

    stage_stats: Dict[str, Dict[str, Any]] = {}
    for st in funnel_stages:
        if st in ep_a[0] and st in ep_b[0]:
            sa = np.array([bool(e[st]) for e in ep_a], dtype=bool)
            sb = np.array([bool(e[st]) for e in ep_b], dtype=bool)
            s_tt = int(np.sum(sa & sb))
            s_tf = int(np.sum((~sa) & sb))
            s_ft = int(np.sum(sa & (~sb)))
            s_ff = int(np.sum((~sa) & (~sb)))
            s_disc = s_ft + s_tf
            sp_mc = float(binomtest(s_ft, s_disc, 0.5, alternative="two-sided").pvalue) if s_disc > 0 else 1.0
            _, sp_fi = fisher_exact([[int(sa.sum()), n - int(sa.sum())], [int(sb.sum()), n - int(sb.sum())]], alternative="two-sided")
            stage_stats[st] = {
                "a_rate": round(float(sa.mean()), 4),
                "b_rate": round(float(sb.mean()), 4),
                "diff_pct_pts": round(float(sa.mean() - sb.mean()) * 100.0, 2),
                "paired_counts": {"TT": s_tt, "TF_regression": s_tf, "FT_gain": s_ft, "FF": s_ff},
                "mcnemar_exact_p_2sided": sp_mc,
                "fisher_exact_p_2sided": float(sp_fi),
                "statistically_significant_p005": bool(sp_mc < 0.05),
            }

    return {
        "pair": f"{name_a} vs {name_b}",
        "n": n,
        "a_sr": round(float(a.mean()), 4),
        "b_sr": round(float(b.mean()), 4),
        "a_hits": int(a.sum()),
        "b_hits": int(b.sum()),
        "sr_diff_pct_pts": round(float(a.mean() - b.mean()) * 100.0, 2),
        "paired_counts": {"TT": tt, "TF_regression": tf_reg, "FT_gain": ft_gain, "FF": ff},
        "gain_seeds": [seeds_a[i] for i in range(n) if a[i] and not b[i]],
        "regression_seeds": [seeds_a[i] for i in range(n) if (not a[i]) and b[i]],
        "mcnemar_exact_p_2sided": p_mc_2s,
        "mcnemar_exact_p_1sided_a_gt_b": p_mc_1s,
        "fisher_exact_p_2sided": float(p_fi),
        "sr_statistically_significant_p005": bool(p_mc_2s < 0.05),
        "a_mean_dist_m": round(float(ca.mean()), 5),
        "b_mean_dist_m": round(float(cb.mean()), 5),
        "dist_diff_m_a_minus_b": round(float(ca.mean() - cb.mean()), 5),
        "dist_paired_t_p": p_t,
        "dist_wilcoxon_p": p_w,
        "dist_statistically_significant_p005": bool(p_t < 0.05),
        "funnel_stage_stats": stage_stats,
    }
