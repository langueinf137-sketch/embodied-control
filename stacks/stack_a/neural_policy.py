#!/usr/bin/env python3
"""Real Visuomotor Action-Chunking Transformer (ACT) Neural Policy for Stack A.

- Processes multi-camera RGB images (base_camera + hand_camera) via CoordConv + SpatialSoftmax CNN.
- Encodes q01/q99-normalized proprioceptive & task state via MLP.
- Predicts H-step action chunks via a 4+4-layer Transformer Encoder-Decoder (~7M parameters).
- Serializes weights strictly as safetensors (`model.safetensors`) alongside `policy_config.json`,
  `stats.json` (q01/q99 quantiles), and `joint_contract.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from contract import JointContract, QuantileNormalizer, save_json, sha256_file


@dataclass
class PolicyConfig:
    arch: str = "VisuomotorACTPolicy"
    camera_names: Tuple[str, ...] = ("base_camera", "hand_camera")
    image_size: int = 128
    state_dim: int = 19
    action_dim: int = 8
    chunk_size: int = 16
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.05
    vision_channels: int = 128
    normalization: str = "q01_q99"
    task_id: str = "PickCube-v1"
    control_mode: str = "pd_joint_pos"
    license_tier: str = "commercial_safe"

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["camera_names"] = list(self.camera_names)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "PolicyConfig":
        d = dict(data)
        d["camera_names"] = tuple(d["camera_names"])
        return cls(**d)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.silu(out + self.shortcut(x))


class SpatialSoftmax2d(nn.Module):
    """Differentiable 2D Spatial Softmax extracting expected (x, y) keypoint coordinates per channel."""

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(temperature)), dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, C, H, W]
        b, c, h, w = feat.shape
        temp = torch.exp(self.log_temp).clamp(min=0.05, max=10.0)
        attn = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1).reshape(b, c, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype).view(1, 1, 1, w)
        exp_x = (attn * xs).sum(dim=(2, 3))
        exp_y = (attn * ys).sum(dim=(2, 3))
        return torch.cat([exp_x, exp_y], dim=-1)  # [B, 2*C]


class CoordConvVisionEncoder(nn.Module):
    """CoordConv + Residual CNN + SpatialSoftmax + 4x4 Spatial Token Extractor."""

    def __init__(self, out_channels: int = 128, d_model: int = 256):
        super().__init__()
        # Input channels = 3 RGB + 2 normalized (x, y) coord channels = 5
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.stage1 = ResConvBlock(32, 64, stride=2)      # 128 -> 32
        self.stage2 = ResConvBlock(64, 96, stride=2)      # 32 -> 16
        self.stage3 = ResConvBlock(96, out_channels, stride=2)  # 16 -> 8
        self.spatial_softmax = SpatialSoftmax2d(temperature=1.0)
        self.kp_proj = nn.Sequential(
            nn.Linear(out_channels * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.grid_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.patch_proj = nn.Linear(out_channels, d_model)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: [B, 3, H, W] in [-1, 1]
        b, _, h, w = img.shape
        yy = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        x = torch.cat([img, xx, yy], dim=1)
        feat = self.stage3(self.stage2(self.stage1(self.stem(x))))  # [B, C, 8, 8]
        kp_tok = self.kp_proj(self.spatial_softmax(feat)).unsqueeze(1)  # [B, 1, d_model]
        patches = self.grid_pool(feat).flatten(2).transpose(1, 2)       # [B, 16, C]
        patch_toks = self.patch_proj(patches)                           # [B, 16, d_model]
        return torch.cat([kp_tok, patch_toks], dim=1)                   # [B, 17, d_model]


class VisuomotorACTPolicy(nn.Module):
    """Multi-camera Visuomotor Action-Chunking Transformer predicting H-step joint trajectories."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.vision_encoders = nn.ModuleDict(
            {cam: CoordConvVisionEncoder(cfg.vision_channels, cfg.d_model) for cam in cfg.camera_names}
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        n_enc_tokens = len(cfg.camera_names) * 17 + 1
        self.enc_pos_embed = nn.Parameter(torch.randn(1, n_enc_tokens, cfg.d_model) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_decoder_layers)
        self.action_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, cfg.action_dim),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, images: Mapping[str, torch.Tensor], state_norm: torch.Tensor) -> torch.Tensor:
        """Forward pass -> normalized action chunk [B, chunk_size, action_dim]."""
        tokens: List[torch.Tensor] = []
        for cam in self.cfg.camera_names:
            tokens.append(self.vision_encoders[cam](images[cam]))
        tokens.append(self.state_encoder(state_norm).unsqueeze(1))
        src = torch.cat(tokens, dim=1) + self.enc_pos_embed
        memory = self.encoder(src)
        queries = self.action_queries.expand(src.shape[0], -1, -1)
        dec_out = self.decoder(tgt=queries, memory=memory)
        return self.action_head(dec_out)


def preprocess_rgb_uint8(img_hwc: np.ndarray, image_size: int) -> torch.Tensor:
    """Convert uint8 [H, W, 3] RGB image to float32 [1, 3, image_size, image_size] in [-1, 1]."""
    arr = np.asarray(img_hwc, dtype=np.uint8)
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 127.5 - 1.0
    if t.shape[-2:] != (image_size, image_size):
        t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return t


def save_policy_bundle(
    out_dir: Path | str,
    model: VisuomotorACTPolicy,
    stats: Mapping[str, object],
    joint_contract: JointContract,
    train_meta: Optional[Mapping[str, object]] = None,
) -> Dict[str, str]:
    """Persist policy weights (.safetensors) + config + q01/q99 stats + joint contract."""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    weights_path = p / "model.safetensors"
    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save(state_dict, str(weights_path))
    weights_sha256 = sha256_file(weights_path)

    save_json(p / "policy_config.json", model.cfg.to_dict())
    save_json(p / "stats.json", stats)
    save_json(p / "joint_contract.json", joint_contract.to_dict())
    meta = dict(train_meta or {})
    meta.update(
        {
            "weights_file": "model.safetensors",
            "weights_sha256": weights_sha256,
            "num_parameters": model.count_parameters(),
            "normalization": "q01_q99",
        }
    )
    save_json(p / "checkpoint_meta.json", meta)
    return {
        "weights_path": str(weights_path),
        "weights_sha256": weights_sha256,
    }


class LoadedPolicyBundle:
    """Runtime neural inference wrapper for emb-policy-a server."""

    def __init__(self, bundle_dir: Path | str, device: str = "cuda"):
        p = Path(bundle_dir)
        with open(p / "policy_config.json", "r", encoding="utf-8") as f:
            self.cfg = PolicyConfig.from_dict(json.load(f))
        with open(p / "stats.json", "r", encoding="utf-8") as f:
            self.stats = json.load(f)
        with open(p / "joint_contract.json", "r", encoding="utf-8") as f:
            self.joint_contract = JointContract.from_dict(json.load(f))
        self.meta_path = p / "checkpoint_meta.json"
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}

        self.normalizer = QuantileNormalizer(self.stats)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = VisuomotorACTPolicy(self.cfg).to(self.device)
        weights_path = p / "model.safetensors"
        state_dict = safetensors_load(str(weights_path), device=str(self.device))
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self.weights_sha256 = sha256_file(weights_path)
        self.num_parameters = self.model.count_parameters()

        # Warm up CUDA kernels so first RPC inference has steady latency
        if self.device.type == "cuda":
            with torch.no_grad():
                dummy_imgs = {
                    cam: torch.zeros(1, 3, self.cfg.image_size, self.cfg.image_size, device=self.device)
                    for cam in self.cfg.camera_names
                }
                dummy_state = torch.zeros(1, self.cfg.state_dim, device=self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = self.model(dummy_imgs, dummy_state)
                torch.cuda.synchronize()

    @torch.no_grad()
    def predict_action_chunk(
        self,
        images_uint8: Mapping[str, np.ndarray],
        raw_state: np.ndarray,
    ) -> np.ndarray:
        """Run real neural forward pass on GPU -> denormalized float32 [chunk_size, action_dim]."""
        state_norm_np = self.normalizer.normalize("observation.state", np.asarray(raw_state, dtype=np.float32), clip=2.5)
        state_t = torch.from_numpy(state_norm_np).unsqueeze(0).to(self.device, non_blocking=True)
        imgs_t = {
            cam: preprocess_rgb_uint8(images_uint8[cam], self.cfg.image_size).to(self.device, non_blocking=True)
            for cam in self.cfg.camera_names
        }
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_norm = self.model(imgs_t, state_t)
            torch.cuda.synchronize()
        else:
            pred_norm = self.model(imgs_t, state_t)

        pred_norm_np = pred_norm.squeeze(0).float().cpu().numpy()
        pred_raw = self.normalizer.denormalize("action", pred_norm_np)
        lo = np.asarray(self.joint_contract.action_limits_low, dtype=np.float32)
        hi = np.asarray(self.joint_contract.action_limits_high, dtype=np.float32)
        return np.clip(pred_raw, lo, hi).astype(np.float32)
