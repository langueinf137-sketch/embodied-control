"""Commercial-safe wrapper instantiating upstream lucas-maes/le-wm (MIT) modules.

Directly imports unmodified JEPA, SIGReg, ARPredictor, Embedder, and MLP from
/scratch/embodied/repos/le-wm (commit 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac).
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from transformers import ViTConfig, ViTModel

LEWM_REPO_PATH = Path("/scratch/embodied/repos/le-wm")
if str(LEWM_REPO_PATH) not in sys.path:
    sys.path.insert(0, str(LEWM_REPO_PATH))

from jepa import JEPA  # noqa: E402
from module import ARPredictor, Embedder, MLP, SIGReg  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_lewm_git_sha(repo_path: Path = LEWM_REPO_PATH) -> str:
    """Return exact git HEAD SHA of the cloned lucas-maes/le-wm repository."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def build_lewm_model(
    action_dim: int,
    img_size: int = 224,
    patch_size: int = 14,
    embed_dim: int = 192,
    history_size: int = 3,
    predictor_depth: int = 6,
    predictor_heads: int = 16,
    predictor_mlp_dim: int = 2048,
    predictor_dim_head: int = 64,
    predictor_dropout: float = 0.1,
    projector_hidden_dim: int = 2048,
    sigreg_knots: int = 17,
    sigreg_num_proj: int = 1024,
) -> Tuple[JEPA, SIGReg, Dict[str, object]]:
    """Build exact LeWorldModel (arXiv:2603.19312) architecture from upstream le-wm.

    Uses ViT-Tiny from scratch (no pretrained weights, no EMA teacher, no stop-grad)
    + ARPredictor (AdaLN-Zero causal Transformer) + BatchNorm MLP projectors + SIGReg.
    """
    vit_cfg = ViTConfig(
        hidden_size=embed_dim,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=embed_dim * 4,
        image_size=img_size,
        patch_size=patch_size,
        num_channels=3,
        qkv_bias=True,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    encoder = ViTModel(vit_cfg, add_pooling_layer=False)

    predictor = ARPredictor(
        num_frames=history_size,
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=embed_dim,
        depth=predictor_depth,
        heads=predictor_heads,
        mlp_dim=predictor_mlp_dim,
        dim_head=predictor_dim_head,
        dropout=predictor_dropout,
        emb_dropout=0.0,
    )

    action_encoder = Embedder(
        input_dim=action_dim,
        smoothed_dim=max(10, action_dim),
        emb_dim=embed_dim,
        mlp_scale=4,
    )

    projector = MLP(
        input_dim=embed_dim,
        hidden_dim=projector_hidden_dim,
        output_dim=embed_dim,
        norm_fn=nn.BatchNorm1d,
    )
    pred_proj = MLP(
        input_dim=embed_dim,
        hidden_dim=projector_hidden_dim,
        output_dim=embed_dim,
        norm_fn=nn.BatchNorm1d,
    )

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
    )
    sigreg = SIGReg(knots=sigreg_knots, num_proj=sigreg_num_proj)

    total_params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    predictor_params = sum(p.numel() for p in model.predictor.parameters())
    meta = {
        "architecture": "LeWorldModel (lucas-maes/le-wm MIT)",
        "upstream_repo": "https://github.com/lucas-maes/le-wm",
        "upstream_sha": get_lewm_git_sha(),
        "license_tier": "commercial_safe",
        "license": "MIT",
        "img_size": img_size,
        "patch_size": patch_size,
        "embed_dim": embed_dim,
        "history_size": history_size,
        "action_dim": action_dim,
        "total_params": int(total_params),
        "encoder_params": int(encoder_params),
        "predictor_params": int(predictor_params),
        "sigreg_knots": sigreg_knots,
        "sigreg_num_proj": sigreg_num_proj,
    }
    return model, sigreg, meta


def normalize_rgb_batch(rgb_uint8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 (..., H, W, 3) or (..., 3, H, W) tensor to ImageNet-normalized float32 (..., 3, H, W)."""
    x = rgb_uint8
    if x.shape[-1] == 3 and (x.ndim < 3 or x.shape[-3] != 3):
        perm = list(range(x.ndim - 3)) + [x.ndim - 1, x.ndim - 3, x.ndim - 2]
        x = x.permute(*perm).contiguous()
    x = x.to(dtype=torch.float32) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=torch.float32).view(
        *([1] * (x.ndim - 3)), 3, 1, 1
    )
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=torch.float32).view(
        *([1] * (x.ndim - 3)), 3, 1, 1
    )
    return (x - mean) / std


@torch.no_grad()
def calibrate_bn_sequence(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    history_size: int,
    device: torch.device,
) -> None:
    """Recompute exact cumulative BatchNorm1d running stats over train_loader before eval/planning."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    if not bns:
        return
    saved_mom = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for batch in loader:
        px = normalize_rgb_batch(batch["pixels"].to(device, non_blocking=True))
        act = batch["action"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.encode({"pixels": px, "action": act})
            model.predict(out["emb"][:, :history_size], out["act_emb"][:, :history_size])
    for m, mom in zip(bns, saved_mom):
        m.momentum = mom
    model.eval()


@torch.no_grad()
def calibrate_bn_fork(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    use_fork_branch2: bool,
    device: torch.device,
) -> None:
    """Recompute exact cumulative BatchNorm1d running stats for Fork-JEPA models before eval."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    if not bns:
        return
    saved_mom = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for batch in loader:
        ctx_px = normalize_rgb_batch(batch["ctx_pixels"].to(device, non_blocking=True))
        fut1_px = normalize_rgb_batch(batch["fut1_pixels"].to(device, non_blocking=True))
        ctx_act = batch["ctx_actions"].to(device, non_blocking=True)
        act1 = batch["act1"].to(device, non_blocking=True)
        H = ctx_px.shape[1]
        act_seq1 = torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_fork_branch2:
                fut2_px = normalize_rgb_batch(batch["fut2_pixels"].to(device, non_blocking=True))
                act2 = batch["act2"].to(device, non_blocking=True)
                act_seq2 = torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)
                all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)
                emb_all = model.encode({"pixels": all_px})["emb"]
                model.predict(emb_all[:, :H], model.action_encoder(act_seq1))
                model.predict(emb_all[:, :H], model.action_encoder(act_seq2))
            else:
                all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1)], dim=1)
                emb_all = model.encode({"pixels": all_px})["emb"]
                model.predict(emb_all[:, :H], model.action_encoder(act_seq1))
    for m, mom in zip(bns, saved_mom):
        m.momentum = mom
    model.eval()


@torch.no_grad()
def compute_latent_health_metrics(
    embeddings: torch.Tensor,
    sigreg_module: SIGReg | None = None,
    sigreg_batch_size: int = 128,
) -> Dict[str, float]:
    """Compute anti-collapse & isotropic Gaussianity diagnostics on latent embeddings Z: (N, D)."""
    z = embeddings.detach().float().cpu()
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    n, d = z.shape
    mean_norm = float(z.mean(dim=0).norm().item())
    per_dim_std = z.std(dim=0, unbiased=False)
    mean_dim_std = float(per_dim_std.mean().item())
    min_dim_std = float(per_dim_std.min().item())
    max_dim_std = float(per_dim_std.max().item())

    # Centered covariance & effective rank (Roy & Vetterli, exp(Shannon entropy of normalized spectrum))
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, n)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
    probs = eigvals / eigvals.sum()
    eff_rank = float(torch.exp(-(probs * torch.log(probs)).sum()).item())

    # Off-diagonal correlation magnitude (0 = perfectly isotropic/decorrelated)
    denom = per_dim_std.clamp(min=1e-8)
    corr = cov / (denom[:, None] * denom[None, :])
    off_mask = ~torch.eye(d, dtype=torch.bool)
    mean_abs_offdiag_corr = float(corr[off_mask].abs().mean().item())
    diag_cov_mse_to_1 = float((torch.diag(cov) - 1.0).pow(2).mean().item())

    # Mean pairwise cosine similarity on a deterministic subsample (collapse -> 1.0, isotropic -> ~0.0)
    sub = z[: min(n, 512)]
    sub_norm = torch.nn.functional.normalize(sub, dim=-1)
    cos_mat = sub_norm @ sub_norm.T
    sub_mask = ~torch.eye(sub.shape[0], dtype=torch.bool)
    mean_pairwise_cos = float(cos_mat[sub_mask].mean().item())
    std_pairwise_cos = float(cos_mat[sub_mask].std().item())

    metrics: Dict[str, float] = {
        "num_samples": float(n),
        "embed_dim": float(d),
        "mean_vec_norm": round(mean_norm, 6),
        "mean_dim_std": round(mean_dim_std, 6),
        "min_dim_std": round(min_dim_std, 6),
        "max_dim_std": round(max_dim_std, 6),
        "effective_rank": round(eff_rank, 3),
        "effective_rank_ratio": round(eff_rank / float(d), 4),
        "mean_abs_offdiag_corr": round(mean_abs_offdiag_corr, 6),
        "diag_cov_mse_to_1": round(diag_cov_mse_to_1, 6),
        "mean_pairwise_cos": round(mean_pairwise_cos, 6),
        "std_pairwise_cos": round(std_pairwise_cos, 6),
    }

    if sigreg_module is not None:
        # Evaluate SIGReg Epps-Pulley statistic on a standardized batch size matching training
        batch_n = min(n, sigreg_batch_size)
        dev = next(sigreg_module.buffers()).device
        stat = float(sigreg_module(z[:batch_n].unsqueeze(0).to(dev)).item())
        metrics["sigreg_epps_pulley_b128"] = round(stat, 6)

    return metrics


def ridge_probe_r2(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    alpha: float = 10.0,
) -> Dict[str, float]:
    """Fit closed-form ridge regression from frozen latents to physical state targets; return R^2."""
    z_tr = np.asarray(z_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    z_va = np.asarray(z_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.float64)

    mean_z = z_tr.mean(axis=0, keepdims=True)
    mean_y = y_tr.mean(axis=0, keepdims=True)
    zc_tr = z_tr - mean_z
    yc_tr = y_tr - mean_y
    zc_va = z_va - mean_z

    d = zc_tr.shape[1]
    w = np.linalg.solve(zc_tr.T @ zc_tr + alpha * np.eye(d), zc_tr.T @ yc_tr)
    pred_va = zc_va @ w + mean_y
    ss_res = np.sum((y_va - pred_va) ** 2, axis=0)
    ss_tot = np.sum((y_va - y_va.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    r2_per_dim = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y_va - pred_va) ** 2)))
    return {
        "r2_mean": round(float(np.mean(r2_per_dim)), 4),
        "r2_per_dim": [round(float(v), 4) for v in r2_per_dim],
        "rmse": round(rmse, 6),
    }


def query_gpu_vram_mib() -> Dict[int, int]:
    """Query live VRAM usage (MiB) for all visible host GPUs via nvidia-smi (if available)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        res: Dict[int, int] = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit():
                res[int(parts[0])] = int(float(parts[1]))
        return res
    except Exception:
        return {}
