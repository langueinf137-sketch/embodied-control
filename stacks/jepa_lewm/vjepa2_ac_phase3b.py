#!/usr/bin/env python3
"""Phase 3B: Real Pretrained Meta V-JEPA 2-AC (`vjepa2_ac_vit_giant`, MIT) Zero-Shot Transfer & 9-Bug Adapted World Model.

Runs strictly with 100% real official pretrained weights (`vjepa2-ac-vitg.pt`, MIT, zero HF token):
  - `backbone_mode = "vjepa2_ac_vit_giant_pretrained_mit"` (encoder ~1.01B ViT-g + predictor ~300M).
  - Hard-freezes the 1.01B V-JEPA 2 ViT-g encoder and asserts identical pre-/post-training parameter
    checksum (zero catastrophic forgetting of ImageNet/Video OOD invariance).

Implements BOTH required Phase 3B empirical experiments on identical blind test pool `8000..8047` (n=48):
  - **Experiment 3B-1 (Zero-Shot DROID -> PushCube Transfer Probes & Zero-Shot DROID Predictor)**:
      1. 6D `[cube_xyz, tcp_xyz]`, 5D `[cube_xy, tcp_xyz]`, and 6D `[cube_xy, tcp_xy, goal_xy]` Ridge probes
         fit strictly on Clean training demos (ep 0..179), evaluated on held-out demos (ep 180..199) under
         BOTH Clean ID AND Shared Visual OOD (`visual_ood.py`), plus Clean<->OOD latent cosine stability.
      2. Unmodified zero-shot Meta DROID `vjepa2_ac_predictor` evaluated on exact held-out `n=232` forks
         (episodes 99..127, including active-contact `cube_div > 2mm` subset) using ManiSkill 3 7D TCP pose
         & 7D pose-delta mapping in BOTH world frame AND camera-extrinsic frame (per upstream `droid.py`).
  - **Experiment 3B-2 (Frozen 1.01B V-JEPA 2 ViT-g + 9-Bug-Fixed Multi-Step Adapter + Closed-Loop Blind Eval)**:
      1. Trains `V-JEPA2-Adapted-v3` (Spatial Attention Pooler on frozen 1408-d spatial grid -> 192-d latent +
         upstream MIT `le-wm` `ARPredictor` + `Embedder` + `SIGReg` + `Fork-IDM`, inheriting ALL 9 Bug fixes:
         stop-grad `fork_diff`, calibrated `SIGReg`, relative `ActionStandardScaler`, `K=4` BPTT rollout,
         focused fork pred + fork IDM), exercising real `RESUME=auto` checkpoint recovery (`ep 0->30 -> 30->60`).
      2. Symmetrically trains Equal-SNR (`std == 1.000` BEFORE `latent_noise_std = 0.08`) `FlowInLatentPolicy`
         heads on BOTH `V-JEPA2-Adapted-v3` (192-d) AND `V-JEPA2-Raw` (1408-d mean-pooled frozen ViT-g).
      3. Evaluates BOTH on blind seeds `8000..8047` (n=48):
           - **3B-2b (Equal-SNR Flow Closed-Loop)**: Clean ID AND Shared Visual OOD (`visual_ood.py`);
           - **3B-2c (Horizon-Matched `H=4` Subgoal Planning)**: symmetric `Flow N=1`, `Rerank-16`
             (using `V-JEPA2-Adapted-v3` `ARPredictor` and Meta's unmodified DROID `vjepa2_ac_predictor` on
             `V-JEPA2-Raw`), and `CEM-MPC` (`H=4`) with full Exact McNemar / Fisher / Paired-t / Wilcoxon stats.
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
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from scipy.spatial.transform import Rotation
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Read-only imports from synced workspace, optional pydeps (timm), & upstream MIT repos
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
    build_horizon_matched_subgoal_scenarios,
    paired_binary_and_continuous_stats,
)
from flow_in_jepa_latent import (  # noqa: E402
    FlowInLatentPolicy,
    denorm_q01_q99_torch,
    sha256_file,
    state_dict_checksum,
    train_flow_in_latent,
)
from lewm_model import compute_latent_health_metrics, get_lewm_git_sha, ridge_probe_r2  # noqa: E402
from maniskill_fork_adapter import ManiSkillForkAdapter  # noqa: E402
from maniskill_fork_jepa import (  # noqa: E402
    ActionStandardScaler,
    compute_fork_diff_loss,
    compute_relative_actions,
    exact_paired_binary_stats,
)
from module import ARPredictor, Embedder, SIGReg  # noqa: E402
from visual_ood import apply_visual_ood  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONE_MODE_REAL_MIT = "vjepa2_ac_vit_giant_pretrained_mit"
MAX_CUDA_TUPLE = (12, 8)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_cuda_le_128() -> str:
    cuda_ver = getattr(torch.version, "cuda", None) or ""
    if torch.cuda.is_available():
        parts = tuple(int(p) for p in cuda_ver.split(".")[:2])
        if parts > MAX_CUDA_TUPLE:
            raise RuntimeError(f"CUDA contract violation: torch CUDA {cuda_ver} > 12.8")
    return cuda_ver


def load_real_vjepa2_ac(
    ckpt_path: Path,
    device: torch.device,
    vjepa2_repo: Path = VJEPA2_DIR,
) -> Tuple[nn.Module, nn.Module, Dict[str, Any]]:
    """Load 100% real official MIT facebookresearch/vjepa2 vjepa2_ac_vit_giant weights."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Official V-JEPA 2-AC checkpoint missing: {ckpt_path}")
    if str(vjepa2_repo) not in sys.path:
        sys.path.insert(0, str(vjepa2_repo))

    from src.hub.backbones import _clean_backbone_key, vjepa2_ac_vit_giant

    t0 = time.perf_counter()
    ckpt_sha = sha256_file(ckpt_path)
    ckpt_bytes = ckpt_path.stat().st_size

    encoder, predictor = vjepa2_ac_vit_giant(pretrained=False)
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    enc_sd = _clean_backbone_key(sd["encoder"])
    enc_inc = encoder.load_state_dict(enc_sd, strict=False)
    pred_sd = _clean_backbone_key(sd["predictor"])
    predictor.load_state_dict(pred_sd, strict=True)
    del sd, enc_sd, pred_sd

    encoder = encoder.to(device=device, dtype=torch.bfloat16).eval()
    predictor = predictor.to(device=device, dtype=torch.bfloat16).eval()
    encoder.requires_grad_(False)
    predictor.requires_grad_(False)

    enc_params = int(sum(p.numel() for p in encoder.parameters()))
    pred_params = int(sum(p.numel() for p in predictor.parameters()))
    # Checksum over fp16/bf16 bytes via float32 view or raw uint8 view
    h_enc = hashlib.sha256()
    for k in sorted(encoder.state_dict().keys()):
        t = encoder.state_dict()[k].detach().cpu().contiguous().view(torch.uint8).numpy()
        h_enc.update(k.encode("utf-8"))
        h_enc.update(t.tobytes())
    enc_param_sha = h_enc.hexdigest()

    meta = {
        "backbone_mode": BACKBONE_MODE_REAL_MIT,
        "license": "MIT",
        "license_tier": "commercial_safe",
        "ckpt_path": str(ckpt_path),
        "ckpt_bytes": int(ckpt_bytes),
        "ckpt_sha256": ckpt_sha,
        "encoder_params": enc_params,
        "predictor_params": pred_params,
        "total_params": enc_params + pred_params,
        "encoder_embed_dim": int(encoder.embed_dim),
        "encoder_missing_keys": list(enc_inc.missing_keys),
        "encoder_unexpected_keys": list(enc_inc.unexpected_keys),
        "encoder_frozen_param_sha256": enc_param_sha,
        "load_s": round(time.perf_counter() - t0, 2),
    }
    return encoder, predictor, meta


def encoder_bf16_checksum(encoder: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(encoder.state_dict().keys()):
        t = encoder.state_dict()[k].detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


@torch.no_grad()
def encode_images_vjepa2(
    encoder: nn.Module,
    rgb_uint8_batch: np.ndarray,  # (N, H, W, 3) uint8
    device: torch.device,
    batch_size: int = 32,
    pool_grid: int = 4,
    return_full_tokens: bool = False,
) -> Dict[str, np.ndarray]:
    """Encode RGB uint8 frames with frozen 1.01B V-JEPA 2 ViT-g using official tubelet T=2 + LayerNorm."""
    N = int(rgb_uint8_batch.shape[0])
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    pooled_list: List[np.ndarray] = []
    grid_list: List[np.ndarray] = []
    full_list: List[np.ndarray] = []

    for i in range(0, N, batch_size):
        chunk = torch.from_numpy(rgb_uint8_batch[i : i + batch_size]).to(device, non_blocking=True)
        # (B, H, W, 3) -> (B, 3, H, W) float [0, 1]
        x = chunk.permute(0, 3, 1, 2).contiguous().float() / 255.0
        if x.shape[-2:] != (256, 256):
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        x = (x - mean_t) / std_t
        # Official V-JEPA 2-AC single-frame tubelet repeat T=2 -> (B, 3, 2, 256, 256)
        clip = x.unsqueeze(2).repeat(1, 1, 2, 1, 1).to(dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok = encoder(clip)  # (B, 256, 1408)
            tok = F.layer_norm(tok, (tok.size(-1),))
        tok_f = tok.float()
        B, P, D = tok_f.shape
        g_sz = int(round(math.sqrt(P)))  # 16
        pooled_list.append(tok_f.mean(dim=1).to(torch.float16).cpu().numpy())
        # Spatial grid pooling (16x16 -> pool_grid x pool_grid) preserving 2D object/TCP geometry
        grid_2d = tok_f.view(B, g_sz, g_sz, D).permute(0, 3, 1, 2)  # (B, D, 16, 16)
        grid_p = F.adaptive_avg_pool2d(grid_2d, (pool_grid, pool_grid))  # (B, D, G, G)
        grid_seq = grid_p.permute(0, 2, 3, 1).reshape(B, pool_grid * pool_grid, D)
        grid_list.append(grid_seq.to(torch.float16).cpu().numpy())
        if return_full_tokens:
            full_list.append(tok_f.to(torch.float16).cpu().numpy())

    out = {
        "pooled": np.concatenate(pooled_list, axis=0),      # (N, 1408) fp16
        "grid": np.concatenate(grid_list, axis=0),          # (N, G*G, 1408) fp16
    }
    if return_full_tokens:
        out["full"] = np.concatenate(full_list, axis=0)     # (N, 256, 1408) fp16
    return out


@torch.no_grad()
def encode_single_rgb_vjepa2(
    encoder: nn.Module,
    rgb_uint8: np.ndarray,
    device: torch.device,
    pool_grid: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode single (H, W, 3) uint8 RGB frame -> (pooled (1,1408), grid (1,16,1408), full (1,256,1408)) float32."""
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x = torch.from_numpy(rgb_uint8).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    if x.shape[-2:] != (256, 256):
        x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    x = (x - mean_t) / std_t
    clip = x.unsqueeze(2).repeat(1, 1, 2, 1, 1).to(dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tok = F.layer_norm(encoder(clip), (encoder.embed_dim,))
    tok_f = tok.float()  # (1, 256, 1408)
    pooled = tok_f.mean(dim=1)  # (1, 1408)
    grid_2d = tok_f.view(1, 16, 16, -1).permute(0, 3, 1, 2)
    grid = F.adaptive_avg_pool2d(grid_2d, (pool_grid, pool_grid)).permute(0, 2, 3, 1).reshape(1, pool_grid * pool_grid, -1)
    return pooled, grid, tok_f


# ---------------------------------------------------------------------------
# DROID 7D Pose / Action Mapping (Exact upstream app/vjepa_droid/droid.py & mpc_utils.py)
# ---------------------------------------------------------------------------

def ms3_tcp_to_droid_pose7(
    tcp_pose_7: np.ndarray,          # [x, y, z, qw, qx, qy, qz]
    gripper_cmd: float,              # ManiSkill: +1 open, -1 closed -> DROID closedness in [0, 1]
    world2cam_4x4: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert ManiSkill 3 TCP pose (qw,qx,qy,qz) to DROID 7D [x, y, z, roll, pitch, yaw, closedness]."""
    p = np.asarray(tcp_pose_7[:3], dtype=np.float64)
    qw, qx, qy, qz = [float(v) for v in tcp_pose_7[3:7]]
    rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = p
    if world2cam_4x4 is not None:
        T = np.asarray(world2cam_4x4, dtype=np.float64) @ T
    xyz = T[:3, 3]
    euler = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=False)
    # ManiSkill gripper: -1.0 = closed, +1.0 = open -> DROID closedness: 1.0 = closed, 0.0 = open
    closedness = float(np.clip((1.0 - float(gripper_cmd)) * 0.5, 0.0, 1.0))
    return np.concatenate([xyz, euler, [closedness]], axis=0).astype(np.float32)


def droid_pose_diff_7d(start_7: np.ndarray, end_7: np.ndarray) -> np.ndarray:
    """Exact upstream `poses_to_diff(start, end)` from facebookresearch/vjepa2/notebooks/utils/mpc_utils.py."""
    s_xyz, e_xyz = start_7[:3].astype(np.float64), end_7[:3].astype(np.float64)
    xyz_diff = e_xyz - s_xyz
    s_rot = Rotation.from_euler("xyz", start_7[3:6].astype(np.float64), degrees=False).as_matrix()
    e_rot = Rotation.from_euler("xyz", end_7[3:6].astype(np.float64), degrees=False).as_matrix()
    theta_diff = Rotation.from_matrix(e_rot @ s_rot.T).as_euler("xyz", degrees=False)
    grip_diff = np.array([float(end_7[6]) - float(start_7[6])], dtype=np.float64)
    return np.concatenate([xyz_diff, theta_diff, grip_diff], axis=0).astype(np.float32)


@torch.no_grad()
def evaluate_zeroshot_droid_predictor_on_forks(
    predictor: nn.Module,
    val_ctx_full: np.ndarray,      # (M, 3, 256, 1408) fp16
    val_fut1_full: np.ndarray,     # (M, 256, 1408) fp16
    val_fut2_full: np.ndarray,     # (M, 256, 1408) fp16
    val_ctx_tcp: np.ndarray,       # (M, 3, 7)
    val_fut1_tcp: np.ndarray,      # (M, 7)
    val_fut2_tcp: np.ndarray,      # (M, 7)
    val_ctx_acts: np.ndarray,      # (M, 2, 8)
    val_act1: np.ndarray,          # (M, 8)
    val_act2: np.ndarray,          # (M, 8)
    val_cube_div: np.ndarray,      # (M,)
    cam_ext_cv: np.ndarray,        # (4, 4)
    device: torch.device,
) -> Dict[str, Any]:
    """Experiment 3B-1b: Evaluate unmodified zero-shot Meta DROID vjepa2_ac_predictor on held-out PushCube forks."""
    M = int(val_fut1_full.shape[0])
    contact_mask = val_cube_div > 0.002
    results: Dict[str, Any] = {}

    for frame_mode, ext_mat in (("camera_extrinsic_cv", cam_ext_cv), ("world_frame", None)):
        # Build 7D DROID states & actions for each fork (T_ctx = 1 latest frame AND T_ctx = 3 full history)
        for ctx_len in (1, 3):
            hits_l1: List[bool] = []
            hits_l2: List[bool] = []
            cos_deltas: List[float] = []
            l1_errs: List[float] = []
            l2_errs: List[float] = []
            t0 = time.perf_counter()

            bs = 8
            for i in range(0, M, bs):
                j = min(M, i + bs)
                B = j - i
                states_seq = np.zeros((B, ctx_len, 7), dtype=np.float32)
                acts1_seq = np.zeros((B, ctx_len, 7), dtype=np.float32)
                acts2_seq = np.zeros((B, ctx_len, 7), dtype=np.float32)

                for b_idx, idx in enumerate(range(i, j)):
                    g_hist = [float(val_ctx_acts[idx, 0, 7]), float(val_ctx_acts[idx, 0, 7]), float(val_ctx_acts[idx, 1, 7])]
                    p_hist = [ms3_tcp_to_droid_pose7(val_ctx_tcp[idx, t], g_hist[t], ext_mat) for t in range(3)]
                    p_f1 = ms3_tcp_to_droid_pose7(val_fut1_tcp[idx], float(val_act1[idx, 7]), ext_mat)
                    p_f2 = ms3_tcp_to_droid_pose7(val_fut2_tcp[idx], float(val_act2[idx, 7]), ext_mat)
                    if ctx_len == 1:
                        states_seq[b_idx, 0] = p_hist[2]
                        acts1_seq[b_idx, 0] = droid_pose_diff_7d(p_hist[2], p_f1)
                        acts2_seq[b_idx, 0] = droid_pose_diff_7d(p_hist[2], p_f2)
                    else:
                        states_seq[b_idx, 0] = p_hist[0]
                        states_seq[b_idx, 1] = p_hist[1]
                        states_seq[b_idx, 2] = p_hist[2]
                        a_01 = droid_pose_diff_7d(p_hist[0], p_hist[1])
                        a_12 = droid_pose_diff_7d(p_hist[1], p_hist[2])
                        acts1_seq[b_idx, 0] = a_01
                        acts1_seq[b_idx, 1] = a_12
                        acts1_seq[b_idx, 2] = droid_pose_diff_7d(p_hist[2], p_f1)
                        acts2_seq[b_idx, 0] = a_01
                        acts2_seq[b_idx, 1] = a_12
                        acts2_seq[b_idx, 2] = droid_pose_diff_7d(p_hist[2], p_f2)

                z_ctx_np = val_ctx_full[i:j, -ctx_len:, :, :]  # (B, ctx_len, 256, 1408)
                z_ctx = torch.from_numpy(z_ctx_np).to(device=device, dtype=torch.bfloat16).reshape(B, ctx_len * 256, 1408)
                z_f1 = torch.from_numpy(val_fut1_full[i:j]).to(device=device, dtype=torch.float32)
                z_f2 = torch.from_numpy(val_fut2_full[i:j]).to(device=device, dtype=torch.float32)
                s_t = torch.from_numpy(states_seq).to(device=device, dtype=torch.bfloat16)
                a1_t = torch.from_numpy(acts1_seq).to(device=device, dtype=torch.bfloat16)
                a2_t = torch.from_numpy(acts2_seq).to(device=device, dtype=torch.bfloat16)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p1 = F.layer_norm(predictor(z_ctx, a1_t, s_t)[:, -256:], (1408,)).float()
                    p2 = F.layer_norm(predictor(z_ctx, a2_t, s_t)[:, -256:], (1408,)).float()

                # Branch matching: true pairs (p1->z_f1, p2->z_f2) vs swapped (p1->z_f2, p2->z_f1)
                d11_l1 = (p1 - z_f1).abs().mean(dim=(1, 2))
                d22_l1 = (p2 - z_f2).abs().mean(dim=(1, 2))
                d12_l1 = (p1 - z_f2).abs().mean(dim=(1, 2))
                d21_l1 = (p2 - z_f1).abs().mean(dim=(1, 2))
                match_l1 = (d11_l1 + d22_l1) < (d12_l1 + d21_l1)

                d11_l2 = (p1 - z_f1).pow(2).mean(dim=(1, 2))
                d22_l2 = (p2 - z_f2).pow(2).mean(dim=(1, 2))
                d12_l2 = (p1 - z_f2).pow(2).mean(dim=(1, 2))
                d21_l2 = (p2 - z_f1).pow(2).mean(dim=(1, 2))
                match_l2 = (d11_l2 + d22_l2) < (d12_l2 + d21_l2)

                pred_delta = (p1 - p2).reshape(B, -1)
                true_delta = (z_f1 - z_f2).reshape(B, -1)
                cos_b = F.cosine_similarity(pred_delta, true_delta, dim=-1, eps=1e-6)

                hits_l1.extend(match_l1.cpu().numpy().tolist())
                hits_l2.extend(match_l2.cpu().numpy().tolist())
                cos_deltas.extend(cos_b.cpu().numpy().tolist())
                l1_errs.extend((0.5 * (d11_l1 + d22_l1)).cpu().numpy().tolist())
                l2_errs.extend((0.5 * (d11_l2 + d22_l2)).cpu().numpy().tolist())

            h_l1 = np.array(hits_l1, dtype=bool)
            h_l2 = np.array(hits_l2, dtype=bool)
            key = f"{frame_mode}__ctx{ctx_len}"
            results[key] = {
                "frame_mode": frame_mode,
                "ctx_len": ctx_len,
                "n_all": M,
                "n_contact": int(np.sum(contact_mask)),
                "branch_match_l1_all": round(float(np.mean(h_l1)), 4),
                "branch_match_l1_all_hits": int(np.sum(h_l1)),
                "branch_match_l1_contact": round(float(np.mean(h_l1[contact_mask])), 4),
                "branch_match_l1_contact_hits": int(np.sum(h_l1[contact_mask])),
                "branch_match_l2_all": round(float(np.mean(h_l2)), 4),
                "branch_match_l2_contact": round(float(np.mean(h_l2[contact_mask])), 4),
                "delta_z_cosine_mean": round(float(np.mean(cos_deltas)), 4),
                "delta_z_cosine_contact": round(float(np.mean(np.array(cos_deltas)[contact_mask])), 4),
                "pred_l1_err": round(float(np.mean(l1_errs)), 5),
                "pred_l2_mse": round(float(np.mean(l2_errs)), 5),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "hits_l1_vec": [int(v) for v in h_l1],
            }
    return results


# ---------------------------------------------------------------------------
# Experiment 3B-2: V-JEPA2-Adapted-v3 (Spatial Attention Adapter + 9-Bug K=4 BPTT WM)
# ---------------------------------------------------------------------------

class SpatialAttentionLatentProjector(nn.Module):
    """Lightweight trainable spatial-attention pooler mapping frozen V-JEPA 2 (16, 1408) grid -> 192-d latent."""

    def __init__(self, in_dim: int = 1408, num_tokens: int = 16, embed_dim: int = 192, hidden_dim: int = 512):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.tok_proj = nn.Linear(in_dim, hidden_dim)
        self.attn_q = nn.Parameter(torch.randn(1, 2, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=0.05, batch_first=True)
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, grid_tokens: torch.Tensor) -> torch.Tensor:
        """grid_tokens: (..., G*G, 1408) -> (..., embed_dim)."""
        orig_shape = grid_tokens.shape[:-2]
        P, D = grid_tokens.shape[-2], grid_tokens.shape[-1]
        x = grid_tokens.reshape(-1, P, D).float()
        h = self.tok_proj(self.in_norm(x)) + self.pos_emb[:, :P, :]
        q = self.attn_q.expand(h.shape[0], -1, -1)
        attn_out, _ = self.cross_attn(q, h, h, need_weights=False)  # (B, 2, hidden)
        z = self.out_mlp(attn_out.reshape(h.shape[0], -1))
        return z.reshape(*orig_shape, -1)


class VJEPA2AdaptedWorldModel(nn.Module):
    """Frozen 1.01B V-JEPA 2 ViT-g + trainable SpatialAttentionLatentProjector + upstream MIT le-wm ARPredictor."""

    def __init__(
        self,
        in_dim: int = 1408,
        num_tokens: int = 16,
        embed_dim: int = 192,
        action_dim: int = 8,
        history_size: int = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.projector = SpatialAttentionLatentProjector(in_dim=in_dim, num_tokens=num_tokens, embed_dim=embed_dim)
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
        self.idm_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )

    def encode_grid(self, grid_tokens: torch.Tensor) -> torch.Tensor:
        return self.projector(grid_tokens)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return self.predictor(emb, act_emb)

    @torch.no_grad()
    def rollout_cost(
        self,
        z_ctx: torch.Tensor,         # (N, H_ctx, 192)
        act_seq_norm: torch.Tensor,  # (N, H_ctx - 1 + H_plan, 8)
        z_goal: torch.Tensor,        # (1, 192)
        horizon: int = 4,
    ) -> torch.Tensor:
        emb = z_ctx
        H_ctx = emb.shape[1]
        a_emb_all = self.action_encoder(act_seq_norm)
        for k in range(horizon):
            ctx_e = emb[:, -self.history_size :]
            t_win = ctx_e.shape[1]
            # Exact alignment with pretrained_jepa_v3.py:L405-L407 for all H_ctx >= 1 (incl. H_ctx < history_size)
            a_end = (H_ctx - 1) + k + 1
            a_start = a_end - t_win
            ctx_a = a_emb_all[:, a_start:a_end]
            pred_next = self.predict(ctx_e, ctx_a)[:, -1:]
            emb = torch.cat([emb, pred_next], dim=1)
        return (emb[:, -1].float() - z_goal.float()).pow(2).sum(dim=-1)


class DemoWindowGridDataset(Dataset):
    def __init__(self, demo_grid: np.ndarray, demo_rel_act_norm: np.ndarray, ep_starts: np.ndarray, ep_lengths: np.ndarray, ep_indices: range, win_len: int):
        self.grid = demo_grid
        self.act = demo_rel_act_norm
        self.samples: List[Tuple[int, int]] = []
        for ep in ep_indices:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            if L >= win_len:
                for off in range(L - win_len + 1):
                    self.samples.append((s0 + off, win_len))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s, w = self.samples[idx]
        return torch.from_numpy(self.grid[s : s + w]), torch.from_numpy(self.act[s : s + w])


class ForkGridDataset(Dataset):
    def __init__(self, ctx_grid: np.ndarray, fut1_grid: np.ndarray, fut2_grid: np.ndarray, ctx_act_norm: np.ndarray, act1_norm: np.ndarray, act2_norm: np.ndarray, indices: np.ndarray):
        self.ctx_g = ctx_grid[indices]
        self.f1_g = fut1_grid[indices]
        self.f2_g = fut2_grid[indices]
        self.ctx_a = ctx_act_norm[indices]
        self.a1 = act1_norm[indices]
        self.a2 = act2_norm[indices]

    def __len__(self) -> int:
        return len(self.a1)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_g": torch.from_numpy(self.ctx_g[idx]),
            "f1_g": torch.from_numpy(self.f1_g[idx]),
            "f2_g": torch.from_numpy(self.f2_g[idx]),
            "ctx_a": torch.from_numpy(self.ctx_a[idx]),
            "a1": torch.from_numpy(self.a1[idx]),
            "a2": torch.from_numpy(self.a2[idx]),
        }


def save_adapter_checkpoint(
    latest_dir: Path,
    model: VJEPA2AdaptedWorldModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: ActionStandardScaler,
    epoch: int,
    resumed_from_epoch: int,
    history: List[Dict[str, float]],
) -> Dict[str, Any]:
    latest_dir.mkdir(parents=True, exist_ok=True)
    tmp_st = latest_dir / "model.safetensors.tmp"
    final_st = latest_dir / "model.safetensors"
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp_st))
    tmp_st.replace(final_st)
    model_sha = sha256_file(final_st)

    tmp_pt = latest_dir / "training_state.pt.tmp"
    final_pt = latest_dir / "training_state.pt"
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_dict": scaler.to_dict(),
            "history": history,
            "model_sha256": model_sha,
        },
        tmp_pt,
    )
    tmp_pt.replace(final_pt)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backbone_mode": BACKBONE_MODE_REAL_MIT,
        "epoch": int(epoch),
        "resumed_from_epoch": int(resumed_from_epoch),
        "model_sha256": model_sha,
        "scaler": scaler.to_dict(),
    }
    (latest_dir / "checkpoint_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def train_vjepa2_adapted_v3(
    model: VJEPA2AdaptedWorldModel,
    demo_ds: Dataset,
    fork_ds: Dataset,
    scaler: ActionStandardScaler,
    out_dir: Path,
    epochs: int,
    resume_mode: str,
    device: torch.device,
    lr: float = 3e-4,
    alpha_fork: float = 0.25,
    fork_cos_weight: float = 0.15,
    idm_weight: float = 0.50,
    sigreg_weight: float = 0.04,
    history_size: int = 3,
    rollout_steps: int = 4,
    seed: int = 9096,
) -> Dict[str, Any]:
    """Train V-JEPA2-Adapted-v3 with all 9 Bug fixes + RESUME=auto checkpointing."""
    set_all_seeds(seed)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    latest_dir = out_dir / "latest"
    start_epoch = 0
    history: List[Dict[str, float]] = []
    resume_pt = latest_dir / "training_state.pt"
    if resume_mode == "auto" and resume_pt.is_file():
        st = torch.load(str(resume_pt), map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state_dict"], strict=True)
        opt.load_state_dict(st["optimizer_state_dict"])
        sched.load_state_dict(st["scheduler_state_dict"])
        sched.T_max = max(int(sched.T_max), int(epochs))
        start_epoch = int(st["epoch"])
        history = list(st.get("history", []))
        print(f"[vjepa2_adapted_v3] RESUMED from {resume_pt} at epoch {start_epoch} -> {epochs}", flush=True)

    demo_loader = DataLoader(demo_ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0)
    fork_loader = DataLoader(fork_ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)

    t0 = time.perf_counter()
    ckpt_meta: Dict[str, Any] = {}
    for ep in range(start_epoch + 1, epochs + 1):
        model.train()
        fork_iter = iter(fork_loader)
        ep_tot, ep_bptt, ep_fdiff, ep_idm, ep_sig = [], [], [], [], []

        for d_g, d_a in demo_loader:
            try:
                fb = next(fork_iter)
            except StopIteration:
                fork_iter = iter(fork_loader)
                fb = next(fork_iter)

            d_g = d_g.to(device, non_blocking=True).float()
            d_a = d_a.to(device, non_blocking=True).float()
            f_ctx_g = fb["ctx_g"].to(device, non_blocking=True).float()
            f_z1_g = fb["f1_g"].to(device, non_blocking=True).float()
            f_z2_g = fb["f2_g"].to(device, non_blocking=True).float()
            f_ctx_a = fb["ctx_a"].to(device, non_blocking=True).float()
            f_a1 = fb["a1"].to(device, non_blocking=True).float()
            f_a2 = fb["a2"].to(device, non_blocking=True).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Demo K=4 teacher-forcing-free autoregressive BPTT (Bug #4)
                d_emb = model.encode_grid(d_g)  # (B, H+K, 192)
                d_aemb = model.action_encoder(d_a)
                roll = d_emb[:, :history_size]
                bptt_losses = []
                for k in range(rollout_steps):
                    ctx_e = roll[:, -history_size:]
                    ctx_a = d_aemb[:, k : k + history_size]
                    pred_next = model.predict(ctx_e, ctx_a)[:, -1:]
                    tgt_next = d_emb[:, history_size + k : history_size + k + 1].detach()
                    bptt_losses.append((pred_next.float() - tgt_next.float()).pow(2).mean())
                    roll = torch.cat([roll, pred_next], dim=1)
                bptt_loss = torch.stack(bptt_losses).mean()

                # Demo IDM
                d_idm_pred = model.idm_head(torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1))
                idm_demo = (d_idm_pred - d_a[:, :-1].float()).pow(2).mean()

                # Fork single-forward encode + focused fork pred + stop-grad fork_diff + fork IDM (Bugs #1, #6, #7)
                all_fg = torch.cat([f_ctx_g, f_z1_g.unsqueeze(1), f_z2_g.unsqueeze(1)], dim=1)
                f_emb = model.encode_grid(all_fg)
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

            # Equal-batch SIGReg (Bug #2)
            demo_sig = sigreg(d_emb.float().transpose(0, 1))
            aux_sig = sigreg(torch.cat([z1.float(), z2.float()], dim=0).unsqueeze(0))
            sig_loss = 0.5 * (demo_sig + aux_sig)

            total = bptt_loss + 0.5 * aux_pred + alpha_fork * fork_diff_l + idm_weight * idm_loss + sigreg_weight * sig_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_tot.append(float(total.item()))
            ep_bptt.append(float(bptt_loss.item()))
            ep_fdiff.append(float(fork_diff_l.item()))
            ep_idm.append(float(idm_loss.item()))
            ep_sig.append(float(sig_loss.item()))

        sched.step()
        row = {
            "epoch": ep,
            "total_loss": round(float(np.mean(ep_tot)), 5),
            "bptt_loss": round(float(np.mean(ep_bptt)), 5),
            "fork_diff": round(float(np.mean(ep_fdiff)), 5),
            "idm_loss": round(float(np.mean(ep_idm)), 5),
            "sigreg_loss": round(float(np.mean(ep_sig)), 5),
            "sigreg_share_pct": round(100.0 * sigreg_weight * float(np.mean(ep_sig)) / max(float(np.mean(ep_tot)), 1e-8), 2),
        }
        history.append(row)
        if ep % 15 == 0 or ep == epochs:
            ckpt_meta = save_adapter_checkpoint(latest_dir, model, opt, sched, scaler, ep, start_epoch, history)
            print(
                f"[vjepa2_adapted_v3] ep={ep}/{epochs} tot={row['total_loss']:.4f} bptt={row['bptt_loss']:.4f} "
                f"fdiff={row['fork_diff']:.4f} idm={row['idm_loss']:.4f} sig_share={row['sigreg_share_pct']:.1f}% sha={ckpt_meta['model_sha256'][:12]}",
                flush=True,
            )

    return {
        "resumed_from_epoch": start_epoch,
        "final_epoch": epochs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "initial_loss": history[0]["total_loss"],
        "final_loss": history[-1]["total_loss"],
        "final_sigreg_share_pct": history[-1]["sigreg_share_pct"],
        "checkpoint_meta": ckpt_meta,
        "history_tail": history[-5:],
    }


@torch.no_grad()
def evaluate_adapted_v3_stage1_diagnostics(
    model: VJEPA2AdaptedWorldModel,
    val_ctx_g: np.ndarray,
    val_f1_g: np.ndarray,
    val_f2_g: np.ndarray,
    val_ctx_g_ood: np.ndarray,
    val_f1_g_ood: np.ndarray,
    val_f2_g_ood: np.ndarray,
    val_ctx_a_norm: np.ndarray,
    val_a1_norm: np.ndarray,
    val_a2_norm: np.ndarray,
    val_cube_div: np.ndarray,
    demo_grid_clean: np.ndarray,
    demo_grid_ood: np.ndarray,
    demo_phys: np.ndarray,
    demo_rel_act_norm: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    device: torch.device,
    history_size: int = 3,
    rollout_steps: int = 4,
) -> Dict[str, Any]:
    """Compute held-out Clean & Visual-OOD branch match, K=1..4 rollout MSE, latent health, Clean<->OOD stability, and 6D/5D probes."""
    model.eval()
    M = len(val_a1_norm)
    contact_mask = val_cube_div > 0.002

    seq_a1 = torch.cat([torch.from_numpy(val_ctx_a_norm).to(device), torch.from_numpy(val_a1_norm).to(device).unsqueeze(1)], dim=1)
    seq_a2 = torch.cat([torch.from_numpy(val_ctx_a_norm).to(device), torch.from_numpy(val_a2_norm).to(device).unsqueeze(1)], dim=1)
    a1_emb = model.action_encoder(seq_a1)
    a2_emb = model.action_encoder(seq_a2)

    def _eval_fork_split(cg: np.ndarray, f1g: np.ndarray, f2g: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f_ctx = model.encode_grid(torch.from_numpy(cg).to(device).float())
        z1 = model.encode_grid(torch.from_numpy(f1g).to(device).float())
        z2 = model.encode_grid(torch.from_numpy(f2g).to(device).float())
        p1 = model.predict(f_ctx, a1_emb)[:, -1].float()
        p2 = model.predict(f_ctx, a2_emb)[:, -1].float()
        d11 = (p1 - z1.float()).pow(2).mean(dim=-1)
        d22 = (p2 - z2.float()).pow(2).mean(dim=-1)
        d12 = (p1 - z2.float()).pow(2).mean(dim=-1)
        d21 = (p2 - z1.float()).pow(2).mean(dim=-1)
        h_vec = ((d11 + d22) < (d12 + d21)).cpu().numpy().astype(bool)
        c_vec = F.cosine_similarity(p1 - p2, z1.float() - z2.float(), dim=-1, eps=1e-6).cpu().numpy()
        return h_vec, c_vec

    # 1. Counterfactual fork branch matching (Clean ID AND Zero-Shot Shared Visual OOD!)
    hits, cos_v = _eval_fork_split(val_ctx_g, val_f1_g, val_f2_g)
    hits_ood, cos_v_ood = _eval_fork_split(val_ctx_g_ood, val_f1_g_ood, val_f2_g_ood)

    # 2. Encode all Clean & Visual OOD demos -> 192-d
    z_clean_list, z_ood_list = [], []
    for i in range(0, len(demo_grid_clean), 256):
        z_clean_list.append(model.encode_grid(torch.from_numpy(demo_grid_clean[i : i + 256]).to(device).float()).cpu().numpy())
        z_ood_list.append(model.encode_grid(torch.from_numpy(demo_grid_ood[i : i + 256]).to(device).float()).cpu().numpy())
    z_clean = np.concatenate(z_clean_list, axis=0)
    z_ood = np.concatenate(z_ood_list, axis=0)

    n_train_ep = int(len(ep_starts) * 0.90)
    tr_end = int(ep_starts[n_train_ep])
    va_slice = slice(tr_end, len(z_clean))

    # Clean<->OOD latent cosine stability on held-out val frames
    zc_va = torch.from_numpy(z_clean[va_slice])
    zo_va = torch.from_numpy(z_ood[va_slice])
    clean_ood_cos = float(F.cosine_similarity(zc_va, zo_va, dim=-1).mean().item())

    # Same-basis physical probes: fit strictly on Clean training split (0..179), eval on Clean val AND Visual OOD val!
    probes = {}
    for pname, cols in (
        ("6d_cube_tcp", [0, 1, 2, 3, 4, 5]),
        ("5d_non_degen", [0, 1, 3, 4, 5]),
        ("6d_planar_goal", [0, 1, 3, 4, 6, 7]),
    ):
        probes[f"{pname}_clean"] = ridge_probe_r2(z_clean[:tr_end], demo_phys[:tr_end, cols], z_clean[va_slice], demo_phys[va_slice, cols])
        probes[f"{pname}_ood"] = ridge_probe_r2(z_clean[:tr_end], demo_phys[:tr_end, cols], z_ood[va_slice], demo_phys[va_slice, cols])

    # 3. Held-out K=1..4 multi-step autoregressive rollout MSE (val episodes 180..199)
    step_mses = [[] for _ in range(rollout_steps)]
    win_len = history_size + rollout_steps
    for ep in range(n_train_ep, len(ep_starts)):
        s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
        if L < win_len:
            continue
        for off in range(0, L - win_len + 1, 2):
            e_seq = torch.from_numpy(z_clean[s0 + off : s0 + off + win_len]).to(device).unsqueeze(0)
            a_seq = torch.from_numpy(demo_rel_act_norm[s0 + off : s0 + off + win_len]).to(device).unsqueeze(0)
            a_emb = model.action_encoder(a_seq)
            roll = e_seq[:, :history_size]
            for k in range(rollout_steps):
                pred_n = model.predict(roll[:, -history_size:], a_emb[:, k : k + history_size])[:, -1:]
                tgt_n = e_seq[:, history_size + k : history_size + k + 1]
                step_mses[k].append(float((pred_n.float() - tgt_n.float()).pow(2).mean().item()))
                roll = torch.cat([roll, pred_n], dim=1)

    sigreg_eval = SIGReg(knots=17, num_proj=1024).to(device)
    health = compute_latent_health_metrics(zc_va, sigreg_module=sigreg_eval, sigreg_batch_size=min(128, len(zc_va)))

    return {
        "n_val_forks": M,
        "n_val_contact": int(np.sum(contact_mask)),
        "branch_match_all": round(float(np.mean(hits)), 4),
        "branch_match_all_hits": int(np.sum(hits)),
        "branch_match_contact": round(float(np.mean(hits[contact_mask])), 4),
        "branch_match_contact_hits": int(np.sum(hits[contact_mask])),
        "delta_z_cosine_mean": round(float(np.mean(cos_v)), 4),
        "delta_z_cosine_contact": round(float(np.mean(cos_v[contact_mask])), 4),
        "branch_match_ood_all": round(float(np.mean(hits_ood)), 4),
        "branch_match_ood_all_hits": int(np.sum(hits_ood)),
        "branch_match_ood_contact": round(float(np.mean(hits_ood[contact_mask])), 4),
        "branch_match_ood_contact_hits": int(np.sum(hits_ood[contact_mask])),
        "delta_z_cosine_ood_mean": round(float(np.mean(cos_v_ood)), 4),
        "k_step_rollout_mse": {f"k{k+1}": round(float(np.mean(step_mses[k])), 5) for k in range(rollout_steps)},
        "clean_ood_latent_cosine": round(clean_ood_cos, 4),
        "latent_health": health,
        "physical_probes": probes,
        "hits_vec": [int(v) for v in hits],
        "hits_ood_vec": [int(v) for v in hits_ood],
    }


def build_equal_snr_flow_data_from_embeddings(
    z_frames: np.ndarray,
    z_goals: np.ndarray,
    demos_h5: Path,
    chunk_size: int,
) -> Dict[str, Any]:
    """Build exact Equal-SNR Flow dataset matching `flow_in_jepa_latent.py` (z-score BEFORE noise)."""
    with h5py.File(demos_h5, "r") as f:
        actions = f["actions"][:]
        qpos = f["qpos"][:]
        ep_starts = f["ep_starts"][:]
        ep_lengths = f["ep_lengths"][:]

    num_ep = len(ep_starts)
    n_train_ep = int(num_ep * 0.90)

    def build_split(ep_indices: range):
        zts, zgs, qs, chunks = [], [], [], []
        for ep in ep_indices:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            zg = z_goals[ep]
            for local_t in range(L):
                idx_cur = s0 + local_t
                qt = qpos[idx_cur]
                chunk = np.empty((chunk_size, 8), dtype=np.float32)
                for k in range(chunk_size):
                    idx_k = s0 + min(L - 1, local_t + k)
                    ak = actions[idx_k].copy()
                    ak[:7] = ak[:7] - qt[:7]
                    chunk[k] = ak
                zts.append(z_frames[idx_cur])
                zgs.append(zg)
                qs.append(qt)
                chunks.append(chunk)
        return (
            np.stack(zts, axis=0).astype(np.float32),
            np.stack(zgs, axis=0).astype(np.float32),
            np.stack(qs, axis=0).astype(np.float32),
            np.stack(chunks, axis=0).astype(np.float32),
        )

    tr_zt, tr_zg, tr_q, tr_chunk = build_split(range(0, n_train_ep))
    va_zt, va_zg, va_q, va_chunk = build_split(range(n_train_ep, num_ep))
    q_mean = tr_q.mean(axis=0).astype(np.float32)
    q_std = np.where(tr_q.std(axis=0) < 1e-4, 1.0, tr_q.std(axis=0)).astype(np.float32)
    zt_mean = tr_zt.mean(axis=0).astype(np.float32)
    zt_std_raw = tr_zt.std(axis=0).astype(np.float32)
    zt_std = np.where(zt_std_raw < 1e-4, 1.0, zt_std_raw).astype(np.float32)
    zg_mean = tr_zg.mean(axis=0).astype(np.float32)
    zg_std_raw = tr_zg.std(axis=0).astype(np.float32)
    zg_std = np.where(zg_std_raw < 1e-4, 1.0, zg_std_raw).astype(np.float32)
    flat_tr = tr_chunk.reshape(tr_chunk.shape[0], -1)
    q01 = np.percentile(flat_tr, 1, axis=0).astype(np.float32)
    q99 = np.percentile(flat_tr, 99, axis=0).astype(np.float32)
    zero_span = (q99 - q01) < 1e-4
    q01 = np.where(zero_span, -1.0, q01).astype(np.float32)
    q99 = np.where(zero_span, 1.0, q99).astype(np.float32)

    return {
        "tr_zt": tr_zt, "tr_zg": tr_zg, "tr_q": tr_q, "tr_chunk": tr_chunk,
        "va_zt": va_zt, "va_zg": va_zg, "va_q": va_q, "va_chunk": va_chunk,
        "zt_mean": zt_mean, "zt_std": zt_std, "zt_raw_mean_dim_std": float(np.mean(zt_std_raw)),
        "zg_mean": zg_mean, "zg_std": zg_std, "zg_raw_mean_dim_std": float(np.mean(zg_std_raw)),
        "q_mean": q_mean, "q_std": q_std, "q01": q01, "q99": q99,
        "n_train_ep": n_train_ep, "n_val_ep": num_ep - n_train_ep,
    }


def make_norm_tensors(data: Dict[str, Any], chunk_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "zt_mean": torch.from_numpy(data["zt_mean"]).to(device).unsqueeze(0),
        "zt_std": torch.from_numpy(data["zt_std"]).to(device).unsqueeze(0),
        "zg_mean": torch.from_numpy(data["zg_mean"]).to(device).unsqueeze(0),
        "zg_std": torch.from_numpy(data["zg_std"]).to(device).unsqueeze(0),
        "q_mean": torch.from_numpy(data["q_mean"]).to(device).unsqueeze(0),
        "q_std": torch.from_numpy(data["q_std"]).to(device).unsqueeze(0),
        "q01": torch.from_numpy(data["q01"]).to(device).view(1, chunk_size, 8),
        "q99": torch.from_numpy(data["q99"]).to(device).view(1, chunk_size, 8),
    }


@torch.no_grad()
def eval_b1_vjepa2_flow_closed_loop(
    method_name: str,
    adapter: ManiSkillForkAdapter,
    vjepa_encoder: nn.Module,
    adapted_wm: Optional[VJEPA2AdaptedWorldModel],
    flow_policy: FlowInLatentPolicy,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    action_repeat: int,
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    visual_ood: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """Closed-loop blind eval on 8000..8047 (n=48) for V-JEPA2-Adapted-v3 or V-JEPA2-Raw."""
    vjepa_encoder.eval()
    flow_policy.eval()
    if adapted_wm is not None:
        adapted_wm.eval()

    low_t = torch.from_numpy(adapter.act_low).to(device).view(1, 1, 8)
    high_t = torch.from_numpy(adapter.act_high).to(device).view(1, 1, 8)
    latencies_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)

    for seed in test_seeds:
        adapter.reset(seed=seed)
        goal_rgb = adapter.render_goal_image(mode="contact_terminal")
        init_cube = adapter.get_cube_pos()
        goal_pos = adapter.get_goal_pos()
        init_dist = float(np.linalg.norm(init_cube[:2] - goal_pos[:2]))

        g_pooled, g_grid, _ = encode_single_rgb_vjepa2(vjepa_encoder, goal_rgb, device)
        z_goal_raw = adapted_wm.encode_grid(g_grid) if adapted_wm is not None else g_pooled
        z_goal_std = (z_goal_raw - norm_t["zg_mean"]) / norm_t["zg_std"]

        gen = torch.Generator(device=device).manual_seed(91000 + seed)
        cur_chunk: Optional[np.ndarray] = None
        chunk_cursor = 0
        solved = False
        steps_taken = 0
        max_moved = 0.0

        for step in range(max_macro_steps):
            if cur_chunk is None or chunk_cursor >= replan_every:
                rgb_cur = adapter.render_rgb()
                if visual_ood:
                    rgb_cur = apply_visual_ood(rgb_cur, ep_seed=seed, step_idx=step)
                q_cur = adapter.get_qpos()

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_pooled, c_grid, _ = encode_single_rgb_vjepa2(vjepa_encoder, rgb_cur, device)
                z_cur_raw = adapted_wm.encode_grid(c_grid) if adapted_wm is not None else c_pooled
                z_cur_std = (z_cur_raw - norm_t["zt_mean"]) / norm_t["zt_std"]

                q_t = torch.from_numpy(q_cur).to(device).unsqueeze(0)
                qn_t = (q_t - norm_t["q_mean"]) / norm_t["q_std"]
                cand_norm = flow_policy.sample_chunks(
                    zt=z_cur_std, zg=z_goal_std, qn=qn_t,
                    num_samples=1, ode_steps=ode_steps, noise_scale=1.0, generator=gen,
                )
                cand_rel = denorm_q01_q99_torch(cand_norm, norm_t["q01"], norm_t["q99"])
                cand_abs = cand_rel.clone()
                cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_t[:, :7].unsqueeze(1)
                cand_abs = torch.clamp(cand_abs, low_t, high_t)
                cur_chunk = cand_abs[0].detach().cpu().numpy()
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                chunk_cursor = 0

            act_exec = cur_chunk[min(chunk_cursor, len(cur_chunk) - 1)]
            chunk_cursor += 1
            _, _, succ, _ = adapter.step_action(act_exec, repeat=action_repeat)
            steps_taken += 1
            max_moved = max(max_moved, float(np.linalg.norm(adapter.get_cube_pos()[:2] - init_cube[:2])))
            if succ:
                solved = True
                break

        fdist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - goal_pos[:2]))
        ep_rows.append({
            "seed": int(seed), "success": bool(solved), "macro_steps": int(steps_taken),
            "init_dist_m": round(init_dist, 4), "final_dist_m": round(fdist, 4),
            "max_cube_moved_m": round(max_moved, 4), "touched_cube_gt_5mm": bool(max_moved > 0.005),
        })

    succ_v = np.array([e["success"] for e in ep_rows], dtype=bool)
    fdist_v = np.array([e["final_dist_m"] for e in ep_rows], dtype=np.float64)
    idist_v = np.array([e["init_dist_m"] for e in ep_rows], dtype=np.float64)
    touch_v = np.array([e["touched_cube_gt_5mm"] for e in ep_rows], dtype=bool)
    return {
        "method": method_name,
        "visual_ood": bool(visual_ood),
        "num_episodes": len(ep_rows),
        "success_count": int(np.sum(succ_v)),
        "success_rate": round(float(np.mean(succ_v)), 4),
        "cube_contact_count": int(np.sum(touch_v)),
        "cube_contact_rate": round(float(np.mean(touch_v)), 4),
        "mean_init_dist_m": round(float(np.mean(idist_v)), 4),
        "mean_final_dist_m": round(float(np.mean(fdist_v)), 4),
        "median_final_dist_m": round(float(np.median(fdist_v)), 4),
        "mean_dist_reduction_pct": round((1.0 - float(np.mean(fdist_v)) / max(float(np.mean(idist_v)), 1e-6)) * 100.0, 2),
        "avg_plan_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_plan_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
        "episodes": ep_rows,
    }


@torch.no_grad()
def eval_b2_vjepa2_horizon_matched(
    method_name: str,
    mode: str,   # "flow_n1" | "rerank16_adapted" | "cem_adapted" | "rerank16_droid"
    adapter: ManiSkillForkAdapter,
    vjepa_encoder: nn.Module,
    droid_predictor: Optional[nn.Module],
    adapted_wm: Optional[VJEPA2AdaptedWorldModel],
    flow_policy: Optional[FlowInLatentPolicy],
    norm_t: Optional[Dict[str, torch.Tensor]],
    scaler: Optional[ActionStandardScaler],
    cam_ext_cv: np.ndarray,
    scenarios: List[Dict[str, Any]],
    action_repeat: int,
    horizon: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Symmetric H=4 horizon-matched subgoal planning (Flow N=1 / Rerank-16 / CEM) on blind seeds 8000..8047."""
    vjepa_encoder.eval()
    if adapted_wm is not None:
        adapted_wm.eval()
    if flow_policy is not None:
        flow_policy.eval()

    act_low, act_high = adapter.act_low, adapter.act_high
    low_t = torch.from_numpy(act_low).to(device).view(1, 1, 8)
    high_t = torch.from_numpy(act_high).to(device).view(1, 1, 8)
    arm_low_t = torch.from_numpy(act_low[:7]).to(device).view(1, 1, 7)
    arm_high_t = torch.from_numpy(act_high[:7]).to(device).view(1, 1, 7)

    latencies_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)

    for sc in scenarios:
        seed = sc["seed"]
        rb = adapter.restore_state(sc["snap_0"])
        assert rb["qpos_max_abs_diff"] == 0.0 and rb["obj_pose_max_abs_diff"] == 0.0

        g_pooled, g_grid, g_full = encode_single_rgb_vjepa2(vjepa_encoder, sc["subgoal_rgb"], device)
        z_goal_adapted = adapted_wm.encode_grid(g_grid) if adapted_wm is not None else None
        z_goal_flow = (
            ((z_goal_adapted if adapted_wm is not None else g_pooled) - norm_t["zg_mean"]) / norm_t["zg_std"]
            if norm_t is not None
            else None
        )

        # Pre-encode exact H_ctx=3 context history frames [z_{-2}, z_{-1}, z_0] for adapted_wm
        z_hist_list: List[torch.Tensor] = []
        if adapted_wm is not None:
            for f_idx in range(sc["ctx_frames"].shape[0]):
                _, cg, _ = encode_single_rgb_vjepa2(vjepa_encoder, sc["ctx_frames"][f_idx], device)
                z_hist_list.append(adapted_wm.encode_grid(cg))  # (1, 192)
        act_rel_hist = [sc["ctx_rel_acts"][i].copy() for i in range(sc["ctx_rel_acts"].shape[0])]

        gen = torch.Generator(device=device).manual_seed(95000 + seed)
        cur_plan: Optional[np.ndarray] = None
        cursor = 0
        prev_delta_mean: Optional[torch.Tensor] = None
        best_err = float("inf")
        fk_verified = False

        for step in range(horizon):
            if cur_plan is None or cursor >= replan_every:
                rgb_cur = adapter.render_rgb()
                q_cur = adapter.get_qpos()
                rem_h = max(1, horizon - step)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                c_pooled, c_grid, c_full = encode_single_rgb_vjepa2(vjepa_encoder, rgb_cur, device)
                if adapted_wm is not None:
                    # z_hist_list is maintained step-by-step so z_hist_list[-3:] is ALWAYS exact [z_{t-2}, z_{t-1}, z_t]
                    z_hist_t = torch.cat(z_hist_list[-3:], dim=0).unsqueeze(0)  # (1, H_ctx, 192)
                    act_hist_norm = torch.from_numpy(
                        scaler.transform(np.stack(act_rel_hist[-(z_hist_t.shape[1] - 1) :], axis=0))
                    ).to(device).unsqueeze(0)

                if mode == "cem_adapted":
                    assert adapted_wm is not None and scaler is not None
                    S_cem, iters, topk = 256, 12, 32
                    q_arm0 = torch.from_numpy(q_cur[:7]).to(device).view(1, 1, 7)
                    mean = (
                        prev_delta_mean[:rem_h].to(device).unsqueeze(0).clone()
                        if (prev_delta_mean is not None and prev_delta_mean.shape[0] >= rem_h)
                        else torch.zeros((1, rem_h, 7), device=device)
                    )
                    std = torch.full((1, rem_h, 7), 0.16, device=device)
                    grip_cl = torch.full((S_cem, rem_h, 1), -1.0, device=device)
                    best_cost = float("inf")
                    best_abs = np.repeat(np.concatenate([q_cur[:7], [-1.0]]).astype(np.float32)[None, :], rem_h, axis=0)
                    best_d = torch.zeros((rem_h, 7), device=device)
                    z_ctx_exp = z_hist_t.expand(S_cem, -1, -1)
                    a_ctx_exp = act_hist_norm.expand(S_cem, -1, -1)
                    for _ in range(iters):
                        raw = torch.randn((S_cem, rem_h, 7), device=device, generator=gen)
                        deltas = torch.clamp(mean + std * raw, -0.24, 0.24)
                        arm_tr = torch.clamp(q_arm0 + torch.cumsum(deltas, dim=1), arm_low_t, arm_high_t)
                        prev_a = torch.cat([q_arm0.expand(S_cem, 1, 7), arm_tr[:, :-1, :]], dim=1)
                        cand_rel = torch.cat([arm_tr - prev_a, grip_cl], dim=-1)
                        cand_rel_n = scaler.transform_torch(cand_rel)
                        full_a = torch.cat([a_ctx_exp, cand_rel_n], dim=1)
                        costs = adapted_wm.rollout_cost(z_ctx_exp, full_a, z_goal_adapted, horizon=rem_h)
                        tv, ti = torch.topk(costs, k=topk, largest=False)
                        elites = deltas[ti]
                        mean = elites.mean(dim=0, keepdim=True)
                        std = elites.std(dim=0, keepdim=True).clamp(min=0.02, max=0.22)
                        if float(tv[0].item()) < best_cost:
                            best_cost = float(tv[0].item())
                            best_d = elites[0].detach().clone()
                            best_abs = torch.cat([arm_tr[ti[0]], grip_cl[0]], dim=-1).detach().cpu().numpy()
                    cur_plan = best_abs
                    prev_delta_mean = best_d[replan_every:] if rem_h > replan_every else None
                else:
                    assert flow_policy is not None and norm_t is not None
                    z_cur_raw = adapted_wm.encode_grid(c_grid) if adapted_wm is not None else c_pooled
                    z_cur_std = (z_cur_raw - norm_t["zt_mean"]) / norm_t["zt_std"]
                    q_t = torch.from_numpy(q_cur).to(device).unsqueeze(0)
                    qn_t = (q_t - norm_t["q_mean"]) / norm_t["q_std"]
                    n_samp = 1 if mode == "flow_n1" else 16
                    cand_norm = flow_policy.sample_chunks(
                        zt=z_cur_std, zg=z_goal_flow, qn=qn_t,
                        num_samples=n_samp, ode_steps=ode_steps, noise_scale=1.0, generator=gen,
                    )
                    cand_rel = denorm_q01_q99_torch(cand_norm, norm_t["q01"], norm_t["q99"])
                    cand_abs = cand_rel.clone()
                    cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_t[:, :7].unsqueeze(1)
                    cand_abs = torch.clamp(cand_abs, low_t, high_t)

                    if mode == "flow_n1":
                        cur_plan = cand_abs[0, :rem_h].detach().cpu().numpy()
                    elif mode == "rerank16_adapted":
                        assert adapted_wm is not None and scaler is not None
                        cand_step_n = abs_chunk_to_step_rel_norm(cand_abs[:, :rem_h, :], q_t[:, :7], scaler)
                        full_a = torch.cat([act_hist_norm.expand(n_samp, -1, -1), cand_step_n], dim=1)
                        costs = adapted_wm.rollout_cost(z_hist_t.expand(n_samp, -1, -1), full_a, z_goal_adapted, horizon=rem_h)
                        best_i = int(torch.argmin(costs).item())
                        cur_plan = cand_abs[best_i, :rem_h].detach().cpu().numpy()
                    elif mode == "rerank16_droid":
                        # Zero-shot Meta DROID predictor reranking over 16 Flow candidates via Pinocchio FK (world frame!)
                        import sapien

                        assert droid_predictor is not None
                        cur_tcp = adapter.get_tcp_pose_7d()
                        p_cur_d = ms3_tcp_to_droid_pose7(cur_tcp, float(-1.0), cam_ext_cv)
                        bp = adapter.robot.pose.p.detach().cpu().numpy().reshape(-1).astype(np.float64)
                        bq = adapter.robot.pose.q.detach().cpu().numpy().reshape(-1).astype(np.float64)
                        base_pose = sapien.Pose(bp, bq)
                        if not fk_verified:
                            adapter._pmodel.compute_forward_kinematics(q_cur.astype(np.float64))
                            fk_chk = base_pose * adapter._pmodel.get_link_pose(adapter._tcp_idx)
                            assert np.allclose(np.asarray(fk_chk.p), cur_tcp[:3], atol=2e-3), (
                                f"Pinocchio world FK mismatch: fk={fk_chk.p} vs tcp={cur_tcp[:3]}"
                            )
                            fk_verified = True
                        cand_np = cand_abs[:, :rem_h, :].detach().cpu().numpy()
                        # Map each candidate terminal joint config to exact world-frame TCP pose via Pinocchio FK
                        acts_1step = np.zeros((n_samp, 1, 7), dtype=np.float32)
                        for ci in range(n_samp):
                            q_fk = q_cur.copy()
                            q_fk[:7] = cand_np[ci, -1, :7]
                            adapter._pmodel.compute_forward_kinematics(q_fk.astype(np.float64))
                            fk_world = base_pose * adapter._pmodel.get_link_pose(adapter._tcp_idx)
                            fk_7 = np.concatenate([np.asarray(fk_world.p), np.asarray(fk_world.q)]).astype(np.float32)
                            p_end_d = ms3_tcp_to_droid_pose7(fk_7, float(cand_np[ci, -1, 7]), cam_ext_cv)
                            acts_1step[ci, 0] = droid_pose_diff_7d(p_cur_d, p_end_d)
                        z_c_exp = c_full.to(torch.bfloat16).expand(n_samp, -1, -1)
                        s_exp = torch.from_numpy(np.repeat(p_cur_d[None, None, :], n_samp, axis=0)).to(device=device, dtype=torch.bfloat16)
                        a_exp = torch.from_numpy(acts_1step).to(device=device, dtype=torch.bfloat16)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred_end = F.layer_norm(droid_predictor(z_c_exp, a_exp, s_exp)[:, -256:], (1408,)).float()
                        costs = (pred_end - g_full.float()).abs().mean(dim=(1, 2))
                        best_i = int(torch.argmin(costs).item())
                        cur_plan = cand_np[best_i]

                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                cursor = 0

            act_exec = cur_plan[min(cursor, len(cur_plan) - 1)]
            rel_exec = act_exec.copy()
            rel_exec[:7] = act_exec[:7] - adapter.get_qpos()[:7]
            act_rel_hist.append(rel_exec.astype(np.float32))
            cursor += 1
            rgb_next, _, _, _ = adapter.step_action(act_exec, repeat=action_repeat)
            if adapted_wm is not None and step + 1 < horizon:
                _, ng_grid, _ = encode_single_rgb_vjepa2(vjepa_encoder, rgb_next, device)
                z_hist_list.append(adapted_wm.encode_grid(ng_grid))

            c_err = float(np.linalg.norm(adapter.get_cube_pos()[:2] - sc["subgoal_cube"][:2]))
            t_err = float(np.linalg.norm(adapter.get_tcp_pos()[:3] - sc["subgoal_tcp"][:3]))
            best_err = min(best_err, c_err + 0.5 * t_err)

        f_cube_err = float(np.linalg.norm(adapter.get_cube_pos()[:2] - sc["subgoal_cube"][:2]))
        f_tcp_err = float(np.linalg.norm(adapter.get_tcp_pos()[:3] - sc["subgoal_tcp"][:3]))
        # Unified Phase 3A / Exp B2 primary basis: comb_err = cube_err + 0.5*tcp_err, hit = (cube<=2.5cm & tcp<=6.0cm)
        comb_err = f_cube_err + 0.5 * f_tcp_err
        subgoal_hit = bool(f_cube_err <= 0.025 and f_tcp_err <= 0.060)
        # Compatibility secondary fields preserving original strict35mm / avg basis
        comb_err_avg = 0.5 * (f_cube_err + f_tcp_err)
        subgoal_hit_strict35 = bool(f_cube_err < 0.025 and f_tcp_err < 0.035)
        ep_rows.append({
            "seed": int(seed),
            "subgoal_hit": subgoal_hit,
            "subgoal_hit_strict35mm": subgoal_hit_strict35,
            "final_cube_err_m": round(f_cube_err, 5),
            "final_tcp_err_m": round(f_tcp_err, 5),
            "combined_err_m": round(comb_err, 5),
            "combined_err_avg_m": round(comb_err_avg, 5),
            "best_combined_err_m": round(best_err, 5),
            "init_cube_err_m": round(sc["init_cube_err_m"], 5),
            "init_tcp_err_m": round(sc["init_tcp_err_m"], 5),
        })

    hit_v = np.array([r["subgoal_hit"] for r in ep_rows], dtype=bool)
    hit35_v = np.array([r["subgoal_hit_strict35mm"] for r in ep_rows], dtype=bool)
    cerr_v = np.array([r["final_cube_err_m"] for r in ep_rows], dtype=np.float64)
    terr_v = np.array([r["final_tcp_err_m"] for r in ep_rows], dtype=np.float64)
    comb_v = np.array([r["combined_err_m"] for r in ep_rows], dtype=np.float64)
    comb_avg_v = np.array([r["combined_err_avg_m"] for r in ep_rows], dtype=np.float64)
    return {
        "method": method_name,
        "mode": mode,
        "metric_basis": "phase3a_exp_b2_unified (cube_err + 0.5*tcp_err; hit: cube<=0.025 & tcp<=0.060)",
        "num_episodes": len(ep_rows),
        "subgoal_hit_count": int(np.sum(hit_v)),
        "subgoal_hit_rate": round(float(np.mean(hit_v)), 4),
        "subgoal_hit_strict35mm_count": int(np.sum(hit35_v)),
        "subgoal_hit_strict35mm_rate": round(float(np.mean(hit35_v)), 4),
        "mean_cube_err_m": round(float(np.mean(cerr_v)), 5),
        "mean_tcp_err_m": round(float(np.mean(terr_v)), 5),
        "mean_combined_err_m": round(float(np.mean(comb_v)), 5),
        "mean_combined_err_avg_m": round(float(np.mean(comb_avg_v)), 5),
        "avg_plan_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_plan_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
        "episodes": ep_rows,
    }


B2_VJEPA2_STAT_PAIRS: List[Tuple[str, str]] = [
    ("hm_flow_n1__vjepa2_adapted_v3", "hm_flow_n1__vjepa2_raw"),
    ("hm_rerank16__vjepa2_adapted_v3", "hm_flow_n1__vjepa2_adapted_v3"),
    ("hm_rerank16__vjepa2_adapted_v3", "hm_rerank16_droid__vjepa2_raw"),
    ("hm_rerank16_droid__vjepa2_raw", "hm_flow_n1__vjepa2_raw"),
    ("hm_cem__vjepa2_adapted_v3", "hm_flow_n1__vjepa2_adapted_v3"),
    ("hm_cem__vjepa2_adapted_v3", "hm_flow_n1__vjepa2_raw"),
]


def recompute_b2_aligned_stats(
    report_path: Path,
    out_path: Path,
    phase3a_cem_ref_err_m: float = 0.12608,
) -> Dict[str, Any]:
    """Pure-CPU offline recomputation of 3B-2c on exact Phase 3A / Exp B2 basis without mutating source JSON."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Source Phase 3B report not found: {report_path}")
    src_sha_before = sha256_file(report_path)
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    b2_raw = raw["exp_3b2_b2_horizon_matched"]

    aligned_methods: Dict[str, Any] = {}
    ep_vecs: Dict[str, Tuple[np.ndarray, np.ndarray, List[int]]] = {}
    for mkey, mdata in b2_raw.items():
        eps = mdata["episodes"]
        seeds = [int(e["seed"]) for e in eps]
        cerr = np.array([float(e["final_cube_err_m"]) for e in eps], dtype=np.float64)
        terr = np.array([float(e["final_tcp_err_m"]) for e in eps], dtype=np.float64)
        comb = cerr + 0.5 * terr
        hits = (cerr <= 0.025) & (terr <= 0.060)
        ep_vecs[mkey] = (hits, comb, seeds)

        aligned_eps = []
        for idx_e, e in enumerate(eps):
            aligned_eps.append({
                "seed": int(e["seed"]),
                "subgoal_hit": bool(hits[idx_e]),
                "subgoal_hit_strict35mm": bool(e["subgoal_hit"]),
                "final_cube_err_m": float(e["final_cube_err_m"]),
                "final_tcp_err_m": float(e["final_tcp_err_m"]),
                "combined_err_m": round(float(comb[idx_e]), 5),
                "combined_err_avg_m": float(e["combined_err_m"]),
            })

        aligned_methods[mkey] = {
            "method": mkey,
            "mode": mdata.get("mode", ""),
            "num_episodes": len(eps),
            "subgoal_hit_count": int(np.sum(hits)),
            "subgoal_hit_rate": round(float(np.mean(hits)), 4),
            "mean_cube_err_m": round(float(np.mean(cerr)), 5),
            "mean_tcp_err_m": round(float(np.mean(terr)), 5),
            "mean_combined_err_m": round(float(np.mean(comb)), 5),
            "avg_plan_latency_ms": mdata.get("avg_plan_latency_ms"),
            "p95_plan_latency_ms": mdata.get("p95_plan_latency_ms"),
            "peak_vram_mib": mdata.get("peak_vram_mib"),
            "legacy_strict35_avg_basis": {
                "subgoal_hit_count": int(mdata["subgoal_hit_count"]),
                "subgoal_hit_rate": float(mdata["subgoal_hit_rate"]),
                "mean_combined_err_m": float(mdata["mean_combined_err_m"]),
            },
            "episodes": aligned_eps,
        }

    paired_stats: Dict[str, Any] = {}
    for ka, kb in B2_VJEPA2_STAT_PAIRS:
        if ka not in ep_vecs or kb not in ep_vecs:
            continue
        ha, ea, sa = ep_vecs[ka]
        hb, eb, sb = ep_vecs[kb]
        assert sa == sb, f"Seed mismatch between {ka} and {kb}"
        paired_stats[f"{ka}__vs__{kb}"] = paired_binary_and_continuous_stats(
            ka, kb, ha, hb, ea, eb, sa
        )

    cem_ref: Dict[str, Any] = {}
    if "hm_cem__vjepa2_adapted_v3" in aligned_methods:
        cem_err = float(aligned_methods["hm_cem__vjepa2_adapted_v3"]["mean_combined_err_m"])
        cem_ref = {
            "phase3a_cem_dinov2_fork_v3_err_m": round(float(phase3a_cem_ref_err_m), 5),
            "vjepa2_adapted_cem_err_m": round(cem_err, 5),
            "diff_m_vjepa2_minus_phase3a": round(cem_err - float(phase3a_cem_ref_err_m), 5),
            "pct_change_vs_phase3a": round((cem_err - float(phase3a_cem_ref_err_m)) / float(phase3a_cem_ref_err_m) * 100.0, 2),
        }

    out_obj = {
        "status": "PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_report_path": str(report_path),
        "source_report_sha256": src_sha_before,
        "metric_basis": "phase3a_exp_b2_unified",
        "combined_err_formula": "final_cube_err_m + 0.5 * final_tcp_err_m",
        "subgoal_hit_formula": "final_cube_err_m <= 0.025 and final_tcp_err_m <= 0.060",
        "legacy_basis_note": "Original immutable phase3b_vjepa2_report.json used 0.5*(cube+tcp) & cube<0.025 & tcp<0.035",
        "num_methods": len(aligned_methods),
        "num_pairs": len(paired_stats),
        "phase3a_cem_comparison": cem_ref,
        "b2_horizon_matched_aligned": aligned_methods,
        "b2_paired_stats_aligned": paired_stats,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    src_sha_after = sha256_file(report_path)
    assert src_sha_after == src_sha_before, "CRITICAL: source report mutated during offline recompute!"
    return out_obj


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3B: Real MIT V-JEPA 2-AC Evaluation & Adaptation")
    ap.add_argument("--vjepa2-ckpt", type=Path, default=Path("/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt"))
    ap.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5"))
    ap.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/runs/jepa_v3_vjepa2/pushcube_forks_vjepa2_256.h5"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v3_vjepa2"))
    ap.add_argument("--adapter-epochs-mid", type=int, default=30)
    ap.add_argument("--adapter-epochs-end", type=int, default=60)
    ap.add_argument("--flow-epochs", type=int, default=180)
    ap.add_argument("--num-eval", type=int, default=48)
    ap.add_argument("--eval-seed-start", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=9096)
    ap.add_argument(
        "--recompute-b2-aligned-from",
        type=Path,
        default=None,
        help="Pure-CPU offline mode: recompute 3B-2c on exact Phase 3A/Exp B2 basis from immutable report JSON.",
    )
    ap.add_argument(
        "--out-aligned-json",
        type=Path,
        default=None,
        help="Output path for companion aligned JSON (default: <src_dir>/b2_aligned_stats_p3a_basis.json).",
    )
    args = ap.parse_args()

    if args.recompute_b2_aligned_from is not None:
        src_p = args.recompute_b2_aligned_from
        dst_p = args.out_aligned_json or (src_p.parent / "b2_aligned_stats_p3a_basis.json")
        res = recompute_b2_aligned_stats(src_p, dst_p)
        print(
            f"[phase3b:offline-align] Wrote {dst_p} (sha256={sha256_file(dst_p)}, "
            f"source_sha256={res['source_report_sha256'][:12]}, methods={res['num_methods']}, pairs={res['num_pairs']})",
            flush=True,
        )
        return 0

    set_all_seeds(args.seed)
    cuda_ver = assert_cuda_le_128()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # 1. Load 100% real MIT V-JEPA 2-AC (encoder 1.01B + predictor 300M)
    print(f"[phase3b] Loading real MIT V-JEPA 2-AC from {args.vjepa2_ckpt} (CUDA {cuda_ver})...", flush=True)
    encoder, droid_predictor, vjepa_meta = load_real_vjepa2_ac(args.vjepa2_ckpt, device=device)
    print(
        f"[phase3b] Loaded {vjepa_meta['backbone_mode']}: enc={vjepa_meta['encoder_params']:,} "
        f"pred={vjepa_meta['predictor_params']:,} ckpt_sha={vjepa_meta['ckpt_sha256'][:12]} in {vjepa_meta['load_s']}s",
        flush=True,
    )

    # 2. Load datasets & pre-encode Clean ID + Shared Visual OOD once through frozen 1.01B ViT-g
    with h5py.File(args.demos_h5, "r") as f:
        demo_px = f["pixels"][:]
        demo_goals = f["goal_rgbs"][:]
        demo_actions = f["actions"][:]
        demo_qpos = f["qpos"][:]
        demo_phys = f["phys_state"][:]
        ep_starts = f["ep_starts"][:]
        ep_lengths = f["ep_lengths"][:]
        demo_ep_seeds = f["ep_seeds"][:]

    with h5py.File(args.forks_h5, "r") as f:
        f_ctx_px = f["ctx_pixels"][:]
        f_ctx_qpos = f["ctx_qpos"][:]
        f_ctx_tcp = f["ctx_tcp_pose"][:]
        f_ctx_acts = f["ctx_actions"][:]
        f_act1 = f["act1"][:]
        f_act2 = f["act2"][:]
        f_fut1_px = f["fut1_pixels"][:]
        f_fut2_px = f["fut2_pixels"][:]
        f_fut1_phys = f["fut1_phys"][:]
        f_fut2_phys = f["fut2_phys"][:]
        f_fut1_tcp = f["fut1_tcp_pose"][:]
        f_fut2_tcp = f["fut2_tcp_pose"][:]
        f_ep_ids = f["episode_id"][:]
        f_ep_seeds = f["ep_seed"][:]
        cam_ext_cv = f["camera_extrinsic_cv"][:]

    # Verify zero seed overlap with blind test pool 8000..8047
    test_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.num_eval))
    assert set(test_seeds).isdisjoint(set(int(s) for s in demo_ep_seeds)), "Demo seeds overlap blind pool!"
    assert set(test_seeds).isdisjoint(set(int(s) for s in f_ep_seeds)), "Fork seeds overlap blind pool!"

    # Generate deterministic Shared Visual OOD frames for demo episodes (using exact visual_ood.py!)
    print("[phase3b] Generating Shared Visual OOD demo frames & pre-encoding through frozen 1.01B ViT-g...", flush=True)
    demo_px_ood = np.empty_like(demo_px)
    for ep_i in range(len(ep_starts)):
        s0, L = int(ep_starts[ep_i]), int(ep_lengths[ep_i])
        es = int(demo_ep_seeds[ep_i])
        for lt in range(L):
            demo_px_ood[s0 + lt] = apply_visual_ood(demo_px[s0 + lt], ep_seed=es, step_idx=lt)

    t_enc = time.perf_counter()
    enc_demo_clean = encode_images_vjepa2(encoder, demo_px, device, batch_size=16, pool_grid=4)
    enc_demo_ood = encode_images_vjepa2(encoder, demo_px_ood, device, batch_size=16, pool_grid=4)
    enc_goals = encode_images_vjepa2(encoder, demo_goals, device, batch_size=16, pool_grid=4)
    del demo_px, demo_px_ood, demo_goals

    # Strict episode-level fork split: episodes 0..98 (792 forks) train, episodes 99..127 (232 forks) held-out val!
    val_mask = f_ep_ids >= 99
    tr_fork_idx = np.where(~val_mask)[0]
    va_fork_idx = np.where(val_mask)[0]
    assert len(va_fork_idx) == 232, f"Expected exact 232 held-out forks, got {len(va_fork_idx)}"

    N_f = len(f_act1)
    # Encode all 5 frames per fork for grid tokens; additionally keep full 256 tokens ONLY for val 232 forks
    f_ctx_grid = np.empty((N_f, 3, 16, 1408), dtype=np.float16)
    f_fut1_grid = np.empty((N_f, 16, 1408), dtype=np.float16)
    f_fut2_grid = np.empty((N_f, 16, 1408), dtype=np.float16)
    val_ctx_full = np.empty((len(va_fork_idx), 3, 256, 1408), dtype=np.float16)
    val_fut1_full = np.empty((len(va_fork_idx), 256, 1408), dtype=np.float16)
    val_fut2_full = np.empty((len(va_fork_idx), 256, 1408), dtype=np.float16)
    val_ctx_grid_ood = np.empty((len(va_fork_idx), 3, 16, 1408), dtype=np.float16)
    val_fut1_grid_ood = np.empty((len(va_fork_idx), 16, 1408), dtype=np.float16)
    val_fut2_grid_ood = np.empty((len(va_fork_idx), 16, 1408), dtype=np.float16)

    for t_i in range(3):
        ec = encode_images_vjepa2(encoder, f_ctx_px[:, t_i], device, batch_size=16, pool_grid=4)
        f_ctx_grid[:, t_i] = ec["grid"]
        ec_v = encode_images_vjepa2(encoder, f_ctx_px[va_fork_idx, t_i], device, batch_size=16, pool_grid=4, return_full_tokens=True)
        val_ctx_full[:, t_i] = ec_v["full"]
        val_ctx_ood_px = np.stack(
            [apply_visual_ood(f_ctx_px[idx, t_i], ep_seed=int(f_ep_seeds[idx]), step_idx=t_i) for idx in va_fork_idx],
            axis=0,
        )
        val_ctx_grid_ood[:, t_i] = encode_images_vjepa2(encoder, val_ctx_ood_px, device, batch_size=16, pool_grid=4)["grid"]
    ef1 = encode_images_vjepa2(encoder, f_fut1_px, device, batch_size=16, pool_grid=4)
    f_fut1_grid[:] = ef1["grid"]
    ef1_v = encode_images_vjepa2(encoder, f_fut1_px[va_fork_idx], device, batch_size=16, pool_grid=4, return_full_tokens=True)
    val_fut1_full[:] = ef1_v["full"]
    val_f1_ood_px = np.stack(
        [apply_visual_ood(f_fut1_px[idx], ep_seed=int(f_ep_seeds[idx]), step_idx=3) for idx in va_fork_idx],
        axis=0,
    )
    val_fut1_grid_ood[:] = encode_images_vjepa2(encoder, val_f1_ood_px, device, batch_size=16, pool_grid=4)["grid"]
    ef2 = encode_images_vjepa2(encoder, f_fut2_px, device, batch_size=16, pool_grid=4)
    f_fut2_grid[:] = ef2["grid"]
    ef2_v = encode_images_vjepa2(encoder, f_fut2_px[va_fork_idx], device, batch_size=16, pool_grid=4, return_full_tokens=True)
    val_fut2_full[:] = ef2_v["full"]
    val_f2_ood_px = np.stack(
        [apply_visual_ood(f_fut2_px[idx], ep_seed=int(f_ep_seeds[idx]), step_idx=3) for idx in va_fork_idx],
        axis=0,
    )
    val_fut2_grid_ood[:] = encode_images_vjepa2(encoder, val_f2_ood_px, device, batch_size=16, pool_grid=4)["grid"]
    del f_ctx_px, f_fut1_px, f_fut2_px, val_ctx_ood_px, val_f1_ood_px, val_f2_ood_px
    torch.cuda.empty_cache()
    enc_s = round(time.perf_counter() - t_enc, 2)
    print(f"[phase3b] Pre-encoding complete in {enc_s}s.", flush=True)

    # =========================================================================
    # EXPERIMENT 3B-1: Zero-Shot DROID -> PushCube Probes & Unmodified Predictor
    # =========================================================================
    print("[phase3b] === Experiment 3B-1: Zero-Shot V-JEPA 2-AC Probes & DROID Predictor ===", flush=True)
    n_train_ep = int(len(ep_starts) * 0.90)
    tr_end = int(ep_starts[n_train_ep])
    va_slice = slice(tr_end, len(demo_phys))

    z_raw_clean = enc_demo_clean["pooled"].astype(np.float32)
    z_raw_ood = enc_demo_ood["pooled"].astype(np.float32)
    raw_clean_ood_cos = float(
        F.cosine_similarity(torch.from_numpy(z_raw_clean[va_slice]), torch.from_numpy(z_raw_ood[va_slice]), dim=-1).mean().item()
    )
    # Also test spatial grid (4x4 -> flattened 22528-d via fast GPU randomized PCA 384-d fit strictly on train split)
    g_tr_t = torch.from_numpy(enc_demo_clean["grid"][:tr_end].astype(np.float32).reshape(tr_end, -1)).to(device)
    g_mu_t = g_tr_t.mean(dim=0, keepdim=True)
    g_tr_c = g_tr_t - g_mu_t
    k_pca = min(384, g_tr_c.shape[0] - 1)
    _, _, V_pca = torch.pca_lowrank(g_tr_c, q=k_pca, center=False, niter=4)
    g_tr_pca = (g_tr_c @ V_pca).cpu().numpy()
    g_va_c_t = torch.from_numpy(enc_demo_clean["grid"][va_slice].astype(np.float32).reshape(-1, g_tr_c.shape[1])).to(device)
    g_va_o_t = torch.from_numpy(enc_demo_ood["grid"][va_slice].astype(np.float32).reshape(-1, g_tr_c.shape[1])).to(device)
    g_va_c_pca = ((g_va_c_t - g_mu_t) @ V_pca).cpu().numpy()
    g_va_o_pca = ((g_va_o_t - g_mu_t) @ V_pca).cpu().numpy()
    del g_tr_t, g_tr_c, g_mu_t, V_pca, g_va_c_t, g_va_o_t
    torch.cuda.empty_cache()
    spatial_clean_ood_cos = float(
        F.cosine_similarity(torch.from_numpy(g_va_c_pca), torch.from_numpy(g_va_o_pca), dim=-1).mean().item()
    )

    raw_probes: Dict[str, Any] = {"mean_pooled_1408d": {}, "spatial_4x4_pca384": {}}
    for pname, cols in (
        ("6d_cube_tcp", [0, 1, 2, 3, 4, 5]),
        ("5d_non_degen", [0, 1, 3, 4, 5]),
        ("6d_planar_goal", [0, 1, 3, 4, 6, 7]),
    ):
        raw_probes["mean_pooled_1408d"][f"{pname}_clean"] = ridge_probe_r2(z_raw_clean[:tr_end], demo_phys[:tr_end, cols], z_raw_clean[va_slice], demo_phys[va_slice, cols])
        raw_probes["mean_pooled_1408d"][f"{pname}_ood"] = ridge_probe_r2(z_raw_clean[:tr_end], demo_phys[:tr_end, cols], z_raw_ood[va_slice], demo_phys[va_slice, cols])
        raw_probes["spatial_4x4_pca384"][f"{pname}_clean"] = ridge_probe_r2(g_tr_pca, demo_phys[:tr_end, cols], g_va_c_pca, demo_phys[va_slice, cols])
        raw_probes["spatial_4x4_pca384"][f"{pname}_ood"] = ridge_probe_r2(g_tr_pca, demo_phys[:tr_end, cols], g_va_o_pca, demo_phys[va_slice, cols])

    val_cube_div = np.linalg.norm(f_fut2_phys[va_fork_idx, :3] - f_fut1_phys[va_fork_idx, :3], axis=-1)
    droid_pred_eval = evaluate_zeroshot_droid_predictor_on_forks(
        predictor=droid_predictor,
        val_ctx_full=val_ctx_full,
        val_fut1_full=val_fut1_full,
        val_fut2_full=val_fut2_full,
        val_ctx_tcp=f_ctx_tcp[va_fork_idx],
        val_fut1_tcp=f_fut1_tcp[va_fork_idx],
        val_fut2_tcp=f_fut2_tcp[va_fork_idx],
        val_ctx_acts=f_ctx_acts[va_fork_idx],
        val_act1=f_act1[va_fork_idx],
        val_act2=f_act2[va_fork_idx],
        val_cube_div=val_cube_div,
        cam_ext_cv=cam_ext_cv,
        device=device,
    )
    del val_ctx_full, val_fut1_full, val_fut2_full
    torch.cuda.empty_cache()

    exp_3b1 = {
        "clean_ood_cosine_pooled_1408d": round(raw_clean_ood_cos, 4),
        "clean_ood_cosine_spatial_4x4": round(spatial_clean_ood_cos, 4),
        "physical_probes": raw_probes,
        "zeroshot_droid_predictor_forks": droid_pred_eval,
    }
    print(
        f"[phase3b:3B-1] Raw 6D R2 Clean/OOD (pooled)={raw_probes['mean_pooled_1408d']['6d_cube_tcp_clean']['r2_mean']}/"
        f"{raw_probes['mean_pooled_1408d']['6d_cube_tcp_ood']['r2_mean']} | (spatial 4x4)="
        f"{raw_probes['spatial_4x4_pca384']['6d_cube_tcp_clean']['r2_mean']}/"
        f"{raw_probes['spatial_4x4_pca384']['6d_cube_tcp_ood']['r2_mean']} | "
        f"Clean<->OOD cos={raw_clean_ood_cos:.4f} | ZeroShot DROID match(cam,ctx1)="
        f"{droid_pred_eval['camera_extrinsic_cv__ctx1']['branch_match_l1_all']}",
        flush=True,
    )

    # =========================================================================
    # EXPERIMENT 3B-2a: Train V-JEPA2-Adapted-v3 (with RESUME=auto ep 0->30->60)
    # =========================================================================
    print("[phase3b] === Experiment 3B-2a: Train V-JEPA2-Adapted-v3 (9-Bug K=4 BPTT + RESUME=auto) ===", flush=True)
    demo_rel_act = compute_relative_actions(demo_actions, demo_qpos)
    f_ctx_rel = compute_relative_actions(f_ctx_acts, f_ctx_qpos[:, :-1, :])
    f_a1_rel = compute_relative_actions(f_act1, f_ctx_qpos[:, -1, :])
    f_a2_rel = compute_relative_actions(f_act2, f_ctx_qpos[:, -1, :])

    # Fit ActionStandardScaler strictly on training splits (Bug #3)
    tr_acts_all = np.concatenate(
        [demo_rel_act[:tr_end], f_ctx_rel[tr_fork_idx].reshape(-1, 8), f_a1_rel[tr_fork_idx], f_a2_rel[tr_fork_idx]],
        axis=0,
    )
    scaler = ActionStandardScaler.fit(tr_acts_all)
    demo_rel_norm = scaler.transform(demo_rel_act)
    f_ctx_a_norm = scaler.transform(f_ctx_rel)
    f_a1_norm = scaler.transform(f_a1_rel)
    f_a2_norm = scaler.transform(f_a2_rel)

    demo_ds = DemoWindowGridDataset(enc_demo_clean["grid"], demo_rel_norm, ep_starts, ep_lengths, range(0, n_train_ep), win_len=7)
    fork_ds = ForkGridDataset(f_ctx_grid, f_fut1_grid, f_fut2_grid, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_fork_idx)

    adapted_dir = args.out_dir / "adapted_wm"
    adapted_dir.mkdir(parents=True, exist_ok=True)
    # Phase 1: epochs 0 -> mid
    adapted_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    adapted_params = int(sum(p.numel() for p in adapted_wm.parameters()))
    tr_p1 = train_vjepa2_adapted_v3(
        adapted_wm, demo_ds, fork_ds, scaler, adapted_dir,
        epochs=args.adapter_epochs_mid, resume_mode="none", device=device, seed=args.seed,
    )
    mid_sha = tr_p1["checkpoint_meta"]["model_sha256"]
    # Phase 2: fresh instance + RESUME=auto epochs mid -> end!
    adapted_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    tr_p2 = train_vjepa2_adapted_v3(
        adapted_wm, demo_ds, fork_ds, scaler, adapted_dir,
        epochs=args.adapter_epochs_end, resume_mode="auto", device=device, seed=args.seed + 1,
    )
    final_ad_sha = tr_p2["checkpoint_meta"]["model_sha256"]
    assert tr_p2["resumed_from_epoch"] == args.adapter_epochs_mid
    assert final_ad_sha != mid_sha, "Adapted weights failed to update after RESUME=auto!"

    # Assert 1.01B V-JEPA 2 ViT-g encoder remained 100% bit-identically frozen!
    enc_sha_after = encoder_bf16_checksum(encoder)
    assert enc_sha_after == vjepa_meta["encoder_frozen_param_sha256"], "CRITICAL: Frozen V-JEPA 2 ViT-g mutated!"

    stage1_diag = evaluate_adapted_v3_stage1_diagnostics(
        model=adapted_wm,
        val_ctx_g=f_ctx_grid[va_fork_idx],
        val_f1_g=f_fut1_grid[va_fork_idx],
        val_f2_g=f_fut2_grid[va_fork_idx],
        val_ctx_g_ood=val_ctx_grid_ood,
        val_f1_g_ood=val_fut1_grid_ood,
        val_f2_g_ood=val_fut2_grid_ood,
        val_ctx_a_norm=f_ctx_a_norm[va_fork_idx],
        val_a1_norm=f_a1_norm[va_fork_idx],
        val_a2_norm=f_a2_norm[va_fork_idx],
        val_cube_div=val_cube_div,
        demo_grid_clean=enc_demo_clean["grid"],
        demo_grid_ood=enc_demo_ood["grid"],
        demo_phys=demo_phys,
        demo_rel_act_norm=demo_rel_norm,
        ep_starts=ep_starts,
        ep_lengths=ep_lengths,
        device=device,
    )
    # Pairwise McNemar comparing Adapted-v3 vs Zero-Shot DROID predictor on exact same 232 held-out forks
    best_droid_key = max(droid_pred_eval.keys(), key=lambda k: droid_pred_eval[k]["branch_match_l1_all"])
    fork_adapt_vs_droid_stats = exact_paired_binary_stats(
        np.array(stage1_diag["hits_vec"], dtype=bool),
        np.array(droid_pred_eval[best_droid_key]["hits_l1_vec"], dtype=bool),
    )
    print(
        f"[phase3b:3B-2a] Adapted-v3 ID match={stage1_diag['branch_match_all']*100:.1f}% "
        f"(contact={stage1_diag['branch_match_contact']*100:.1f}%) | "
        f"Zero-Shot OOD match={stage1_diag['branch_match_ood_all']*100:.1f}% "
        f"(contact={stage1_diag['branch_match_ood_contact']*100:.1f}%) | "
        f"vs ZeroShot DROID ({best_droid_key}) "
        f"{droid_pred_eval[best_droid_key]['branch_match_l1_all']*100:.1f}% (McNemar p={fork_adapt_vs_droid_stats['mcnemar_exact_p_2sided']:.2e}) | "
        f"6D R2 Clean/OOD={stage1_diag['physical_probes']['6d_cube_tcp_clean']['r2_mean']}/"
        f"{stage1_diag['physical_probes']['6d_cube_tcp_ood']['r2_mean']} | Clean<->OOD cos={stage1_diag['clean_ood_latent_cosine']}",
        flush=True,
    )

    # =========================================================================
    # EXPERIMENT 3B-2b & 3B-2c: Equal-SNR Flow (ID+OOD) & H=4 Subgoal Planning
    # =========================================================================
    print("[phase3b] === Training Equal-SNR Flow heads for V-JEPA2-Adapted-v3 & V-JEPA2-Raw ===", flush=True)
    chunk_size = 6
    adapted_wm.eval()
    with torch.no_grad():
        z_ad_frames = np.concatenate(
            [adapted_wm.encode_grid(torch.from_numpy(enc_demo_clean["grid"][i : i + 256]).to(device).float()).cpu().numpy()
             for i in range(0, len(enc_demo_clean["grid"]), 256)],
            axis=0,
        )
        z_ad_goals = adapted_wm.encode_grid(torch.from_numpy(enc_goals["grid"]).to(device).float()).cpu().numpy()

    flow_data_adapted = build_equal_snr_flow_data_from_embeddings(z_ad_frames, z_ad_goals, args.demos_h5, chunk_size)
    flow_data_raw = build_equal_snr_flow_data_from_embeddings(
        enc_demo_clean["pooled"].astype(np.float32), enc_goals["pooled"].astype(np.float32), args.demos_h5, chunk_size
    )

    flow_dir = args.out_dir / "flow_policies"
    flow_dir.mkdir(parents=True, exist_ok=True)
    flow_adapted_ckpt = flow_dir / "flow_vjepa2_adapted_v3.safetensors"
    flow_raw_ckpt = flow_dir / "flow_vjepa2_raw.safetensors"

    flow_adapted, flow_ad_meta = train_flow_in_latent(
        flow_data_adapted, chunk_size=chunk_size, epochs=args.flow_epochs, batch_size=256,
        lr=6e-4, latent_noise_std=0.08, seed=args.seed, device=device, ckpt_path=flow_adapted_ckpt,
    )
    flow_raw, flow_raw_meta = train_flow_in_latent(
        flow_data_raw, chunk_size=chunk_size, epochs=args.flow_epochs, batch_size=256,
        lr=6e-4, latent_noise_std=0.08, seed=args.seed, device=device, ckpt_path=flow_raw_ckpt,
    )
    norm_ad = make_norm_tensors(flow_data_adapted, chunk_size, device)
    norm_raw = make_norm_tensors(flow_data_raw, chunk_size, device)

    print(f"[phase3b] === Closed-Loop Blind Eval on seeds {test_seeds[0]}..{test_seeds[-1]} (n={len(test_seeds)}) ===", flush=True)
    ms_adapter = ManiSkillForkAdapter(env_id="PushCube-v1", img_size=256, max_episode_steps=150)

    b1_results: Dict[str, Any] = {}
    for label, wm_obj, fpol, nt in (
        ("vjepa2_adapted_v3", adapted_wm, flow_adapted, norm_ad),
        ("vjepa2_raw", None, flow_raw, norm_raw),
    ):
        for ood_flag, tag in ((False, "id"), (True, "ood")):
            mkey = f"flow_{label}__{tag}"
            print(f"[phase3b:B1] Running {mkey}...", flush=True)
            b1_results[mkey] = eval_b1_vjepa2_flow_closed_loop(
                method_name=mkey, adapter=ms_adapter, vjepa_encoder=encoder, adapted_wm=wm_obj,
                flow_policy=fpol, norm_t=nt, test_seeds=test_seeds, action_repeat=2,
                max_macro_steps=45, replan_every=2, ode_steps=8, visual_ood=ood_flag, device=device,
            )
            print(
                f"  -> {mkey}: SR={b1_results[mkey]['success_rate']*100:.2f}% "
                f"({b1_results[mkey]['success_count']}/{len(test_seeds)}) "
                f"dist={b1_results[mkey]['mean_final_dist_m']:.4f}m lat={b1_results[mkey]['avg_plan_latency_ms']:.1f}ms",
                flush=True,
            )

    b1_paired = {}
    for tag in ("id", "ood"):
        ra = b1_results[f"flow_vjepa2_adapted_v3__{tag}"]
        rb = b1_results[f"flow_vjepa2_raw__{tag}"]
        b1_paired[f"adapted_vs_raw__{tag}"] = paired_binary_and_continuous_stats(
            ra["method"], rb["method"],
            np.array([e["success"] for e in ra["episodes"]], dtype=bool),
            np.array([e["success"] for e in rb["episodes"]], dtype=bool),
            np.array([e["final_dist_m"] for e in ra["episodes"]], dtype=np.float64),
            np.array([e["final_dist_m"] for e in rb["episodes"]], dtype=np.float64),
            test_seeds,
        )

    # 3B-2c: Horizon-Matched H=4 Subgoal Planning
    print("[phase3b:B2] Building H=4 horizon-matched subgoal scenarios (256x256, seeds 8000..8047)...", flush=True)
    scenarios = build_horizon_matched_subgoal_scenarios(ms_adapter, test_seeds, action_repeat=2, horizon=4, history_size=3)
    b2_results: Dict[str, Any] = {}
    b2_specs = [
        ("hm_flow_n1__vjepa2_adapted_v3", "flow_n1", adapted_wm, flow_adapted, norm_ad, scaler, None),
        ("hm_rerank16__vjepa2_adapted_v3", "rerank16_adapted", adapted_wm, flow_adapted, norm_ad, scaler, None),
        ("hm_cem__vjepa2_adapted_v3", "cem_adapted", adapted_wm, None, None, scaler, None),
        ("hm_flow_n1__vjepa2_raw", "flow_n1", None, flow_raw, norm_raw, None, None),
        ("hm_rerank16_droid__vjepa2_raw", "rerank16_droid", None, flow_raw, norm_raw, None, droid_predictor),
    ]
    for mkey, mode, wm_obj, fpol, nt, sc_obj, dpred in b2_specs:
        print(f"[phase3b:B2] Running {mkey}...", flush=True)
        b2_results[mkey] = eval_b2_vjepa2_horizon_matched(
            method_name=mkey, mode=mode, adapter=ms_adapter, vjepa_encoder=encoder,
            droid_predictor=dpred, adapted_wm=wm_obj, flow_policy=fpol, norm_t=nt,
            scaler=sc_obj, cam_ext_cv=cam_ext_cv, scenarios=scenarios,
            action_repeat=2, horizon=4, replan_every=2, ode_steps=8, device=device,
        )
        print(
            f"  -> {mkey}: hit={b2_results[mkey]['subgoal_hit_rate']*100:.2f}% "
            f"({b2_results[mkey]['subgoal_hit_count']}/{len(test_seeds)}) "
            f"comb_err={b2_results[mkey]['mean_combined_err_m']:.4f}m lat={b2_results[mkey]['avg_plan_latency_ms']:.1f}ms",
            flush=True,
        )

    ms_adapter.close()

    b2_paired: Dict[str, Any] = {}
    for ka, kb in B2_VJEPA2_STAT_PAIRS:
        ra, rb = b2_results[ka], b2_results[kb]
        b2_paired[f"{ka}__vs__{kb}"] = paired_binary_and_continuous_stats(
            ka, kb,
            np.array([e["subgoal_hit"] for e in ra["episodes"]], dtype=bool),
            np.array([e["subgoal_hit"] for e in rb["episodes"]], dtype=bool),
            np.array([e["combined_err_m"] for e in ra["episodes"]], dtype=np.float64),
            np.array([e["combined_err_m"] for e in rb["episodes"]], dtype=np.float64),
            test_seeds,
        )

    # Final frozen encoder checksum check
    enc_sha_final = encoder_bf16_checksum(encoder)
    assert enc_sha_final == vjepa_meta["encoder_frozen_param_sha256"], "Frozen ViT-g encoder checksum drift!"

    ckpts_sha = {
        "vjepa2_ac_vitg_official_pt": vjepa_meta["ckpt_sha256"],
        "vjepa2_adapted_v3_mid_ep30_safetensors": mid_sha,
        "vjepa2_adapted_v3_final_ep60_safetensors": final_ad_sha,
        "flow_vjepa2_adapted_v3_safetensors": sha256_file(flow_adapted_ckpt),
        "flow_vjepa2_raw_safetensors": sha256_file(flow_raw_ckpt),
    }

    report = {
        "status": "PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_total_s": round(time.perf_counter() - t_all, 2),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "torch_version": torch.__version__,
            "torch_cuda": cuda_ver,
        },
        "vjepa2_backbone": vjepa_meta,
        "encoder_frozen_verified": True,
        "adapted_wm_params": adapted_params,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "blind_test_seeds": [test_seeds[0], test_seeds[-1]],
        "num_eval": len(test_seeds),
        "pre_encode_s": enc_s,
        "exp_3b1_zeroshot": exp_3b1,
        "exp_3b2_adapted_train": {
            "phase1_0_to_mid": tr_p1,
            "phase2_resume_mid_to_end": tr_p2,
            "resume_auto_verified": True,
            "stage1_diagnostics": {k: v for k, v in stage1_diag.items() if k != "hits_vec"},
            "adapted_vs_zeroshot_droid_forks": fork_adapt_vs_droid_stats,
        },
        "exp_3b2_flow_train": {
            "vjepa2_adapted_v3": flow_ad_meta,
            "vjepa2_raw": flow_raw_meta,
        },
        "exp_3b2_b1_closed_loop": b1_results,
        "exp_3b2_b1_paired_stats": b1_paired,
        "exp_3b2_b2_horizon_matched": b2_results,
        "exp_3b2_b2_paired_stats": b2_paired,
        "checkpoints_sha256": ckpts_sha,
    }
    out_json = args.out_dir / "phase3b_vjepa2_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[phase3b] ALL DONE in {report['elapsed_total_s']}s -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
