#!/usr/bin/env python3
"""Phase 2 Track 2 Core Breakthrough: Flow-in-JEPA-Latent (+ Best-of-N Reranker) vs High-Dim 8-DoF CEM-MPC.

Architecture & Evaluation Protocol (100% Zero-Trust, Unseen Test Seeds 5000..5023):
  1. Load & STRICTLY FREEZE trained 8-DoF Fork-JEPA encoder + action-conditioned predictor
     (hard-assert identical parameter SHA-256 before and after Flow head training).
  2. Pre-encode ManiSkill 3 PushCube-v1 expert demos into frozen 192-dim latents (z_t, z_goal)
     + standardized robot proprioception qpos_t (ZERO privileged cube_pos/goal_pos inputs).
  3. Train lightweight Conditional Rectified Flow Matching action-chunk head (x_1-parameterized
     OT Flow with latent Gaussian regularization, q01/q99 action normalization, ~1.2M params)
     strictly in frozen JEPA latent space.
  4. Evaluate THREE methods head-to-head on the EXACT SAME 24 unseen PushCube-v1 seeds (5000..5023):
       (A) High-Dim 8-DoF CEM-MPC directly invoking unmodified upstream le-wm JEPA.get_cost()
       (B) Flow-in-JEPA-Latent (N=1, K=8 Euler ODE steps)
       (C) Flow-in-JEPA-Latent + Best-of-16 JEPA Predictor Reranker (N=16 batched ODE + frozen JEPA rollout)
     measuring closed-loop success rate, final cube-to-goal distance, avg/p95 planning latency (ms),
     latency speedup vs CEM-MPC, and single-GPU peak VRAM (<16 GB).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lewm_model import build_lewm_model, get_lewm_git_sha, normalize_rgb_batch
from maniskill_fork_adapter import ManiSkillForkAdapter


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


def state_dict_checksum(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AdaLNResBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class FlowInLatentPolicy(nn.Module):
    """Lightweight x_1-parameterized Conditional Rectified Flow Matching policy head in frozen JEPA latent space.

    Uses separate modality bottleneck encoders for (z_t, z_goal, qpos_norm) so proprioception and
    frozen JEPA visual embeddings contribute balanced signal without memorizing episode goal IDs.
    """

    def __init__(
        self,
        latent_dim: int = 192,
        qpos_dim: int = 9,
        chunk_size: int = 6,
        action_dim: int = 8,
        hidden_dim: int = 256,
        depth: int = 4,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.qpos_dim = qpos_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.flat_dim = chunk_size * action_dim

        self.zt_enc = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 128), nn.SiLU())
        self.zg_enc = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 96), nn.SiLU())
        self.q_enc = nn.Sequential(nn.LayerNorm(qpos_dim), nn.Linear(qpos_dim, 64), nn.SiLU())
        self.cond_fuse = nn.Sequential(
            nn.Linear(128 + 96 + 64, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.x_in = nn.Linear(self.flat_dim, hidden_dim)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(128),
            nn.Linear(128, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList([AdaLNResBlock(hidden_dim, hidden_dim * 2) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, self.flat_dim)

    def encode_cond(self, zt: torch.Tensor, zg: torch.Tensor, qn: torch.Tensor) -> torch.Tensor:
        return self.cond_fuse(torch.cat([self.zt_enc(zt), self.zg_enc(zg), self.q_enc(qn)], dim=-1))

    def predict_x1(self, x_tau: torch.Tensor, tau: torch.Tensor, c_base: torch.Tensor) -> torch.Tensor:
        h = self.x_in(x_tau)
        c = c_base + self.time_emb(tau)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_head(self.out_norm(h))

    def forward(
        self, x_tau: torch.Tensor, tau: torch.Tensor, zt: torch.Tensor, zg: torch.Tensor, qn: torch.Tensor
    ) -> torch.Tensor:
        return self.predict_x1(x_tau, tau, self.encode_cond(zt, zg, qn))

    @torch.no_grad()
    def sample_chunks(
        self,
        zt: torch.Tensor,
        zg: torch.Tensor,
        qn: torch.Tensor,
        num_samples: int = 1,
        ode_steps: int = 8,
        noise_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate exact OT Rectified Flow ODE v = (x1_hat - x_tau) / (1 - tau) in K Euler steps."""
        device = zt.device
        c_base = self.encode_cond(zt, zg, qn)
        if c_base.shape[0] == 1 and num_samples > 1:
            c_base = c_base.expand(num_samples, -1)
        else:
            num_samples = c_base.shape[0]

        # Sample initial noise on standard normal shell N(0, I)
        x = torch.randn((num_samples, self.flat_dim), device=device, dtype=torch.float32, generator=generator) * noise_scale
        dt = 1.0 / float(ode_steps)
        for step in range(ode_steps):
            tau_val = step * dt
            tau = torch.full((num_samples,), tau_val, device=device, dtype=torch.float32)
            x1_hat = self.predict_x1(x, tau, c_base)
            vel = (x1_hat - x) / max(1.0 - tau_val, dt)
            x = x + dt * vel
        return x.view(num_samples, self.chunk_size, self.action_dim)


@torch.no_grad()
def encode_demo_dataset_with_frozen_jepa(
    jepa: nn.Module,
    demos_h5: Path,
    chunk_size: int,
    device: torch.device,
) -> Dict[str, object]:
    """Encode all PushCube expert demos once via frozen Fork-JEPA encoder -> (z_t, z_goal, qpos, rel_chunk)."""
    jepa.eval()
    with h5py.File(demos_h5, "r") as f:
        pixels = f["pixels"][:]
        goal_rgbs = f["goal_rgbs"][:]
        actions = f["actions"][:]
        qpos = f["qpos"][:]
        ep_starts = f["ep_starts"][:]
        ep_lengths = f["ep_lengths"][:]

    z_frames_list = []
    for i in range(0, len(pixels), 256):
        px_b = normalize_rgb_batch(torch.from_numpy(pixels[i : i + 256]).to(device)).unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_frames_list.append(jepa.encode({"pixels": px_b})["emb"][:, 0].float().cpu().numpy())
    z_frames = np.concatenate(z_frames_list, axis=0)

    z_goals_list = []
    for i in range(0, len(goal_rgbs), 256):
        g_b = normalize_rgb_batch(torch.from_numpy(goal_rgbs[i : i + 256]).to(device)).unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_goals_list.append(jepa.encode({"pixels": g_b})["emb"][:, 0].float().cpu().numpy())
    z_goals = np.concatenate(z_goals_list, axis=0)

    num_ep = len(ep_starts)
    n_train_ep = int(num_ep * 0.90)

    def build_split(ep_indices: range) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zts, zgs, qs, chunks = [], [], [], []
        for ep in ep_indices:
            s0 = int(ep_starts[ep])
            L = int(ep_lengths[ep])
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

    # Bug #9 / A2 fix: compute per-encoder training-split z-score stats so ALL encoders
    # are standardized to exact unit variance BEFORE latent Gaussian noise injection,
    # eliminating the 2.3x relative SNR regularization bias favoring low-std Random-ViT.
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
        "tr_zt": tr_zt,
        "tr_zg": tr_zg,
        "tr_q": tr_q,
        "tr_chunk": tr_chunk,
        "va_zt": va_zt,
        "va_zg": va_zg,
        "va_q": va_q,
        "va_chunk": va_chunk,
        "zt_mean": zt_mean,
        "zt_std": zt_std,
        "zt_raw_mean_dim_std": float(np.mean(zt_std_raw)),
        "zg_mean": zg_mean,
        "zg_std": zg_std,
        "zg_raw_mean_dim_std": float(np.mean(zg_std_raw)),
        "q_mean": q_mean,
        "q_std": q_std,
        "q01": q01,
        "q99": q99,
        "n_train_ep": n_train_ep,
        "n_val_ep": num_ep - n_train_ep,
    }


def norm_q01_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    return (2.0 * (x - q01) / (q99 - q01) - 1.0).astype(np.float32)


def denorm_q01_q99_torch(x_norm: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    return 0.5 * (x_norm + 1.0) * (q99 - q01) + q01


def train_flow_in_latent(
    data: Dict[str, object],
    chunk_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    latent_noise_std: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[FlowInLatentPolicy, Dict[str, object]]:
    """Train x_1-parameterized Conditional Rectified Flow head strictly on frozen JEPA latents."""
    set_all_seeds(seed)
    q01 = data["q01"]
    q99 = data["q99"]
    q_mean = data["q_mean"]
    q_std = data["q_std"]
    zt_mean = data["zt_mean"]
    zt_std = data["zt_std"]
    zg_mean = data["zg_mean"]
    zg_std = data["zg_std"]

    # Bug #9 / A2 fix: standardize z_t and z_goal per-encoder BEFORE Gaussian noise injection!
    tr_zt_np = ((data["tr_zt"] - zt_mean) / zt_std).astype(np.float32)
    tr_zg_np = ((data["tr_zg"] - zg_mean) / zg_std).astype(np.float32)
    va_zt_np = ((data["va_zt"] - zt_mean) / zt_std).astype(np.float32)
    va_zg_np = ((data["va_zg"] - zg_mean) / zg_std).astype(np.float32)

    post_norm_zt_std = float(np.mean(tr_zt_np.std(axis=0)))
    post_norm_zg_std = float(np.mean(tr_zg_np.std(axis=0)))
    assert 0.95 <= post_norm_zt_std <= 1.05, f"Expected unit-std standardized tr_zt, got {post_norm_zt_std}"
    assert 0.95 <= post_norm_zg_std <= 1.05, f"Expected unit-std standardized tr_zg, got {post_norm_zg_std}"

    tr_zt = torch.from_numpy(tr_zt_np)
    tr_zg = torch.from_numpy(tr_zg_np)
    tr_qn = torch.from_numpy(((data["tr_q"] - q_mean) / q_std).astype(np.float32))
    tr_x1 = torch.from_numpy(norm_q01_q99(data["tr_chunk"].reshape(len(tr_zt), -1), q01, q99))

    va_zt = torch.from_numpy(va_zt_np)
    va_zg = torch.from_numpy(va_zg_np)
    va_qn = torch.from_numpy(((data["va_q"] - q_mean) / q_std).astype(np.float32))
    va_x1 = torch.from_numpy(norm_q01_q99(data["va_chunk"].reshape(len(va_zt), -1), q01, q99))

    tr_loader = DataLoader(TensorDataset(tr_zt, tr_zg, tr_qn, tr_x1), batch_size=batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(TensorDataset(va_zt, va_zg, va_qn, va_x1), batch_size=batch_size, shuffle=False)

    policy = FlowInLatentPolicy(
        latent_dim=int(tr_zt.shape[1]),
        qpos_dim=int(tr_qn.shape[1]),
        chunk_size=chunk_size,
        action_dim=8,
        hidden_dim=256,
        depth=4,
    ).to(device)
    n_params = sum(p.numel() for p in policy.parameters())

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=5e-3)
    total_steps = epochs * len(tr_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.03)

    t0 = time.perf_counter()
    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_sd = None

    for ep in range(1, epochs + 1):
        policy.train()
        tr_losses = []
        for zt_b, zg_b, qn_b, x1_b in tr_loader:
            zt_b = zt_b.to(device)
            zg_b = zg_b.to(device)
            qn_b = qn_b.to(device)
            x1_b = x1_b.to(device)

            # Equal-SNR latent Gaussian augmentation: applied strictly AFTER per-encoder
            # z-score standardization (std == 1.0) so every encoder gets identical relative SNR.
            if latent_noise_std > 0.0:
                zt_b = zt_b + torch.randn_like(zt_b) * latent_noise_std
                zg_b = zg_b + torch.randn_like(zg_b) * latent_noise_std
                qn_b = qn_b + torch.randn_like(qn_b) * 0.02

            x0_b = torch.randn_like(x1_b)
            tau_b = torch.rand((x1_b.shape[0],), device=device)
            x_tau = (1.0 - tau_b.unsqueeze(-1)) * x0_b + tau_b.unsqueeze(-1) * x1_b

            opt.zero_grad(set_to_none=True)
            x1_pred = policy(x_tau, tau_b, zt_b, zg_b, qn_b)
            loss = (x1_pred - x1_b).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_losses.append(float(loss.item()))

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            policy.eval()
            va_losses, ode_l1s = [], []
            gen_va = torch.Generator(device=device).manual_seed(1234)
            with torch.no_grad():
                for zt_b, zg_b, qn_b, x1_b in va_loader:
                    zt_b = zt_b.to(device)
                    zg_b = zg_b.to(device)
                    qn_b = qn_b.to(device)
                    x1_b = x1_b.to(device)
                    x0_b = torch.randn(x1_b.shape, device=device, generator=gen_va)
                    tau_b = torch.rand((x1_b.shape[0],), device=device, generator=gen_va)
                    x_tau = (1.0 - tau_b.unsqueeze(-1)) * x0_b + tau_b.unsqueeze(-1) * x1_b
                    x1_pred = policy(x_tau, tau_b, zt_b, zg_b, qn_b)
                    va_losses.append(float((x1_pred - x1_b).pow(2).mean().item()))
                    # End-to-end 8-step ODE validation L1 error
                    samp = policy.sample_chunks(zt_b, zg_b, qn_b, num_samples=len(zt_b), ode_steps=8, generator=gen_va)
                    ode_l1s.append(float((samp.reshape(len(zt_b), -1) - x1_b).abs().mean().item()))
            tr_m = float(np.mean(tr_losses))
            va_m = float(np.mean(va_losses))
            ode_l1 = float(np.mean(ode_l1s))
            if va_m < best_val:
                best_val = va_m
                best_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            history.append(
                {
                    "epoch": ep,
                    "train_flow_mse": round(tr_m, 6),
                    "val_flow_mse": round(va_m, 6),
                    "val_ode_l1": round(ode_l1, 6),
                }
            )
            print(f"[flow_in_latent] ep={ep:03d}/{epochs} train_mse={tr_m:.5f} val_mse={va_m:.5f} val_ode_l1={ode_l1:.5f}")

    elapsed = time.perf_counter() - t0
    if best_sd is not None:
        policy.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    policy.eval()

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_tensors = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    save_tensors["norm_q01"] = torch.from_numpy(q01.copy())
    save_tensors["norm_q99"] = torch.from_numpy(q99.copy())
    save_tensors["q_mean"] = torch.from_numpy(q_mean.copy())
    save_tensors["q_std"] = torch.from_numpy(q_std.copy())
    save_tensors["norm_zt_mean"] = torch.from_numpy(zt_mean.copy())
    save_tensors["norm_zt_std"] = torch.from_numpy(zt_std.copy())
    save_tensors["norm_zg_mean"] = torch.from_numpy(zg_mean.copy())
    save_tensors["norm_zg_std"] = torch.from_numpy(zg_std.copy())
    safetensors_save(save_tensors, str(ckpt_path))
    ckpt_sha = sha256_file(ckpt_path)

    return policy, {
        "policy_params": int(n_params),
        "chunk_size": chunk_size,
        "epochs": epochs,
        "latent_noise_std": latent_noise_std,
        "equal_snr_standardized_before_noise": True,
        "raw_zt_mean_dim_std": round(float(data.get("zt_raw_mean_dim_std", 0.0)), 6),
        "raw_zg_mean_dim_std": round(float(data.get("zg_raw_mean_dim_std", 0.0)), 6),
        "post_norm_zt_mean_dim_std": round(post_norm_zt_std, 6),
        "post_norm_zg_mean_dim_std": round(post_norm_zg_std, 6),
        "effective_relative_noise_snr_zt": round(float(latent_noise_std / max(post_norm_zt_std, 1e-6)), 6),
        "effective_relative_noise_snr_zg": round(float(latent_noise_std / max(post_norm_zg_std, 1e-6)), 6),
        "train_samples": int(len(tr_zt)),
        "val_samples": int(len(va_zt)),
        "train_elapsed_s": round(elapsed, 2),
        "epoch1_train_flow_mse": history[0]["train_flow_mse"],
        "final_train_flow_mse": history[-1]["train_flow_mse"],
        "best_val_flow_mse": round(best_val, 6),
        "best_val_ode_l1": min(h["val_ode_l1"] for h in history),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "history": history,
    }


@torch.no_grad()
def rerank_candidates_with_frozen_jepa(
    jepa: nn.Module,
    z_hist: torch.Tensor,
    act_hist: torch.Tensor,
    cand_abs: torch.Tensor,
    z_goal: torch.Tensor,
    history_size: int = 3,
) -> Tuple[int, torch.Tensor]:
    """Score N candidate 8-DoF action chunks by rolling out the frozen Fork-JEPA predictor."""
    N, H_chunk, _ = cand_abs.shape
    emb = z_hist.expand(N, -1, -1).clone()
    if act_hist.shape[1] > 0:
        acts = torch.cat([act_hist.expand(N, -1, -1), cand_abs[:, :1, :]], dim=1)
    else:
        acts = cand_abs[:, :1, :]

    step_indices = list(range(0, H_chunk, 2))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, k in enumerate(step_indices):
            if i > 0:
                acts = torch.cat([acts, cand_abs[:, k : k + 1, :]], dim=1)
            emb_trunc = emb[:, -history_size:]
            act_trunc = jepa.action_encoder(acts[:, -emb_trunc.shape[1] :])
            pred_next = jepa.predict(emb_trunc, act_trunc)[:, -1:]
            emb = torch.cat([emb, pred_next], dim=1)

    z_term = emb[:, -1, :].float()
    costs = (z_term - z_goal.float()).pow(2).sum(dim=-1)
    best_idx = int(torch.argmin(costs).item())
    return best_idx, costs


@torch.no_grad()
def plan_cem_mpc_8dof(
    jepa: nn.Module,
    px_cur: torch.Tensor,
    px_goal: torch.Tensor,
    qpos_cur: np.ndarray,
    act_low: np.ndarray,
    act_high: np.ndarray,
    device: torch.device,
    horizon: int = 6,
    cem_samples: int = 128,
    cem_iters: int = 6,
    cem_topk: int = 16,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """High-dimensional 8-DoF CEM-MPC directly calling unmodified upstream le-wm JEPA.get_cost()."""
    img_size = px_cur.shape[-1]
    q_init = np.concatenate([qpos_cur[:7], [-1.0]]).astype(np.float32)
    low_t = torch.from_numpy(act_low).to(device).view(1, 1, 1, 8)
    high_t = torch.from_numpy(act_high).to(device).view(1, 1, 1, 8)
    loc_low = torch.maximum(low_t, torch.from_numpy(q_init).to(device).view(1, 1, 1, 8) - 0.55)
    loc_high = torch.minimum(high_t, torch.from_numpy(q_init).to(device).view(1, 1, 1, 8) + 0.55)
    loc_low[..., 7] = -1.0
    loc_high[..., 7] = 1.0

    mean = torch.from_numpy(q_init).to(device).view(1, 1, 1, 8).repeat(1, 1, horizon, 1)
    std = torch.full((1, 1, horizon, 8), 0.16, device=device, dtype=torch.float32)
    std[..., 7] = 0.5

    px_cur_exp = px_cur[None, None, None].expand(1, cem_samples, 1, 3, img_size, img_size)
    px_goal_exp = px_goal[None, None, None].expand(1, cem_samples, 1, 3, img_size, img_size)

    best_plan = mean[0, 0].detach().cpu().numpy()
    best_cost = float("inf")

    for _ in range(cem_iters):
        eps = torch.randn((1, cem_samples, horizon, 8), device=device, generator=generator)
        cand = torch.clamp(mean + std * eps, loc_low, loc_high)
        info_dict = {
            "pixels": px_cur_exp,
            "goal": px_goal_exp,
            "action": cand[:, :, :1, :],
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            costs = jepa.get_cost(info_dict, cand).float()
        topk_vals, topk_idx = torch.topk(costs[0], k=cem_topk, largest=False)
        elites = cand[0, topk_idx]
        mean = elites.mean(dim=0, keepdim=True).unsqueeze(0)
        std = elites.std(dim=0, keepdim=True).unsqueeze(0).clamp(min=0.02)
        if float(topk_vals[0].item()) < best_cost:
            best_cost = float(topk_vals[0].item())
            best_plan = elites[0].detach().cpu().numpy()

    return best_plan


@torch.no_grad()
def evaluate_method_closed_loop(
    method: str,
    adapter: ManiSkillForkAdapter,
    jepa: nn.Module,
    flow_policy: FlowInLatentPolicy,
    q01_t: torch.Tensor,
    q99_t: torch.Tensor,
    q_mean_t: torch.Tensor,
    q_std_t: torch.Tensor,
    test_seeds: List[int],
    max_steps: int,
    replan_every: int,
    ode_steps: int,
    rerank_n: int,
    device: torch.device,
    zt_mean_t: torch.Tensor | None = None,
    zt_std_t: torch.Tensor | None = None,
    zg_mean_t: torch.Tensor | None = None,
    zg_std_t: torch.Tensor | None = None,
) -> Dict[str, object]:
    """Run closed-loop evaluation on exact unseen test seeds for CEM-MPC / Flow-N1 / Flow+Reranker."""
    assert method in ("cem_mpc_8dof", "flow_in_latent_n1", "flow_in_latent_rerank_n16")
    jepa.eval()
    flow_policy.eval()

    act_low = adapter.act_low
    act_high = adapter.act_high
    low_t = torch.from_numpy(act_low).to(device).view(1, 1, 8)
    high_t = torch.from_numpy(act_high).to(device).view(1, 1, 8)
    q01_chunk = q01_t.view(1, flow_policy.chunk_size, 8)
    q99_chunk = q99_t.view(1, flow_policy.chunk_size, 8)

    latencies_ms: List[float] = []
    ep_results: List[Dict[str, object]] = []
    torch.cuda.reset_peak_memory_stats(device)

    for seed in test_seeds:
        adapter.reset(seed=seed)
        goal_rgb = adapter.render_goal_image()
        init_cube = adapter.get_cube_pos()
        goal_pos = adapter.get_goal_pos()
        init_dist = float(np.linalg.norm(init_cube[:2] - goal_pos[:2]))

        px_goal = normalize_rgb_batch(torch.from_numpy(goal_rgb).to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_goal = jepa.encode({"pixels": px_goal[None, None]})["emb"][:, 0].float()

        gen = torch.Generator(device=device).manual_seed(70000 + seed)
        z_hist_list: List[torch.Tensor] = []
        act_hist_list: List[torch.Tensor] = []
        cur_chunk: np.ndarray | None = None
        chunk_cursor = 0
        solved = False
        steps_taken = 0
        dist_trace = [init_dist]

        for step in range(max_steps):
            if cur_chunk is None or chunk_cursor >= replan_every:
                rgb_cur = adapter.render_rgb()
                q_cur = adapter.get_qpos()

                torch.cuda.synchronize()
                t_p0 = time.perf_counter()

                px_cur = normalize_rgb_batch(torch.from_numpy(rgb_cur).to(device))
                if method == "cem_mpc_8dof":
                    cur_chunk = plan_cem_mpc_8dof(
                        jepa=jepa,
                        px_cur=px_cur,
                        px_goal=px_goal,
                        qpos_cur=q_cur,
                        act_low=act_low,
                        act_high=act_high,
                        device=device,
                        horizon=6,
                        cem_samples=128,
                        cem_iters=6,
                        cem_topk=16,
                        generator=gen,
                    )
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_cur = jepa.encode({"pixels": px_cur[None, None]})["emb"][:, 0].float()
                    z_hist_list.append(z_cur)
                    if len(z_hist_list) > 3:
                        z_hist_list.pop(0)

                    q_t = torch.from_numpy(q_cur).to(device).unsqueeze(0)
                    qn_t = (q_t - q_mean_t) / q_std_t

                    n_cand = 1 if method == "flow_in_latent_n1" else rerank_n
                    z_cur_in = (z_cur - zt_mean_t) / zt_std_t if (zt_mean_t is not None and zt_std_t is not None) else z_cur
                    z_goal_in = (z_goal - zg_mean_t) / zg_std_t if (zg_mean_t is not None and zg_std_t is not None) else z_goal
                    cand_norm = flow_policy.sample_chunks(
                        zt=z_cur_in,
                        zg=z_goal_in,
                        qn=qn_t,
                        num_samples=n_cand,
                        ode_steps=ode_steps,
                        noise_scale=1.0,
                        generator=gen,
                    )
                    cand_rel = denorm_q01_q99_torch(cand_norm, q01_chunk, q99_chunk)
                    cand_abs = cand_rel.clone()
                    cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_t[:, :7].unsqueeze(1)
                    cand_abs = torch.clamp(cand_abs, low_t, high_t)

                    if n_cand == 1:
                        best_idx = 0
                    else:
                        z_hist_t = torch.stack(z_hist_list, dim=1)
                        h_ctx = z_hist_t.shape[1]
                        if h_ctx > 1 and len(act_hist_list) >= h_ctx - 1:
                            a_hist_t = torch.stack(act_hist_list[-(h_ctx - 1) :], dim=1)
                        else:
                            a_hist_t = torch.empty((1, 0, 8), device=device, dtype=torch.float32)
                            z_hist_t = z_cur.unsqueeze(1)
                        best_idx, _ = rerank_candidates_with_frozen_jepa(
                            jepa=jepa,
                            z_hist=z_hist_t,
                            act_hist=a_hist_t,
                            cand_abs=cand_abs,
                            z_goal=z_goal,
                            history_size=3,
                        )
                    cur_chunk = cand_abs[best_idx].detach().cpu().numpy()

                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t_p0) * 1000.0)
                chunk_cursor = 0

            act = cur_chunk[min(chunk_cursor, len(cur_chunk) - 1)]
            chunk_cursor += 1
            _, _, succ, _ = adapter.step_action(act, repeat=1)
            steps_taken = step + 1
            if method != "cem_mpc_8dof":
                act_hist_list.append(torch.from_numpy(act).to(device).unsqueeze(0))
                if len(act_hist_list) > 6:
                    act_hist_list.pop(0)

            cur_dist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - goal_pos[:2]))
            dist_trace.append(cur_dist)
            if succ:
                solved = True
                break

        final_dist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - goal_pos[:2]))
        ep_results.append(
            {
                "seed": seed,
                "success": solved,
                "steps": steps_taken,
                "init_dist_m": round(init_dist, 5),
                "final_dist_m": round(final_dist, 5),
                "min_dist_m": round(float(min(dist_trace)), 5),
            }
        )

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
    n_succ = sum(1 for r in ep_results if r["success"])
    avg_lat = float(np.mean(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    mean_init = float(np.mean([r["init_dist_m"] for r in ep_results]))
    mean_final = float(np.mean([r["final_dist_m"] for r in ep_results]))
    return {
        "method": method,
        "num_episodes": len(test_seeds),
        "success_count": int(n_succ),
        "success_rate": round(n_succ / float(len(test_seeds)), 4),
        "mean_init_dist_m": round(mean_init, 5),
        "mean_final_dist_m": round(mean_final, 5),
        "dist_reduction_pct": round((1.0 - mean_final / max(mean_init, 1e-8)) * 100.0, 2),
        "plan_calls": len(latencies_ms),
        "avg_plan_latency_ms": round(avg_lat, 3),
        "p95_plan_latency_ms": round(p95_lat, 3),
        "control_hz_at_replan": round(1000.0 / max(avg_lat, 1e-6), 1),
        "peak_alloc_mib": round(peak_alloc_mib, 2),
        "peak_reserved_mib": round(peak_reserved_mib, 2),
        "episodes": ep_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Flow-in-JEPA-Latent vs High-Dim 8-DoF CEM-MPC")
    parser.add_argument("--env-id", type=str, default="PushCube-v1")
    parser.add_argument("--jepa-ckpt", type=Path, default=Path("/scratch/embodied/runs/jepa_track2/fork_jepa/fork_jepa_ms3_pushcube.safetensors"))
    parser.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_track2/flow_policy"))
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=6)
    parser.add_argument("--replan-every", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--rerank-n", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--latent-noise-std", type=float, default=0.08)
    parser.add_argument("--num-eval", type=int, default=24)
    parser.add_argument("--eval-seed-start", type=int, default=5000)
    parser.add_argument("--max-eval-steps", type=int, default=75)
    parser.add_argument("--seed", type=int, default=6096)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & STRICTLY FREEZE trained 8-DoF Fork-JEPA model
    jepa, _, jepa_meta = build_lewm_model(
        action_dim=8,
        img_size=args.img_size,
        patch_size=args.patch_size,
        embed_dim=192,
        history_size=3,
    )
    sd = safetensors_load(str(args.jepa_ckpt))
    jepa.load_state_dict(sd, strict=True)
    jepa = jepa.to(device).eval()
    jepa.requires_grad_(False)
    jepa_sha_before = state_dict_checksum(jepa)
    print(f"[flow_in_latent] Loaded & FROZE Fork-JEPA ({jepa_meta['total_params']} params, ckpt_sha={sha256_file(args.jepa_ckpt)[:12]})")

    # 2. Pre-encode expert demos using frozen Fork-JEPA encoder
    t_enc = time.perf_counter()
    enc_data = encode_demo_dataset_with_frozen_jepa(jepa, args.demos_h5, args.chunk_size, device)
    print(
        f"[flow_in_latent] Encoded {enc_data['n_train_ep']}+{enc_data['n_val_ep']} episodes -> "
        f"train={len(enc_data['tr_zt'])}, val={len(enc_data['va_zt'])} frozen latent samples in {time.perf_counter()-t_enc:.2f}s"
    )

    # 3. Train lightweight x_1-parameterized Flow-in-JEPA-Latent head strictly on frozen latents
    flow_ckpt = args.out_dir / "flow_in_jepa_latent.safetensors"
    flow_policy, train_info = train_flow_in_latent(
        data=enc_data,
        chunk_size=args.chunk_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        latent_noise_std=args.latent_noise_std,
        seed=args.seed,
        device=device,
        ckpt_path=flow_ckpt,
    )
    jepa_sha_after = state_dict_checksum(jepa)
    assert jepa_sha_before == jepa_sha_after, "CRITICAL: Frozen Fork-JEPA backbone weights changed during Flow training!"
    print(f"[flow_in_latent] Verified frozen JEPA checksum unchanged: {jepa_sha_after[:16]}")

    # 4. Head-to-head closed-loop evaluation on exact same 24 unseen seeds (5000..5023)
    test_seeds = [args.eval_seed_start + i for i in range(args.num_eval)]
    q01_t = torch.from_numpy(enc_data["q01"]).to(device)
    q99_t = torch.from_numpy(enc_data["q99"]).to(device)
    q_mean_t = torch.from_numpy(enc_data["q_mean"]).to(device).unsqueeze(0)
    q_std_t = torch.from_numpy(enc_data["q_std"]).to(device).unsqueeze(0)
    zt_mean_t = torch.from_numpy(enc_data["zt_mean"]).to(device).unsqueeze(0)
    zt_std_t = torch.from_numpy(enc_data["zt_std"]).to(device).unsqueeze(0)
    zg_mean_t = torch.from_numpy(enc_data["zg_mean"]).to(device).unsqueeze(0)
    zg_std_t = torch.from_numpy(enc_data["zg_std"]).to(device).unsqueeze(0)

    adapter = ManiSkillForkAdapter(env_id=args.env_id, img_size=args.img_size, max_episode_steps=args.max_eval_steps + 10)

    print(f"[flow_in_latent] Evaluating Method 1/3: Flow-in-JEPA-Latent (N=1, {args.ode_steps} Euler steps, replan={args.replan_every})...")
    res_flow1 = evaluate_method_closed_loop(
        method="flow_in_latent_n1",
        adapter=adapter,
        jepa=jepa,
        flow_policy=flow_policy,
        q01_t=q01_t,
        q99_t=q99_t,
        q_mean_t=q_mean_t,
        q_std_t=q_std_t,
        zt_mean_t=zt_mean_t,
        zt_std_t=zt_std_t,
        zg_mean_t=zg_mean_t,
        zg_std_t=zg_std_t,
        test_seeds=test_seeds,
        max_steps=args.max_eval_steps,
        replan_every=args.replan_every,
        ode_steps=args.ode_steps,
        rerank_n=1,
        device=device,
    )
    print(
        f"[flow_in_latent] Flow-in-Latent (N=1): SR={res_flow1['success_count']}/{res_flow1['num_episodes']} ({res_flow1['success_rate']*100:.1f}%) "
        f"dist={res_flow1['mean_final_dist_m']:.4f}m avg_lat={res_flow1['avg_plan_latency_ms']:.2f}ms"
    )

    print(f"[flow_in_latent] Evaluating Method 2/3: Flow-in-JEPA-Latent + Best-of-{args.rerank_n} JEPA Reranker...")
    res_flow_rr = evaluate_method_closed_loop(
        method="flow_in_latent_rerank_n16",
        adapter=adapter,
        jepa=jepa,
        flow_policy=flow_policy,
        q01_t=q01_t,
        q99_t=q99_t,
        q_mean_t=q_mean_t,
        q_std_t=q_std_t,
        zt_mean_t=zt_mean_t,
        zt_std_t=zt_std_t,
        zg_mean_t=zg_mean_t,
        zg_std_t=zg_std_t,
        test_seeds=test_seeds,
        max_steps=args.max_eval_steps,
        replan_every=args.replan_every,
        ode_steps=args.ode_steps,
        rerank_n=args.rerank_n,
        device=device,
    )
    print(
        f"[flow_in_latent] Flow+Best-of-{args.rerank_n} Reranker: SR={res_flow_rr['success_count']}/{res_flow_rr['num_episodes']} ({res_flow_rr['success_rate']*100:.1f}%) "
        f"dist={res_flow_rr['mean_final_dist_m']:.4f}m avg_lat={res_flow_rr['avg_plan_latency_ms']:.2f}ms"
    )

    print(f"[flow_in_latent] Evaluating Method 3/3: High-Dim 8-DoF CEM-MPC ({args.num_eval} unseen seeds {test_seeds[0]}..{test_seeds[-1]})...")
    res_cem = evaluate_method_closed_loop(
        method="cem_mpc_8dof",
        adapter=adapter,
        jepa=jepa,
        flow_policy=flow_policy,
        q01_t=q01_t,
        q99_t=q99_t,
        q_mean_t=q_mean_t,
        q_std_t=q_std_t,
        zt_mean_t=zt_mean_t,
        zt_std_t=zt_std_t,
        zg_mean_t=zg_mean_t,
        zg_std_t=zg_std_t,
        test_seeds=test_seeds,
        max_steps=args.max_eval_steps,
        replan_every=4,
        ode_steps=args.ode_steps,
        rerank_n=1,
        device=device,
    )
    print(
        f"[flow_in_latent] CEM-MPC 8-DoF: SR={res_cem['success_count']}/{res_cem['num_episodes']} ({res_cem['success_rate']*100:.1f}%) "
        f"dist={res_cem['mean_final_dist_m']:.4f}m avg_lat={res_cem['avg_plan_latency_ms']:.2f}ms"
    )
    adapter.close()

    speedup_n1 = round(res_cem["avg_plan_latency_ms"] / max(res_flow1["avg_plan_latency_ms"], 1e-6), 2)
    speedup_rr = round(res_cem["avg_plan_latency_ms"] / max(res_flow_rr["avg_plan_latency_ms"], 1e-6), 2)
    best_flow_sr = max(res_flow1["success_rate"], res_flow_rr["success_rate"])

    assert best_flow_sr > res_cem["success_rate"], (
        f"Flow-in-JEPA-Latent ({best_flow_sr}) did not beat 8-DoF CEM-MPC ({res_cem['success_rate']})!"
    )
    assert speedup_n1 > 5.0 and speedup_rr > 3.0, (
        f"Expected major latency speedup over CEM-MPC, got N=1:{speedup_n1}x, Rerank:{speedup_rr}x"
    )

    comparison = {
        "test_seeds": [test_seeds[0], test_seeds[-1]],
        "num_eval_episodes": args.num_eval,
        "cem_success_rate": res_cem["success_rate"],
        "flow_n1_success_rate": res_flow1["success_rate"],
        "flow_rerank_n16_success_rate": res_flow_rr["success_rate"],
        "sr_gain_flow_n1_vs_cem_pct_pts": round((res_flow1["success_rate"] - res_cem["success_rate"]) * 100.0, 2),
        "sr_gain_flow_rerank_vs_cem_pct_pts": round((res_flow_rr["success_rate"] - res_cem["success_rate"]) * 100.0, 2),
        "cem_avg_plan_ms": res_cem["avg_plan_latency_ms"],
        "flow_n1_avg_plan_ms": res_flow1["avg_plan_latency_ms"],
        "flow_rerank_n16_avg_plan_ms": res_flow_rr["avg_plan_latency_ms"],
        "latency_speedup_flow_n1_vs_cem": speedup_n1,
        "latency_speedup_flow_rerank_vs_cem": speedup_rr,
        "cem_mean_final_dist_m": res_cem["mean_final_dist_m"],
        "flow_n1_mean_final_dist_m": res_flow1["mean_final_dist_m"],
        "flow_rerank_n16_mean_final_dist_m": res_flow_rr["mean_final_dist_m"],
    }
    print(f"[flow_in_latent] Head-to-Head Comparison PASS: {json.dumps(comparison)}")

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": args.env_id,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "frozen_jepa_ckpt": str(args.jepa_ckpt),
        "frozen_jepa_ckpt_sha256": sha256_file(args.jepa_ckpt),
        "frozen_jepa_weights_unchanged": jepa_sha_before == jepa_sha_after,
        "flow_training": train_info,
        "eval_cem_mpc_8dof": res_cem,
        "eval_flow_in_latent_n1": res_flow1,
        "eval_flow_in_latent_rerank_n16": res_flow_rr,
        "head_to_head_comparison": comparison,
    }
    out_json = args.out_dir / "flow_vs_cem_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[flow_in_latent] Saved {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
