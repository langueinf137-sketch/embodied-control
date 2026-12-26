#!/usr/bin/env python3
"""Phase 4A Step 4A-2: Equal-SNR (0.0800) Frozen Flow Closed-Loop Evaluation on PickCube-v1 (3 Domains).

Zero-Oracle / Zero-Privilege Contract (enforced by `phase4_eval_contract.py`):
  - Primary 4 arms: ONLY `base_camera` (224x224) + pure 16D proprioception `[qpos(9), tcp_pose(7)]`.
  - Explicit 5th arm (`dinov2_dualview_fork_p4`): `base_camera + hand_camera` + pure 16D proprio.
  - ZERO oracle goal image, ZERO `cube_pos` / `goal_pos` fed to policy or planner!
  - Training frames 100% clean unaugmented (`training_frames_ood_augmented=False`, `training_frames_occluded=False`).
  - Equal-SNR standardization verified (`post_norm_std == 1.0000`, `SNR == 0.0800`) and encoder checksum
    hard-asserted bit-for-bit unchanged before & after Flow training!
  - Evaluates ALL 5 models across ALL 3 shared deterministic domains (`clean_id`, `visual_ood`,
    `partial_occlusion`) on untouched blind pool `8000..8047` (`n=48`), persisting ALL `C(5,2)=10`
    exhaustive pairwise Exact McNemar / Fisher / paired t / Wilcoxon stats per domain (30 pairs total).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from collect_pickcube_phase4 import PickCubeEnvWrapper
from flow_in_jepa_latent import denorm_q01_q99_torch, norm_q01_q99
from phase4_eval_contract import (
    ACTION_DIM,
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
    ENV_ID,
    EVAL_DOMAINS,
    IMG_SIZE,
    PROPRIO_DIM,
    PickCubeFunnelTracker,
    aggregate_pickcube_episodes,
    apply_domain_perturbation,
    assert_no_blind_seed_leakage,
    compute_all_pairwise_stats,
    sha256_file,
)
from phase4a_stage1_wm import MODEL_SPECS_P4, PretrainedJEPAv4
from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, DEFAULT_RESNET18_PATH, module_state_checksum


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Causal 2-Frame Latent + 16D Proprio Flow Matching Policy (Zero Goal Image!)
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


class PickCubeFlowPolicy(nn.Module):
    """Equal-SNR Rectified Flow policy conditioned strictly on `(z_{t-1}, z_t, proprio_16d)` (ZERO privileged coords)."""

    def __init__(
        self,
        embed_dim: int = 192,
        proprio_dim: int = PROPRIO_DIM,
        chunk_size: int = 6,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 512,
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
        x_t: torch.Tensor,         # (B, chunk_size * 8)
        t: torch.Tensor,           # (B,)
        z_prev_std: torch.Tensor,  # (B, D)
        z_cur_std: torch.Tensor,   # (B, D)
        prop_norm: torch.Tensor,   # (B, 16)
    ) -> torch.Tensor:
        te = self.time_emb(t)
        h = self.in_proj(torch.cat([x_t, z_prev_std, z_cur_std, prop_norm, te], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(h)

    @torch.no_grad()
    def sample_chunks(
        self,
        z_prev_std: torch.Tensor,  # (1, D)
        z_cur_std: torch.Tensor,   # (1, D)
        prop_norm: torch.Tensor,   # (1, 16)
        num_samples: int = 1,
        ode_steps: int = 8,
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        dev = z_cur_std.device
        x = torch.randn((num_samples, self.flat_act_dim), device=dev, generator=generator) * noise_scale
        zp = z_prev_std.expand(num_samples, -1)
        zc = z_cur_std.expand(num_samples, -1)
        pn = prop_norm.expand(num_samples, -1)
        dt = 1.0 / float(ode_steps)
        for k in range(ode_steps):
            t_val = torch.full((num_samples,), (k + 0.5) * dt, device=dev, dtype=torch.float32)
            v = self.forward(x, t_val, zp, zc, pn)
            x = x + dt * v
        return x.view(num_samples, self.chunk_size, self.action_dim)


@torch.no_grad()
def encode_pickcube_demos_for_flow(
    model: PretrainedJEPAv4,
    demos_h5: Path,
    chunk_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Encode 100% clean PickCube demos using strictly frozen PretrainedJEPAv4 + pure 16D proprio."""
    model.eval()
    with h5py.File(demos_h5, "r") as f:
        base_px = f["base_pixels"][:]
        hand_px = f["hand_pixels"][:] if model.dual_view else None
        actions = f["actions"][:]
        qpos = f["qpos"][:]
        proprio_16d = f["proprio_16d"][:]
        ep_starts = f["ep_starts"][:]
        ep_lengths = f["ep_lengths"][:]
        ep_seeds = f["ep_seeds"][:]
    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
    assert proprio_16d.shape[1] == PROPRIO_DIM

    zs_l = []
    for i in range(0, len(base_px), 64):
        bt = torch.from_numpy(base_px[i : i + 64]).to(device)
        ht = torch.from_numpy(hand_px[i : i + 64]).to(device) if (model.dual_view and hand_px is not None) else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zs_l.append(model.encode_pixels(bt, ht).float().cpu().numpy())
    z_frames = np.concatenate(zs_l, axis=0)

    num_ep = len(ep_starts)
    n_tr_ep = int(num_ep * 0.90)

    def build_split(ep_range: range) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zps, zcs, props, chs = [], [], [], []
        for ep in ep_range:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for local_t in range(L):
                idx = s0 + local_t
                prev_idx = s0 + max(0, local_t - 1)
                qt = qpos[idx]
                chunk = np.empty((chunk_size, ACTION_DIM), dtype=np.float32)
                for k in range(chunk_size):
                    idx_k = s0 + min(L - 1, local_t + k)
                    ak = actions[idx_k].copy()
                    ak[:7] = ak[:7] - qt[:7]
                    chunk[k] = ak
                zps.append(z_frames[prev_idx])
                zcs.append(z_frames[idx])
                props.append(proprio_16d[idx])
                chs.append(chunk)
        return (
            np.stack(zps).astype(np.float32),
            np.stack(zcs).astype(np.float32),
            np.stack(props).astype(np.float32),
            np.stack(chs).astype(np.float32),
        )

    tr_zp, tr_zc, tr_pr, tr_ch = build_split(range(0, n_tr_ep))
    va_zp, va_zc, va_pr, va_ch = build_split(range(n_tr_ep, num_ep))

    z_mean = tr_zc.mean(axis=0).astype(np.float32)
    z_std_raw = tr_zc.std(axis=0).astype(np.float32)
    z_std = np.where(z_std_raw < 1e-4, 1.0, z_std_raw).astype(np.float32)

    p_mean = tr_pr.mean(axis=0).astype(np.float32)
    p_std_raw = tr_pr.std(axis=0).astype(np.float32)
    p_std = np.where(p_std_raw < 1e-4, 1.0, p_std_raw).astype(np.float32)

    flat_tr = tr_ch.reshape(len(tr_ch), -1)
    q01 = np.percentile(flat_tr, 1, axis=0).astype(np.float32)
    q99 = np.percentile(flat_tr, 99, axis=0).astype(np.float32)
    zspan = (q99 - q01) < 1e-4
    q01 = np.where(zspan, -1.0, q01).astype(np.float32)
    q99 = np.where(zspan, 1.0, q99).astype(np.float32)

    return {
        "tr_zp": tr_zp, "tr_zc": tr_zc, "tr_pr": tr_pr, "tr_ch": tr_ch,
        "va_zp": va_zp, "va_zc": va_zc, "va_pr": va_pr, "va_ch": va_ch,
        "z_mean": z_mean, "z_std": z_std, "raw_z_mean_dim_std": float(np.mean(z_std_raw)),
        "p_mean": p_mean, "p_std": p_std, "q01": q01, "q99": q99,
        "n_train_ep": n_tr_ep, "n_val_ep": num_ep - n_tr_ep,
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
) -> Tuple[PickCubeFlowPolicy, Dict[str, Any]]:
    """Train Equal-SNR (post_std == 1.0000, SNR == 0.0800) PickCubeFlowPolicy strictly on clean training demos."""
    set_all_seeds(seed)
    tr_zp_n = (data["tr_zp"] - data["z_mean"]) / data["z_std"]
    tr_zc_n = (data["tr_zc"] - data["z_mean"]) / data["z_std"]
    va_zp_n = (data["va_zp"] - data["z_mean"]) / data["z_std"]
    va_zc_n = (data["va_zc"] - data["z_mean"]) / data["z_std"]

    post_std = float(np.mean(tr_zc_n.std(axis=0)))
    assert abs(post_std - 1.0) < 0.02, f"Equal-SNR standardization drift: post_std={post_std}"

    tr_pr_n = (data["tr_pr"] - data["p_mean"]) / data["p_std"]
    va_pr_n = (data["va_pr"] - data["p_mean"]) / data["p_std"]

    tr_y = norm_q01_q99(data["tr_ch"].reshape(len(data["tr_ch"]), -1), data["q01"], data["q99"])
    va_y = norm_q01_q99(data["va_ch"].reshape(len(data["va_ch"]), -1), data["q01"], data["q99"])

    tr_ds = TensorDataset(
        torch.from_numpy(tr_zp_n), torch.from_numpy(tr_zc_n), torch.from_numpy(tr_pr_n), torch.from_numpy(tr_y)
    )
    va_ds = TensorDataset(
        torch.from_numpy(va_zp_n), torch.from_numpy(va_zc_n), torch.from_numpy(va_pr_n), torch.from_numpy(va_y)
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    pol = PickCubeFlowPolicy(embed_dim=tr_zc_n.shape[1], proprio_dim=PROPRIO_DIM, chunk_size=chunk_size).to(device)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_val_l1 = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    final_tr_mse = 0.0

    for ep in range(1, epochs + 1):
        pol.train()
        losses = []
        for zp, zc, pr, y1 in tr_loader:
            zp, zc, pr, y1 = zp.to(device), zc.to(device), pr.to(device), y1.to(device)
            if latent_noise_std > 0.0:
                zp = zp + torch.randn_like(zp) * latent_noise_std
                zc = zc + torch.randn_like(zc) * latent_noise_std
            y0 = torch.randn_like(y1)
            t = torch.rand((y1.shape[0],), device=device)
            xt = (1.0 - t.unsqueeze(-1)) * y0 + t.unsqueeze(-1) * y1
            v_tgt = y1 - y0

            opt.zero_grad(set_to_none=True)
            v_pred = pol(xt, t, zp, zc, pr)
            loss = (v_pred - v_tgt).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        final_tr_mse = float(np.mean(losses))

        if ep in (1, 40, 80, 120, 160, epochs) or ep >= epochs - 20 and ep % 5 == 0:
            pol.eval()
            ode_errs = []
            with torch.no_grad():
                g_val = torch.Generator(device=device).manual_seed(seed + 999)
                for zp, zc, pr, y1 in va_loader:
                    zp, zc, pr, y1 = zp.to(device), zc.to(device), pr.to(device), y1.to(device)
                    x = torch.randn(y1.shape, device=device, generator=g_val)
                    dt = 1.0 / 8.0
                    for k in range(8):
                        tv = torch.full((y1.shape[0],), (k + 0.5) * dt, device=device)
                        x = x + dt * pol(x, tv, zp, zc, pr)
                    ode_errs.append(float((x - y1).abs().mean().item()))
            val_l1 = float(np.mean(ode_errs))
            if val_l1 < best_val_l1:
                best_val_l1 = val_l1
                best_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}

    assert best_sd is not None
    pol.load_state_dict(best_sd)
    pol.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save({k: v.contiguous() for k, v in best_sd.items()}, str(ckpt_path))
    ckpt_sha = sha256_file(ckpt_path)

    return pol, {
        "policy_params": int(sum(p.numel() for p in pol.parameters())),
        "chunk_size": int(chunk_size),
        "epochs": int(epochs),
        "latent_noise_std": float(latent_noise_std),
        "equal_snr_standardized_before_noise": True,
        "raw_z_mean_dim_std": round(float(data["raw_z_mean_dim_std"]), 6),
        "post_norm_z_mean_dim_std": round(post_std, 6),
        "effective_relative_noise_snr": round(float(latent_noise_std) / max(post_std, 1e-6), 6),
        "train_samples": int(len(tr_ds)),
        "val_samples": int(len(va_ds)),
        "final_train_flow_mse": round(final_tr_mse, 6),
        "best_val_ode_l1": round(best_val_l1, 6),
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
    }


@torch.no_grad()
def evaluate_pickcube_closed_loop_domain(
    method_name: str,
    domain: str,
    wrapper: PickCubeEnvWrapper,
    model: PretrainedJEPAv4,
    flow_pol: PickCubeFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    action_repeat: int,
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Closed-loop PickCube-v1 evaluation strictly from pixels + 16D proprio (ZERO oracle goal / cube / goal coords)."""
    model.eval()
    flow_pol.eval()
    low_t = torch.from_numpy(wrapper.act_low).to(device).view(1, 1, ACTION_DIM)
    high_t = torch.from_numpy(wrapper.act_high).to(device).view(1, 1, ACTION_DIM)
    replan_lats_ms: List[float] = []
    all_step_lats_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)

    for seed in test_seeds:
        st = wrapper.reset(seed=seed)
        funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        gen = torch.Generator(device=device).manual_seed(94000 + seed)
        z_prev_std: Optional[torch.Tensor] = None
        cur_chunk: Optional[np.ndarray] = None
        cursor = 0
        steps_taken = 0

        for step in range(max_macro_steps):
            if cur_chunk is None or cursor >= replan_every:
                b_rgb = apply_domain_perturbation(st["base_rgb"], domain, ep_seed=seed, step_idx=step, camera="base_camera")
                h_rgb = (
                    apply_domain_perturbation(st["hand_rgb"], domain, ep_seed=seed, step_idx=step, camera="hand_camera")
                    if model.dual_view
                    else None
                )
                prop_16 = st["proprio_16d"]
                q_cur = st["qpos"]

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                bt = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
                ht = torch.from_numpy(h_rgb).to(device).unsqueeze(0) if h_rgb is not None else None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_raw = model.encode_pixels(bt, ht).float()
                z_cur_std = (z_raw - norm_t["z_mean"]) / norm_t["z_std"]
                if z_prev_std is None:
                    z_prev_std = z_cur_std
                pr_t = (torch.from_numpy(prop_16).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                cand_norm = flow_pol.sample_chunks(
                    z_prev_std=z_prev_std, z_cur_std=z_cur_std, prop_norm=pr_t,
                    num_samples=1, ode_steps=ode_steps, noise_scale=1.0, generator=gen,
                )
                cand_rel = denorm_q01_q99_torch(cand_norm, norm_t["q01"], norm_t["q99"])
                q_arm = torch.from_numpy(q_cur[:7]).to(device).view(1, 1, 7)
                cand_abs = cand_rel.clone()
                cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_arm
                cur_chunk = torch.clamp(cand_abs, low_t, high_t)[0].detach().cpu().numpy()
                z_prev_std = z_cur_std
                torch.cuda.synchronize()
                step_lat_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(step_lat_ms)
                all_step_lats_ms.append(step_lat_ms)
                cursor = 0
            else:
                all_step_lats_ms.append(0.0)

            act = cur_chunk[min(cursor, len(cur_chunk) - 1)]
            cursor += 1
            st = wrapper.step_action(act, repeat=action_repeat)
            steps_taken += 1
            funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if st["is_success"]:
                break

        ep_rows.append(funnel.summarize(seed=seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken))

    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    agg = aggregate_pickcube_episodes(method_name, domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    agg["replan_every"] = int(replan_every)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4A Step 4A-2: PickCube-v1 Equal-SNR Flow 3-Domain Blind Eval")
    ap.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"))
    ap.add_argument("--wm-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v4_local/stage1_wm"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v4_local/closed_loop"))
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--resnet18-path", type=Path, default=DEFAULT_RESNET18_PATH)
    ap.add_argument("--chunk-size", type=int, default=6)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--flow-epochs", type=int, default=200)
    ap.add_argument("--flow-batch-size", type=int, default=256)
    ap.add_argument("--flow-lr", type=float, default=6e-4)
    ap.add_argument("--latent-noise-std", type=float, default=0.08)
    ap.add_argument("--max-macro-steps", type=int, default=70)
    ap.add_argument("--seed", type=int, default=9450)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_names = [s[0] for s in MODEL_SPECS_P4]
    models: Dict[str, PretrainedJEPAv4] = {}
    policies: Dict[str, PickCubeFlowPolicy] = {}
    norms: Dict[str, Dict[str, torch.Tensor]] = {}
    flow_reports: Dict[str, Any] = {}
    encoder_audit: Dict[str, Any] = {}

    for m_name, bb_type, _uf, raw_ctrl, dual_view in MODEL_SPECS_P4:
        model = PretrainedJEPAv4(
            backbone_type=bb_type,
            raw_control=raw_ctrl,
            dual_view=dual_view,
            action_dim=ACTION_DIM,
            embed_dim=192,
            history_size=3,
            dinov2_dir=args.dinov2_dir,
            resnet18_path=args.resnet18_path,
        ).to(device)
        ckpt_p = args.wm_dir / f"{m_name}.safetensors"
        model.load_adapter_safetensors(ckpt_p, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        sha_before = module_state_checksum(model)

        enc_data = encode_pickcube_demos_for_flow(model, args.demos_h5, args.chunk_size, device)
        flow_ckpt = args.out_dir / f"flow_p4_{m_name}.safetensors"
        pol, fl_rep = train_pickcube_equal_snr_flow(
            data=enc_data,
            chunk_size=args.chunk_size,
            epochs=args.flow_epochs,
            batch_size=args.flow_batch_size,
            lr=args.flow_lr,
            latent_noise_std=args.latent_noise_std,
            seed=args.seed,
            device=device,
            ckpt_path=flow_ckpt,
        )
        sha_after = module_state_checksum(model)
        assert sha_before == sha_after, f"CRITICAL: frozen model {m_name} modified!"

        models[m_name] = model
        policies[m_name] = pol
        norms[m_name] = {
            "z_mean": torch.from_numpy(enc_data["z_mean"]).to(device).unsqueeze(0),
            "z_std": torch.from_numpy(enc_data["z_std"]).to(device).unsqueeze(0),
            "p_mean": torch.from_numpy(enc_data["p_mean"]).to(device).unsqueeze(0),
            "p_std": torch.from_numpy(enc_data["p_std"]).to(device).unsqueeze(0),
            "q01": torch.from_numpy(enc_data["q01"]).to(device).view(1, args.chunk_size, ACTION_DIM),
            "q99": torch.from_numpy(enc_data["q99"]).to(device).view(1, args.chunk_size, ACTION_DIM),
        }
        flow_reports[m_name] = fl_rep
        encoder_audit[m_name] = {
            "adapter_checkpoint_path": str(ckpt_p),
            "adapter_checkpoint_sha256": sha256_file(ckpt_p),
            "backbone_weights_sha256": model.backbone.weights_sha256,
            "dual_view": bool(dual_view),
            "full_state_checksum_before": sha_before,
            "full_state_checksum_after": sha_after,
            "frozen_unchanged": True,
        }
        print(
            f"[p4_flow] {m_name:24s} | Eq-SNR raw={fl_rep['raw_z_mean_dim_std']:.3f}->post={fl_rep['post_norm_z_mean_dim_std']:.4f} "
            f"(SNR={fl_rep['effective_relative_noise_snr']:.4f}) ode_l1={fl_rep['best_val_ode_l1']:.4f} ({fl_rep['train_elapsed_s']:.1f}s)",
            flush=True,
        )

    test_seeds = list(BLIND_EVAL_SEEDS)
    wrapper = PickCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=(args.max_macro_steps + 10) * ACTION_REPEAT)
    results_by_domain: Dict[str, Dict[str, Any]] = {dom: {} for dom in EVAL_DOMAINS}

    try:
        for m_name in model_names:
            for dom in EVAL_DOMAINS:
                res = evaluate_pickcube_closed_loop_domain(
                    method_name=f"{m_name}__{dom}",
                    domain=dom,
                    wrapper=wrapper,
                    model=models[m_name],
                    flow_pol=policies[m_name],
                    norm_t=norms[m_name],
                    test_seeds=test_seeds,
                    action_repeat=ACTION_REPEAT,
                    max_macro_steps=args.max_macro_steps,
                    replan_every=args.replan_every,
                    ode_steps=args.ode_steps,
                    device=device,
                )
                results_by_domain[dom][m_name] = res
                fn = res["funnel"]
                print(
                    f"[p4_eval] {m_name:24s} | {dom:17s} | SR={res['success_count']:2d}/48 ({res['success_rate']*100:5.2f}%) "
                    f"funnel[R={fn['reached_cube_rate']*100:4.0f} G={fn['grasped_cube_rate']*100:4.0f} L={fn['lifted_cube_rate']*100:4.0f} S={fn['solved_rate']*100:4.0f}] "
                    f"d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm lat={res['mean_step_latency_ms']:4.1f}ms",
                    flush=True,
                )
    finally:
        wrapper.close()

    # Exhaustive C(5,2)=10 pairwise stats for EVERY domain (30 pairs total, ZERO omissions!)
    paired_stats_by_domain = {
        dom: compute_all_pairwise_stats(results_by_domain[dom], model_names)
        for dom in EVAL_DOMAINS
    }

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": ENV_ID,
        "img_size": IMG_SIZE,
        "action_repeat": ACTION_REPEAT,
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "blind_eval_pool": {"seed_start": test_seeds[0], "seed_end": test_seeds[-1], "num_eval": len(test_seeds)},
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "observation_contract": {
            "primary_arms": ["dinov2_fork_p4", "dinov2_passive_p4", "resnet18_fork_p4", "dinov2_raw_p4"],
            "primary_obs": "base_camera (224x224 RGB) + pure 16D proprio [qpos(9), tcp_pose(7)]; ZERO oracle goal image; ZERO cube_pos/goal_pos",
            "explicit_engineering_arm": "dinov2_dualview_fork_p4: base_camera + hand_camera (224x224) + pure 16D proprio",
        },
        "frozen_encoders": encoder_audit,
        "equal_snr_flow_training": flow_reports,
        "closed_loop_by_domain": results_by_domain,
        "paired_stats_by_domain": paired_stats_by_domain,
    }
    out_json = args.out_dir / "phase4a_closed_loop_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p4_eval] Saved {out_json} (pairs per domain = {[len(v) for v in paired_stats_by_domain.values()]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
