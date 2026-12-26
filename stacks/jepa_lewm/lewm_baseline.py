#!/usr/bin/env python3
"""Phase 1 P0 Side Track: LeWorldModel (lucas-maes/le-wm) Pure-Software Smoke Baseline.

Runs on a single RTX 4090 (<12 GB VRAM) inside emb-jepa-lewm:cu124:
1. Collects pure-software MuJoCo Reacher-v5 visual trajectories (EGL RGB) -> HDF5 dataset.
2. Trains unmodified upstream lucas-maes/le-wm JEPA + SIGReg end-to-end from raw pixels
   (no pretrained encoder, no EMA teacher, no stop-gradient; pure 2-term loss: pred MSE + 0.09*SIGReg).
3. Tracks loss convergence, latent isotropy/anti-collapse metrics (effective rank, per-dim std,
   off-diag correlation, pairwise cosine, SIGReg statistic), physical state linear probe R^2,
   peak VRAM (<12 GB hard assertion), and throughput.
4. Benchmarks upstream JEPA.get_cost + CEM-MPC visual planning latency & goal-distance improvement.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import h5py
import numpy as np
import torch
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, Dataset

from lewm_model import (
    build_lewm_model,
    calibrate_bn_sequence,
    compute_latent_health_metrics,
    get_lewm_git_sha,
    normalize_rgb_batch,
    ridge_probe_r2,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_reacher_env(img_size: int) -> gym.Env:
    """Create MuJoCo Reacher-v5 (MIT/Apache-2.0) with zoomed top-down EGL RGB rendering.

    Hides the episode-static decorative target dot (geom 'target') so the pixel world model
    cannot exploit a static-distractor shortcut and must encode genuine 2-link arm dynamics.
    """
    env = gym.make(
        "Reacher-v5",
        render_mode="rgb_array",
        width=img_size,
        height=img_size,
        default_camera_config={
            "elevation": -90.0,
            "azimuth": 90.0,
            "distance": 0.45,
            "lookat": [0.0, 0.0, 0.0],
        },
        max_episode_steps=500,
    )
    env.reset(seed=0)
    # Hide static decorative target geom (visual planning uses goal images, not a static red dot)
    model = env.unwrapped.model
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if name == "target":
            model.geom_rgba[gid, 3] = 0.0
    return env


def extract_physical_state(env: gym.Env) -> np.ndarray:
    """Extract [cos(q0), sin(q0), cos(q1), sin(q1), tip_x, tip_y] ground-truth physical coordinates."""
    qpos = env.unwrapped.data.qpos.copy()
    tip_pos = env.unwrapped.get_body_com("fingertip")[:2].copy()
    return np.array(
        [
            np.cos(qpos[0]),
            np.sin(qpos[0]),
            np.cos(qpos[1]),
            np.sin(qpos[1]),
            tip_pos[0],
            tip_pos[1],
        ],
        dtype=np.float32,
    )


def collect_reacher_dataset(
    h5_path: Path,
    num_episodes: int,
    steps_per_episode: int,
    action_repeat: int,
    img_size: int,
    seed: int,
) -> Dict[str, object]:
    """Collect smooth exploratory Reacher-v5 trajectories (EGL RGB + actions + physical states)."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    env = make_reacher_env(img_size)
    t0 = time.perf_counter()

    # Shapes: (E, S, H, W, 3) uint8, (E, S, 2) float32, (E, S, 6) float32
    pixels = np.empty((num_episodes, steps_per_episode, img_size, img_size, 3), dtype=np.uint8)
    actions = np.empty((num_episodes, steps_per_episode, 2), dtype=np.float32)
    phys_states = np.empty((num_episodes, steps_per_episode, 6), dtype=np.float32)

    for ep in range(num_episodes):
        env.reset(seed=int(seed + ep))
        # Diverse initial arm configuration so dataset spans full 2-link workspace
        qpos = env.unwrapped.data.qpos.copy()
        qvel = env.unwrapped.data.qvel.copy()
        qpos[0] = rng.uniform(-np.pi, np.pi)
        qpos[1] = rng.uniform(-np.pi, np.pi)
        qpos[2:4] = 0.0
        qvel[:2] = rng.uniform(-1.5, 1.5, size=2)
        qvel[2:4] = 0.0
        env.unwrapped.set_state(qpos, qvel)

        # Smooth correlated exploration (mix of OU process + sinusoidal sweeps + random bursts)
        mode = ep % 3
        ou_act = rng.uniform(-0.8, 0.8, size=2)
        freq = rng.uniform(0.15, 0.45, size=2)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=2)
        amp = rng.uniform(0.45, 1.0, size=2)

        for t in range(steps_per_episode):
            frame = env.render()
            pixels[ep, t] = frame
            phys_states[ep, t] = extract_physical_state(env)

            if mode == 0:
                ou_act = np.clip(0.75 * ou_act + rng.normal(0.0, 0.45, size=2), -1.0, 1.0)
                act = ou_act.copy()
            elif mode == 1:
                act = np.clip(amp * np.sin(freq * t + phase) + rng.normal(0.0, 0.15, size=2), -1.0, 1.0)
            else:
                act = rng.uniform(-1.0, 1.0, size=2)

            actions[ep, t] = act.astype(np.float32)
            for _ in range(action_repeat):
                env.step(act)

    env.close()
    elapsed = time.perf_counter() - t0

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("pixels", data=pixels, compression="lzf", chunks=(1, 8, img_size, img_size, 3))
        f.create_dataset("action", data=actions)
        f.create_dataset("phys_state", data=phys_states)
        f.attrs["env_id"] = "Reacher-v5"
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["action_repeat"] = action_repeat
        f.attrs["img_size"] = img_size
        f.attrs["seed"] = seed

    total_frames = num_episodes * steps_per_episode
    return {
        "h5_path": str(h5_path),
        "file_size_mib": round(h5_path.stat().st_size / (1024.0 ** 2), 2),
        "num_episodes": num_episodes,
        "steps_per_episode": steps_per_episode,
        "total_frames": total_frames,
        "action_repeat": action_repeat,
        "img_size": img_size,
        "collect_seconds": round(elapsed, 2),
        "render_fps": round(total_frames / max(elapsed, 1e-6), 1),
    }


class SequenceWindowDataset(Dataset):
    """In-memory sliding window dataset matching le-wm (T = history_size + num_preds)."""

    def __init__(
        self,
        pixels: np.ndarray,
        actions: np.ndarray,
        phys_states: np.ndarray,
        window_len: int,
    ):
        self.pixels = pixels  # (E, S, H, W, 3) uint8
        self.actions = actions  # (E, S, A) float32
        self.phys_states = phys_states  # (E, S, P) float32
        self.window_len = window_len
        self.num_ep, self.ep_len = pixels.shape[:2]
        self.windows_per_ep = self.ep_len - window_len + 1

    def __len__(self) -> int:
        return self.num_ep * self.windows_per_ep

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep = idx // self.windows_per_ep
        t0 = idx % self.windows_per_ep
        t1 = t0 + self.window_len
        return {
            "pixels": torch.from_numpy(self.pixels[ep, t0:t1]),
            "action": torch.from_numpy(self.actions[ep, t0:t1]),
            "phys_state": torch.from_numpy(self.phys_states[ep, t0:t1]),
        }


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    sigreg: torch.nn.Module,
    val_loader: DataLoader,
    history_size: int,
    sigreg_weight: float,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, torch.Tensor]:
    model.eval()
    pred_losses, sigreg_losses, total_losses = [], [], []
    all_emb, all_phys = [], []

    for batch in val_loader:
        pixels = normalize_rgb_batch(batch["pixels"].to(device, non_blocking=True))
        action = batch["action"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.encode({"pixels": pixels, "action": action})
            emb = out["emb"]
            act_emb = out["act_emb"]
            pred_emb = model.predict(emb[:, :history_size], act_emb[:, :history_size])
            tgt_emb = emb[:, 1 : 1 + history_size]
            pred_loss = (pred_emb.float() - tgt_emb.float()).pow(2).mean()
        sig_loss = sigreg(emb.float().transpose(0, 1))
        tot_loss = pred_loss + sigreg_weight * sig_loss

        pred_losses.append(float(pred_loss.item()))
        sigreg_losses.append(float(sig_loss.item()))
        total_losses.append(float(tot_loss.item()))

        all_emb.append(emb[:, -1].float().cpu())
        all_phys.append(batch["phys_state"][:, -1].numpy())

    z_all = torch.cat(all_emb, dim=0)
    y_all = np.concatenate(all_phys, axis=0)
    # Shuffle validation embeddings deterministically for i.i.d. marginal SIGReg & health evaluation
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(z_all.shape[0], generator=gen)
    health = compute_latent_health_metrics(z_all[perm], sigreg_module=sigreg, sigreg_batch_size=128)
    iid_sigreg = float(health.get("sigreg_epps_pulley_b128", np.mean(sigreg_losses)))
    metrics = {
        "val_pred_loss": round(float(np.mean(pred_losses)), 6),
        "val_sigreg_loss": round(iid_sigreg, 6),
        "val_total_loss": round(float(np.mean(pred_losses) + sigreg_weight * iid_sigreg), 6),
        **health,
    }
    return metrics, z_all.numpy(), y_all, z_all


@torch.no_grad()
def collect_train_embeddings_for_probe(
    model: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    max_samples: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    seen = 0
    for batch in train_loader:
        pixels = normalize_rgb_batch(batch["pixels"].to(device, non_blocking=True))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.encode({"pixels": pixels})
        zs.append(out["emb"][:, -1].float().cpu().numpy())
        ys.append(batch["phys_state"][:, -1].numpy())
        seen += zs[-1].shape[0]
        if seen >= max_samples:
            break
    return np.concatenate(zs, axis=0)[:max_samples], np.concatenate(ys, axis=0)[:max_samples]


@torch.no_grad()
def run_cem_planning_benchmark(
    model: torch.nn.Module,
    img_size: int,
    action_repeat: int,
    device: torch.device,
    num_trials: int = 12,
    horizon: int = 5,
    cem_samples: int = 128,
    cem_iters: int = 8,
    cem_topk: int = 16,
    seed: int = 9000,
) -> Dict[str, object]:
    """Benchmark upstream JEPA.get_cost() with visual CEM-MPC planning vs random actions in Reacher-v5."""
    model.eval()
    env = make_reacher_env(img_size)
    rng = np.random.default_rng(seed)

    cem_latencies_ms: List[float] = []
    init_dists: List[float] = []
    cem_final_dists: List[float] = []
    rand_final_dists: List[float] = []

    for trial in range(num_trials):
        # Generate a reachable goal by stepping from a reset state using a ground-truth action sequence
        env.reset(seed=int(seed + trial))
        qpos0 = env.unwrapped.data.qpos.copy()
        qvel0 = env.unwrapped.data.qvel.copy()
        qpos0[0] = rng.uniform(-2.0, 2.0)
        qpos0[1] = rng.uniform(-2.0, 2.0)
        qpos0[2:4] = 0.0
        qvel0[:] = 0.0
        env.unwrapped.set_state(qpos0, qvel0)
        start_tip = env.unwrapped.get_body_com("fingertip")[:2].copy()
        start_frame = env.render().copy()

        # Roll forward `horizon` steps with a smooth target torque to produce a reachable visual goal frame
        gt_acts = np.clip(
            np.repeat(rng.uniform(-0.9, 0.9, size=(1, 2)), horizon, axis=0)
            + rng.normal(0.0, 0.15, size=(horizon, 2)),
            -1.0,
            1.0,
        ).astype(np.float32)
        for h in range(horizon):
            for _ in range(action_repeat):
                env.step(gt_acts[h])
        goal_tip = env.unwrapped.get_body_com("fingertip")[:2].copy()
        goal_frame = env.render().copy()
        init_dist = float(np.linalg.norm(start_tip - goal_tip))
        init_dists.append(init_dist)

        # Prepare tensors for exact upstream JEPA.get_cost() call (B=1, S=cem_samples)
        # Note: jepa.py expects pixels: (1, S, H=1, C, H_img, W_img), goal: (1, S, 1, C, H_img, W_img),
        # action: dummy (1, S, 1, A), action_candidates: (1, S, T=horizon, A).
        px_cur = normalize_rgb_batch(torch.from_numpy(start_frame).to(device))[None, None, None]  # (1,1,1,3,H,W)
        px_goal = normalize_rgb_batch(torch.from_numpy(goal_frame).to(device))[None, None, None]

        # CEM optimization in latent space via unmodified upstream JEPA.get_cost()
        torch.cuda.synchronize()
        t_plan0 = time.perf_counter()
        mean = torch.zeros((1, 1, horizon, 2), device=device, dtype=torch.float32)
        std = torch.ones((1, 1, horizon, 2), device=device, dtype=torch.float32) * 0.65

        best_plan = None
        best_cost = float("inf")
        for _ in range(cem_iters):
            cand = (mean + std * torch.randn((1, cem_samples, horizon, 2), device=device)).clamp(-1.0, 1.0)
            info_dict = {
                "pixels": px_cur.expand(1, cem_samples, 1, 3, img_size, img_size),
                "goal": px_goal.expand(1, cem_samples, 1, 3, img_size, img_size),
                "action": cand[:, :, :1, :],
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                costs = model.get_cost(info_dict, cand).float()  # (1, cem_samples)
            topk_vals, topk_idx = torch.topk(costs[0], k=cem_topk, largest=False)
            elites = cand[0, topk_idx]  # (topk, horizon, 2)
            mean = elites.mean(dim=0, keepdim=True).unsqueeze(0)
            std = elites.std(dim=0, keepdim=True).unsqueeze(0).clamp(min=0.05)
            if float(topk_vals[0].item()) < best_cost:
                best_cost = float(topk_vals[0].item())
                best_plan = elites[0].detach().cpu().numpy()

        torch.cuda.synchronize()
        cem_latencies_ms.append((time.perf_counter() - t_plan0) * 1000.0)

        # Execute CEM plan from exact start state
        env.unwrapped.set_state(qpos0, qvel0)
        for h in range(horizon):
            for _ in range(action_repeat):
                env.step(best_plan[h])
        cem_tip = env.unwrapped.get_body_com("fingertip")[:2].copy()
        cem_final_dists.append(float(np.linalg.norm(cem_tip - goal_tip)))

        # Execute random plan from exact start state for baseline comparison
        env.unwrapped.set_state(qpos0, qvel0)
        rand_plan = rng.uniform(-1.0, 1.0, size=(horizon, 2)).astype(np.float32)
        for h in range(horizon):
            for _ in range(action_repeat):
                env.step(rand_plan[h])
        rand_tip = env.unwrapped.get_body_com("fingertip")[:2].copy()
        rand_final_dists.append(float(np.linalg.norm(rand_tip - goal_tip)))

    env.close()
    mean_init = float(np.mean(init_dists))
    mean_cem = float(np.mean(cem_final_dists))
    mean_rand = float(np.mean(rand_final_dists))
    return {
        "num_trials": num_trials,
        "horizon": horizon,
        "cem_samples": cem_samples,
        "cem_iters": cem_iters,
        "cem_topk": cem_topk,
        "avg_plan_ms": round(float(np.mean(cem_latencies_ms)), 2),
        "p95_plan_ms": round(float(np.percentile(cem_latencies_ms, 95)), 2),
        "mean_init_dist_m": round(mean_init, 5),
        "mean_cem_final_dist_m": round(mean_cem, 5),
        "mean_random_final_dist_m": round(mean_rand, 5),
        "cem_error_reduction_pct": round((1.0 - mean_cem / max(mean_init, 1e-8)) * 100.0, 2),
        "cem_beats_random_trials": int(sum(c < r for c, r in zip(cem_final_dists, rand_final_dists))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="LeWorldModel (lucas-maes/le-wm) Pure-Soft Smoke Baseline")
    parser.add_argument("--dataset-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_reacher_v5.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_lewm/lewm_baseline"))
    parser.add_argument("--num-episodes", type=int, default=160)
    parser.add_argument("--steps-per-episode", type=int, default=36)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sigreg-weight", type=float, default=0.09)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args()

    set_all_seeds(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[lewm_baseline] GPU={gpu_name} torch={torch.__version__} cuda={torch.version.cuda} lewm_sha={get_lewm_git_sha()}")

    if args.skip_collect and args.dataset_h5.exists():
        with h5py.File(args.dataset_h5, "r") as f:
            ep_count, ep_len = f["pixels"].shape[:2]
        collect_info = {
            "h5_path": str(args.dataset_h5),
            "reused": True,
            "num_episodes": int(ep_count),
            "steps_per_episode": int(ep_len),
            "total_frames": int(ep_count * ep_len),
            "file_size_mib": round(args.dataset_h5.stat().st_size / (1024.0 ** 2), 2),
        }
    else:
        print(f"[lewm_baseline] Collecting {args.num_episodes}x{args.steps_per_episode} Reacher-v5 EGL frames ({args.img_size}x{args.img_size})...")
        collect_info = collect_reacher_dataset(
            h5_path=args.dataset_h5,
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            action_repeat=args.action_repeat,
            img_size=args.img_size,
            seed=args.seed,
        )
    print(f"[lewm_baseline] Dataset ready: {json.dumps(collect_info)}")

    with h5py.File(args.dataset_h5, "r") as f:
        pixels = f["pixels"][:]
        actions = f["action"][:]
        phys_states = f["phys_state"][:]

    n_ep = pixels.shape[0]
    n_train_ep = int(n_ep * 0.85)
    window_len = args.history_size + 1

    train_ds = SequenceWindowDataset(pixels[:n_train_ep], actions[:n_train_ep], phys_states[:n_train_ep], window_len)
    val_ds = SequenceWindowDataset(pixels[n_train_ep:], actions[n_train_ep:], phys_states[n_train_ep:], window_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=2, pin_memory=True)

    model, sigreg, model_meta = build_lewm_model(
        action_dim=actions.shape[-1],
        img_size=args.img_size,
        patch_size=14,
        embed_dim=192,
        history_size=args.history_size,
    )
    model = model.to(device)
    sigreg = sigreg.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(10, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    torch.cuda.reset_peak_memory_stats(device)
    history: List[Dict[str, object]] = []
    t_train0 = time.perf_counter()
    global_step = 0
    total_windows_processed = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_pred, ep_sig, ep_tot = [], [], []
        t_ep0 = time.perf_counter()

        for batch in train_loader:
            px = normalize_rgb_batch(batch["pixels"].to(device, non_blocking=True))
            act = batch["action"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.encode({"pixels": px, "action": act})
                emb = out["emb"]
                act_emb = out["act_emb"]
                pred_emb = model.predict(emb[:, : args.history_size], act_emb[:, : args.history_size])
                tgt_emb = emb[:, 1 : 1 + args.history_size]
                pred_loss = (pred_emb.float() - tgt_emb.float()).pow(2).mean()
            sig_loss = sigreg(emb.float().transpose(0, 1))
            loss = pred_loss + args.sigreg_weight * sig_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_pred.append(float(pred_loss.item()))
            ep_sig.append(float(sig_loss.item()))
            ep_tot.append(float(loss.item()))
            global_step += 1
            total_windows_processed += px.size(0)

        ep_sec = time.perf_counter() - t_ep0
        row: Dict[str, object] = {
            "epoch": epoch,
            "step": global_step,
            "train_pred_loss": round(float(np.mean(ep_pred)), 6),
            "train_sigreg_loss": round(float(np.mean(ep_sig)), 6),
            "train_total_loss": round(float(np.mean(ep_tot)), 6),
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "epoch_sec": round(ep_sec, 2),
        }

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            calibrate_bn_sequence(model, train_loader, args.history_size, device)
            val_metrics, z_val_np, y_val_np, _ = evaluate_validation(
                model, sigreg, val_loader, args.history_size, args.sigreg_weight, device
            )
            row.update(val_metrics)
            print(
                f"[lewm_baseline] epoch={epoch:02d}/{args.epochs} "
                f"train_tot={row['train_total_loss']:.4f} (pred={row['train_pred_loss']:.4f}, sig={row['train_sigreg_loss']:.4f}) "
                f"val_tot={row['val_total_loss']:.4f} (pred={row['val_pred_loss']:.4f}, sig={row['val_sigreg_loss']:.4f}) "
                f"eff_rank={row['effective_rank']:.1f}/192 std={row['mean_dim_std']:.3f} ({ep_sec:.2f}s)"
            )
        else:
            print(
                f"[lewm_baseline] epoch={epoch:02d}/{args.epochs} "
                f"train_tot={row['train_total_loss']:.4f} (pred={row['train_pred_loss']:.4f}, sig={row['train_sigreg_loss']:.4f}) ({ep_sec:.2f}s)"
            )

        history.append(row)

    train_elapsed_s = time.perf_counter() - t_train0
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
    assert peak_reserved_mib < 12288.0, f"Peak VRAM {peak_reserved_mib:.1f} MiB exceeded 12 GB budget!"

    # Final exact BN calibration before probe, checkpoint save, and CEM-MPC planning
    calibrate_bn_sequence(model, train_loader, args.history_size, device)
    z_tr_np, y_tr_np = collect_train_embeddings_for_probe(model, train_loader, device)
    final_val, z_val_np, y_val_np, _ = evaluate_validation(
        model, sigreg, val_loader, args.history_size, args.sigreg_weight, device
    )
    probe_metrics = ridge_probe_r2(z_tr_np, y_tr_np, z_val_np, y_val_np, alpha=10.0)
    print(f"[lewm_baseline] Physical linear probe R^2={probe_metrics['r2_mean']:.4f} (per_dim={probe_metrics['r2_per_dim']})")

    # Save weights as safetensors (zero pickle risk)
    ckpt_path = args.out_dir / "lewm_reacher.safetensors"
    state_dict_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save(state_dict_cpu, str(ckpt_path))

    # CEM-MPC visual planning benchmark using exact upstream JEPA.get_cost()
    plan_metrics = run_cem_planning_benchmark(
        model=model,
        img_size=args.img_size,
        action_repeat=args.action_repeat,
        device=device,
    )
    print(f"[lewm_baseline] CEM-MPC planning: {json.dumps(plan_metrics)}")

    # Hard verification assertions (convergence + anti-collapse + VRAM)
    first_ep = history[0]
    last_ep = history[-1]
    assert last_ep["train_total_loss"] < first_ep["train_total_loss"], "Training total loss did not decrease!"
    assert last_ep["train_pred_loss"] < first_ep["train_pred_loss"], "Training pred loss did not decrease!"
    assert final_val["effective_rank"] >= 20.0, f"Latent collapse detected: effective_rank={final_val['effective_rank']}"
    assert final_val["min_dim_std"] > 0.2, f"Dead latent dimension detected: min_dim_std={final_val['min_dim_std']}"
    assert abs(final_val["mean_pairwise_cos"]) < 0.35, f"Latent anisotropy/collapse: cos={final_val['mean_pairwise_cos']}"
    assert probe_metrics["r2_mean"] >= 0.50, f"Encoder failed to capture physical arm state: R^2={probe_metrics['r2_mean']}"

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model": model_meta,
        "dataset": collect_info,
        "train_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "sigreg_weight": args.sigreg_weight,
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "total_steps": global_step,
            "seed": args.seed,
        },
        "performance": {
            "train_elapsed_s": round(train_elapsed_s, 2),
            "windows_per_sec": round(total_windows_processed / max(train_elapsed_s, 1e-6), 1),
            "steps_per_sec": round(global_step / max(train_elapsed_s, 1e-6), 2),
            "peak_alloc_mib": round(peak_alloc_mib, 2),
            "peak_reserved_mib": round(peak_reserved_mib, 2),
            "under_12gb_vram": peak_reserved_mib < 12288.0,
        },
        "convergence": {
            "epoch1_train_total_loss": first_ep["train_total_loss"],
            "final_train_total_loss": last_ep["train_total_loss"],
            "epoch1_train_pred_loss": first_ep["train_pred_loss"],
            "final_train_pred_loss": last_ep["train_pred_loss"],
            "epoch1_train_sigreg_loss": first_ep["train_sigreg_loss"],
            "final_train_sigreg_loss": last_ep["train_sigreg_loss"],
            "epoch1_val_total_loss": first_ep["val_total_loss"],
            "final_val_total_loss": final_val["val_total_loss"],
            "epoch1_val_pred_loss": first_ep["val_pred_loss"],
            "final_val_pred_loss": final_val["val_pred_loss"],
            "loss_reduction_ratio": round(
                float(first_ep["train_total_loss"]) / max(float(last_ep["train_total_loss"]), 1e-8), 2
            ),
        },
        "final_latent_health": final_val,
        "physical_probe": probe_metrics,
        "cem_planning": plan_metrics,
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }

    report_path = args.out_dir / "lewm_baseline_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[lewm_baseline] PASS: saved {report_path} (peak_reserved={peak_reserved_mib:.1f} MiB < 12288 MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
