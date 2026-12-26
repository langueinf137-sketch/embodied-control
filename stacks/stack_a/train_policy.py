#!/usr/bin/env python3
"""Train a real Visuomotor Action-Chunking Transformer (ACT) on GPU 1 from the G1-0 LeRobot v3.0 dataset.

Reads strictly from the exported LeRobot v3.0 Parquet + MP4 dataset + q01/q99 meta/stats.json +
meta/joint_contract.json, trains on CUDA (GPU 1), and exports a verified safetensors policy bundle.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from contract import JointContract, QuantileNormalizer, assert_commercial_safe_task, save_json
from neural_policy import PolicyConfig, VisuomotorACTPolicy, save_policy_bundle


def decode_mp4_frames(video_path: Path) -> np.ndarray:
    """Decode all RGB uint8 frames from an MP4 file using PyAV."""
    frames: List[np.ndarray] = []
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    return np.stack(frames, axis=0)


def load_lerobot_v3_arrays(
    dataset_dir: Path,
    camera_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray], Dict[str, object], JointContract]:
    """Load all rows from LeRobot v3.0 Parquet files + MP4 camera streams into contiguous arrays."""
    meta_dir = dataset_dir / "meta"
    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((meta_dir / "stats.json").read_text(encoding="utf-8"))
    joint_contract = JointContract.from_dict(
        json.loads((meta_dir / "joint_contract.json").read_text(encoding="utf-8"))
    )

    parquet_files = sorted((dataset_dir / "data").glob("chunk-*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {dataset_dir / 'data'}")

    tables = [pq.read_table(str(p)) for p in parquet_files]
    states_list, actions_list, ep_idx_list = [], [], []
    for t in tables:
        states_list.append(np.asarray(t["observation.state"].to_pylist(), dtype=np.float32))
        actions_list.append(np.asarray(t["action"].to_pylist(), dtype=np.float32))
        ep_idx_list.append(np.asarray(t["episode_index"].to_pylist(), dtype=np.int64))

    states = np.concatenate(states_list, axis=0)
    actions = np.concatenate(actions_list, axis=0)
    episode_indices = np.concatenate(ep_idx_list, axis=0)

    cam_frames: Dict[str, np.ndarray] = {}
    for cam in camera_names:
        vid_key = f"observation.images.{cam}"
        vid_files = sorted((dataset_dir / "videos" / vid_key).glob("chunk-*/*.mp4"))
        if not vid_files:
            raise FileNotFoundError(f"No MP4 files found for camera '{cam}' under {dataset_dir / 'videos' / vid_key}")
        decoded = [decode_mp4_frames(vp) for vp in vid_files]
        all_cam = np.concatenate(decoded, axis=0)
        if all_cam.shape[0] != states.shape[0]:
            raise RuntimeError(
                f"Frame count mismatch for {cam}: video={all_cam.shape[0]} vs parquet={states.shape[0]}"
            )
        cam_frames[cam] = all_cam

    print(
        f"[train_policy] Loaded LeRobot v3.0 dataset from {dataset_dir}: "
        f"frames={states.shape[0]}, episodes={len(np.unique(episode_indices))}, "
        f"state_dim={states.shape[1]}, action_dim={actions.shape[1]}, "
        f"cameras={ {k: list(v.shape) for k, v in cam_frames.items()} }",
        flush=True,
    )
    return states, actions, episode_indices, cam_frames, stats, joint_contract


class ActionChunkDataset(Dataset):
    """In-memory action-chunk dataset over LeRobot v3.0 episodes with q01/q99 normalization."""

    def __init__(
        self,
        states_norm: np.ndarray,
        actions_norm: np.ndarray,
        episode_indices: np.ndarray,
        cam_frames: Dict[str, np.ndarray],
        camera_names: Sequence[str],
        selected_episodes: Sequence[int],
        chunk_size: int,
        augment: bool = False,
    ):
        self.states_norm = states_norm
        self.actions_norm = actions_norm
        self.cam_frames = cam_frames
        self.camera_names = list(camera_names)
        self.chunk_size = chunk_size
        self.augment = augment

        self.samples: List[Tuple[int, int]] = []  # (global_idx, ep_end_idx_exclusive)
        ep_set = set(int(e) for e in selected_episodes)
        unique_eps = np.unique(episode_indices)
        for ep in unique_eps:
            if int(ep) not in ep_set:
                continue
            idxs = np.where(episode_indices == ep)[0]
            ep_start = int(idxs[0])
            ep_end = int(idxs[-1]) + 1
            for g in range(ep_start, ep_end):
                self.samples.append((g, ep_end))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        g_idx, ep_end = self.samples[idx]
        state = torch.from_numpy(self.states_norm[g_idx].copy())
        if self.augment:
            state = state + torch.randn_like(state) * 0.005

        end_slice = min(g_idx + self.chunk_size, ep_end)
        chunk = self.actions_norm[g_idx:end_slice]
        valid_len = chunk.shape[0]
        if valid_len < self.chunk_size:
            pad = np.repeat(chunk[-1:], self.chunk_size - valid_len, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        action_chunk = torch.from_numpy(chunk.copy())
        is_pad = torch.zeros(self.chunk_size, dtype=torch.bool)
        if valid_len < self.chunk_size:
            is_pad[valid_len:] = True

        imgs: Dict[str, torch.Tensor] = {}
        for cam in self.camera_names:
            im = torch.from_numpy(self.cam_frames[cam][g_idx]).permute(2, 0, 1).to(dtype=torch.float32) / 127.5 - 1.0
            if self.augment:
                # Subtle brightness/contrast jitter while preserving spatial coordinates
                scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.12
                bias = (torch.rand(1).item() - 0.5) * 0.08
                im = (im * scale + bias).clamp(-1.0, 1.0)
            imgs[cam] = im

        return imgs, state, action_chunk, is_pad


def evaluate_val(model: VisuomotorACTPolicy, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for imgs, state, action_chunk, is_pad in loader:
            imgs = {k: v.to(device, non_blocking=True) for k, v in imgs.items()}
            state = state.to(device, non_blocking=True)
            action_chunk = action_chunk.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(imgs, state)
                loss = F.l1_loss(pred, action_chunk, reduction="mean")
            bsz = state.shape[0]
            total_loss += float(loss.item()) * bsz
            total_count += bsz
    return total_loss / max(1, total_count)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stack A Visuomotor ACT Neural Policy on GPU 1")
    parser.add_argument("--dataset-dir", required=True, help="LeRobot v3.0 dataset directory from G1-0")
    parser.add_argument("--out-dir", required=True, help="Output directory for safetensors policy bundle")
    parser.add_argument("--task-id", default="PickCube-v1")
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert_commercial_safe_task(args.task_id, [args.dataset_dir, args.out_dir])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for training emb-policy-a!")

    dataset_dir = Path(args.dataset_dir)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    camera_names = [
        k.replace("observation.images.", "")
        for k in info["features"].keys()
        if k.startswith("observation.images.")
    ]
    if not camera_names:
        raise RuntimeError("No camera features found in dataset info.json")

    states, actions, episode_indices, cam_frames, stats, joint_contract = load_lerobot_v3_arrays(
        dataset_dir, camera_names
    )
    normalizer = QuantileNormalizer(stats)
    states_norm = normalizer.normalize("observation.state", states, clip=2.5)
    actions_norm = normalizer.normalize("action", actions, clip=1.5)

    unique_eps = [int(e) for e in np.unique(episode_indices)]
    n_val = max(2, int(round(len(unique_eps) * 0.1)))
    val_eps = unique_eps[-n_val:]
    train_eps = unique_eps[:-n_val] if len(unique_eps) > n_val else unique_eps

    image_size = int(next(iter(cam_frames.values())).shape[1])
    cfg = PolicyConfig(
        camera_names=tuple(camera_names),
        image_size=image_size,
        state_dim=int(states.shape[1]),
        action_dim=int(actions.shape[1]),
        chunk_size=args.chunk_size,
        d_model=args.d_model,
        task_id=args.task_id,
        control_mode=joint_contract.control_mode,
        normalization="q01_q99",
        license_tier="commercial_safe",
    )

    train_ds = ActionChunkDataset(
        states_norm, actions_norm, episode_indices, cam_frames, camera_names, train_eps, args.chunk_size, augment=True
    )
    val_ds = ActionChunkDataset(
        states_norm, actions_norm, episode_indices, cam_frames, camera_names, val_eps, args.chunk_size, augment=False
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = VisuomotorACTPolicy(cfg).to(device)
    n_params = model.count_parameters()
    print(
        f"[train_policy] Model={cfg.arch} params={n_params:,} device={torch.cuda.get_device_name(0)} "
        f"(host GPU {os.environ.get('GPU_EXEC_HOST_INDICES', 'unknown')}) "
        f"train_samples={len(train_ds)} ({len(train_eps)} eps) val_samples={len(val_ds)} ({len(val_eps)} eps)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = min(200, max(20, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Slightly higher temporal weight on early steps of the chunk and gripper channel
    step_weights = torch.linspace(1.5, 0.7, args.chunk_size, device=device).view(1, args.chunk_size, 1)
    dim_weights = torch.ones((1, 1, cfg.action_dim), device=device)
    dim_weights[0, 0, -1] = 1.5  # gripper precision

    best_val = float("inf")
    best_state = None
    history: List[Dict[str, float]] = []
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_count = 0
        for imgs, state, action_chunk, is_pad in train_loader:
            imgs = {k: v.to(device, non_blocking=True) for k, v in imgs.items()}
            state = state.to(device, non_blocking=True)
            action_chunk = action_chunk.to(device, non_blocking=True)
            is_pad = is_pad.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(imgs, state)
                l1 = torch.abs(pred - action_chunk) * step_weights * dim_weights
                valid_mask = (~is_pad).unsqueeze(-1).to(l1.dtype) * 0.8 + 0.2
                loss = (l1 * valid_mask).mean() + 0.25 * F.smooth_l1_loss(pred, action_chunk, beta=0.05)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bsz = state.shape[0]
            ep_loss += float(loss.item()) * bsz
            ep_count += bsz

        train_loss = ep_loss / max(1, ep_count)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            val_l1 = evaluate_val(model, val_loader, device)
            lr_now = scheduler.get_last_lr()[0]
            history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_l1": round(val_l1, 5), "lr": lr_now})
            if val_l1 < best_val:
                best_val = val_l1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[train_policy] epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.5f} | "
                f"val_l1={val_l1:.5f} | best_val={best_val:.5f} | lr={lr_now:.2e} | elapsed={time.time() - t_start:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed_s = time.time() - t_start
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    train_meta = {
        "task_id": args.task_id,
        "dataset_dir": str(dataset_dir),
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "initial_train_loss": history[0]["train_loss"] if history else None,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "initial_val_l1": history[0]["val_l1"] if history else None,
        "best_val_l1": round(best_val, 5),
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "gpu_name": torch.cuda.get_device_name(0),
        "license_tier": "commercial_safe",
    }
    saved = save_policy_bundle(args.out_dir, model, stats, joint_contract, train_meta=train_meta)
    save_json(Path(args.out_dir) / "train_metrics.json", {"summary": train_meta, "history": history, **saved})
    print(
        f"[train_policy] DONE in {elapsed_s:.1f}s | best_val_l1={best_val:.5f} | "
        f"peak_vram={peak_vram_mib:.1f} MiB | weights={saved['weights_path']} "
        f"(sha256={saved['weights_sha256'][:16]}...)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
