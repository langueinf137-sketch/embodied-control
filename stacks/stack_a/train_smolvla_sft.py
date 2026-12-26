#!/usr/bin/env python3
"""Stage A: Fine-tune pretrained Apache-2.0 `lerobot/smolvla_base` (450M) with PEFT LoRA on limited demos.

Runs on GPU 1 inside `emb-policy-a:vla-cu124`:
- Reads ONLY `--train-episodes` (default 36) clean expert demonstrations from the G1-0 LeRobot v3.0 dataset
  (strictly commercial-safe PickCube-v1, q01/q99 normalization from meta/stats.json).
- Fine-tunes PEFT LoRA (r=16, alpha=32) + robot I/O projections (~10.28M trainable params = 2.23% of 460.3M).
- Evaluates validation active-action flow-matching loss on disjoint validation episodes.
- Saves verified compact safetensors bundle (`lora_adapter.safetensors` + SHA-256) to `--out-dir`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from torch.utils.data import DataLoader, Dataset

from contract import QuantileNormalizer, assert_commercial_safe_task, save_json
from smolvla_wrapper import (
    DEFAULT_SMOLVLA_DIR,
    DEFAULT_SMOLVLM2_CFG_DIR,
    SmolVLALoRABundleConfig,
    build_smolvla_lora,
    compute_active_flow_matching_loss,
    save_smolvla_bundle,
)
from train_policy import load_lerobot_v3_arrays


class SmolVLAChunkDataset(Dataset):
    """Action-chunk dataset feeding [0,1] RGB frames + q01/q99 state/action chunks to SmolVLA."""

    def __init__(
        self,
        states_norm: np.ndarray,
        actions_norm: np.ndarray,
        episode_indices: np.ndarray,
        cam_frames: Dict[str, np.ndarray],
        camera_names: Sequence[str],
        selected_episodes: Sequence[int],
        chunk_size: int,
        visual_aug: bool = False,
    ):
        self.states_norm = states_norm
        self.actions_norm = actions_norm
        self.cam_frames = cam_frames
        self.camera_names = list(camera_names)
        self.chunk_size = int(chunk_size)
        self.visual_aug = bool(visual_aug)

        self.samples: List[Tuple[int, int]] = []
        ep_set = set(int(e) for e in selected_episodes)
        for ep in np.unique(episode_indices):
            if int(ep) not in ep_set:
                continue
            idxs = np.where(episode_indices == ep)[0]
            ep_start = int(idxs[0])
            ep_end = int(idxs[-1]) + 1
            for g in range(ep_start, ep_end):
                self.samples.append((g, ep_end))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        g_idx, ep_end = self.samples[idx]
        state = torch.from_numpy(self.states_norm[g_idx].copy())

        end_slice = min(g_idx + self.chunk_size, ep_end)
        chunk = self.actions_norm[g_idx:end_slice]
        valid_len = chunk.shape[0]
        if valid_len < self.chunk_size:
            pad = np.repeat(chunk[-1:], self.chunk_size - valid_len, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        is_pad = torch.zeros(self.chunk_size, dtype=torch.bool)
        if valid_len < self.chunk_size:
            is_pad[valid_len:] = True

        item: Dict[str, torch.Tensor] = {
            "observation.state": state,
            "action": torch.from_numpy(chunk.copy()),
            "actions_is_pad": is_pad,
        }
        for cam in self.camera_names:
            # SmolVLA prepare_images expects float32 in [0.0, 1.0] (internally maps to [-1, 1])
            im = torch.from_numpy(self.cam_frames[cam][g_idx]).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
            if self.visual_aug:
                # Realistic color/lighting/noise augmentation matching standard visuomotor SFT practice (P1-10 fix)
                contrast = 0.82 + 0.36 * torch.rand(1).item()
                brightness = 0.78 + 0.44 * torch.rand(1).item()
                tint = (0.90 + 0.20 * torch.rand(3, 1, 1))
                im = ((im - 0.5) * contrast + 0.5) * brightness * tint
                noise_std = (5.0 / 255.0) * torch.rand(1).item()
                if noise_std > 0.0:
                    im = im + torch.randn_like(im) * noise_std
                im = im.clamp(0.0, 1.0)
            item[f"observation.images.{cam}"] = im
        return item


@torch.no_grad()
def evaluate_val_loss(
    policy,
    val_loader: DataLoader,
    lang_ids_1: torch.Tensor,
    lang_mask_1: torch.Tensor,
    action_dim: int,
    device: torch.device,
) -> float:
    policy.eval()
    total = 0.0
    count = 0
    for batch in val_loader:
        bsz = batch["observation.state"].shape[0]
        gpu_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        gpu_batch["observation.language.tokens"] = lang_ids_1.expand(bsz, -1)
        gpu_batch["observation.language.attention_mask"] = lang_mask_1.expand(bsz, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            losses = compute_active_flow_matching_loss(policy, gpu_batch, action_dim=action_dim)
        total += float(losses.sum().item())
        count += bsz
    return total / max(1, count)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage A: Pretrained SmolVLA-450M PEFT LoRA SFT Baseline")
    parser.add_argument("--dataset-dir", default="/scratch/embodied/datasets/stack_a_pickcube_v1")
    parser.add_argument("--out-dir", default="/scratch/embodied/runs/stack_a/phase2_sft_ckpt")
    parser.add_argument("--base-dir", default=DEFAULT_SMOLVLA_DIR)
    parser.add_argument("--vlm-cfg-dir", default=DEFAULT_SMOLVLM2_CFG_DIR)
    parser.add_argument("--task-id", default="PickCube-v1")
    parser.add_argument("--train-episodes", type=int, default=36, help="Limited demos for non-saturated SFT baseline")
    parser.add_argument("--val-episodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=420)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-lora", type=float, default=3e-4)
    parser.add_argument("--lr-proj", type=float, default=7e-4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--num-flow-steps", type=int, default=5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--visual-aug", action="store_true", default=True, help="Apply color/brightness/noise aug during SFT")
    parser.add_argument("--no-visual-aug", dest="visual_aug", action="store_false")
    parser.add_argument("--init-lora-dir", default="", help="Optional Stage A checkpoint dir to continue Pure-SFT (Stage A+ control)")
    parser.add_argument("--stage-name", default="stage_a_smolvla_lora_sft")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    license_info = assert_commercial_safe_task(args.task_id, [args.dataset_dir, args.out_dir])
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU 1 required for SmolVLA LoRA SFT!")

    dataset_dir = Path(args.dataset_dir)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    camera_names = sorted(
        k.replace("observation.images.", "")
        for k in info["features"].keys()
        if k.startswith("observation.images.")
    )

    states, actions, episode_indices, cam_frames, stats, joint_contract = load_lerobot_v3_arrays(
        dataset_dir, camera_names
    )
    normalizer = QuantileNormalizer(stats)
    states_norm = normalizer.normalize("observation.state", states, clip=2.5)
    actions_norm = normalizer.normalize("action", actions, clip=1.5)

    unique_eps = [int(e) for e in np.unique(episode_indices)]
    train_eps = unique_eps[: args.train_episodes]
    val_eps = unique_eps[-args.val_episodes :]
    assert set(train_eps).isdisjoint(set(val_eps)), "Train and val episodes must be disjoint!"

    image_size = int(next(iter(cam_frames.values())).shape[1])
    cfg = SmolVLALoRABundleConfig(
        base_local_dir=args.base_dir,
        vlm_cfg_dir=args.vlm_cfg_dir,
        camera_names=tuple(camera_names),
        image_size=image_size,
        resize_size=256,
        state_dim=int(states.shape[1]),
        action_dim=int(actions.shape[1]),
        chunk_size=args.chunk_size,
        num_flow_steps=args.num_flow_steps,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        enable_rl_head=False,
        task_id=args.task_id,
        control_mode=joint_contract.control_mode,
    )

    policy, tokenizer, base_meta = build_smolvla_lora(cfg)
    if args.init_lora_dir:
        init_lora_path = Path(args.init_lora_dir) / "lora_adapter.safetensors"
        init_sd = safetensors_load(str(init_lora_path), device="cpu")
        _m, unexp = policy.load_state_dict(init_sd, strict=False)
        if unexp:
            raise RuntimeError(f"Unexpected keys loading --init-lora-dir {init_lora_path}: {unexp[:5]}")
        print(f"[smolvla_sft] Initialized LoRA from {init_lora_path} (stage={args.stage_name})", flush=True)
    policy = policy.to(device)

    enc = tokenizer(
        [license_info["default_prompt"]],
        padding="max_length",
        max_length=48,
        truncation=True,
        return_tensors="pt",
    )
    lang_ids_1 = enc["input_ids"].to(device)
    lang_mask_1 = enc["attention_mask"].to(device).bool()

    train_ds = SmolVLAChunkDataset(
        states_norm, actions_norm, episode_indices, cam_frames, camera_names, train_eps, args.chunk_size, visual_aug=args.visual_aug
    )
    val_ds = SmolVLAChunkDataset(
        states_norm, actions_norm, episode_indices, cam_frames, camera_names, val_eps, args.chunk_size, visual_aug=False
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Separate parameter groups: faster adaptation on new 19D->proj / 8D->proj heads, steady LR on VLM+Expert LoRA
    proj_params, lora_params = [], []
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp")):
            proj_params.append(p)
        else:
            lora_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 1e-4},
            {"params": proj_params, "lr": args.lr_proj, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.95),
    )

    warmup_steps = min(40, max(10, args.steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    step_weights = torch.linspace(1.4, 0.7, args.chunk_size, device=device).view(1, args.chunk_size, 1)
    dim_weights = torch.ones((1, 1, cfg.action_dim), device=device)
    dim_weights[0, 0, -1] = 1.6  # crisp gripper transitions

    print(
        f"[smolvla_sft] Starting Stage A LoRA SFT | base={cfg.base_repo}@{cfg.base_revision[:10]} "
        f"total={base_meta['total_params']:,} trainable={base_meta['trainable_lora_params']:,} "
        f"({base_meta['trainable_pct']}%) | train_eps={len(train_eps)} ({len(train_ds)} samples) "
        f"val_eps={len(val_eps)} ({len(val_ds)} samples) | steps={args.steps} bsz={args.batch_size}",
        flush=True,
    )

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    init_val = evaluate_val_loss(policy, val_loader, lang_ids_1, lang_mask_1, cfg.action_dim, device)
    best_val = init_val
    best_lora_sd = None
    history: List[Dict[str, float]] = [{"step": 0, "train_loss": round(init_val, 5), "val_loss": round(init_val, 5)}]
    print(f"[smolvla_sft] step 000/{args.steps} | init_val_loss={init_val:.5f}", flush=True)

    trainable_name_set = {n for n, p in policy.named_parameters() if p.requires_grad}
    data_iter = iter(train_loader)
    running_loss = 0.0
    running_n = 0

    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        policy.train()
        bsz = batch["observation.state"].shape[0]
        gpu_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        gpu_batch["observation.language.tokens"] = lang_ids_1.expand(bsz, -1)
        gpu_batch["observation.language.attention_mask"] = lang_mask_1.expand(bsz, -1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            per_sample = compute_active_flow_matching_loss(
                policy,
                gpu_batch,
                action_dim=cfg.action_dim,
                step_weights=step_weights,
                dim_weights=dim_weights,
            )
            loss = per_sample.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], max_norm=2.0
        )
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        running_n += 1

        if step % 35 == 0 or step == args.steps:
            avg_tr = running_loss / max(1, running_n)
            running_loss = 0.0
            running_n = 0
            val_loss = evaluate_val_loss(policy, val_loader, lang_ids_1, lang_mask_1, cfg.action_dim, device)
            lr_now = scheduler.get_last_lr()[0]
            history.append(
                {"step": step, "train_loss": round(avg_tr, 5), "val_loss": round(val_loss, 5), "lr": lr_now}
            )
            if val_loss < best_val:
                best_val = val_loss
                best_lora_sd = {
                    k: v.detach().cpu().clone()
                    for k, v in policy.state_dict().items()
                    if k in trainable_name_set
                }
            print(
                f"[smolvla_sft] step {step:03d}/{args.steps} | train_loss={avg_tr:.5f} | "
                f"val_loss={val_loss:.5f} | best_val={best_val:.5f} | lr={lr_now:.2e} | "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    if best_lora_sd is not None:
        policy.load_state_dict(best_lora_sd, strict=False)

    elapsed_s = time.time() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    summary = {
        "stage": args.stage_name,
        "task_id": args.task_id,
        "dataset_dir": str(dataset_dir),
        "init_lora_dir": args.init_lora_dir or None,
        "visual_aug": bool(args.visual_aug),
        "observation_inputs": cfg.observation_inputs,
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "initial_val_loss": round(init_val, 5),
        "final_train_loss": history[-1]["train_loss"],
        "best_val_loss": round(best_val, 5),
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "gpu_name": torch.cuda.get_device_name(0),
        **base_meta,
    }
    saved = save_smolvla_bundle(
        args.out_dir, cfg, policy, stats, joint_contract, rl_head=None, extra_meta=summary
    )
    save_json(Path(args.out_dir) / "sft_train_metrics.json", {"summary": summary, "history": history, **saved})
    print(
        f"[smolvla_sft] DONE in {elapsed_s:.1f}s | init_val={init_val:.5f} -> best_val={best_val:.5f} | "
        f"peak_vram={peak_vram_mib:.1f} MiB | lora_sha256={saved['lora_sha256'][:16]}...",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
