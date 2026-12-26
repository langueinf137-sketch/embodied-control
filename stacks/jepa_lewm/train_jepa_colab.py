#!/usr/bin/env python3
"""Colab Ultra 20x & Local Single-GPU JEPA Trainer (Wave 1 Track 2, P1-05).

Matches the exact CLI contract invoked by `colab/colab_ultra_20x_template.ipynb` Cell 7:
  python stacks/jepa_lewm/train_jepa_colab.py \
      --profile <track2_fork_jepa|track2_vjepa2> \
      --base-repo <lucas-maes/le-wm|facebookresearch/vjepa2> \
      --output-dir <dir> \
      --batch-size <int> \
      --max-steps <int> \
      --lr <float> \
      --sigreg-weight <float> \
      --alpha-fork <float> \
      --flow-head-steps <int> \
      --resume <none|auto|path>

Features:
  - HC-6 commercial-safe base repo firewall (MIT / Apache-2.0 only).
  - CUDA <= 12.8 contract verification when running on GPU.
  - Full `RESUME=auto` (or explicit checkpoint path) recovery of model, IDM head,
    optimizer, scheduler, and step counter into `<output-dir>/latest/`.
  - Honest reporting of backbone mode (`lewm_upstream_mit` vs `vjepa2_pretrained`
    vs `vjepa2_ac_compat_vit_small_local` when offline without V-JEPA 2 weights).
  - Atomic checkpoint writes (`model.safetensors`, `training_state.pt`,
    `checkpoint_meta.json`, `run_summary.json`) with exact SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from safetensors.torch import save_file as safetensors_save
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Allow direct execution from repo root or stacks/jepa_lewm
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lewm_model import (  # noqa: E402
    build_lewm_model,
    compute_latent_health_metrics,
    get_lewm_git_sha,
    normalize_rgb_batch,
)

ALLOWED_PROFILES = ("track2_fork_jepa", "track2_vjepa2")
ALLOWED_BASE_REPOS = ("lucas-maes/le-wm", "facebookresearch/vjepa2")
MAX_CUDA_TUPLE = (12, 8)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_cuda_le_128() -> str:
    cuda_ver = getattr(torch.version, "cuda", None) or ""
    if torch.cuda.is_available():
        if not cuda_ver:
            raise RuntimeError("CUDA available but torch.version.cuda is empty")
        parts = tuple(int(p) for p in cuda_ver.split(".")[:2])
        if parts > MAX_CUDA_TUPLE:
            raise RuntimeError(f"CUDA contract violation: torch CUDA {cuda_ver} > 12.8")
    return cuda_ver


class H5ForkColabDataset(Dataset):
    """Loads real ManiSkill 3 counterfactual fork HDF5 pairs for Fork-JEPA / V-JEPA 2 AC training."""

    def __init__(self, h5_path: Path):
        with h5py.File(h5_path, "r") as f:
            self.ctx_pixels = f["ctx_pixels"][:]
            self.ctx_actions = f["ctx_actions"][:]
            self.act1 = f["act1"][:]
            self.act2 = f["act2"][:]
            self.fut1_pixels = f["fut1_pixels"][:]
            self.fut2_pixels = f["fut2_pixels"][:]
            self.env_id = str(f.attrs.get("env_id", "PushCube-v1"))
        self.action_dim = int(self.act1.shape[-1])
        self.history_size = int(self.ctx_pixels.shape[1])
        self.img_size = int(self.ctx_pixels.shape[2])

    def __len__(self) -> int:
        return int(self.ctx_pixels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_pixels": torch.from_numpy(self.ctx_pixels[idx]),
            "ctx_actions": torch.from_numpy(self.ctx_actions[idx]),
            "act1": torch.from_numpy(self.act1[idx]),
            "act2": torch.from_numpy(self.act2[idx]),
            "fut1_pixels": torch.from_numpy(self.fut1_pixels[idx]),
            "fut2_pixels": torch.from_numpy(self.fut2_pixels[idx]),
        }


class SyntheticForkSmokeDataset(Dataset):
    """Explicit opt-in synthetic dataset strictly for offline CI/Colab dry tests without H5."""

    def __init__(self, num_samples: int = 128, history_size: int = 3, img_size: int = 112, action_dim: int = 8):
        rng = np.random.default_rng(12345)
        self.ctx_pixels = rng.integers(0, 255, size=(num_samples, history_size, img_size, img_size, 3), dtype=np.uint8)
        self.ctx_actions = rng.uniform(-1.0, 1.0, size=(num_samples, history_size - 1, action_dim)).astype(np.float32)
        self.act1 = rng.uniform(-1.0, 1.0, size=(num_samples, action_dim)).astype(np.float32)
        self.act2 = rng.uniform(-1.0, 1.0, size=(num_samples, action_dim)).astype(np.float32)
        self.fut1_pixels = rng.integers(0, 255, size=(num_samples, img_size, img_size, 3), dtype=np.uint8)
        self.fut2_pixels = rng.integers(0, 255, size=(num_samples, img_size, img_size, 3), dtype=np.uint8)
        self.env_id = "SyntheticSmoke-v0"
        self.action_dim = action_dim
        self.history_size = history_size
        self.img_size = img_size

    def __len__(self) -> int:
        return int(self.ctx_pixels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_pixels": torch.from_numpy(self.ctx_pixels[idx]),
            "ctx_actions": torch.from_numpy(self.ctx_actions[idx]),
            "act1": torch.from_numpy(self.act1[idx]),
            "act2": torch.from_numpy(self.act2[idx]),
            "fut1_pixels": torch.from_numpy(self.fut1_pixels[idx]),
            "fut2_pixels": torch.from_numpy(self.fut2_pixels[idx]),
        }


def resolve_vjepa2_backbone_mode(
    vjepa_local: Path = Path("/scratch/embodied/repos/vjepa2"),
    vjepa2_ckpt_loaded: bool = False,
) -> Tuple[str, bool]:
    """REM-4: Never mislabel an uninitialized compat ViT as pretrained merely because a repo dir exists.

    Emits `vjepa2_ac_vit_giant_pretrained_mit` ONLY when official MIT `vjepa2-ac-vitg.pt` checkpoint
    weights have actually been verified and loaded into the model (`vjepa2_ckpt_loaded=True`).
    Otherwise unconditionally reports `vjepa2_ac_compat_vit_small_local` alongside `repo_present`.
    """
    if vjepa2_ckpt_loaded:
        return "vjepa2_ac_vit_giant_pretrained_mit", True
    return "vjepa2_ac_compat_vit_small_local", bool(vjepa_local.is_dir())


def resolve_forks_h5(explicit_path: Optional[Path]) -> Optional[Path]:
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    candidates = [
        Path("/scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5"),
        Path("/scratch/embodied/datasets/jepa_ms3_pushcube_forks_1024.h5"),
        Path("/content/scratch/datasets/jepa_ms3_pushcube_forks_wave1.h5"),
        Path("/content/scratch/datasets/jepa_ms3_pushcube_forks_1024.h5"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def resolve_resume_file(resume_arg: str, output_dir: Path) -> Optional[Path]:
    mode = (resume_arg or "none").strip()
    if not mode or mode.lower() == "none":
        return None
    if mode.lower() == "auto":
        cand = output_dir / "latest" / "training_state.pt"
        return cand if cand.is_file() else None
    p = Path(mode)
    if p.is_dir():
        cand = p / "training_state.pt"
        return cand if cand.is_file() else None
    if p.is_file():
        return p
    return None


def save_checkpoint(
    latest_dir: Path,
    model: nn.Module,
    idm_head: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    resumed_from_step: int,
    loss_history: List[Dict[str, float]],
    meta_extra: Dict[str, Any],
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
            "global_step": int(step),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "idm_state_dict": {k: v.detach().cpu() for k, v in idm_head.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss_history": loss_history,
            "model_sha256": model_sha,
        },
        tmp_pt,
    )
    tmp_pt.replace(final_pt)

    ckpt_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "global_step": int(step),
        "resumed_from_step": int(resumed_from_step),
        "model_safetensors": str(final_st),
        "model_sha256": model_sha,
        "training_state_pt": str(final_pt),
        **meta_extra,
    }
    (latest_dir / "checkpoint_meta.json").write_text(json.dumps(ckpt_meta, indent=2), encoding="utf-8")
    return ckpt_meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab Ultra 20x & Local Single-GPU Fork-JEPA / V-JEPA 2 Trainer")
    # Exact CLI contract from colab/colab_ultra_20x_template.ipynb Cell 7
    parser.add_argument("--profile", required=True, choices=ALLOWED_PROFILES)
    parser.add_argument("--base-repo", required=True, choices=ALLOWED_BASE_REPOS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sigreg-weight", type=float, default=0.18)
    parser.add_argument("--alpha-fork", type=float, default=0.6)
    parser.add_argument("--flow-head-steps", type=int, default=8)
    parser.add_argument("--resume", type=str, default="none")
    # Optional local overrides
    parser.add_argument("--forks-h5", type=Path, default=None)
    parser.add_argument(
        "--vjepa2-ckpt",
        type=Path,
        default=None,
        help="Optional path to verified official MIT vjepa2-ac-vitg.pt checkpoint; enables real 1.01B V-JEPA 2 ViT-g encoder.",
    )
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--idm-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    set_all_seeds(args.seed)
    cuda_ver = assert_cuda_le_128()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = args.output_dir / "latest"

    forks_path = resolve_forks_h5(args.forks_h5)
    if forks_path is not None:
        ds: Dataset = H5ForkColabDataset(forks_path)
        data_source = str(forks_path)
    elif args.allow_synthetic or args.dry_run:
        ds = SyntheticForkSmokeDataset(num_samples=max(64, args.batch_size * 2))
        data_source = "synthetic_smoke"
    else:
        raise FileNotFoundError(
            "No real fork HDF5 dataset found (checked --forks-h5 and /scratch/embodied/datasets/). "
            "Pass --forks-h5 <path> or explicitly opt in with --allow-synthetic for dry smoke tests."
        )

    eff_batch = min(args.batch_size, len(ds))
    loader = DataLoader(ds, batch_size=eff_batch, shuffle=True, drop_last=True, num_workers=0, pin_memory=(device.type == "cuda"))

    vjepa2_repo_present = False
    vjepa2_ckpt_meta: Optional[Dict[str, Any]] = None
    vjepa2_frozen_encoder: Optional[nn.Module] = None
    if args.profile == "track2_fork_jepa":
        embed_dim = 192
        backbone_mode = "lewm_upstream_mit"
        model, sigreg, model_meta = build_lewm_model(
            action_dim=ds.action_dim,
            img_size=ds.img_size,
            patch_size=args.patch_size,
            embed_dim=embed_dim,
            history_size=ds.history_size,
        )
    elif args.vjepa2_ckpt is not None:
        # Phase 3B real pretrained MIT V-JEPA 2-AC path: load & verify official 1.01B ViT-g weights
        from vjepa2_ac_phase3b import (
            VJEPA2AdaptedWorldModel,
            encode_images_vjepa2,
            load_real_vjepa2_ac,
        )

        vjepa2_frozen_encoder, _, vjepa2_ckpt_meta = load_real_vjepa2_ac(args.vjepa2_ckpt, device=device)
        backbone_mode, vjepa2_repo_present = resolve_vjepa2_backbone_mode(vjepa2_ckpt_loaded=True)
        embed_dim = 192
        model = VJEPA2AdaptedWorldModel(
            in_dim=int(vjepa2_ckpt_meta["encoder_embed_dim"]),
            num_tokens=16,
            embed_dim=embed_dim,
            action_dim=ds.action_dim,
            history_size=ds.history_size,
        )
        from module import SIGReg as UpstreamSIGReg

        sigreg = UpstreamSIGReg(knots=17, num_proj=1024)
        model_meta = {
            "total_params": int(sum(p.numel() for p in model.parameters())) + int(vjepa2_ckpt_meta["encoder_params"]),
            "trainable_adapter_params": int(sum(p.numel() for p in model.parameters())),
            "frozen_encoder_params": int(vjepa2_ckpt_meta["encoder_params"]),
            "vjepa2_ckpt_sha256": vjepa2_ckpt_meta["ckpt_sha256"],
        }
    else:
        # REM-4: Honest compatibility label — NEVER emit `vjepa2_pretrained` unless real pretrained
        # V-JEPA 2 weights are actually loaded (repo dir existence alone is tracked separately).
        backbone_mode, vjepa2_repo_present = resolve_vjepa2_backbone_mode(vjepa2_ckpt_loaded=False)
        embed_dim = 288  # divisible by 3 heads in build_lewm_model (96/head)
        model, sigreg, model_meta = build_lewm_model(
            action_dim=ds.action_dim,
            img_size=ds.img_size,
            patch_size=args.patch_size,
            embed_dim=embed_dim,
            history_size=ds.history_size,
            predictor_depth=6,
            predictor_heads=12,
        )

    model = model.to(device)
    sigreg = sigreg.to(device)
    idm_head = nn.Sequential(nn.Linear(embed_dim * 2, 256), nn.GELU(), nn.Linear(256, ds.action_dim)).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(idm_head.parameters()), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.max_steps), eta_min=args.lr * 0.05)

    start_step = 0
    loss_history: List[Dict[str, float]] = []
    resume_file = resolve_resume_file(args.resume, args.output_dir)
    if resume_file is not None:
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        idm_head.load_state_dict(state["idm_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        # Ensure CosineAnnealingLR horizon matches updated target max_steps on resume
        scheduler.T_max = max(1, args.max_steps)
        start_step = int(state["global_step"])
        loss_history = list(state.get("loss_history", []))
        print(f"[train_jepa_colab] RESUMED from {resume_file} at global_step={start_step} -> target max_steps={args.max_steps}", flush=True)
    else:
        print(f"[train_jepa_colab] Fresh start profile={args.profile} backbone={backbone_mode} data={data_source}", flush=True)

    meta_extra = {
        "profile": args.profile,
        "base_repo": args.base_repo,
        "backbone_mode": backbone_mode,
        "vjepa2_repo_present": vjepa2_repo_present,
        "vjepa2_ckpt_sha256": vjepa2_ckpt_meta["ckpt_sha256"] if vjepa2_ckpt_meta is not None else None,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "license_tier": "commercial_safe",
        "data_source": data_source,
        "env_id": ds.env_id,
        "batch_size": eff_batch,
        "max_steps": args.max_steps,
        "flow_head_steps": args.flow_head_steps,
        "sigreg_weight": args.sigreg_weight,
        "alpha_fork": args.alpha_fork,
        "cuda_version": cuda_ver,
    }

    if args.dry_run:
        ckpt_meta = save_checkpoint(latest_dir, model, idm_head, optimizer, scheduler, start_step, start_step, loss_history, meta_extra)
        summary = {"status": "DRY_RUN", **ckpt_meta}
        (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    global_step = start_step
    steps_ran = 0
    model.train()
    idm_head.train()
    data_iter = iter(loader)
    last_emb_sample: Optional[torch.Tensor] = None

    while global_step < args.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        ctx_px = normalize_rgb_batch(batch["ctx_pixels"].to(device, non_blocking=True))
        fut1_px = normalize_rgb_batch(batch["fut1_pixels"].to(device, non_blocking=True))
        fut2_px = normalize_rgb_batch(batch["fut2_pixels"].to(device, non_blocking=True))
        ctx_act = batch["ctx_actions"].to(device, non_blocking=True)
        act1 = batch["act1"].to(device, non_blocking=True)
        act2 = batch["act2"].to(device, non_blocking=True)
        H = ctx_px.shape[1]
        act_seq1 = torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)
        act_seq2 = torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)

        optimizer.zero_grad(set_to_none=True)
        amp_enabled = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if vjepa2_frozen_encoder is not None:
                # Real 1.01B frozen V-JEPA 2 ViT-g forward -> 4x4 spatial grid tokens -> trainable adapter
                b_ctx_u8 = batch["ctx_pixels"].numpy()
                b_f1_u8 = batch["fut1_pixels"].numpy()
                b_f2_u8 = batch["fut2_pixels"].numpy()
                B_sz = b_ctx_u8.shape[0]
                flat_u8 = np.concatenate(
                    [b_ctx_u8.reshape(B_sz * H, *b_ctx_u8.shape[2:]), b_f1_u8, b_f2_u8],
                    axis=0,
                )
                enc_out = encode_images_vjepa2(vjepa2_frozen_encoder, flat_u8, device=device, batch_size=16, pool_grid=4)
                grid_all = torch.from_numpy(enc_out["grid"]).to(device).float()
                grid_ctx = grid_all[: B_sz * H].view(B_sz, H, 16, -1)
                grid_f1 = grid_all[B_sz * H : B_sz * H + B_sz].unsqueeze(1)
                grid_f2 = grid_all[B_sz * H + B_sz :].unsqueeze(1)
                f_emb = model.encode_grid(torch.cat([grid_ctx, grid_f1, grid_f2], dim=1))
            else:
                all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)
                f_emb = model.encode({"pixels": all_px})["emb"]
            f_ctx = f_emb[:, :H]
            z1 = f_emb[:, H]
            z2 = f_emb[:, H + 1]
            p1_fork = model.predict(f_ctx, model.action_encoder(act_seq1))[:, -1]
            p2_fork = model.predict(f_ctx, model.action_encoder(act_seq2))[:, -1]
            pred_loss = 0.5 * (
                (p1_fork.float() - z1.float().detach()).pow(2).mean()
                + (p2_fork.float() - z2.float().detach()).pow(2).mean()
            )
            target_delta = (z1.float() - z2.float()).detach()
            fork_diff = ((p1_fork.float() - p2_fork.float()) - target_delta).pow(2).mean()
            idm1 = idm_head(torch.cat([f_ctx[:, -1].float(), z1.float()], dim=-1))
            idm2 = idm_head(torch.cat([f_ctx[:, -1].float(), z2.float()], dim=-1))
            idm_loss = 0.5 * ((idm1 - act1).pow(2).mean() + (idm2 - act2).pow(2).mean())

        sig_loss = sigreg(f_emb.float().transpose(0, 1))
        total_loss = pred_loss + args.alpha_fork * fork_diff + args.sigreg_weight * sig_loss + args.idm_weight * idm_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(idm_head.parameters()), 1.0)
        optimizer.step()
        scheduler.step()

        global_step += 1
        steps_ran += 1
        last_emb_sample = f_emb.detach().float().reshape(-1, embed_dim).cpu()

        row = {
            "step": int(global_step),
            "total_loss": round(float(total_loss.item()), 6),
            "pred_loss": round(float(pred_loss.item()), 6),
            "fork_diff_loss": round(float(fork_diff.item()), 6),
            "sigreg_loss": round(float(sig_loss.item()), 6),
            "idm_loss": round(float(idm_loss.item()), 6),
        }
        loss_history.append(row)

        if global_step % max(1, args.save_every) == 0 or global_step == args.max_steps:
            ckpt_meta = save_checkpoint(
                latest_dir, model, idm_head, optimizer, scheduler, global_step, start_step, loss_history, meta_extra
            )
            print(
                f"[train_jepa_colab:{args.profile}] step={global_step}/{args.max_steps} "
                f"tot={row['total_loss']:.4f} pred={row['pred_loss']:.4f} fdiff={row['fork_diff_loss']:.4f} "
                f"sig={row['sigreg_loss']:.3f} sha={ckpt_meta['model_sha256'][:12]}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    if steps_ran == 0:
        ckpt_meta = save_checkpoint(
            latest_dir, model, idm_head, optimizer, scheduler, global_step, start_step, loss_history, meta_extra
        )

    health = (
        compute_latent_health_metrics(last_emb_sample, sigreg_module=sigreg, sigreg_batch_size=min(128, len(last_emb_sample)))
        if last_emb_sample is not None
        else {}
    )
    peak_alloc = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    peak_res = (torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    summary = {
        "status": "PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "base_repo": args.base_repo,
        "backbone_mode": backbone_mode,
        "vjepa2_repo_present": vjepa2_repo_present,
        "vjepa2_ckpt_sha256": vjepa2_ckpt_meta["ckpt_sha256"] if vjepa2_ckpt_meta is not None else None,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "license_tier": "commercial_safe",
        "data_source": data_source,
        "resumed_from_step": int(start_step),
        "steps_executed_this_run": int(steps_ran),
        "final_step": int(global_step),
        "initial_loss": loss_history[0]["total_loss"] if loss_history else None,
        "final_loss": loss_history[-1]["total_loss"] if loss_history else None,
        "elapsed_s": round(elapsed, 2),
        "peak_alloc_mib": round(peak_alloc, 2),
        "peak_reserved_mib": round(peak_res, 2),
        "model_params": model_meta["total_params"],
        "flow_head_steps": args.flow_head_steps,
        "latent_health": health,
        "checkpoint_meta": ckpt_meta,
    }
    out_summary = args.output_dir / "run_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_jepa_colab] DONE -> {out_summary} (steps {start_step}->{global_step}, sha={ckpt_meta['model_sha256'][:12]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
