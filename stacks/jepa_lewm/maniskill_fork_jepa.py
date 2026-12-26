#!/usr/bin/env python3
"""ManiSkill 3 8-DoF Contact Fork-JEPA-v2 vs Equal-Budget Passive-JEPA-v2 vs Random-ViT.

Implements ALL Stage 1 & Representation Bug Fixes + Audit Amendments (F1-F4 + A1):
  - Bug #1: `fork_diff_loss` strictly `.detach()`es target `(z1 - z2)` + adds normalized
    directional cosine alignment so the encoder NEVER shrinks `||z1 - z2||` to game MSE.
  - Bug #2: `sigreg_weight` calibrated (default 0.04, replacing 0.18 that drowned 95.6% of total
    loss in finite-sample Epps-Pulley noise) AND exact equal batch size `B_sig = 2 * fork_batch_size`
    for `aux_sig_loss` across BOTH `Fork-JEPA-v2` and `Passive-JEPA-v2` (`1.000x` exact symmetry).
  - Bug #3: Stage 1 actions use exact relative joint deltas `rel_act[:7] = act[:7] - qpos[:7]`
    standardized via training-split-only `ActionStandardScaler` (zero raw absolute `pd_joint_pos`).
  - Bug #4: Teacher-forcing-free `K=4` multi-step BPTT autoregressive rollout loss on demo
    trajectories + SINGLE merged `model.encode()` forward per optimizer step (zero double-encode
    BatchNorm1d stat thrashing between demo and fork batches).
  - Bug #6 (A1): Inverse dynamics `idm_loss` explicitly computed on BOTH demo transitions AND
    actual counterfactual fork branches `(f_ctx[:, -1], z1) -> act1` and `(f_ctx[:, -1], z2) -> act2`.
  - Bug #7 (A1): `aux_pred_loss` focuses strictly on the true fork transition step `[:, -1]`
    (zero 2/3 wasted compute on duplicated un-forked context frames).

Zero cherry-picking same-basis physical probes (6D `[cube_xyz, tcp_xyz]`, 5D non-degenerate,
and 6D planar+goal) + held-out K=1..4 multi-step rollout MSE + exact paired McNemar/Fisher tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from scipy.stats import binomtest, fisher_exact, ttest_rel
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lewm_model import (
    build_lewm_model,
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_paired_binary_stats(hits_a: np.ndarray, hits_b: np.ndarray) -> Dict[str, Any]:
    """Compute exact 2-sided/1-sided McNemar and Fisher's exact test comparing A vs B."""
    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    assert a.shape == b.shape and a.ndim == 1
    n = int(len(a))
    tt = int(np.sum(a & b))
    tf = int(np.sum((~a) & b))
    ft = int(np.sum(a & (~b)))
    ff = int(np.sum((~a) & (~b)))
    disc = tf + ft
    mcnemar_2s = float(binomtest(ft, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    mcnemar_1s = float(binomtest(ft, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0
    a_ok, b_ok = int(np.sum(a)), int(np.sum(b))
    _, fisher_2s = fisher_exact([[a_ok, n - a_ok], [b_ok, n - b_ok]], alternative="two-sided")
    return {
        "n": n,
        "a_success": a_ok,
        "b_success": b_ok,
        "a_rate": round(a_ok / float(max(1, n)), 4),
        "b_rate": round(b_ok / float(max(1, n)), 4),
        "gain_pct_pts": round((a_ok - b_ok) / float(max(1, n)) * 100.0, 2),
        "paired_counts": {"TT": tt, "TF_b_only": tf, "FT_a_only": ft, "FF": ff},
        "mcnemar_exact_p_2sided": float(mcnemar_2s),
        "mcnemar_exact_p_1sided_a_gt_b": float(mcnemar_1s),
        "fisher_exact_p_2sided": float(fisher_2s),
        "statistically_significant_p005": bool(mcnemar_2s < 0.05),
    }


# ---------------------------------------------------------------------------
# Bug #3 Fix: Relative Joint-Delta Action Conversion & Training-Split StandardScaler
# ---------------------------------------------------------------------------

def compute_relative_actions(actions: np.ndarray, qpos: np.ndarray) -> np.ndarray:
    """Convert raw absolute `pd_joint_pos` actions (..., 8) + qpos (..., 9) to relative joint deltas.

    Arm joints `[:7]` become `act[:7] - qpos[:7]`; gripper command `[7]` is preserved as-is.
    """
    rel = np.asarray(actions, dtype=np.float32).copy()
    q = np.asarray(qpos, dtype=np.float32)
    rel[..., :7] = rel[..., :7] - q[..., :7]
    return rel


class ActionStandardScaler:
    """StandardScaler for Stage 1 relative actions (fit strictly on training split)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, rel_actions: np.ndarray) -> "ActionStandardScaler":
        flat = np.asarray(rel_actions, dtype=np.float32).reshape(-1, rel_actions.shape[-1])
        mean = flat.mean(axis=0).astype(np.float32)
        raw_std = flat.std(axis=0).astype(np.float32)
        # Floor near-constant dims (e.g., closed gripper = -1.0) to std=1.0 to avoid blow-up
        std = np.where(raw_std < 1e-4, 1.0, raw_std).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, rel_actions: np.ndarray) -> np.ndarray:
        return ((np.asarray(rel_actions, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def transform_torch(self, rel_actions: torch.Tensor) -> torch.Tensor:
        mean_t = torch.as_tensor(self.mean, device=rel_actions.device, dtype=rel_actions.dtype)
        std_t = torch.as_tensor(self.std, device=rel_actions.device, dtype=rel_actions.dtype)
        return (rel_actions - mean_t) / std_t

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_representation": "relative_joint_delta_standardized",
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ActionStandardScaler":
        return cls(mean=np.array(payload["mean"], dtype=np.float32), std=np.array(payload["std"], dtype=np.float32))


# ---------------------------------------------------------------------------
# Pure Unit-Testable Core Loss Primitives (Bugs #1, #2, #4, #6, #7)
# ---------------------------------------------------------------------------

def compute_fork_diff_loss(
    p1_fork: torch.Tensor,
    p2_fork: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    cos_weight: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bug #1 Fix: Stop-grad counterfactual difference MSE + directional cosine loss.

    Strictly `.detach()`es `(z1 - z2)` so encoder receives ZERO norm-shrinking gradient
    from `fork_diff_loss`, eliminating directional scale collapse.
    """
    target_delta = (z1.float() - z2.float()).detach()
    pred_delta = p1_fork.float() - p2_fork.float()
    diff_mse = (pred_delta - target_delta).pow(2).mean()
    diff_cos = (1.0 - F.cosine_similarity(pred_delta, target_delta, dim=-1, eps=1e-6)).mean()
    return diff_mse + cos_weight * diff_cos, diff_mse.detach(), diff_cos.detach()


def build_equal_batch_aux_sigreg_tensor(
    use_fork: bool,
    z1: Optional[torch.Tensor] = None,
    z2: Optional[torch.Tensor] = None,
    z_fut: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bug #2 Fix: Exact equal-batch `(T=1, B_sig=2*B_fork, D)` tensor for `SIGReg`.

    Both `Fork-JEPA-v2` (`cat([z1, z2], dim=0)`) and `Passive-JEPA-v2` (`z_fut`) pass
    EXACTLY `2 * fork_batch_size` distinct future embeddings to `SIGReg`, eliminating
    the `2.00x` aux / `1.40x` total batch-multiplier asymmetry in `le-wm/module.py:L35`.
    """
    if use_fork:
        assert z1 is not None and z2 is not None
        return torch.cat([z1.float(), z2.float()], dim=0).unsqueeze(0)
    assert z_fut is not None
    return z_fut.float().unsqueeze(0)


def rollout_demo_bptt_loss(
    model: nn.Module,
    d_emb: torch.Tensor,      # (B, H + K, D)
    d_act_norm: torch.Tensor, # (B, H + K, A)
    history_size: int = 3,
    rollout_steps: int = 4,
) -> Tuple[torch.Tensor, List[float]]:
    """Bug #4 Fix: Teacher-forcing-free K-step autoregressive BPTT latent rollout loss.

    Feeds predicted `pred_next` back into the sliding context window for `k = 0..K-1`
    with full BPTT through `ARPredictor` and `d_emb[:, :H]`, using detached future targets
    `d_emb[:, H + k].detach()` so the encoder cannot collapse distant frames together.
    """
    d_aemb = model.action_encoder(d_act_norm)
    roll_emb = d_emb[:, :history_size]
    step_losses: List[torch.Tensor] = []
    step_vals: List[float] = []
    for k in range(rollout_steps):
        ctx_e = roll_emb[:, -history_size:]
        ctx_a = d_aemb[:, k : k + history_size]
        pred_next = model.predict(ctx_e, ctx_a)[:, -1:]
        tgt_next = d_emb[:, history_size + k : history_size + k + 1].detach()
        s_loss = (pred_next.float() - tgt_next.float()).pow(2).mean()
        step_losses.append(s_loss)
        step_vals.append(float(s_loss.detach().item()))
        roll_emb = torch.cat([roll_emb, pred_next], dim=1)
    return torch.stack(step_losses).mean(), step_vals


def compute_focused_aux_pred_and_idm_loss(
    model: nn.Module,
    idm_head: nn.Module,
    use_fork: bool,
    f_ctx: torch.Tensor,
    ctx_act_norm: torch.Tensor,
    *,
    z1: Optional[torch.Tensor] = None,
    z2: Optional[torch.Tensor] = None,
    act1_norm: Optional[torch.Tensor] = None,
    act2_norm: Optional[torch.Tensor] = None,
    z_fut: Optional[torch.Tensor] = None,
    act_u_norm: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Bugs #6 & #7 (A1) Fix:
    - `aux_pred_loss` focuses STRICTLY on the true fork transition step `[:, -1]` (zero 2/3 waste
      on duplicated un-forked context frames), with detached targets `z1/z2/z_fut`.
    - `idm_aux_loss` explicitly supervises the counterfactual fork transitions
      `(f_ctx[:, -1], z1) -> act1_norm` and `(f_ctx[:, -1], z2) -> act2_norm` (and symmetrically
      `(f_ctx[:, -1], z_fut) -> act_u_norm` for Passive-JEPA-v2).
    """
    if use_fork:
        assert z1 is not None and z2 is not None and act1_norm is not None and act2_norm is not None
        act_seq1 = torch.cat([ctx_act_norm, act1_norm.unsqueeze(1)], dim=1)
        act_seq2 = torch.cat([ctx_act_norm, act2_norm.unsqueeze(1)], dim=1)
        p1_fork = model.predict(f_ctx, model.action_encoder(act_seq1))[:, -1]
        p2_fork = model.predict(f_ctx, model.action_encoder(act_seq2))[:, -1]
        aux_pred_loss = 0.5 * (
            (p1_fork.float() - z1.float().detach()).pow(2).mean()
            + (p2_fork.float() - z2.float().detach()).pow(2).mean()
        )
        idm_1 = (idm_head(torch.cat([f_ctx[:, -1].float(), z1.float()], dim=-1)) - act1_norm.float()).pow(2).mean()
        idm_2 = (idm_head(torch.cat([f_ctx[:, -1].float(), z2.float()], dim=-1)) - act2_norm.float()).pow(2).mean()
        idm_aux_loss = 0.5 * (idm_1 + idm_2)
        return aux_pred_loss, idm_aux_loss, p1_fork, p2_fork

    assert z_fut is not None and act_u_norm is not None
    act_seq = torch.cat([ctx_act_norm, act_u_norm.unsqueeze(1)], dim=1)
    p_u_fork = model.predict(f_ctx, model.action_encoder(act_seq))[:, -1]
    aux_pred_loss = (p_u_fork.float() - z_fut.float().detach()).pow(2).mean()
    idm_aux_loss = (idm_head(torch.cat([f_ctx[:, -1].float(), z_fut.float()], dim=-1)) - act_u_norm.float()).pow(2).mean()
    return aux_pred_loss, idm_aux_loss, None, None


# ---------------------------------------------------------------------------
# Datasets (Multi-Step Demo Windows + Relative-Action Normalized Forks)
# ---------------------------------------------------------------------------

class DemoWindowDataset(Dataset):
    """Multi-step sliding windows (length = history_size + rollout_steps) from PushCube-v1 expert demos."""

    def __init__(
        self,
        h5_path: Path,
        history_size: int = 3,
        rollout_steps: int = 4,
        train_ep_frac: float = 0.90,
        split: str = "train",
        action_scaler: Optional[ActionStandardScaler] = None,
    ):
        assert split in ("train", "val")
        self.history_size = history_size
        self.rollout_steps = rollout_steps
        self.window_len = history_size + rollout_steps
        with h5py.File(h5_path, "r") as f:
            self.pixels = f["pixels"][:]
            raw_actions = f["actions"][:]
            qpos = f["qpos"][:]
            self.phys = f["phys_state"][:]
            ep_starts = f["ep_starts"][:]
            ep_lengths = f["ep_lengths"][:]
            self.action_repeat = int(f.attrs.get("action_repeat", 2))

        self.rel_actions = compute_relative_actions(raw_actions, qpos)
        self.action_scaler = action_scaler
        self.norm_actions = (
            action_scaler.transform(self.rel_actions) if action_scaler is not None else self.rel_actions.copy()
        )

        n_train_ep = int(len(ep_starts) * train_ep_frac)
        ep_range = range(0, n_train_ep) if split == "train" else range(n_train_ep, len(ep_starts))
        self.indices: List[int] = []
        for ep in ep_range:
            s0 = int(ep_starts[ep])
            L = int(ep_lengths[ep])
            for t in range(0, max(0, L - self.window_len + 1)):
                self.indices.append(s0 + t)

    def set_action_scaler(self, scaler: ActionStandardScaler) -> None:
        self.action_scaler = scaler
        self.norm_actions = scaler.transform(self.rel_actions)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.indices[idx]
        e = s + self.window_len
        return {
            "pixels": torch.from_numpy(self.pixels[s:e]),
            "action": torch.from_numpy(self.norm_actions[s:e]),
            "phys": torch.from_numpy(self.phys[s:e]),
        }


class ManiSkillForkDataset(Dataset):
    """Paired counterfactual forks (s_t, a1_rel_norm->s1, a2_rel_norm->s2) for Fork-JEPA-v2."""

    def __init__(
        self,
        ctx_pixels: np.ndarray,
        ctx_actions_norm: np.ndarray,
        act1_norm: np.ndarray,
        act2_norm: np.ndarray,
        fut1_pixels: np.ndarray,
        fut2_pixels: np.ndarray,
        fut1_phys: np.ndarray,
        fut2_phys: np.ndarray,
    ):
        self.ctx_pixels = ctx_pixels
        self.ctx_actions = ctx_actions_norm
        self.act1 = act1_norm
        self.act2 = act2_norm
        self.fut1_pixels = fut1_pixels
        self.fut2_pixels = fut2_pixels
        self.fut1_phys = fut1_phys
        self.fut2_phys = fut2_phys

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
            "fut1_phys": torch.from_numpy(self.fut1_phys[idx]),
            "fut2_phys": torch.from_numpy(self.fut2_phys[idx]),
        }


class UnpairedPassiveTransitionDataset(Dataset):
    """Equal future-frame budget control: flattens BOTH fork branches (2*N) into independent transitions."""

    def __init__(
        self,
        ctx_pixels: np.ndarray,
        ctx_actions_norm: np.ndarray,
        act1_norm: np.ndarray,
        act2_norm: np.ndarray,
        fut1_pixels: np.ndarray,
        fut2_pixels: np.ndarray,
    ):
        self.ctx_pixels = np.concatenate([ctx_pixels, ctx_pixels], axis=0)
        self.ctx_actions = np.concatenate([ctx_actions_norm, ctx_actions_norm], axis=0)
        self.act = np.concatenate([act1_norm, act2_norm], axis=0)
        self.fut_pixels = np.concatenate([fut1_pixels, fut2_pixels], axis=0)

    def __len__(self) -> int:
        return int(self.ctx_pixels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_pixels": torch.from_numpy(self.ctx_pixels[idx]),
            "ctx_actions": torch.from_numpy(self.ctx_actions[idx]),
            "act": torch.from_numpy(self.act[idx]),
            "fut_pixels": torch.from_numpy(self.fut_pixels[idx]),
        }


# ---------------------------------------------------------------------------
# Evaluation Helpers: Counterfactual Forks + K=4 Rollout + Same-Basis Probes
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_ms3_forks(
    model: torch.nn.Module,
    sigreg: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    pred_mses, diff_mses, diff_coss, match_all, contact_mask_all = [], [], [], [], []
    all_z = []

    for batch in val_loader:
        ctx_px = normalize_rgb_batch(batch["ctx_pixels"].to(device, non_blocking=True))
        fut1_px = normalize_rgb_batch(batch["fut1_pixels"].to(device, non_blocking=True))
        fut2_px = normalize_rgb_batch(batch["fut2_pixels"].to(device, non_blocking=True))
        ctx_act = batch["ctx_actions"].to(device, non_blocking=True)
        act1 = batch["act1"].to(device, non_blocking=True)
        act2 = batch["act2"].to(device, non_blocking=True)
        H = ctx_px.shape[1]

        act_seq1 = torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)
        act_seq2 = torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)
            emb_all = model.encode({"pixels": all_px})["emb"]
            ctx_emb = emb_all[:, :H]
            z1 = emb_all[:, H].float()
            z2 = emb_all[:, H + 1].float()
            p1 = model.predict(ctx_emb, model.action_encoder(act_seq1))[:, -1].float()
            p2 = model.predict(ctx_emb, model.action_encoder(act_seq2))[:, -1].float()

        pred_mse = 0.5 * ((p1 - z1).pow(2).mean() + (p2 - z2).pow(2).mean())
        p_delta = p1 - p2
        t_delta = z1 - z2
        diff_mse = (p_delta - t_delta).pow(2).mean()
        diff_cos = F.cosine_similarity(p_delta, t_delta, dim=-1)

        d_ok = (p1 - z1).pow(2).sum(dim=-1) + (p2 - z2).pow(2).sum(dim=-1)
        d_sw = (p1 - z2).pow(2).sum(dim=-1) + (p2 - z1).pow(2).sum(dim=-1)
        hits = (d_ok < d_sw).cpu().numpy().astype(bool)

        p1_np = batch["fut1_phys"].numpy()
        p2_np = batch["fut2_phys"].numpy()
        cube_div = np.linalg.norm(p2_np[:, :3] - p1_np[:, :3], axis=-1)
        contact_mask_all.append(cube_div > 0.002)

        pred_mses.append(float(pred_mse.item()))
        diff_mses.append(float(diff_mse.item()))
        diff_coss.append(diff_cos.cpu().numpy())
        match_all.append(hits)
        all_z.append(torch.cat([z1, z2], dim=0).cpu())

    z_all = torch.cat(all_z, dim=0)
    hits_vec = np.concatenate(match_all, axis=0)
    cos_vec = np.concatenate(diff_coss, axis=0)
    cmask = np.concatenate(contact_mask_all, axis=0)

    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(z_all.shape[0], generator=gen)
    health = compute_latent_health_metrics(z_all[perm], sigreg_module=sigreg, sigreg_batch_size=128)

    metrics = {
        "val_pred_mse": round(float(np.mean(pred_mses)), 6),
        "val_fork_diff_mse": round(float(np.mean(diff_mses)), 6),
        "val_fork_diff_cos": round(float(np.mean(cos_vec)), 4),
        "val_branch_match_acc": round(float(np.mean(hits_vec)), 4),
        "val_branch_match_hits": int(np.sum(hits_vec)),
        "val_total_forks": int(len(hits_vec)),
        "val_contact_fork_count": int(np.sum(cmask)),
        "val_contact_branch_match_hits": int(np.sum(hits_vec[cmask])) if np.any(cmask) else 0,
        "val_contact_branch_match_acc": round(float(np.mean(hits_vec[cmask])), 4) if np.any(cmask) else 0.0,
        "val_contact_fork_diff_cos": round(float(np.mean(cos_vec[cmask])), 4) if np.any(cmask) else 0.0,
        **health,
    }
    return metrics, hits_vec, cos_vec, cmask


@torch.no_grad()
def evaluate_multistep_rollout(
    model: torch.nn.Module,
    val_demo_loader: DataLoader,
    history_size: int,
    rollout_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate teacher-forcing-free K=1..rollout_steps open-loop latent rollout MSE on held-out demos."""
    model.eval()
    per_k_mses: List[List[float]] = [[] for _ in range(rollout_steps)]
    per_k_coss: List[List[float]] = [[] for _ in range(rollout_steps)]
    for b in val_demo_loader:
        px = normalize_rgb_batch(b["pixels"].to(device, non_blocking=True))
        act = b["action"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.encode({"pixels": px})["emb"]
            aemb = model.action_encoder(act)
            roll = emb[:, :history_size]
            for k in range(rollout_steps):
                pred_k = model.predict(roll[:, -history_size:], aemb[:, k : k + history_size])[:, -1:]
                tgt_k = emb[:, history_size + k : history_size + k + 1]
                mse_k = (pred_k.float() - tgt_k.float()).pow(2).mean()
                cos_k = F.cosine_similarity(pred_k[:, 0].float(), tgt_k[:, 0].float(), dim=-1).mean()
                per_k_mses[k].append(float(mse_k.item()))
                per_k_coss[k].append(float(cos_k.item()))
                roll = torch.cat([roll, pred_k], dim=1)
    mse_by_k = {f"k{k+1}": round(float(np.mean(per_k_mses[k])), 6) for k in range(rollout_steps)}
    cos_by_k = {f"k{k+1}": round(float(np.mean(per_k_coss[k])), 4) for k in range(rollout_steps)}
    return {
        "rollout_steps": rollout_steps,
        "val_rollout_mse_by_step": mse_by_k,
        "val_rollout_cos_by_step": cos_by_k,
        "val_rollout_mse_mean": round(float(np.mean(list(mse_by_k.values()))), 6),
        "val_rollout_mse_k4": mse_by_k[f"k{rollout_steps}"],
    }


@torch.no_grad()
def evaluate_same_basis_physical_probes(
    model: torch.nn.Module,
    demos_h5: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Zero cherry-picking same-basis physical probes on held-out 10% demo episodes."""
    model.eval()
    with h5py.File(demos_h5, "r") as f:
        pixels = f["pixels"][:]
        phys = f["phys_state"][:]  # 8D: [cube_x, cube_y, cube_z, tcp_x, tcp_y, tcp_z, goal_x, goal_y]
        ep_starts = f["ep_starts"][:]

    n_tr_ep = int(len(ep_starts) * 0.90)
    split_idx = int(ep_starts[n_tr_ep])

    zs = []
    for i in range(0, len(pixels), 256):
        px = normalize_rgb_batch(torch.from_numpy(pixels[i : i + 256]).to(device)).unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zs.append(model.encode({"pixels": px})["emb"][:, 0].float().cpu().numpy())
    z_all = np.concatenate(zs, axis=0)

    z_tr, z_va = z_all[:split_idx], z_all[split_idx:]
    y_tr, y_va = phys[:split_idx], phys[split_idx:]

    p6_names = ["cube_x", "cube_y", "cube_z", "tcp_x", "tcp_y", "tcp_z"]
    p6 = ridge_probe_r2(z_tr, y_tr[:, :6], z_va, y_va[:, :6], alpha=10.0)
    p6["per_dim_named"] = {name: val for name, val in zip(p6_names, p6["r2_per_dim"])}
    p6["cube_z_val_std_m"] = round(float(np.std(y_va[:, 2])), 6)

    idx5 = [0, 1, 3, 4, 5]
    p5_names = ["cube_x", "cube_y", "tcp_x", "tcp_y", "tcp_z"]
    p5 = ridge_probe_r2(z_tr, y_tr[:, idx5], z_va, y_va[:, idx5], alpha=10.0)
    p5["per_dim_named"] = {name: val for name, val in zip(p5_names, p5["r2_per_dim"])}

    idx_xyg = [0, 1, 3, 4, 6, 7]
    pxyg_names = ["cube_x", "cube_y", "tcp_x", "tcp_y", "goal_x", "goal_y"]
    pxyg = ridge_probe_r2(z_tr, y_tr[:, idx_xyg], z_va, y_va[:, idx_xyg], alpha=10.0)
    pxyg["per_dim_named"] = {name: val for name, val in zip(pxyg_names, pxyg["r2_per_dim"])}

    return {
        "train_frames": int(split_idx),
        "val_frames": int(len(pixels) - split_idx),
        "probe_6d_cube_xyz_tcp_xyz": p6,
        "probe_5d_nondegenerate": p5,
        "probe_6d_xy_goal": pxyg,
    }


@torch.no_grad()
def calibrate_bn_unified(
    model: nn.Module,
    demo_loader: DataLoader,
    fork_loader: DataLoader,
    history_size: int,
    rollout_steps: int,
    device: torch.device,
) -> None:
    """Identical cumulative BatchNorm1d calibration across all 3 encoders (including K-step rollout)."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    if not bns:
        return
    saved_mom = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for i, b in enumerate(demo_loader):
        px = normalize_rgb_batch(b["pixels"].to(device, non_blocking=True))
        act = b["action"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model.encode({"pixels": px})["emb"]
            aemb = model.action_encoder(act)
            roll = emb[:, :history_size]
            for k in range(rollout_steps):
                pred_k = model.predict(roll[:, -history_size:], aemb[:, k : k + history_size])[:, -1:]
                roll = torch.cat([roll, pred_k], dim=1)
        if i >= 24:
            break
    for batch in fork_loader:
        ctx_px = normalize_rgb_batch(batch["ctx_pixels"].to(device, non_blocking=True))
        fut1_px = normalize_rgb_batch(batch["fut1_pixels"].to(device, non_blocking=True))
        fut2_px = normalize_rgb_batch(batch["fut2_pixels"].to(device, non_blocking=True))
        ctx_act = batch["ctx_actions"].to(device, non_blocking=True)
        act1 = batch["act1"].to(device, non_blocking=True)
        act2 = batch["act2"].to(device, non_blocking=True)
        H = ctx_px.shape[1]
        act_seq1 = torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)
        act_seq2 = torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)
            emb_all = model.encode({"pixels": all_px})["emb"]
            model.predict(emb_all[:, :H], model.action_encoder(act_seq1))
            model.predict(emb_all[:, :H], model.action_encoder(act_seq2))
    for m, mom in zip(bns, saved_mom):
        m.momentum = mom
    model.eval()


# ---------------------------------------------------------------------------
# Unified Training Loop (All Stage 1 Bugs Fixed)
# ---------------------------------------------------------------------------

def train_one_condition(
    mode: str,
    demo_ds: DemoWindowDataset,
    val_demo_ds: DemoWindowDataset,
    demos_h5: Path,
    train_fork_ds: ManiSkillForkDataset,
    train_passive_ds: UnpairedPassiveTransitionDataset,
    val_fork_ds: ManiSkillForkDataset,
    action_dim: int,
    img_size: int,
    patch_size: int,
    history_size: int,
    rollout_steps: int,
    epochs: int,
    demo_batch_size: int,
    fork_batch_size: int,
    lr: float,
    alpha_fork: float,
    fork_cos_weight: float,
    idm_weight: float,
    sigreg_weight: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    assert mode in ("fork_jepa_v2", "passive_jepa_v2")
    set_all_seeds(seed)

    demo_loader = DataLoader(demo_ds, batch_size=demo_batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    val_demo_loader = DataLoader(val_demo_ds, batch_size=64, shuffle=False, drop_last=False, num_workers=2, pin_memory=True)
    fork_loader = DataLoader(train_fork_ds, batch_size=fork_batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    # Equal future-frame transition budget: 2 * fork_batch_size unpaired transitions per step
    passive_loader = DataLoader(
        train_passive_ds, batch_size=fork_batch_size * 2, shuffle=True, drop_last=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(val_fork_ds, batch_size=64, shuffle=False, drop_last=False, num_workers=2, pin_memory=True)

    model, sigreg, model_meta = build_lewm_model(
        action_dim=action_dim,
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=192,
        history_size=history_size,
    )
    model = model.to(device)
    sigreg = sigreg.to(device)

    idm_head = nn.Sequential(
        nn.LayerNorm(192 * 2),
        nn.Linear(192 * 2, 256),
        nn.GELU(),
        nn.Linear(256, action_dim),
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(idm_head.parameters()),
        lr=lr,
        weight_decay=1e-3,
    )
    steps_per_ep = len(demo_loader)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(16, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_fork = mode == "fork_jepa_v2"
    eff_alpha = alpha_fork if use_fork else 0.0

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    history: List[Dict[str, Any]] = []
    global_step = 0
    total_future_transitions_seen = 0
    aux_loader = fork_loader if use_fork else passive_loader
    aux_iter = iter(aux_loader)
    verified_aux_sig_shape: Optional[List[int]] = None

    for epoch in range(1, epochs + 1):
        model.train()
        idm_head.train()
        l_tot, l_demo_bptt, l_aux_pred, l_diff, l_sig, l_idm_demo, l_idm_aux = [], [], [], [], [], [], []

        for demo_b in demo_loader:
            try:
                aux_b = next(aux_iter)
            except StopIteration:
                aux_iter = iter(aux_loader)
                aux_b = next(aux_iter)

            optimizer.zero_grad(set_to_none=True)

            d_px = normalize_rgb_batch(demo_b["pixels"].to(device, non_blocking=True))   # (B_d, H+K, 3, img, img)
            d_act = demo_b["action"].to(device, non_blocking=True)                       # (B_d, H+K, 8) normalized rel
            B_d, T_d = d_px.shape[:2]

            ctx_px = normalize_rgb_batch(aux_b["ctx_pixels"].to(device, non_blocking=True))
            ctx_act = aux_b["ctx_actions"].to(device, non_blocking=True)
            H = ctx_px.shape[1]

            if use_fork:
                fut1_px = normalize_rgb_batch(aux_b["fut1_pixels"].to(device, non_blocking=True))
                fut2_px = normalize_rgb_batch(aux_b["fut2_pixels"].to(device, non_blocking=True))
                act1 = aux_b["act1"].to(device, non_blocking=True)
                act2 = aux_b["act2"].to(device, non_blocking=True)
                aux_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)  # (B_f, H+2, ...)
                total_future_transitions_seen += int(ctx_px.shape[0] * 2)
            else:
                fut_px = normalize_rgb_batch(aux_b["fut_pixels"].to(device, non_blocking=True))
                act_u = aux_b["act"].to(device, non_blocking=True)
                aux_px = torch.cat([ctx_px, fut_px.unsqueeze(1)], dim=1)  # (2*B_f, H+1, ...)
                total_future_transitions_seen += int(ctx_px.shape[0])

            B_a, T_a = aux_px.shape[:2]

            # Bug #4 Fix (BN Hygiene): Single merged model.encode() call per optimizer step!
            n_d_frames = B_d * T_d
            n_a_frames = B_a * T_a
            merged_px = torch.cat(
                [d_px.reshape(n_d_frames, 1, *d_px.shape[2:]), aux_px.reshape(n_a_frames, 1, *aux_px.shape[2:])],
                dim=0,
            )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                merged_emb = model.encode({"pixels": merged_px})["emb"][:, 0]
                d_emb = merged_emb[:n_d_frames].reshape(B_d, T_d, -1)
                f_emb = merged_emb[n_d_frames:].reshape(B_a, T_a, -1)

                # Bug #4 Fix: Teacher-forcing-free K=4 multi-step BPTT rollout loss on demos
                demo_bptt_loss, _ = rollout_demo_bptt_loss(
                    model=model,
                    d_emb=d_emb,
                    d_act_norm=d_act,
                    history_size=history_size,
                    rollout_steps=rollout_steps,
                )

                # Demo inverse dynamics loss (all consecutive transitions in window)
                idm_demo_in = torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1)
                idm_demo_loss = (idm_head(idm_demo_in) - d_act[:, :-1].float()).pow(2).mean()

                # Bugs #1, #6, #7 (A1): Focused fork-step prediction + fork-branch IDM + stop-grad diff
                f_ctx = f_emb[:, :H]
                if use_fork:
                    z1, z2 = f_emb[:, H], f_emb[:, H + 1]
                    aux_pred_loss, idm_aux_loss, p1_fork, p2_fork = compute_focused_aux_pred_and_idm_loss(
                        model=model,
                        idm_head=idm_head,
                        use_fork=True,
                        f_ctx=f_ctx,
                        ctx_act_norm=ctx_act,
                        z1=z1,
                        z2=z2,
                        act1_norm=act1,
                        act2_norm=act2,
                    )
                    fork_diff_loss, _, _ = compute_fork_diff_loss(
                        p1_fork=p1_fork,
                        p2_fork=p2_fork,
                        z1=z1,
                        z2=z2,
                        cos_weight=fork_cos_weight,
                    )
                    aux_sig_in = build_equal_batch_aux_sigreg_tensor(use_fork=True, z1=z1, z2=z2)
                else:
                    z_fut = f_emb[:, H]
                    aux_pred_loss, idm_aux_loss, _, _ = compute_focused_aux_pred_and_idm_loss(
                        model=model,
                        idm_head=idm_head,
                        use_fork=False,
                        f_ctx=f_ctx,
                        ctx_act_norm=ctx_act,
                        z_fut=z_fut,
                        act_u_norm=act_u,
                    )
                    fork_diff_loss = torch.zeros((), device=device, dtype=torch.float32)
                    aux_sig_in = build_equal_batch_aux_sigreg_tensor(use_fork=False, z_fut=z_fut)

            # Bug #2 Fix: Exact equal-batch SIGReg across both conditions
            if verified_aux_sig_shape is None:
                verified_aux_sig_shape = list(aux_sig_in.shape)
                assert aux_sig_in.shape[1] == fork_batch_size * 2, (
                    f"Expected equal-batch aux SIGReg B={fork_batch_size * 2}, got {aux_sig_in.shape}"
                )
            demo_sig_loss = sigreg(d_emb.float().transpose(0, 1))
            aux_sig_loss = sigreg(aux_sig_in)

            pred_loss = 0.5 * (demo_bptt_loss + aux_pred_loss)
            idm_loss = 0.5 * (idm_demo_loss + idm_aux_loss)
            sig_loss = 0.5 * (demo_sig_loss + aux_sig_loss)
            total_loss = pred_loss + eff_alpha * fork_diff_loss + sigreg_weight * sig_loss + idm_weight * idm_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(idm_head.parameters()), 1.0)
            optimizer.step()
            scheduler.step()

            l_tot.append(float(total_loss.item()))
            l_demo_bptt.append(float(demo_bptt_loss.item()))
            l_aux_pred.append(float(aux_pred_loss.item()))
            l_diff.append(float(fork_diff_loss.item()))
            l_sig.append(float(sig_loss.item()))
            l_idm_demo.append(float(idm_demo_loss.item()))
            l_idm_aux.append(float(idm_aux_loss.item()))
            global_step += 1

        tot_m = float(np.mean(l_tot))
        sig_m = float(np.mean(l_sig))
        sig_share = (sigreg_weight * sig_m / max(tot_m, 1e-8)) * 100.0
        row: Dict[str, Any] = {
            "epoch": epoch,
            "step": global_step,
            "train_total_loss": round(tot_m, 6),
            "train_demo_bptt_loss": round(float(np.mean(l_demo_bptt)), 6),
            "train_aux_pred_loss": round(float(np.mean(l_aux_pred)), 6),
            "train_fork_diff_loss": round(float(np.mean(l_diff)), 6),
            "train_sigreg_loss": round(sig_m, 6),
            "train_sigreg_share_pct": round(sig_share, 2),
            "train_idm_demo_loss": round(float(np.mean(l_idm_demo)), 6),
            "train_idm_aux_loss": round(float(np.mean(l_idm_aux)), 6),
        }
        if epoch in (1, 5, 10, 15, 20, 30, 40, epochs):
            val_m, _, _, _ = evaluate_ms3_forks(model, sigreg, val_loader, device)
            roll_m = evaluate_multistep_rollout(model, val_demo_loader, history_size, rollout_steps, device)
            row.update({f"val_{k}" if not k.startswith("val_") else k: v for k, v in val_m.items()})
            row["val_rollout_mse_k4"] = roll_m["val_rollout_mse_k4"]
            print(
                f"[ms3_jepa_v2:{mode}] ep={epoch:02d}/{epochs} tot={tot_m:.4f} "
                f"bptt={row['train_demo_bptt_loss']:.4f} aux={row['train_aux_pred_loss']:.4f} "
                f"fdiff={row['train_fork_diff_loss']:.4f} idm_d/a={row['train_idm_demo_loss']:.3f}/{row['train_idm_aux_loss']:.3f} "
                f"sig={sig_m:.3f} ({sig_share:.1f}%) | match={val_m['val_branch_match_acc']*100:.1f}% "
                f"(contact={val_m['val_contact_branch_match_acc']*100:.1f}%) cos={val_m['val_fork_diff_cos']:.3f} "
                f"k4_mse={roll_m['val_rollout_mse_k4']:.4f} rank={val_m['effective_rank']:.1f} "
                f"std={val_m['mean_dim_std']:.3f}/{val_m['min_dim_std']:.3f}",
                flush=True,
            )
        history.append(row)

    # Unified cumulative BN calibration across identical batches (including K=4 rollout)
    calibrate_bn_unified(model, demo_loader, fork_loader, history_size, rollout_steps, device)

    train_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    final_val, val_hits, val_cos, val_cmask = evaluate_ms3_forks(model, sigreg, val_loader, device)
    final_rollout = evaluate_multistep_rollout(model, val_demo_loader, history_size, rollout_steps, device)
    probes = evaluate_same_basis_physical_probes(model, demos_h5, device)
    print(
        f"[ms3_jepa_v2:{mode}] Final | match={final_val['val_branch_match_acc']*100:.2f}% "
        f"(contact={final_val['val_contact_branch_match_acc']*100:.2f}%) cos={final_val['val_fork_diff_cos']:.4f} "
        f"k1..k4={final_rollout['val_rollout_mse_by_step']} | "
        f"6D={probes['probe_6d_cube_xyz_tcp_xyz']['r2_mean']:.4f} "
        f"5D={probes['probe_5d_nondegenerate']['r2_mean']:.4f} "
        f"xy_goal={probes['probe_6d_xy_goal']['r2_mean']:.4f}",
        flush=True,
    )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_path))
    ckpt_sha = sha256_file(ckpt_path)

    return (
        {
            "mode": mode,
            "epochs": epochs,
            "total_steps": global_step,
            "future_transitions_seen": total_future_transitions_seen,
            "verified_aux_sigreg_shape": verified_aux_sig_shape,
            "rollout_steps_bptt": rollout_steps,
            "alpha_fork": eff_alpha,
            "fork_cos_weight": fork_cos_weight if use_fork else 0.0,
            "idm_weight": idm_weight,
            "sigreg_weight": sigreg_weight,
            "lr": lr,
            "train_seconds": round(train_s, 2),
            "peak_vram_mib": round(peak_mib, 1),
            "model_meta": model_meta,
            "epoch1_train_total_loss": history[0]["train_total_loss"],
            "final_train_total_loss": history[-1]["train_total_loss"],
            "final_train_sigreg_share_pct": history[-1]["train_sigreg_share_pct"],
            "final_val": final_val,
            "final_multistep_rollout": final_rollout,
            "physical_probes": probes,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "history": history,
        },
        val_hits,
        val_cos,
        val_cmask,
    )


def build_and_eval_random_vit(
    demo_ds: DemoWindowDataset,
    val_demo_ds: DemoWindowDataset,
    demos_h5: Path,
    train_fork_ds: ManiSkillForkDataset,
    val_fork_ds: ManiSkillForkDataset,
    action_dim: int,
    img_size: int,
    patch_size: int,
    history_size: int,
    rollout_steps: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> Dict[str, Any]:
    """Zero-training Random-ViT control with identical unified BN calibration."""
    set_all_seeds(seed)
    demo_loader = DataLoader(demo_ds, batch_size=48, shuffle=False, drop_last=False, num_workers=2)
    val_demo_loader = DataLoader(val_demo_ds, batch_size=64, shuffle=False, drop_last=False, num_workers=2)
    fork_loader = DataLoader(train_fork_ds, batch_size=32, shuffle=False, drop_last=False, num_workers=2)
    val_loader = DataLoader(val_fork_ds, batch_size=64, shuffle=False, drop_last=False, num_workers=2)

    model, sigreg, model_meta = build_lewm_model(
        action_dim=action_dim,
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=192,
        history_size=history_size,
    )
    model = model.to(device)
    sigreg = sigreg.to(device)
    calibrate_bn_unified(model, demo_loader, fork_loader, history_size, rollout_steps, device)

    final_val, _, _, _ = evaluate_ms3_forks(model, sigreg, val_loader, device)
    final_rollout = evaluate_multistep_rollout(model, val_demo_loader, history_size, rollout_steps, device)
    probes = evaluate_same_basis_physical_probes(model, demos_h5, device)
    print(
        f"[ms3_jepa_v2:random_vit] Zero-train BN-calibrated | match={final_val['val_branch_match_acc']*100:.1f}% "
        f"k4_mse={final_rollout['val_rollout_mse_k4']:.4f} rank={final_val['effective_rank']:.1f} | "
        f"6D={probes['probe_6d_cube_xyz_tcp_xyz']['r2_mean']:.4f} "
        f"5D={probes['probe_5d_nondegenerate']['r2_mean']:.4f} "
        f"xy_goal={probes['probe_6d_xy_goal']['r2_mean']:.4f}",
        flush=True,
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_path))
    ckpt_sha = sha256_file(ckpt_path)
    return {
        "mode": "random_vit_control",
        "train_steps": 0,
        "bn_calibrated": True,
        "model_meta": model_meta,
        "final_val": final_val,
        "final_multistep_rollout": final_rollout,
        "physical_probes": probes,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="JEPA v2 9-Bug Fixed Equal-Budget Fork-JEPA-v2 vs Passive-JEPA-v2")
    parser.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_forks_v2.h5"))
    parser.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos_v2.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v2/exp_b_wm"))
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--demo-batch-size", type=int, default=48)
    parser.add_argument("--fork-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--alpha-fork", type=float, default=0.25)
    parser.add_argument("--fork-cos-weight", type=float, default=0.15)
    parser.add_argument("--idm-weight", type=float, default=0.50)
    parser.add_argument("--sigreg-weight", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=7096)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load raw demo & fork arrays and convert ALL actions to relative joint deltas (Bug #3)
    demo_ds = DemoWindowDataset(
        args.demos_h5, history_size=args.history_size, rollout_steps=args.rollout_steps, train_ep_frac=0.90, split="train"
    )
    val_demo_ds = DemoWindowDataset(
        args.demos_h5, history_size=args.history_size, rollout_steps=args.rollout_steps, train_ep_frac=0.90, split="val"
    )

    with h5py.File(args.forks_h5, "r") as f:
        ctx_px = f["ctx_pixels"][:]
        ctx_act_raw = f["ctx_actions"][:]
        act1_raw = f["act1"][:]
        act2_raw = f["act2"][:]
        fut1_px = f["fut1_pixels"][:]
        fut2_px = f["fut2_pixels"][:]
        fut1_phys = f["fut1_phys"][:]
        fut2_phys = f["fut2_phys"][:]
        ep_ids = f["episode_id"][:]
        env_id = str(f.attrs["env_id"])
        assert "ctx_qpos" in f, f"Bug #3 requires ctx_qpos in {args.forks_h5} for exact relative joint deltas"
        ctx_qpos = f["ctx_qpos"][:]  # (N, H, 9)

    # Convert fork context & branch actions to exact relative joint deltas
    ctx_act_rel = compute_relative_actions(ctx_act_raw, ctx_qpos[:, :-1, :])
    act1_rel = compute_relative_actions(act1_raw, ctx_qpos[:, -1, :])
    act2_rel = compute_relative_actions(act2_raw, ctx_qpos[:, -1, :])

    unique_eps = np.unique(ep_ids)
    n_train_eps = int(len(unique_eps) * 0.78)
    train_ep_set = set(unique_eps[:n_train_eps].tolist())
    tr_mask = np.array([e in train_ep_set for e in ep_ids], dtype=bool)
    va_mask = ~tr_mask

    # Fit ActionStandardScaler STRICTLY on training split (train demos + train forks, zero val leakage!)
    train_demo_end = max(demo_ds.indices) + demo_ds.window_len if demo_ds.indices else 0
    tr_rel_pool = np.concatenate(
        [
            demo_ds.rel_actions[:train_demo_end],
            ctx_act_rel[tr_mask].reshape(-1, ctx_act_rel.shape[-1]),
            act1_rel[tr_mask],
            act2_rel[tr_mask],
        ],
        axis=0,
    )
    action_scaler = ActionStandardScaler.fit(tr_rel_pool)
    demo_ds.set_action_scaler(action_scaler)
    val_demo_ds.set_action_scaler(action_scaler)

    ctx_act_norm = action_scaler.transform(ctx_act_rel)
    act1_norm = action_scaler.transform(act1_rel)
    act2_norm = action_scaler.transform(act2_rel)

    scaler_path = args.out_dir / "action_scaler.json"
    scaler_path.write_text(json.dumps(action_scaler.to_dict(), indent=2), encoding="utf-8")

    train_fork_ds = ManiSkillForkDataset(
        ctx_px[tr_mask], ctx_act_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask],
        fut1_px[tr_mask], fut2_px[tr_mask], fut1_phys[tr_mask], fut2_phys[tr_mask],
    )
    train_passive_ds = UnpairedPassiveTransitionDataset(
        ctx_px[tr_mask], ctx_act_norm[tr_mask], act1_norm[tr_mask], act2_norm[tr_mask],
        fut1_px[tr_mask], fut2_px[tr_mask],
    )
    val_fork_ds = ManiSkillForkDataset(
        ctx_px[va_mask], ctx_act_norm[va_mask], act1_norm[va_mask], act2_norm[va_mask],
        fut1_px[va_mask], fut2_px[va_mask], fut1_phys[va_mask], fut2_phys[va_mask],
    )
    print(
        f"[ms3_jepa_v2] 9-Bug Fixed Equal-Budget Ablation | env={env_id} K_bptt={args.rollout_steps} "
        f"demo_tr_wins={len(demo_ds)} demo_va_wins={len(val_demo_ds)} train_forks={len(train_fork_ds)} "
        f"val_forks={len(val_fork_ds)} sigreg_w={args.sigreg_weight} alpha_fork={args.alpha_fork} idm_w={args.idm_weight}",
        flush=True,
    )

    fork_res, fork_hits, fork_cos, cmask = train_one_condition(
        mode="fork_jepa_v2",
        demo_ds=demo_ds,
        val_demo_ds=val_demo_ds,
        demos_h5=args.demos_h5,
        train_fork_ds=train_fork_ds,
        train_passive_ds=train_passive_ds,
        val_fork_ds=val_fork_ds,
        action_dim=act1_norm.shape[-1],
        img_size=args.img_size,
        patch_size=args.patch_size,
        history_size=args.history_size,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        demo_batch_size=args.demo_batch_size,
        fork_batch_size=args.fork_batch_size,
        lr=args.lr,
        alpha_fork=args.alpha_fork,
        fork_cos_weight=args.fork_cos_weight,
        idm_weight=args.idm_weight,
        sigreg_weight=args.sigreg_weight,
        seed=args.seed,
        device=device,
        ckpt_path=args.out_dir / "fork_jepa_v2_pushcube.safetensors",
    )

    passive_res, pass_hits, pass_cos, _ = train_one_condition(
        mode="passive_jepa_v2",
        demo_ds=demo_ds,
        val_demo_ds=val_demo_ds,
        demos_h5=args.demos_h5,
        train_fork_ds=train_fork_ds,
        train_passive_ds=train_passive_ds,
        val_fork_ds=val_fork_ds,
        action_dim=act1_norm.shape[-1],
        img_size=args.img_size,
        patch_size=args.patch_size,
        history_size=args.history_size,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        demo_batch_size=args.demo_batch_size,
        fork_batch_size=args.fork_batch_size,
        lr=args.lr,
        alpha_fork=0.0,
        fork_cos_weight=0.0,
        idm_weight=args.idm_weight,
        sigreg_weight=args.sigreg_weight,
        seed=args.seed,
        device=device,
        ckpt_path=args.out_dir / "passive_jepa_v2_pushcube.safetensors",
    )

    random_res = build_and_eval_random_vit(
        demo_ds=demo_ds,
        val_demo_ds=val_demo_ds,
        demos_h5=args.demos_h5,
        train_fork_ds=train_fork_ds,
        val_fork_ds=val_fork_ds,
        action_dim=act1_norm.shape[-1],
        img_size=args.img_size,
        patch_size=args.patch_size,
        history_size=args.history_size,
        rollout_steps=args.rollout_steps,
        seed=args.seed,
        device=device,
        ckpt_path=args.out_dir / "random_vit_v2_pushcube.safetensors",
    )

    assert fork_res["future_transitions_seen"] == passive_res["future_transitions_seen"]
    assert fork_res["verified_aux_sigreg_shape"] == passive_res["verified_aux_sigreg_shape"]

    fv = fork_res["final_val"]
    pv = passive_res["final_val"]
    assert fork_res["final_train_total_loss"] < fork_res["epoch1_train_total_loss"], "Fork-JEPA-v2 loss did not decrease"
    assert fv["effective_rank"] >= 10.0, f"Fork-JEPA-v2 collapsed: eff_rank={fv['effective_rank']}"
    assert fv["min_dim_std"] > 0.25, f"Fork-JEPA-v2 dead dim: min_dim_std={fv['min_dim_std']}"

    stats_all = exact_paired_binary_stats(fork_hits, pass_hits)
    stats_contact = exact_paired_binary_stats(fork_hits[cmask], pass_hits[cmask])
    t_cos_all = ttest_rel(fork_cos, pass_cos)
    t_cos_contact = ttest_rel(fork_cos[cmask], pass_cos[cmask])

    ablation = {
        "bugs_fixed": ["Bug1_stop_grad_fork_diff", "Bug2_equal_batch_sigreg_low_weight", "Bug3_stage1_rel_act_standardscaler", "Bug4_k4_bptt_single_encode", "Bug6_fork_branch_idm", "Bug7_focused_fork_step_pred"],
        "equal_future_frame_budget_verified": True,
        "equal_sigreg_batch_verified": True,
        "sigreg_aux_shape": fork_res["verified_aux_sigreg_shape"],
        "future_transitions_per_condition": fork_res["future_transitions_seen"],
        "fork_jepa_v2_val_branch_match_acc": fv["val_branch_match_acc"],
        "passive_jepa_v2_val_branch_match_acc": pv["val_branch_match_acc"],
        "branch_match_acc_gain_pct_pts": stats_all["gain_pct_pts"],
        "branch_match_all_stats": stats_all,
        "fork_jepa_v2_contact_match_acc": fv["val_contact_branch_match_acc"],
        "passive_jepa_v2_contact_match_acc": pv["val_contact_branch_match_acc"],
        "contact_match_acc_gain_pct_pts": stats_contact["gain_pct_pts"],
        "branch_match_contact_stats": stats_contact,
        "fork_jepa_v2_val_fork_diff_cos": fv["val_fork_diff_cos"],
        "passive_jepa_v2_val_fork_diff_cos": pv["val_fork_diff_cos"],
        "fork_diff_cos_gain": round(fv["val_fork_diff_cos"] - pv["val_fork_diff_cos"], 4),
        "fork_diff_cos_paired_t_p": float(t_cos_all.pvalue),
        "contact_fork_diff_cos_paired_t_p": float(t_cos_contact.pvalue),
        "fork_jepa_v2_val_fork_diff_mse": fv["val_fork_diff_mse"],
        "passive_jepa_v2_val_fork_diff_mse": pv["val_fork_diff_mse"],
        "multistep_k4_rollout_mse": {
            "fork_jepa_v2": fork_res["final_multistep_rollout"]["val_rollout_mse_by_step"],
            "passive_jepa_v2": passive_res["final_multistep_rollout"]["val_rollout_mse_by_step"],
            "random_vit": random_res["final_multistep_rollout"]["val_rollout_mse_by_step"],
        },
        "same_basis_probe_comparison": {
            "probe_6d_cube_xyz_tcp_xyz_r2": {
                "fork_jepa_v2": fork_res["physical_probes"]["probe_6d_cube_xyz_tcp_xyz"]["r2_mean"],
                "passive_jepa_v2": passive_res["physical_probes"]["probe_6d_cube_xyz_tcp_xyz"]["r2_mean"],
                "random_vit": random_res["physical_probes"]["probe_6d_cube_xyz_tcp_xyz"]["r2_mean"],
            },
            "probe_6d_per_dim": {
                "fork_jepa_v2": fork_res["physical_probes"]["probe_6d_cube_xyz_tcp_xyz"]["per_dim_named"],
                "passive_jepa_v2": passive_res["physical_probes"]["probe_6d_cube_xyz_tcp_xyz"]["per_dim_named"],
                "random_vit": random_res["physical_probes"]["probe_6d_cube_xyz_tcp_xyz"]["per_dim_named"],
            },
            "probe_5d_nondegenerate_r2": {
                "fork_jepa_v2": fork_res["physical_probes"]["probe_5d_nondegenerate"]["r2_mean"],
                "passive_jepa_v2": passive_res["physical_probes"]["probe_5d_nondegenerate"]["r2_mean"],
                "random_vit": random_res["physical_probes"]["probe_5d_nondegenerate"]["r2_mean"],
            },
            "probe_6d_xy_goal_r2": {
                "fork_jepa_v2": fork_res["physical_probes"]["probe_6d_xy_goal"]["r2_mean"],
                "passive_jepa_v2": passive_res["physical_probes"]["probe_6d_xy_goal"]["r2_mean"],
                "random_vit": random_res["physical_probes"]["probe_6d_xy_goal"]["r2_mean"],
            },
        },
    }
    print(
        f"[ms3_jepa_v2] Equal-Budget v2 DONE | "
        f"All Match: Fork-v2 {fv['val_branch_match_acc']*100:.1f}% vs Passive-v2 {pv['val_branch_match_acc']*100:.1f}% "
        f"(McNemar p={stats_all['mcnemar_exact_p_2sided']:.3e}) | "
        f"Contact: Fork-v2 {fv['val_contact_branch_match_acc']*100:.1f}% vs Passive-v2 {pv['val_contact_branch_match_acc']*100:.1f}% "
        f"(McNemar p={stats_contact['mcnemar_exact_p_2sided']:.3e})",
        flush=True,
    )

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": env_id,
        "unified_action_repeat": int(demo_ds.action_repeat),
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "action_scaler": action_scaler.to_dict(),
        "action_scaler_path": str(scaler_path),
        "split": {
            "demo_train_windows": len(demo_ds),
            "demo_val_windows": len(val_demo_ds),
            "train_forks": len(train_fork_ds),
            "train_passive_unpaired_transitions": len(train_passive_ds),
            "val_forks": len(val_fork_ds),
            "episode_disjoint": True,
            "equal_future_frame_budget": True,
            "equal_sigreg_batch": True,
        },
        "fork_jepa_v2": fork_res,
        "passive_jepa_v2": passive_res,
        "random_vit_control": random_res,
        "ablation_comparison": ablation,
    }
    out_json = args.out_dir / "ms3_fork_jepa_v2_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ms3_jepa_v2] Saved {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
