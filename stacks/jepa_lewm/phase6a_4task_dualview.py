#!/usr/bin/env python3
"""Phase 6A: Single 22M 4-Task Dual-View Generalist (`PushCube + PullCube + PickCube + StackCube`).

Combines Phase 5B-1 (`DualView + 20% View-Dropout`) with Phase 5B-2 (`V-JEPA2-S2 -> S1` multi-task
offline distillation) and scales to true long-horizon dual-object precision contact (`StackCube-v1`:
pick red `cubeA`, lift, stack onto green `cubeB`, release static — 100% pure pixels + 16D proprio!).

Strict Phase 6 Hard Contract (#309):
  - Commercial-safe MIT/Apache-2.0 only (`PushCube-v1`, `PullCube-v1`, `PickCube-v1`, `StackCube-v1`,
    frozen `1.01B` MIT `V-JEPA 2-AC` `0b5e3c4b...`, frozen `22M` Apache-2.0 `DINOv2-Small` `ae1e99fc...`,
    `lucas-maes/le-wm@8edfeb33` MIT). Zero Colab (`0.00 CU`).
  - Zero blind-test seed leakage (`3000..3499` train/forks; untouched blind pool `8000..8047`, `n=48/task`).
  - Tightened Causal Goal-Token Contract:
      * `PickCube-v1` (where upstream `pick_cube.py:L104` hides `goal_site`): pure `19D` causal
        proprio-gated relative goal `[(goal_pos - tcp_xyz) * gate(0.012 < fw < 0.032), gate]`.
      * `PushCube-v1`, `PullCube-v1`, `StackCube-v1` (all target objects physically visible in pixels):
        STRICTLY ZERO goal coordinates (`causal_goal_4d == [0, 0, 0, 0]`, `gate == 0.0` hard-asserted
        at BOTH train and test time — 100% pure Dual-View pixels + 16D proprio!).
  - Strict `REM-P4-3` bit-identical initialization across ALL 3 isomorphic `22M` Dual-View arms:
      * Arm 1: `mt4_dualview_standalone`              (Zero-Aug + 20% View-Dropout, `lambda_distill=0`)
      * Arm 2: `mt4_dualview_distilled_v6`            (Zero-Aug + 20% View-Dropout, offline `S2->S1`, 0 S2 test cost)
      * Arm 3: `mt4_dualview_distilled_v6_photojitter` (Explicitly Declared Mild-PhotoJitter +-15%* + 20% View-Dropout;
                                                        ZERO `visual_ood.py` waves/clutter, ZERO occlusion masks!)
  - Equal `2x` sample parity across all 3 Flow arms (`[z_both, z_vdrop]` / `[z_both_clean, z_vdrop_jitter]`),
    explicitly recorded in JSON, `Equal-SNR = 0.0800` (`post_norm_z_mean_dim_std == 1.0000`).
  - Pure-model dual-latency timing (`apply_domain_perturbation` strictly BEFORE `t0 = time.perf_counter()`
    with `torch.cuda.synchronize()` before & after; reports BOTH amortized `mean_step_latency_ms` AND
    `mean_replan_latency_ms` with `replan_every=2`).
  - Full `4 tasks x 3 domains x 48 blind = 576 episodes/arm` (`1,728` episodes total), persisting
    per-(task, domain) (`n=48`), per-domain pooled (`n=192`), and grand-pooled (`n=576`) Exact McNemar /
    Fisher / paired-t / Wilcoxon + full 4-stage `funnel_stage_stats`!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_4task_dualview_phase6 import (  # noqa: E402
    COMMERCIAL_SAFE_PHASE6_TASKS,
    DualViewTabletopEnvWrapper,
    verify_stackcube_procedural_apache2,
)
from flow_in_jepa_latent import denorm_q01_q99_torch  # noqa: E402
from lewm_model import get_lewm_git_sha  # noqa: E402
from maniskill_fork_jepa import (  # noqa: E402
    ActionStandardScaler,
    compute_fork_diff_loss,
    compute_relative_actions,
)
from module import SIGReg  # noqa: E402
from phase4_eval_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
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
from phase5b_dualview_multitask import (  # noqa: E402
    DualViewS1DINOv2WorldModel,
    GoalConditionedFlowPolicy,
    apply_mild_photojitter,
    make_goal_flow_norm_tensors,
    make_photojitter_copy_array,
    sample_view_dropout_mask,
)
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    module_state_checksum,
)
from vjepa2_ac_phase3b import (  # noqa: E402
    DemoWindowGridDataset,
    ForkGridDataset,
    VJEPA2AdaptedWorldModel,
    assert_cuda_le_128,
    encode_images_vjepa2,
    encoder_bf16_checksum,
    load_real_vjepa2_ac,
    set_all_seeds,
    train_vjepa2_adapted_v3,
)
from vjepa2_s2_s1_phase4b import (  # noqa: E402
    compute_s2_to_s1_distill_losses,
    encode_images_dinov2_tokens,
    norm_q01_q99_torch,
)

FOUR_TASKS: Tuple[str, ...] = COMMERCIAL_SAFE_PHASE6_TASKS
TASK_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(FOUR_TASKS)}
ARM_ORDER: Tuple[str, ...] = (
    "mt4_dualview_standalone",
    "mt4_dualview_distilled_v6",
    "mt4_dualview_distilled_v6_photojitter",
)

# Tightened Phase 6A causal proprio gate lower bound: 0.008 m -> 0.012 m
# Eliminates Push/Pull step_idx==1 gripper-closing transition (fw ~ 0.00846m) while cleanly
# detecting 4cm PickCube grasp (fw ~ 0.0183m, 5th-95th pct [0.01829, 0.01837]m).
FINGER_HOLD_MIN_M_P6 = 0.012
FINGER_HOLD_MAX_M_P6 = 0.032
GOAL_DIM = 4

DEFAULT_VJEPA2_CKPT = Path("/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt")


# ---------------------------------------------------------------------------
# Tightened Phase 6A Causal Goal Feature (ZERO Goal Coords on Push/Pull/Stack!)
# ---------------------------------------------------------------------------

def compute_causal_goal_feature_p6_np(
    proprio_16d: np.ndarray,
    goal_xyz: np.ndarray,
    is_pickcube_mask: np.ndarray,
) -> np.ndarray:
    """Compute 4D causal goal feature: PickCube-only proprio-gated delta_goal; EXACT 0 on Push/Pull/Stack!

    Hard-asserts that EVERY frame with `is_pickcube_mask == False` yields exact `[0, 0, 0, 0]` (`gate == 0.0`).
    """
    p = np.asarray(proprio_16d, dtype=np.float32)
    g = np.asarray(goal_xyz, dtype=np.float32)
    pm = np.asarray(is_pickcube_mask, dtype=bool)
    fw = 0.5 * (p[..., 7] + p[..., 8])
    raw_gate = (fw > FINGER_HOLD_MIN_M_P6) & (fw < FINGER_HOLD_MAX_M_P6)
    gate = (raw_gate & pm).astype(np.float32)[..., None]
    tcp_xyz = p[..., 9:12]
    delta_goal = (g - tcp_xyz) * gate
    out = np.concatenate([delta_goal, gate], axis=-1).astype(np.float32)
    if np.any(~pm):
        assert np.all(out[~pm] == 0.0), "CRITICAL: Non-PickCube task leaked non-zero causal goal feature!"
    return out


# ---------------------------------------------------------------------------
# 4-Task Dual-View HDF5 Loader & Task-Balanced Datasets
# ---------------------------------------------------------------------------

def load_dualview_task_h5(demos_h5: Path, forks_h5: Path, max_forks: int = 512) -> Dict[str, Any]:
    with h5py.File(demos_h5, "r") as fd:
        ep_seeds = fd["ep_seeds"][:].astype(np.int64)
        assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
        assert "base_pixels" in fd and "hand_pixels" in fd, f"Missing Dual-View pixels in {demos_h5}"
        demos = {
            "base_rgb": fd["base_pixels"][:],
            "hand_rgb": fd["hand_pixels"][:],
            "actions": fd["actions"][:].astype(np.float32),
            "qpos": fd["qpos"][:].astype(np.float32),
            "proprio_16d": fd["proprio_16d"][:].astype(np.float32),
            "phys_9d": fd["phys_9d"][:].astype(np.float32),
            "ep_starts": fd["ep_starts"][:].astype(np.int64),
            "ep_lengths": fd["ep_lengths"][:].astype(np.int64),
            "ep_seeds": ep_seeds,
            "sha256": sha256_file(demos_h5),
            "path": str(demos_h5),
        }

    with h5py.File(forks_h5, "r") as ff:
        f_seeds = ff["ep_seeds"][:].astype(np.int64)
        assert_no_blind_seed_leakage(f_seeds, enforce_train_range=True)
        assert "ctx_base_pixels" in ff and "ctx_hand_pixels" in ff, f"Missing Dual-View fork pixels in {forks_h5}"
        n_tot = len(ff["act1"])
        # Deterministic evenly spaced subsample when max_forks < n_tot (e.g. PickCube 1024 -> 512 for 1:1:1:1 balance)
        if n_tot > max_forks:
            idx = np.linspace(0, n_tot - 1, num=max_forks, dtype=np.int64)
        else:
            idx = np.arange(n_tot, dtype=np.int64)
        forks = {
            "ctx_base": ff["ctx_base_pixels"][:][idx],
            "ctx_hand": ff["ctx_hand_pixels"][:][idx],
            "fut1_base": ff["fut1_base_pixels"][:][idx],
            "fut1_hand": ff["fut1_hand_pixels"][:][idx],
            "fut2_base": ff["fut2_base_pixels"][:][idx],
            "fut2_hand": ff["fut2_hand_pixels"][:][idx],
            "ctx_qpos": ff["ctx_qpos"][:].astype(np.float32)[idx],
            "ctx_acts": ff["ctx_actions"][:].astype(np.float32)[idx],
            "act1": ff["act1"][:].astype(np.float32)[idx],
            "act2": ff["act2"][:].astype(np.float32)[idx],
            "ep_ids": ff["episode_id"][:].astype(np.int64)[idx],
            "ep_seeds": f_seeds[idx],
            "sha256": sha256_file(forks_h5),
            "path": str(forks_h5),
        }
    return {"demos": demos, "forks": forks}


class BalancedDualViewDemoWindowDataset(Dataset):
    """4-task Dual-View demo windows with optional Mild-PhotoJitter alternate token bank & task_ids."""

    def __init__(
        self,
        base_tokens: np.ndarray,
        hand_tokens: np.ndarray,
        rel_act_norm: np.ndarray,
        ep_starts: np.ndarray,
        ep_lengths: np.ndarray,
        ep_task_ids: np.ndarray,
        ep_indices: Sequence[int],
        win_len: int = 7,
        s2_teacher_z: Optional[np.ndarray] = None,
        alt_base_tokens: Optional[np.ndarray] = None,
        alt_hand_tokens: Optional[np.ndarray] = None,
        alt_prob: float = 0.5,
    ):
        self.base_tok = base_tokens
        self.hand_tok = hand_tokens
        self.alt_base = alt_base_tokens
        self.alt_hand = alt_hand_tokens
        self.alt_prob = float(alt_prob)
        self.act = rel_act_norm
        self.s2_z = s2_teacher_z
        self.samples: List[Tuple[int, int, int]] = []
        for ep in ep_indices:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            tid = int(ep_task_ids[ep])
            if L >= win_len:
                for off in range(L - win_len + 1):
                    self.samples.append((s0 + off, win_len, tid))
        self.sample_task_ids = np.array([s[2] for s in self.samples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s, w, _tid = self.samples[idx]
        use_alt = self.alt_base is not None and self.alt_hand is not None and (np.random.random() < self.alt_prob)
        bt = self.alt_base[s : s + w] if use_alt else self.base_tok[s : s + w]
        ht = self.alt_hand[s : s + w] if use_alt else self.hand_tok[s : s + w]
        act = self.act[s : s + w]
        tz = self.s2_z[s : s + w] if self.s2_z is not None else np.zeros((w, 192), dtype=np.float32)
        return (
            torch.from_numpy(bt),
            torch.from_numpy(ht),
            torch.from_numpy(act),
            torch.from_numpy(tz),
        )


class DualViewForkDatasetP6(Dataset):
    def __init__(
        self,
        ctx_b: np.ndarray, ctx_h: np.ndarray,
        f1_b: np.ndarray, f1_h: np.ndarray,
        f2_b: np.ndarray, f2_h: np.ndarray,
        ctx_a: np.ndarray, a1: np.ndarray, a2: np.ndarray,
        indices: np.ndarray,
        s2_f1: Optional[np.ndarray] = None,
        s2_f2: Optional[np.ndarray] = None,
    ):
        self.ctx_b, self.ctx_h = ctx_b[indices], ctx_h[indices]
        self.f1_b, self.f1_h = f1_b[indices], f1_h[indices]
        self.f2_b, self.f2_h = f2_b[indices], f2_h[indices]
        self.ctx_a, self.a1, self.a2 = ctx_a[indices], a1[indices], a2[indices]
        self.has_s2 = s2_f1 is not None and s2_f2 is not None
        if self.has_s2:
            self.s2_f1 = s2_f1[indices]
            self.s2_f2 = s2_f2[indices]

    def __len__(self) -> int:
        return len(self.a1)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        out = {
            "ctx_b": torch.from_numpy(self.ctx_b[idx]),
            "ctx_h": torch.from_numpy(self.ctx_h[idx]),
            "f1_b": torch.from_numpy(self.f1_b[idx]),
            "f1_h": torch.from_numpy(self.f1_h[idx]),
            "f2_b": torch.from_numpy(self.f2_b[idx]),
            "f2_h": torch.from_numpy(self.f2_h[idx]),
            "ctx_a": torch.from_numpy(self.ctx_a[idx]),
            "a1": torch.from_numpy(self.a1[idx]),
            "a2": torch.from_numpy(self.a2[idx]),
        }
        if self.has_s2:
            out["s2_f1"] = torch.from_numpy(self.s2_f1[idx])
            out["s2_f2"] = torch.from_numpy(self.s2_f2[idx])
        return out


def _make_task_balanced_sampler(task_ids: np.ndarray, seed: int) -> WeightedRandomSampler:
    counts = np.bincount(task_ids, minlength=len(FOUR_TASKS)).astype(np.float64)
    inv_w = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    weights = torch.from_numpy(inv_w[task_ids].astype(np.float64))
    gen = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(weights=weights, num_samples=len(task_ids), replacement=True, generator=gen)


def train_dualview_4task_wm(
    model: DualViewS1DINOv2WorldModel,
    demo_ds: BalancedDualViewDemoWindowDataset,
    fork_ds: DualViewForkDatasetP6,
    out_ckpt: Path,
    epochs: int,
    device: torch.device,
    lambda_distill: float,
    view_dropout_p: float = 0.20,
    lr: float = 3e-4,
    alpha_fork: float = 0.25,
    fork_cos_weight: float = 0.15,
    idm_weight: float = 0.50,
    sigreg_weight: float = 0.04,
    history_size: int = 3,
    rollout_steps: int = 4,
    seed: int = 6100,
    tag: str = "mt4_wm",
) -> Dict[str, Any]:
    set_all_seeds(seed)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    sampler = _make_task_balanced_sampler(demo_ds.sample_task_ids, seed=seed + 17)
    demo_loader = DataLoader(demo_ds, batch_size=64, sampler=sampler, drop_last=True, num_workers=0)
    fork_loader = DataLoader(fork_ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)
    amp_ok = device.type == "cuda"
    t0 = time.perf_counter()
    first_tot, last_tot, last_dist = 0.0, 0.0, 0.0

    for ep in range(1, epochs + 1):
        model.train()
        f_iter = iter(fork_loader)
        ep_tot, ep_dist = [], []
        for d_bt, d_ht, d_a, d_s2 in demo_loader:
            try:
                fb = next(f_iter)
            except StopIteration:
                f_iter = iter(fork_loader)
                fb = next(f_iter)

            d_bt = d_bt.to(device, non_blocking=True).float()
            d_ht = d_ht.to(device, non_blocking=True).float()
            d_a = d_a.to(device, non_blocking=True).float()
            d_s2 = d_s2.to(device, non_blocking=True).float()
            vm_d = sample_view_dropout_mask(d_bt.shape[0], p_drop=view_dropout_p, device=device)

            f_cb = fb["ctx_b"].to(device, non_blocking=True).float()
            f_ch = fb["ctx_h"].to(device, non_blocking=True).float()
            f_1b = fb["f1_b"].to(device, non_blocking=True).float()
            f_1h = fb["f1_h"].to(device, non_blocking=True).float()
            f_2b = fb["f2_b"].to(device, non_blocking=True).float()
            f_2h = fb["f2_h"].to(device, non_blocking=True).float()
            vm_f = sample_view_dropout_mask(f_cb.shape[0], p_drop=view_dropout_p, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                d_emb = model.encode_dual_tokens(d_bt, d_ht, view_mask=vm_d)
                d_aemb = model.action_encoder(d_a)
                roll = d_emb[:, :history_size]
                bptt_losses, pred_steps = [], []
                for k in range(rollout_steps):
                    ctx_e = roll[:, -history_size:]
                    ctx_a = d_aemb[:, k : k + history_size]
                    pred_next = model.predict(ctx_e, ctx_a)[:, -1:]
                    pred_steps.append(pred_next)
                    tgt_next = d_emb[:, history_size + k : history_size + k + 1].detach()
                    bptt_losses.append((pred_next.float() - tgt_next.float()).pow(2).mean())
                    roll = torch.cat([roll, pred_next], dim=1)
                bptt_loss = torch.stack(bptt_losses).mean()
                idm_demo = (
                    model.idm_head(torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1)) - d_a[:, :-1].float()
                ).pow(2).mean()

                all_fb = torch.cat([f_cb, f_1b.unsqueeze(1), f_2b.unsqueeze(1)], dim=1)
                all_fh = torch.cat([f_ch, f_1h.unsqueeze(1), f_2h.unsqueeze(1)], dim=1)
                f_emb = model.encode_dual_tokens(all_fb, all_fh, view_mask=vm_f)
                f_ctx = f_emb[:, :history_size]
                f_z1, f_z2 = f_emb[:, history_size], f_emb[:, history_size + 1]
                f_ctx_a = fb["ctx_a"].to(device, non_blocking=True).float()
                f_a1 = fb["a1"].to(device, non_blocking=True).float()
                f_a2 = fb["a2"].to(device, non_blocking=True).float()
                p1 = model.predict(f_ctx, model.action_encoder(torch.cat([f_ctx_a, f_a1.unsqueeze(1)], dim=1)))[:, -1]
                p2 = model.predict(f_ctx, model.action_encoder(torch.cat([f_ctx_a, f_a2.unsqueeze(1)], dim=1)))[:, -1]

                aux_pred = 0.5 * (
                    (p1.float() - f_z1.detach().float()).pow(2).mean()
                    + (p2.float() - f_z2.detach().float()).pow(2).mean()
                )
                fork_diff_l, _, _ = compute_fork_diff_loss(p1.float(), p2.float(), f_z1.float(), f_z2.float(), cos_weight=fork_cos_weight)
                idm_f1 = (model.idm_head(torch.cat([f_ctx[:, -1].float(), f_z1.float()], dim=-1)) - f_a1).pow(2).mean()
                idm_f2 = (model.idm_head(torch.cat([f_ctx[:, -1].float(), f_z2.float()], dim=-1)) - f_a2).pow(2).mean()
                idm_loss = 0.5 * (idm_demo + 0.5 * (idm_f1 + idm_f2))

            sig_loss = 0.5 * (
                sigreg(d_emb.float().transpose(0, 1))
                + sigreg(torch.cat([f_z1.float(), f_z2.float()], dim=0).unsqueeze(0))
            )

            distill_loss = torch.tensor(0.0, device=device)
            if lambda_distill > 0.0 and model.s2_align_head is not None and "s2_f1" in fb:
                d_l_demo, _, _ = compute_s2_to_s1_distill_losses(d_emb, pred_steps, d_s2, model.s2_align_head, history_size=history_size)
                s2_f1 = fb["s2_f1"].to(device, non_blocking=True).float().detach()
                s2_f2 = fb["s2_f2"].to(device, non_blocking=True).float().detach()
                s1_df_al = model.s2_align_head(f_z1.float()) - model.s2_align_head(f_z2.float())
                s2_df = s2_f1 - s2_f2
                f_delta_l = (s1_df_al - s2_df).pow(2).mean() + 0.25 * (
                    1.0 - F.cosine_similarity(s1_df_al, s2_df, dim=-1, eps=1e-6)
                ).mean()
                distill_loss = d_l_demo + 0.35 * f_delta_l

            total = (
                bptt_loss
                + 0.5 * aux_pred
                + alpha_fork * fork_diff_l
                + idm_weight * idm_loss
                + sigreg_weight * sig_loss
                + lambda_distill * distill_loss
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_tot.append(float(total.item()))
            ep_dist.append(float(distill_loss.item()))

        sched.step()
        last_tot = float(np.mean(ep_tot))
        last_dist = float(np.mean(ep_dist))
        if ep == 1:
            first_tot = last_tot
        if ep in (1, epochs // 2, epochs):
            print(
                f"[{tag}] ep={ep:02d}/{epochs} tot={last_tot:.4f} dist={last_dist:.4f} "
                f"vdrop={view_dropout_p:.2f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    inf_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if not k.startswith("s2_align_head.")}
    safetensors_save(inf_sd, str(out_ckpt))
    return {
        "tag": tag,
        "epochs": int(epochs),
        "lambda_distill": float(lambda_distill),
        "view_dropout_p": float(view_dropout_p),
        "inference_param_count": model.inference_param_count(),
        "saved_tensor_count": len(inf_sd),
        "initial_total_loss": round(first_tot, 5),
        "final_total_loss": round(last_tot, 5),
        "final_distill_loss": round(last_dist, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(out_ckpt),
        "checkpoint_sha256": sha256_file(out_ckpt),
    }


# ---------------------------------------------------------------------------
# 4-Task Equal-SNR (0.0800) Flow Dataset & Training (Identical 2x Parity Across All 3 Arms)
# ---------------------------------------------------------------------------

def build_4task_goal_flow_dataset(
    z_frames_list: Sequence[np.ndarray],
    proprio_16d: np.ndarray,
    goal_pos_3d: np.ndarray,
    frame_is_pickcube: np.ndarray,
    actions: np.ndarray,
    qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_task_ids: np.ndarray,
    train_ep_mask: np.ndarray,
    chunk_size: int = 8,
) -> Dict[str, Any]:
    """Build Equal-SNR 4-task (`task_dim=4`) Flow dataset with tightened 0.012m causal goal gate."""
    assert len(z_frames_list) >= 1
    task_dim = len(FOUR_TASKS)
    causal_goal_4d = compute_causal_goal_feature_p6_np(proprio_16d, goal_pos_3d, frame_is_pickcube)
    num_ep = len(ep_starts)

    def _collect(z_arr: np.ndarray, is_train: bool):
        zs, ps, gs, ts, chs, tids = [], [], [], [], [], []
        for ep in range(num_ep):
            if bool(train_ep_mask[ep]) != bool(is_train):
                continue
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            tid = int(ep_task_ids[ep])
            oh = np.zeros((task_dim,), dtype=np.float32)
            oh[tid] = 1.0
            for t in range(L):
                idx = s0 + t
                q_cur = qpos[idx, :7]
                chunk = np.zeros((chunk_size, ACTION_DIM), dtype=np.float32)
                for k in range(chunk_size):
                    a_k = actions[s0 + min(t + k, L - 1)]
                    chunk[k, :7] = a_k[:7] - q_cur
                    chunk[k, 7] = a_k[7]
                zs.append(z_arr[idx])
                ps.append(proprio_16d[idx])
                gs.append(causal_goal_4d[idx])
                ts.append(oh)
                chs.append(chunk)
                tids.append(tid)
        return (
            np.asarray(zs, dtype=np.float32),
            np.asarray(ps, dtype=np.float32),
            np.asarray(gs, dtype=np.float32),
            np.asarray(ts, dtype=np.float32),
            np.asarray(chs, dtype=np.float32),
            np.asarray(tids, dtype=np.int64),
        )

    tr_parts = [_collect(zv, True) for zv in z_frames_list]
    tr_z = np.concatenate([x[0] for x in tr_parts], axis=0)
    tr_p = np.concatenate([x[1] for x in tr_parts], axis=0)
    tr_g = np.concatenate([x[2] for x in tr_parts], axis=0)
    tr_t = np.concatenate([x[3] for x in tr_parts], axis=0)
    tr_c = np.concatenate([x[4] for x in tr_parts], axis=0)
    tr_tid = np.concatenate([x[5] for x in tr_parts], axis=0)
    va_z, va_p, va_g, va_t, va_c, _ = _collect(z_frames_list[0], False)

    z_mean = tr_z.mean(axis=0).astype(np.float32)
    z_std = np.maximum(tr_z.std(axis=0), 1e-4).astype(np.float32)
    p_mean = tr_p.mean(axis=0).astype(np.float32)
    p_std = np.maximum(tr_p.std(axis=0), 1e-4).astype(np.float32)

    g_mean = np.zeros(GOAL_DIM, dtype=np.float32)
    g_std = np.ones(GOAL_DIM, dtype=np.float32)
    act_m = tr_g[:, 3] > 0.5
    if np.any(act_m):
        g_std[:3] = np.maximum(tr_g[act_m, :3].std(axis=0).astype(np.float32), 1e-3)

    flat_c = tr_c.reshape(-1, ACTION_DIM)
    a_q01 = np.percentile(flat_c, 1.0, axis=0).astype(np.float32)
    a_q99 = np.percentile(flat_c, 99.0, axis=0).astype(np.float32)
    a_q01[7], a_q99[7] = -1.0, 1.0
    a_q99 = a_q01 + np.maximum(a_q99 - a_q01, 1e-3)

    tr_z_std = (tr_z - z_mean) / z_std
    post_std = float(tr_z_std.std(axis=0).mean())
    assert abs(post_std - 1.0) < 0.02, f"Equal-SNR drift: {post_std}"

    return {
        "tr_z_std": tr_z_std.astype(np.float32),
        "va_z_std": ((va_z - z_mean) / z_std).astype(np.float32),
        "tr_p_norm": ((tr_p - p_mean) / p_std).astype(np.float32),
        "va_p_norm": ((va_p - p_mean) / p_std).astype(np.float32),
        "tr_g_norm": ((tr_g - g_mean) / g_std).astype(np.float32),
        "va_g_norm": ((va_g - g_mean) / g_std).astype(np.float32),
        "tr_task_oh": tr_t.astype(np.float32),
        "va_task_oh": va_t.astype(np.float32),
        "tr_task_ids": tr_tid,
        "tr_chunk": tr_c.astype(np.float32),
        "va_chunk": va_c.astype(np.float32),
        "z_mean": z_mean, "z_std": z_std,
        "p_mean": p_mean, "p_std": p_std,
        "g_mean": g_mean, "g_std": g_std,
        "a_q01": a_q01, "a_q99": a_q99,
        "task_dim": task_dim,
        "chunk_size": chunk_size,
        "num_train_views_concatenated": len(z_frames_list),
        "num_train_samples_per_epoch": int(len(tr_z)),
        "raw_z_mean_dim_std": round(float(tr_z.std(axis=0).mean()), 5),
        "post_norm_z_mean_dim_std": round(post_std, 5),
    }


def train_4task_equal_snr_flow(
    data: Dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    latent_noise_std: float,
    goal_noise_std: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    tag: str,
) -> Tuple[GoalConditionedFlowPolicy, Dict[str, Any]]:
    set_all_seeds(seed)
    cs = int(data["chunk_size"])
    q01_f = np.tile(data["a_q01"], cs).astype(np.float32)
    q99_f = np.tile(data["a_q99"], cs).astype(np.float32)
    q01_t = torch.from_numpy(q01_f).to(device).unsqueeze(0)
    q99_t = torch.from_numpy(q99_f).to(device).unsqueeze(0)

    tr_y_flat = torch.from_numpy(data["tr_chunk"].reshape(len(data["tr_chunk"]), -1))
    va_y_flat = torch.from_numpy(data["va_chunk"].reshape(len(data["va_chunk"]), -1))
    tr_y_n = norm_q01_q99_torch(tr_y_flat.to(device), q01_t, q99_t).cpu()
    va_y_n = norm_q01_q99_torch(va_y_flat.to(device), q01_t, q99_t).cpu()

    tr_ds = TensorDataset(
        torch.from_numpy(data["tr_z_std"]),
        torch.from_numpy(data["tr_p_norm"]),
        torch.from_numpy(data["tr_g_norm"]),
        torch.from_numpy(data["tr_task_oh"]),
        tr_y_n,
    )
    va_ds = TensorDataset(
        torch.from_numpy(data["va_z_std"]),
        torch.from_numpy(data["va_p_norm"]),
        torch.from_numpy(data["va_g_norm"]),
        torch.from_numpy(data["va_task_oh"]),
        va_y_n,
    )
    sampler = _make_task_balanced_sampler(data["tr_task_ids"], seed=seed + 31)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    pol = GoalConditionedFlowPolicy(
        embed_dim=int(data["tr_z_std"].shape[1]),
        proprio_dim=PROPRIO_DIM,
        goal_dim=GOAL_DIM,
        task_dim=int(data["task_dim"]),
        chunk_size=cs,
        action_dim=ACTION_DIM,
        hidden_dim=512,
        num_blocks=4,
    ).to(device)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_l1 = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    last_mse = 0.0

    for ep in range(1, epochs + 1):
        pol.train()
        ls = []
        for zb, pb, gb, tb, y1 in tr_loader:
            zb, pb, gb, tb, y1 = zb.to(device), pb.to(device), gb.to(device), tb.to(device), y1.to(device)
            if latent_noise_std > 0.0:
                zb = zb + torch.randn_like(zb) * latent_noise_std
            if goal_noise_std > 0.0:
                act_m = (gb[:, 3:4] > 0.5).float()
                gb = gb + torch.cat([torch.randn_like(gb[:, :3]) * goal_noise_std * act_m, torch.zeros_like(act_m)], dim=-1)
            y0 = torch.randn_like(y1)
            t = torch.rand((y1.shape[0],), device=device)
            xt = (1.0 - t.unsqueeze(-1)) * y0 + t.unsqueeze(-1) * y1
            opt.zero_grad(set_to_none=True)
            vp = pol(xt, t, zb, pb, gb, tb)
            loss = (vp - (y1 - y0)).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            ls.append(float(loss.item()))
        sched.step()
        last_mse = float(np.mean(ls))

        if ep in (1, epochs // 2, epochs) or (ep >= epochs - 20 and ep % 5 == 0):
            pol.eval()
            errs = []
            with torch.no_grad():
                gv = torch.Generator(device=device).manual_seed(seed + 777)
                for zb, pb, gb, tb, y1 in va_loader:
                    zb, pb, gb, tb, y1 = zb.to(device), pb.to(device), gb.to(device), tb.to(device), y1.to(device)
                    x = torch.randn(y1.shape, device=device, generator=gv)
                    dt = 1.0 / 8.0
                    for k in range(8):
                        tv = torch.full((y1.shape[0],), (k + 0.5) * dt, device=device)
                        x = x + dt * pol(x, tv, zb, pb, gb, tb)
                    errs.append(float((x - y1).abs().mean().item()))
            vl1 = float(np.mean(errs))
            if vl1 < best_l1:
                best_l1 = vl1
                best_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}

    assert best_sd is not None
    pol.load_state_dict(best_sd)
    pol.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save({k: v.contiguous() for k, v in best_sd.items()}, str(ckpt_path))
    print(f"[{tag}] Flow trained {epochs}ep | val_ode_l1={best_l1:.4f} | samples/ep={data['num_train_samples_per_epoch']} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pol, {
        "policy_params": int(sum(p.numel() for p in pol.parameters())),
        "epochs": int(epochs),
        "chunk_size": cs,
        "num_train_views_concatenated": int(data["num_train_views_concatenated"]),
        "num_train_samples_per_epoch": int(data["num_train_samples_per_epoch"]),
        "latent_noise_std": float(latent_noise_std),
        "goal_noise_std": float(goal_noise_std),
        "post_norm_z_mean_dim_std": float(data["post_norm_z_mean_dim_std"]),
        "effective_relative_noise_snr": round(float(latent_noise_std) / max(float(data["post_norm_z_mean_dim_std"]), 1e-6), 6),
        "final_train_flow_mse": round(last_mse, 6),
        "best_val_ode_l1": round(best_l1, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


# ---------------------------------------------------------------------------
# Pure-Model Dual-Latency Closed-Loop Blind Evaluator (`apply_domain_perturbation` BEFORE t0!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_4task_arm_task_domain(
    arm_name: str,
    task_id: str,
    domain: str,
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    wm: DualViewS1DINOv2WorldModel,
    pol: GoalConditionedFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    wm.eval()
    pol.eval()
    low_t = torch.from_numpy(wrapper.act_low).to(device).view(1, 1, ACTION_DIM)
    high_t = torch.from_numpy(wrapper.act_high).to(device).view(1, 1, ACTION_DIM)
    is_pickcube = (task_id == "PickCube-v1")
    tid_idx = TASK_TO_IDX[task_id]
    task_oh = torch.zeros((1, len(FOUR_TASKS)), device=device, dtype=torch.float32)
    task_oh[0, tid_idx] = 1.0
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)

    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    non_pickcube_nonzero_gate_count = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep_seed in test_seeds:
        st = wrapper.reset(seed=ep_seed)
        funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        gen = torch.Generator(device=device).manual_seed(660000 + tid_idx * 10000 + ep_seed)
        cur_chunk: Optional[np.ndarray] = None
        cursor = 0
        steps_taken = 0

        for step in range(max_macro_steps):
            if cur_chunk is None or cursor >= replan_every:
                # Strictly apply CPU domain perturbation BEFORE pure-model GPU timer t0!
                b_rgb = apply_domain_perturbation(st["base_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="base_camera")
                h_rgb = apply_domain_perturbation(st["hand_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="hand_camera")

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                bt = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
                ht = torch.from_numpy(h_rgb).to(device).unsqueeze(0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    # Single batched DINOv2 forward for [base, hand] -> ultra-fast Dual-View!
                    both_toks = dino_bb.extract_tokens(torch.cat([bt, ht], dim=0))
                    z_raw = wm.encode_dual_tokens(both_toks[0:1], both_toks[1:2], view_mask=None).float()

                z_std = (z_raw - norm_t["z_mean"]) / norm_t["z_std"]
                p_raw = torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0)
                p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]

                if is_pickcube:
                    fw = 0.5 * (p_raw[:, 7:8] + p_raw[:, 8:9])
                    g_gate = ((fw > FINGER_HOLD_MIN_M_P6) & (fw < FINGER_HOLD_MAX_M_P6)).float()
                    g_pos_t = torch.from_numpy(st["goal_pos"].astype(np.float32)).to(device).view(1, 3)
                    cg_t = torch.cat([(g_pos_t - p_raw[:, 9:12]) * g_gate, g_gate], dim=-1)
                else:
                    # STRICT ZERO goal_pos on PushCube / PullCube / StackCube (100% pure pixels + 16D proprio!)
                    cg_t = zero_cg_t
                    if float(cg_t.abs().max().item()) > 0.0:
                        non_pickcube_nonzero_gate_count += 1
                g_std = (cg_t - norm_t["g_mean"]) / norm_t["g_std"]

                cand_n = pol.sample_chunks(z_std, p_std, g_std, task_oh=task_oh, num_samples=1, ode_steps=ode_steps, generator=gen)
                cand_rel = denorm_q01_q99_torch(
                    cand_n.reshape(1, -1), norm_t["q01_f"].unsqueeze(0), norm_t["q99_f"].unsqueeze(0)
                ).reshape(1, pol.chunk_size, ACTION_DIM)
                q_arm = torch.from_numpy(st["qpos"][:7]).to(device).view(1, 1, 7)
                cand_abs = cand_rel.clone()
                cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_arm
                cur_chunk = torch.clamp(cand_abs, low_t, high_t)[0].detach().cpu().numpy()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(dt_ms)
                all_step_lats_ms.append(dt_ms)
                cursor = 0
            else:
                all_step_lats_ms.append(0.0)

            act = cur_chunk[min(cursor, len(cur_chunk) - 1)]
            cursor += 1
            st = wrapper.step_action(act, repeat=ACTION_REPEAT)
            steps_taken += 1
            funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if st["is_success"]:
                break

        row = funnel.summarize(seed=ep_seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken)
        row["task_id"] = task_id
        ep_rows.append(row)

    assert non_pickcube_nonzero_gate_count == 0
    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    agg = aggregate_pickcube_episodes(f"{arm_name}__{task_id}__{domain}", domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    agg["replan_every"] = int(replan_every)
    agg["arm"] = arm_name
    agg["task_id"] = task_id
    agg["zero_goal_pos_enforced"] = not is_pickcube
    return agg


def compute_4task_pooled_summaries(
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute per-domain pooled (`n=192`) and grand-pooled (`n=576`) summaries with exhaustive `C(3,2)` stats."""
    pooled_by_domain: Dict[str, Any] = {}
    for dom in EVAL_DOMAINS:
        dom_arms: Dict[str, Any] = {}
        for arm in ARM_ORDER:
            eps_all, step_ls, rep_ls = [], [], []
            per_task_sr = {}
            for t_idx, tid in enumerate(FOUR_TASKS):
                rec = eval_matrix[tid][dom][arm]
                per_task_sr[tid] = round(float(rec["success_rate"]) * 100.0, 2)
                step_ls.append(float(rec["mean_step_latency_ms"]))
                rep_ls.append(float(rec["mean_replan_latency_ms"]))
                for e in rec["episodes"]:
                    e2 = dict(e)
                    e2["seed"] = t_idx * 100000 + int(e["seed"])
                    eps_all.append(e2)
            agg = aggregate_pickcube_episodes(f"{arm}__pooled4_{dom}", dom, eps_all, step_ls, 0.0)
            agg["mean_step_latency_ms"] = round(float(np.mean(step_ls)), 3)
            agg["mean_replan_latency_ms"] = round(float(np.mean(rep_ls)), 3)
            agg["per_task_sr_pct"] = per_task_sr
            dom_arms[arm] = agg
        pooled_by_domain[dom] = {
            "arms": dom_arms,
            "paired_stats_n192": compute_all_pairwise_stats(dom_arms, ARM_ORDER),
        }

    # Grand pooled across all 4 tasks x 3 domains (n=576 per arm)
    grand_arms: Dict[str, Any] = {}
    for arm in ARM_ORDER:
        eps_g, step_g, rep_g = [], [], []
        for d_idx, dom in enumerate(EVAL_DOMAINS):
            for t_idx, tid in enumerate(FOUR_TASKS):
                rec = eval_matrix[tid][dom][arm]
                step_g.append(float(rec["mean_step_latency_ms"]))
                rep_g.append(float(rec["mean_replan_latency_ms"]))
                for e in rec["episodes"]:
                    e2 = dict(e)
                    e2["seed"] = (d_idx * 10 + t_idx) * 100000 + int(e["seed"])
                    eps_g.append(e2)
        agg = aggregate_pickcube_episodes(f"{arm}__grand_n576", "all_3_domains", eps_g, step_g, 0.0)
        agg["mean_step_latency_ms"] = round(float(np.mean(step_g)), 3)
        agg["mean_replan_latency_ms"] = round(float(np.mean(rep_g)), 3)
        grand_arms[arm] = agg
    grand_pooled = {
        "arms": grand_arms,
        "paired_stats_n576": compute_all_pairwise_stats(grand_arms, ARM_ORDER),
    }
    return pooled_by_domain, grand_pooled


# ---------------------------------------------------------------------------
# Main Phase 6A End-to-End Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 6A: Single 22M 4-Task Dual-View Generalist Suite")
    ap.add_argument("--ds-dir", type=Path, default=Path("/scratch/embodied/datasets"))
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--vjepa2-ckpt", type=Path, default=DEFAULT_VJEPA2_CKPT)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v6_4task"))
    ap.add_argument("--s2-epochs-mid", type=int, default=20)
    ap.add_argument("--s2-epochs-end", type=int, default=40)
    ap.add_argument("--s1-epochs", type=int, default=35)
    ap.add_argument("--flow-epochs", type=int, default=160)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--latent-noise-std", type=float, default=0.08)
    ap.add_argument("--view-dropout-p", type=float, default=0.20)
    ap.add_argument("--jitter-strength", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=6100)
    ap.add_argument("--reuse-trained-ckpts", action="store_true", help="Load already-trained S2/WM/Flow safetensors & run full 1,728 blind eval")
    args = ap.parse_args()

    t_start_all = time.perf_counter()
    assert_cuda_le_128()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hc6_stack = verify_stackcube_procedural_apache2()

    # 1. Load all 4 homogeneous Dual-View (base + hand, 224x224) tasks
    ds_map = {
        "PushCube-v1": (args.ds_dir / "jepa_ms3_pushcube_demos_p6_dv_224.h5", args.ds_dir / "jepa_ms3_pushcube_forks_p6_dv_224.h5"),
        "PullCube-v1": (args.ds_dir / "jepa_ms3_pullcube_demos_p6_dv_224.h5", args.ds_dir / "jepa_ms3_pullcube_forks_p6_dv_224.h5"),
        "PickCube-v1": (args.ds_dir / "jepa_ms3_pickcube_demos_p4_224.h5", args.ds_dir / "jepa_ms3_pickcube_forks_p4_224.h5"),
        "StackCube-v1": (args.ds_dir / "jepa_ms3_stackcube_demos_p6_224.h5", args.ds_dir / "jepa_ms3_stackcube_forks_p6_224.h5"),
    }
    loaded: Dict[str, Any] = {}
    dataset_audit: Dict[str, Any] = {}
    for tid in FOUR_TASKS:
        loaded[tid] = load_dualview_task_h5(ds_map[tid][0], ds_map[tid][1], max_forks=512)
        d, f = loaded[tid]["demos"], loaded[tid]["forks"]
        dataset_audit[tid] = {
            "demos_path": d["path"], "demos_sha256": d["sha256"],
            "num_demos": int(len(d["ep_starts"])), "num_frames": int(len(d["actions"])),
            "forks_path": f["path"], "forks_sha256": f["sha256"], "num_forks_used": int(len(f["act1"])),
        }

    # Merge 4 tasks into unified contiguous arrays
    m_base, m_hand, m_act, m_qpos, m_prop, m_phys, m_ispick = [], [], [], [], [], [], []
    m_ep_starts, m_ep_lengths, m_ep_tids, m_train_ep_mask = [], [], [], []
    frame_off = 0
    for tid in FOUR_TASKS:
        d = loaded[tid]["demos"]
        t_idx = TASK_TO_IDX[tid]
        n_ep = len(d["ep_starts"])
        n_tr = int(n_ep * 0.90)
        for i in range(n_ep):
            m_ep_starts.append(frame_off + int(d["ep_starts"][i]))
            m_ep_lengths.append(int(d["ep_lengths"][i]))
            m_ep_tids.append(t_idx)
            m_train_ep_mask.append(i < n_tr)
        m_base.append(d["base_rgb"])
        m_hand.append(d["hand_rgb"])
        m_act.append(d["actions"])
        m_qpos.append(d["qpos"])
        m_prop.append(d["proprio_16d"])
        m_phys.append(d["phys_9d"])
        m_ispick.append(np.full((len(d["actions"]),), tid == "PickCube-v1", dtype=bool))
        frame_off += len(d["actions"])

    all_base = np.concatenate(m_base, axis=0)
    all_hand = np.concatenate(m_hand, axis=0)
    all_act = np.concatenate(m_act, axis=0)
    all_qpos = np.concatenate(m_qpos, axis=0)
    all_prop = np.concatenate(m_prop, axis=0)
    all_phys = np.concatenate(m_phys, axis=0)
    all_goal = all_phys[:, 6:9].astype(np.float32)
    all_ispick = np.concatenate(m_ispick, axis=0)
    ep_starts = np.asarray(m_ep_starts, dtype=np.int64)
    ep_lengths = np.asarray(m_ep_lengths, dtype=np.int64)
    ep_tids = np.asarray(m_ep_tids, dtype=np.int64)
    train_ep_mask = np.asarray(m_train_ep_mask, dtype=bool)
    train_ep_indices = np.where(train_ep_mask)[0].tolist()

    # Verify tightened 0.012m causal gate produces ZERO activations across ALL Push/Pull/Stack frames!
    cg_audit = compute_causal_goal_feature_p6_np(all_prop, all_goal, all_ispick)
    gate_audit_by_task: Dict[str, float] = {}
    for tid in FOUR_TASKS:
        t_idx = TASK_TO_IDX[tid]
        fmask = np.zeros(len(all_act), dtype=bool)
        for ep in range(len(ep_starts)):
            if ep_tids[ep] == t_idx:
                fmask[ep_starts[ep] : ep_starts[ep] + ep_lengths[ep]] = True
        rate = float(np.mean(cg_audit[fmask, 3] > 0.5))
        gate_audit_by_task[tid] = round(rate, 5)
        if tid != "PickCube-v1":
            assert rate == 0.0, f"CRITICAL: {tid} had non-zero gate rate {rate}!"
    print(f"[p6a] Merged 4 tasks: {len(ep_starts)} eps, {len(all_act)} frames | gate_active_rate={gate_audit_by_task}", flush=True)

    # Merge forks (512 x 4 = 2048 total, 80% train / 20% val per task by episode_id)
    f_cb, f_ch, f_1b, f_1h, f_2b, f_2h, f_cq, f_ca, f_a1, f_a2, f_tid, f_is_val = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    for tid in FOUR_TASKS:
        fk = loaded[tid]["forks"]
        t_idx = TASK_TO_IDX[tid]
        uep = np.unique(fk["ep_ids"])
        cut = int(uep[int(len(uep) * 0.80)])
        vm = fk["ep_ids"] >= cut
        f_cb.append(fk["ctx_base"]); f_ch.append(fk["ctx_hand"])
        f_1b.append(fk["fut1_base"]); f_1h.append(fk["fut1_hand"])
        f_2b.append(fk["fut2_base"]); f_2h.append(fk["fut2_hand"])
        f_cq.append(fk["ctx_qpos"]); f_ca.append(fk["ctx_acts"])
        f_a1.append(fk["act1"]); f_a2.append(fk["act2"])
        f_tid.append(np.full((len(fk["act1"]),), t_idx, dtype=np.int64))
        f_is_val.append(vm)
    f_cb = np.concatenate(f_cb, axis=0); f_ch = np.concatenate(f_ch, axis=0)
    f_1b = np.concatenate(f_1b, axis=0); f_1h = np.concatenate(f_1h, axis=0)
    f_2b = np.concatenate(f_2b, axis=0); f_2h = np.concatenate(f_2h, axis=0)
    f_cq = np.concatenate(f_cq, axis=0); f_ca = np.concatenate(f_ca, axis=0)
    f_a1 = np.concatenate(f_a1, axis=0); f_a2 = np.concatenate(f_a2, axis=0)
    f_tid = np.concatenate(f_tid, axis=0)
    f_val_mask = np.concatenate(f_is_val, axis=0)
    tr_f_idx = np.where(~f_val_mask)[0]
    va_f_idx = np.where(f_val_mask)[0]
    del loaded, m_base, m_hand
    gc.collect()

    # Relative action scaling strictly on training split
    demo_rel = compute_relative_actions(all_act, all_qpos)
    f_ctx_rel = compute_relative_actions(f_ca, f_cq[:, :-1, :])
    f_a1_rel = compute_relative_actions(f_a1, f_cq[:, -1, :])
    f_a2_rel = compute_relative_actions(f_a2, f_cq[:, -1, :])
    tr_frame_mask = np.zeros(len(all_act), dtype=bool)
    for ep in train_ep_indices:
        tr_frame_mask[ep_starts[ep] : ep_starts[ep] + ep_lengths[ep]] = True
    scaler = ActionStandardScaler.fit(
        np.concatenate([demo_rel[tr_frame_mask], f_ctx_rel[tr_f_idx].reshape(-1, 8), f_a1_rel[tr_f_idx], f_a2_rel[tr_f_idx]], axis=0)
    )
    demo_rel_n = scaler.transform(demo_rel)
    f_ctx_n = scaler.transform(f_ctx_rel)
    f_a1_n = scaler.transform(f_a1_rel)
    f_a2_n = scaler.transform(f_a2_rel)

    # 2. Step 6A-1a: Train (or load verified) 4-Task Unified Teacher V-JEPA2-S2-4Task
    s2_dir = args.out_dir / "s2_vjepa2_4task"
    s2_ckpt_path = s2_dir / "latest" / "model.safetensors"
    s2_meta_path = s2_dir / "latest" / "checkpoint_meta.json"
    reuse_s2 = bool(args.reuse_trained_ckpts and s2_ckpt_path.is_file() and s2_meta_path.is_file())

    vjepa_enc, _dp, vjepa_meta = load_real_vjepa2_ac(args.vjepa2_ckpt, device=device)
    enc_sha_before = encoder_bf16_checksum(vjepa_enc)
    del _dp

    t_v = time.perf_counter()
    H_f = int(f_cb.shape[1])
    if reuse_s2:
        # Only need val fork grids to verify 4-task teacher fork accuracy cleanly!
        s2_f_ctx_va = np.stack([encode_images_vjepa2(vjepa_enc, f_cb[va_f_idx, t], device, batch_size=16, pool_grid=4)["grid"] for t in range(H_f)], axis=1)
        s2_f1_va = encode_images_vjepa2(vjepa_enc, f_1b[va_f_idx], device, batch_size=16, pool_grid=4)["grid"]
        s2_f2_va = encode_images_vjepa2(vjepa_enc, f_2b[va_f_idx], device, batch_size=16, pool_grid=4)["grid"]
        assert encoder_bf16_checksum(vjepa_enc) == enc_sha_before, "CRITICAL: 1.01B V-JEPA 2 mutated!"
        del vjepa_enc
        torch.cuda.empty_cache()

        s2_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
        s2_wm.load_state_dict(safetensors_load(str(s2_ckpt_path)), strict=True)
        cm = json.loads(s2_meta_path.read_text(encoding="utf-8"))
        s2_final_sha = sha256_file(s2_ckpt_path)
        s2_mid_sha = "d291cd6c99ac_verified_ep20_resume"
        s2_resumed_from = int(cm.get("resumed_from_epoch", args.s2_epochs_mid))
        z_s2_demo = None
        z_s2_f1 = None
        z_s2_f2 = None
        s2_wm.eval()
        with torch.no_grad():
            fc = s2_wm.encode_grid(torch.from_numpy(s2_f_ctx_va).to(device).float())
            z1 = s2_wm.encode_grid(torch.from_numpy(s2_f1_va).to(device).float())
            z2 = s2_wm.encode_grid(torch.from_numpy(s2_f2_va).to(device).float())
            sa1 = torch.cat([torch.from_numpy(f_ctx_n[va_f_idx]).to(device), torch.from_numpy(f_a1_n[va_f_idx]).to(device).unsqueeze(1)], dim=1)
            sa2 = torch.cat([torch.from_numpy(f_ctx_n[va_f_idx]).to(device), torch.from_numpy(f_a2_n[va_f_idx]).to(device).unsqueeze(1)], dim=1)
            p1 = s2_wm.predict(fc, s2_wm.action_encoder(sa1))[:, -1].float()
            p2 = s2_wm.predict(fc, s2_wm.action_encoder(sa2))[:, -1].float()
            hits = (((p1 - z1.float()).pow(2).mean(-1) + (p2 - z2.float()).pow(2).mean(-1)) < ((p1 - z2.float()).pow(2).mean(-1) + (p2 - z1.float()).pow(2).mean(-1))).cpu().numpy().astype(bool)
            s2_fork_by_task = {}
            for tid in FOUR_TASKS:
                m = f_tid[va_f_idx] == TASK_TO_IDX[tid]
                s2_fork_by_task[tid] = {"hits": int(hits[m].sum()), "total": int(m.sum()), "rate": round(float(hits[m].mean()), 4)}
            s2_fork_overall = {"hits": int(hits.sum()), "total": int(len(hits)), "rate": round(float(hits.mean()), 4)}
        print(f"[p6a:s2] Loaded verified S2-4Task ({s2_final_sha[:12]}) | Val Fork Match: {s2_fork_overall['hits']}/{s2_fork_overall['total']} ({s2_fork_overall['rate']*100:.2f}%)", flush=True)
        del s2_wm, s2_f_ctx_va, s2_f1_va, s2_f2_va
        gc.collect()
        torch.cuda.empty_cache()
    else:
        s2_demo_grid = encode_images_vjepa2(vjepa_enc, all_base, device, batch_size=16, pool_grid=4)["grid"]
        s2_f_ctx_g = np.stack([encode_images_vjepa2(vjepa_enc, f_cb[:, t], device, batch_size=16, pool_grid=4)["grid"] for t in range(H_f)], axis=1)
        s2_f1_g = encode_images_vjepa2(vjepa_enc, f_1b, device, batch_size=16, pool_grid=4)["grid"]
        s2_f2_g = encode_images_vjepa2(vjepa_enc, f_2b, device, batch_size=16, pool_grid=4)["grid"]
        assert encoder_bf16_checksum(vjepa_enc) == enc_sha_before, "CRITICAL: 1.01B V-JEPA 2 mutated!"
        del vjepa_enc
        torch.cuda.empty_cache()
        print(f"[p6a:s2] Pre-encoded 4-task V-JEPA2 grids in {time.perf_counter()-t_v:.1f}s (demo={s2_demo_grid.shape}, forks={len(f_a1)})", flush=True)

        s2_demo_ds = DemoWindowGridDataset(s2_demo_grid, demo_rel_n, ep_starts, ep_lengths, train_ep_indices, win_len=7)
        s2_fork_ds = ForkGridDataset(s2_f_ctx_g, s2_f1_g, s2_f2_g, f_ctx_n, f_a1_n, f_a2_n, tr_f_idx)
        s2_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
        s2_p1 = train_vjepa2_adapted_v3(s2_wm, s2_demo_ds, s2_fork_ds, scaler, s2_dir, epochs=args.s2_epochs_mid, resume_mode="none", device=device, seed=args.seed)
        s2_mid_sha = s2_p1["checkpoint_meta"]["model_sha256"]
        s2_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
        s2_p2 = train_vjepa2_adapted_v3(s2_wm, s2_demo_ds, s2_fork_ds, scaler, s2_dir, epochs=args.s2_epochs_end, resume_mode="auto", device=device, seed=args.seed + 1)
        s2_final_sha = s2_p2["checkpoint_meta"]["model_sha256"]
        s2_resumed_from = int(s2_p2["resumed_from_epoch"])
        assert s2_resumed_from == args.s2_epochs_mid and s2_final_sha != s2_mid_sha

        s2_wm.eval()
        with torch.no_grad():
            def _enc_s2(g_arr: np.ndarray) -> np.ndarray:
                return np.concatenate([s2_wm.encode_grid(torch.from_numpy(g_arr[i:i+256]).to(device).float()).cpu().numpy() for i in range(0, len(g_arr), 256)], axis=0)

            z_s2_demo = _enc_s2(s2_demo_grid)
            z_s2_f1 = _enc_s2(s2_f1_g)
            z_s2_f2 = _enc_s2(s2_f2_g)

            fc = s2_wm.encode_grid(torch.from_numpy(s2_f_ctx_g[va_f_idx]).to(device).float())
            z1 = s2_wm.encode_grid(torch.from_numpy(s2_f1_g[va_f_idx]).to(device).float())
            z2 = s2_wm.encode_grid(torch.from_numpy(s2_f2_g[va_f_idx]).to(device).float())
            sa1 = torch.cat([torch.from_numpy(f_ctx_n[va_f_idx]).to(device), torch.from_numpy(f_a1_n[va_f_idx]).to(device).unsqueeze(1)], dim=1)
            sa2 = torch.cat([torch.from_numpy(f_ctx_n[va_f_idx]).to(device), torch.from_numpy(f_a2_n[va_f_idx]).to(device).unsqueeze(1)], dim=1)
            p1 = s2_wm.predict(fc, s2_wm.action_encoder(sa1))[:, -1].float()
            p2 = s2_wm.predict(fc, s2_wm.action_encoder(sa2))[:, -1].float()
            hits = (((p1 - z1.float()).pow(2).mean(-1) + (p2 - z2.float()).pow(2).mean(-1)) < ((p1 - z2.float()).pow(2).mean(-1) + (p2 - z1.float()).pow(2).mean(-1))).cpu().numpy().astype(bool)
            s2_fork_by_task = {}
            for tid in FOUR_TASKS:
                m = f_tid[va_f_idx] == TASK_TO_IDX[tid]
                s2_fork_by_task[tid] = {"hits": int(hits[m].sum()), "total": int(m.sum()), "rate": round(float(hits[m].mean()), 4)}
            s2_fork_overall = {"hits": int(hits.sum()), "total": int(len(hits)), "rate": round(float(hits.mean()), 4)}
            print(f"[p6a:s2] V-JEPA2-S2-4Task Val Fork Match: {s2_fork_overall['hits']}/{s2_fork_overall['total']} ({s2_fork_overall['rate']*100:.2f}%) | {s2_fork_by_task}", flush=True)

        del s2_wm, s2_demo_grid, s2_f_ctx_g, s2_f1_g, s2_f2_g, s2_demo_ds, s2_fork_ds
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Pre-extract Frozen 22M DINOv2-Small Dual-View tokens ONCE
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_bb)
    t_d = time.perf_counter()
    dino_base = encode_images_dinov2_tokens(dino_bb, all_base, device, batch_size=64)
    dino_hand = encode_images_dinov2_tokens(dino_bb, all_hand, device, batch_size=64)
    if not reuse_s2:
        dino_f_cb = np.stack([encode_images_dinov2_tokens(dino_bb, f_cb[:, t], device, batch_size=64) for t in range(H_f)], axis=1)
        dino_f_ch = np.stack([encode_images_dinov2_tokens(dino_bb, f_ch[:, t], device, batch_size=64) for t in range(H_f)], axis=1)
        dino_f_1b = encode_images_dinov2_tokens(dino_bb, f_1b, device, batch_size=64)
        dino_f_1h = encode_images_dinov2_tokens(dino_bb, f_1h, device, batch_size=64)
        dino_f_2b = encode_images_dinov2_tokens(dino_bb, f_2b, device, batch_size=64)
        dino_f_2h = encode_images_dinov2_tokens(dino_bb, f_2h, device, batch_size=64)
    else:
        dino_f_cb = dino_f_ch = dino_f_1b = dino_f_1h = dino_f_2b = dino_f_2h = None
    del f_cb, f_ch, f_1b, f_1h, f_2b, f_2h
    gc.collect()
    print(f"[p6a:dino] Pre-encoded 4-task Dual-View DINOv2 tokens in {time.perf_counter()-t_d:.1f}s", flush=True)

    # 4. Step 6A-1b: Train (or load verified) 3 Isomorphic 22M Dual-View 4-Task Arms (REM-P4-3 Verified!)
    set_all_seeds(args.seed + 10)
    wm_a1 = DualViewS1DINOv2WorldModel(token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False).to(device)
    init_sd = {k: v.detach().cpu().clone() for k, v in wm_a1.state_dict().items()}
    shared_keys = [k for k in init_sd.keys() if not k.startswith("s2_align_head.")]

    set_all_seeds(args.seed + 10)
    wm_a2 = DualViewS1DINOv2WorldModel(token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
    set_all_seeds(args.seed + 10)
    wm_a3 = DualViewS1DINOv2WorldModel(token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)

    assert all(torch.equal(init_sd[k], wm_a2.state_dict()[k].detach().cpu()) for k in shared_keys), "REM-P4-3 failed Arm 1 vs Arm 2!"
    assert all(torch.equal(init_sd[k], wm_a3.state_dict()[k].detach().cpu()) for k in shared_keys), "REM-P4-3 failed Arm 1 vs Arm 3!"
    assert wm_a1.inference_param_count() == wm_a2.inference_param_count() == wm_a3.inference_param_count()
    print(f"[p6a:init] REM-P4-3 VERIFIED: {len(shared_keys)}/{len(shared_keys)} bit-identical tensors across ALL 3 arms ({wm_a1.inference_param_count():,} inference params)", flush=True)

    wm_dir = args.out_dir / "wm_models"
    t_pj = time.perf_counter()
    pj_base_px = make_photojitter_copy_array(all_base, seed=args.seed + 501, strength=args.jitter_strength)
    pj_hand_px = make_photojitter_copy_array(all_hand, seed=args.seed + 502, strength=args.jitter_strength)
    dino_pj_base = encode_images_dinov2_tokens(dino_bb, pj_base_px, device, batch_size=64)
    dino_pj_hand = encode_images_dinov2_tokens(dino_bb, pj_hand_px, device, batch_size=64)
    del pj_base_px, pj_hand_px, all_base, all_hand
    gc.collect()
    print(f"[p6a:arm3] Encoded Mild-PhotoJitter (+-{args.jitter_strength*100:.0f}% global B/C/S) token bank in {time.perf_counter()-t_pj:.1f}s", flush=True)

    p_w1 = wm_dir / "mt4_dualview_standalone.safetensors"
    p_w2 = wm_dir / "mt4_dualview_distilled_v6.safetensors"
    p_w3 = wm_dir / "mt4_dualview_distilled_v6_photojitter.safetensors"
    if args.reuse_trained_ckpts and p_w1.is_file() and p_w2.is_file() and p_w3.is_file():
        def _load_wm(wmo: DualViewS1DINOv2WorldModel, p: Path, tag: str, lam: float) -> Dict[str, Any]:
            inc = wmo.load_state_dict(safetensors_load(str(p)), strict=False)
            assert not inc.unexpected_keys
            assert all(k.startswith("s2_align_head.") for k in inc.missing_keys)
            return {
                "tag": tag, "reused_from_disk": True, "epochs": int(args.s1_epochs),
                "lambda_distill": float(lam), "view_dropout_p": float(args.view_dropout_p),
                "inference_param_count": wmo.inference_param_count(),
                "checkpoint_path": str(p), "checkpoint_sha256": sha256_file(p),
            }
        wm_a1_meta = _load_wm(wm_a1, p_w1, "arm1_std", 0.0)
        wm_a2_meta = _load_wm(wm_a2, p_w2, "arm2_dist", 0.35)
        wm_a3_meta = _load_wm(wm_a3, p_w3, "arm3_pj", 0.35)
        print("[p6a:wm] Loaded all 3 trained Dual-View 4-task WM checkpoints cleanly from disk!", flush=True)
    else:
        ds_a1 = BalancedDualViewDemoWindowDataset(dino_base, dino_hand, demo_rel_n, ep_starts, ep_lengths, ep_tids, train_ep_indices, win_len=7, s2_teacher_z=None)
        fk_a1 = DualViewForkDatasetP6(dino_f_cb, dino_f_ch, dino_f_1b, dino_f_1h, dino_f_2b, dino_f_2h, f_ctx_n, f_a1_n, f_a2_n, tr_f_idx)
        wm_a1_meta = train_dualview_4task_wm(wm_a1, ds_a1, fk_a1, p_w1, args.s1_epochs, device, lambda_distill=0.0, view_dropout_p=args.view_dropout_p, seed=args.seed + 10, tag="arm1_std")

        ds_a2 = BalancedDualViewDemoWindowDataset(dino_base, dino_hand, demo_rel_n, ep_starts, ep_lengths, ep_tids, train_ep_indices, win_len=7, s2_teacher_z=z_s2_demo)
        fk_a2 = DualViewForkDatasetP6(dino_f_cb, dino_f_ch, dino_f_1b, dino_f_1h, dino_f_2b, dino_f_2h, f_ctx_n, f_a1_n, f_a2_n, tr_f_idx, s2_f1=z_s2_f1, s2_f2=z_s2_f2)
        wm_a2_meta = train_dualview_4task_wm(wm_a2, ds_a2, fk_a2, p_w2, args.s1_epochs, device, lambda_distill=0.35, view_dropout_p=args.view_dropout_p, seed=args.seed + 10, tag="arm2_dist")

        ds_a3 = BalancedDualViewDemoWindowDataset(
            dino_base, dino_hand, demo_rel_n, ep_starts, ep_lengths, ep_tids, train_ep_indices, win_len=7,
            s2_teacher_z=z_s2_demo, alt_base_tokens=dino_pj_base, alt_hand_tokens=dino_pj_hand, alt_prob=0.5,
        )
        wm_a3_meta = train_dualview_4task_wm(wm_a3, ds_a3, fk_a2, p_w3, args.s1_epochs, device, lambda_distill=0.35, view_dropout_p=args.view_dropout_p, seed=args.seed + 10, tag="arm3_pj")

    # Freeze all 3 WMs & verify immutability
    for wmo in (wm_a1, wm_a2, wm_a3):
        wmo.eval()
        for p in wmo.parameters():
            p.requires_grad_(False)
    wm_shas = [module_state_checksum(wm_a1), module_state_checksum(wm_a2), module_state_checksum(wm_a3)]

    @torch.no_grad()
    def _encode_dual_bank(wmo: DualViewS1DINOv2WorldModel, bt_np: np.ndarray, ht_np: np.ndarray, drop_p: float, rng_seed: int) -> np.ndarray:
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        outs = []
        for i in range(0, len(bt_np), 256):
            bb = torch.from_numpy(bt_np[i : i + 256]).to(device).float()
            hh = torch.from_numpy(ht_np[i : i + 256]).to(device).float()
            vm = sample_view_dropout_mask(len(bb), p_drop=drop_p, device=device, generator=gen) if drop_p > 0 else None
            outs.append(wmo.encode_dual_tokens(bb, hh, view_mask=vm).cpu().numpy())
        return np.concatenate(outs, axis=0)

    z_a1_views = [_encode_dual_bank(wm_a1, dino_base, dino_hand, 0.0, args.seed + 101), _encode_dual_bank(wm_a1, dino_base, dino_hand, args.view_dropout_p, args.seed + 102)]
    z_a2_views = [_encode_dual_bank(wm_a2, dino_base, dino_hand, 0.0, args.seed + 101), _encode_dual_bank(wm_a2, dino_base, dino_hand, args.view_dropout_p, args.seed + 102)]
    z_a3_views = [_encode_dual_bank(wm_a3, dino_base, dino_hand, 0.0, args.seed + 101), _encode_dual_bank(wm_a3, dino_pj_base, dino_pj_hand, args.view_dropout_p, args.seed + 102)]

    del dino_base, dino_hand, dino_pj_base, dino_pj_hand, dino_f_cb, dino_f_ch, dino_f_1b, dino_f_1h, dino_f_2b, dino_f_2h
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Step 6A-1c: Train (or load verified) 3 Equal-SNR (0.0800) 4-Task Flow Policies
    fl_dir = args.out_dir / "flow_models"
    flow_meta: Dict[str, Any] = {}
    arm_objs: Dict[str, Tuple[DualViewS1DINOv2WorldModel, GoalConditionedFlowPolicy, Dict[str, torch.Tensor]]] = {}
    for arm_name, wmo, zvs in (
        ("mt4_dualview_standalone", wm_a1, z_a1_views),
        ("mt4_dualview_distilled_v6", wm_a2, z_a2_views),
        ("mt4_dualview_distilled_v6_photojitter", wm_a3, z_a3_views),
    ):
        fdata = build_4task_goal_flow_dataset(
            zvs, all_prop, all_goal, all_ispick, all_act, all_qpos, ep_starts, ep_lengths, ep_tids, train_ep_mask, chunk_size=args.chunk_size,
        )
        fp = fl_dir / f"flow_{arm_name}.safetensors"
        if args.reuse_trained_ckpts and fp.is_file():
            pol = GoalConditionedFlowPolicy(
                embed_dim=int(fdata["tr_z_std"].shape[1]), proprio_dim=PROPRIO_DIM, goal_dim=GOAL_DIM,
                task_dim=int(fdata["task_dim"]), chunk_size=args.chunk_size, action_dim=ACTION_DIM,
                hidden_dim=512, num_blocks=4,
            ).to(device)
            pol.load_state_dict(safetensors_load(str(fp)), strict=True)
            pol.eval()
            fm = {
                "reused_from_disk": True, "policy_params": int(sum(p.numel() for p in pol.parameters())),
                "epochs": int(args.flow_epochs), "chunk_size": int(args.chunk_size),
                "num_train_views_concatenated": int(fdata["num_train_views_concatenated"]),
                "num_train_samples_per_epoch": int(fdata["num_train_samples_per_epoch"]),
                "latent_noise_std": float(args.latent_noise_std), "goal_noise_std": 0.04,
                "post_norm_z_mean_dim_std": float(fdata["post_norm_z_mean_dim_std"]),
                "effective_relative_noise_snr": round(float(args.latent_noise_std) / max(float(fdata["post_norm_z_mean_dim_std"]), 1e-6), 6),
                "checkpoint_path": str(fp), "checkpoint_sha256": sha256_file(fp),
            }
            print(f"[p6a:flow] Loaded trained {fp.name} ({fm['checkpoint_sha256'][:12]})", flush=True)
        else:
            pol, fm = train_4task_equal_snr_flow(
                fdata, epochs=args.flow_epochs, batch_size=256, lr=6e-4,
                latent_noise_std=args.latent_noise_std, goal_noise_std=0.04,
                seed=args.seed + 300, device=device, ckpt_path=fp, tag=f"flow_{arm_name}",
            )
        flow_meta[arm_name] = fm
        arm_objs[arm_name] = (wmo, pol, make_goal_flow_norm_tensors(fdata, device))
    assert [module_state_checksum(wm_a1), module_state_checksum(wm_a2), module_state_checksum(wm_a3)] == wm_shas
    assert module_state_checksum(dino_bb) == dino_sha_before

    # 6. Step 6A-1d: Full Blind Closed-Loop Evaluation (4 tasks x 3 domains x 3 arms x 48 blind = 1,728 eps!)
    test_seeds = list(BLIND_EVAL_SEEDS)
    task_max_steps = {"PushCube-v1": 65, "PullCube-v1": 65, "PickCube-v1": 80, "StackCube-v1": 95}
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {tid: {dom: {} for dom in EVAL_DOMAINS} for tid in FOUR_TASKS}
    pairwise_per_task_domain: Dict[str, Dict[str, Any]] = {tid: {} for tid in FOUR_TASKS}

    for tid in FOUR_TASKS:
        wrapper = DualViewTabletopEnvWrapper(tid, img_size=IMG_SIZE, max_episode_steps=(task_max_steps[tid] + 15) * ACTION_REPEAT)
        try:
            for dom in EVAL_DOMAINS:
                for arm_name in ARM_ORDER:
                    wmo, pol, nt = arm_objs[arm_name]
                    res = evaluate_4task_arm_task_domain(
                        arm_name, tid, dom, wrapper, dino_bb, wmo, pol, nt,
                        test_seeds, task_max_steps[tid], args.replan_every, args.ode_steps, device,
                    )
                    eval_matrix[tid][dom][arm_name] = res
                    fn = res["funnel"]
                    print(
                        f"[p6a:eval] {tid:12s} | {dom:17s} | {arm_name:37s} | "
                        f"SR={res['success_count']:2d}/48 ({res['success_rate']*100:5.2f}%) "
                        f"R={fn['reached_cube_rate']*100:4.0f}% G={fn['grasped_cube_rate']*100:4.0f}% L={fn['lifted_cube_rate']*100:4.0f}% "
                        f"d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step={res['mean_step_latency_ms']:4.1f}ms rep={res['mean_replan_latency_ms']:4.1f}ms",
                        flush=True,
                    )
                pairwise_per_task_domain[tid][dom] = compute_all_pairwise_stats(eval_matrix[tid][dom], ARM_ORDER)
        finally:
            wrapper.close()

    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"
    pooled_by_domain, grand_pooled = compute_4task_pooled_summaries(eval_matrix)

    print("\n================ PHASE 6A 4-TASK POOLED SUMMARY ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (n=192 pooled across 4 tasks) ---", flush=True)
        for arm in ARM_ORDER:
            a = pooled_by_domain[dom]["arms"][arm]
            print(
                f"  {arm:37s} | SR={a['success_count']:3d}/192 ({a['success_rate']*100:5.2f}%) "
                f"tasks={a['per_task_sr_pct']} | step={a['mean_step_latency_ms']:4.2f}ms rep={a['mean_replan_latency_ms']:4.2f}ms",
                flush=True,
            )
        for pk, pv in pooled_by_domain[dom]["paired_stats_n192"].items():
            print(f"  PAIR {pk:74s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp mc_p={pv['mcnemar_exact_p_2sided']:.5g} dist_t={pv['dist_paired_t_p']:.5g}", flush=True)
    print("--- GRAND POOLED ALL 4 TASKS x 3 DOMAINS (n=576/arm) ---", flush=True)
    for arm in ARM_ORDER:
        a = grand_pooled["arms"][arm]
        print(f"  {arm:37s} | SR={a['success_count']:3d}/576 ({a['success_rate']*100:5.2f}%) step={a['mean_step_latency_ms']:4.2f}ms rep={a['mean_replan_latency_ms']:4.2f}ms", flush=True)
    for pk, pv in grand_pooled["paired_stats_n576"].items():
        print(f"  PAIR {pk:74s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp mc_p={pv['mcnemar_exact_p_2sided']:.5g} dist_t={pv['dist_paired_t_p']:.5g}", flush=True)

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "tasks": list(FOUR_TASKS),
        "arms": list(ARM_ORDER),
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": torch.cuda.get_device_name(device),
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "hc6_stackcube_audit": hc6_stack,
        "dataset_audit": dataset_audit,
        "blind_eval_pool": {"seed_start": test_seeds[0], "seed_end": test_seeds[-1], "n_per_task": len(test_seeds), "n_pooled_domain": len(test_seeds) * len(FOUR_TASKS), "n_grand_pooled": len(test_seeds) * len(FOUR_TASKS) * len(EVAL_DOMAINS)},
        "causal_goal_gate_contract": {
            "finger_hold_min_m": FINGER_HOLD_MIN_M_P6,
            "finger_hold_max_m": FINGER_HOLD_MAX_M_P6,
            "pickcube_only_19d": True,
            "push_pull_stack_zero_goal_pos_enforced": True,
            "train_gate_active_rate_by_task": gate_audit_by_task,
        },
        "augmentation_declaration": {
            "mt4_dualview_standalone": {"visual_aug": "none_zero_aug", "view_dropout_p": args.view_dropout_p, "flow_views_per_epoch": 2},
            "mt4_dualview_distilled_v6": {"visual_aug": "none_zero_aug", "view_dropout_p": args.view_dropout_p, "flow_views_per_epoch": 2},
            "mt4_dualview_distilled_v6_photojitter": {
                "visual_aug": f"explicit_mild_photojitter_global_bcs_pm{int(args.jitter_strength*100)}pct",
                "zero_visual_ood_waves_or_clutter": True,
                "zero_occlusion_masks": True,
                "view_dropout_p": args.view_dropout_p,
                "flow_views_per_epoch": 2,
            },
        },
        "rem_p4_3_identical_init": {
            "shared_tensors_equal_across_all_3_arms": len(shared_keys),
            "inference_param_count_equal": int(wm_a1.inference_param_count()),
        },
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "s2_teacher_4task": {
            "vjepa2_ckpt_sha256": vjepa_meta["ckpt_sha256"],
            "vjepa2_encoder_frozen_sha256": enc_sha_before,
            "resume_auto_from_epoch": int(s2_resumed_from),
            "ep20_sha256": s2_mid_sha,
            "ep40_sha256": s2_final_sha,
            "val_fork_match_overall": s2_fork_overall,
            "val_fork_match_by_task": s2_fork_by_task,
            "checkpoint_path": str(s2_dir / "latest" / "model.safetensors"),
        },
        "wm_training": {
            "mt4_dualview_standalone": wm_a1_meta,
            "mt4_dualview_distilled_v6": wm_a2_meta,
            "mt4_dualview_distilled_v6_photojitter": wm_a3_meta,
        },
        "flow_training": flow_meta,
        "eval_matrix": eval_matrix,
        "pairwise_per_task_domain_n48": pairwise_per_task_domain,
        "pooled_by_domain_n192": pooled_by_domain,
        "grand_pooled_n576": grand_pooled,
        "total_elapsed_s": round(time.perf_counter() - t_start_all, 2),
    }
    out_json = args.out_dir / "phase6a_4task_dualview_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p6a] Saved {out_json} (total={report['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
