#!/usr/bin/env python3
"""Phase 5B: DualView OOD Tradeoff Resolution (5B-1) + 3-Task Unified Generalist S1-Distilled-v5 (5B-2).

Strict Phase 5 Hard Contract (#274):
  - Commercial-safe MIT/Apache-2.0 only (`PushCube-v1`, `PullCube-v1`, `PickCube-v1`,
    frozen `1.01B` MIT `V-JEPA 2` ViT-g SHA `0b5e3c4b...`, frozen `22M` Apache-2.0 `DINOv2-Small`
    SHA `ae1e99fc...`, `lucas-maes/le-wm@8edfeb33` MIT). Zero Colab (`0.00 CU`).
  - Zero blind-test seed leakage (`assert_no_blind_seed_leakage` on ALL training & fork sets;
    blind pool strictly `8000..8047`, `n=48/task`).
  - Strict separation of Zero-Aug vs Explicit Mild-PhotoJitter in Part 5B-1:
      * Arm 1: `dualview_s1_distilled_drop20`      (Zero-Aug + 20% View-Dropout ONLY)
      * Arm 2: `dualview_s1_distilled_photojitter` (Explicitly Declared Mild-PhotoJitter +-15% + 20% View-Dropout;
                                                    ZERO `visual_ood.py` distractors/waves, ZERO occlusion masks)
      * Arm 3: `singleview_s1_distilled_19d`       (SingleView 19D Zero-Aug Control)
  - Strict fair head-to-head in Part 5B-2 (100% Zero-Aug on 600 merged demos: PushCube + PullCube + PickCube):
      * Single unified `22M` policy (`base_camera 224x224 + 19D [proprio_16d, goal_pos(3)] + 3D task_onehot`)
      * `multitask_s1_standalone` vs `multitask_s1_distilled_v5` (pre-instantiation `set_all_seeds` aligned ->
        129/129 shared state_dict tensors `torch.equal == True` before training; zero test-time `1.32B` overhead).
      * Evaluated across 3 tasks x 3 domains x 48 blind seeds = 432 episodes/model (864 episodes total),
        persisting per-task (`n=48`), per-domain pooled (`n=144`), and grand-pooled (`n=432`) Exact McNemar /
        Fisher / Paired t / Wilcoxon + PickCube 4-stage `funnel_stage_stats` + dual latency (`mean_step_latency_ms`
        amortized & `mean_replan_latency_ms` replan, `replan_every=2`).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from scipy.stats import binomtest, fisher_exact, ttest_rel, wilcoxon
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler

# Read-only imports from staging dir, synced workspace, isolated pydeps, & MIT repos
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path("/workspace/stacks/jepa_lewm"),
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_pullcube_phase5 import (  # noqa: E402
    COMMERCIAL_SAFE_PHASE5_TASKS,
    PULLCUBE_ENV_ID,
    PULLCUBE_ROBOT_UID,
    PullCubeEnvWrapper,
    assert_commercial_safe_phase5_task,
)
from flow_in_jepa_latent import SinusoidalTimeEmb, denorm_q01_q99_torch  # noqa: E402
from maniskill_fork_jepa import (  # noqa: E402
    ActionStandardScaler,
    compute_fork_diff_loss,
    compute_relative_actions,
)
from module import ARPredictor, Embedder, SIGReg  # noqa: E402
from phase4_eval_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
    CONTROL_MODE,
    EVAL_DOMAINS,
    IMG_SIZE,
    PROPRIO_DIM,
    PickCubeFunnelTracker,
    aggregate_pickcube_episodes,
    apply_domain_perturbation,
    assert_no_blind_seed_leakage,
    compute_all_pairwise_stats,
    paired_stats_pickcube,
    sha256_file,
)
from phase5a_goal_cond_3seed import (  # noqa: E402
    FINGER_HOLD_MAX_M,
    FINGER_HOLD_MIN_M,
    compute_causal_goal_feature_np,
)
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    SpatialAttentionProjector,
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
    S1DemoWindowDataset,
    S1DINOv2WorldModel,
    S1ForkDataset,
    compute_s2_to_s1_distill_losses,
    encode_images_dinov2_tokens,
    norm_q01_q99_torch,
    train_s1_world_model,
)

PHASE5B_PART1_ARMS: Tuple[str, ...] = (
    "singleview_s1_distilled_19d",
    "dualview_s1_distilled_drop20",
    "dualview_s1_distilled_photojitter",
)
PHASE5B_PART2_ARMS: Tuple[str, ...] = (
    "multitask_s1_standalone",
    "multitask_s1_distilled_v5",
)
THREE_TASKS: Tuple[str, ...] = ("PushCube-v1", "PullCube-v1", "PickCube-v1")
TASK_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(THREE_TASKS)}
GOAL_DIM = 4  # Causal Proprio-Gated Relative Goal-Token: [(goal_xyz - tcp_xyz) * gate(qpos[7:9]), gate]

DEFAULT_VJEPA2_CKPT = Path("/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt")
DEFAULT_PHASE4B_S2_CKPT = Path("/scratch/embodied/runs/jepa_v4_s2s1/s2_vjepa2_wm/latest/model.safetensors")


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


# ---------------------------------------------------------------------------
# Explicit Mild-PhotoJitter (+-15% global brightness/contrast/saturation ONLY)
# Strictly distinct from `visual_ood.py` (ZERO waves, gradients, distractors, occlusion!)
# ---------------------------------------------------------------------------

def apply_mild_photojitter(
    rgb_uint8: np.ndarray,
    rng: np.random.Generator,
    strength: float = 0.15,
) -> np.ndarray:
    """Apply standard global photometric jitter (+-15% brightness/contrast/saturation).

    Explicitly excludes ALL `visual_ood.py` operators (no spatial lighting gradients, no sinusoidal
    texture waves, no outer-margin clutter shapes, no camera noise) and ALL occlusion boxes.
    """
    assert rgb_uint8.ndim == 3 and rgb_uint8.shape[2] == 3 and rgb_uint8.dtype == np.uint8, (
        f"Expected (H, W, 3) uint8 RGB image, got {rgb_uint8.shape} {rgb_uint8.dtype}"
    )
    s = float(strength)
    assert 0.0 <= s <= 0.25, f"Mild-PhotoJitter strength out of safe bounds: {s}"
    b_gain = float(rng.uniform(1.0 - s, 1.0 + s))
    c_gain = float(rng.uniform(1.0 - s, 1.0 + s))
    sat_gain = float(rng.uniform(1.0 - s, 1.0 + s))

    img = rgb_uint8.astype(np.float32) / 255.0
    # 1. Global uniform brightness
    img = img * b_gain
    # 2. Global uniform contrast around scalar spatial mean
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * c_gain + mean_rgb
    # 3. Global uniform saturation around Rec.601 luminance
    gray = (0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2])[..., None]
    img = (img - gray) * sat_gain + gray

    out = np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(out)


def make_photojitter_copy_array(
    pixels_uint8: np.ndarray,
    seed: int,
    strength: float = 0.15,
) -> np.ndarray:
    """Create a deterministic Mild-PhotoJitter (+-15%) copy of `(N, H, W, 3)` uint8 frames."""
    rng = np.random.default_rng(int(seed))
    out = np.empty_like(pixels_uint8)
    for i in range(len(pixels_uint8)):
        out[i] = apply_mild_photojitter(pixels_uint8[i], rng=rng, strength=strength)
    return out


# ---------------------------------------------------------------------------
# View-Dropout DualView System 1 World Model (Zero-Inference-Overhead S2->S1 Distill)
# ---------------------------------------------------------------------------

def sample_view_dropout_mask(
    batch_size: int,
    p_drop: float = 0.20,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample `(B, 2)` view-presence mask `[m_base, m_hand]`; NEVER drops both views simultaneously!"""
    assert 0.0 <= p_drop < 1.0
    u = torch.rand((batch_size,), device=device, generator=generator)
    mask = torch.ones((batch_size, 2), dtype=torch.float32, device=device)
    if p_drop > 0.0:
        drop_hand = u < (0.5 * p_drop)
        drop_base = (u >= (0.5 * p_drop)) & (u < p_drop)
        mask[drop_hand, 1] = 0.0
        mask[drop_base, 0] = 0.0
    # Hard safety invariant: at least one camera is always active
    assert bool((mask.sum(dim=-1) >= 1.0).all().item())
    return mask


class DualViewS1DINOv2WorldModel(nn.Module):
    """22M Frozen DINOv2-Small Dual-View (base+hand) System 1 WM with View-Dropout & S2->S1 Distillation."""

    def __init__(
        self,
        token_dim: int = 384,
        grid_hw: Tuple[int, int] = (16, 16),
        has_cls_token: bool = True,
        embed_dim: int = 192,
        action_dim: int = 8,
        history_size: int = 3,
        use_s2_distill_head: bool = True,
        s2_dim: int = 192,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.history_size = history_size
        self.base_proj = SpatialAttentionProjector(
            token_dim=token_dim, grid_hw=grid_hw, has_cls_token=has_cls_token,
            embed_dim=embed_dim, depth=2, heads=6, dropout=0.10,
        )
        self.hand_proj = SpatialAttentionProjector(
            token_dim=token_dim, grid_hw=grid_hw, has_cls_token=has_cls_token,
            embed_dim=embed_dim, depth=2, heads=6, dropout=0.10,
        )
        self.missing_base_emb = nn.Parameter(torch.zeros(1, embed_dim))
        self.missing_hand_emb = nn.Parameter(torch.zeros(1, embed_dim))
        self.fuse = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.action_encoder = Embedder(
            input_dim=action_dim, smoothed_dim=max(10, action_dim), emb_dim=embed_dim, mlp_scale=4,
        )
        self.predictor = ARPredictor(
            num_frames=history_size, input_dim=embed_dim, hidden_dim=embed_dim, output_dim=embed_dim,
            depth=6, heads=12, mlp_dim=1024, dim_head=64, dropout=0.1, emb_dropout=0.0,
        )
        self.pred_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim))
        self.idm_head = nn.Sequential(nn.Linear(embed_dim * 2, 256), nn.GELU(), nn.Linear(256, action_dim))
        # Training-only alignment head dropped at inference -> zero 1.32B test-time overhead
        self.s2_align_head = (
            nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, s2_dim))
            if use_s2_distill_head
            else None
        )

    def encode_dual_tokens(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,  # (..., 2) or (B, 2)
    ) -> torch.Tensor:
        orig = base_tokens.shape[:-2]
        N_tok, C_tok = base_tokens.shape[-2], base_tokens.shape[-1]
        flat_b = base_tokens.reshape(-1, N_tok, C_tok).float()
        flat_h = hand_tokens.reshape(-1, N_tok, C_tok).float()
        zb = self.base_proj(flat_b)
        zh = self.hand_proj(flat_h)

        if view_mask is None:
            mb = torch.ones((zb.shape[0], 1), dtype=zb.dtype, device=zb.device)
            mh = torch.ones((zh.shape[0], 1), dtype=zh.dtype, device=zh.device)
        else:
            vm = view_mask.to(zb.device, dtype=zb.dtype)
            if vm.ndim == 2 and len(orig) == 2 and vm.shape[0] == orig[0]:
                # Broadcast episode/window-level mask (B, 2) across time T
                vm = vm.unsqueeze(1).expand(orig[0], orig[1], 2).reshape(-1, 2)
            else:
                vm = vm.reshape(-1, 2)
            mb = vm[:, 0:1]
            mh = vm[:, 1:2]

        zb_eff = mb * zb + (1.0 - mb) * self.missing_base_emb.to(zb.dtype)
        zh_eff = mh * zh + (1.0 - mh) * self.missing_hand_emb.to(zh.dtype)
        res = (mb * zb + mh * zh) / (mb + mh).clamp(min=1.0)
        z = self.fuse(torch.cat([zb_eff, zh_eff], dim=-1)) + res
        return z.reshape(*orig, self.embed_dim)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        B, T, D = emb.shape
        p = self.predictor(emb, act_emb)
        return self.pred_proj(p.reshape(B * T, D)).reshape(B, T, D)

    def inference_param_count(self) -> int:
        return int(sum(p.numel() for n, p in self.named_parameters() if not n.startswith("s2_align_head.")))


class DualViewDemoWindowDataset(Dataset):
    """Demo windows supporting clean dual-view tokens + optional Mild-PhotoJitter alternate token bank."""

    def __init__(
        self,
        base_tokens_clean: np.ndarray,
        hand_tokens_clean: np.ndarray,
        rel_act_norm: np.ndarray,
        ep_starts: np.ndarray,
        ep_lengths: np.ndarray,
        ep_indices: range,
        win_len: int,
        s2_teacher_z: np.ndarray,
        base_tokens_jitter: Optional[np.ndarray] = None,
        hand_tokens_jitter: Optional[np.ndarray] = None,
        jitter_prob: float = 0.0,
    ):
        self.base_clean = base_tokens_clean
        self.hand_clean = hand_tokens_clean
        self.base_jit = base_tokens_jitter
        self.hand_jit = hand_tokens_jitter
        self.jitter_prob = float(jitter_prob)
        self.act = rel_act_norm
        self.s2_z = s2_teacher_z
        self.samples: List[Tuple[int, int]] = []
        for ep in ep_indices:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            if L >= win_len:
                for off in range(L - win_len + 1):
                    self.samples.append((s0 + off, win_len))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s, w = self.samples[idx]
        use_j = (self.base_jit is not None) and (random.random() < self.jitter_prob)
        if use_j:
            bt = torch.from_numpy(self.base_jit[s : s + w])
            ht = torch.from_numpy(self.hand_jit[s : s + w])
        else:
            bt = torch.from_numpy(self.base_clean[s : s + w])
            ht = torch.from_numpy(self.hand_clean[s : s + w])
        return bt, ht, torch.from_numpy(self.act[s : s + w]), torch.from_numpy(self.s2_z[s : s + w])


class DualViewForkDataset(Dataset):
    def __init__(
        self,
        ctx_b: np.ndarray, f1_b: np.ndarray, f2_b: np.ndarray,
        ctx_h: np.ndarray, f1_h: np.ndarray, f2_h: np.ndarray,
        ctx_a: np.ndarray, a1: np.ndarray, a2: np.ndarray,
        indices: np.ndarray,
        s2_ctx: np.ndarray, s2_f1: np.ndarray, s2_f2: np.ndarray,
    ):
        self.ctx_b, self.f1_b, self.f2_b = ctx_b[indices], f1_b[indices], f2_b[indices]
        self.ctx_h, self.f1_h, self.f2_h = ctx_h[indices], f1_h[indices], f2_h[indices]
        self.ctx_a, self.a1, self.a2 = ctx_a[indices], a1[indices], a2[indices]
        self.s2_ctx, self.s2_f1, self.s2_f2 = s2_ctx[indices], s2_f1[indices], s2_f2[indices]

    def __len__(self) -> int:
        return len(self.a1)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_b": torch.from_numpy(self.ctx_b[idx]),
            "f1_b": torch.from_numpy(self.f1_b[idx]),
            "f2_b": torch.from_numpy(self.f2_b[idx]),
            "ctx_h": torch.from_numpy(self.ctx_h[idx]),
            "f1_h": torch.from_numpy(self.f1_h[idx]),
            "f2_h": torch.from_numpy(self.f2_h[idx]),
            "ctx_a": torch.from_numpy(self.ctx_a[idx]),
            "a1": torch.from_numpy(self.a1[idx]),
            "a2": torch.from_numpy(self.a2[idx]),
            "s2_ctx": torch.from_numpy(self.s2_ctx[idx]),
            "s2_f1": torch.from_numpy(self.s2_f1[idx]),
            "s2_f2": torch.from_numpy(self.s2_f2[idx]),
        }


def train_dualview_s1_world_model(
    model: DualViewS1DINOv2WorldModel,
    demo_ds: DualViewDemoWindowDataset,
    fork_ds: DualViewForkDataset,
    out_ckpt: Path,
    epochs: int,
    device: torch.device,
    lambda_distill: float = 0.35,
    view_dropout_p: float = 0.20,
    lr: float = 3e-4,
    alpha_fork: float = 0.25,
    fork_cos_weight: float = 0.15,
    idm_weight: float = 0.50,
    sigreg_weight: float = 0.04,
    history_size: int = 3,
    rollout_steps: int = 4,
    seed: int = 9501,
    tag: str = "dualview_s1_distilled",
) -> Dict[str, Any]:
    """Train DualView S1 WM with 20% View-Dropout + detached S2->S1 distillation (drops s2_align_head on save)."""
    set_all_seeds(seed)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    demo_loader = DataLoader(demo_ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0)
    fork_loader = DataLoader(fork_ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)

    t0 = time.perf_counter()
    amp_ok = device.type == "cuda"
    last_tot, last_dist = 0.0, 0.0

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
            vm_f = sample_view_dropout_mask(fb["ctx_b"].shape[0], p_drop=view_dropout_p, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                d_emb = model.encode_dual_tokens(d_bt, d_ht, view_mask=vm_d)
                d_aemb = model.action_encoder(d_a)
                roll = d_emb[:, :history_size]
                bptt_losses = []
                pred_steps: List[torch.Tensor] = []
                for k in range(rollout_steps):
                    pred_next = model.predict(roll[:, -history_size:], d_aemb[:, k : k + history_size])[:, -1:]
                    pred_steps.append(pred_next)
                    tgt_next = d_emb[:, history_size + k : history_size + k + 1].detach()
                    bptt_losses.append((pred_next.float() - tgt_next.float()).pow(2).mean())
                    roll = torch.cat([roll, pred_next], dim=1)
                bptt_loss = torch.stack(bptt_losses).mean()

                d_idm_pred = model.idm_head(torch.cat([d_emb[:, :-1].float(), d_emb[:, 1:].float()], dim=-1))
                idm_demo = (d_idm_pred - d_a[:, :-1].float()).pow(2).mean()

                all_fb = torch.cat([
                    fb["ctx_b"].to(device, non_blocking=True).float(),
                    fb["f1_b"].to(device, non_blocking=True).float().unsqueeze(1),
                    fb["f2_b"].to(device, non_blocking=True).float().unsqueeze(1),
                ], dim=1)
                all_fh = torch.cat([
                    fb["ctx_h"].to(device, non_blocking=True).float(),
                    fb["f1_h"].to(device, non_blocking=True).float().unsqueeze(1),
                    fb["f2_h"].to(device, non_blocking=True).float().unsqueeze(1),
                ], dim=1)
                f_emb = model.encode_dual_tokens(all_fb, all_fh, view_mask=vm_f)
                f_ctx = f_emb[:, :history_size]
                f_z1 = f_emb[:, history_size]
                f_z2 = f_emb[:, history_size + 1]
                f_ctx_a = fb["ctx_a"].to(device, non_blocking=True).float()
                f_a1 = fb["a1"].to(device, non_blocking=True).float()
                f_a2 = fb["a2"].to(device, non_blocking=True).float()
                sa1 = torch.cat([f_ctx_a, f_a1.unsqueeze(1)], dim=1)
                sa2 = torch.cat([f_ctx_a, f_a2.unsqueeze(1)], dim=1)
                p1 = model.predict(f_ctx, model.action_encoder(sa1))[:, -1]
                p2 = model.predict(f_ctx, model.action_encoder(sa2))[:, -1]

                aux_pred = 0.5 * ((p1.float() - f_z1.detach().float()).pow(2).mean() + (p2.float() - f_z2.detach().float()).pow(2).mean())
                fork_diff_l, _, _ = compute_fork_diff_loss(p1.float(), p2.float(), f_z1.float(), f_z2.float(), cos_weight=fork_cos_weight)
                idm_f1 = (model.idm_head(torch.cat([f_ctx[:, -1].float(), f_z1.float()], dim=-1)) - f_a1.float()).pow(2).mean()
                idm_f2 = (model.idm_head(torch.cat([f_ctx[:, -1].float(), f_z2.float()], dim=-1)) - f_a2.float()).pow(2).mean()
                idm_loss = 0.5 * (idm_demo + 0.5 * (idm_f1 + idm_f2))

            demo_sig = sigreg(d_emb.float().transpose(0, 1))
            aux_sig = sigreg(torch.cat([f_z1.float(), f_z2.float()], dim=0).unsqueeze(0))
            sig_loss = 0.5 * (demo_sig + aux_sig)

            distill_loss = torch.tensor(0.0, device=device)
            if lambda_distill > 0.0 and model.s2_align_head is not None:
                d_loss_demo, _, _ = compute_s2_to_s1_distill_losses(
                    d_emb, pred_steps, d_s2, model.s2_align_head, history_size=history_size,
                )
                s2_f1 = fb["s2_f1"].to(device, non_blocking=True).float().detach()
                s2_f2 = fb["s2_f2"].to(device, non_blocking=True).float().detach()
                s1_df_al = model.s2_align_head(f_z1.float()) - model.s2_align_head(f_z2.float())
                s2_df = s2_f1 - s2_f2
                f_delta_loss = (s1_df_al - s2_df).pow(2).mean() + 0.25 * (
                    1.0 - F.cosine_similarity(s1_df_al, s2_df, dim=-1, eps=1e-6)
                ).mean()
                distill_loss = d_loss_demo + 0.35 * f_delta_loss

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
        if ep in (1, epochs // 2, epochs):
            print(
                f"[{tag}] ep={ep:02d}/{epochs} tot={last_tot:.4f} distill={last_dist:.4f} "
                f"vdrop={view_dropout_p:.2f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    inf_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if not k.startswith("s2_align_head.")}
    safetensors_save(inf_sd, str(out_ckpt))
    return {
        "tag": tag,
        "epochs": epochs,
        "lambda_distill": float(lambda_distill),
        "view_dropout_p": float(view_dropout_p),
        "inference_param_count": model.inference_param_count(),
        "saved_tensor_count": len(inf_sd),
        "final_total_loss": round(last_tot, 5),
        "final_distill_loss": round(last_dist, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(out_ckpt),
        "checkpoint_sha256": sha256_file(out_ckpt),
    }


# ---------------------------------------------------------------------------
# Unified Goal-Conditioned & Multi-Task Equal-SNR (0.0800) Rectified Flow Policy
# ---------------------------------------------------------------------------

class GoalConditionedFlowPolicy(nn.Module):
    """Equal-SNR Rectified Flow conditioned on `(z_t_std, proprio_16d_norm, goal_pos_3d_norm[, task_onehot])`."""

    def __init__(
        self,
        embed_dim: int = 192,
        proprio_dim: int = PROPRIO_DIM,
        goal_dim: int = GOAL_DIM,
        task_dim: int = 0,
        chunk_size: int = 8,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 512,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proprio_dim = proprio_dim
        self.goal_dim = goal_dim
        self.task_dim = task_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.flat_act_dim = chunk_size * action_dim

        self.time_emb = SinusoidalTimeEmb(64)
        # Compact 32-dim Causal Proprio-Gated Goal-Token projection (matches Phase 5A; prevents Episode-ID memorization)
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.task_encoder = (
            nn.Sequential(nn.Linear(task_dim, 32), nn.LayerNorm(32), nn.SiLU())
            if task_dim > 0
            else None
        )
        cond_dim = embed_dim + proprio_dim + 32 + (32 if task_dim > 0 else 0) + 64
        self.in_proj = nn.Linear(self.flat_act_dim + cond_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(0.08),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_blocks)
        ])
        self.out_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.flat_act_dim))

    def forward(
        self,
        x_t: torch.Tensor,         # (B, chunk_size * 8)
        t: torch.Tensor,           # (B,)
        z_t_std: torch.Tensor,     # (B, D)
        prop_norm: torch.Tensor,   # (B, 16)
        goal_norm: torch.Tensor,   # (B, 3)
        task_oh: Optional[torch.Tensor] = None,  # (B, task_dim)
    ) -> torch.Tensor:
        parts = [x_t, z_t_std, prop_norm, self.goal_encoder(goal_norm), self.time_emb(t)]
        if self.task_encoder is not None:
            assert task_oh is not None, "Multi-task policy requires task_oh tensor!"
            parts.append(self.task_encoder(task_oh))
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_head(h)

    @torch.no_grad()
    def sample_chunks(
        self,
        z_t_std: torch.Tensor,     # (1, D)
        prop_norm: torch.Tensor,   # (1, 16)
        goal_norm: torch.Tensor,   # (1, 3)
        task_oh: Optional[torch.Tensor] = None,  # (1, task_dim)
        num_samples: int = 1,
        ode_steps: int = 8,
        noise_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        dev = z_t_std.device
        x = torch.randn((num_samples, self.flat_act_dim), device=dev, generator=generator) * noise_scale
        zc = z_t_std.expand(num_samples, -1)
        pn = prop_norm.expand(num_samples, -1)
        gn = goal_norm.expand(num_samples, -1)
        tk = task_oh.expand(num_samples, -1) if task_oh is not None else None
        dt = 1.0 / float(ode_steps)
        for k in range(ode_steps):
            t_val = torch.full((num_samples,), (k + 0.5) * dt, device=dev, dtype=torch.float32)
            v = self.forward(x, t_val, zc, pn, gn, tk)
            x = x + dt * v
        return x.view(num_samples, self.chunk_size, self.action_dim)


def build_goal_flow_dataset(
    z_frames_list: Sequence[np.ndarray],   # list of views [(N, D), ...] -> first view used for val/stats!
    proprio_16d: np.ndarray,               # (N, 16)
    goal_pos_3d: np.ndarray,               # (N, 3)
    actions: np.ndarray,                   # (N, 8)
    qpos: np.ndarray,                      # (N, 9)
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_task_ids: Optional[np.ndarray] = None,  # (N_ep,) int in {0,1,2} or None
    chunk_size: int = 8,
    train_ep_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build Equal-SNR (post_norm_std==1.0000) flow training data strictly from train episodes."""
    assert len(z_frames_list) >= 1
    z_clean = z_frames_list[0]
    num_ep = len(ep_starts)
    if train_ep_mask is None:
        n_tr = int(0.9 * num_ep)
        train_ep_mask = np.zeros(num_ep, dtype=bool)
        train_ep_mask[:n_tr] = True

    task_dim = 3 if ep_task_ids is not None else 0
    causal_goal_4d = compute_causal_goal_feature_np(proprio_16d, goal_pos_3d)

    def _collect_from_view(z_arr: np.ndarray, is_train_split: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zs, ps, gs, ts, chs, tids = [], [], [], [], [], []
        for ep in range(num_ep):
            if bool(train_ep_mask[ep]) != bool(is_train_split):
                continue
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            tid = int(ep_task_ids[ep]) if ep_task_ids is not None else 0
            oh = np.zeros((task_dim,), dtype=np.float32)
            if task_dim > 0:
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

    tr_z_list, tr_p_list, tr_g_list, tr_t_list, tr_c_list, tr_tid_list = [], [], [], [], [], []
    for z_v in z_frames_list:
        zz, pp, gg, tt, cc, tid = _collect_from_view(z_v, is_train_split=True)
        tr_z_list.append(zz)
        tr_p_list.append(pp)
        tr_g_list.append(gg)
        tr_t_list.append(tt)
        tr_c_list.append(cc)
        tr_tid_list.append(tid)

    tr_z = np.concatenate(tr_z_list, axis=0)
    tr_p = np.concatenate(tr_p_list, axis=0)
    tr_g = np.concatenate(tr_g_list, axis=0)
    tr_t = np.concatenate(tr_t_list, axis=0)
    tr_c = np.concatenate(tr_c_list, axis=0)
    tr_tid = np.concatenate(tr_tid_list, axis=0)

    va_z, va_p, va_g, va_t, va_c, va_tid = _collect_from_view(z_clean, is_train_split=False)

    # Fit ALL normalizers strictly on training split (zero val/test leakage!)
    z_mean = tr_z.mean(axis=0).astype(np.float32)
    z_std = np.maximum(tr_z.std(axis=0), 1e-4).astype(np.float32)
    p_mean = tr_p.mean(axis=0).astype(np.float32)
    p_std = np.maximum(tr_p.std(axis=0), 1e-4).astype(np.float32)
    # Zero-centered scaling on active gated delta_goal so ungated (gate==0) stays EXACT 0.0!
    g_mean = np.zeros(GOAL_DIM, dtype=np.float32)
    g_std = np.ones(GOAL_DIM, dtype=np.float32)
    active_m = tr_g[:, 3] > 0.5
    if np.any(active_m):
        g_std[:3] = np.maximum(tr_g[active_m, :3].std(axis=0).astype(np.float32), 1e-3)

    flat_c = tr_c.reshape(-1, ACTION_DIM)
    a_q01 = np.percentile(flat_c, 1.0, axis=0).astype(np.float32)
    a_q99 = np.percentile(flat_c, 99.0, axis=0).astype(np.float32)
    a_q01[7], a_q99[7] = -1.0, 1.0
    span = np.maximum(a_q99 - a_q01, 1e-3)
    a_q99 = a_q01 + span

    tr_z_std = (tr_z - z_mean) / z_std
    va_z_std = (va_z - z_mean) / z_std
    post_std = float(tr_z_std.std(axis=0).mean())

    return {
        "tr_z_std": tr_z_std.astype(np.float32),
        "va_z_std": va_z_std.astype(np.float32),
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
        "raw_z_mean_dim_std": round(float(tr_z.std(axis=0).mean()), 5),
        "post_norm_z_mean_dim_std": round(post_std, 5),
    }


def make_goal_flow_norm_tensors(data: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    cs = int(data["chunk_size"])
    q01_f = np.tile(data["a_q01"], cs).astype(np.float32)
    q99_f = np.tile(data["a_q99"], cs).astype(np.float32)
    return {
        "z_mean": torch.from_numpy(data["z_mean"]).to(device),
        "z_std": torch.from_numpy(data["z_std"]).to(device),
        "p_mean": torch.from_numpy(data["p_mean"]).to(device),
        "p_std": torch.from_numpy(data["p_std"]).to(device),
        "g_mean": torch.from_numpy(data["g_mean"]).to(device),
        "g_std": torch.from_numpy(data["g_std"]).to(device),
        "q01_f": torch.from_numpy(q01_f).to(device),
        "q99_f": torch.from_numpy(q99_f).to(device),
    }


def train_goal_equal_snr_flow(
    data: Dict[str, Any],
    epochs: int = 180,
    batch_size: int = 256,
    lr: float = 3e-4,
    latent_noise_std: float = 0.08,
    seed: int = 9530,
    device: torch.device = torch.device("cpu"),
    ckpt_path: Optional[Path] = None,
    tag: str = "goal_flow",
    task_balanced: bool = False,
) -> Tuple[GoalConditionedFlowPolicy, Dict[str, Any]]:
    """Train GoalConditionedFlowPolicy with pre-instantiation same-seed alignment & Equal-SNR 0.0800."""
    set_all_seeds(seed)
    embed_dim = int(data["tr_z_std"].shape[1])
    task_dim = int(data["task_dim"])
    chunk_size = int(data["chunk_size"])
    pol = GoalConditionedFlowPolicy(
        embed_dim=embed_dim, proprio_dim=PROPRIO_DIM, goal_dim=GOAL_DIM, task_dim=task_dim,
        chunk_size=chunk_size, action_dim=ACTION_DIM, hidden_dim=512, num_blocks=4,
    ).to(device)

    nt = make_goal_flow_norm_tensors(data, device)
    tr_z = torch.from_numpy(data["tr_z_std"])
    tr_p = torch.from_numpy(data["tr_p_norm"])
    tr_g = torch.from_numpy(data["tr_g_norm"])
    tr_t = torch.from_numpy(data["tr_task_oh"])
    tr_c = torch.from_numpy(data["tr_chunk"].reshape(-1, chunk_size * ACTION_DIM))

    va_z = torch.from_numpy(data["va_z_std"]).to(device)
    va_p = torch.from_numpy(data["va_p_norm"]).to(device)
    va_g = torch.from_numpy(data["va_g_norm"]).to(device)
    va_t = torch.from_numpy(data["va_task_oh"]).to(device) if task_dim > 0 else None
    va_c = norm_q01_q99_torch(
        torch.from_numpy(data["va_chunk"].reshape(-1, chunk_size * ACTION_DIM)).to(device),
        nt["q01_f"], nt["q99_f"],
    )

    ds = TensorDataset(tr_z, tr_p, tr_g, tr_t, tr_c)
    if task_balanced and task_dim > 0:
        tids = data["tr_task_ids"]
        counts = np.bincount(tids, minlength=task_dim).astype(np.float64)
        w = np.array([1.0 / max(counts[t], 1.0) for t in tids], dtype=np.float64)
        g_samp = torch.Generator()
        g_samp.manual_seed(seed + 7)
        sampler = WeightedRandomSampler(weights=torch.from_numpy(w), num_samples=len(tids), replacement=True, generator=g_samp)
        loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=False)
    else:
        g_dl = torch.Generator()
        g_dl.manual_seed(seed + 7)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g_dl)

    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_va = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        pol.train()
        ep_l = []
        for bz, bp, bg, bt, bc in loader:
            bz = bz.to(device, non_blocking=True)
            bp = bp.to(device, non_blocking=True)
            bg = bg.to(device, non_blocking=True)
            bt_in = bt.to(device, non_blocking=True) if task_dim > 0 else None
            x1 = norm_q01_q99_torch(bc.to(device, non_blocking=True), nt["q01_f"], nt["q99_f"])
            x0 = torch.randn_like(x1)
            t_f = torch.rand((x1.shape[0],), device=device)
            xt = (1.0 - t_f.unsqueeze(-1)) * x0 + t_f.unsqueeze(-1) * x1
            v_tgt = x1 - x0

            bz_n = bz + torch.randn_like(bz) * float(latent_noise_std)
            # Small regularization noise strictly on active gated delta_goal (ungated stays EXACT 0.0!)
            bg_n = bg.clone()
            bg_n[:, :3] = bg_n[:, :3] + torch.randn_like(bg_n[:, :3]) * 0.02 * bg_n[:, 3:4]
            v_pred = pol(xt, t_f, bz_n, bp, bg_n, bt_in)
            loss = (v_pred - v_tgt).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
            opt.step()
            ep_l.append(float(loss.item()))
        sched.step()

        pol.eval()
        with torch.no_grad():
            g_val = torch.Generator(device=device)
            g_val.manual_seed(seed + 999)
            x0_v = torch.randn(va_c.shape, device=device, generator=g_val)
            tv = torch.full((va_c.shape[0],), 0.5, device=device)
            xt_v = 0.5 * x0_v + 0.5 * va_c
            vp = pol(xt_v, tv, va_z, va_p, va_g, va_t)
            va_mse = float((vp - (va_c - x0_v)).pow(2).mean().item())
        if va_mse < best_va:
            best_va = va_mse
            best_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
        if ep in (epochs // 2, epochs):
            print(f"[{tag}] ep={ep:03d}/{epochs} tr_mse={np.mean(ep_l):.5f} va_mse={va_mse:.5f}", flush=True)

    assert best_sd is not None
    pol.load_state_dict(best_sd)
    pol.eval()
    ckpt_sha = ""
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        safetensors_save({k: v.contiguous() for k, v in best_sd.items()}, str(ckpt_path))
        ckpt_sha = sha256_file(ckpt_path)

    post_std = float(data["post_norm_z_mean_dim_std"])
    eff_snr = round(float(latent_noise_std) / max(post_std, 1e-6), 5)
    meta = {
        "tag": tag,
        "epochs": epochs,
        "chunk_size": chunk_size,
        "task_dim": task_dim,
        "task_balanced": bool(task_balanced),
        "equal_snr_standardized_before_noise": True,
        "raw_z_mean_dim_std": data["raw_z_mean_dim_std"],
        "post_norm_z_mean_dim_std": post_std,
        "latent_noise_std": float(latent_noise_std),
        "effective_relative_noise_snr_zt": eff_snr,
        "best_val_flow_mse": round(best_va, 6),
        "num_train_samples": int(len(tr_z)),
        "num_val_samples": int(len(va_z)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path) if ckpt_path else "",
        "checkpoint_sha256": ckpt_sha,
    }
    return pol, meta


# ---------------------------------------------------------------------------
# Unified Multi-Task Closed-Loop Evaluators (Dual Latency REM-P4-1 + Funnel REM-P4-2)
# ---------------------------------------------------------------------------

class PushCubeEvalWrapper:
    """Lightweight deterministic PushCube-v1 (panda, pd_joint_pos, 224x224) wrapper for unified eval."""

    def __init__(self, img_size: int = IMG_SIZE, max_episode_steps: int = 160):
        assert_commercial_safe_phase5_task("PushCube-v1")
        import gymnasium as gym  # noqa: PLC0415
        import mani_skill.envs  # noqa: F401, PLC0415

        self.env = gym.make(
            "PushCube-v1",
            num_envs=1,
            obs_mode="rgbd",
            control_mode=CONTROL_MODE,
            robot_uids="panda",
            sim_backend="cpu",
            render_backend="gpu",
            sensor_configs=dict(width=img_size, height=img_size),
            max_episode_steps=int(max_episode_steps),
        )
        self.act_low = np.asarray(self.env.action_space.low, dtype=np.float32).reshape(-1)
        self.act_high = np.asarray(self.env.action_space.high, dtype=np.float32).reshape(-1)
        self.u = self.env.unwrapped
        self.last_obs: Optional[Dict[str, Any]] = None
        self.last_info: Optional[Dict[str, Any]] = None

    def close(self) -> None:
        self.env.close()

    def reset(self, seed: int) -> Dict[str, Any]:
        obs, info = self.env.reset(seed=int(seed))
        self.last_obs, self.last_info = obs, info
        return self.read_state()

    def read_state(self) -> Dict[str, Any]:
        assert self.last_obs is not None and self.last_info is not None
        rgb = _to_np(self.last_obs["sensor_data"]["base_camera"]["rgb"])
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        qpos = _to_np(self.last_obs["agent"]["qpos"]).astype(np.float32).reshape(9)
        tcp_pose = _to_np(self.last_obs["extra"]["tcp_pose"]).astype(np.float32).reshape(7)
        cube_pos = _to_np(self.u.obj.pose.p).astype(np.float32).reshape(3).copy()
        goal_pos = _to_np(self.u.goal_region.pose.p).astype(np.float32).reshape(3).copy()
        return {
            "base_rgb": np.ascontiguousarray(rgb[..., :3]).copy(),
            "qpos": qpos,
            "tcp_pose": tcp_pose,
            "proprio_16d": np.concatenate([qpos, tcp_pose], axis=0).astype(np.float32),
            "cube_pos": cube_pos,
            "goal_pos": goal_pos,
            "is_success": bool(_to_np(self.last_info.get("success", False))),
        }

    def step_action(self, action: np.ndarray, repeat: int = ACTION_REPEAT) -> Dict[str, Any]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM), self.act_low, self.act_high)
        any_ok = False
        for _ in range(int(repeat)):
            obs, _r, _tm, _tr, info = self.env.step(act)
            self.last_obs, self.last_info = obs, info
            if bool(_to_np(info.get("success", False))):
                any_ok = True
        st = self.read_state()
        st["is_success"] = bool(st["is_success"] or any_ok)
        return st


@torch.no_grad()
def _encode_one_frame_dinov2(
    backbone: FrozenPretrainedBackbone,
    rgb_uint8: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    x = torch.from_numpy(rgb_uint8).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    return backbone.extract_tokens(x).float()


@torch.no_grad()
def evaluate_pickcube_goal_arm(
    arm_name: str,
    domain: str,
    env: Any,
    test_seeds: Sequence[int],
    dino_backbone: FrozenPretrainedBackbone,
    wm: nn.Module,
    flow_pol: GoalConditionedFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    dual_view: bool,
    device: torch.device,
    max_macro_steps: int = 80,
    replan_every: int = 2,
    ode_steps: int = 8,
    task_oh_np: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate SingleView or DualView 19D Goal-Token arm on PickCube-v1 with dual latency (REM-P4-1)."""
    wm.eval()
    flow_pol.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    episodes: List[Dict[str, Any]] = []
    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    task_t = (
        torch.from_numpy(task_oh_np).to(device).unsqueeze(0).float()
        if task_oh_np is not None
        else None
    )

    for s_idx, seed in enumerate(test_seeds):
        st = env.reset(seed=int(seed))
        tracker = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        tracker.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
        g_eval = torch.Generator(device=device)
        g_eval.manual_seed(95000 + int(seed))

        cached_chunk: Optional[np.ndarray] = None
        chunk_ptr = 0
        steps_run = 0

        for step_i in range(int(max_macro_steps)):
            need_replan = (cached_chunk is None) or (chunk_ptr >= replan_every) or (chunk_ptr >= len(cached_chunk))
            if need_replan:
                # REM-P5-3: apply CPU domain perturbation BEFORE model inference timer t0 (aligned with Phase 5A)
                b_img = apply_domain_perturbation(st["base_rgb"], domain=domain, ep_seed=int(seed), step_idx=step_i, camera="base_camera")
                h_img = (
                    apply_domain_perturbation(st["hand_rgb"], domain=domain, ep_seed=int(seed), step_idx=step_i, camera="hand_camera")
                    if dual_view
                    else None
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                tb = _encode_one_frame_dinov2(dino_backbone, b_img, device)
                if dual_view:
                    assert h_img is not None
                    th = _encode_one_frame_dinov2(dino_backbone, h_img, device)
                    z_t = wm.encode_dual_tokens(tb, th)  # (1, 192)
                else:
                    z_t = wm.encode_tokens(tb)  # (1, 192)

                z_std = (z_t - norm_t["z_mean"]) / norm_t["z_std"]
                p_norm = (torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                cg4 = compute_causal_goal_feature_np(st["proprio_16d"], st["goal_pos"])
                g_norm = (torch.from_numpy(cg4).to(device).unsqueeze(0) - norm_t["g_mean"]) / norm_t["g_std"]
                chunk_norm = flow_pol.sample_chunks(z_std, p_norm, g_norm, task_oh=task_t, num_samples=1, ode_steps=ode_steps, generator=g_eval)
                chunk_rel = denorm_q01_q99_torch(
                    chunk_norm.reshape(1, -1), norm_t["q01_f"], norm_t["q99_f"]
                ).reshape(flow_pol.chunk_size, ACTION_DIM).cpu().numpy()
                q_cur = st["qpos"][:7]
                abs_chunk = np.zeros_like(chunk_rel)
                abs_chunk[:, :7] = np.clip(q_cur[None, :] + chunk_rel[:, :7], env.arm_lo[None, :], env.arm_hi[None, :])
                abs_chunk[:, 7] = np.clip(chunk_rel[:, 7], -1.0, 1.0)
                cached_chunk = abs_chunk
                chunk_ptr = 0
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(lat_ms)
                all_step_lats_ms.append(lat_ms)
            else:
                t0 = time.perf_counter()
                all_step_lats_ms.append((time.perf_counter() - t0) * 1000.0)

            act = cached_chunk[chunk_ptr]
            chunk_ptr += 1
            st = env.step_action(act, repeat=ACTION_REPEAT)
            steps_run += 1
            tracker.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if tracker.solved:
                break

        episodes.append(tracker.summarize(seed=int(seed), final_cube_pos=st["cube_pos"], macro_steps=steps_run))

    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    agg = aggregate_pickcube_episodes(arm_name, domain, episodes, all_step_lats_ms, peak_vram)
    r_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(r_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(r_arr, 95)), 3)
    agg["replan_every"] = int(replan_every)
    agg["task"] = "PickCube-v1"
    print(
        f"  [{arm_name} | PickCube | {domain}] Solved={agg['success_rate']*100:.1f}% "
        f"Lift={agg['funnel']['lifted_cube_rate']*100:.1f}% Grasp={agg['funnel']['grasped_cube_rate']*100:.1f}% "
        f"Dist={agg['mean_final_cube_to_goal_dist_m']*100:.2f}cm "
        f"step={agg['mean_step_latency_ms']:.2f}ms replan={agg['mean_replan_latency_ms']:.2f}ms",
        flush=True,
    )
    return agg


@torch.no_grad()
def evaluate_planar_cube_task_arm(
    arm_name: str,
    task_id: str,
    domain: str,
    env: Any,
    test_seeds: Sequence[int],
    dino_backbone: FrozenPretrainedBackbone,
    wm: S1DINOv2WorldModel,
    flow_pol: GoalConditionedFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    task_oh_np: np.ndarray,
    device: torch.device,
    max_macro_steps: int = 60,
    replan_every: int = 2,
    ode_steps: int = 8,
) -> Dict[str, Any]:
    """Evaluate unified 22M policy on PushCube-v1 or PullCube-v1 with dual latency (REM-P4-1)."""
    wm.eval()
    flow_pol.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    episodes: List[Dict[str, Any]] = []
    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    task_t = torch.from_numpy(task_oh_np).to(device).unsqueeze(0).float()

    for seed in test_seeds:
        st = env.reset(seed=int(seed))
        init_d = float(np.linalg.norm(st["cube_pos"][:2] - st["goal_pos"][:2]))
        min_d = init_d
        solved = bool(st["is_success"])
        g_eval = torch.Generator(device=device)
        g_eval.manual_seed(96000 + TASK_TO_IDX[task_id] * 1000 + int(seed))

        cached_chunk: Optional[np.ndarray] = None
        chunk_ptr = 0
        steps_run = 0

        for step_i in range(int(max_macro_steps)):
            need_replan = (cached_chunk is None) or (chunk_ptr >= replan_every) or (chunk_ptr >= len(cached_chunk))
            if need_replan:
                # REM-P5-3: apply CPU domain perturbation BEFORE model inference timer t0 (aligned with Phase 5A)
                b_img = apply_domain_perturbation(st["base_rgb"], domain=domain, ep_seed=int(seed), step_idx=step_i, camera="base_camera")
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                tb = _encode_one_frame_dinov2(dino_backbone, b_img, device)
                z_t = wm.encode_tokens(tb)
                z_std = (z_t - norm_t["z_mean"]) / norm_t["z_std"]
                p_norm = (torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                cg4 = compute_causal_goal_feature_np(st["proprio_16d"], st["goal_pos"])
                g_norm = (torch.from_numpy(cg4).to(device).unsqueeze(0) - norm_t["g_mean"]) / norm_t["g_std"]
                chunk_norm = flow_pol.sample_chunks(z_std, p_norm, g_norm, task_oh=task_t, num_samples=1, ode_steps=ode_steps, generator=g_eval)
                chunk_rel = denorm_q01_q99_torch(
                    chunk_norm.reshape(1, -1), norm_t["q01_f"], norm_t["q99_f"]
                ).reshape(flow_pol.chunk_size, ACTION_DIM).cpu().numpy()
                q_cur = st["qpos"][:7]
                abs_chunk = np.zeros_like(chunk_rel)
                abs_chunk[:, :7] = np.clip(q_cur[None, :] + chunk_rel[:, :7], env.act_low[:7][None, :], env.act_high[:7][None, :])
                abs_chunk[:, 7] = np.clip(chunk_rel[:, 7], -1.0, 1.0)
                cached_chunk = abs_chunk
                chunk_ptr = 0
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(lat_ms)
                all_step_lats_ms.append(lat_ms)
            else:
                t0 = time.perf_counter()
                all_step_lats_ms.append((time.perf_counter() - t0) * 1000.0)

            act = cached_chunk[chunk_ptr]
            chunk_ptr += 1
            st = env.step_action(act, repeat=ACTION_REPEAT)
            steps_run += 1
            cur_d = float(np.linalg.norm(st["cube_pos"][:2] - st["goal_pos"][:2]))
            min_d = min(min_d, cur_d)
            if st["is_success"]:
                solved = True
                break

        fdist = float(np.linalg.norm(st["cube_pos"][:2] - st["goal_pos"][:2]))
        episodes.append({
            "seed": int(seed),
            "task": task_id,
            "success": bool(solved),
            "solved": bool(solved),
            "macro_steps": int(steps_run),
            "init_cube_to_goal_dist_m": round(init_d, 5),
            "final_cube_to_goal_dist_m": round(fdist, 5),
            "min_cube_to_goal_dist_m": round(min_d, 5),
        })

    n = len(episodes)
    sol = np.array([e["solved"] for e in episodes], dtype=bool)
    fdist_arr = np.array([e["final_cube_to_goal_dist_m"] for e in episodes], dtype=np.float64)
    idist_arr = np.array([e["init_cube_to_goal_dist_m"] for e in episodes], dtype=np.float64)
    s_arr = np.asarray(all_step_lats_ms, dtype=np.float64) if all_step_lats_ms else np.zeros(1)
    r_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    res = {
        "method": arm_name,
        "task": task_id,
        "domain": domain,
        "num_episodes": n,
        "success_count": int(sol.sum()),
        "success_rate": round(float(sol.mean()), 4),
        "mean_final_cube_to_goal_dist_m": round(float(fdist_arr.mean()), 5),
        "median_final_cube_to_goal_dist_m": round(float(np.median(fdist_arr)), 5),
        "mean_dist_reduction_pct": round((1.0 - float(fdist_arr.mean()) / max(float(idist_arr.mean()), 1e-6)) * 100.0, 2),
        "mean_step_latency_ms": round(float(np.mean(s_arr)), 3),
        "p95_step_latency_ms": round(float(np.percentile(s_arr, 95)), 3),
        "mean_replan_latency_ms": round(float(np.mean(r_arr)), 3),
        "p95_replan_latency_ms": round(float(np.percentile(r_arr, 95)), 3),
        "replan_every": int(replan_every),
        "peak_vram_mib": round(peak_vram, 1),
        "episodes": episodes,
    }
    print(
        f"  [{arm_name} | {task_id} | {domain}] Solved={res['success_rate']*100:.1f}% ({res['success_count']}/{n}) "
        f"Dist={res['mean_final_cube_to_goal_dist_m']*100:.2f}cm "
        f"step={res['mean_step_latency_ms']:.2f}ms replan={res['mean_replan_latency_ms']:.2f}ms",
        flush=True,
    )
    return res


def compute_multitask_paired_stats(
    eval_by_domain_task_arm: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    arm_a: str = "multitask_s1_distilled_v5",
    arm_b: str = "multitask_s1_standalone",
    tasks: Sequence[str] = THREE_TASKS,
    domains: Sequence[str] = EVAL_DOMAINS,
) -> Dict[str, Any]:
    """Compute per-task (n=48), per-domain pooled (n=144), and grand-pooled (n=432) exact paired statistics."""
    by_domain_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    by_domain_pooled: Dict[str, Dict[str, Any]] = {}
    grand_a: List[Dict[str, Any]] = []
    grand_b: List[Dict[str, Any]] = []

    for dom in domains:
        by_domain_task[dom] = {}
        dom_a: List[Dict[str, Any]] = []
        dom_b: List[Dict[str, Any]] = []
        for t_idx, task_id in enumerate(tasks):
            ep_a = eval_by_domain_task_arm[dom][task_id][arm_a]["episodes"]
            ep_b = eval_by_domain_task_arm[dom][task_id][arm_b]["episodes"]
            by_domain_task[dom][task_id] = paired_stats_pickcube(arm_a, arm_b, ep_a, ep_b)
            # Re-key synthetic paired IDs `(t_idx * 100000 + seed)` so pooled assertion verifies exact (task, seed) alignment
            for ea, eb in zip(ep_a, ep_b):
                assert int(ea["seed"]) == int(eb["seed"])
                pa = {
                    "seed": int(t_idx * 100000 + int(ea["seed"])),
                    "solved": bool(ea["solved"]),
                    "final_cube_to_goal_dist_m": float(ea["final_cube_to_goal_dist_m"]),
                }
                pb = {
                    "seed": int(t_idx * 100000 + int(eb["seed"])),
                    "solved": bool(eb["solved"]),
                    "final_cube_to_goal_dist_m": float(eb["final_cube_to_goal_dist_m"]),
                }
                dom_a.append(pa)
                dom_b.append(pb)
                d_idx = list(domains).index(dom)
                grand_a.append({**pa, "seed": int(d_idx * 1000000 + pa["seed"])})
                grand_b.append({**pb, "seed": int(d_idx * 1000000 + pb["seed"])})

        by_domain_pooled[dom] = paired_stats_pickcube(arm_a, arm_b, dom_a, dom_b)

    grand_pooled = paired_stats_pickcube(arm_a, arm_b, grand_a, grand_b)
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "by_domain_task_n48": by_domain_task,
        "by_domain_pooled_n144": by_domain_pooled,
        "grand_pooled_n432": grand_pooled,
    }


# ---------------------------------------------------------------------------
# Dataset Loaders (Zero-Leakage Enforced)
# ---------------------------------------------------------------------------

def load_pickcube_p4_dualview_datasets(
    demos_h5: Path,
    forks_h5: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    with h5py.File(demos_h5, "r") as f:
        demos = {
            "base_pixels": f["base_pixels"][:],
            "hand_pixels": f["hand_pixels"][:],
            "actions": f["actions"][:].astype(np.float32),
            "qpos": f["qpos"][:].astype(np.float32),
            "proprio_16d": f["proprio_16d"][:].astype(np.float32),
            "phys_9d": f["phys_9d"][:].astype(np.float32),
            "ep_starts": f["ep_starts"][:].astype(np.int64),
            "ep_lengths": f["ep_lengths"][:].astype(np.int64),
            "ep_seeds": f["ep_seeds"][:].astype(np.int64),
            "sha256": sha256_file(demos_h5),
            "training_frames_ood_augmented": bool(f.attrs.get("training_frames_ood_augmented", False)),
            "training_frames_occluded": bool(f.attrs.get("training_frames_occluded", False)),
        }
    assert_no_blind_seed_leakage(demos["ep_seeds"], enforce_train_range=True)
    assert not demos["training_frames_ood_augmented"] and not demos["training_frames_occluded"]

    with h5py.File(forks_h5, "r") as f:
        forks = {
            "ctx_base_pixels": f["ctx_base_pixels"][:],
            "ctx_hand_pixels": f["ctx_hand_pixels"][:],
            "fut1_base_pixels": f["fut1_base_pixels"][:],
            "fut2_base_pixels": f["fut2_base_pixels"][:],
            "fut1_hand_pixels": f["fut1_hand_pixels"][:],
            "fut2_hand_pixels": f["fut2_hand_pixels"][:],
            "ctx_qpos": f["ctx_qpos"][:].astype(np.float32),
            "ctx_actions": f["ctx_actions"][:].astype(np.float32),
            "act1": f["act1"][:].astype(np.float32),
            "act2": f["act2"][:].astype(np.float32),
            "ep_seeds": f["ep_seeds"][:].astype(np.int64),
            "episode_id": f["episode_id"][:].astype(np.int64),
            "sha256": sha256_file(forks_h5),
        }
    assert_no_blind_seed_leakage(forks["ep_seeds"], enforce_train_range=True)
    return demos, forks


def load_merged_three_task_datasets(
    push_demos_h5: Path,
    push_forks_h5: Path,
    pull_demos_h5: Path,
    pull_forks_h5: Path,
    pick_demos_h5: Path,
    pick_forks_h5: Path,
    forks_per_task: int = 512,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Merge PushCube (200) + PullCube (200) + PickCube (200) = 600 clean demos + 1,536 balanced forks."""
    all_px, all_act, all_q, all_prop, all_goal = [], [], [], [], []
    all_starts, all_lens, all_tids, all_train_mask = [], [], [], []
    dataset_audit: Dict[str, Any] = {}
    cursor = 0

    def _append_demo_task(task_id: str, h5_path: Path, px_key: str, goal_fn: Any) -> None:
        nonlocal cursor
        assert_commercial_safe_phase5_task(task_id)
        with h5py.File(h5_path, "r") as f:
            ep_seeds = f["ep_seeds"][:].astype(np.int64)
            assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
            px = f[px_key][:]
            acts = f["actions"][:].astype(np.float32)
            q = f["qpos"][:].astype(np.float32)
            prop = f["proprio_16d"][:].astype(np.float32)
            goal3 = goal_fn(f).astype(np.float32)
            starts = f["ep_starts"][:].astype(np.int64)
            lens = f["ep_lengths"][:].astype(np.int64)
            n_ep = len(starts)
            assert n_ep == 200, f"Expected 200 demos for {task_id}, got {n_ep}"
            n_tr = int(0.9 * n_ep)  # 180 train / 20 val per task -> 540 train / 60 val total
            all_px.append(px)
            all_act.append(acts)
            all_q.append(q)
            all_prop.append(prop)
            all_goal.append(goal3)
            all_starts.append(starts + cursor)
            all_lens.append(lens)
            all_tids.append(np.full((n_ep,), TASK_TO_IDX[task_id], dtype=np.int64))
            tmask = np.zeros(n_ep, dtype=bool)
            tmask[:n_tr] = True
            all_train_mask.append(tmask)
            cursor += len(px)
            dataset_audit[f"{task_id}_demos"] = {
                "path": str(h5_path),
                "sha256": sha256_file(h5_path),
                "num_episodes": n_ep,
                "num_frames": int(len(px)),
                "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
            }

    # PushCube-v1: phys_state[:, 6:8] is (goal_x, goal_y); goal_z is 1e-3 (verified from push_cube.py)
    _append_demo_task(
        "PushCube-v1", push_demos_h5, "pixels",
        lambda f: np.concatenate([f["phys_state"][:, 6:8], np.full((len(f["phys_state"]), 1), 1e-3, dtype=np.float32)], axis=-1),
    )
    _append_demo_task("PullCube-v1", pull_demos_h5, "base_pixels", lambda f: f["phys_9d"][:, 6:9])
    _append_demo_task("PickCube-v1", pick_demos_h5, "base_pixels", lambda f: f["phys_9d"][:, 6:9])

    merged_demos = {
        "base_pixels": np.concatenate(all_px, axis=0),
        "actions": np.concatenate(all_act, axis=0),
        "qpos": np.concatenate(all_q, axis=0),
        "proprio_16d": np.concatenate(all_prop, axis=0),
        "goal_pos_3d": np.concatenate(all_goal, axis=0),
        "ep_starts": np.concatenate(all_starts, axis=0),
        "ep_lengths": np.concatenate(all_lens, axis=0),
        "ep_task_ids": np.concatenate(all_tids, axis=0),
        "train_ep_mask": np.concatenate(all_train_mask, axis=0),
    }

    # Merge balanced forks (512 per task = 1,536 total; train/val split stratified by episode_id within each task)
    f_ctx_px, f_f1_px, f_f2_px, f_ctx_q, f_ctx_a, f_a1, f_a2, f_tid, f_is_val = [], [], [], [], [], [], [], [], []

    def _append_fork_task(task_id: str, h5_path: Path, ctx_k: str, f1_k: str, f2_k: str) -> None:
        with h5py.File(h5_path, "r") as f:
            if "ep_seeds" in f:
                assert_no_blind_seed_leakage(f["ep_seeds"][:], enforce_train_range=True)
            n_avail = len(f["act1"])
            # Deterministic evenly spaced subsample to forks_per_task keeping episode order intact
            idx = np.linspace(0, n_avail - 1, min(forks_per_task, n_avail), dtype=np.int64)
            ep_ids = f["episode_id"][:][idx].astype(np.int64)
            uniq_eps = np.unique(ep_ids)
            val_cut = int(0.80 * len(uniq_eps))
            val_ep_set = set(uniq_eps[val_cut:].tolist())
            is_val = np.array([int(e) in val_ep_set for e in ep_ids], dtype=bool)

            f_ctx_px.append(f[ctx_k][:][idx])
            f_f1_px.append(f[f1_k][:][idx])
            f_f2_px.append(f[f2_k][:][idx])
            f_ctx_q.append(f["ctx_qpos"][:][idx].astype(np.float32))
            f_ctx_a.append(f["ctx_actions"][:][idx].astype(np.float32))
            f_a1.append(f["act1"][:][idx].astype(np.float32))
            f_a2.append(f["act2"][:][idx].astype(np.float32))
            f_tid.append(np.full((len(idx),), TASK_TO_IDX[task_id], dtype=np.int64))
            f_is_val.append(is_val)
            dataset_audit[f"{task_id}_forks"] = {
                "path": str(h5_path),
                "sha256": sha256_file(h5_path),
                "num_forks_used": int(len(idx)),
                "num_val_forks": int(is_val.sum()),
            }

    _append_fork_task("PushCube-v1", push_forks_h5, "ctx_pixels", "fut1_pixels", "fut2_pixels")
    _append_fork_task("PullCube-v1", pull_forks_h5, "ctx_base_pixels", "fut1_base_pixels", "fut2_base_pixels")
    _append_fork_task("PickCube-v1", pick_forks_h5, "ctx_base_pixels", "fut1_base_pixels", "fut2_base_pixels")

    merged_forks = {
        "ctx_base_pixels": np.concatenate(f_ctx_px, axis=0),
        "fut1_base_pixels": np.concatenate(f_f1_px, axis=0),
        "fut2_base_pixels": np.concatenate(f_f2_px, axis=0),
        "ctx_qpos": np.concatenate(f_ctx_q, axis=0),
        "ctx_actions": np.concatenate(f_ctx_a, axis=0),
        "act1": np.concatenate(f_a1, axis=0),
        "act2": np.concatenate(f_a2, axis=0),
        "task_id": np.concatenate(f_tid, axis=0),
        "is_val": np.concatenate(f_is_val, axis=0),
    }
    return merged_demos, merged_forks, dataset_audit


def _fit_and_transform_rel_actions(
    demos_actions: np.ndarray,
    demos_qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    train_ep_mask: np.ndarray,
    forks: Dict[str, Any],
) -> Tuple[ActionStandardScaler, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    demo_rel = compute_relative_actions(demos_actions, demos_qpos)
    tr_idx_list = [np.arange(int(ep_starts[i]), int(ep_starts[i] + ep_lengths[i])) for i in range(len(ep_starts)) if train_ep_mask[i]]
    tr_flat = np.concatenate(tr_idx_list, axis=0)
    scaler = ActionStandardScaler.fit(demo_rel[tr_flat])
    demo_rel_norm = scaler.transform(demo_rel)

    H_f = int(forks["ctx_qpos"].shape[1])
    ctx_a_rel = np.zeros_like(forks["ctx_actions"])
    for t in range(H_f - 1):
        ctx_a_rel[:, t] = compute_relative_actions(forks["ctx_actions"][:, t], forks["ctx_qpos"][:, t])
    a1_rel = compute_relative_actions(forks["act1"], forks["ctx_qpos"][:, -1])
    a2_rel = compute_relative_actions(forks["act2"], forks["ctx_qpos"][:, -1])

    return (
        scaler,
        demo_rel_norm,
        scaler.transform(ctx_a_rel),
        scaler.transform(a1_rel),
        scaler.transform(a2_rel),
    )


# ---------------------------------------------------------------------------
# Part 5B-1 Runner: DualView OOD Resolution on PickCube-v1 (19D Goal-Token)
# ---------------------------------------------------------------------------

def run_part_5b1_dualview(
    args: argparse.Namespace,
    device: torch.device,
    dino_backbone: FrozenPretrainedBackbone,
    vjepa_encoder: nn.Module,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    p1_dir = args.out_dir / "part5b1_dualview"
    p1_dir.mkdir(parents=True, exist_ok=True)
    print("\n================ PART 5B-1: DualView OOD Resolution (PickCube-v1 19D) ================", flush=True)

    demos, forks = load_pickcube_p4_dualview_datasets(args.pick_demos_h5, args.pick_forks_h5)
    n_ep = len(demos["ep_starts"])
    n_tr_ep = int(0.9 * n_ep)
    train_ep_mask = np.zeros(n_ep, dtype=bool)
    train_ep_mask[:n_tr_ep] = True

    scaler, demo_rel_norm, f_ctx_a_norm, f_a1_norm, f_a2_norm = _fit_and_transform_rel_actions(
        demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], train_ep_mask, forks,
    )
    ep_ids_f = forks["episode_id"]
    uniq_f = np.unique(ep_ids_f)
    tr_f_set = set(uniq_f[: int(0.8 * len(uniq_f))].tolist())
    tr_f_idx = np.array([i for i, e in enumerate(ep_ids_f) if int(e) in tr_f_set], dtype=np.int64)

    # 1. Load IMMUTABLE Phase 4B V-JEPA2-S2-PickCube Teacher & extract detached S2 latents (pool_grid=4 -> 16 tokens)
    s2_ckpt_sha_before = sha256_file(args.phase4b_s2_ckpt)
    print(f"[5B-1] Loading immutable Phase 4B S2 teacher {args.phase4b_s2_ckpt} (sha={s2_ckpt_sha_before[:16]}...)", flush=True)
    s2_demo_grid = encode_images_vjepa2(vjepa_encoder, demos["base_pixels"], device=device, batch_size=16, pool_grid=4)["grid"]
    H_f = forks["ctx_base_pixels"].shape[1]
    N_f = len(forks["act1"])
    s2_f_ctx_g = encode_images_vjepa2(
        vjepa_encoder, forks["ctx_base_pixels"].reshape(N_f * H_f, IMG_SIZE, IMG_SIZE, 3),
        device=device, batch_size=16, pool_grid=4,
    )["grid"].reshape(N_f, H_f, 16, -1)
    s2_f_f1_g = encode_images_vjepa2(vjepa_encoder, forks["fut1_base_pixels"], device=device, batch_size=16, pool_grid=4)["grid"]
    s2_f_f2_g = encode_images_vjepa2(vjepa_encoder, forks["fut2_base_pixels"], device=device, batch_size=16, pool_grid=4)["grid"]

    s2_wm = VJEPA2AdaptedWorldModel(in_dim=int(s2_demo_grid.shape[-1]), num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_wm.load_state_dict(safetensors_load(str(args.phase4b_s2_ckpt)), strict=True)
    s2_wm.eval()
    for p in s2_wm.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def _enc_s2(g_arr: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [s2_wm.encode_grid(torch.from_numpy(g_arr[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(g_arr), 256)],
            axis=0,
        )

    z_s2_clean = _enc_s2(s2_demo_grid)
    z_s2_f_ctx = np.stack([_enc_s2(s2_f_ctx_g[:, t]) for t in range(H_f)], axis=1)
    z_s2_f1 = _enc_s2(s2_f_f1_g)
    z_s2_f2 = _enc_s2(s2_f_f2_g)
    del s2_demo_grid, s2_f_ctx_g, s2_f_f1_g, s2_f_f2_g, s2_wm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    assert sha256_file(args.phase4b_s2_ckpt) == s2_ckpt_sha_before, "Phase 4B S2 teacher mutated!"

    # 2. Extract Frozen DINOv2-Small tokens: clean base/hand + EXPLICIT Mild-PhotoJitter (+-15%) bank for Arm 2 ONLY!
    print("[5B-1] Extracting clean DINOv2 tokens (base + hand) + explicit Mild-PhotoJitter bank for Arm 2...", flush=True)
    dino_b_clean = encode_images_dinov2_tokens(dino_backbone, demos["base_pixels"], device=device, batch_size=128)
    dino_h_clean = encode_images_dinov2_tokens(dino_backbone, demos["hand_pixels"], device=device, batch_size=128)
    f_ctx_b = encode_images_dinov2_tokens(dino_backbone, forks["ctx_base_pixels"].reshape(N_f * H_f, IMG_SIZE, IMG_SIZE, 3), device=device, batch_size=128).reshape(N_f, H_f, dino_b_clean.shape[1], dino_b_clean.shape[2])
    f_f1_b = encode_images_dinov2_tokens(dino_backbone, forks["fut1_base_pixels"], device=device, batch_size=128)
    f_f2_b = encode_images_dinov2_tokens(dino_backbone, forks["fut2_base_pixels"], device=device, batch_size=128)
    f_ctx_h = encode_images_dinov2_tokens(dino_backbone, forks["ctx_hand_pixels"].reshape(N_f * H_f, IMG_SIZE, IMG_SIZE, 3), device=device, batch_size=128).reshape(N_f, H_f, dino_h_clean.shape[1], dino_h_clean.shape[2])
    f_f1_h = encode_images_dinov2_tokens(dino_backbone, forks["fut1_hand_pixels"], device=device, batch_size=128)
    f_f2_h = encode_images_dinov2_tokens(dino_backbone, forks["fut2_hand_pixels"], device=device, batch_size=128)

    # Explicit Mild-PhotoJitter (+-15% global brightness/contrast/saturation ONLY) strictly for Arm 2
    b_jit_px = make_photojitter_copy_array(demos["base_pixels"], seed=args.seed + 511, strength=0.15)
    h_jit_px = make_photojitter_copy_array(demos["hand_pixels"], seed=args.seed + 512, strength=0.15)
    dino_b_jit = encode_images_dinov2_tokens(dino_backbone, b_jit_px, device=device, batch_size=128)
    dino_h_jit = encode_images_dinov2_tokens(dino_backbone, h_jit_px, device=device, batch_size=128)
    del b_jit_px, h_jit_px

    c_dtok = int(dino_b_clean.shape[-1])
    goal_pos_3d = demos["phys_9d"][:, 6:9].astype(np.float32)

    # 3. Train 3 S1 World Models (all pre-instantiation seeded via REM-P4-3)
    # Arm 3 (Control): SingleView-S1-Distilled (Zero-Aug, 19D)
    sv_demo_ds = S1DemoWindowDataset(dino_b_clean, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], range(0, n_tr_ep), win_len=7, s2_teacher_z=z_s2_clean)
    sv_fork_ds = S1ForkDataset(f_ctx_b, f_f1_b, f_f2_b, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx, z_s2_f_ctx, z_s2_f1, z_s2_f2)
    set_all_seeds(args.seed + 10)
    wm_sv = S1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
    meta_wm_sv = train_s1_world_model(
        wm_sv, sv_demo_ds, sv_fork_ds, p1_dir / "wm_singleview_s1_distilled_19d.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.35, seed=args.seed + 10, tag="5B1_singleview_wm",
    )

    # Arm 1: DualView-S1-Distilled (Zero-Aug + 20% View-Dropout ONLY)
    dv_drop_demo_ds = DualViewDemoWindowDataset(
        dino_b_clean, dino_h_clean, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"],
        range(0, n_tr_ep), win_len=7, s2_teacher_z=z_s2_clean, jitter_prob=0.0,
    )
    dv_fork_ds = DualViewForkDataset(
        f_ctx_b, f_f1_b, f_f2_b, f_ctx_h, f_f1_h, f_f2_h,
        f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx, z_s2_f_ctx, z_s2_f1, z_s2_f2,
    )
    set_all_seeds(args.seed + 20)
    wm_dv_drop = DualViewS1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
    meta_wm_dv_drop = train_dualview_s1_world_model(
        wm_dv_drop, dv_drop_demo_ds, dv_fork_ds, p1_dir / "wm_dualview_drop20.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.35, view_dropout_p=0.20,
        seed=args.seed + 20, tag="5B1_dualview_drop20_wm",
    )

    # Arm 2: DualView-S1-Distilled + Explicit Mild-PhotoJitter (+-15%) + 20% View-Dropout
    dv_jit_demo_ds = DualViewDemoWindowDataset(
        dino_b_clean, dino_h_clean, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"],
        range(0, n_tr_ep), win_len=7, s2_teacher_z=z_s2_clean,
        base_tokens_jitter=dino_b_jit, hand_tokens_jitter=dino_h_jit, jitter_prob=0.50,
    )
    set_all_seeds(args.seed + 20)  # identical pre-instantiation seed vs Arm 1!
    wm_dv_jit = DualViewS1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
    meta_wm_dv_jit = train_dualview_s1_world_model(
        wm_dv_jit, dv_jit_demo_ds, dv_fork_ds, p1_dir / "wm_dualview_photojitter.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.35, view_dropout_p=0.20,
        seed=args.seed + 20, tag="5B1_dualview_photojitter_wm",
    )

    # 4. Extract S1 latents & train 3 Equal-SNR 19D Goal-Token Flow Policies
    @torch.no_grad()
    def _enc_sv(w_obj: S1DINOv2WorldModel, b_tok: np.ndarray) -> np.ndarray:
        w_obj.eval()
        return np.concatenate(
            [w_obj.encode_tokens(torch.from_numpy(b_tok[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(b_tok), 256)],
            axis=0,
        )

    @torch.no_grad()
    def _enc_dv(w_obj: DualViewS1DINOv2WorldModel, b_tok: np.ndarray, h_tok: np.ndarray, vm_val: Optional[Tuple[float, float]] = None) -> np.ndarray:
        w_obj.eval()
        outs = []
        for i in range(0, len(b_tok), 256):
            tb = torch.from_numpy(b_tok[i : i + 256]).to(device).float()
            th = torch.from_numpy(h_tok[i : i + 256]).to(device).float()
            vm = torch.tensor([vm_val], dtype=torch.float32, device=device).expand(tb.shape[0], 2) if vm_val is not None else None
            outs.append(w_obj.encode_dual_tokens(tb, th, view_mask=vm).cpu().numpy())
        return np.concatenate(outs, axis=0)

    # SingleView: 100% clean
    z_sv = _enc_sv(wm_sv, dino_b_clean)
    fd_sv = build_goal_flow_dataset([z_sv], demos["proprio_16d"], goal_pos_3d, demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], chunk_size=8, train_ep_mask=train_ep_mask)
    pol_sv, meta_f_sv = train_goal_equal_snr_flow(fd_sv, epochs=args.flow_epochs, seed=args.seed + 30, device=device, ckpt_path=p1_dir / "flow_singleview_19d.safetensors", tag="5B1_flow_singleview")

    # DualView Drop20 (Zero-Aug!): clean both-view + clean base-only + clean hand-only latent views (0 pixel aug!)
    z_dvd_both = _enc_dv(wm_dv_drop, dino_b_clean, dino_h_clean, vm_val=(1.0, 1.0))
    rng_vd = np.random.default_rng(args.seed + 31)
    z_dvd_b_only = _enc_dv(wm_dv_drop, dino_b_clean, dino_h_clean, vm_val=(1.0, 0.0))
    z_dvd_h_only = _enc_dv(wm_dv_drop, dino_b_clean, dino_h_clean, vm_val=(0.0, 1.0))
    # Construct 1 extra view-dropped clean latent pass (20% dropped: 10% hand-drop, 10% base-drop)
    u_vd = rng_vd.random(len(z_dvd_both))
    z_dvd_vdrop = z_dvd_both.copy()
    z_dvd_vdrop[u_vd < 0.10] = z_dvd_b_only[u_vd < 0.10]
    z_dvd_vdrop[(u_vd >= 0.10) & (u_vd < 0.20)] = z_dvd_h_only[(u_vd >= 0.10) & (u_vd < 0.20)]
    fd_dv_drop = build_goal_flow_dataset([z_dvd_both, z_dvd_vdrop], demos["proprio_16d"], goal_pos_3d, demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], chunk_size=8, train_ep_mask=train_ep_mask)
    pol_dv_drop, meta_f_dv_drop = train_goal_equal_snr_flow(fd_dv_drop, epochs=args.flow_epochs, seed=args.seed + 30, device=device, ckpt_path=p1_dir / "flow_dualview_drop20.safetensors", tag="5B1_flow_dv_drop20")

    # DualView Mild-PhotoJitter (+-15% explicit): clean + mild-jittered + view-dropped latent views
    z_dvj_both = _enc_dv(wm_dv_jit, dino_b_clean, dino_h_clean, vm_val=(1.0, 1.0))
    z_dvj_jit = _enc_dv(wm_dv_jit, dino_b_jit, dino_h_jit, vm_val=(1.0, 1.0))
    z_dvj_b_only = _enc_dv(wm_dv_jit, dino_b_jit, dino_h_jit, vm_val=(1.0, 0.0))
    z_dvj_h_only = _enc_dv(wm_dv_jit, dino_b_jit, dino_h_jit, vm_val=(0.0, 1.0))
    z_dvj_mix = z_dvj_jit.copy()
    z_dvj_mix[u_vd < 0.10] = z_dvj_b_only[u_vd < 0.10]
    z_dvj_mix[(u_vd >= 0.10) & (u_vd < 0.20)] = z_dvj_h_only[(u_vd >= 0.10) & (u_vd < 0.20)]
    fd_dv_jit = build_goal_flow_dataset([z_dvj_both, z_dvj_mix], demos["proprio_16d"], goal_pos_3d, demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], chunk_size=8, train_ep_mask=train_ep_mask)
    pol_dv_jit, meta_f_dv_jit = train_goal_equal_snr_flow(fd_dv_jit, epochs=args.flow_epochs, seed=args.seed + 30, device=device, ckpt_path=p1_dir / "flow_dualview_photojitter.safetensors", tag="5B1_flow_dv_photojitter")

    # 5. Closed-loop Blind Evaluation: 3 arms x 3 domains x 48 blind seeds = 432 episodes
    from collect_pickcube_phase4 import PickCubeEnvWrapper  # noqa: PLC0415

    env_pick = PickCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=180)
    arms_spec = {
        "singleview_s1_distilled_19d": (wm_sv, pol_sv, make_goal_flow_norm_tensors(fd_sv, device), False),
        "dualview_s1_distilled_drop20": (wm_dv_drop, pol_dv_drop, make_goal_flow_norm_tensors(fd_dv_drop, device), True),
        "dualview_s1_distilled_photojitter": (wm_dv_jit, pol_dv_jit, make_goal_flow_norm_tensors(fd_dv_jit, device), True),
    }
    eval_matrix: Dict[str, Dict[str, Any]] = {}
    paired_stats: Dict[str, Dict[str, Any]] = {}
    try:
        for dom in EVAL_DOMAINS:
            eval_matrix[dom] = {}
            for arm_name in PHASE5B_PART1_ARMS:
                w_m, p_m, nt_m, is_dv = arms_spec[arm_name]
                eval_matrix[dom][arm_name] = evaluate_pickcube_goal_arm(
                    arm_name=arm_name, domain=dom, env=env_pick, test_seeds=BLIND_EVAL_SEEDS,
                    dino_backbone=dino_backbone, wm=w_m, flow_pol=p_m, norm_t=nt_m,
                    dual_view=is_dv, device=device, max_macro_steps=80, replan_every=2, ode_steps=8,
                )
            paired_stats[dom] = compute_all_pairwise_stats(eval_matrix[dom], PHASE5B_PART1_ARMS)
    finally:
        env_pick.close()

    return {
        "task": "PickCube-v1",
        "goal_conditioning": "Causal Proprio-Gated Relative Goal-Token [(goal_pos - tcp_xyz)*gate(qpos[7:9]), gate] (pure 19D, zero privileged state)",
        "phase4b_teacher_ckpt": str(args.phase4b_s2_ckpt),
        "phase4b_teacher_sha256_immutable": s2_ckpt_sha_before,
        "arms_protocol_declaration": {
            "singleview_s1_distilled_19d": {"zero_visual_aug": True, "view_dropout_p": 0.0, "explicit_mild_photojitter": False},
            "dualview_s1_distilled_drop20": {"zero_visual_aug": True, "view_dropout_p": 0.20, "explicit_mild_photojitter": False},
            "dualview_s1_distilled_photojitter": {
                "zero_visual_aug": False, "view_dropout_p": 0.20,
                "explicit_mild_photojitter": True, "photojitter_strength": 0.15,
                "uses_visual_ood_ops": False, "uses_occlusion_ops": False,
            },
        },
        "training": {
            "wm": {
                "singleview_s1_distilled_19d": meta_wm_sv,
                "dualview_s1_distilled_drop20": meta_wm_dv_drop,
                "dualview_s1_distilled_photojitter": meta_wm_dv_jit,
            },
            "flow": {
                "singleview_s1_distilled_19d": meta_f_sv,
                "dualview_s1_distilled_drop20": meta_f_dv_drop,
                "dualview_s1_distilled_photojitter": meta_f_dv_jit,
            },
        },
        "closed_loop_eval_matrix": eval_matrix,
        "paired_stats_9": paired_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Part 5B-2 Runner: 3-Task Unified Generalist (PushCube + PullCube + PickCube)
# ---------------------------------------------------------------------------

def run_part_5b2_multitask(
    args: argparse.Namespace,
    device: torch.device,
    dino_backbone: FrozenPretrainedBackbone,
    vjepa_encoder: nn.Module,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    p2_dir = args.out_dir / "part5b2_multitask"
    p2_dir.mkdir(parents=True, exist_ok=True)
    print("\n================ PART 5B-2: 3-Task Unified Generalist S1-Distilled-v5 ================", flush=True)

    demos, forks, ds_audit = load_merged_three_task_datasets(
        args.push_demos_h5, args.push_forks_h5,
        args.pull_demos_h5, args.pull_forks_h5,
        args.pick_demos_h5, args.pick_forks_h5,
        forks_per_task=args.forks_per_task,
    )
    scaler, demo_rel_norm, f_ctx_a_norm, f_a1_norm, f_a2_norm = _fit_and_transform_rel_actions(
        demos["actions"], demos["qpos"], demos["ep_starts"], demos["ep_lengths"], demos["train_ep_mask"], forks,
    )
    tr_ep_indices = [i for i, ok in enumerate(demos["train_ep_mask"]) if ok]
    tr_f_idx = np.where(~forks["is_val"])[0]
    va_f_idx = np.where(forks["is_val"])[0]
    H_f = int(forks["ctx_base_pixels"].shape[1])
    N_f = len(forks["act1"])

    # 1. Extract frozen 1.01B V-JEPA 2 & 22M DINOv2-Small tokens for ALL 600 demos + 1,536 forks (100% Clean Zero-Aug)
    print(f"[5B-2] Extracting frozen 1.01B V-JEPA 2 tokens (pool_grid=4 -> 16 tokens) for {len(demos['base_pixels'])} frames & {N_f} forks...", flush=True)
    s2_demo_g = encode_images_vjepa2(vjepa_encoder, demos["base_pixels"], device=device, batch_size=16, pool_grid=4)["grid"]
    s2_f_ctx_g = encode_images_vjepa2(
        vjepa_encoder, forks["ctx_base_pixels"].reshape(N_f * H_f, IMG_SIZE, IMG_SIZE, 3),
        device=device, batch_size=16, pool_grid=4,
    )["grid"].reshape(N_f, H_f, 16, -1)
    s2_f_f1_g = encode_images_vjepa2(vjepa_encoder, forks["fut1_base_pixels"], device=device, batch_size=16, pool_grid=4)["grid"]
    s2_f_f2_g = encode_images_vjepa2(vjepa_encoder, forks["fut2_base_pixels"], device=device, batch_size=16, pool_grid=4)["grid"]

    print(f"[5B-2] Extracting frozen 22M DINOv2-Small tokens for {len(demos['base_pixels'])} frames & {N_f} forks...", flush=True)
    dino_demo_tok = encode_images_dinov2_tokens(dino_backbone, demos["base_pixels"], device=device, batch_size=128)
    dino_f_ctx = encode_images_dinov2_tokens(
        dino_backbone, forks["ctx_base_pixels"].reshape(N_f * H_f, IMG_SIZE, IMG_SIZE, 3), device=device, batch_size=128,
    ).reshape(N_f, H_f, dino_demo_tok.shape[1], dino_demo_tok.shape[2])
    dino_f_f1 = encode_images_dinov2_tokens(dino_backbone, forks["fut1_base_pixels"], device=device, batch_size=128)
    dino_f_f2 = encode_images_dinov2_tokens(dino_backbone, forks["fut2_base_pixels"], device=device, batch_size=128)

    # Free raw uint8 arrays immediately to keep RAM super lean
    del demos["base_pixels"], forks["ctx_base_pixels"], forks["fut1_base_pixels"], forks["fut2_base_pixels"]

    # 2. Train 3-Task Unified Teacher `V-JEPA2-S2-MultiTask` with TWO-PHASE `RESUME=auto` Verification!
    s2_demo_ds = DemoWindowGridDataset(s2_demo_g, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], tr_ep_indices, win_len=7)
    s2_fork_ds = ForkGridDataset(s2_f_ctx_g, s2_f_f1_g, s2_f_f2_g, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx)
    s2_out_dir = p2_dir / "s2_vjepa2_multitask_wm"
    ep_half = max(2, args.s2_epochs // 2)

    set_all_seeds(args.seed + 100)
    s2_wm_p1 = VJEPA2AdaptedWorldModel(in_dim=int(s2_demo_g.shape[-1]), num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_meta_p1 = train_vjepa2_adapted_v3(
        s2_wm_p1, s2_demo_ds, s2_fork_ds, scaler, out_dir=s2_out_dir,
        epochs=ep_half, resume_mode="none", device=device, seed=args.seed + 100,
    )
    del s2_wm_p1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Destroy & reconstruct fresh instance -> verify RESUME=auto continuity!
    s2_wm = VJEPA2AdaptedWorldModel(in_dim=int(s2_demo_g.shape[-1]), num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_meta_p2 = train_vjepa2_adapted_v3(
        s2_wm, s2_demo_ds, s2_fork_ds, scaler, out_dir=s2_out_dir,
        epochs=args.s2_epochs, resume_mode="auto", device=device, seed=args.seed + 100,
    )
    assert s2_meta_p2["resumed_from_epoch"] == ep_half, (
        f"RESUME=auto continuity check failed: expected resumed_from_epoch={ep_half}, got {s2_meta_p2['resumed_from_epoch']}"
    )

    # Evaluate S2 validation fork matching per task & overall
    s2_wm.eval()
    @torch.no_grad()
    def _enc_s2(g_arr: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [s2_wm.encode_grid(torch.from_numpy(g_arr[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(g_arr), 256)],
            axis=0,
        )

    @torch.no_grad()
    def _eval_s2_val_forks() -> Dict[str, Any]:
        fc = s2_wm.encode_grid(torch.from_numpy(s2_f_ctx_g[va_f_idx]).to(device).float())
        z1 = s2_wm.encode_grid(torch.from_numpy(s2_f_f1_g[va_f_idx]).to(device).float())
        z2 = s2_wm.encode_grid(torch.from_numpy(s2_f_f2_g[va_f_idx]).to(device).float())
        sa1 = torch.cat([torch.from_numpy(f_ctx_a_norm[va_f_idx]).to(device), torch.from_numpy(f_a1_norm[va_f_idx]).to(device).unsqueeze(1)], dim=1)
        sa2 = torch.cat([torch.from_numpy(f_ctx_a_norm[va_f_idx]).to(device), torch.from_numpy(f_a2_norm[va_f_idx]).to(device).unsqueeze(1)], dim=1)
        p1 = s2_wm.predict(fc, s2_wm.action_encoder(sa1))[:, -1].float()
        p2 = s2_wm.predict(fc, s2_wm.action_encoder(sa2))[:, -1].float()
        hits = (((p1 - z1.float()).pow(2).mean(-1) + (p2 - z2.float()).pow(2).mean(-1)) < ((p1 - z2.float()).pow(2).mean(-1) + (p2 - z1.float()).pow(2).mean(-1))).cpu().numpy().astype(bool)
        va_tids = forks["task_id"][va_f_idx]
        per_t = {}
        for t_id in THREE_TASKS:
            m = va_tids == TASK_TO_IDX[t_id]
            per_t[t_id] = {"n": int(m.sum()), "hits": int(hits[m].sum()), "match_rate": round(float(hits[m].mean()), 4)}
        return {"n_all": int(len(hits)), "hits_all": int(hits.sum()), "match_rate_all": round(float(hits.mean()), 4), "by_task": per_t}

    s2_fork_diag = _eval_s2_val_forks()
    print(f"[5B-2] V-JEPA2-S2-MultiTask val fork match: {s2_fork_diag}", flush=True)

    # Extract detached S2 teacher latents for offline S2->S1 distillation
    z_s2_demos = _enc_s2(s2_demo_g)
    z_s2_f_ctx = np.stack([_enc_s2(s2_f_ctx_g[:, t]) for t in range(H_f)], axis=1)
    z_s2_f1 = _enc_s2(s2_f_f1_g)
    z_s2_f2 = _enc_s2(s2_f_f2_g)
    del s2_demo_g, s2_f_ctx_g, s2_f_f1_g, s2_f_f2_g, s2_wm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Head-to-Head MultiTask S1-Standalone vs MultiTask S1-Distilled-v5 (REM-P4-3 Pre-Instantiation Seed Lock!)
    s1_std_demo_ds = S1DemoWindowDataset(dino_demo_tok, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], tr_ep_indices, win_len=7, s2_teacher_z=None)
    s1_std_fork_ds = S1ForkDataset(dino_f_ctx, dino_f_f1, dino_f_f2, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx)
    s1_dis_demo_ds = S1DemoWindowDataset(dino_demo_tok, demo_rel_norm, demos["ep_starts"], demos["ep_lengths"], tr_ep_indices, win_len=7, s2_teacher_z=z_s2_demos)
    s1_dis_fork_ds = S1ForkDataset(dino_f_ctx, dino_f_f1, dino_f_f2, f_ctx_a_norm, f_a1_norm, f_a2_norm, tr_f_idx, z_s2_f_ctx, z_s2_f1, z_s2_f2)

    c_dtok = int(dino_demo_tok.shape[-1])
    set_all_seeds(args.seed + 200)
    mt_wm_std = S1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False).to(device)
    init_std_sd = {k: v.detach().cpu().clone() for k, v in mt_wm_std.state_dict().items()}

    set_all_seeds(args.seed + 200)
    mt_wm_dis = S1DINOv2WorldModel(token_dim=c_dtok, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192).to(device)
    init_dis_sd = {k: v.detach().cpu() for k, v in mt_wm_dis.state_dict().items() if not k.startswith("s2_align_head.")}
    # Hard runtime assertion verifying REM-P4-3 bit-exact identical initialization across ALL 129 shared tensors!
    assert len(init_std_sd) == len(init_dis_sd) == 129
    for k in init_std_sd:
        assert torch.equal(init_std_sd[k], init_dis_sd[k]), f"REM-P4-3 init mismatch on {k}!"
    del init_std_sd, init_dis_sd
    print("[5B-2] REM-P4-3 VERIFIED: MultiTask S1-Standalone & S1-Distilled-v5 share 129/129 bit-exact init tensors!", flush=True)

    meta_mt_std = train_s1_world_model(
        mt_wm_std, s1_std_demo_ds, s1_std_fork_ds, p2_dir / "mt_s1_standalone_wm.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.0, seed=args.seed + 200, tag="5B2_mt_s1_standalone",
    )
    meta_mt_dis = train_s1_world_model(
        mt_wm_dis, s1_dis_demo_ds, s1_dis_fork_ds, p2_dir / "mt_s1_distilled_v5_wm.safetensors",
        epochs=args.s1_epochs, device=device, lambda_distill=0.35, seed=args.seed + 200, tag="5B2_mt_s1_distilled_v5",
    )

    @torch.no_grad()
    def _enc_s1(w_obj: S1DINOv2WorldModel, tok_arr: np.ndarray) -> np.ndarray:
        w_obj.eval()
        return np.concatenate(
            [w_obj.encode_tokens(torch.from_numpy(tok_arr[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(tok_arr), 256)],
            axis=0,
        )

    z_mt_std = _enc_s1(mt_wm_std, dino_demo_tok)
    z_mt_dis = _enc_s1(mt_wm_dis, dino_demo_tok)

    # 4. Train TWO Identical-Seed Unified 3-Task Equal-SNR Flow Policies (Task-Balanced Sampling)
    fd_mt_std = build_goal_flow_dataset(
        [z_mt_std], demos["proprio_16d"], demos["goal_pos_3d"], demos["actions"], demos["qpos"],
        demos["ep_starts"], demos["ep_lengths"], ep_task_ids=demos["ep_task_ids"],
        chunk_size=8, train_ep_mask=demos["train_ep_mask"],
    )
    fd_mt_dis = build_goal_flow_dataset(
        [z_mt_dis], demos["proprio_16d"], demos["goal_pos_3d"], demos["actions"], demos["qpos"],
        demos["ep_starts"], demos["ep_lengths"], ep_task_ids=demos["ep_task_ids"],
        chunk_size=8, train_ep_mask=demos["train_ep_mask"],
    )
    pol_mt_std, meta_fl_std = train_goal_equal_snr_flow(
        fd_mt_std, epochs=args.mt_flow_epochs, batch_size=256, seed=args.seed + 300, device=device,
        ckpt_path=p2_dir / "flow_mt_s1_standalone.safetensors", tag="5B2_flow_mt_standalone", task_balanced=True,
    )
    pol_mt_dis, meta_fl_dis = train_goal_equal_snr_flow(
        fd_mt_dis, epochs=args.mt_flow_epochs, batch_size=256, seed=args.seed + 300, device=device,
        ckpt_path=p2_dir / "flow_mt_s1_distilled_v5.safetensors", tag="5B2_flow_mt_distilled_v5", task_balanced=True,
    )

    # 5. Massive 3-Task x 3-Domain Blind Evaluation (432 episodes/model = 864 episodes total!)
    from collect_pickcube_phase4 import PickCubeEnvWrapper  # noqa: PLC0415

    mt_arms_spec = {
        "multitask_s1_standalone": (mt_wm_std, pol_mt_std, make_goal_flow_norm_tensors(fd_mt_std, device)),
        "multitask_s1_distilled_v5": (mt_wm_dis, pol_mt_dis, make_goal_flow_norm_tensors(fd_mt_dis, device)),
    }
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {dom: {t: {} for t in THREE_TASKS} for dom in EVAL_DOMAINS}

    # Evaluate task-by-task so only one SAPIEN Vulkan scene is open at a time (ultra-stable VRAM!)
    env_push = PushCubeEvalWrapper(img_size=IMG_SIZE, max_episode_steps=160)
    try:
        oh_push = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        for dom in EVAL_DOMAINS:
            for arm_name in PHASE5B_PART2_ARMS:
                w_m, p_m, nt_m = mt_arms_spec[arm_name]
                eval_matrix[dom]["PushCube-v1"][arm_name] = evaluate_planar_cube_task_arm(
                    arm_name, "PushCube-v1", dom, env_push, BLIND_EVAL_SEEDS,
                    dino_backbone, w_m, p_m, nt_m, oh_push, device, max_macro_steps=60, replan_every=2, ode_steps=8,
                )
    finally:
        env_push.close()

    env_pull = PullCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=160)
    try:
        oh_pull = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        for dom in EVAL_DOMAINS:
            for arm_name in PHASE5B_PART2_ARMS:
                w_m, p_m, nt_m = mt_arms_spec[arm_name]
                eval_matrix[dom]["PullCube-v1"][arm_name] = evaluate_planar_cube_task_arm(
                    arm_name, "PullCube-v1", dom, env_pull, BLIND_EVAL_SEEDS,
                    dino_backbone, w_m, p_m, nt_m, oh_pull, device, max_macro_steps=60, replan_every=2, ode_steps=8,
                )
    finally:
        env_pull.close()

    env_pick = PickCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=180)
    try:
        oh_pick = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        for dom in EVAL_DOMAINS:
            for arm_name in PHASE5B_PART2_ARMS:
                w_m, p_m, nt_m = mt_arms_spec[arm_name]
                eval_matrix[dom]["PickCube-v1"][arm_name] = evaluate_pickcube_goal_arm(
                    arm_name, dom, env_pick, BLIND_EVAL_SEEDS,
                    dino_backbone, w_m, p_m, nt_m, dual_view=False, device=device,
                    max_macro_steps=80, replan_every=2, ode_steps=8, task_oh_np=oh_pick,
                )
    finally:
        env_pick.close()

    paired_stats = compute_multitask_paired_stats(eval_matrix)

    return {
        "tasks": list(THREE_TASKS),
        "observation_contract": "base_camera (224x224) + 19D [proprio_16d, goal_pos(3)] + 3D task_onehot; ZERO OOD/occlusion aug",
        "blind_eval_summary": "48 seeds/task x 3 tasks = 144/domain x 3 domains = 432 episodes/model (864 total)",
        "datasets": ds_audit,
        "s2_multitask_teacher": {
            "phase1": s2_meta_p1,
            "phase2_resume": s2_meta_p2,
            "resume_auto_verified": bool(s2_meta_p2["resumed_from_epoch"] == ep_half),
            "val_fork_diagnostics": s2_fork_diag,
        },
        "training": {
            "rem_p4_3_identical_129_tensor_init_verified": True,
            "wm": {"multitask_s1_standalone": meta_mt_std, "multitask_s1_distilled_v5": meta_mt_dis},
            "flow": {"multitask_s1_standalone": meta_fl_std, "multitask_s1_distilled_v5": meta_fl_dis},
        },
        "closed_loop_eval_matrix": eval_matrix,
        "paired_stats": paired_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 5B: DualView OOD Resolution (5B-1) + 3-Task Generalist S1-Distilled-v5 (5B-2)")
    ap.add_argument("--part", choices=("5b1", "5b2", "all"), default="all")
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v5_multitask"))
    ap.add_argument("--vjepa2-ckpt", type=Path, default=DEFAULT_VJEPA2_CKPT)
    ap.add_argument("--phase4b-s2-ckpt", type=Path, default=DEFAULT_PHASE4B_S2_CKPT)
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--push-demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos_expa_224.h5"))
    ap.add_argument("--push-forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_forks_v3_224.h5"))
    ap.add_argument("--pull-demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pullcube_demos_p5_224.h5"))
    ap.add_argument("--pull-forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pullcube_forks_p5_224.h5"))
    ap.add_argument("--pick-demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"))
    ap.add_argument("--pick-forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5"))
    ap.add_argument("--s2-epochs", type=int, default=40)
    ap.add_argument("--s1-epochs", type=int, default=45)
    ap.add_argument("--flow-epochs", type=int, default=180)
    ap.add_argument("--mt-flow-epochs", type=int, default=200)
    ap.add_argument("--forks-per-task", type=int, default=512)
    ap.add_argument("--seed", type=int, default=9500)
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert_cuda_le_128()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)

    # Load frozen 22M Apache-2.0 DINOv2-Small + frozen 1.01B MIT V-JEPA 2 ViT-g & lock checksums
    dino_backbone = FrozenPretrainedBackbone(backbone_type="dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_backbone)
    vjepa_encoder, _droid_pred, vjepa_meta = load_real_vjepa2_ac(args.vjepa2_ckpt, device=device)
    del _droid_pred
    vjepa_sha_before = encoder_bf16_checksum(vjepa_encoder)
    print(f"[Phase 5B] Frozen DINOv2={dino_sha_before[:16]}... | Frozen 1.01B V-JEPA2={vjepa_sha_before[:16]}...", flush=True)

    report_path = args.out_dir / "phase5b_multitask_report.json"
    report: Dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    report.update({
        "status": "PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(args.seed),
        "blind_test_seeds": list(BLIND_EVAL_SEEDS),
        "backbones": {
            "dinov2_small_dir": str(args.dinov2_dir),
            "dinov2_weights_sha256": sha256_file(args.dinov2_dir / "model.safetensors"),
            "dinov2_frozen_param_sha256": dino_sha_before,
            "vjepa2_ckpt_path": str(args.vjepa2_ckpt),
            "vjepa2_ckpt_sha256": vjepa_meta.get("ckpt_sha256", sha256_file(args.vjepa2_ckpt)),
            "vjepa2_frozen_param_sha256": vjepa_sha_before,
        },
    })

    if args.part in ("5b1", "all"):
        report["part_5b1_dualview_ood"] = run_part_5b1_dualview(args, device, dino_backbone, vjepa_encoder)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.part in ("5b2", "all"):
        report["part_5b2_multitask_generalist"] = run_part_5b2_multitask(args, device, dino_backbone, vjepa_encoder)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Bit-exact frozen backbone immutability assertions!
    assert module_state_checksum(dino_backbone) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"
    assert encoder_bf16_checksum(vjepa_encoder) == vjepa_sha_before, "CRITICAL: Frozen 1.01B V-JEPA 2 mutated!"
    report["backbones"]["dinov2_frozen_unchanged"] = True
    report["backbones"]["vjepa2_frozen_unchanged"] = True
    report["elapsed_total_s"] = round(time.perf_counter() - t_all, 2)

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Phase 5B] COMPLETE! Report saved -> {report_path} (sha256={sha256_file(report_path)[:16]}...)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
