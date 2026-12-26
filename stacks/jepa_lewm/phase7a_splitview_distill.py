#!/usr/bin/env python3
"""Phase 7A-1: Split-View Dual-Teacher V-JEPA 2-AC Distillation (Curing the Phase 6A View-Mismatch Trap).

Diagnoses & cures the Phase 6A "View-Mismatch Distillation Trap" where distilling a fused Dual-View
(`base_camera + hand_camera`, 20% View-Dropout) Student against a `base_camera`-only Teacher
suppressed `hand_proj` and degraded Visual OOD (`14.58% -> 4.17%`) & Partial Occlusion
(`28.12% -> 15.10%`).

Architectural Solution (`DualViewSplitDistillS1WorldModel`):
  - 100% inference-isomorphic to Phase 6A `DualViewS1DINOv2WorldModel` (`9,768,290` inference params,
    `173` inference tensors; ALL training-only `s2_*` heads stripped before saving `.safetensors` —
    ZERO `1.32B` test-time overhead!).
  - Dual-View `V-JEPA 2-AC` S2 Teachers:
      1. Immutable verified `base_camera` 4-task teacher (`V-JEPA2-S2-4Task`, read-only reused from
         `/scratch/embodied/runs/jepa_v6_4task/s2_vjepa2_4task/latest/model.safetensors`, `415/416 = 99.76%`).
      2. New symmetric `hand_camera` 4-task teacher (`V-JEPA2-S2-4Task-Hand`, trained with `RESUME=auto`
         `ep 0->20->40` on the exact same 8 immutable Phase 6A Dual-View HDF5s).
  - Strictly View-Specific, View-Masked S2->S1 Distillation:
      * `s2_base_align_head(zb)` <-> `z_s2_base`, masked strictly by `mb` (zero grad when `base` dropped!).
      * `s2_hand_align_head(zh)` <-> `z_s2_hand`, masked strictly by `mh` (zero grad when `hand` dropped!).
      * View-masked counterfactual fork-delta alignment on BOTH `base` (masked by `mb`) and `hand` (masked by `mh`).
      * View-masked multi-step rollout prediction alignment via `s2_pred_base_head(pred_z)` <-> `z_s2_base` (`mb`)
        and `s2_pred_hand_head(pred_z)` <-> `z_s2_hand` (`mh`).

Strict Phase 7A Hard Contract:
  - Commercial-safe MIT/Apache-2.0 only (`PushCube-v1`, `PullCube-v1`, `PickCube-v1`, `StackCube-v1`,
    frozen `1.01B` MIT `V-JEPA 2-AC`, frozen `22M` Apache-2.0 `DINOv2-Small`, `le-wm` MIT). Zero Colab (`0.00 CU`).
  - Zero blind-test seed leakage (`3000..3499` train/forks; untouched blind pool `8000..8047`, `n=48/task`).
  - Tightened `0.012 m` causal goal gate (`Push/Pull/Stack` `eff_gate == 0.000%` hard-asserted train & test;
    `PickCube` pure `19D` causal proprio-gated relative goal).
  - `REM-P4-3` bit-identical initial weights across ALL 3 WM arms (`173/173` tensors) AND ALL 3 Flow heads.
  - `Equal-SNR = 0.0800` (`post_norm_z_mean_dim_std == 1.0000`), equal `2x` Flow sample parity.
  - Pure-model `torch.cuda.synchronize()` dual-latency timing (`apply_domain_perturbation` strictly BEFORE `t0`).
  - Full `4 tasks x 3 domains x 48 blind = 576` eps/arm (`1,728` blind episodes total), persisting ALL
    per-(task, domain) (`n=48`), per-domain pooled (`n=192`), and grand-pooled (`n=576`) Exact McNemar,
    Fisher, paired-t, Wilcoxon, and 4-stage `funnel_stage_stats`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from module import ARPredictor, Embedder, SIGReg  # noqa: E402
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
    compute_all_pairwise_stats,
    sha256_file,
)
from phase5b_dualview_multitask import (  # noqa: E402
    GoalConditionedFlowPolicy,
    make_goal_flow_norm_tensors,
    make_photojitter_copy_array,
    sample_view_dropout_mask,
)
from phase6a_4task_dualview import (  # noqa: E402
    FINGER_HOLD_MAX_M_P6,
    FINGER_HOLD_MIN_M_P6,
    FOUR_TASKS,
    GOAL_DIM,
    TASK_TO_IDX,
    build_4task_goal_flow_dataset,
    compute_causal_goal_feature_p6_np,
    load_dualview_task_h5,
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
    encode_images_dinov2_tokens,
    norm_q01_q99_torch,
)

ARM_ORDER_P7A1: Tuple[str, ...] = (
    "mt4_dv_standalone_v7",
    "mt4_dv_split_distill_v7",
    "mt4_dv_split_distill_v7_photojitter",
)

DEFAULT_VJEPA2_CKPT = Path("/scratch/embodied/torch_cache/hub/checkpoints/vjepa2-ac-vitg.pt")
DEFAULT_PHASE6A_BASE_S2_CKPT = Path("/scratch/embodied/runs/jepa_v6_4task/s2_vjepa2_4task/latest/model.safetensors")
DEFAULT_PHASE6A_REPORT = Path("/scratch/embodied/runs/jepa_v6_4task/phase6a_4task_dualview_report.json")
EXPECTED_INFERENCE_PARAM_COUNT = 9_768_290


def is_s2_training_only_key(key: str) -> bool:
    return key.startswith("s2_")


# ---------------------------------------------------------------------------
# 100% Inference-Isomorphic Split-View Dual-Teacher S1 World Model (9,768,290 params)
# ---------------------------------------------------------------------------

class DualViewSplitDistillS1WorldModel(nn.Module):
    """22M Frozen DINOv2-Small Dual-View S1 WM with View-Specific Split S2->S1 Distillation.

    Inference architecture is 100% bit-for-bit isomorphic to Phase 6A `DualViewS1DINOv2WorldModel`
    (`9,768,290` inference parameters, `173` tensors). All 4 training-only `s2_*` alignment heads are
    instantiated strictly AFTER the 9 inference submodules (preserving REM-P4-3 RNG order) and
    stripped completely before saving `.safetensors`.
    """

    def __init__(
        self,
        token_dim: int = 384,
        grid_hw: Tuple[int, int] = (16, 16),
        has_cls_token: bool = True,
        embed_dim: int = 192,
        action_dim: int = 8,
        history_size: int = 3,
        use_s2_distill_heads: bool = True,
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

        # Training-only split-view alignment heads (strictly prefixed `s2_*`, dropped at save/inference!)
        if use_s2_distill_heads:
            self.s2_base_align_head: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(embed_dim), nn.Linear(embed_dim, s2_dim)
            )
            self.s2_hand_align_head: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(embed_dim), nn.Linear(embed_dim, s2_dim)
            )
            self.s2_pred_base_head: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(embed_dim), nn.Linear(embed_dim, s2_dim)
            )
            self.s2_pred_hand_head: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(embed_dim), nn.Linear(embed_dim, s2_dim)
            )
        else:
            self.s2_base_align_head = None
            self.s2_hand_align_head = None
            self.s2_pred_base_head = None
            self.s2_pred_hand_head = None

    def encode_dual_tokens(
        self,
        base_tokens: torch.Tensor,
        hand_tokens: torch.Tensor,
        view_mask: Optional[torch.Tensor] = None,
        return_views: bool = False,
    ) -> Any:
        """Encode Dual-View DINOv2 tokens -> fused latent `z_dual` (and optionally `(zb, zh)`)."""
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
                vm = vm.unsqueeze(1).expand(orig[0], orig[1], 2).reshape(-1, 2)
            else:
                vm = vm.reshape(-1, 2)
            mb = vm[:, 0:1]
            mh = vm[:, 1:2]

        zb_eff = mb * zb + (1.0 - mb) * self.missing_base_emb.to(zb.dtype)
        zh_eff = mh * zh + (1.0 - mh) * self.missing_hand_emb.to(zh.dtype)
        res = (mb * zb + mh * zh) / (mb + mh).clamp(min=1.0)
        z = self.fuse(torch.cat([zb_eff, zh_eff], dim=-1)) + res
        z_out = z.reshape(*orig, self.embed_dim)
        if return_views:
            return z_out, zb.reshape(*orig, self.embed_dim), zh.reshape(*orig, self.embed_dim)
        return z_out

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        B, T, D = emb.shape
        p = self.predictor(emb, act_emb)
        return self.pred_proj(p.reshape(B * T, D)).reshape(B, T, D)

    def inference_param_count(self) -> int:
        return int(sum(p.numel() for n, p in self.named_parameters() if not is_s2_training_only_key(n)))

    def inference_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not is_s2_training_only_key(k)
        }


# ---------------------------------------------------------------------------
# View-Specific, View-Masked S2->S1 Distillation Losses
# ---------------------------------------------------------------------------

def _masked_view_encode_distill(
    z_view: torch.Tensor,       # (B, T, D)
    z_teacher: torch.Tensor,    # (B, T, D_s2)
    mask_1d: torch.Tensor,      # (B,) in {0, 1}
    align_head: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Relational Gram + feature alignment strictly over active (`mask_1d > 0.5`) samples."""
    active_idx = torch.nonzero(mask_1d > 0.5, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        z0 = torch.tensor(0.0, device=z_view.device, dtype=torch.float32)
        return z0, z0, z0
    zv = z_view.index_select(0, active_idx).float()
    zt = z_teacher.index_select(0, active_idx).detach().float()
    flat_s1 = F.normalize(zv.reshape(-1, zv.shape[-1]), dim=-1, eps=1e-6)
    flat_s2 = F.normalize(zt.reshape(-1, zt.shape[-1]), dim=-1, eps=1e-6)
    gram_s1 = flat_s1 @ flat_s1.T
    gram_s2 = flat_s2 @ flat_s2.T
    l_rel = (gram_s1 - gram_s2).pow(2).mean()
    aligned = align_head(zv)
    l_feat = (aligned - zt).pow(2).mean()
    return 1.0 * l_rel + 0.35 * l_feat, l_rel.detach(), l_feat.detach()


def _masked_rollout_pred_distill(
    z_dual: torch.Tensor,              # (B, T, D)
    pred_steps: Sequence[torch.Tensor],  # list of K tensors (B, 1, D)
    z_teacher: torch.Tensor,           # (B, T, D_s2)
    mask_1d: torch.Tensor,             # (B,) in {0, 1}
    pred_head: nn.Module,
    history_size: int = 3,
) -> torch.Tensor:
    """View-masked multi-step rollout prediction alignment in fused dynamics space."""
    active_idx = torch.nonzero(mask_1d > 0.5, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0 or len(pred_steps) == 0:
        return torch.tensor(0.0, device=z_dual.device, dtype=torch.float32)
    zt = z_teacher.index_select(0, active_idx).detach().float()
    z0_al = pred_head(z_dual.index_select(0, active_idx)[:, history_size - 1].float())
    z0_t = zt[:, history_size - 1]
    dyn_terms: List[torch.Tensor] = []
    for k, pk in enumerate(pred_steps):
        pk_al = pred_head(pk.index_select(0, active_idx)[:, 0].float())
        tgt_k = zt[:, history_size + k]
        delta_pred = pk_al - z0_al
        delta_tgt = tgt_k - z0_t
        mse_state = (pk_al - tgt_k).pow(2).mean()
        mse_d = (delta_pred - delta_tgt).pow(2).mean()
        cos_d = (1.0 - F.cosine_similarity(delta_pred, delta_tgt, dim=-1, eps=1e-6)).mean()
        dyn_terms.append(0.35 * mse_state + mse_d + 0.25 * cos_d)
    return torch.stack(dyn_terms).mean()


def _masked_fork_delta_distill(
    f_zv1: torch.Tensor,      # (Bf, D)
    f_zv2: torch.Tensor,      # (Bf, D)
    s2_f1: torch.Tensor,      # (Bf, D_s2)
    s2_f2: torch.Tensor,      # (Bf, D_s2)
    mask_1d: torch.Tensor,    # (Bf,) in {0, 1}
    align_head: nn.Module,
) -> torch.Tensor:
    """View-masked counterfactual fork-delta alignment strictly on active samples."""
    active_idx = torch.nonzero(mask_1d > 0.5, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return torch.tensor(0.0, device=f_zv1.device, dtype=torch.float32)
    z1 = f_zv1.index_select(0, active_idx).float()
    z2 = f_zv2.index_select(0, active_idx).float()
    t1 = s2_f1.index_select(0, active_idx).detach().float()
    t2 = s2_f2.index_select(0, active_idx).detach().float()
    s1_df = align_head(z1) - align_head(z2)
    s2_df = t1 - t2
    return (s1_df - s2_df).pow(2).mean() + 0.25 * (
        1.0 - F.cosine_similarity(s1_df, s2_df, dim=-1, eps=1e-6)
    ).mean()


def compute_splitview_distill_losses(
    model: DualViewSplitDistillS1WorldModel,
    z_dual_demo: torch.Tensor,
    zb_demo: torch.Tensor,
    zh_demo: torch.Tensor,
    pred_steps: Sequence[torch.Tensor],
    z_s2_base_demo: torch.Tensor,
    z_s2_hand_demo: torch.Tensor,
    vm_demo: torch.Tensor,              # (B, 2) [mb, mh]
    f_zb1: torch.Tensor,
    f_zb2: torch.Tensor,
    f_zh1: torch.Tensor,
    f_zh2: torch.Tensor,
    s2_base_f1: torch.Tensor,
    s2_base_f2: torch.Tensor,
    s2_hand_f1: torch.Tensor,
    s2_hand_f2: torch.Tensor,
    vm_fork: torch.Tensor,              # (Bf, 2) [mb_f, mh_f]
    history_size: int = 3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute complete view-specific, view-masked Split-View Dual-Teacher distillation loss."""
    assert (
        model.s2_base_align_head is not None
        and model.s2_hand_align_head is not None
        and model.s2_pred_base_head is not None
        and model.s2_pred_hand_head is not None
    ), "Split-view distillation requires all 4 training-only s2_* alignment heads!"

    mb_d, mh_d = vm_demo[:, 0], vm_demo[:, 1]
    mb_f, mh_f = vm_fork[:, 0], vm_fork[:, 1]

    # 1. Per-view encoder distillation (base_proj <-> z_s2_base masked by mb; hand_proj <-> z_s2_hand masked by mh)
    l_enc_b, l_rel_b, l_feat_b = _masked_view_encode_distill(zb_demo, z_s2_base_demo, mb_d, model.s2_base_align_head)
    l_enc_h, l_rel_h, l_feat_h = _masked_view_encode_distill(zh_demo, z_s2_hand_demo, mh_d, model.s2_hand_align_head)

    # 2. Per-view masked multi-step rollout prediction alignment in fused dynamics space
    l_dyn_b = _masked_rollout_pred_distill(
        z_dual_demo, pred_steps, z_s2_base_demo, mb_d, model.s2_pred_base_head, history_size=history_size
    )
    l_dyn_h = _masked_rollout_pred_distill(
        z_dual_demo, pred_steps, z_s2_hand_demo, mh_d, model.s2_pred_hand_head, history_size=history_size
    )

    # 3. Per-view masked counterfactual fork-delta distillation on BOTH base and hand views
    l_fk_b = _masked_fork_delta_distill(f_zb1, f_zb2, s2_base_f1, s2_base_f2, mb_f, model.s2_base_align_head)
    l_fk_h = _masked_fork_delta_distill(f_zh1, f_zh2, s2_hand_f1, s2_hand_f2, mh_f, model.s2_hand_align_head)

    # Symmetric 50/50 combination of base & hand teachers -> matches Phase 6A total loss scale cleanly
    total = (
        0.5 * (l_enc_b + l_enc_h)
        + 0.50 * 0.5 * (l_dyn_b + l_dyn_h)
        + 0.35 * 0.5 * (l_fk_b + l_fk_h)
    )
    parts = {
        "l_enc_base": float(l_enc_b.detach().item()),
        "l_enc_hand": float(l_enc_h.detach().item()),
        "l_rel_base": float(l_rel_b.item()),
        "l_rel_hand": float(l_rel_h.item()),
        "l_feat_base": float(l_feat_b.item()),
        "l_feat_hand": float(l_feat_h.item()),
        "l_dyn_base": float(l_dyn_b.detach().item()),
        "l_dyn_hand": float(l_dyn_h.detach().item()),
        "l_fork_base": float(l_fk_b.detach().item()),
        "l_fork_hand": float(l_fk_h.detach().item()),
    }
    return total, parts


# ---------------------------------------------------------------------------
# Dual-Teacher Datasets & Optimized Task-Balanced Training Loop
# ---------------------------------------------------------------------------

class SplitViewDemoWindowDataset(Dataset):
    """4-task Dual-View demo windows carrying BOTH base & hand S2 teacher targets."""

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
        s2_base_z: Optional[np.ndarray] = None,
        s2_hand_z: Optional[np.ndarray] = None,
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
        self.s2_base_z = s2_base_z
        self.s2_hand_z = s2_hand_z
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

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s, w, _tid = self.samples[idx]
        use_alt = self.alt_base is not None and self.alt_hand is not None and (random.random() < self.alt_prob)
        bt = self.alt_base[s : s + w] if use_alt else self.base_tok[s : s + w]
        ht = self.alt_hand[s : s + w] if use_alt else self.hand_tok[s : s + w]
        act = self.act[s : s + w]
        tb = self.s2_base_z[s : s + w] if self.s2_base_z is not None else np.zeros((w, 192), dtype=np.float32)
        th = self.s2_hand_z[s : s + w] if self.s2_hand_z is not None else np.zeros((w, 192), dtype=np.float32)
        return (
            torch.from_numpy(bt),
            torch.from_numpy(ht),
            torch.from_numpy(act),
            torch.from_numpy(tb),
            torch.from_numpy(th),
        )


class SplitViewForkDataset(Dataset):
    """Counterfactual forks carrying BOTH base & hand S2 teacher targets."""

    def __init__(
        self,
        ctx_b: np.ndarray, ctx_h: np.ndarray,
        f1_b: np.ndarray, f1_h: np.ndarray,
        f2_b: np.ndarray, f2_h: np.ndarray,
        ctx_a: np.ndarray, a1: np.ndarray, a2: np.ndarray,
        indices: np.ndarray,
        s2_base_f1: Optional[np.ndarray] = None,
        s2_base_f2: Optional[np.ndarray] = None,
        s2_hand_f1: Optional[np.ndarray] = None,
        s2_hand_f2: Optional[np.ndarray] = None,
    ):
        self.ctx_b, self.ctx_h = ctx_b[indices], ctx_h[indices]
        self.f1_b, self.f1_h = f1_b[indices], f1_h[indices]
        self.f2_b, self.f2_h = f2_b[indices], f2_h[indices]
        self.ctx_a, self.a1, self.a2 = ctx_a[indices], a1[indices], a2[indices]
        self.has_s2 = (
            s2_base_f1 is not None and s2_base_f2 is not None
            and s2_hand_f1 is not None and s2_hand_f2 is not None
        )
        if self.has_s2:
            self.s2_base_f1 = s2_base_f1[indices]
            self.s2_base_f2 = s2_base_f2[indices]
            self.s2_hand_f1 = s2_hand_f1[indices]
            self.s2_hand_f2 = s2_hand_f2[indices]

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
            out["s2_base_f1"] = torch.from_numpy(self.s2_base_f1[idx])
            out["s2_base_f2"] = torch.from_numpy(self.s2_base_f2[idx])
            out["s2_hand_f1"] = torch.from_numpy(self.s2_hand_f1[idx])
            out["s2_hand_f2"] = torch.from_numpy(self.s2_hand_f2[idx])
        return out


def _make_task_balanced_sampler(task_ids: np.ndarray, seed: int) -> WeightedRandomSampler:
    counts = np.bincount(task_ids, minlength=len(FOUR_TASKS)).astype(np.float64)
    inv_w = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    weights = torch.from_numpy(inv_w[task_ids].astype(np.float64))
    gen = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(weights=weights, num_samples=len(task_ids), replacement=True, generator=gen)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_splitview_4task_wm(
    model: DualViewSplitDistillS1WorldModel,
    demo_ds: SplitViewDemoWindowDataset,
    fork_ds: SplitViewForkDataset,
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
    seed: int = 7100,
    tag: str = "mt4_dv_v7",
    num_workers: int = 2,
) -> Dict[str, Any]:
    set_all_seeds(seed)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    use_workers = int(num_workers) if device.type == "cuda" else 0
    pin_mem = device.type == "cuda"
    sampler = _make_task_balanced_sampler(demo_ds.sample_task_ids, seed=seed + 17)
    demo_loader = DataLoader(
        demo_ds,
        batch_size=64,
        sampler=sampler,
        drop_last=True,
        num_workers=use_workers,
        pin_memory=pin_mem,
        persistent_workers=(use_workers > 0),
        worker_init_fn=_seed_worker if use_workers > 0 else None,
    )
    fork_gen = torch.Generator().manual_seed(seed + 29)
    fork_loader = DataLoader(
        fork_ds,
        batch_size=32,
        shuffle=True,
        drop_last=True,
        num_workers=use_workers,
        pin_memory=pin_mem,
        persistent_workers=(use_workers > 0),
        generator=fork_gen,
        worker_init_fn=_seed_worker if use_workers > 0 else None,
    )
    amp_ok = device.type == "cuda"
    t0 = time.perf_counter()
    first_tot, last_tot, last_dist = 0.0, 0.0, 0.0
    last_base_dist, last_hand_dist = 0.0, 0.0

    for ep in range(1, epochs + 1):
        model.train()
        f_iter = iter(fork_loader)
        ep_tot, ep_dist, ep_bd, ep_hd = [], [], [], []
        for d_bt, d_ht, d_a, d_s2_b, d_s2_h in demo_loader:
            try:
                fb = next(f_iter)
            except StopIteration:
                f_iter = iter(fork_loader)
                fb = next(f_iter)

            # Transfer compact fp16 tokens asynchronously over PCIe, cast to float on GPU
            d_bt = d_bt.to(device, non_blocking=True)
            d_ht = d_ht.to(device, non_blocking=True)
            d_a = d_a.to(device, non_blocking=True).float()
            d_s2_b = d_s2_b.to(device, non_blocking=True).float()
            d_s2_h = d_s2_h.to(device, non_blocking=True).float()
            vm_d = sample_view_dropout_mask(d_bt.shape[0], p_drop=view_dropout_p, device=device)

            f_cb = fb["ctx_b"].to(device, non_blocking=True)
            f_ch = fb["ctx_h"].to(device, non_blocking=True)
            f_1b = fb["f1_b"].to(device, non_blocking=True)
            f_1h = fb["f1_h"].to(device, non_blocking=True)
            f_2b = fb["f2_b"].to(device, non_blocking=True)
            f_2h = fb["f2_h"].to(device, non_blocking=True)
            vm_f = sample_view_dropout_mask(f_cb.shape[0], p_drop=view_dropout_p, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                d_emb, d_zb, d_zh = model.encode_dual_tokens(d_bt, d_ht, view_mask=vm_d, return_views=True)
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
                f_emb, f_zb, f_zh = model.encode_dual_tokens(all_fb, all_fh, view_mask=vm_f, return_views=True)
                f_ctx = f_emb[:, :history_size]
                f_z1, f_z2 = f_emb[:, history_size], f_emb[:, history_size + 1]
                f_zb1, f_zb2 = f_zb[:, history_size], f_zb[:, history_size + 1]
                f_zh1, f_zh2 = f_zh[:, history_size], f_zh[:, history_size + 1]

                f_ctx_a = fb["ctx_a"].to(device, non_blocking=True).float()
                f_a1 = fb["a1"].to(device, non_blocking=True).float()
                f_a2 = fb["a2"].to(device, non_blocking=True).float()
                p1 = model.predict(f_ctx, model.action_encoder(torch.cat([f_ctx_a, f_a1.unsqueeze(1)], dim=1)))[:, -1]
                p2 = model.predict(f_ctx, model.action_encoder(torch.cat([f_ctx_a, f_a2.unsqueeze(1)], dim=1)))[:, -1]

                aux_pred = 0.5 * (
                    (p1.float() - f_z1.detach().float()).pow(2).mean()
                    + (p2.float() - f_z2.detach().float()).pow(2).mean()
                )
                fork_diff_l, _, _ = compute_fork_diff_loss(
                    p1.float(), p2.float(), f_z1.float(), f_z2.float(), cos_weight=fork_cos_weight
                )
                idm_f1 = (model.idm_head(torch.cat([f_ctx[:, -1].float(), f_z1.float()], dim=-1)) - f_a1).pow(2).mean()
                idm_f2 = (model.idm_head(torch.cat([f_ctx[:, -1].float(), f_z2.float()], dim=-1)) - f_a2).pow(2).mean()
                idm_loss = 0.5 * (idm_demo + 0.5 * (idm_f1 + idm_f2))

            sig_loss = 0.5 * (
                sigreg(d_emb.float().transpose(0, 1))
                + sigreg(torch.cat([f_z1.float(), f_z2.float()], dim=0).unsqueeze(0))
            )

            distill_loss = torch.tensor(0.0, device=device)
            b_part, h_part = 0.0, 0.0
            if lambda_distill > 0.0 and model.s2_base_align_head is not None and "s2_base_f1" in fb:
                distill_loss, d_parts = compute_splitview_distill_losses(
                    model=model,
                    z_dual_demo=d_emb,
                    zb_demo=d_zb,
                    zh_demo=d_zh,
                    pred_steps=pred_steps,
                    z_s2_base_demo=d_s2_b,
                    z_s2_hand_demo=d_s2_h,
                    vm_demo=vm_d,
                    f_zb1=f_zb1,
                    f_zb2=f_zb2,
                    f_zh1=f_zh1,
                    f_zh2=f_zh2,
                    s2_base_f1=fb["s2_base_f1"].to(device, non_blocking=True).float(),
                    s2_base_f2=fb["s2_base_f2"].to(device, non_blocking=True).float(),
                    s2_hand_f1=fb["s2_hand_f1"].to(device, non_blocking=True).float(),
                    s2_hand_f2=fb["s2_hand_f2"].to(device, non_blocking=True).float(),
                    vm_fork=vm_f,
                    history_size=history_size,
                )
                b_part = d_parts["l_enc_base"]
                h_part = d_parts["l_enc_hand"]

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
            ep_bd.append(b_part)
            ep_hd.append(h_part)

        sched.step()
        last_tot = float(np.mean(ep_tot))
        last_dist = float(np.mean(ep_dist))
        last_base_dist = float(np.mean(ep_bd))
        last_hand_dist = float(np.mean(ep_hd))
        if ep == 1:
            first_tot = last_tot
        if ep in (1, 10, epochs // 2, epochs):
            print(
                f"[{tag}] ep={ep:02d}/{epochs} tot={last_tot:.4f} dist={last_dist:.4f} "
                f"(enc_b={last_base_dist:.4f}, enc_h={last_hand_dist:.4f}) vdrop={view_dropout_p:.2f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    inf_sd = model.inference_state_dict()
    assert not any(is_s2_training_only_key(k) for k in inf_sd.keys()), "Leaked s2_* key into inference checkpoint!"
    tmp = out_ckpt.with_suffix(out_ckpt.suffix + ".tmp")
    safetensors_save(inf_sd, str(tmp))
    tmp.replace(out_ckpt)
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
        "final_enc_base_distill": round(last_base_dist, 5),
        "final_enc_hand_distill": round(last_hand_dist, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(out_ckpt),
        "checkpoint_sha256": sha256_file(out_ckpt),
    }


@torch.no_grad()
def compute_dualview_balance_diagnostic(
    wm: DualViewSplitDistillS1WorldModel,
    val_base_tok: np.ndarray,
    val_hand_tok: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Measure how balanced `z_dual` is between `base_camera` and `hand_camera` on held-out val frames."""
    wm.eval()
    n = min(len(val_base_tok), 1024)
    idx = np.linspace(0, len(val_base_tok) - 1, num=n, dtype=np.int64)
    zb_all, zh_all, zboth_all, zbonly_all, zhonly_all = [], [], [], [], []
    for i in range(0, n, 128):
        sl = idx[i : i + 128]
        m = len(sl)
        bt = torch.from_numpy(val_base_tok[sl]).to(device)
        ht = torch.from_numpy(val_hand_tok[sl]).to(device)
        vm_both = torch.ones((m, 2), device=device)
        vm_bonly = torch.tensor([[1.0, 0.0]], device=device).expand(m, 2)
        vm_honly = torch.tensor([[0.0, 1.0]], device=device).expand(m, 2)
        z_both, zb, zh = wm.encode_dual_tokens(bt, ht, view_mask=vm_both, return_views=True)
        z_bonly = wm.encode_dual_tokens(bt, ht, view_mask=vm_bonly)
        z_honly = wm.encode_dual_tokens(bt, ht, view_mask=vm_honly)
        zboth_all.append(z_both.float().cpu())
        zb_all.append(zb.float().cpu())
        zh_all.append(zh.float().cpu())
        zbonly_all.append(z_bonly.float().cpu())
        zhonly_all.append(z_honly.float().cpu())

    z_both = torch.cat(zboth_all, dim=0)
    zb = torch.cat(zb_all, dim=0)
    zh = torch.cat(zh_all, dim=0)
    z_bonly = torch.cat(zbonly_all, dim=0)
    z_honly = torch.cat(zhonly_all, dim=0)

    cos_both_bonly = float(F.cosine_similarity(z_both, z_bonly, dim=-1).mean().item())
    cos_both_honly = float(F.cosine_similarity(z_both, z_honly, dim=-1).mean().item())
    delta_drop_hand = float((z_both - z_bonly).norm(dim=-1).mean().item())
    delta_drop_base = float((z_both - z_honly).norm(dim=-1).mean().item())
    zb_std = float(zb.std(dim=0).mean().item())
    zh_std = float(zh.std(dim=0).mean().item())
    return {
        "cos_both_vs_base_only": round(cos_both_bonly, 4),
        "cos_both_vs_hand_only": round(cos_both_honly, 4),
        "l2_sensitivity_drop_hand": round(delta_drop_hand, 4),
        "l2_sensitivity_drop_base": round(delta_drop_base, 4),
        "hand_to_base_sensitivity_ratio": round(delta_drop_hand / max(delta_drop_base, 1e-6), 4),
        "zb_mean_dim_std": round(zb_std, 4),
        "zh_mean_dim_std": round(zh_std, 4),
    }


def train_4task_equal_snr_flow_p7(
    data: Dict[str, Any],
    pol: GoalConditionedFlowPolicy,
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
    """Train pre-initialized (REM-P4-3 verified!) Equal-SNR 4-task Flow policy."""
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
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    safetensors_save({k: v.contiguous() for k, v in best_sd.items()}, str(tmp))
    tmp.replace(ckpt_path)
    print(
        f"[{tag}] Flow trained {epochs}ep | val_ode_l1={best_l1:.4f} | samples/ep={data['num_train_samples_per_epoch']} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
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


@torch.no_grad()
def evaluate_4task_arm_task_domain_p7(
    arm_name: str,
    task_id: str,
    domain: str,
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    wm: DualViewSplitDistillS1WorldModel,
    pol: GoalConditionedFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Pure-model dual-latency blind evaluator (`apply_domain_perturbation` strictly BEFORE t0!)."""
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


def compute_4task_pooled_summaries_p7(
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]],
    arm_order: Sequence[str] = ARM_ORDER_P7A1,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute per-domain pooled (`n=192`) and grand-pooled (`n=576`) summaries with exhaustive `C(3,2)` stats."""
    pooled_by_domain: Dict[str, Any] = {}
    for dom in EVAL_DOMAINS:
        dom_arms: Dict[str, Any] = {}
        for arm in arm_order:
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
            "paired_stats_n192": compute_all_pairwise_stats(dom_arms, arm_order),
        }

    grand_arms: Dict[str, Any] = {}
    for arm in arm_order:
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
        "paired_stats_n576": compute_all_pairwise_stats(grand_arms, arm_order),
    }
    return pooled_by_domain, grand_pooled


@torch.no_grad()
def _eval_s2_val_forks(
    s2_wm: VJEPA2AdaptedWorldModel,
    f_ctx_va: np.ndarray,
    f_1_va: np.ndarray,
    f_2_va: np.ndarray,
    f_ctx_n_va: np.ndarray,
    f_a1_n_va: np.ndarray,
    f_a2_n_va: np.ndarray,
    f_tid_va: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    s2_wm.eval()
    fc = s2_wm.encode_grid(torch.from_numpy(f_ctx_va).to(device).float())
    z1 = s2_wm.encode_grid(torch.from_numpy(f_1_va).to(device).float())
    z2 = s2_wm.encode_grid(torch.from_numpy(f_2_va).to(device).float())
    sa1 = torch.cat([torch.from_numpy(f_ctx_n_va).to(device), torch.from_numpy(f_a1_n_va).to(device).unsqueeze(1)], dim=1)
    sa2 = torch.cat([torch.from_numpy(f_ctx_n_va).to(device), torch.from_numpy(f_a2_n_va).to(device).unsqueeze(1)], dim=1)
    p1 = s2_wm.predict(fc, s2_wm.action_encoder(sa1))[:, -1].float()
    p2 = s2_wm.predict(fc, s2_wm.action_encoder(sa2))[:, -1].float()
    hits = (
        ((p1 - z1.float()).pow(2).mean(-1) + (p2 - z2.float()).pow(2).mean(-1))
        < ((p1 - z2.float()).pow(2).mean(-1) + (p2 - z1.float()).pow(2).mean(-1))
    ).cpu().numpy().astype(bool)
    by_task: Dict[str, Dict[str, Any]] = {}
    for tid in FOUR_TASKS:
        m = f_tid_va == TASK_TO_IDX[tid]
        by_task[tid] = {"hits": int(hits[m].sum()), "total": int(m.sum()), "rate": round(float(hits[m].mean()), 4)}
    overall = {"hits": int(hits.sum()), "total": int(len(hits)), "rate": round(float(hits.mean()), 4)}
    return overall, by_task


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7A-1: Split-View Dual-Teacher V-JEPA 2-AC Distillation")
    ap.add_argument("--ds-dir", type=Path, default=Path("/scratch/embodied/datasets"))
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--vjepa2-ckpt", type=Path, default=DEFAULT_VJEPA2_CKPT)
    ap.add_argument("--base-s2-ckpt", type=Path, default=DEFAULT_PHASE6A_BASE_S2_CKPT)
    ap.add_argument("--phase6a-report", type=Path, default=DEFAULT_PHASE6A_REPORT)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v7_4task"))
    ap.add_argument("--s2-epochs-mid", type=int, default=20)
    ap.add_argument("--s2-epochs-end", type=int, default=40)
    ap.add_argument("--s1-epochs", type=int, default=35)
    ap.add_argument("--flow-epochs", type=int, default=160)
    ap.add_argument("--lambda-distill", type=float, default=0.30)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--replan-every", type=int, default=2)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--latent-noise-std", type=float, default=0.08)
    ap.add_argument("--view-dropout-p", type=float, default=0.20)
    ap.add_argument("--jitter-strength", type=float, default=0.15)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7100)
    ap.add_argument("--reuse-trained-ckpts", action="store_true")
    args = ap.parse_args()

    # Bound CPU thread contention so concurrent GPU 1 Phase 7B keeps full CPU headroom
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))

    t_start_all = time.perf_counter()
    assert_cuda_le_128()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hc6_stack = verify_stackcube_procedural_apache2()

    # 1. Load all 4 immutable Phase 6A Dual-View (base + hand, 224x224) tasks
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
    val_ep_indices = np.where(~train_ep_mask)[0].tolist()

    # Verify tightened 0.012m causal gate produces EXACT 0.000% activations on Push/Pull/Stack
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
    print(f"[p7a1] Merged 4 tasks: {len(ep_starts)} eps, {len(all_act)} frames | gate_active_rate={gate_audit_by_task}", flush=True)

    # Merge balanced forks (512 x 4 = 2,048 total, 80% train / 20% val by episode_id)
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
    val_frame_mask = np.zeros(len(all_act), dtype=bool)
    for ep in train_ep_indices:
        tr_frame_mask[ep_starts[ep] : ep_starts[ep] + ep_lengths[ep]] = True
    for ep in val_ep_indices:
        val_frame_mask[ep_starts[ep] : ep_starts[ep] + ep_lengths[ep]] = True
    scaler = ActionStandardScaler.fit(
        np.concatenate([demo_rel[tr_frame_mask], f_ctx_rel[tr_f_idx].reshape(-1, 8), f_a1_rel[tr_f_idx], f_a2_rel[tr_f_idx]], axis=0)
    )
    demo_rel_n = scaler.transform(demo_rel)
    f_ctx_n = scaler.transform(f_ctx_rel)
    f_a1_n = scaler.transform(f_a1_rel)
    f_a2_n = scaler.transform(f_a2_rel)

    # 2. Dual-View V-JEPA 2-AC S2 Teachers (Reuse Base Read-Only + Train Symmetric Hand Teacher)
    assert args.base_s2_ckpt.is_file(), f"Missing immutable Phase 6A base teacher: {args.base_s2_ckpt}"
    base_s2_sha = sha256_file(args.base_s2_ckpt)
    s2_hand_dir = args.out_dir / "s2_vjepa2_4task_hand"
    s2_hand_ckpt = s2_hand_dir / "latest" / "model.safetensors"
    s2_hand_meta_p = s2_hand_dir / "latest" / "checkpoint_meta.json"
    wm_dir = args.out_dir / "wm_models"
    p_w1 = wm_dir / f"{ARM_ORDER_P7A1[0]}.safetensors"
    p_w2 = wm_dir / f"{ARM_ORDER_P7A1[1]}.safetensors"
    p_w3 = wm_dir / f"{ARM_ORDER_P7A1[2]}.safetensors"
    reuse_all_wms = bool(args.reuse_trained_ckpts and p_w1.is_file() and p_w2.is_file() and p_w3.is_file())
    reuse_s2_hand = bool(args.reuse_trained_ckpts and s2_hand_ckpt.is_file() and s2_hand_meta_p.is_file())

    vjepa_enc, _dp, vjepa_meta = load_real_vjepa2_ac(args.vjepa2_ckpt, device=device)
    enc_sha_before = encoder_bf16_checksum(vjepa_enc)
    del _dp
    H_f = int(f_cb.shape[1])

    @torch.no_grad()
    def _enc_s2_latents(s2_m: VJEPA2AdaptedWorldModel, g_arr: np.ndarray) -> np.ndarray:
        s2_m.eval()
        return np.concatenate(
            [s2_m.encode_grid(torch.from_numpy(g_arr[i : i + 256]).to(device).float()).cpu().numpy() for i in range(0, len(g_arr), 256)],
            axis=0,
        )

    # 2a. Immutable Base Teacher: Read-Only Verification (+ teacher latents if training WMs)
    # Use batch_size=16 on sliced val forks to match Phase 6A bf16 cuBLAS tiling exactly (REM-P7-1 / P2-6).
    t_b = time.perf_counter()
    s2_base_f_ctx_va = np.stack(
        [encode_images_vjepa2(vjepa_enc, f_cb[va_f_idx, t], device, batch_size=16, pool_grid=4)["grid"] for t in range(H_f)],
        axis=1,
    )
    s2_base_f1_va = encode_images_vjepa2(vjepa_enc, f_1b[va_f_idx], device, batch_size=16, pool_grid=4)["grid"]
    s2_base_f2_va = encode_images_vjepa2(vjepa_enc, f_2b[va_f_idx], device, batch_size=16, pool_grid=4)["grid"]
    if reuse_all_wms:
        s2_base_demo_g = s2_base_f1_g = s2_base_f2_g = None
    else:
        s2_base_demo_g = encode_images_vjepa2(vjepa_enc, all_base, device, batch_size=32, pool_grid=4)["grid"]
        s2_base_f1_g = encode_images_vjepa2(vjepa_enc, f_1b, device, batch_size=32, pool_grid=4)["grid"]
        s2_base_f2_g = encode_images_vjepa2(vjepa_enc, f_2b, device, batch_size=32, pool_grid=4)["grid"]

    s2_base_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
    s2_base_wm.load_state_dict(safetensors_load(str(args.base_s2_ckpt)), strict=True)
    base_fork_overall, base_fork_by_task = _eval_s2_val_forks(
        s2_base_wm, s2_base_f_ctx_va, s2_base_f1_va, s2_base_f2_va,
        f_ctx_n[va_f_idx], f_a1_n[va_f_idx], f_a2_n[va_f_idx], f_tid[va_f_idx], device,
    )
    print(
        f"[p7a1:s2_base] Re-verified immutable base teacher ({base_s2_sha[:12]}): "
        f"Val Fork Match={base_fork_overall['hits']}/{base_fork_overall['total']} ({base_fork_overall['rate']*100:.2f}%) "
        f"({time.perf_counter()-t_b:.1f}s)",
        flush=True,
    )
    if not reuse_all_wms:
        z_s2_base_demo = _enc_s2_latents(s2_base_wm, s2_base_demo_g)
        z_s2_base_f1 = _enc_s2_latents(s2_base_wm, s2_base_f1_g)
        z_s2_base_f2 = _enc_s2_latents(s2_base_wm, s2_base_f2_g)
    else:
        z_s2_base_demo = z_s2_base_f1 = z_s2_base_f2 = None
    del s2_base_wm, s2_base_f_ctx_va, s2_base_f1_va, s2_base_f2_va, s2_base_demo_g, s2_base_f1_g, s2_base_f2_g
    gc.collect()
    torch.cuda.empty_cache()

    # 2b. Symmetric Hand Teacher (`V-JEPA2-S2-4Task-Hand`, RESUME=auto ep 0->20->40)
    t_h = time.perf_counter()
    if reuse_s2_hand and reuse_all_wms:
        s2_hand_f_ctx_va = np.stack(
            [encode_images_vjepa2(vjepa_enc, f_ch[va_f_idx, t], device, batch_size=32, pool_grid=4)["grid"] for t in range(H_f)],
            axis=1,
        )
        s2_hand_f1_va = encode_images_vjepa2(vjepa_enc, f_1h[va_f_idx], device, batch_size=32, pool_grid=4)["grid"]
        s2_hand_f2_va = encode_images_vjepa2(vjepa_enc, f_2h[va_f_idx], device, batch_size=32, pool_grid=4)["grid"]
        assert encoder_bf16_checksum(vjepa_enc) == enc_sha_before, "CRITICAL: 1.01B V-JEPA 2 mutated!"
        del vjepa_enc
        torch.cuda.empty_cache()

        s2_hand_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
        s2_hand_wm.load_state_dict(safetensors_load(str(s2_hand_ckpt)), strict=True)
        cm_h = json.loads(s2_hand_meta_p.read_text(encoding="utf-8"))
        hand_s2_final_sha = sha256_file(s2_hand_ckpt)
        hand_s2_mid_sha = str(cm_h.get("ep20_sha256", "reused_from_disk"))
        hand_s2_resumed_from = int(cm_h.get("resumed_from_epoch", args.s2_epochs_mid))
        hand_fork_overall, hand_fork_by_task = _eval_s2_val_forks(
            s2_hand_wm, s2_hand_f_ctx_va, s2_hand_f1_va, s2_hand_f2_va,
            f_ctx_n[va_f_idx], f_a1_n[va_f_idx], f_a2_n[va_f_idx], f_tid[va_f_idx], device,
        )
        z_s2_hand_demo = z_s2_hand_f1 = z_s2_hand_f2 = None
        del s2_hand_wm, s2_hand_f_ctx_va, s2_hand_f1_va, s2_hand_f2_va
    else:
        s2_hand_demo_g = encode_images_vjepa2(vjepa_enc, all_hand, device, batch_size=32, pool_grid=4)["grid"]
        s2_hand_f_ctx_g = np.stack(
            [encode_images_vjepa2(vjepa_enc, f_ch[:, t], device, batch_size=32, pool_grid=4)["grid"] for t in range(H_f)],
            axis=1,
        )
        s2_hand_f1_g = encode_images_vjepa2(vjepa_enc, f_1h, device, batch_size=32, pool_grid=4)["grid"]
        s2_hand_f2_g = encode_images_vjepa2(vjepa_enc, f_2h, device, batch_size=32, pool_grid=4)["grid"]
        assert encoder_bf16_checksum(vjepa_enc) == enc_sha_before, "CRITICAL: 1.01B V-JEPA 2 mutated!"
        del vjepa_enc
        torch.cuda.empty_cache()
        print(
            f"[p7a1:s2_hand] Pre-encoded 4-task hand_camera V-JEPA2 grids in {time.perf_counter()-t_h:.1f}s "
            f"(demo={s2_hand_demo_g.shape}, forks={len(f_a1)})",
            flush=True,
        )

        if reuse_s2_hand:
            s2_hand_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
            s2_hand_wm.load_state_dict(safetensors_load(str(s2_hand_ckpt)), strict=True)
            cm_h = json.loads(s2_hand_meta_p.read_text(encoding="utf-8"))
            hand_s2_final_sha = sha256_file(s2_hand_ckpt)
            hand_s2_mid_sha = str(cm_h.get("ep20_sha256", "reused_from_disk"))
            hand_s2_resumed_from = int(cm_h.get("resumed_from_epoch", args.s2_epochs_mid))
        else:
            s2_hand_demo_ds = DemoWindowGridDataset(s2_hand_demo_g, demo_rel_n, ep_starts, ep_lengths, train_ep_indices, win_len=7)
            s2_hand_fork_ds = ForkGridDataset(s2_hand_f_ctx_g, s2_hand_f1_g, s2_hand_f2_g, f_ctx_n, f_a1_n, f_a2_n, tr_f_idx)
            s2_hand_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
            s2_h_p1 = train_vjepa2_adapted_v3(
                s2_hand_wm, s2_hand_demo_ds, s2_hand_fork_ds, scaler, s2_hand_dir,
                epochs=args.s2_epochs_mid, resume_mode="none", device=device, seed=args.seed,
            )
            hand_s2_mid_sha = s2_h_p1["checkpoint_meta"]["model_sha256"]
            s2_hand_wm = VJEPA2AdaptedWorldModel(in_dim=1408, num_tokens=16, embed_dim=192, action_dim=8, history_size=3).to(device)
            s2_h_p2 = train_vjepa2_adapted_v3(
                s2_hand_wm, s2_hand_demo_ds, s2_hand_fork_ds, scaler, s2_hand_dir,
                epochs=args.s2_epochs_end, resume_mode="auto", device=device, seed=args.seed + 1,
            )
            hand_s2_final_sha = s2_h_p2["checkpoint_meta"]["model_sha256"]
            hand_s2_resumed_from = int(s2_h_p2["resumed_from_epoch"])
            assert hand_s2_resumed_from == args.s2_epochs_mid and hand_s2_final_sha != hand_s2_mid_sha, (
                f"RESUME=auto check failed: resumed={hand_s2_resumed_from}, mid={hand_s2_mid_sha}, final={hand_s2_final_sha}"
            )
            # Persist ep20_sha256 into meta for audit trace
            if s2_hand_meta_p.is_file():
                cm_upd = json.loads(s2_hand_meta_p.read_text(encoding="utf-8"))
                cm_upd["ep20_sha256"] = hand_s2_mid_sha
                cm_upd["resumed_from_epoch"] = hand_s2_resumed_from
                s2_hand_meta_p.write_text(json.dumps(cm_upd, indent=2), encoding="utf-8")
            del s2_hand_demo_ds, s2_hand_fork_ds

        hand_fork_overall, hand_fork_by_task = _eval_s2_val_forks(
            s2_hand_wm, s2_hand_f_ctx_g[va_f_idx], s2_hand_f1_g[va_f_idx], s2_hand_f2_g[va_f_idx],
            f_ctx_n[va_f_idx], f_a1_n[va_f_idx], f_a2_n[va_f_idx], f_tid[va_f_idx], device,
        )
        print(
            f"[p7a1:s2_hand] V-JEPA2-S2-4Task-Hand ({hand_s2_final_sha[:12]}) | "
            f"Val Fork Match={hand_fork_overall['hits']}/{hand_fork_overall['total']} ({hand_fork_overall['rate']*100:.2f}%) | "
            f"{hand_fork_by_task}",
            flush=True,
        )
        z_s2_hand_demo = _enc_s2_latents(s2_hand_wm, s2_hand_demo_g)
        z_s2_hand_f1 = _enc_s2_latents(s2_hand_wm, s2_hand_f1_g)
        z_s2_hand_f2 = _enc_s2_latents(s2_hand_wm, s2_hand_f2_g)
        del s2_hand_wm, s2_hand_demo_g, s2_hand_f_ctx_g, s2_hand_f1_g, s2_hand_f2_g
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Pre-extract Frozen 22M DINOv2-Small Dual-View tokens ONCE
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_bb)
    t_d = time.perf_counter()
    dino_base = encode_images_dinov2_tokens(dino_bb, all_base, device, batch_size=64)
    dino_hand = encode_images_dinov2_tokens(dino_bb, all_hand, device, batch_size=64)
    if not reuse_all_wms:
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
    print(f"[p7a1:dino] Pre-encoded 4-task Dual-View DINOv2 tokens in {time.perf_counter()-t_d:.1f}s", flush=True)

    # Mild-PhotoJitter (+-15% global B/C/S ONLY) token bank for Arm 3
    t_pj = time.perf_counter()
    pj_base_px = make_photojitter_copy_array(all_base, seed=args.seed + 501, strength=args.jitter_strength)
    pj_hand_px = make_photojitter_copy_array(all_hand, seed=args.seed + 502, strength=args.jitter_strength)
    dino_pj_base = encode_images_dinov2_tokens(dino_bb, pj_base_px, device, batch_size=64)
    dino_pj_hand = encode_images_dinov2_tokens(dino_bb, pj_hand_px, device, batch_size=64)
    del pj_base_px, pj_hand_px, all_base, all_hand
    gc.collect()
    print(f"[p7a1:arm3] Encoded Mild-PhotoJitter (+-{args.jitter_strength*100:.0f}% global B/C/S) token bank in {time.perf_counter()-t_pj:.1f}s", flush=True)

    # 4. Instantiate ALL 3 Dual-View Split-Distill Arms with strict REM-P4-3 bit-identical init!
    set_all_seeds(args.seed + 10)
    wm_a1 = DualViewSplitDistillS1WorldModel(
        token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=False,
    ).to(device)
    init_sd = {k: v.detach().cpu().clone() for k, v in wm_a1.state_dict().items()}
    shared_keys = [k for k in init_sd.keys() if not is_s2_training_only_key(k)]

    set_all_seeds(args.seed + 10)
    wm_a2 = DualViewSplitDistillS1WorldModel(
        token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True, s2_dim=192,
    ).to(device)
    set_all_seeds(args.seed + 10)
    wm_a3 = DualViewSplitDistillS1WorldModel(
        token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True, s2_dim=192,
    ).to(device)

    assert all(torch.equal(init_sd[k], wm_a2.state_dict()[k].detach().cpu()) for k in shared_keys), "REM-P4-3 failed Arm 1 vs Arm 2!"
    assert all(torch.equal(init_sd[k], wm_a3.state_dict()[k].detach().cpu()) for k in shared_keys), "REM-P4-3 failed Arm 1 vs Arm 3!"
    assert wm_a1.inference_param_count() == wm_a2.inference_param_count() == wm_a3.inference_param_count() == EXPECTED_INFERENCE_PARAM_COUNT, (
        f"Inference param count mismatch: {wm_a1.inference_param_count()} vs expected {EXPECTED_INFERENCE_PARAM_COUNT}"
    )
    print(
        f"[p7a1:init] REM-P4-3 VERIFIED: {len(shared_keys)}/{len(shared_keys)} bit-identical tensors across ALL 3 arms "
        f"({wm_a1.inference_param_count():,} inference params)",
        flush=True,
    )

    if reuse_all_wms:
        def _load_wm(wmo: DualViewSplitDistillS1WorldModel, p: Path, tag: str, lam: float) -> Dict[str, Any]:
            inc = wmo.load_state_dict(safetensors_load(str(p)), strict=False)
            assert not inc.unexpected_keys, f"Unexpected keys in {p}: {inc.unexpected_keys}"
            assert all(is_s2_training_only_key(k) for k in inc.missing_keys), f"Missing non-s2 keys: {inc.missing_keys}"
            return {
                "tag": tag, "reused_from_disk": True, "epochs": int(args.s1_epochs),
                "lambda_distill": float(lam), "view_dropout_p": float(args.view_dropout_p),
                "inference_param_count": wmo.inference_param_count(),
                "checkpoint_path": str(p), "checkpoint_sha256": sha256_file(p),
            }
        wm_a1_meta = _load_wm(wm_a1, p_w1, ARM_ORDER_P7A1[0], 0.0)
        wm_a2_meta = _load_wm(wm_a2, p_w2, ARM_ORDER_P7A1[1], args.lambda_distill)
        wm_a3_meta = _load_wm(wm_a3, p_w3, ARM_ORDER_P7A1[2], args.lambda_distill)
        print("[p7a1:wm] Loaded all 3 trained Phase 7A-1 WM checkpoints cleanly from disk!", flush=True)
    else:
        ds_a1 = SplitViewDemoWindowDataset(
            dino_base, dino_hand, demo_rel_n, ep_starts, ep_lengths, ep_tids, train_ep_indices, win_len=7,
            s2_base_z=None, s2_hand_z=None,
        )
        fk_a1 = SplitViewForkDataset(
            dino_f_cb, dino_f_ch, dino_f_1b, dino_f_1h, dino_f_2b, dino_f_2h, f_ctx_n, f_a1_n, f_a2_n, tr_f_idx,
        )
        wm_a1_meta = train_splitview_4task_wm(
            wm_a1, ds_a1, fk_a1, p_w1, args.s1_epochs, device,
            lambda_distill=0.0, view_dropout_p=args.view_dropout_p, seed=args.seed + 10,
            tag=ARM_ORDER_P7A1[0], num_workers=args.num_workers,
        )

        ds_a2 = SplitViewDemoWindowDataset(
            dino_base, dino_hand, demo_rel_n, ep_starts, ep_lengths, ep_tids, train_ep_indices, win_len=7,
            s2_base_z=z_s2_base_demo, s2_hand_z=z_s2_hand_demo,
        )
        fk_a2 = SplitViewForkDataset(
            dino_f_cb, dino_f_ch, dino_f_1b, dino_f_1h, dino_f_2b, dino_f_2h, f_ctx_n, f_a1_n, f_a2_n, tr_f_idx,
            s2_base_f1=z_s2_base_f1, s2_base_f2=z_s2_base_f2, s2_hand_f1=z_s2_hand_f1, s2_hand_f2=z_s2_hand_f2,
        )
        wm_a2_meta = train_splitview_4task_wm(
            wm_a2, ds_a2, fk_a2, p_w2, args.s1_epochs, device,
            lambda_distill=args.lambda_distill, view_dropout_p=args.view_dropout_p, seed=args.seed + 10,
            tag=ARM_ORDER_P7A1[1], num_workers=args.num_workers,
        )

        ds_a3 = SplitViewDemoWindowDataset(
            dino_base, dino_hand, demo_rel_n, ep_starts, ep_lengths, ep_tids, train_ep_indices, win_len=7,
            s2_base_z=z_s2_base_demo, s2_hand_z=z_s2_hand_demo,
            alt_base_tokens=dino_pj_base, alt_hand_tokens=dino_pj_hand, alt_prob=0.5,
        )
        wm_a3_meta = train_splitview_4task_wm(
            wm_a3, ds_a3, fk_a2, p_w3, args.s1_epochs, device,
            lambda_distill=args.lambda_distill, view_dropout_p=args.view_dropout_p, seed=args.seed + 10,
            tag=ARM_ORDER_P7A1[2], num_workers=args.num_workers,
        )

    # Freeze all 3 WMs & compute View-Balance Diagnostic on held-out val frames
    for wmo in (wm_a1, wm_a2, wm_a3):
        wmo.eval()
        for p in wmo.parameters():
            p.requires_grad_(False)
    wm_shas = [module_state_checksum(wm_a1), module_state_checksum(wm_a2), module_state_checksum(wm_a3)]

    view_balance_diag = {
        ARM_ORDER_P7A1[0]: compute_dualview_balance_diagnostic(wm_a1, dino_base[val_frame_mask], dino_hand[val_frame_mask], device),
        ARM_ORDER_P7A1[1]: compute_dualview_balance_diagnostic(wm_a2, dino_base[val_frame_mask], dino_hand[val_frame_mask], device),
        ARM_ORDER_P7A1[2]: compute_dualview_balance_diagnostic(wm_a3, dino_base[val_frame_mask], dino_hand[val_frame_mask], device),
    }
    print(f"[p7a1:balance] Dual-View Balance Diagnostic (val): {json.dumps(view_balance_diag)}", flush=True)

    @torch.no_grad()
    def _encode_dual_bank(wmo: DualViewSplitDistillS1WorldModel, bt_np: np.ndarray, ht_np: np.ndarray, drop_p: float, rng_seed: int) -> np.ndarray:
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        outs = []
        for i in range(0, len(bt_np), 256):
            bb = torch.from_numpy(bt_np[i : i + 256]).to(device)
            hh = torch.from_numpy(ht_np[i : i + 256]).to(device)
            vm = sample_view_dropout_mask(len(bb), p_drop=drop_p, device=device, generator=gen) if drop_p > 0 else None
            outs.append(wmo.encode_dual_tokens(bb, hh, view_mask=vm).cpu().numpy())
        return np.concatenate(outs, axis=0)

    # Equal 2x view parity across ALL 3 arms!
    z_a1_views = [_encode_dual_bank(wm_a1, dino_base, dino_hand, 0.0, args.seed + 101), _encode_dual_bank(wm_a1, dino_base, dino_hand, args.view_dropout_p, args.seed + 102)]
    z_a2_views = [_encode_dual_bank(wm_a2, dino_base, dino_hand, 0.0, args.seed + 101), _encode_dual_bank(wm_a2, dino_base, dino_hand, args.view_dropout_p, args.seed + 102)]
    z_a3_views = [_encode_dual_bank(wm_a3, dino_base, dino_hand, 0.0, args.seed + 101), _encode_dual_bank(wm_a3, dino_pj_base, dino_pj_hand, args.view_dropout_p, args.seed + 102)]

    del dino_base, dino_hand, dino_pj_base, dino_pj_hand, dino_f_cb, dino_f_ch, dino_f_1b, dino_f_1h, dino_f_2b, dino_f_2h
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Train 3 REM-P4-3 Bit-Identical Initialized Equal-SNR (0.0800) 4-Task Flow Policies
    fl_dir = args.out_dir / "flow_models"
    flow_meta: Dict[str, Any] = {}
    arm_objs: Dict[str, Tuple[DualViewSplitDistillS1WorldModel, GoalConditionedFlowPolicy, Dict[str, torch.Tensor]]] = {}

    flow_init_ref: Optional[Dict[str, torch.Tensor]] = None
    flow_init_tensors_equal = 0
    for arm_name, wmo, zvs in (
        (ARM_ORDER_P7A1[0], wm_a1, z_a1_views),
        (ARM_ORDER_P7A1[1], wm_a2, z_a2_views),
        (ARM_ORDER_P7A1[2], wm_a3, z_a3_views),
    ):
        fdata = build_4task_goal_flow_dataset(
            zvs, all_prop, all_goal, all_ispick, all_act, all_qpos, ep_starts, ep_lengths, ep_tids, train_ep_mask, chunk_size=args.chunk_size,
        )
        set_all_seeds(args.seed + 300)
        pol = GoalConditionedFlowPolicy(
            embed_dim=int(fdata["tr_z_std"].shape[1]), proprio_dim=PROPRIO_DIM, goal_dim=GOAL_DIM,
            task_dim=int(fdata["task_dim"]), chunk_size=args.chunk_size, action_dim=ACTION_DIM,
            hidden_dim=512, num_blocks=4,
        ).to(device)
        if flow_init_ref is None:
            flow_init_ref = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
            flow_init_tensors_equal = len(flow_init_ref)
        else:
            assert all(torch.equal(flow_init_ref[k], pol.state_dict()[k].detach().cpu()) for k in flow_init_ref), (
                f"REM-P4-3 Flow init mismatch on {arm_name}!"
            )

        fp = fl_dir / f"flow_{arm_name}.safetensors"
        if args.reuse_trained_ckpts and fp.is_file():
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
            print(f"[p7a1:flow] Loaded trained {fp.name} ({fm['checkpoint_sha256'][:12]})", flush=True)
        else:
            pol, fm = train_4task_equal_snr_flow_p7(
                fdata, pol, epochs=args.flow_epochs, batch_size=256, lr=6e-4,
                latent_noise_std=args.latent_noise_std, goal_noise_std=0.04,
                seed=args.seed + 300, device=device, ckpt_path=fp, tag=f"flow_{arm_name}",
            )
        flow_meta[arm_name] = fm
        arm_objs[arm_name] = (wmo, pol, make_goal_flow_norm_tensors(fdata, device))

    assert [module_state_checksum(wm_a1), module_state_checksum(wm_a2), module_state_checksum(wm_a3)] == wm_shas
    assert module_state_checksum(dino_bb) == dino_sha_before

    # 6. Full Blind Closed-Loop Evaluation (4 tasks x 3 domains x 3 arms x 48 blind = 1,728 episodes!)
    test_seeds = list(BLIND_EVAL_SEEDS)
    task_max_steps = {"PushCube-v1": 65, "PullCube-v1": 65, "PickCube-v1": 80, "StackCube-v1": 95}
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {tid: {dom: {} for dom in EVAL_DOMAINS} for tid in FOUR_TASKS}
    pairwise_per_task_domain: Dict[str, Dict[str, Any]] = {tid: {} for tid in FOUR_TASKS}

    for tid in FOUR_TASKS:
        wrapper = DualViewTabletopEnvWrapper(tid, img_size=IMG_SIZE, max_episode_steps=(task_max_steps[tid] + 15) * ACTION_REPEAT)
        try:
            for dom in EVAL_DOMAINS:
                for arm_name in ARM_ORDER_P7A1:
                    wmo, pol, nt = arm_objs[arm_name]
                    res = evaluate_4task_arm_task_domain_p7(
                        arm_name, tid, dom, wrapper, dino_bb, wmo, pol, nt,
                        test_seeds, task_max_steps[tid], args.replan_every, args.ode_steps, device,
                    )
                    eval_matrix[tid][dom][arm_name] = res
                    fn = res["funnel"]
                    print(
                        f"[p7a1:eval] {tid:12s} | {dom:17s} | {arm_name:37s} | "
                        f"SR={res['success_count']:2d}/48 ({res['success_rate']*100:5.2f}%) "
                        f"R={fn['reached_cube_rate']*100:4.0f}% G={fn['grasped_cube_rate']*100:4.0f}% L={fn['lifted_cube_rate']*100:4.0f}% "
                        f"d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step={res['mean_step_latency_ms']:4.1f}ms rep={res['mean_replan_latency_ms']:4.1f}ms",
                        flush=True,
                    )
                pairwise_per_task_domain[tid][dom] = compute_all_pairwise_stats(eval_matrix[tid][dom], ARM_ORDER_P7A1)
        finally:
            wrapper.close()

    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"
    pooled_by_domain, grand_pooled = compute_4task_pooled_summaries_p7(eval_matrix, ARM_ORDER_P7A1)

    # Read-only reference summary from Phase 6A (if available on disk) for direct View-Mismatch comparison
    p6a_ref: Optional[Dict[str, Any]] = None
    if args.phase6a_report.is_file():
        p6 = json.loads(args.phase6a_report.read_text(encoding="utf-8"))
        p6a_ref = {
            "report_path": str(args.phase6a_report),
            "report_sha256": sha256_file(args.phase6a_report),
            "by_domain_sr": {
                dom: {ak: p6["pooled_by_domain_n192"][dom]["arms"][ak]["success_rate"] for ak in p6["arms"]}
                for dom in EVAL_DOMAINS
            },
            "grand_n576_sr": {ak: p6["grand_pooled_n576"]["arms"][ak]["success_rate"] for ak in p6["arms"]},
        }

    print("\n================ PHASE 7A-1 SPLIT-VIEW 4-TASK POOLED SUMMARY ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (n=192 pooled across 4 tasks) ---", flush=True)
        for arm in ARM_ORDER_P7A1:
            a = pooled_by_domain[dom]["arms"][arm]
            print(
                f"  {arm:37s} | SR={a['success_count']:3d}/192 ({a['success_rate']*100:5.2f}%) "
                f"tasks={a['per_task_sr_pct']} | step={a['mean_step_latency_ms']:4.2f}ms rep={a['mean_replan_latency_ms']:4.2f}ms",
                flush=True,
            )
        for pk, pv in pooled_by_domain[dom]["paired_stats_n192"].items():
            print(f"  PAIR {pk:74s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp mc_p={pv['mcnemar_exact_p_2sided']:.5g} dist_t={pv['dist_paired_t_p']:.5g}", flush=True)
    print("--- GRAND POOLED ALL 4 TASKS x 3 DOMAINS (n=576/arm) ---", flush=True)
    for arm in ARM_ORDER_P7A1:
        a = grand_pooled["arms"][arm]
        print(
            f"  {arm:37s} | SR={a['success_count']:3d}/576 ({a['success_rate']*100:5.2f}%) "
            f"step={a['mean_step_latency_ms']:4.2f}ms rep={a['mean_replan_latency_ms']:4.2f}ms",
            flush=True,
        )
    for pk, pv in grand_pooled["paired_stats_n576"].items():
        print(f"  PAIR {pk:74s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp mc_p={pv['mcnemar_exact_p_2sided']:.5g} dist_t={pv['dist_paired_t_p']:.5g}", flush=True)

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "7A-1",
        "license_tier": "commercial_safe",
        "tasks": list(FOUR_TASKS),
        "arms": list(ARM_ORDER_P7A1),
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": torch.cuda.get_device_name(device),
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "hc6_stackcube_audit": hc6_stack,
        "dataset_audit": dataset_audit,
        "blind_eval_pool": {
            "seed_start": test_seeds[0],
            "seed_end": test_seeds[-1],
            "n_per_task": len(test_seeds),
            "n_pooled_domain": len(test_seeds) * len(FOUR_TASKS),
            "n_grand_pooled": len(test_seeds) * len(FOUR_TASKS) * len(EVAL_DOMAINS),
        },
        "causal_goal_gate_contract": {
            "finger_hold_min_m": FINGER_HOLD_MIN_M_P6,
            "finger_hold_max_m": FINGER_HOLD_MAX_M_P6,
            "pickcube_only_19d": True,
            "push_pull_stack_zero_goal_pos_enforced": True,
            "train_gate_active_rate_by_task": gate_audit_by_task,
        },
        "augmentation_declaration": {
            ARM_ORDER_P7A1[0]: {"visual_aug": "none_zero_aug", "lambda_distill": 0.0, "view_dropout_p": args.view_dropout_p, "flow_views_per_epoch": 2},
            ARM_ORDER_P7A1[1]: {"visual_aug": "none_zero_aug", "lambda_distill": args.lambda_distill, "view_dropout_p": args.view_dropout_p, "flow_views_per_epoch": 2},
            ARM_ORDER_P7A1[2]: {
                "visual_aug": f"explicit_mild_photojitter_global_bcs_pm{int(args.jitter_strength*100)}pct",
                "lambda_distill": args.lambda_distill,
                "zero_visual_ood_waves_or_clutter": True,
                "zero_occlusion_masks": True,
                "view_dropout_p": args.view_dropout_p,
                "flow_views_per_epoch": 2,
            },
        },
        "rem_p4_3_identical_init": {
            "wm_shared_tensors_equal_across_all_3_arms": len(shared_keys),
            "wm_inference_param_count_equal": int(wm_a1.inference_param_count()),
            "flow_tensors_equal_across_all_3_arms": int(flow_init_tensors_equal),
        },
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "s2_teachers": {
            "vjepa2_ckpt_sha256": vjepa_meta["ckpt_sha256"],
            "vjepa2_encoder_frozen_sha256": enc_sha_before,
            "base_camera_teacher": {
                "reused_immutable_phase6a": True,
                "checkpoint_path": str(args.base_s2_ckpt),
                "checkpoint_sha256": base_s2_sha,
                "val_fork_match_overall": base_fork_overall,
                "val_fork_match_by_task": base_fork_by_task,
            },
            "hand_camera_teacher": {
                "checkpoint_path": str(s2_hand_ckpt),
                "resume_auto_from_epoch": int(hand_s2_resumed_from),
                "ep20_sha256": hand_s2_mid_sha,
                "ep40_sha256": hand_s2_final_sha,
                "val_fork_match_overall": hand_fork_overall,
                "val_fork_match_by_task": hand_fork_by_task,
            },
        },
        "wm_training": {
            ARM_ORDER_P7A1[0]: wm_a1_meta,
            ARM_ORDER_P7A1[1]: wm_a2_meta,
            ARM_ORDER_P7A1[2]: wm_a3_meta,
        },
        "dualview_balance_diagnostic_val": view_balance_diag,
        "flow_training": flow_meta,
        "eval_matrix": eval_matrix,
        "pairwise_per_task_domain_n48": pairwise_per_task_domain,
        "pooled_by_domain_n192": pooled_by_domain,
        "grand_pooled_n576": grand_pooled,
        "phase6a_reference": p6a_ref,
        "total_elapsed_s": round(time.perf_counter() - t_start_all, 2),
    }
    out_json = args.out_dir / "phase7a1_splitview_4task_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p7a1] Saved {out_json} (total={report['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
