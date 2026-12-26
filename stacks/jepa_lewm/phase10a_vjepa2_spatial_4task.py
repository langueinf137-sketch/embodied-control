#!/usr/bin/env python3
"""Phase 10A: Real 3D ManiSkill 3 BG-Rand + Shard-Sequential GPU-Local Super-Batching +
Augmented-View-Consistent Dense 80-Token V-JEPA 2-AC 1.32B Distillation (4-Task Generalist).

Eliminates Phase 9A's two key bottlenecks while keeping 100% parameter & test-time parity:
  1. Real 3D SAPIEN Procedural Background Randomization (`phase10a_ms3_bg_rand.py`):
       - Replays all 4 commercial-safe task demos (`PushCube-v1`, `PullCube-v1`, `PickCube-v1`,
         `StackCube-v1`; `29,625` frames, strictly training seeds `< 8000`) under 100% disjoint
         `train_3d` 3D tabletop/ground/lighting scenes + episode-consistent orthogonal global
         photometric jitter, streaming on the fly through frozen `DINOv2-Small` into disk-backed
         shards (NEVER holding `29,625` raw RGB images in RAM!).
       - Evaluates `StackCube-v1` on expanded `n=48` (`8000..8047`, `144` eps) **Real 3D Unseen
         BG-Swap** (`eval_unseen_3d`, 100% disjoint hues/patterns/ambient/warmth) AND expanded
         `n=48` (`144` eps) legacy 2D `bg_swap_stress`.
  2. Shard-Sequential GPU-Local Super-Batching (`Phase10AShardedBank`):
       - Packs all `29,625` frames as contiguous, unsplit episode groups stratified across `8`
         task-balanced shards (`~3,000-3,800` frames/shard, `~3.5-3.8 GB` uncompressed `.npz`).
       - Each epoch shuffles shard order, stages ONE shard sequentially onto GPU VRAM (`~1.5-3.8 GB`),
         runs ALL shuffled intra-shard mini-batches 100% GPU-locally (ZERO per-batch PCIe/disk seeks!),
         then frees GPU shard tensors before the next shard -> Peak Host RAM `< 12 GiB`, Peak VRAM
         `< 14 GiB` on BOTH A100 AND L4 22 GiB!
  3. Augmented-View-Consistent Dense 80-Token `V-JEPA 2-AC 1.32B` Distillation:
       - Computes dense 80-token spatial & motion distillation loss on **BOTH** the clean view (`0.50`)
         AND the augmented 3D-BG+Photo view (`0.50`) against the frozen clean-frame `V-JEPA 2-AC ViT-g
         1.32B` teacher (`29,625 x 80 x 1408 fp16`), eliminating Phase 9A's clean-vs-OOD trade-off!
  4. Fair 3-Arm Ablation (`ARM_ORDER_P10A`, `SpatialCrossAttnFlowPolicyV9`, exact `5,974,120` stripped
     inference params, `REM-P4-3` bit-identical `119/119` inference init tensors, `0` training-only keys):
       - Arm 0 (`p10a_spatial_zeroaug_v10`):     Clean-frame Motion-Spatial + CALI (`use_aug=False, lambda_vjepa2=0.0`)
       - Arm 1 (`p10a_spatial_3dbg_ortho_v10`):  Real 3D BG-Rand + Ortho-Photo + Cross-View CALI (`use_aug=True, lambda_invar=0.25, lambda_vjepa2=0.0`)
       - Arm 2 (`p10a_spatial_aug_vjepa2_v10`):  + Augmented-View-Consistent Dense 80-Tok V-JEPA 2-AC (`use_aug=True, lambda_invar=0.25, lambda_vjepa2=0.35`)
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import resource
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

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path("/content/embodied-workspace/stacks/jepa_lewm"),
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_4task_dualview_phase6 import (  # noqa: E402
    DualViewTabletopEnvWrapper,
    verify_stackcube_procedural_apache2,
)
from collect_stackcube_p7_400 import assert_no_blind_seed_leakage_p7  # noqa: E402
from flow_in_jepa_latent import denorm_q01_q99_torch  # noqa: E402
from lewm_model import get_lewm_git_sha  # noqa: E402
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
    paired_stats_pickcube,
    sha256_file,
)
from phase5b_dualview_multitask import (  # noqa: E402
    make_goal_flow_norm_tensors,
    sample_view_dropout_mask,
)
from phase6a_4task_dualview import (  # noqa: E402
    DEFAULT_VJEPA2_CKPT,
    FINGER_HOLD_MAX_M_P6,
    FINGER_HOLD_MIN_M_P6,
    FOUR_TASKS,
    GOAL_DIM,
    TASK_TO_IDX,
    compute_causal_goal_feature_p6_np,
)
from phase7a_stackcube_precision import (  # noqa: E402
    compute_causal_stackcube_sample_weights,
    compute_stackcube_pooled_n144,
)
from phase8a_spatial_stackcube import (  # noqa: E402
    ABLATION_MODES_P8A,
    AbsoluteChunkEnsembleBuffer,
    apply_bg_swap_perturbation,
)
from phase9a_vjepa2_spatial_4task import (  # noqa: E402
    DEFAULT_4TASK_DEMO_FILES,
    DEFAULT_4TASK_FORK_FILES,
    EXPECTED_DINOV2_MODEL_SHA256,
    EXPECTED_VJEPA2_CKPT_SHA256,
    NUM_BASE_SPATIAL_TOKENS,
    NUM_HAND_SPATIAL_TOKENS,
    NUM_TASK_TOKENS,
    NUM_TOTAL_SPATIAL_TOKENS,
    TASK_MAX_MACRO_STEPS_P9A,
    VJEPA2_EMBED_DIM,
    SpatialCrossAttnFlowPolicyV9,
    _update_ema,
    apply_orthogonal_global_photometric_jitter,
    compute_dense_vjepa2_spatial_distill_loss,
    inference_state_checksum,
    is_p9a_training_only_key,
    perturb_static_background_tokens,
    run_4task_anti_bg_override_fork_audit,
    sample_orthogonal_photometric_params,
)
from phase10a_ms3_bg_rand import (  # noqa: E402
    capture_ms3_bg_snapshot,
    randomize_ms3_bg_materials,
    refresh_wrapper_obs_after_bg_change,
    render_paired_3d_bg_for_task_demos,
    restore_ms3_bg_materials,
    verify_disjoint_3d_bg_palettes,
)
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    module_state_checksum,
)
from vjepa2_ac_phase3b import (  # noqa: E402
    assert_cuda_le_128,
    encode_images_vjepa2,
    encoder_bf16_checksum,
    load_real_vjepa2_ac,
    set_all_seeds,
)
from vjepa2_s2_s1_phase4b import encode_images_dinov2_tokens, norm_q01_q99_torch  # noqa: E402


# ---------------------------------------------------------------------------
# Phase 10A Canonical Constants & Fair 3-Arm Spec
# ---------------------------------------------------------------------------

EXPECTED_INFERENCE_PARAMS_V10 = 5974120
EXPECTED_INFERENCE_TENSORS_V10 = 119
DEFAULT_NUM_SHARDS = 8
DEFAULT_FLOW_EPOCHS = 100
SHARD_ARRAY_KEYS: Tuple[str, ...] = ("base_clean", "hand_clean", "base_aug", "hand_aug", "vjepa2_dense80")

ARM_ORDER_P10A: Tuple[str, ...] = (
    "p10a_spatial_zeroaug_v10",
    "p10a_spatial_3dbg_ortho_v10",
    "p10a_spatial_aug_vjepa2_v10",
)

ARM_CONFIGS_P10A: Dict[str, Dict[str, Any]] = {
    "p10a_spatial_zeroaug_v10": {
        "use_aug": False,
        "lambda_invar": 0.0,
        "lambda_vjepa2": 0.0,
        "label": "Arm 0: 4-Task Motion-Spatial + CALI (Zero-Aug Baseline)",
    },
    "p10a_spatial_3dbg_ortho_v10": {
        "use_aug": True,
        "lambda_invar": 0.25,
        "lambda_vjepa2": 0.0,
        "label": "Arm 1: + Real 3D BG-Rand Paired + Ortho Global-Photo + CALI Invar",
    },
    "p10a_spatial_aug_vjepa2_v10": {
        "use_aug": True,
        "lambda_invar": 0.25,
        "lambda_vjepa2": 0.35,
        "label": "Arm 2: + Augmented-View-Consistent Dense 80-Tok V-JEPA 2-AC Distill",
    },
}

ABLATION_MODES_P10A: Tuple[str, ...] = ABLATION_MODES_P8A
TASK_MAX_MACRO_STEPS_P10A: Dict[str, int] = dict(TASK_MAX_MACRO_STEPS_P9A)


def _get_host_rss_mib() -> float:
    """Return process peak RSS in MiB (Linux ru_maxrss is KiB; macOS is bytes)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 ** 2), 1)
    return round(float(ru) / 1024.0, 1)


# ---------------------------------------------------------------------------
# 1. Augmented-View-Consistent Dense 80-Token V-JEPA 2-AC Distillation Loss
# ---------------------------------------------------------------------------

def compute_augmented_view_consistent_vjepa2_distill_loss(
    pol: SpatialCrossAttnFlowPolicyV9,
    student_kv_clean_t: torch.Tensor,                        # (B, 80, d_model)
    student_kv_aug_t: torch.Tensor,                          # (B, 80, d_model)
    teacher_tok_t: torch.Tensor,                             # (B, 80, 1408) frozen clean-frame teacher
    view_mask: torch.Tensor,                                 # (B, 2) [mb, mh]
    *,
    student_kv_clean_next: Optional[torch.Tensor] = None,    # (B, 80, d_model)
    student_kv_aug_next: Optional[torch.Tensor] = None,      # (B, 80, d_model)
    teacher_tok_next: Optional[torch.Tensor] = None,         # (B, 80, 1408) frozen clean-frame teacher
    has_next: Optional[torch.Tensor] = None,                 # (B,) float {0, 1}
    clean_weight: float = 0.50,
    aug_weight: float = 0.50,
    motion_weight: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute dense 80-token spatial & motion distillation on BOTH clean (0.50) AND augmented (0.50) views.

    Aligns both the clean student spatial KV stream AND the real 3D BG-Rand + Ortho-Photo augmented
    student spatial KV stream against the exact same frozen clean-frame `V-JEPA 2-AC ViT-g 1.32B`
    teacher (`80 x 1408-D`), eliminating Phase 9A's clean-frame distillation vs OOD trade-off while
    preserving exact 0.0 gradient isolation on dropped camera views (`view_mask == 0`) and terminal
    frames (`has_next == 0`)!
    """
    loss_clean, parts_c = compute_dense_vjepa2_spatial_distill_loss(
        pol,
        student_kv_clean_t,
        teacher_tok_t,
        view_mask,
        student_kv_next=student_kv_clean_next,
        teacher_tok_next=teacher_tok_next,
        has_next=has_next,
        motion_weight=motion_weight,
    )
    loss_aug, parts_a = compute_dense_vjepa2_spatial_distill_loss(
        pol,
        student_kv_aug_t,
        teacher_tok_t,
        view_mask,
        student_kv_next=student_kv_aug_next,
        teacher_tok_next=teacher_tok_next,
        has_next=has_next,
        motion_weight=motion_weight,
    )
    total = float(clean_weight) * loss_clean + float(aug_weight) * loss_aug
    return total, {
        "clean_total": float(loss_clean.detach().item()),
        "aug_total": float(loss_aug.detach().item()),
        "clean_static": float(parts_c["static_loss"]),
        "clean_motion": float(parts_c["motion_loss"]),
        "aug_static": float(parts_a["static_loss"]),
        "aug_motion": float(parts_a["motion_loss"]),
    }


def _build_context_from_spatial(
    pol: SpatialCrossAttnFlowPolicyV9,
    sp: Dict[str, Any],
    prop_norm: torch.Tensor,
    goal_norm: torch.Tensor,
    task_ids: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Assemble `SpatialCrossAttnFlowPolicyV9` context from pre-encoded `sp` without duplicating `encode_spatial_features`."""
    B = prop_norm.shape[0]
    dev = prop_norm.device
    if task_ids is None:
        tids = torch.zeros((B,), device=dev, dtype=torch.long)
    else:
        tids = task_ids.to(device=dev, dtype=torch.long).reshape(B)
    task_emb = pol.task_embedding(tids).float()
    parts = [
        prop_norm.float(),
        pol.goal_encoder(goal_norm.float()),
        task_emb,
        sp["kp_base"].float(),
        sp["kp_hand"].float(),
        sp["kp_m_base"].float(),
        sp["kp_m_hand"].float(),
        sp["vm"].float(),
    ]
    if pol.embed_dim > 0:
        parts.append(torch.zeros((B, pol.embed_dim), device=dev, dtype=torch.float32))
    ctx = dict(sp)
    ctx["static_cond"] = pol.static_cond_mlp(torch.cat(parts, dim=-1))
    ctx["precomputed_kvs"] = [blk.precompute_kv(ctx["spatial_kv"]) for blk in pol.blocks]
    return ctx


def _select_mixed_spatial_features(
    sp_clean: Dict[str, Any],
    sp_aug: Dict[str, Any],
    use_aug_mask: torch.Tensor,  # (B,) bool
) -> Dict[str, Any]:
    """Select per-sample clean vs augmented visual-spatial features via boolean mask (exact per-sample parity!)."""
    m2 = use_aug_mask.view(-1, 1)
    m3 = use_aug_mask.view(-1, 1, 1)
    return {
        "spatial_kv": torch.where(m3, sp_aug["spatial_kv"], sp_clean["spatial_kv"]),
        "key_padding_mask": sp_clean["key_padding_mask"],
        "sdpa_attn_mask": sp_clean["sdpa_attn_mask"],
        "all_views_active": sp_clean["all_views_active"],
        "kp_base": torch.where(m2, sp_aug["kp_base"], sp_clean["kp_base"]),
        "kp_hand": torch.where(m2, sp_aug["kp_hand"], sp_clean["kp_hand"]),
        "kp_m_base": torch.where(m2, sp_aug["kp_m_base"], sp_clean["kp_m_base"]),
        "kp_m_hand": torch.where(m2, sp_aug["kp_m_hand"], sp_clean["kp_m_hand"]),
        "h_spatial": torch.where(m2, sp_aug["h_spatial"], sp_clean["h_spatial"]),
        "vm": sp_clean["vm"],
    }


# ---------------------------------------------------------------------------
# 2. Zero-RGB-RAM 4-Task Metadata Loader & Episode-Preserving Shard Planner
# ---------------------------------------------------------------------------

def load_4task_demo_metadata_only(
    ds_dir: Path,
    stackcube_h5_override: Optional[Path] = None,
    max_eps_per_task: Optional[int] = None,
) -> Dict[str, Any]:
    """Load ONLY lightweight kinematics/episode metadata from all 4 HDF5s (< 60 MB RAM; ZERO raw RGB loaded!)."""
    demo_paths: Dict[str, Path] = {
        tid: (stackcube_h5_override if (tid == "StackCube-v1" and stackcube_h5_override is not None) else (ds_dir / fname))
        for tid, fname in DEFAULT_4TASK_DEMO_FILES.items()
    }

    m_act, m_qpos, m_prop, m_phys, m_ispick = [], [], [], [], []
    m_ep_starts, m_ep_lengths, m_ep_tids, m_ep_seeds, m_train_ep_mask = [], [], [], [], []
    task_ep_slices: Dict[str, List[Tuple[int, int, int, int]]] = {}  # tid -> [(global_ep, h5_start, length, ep_seed), ...]
    dataset_audit: Dict[str, Any] = {}
    sig_hash = hashlib.sha256()
    frame_off = 0
    global_ep_idx = 0

    for tid in FOUR_TASKS:
        dp = demo_paths[tid]
        assert dp.is_file(), f"Missing 4-task demo HDF5 for {tid}: {dp}"
        d_sha = sha256_file(dp)
        sig_hash.update(f"{tid}:{d_sha}:".encode("utf-8"))
        with h5py.File(dp, "r") as fd:
            assert "base_pixels" in fd and "hand_pixels" in fd, f"Missing Dual-View pixels in {dp}"
            ep_seeds_raw = fd["ep_seeds"][:].astype(np.int64)
            if tid == "StackCube-v1" and int(ep_seeds_raw.max()) > 3499:
                assert_no_blind_seed_leakage_p7(ep_seeds_raw)
            else:
                assert_no_blind_seed_leakage(ep_seeds_raw, enforce_train_range=True)
            assert bool(np.all(ep_seeds_raw < 8000)), f"CRITICAL LEAKAGE: seed >= 8000 in {dp}"

            ep_starts_raw = fd["ep_starts"][:].astype(np.int64)
            ep_lengths_raw = fd["ep_lengths"][:].astype(np.int64)
            n_ep_full = len(ep_starts_raw)
            n_ep = min(n_ep_full, int(max_eps_per_task)) if max_eps_per_task is not None else n_ep_full
            n_frames = (
                int(ep_starts_raw[n_ep - 1] + ep_lengths_raw[n_ep - 1])
                if n_ep < n_ep_full
                else int(len(fd["actions"]))
            )
            acts = fd["actions"][:n_frames].astype(np.float32)
            qpos = fd["qpos"][:n_frames].astype(np.float32)
            prop = fd["proprio_16d"][:n_frames].astype(np.float32)
            phys = fd["phys_9d"][:n_frames].astype(np.float32)
            ep_s = ep_starts_raw[:n_ep]
            ep_l = ep_lengths_raw[:n_ep]
            ep_sd = ep_seeds_raw[:n_ep]

        t_idx = TASK_TO_IDX[tid]
        n_tr = max(1, int(n_ep * 0.90))
        if n_ep > 1 and n_tr == n_ep:
            n_tr = n_ep - 1

        t_slices: List[Tuple[int, int, int, int]] = []
        for i in range(n_ep):
            m_ep_starts.append(frame_off + int(ep_s[i]))
            m_ep_lengths.append(int(ep_l[i]))
            m_ep_tids.append(t_idx)
            m_ep_seeds.append(int(ep_sd[i]))
            m_train_ep_mask.append(i < n_tr)
            t_slices.append((global_ep_idx, int(ep_s[i]), int(ep_l[i]), int(ep_sd[i])))
            global_ep_idx += 1
        task_ep_slices[tid] = t_slices

        m_act.append(acts)
        m_qpos.append(qpos)
        m_prop.append(prop)
        m_phys.append(phys)
        m_ispick.append(np.full((n_frames,), tid == "PickCube-v1", dtype=bool))
        frame_off += n_frames

        dataset_audit[tid] = {
            "demos_path": str(dp),
            "demos_sha256": d_sha,
            "num_demos": int(n_ep),
            "num_train_demos": int(n_tr),
            "num_val_demos": int(n_ep - n_tr),
            "num_frames": int(n_frames),
            "seed_range": [int(ep_sd.min()), int(ep_sd.max())],
            "zero_blind_leakage": True,
        }

    all_act = np.concatenate(m_act, axis=0)
    all_qpos = np.concatenate(m_qpos, axis=0)
    all_prop = np.concatenate(m_prop, axis=0)
    all_phys = np.concatenate(m_phys, axis=0)
    all_goal = all_phys[:, 6:9].astype(np.float32)
    all_ispick = np.concatenate(m_ispick, axis=0)
    sig_hash.update(f"N={len(all_act)}".encode("utf-8"))

    return {
        "demo_paths": demo_paths,
        "task_ep_slices": task_ep_slices,
        "actions": all_act,
        "qpos": all_qpos,
        "proprio_16d": all_prop,
        "phys_9d": all_phys,
        "goal_pos_3d": all_goal,
        "frame_is_pickcube": all_ispick,
        "ep_starts": np.asarray(m_ep_starts, dtype=np.int64),
        "ep_lengths": np.asarray(m_ep_lengths, dtype=np.int64),
        "ep_tids": np.asarray(m_ep_tids, dtype=np.int64),
        "ep_seeds": np.asarray(m_ep_seeds, dtype=np.int64),
        "train_ep_mask": np.asarray(m_train_ep_mask, dtype=bool),
        "dataset_audit": dataset_audit,
        "dataset_signature": sig_hash.hexdigest()[:24],
    }


def plan_episode_shards(
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_tids: np.ndarray,
    train_ep_mask: np.ndarray,
    num_shards: int = DEFAULT_NUM_SHARDS,
) -> Dict[str, Any]:
    """Pack contiguous, unsplit episodes across `K` task-stratified shards so every shard has a balanced 4-task mix.

    HARD GUARANTEES:
      - NO episode is EVER split across shards (`t-1`, `t`, `t+1`, `chunk_size=8` remain 100% intra-shard!).
      - Every task's train episodes are distributed round-robin across all `K` shards so shard-sequential
        training NEVER suffers single-task epoch oscillation!
      - Every global frame belongs to exactly ONE `(shard_idx, local_idx)`.
    """
    num_ep = int(len(ep_starts))
    assert num_ep > 0, "Cannot shard 0 episodes!"
    n_train_eps = int(np.sum(train_ep_mask))
    K = max(1, min(int(num_shards), max(1, n_train_eps)))

    ep_to_shard: List[Tuple[int, int, int]] = [(-1, -1, -1)] * num_ep
    shard_episodes: List[List[Dict[str, Any]]] = [[] for _ in range(K)]
    shard_cursors: List[int] = [0] * K

    # Round-robin assign episodes per task (separately for train & val) for exact 4-task balance per shard!
    by_task_split: Dict[Tuple[int, bool], List[int]] = {}
    for ep in range(num_ep):
        key = (int(ep_tids[ep]), bool(train_ep_mask[ep]))
        by_task_split.setdefault(key, []).append(ep)

    for (tid, is_tr) in sorted(by_task_split.keys()):
        eps_group = by_task_split[(tid, is_tr)]
        for i, ep in enumerate(eps_group):
            # Offset by tid so small episode counts spread evenly across shards
            sh = (i + tid) % K
            L = int(ep_lengths[ep])
            s0_global = int(ep_starts[ep])
            ls0 = shard_cursors[sh]
            shard_cursors[sh] += L
            ep_to_shard[ep] = (sh, ls0, L)
            shard_episodes[sh].append({
                "global_ep": int(ep),
                "global_start": s0_global,
                "local_start": ls0,
                "length": L,
                "tid": int(tid),
                "is_train": bool(is_tr),
            })

    # Compact validation-only contiguous indexing (for fast val_clean.npz lookup without reading all shards!)
    val_episodes: List[Dict[str, Any]] = []
    val_cursor = 0
    for ep in range(num_ep):
        if not bool(train_ep_mask[ep]):
            sh, ls0, L = ep_to_shard[ep]
            val_episodes.append({
                "global_ep": int(ep),
                "global_start": int(ep_starts[ep]),
                "shard_idx": int(sh),
                "shard_local_start": int(ls0),
                "val_local_start": int(val_cursor),
                "length": int(L),
                "tid": int(ep_tids[ep]),
            })
            val_cursor += L

    total_frames = int(np.sum(ep_lengths))
    assert sum(shard_cursors) == total_frames, f"Shard frame mismatch: {sum(shard_cursors)} != {total_frames}"
    assert all(sh >= 0 and ls0 >= 0 and L > 0 for sh, ls0, L in ep_to_shard), "Unassigned episode in shard plan!"
    for sh_idx, eps_s in enumerate(shard_episodes):
        prev_end = 0
        for row in eps_s:
            assert row["local_start"] == prev_end, f"Non-contiguous episode layout in shard {sh_idx}!"
            prev_end += row["length"]
        assert prev_end == shard_cursors[sh_idx]

    return {
        "num_shards": K,
        "total_frames": total_frames,
        "total_val_frames": val_cursor,
        "shard_frame_counts": list(shard_cursors),
        "ep_to_shard": ep_to_shard,
        "shard_episodes": shard_episodes,
        "val_episodes": val_episodes,
        "zero_episode_splits_verified": True,
    }


class Phase10AShardedBank:
    """Disk-backed uncompressed `.npz` shard manager for Shard-Sequential GPU-Local Super-Batching.

    Each `shard_{k}.npz` holds contiguous `fp16` arrays (`base_clean`, `hand_clean`, `base_aug`,
    `hand_aug`, `vjepa2_dense80`), `~3.5-3.8 GB` per shard across `8` shards (`29,625` frames total).
    Selective key loading reads ONLY arrays needed by the active arm one-by-one into GPU VRAM
    (peaking `< 1 GiB` transient host RAM during transfer and `< 14 GiB` VRAM during training!).
    """

    def __init__(
        self,
        shards_dir: Path,
        shard_plan: Dict[str, Any],
        *,
        token_dim: int = 384,
        vjepa2_dim: int = VJEPA2_EMBED_DIM,
    ):
        self.shards_dir = Path(shards_dir)
        self.shard_plan = shard_plan
        self.num_shards = int(shard_plan["num_shards"])
        self.token_dim = int(token_dim)
        self.vjepa2_dim = int(vjepa2_dim)
        self.shard_paths: List[Path] = [self.shards_dir / f"shard_{k}.npz" for k in range(self.num_shards)]
        self.val_clean_path: Path = self.shards_dir / "val_clean.npz"

    def load_shard_to_device(
        self,
        shard_idx: int,
        device: torch.device,
        *,
        load_aug: bool = False,
        load_vjepa2: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Load ONLY required contiguous `fp16` arrays of `shard_{shard_idx}.npz` onto `device` one-by-one."""
        keys = ["base_clean", "hand_clean"]
        if load_aug:
            keys.extend(["base_aug", "hand_aug"])
        if load_vjepa2:
            keys.append("vjepa2_dense80")

        out: Dict[str, torch.Tensor] = {}
        sp = self.shard_paths[int(shard_idx)]
        with np.load(str(sp), allow_pickle=False) as z:
            for k in keys:
                arr = z[k]
                out[k] = torch.from_numpy(arr).to(device=device, dtype=torch.float16, non_blocking=False)
                del arr
        return out

    def load_val_clean_to_device(self, device: torch.device) -> Dict[str, torch.Tensor]:
        """Load compact validation-only clean `base_clean`/`hand_clean` fp16 tensors onto `device`."""
        out: Dict[str, torch.Tensor] = {}
        with np.load(str(self.val_clean_path), allow_pickle=False) as z:
            for k in ("base_clean", "hand_clean"):
                arr = z[k]
                out[k] = torch.from_numpy(arr).to(device=device, dtype=torch.float16, non_blocking=False)
                del arr
        return out

    @staticmethod
    def release_shard(shard_tensors: Dict[str, torch.Tensor], device: Optional[torch.device] = None) -> None:
        """Delete shard GPU tensors immediately after finishing all intra-shard mini-batches."""
        for k in list(shard_tensors.keys()):
            del shard_tensors[k]
        shard_tensors.clear()
        if device is not None and device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            if int(props.total_memory) < int(32.0 * (1024 ** 3)):
                torch.cuda.empty_cache()

    def verify_shards_exist_and_shapes(self) -> Dict[str, Any]:
        total_bytes = 0
        per_shard_gb: List[float] = []
        for k, sp in enumerate(self.shard_paths):
            assert sp.is_file(), f"Missing shard file: {sp}"
            sz = int(sp.stat().st_size)
            total_bytes += sz
            per_shard_gb.append(round(sz / 1e9, 3))
            exp_n = int(self.shard_plan["shard_frame_counts"][k])
            with np.load(str(sp), allow_pickle=False) as z:
                for key in SHARD_ARRAY_KEYS:
                    assert key in z.files, f"Missing key '{key}' in {sp}"
                assert z["base_clean"].shape == (exp_n, 256, self.token_dim)
                assert z["vjepa2_dense80"].shape == (exp_n, NUM_TOTAL_SPATIAL_TOKENS, self.vjepa2_dim)
        assert self.val_clean_path.is_file(), f"Missing val_clean.npz: {self.val_clean_path}"
        return {
            "num_shards": self.num_shards,
            "per_shard_gb": per_shard_gb,
            "total_shards_gb": round(total_bytes / 1e9, 3),
            "val_clean_gb": round(self.val_clean_path.stat().st_size / 1e9, 3),
            "verified": True,
        }


# ---------------------------------------------------------------------------
# 3. Streaming Shard Builder (V-JEPA 2-AC 1.32B + DINOv2 Clean + Real 3D BG-Rand)
# ---------------------------------------------------------------------------

def build_or_load_phase10a_shards(
    meta_ds: Dict[str, Any],
    shard_plan: Dict[str, Any],
    shards_dir: Path,
    *,
    vjepa2_ckpt: Path,
    dino_bb: FrozenPretrainedBackbone,
    device: torch.device,
    seed: int = 10200,
    vjepa2_batch_size: int = 32,
    dino_batch_size: int = 64,
    enable_3d_textures: bool = True,
    qpos_tol: float = 0.03,
) -> Tuple[Phase10AShardedBank, Dict[str, Any], Dict[str, Any]]:
    """Build or load cached `8` disk-backed shards (`~3.75 GB` each) with Peak Host RAM < 12 GiB & VRAM < 14 GiB."""
    shards_dir.mkdir(parents=True, exist_ok=True)
    K = int(shard_plan["num_shards"])
    N_frames = int(shard_plan["total_frames"])
    tdim = int(dino_bb.token_dim)
    meta_path = shards_dir / "shards_meta.json"
    bank = Phase10AShardedBank(shards_dir, shard_plan, token_dim=tdim, vjepa2_dim=VJEPA2_EMBED_DIM)

    # Check if valid verified shards already exist on disk
    if meta_path.is_file() and all(p.is_file() for p in bank.shard_paths) and bank.val_clean_path.is_file():
        try:
            sm = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                sm.get("schema") == "phase10a_sharded_bank_v1"
                and sm.get("dataset_signature") == meta_ds["dataset_signature"]
                and int(sm.get("num_shards", -1)) == K
                and int(sm.get("total_frames", -1)) == N_frames
                and int(sm.get("seed", -1)) == int(seed)
                and sm.get("vjepa2_meta", {}).get("ckpt_sha256") == EXPECTED_VJEPA2_CKPT_SHA256
                and sm.get("dinov2_weights_sha256") == EXPECTED_DINOV2_MODEL_SHA256
            ):
                print(
                    f"[p10a:shards] Reusing verified {K}-shard bank in {shards_dir} "
                    f"(sig={meta_ds['dataset_signature']}, N={N_frames})",
                    flush=True,
                )
                return bank, {**sm["vjepa2_meta"], "loaded_from_cache": True}, sm["replay_3d_audit"]
        except Exception as exc:
            print(f"[p10a:shards] Existing shard cache invalid ({exc}); rebuilding cleanly...", flush=True)

    t_build0 = time.perf_counter()
    ep_to_shard = shard_plan["ep_to_shard"]
    counts = shard_plan["shard_frame_counts"]
    tmp_dir = shards_dir / "_tmp_memmaps"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _open_shard_mmaps(prefix: str, shape_tail: Tuple[int, ...]) -> Tuple[List[np.memmap], List[Path]]:
        mms: List[np.memmap] = []
        paths: List[Path] = []
        for k in range(K):
            p = tmp_dir / f"shard_{k}_{prefix}.npy"
            mm = np.lib.format.open_memmap(str(p), mode="w+", dtype=np.float16, shape=(int(counts[k]),) + shape_tail)
            mms.append(mm)
            paths.append(p)
        return mms, paths

    # -----------------------------------------------------------------------
    # Stage A: Stream V-JEPA 2-AC ViT-g (1.32B) clean dense 80-token extraction
    #          (NEVER loads all raw RGB in RAM; frees 1.32B VRAM immediately!)
    # -----------------------------------------------------------------------
    t_vj = time.perf_counter()
    vj_mms, vj_paths = _open_shard_mmaps("vjepa2_dense80", (NUM_TOTAL_SPATIAL_TOKENS, VJEPA2_EMBED_DIM))
    # Move DINOv2 temporarily to CPU while 1.32B V-JEPA 2-AC runs to keep peak VRAM < 10 GiB even on L4!
    dino_bb.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    encoder, predictor, vjepa_meta = load_real_vjepa2_ac(vjepa2_ckpt, device=device)
    assert vjepa_meta["ckpt_sha256"] == EXPECTED_VJEPA2_CKPT_SHA256, (
        f"CRITICAL: V-JEPA 2-AC checkpoint SHA-256 mismatch: {vjepa_meta['ckpt_sha256']} != {EXPECTED_VJEPA2_CKPT_SHA256}"
    )
    enc_sha_before = encoder_bf16_checksum(encoder)
    frames_done = 0
    for tid in FOUR_TASKS:
        dp = meta_ds["demo_paths"][tid]
        t_slices = meta_ds["task_ep_slices"][tid]
        with h5py.File(dp, "r") as fd:
            for global_ep, h5_s0, L, _ep_seed in t_slices:
                sh_idx, loc_s0, tgt_L = ep_to_shard[global_ep]
                assert tgt_L == L
                b_ep = fd["base_pixels"][h5_s0 : h5_s0 + L]
                h_ep = fd["hand_pixels"][h5_s0 : h5_s0 + L]
                b_grid = encode_images_vjepa2(encoder, b_ep, device=device, batch_size=vjepa2_batch_size, pool_grid=4)["grid"]
                h_grid = encode_images_vjepa2(encoder, h_ep, device=device, batch_size=vjepa2_batch_size, pool_grid=8)["grid"]
                vj_mms[sh_idx][loc_s0 : loc_s0 + L, :NUM_BASE_SPATIAL_TOKENS, :] = b_grid
                vj_mms[sh_idx][loc_s0 : loc_s0 + L, NUM_BASE_SPATIAL_TOKENS:, :] = h_grid
                del b_ep, h_ep, b_grid, h_grid
                frames_done += L
                if frames_done % 2500 < L or frames_done == N_frames:
                    print(
                        f"[p10a:vjepa2] Streamed dense 80-tok {frames_done}/{N_frames} "
                        f"({100.0 * frames_done / N_frames:5.1f}%, {time.perf_counter() - t_vj:.1f}s)",
                        flush=True,
                    )
    enc_sha_after = encoder_bf16_checksum(encoder)
    assert enc_sha_after == enc_sha_before, "CRITICAL: 1.01B V-JEPA 2-AC frozen encoder mutated during extraction!"
    for mm in vj_mms:
        mm.flush()
    del encoder, predictor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vjepa2_meta_out = {
        "backbone_mode": vjepa_meta["backbone_mode"],
        "license": "MIT",
        "license_tier": "commercial_safe",
        "ckpt_path": str(vjepa2_ckpt),
        "ckpt_sha256": vjepa_meta["ckpt_sha256"],
        "ckpt_sha256_verified": True,
        "encoder_params": int(vjepa_meta["encoder_params"]),
        "predictor_params": int(vjepa_meta["predictor_params"]),
        "total_params": int(vjepa_meta["total_params"]),
        "encoder_frozen_sha256_before": enc_sha_before,
        "encoder_frozen_sha256_after": enc_sha_after,
        "encoder_frozen_checksum_unchanged": True,
        "freed_before_policy_training": True,
        "dataset_signature": meta_ds["dataset_signature"],
        "num_frames": N_frames,
        "token_shape": [N_frames, NUM_TOTAL_SPATIAL_TOKENS, VJEPA2_EMBED_DIM],
        "base_grid": "4x4=16",
        "hand_grid": "8x8=64",
        "dtype": "float16",
        "augmented_view_consistent_distill": True,
        "extract_s": round(time.perf_counter() - t_vj, 2),
        "loaded_from_cache": False,
    }
    print(f"[p10a:vjepa2] Extracted & freed 1.32B V-JEPA 2-AC in {vjepa2_meta_out['extract_s']}s", flush=True)

    # -----------------------------------------------------------------------
    # Stage B1: Stream Frozen DINOv2-Small Clean Patches into Per-Shard Memmaps
    # -----------------------------------------------------------------------
    dino_bb.to(device)
    t_dc = time.perf_counter()
    bc_mms, bc_paths = _open_shard_mmaps("base_clean", (256, tdim))
    hc_mms, hc_paths = _open_shard_mmaps("hand_clean", (256, tdim))
    for tid in FOUR_TASKS:
        dp = meta_ds["demo_paths"][tid]
        t_slices = meta_ds["task_ep_slices"][tid]
        with h5py.File(dp, "r") as fd:
            for global_ep, h5_s0, L, _ep_seed in t_slices:
                sh_idx, loc_s0, tgt_L = ep_to_shard[global_ep]
                assert tgt_L == L
                b_ep = fd["base_pixels"][h5_s0 : h5_s0 + L]
                h_ep = fd["hand_pixels"][h5_s0 : h5_s0 + L]
                bc_mms[sh_idx][loc_s0 : loc_s0 + L] = encode_images_dinov2_tokens(
                    dino_bb, b_ep, device, batch_size=dino_batch_size,
                )[:, 1:, :]
                hc_mms[sh_idx][loc_s0 : loc_s0 + L] = encode_images_dinov2_tokens(
                    dino_bb, h_ep, device, batch_size=dino_batch_size,
                )[:, 1:, :]
                del b_ep, h_ep
    for mm in bc_mms + hc_mms:
        mm.flush()
    print(f"[p10a:dino_clean] Streamed clean DINOv2 patches ({N_frames} frames) in {time.perf_counter() - t_dc:.1f}s", flush=True)

    # -----------------------------------------------------------------------
    # Stage B2: Real 3D ManiSkill 3 BG-Rand Paired Replay + Orthogonal Global-Photo
    #           -> Stream On-The-Fly DINOv2 Patches into Per-Shard Aug Memmaps!
    # -----------------------------------------------------------------------
    ba_mms, ba_paths = _open_shard_mmaps("base_aug", (256, tdim))
    ha_mms, ha_paths = _open_shard_mmaps("hand_aug", (256, tdim))
    replay_by_task: Dict[str, Any] = {}
    tot_f_all = 0
    tot_3d_all = 0
    tot_fb_all = 0
    for tid in FOUR_TASKS:
        dp = meta_ds["demo_paths"][tid]
        t_slices = meta_ds["task_ep_slices"][tid]
        ep_targets = [ep_to_shard[global_ep] for global_ep, _s0, _L, _sd in t_slices]
        r_meta = render_paired_3d_bg_for_task_demos(
            task_id=tid,
            demos_h5_path=dp,
            dino_bb=dino_bb,
            device=device,
            ep_shard_targets=ep_targets,
            shard_base_aug_maps=ba_mms,
            shard_hand_aug_maps=ha_mms,
            seed=int(seed) + 1000 * TASK_TO_IDX[tid],
            dino_batch_size=dino_batch_size,
            apply_ortho_photo=True,
            enable_textures=enable_3d_textures,
            qpos_tol=qpos_tol,
        )
        replay_by_task[tid] = r_meta
        tot_f_all += int(r_meta["total_frames"])
        tot_3d_all += int(r_meta["real_3d_frames"])
        tot_fb_all += int(r_meta["fallback_tail_frames"])

    replay_3d_audit = {
        "palette_split": "train_3d",
        "apply_ortho_photo": True,
        "total_frames": tot_f_all,
        "real_3d_frames": tot_3d_all,
        "fallback_tail_frames": tot_fb_all,
        "real_3d_replay_frame_rate": round(float(tot_3d_all) / float(max(1, tot_f_all)), 6),
        "max_qpos_err_replayed": round(max(float(v["max_qpos_err_replayed"]) for v in replay_by_task.values()), 6),
        "max_qpos_err_all": round(max(float(v["max_qpos_err_all"]) for v in replay_by_task.values()), 6),
        "by_task": replay_by_task,
    }
    print(
        f"[p10a:3dbg_replay] ALL 4 TASKS DONE | real_3d_replay_frame_rate="
        f"{replay_3d_audit['real_3d_replay_frame_rate']*100:.2f}% ({tot_3d_all}/{tot_f_all}), "
        f"max_qpos_err_replayed={replay_3d_audit['max_qpos_err_replayed']:.6f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage C: Pack compact `val_clean.npz` + `shard_0.npz .. shard_{K-1}.npz`
    #          and unlink temp memmaps immediately after each shard!
    # -----------------------------------------------------------------------
    n_val = int(shard_plan["total_val_frames"])
    val_bc = np.empty((n_val, 256, tdim), dtype=np.float16)
    val_hc = np.empty((n_val, 256, tdim), dtype=np.float16)
    for ve in shard_plan["val_episodes"]:
        sh_i = int(ve["shard_idx"])
        ls0 = int(ve["shard_local_start"])
        vs0 = int(ve["val_local_start"])
        L = int(ve["length"])
        val_bc[vs0 : vs0 + L] = bc_mms[sh_i][ls0 : ls0 + L]
        val_hc[vs0 : vs0 + L] = hc_mms[sh_i][ls0 : ls0 + L]
    tmp_val = shards_dir / "val_clean.tmp.npz"
    np.savez(str(tmp_val), base_clean=val_bc, hand_clean=val_hc)
    tmp_val.replace(bank.val_clean_path)
    del val_bc, val_hc
    gc.collect()

    for k in range(K):
        tmp_sh = shards_dir / f"shard_{k}.tmp.npz"
        np.savez(
            str(tmp_sh),
            base_clean=np.asarray(bc_mms[k]),
            hand_clean=np.asarray(hc_mms[k]),
            base_aug=np.asarray(ba_mms[k]),
            hand_aug=np.asarray(ha_mms[k]),
            vjepa2_dense80=np.asarray(vj_mms[k]),
        )
        tmp_sh.replace(bank.shard_paths[k])
        # Close & unlink temp memmaps for shard k immediately to keep peak disk minimal!
        bc_mms[k] = hc_mms[k] = ba_mms[k] = ha_mms[k] = vj_mms[k] = None  # type: ignore[call-overload]
        for tp in (bc_paths[k], hc_paths[k], ba_paths[k], ha_paths[k], vj_paths[k]):
            tp.unlink(missing_ok=True)
        gc.collect()
        print(
            f"[p10a:shards] Packed shard_{k}.npz ({counts[k]} frames, "
            f"{bank.shard_paths[k].stat().st_size / 1e9:.2f} GB, host_rss={_get_host_rss_mib():.0f} MiB)",
            flush=True,
        )

    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    shard_ver = bank.verify_shards_exist_and_shapes()
    meta_doc = {
        "schema": "phase10a_sharded_bank_v1",
        "dataset_signature": meta_ds["dataset_signature"],
        "dinov2_weights_sha256": dino_bb.weights_sha256,
        "seed": int(seed),
        "num_shards": K,
        "total_frames": N_frames,
        "total_val_frames": n_val,
        "shard_frame_counts": counts,
        "shard_verification": shard_ver,
        "vjepa2_meta": vjepa2_meta_out,
        "replay_3d_audit": replay_3d_audit,
        "build_elapsed_s": round(time.perf_counter() - t_build0, 2),
    }
    meta_path.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
    return bank, vjepa2_meta_out, replay_3d_audit


# ---------------------------------------------------------------------------
# 4. Sharded 4-Task Dataset Builder (Global Norm + Exact 1:1:1:1 Intra-Shard Balance)
# ---------------------------------------------------------------------------

def build_spatial_4task_sharded_datasets(
    view_masks_list: Sequence[np.ndarray],  # [(N, 2), (N, 2)] shared across ALL 3 arms!
    proprio_16d: np.ndarray,
    goal_pos_3d: np.ndarray,
    frame_is_pickcube: np.ndarray,
    actions: np.ndarray,
    qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_tids: np.ndarray,
    train_ep_mask: np.ndarray,
    shard_plan: Dict[str, Any],
    chunk_size: int = 8,
) -> Dict[str, Any]:
    """Build per-shard intra-shard 2x View-Dropout training datasets + global normalization statistics.

    HARD GUARANTEES:
      - Global normalization (`p_mean/std`, `g_mean/std`, `a_q01/q99`) computed across ALL training frames.
      - `PushCube-v1`, `PullCube-v1`, `StackCube-v1`: `causal_goal_4d == [0, 0, 0, 0]` (`0.000%`!).
      - `PickCube-v1`: tightened proprio-only causal gate `(0.012, 0.032)`.
      - Every shard's `(local_fidx, local_pidx, local_nidx)` stays 100% strictly inside `[0, shard_len)`.
      - Exact `1:1:1:1` task balance globally AND within every shard (preserving StackCube contact weights!).
    """
    num_views = len(view_masks_list)
    assert num_views >= 1
    N = len(actions)
    K = int(shard_plan["num_shards"])
    causal_goal_4d = compute_causal_goal_feature_p6_np(proprio_16d, goal_pos_3d, frame_is_pickcube)

    # Hard-verify 0.000% non-PickCube goal coordinates!
    non_pick_mask = ~np.asarray(frame_is_pickcube, dtype=bool)
    if np.any(non_pick_mask):
        assert float(np.abs(causal_goal_4d[non_pick_mask]).max()) == 0.0, (
            "CRITICAL: Non-PickCube task leaked non-zero causal goal coords!"
        )

    # Purely causal StackCube contact/placement frame weights (ZERO privileged inputs!)
    raw_frame_weights = np.ones((N,), dtype=np.float64)
    sc_tid = TASK_TO_IDX["StackCube-v1"]
    sc_ep_idx = [ep for ep in range(len(ep_starts)) if int(ep_tids[ep]) == sc_tid]
    sc_weight_audit: Dict[str, Any] = {"zero_privileged_inputs": True, "stackcube_present": False}
    if sc_ep_idx:
        sc_props, sc_acts, sc_starts, sc_lens, sc_global_slices = [], [], [], [], []
        off = 0
        for ep in sc_ep_idx:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            sc_props.append(proprio_16d[s0 : s0 + L])
            sc_acts.append(actions[s0 : s0 + L])
            sc_starts.append(off)
            sc_lens.append(L)
            sc_global_slices.append((s0, L, off))
            off += L
        sc_w, sc_stats = compute_causal_stackcube_sample_weights(
            np.concatenate(sc_props, axis=0),
            np.concatenate(sc_acts, axis=0),
            np.asarray(sc_starts, dtype=np.int64),
            np.asarray(sc_lens, dtype=np.int64),
        )
        for s0, L, off_i in sc_global_slices:
            raw_frame_weights[s0 : s0 + L] = sc_w[off_i : off_i + L]
        sc_weight_audit = {"stackcube_present": True, **sc_stats}

    # Pass 1: Collect raw per-shard train records + validation records
    raw_shards: List[Dict[str, np.ndarray]] = []
    all_tr_p, all_tr_g, all_tr_c, all_tr_tid, all_tr_vm = [], [], [], [], []

    for sh_idx in range(K):
        sh_len = int(shard_plan["shard_frame_counts"][sh_idx])
        f_idxs, p_idxs, n_idxs, hnexts = [], [], [], []
        vms, ps, gs, tids, chs, ws = [], [], [], [], [], []
        for vi in range(num_views):
            vm_arr = view_masks_list[vi]
            for ep_row in shard_plan["shard_episodes"][sh_idx]:
                if not bool(ep_row["is_train"]):
                    continue
                g_s0 = int(ep_row["global_start"])
                l_s0 = int(ep_row["local_start"])
                L = int(ep_row["length"])
                tid = int(ep_row["tid"])
                for t in range(L):
                    g_idx = g_s0 + t
                    l_idx = l_s0 + t
                    l_prev = l_idx if t == 0 else (l_idx - 1)
                    l_next = (l_idx + 1) if (t + 1) < L else l_idx
                    hn = 1.0 if (t + 1) < L else 0.0

                    q_cur = qpos[g_idx, :7]
                    chunk = np.zeros((chunk_size, ACTION_DIM), dtype=np.float32)
                    for k_c in range(chunk_size):
                        a_k = actions[g_s0 + min(t + k_c, L - 1)]
                        chunk[k_c, :7] = a_k[:7] - q_cur
                        chunk[k_c, 7] = a_k[7]
                    f_idxs.append(l_idx)
                    p_idxs.append(l_prev)
                    n_idxs.append(l_next)
                    hnexts.append(hn)
                    vms.append(vm_arr[g_idx])
                    ps.append(proprio_16d[g_idx])
                    gs.append(causal_goal_4d[g_idx])
                    tids.append(tid)
                    chs.append(chunk)
                    ws.append(raw_frame_weights[g_idx])

        f_arr = np.asarray(f_idxs, dtype=np.int64)
        p_arr = np.asarray(p_idxs, dtype=np.int64)
        n_arr = np.asarray(n_idxs, dtype=np.int64)
        if len(f_arr) > 0:
            assert int(f_arr.min()) >= 0 and int(f_arr.max()) < sh_len
            assert int(p_arr.min()) >= 0 and int(p_arr.max()) < sh_len
            assert int(n_arr.min()) >= 0 and int(n_arr.max()) < sh_len

        vm_s = np.asarray(vms, dtype=np.float32)
        p_s = np.asarray(ps, dtype=np.float32)
        g_s = np.asarray(gs, dtype=np.float32)
        tid_s = np.asarray(tids, dtype=np.int64)
        c_s = np.asarray(chs, dtype=np.float32)
        w_raw_s = np.asarray(ws, dtype=np.float64)
        assert len(vm_s) == 0 or bool(np.all(vm_s.sum(axis=-1) >= 1.0))

        # Exact 1:1:1:1 task balance within shard sh_idx (preserving StackCube contact ratios!)
        w_s = np.zeros_like(w_raw_s, dtype=np.float64)
        present_t = sorted(set(tid_s.tolist()))
        if present_t:
            t_share = 1.0 / float(len(present_t))
            for ti in present_t:
                m = tid_s == ti
                s = float(w_raw_s[m].sum())
                assert s > 0.0
                w_s[m] = w_raw_s[m] * (t_share / s)

        raw_shards.append({
            "fidx": f_arr,
            "pidx": p_arr,
            "nidx": n_arr,
            "hnext": np.asarray(hnexts, dtype=np.float32),
            "vm": vm_s,
            "p": p_s,
            "g": g_s,
            "tid": tid_s,
            "chunk": c_s,
            "weights": w_s,
        })
        if len(f_arr) > 0:
            all_tr_p.append(p_s)
            all_tr_g.append(g_s)
            all_tr_c.append(c_s)
            all_tr_tid.append(tid_s)
            all_tr_vm.append(vm_s)

    # Collect validation records indexed into compact `val_clean.npz` (0 .. total_val_frames - 1)
    va_f, va_p_idx, va_vm_l, va_p_l, va_g_l, va_tid_l, va_c_l = [], [], [], [], [], [], []
    vm0 = view_masks_list[0]
    for ve in shard_plan["val_episodes"]:
        g_s0 = int(ve["global_start"])
        v_s0 = int(ve["val_local_start"])
        L = int(ve["length"])
        tid = int(ve["tid"])
        for t in range(L):
            g_idx = g_s0 + t
            v_idx = v_s0 + t
            v_prev = v_idx if t == 0 else (v_idx - 1)
            q_cur = qpos[g_idx, :7]
            chunk = np.zeros((chunk_size, ACTION_DIM), dtype=np.float32)
            for k_c in range(chunk_size):
                a_k = actions[g_s0 + min(t + k_c, L - 1)]
                chunk[k_c, :7] = a_k[:7] - q_cur
                chunk[k_c, 7] = a_k[7]
            va_f.append(v_idx)
            va_p_idx.append(v_prev)
            va_vm_l.append(vm0[g_idx])
            va_p_l.append(proprio_16d[g_idx])
            va_g_l.append(causal_goal_4d[g_idx])
            va_tid_l.append(tid)
            va_c_l.append(chunk)

    va_fidx = np.asarray(va_f, dtype=np.int64)
    va_pidx = np.asarray(va_p_idx, dtype=np.int64)
    va_vm = np.asarray(va_vm_l, dtype=np.float32)
    va_p = np.asarray(va_p_l, dtype=np.float32)
    va_g = np.asarray(va_g_l, dtype=np.float32)
    va_tid = np.asarray(va_tid_l, dtype=np.int64)
    va_c = np.asarray(va_c_l, dtype=np.float32)

    tr_p_all = np.concatenate(all_tr_p, axis=0)
    tr_g_all = np.concatenate(all_tr_g, axis=0)
    tr_c_all = np.concatenate(all_tr_c, axis=0)
    tr_tid_all = np.concatenate(all_tr_tid, axis=0)
    tr_vm_all = np.concatenate(all_tr_vm, axis=0)

    # Hard-assert Push/Pull/Stack goal == 0.000% in train & val!
    pick_tid = TASK_TO_IDX["PickCube-v1"]
    gate_audit_by_task: Dict[str, float] = {}
    for tid_name, tid_i in TASK_TO_IDX.items():
        m_tr = tr_tid_all == tid_i
        m_va = va_tid == tid_i
        rate = float(np.mean(tr_g_all[m_tr, 3] > 0.5)) if np.any(m_tr) else 0.0
        gate_audit_by_task[tid_name] = round(rate, 5)
        if tid_i != pick_tid:
            if np.any(m_tr):
                assert float(np.abs(tr_g_all[m_tr]).max()) == 0.0, f"CRITICAL: {tid_name} leaked train goal coords!"
            if np.any(m_va):
                assert float(np.abs(va_g[m_va]).max()) == 0.0, f"CRITICAL: {tid_name} leaked val goal coords!"

    # Global normalization constants (100% consistent across all shards!)
    p_mean = tr_p_all.mean(axis=0).astype(np.float32)
    p_std = np.maximum(tr_p_all.std(axis=0), 1e-4).astype(np.float32)

    g_mean = np.zeros(GOAL_DIM, dtype=np.float32)
    g_std = np.ones(GOAL_DIM, dtype=np.float32)
    act_m = tr_g_all[:, 3] > 0.5
    if np.any(act_m):
        g_std[:3] = np.maximum(tr_g_all[act_m, :3].std(axis=0).astype(np.float32), 1e-3)

    flat_c = tr_c_all.reshape(-1, ACTION_DIM)
    a_q01 = np.percentile(flat_c, 1.0, axis=0).astype(np.float32)
    a_q99 = np.percentile(flat_c, 99.0, axis=0).astype(np.float32)
    a_q01[7], a_q99[7] = -1.0, 1.0
    a_q99 = a_q01 + np.maximum(a_q99 - a_q01, 1e-3)

    # Apply global normalization to each shard & val
    shard_datasets: List[Dict[str, np.ndarray]] = []
    global_task_mass: Dict[int, float] = {ti: 0.0 for ti in TASK_TO_IDX.values()}
    total_tr_samples = int(len(tr_tid_all))
    for sh_d in raw_shards:
        p_norm = ((sh_d["p"] - p_mean) / p_std).astype(np.float32) if len(sh_d["fidx"]) > 0 else np.zeros((0, PROPRIO_DIM), dtype=np.float32)
        g_norm = ((sh_d["g"] - g_mean) / g_std).astype(np.float32) if len(sh_d["fidx"]) > 0 else np.zeros((0, GOAL_DIM), dtype=np.float32)
        for tid_name, tid_i in TASK_TO_IDX.items():
            if tid_i != pick_tid and np.any(sh_d["tid"] == tid_i):
                assert float(np.abs(g_norm[sh_d["tid"] == tid_i]).max()) == 0.0
        n_sh = len(sh_d["fidx"])
        for ti in TASK_TO_IDX.values():
            m = sh_d["tid"] == ti
            if np.any(m):
                global_task_mass[ti] += float(sh_d["weights"][m].sum()) * (float(n_sh) / float(max(1, total_tr_samples)))
        shard_datasets.append({
            "tr_fidx": sh_d["fidx"],
            "tr_pidx": sh_d["pidx"],
            "tr_nidx": sh_d["nidx"],
            "tr_hnext": sh_d["hnext"],
            "tr_vm": sh_d["vm"],
            "tr_p_norm": p_norm,
            "tr_g_norm": g_norm,
            "tr_tid": sh_d["tid"],
            "tr_chunk": sh_d["chunk"],
            "tr_weights": sh_d["weights"],
        })

    va_p_norm = ((va_p - p_mean) / p_std).astype(np.float32)
    va_g_norm = ((va_g - g_mean) / g_std).astype(np.float32)
    for tid_name, tid_i in TASK_TO_IDX.items():
        if tid_i != pick_tid and np.any(va_tid == tid_i):
            assert float(np.abs(va_g_norm[va_tid == tid_i]).max()) == 0.0

    task_mass_share = {
        FOUR_TASKS[ti]: round(global_task_mass[ti], 6)
        for ti in sorted(global_task_mass.keys())
        if global_task_mass[ti] > 0.0
    }

    return {
        "num_shards": K,
        "shards": shard_datasets,
        "va_fidx": va_fidx,
        "va_pidx": va_pidx,
        "va_vm": va_vm,
        "va_p_norm": va_p_norm,
        "va_g_norm": va_g_norm,
        "va_tid": va_tid,
        "va_chunk": va_c,
        "z_mean": np.zeros((1,), dtype=np.float32),
        "z_std": np.ones((1,), dtype=np.float32),
        "p_mean": p_mean,
        "p_std": p_std,
        "g_mean": g_mean,
        "g_std": g_std,
        "a_q01": a_q01,
        "a_q99": a_q99,
        "chunk_size": int(chunk_size),
        "num_train_views_concatenated": int(num_views),
        "num_train_samples_per_epoch": total_tr_samples,
        "frac_train_view_dropped": round(float((tr_vm_all.sum(axis=-1) < 1.5).mean()), 4),
        "task_sampling_mass_share": task_mass_share,
        "stackcube_causal_weight_audit": sc_weight_audit,
        "train_gate_active_rate_by_task": gate_audit_by_task,
        "push_pull_stack_zero_goal_hard_asserted": True,
    }


# ---------------------------------------------------------------------------
# 5. Shard-Sequential GPU-Local Super-Batching Trainer (Peak VRAM < 14 GiB!)
# ---------------------------------------------------------------------------

def train_spatial_4task_flow_v10_sharded(
    sdata: Dict[str, Any],
    bank: Phase10AShardedBank,
    pol: SpatialCrossAttnFlowPolicyV9,
    epochs: int,
    batch_size: int,
    lr: float,
    ode_steps: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    tag: str,
    *,
    use_aug: bool = False,
    ema_decay: float = 0.995,
    lambda_cali_idm: float = 0.15,
    lambda_invar: float = 0.25,
    lambda_vjepa2: float = 0.0,
    vjepa2_clean_weight: float = 0.50,
    vjepa2_aug_weight: float = 0.50,
    vjepa2_motion_weight: float = 0.50,
    goal_noise_std: float = 0.04,
    ode_solver: str = "rk2",
) -> Tuple[SpatialCrossAttnFlowPolicyV9, Dict[str, Any]]:
    """Train Phase 10A 4-task Motion-Spatial Flow policy via Shard-Sequential GPU-Local Super-Batching.

    Each epoch:
      1. Shuffles shard order (`0 .. num_shards - 1`).
      2. Loads ONE shard sequentially into GPU VRAM (`~1.5-3.8 GB`).
      3. Runs ALL shuffled weighted intra-shard mini-batches 100% GPU-locally (ZERO per-batch PCIe/disk seeks!).
      4. Deletes shard GPU tensors before loading the next shard (`Peak Host RAM < 12 GiB`, `Peak VRAM < 14 GiB`!).
    """
    set_all_seeds(seed)
    cs = int(sdata["chunk_size"])
    K = int(sdata["num_shards"])
    q01_f = np.tile(sdata["a_q01"], cs).astype(np.float32)
    q99_f = np.tile(sdata["a_q99"], cs).astype(np.float32)
    q01_t = torch.from_numpy(q01_f).to(device).unsqueeze(0)
    q99_t = torch.from_numpy(q99_f).to(device).unsqueeze(0)

    # Pre-normalize chunk targets per shard (tiny float32 tensors on CPU, staged per shard onto GPU!)
    shard_meta_cpu: List[Dict[str, torch.Tensor]] = []
    for k in range(K):
        sh_d = sdata["shards"][k]
        n_sh = len(sh_d["tr_fidx"])
        if n_sh == 0:
            shard_meta_cpu.append({})
            continue
        y_flat = torch.from_numpy(sh_d["tr_chunk"].reshape(n_sh, -1)).to(device)
        y_n = norm_q01_q99_torch(y_flat, q01_t, q99_t).cpu().view(n_sh, cs, ACTION_DIM)
        del y_flat
        shard_meta_cpu.append({
            "fidx": torch.from_numpy(sh_d["tr_fidx"]).long(),
            "pidx": torch.from_numpy(sh_d["tr_pidx"]).long(),
            "nidx": torch.from_numpy(sh_d["tr_nidx"]).long(),
            "hnext": torch.from_numpy(sh_d["tr_hnext"]).float(),
            "vm": torch.from_numpy(sh_d["tr_vm"]).float(),
            "p_norm": torch.from_numpy(sh_d["tr_p_norm"]).float(),
            "g_norm": torch.from_numpy(sh_d["tr_g_norm"]).float(),
            "tid": torch.from_numpy(sh_d["tr_tid"]).long(),
            "y_n": y_n.float(),
            "weights": torch.from_numpy(sh_d["tr_weights"]).double(),
        })

    n_va = len(sdata["va_fidx"])
    va_y_flat = torch.from_numpy(sdata["va_chunk"].reshape(n_va, -1)).to(device)
    va_y_n = norm_q01_q99_torch(va_y_flat, q01_t, q99_t).cpu().view(n_va, cs, ACTION_DIM)
    del va_y_flat
    va_meta_cpu = {
        "fidx": torch.from_numpy(sdata["va_fidx"]).long(),
        "pidx": torch.from_numpy(sdata["va_pidx"]).long(),
        "vm": torch.from_numpy(sdata["va_vm"]).float(),
        "p_norm": torch.from_numpy(sdata["va_p_norm"]).float(),
        "g_norm": torch.from_numpy(sdata["va_g_norm"]).float(),
        "tid": torch.from_numpy(sdata["va_tid"]).long(),
        "y_n": va_y_n.float(),
    }

    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    warmup_ep = min(5, max(1, epochs // 20))

    def _lr_lambda(ep_idx: int) -> float:
        e = ep_idx + 1
        if e <= warmup_ep:
            return float(e) / float(warmup_ep)
        prog = float(e - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema_pol = copy.deepcopy(pol).to(device)
    ema_pol.eval()
    for p in ema_pol.parameters():
        p.requires_grad_(False)

    amp_ok = device.type == "cuda"
    vj_avail = bool(lambda_vjepa2 > 0.0 and pol.vjepa2_spatial_distill_head is not None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    @torch.no_grad()
    def _eval_val_ode_l1(model_eval: SpatialCrossAttnFlowPolicyV9, val_gpu: Dict[str, torch.Tensor]) -> float:
        model_eval.eval()
        errs: List[float] = []
        gv = torch.Generator(device=device).manual_seed(seed + 777)
        val_bs = min(256, max(1, n_va))
        bc_v = val_gpu["base_clean"]
        hc_v = val_gpu["hand_clean"]
        for i0 in range(0, n_va, val_bs):
            i1 = min(n_va, i0 + val_bs)
            fi = va_meta_cpu["fidx"][i0:i1].to(device)
            pi = va_meta_cpu["pidx"][i0:i1].to(device)
            bt = bc_v.index_select(0, fi)
            ht = hc_v.index_select(0, fi)
            dbt = bt.float() - bc_v.index_select(0, pi).float()
            dht = ht.float() - hc_v.index_select(0, pi).float()
            vmb = va_meta_cpu["vm"][i0:i1].to(device)
            pb = va_meta_cpu["p_norm"][i0:i1].to(device)
            gb = va_meta_cpu["g_norm"][i0:i1].to(device)
            tb = va_meta_cpu["tid"][i0:i1].to(device)
            y1 = va_meta_cpu["y_n"][i0:i1].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                yp = model_eval.sample_chunks(
                    bt, ht, pb, gb,
                    delta_base_tokens=dbt, delta_hand_tokens=dht,
                    task_ids=tb, view_mask=vmb,
                    ode_steps=ode_steps, ode_solver=ode_solver, generator=gv,
                )
            errs.append(float((yp.float() - y1.float()).abs().mean().item()))
        return float(np.mean(errs))

    t0 = time.perf_counter()
    best_l1 = float("inf")
    best_source = "ema"
    best_epoch = 0
    best_inf_sd: Optional[Dict[str, torch.Tensor]] = None
    last_flow_mse = 0.0
    last_cali_mse = 0.0
    last_invar = 0.0
    last_vjepa2 = 0.0
    last_vj_clean = 0.0
    last_vj_aug = 0.0
    global_step = 0
    ep_order_gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    samp_gen = torch.Generator(device=device).manual_seed(seed + 41)
    pert_gen = torch.Generator(device=device).manual_seed(seed + 909)
    ep_times: List[float] = []

    for ep in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        pol.train()
        ls_flow, ls_cali, ls_invar, ls_vj, ls_vj_c, ls_vj_a = [], [], [], [], [], []
        shard_order = torch.randperm(K, generator=ep_order_gen).tolist()

        for sh_idx in shard_order:
            meta_cpu = shard_meta_cpu[sh_idx]
            if not meta_cpu:
                continue
            n_sh = int(len(meta_cpu["fidx"]))
            eff_bs = min(int(batch_size), max(1, n_sh))

            # Load ONE shard sequentially into GPU VRAM (ZERO per-batch PCIe/disk random seeks!)
            sh_gpu = bank.load_shard_to_device(
                sh_idx, device, load_aug=use_aug, load_vjepa2=vj_avail,
            )
            meta_gpu = {mk: mv.to(device) for mk, mv in meta_cpu.items()}
            try:
                # 100% GPU-local weighted sampling within shard (preserves 1:1:1:1 + StackCube contact weights)
                w_gpu = meta_gpu["weights"].float().clamp(min=1e-12)
                sampled_rows = torch.multinomial(w_gpu, num_samples=n_sh, replacement=True, generator=samp_gen)
                n_full_batches = n_sh // eff_bs
                n_iters = max(1, n_full_batches)

                bc_sh = sh_gpu["base_clean"]
                hc_sh = sh_gpu["hand_clean"]
                ba_sh = sh_gpu.get("base_aug")
                ha_sh = sh_gpu.get("hand_aug")
                vj_sh = sh_gpu.get("vjepa2_dense80")

                for bi in range(n_iters):
                    b0 = bi * eff_bs
                    b1 = min(n_sh, b0 + eff_bs)
                    row_idx = sampled_rows[b0:b1]
                    fi = meta_gpu["fidx"].index_select(0, row_idx)
                    pi = meta_gpu["pidx"].index_select(0, row_idx)
                    ni = meta_gpu["nidx"].index_select(0, row_idx)
                    hnext = meta_gpu["hnext"].index_select(0, row_idx)
                    vmb = meta_gpu["vm"].index_select(0, row_idx)
                    pb = meta_gpu["p_norm"].index_select(0, row_idx)
                    gb = meta_gpu["g_norm"].index_select(0, row_idx)
                    tb = meta_gpu["tid"].index_select(0, row_idx)
                    y1 = meta_gpu["y_n"].index_select(0, row_idx)
                    B = int(y1.shape[0])

                    # PickCube-only mild goal noise (strictly zero on Push/Pull/Stack!)
                    if goal_noise_std > 0.0:
                        act_m = (gb[:, 3:4] > 0.5).float()
                        gb = gb + torch.cat(
                            [torch.randn_like(gb[:, :3]) * float(goal_noise_std) * act_m, torch.zeros_like(act_m)],
                            dim=-1,
                        )

                    # 100% GPU-local clean patch gathers
                    bt_clean = bc_sh.index_select(0, fi)
                    ht_clean = hc_sh.index_select(0, fi)
                    dbt_clean = bt_clean.float() - bc_sh.index_select(0, pi).float()
                    dht_clean = ht_clean.float() - hc_sh.index_select(0, pi).float()

                    use_aug_mask: Optional[torch.Tensor] = None
                    bt_aug_pert: Optional[torch.Tensor] = None
                    ht_aug_pert: Optional[torch.Tensor] = None
                    bt_aug_raw: Optional[torch.Tensor] = None
                    ht_aug_raw: Optional[torch.Tensor] = None
                    dbt_aug: Optional[torch.Tensor] = None
                    dht_aug: Optional[torch.Tensor] = None

                    if use_aug:
                        assert ba_sh is not None and ha_sh is not None
                        use_aug_mask = torch.rand((B,), device=device, generator=pert_gen) < 0.50
                        bt_aug_raw = ba_sh.index_select(0, fi)
                        ht_aug_raw = ha_sh.index_select(0, fi)
                        dbt_aug = bt_aug_raw.float() - ba_sh.index_select(0, pi).float()
                        dht_aug = ht_aug_raw.float() - ha_sh.index_select(0, pi).float()
                        bt_aug_pert, ht_aug_pert = perturb_static_background_tokens(
                            bt_aug_raw, ht_aug_raw, dbt_aug, dht_aug, rng_or_generator=pert_gen,
                        )

                    y0 = torch.randn_like(y1)
                    t_flow = torch.rand((B,), device=device)
                    yt = (1.0 - t_flow.view(-1, 1, 1)) * y0 + t_flow.view(-1, 1, 1) * y1

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                        loss_invar = torch.tensor(0.0, device=device, dtype=torch.float32)
                        loss_cali = torch.tensor(0.0, device=device, dtype=torch.float32)
                        loss_vj = torch.tensor(0.0, device=device, dtype=torch.float32)
                        vj_parts = {"clean_total": 0.0, "aug_total": 0.0}

                        valid_idx = torch.nonzero(hnext > 0.5, as_tuple=False).squeeze(-1)
                        has_valid_next = int(valid_idx.numel()) > 0
                        need_cali = bool(lambda_cali_idm > 0.0 and pol.cali_idm_head is not None)

                        if vj_avail and use_aug:
                            # Arm 2: Encode BOTH clean view & augmented 3D-BG+Photo view ONCE (shared across Flow, Invar, CALI, & Dual-View V-JEPA 2-AC!)
                            assert bt_aug_pert is not None and ht_aug_pert is not None and dbt_aug is not None and dht_aug is not None
                            assert use_aug_mask is not None and vj_sh is not None
                            sp_clean_t = pol.encode_spatial_features(
                                bt_clean, ht_clean, delta_base_tokens=dbt_clean, delta_hand_tokens=dht_clean, view_mask=vmb,
                            )
                            sp_aug_t = pol.encode_spatial_features(
                                bt_aug_pert, ht_aug_pert, delta_base_tokens=dbt_aug, delta_hand_tokens=dht_aug, view_mask=vmb,
                            )
                            sp_flow_t = _select_mixed_spatial_features(sp_clean_t, sp_aug_t, use_aug_mask)
                            ctx_t = _build_context_from_spatial(pol, sp_flow_t, pb, gb, task_ids=tb)
                            vp = pol.predict_velocity_from_context(yt, t_flow, ctx_t)
                            loss_flow = (vp.float() - (y1 - y0).float()).pow(2).mean()

                            # Cross-View CALI Invariance on full batch (aug -> clean.detach)
                            if lambda_invar > 0.0:
                                loss_invar = (
                                    1.0 - F.cosine_similarity(
                                        sp_aug_t["h_spatial"].float(),
                                        sp_clean_t["h_spatial"].detach().float(),
                                        dim=-1, eps=1e-6,
                                    )
                                ).mean()

                            # Encode t+1 on BOTH clean and aug for valid_idx (used by BOTH CALI IDM & Dual-View V-JEPA 2-AC motion distill!)
                            stu_clean_next_b: Optional[torch.Tensor] = None
                            stu_aug_next_b: Optional[torch.Tensor] = None
                            s2_next: Optional[torch.Tensor] = None
                            if has_valid_next:
                                vmb_v = vmb.index_select(0, valid_idx)
                                ni_v = ni.index_select(0, valid_idx)

                                bt_nc = bc_sh.index_select(0, ni_v)
                                ht_nc = hc_sh.index_select(0, ni_v)
                                dbt_nc = bt_nc.float() - bt_clean.index_select(0, valid_idx).float()
                                dht_nc = ht_nc.float() - ht_clean.index_select(0, valid_idx).float()
                                sp_clean_nv = pol.encode_spatial_features(
                                    bt_nc, ht_nc, delta_base_tokens=dbt_nc, delta_hand_tokens=dht_nc, view_mask=vmb_v,
                                )

                                assert ba_sh is not None and ha_sh is not None and bt_aug_raw is not None and ht_aug_raw is not None
                                bt_na = ba_sh.index_select(0, ni_v)
                                ht_na = ha_sh.index_select(0, ni_v)
                                dbt_na = bt_na.float() - bt_aug_raw.index_select(0, valid_idx).float()
                                dht_na = ht_na.float() - ht_aug_raw.index_select(0, valid_idx).float()
                                sp_aug_nv = pol.encode_spatial_features(
                                    bt_na, ht_na, delta_base_tokens=dbt_na, delta_hand_tokens=dht_na, view_mask=vmb_v,
                                )

                                if need_cali:
                                    m_v = use_aug_mask.index_select(0, valid_idx).view(-1, 1)
                                    h_next_v = torch.where(m_v, sp_aug_nv["h_spatial"], sp_clean_nv["h_spatial"])
                                    h_cur_v = sp_flow_t["h_spatial"].index_select(0, valid_idx)
                                    cali_pred = pol.predict_cali_idm(h_cur_v, h_next_v)
                                    act_tgt = y1.index_select(0, valid_idx)[:, 0, :].float()
                                    loss_cali = (cali_pred.float() - act_tgt).pow(2).mean()

                                stu_clean_next_b = sp_clean_t["spatial_kv"].detach().clone()
                                stu_clean_next_b[valid_idx] = sp_clean_nv["spatial_kv"].to(dtype=stu_clean_next_b.dtype)
                                stu_aug_next_b = sp_aug_t["spatial_kv"].detach().clone()
                                stu_aug_next_b[valid_idx] = sp_aug_nv["spatial_kv"].to(dtype=stu_aug_next_b.dtype)
                                s2_next = vj_sh.index_select(0, ni)

                            s2_t = vj_sh.index_select(0, fi)
                            loss_vj, vj_parts = compute_augmented_view_consistent_vjepa2_distill_loss(
                                pol,
                                sp_clean_t["spatial_kv"],
                                sp_aug_t["spatial_kv"],
                                s2_t,
                                vmb,
                                student_kv_clean_next=stu_clean_next_b,
                                student_kv_aug_next=stu_aug_next_b,
                                teacher_tok_next=s2_next,
                                has_next=hnext,
                                clean_weight=vjepa2_clean_weight,
                                aug_weight=vjepa2_aug_weight,
                                motion_weight=vjepa2_motion_weight,
                            )
                        else:
                            # Arm 0 (Zero-Aug) or Arm 1 (Real 3D BG-Rand + Ortho-Photo + CALI Invar, no V-JEPA 2-AC)
                            if use_aug:
                                assert bt_aug_pert is not None and ht_aug_pert is not None and dbt_aug is not None and dht_aug is not None
                                assert bt_aug_raw is not None and ht_aug_raw is not None and use_aug_mask is not None
                                m3 = use_aug_mask.view(B, 1, 1)
                                bt_in = torch.where(m3, bt_aug_pert, bt_clean)
                                ht_in = torch.where(m3, ht_aug_pert, ht_clean)
                                bt_src = torch.where(m3, bt_aug_raw, bt_clean)
                                ht_src = torch.where(m3, ht_aug_raw, ht_clean)
                                dbt_in = torch.where(m3, dbt_aug, dbt_clean)
                                dht_in = torch.where(m3, dht_aug, dht_clean)
                            else:
                                bt_in, ht_in = bt_clean, ht_clean
                                bt_src, ht_src = bt_clean, ht_clean
                                dbt_in, dht_in = dbt_clean, dht_clean

                            ctx_t = pol.encode_visual_context(
                                bt_in, ht_in, pb, gb,
                                delta_base_tokens=dbt_in, delta_hand_tokens=dht_in,
                                task_ids=tb, view_mask=vmb,
                            )
                            vp = pol.predict_velocity_from_context(yt, t_flow, ctx_t)
                            loss_flow = (vp.float() - (y1 - y0).float()).pow(2).mean()

                            if use_aug and lambda_invar > 0.0 and use_aug_mask is not None and bool(use_aug_mask.any().item()):
                                p_idx = torch.nonzero(use_aug_mask, as_tuple=False).squeeze(-1)
                                with torch.no_grad():
                                    sp_c = pol.encode_spatial_features(
                                        bt_clean.index_select(0, p_idx),
                                        ht_clean.index_select(0, p_idx),
                                        delta_base_tokens=dbt_clean.index_select(0, p_idx),
                                        delta_hand_tokens=dht_clean.index_select(0, p_idx),
                                        view_mask=vmb.index_select(0, p_idx),
                                    )
                                loss_invar = (
                                    1.0 - F.cosine_similarity(
                                        ctx_t["h_spatial"].index_select(0, p_idx).float(),
                                        sp_c["h_spatial"].detach().float(),
                                        dim=-1, eps=1e-6,
                                    )
                                ).mean()

                            if need_cali and has_valid_next:
                                bt_n = bc_sh.index_select(0, ni)
                                ht_n = hc_sh.index_select(0, ni)
                                if use_aug and use_aug_mask is not None and ba_sh is not None and ha_sh is not None:
                                    m3 = use_aug_mask.view(B, 1, 1)
                                    bt_n = torch.where(m3, ba_sh.index_select(0, ni), bt_n)
                                    ht_n = torch.where(m3, ha_sh.index_select(0, ni), ht_n)
                                bt_nv = bt_n.index_select(0, valid_idx)
                                ht_nv = ht_n.index_select(0, valid_idx)
                                dbt_nv = bt_nv.float() - bt_src.index_select(0, valid_idx).float()
                                dht_nv = ht_nv.float() - ht_src.index_select(0, valid_idx).float()
                                sp_next = pol.encode_spatial_features(
                                    bt_nv, ht_nv,
                                    delta_base_tokens=dbt_nv, delta_hand_tokens=dht_nv,
                                    view_mask=vmb.index_select(0, valid_idx),
                                )
                                cali_pred = pol.predict_cali_idm(
                                    ctx_t["h_spatial"].index_select(0, valid_idx),
                                    sp_next["h_spatial"],
                                )
                                act_tgt = y1.index_select(0, valid_idx)[:, 0, :].float()
                                loss_cali = (cali_pred.float() - act_tgt).pow(2).mean()

                        loss = (
                            loss_flow
                            + float(lambda_cali_idm) * loss_cali
                            + float(lambda_invar if use_aug else 0.0) * loss_invar
                            + float(lambda_vjepa2 if vj_avail else 0.0) * loss_vj
                        )

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                    opt.step()

                    global_step += 1
                    eff_decay = min(float(ema_decay), float(1 + global_step) / float(10 + global_step))
                    _update_ema(ema_pol, pol, eff_decay)
                    ls_flow.append(float(loss_flow.item()))
                    ls_cali.append(float(loss_cali.item()))
                    ls_invar.append(float(loss_invar.item()))
                    ls_vj.append(float(loss_vj.item()))
                    ls_vj_c.append(float(vj_parts["clean_total"]))
                    ls_vj_a.append(float(vj_parts["aug_total"]))
            finally:
                # Immediately delete shard GPU tensors BEFORE loading the next shard!
                del meta_gpu
                bank.release_shard(sh_gpu, device=device)

        sched.step()
        ep_times.append(time.perf_counter() - t_ep0)
        last_flow_mse = float(np.mean(ls_flow))
        last_cali_mse = float(np.mean(ls_cali))
        last_invar = float(np.mean(ls_invar))
        last_vjepa2 = float(np.mean(ls_vj))
        last_vj_clean = float(np.mean(ls_vj_c))
        last_vj_aug = float(np.mean(ls_vj_a))

        check_ep = (
            ep in (1, max(1, epochs // 2), epochs)
            or (ep % 10 == 0)
            or (ep >= max(1, epochs - 20) and ep % 5 == 0)
        )
        if check_ep:
            val_gpu = bank.load_val_clean_to_device(device)
            try:
                vl1_ema = _eval_val_ode_l1(ema_pol, val_gpu)
                vl1_on = _eval_val_ode_l1(pol, val_gpu)
            finally:
                bank.release_shard(val_gpu, device=device)
            if vl1_ema <= vl1_on:
                vl1, cand_src, cand_mod = vl1_ema, "ema", ema_pol
            else:
                vl1, cand_src, cand_mod = vl1_on, "online", pol
            if vl1 < best_l1:
                best_l1 = vl1
                best_source = cand_src
                best_epoch = ep
                best_inf_sd = cand_mod.inference_state_dict()
            if ep == 1 or (ep % 10 == 0) or ep == epochs:
                vram_pk = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
                print(
                    f"[{tag}] ep={ep:03d}/{epochs} ({ep_times[-1]:.1f}s/ep) flow={last_flow_mse:.5f} "
                    f"cali={last_cali_mse:.5f} inv={last_invar:.4f} vj2={last_vjepa2:.4f} "
                    f"(c={last_vj_clean:.3f}/a={last_vj_aug:.3f}) val_ode_l1={vl1:.4f} "
                    f"best={best_l1:.4f}@{best_epoch}({best_source}) vram_pk={vram_pk:.0f}MiB "
                    f"rss={_get_host_rss_mib():.0f}MiB",
                    flush=True,
                )

    assert best_inf_sd is not None
    assert not any(is_p9a_training_only_key(k) for k in best_inf_sd.keys()), (
        "CRITICAL: Leaked training-only key into Phase 10A inference checkpoint!"
    )

    inf_pol = SpatialCrossAttnFlowPolicyV9(
        token_dim=pol.token_dim,
        num_keypoints=pol.num_keypoints,
        num_motion_keypoints=pol.num_motion_keypoints,
        d_model=pol.d_model,
        num_heads=pol.num_heads,
        num_blocks=pol.num_blocks,
        ffn_dim=pol.ffn_dim,
        embed_dim=pol.embed_dim,
        proprio_dim=pol.proprio_dim,
        goal_dim=pol.goal_dim,
        num_tasks=pol.num_tasks,
        task_emb_dim=pol.task_emb_dim,
        chunk_size=pol.chunk_size,
        action_dim=pol.action_dim,
        dropout=0.10,
        use_cali_idm=False,
        use_vjepa2_distill=False,
    ).to(device)
    inf_pol.load_state_dict(best_inf_sd, strict=True)
    inf_pol.eval()

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    safetensors_save(best_inf_sd, str(tmp))
    tmp.replace(ckpt_path)

    peak_vram_mib = round((torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)), 1) if device.type == "cuda" else 0.0
    print(
        f"[{tag}] Trained {epochs}ep ({np.mean(ep_times):.1f}s/ep) | best_val_ode_l1={best_l1:.4f}@{best_epoch}({best_source}) | "
        f"inf_params={inf_pol.inference_param_count():,} | peak_vram={peak_vram_mib:.0f}MiB ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return inf_pol, {
        "inference_policy_params": int(inf_pol.inference_param_count()),
        "saved_tensor_count": int(len(best_inf_sd)),
        "training_only_heads_stripped": True,
        "sharded_super_batching": True,
        "num_shards": K,
        "use_aug": bool(use_aug),
        "lambda_cali_idm": float(lambda_cali_idm),
        "lambda_invar": float(lambda_invar if use_aug else 0.0),
        "lambda_vjepa2": float(lambda_vjepa2 if vj_avail else 0.0),
        "vjepa2_clean_weight": float(vjepa2_clean_weight if vj_avail else 0.0),
        "vjepa2_aug_weight": float(vjepa2_aug_weight if vj_avail else 0.0),
        "vjepa2_motion_weight": float(vjepa2_motion_weight if vj_avail else 0.0),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "chunk_size": cs,
        "ode_steps": int(ode_steps),
        "ode_solver": ode_solver,
        "ema_decay": float(ema_decay),
        "best_ckpt_source": best_source,
        "best_ckpt_epoch": int(best_epoch),
        "num_train_views_concatenated": int(sdata["num_train_views_concatenated"]),
        "num_train_samples_per_epoch": int(sdata["num_train_samples_per_epoch"]),
        "frac_train_view_dropped": float(sdata["frac_train_view_dropped"]),
        "task_sampling_mass_share": sdata["task_sampling_mass_share"],
        "final_train_flow_mse": round(last_flow_mse, 6),
        "final_train_cali_idm_mse": round(last_cali_mse, 6),
        "final_train_invar_loss": round(last_invar, 6),
        "final_train_vjepa2_distill_loss": round(last_vjepa2, 6),
        "final_train_vjepa2_clean_loss": round(last_vj_clean, 6),
        "final_train_vjepa2_aug_loss": round(last_vj_aug, 6),
        "best_val_ode_l1": round(best_l1, 6),
        "mean_sec_per_epoch": round(float(np.mean(ep_times)), 2),
        "peak_gpu_alloc_mib": peak_vram_mib,
        "peak_host_rss_mib": _get_host_rss_mib(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


# ---------------------------------------------------------------------------
# 6. Stride-1 Aligned Evaluator (Supports Clean, Visual OOD, Occ, Legacy 2D BG-Swap, & Real 3D Unseen BG-Swap!)
# ---------------------------------------------------------------------------

def _apply_eval_perturbation_p10a(
    rgb_uint8: np.ndarray,
    domain: str,
    ep_seed: int,
    step_idx: int,
    camera: str,
) -> np.ndarray:
    if domain == "real_3d_bg_swap":
        # Real 3D SAPIEN background materials/lighting already rendered natively -> ZERO 2D overlay!
        return rgb_uint8
    if domain == "bg_swap_stress":
        return apply_bg_swap_perturbation(rgb_uint8, bg_seed=int(ep_seed))
    return apply_domain_perturbation(rgb_uint8, domain=domain, ep_seed=ep_seed, step_idx=step_idx, camera=camera)


@torch.no_grad()
def evaluate_spatial_4task_domain_p10a(
    arm_name: str,
    task_id: str,
    domain: str,
    wrapper: Any,
    dino_bb: Any,
    pol: SpatialCrossAttnFlowPolicyV9,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    use_ema: bool,
    k_ema: float,
    k_grip: float,
    grip_window: int,
    device: torch.device,
    ode_solver: str = "rk2",
    enable_3d_textures: bool = True,
) -> Dict[str, Any]:
    """Closed-loop blind 4-task evaluator with exact `stride = 1` `Delta_phi`, pure-model GPU timing,
    AND native Real 3D Unseen BG-Swap (`domain="real_3d_bg_swap"`, `palette_split="eval_unseen_3d"`).
    """
    pol.eval()
    assert pol.cali_idm_head is None and pol.vjepa2_spatial_distill_head is None and pol.vjepa2_motion_distill_head is None, (
        "All training-only heads must be stripped during inference evaluation!"
    )
    is_pickcube = (task_id == "PickCube-v1")
    is_real_3d_bg = (domain == "real_3d_bg_swap")
    tid_idx = TASK_TO_IDX[task_id]
    task_id_t = torch.full((1,), tid_idx, device=device, dtype=torch.long)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
    amp_ok = device.type == "cuda"

    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=pol.chunk_size,
        action_dim=ACTION_DIM,
        act_low=wrapper.act_low,
        act_high=wrapper.act_high,
        k_ema=k_ema,
        k_grip=k_grip,
        grip_window=grip_window,
        use_ema=use_ema,
    )

    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    observed_delta_strides: List[int] = []
    non_pickcube_nonzero_goal_count = 0
    real_3d_tex_applied_eps = 0

    bg_snap = capture_ms3_bg_snapshot(wrapper.env) if is_real_3d_bg else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for ep_seed in test_seeds:
            st = wrapper.reset(seed=ep_seed)
            if is_real_3d_bg:
                # Deterministic unseen 3D scene keyed strictly by ep_seed -> 100% paired across ALL 3 arms!
                bg_rng = np.random.default_rng(1000000 + int(ep_seed))
                r_meta = randomize_ms3_bg_materials(
                    wrapper.env,
                    bg_rng,
                    palette_split="eval_unseen_3d",
                    enable_textures=enable_3d_textures,
                    base_snapshot=bg_snap,
                )
                if r_meta.get("texture_applied"):
                    real_3d_tex_applied_eps += 1
                st = refresh_wrapper_obs_after_bg_change(wrapper)

            funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
            gen = torch.Generator(device=device).manual_seed(1010000 + tid_idx * 10000 + ep_seed)
            buf.reset()

            prev_step_base_rgb: Optional[np.ndarray] = None
            prev_step_hand_rgb: Optional[np.ndarray] = None
            prev_rgb_step: int = -1
            prev_encoded_base_p: Optional[torch.Tensor] = None
            prev_encoded_hand_p: Optional[torch.Tensor] = None
            prev_encoded_step: int = -1
            steps_taken = 0

            for step in range(max_macro_steps):
                # Strictly apply any CPU domain perturbation BEFORE pure-model GPU timer t0!
                b_rgb = _apply_eval_perturbation_p10a(st["base_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="base_camera")
                h_rgb = _apply_eval_perturbation_p10a(st["hand_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="hand_camera")

                need_replan = (step % replan_every == 0)
                if need_replan:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()

                    bt_img = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
                    ht_img = torch.from_numpy(h_rgb).to(device).unsqueeze(0)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                        if step == 0 or prev_step_base_rgb is None or prev_step_hand_rgb is None:
                            toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img], dim=0))
                            base_tok = toks[0:1]
                            hand_tok = toks[1:2]
                            base_p = base_tok[:, 1:, :].float()
                            hand_p = hand_tok[:, 1:, :].float()
                            delta_b = torch.zeros_like(base_p)
                            delta_h = torch.zeros_like(hand_p)
                        elif prev_encoded_step == (step - 1) and prev_encoded_base_p is not None and prev_encoded_hand_p is not None:
                            toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img], dim=0))
                            base_tok = toks[0:1]
                            hand_tok = toks[1:2]
                            base_p = base_tok[:, 1:, :].float()
                            hand_p = hand_tok[:, 1:, :].float()
                            delta_b = base_p - prev_encoded_base_p
                            delta_h = hand_p - prev_encoded_hand_p
                            observed_delta_strides.append(step - prev_encoded_step)
                        else:
                            assert prev_rgb_step == (step - 1), f"Stride-1 alignment broke: {prev_rgb_step} vs {step}"
                            pb_img = torch.from_numpy(prev_step_base_rgb).to(device).unsqueeze(0)
                            ph_img = torch.from_numpy(prev_step_hand_rgb).to(device).unsqueeze(0)
                            toks = dino_bb.extract_tokens(torch.cat([bt_img, ht_img, pb_img, ph_img], dim=0))
                            base_tok = toks[0:1]
                            hand_tok = toks[1:2]
                            base_p = base_tok[:, 1:, :].float()
                            hand_p = hand_tok[:, 1:, :].float()
                            delta_b = base_p - toks[2:3, 1:, :].float()
                            delta_h = hand_p - toks[3:4, 1:, :].float()
                            observed_delta_strides.append(step - prev_rgb_step)

                        prev_encoded_base_p = base_p
                        prev_encoded_hand_p = hand_p
                        prev_encoded_step = step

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
                                non_pickcube_nonzero_goal_count += 1
                        g_std = (cg_t - norm_t["g_mean"]) / norm_t["g_std"]

                        cand_n = pol.sample_chunks(
                            base_tok, hand_tok, p_std, g_std,
                            delta_base_tokens=delta_b, delta_hand_tokens=delta_h,
                            task_ids=task_id_t, view_mask=None,
                            ode_steps=ode_steps, ode_solver=ode_solver, generator=gen,
                        )

                    cand_rel = denorm_q01_q99_torch(
                        cand_n.float().reshape(1, -1), norm_t["q01_f"].unsqueeze(0), norm_t["q99_f"].unsqueeze(0)
                    ).reshape(pol.chunk_size, ACTION_DIM).detach().cpu().numpy()

                    buf.push_relative_chunk(step, st["qpos"][:7], cand_rel)
                    act = buf.get_action(step)

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    replan_lats_ms.append(dt_ms)
                    all_step_lats_ms.append(dt_ms)
                else:
                    act = buf.get_action(step)
                    all_step_lats_ms.append(0.0)

                prev_step_base_rgb = b_rgb
                prev_step_hand_rgb = h_rgb
                prev_rgb_step = step

                st = wrapper.step_action(act, repeat=ACTION_REPEAT)
                steps_taken += 1
                funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
                if st["is_success"]:
                    break

            row = funnel.summarize(seed=ep_seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken)
            row["task_id"] = task_id
            if task_id == "StackCube-v1":
                row["near_stack_under_3cm"] = bool(row["min_cube_to_goal_dist_m"] <= 0.03)
            ep_rows.append(row)
    finally:
        if is_real_3d_bg and bg_snap is not None:
            restore_ms3_bg_materials(wrapper.env, bg_snap)

    assert non_pickcube_nonzero_goal_count == 0, f"CRITICAL: {task_id} leaked non-zero goal coordinates!"
    if observed_delta_strides:
        assert all(s == 1 for s in observed_delta_strides), (
            f"CRITICAL: Non-stride-1 Delta_phi observed: {set(observed_delta_strides)}"
        )

    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    agg = aggregate_pickcube_episodes(f"{arm_name}__{task_id}__{domain}", domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    if task_id == "StackCube-v1":
        agg["near_stack_under_3cm_count"] = int(sum(1 for e in ep_rows if e.get("near_stack_under_3cm", False)))
        agg["near_stack_under_3cm_rate"] = round(float(np.mean([e.get("near_stack_under_3cm", False) for e in ep_rows])), 4)
    agg["replan_every"] = int(replan_every)
    agg["delta_stride_macro_steps"] = 1
    agg["delta_stride_verified_all_eq_1"] = True
    agg["delta_stride_samples_checked"] = int(len(observed_delta_strides))
    agg["use_ema"] = bool(use_ema)
    agg["k_ema"] = float(k_ema) if use_ema else 0.0
    agg["k_grip"] = float(k_grip) if use_ema else 0.0
    agg["grip_window"] = int(grip_window) if use_ema else 1
    agg["ode_steps"] = int(ode_steps)
    agg["ode_solver"] = ode_solver
    agg["arm"] = arm_name
    agg["task_id"] = task_id
    agg["zero_goal_pos_enforced"] = not is_pickcube
    if is_real_3d_bg:
        agg["palette_split"] = "eval_unseen_3d"
        agg["real_3d_texture_applied_episodes"] = int(real_3d_tex_applied_eps)
    return agg


# ---------------------------------------------------------------------------
# 7. 4-Task Pooled Statistics & Manifest Helpers
# ---------------------------------------------------------------------------

def compute_4task_pooled_summaries_p10a(
    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]],
    arm_order: Sequence[str] = ARM_ORDER_P10A,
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
        per_dom_sr = {}
        for d_idx, dom in enumerate(EVAL_DOMAINS):
            per_dom_sr[dom] = round(float(pooled_by_domain[dom]["arms"][arm]["success_rate"]) * 100.0, 2)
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
        agg["per_domain_sr_pct"] = per_dom_sr
        grand_arms[arm] = agg
    grand_pooled = {
        "arms": grand_arms,
        "paired_stats_n576": compute_all_pairwise_stats(grand_arms, arm_order),
    }
    return pooled_by_domain, grand_pooled


def write_phase10a_manifest(out_dir: Path, files: Sequence[Path]) -> Path:
    """Write `phase10a_manifest.sha256.json` covering all Phase 10A artifacts."""
    entries: Dict[str, Dict[str, Any]] = {}
    for fp in files:
        if fp.is_file():
            rel = str(fp.relative_to(out_dir)) if fp.is_relative_to(out_dir) else fp.name
            entries[rel] = {
                "bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            }
    manifest = {
        "schema": "phase10a_manifest_sha256_v1",
        "phase": "10A",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
    }
    mpath = out_dir / "phase10a_manifest.sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


# ---------------------------------------------------------------------------
# 8. End-to-End Phase 10A Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Phase 10A: Real 3D BG-Rand + Shard-Sequential Super-Batching + Augmented-View-Consistent V-JEPA 2-AC Distillation",
    )
    ap.add_argument("--ds-dir", type=Path, default=Path("/scratch/embodied/datasets"))
    ap.add_argument("--stackcube-h5", type=Path, default=None)
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--vjepa2-ckpt", type=Path, default=DEFAULT_VJEPA2_CKPT)
    ap.add_argument("--shards-dir", type=Path, default=Path("/content/scratch/p10a_shards"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v10_4task"))
    ap.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
    ap.add_argument("--flow-epochs", type=int, default=DEFAULT_FLOW_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--ode-steps", type=int, default=4)
    ap.add_argument("--ode-solver", type=str, default="rk2", choices=("rk2", "euler"))
    ap.add_argument("--replan-every", type=int, default=1)
    ap.add_argument("--k-ema", type=float, default=0.05)
    ap.add_argument("--k-grip", type=float, default=0.50)
    ap.add_argument("--grip-window", type=int, default=2)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lambda-cali-idm", type=float, default=0.15)
    ap.add_argument("--lambda-invar", type=float, default=0.25)
    ap.add_argument("--lambda-vjepa2", type=float, default=0.35)
    ap.add_argument("--vjepa2-clean-weight", type=float, default=0.50)
    ap.add_argument("--vjepa2-aug-weight", type=float, default=0.50)
    ap.add_argument("--vjepa2-motion-weight", type=float, default=0.50)
    ap.add_argument("--vjepa2-batch-size", type=int, default=32)
    ap.add_argument("--dino-batch-size", type=int, default=64)
    ap.add_argument("--num-keypoints", type=int, default=32)
    ap.add_argument("--num-motion-keypoints", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-blocks", type=int, default=3)
    ap.add_argument("--view-dropout-p", type=float, default=0.20)
    ap.add_argument("--qpos-tol", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=10200)
    ap.add_argument("--reuse-trained-ckpts", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Fast smoke run (6 eps/task, 4 shards, 4 epochs, 4 blind seeds)")
    args = ap.parse_args()

    if args.quick:
        args.flow_epochs = min(args.flow_epochs, 4)
        args.num_shards = min(args.num_shards, 4)

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    t_start_all = time.perf_counter()
    assert_cuda_le_128()
    assert torch.cuda.is_available(), "CUDA GPU required for Phase 10A!"
    device = torch.device("cuda:0")
    gpu_name = str(torch.cuda.get_device_name(device))
    gpu_total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.shards_dir.mkdir(parents=True, exist_ok=True)

    hc6_stack = verify_stackcube_procedural_apache2()
    palette_audit = verify_disjoint_3d_bg_palettes()

    # 1. Load ONLY Lightweight 4-Task Metadata (< 60 MB RAM; ZERO 29,625 raw RGB frames held in RAM!)
    meta_ds = load_4task_demo_metadata_only(
        args.ds_dir,
        stackcube_h5_override=args.stackcube_h5,
        max_eps_per_task=(6 if args.quick else None),
    )
    N_frames = int(len(meta_ds["actions"]))
    shard_plan = plan_episode_shards(
        meta_ds["ep_starts"],
        meta_ds["ep_lengths"],
        meta_ds["ep_tids"],
        meta_ds["train_ep_mask"],
        num_shards=args.num_shards,
    )
    print(
        f"[p10a] Planned {shard_plan['num_shards']} task-stratified shards for {len(meta_ds['ep_starts'])} demos / "
        f"{N_frames} frames (sig={meta_ds['dataset_signature']}, GPU={gpu_name}, VRAM={gpu_total_bytes/(1024**3):.1f} GiB)",
        flush=True,
    )

    # 2. Load Frozen DINOv2-Small (assert exact SHA-256) & Build/Load Streaming Disk Shards!
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    assert dino_bb.weights_sha256 == EXPECTED_DINOV2_MODEL_SHA256, (
        f"CRITICAL: DINOv2-Small SHA-256 mismatch: {dino_bb.weights_sha256} != {EXPECTED_DINOV2_MODEL_SHA256}"
    )
    dino_sha_before = module_state_checksum(dino_bb)

    bank, vjepa2_meta, replay_3d_audit = build_or_load_phase10a_shards(
        meta_ds,
        shard_plan,
        args.shards_dir,
        vjepa2_ckpt=args.vjepa2_ckpt,
        dino_bb=dino_bb,
        device=device,
        seed=args.seed,
        vjepa2_batch_size=args.vjepa2_batch_size,
        dino_batch_size=args.dino_batch_size,
        enable_3d_textures=True,
        qpos_tol=args.qpos_tol,
    )
    shard_ver = bank.verify_shards_exist_and_shapes()

    # 3. Build Shared Synchronized 2x View-Dropout Sharded 4-Task Dataset (Equal Budget Across ALL 3 Arms!)
    vm_view0 = np.ones((N_frames, 2), dtype=np.float32)
    vm_gen = torch.Generator(device="cpu").manual_seed(args.seed + 102)
    vm_view1 = sample_view_dropout_mask(
        N_frames, p_drop=args.view_dropout_p, device=torch.device("cpu"), generator=vm_gen,
    ).numpy()
    sdata = build_spatial_4task_sharded_datasets(
        view_masks_list=[vm_view0, vm_view1],
        proprio_16d=meta_ds["proprio_16d"],
        goal_pos_3d=meta_ds["goal_pos_3d"],
        frame_is_pickcube=meta_ds["frame_is_pickcube"],
        actions=meta_ds["actions"],
        qpos=meta_ds["qpos"],
        ep_starts=meta_ds["ep_starts"],
        ep_lengths=meta_ds["ep_lengths"],
        ep_tids=meta_ds["ep_tids"],
        train_ep_mask=meta_ds["train_ep_mask"],
        shard_plan=shard_plan,
        chunk_size=args.chunk_size,
    )
    norm_t_shared = make_goal_flow_norm_tensors(sdata, device)

    # 4. Train 3 REM-P4-3 Bit-Identical Initialized 4-Task Arms via Shard-Sequential GPU-Local Super-Batching!
    fl_dir = args.out_dir / "spatial_flow_models"
    fl_dir.mkdir(parents=True, exist_ok=True)
    flow_meta: Dict[str, Any] = {}
    arm_policies: Dict[str, SpatialCrossAttnFlowPolicyV9] = {}
    ckpt_paths: List[Path] = []
    inf_init_ref: Optional[Dict[str, torch.Tensor]] = None
    inf_init_sha: str = ""
    inf_init_tensor_count: int = 0
    inf_param_count_ref: Optional[int] = None

    for arm_name in ARM_ORDER_P10A:
        cfg = ARM_CONFIGS_P10A[arm_name]
        use_aug = bool(cfg["use_aug"])
        lam_inv = float(args.lambda_invar if use_aug else 0.0)
        lam_vj = float(args.lambda_vjepa2 if cfg["lambda_vjepa2"] > 0.0 else 0.0)
        use_vj_head = bool(lam_vj > 0.0)

        set_all_seeds(args.seed + 700)
        pol_train = SpatialCrossAttnFlowPolicyV9(
            token_dim=dino_bb.token_dim,
            num_keypoints=args.num_keypoints,
            num_motion_keypoints=args.num_motion_keypoints,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_blocks=args.num_blocks,
            ffn_dim=args.d_model * 4,
            embed_dim=0,
            proprio_dim=PROPRIO_DIM,
            goal_dim=GOAL_DIM,
            num_tasks=NUM_TASK_TOKENS,
            task_emb_dim=32,
            chunk_size=args.chunk_size,
            action_dim=ACTION_DIM,
            dropout=0.10,
            use_cali_idm=True,
            use_vjepa2_distill=use_vj_head,
            vjepa2_dim=VJEPA2_EMBED_DIM,
        ).to(device)

        cur_inf_sd = pol_train.inference_state_dict()
        cur_inf_sha = inference_state_checksum(cur_inf_sd)
        cur_inf_params = pol_train.inference_param_count()
        if inf_init_ref is None:
            inf_init_ref = {k: v.clone() for k, v in cur_inf_sd.items()}
            inf_init_sha = cur_inf_sha
            inf_init_tensor_count = len(inf_init_ref)
            inf_param_count_ref = cur_inf_params
        else:
            assert list(cur_inf_sd.keys()) == list(inf_init_ref.keys()), f"REM-P4-3 key mismatch on {arm_name}!"
            assert all(torch.equal(inf_init_ref[k], cur_inf_sd[k]) for k in inf_init_ref), (
                f"REM-P4-3 bit-identical init mismatch on {arm_name}!"
            )
            assert cur_inf_sha == inf_init_sha and cur_inf_params == inf_param_count_ref

        fp = fl_dir / f"flow_{arm_name}.safetensors"
        ckpt_paths.append(fp)
        if args.reuse_trained_ckpts and fp.is_file():
            pol_inf = SpatialCrossAttnFlowPolicyV9(
                token_dim=dino_bb.token_dim,
                num_keypoints=args.num_keypoints,
                num_motion_keypoints=args.num_motion_keypoints,
                d_model=args.d_model,
                num_heads=args.num_heads,
                num_blocks=args.num_blocks,
                ffn_dim=args.d_model * 4,
                embed_dim=0,
                proprio_dim=PROPRIO_DIM,
                goal_dim=GOAL_DIM,
                num_tasks=NUM_TASK_TOKENS,
                task_emb_dim=32,
                chunk_size=args.chunk_size,
                action_dim=ACTION_DIM,
                dropout=0.10,
                use_cali_idm=False,
                use_vjepa2_distill=False,
            ).to(device)
            sd_loaded = safetensors_load(str(fp))
            assert not any(is_p9a_training_only_key(k) for k in sd_loaded.keys())
            pol_inf.load_state_dict(sd_loaded, strict=True)
            pol_inf.eval()
            fm = {
                "reused_from_disk": True,
                "inference_policy_params": int(pol_inf.inference_param_count()),
                "saved_tensor_count": int(len(sd_loaded)),
                "training_only_heads_stripped": True,
                "sharded_super_batching": True,
                "num_shards": int(shard_plan["num_shards"]),
                "use_aug": use_aug,
                "lambda_cali_idm": float(args.lambda_cali_idm),
                "lambda_invar": lam_inv,
                "lambda_vjepa2": lam_vj,
                "epochs": int(args.flow_epochs),
                "chunk_size": int(args.chunk_size),
                "ode_steps": int(args.ode_steps),
                "ode_solver": args.ode_solver,
                "num_train_samples_per_epoch": int(sdata["num_train_samples_per_epoch"]),
                "checkpoint_path": str(fp),
                "checkpoint_sha256": sha256_file(fp),
            }
            print(f"[p10a:flow] Reused {fp.name} (sha={fm['checkpoint_sha256'][:12]})", flush=True)
        else:
            pol_inf, fm = train_spatial_4task_flow_v10_sharded(
                sdata,
                bank,
                pol_train,
                epochs=args.flow_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                ode_steps=args.ode_steps,
                seed=args.seed + 700,
                device=device,
                ckpt_path=fp,
                tag=f"flow_{arm_name}",
                use_aug=use_aug,
                ema_decay=args.ema_decay,
                lambda_cali_idm=args.lambda_cali_idm,
                lambda_invar=lam_inv,
                lambda_vjepa2=lam_vj,
                vjepa2_clean_weight=args.vjepa2_clean_weight,
                vjepa2_aug_weight=args.vjepa2_aug_weight,
                vjepa2_motion_weight=args.vjepa2_motion_weight,
                ode_solver=args.ode_solver,
            )
        del pol_train
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        flow_meta[arm_name] = fm
        arm_policies[arm_name] = pol_inf

    print(
        f"[p10a:init] REM-P4-3 VERIFIED: {inf_init_tensor_count}/{inf_init_tensor_count} bit-identical inference "
        f"tensors across ALL 3 arms (sha={inf_init_sha[:12]}, inf_params={inf_param_count_ref:,}) | "
        f"post-train GPU alloc={torch.cuda.memory_allocated(device)/1e6:.0f} MiB, rss={_get_host_rss_mib():.0f} MiB",
        flush=True,
    )

    # 5. Held-Out Val Fork Anti-BG-Override Audits across ALL 4 Tasks (seeds < 8000, M~520!)
    bg_fork_audit_4task = run_4task_anti_bg_override_fork_audit(
        ds_dir=args.ds_dir,
        dino_bb=dino_bb,
        arm_policies=arm_policies,
        device=device,
        max_val_forks_per_task=(16 if args.quick else None),
    )
    torch.cuda.empty_cache()

    # 6. Full 4-Task Blind Eval (`1,728` eps) + Expanded StackCube `n=48` Real 3D BG-Swap (`144` eps)
    #    + Expanded StackCube `n=48` Legacy 2D BG-Swap (`144` eps) + `replan=2` Latency Verification!
    test_seeds = list(BLIND_EVAL_SEEDS[:4]) if args.quick else list(BLIND_EVAL_SEEDS)
    bg_seeds_48 = list(test_seeds)  # Expanded n=48 (8000..8047)!

    eval_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {tid: {dom: {} for dom in EVAL_DOMAINS} for tid in FOUR_TASKS}
    pairwise_per_task_domain: Dict[str, Dict[str, Any]] = {tid: {} for tid in FOUR_TASKS}
    real_3d_bg_all_arms: Dict[str, Any] = {}
    real_3d_bg_vs_clean: Dict[str, Any] = {}
    real_3d_bg_pairwise: Dict[str, Any] = {}
    legacy_2d_bg_all_arms: Dict[str, Any] = {}
    legacy_2d_bg_vs_clean: Dict[str, Any] = {}
    legacy_2d_bg_pairwise: Dict[str, Any] = {}
    ablation_clean_id: Dict[str, Any] = {}
    ablation_pairwise_clean_id: Dict[str, Any] = {}
    best_arm: str = ARM_ORDER_P10A[-1]

    for tid in FOUR_TASKS:
        max_steps = TASK_MAX_MACRO_STEPS_P10A[tid]
        wrapper = DualViewTabletopEnvWrapper(tid, img_size=IMG_SIZE, max_episode_steps=(max_steps + 15) * ACTION_REPEAT)
        try:
            for dom in EVAL_DOMAINS:
                for arm_name in ARM_ORDER_P10A:
                    res = evaluate_spatial_4task_domain_p10a(
                        arm_name=arm_name,
                        task_id=tid,
                        domain=dom,
                        wrapper=wrapper,
                        dino_bb=dino_bb,
                        pol=arm_policies[arm_name],
                        norm_t=norm_t_shared,
                        test_seeds=test_seeds,
                        max_macro_steps=max_steps,
                        replan_every=args.replan_every,
                        ode_steps=args.ode_steps,
                        use_ema=True,
                        k_ema=args.k_ema,
                        k_grip=args.k_grip,
                        grip_window=args.grip_window,
                        device=device,
                        ode_solver=args.ode_solver,
                    )
                    eval_matrix[tid][dom][arm_name] = res
                    fn = res["funnel"]
                    print(
                        f"[p10a:eval] {tid:12s} | {dom:17s} | {arm_name:30s} | "
                        f"SR={res['success_count']:2d}/{len(test_seeds)} ({res['success_rate']*100:5.2f}%) "
                        f"R={fn['reached_cube_rate']*100:4.0f}% G={fn['grasped_cube_rate']*100:4.0f}% "
                        f"L={fn['lifted_cube_rate']*100:4.0f}% d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm "
                        f"step={res['mean_step_latency_ms']:4.1f}ms rep={res['mean_replan_latency_ms']:4.1f}ms "
                        f"stride={res['delta_stride_macro_steps']}",
                        flush=True,
                    )
                pairwise_per_task_domain[tid][dom] = compute_all_pairwise_stats(eval_matrix[tid][dom], ARM_ORDER_P10A)

            if tid == "StackCube-v1":
                # (a) Expanded StackCube-v1 REAL 3D Unseen BG-Swap (`eval_unseen_3d`, n=48, 8000..8047, 144 eps!)
                for arm_name in ARM_ORDER_P10A:
                    res_3d = evaluate_spatial_4task_domain_p10a(
                        arm_name=arm_name,
                        task_id="StackCube-v1",
                        domain="real_3d_bg_swap",
                        wrapper=wrapper,
                        dino_bb=dino_bb,
                        pol=arm_policies[arm_name],
                        norm_t=norm_t_shared,
                        test_seeds=bg_seeds_48,
                        max_macro_steps=max_steps,
                        replan_every=args.replan_every,
                        ode_steps=args.ode_steps,
                        use_ema=True,
                        k_ema=args.k_ema,
                        k_grip=args.k_grip,
                        grip_window=args.grip_window,
                        device=device,
                        ode_solver=args.ode_solver,
                        enable_3d_textures=True,
                    )
                    real_3d_bg_all_arms[arm_name] = res_3d
                    clean_eps = eval_matrix["StackCube-v1"]["clean_id"][arm_name]["episodes"]
                    clean_sr = float(eval_matrix["StackCube-v1"]["clean_id"][arm_name]["success_rate"])
                    sr_3d = float(res_3d["success_rate"])
                    ret_3d = round(100.0 * sr_3d / max(clean_sr, 1e-6), 2) if clean_sr > 0.0 else 0.0
                    real_3d_bg_vs_clean[arm_name] = {
                        "clean_n48_sr": round(clean_sr, 4),
                        "real_3d_bg_n48_sr": round(sr_3d, 4),
                        "task_retention_vs_clean_pct": ret_3d,
                        "paired_stats_vs_clean": paired_stats_pickcube(
                            f"{arm_name}_real_3d_bg", f"{arm_name}_clean", res_3d["episodes"], clean_eps,
                        ),
                    }
                    print(
                        f"[p10a:real_3d_bg] StackCube-v1 | {arm_name:30s} | "
                        f"3D-BG={res_3d['success_count']:2d}/{len(bg_seeds_48)} ({sr_3d*100:5.2f}%) "
                        f"vs Clean={clean_sr*100:5.2f}% (Ret={ret_3d:5.1f}%)",
                        flush=True,
                    )
                real_3d_bg_pairwise = compute_all_pairwise_stats(real_3d_bg_all_arms, ARM_ORDER_P10A)

                # (b) Expanded StackCube-v1 Legacy 2D BG-Swap Stress (`bg_swap_stress`, n=48, 8000..8047, 144 eps!)
                for arm_name in ARM_ORDER_P10A:
                    res_2d = evaluate_spatial_4task_domain_p10a(
                        arm_name=arm_name,
                        task_id="StackCube-v1",
                        domain="bg_swap_stress",
                        wrapper=wrapper,
                        dino_bb=dino_bb,
                        pol=arm_policies[arm_name],
                        norm_t=norm_t_shared,
                        test_seeds=bg_seeds_48,
                        max_macro_steps=max_steps,
                        replan_every=args.replan_every,
                        ode_steps=args.ode_steps,
                        use_ema=True,
                        k_ema=args.k_ema,
                        k_grip=args.k_grip,
                        grip_window=args.grip_window,
                        device=device,
                        ode_solver=args.ode_solver,
                    )
                    legacy_2d_bg_all_arms[arm_name] = res_2d
                    clean_eps = eval_matrix["StackCube-v1"]["clean_id"][arm_name]["episodes"]
                    clean_sr = float(eval_matrix["StackCube-v1"]["clean_id"][arm_name]["success_rate"])
                    sr_2d = float(res_2d["success_rate"])
                    ret_2d = round(100.0 * sr_2d / max(clean_sr, 1e-6), 2) if clean_sr > 0.0 else 0.0
                    legacy_2d_bg_vs_clean[arm_name] = {
                        "clean_n48_sr": round(clean_sr, 4),
                        "bg_swap_n48_sr": round(sr_2d, 4),
                        "task_retention_vs_clean_pct": ret_2d,
                        "paired_stats_vs_clean": paired_stats_pickcube(
                            f"{arm_name}_2d_bg_swap", f"{arm_name}_clean", res_2d["episodes"], clean_eps,
                        ),
                    }
                    print(
                        f"[p10a:2d_bg_stress] StackCube-v1 | {arm_name:30s} | "
                        f"2D-BG={res_2d['success_count']:2d}/{len(bg_seeds_48)} ({sr_2d*100:5.2f}%) "
                        f"vs Clean={clean_sr*100:5.2f}% (Ret={ret_2d:5.1f}%)",
                        flush=True,
                    )
                legacy_2d_bg_pairwise = compute_all_pairwise_stats(legacy_2d_bg_all_arms, ARM_ORDER_P10A)

                # (c) Best-arm selection & `replan=2` (`replan2_no_ema`, < 20 ms/step) + Stride-1 Ablation (n=48)!
                _tmp_dom, _tmp_grand = compute_4task_pooled_summaries_p10a(eval_matrix, ARM_ORDER_P10A)
                best_arm = max(
                    ARM_ORDER_P10A,
                    key=lambda a: (
                        int(_tmp_grand["arms"][a]["success_count"]),
                        int(real_3d_bg_all_arms[a]["success_count"]),
                        -float(_tmp_grand["arms"][a]["mean_final_cube_to_goal_dist_m"]),
                    ),
                )
                pol_b = arm_policies[best_arm]
                print(f"[p10a:ablation] Stride-1 & replan=2 Latency Verification on StackCube-v1 Clean ID | Top Arm = {best_arm}", flush=True)
                res_rep2 = evaluate_spatial_4task_domain_p10a(
                    arm_name=f"{best_arm}__replan2_no_ema",
                    task_id="StackCube-v1",
                    domain="clean_id",
                    wrapper=wrapper,
                    dino_bb=dino_bb,
                    pol=pol_b,
                    norm_t=norm_t_shared,
                    test_seeds=test_seeds,
                    max_macro_steps=max_steps,
                    replan_every=2,
                    ode_steps=args.ode_steps,
                    use_ema=False,
                    k_ema=0.0,
                    k_grip=0.0,
                    grip_window=1,
                    device=device,
                    ode_solver=args.ode_solver,
                )
                res_rep1_no_ema = evaluate_spatial_4task_domain_p10a(
                    arm_name=f"{best_arm}__replan1_no_ema",
                    task_id="StackCube-v1",
                    domain="clean_id",
                    wrapper=wrapper,
                    dino_bb=dino_bb,
                    pol=pol_b,
                    norm_t=norm_t_shared,
                    test_seeds=test_seeds,
                    max_macro_steps=max_steps,
                    replan_every=1,
                    ode_steps=args.ode_steps,
                    use_ema=False,
                    k_ema=0.0,
                    k_grip=0.0,
                    grip_window=1,
                    device=device,
                    ode_solver=args.ode_solver,
                )
                res_rep1_ema = eval_matrix["StackCube-v1"]["clean_id"][best_arm]
                ablation_clean_id = {
                    "replan2_no_ema": res_rep2,
                    "replan1_no_ema": res_rep1_no_ema,
                    "replan1_act_ema": res_rep1_ema,
                }
                for mk in ABLATION_MODES_P10A:
                    assert ablation_clean_id[mk]["delta_stride_macro_steps"] == 1
                    r_m = ablation_clean_id[mk]
                    print(
                        f"[p10a:ablation] StackCube-v1 clean_id | {mk:16s} | "
                        f"SR={r_m['success_count']:2d}/{len(test_seeds)} ({r_m['success_rate']*100:5.2f}%) "
                        f"step={r_m['mean_step_latency_ms']:4.1f}ms rep={r_m['mean_replan_latency_ms']:4.1f}ms "
                        f"stride={r_m['delta_stride_macro_steps']}",
                        flush=True,
                    )
                ablation_pairwise_clean_id = compute_all_pairwise_stats(ablation_clean_id, ABLATION_MODES_P10A)
        finally:
            wrapper.close()

    # Assert frozen DINOv2-Small remained 100% immutable!
    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"

    pooled_by_domain, grand_pooled = compute_4task_pooled_summaries_p10a(eval_matrix, ARM_ORDER_P10A)
    stackcube_pooled_n144 = compute_stackcube_pooled_n144(eval_matrix["StackCube-v1"], ARM_ORDER_P10A)

    print("\n================ PHASE 10A 4-TASK REAL-3D-BG + AUG-VJEPA2 SUMMARY ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (pooled n={len(test_seeds)*len(FOUR_TASKS)} across 4 tasks) ---", flush=True)
        for arm in ARM_ORDER_P10A:
            a = pooled_by_domain[dom]["arms"][arm]
            print(
                f"  {arm:32s} | SR={a['success_count']:3d}/{a['num_episodes']} ({a['success_rate']*100:5.2f}%) "
                f"tasks={a['per_task_sr_pct']} | step={a['mean_step_latency_ms']:5.2f}ms rep={a['mean_replan_latency_ms']:5.2f}ms",
                flush=True,
            )
    print(f"--- GRAND POOLED (n={len(test_seeds)*len(FOUR_TASKS)*len(EVAL_DOMAINS)}/arm) ---", flush=True)
    for arm in ARM_ORDER_P10A:
        a = grand_pooled["arms"][arm]
        print(
            f"  {arm:32s} | SR={a['success_count']:3d}/{a['num_episodes']} ({a['success_rate']*100:5.2f}%) "
            f"doms={a['per_domain_sr_pct']} | step={a['mean_step_latency_ms']:5.2f}ms rep={a['mean_replan_latency_ms']:5.2f}ms",
            flush=True,
        )
    for pk, pv in grand_pooled["paired_stats_n576"].items():
        print(
            f"  PAIR {pk:64s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp "
            f"mc_p={pv['mcnemar_exact_p_2sided']:.5g} fi_p={pv['fisher_exact_p_2sided']:.5g}",
            flush=True,
        )

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "10A",
        "license_tier": "commercial_safe",
        "quick_mode": bool(args.quick),
        "tasks": list(FOUR_TASKS),
        "arms": list(ARM_ORDER_P10A),
        "arm_configs": ARM_CONFIGS_P10A,
        "best_arm": best_arm,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(gpu_total_bytes / (1024.0 ** 3), 2),
        "peak_host_rss_mib": _get_host_rss_mib(),
        "hc6_stackcube_audit": hc6_stack,
        "disjoint_3d_bg_palette_audit": palette_audit,
        "real_3d_bg_replay_audit": replay_3d_audit,
        "sharded_super_batching": {
            "num_shards": int(shard_plan["num_shards"]),
            "shard_frame_counts": shard_plan["shard_frame_counts"],
            "zero_episode_splits_verified": True,
            "shard_verification": shard_ver,
        },
        "dataset_audit": meta_ds["dataset_audit"],
        "total_demo_frames": N_frames,
        "blind_eval_pool": {
            "seed_start": test_seeds[0],
            "seed_end": test_seeds[-1],
            "n_per_task": len(test_seeds),
            "n_pooled_domain": len(test_seeds) * len(FOUR_TASKS),
            "n_grand_pooled": len(test_seeds) * len(FOUR_TASKS) * len(EVAL_DOMAINS),
        },
        "architecture_and_contract": {
            "policy_class": "SpatialCrossAttnFlowPolicyV9",
            "decoder_block_class": "FastSpatialFlowDecoderBlockV9",
            "kv_cache_precompute_once_per_replan": True,
            "fused_sdpa_enabled": True,
            "ode_solver": args.ode_solver,
            "ode_steps": int(args.ode_steps),
            "patch_inst_norm_enabled": True,
            "embed_dim_z_dual": 0,
            "motion_jepa_delta_phi_stride1_aligned": True,
            "cali_pure_delta_idm_training_only": True,
            "vjepa2_dense80_augmented_view_consistent_distill": True,
            "vjepa2_clean_weight": float(args.vjepa2_clean_weight),
            "vjepa2_aug_weight": float(args.vjepa2_aug_weight),
            "zero_test_time_132b_overhead": True,
            "causal_goal_gate_contract": {
                "finger_hold_min_m": FINGER_HOLD_MIN_M_P6,
                "finger_hold_max_m": FINGER_HOLD_MAX_M_P6,
                "pickcube_only_19d": True,
                "push_pull_stack_zero_goal_hard_asserted": True,
                "train_gate_active_rate_by_task": sdata["train_gate_active_rate_by_task"],
            },
            "task_sampling_mass_share": sdata["task_sampling_mass_share"],
            "stackcube_causal_weight_audit": sdata["stackcube_causal_weight_audit"],
            "d_model": int(args.d_model),
            "num_heads": int(args.num_heads),
            "num_blocks": int(args.num_blocks),
            "num_keypoints": int(args.num_keypoints),
            "num_motion_keypoints": int(args.num_motion_keypoints),
            "spatial_tokens_base": NUM_BASE_SPATIAL_TOKENS,
            "spatial_tokens_hand": NUM_HAND_SPATIAL_TOKENS,
            "spatial_tokens_total": NUM_TOTAL_SPATIAL_TOKENS,
            "chunk_size": int(args.chunk_size),
            "replan_every_main": int(args.replan_every),
            "act_ema_enabled_main": True,
            "act_ema_k_arm": float(args.k_ema),
            "act_ema_k_grip": float(args.k_grip),
            "act_ema_grip_window": int(args.grip_window),
            "view_dropout_p": float(args.view_dropout_p),
        },
        "rem_p4_3_identical_init": {
            "inference_tensors_equal_across_all_3_arms": int(inf_init_tensor_count),
            "inference_init_sha256": inf_init_sha,
            "inference_param_count_equal_across_all_3_arms": int(inf_param_count_ref or 0),
        },
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "vjepa2_ac_dense80_teacher": vjepa2_meta,
        "flow_training": flow_meta,
        "anti_bg_override_fork_audit_4task": bg_fork_audit_4task,
        "eval_matrix": eval_matrix,
        "pairwise_per_task_domain_n48": pairwise_per_task_domain,
        "pooled_by_domain_n192": pooled_by_domain,
        "grand_pooled_n576": grand_pooled,
        "stackcube_pooled_3domains_n144": stackcube_pooled_n144,
        "stackcube_real_3d_bg_swap_all_3_arms_n48": {
            "palette_split": "eval_unseen_3d",
            "seed_range": [bg_seeds_48[0], bg_seeds_48[-1]],
            "n_per_arm": len(bg_seeds_48),
            "arms": real_3d_bg_all_arms,
            "vs_clean_n48_by_arm": real_3d_bg_vs_clean,
            "pairwise_arms_n48": real_3d_bg_pairwise,
        },
        "stackcube_bg_swap_stress_all_3_arms_n48": {
            "seed_range": [bg_seeds_48[0], bg_seeds_48[-1]],
            "n_per_arm": len(bg_seeds_48),
            "arms": legacy_2d_bg_all_arms,
            "vs_clean_n48_by_arm": legacy_2d_bg_vs_clean,
            "pairwise_arms_n48": legacy_2d_bg_pairwise,
        },
        "stride1_aligned_ablation_stackcube_clean_id": {
            "best_arm": best_arm,
            "modes": list(ABLATION_MODES_P10A),
            "all_modes_delta_stride_eq_1": True,
            "replan2_under_20ms_verified": bool(ablation_clean_id["replan2_no_ema"]["mean_step_latency_ms"] < 20.0),
            "by_mode": ablation_clean_id,
            "pairwise_modes": ablation_pairwise_clean_id,
        },
        "total_elapsed_s": round(time.perf_counter() - t_start_all, 2),
    }

    out_json = args.out_dir / "phase10a_4task_vjepa2_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    mpath = write_phase10a_manifest(args.out_dir, [out_json, *ckpt_paths])
    print(f"[p10a] Saved {out_json} + manifest {mpath} (total={report['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
