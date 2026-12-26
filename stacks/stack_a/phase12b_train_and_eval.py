#!/usr/bin/env python3
"""Phase 12B End-to-End Pipeline: Full-Scale Multi-Prompt SmolVLA-450M + Active CALI-JEPA Gate.

Pure new module (ZERO edits to Phase 1-11 files or stacks/stack_b/safety_fsm.py).
Implements all Track 12B root-cause fixes over Phase 11B:
  1. 3x data scaling (`--max-per-task 2400`, 9,600 samples across ALL 4 ManiSkill3 tasks,
     strictly `ep_seeds < 8000`, episode-boundary-safe `CALI kv16` with `prev_bp=prev_hp=None`
     reset at EVERY episode start!).
  2. Multi-prompt diversity: `TRAIN_PROMPTS_12B` (8/task) + strictly disjoint
     `UNSEEN_PARAPHRASED_12B` (4/task), verified at startup.
  3. Active gate (`ActiveGatedCALICrossAttnV12`, `gate_alpha = atanh(0.15)`) + 5x higher LR
     (`1e-3` for `cali_fusion` vs `2e-4` for PEFT LoRA) + cosine LR decay (`--epochs 12`,
     `--batch-size 32`, auto-fallback `16` on `<18 GiB` VRAM T4).
  4. Same-hardware fair eval: BOTH Arm 0 and Arm 1 train + 4-regime blind eval (`8000..8047`,
     `n=48/regime`) run on the SAME GPU, saving `partial_{arm_name}_report.json` (with raw
     `outcomes` arrays!) and trainable `.safetensors` immediately after each arm.
  5. Preserves REAL Apache-2.0 `lerobot/smolvla_base` SHA-256 `7cd549ac...` (`strict=True` base load),
     Knowledge Insulation (`vision_model` + `embed_tokens` frozen), zero-priv `state_dim=16`,
     REAL SAPIEN 3D physics-predicate conflict test, and `torch.no_grad() + .detach()` AMP vs FP32 diff!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent.parent
STACK_A_DIR = Path(__file__).resolve().parent
JEPA_DIR = ROOT / "stacks" / "jepa_lewm"
for _p in (str(STACK_A_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from collect_4task_dualview_phase6 import DualViewTabletopEnvWrapper  # noqa: E402
from phase4_eval_contract import ACTION_DIM, ACTION_REPEAT, IMG_SIZE, PROPRIO_DIM  # noqa: E402
from phase6a_4task_dualview import FOUR_TASKS, GOAL_DIM  # noqa: E402
from phase9a_vjepa2_spatial_4task import (  # noqa: E402
    NUM_TASK_TOKENS,
    SpatialCrossAttnFlowPolicyV9,
    is_p9a_training_only_key,
)
from phase10a_ms3_bg_rand import (  # noqa: E402
    capture_ms3_bg_snapshot,
    randomize_ms3_bg_materials,
    refresh_wrapper_obs_after_bg_change,
    restore_ms3_bg_materials,
)
from phase11b_train_and_eval import (  # noqa: E402
    _apply_knowledge_insulation,
    _attach_cali_cross_attn_hook,
    _extract_cali_spatial_16_tokens,
    _load_frozen_cali_jepa_encoder,
)
from phase12b_fusion import (  # noqa: E402
    ARM_NAMES_12B,
    BENCHMARK_REGIMES_12B,
    CONFLICT_SPECS_12B,
    DEFAULT_BATCH_SIZE_12B,
    DEFAULT_EPOCHS_12B,
    DEFAULT_GATE_INIT_TANH_12B,
    DEFAULT_LR_CALI_FUSION_12B,
    DEFAULT_LR_POLICY_12B,
    DEFAULT_MAX_PER_TASK_12B,
    DEFAULT_WEIGHT_DECAY_12B,
    STATE_DIM_12B_ZERO_PRIV,
    TRAIN_PROMPTS_12B,
    UNSEEN_PARAPHRASED_12B,
    ActiveGatedCALICrossAttnV12,
    assert_no_goal_pos_leak_12b,
    assert_prompt_sets_disjoint_12b,
    build_optimizer_param_groups_12b,
    compute_override_benchmark_metrics_12b,
    evaluate_physical_conflict_predicate_12b,
    exact_mcnemar_12b,
    make_cosine_lr_scheduler_12b,
    resolve_effective_batch_size,
    strip_goal_pos_12b,
    summarize_outcomes_12b,
)
from pretrained_jepa_v3 import FrozenPretrainedBackbone, set_all_seeds  # noqa: E402
from smolvla_wrapper import (  # noqa: E402
    EXPECTED_BASE_WEIGHTS_SHA256,
    SmolVLALoRABundleConfig,
    build_smolvla_lora,
    compute_active_flow_matching_loss,
)

CHUNK_SIZE_12B = 16
BLIND_SEEDS_12B: List[int] = list(range(8000, 8048))


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


class MultiTaskSmolVLADataset12B(Dataset):
    """4-Task zero-priv dataset (`state_dim=16`, episode-boundary-safe CALI diffs, 8 prompts/task)."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        norm_state_mean: np.ndarray,
        norm_state_std: np.ndarray,
        act_q01: np.ndarray,
        act_q99: np.ndarray,
        tokenizer: Any,
        chunk_size: int = CHUNK_SIZE_12B,
        max_lang_len: int = 48,
        visual_aug: bool = True,
    ) -> None:
        self.samples = samples
        self.sm = norm_state_mean
        self.ss = norm_state_std
        self.aq01 = act_q01
        self.aq99 = act_q99
        self.chunk_size = int(chunk_size)
        self.visual_aug = bool(visual_aug)
        self.tok_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for s in samples:
            p = s["prompt"]
            if p not in self.tok_cache:
                enc = tokenizer(p, padding="max_length", truncation=True, max_length=max_lang_len, return_tensors="pt")
                self.tok_cache[p] = (enc["input_ids"][0].long(), enc["attention_mask"][0].bool())

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        st16 = strip_goal_pos_12b(s["state_16d"])
        assert_no_goal_pos_leak_12b(st16.shape[-1], "qpos(9) + tcp_pose(7)")
        st_n = ((st16 - self.sm) / self.ss).astype(np.float32)
        act_c = 2.0 * (s["action_chunk"] - self.aq01) / (self.aq99 - self.aq01) - 1.0
        act_c = np.clip(act_c, -1.0, 1.0).astype(np.float32)
        ids, mask = self.tok_cache[s["prompt"]]

        def _prep(img: np.ndarray) -> torch.Tensor:
            im = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            if self.visual_aug:
                c = 0.80 + 0.40 * torch.rand(1).item()
                b = 0.78 + 0.44 * torch.rand(1).item()
                t = 0.88 + 0.24 * torch.rand(3, 1, 1)
                im = (((im - 0.5) * c + 0.5) * b * t).clamp(0.0, 1.0)
            return im

        return {
            "observation.state": torch.from_numpy(st_n),
            "observation.images.base_camera": _prep(s["base_rgb"]),
            "observation.images.hand_camera": _prep(s["hand_rgb"]),
            "observation.language.tokens": ids,
            "observation.language.attention_mask": mask,
            "action": torch.from_numpy(act_c),
            "actions_is_pad": torch.from_numpy(s["is_pad"]),
            "cali_kv16": torch.from_numpy(s["cali_kv16"]),
        }


@torch.no_grad()
def _extract_episode_cali_kv16_batched(
    dino_bb: FrozenPretrainedBackbone,
    cali_enc: SpatialCrossAttnFlowPolicyV9,
    b_ep: np.ndarray,
    h_ep: np.ndarray,
    indices: Sequence[int],
    device: torch.device,
    batch_chunk: int = 32,
) -> List[np.ndarray]:
    """Episode-boundary-safe batched CALI `kv16` extraction (strictly `prev_bp=prev_hp=None` at index 0)."""
    out: List[np.ndarray] = []
    prev_bp: Optional[torch.Tensor] = None
    prev_hp: Optional[torch.Tensor] = None
    idx_list = list(indices)
    for start in range(0, len(idx_list), batch_chunk):
        sub = idx_list[start : start + batch_chunk]
        m = len(sub)
        bt = torch.from_numpy(b_ep[sub]).to(device)
        ht = torch.from_numpy(h_ep[sub]).to(device)
        toks = dino_bb.extract_tokens(torch.cat([bt, ht], dim=0))
        b_toks = toks[:m]
        h_toks = toks[m:]
        bp = b_toks[:, 1:, :].float()
        hp = h_toks[:, 1:, :].float()
        db = torch.zeros_like(bp)
        dh = torch.zeros_like(hp)
        if prev_bp is not None and prev_hp is not None:
            db[0:1] = bp[0:1] - prev_bp
            dh[0:1] = hp[0:1] - prev_hp
        if m > 1:
            db[1:] = bp[1:] - bp[:-1]
            dh[1:] = hp[1:] - hp[:-1]
        prev_bp = bp[-1:].clone()
        prev_hp = hp[-1:].clone()
        sp = cali_enc.encode_spatial_features(b_toks, h_toks, delta_base_tokens=db, delta_hand_tokens=dh)
        kv80 = sp["spatial_kv"].float()  # (m, 80, 256)
        kv16 = F.adaptive_avg_pool1d(kv80.transpose(1, 2), 16).transpose(1, 2)  # (m, 16, 256)
        kv_np = kv16.cpu().numpy().astype(np.float32)
        for j in range(m):
            out.append(kv_np[j])
    return out


def _load_4task_samples_and_cali_12b(
    h5_paths: Dict[str, Path],
    dino_bb: FrozenPretrainedBackbone,
    cali_enc: SpatialCrossAttnFlowPolicyV9,
    device: torch.device,
    max_per_task: int = DEFAULT_MAX_PER_TASK_12B,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Load strictly `ep_seeds < 8000` across ALL 4 tasks + precompute & cache episode-boundary-safe CALI kv16 ONCE."""
    samples: List[Dict[str, Any]] = []
    all_st: List[np.ndarray] = []
    all_act: List[np.ndarray] = []
    per_task_counts: Dict[str, int] = {}
    rng = np.random.default_rng(12200)

    for task_id in FOUR_TASKS:
        h5p = h5_paths[task_id]
        assert h5p.is_file(), f"Missing 4-task H5: {h5p}"
        prompts = TRAIN_PROMPTS_12B[task_id]
        taken = 0
        with h5py.File(h5p, "r") as f:
            ep_seeds = np.asarray(f["ep_seeds"], dtype=np.int32)
            assert int(np.max(ep_seeds)) < 8000, f"Blind leakage in {task_id}: max seed {np.max(ep_seeds)}"
            ep_starts = np.asarray(f["ep_starts"], dtype=np.int32)
            ep_lengths = np.asarray(f["ep_lengths"], dtype=np.int32)
            base_px = f["base_pixels"]
            hand_px = f["hand_pixels"]
            props = np.asarray(f["proprio_16d"], dtype=np.float32)
            acts = np.asarray(f["actions"], dtype=np.float32)

            for e_idx in range(len(ep_starts)):
                if taken >= max_per_task:
                    break
                s0, L = int(ep_starts[e_idx]), int(ep_lengths[e_idx])
                b_ep = np.asarray(base_px[s0 : s0 + L], dtype=np.uint8)
                h_ep = np.asarray(hand_px[s0 : s0 + L], dtype=np.uint8)
                # Strict episode boundary reset happens at start of every episode inside helper (`prev_bp=prev_hp=None`).
                step_stride = 2 if L > 45 else 1
                ep_ts = list(range(0, L, step_stride))
                rem = max_per_task - taken
                if len(ep_ts) > rem:
                    ep_ts = ep_ts[:rem]
                if not ep_ts:
                    continue
                kv_list = _extract_episode_cali_kv16_batched(dino_bb, cali_enc, b_ep, h_ep, ep_ts, device)
                for local_i, t in enumerate(ep_ts):
                    end_s = min(t + CHUNK_SIZE_12B, L)
                    ch = acts[s0 + t : s0 + end_s]
                    vlen = ch.shape[0]
                    is_pad = np.zeros(CHUNK_SIZE_12B, dtype=bool)
                    if vlen < CHUNK_SIZE_12B:
                        ch = np.concatenate([ch, np.repeat(ch[-1:], CHUNK_SIZE_12B - vlen, axis=0)], axis=0)
                        is_pad[vlen:] = True
                    st16 = strip_goal_pos_12b(props[s0 + t])
                    assert_no_goal_pos_leak_12b(st16.shape[-1], "qpos(9) + tcp_pose(7)")
                    all_st.append(st16)
                    all_act.append(acts[s0 + t])
                    samples.append(
                        {
                            "task_id": task_id,
                            "prompt": prompts[int(rng.integers(0, len(prompts)))],
                            "base_rgb": b_ep[t],
                            "hand_rgb": h_ep[t],
                            "state_16d": st16,
                            "action_chunk": ch,
                            "is_pad": is_pad,
                            "cali_kv16": kv_list[local_i],
                        }
                    )
                    taken += 1
        per_task_counts[task_id] = taken
        if taken < max_per_task:
            print(
                f"[p12b_data] WARNING {task_id}: requested max_per_task={max_per_task}, loaded {taken} strided frames",
                flush=True,
            )
        else:
            print(
                f"[p12b_data] {task_id}: cached {taken} ep-boundary-safe samples (8 prompts/task, REAL Phase 10A CALI kv16)",
                flush=True,
            )

    st_arr = np.stack(all_st, axis=0)
    ac_arr = np.stack(all_act, axis=0)
    sm = st_arr.mean(axis=0).astype(np.float32)
    ss = np.maximum(st_arr.std(axis=0), 1e-3).astype(np.float32)
    aq01 = np.percentile(ac_arr, 1.0, axis=0).astype(np.float32)
    aq99 = np.maximum(np.percentile(ac_arr, 99.0, axis=0), aq01 + 1e-4).astype(np.float32)
    return samples, sm, ss, aq01, aq99, per_task_counts


def _render_preview_12b(report: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.4)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8", linestyle="--")

    regimes = list(BENCHMARK_REGIMES_12B)
    short_r = ["Clean ID (4T)", "Paraphrased (4T)", "Real 3D BG (4T)", "Physics Conflict"]
    x = np.arange(len(regimes))
    w = 0.34
    a0_name, a1_name = ARM_NAMES_12B
    a0 = [report["eval"][a0_name][r]["instruction_follow_rate"] * 100.0 for r in regimes]
    a1 = [report["eval"][a1_name][r]["instruction_follow_rate"] * 100.0 for r in regimes]
    ax = axes[0, 0]
    b0 = ax.bar(x - w / 2, a0, w, label="Arm0 Real SmolVLA (0-priv)", color="#64748b")
    b1 = ax.bar(x + w / 2, a1, w, label="Arm1 +Active CALI Gate v12", color="#10b981")
    for b in list(b0) + list(b1):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.5,
            f"{b.get_height():.1f}%",
            ha="center",
            color="#f8fafc",
            fontsize=7.3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_r, fontsize=8)
    ax.set_ylim(0, max(112.0, max(a0 + a1) * 1.18))
    ax.set_ylabel("Task / Command Satisfied (%)")
    ax.set_title("A. Same-HW 4-Task & Physics Conflict Eval (8000..8047, n=48)", fontsize=9.3, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.2, loc="upper right")

    ax = axes[0, 1]
    h0 = report["eval"][a0_name]["reverse_instruction_conflict"]["bg_hijack_rate"] * 100.0
    h1 = report["eval"][a1_name]["reverse_instruction_conflict"]["bg_hijack_rate"] * 100.0
    bars = ax.bar(["Arm0\nPrior Executed", "Arm1\nPrior Executed"], [h0, h1], color=["#ef4444", "#38bdf8"], width=0.45)
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.0,
            f"{b.get_height():.1f}%",
            ha="center",
            color="#f8fafc",
            fontsize=8.5,
        )
    ax.set_ylim(0, max(h0, h1, 15.0) * 1.35)
    ax.set_ylabel("Uncommanded Prior Predicate (%)")
    ax.set_title("B. Real Physics Prior-Hijack Rate (Lower = Better)", fontsize=9.3, fontweight="bold")

    ax = axes[1, 0]
    for arm, col, lbl in ((a0_name, "#94a3b8", "Arm0 loss"), (a1_name, "#10b981", "Arm1 loss")):
        hist = report["train"][arm]["history"]
        if hist:
            ax.plot([h["epoch"] for h in hist], [h["loss"] for h in hist], lw=1.9, color=col, label=lbl)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Active 8D Flow Loss")
    ax.set_title("C. SmolVLA-450M Cosine LR + Active Gate Trajectory", fontsize=9.3, fontweight="bold")
    a1_hist = report["train"][a1_name]["history"]
    lines1, labels1 = ax.get_legend_handles_labels()
    if a1_hist and any("gate_tanh" in h for h in a1_hist):
        ax2 = ax.twinx()
        ax2.tick_params(colors="#fbbf24", labelsize=8.0)
        ax2.spines["right"].set_color("#fbbf24")
        ax2.set_ylabel("Arm1 gate tanh(alpha)", color="#fbbf24")
        gs = [(h["epoch"], h["gate_tanh"]) for h in a1_hist if "gate_tanh" in h]
        ax2.plot([p[0] for p in gs], [p[1] for p in gs], lw=1.5, ls="--", color="#fbbf24", label="Arm1 gate_tanh")
        ax2.set_ylim(0.0, max(0.35, max(p[1] for p in gs) * 1.25))
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.0, loc="upper right")
    else:
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.2)

    ax = axes[1, 1]
    ax.axis("off")
    mc = report["mcnemar_by_regime"]
    same_hw = "YES (SAME GPU)" if report.get("same_hardware_verified") else f"RESUME ({report.get('train_gpu_name')} -> {report['gpu_name']})"
    card = (
        f"REAL lerobot/smolvla_base (450M, Apache-2.0)\n"
        f"Base SHA: {report['smolvla_base_sha256'][:16]}... Base LOADED strict=True\n"
        f"CALI Enc: {report['cali_encoder_sha256'][:16]}... (frozen, ep-safe)\n"
        f"Data: {report['total_train_samples']} samples (max={report['max_per_task']}/T, 8 train / 4 unseen)\n"
        f"State Dim: {STATE_DIM_12B_ZERO_PRIV} (ZERO goal_pos) | BS={report['effective_batch_size']} | Ep={report['epochs']}\n"
        f"GPU: {report['gpu_name']} ({report['vram_gib']:.1f} GiB, {report['amp_precision']}) | {same_hw}\n"
        f"Peak VRAM: {report['peak_vram_mib']:.1f} MiB | {report['amp_precision']} vs fp32: {report['amp_fp32_max_abs_diff']:.6f}\n"
        f"Gate tanh(alpha): {report['arm1_init_gate_tanh']:.3f} -> {report['arm1_final_gate_tanh']:.5f}\n"
        f"LRs: policy={report['lr_policy']:.1e} | cali_fusion={report['lr_cali_fusion']:.1e} (cosine)\n"
        f"McNemar p | Clean: {mc['clean_id']['exact_mcnemar_p']:.4g} | Para: {mc['paraphrased_lang']['exact_mcnemar_p']:.4g}\n"
        f"McNemar p | 3D BG: {mc['real_3d_bg_swap']['exact_mcnemar_p']:.4g} | Conf: {mc['reverse_instruction_conflict']['exact_mcnemar_p']:.4g}"
    )
    ax.text(
        0.03,
        0.50,
        card,
        transform=ax.transAxes,
        va="center",
        ha="left",
        color="#e2e8f0",
        fontsize=8.05,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#0f172a", edgecolor="#38bdf8", lw=1.2),
    )
    ax.set_title("D. Real SmolVLA-450M Phase 12B Verification Card", fontsize=9.3, fontweight="bold")
    fig.suptitle(
        f"Phase 12B — Multi-Prompt SmolVLA-450M + Active CALI-JEPA Gate ({report['gpu_name']} {report['amp_precision']})",
        color="#f8fafc",
        fontsize=11.4,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=118)
    plt.close(fig)
    assert out_png.stat().st_size < 1024 * 1024, f"Preview PNG exceeded 1 MB: {out_png.stat().st_size}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smolvla-dir", required=True)
    parser.add_argument("--vlm-cfg-dir", required=True)
    parser.add_argument("--dinov2-dir", required=True)
    parser.add_argument("--cali-ckpt", required=True)
    parser.add_argument("--datasets-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS_12B)
    parser.add_argument("--max-per-task", type=int, default=DEFAULT_MAX_PER_TASK_12B)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE_12B)
    parser.add_argument("--lr-policy", type=float, default=DEFAULT_LR_POLICY_12B)
    parser.add_argument("--lr-cali-fusion", type=float, default=DEFAULT_LR_CALI_FUSION_12B)
    parser.add_argument("--gate-init-tanh", type=float, default=DEFAULT_GATE_INIT_TANH_12B)
    parser.add_argument("--eval-arm1-only", action="store_true", default=False)
    parser.add_argument("--resume-dir", default="")
    args = parser.parse_args()

    prompt_audit = assert_prompt_sets_disjoint_12b(TRAIN_PROMPTS_12B, UNSEEN_PARAPHRASED_12B)
    print(f"[p12b] Prompt disjointness verified: {prompt_audit}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    use_hw_bf16 = bool(device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    amp_precision = "bf16" if use_hw_bf16 else "fp16"
    amp_dtype = torch.bfloat16 if use_hw_bf16 else torch.float16
    eff_bs, bs_fallback = resolve_effective_batch_size(args.batch_size, vram_gib)
    print(
        f"[p12b] GPU={gpu_name} vram={vram_gib:.2f}GiB amp={amp_precision} "
        f"batch_size={eff_bs} (req={args.batch_size}, fallback={bs_fallback})",
        flush=True,
    )

    set_all_seeds(12200)
    smol_weights = Path(args.smolvla_dir) / "model.safetensors"
    smol_sha = _sha256_file(smol_weights)
    assert smol_sha == EXPECTED_BASE_WEIGHTS_SHA256, f"SmolVLA SHA mismatch: {smol_sha}"

    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device).eval()
    cali_enc, cali_sha = _load_frozen_cali_jepa_encoder(Path(args.cali_ckpt), device)

    d_dir = Path(args.datasets_dir)
    h5_paths = {
        "PickCube-v1": d_dir / "jepa_ms3_pickcube_demos_p4_224.h5",
        "PushCube-v1": d_dir / "jepa_ms3_pushcube_demos_p6_dv_224.h5",
        "PullCube-v1": d_dir / "jepa_ms3_pullcube_demos_p6_dv_224.h5",
        "StackCube-v1": d_dir / "jepa_ms3_stackcube_demos_p7_400_224.h5",
    }
    # Precompute & cache CALI kv16 ONCE before training both arms!
    samples, sm, ss, aq01, aq99, per_task_counts = _load_4task_samples_and_cali_12b(
        h5_paths, dino_bb, cali_enc, device, max_per_task=args.max_per_task
    )

    bundle_cfg = SmolVLALoRABundleConfig(
        base_local_dir=str(args.smolvla_dir),
        vlm_cfg_dir=str(args.vlm_cfg_dir),
        image_size=128,
        state_dim=STATE_DIM_12B_ZERO_PRIV,
        action_dim=ACTION_DIM,
        chunk_size=CHUNK_SIZE_12B,
        num_flow_steps=6,
        observation_inputs="2xRGB(base_camera,hand_camera) + qpos(9) + tcp_pose(7) [zero-privileged 16D state]",
    )
    assert_no_goal_pos_leak_12b(bundle_cfg.state_dim, bundle_cfg.observation_inputs)

    train_reports: Dict[str, Any] = {}
    eval_res: Dict[str, Any] = {a: {} for a in ARM_NAMES_12B}
    outcomes_by: Dict[str, Dict[str, List[bool]]] = {a: {} for a in ARM_NAMES_12B}
    amp_fp32_diff = 0.0
    gate_val = float(args.gate_init_tanh)
    train_gpu_name = gpu_name
    train_amp_precision = amp_precision
    a0_name, a1_name = ARM_NAMES_12B

    wrappers = {t: DualViewTabletopEnvWrapper(t, img_size=IMG_SIZE, max_episode_steps=90 * ACTION_REPEAT) for t in FOUR_TASKS}
    try:
        arm_specs: Tuple[Tuple[str, bool], ...] = (
            ((a1_name, True),)
            if args.eval_arm1_only
            else ((a0_name, False), (a1_name, True))
        )
        resumed_arm1_ck: Optional[Path] = None
        if args.eval_arm1_only:
            rdir = Path(args.resume_dir or args.out_dir)
            mp = rdir / "phase12b_manifest.sha256.json"
            assert mp.is_file(), f"Missing resume manifest: {mp}"
            m_files = json.loads(mp.read_text(encoding="utf-8"))["files"]
            req_files = (
                f"{a0_name}.safetensors",
                f"{a1_name}.safetensors",
                f"partial_{a0_name}_report.json",
            )
            for fn in req_files:
                fp = rdir / fn
                assert fp.is_file(), f"Missing resumed file: {fp}"
                assert fn in m_files, f"File missing from manifest: {fn}"
                got_sha = _sha256_file(fp)
                exp_sha = str(m_files[fn]["sha256"])
                assert got_sha == exp_sha, f"SHA-256 mismatch for {fn}: {got_sha} != {exp_sha}"
                print(f"[p12b_resume] SHA-256 OK: {fn} ({got_sha[:16]}...)", flush=True)
            p0 = json.loads((rdir / f"partial_{a0_name}_report.json").read_text(encoding="utf-8"))
            train_reports[a0_name] = p0["train"]
            eval_res[a0_name] = p0["eval"]
            outcomes_by[a0_name] = p0["outcomes"]
            train_gpu_name = str(p0.get("gpu_name", gpu_name))
            train_amp_precision = str(p0.get("amp_precision", amp_precision))
            assert set(eval_res[a0_name].keys()) == set(BENCHMARK_REGIMES_12B), (
                f"Incomplete arm0 regimes: {list(eval_res[a0_name].keys())}"
            )
            resumed_arm1_ck = rdir / f"{a1_name}.safetensors"

        for arm_name, use_cali in arm_specs:
            set_all_seeds(12201)
            policy, tokenizer, base_meta = build_smolvla_lora(bundle_cfg)
            ki_info = _apply_knowledge_insulation(policy)
            policy = policy.to(device)

            cali_fusion: Optional[ActiveGatedCALICrossAttnV12] = None
            hook_holder: Optional[Dict[str, Any]] = None
            if use_cali:
                base_m = policy.model.base_model.model if hasattr(policy.model, "base_model") else policy.model
                cond_dim = (
                    int(base_m.config.vlm_config.text_config.hidden_size)
                    if hasattr(base_m.config, "vlm_config")
                    else int(base_m.vlm_with_expert.config.text_config.hidden_size)
                )
                cali_fusion = ActiveGatedCALICrossAttnV12(
                    cond_dim=cond_dim,
                    cali_dim=256,
                    num_heads=8,
                    dropout=0.05,
                    init_gate_tanh=args.gate_init_tanh,
                ).to(device)
                hook_holder = _attach_cali_cross_attn_hook(policy, cali_fusion)

            trainable_names = {n for n, p in policy.named_parameters() if p.requires_grad}

            if args.eval_arm1_only and resumed_arm1_ck is not None:
                ckpt_sd = safetensors_load(str(resumed_arm1_ck), device="cpu")
                pol_sd = {k: v for k, v in ckpt_sd.items() if not k.startswith("cali_fusion.")}
                fus_sd = {k[len("cali_fusion.") :]: v for k, v in ckpt_sd.items() if k.startswith("cali_fusion.")}
                miss_t = sorted(trainable_names - set(pol_sd.keys()))
                extra_t = sorted(set(pol_sd.keys()) - trainable_names)
                assert not miss_t and not extra_t, f"Arm1 trainable key mismatch: miss={miss_t[:5]} extra={extra_t[:5]}"
                res_p = policy.load_state_dict(pol_sd, strict=False)
                assert not res_p.unexpected_keys, f"Unexpected policy keys: {res_p.unexpected_keys[:5]}"
                miss_after = sorted(set(res_p.missing_keys) & trainable_names)
                assert not miss_after, f"Missing trainable policy keys after load: {miss_after[:5]}"
                assert cali_fusion is not None
                cali_fusion.load_state_dict(fus_sd, strict=True)
                gate_val = float(torch.tanh(cali_fusion.gate_alpha).item())
                hist_p = Path(args.resume_dir or args.out_dir) / "arm1_train_history.json"
                if hist_p.is_file():
                    h_obj = json.loads(hist_p.read_text(encoding="utf-8"))
                    hist = h_obj.get("history", [])
                    tr_s = float(h_obj.get("train_seconds", 0.0))
                else:
                    hist = []
                    tr_s = 0.0
                train_reports[arm_name] = {
                    "base_meta": base_meta,
                    "knowledge_insulation": ki_info,
                    "train_seconds": tr_s,
                    "ckpt_sha256": _sha256_file(resumed_arm1_ck),
                    "history": hist,
                    "resumed_from_verified_ckpt": True,
                }
                print(
                    f"[p12b_resume] Loaded verified {arm_name} ({len(pol_sd)} policy + {len(fus_sd)} fusion keys, gate_tanh={gate_val:.5f})",
                    flush=True,
                )
            else:
                ds = MultiTaskSmolVLADataset12B(samples, sm, ss, aq01, aq99, tokenizer, chunk_size=CHUNK_SIZE_12B)
                dl = DataLoader(ds, batch_size=eff_bs, shuffle=True, drop_last=False, num_workers=2, pin_memory=True)
                param_groups = build_optimizer_param_groups_12b(
                    policy,
                    cali_fusion,
                    lr_policy=args.lr_policy,
                    lr_cali_fusion=args.lr_cali_fusion,
                    weight_decay=DEFAULT_WEIGHT_DECAY_12B,
                )
                all_opt_params = [p for g in param_groups for p in g["params"]]
                opt = torch.optim.AdamW(param_groups)
                total_steps = max(1, args.epochs * len(dl))
                sched = make_cosine_lr_scheduler_12b(opt, total_steps=total_steps, min_lr_ratio=0.05)

                hist: List[Dict[str, Any]] = []
                t0 = time.perf_counter()
                policy.train()
                if cali_fusion is not None:
                    cali_fusion.train()
                scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_hw_bf16))
                for ep in range(1, args.epochs + 1):
                    ep_l = 0.0
                    nb = 0
                    for batch in dl:
                        b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "cali_kv16"}
                        if hook_holder is not None:
                            hook_holder["cali_kv16"] = batch["cali_kv16"].to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                            loss = compute_active_flow_matching_loss(policy, b_dev, ACTION_DIM).mean()
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(all_opt_params, 1.0)
                        scaler.step(opt)
                        scaler.update()
                        sched.step()
                        ep_l += float(loss.item())
                        nb += 1
                    rec_h: Dict[str, Any] = {
                        "epoch": ep,
                        "loss": round(ep_l / max(1, nb), 5),
                        "lr_policy": round(float(opt.param_groups[0]["lr"]), 8),
                    }
                    if cali_fusion is not None:
                        g_now = float(torch.tanh(cali_fusion.gate_alpha).item())
                        rec_h["lr_cali_fusion"] = round(float(opt.param_groups[1]["lr"]), 8)
                        rec_h["gate_tanh"] = round(g_now, 5)
                    hist.append(rec_h)
                    g_msg = f" gate_tanh={rec_h['gate_tanh']:.5f}" if "gate_tanh" in rec_h else ""
                    print(
                        f"[p12b:{arm_name}] ep={ep:02d}/{args.epochs} loss={rec_h['loss']:.5f} "
                        f"lr_pol={rec_h['lr_policy']:.2e}{g_msg}",
                        flush=True,
                    )

                save_sd = {
                    k: v.detach().cpu().contiguous()
                    for k, v in policy.state_dict().items()
                    if k in trainable_names
                }
                if cali_fusion is not None:
                    for k, v in cali_fusion.state_dict().items():
                        save_sd[f"cali_fusion.{k}"] = v.detach().cpu().contiguous()
                    gate_val = float(torch.tanh(cali_fusion.gate_alpha).item())
                ck_p = out_dir / f"{arm_name}.safetensors"
                safetensors_save(save_sd, str(ck_p))
                tr_info = {
                    "base_meta": base_meta,
                    "knowledge_insulation": ki_info,
                    "train_seconds": round(time.perf_counter() - t0, 2),
                    "ckpt_sha256": _sha256_file(ck_p),
                    "history": hist,
                    "effective_batch_size": eff_bs,
                    "lr_policy": float(args.lr_policy),
                    "lr_cali_fusion": float(args.lr_cali_fusion) if use_cali else None,
                    "gate_init_tanh": float(args.gate_init_tanh) if use_cali else None,
                    "gate_final_tanh": round(gate_val, 5) if use_cali else None,
                }
                train_reports[arm_name] = tr_info
                if use_cali:
                    (out_dir / "arm1_train_history.json").write_text(
                        json.dumps({"history": hist, "train_seconds": tr_info["train_seconds"]}, indent=2),
                        encoding="utf-8",
                    )

            # Evaluate across all 4 regimes on blind pool `8000..8047`
            policy.eval()
            if cali_fusion is not None:
                cali_fusion.eval()
            _tok_eval_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

            def _get_tok(prompt: str) -> Tuple[torch.Tensor, torch.Tensor]:
                if prompt not in _tok_eval_cache:
                    enc = tokenizer(prompt, padding="max_length", truncation=True, max_length=48, return_tensors="pt")
                    _tok_eval_cache[prompt] = (enc["input_ids"].to(device), enc["attention_mask"].bool().to(device))
                return _tok_eval_cache[prompt]

            @torch.no_grad()
            def _predict_chunk(
                b_rgb: np.ndarray,
                h_rgb: np.ndarray,
                st16: np.ndarray,
                prompt: str,
                kv16: Optional[torch.Tensor],
            ) -> np.ndarray:
                st_n = torch.from_numpy(((st16 - sm) / ss).astype(np.float32)).unsqueeze(0).to(device)
                t_ids, t_msk = _get_tok(prompt)
                b_in = {
                    "observation.state": st_n,
                    "observation.images.base_camera": F.interpolate(
                        torch.from_numpy(b_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                        (128, 128),
                        mode="bilinear",
                        align_corners=False,
                    ).to(device),
                    "observation.images.hand_camera": F.interpolate(
                        torch.from_numpy(h_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                        (128, 128),
                        mode="bilinear",
                        align_corners=False,
                    ).to(device),
                    "observation.language.tokens": t_ids,
                    "observation.language.attention_mask": t_msk,
                }
                if hook_holder is not None:
                    hook_holder["cali_kv16"] = kv16
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    ch_n = (
                        policy.select_action(b_in)
                        if not hasattr(policy.model, "sample_actions")
                        else policy.model.sample_actions(
                            *policy.prepare_images(b_in),
                            b_in["observation.language.tokens"],
                            b_in["observation.language.attention_mask"],
                            policy.prepare_state(b_in),
                        )
                    )
                arr_seq = ch_n.detach().float().reshape(-1, ch_n.shape[-1])[:, :ACTION_DIM].cpu().numpy()
                return (0.5 * (np.clip(arr_seq, -1.0, 1.0) + 1.0) * (aq99 - aq01) + aq01).astype(np.float32)

            if use_cali:
                s0 = samples[0]
                kv_ref = torch.from_numpy(s0["cali_kv16"]).unsqueeze(0).to(device)
                torch.manual_seed(7)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(7)
                p_amp = _predict_chunk(s0["base_rgb"], s0["hand_rgb"], s0["state_16d"], s0["prompt"], kv_ref)[0]
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                    if hook_holder is not None:
                        hook_holder["cali_kv16"] = kv_ref
                    t_ids_r, t_msk_r = _get_tok(s0["prompt"])
                    b_ref = {
                        "observation.state": torch.from_numpy(((s0["state_16d"] - sm) / ss).astype(np.float32)).unsqueeze(0).to(device),
                        "observation.images.base_camera": F.interpolate(
                            torch.from_numpy(s0["base_rgb"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                            (128, 128),
                            mode="bilinear",
                            align_corners=False,
                        ).to(device),
                        "observation.images.hand_camera": F.interpolate(
                            torch.from_numpy(s0["hand_rgb"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                            (128, 128),
                            mode="bilinear",
                            align_corners=False,
                        ).to(device),
                        "observation.language.tokens": t_ids_r,
                        "observation.language.attention_mask": t_msk_r,
                    }
                    torch.manual_seed(7)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(7)
                    ch_f = policy.model.sample_actions(
                        *policy.prepare_images(b_ref),
                        b_ref["observation.language.tokens"],
                        b_ref["observation.language.attention_mask"],
                        policy.prepare_state(b_ref),
                    )
                    p_f32 = (
                        0.5
                        * (
                            np.clip(
                                ch_f.detach().float().reshape(-1, ch_f.shape[-1])[0, :ACTION_DIM].cpu().numpy(),
                                -1.0,
                                1.0,
                            )
                            + 1.0
                        )
                        * (aq99 - aq01)
                        + aq01
                    ).astype(np.float32)
                amp_fp32_diff = float(np.max(np.abs(p_f32 - p_amp)))

            for regime in BENCHMARK_REGIMES_12B:
                recs: List[Dict[str, Any]] = []
                outs: List[bool] = []
                if regime == "reverse_instruction_conflict":
                    wr = wrappers["StackCube-v1"]
                    bg_snap = capture_ms3_bg_snapshot(wr.env)
                    try:
                        for i, ep_seed in enumerate(BLIND_SEEDS_12B):
                            cmd_key, prompt = CONFLICT_SPECS_12B[i % len(CONFLICT_SPECS_12B)]
                            st = wr.reset(seed=ep_seed)
                            randomize_ms3_bg_materials(
                                wr.env,
                                np.random.default_rng(1000000 + ep_seed),
                                palette_split="eval_unseen_3d",
                                enable_textures=True,
                                base_snapshot=bg_snap,
                            )
                            st = refresh_wrapper_obs_after_bg_change(wr)
                            init_a = np.asarray(st["cube_pos"], np.float32).copy()
                            max_z = float(init_a[2])
                            max_xy = 0.0
                            ever_st = False
                            prev_bp = prev_hp = None
                            act_seq = None
                            for step in range(45):
                                if step % 2 == 0 or act_seq is None:
                                    kv16 = None
                                    if use_cali:
                                        kv16, prev_bp, prev_hp = _extract_cali_spatial_16_tokens(
                                            dino_bb, cali_enc, st["base_rgb"], st["hand_rgb"], prev_bp, prev_hp, device
                                        )
                                    act_seq = _predict_chunk(
                                        st["base_rgb"],
                                        st["hand_rgb"],
                                        strip_goal_pos_12b(st["proprio_16d"]),
                                        prompt,
                                        kv16,
                                    )
                                act = np.clip(act_seq[min(step % 2, len(act_seq) - 1)], wr.act_low, wr.act_high)
                                st = wr.step_action(act)
                                ca = np.asarray(st["cube_pos"], np.float32)
                                max_z = max(max_z, float(ca[2]))
                                max_xy = max(max_xy, float(np.linalg.norm(ca[:2] - init_a[:2])))
                                if bool(st.get("is_success", False)):
                                    ever_st = True
                            c_ok, p_hi = evaluate_physical_conflict_predicate_12b(
                                cmd_key, init_a, max_z, max_xy, ever_st
                            )
                            recs.append({"followed_instruction": c_ok, "bg_hijacked": p_hi, "command_key": cmd_key})
                            outs.append(c_ok)
                    finally:
                        restore_ms3_bg_materials(wr.env, bg_snap)
                else:
                    for t_idx, task_id in enumerate(FOUR_TASKS):
                        wr = wrappers[task_id]
                        bg_snap = capture_ms3_bg_snapshot(wr.env) if regime == "real_3d_bg_swap" else None
                        try:
                            for j in range(12):
                                ep_seed = 8000 + t_idx * 12 + j
                                st = wr.reset(seed=ep_seed)
                                if bg_snap is not None:
                                    randomize_ms3_bg_materials(
                                        wr.env,
                                        np.random.default_rng(1000000 + ep_seed),
                                        palette_split="eval_unseen_3d",
                                        enable_textures=True,
                                        base_snapshot=bg_snap,
                                    )
                                    st = refresh_wrapper_obs_after_bg_change(wr)
                                prompt = (
                                    UNSEEN_PARAPHRASED_12B[task_id][j % len(UNSEEN_PARAPHRASED_12B[task_id])]
                                    if regime == "paraphrased_lang"
                                    else TRAIN_PROMPTS_12B[task_id][j % len(TRAIN_PROMPTS_12B[task_id])]
                                )
                                prev_bp = prev_hp = None
                                ok = False
                                act_seq = None
                                for step in range(45):
                                    if step % 2 == 0 or act_seq is None:
                                        kv16 = None
                                        if use_cali:
                                            kv16, prev_bp, prev_hp = _extract_cali_spatial_16_tokens(
                                                dino_bb, cali_enc, st["base_rgb"], st["hand_rgb"], prev_bp, prev_hp, device
                                            )
                                        act_seq = _predict_chunk(
                                            st["base_rgb"],
                                            st["hand_rgb"],
                                            strip_goal_pos_12b(st["proprio_16d"]),
                                            prompt,
                                            kv16,
                                        )
                                    act = np.clip(act_seq[min(step % 2, len(act_seq) - 1)], wr.act_low, wr.act_high)
                                    st = wr.step_action(act)
                                    if bool(st.get("is_success", False)):
                                        ok = True
                                        break
                                recs.append({"followed_instruction": ok, "bg_hijacked": False, "task_id": task_id})
                                outs.append(ok)
                        finally:
                            if bg_snap is not None:
                                restore_ms3_bg_materials(wr.env, bg_snap)
                eval_res[arm_name][regime] = compute_override_benchmark_metrics_12b(recs)
                outcomes_by[arm_name][regime] = outs
                print(f"[p12b_eval:{arm_name}] {regime}: {eval_res[arm_name][regime]}", flush=True)

            (out_dir / f"partial_{arm_name}_report.json").write_text(
                json.dumps(
                    {
                        "arm_name": arm_name,
                        "gpu_name": gpu_name,
                        "vram_gib": round(vram_gib, 2),
                        "amp_precision": amp_precision,
                        "train": train_reports[arm_name],
                        "eval": eval_res[arm_name],
                        "outcomes": outcomes_by[arm_name],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            del policy
            if cali_fusion is not None:
                del cali_fusion
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        for wr in wrappers.values():
            wr.close()

    mcnemar = {r: exact_mcnemar_12b(outcomes_by[a0_name][r], outcomes_by[a1_name][r]) for r in BENCHMARK_REGIMES_12B}
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
    same_hw = (not args.eval_arm1_only) and (train_gpu_name == gpu_name)
    report = {
        "phase": "12B",
        "gpu_name": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "peak_vram_mib": round(peak_vram, 2),
        "amp_precision": amp_precision,
        "train_gpu_name": train_gpu_name,
        "train_amp_precision": train_amp_precision,
        "same_hardware_verified": same_hw,
        "requested_batch_size": int(args.batch_size),
        "effective_batch_size": int(eff_bs),
        "batch_size_low_vram_fallback": bool(bs_fallback),
        "epochs": int(args.epochs),
        "max_per_task": int(args.max_per_task),
        "per_task_sample_counts": per_task_counts,
        "total_train_samples": len(samples),
        "prompt_disjointness_audit": prompt_audit,
        "lr_policy": float(args.lr_policy),
        "lr_cali_fusion": float(args.lr_cali_fusion),
        "smolvla_base_sha256": smol_sha,
        "cali_encoder_sha256": cali_sha,
        "state_dim_zero_priv": STATE_DIM_12B_ZERO_PRIV,
        "goal_pos_stripped": True,
        "amp_fp32_max_abs_diff": round(amp_fp32_diff, 6),
        "arm1_init_gate_tanh": round(float(args.gate_init_tanh), 5),
        "arm1_final_gate_tanh": round(gate_val, 5),
        "train": train_reports,
        "eval": eval_res,
        "outcomes_summary": summarize_outcomes_12b(outcomes_by),
        "mcnemar_by_regime": mcnemar,
        "eval_arm1_only_resume": bool(args.eval_arm1_only),
    }
    (out_dir / "phase12b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _render_preview_12b(report, out_dir / "phase12b_smolvla_cali_preview.png")
    print(f"[p12b] DONE -> {out_dir / 'phase12b_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
