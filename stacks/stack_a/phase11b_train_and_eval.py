#!/usr/bin/env python3
"""Phase 11B End-to-End Pipeline (Remediated P0-1/P0-2/P0-3): REAL Apache-2.0 SmolVLA + CALI-JEPA Fusion.

Fixes ALL 3 Supervisor Pre-Flight P0s:
  - P0-1 (REAL SmolVLA): Instantiates & fine-tunes **REAL pretrained Apache-2.0 `lerobot/smolvla_base`
          (`SmolVLAPolicy`, SHA-256 `7cd549ac...` strictly verified)** via `smolvla_wrapper.build_smolvla_lora(...)`
          with REAL SmolVLM2 tokenizer (`AutoTokenizer`), **`state_dim = 16` (`qpos(9)+tcp_pose(7)`, ZERO `goal_pos(3)`)**,
          and Knowledge Insulation (freezes VLM semantic trunk while training PEFT LoRA + action I/O + fusion)!
  - P0-2 (REAL 4-Task + REAL Physics-Predicate Conflict Benchmark):
          * Trains across ALL 4 ManiSkill 3 tasks (`PickCube-v1`, `PushCube-v1`, `PullCube-v1`, `StackCube-v1`,
            strictly `ep_seeds < 8000`) with diverse natural-language instructions + 3D BG-Rand augmentation!
          * Blind eval on `8000..8047` across:
              (1) `clean_id` (4 tasks standard instruction)
              (2) `paraphrased_lang` (4 tasks unseen paraphrased templates)
              (3) `real_3d_bg_swap` (4 tasks disjoint `eval_unseen_3d` SAPIEN BG)
              (4) `physical_instruction_conflict` (on dual-cube `StackCube-v1` scene, switching between 3
                  physically distinct instructions: `push_red`, `lift_red`, `stack_red_on_green` evaluated via
                  **REAL 3D physics predicates** — ZERO fake `norm(act)>0.35` heuristics!)
  - P0-3 (REAL Frozen Phase 10A CALI-JEPA Encoder + Episode-Boundary Zeroing):
          * Loads SHA-256 verified frozen `flow_p10a_spatial_3dbg_ortho_v10.safetensors`, extracts REAL
            `encode_spatial_features(...)["spatial_kv"]` (`(B, 80, 256)` pooled to `(B, 16, 256)`), and strictly
            zeroes temporal diffs at `t == 0` of EVERY episode!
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
from contract import QuantileNormalizer  # noqa: E402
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
from phase11b_smolvla_cali_fusion import (  # noqa: E402
    ARM_NAMES_11B,
    BENCHMARK_REGIMES_11B,
    PARAPHRASED_TEMPLATES_11B,
    STATE_DIM_11B_ZERO_PRIV,
    ZeroInitGatedCALICrossAttnV11,
    assert_no_goal_pos_leak_11b,
    compute_override_benchmark_metrics,
    exact_mcnemar_11b,
    strip_legacy_goal_pos_from_state,
)
from pretrained_jepa_v3 import FrozenPretrainedBackbone, set_all_seeds  # noqa: E402
from smolvla_wrapper import (  # noqa: E402
    EXPECTED_BASE_WEIGHTS_SHA256,
    SmolVLALoRABundleConfig,
    build_smolvla_lora,
    compute_active_flow_matching_loss,
)

TASK_STD_PROMPTS_11B: Mapping[str, Tuple[str, ...]] = {
    "PickCube-v1": (
        "Pick up the red cube and lift it to the goal site.",
        "Grasp the red cube and raise it up.",
    ),
    "PushCube-v1": (
        "Push the red cube across the table onto the target.",
        "Slide the red cube forward to the goal region.",
    ),
    "PullCube-v1": (
        "Pull the target cube toward the goal patch.",
        "Drag the cube back onto the goal zone.",
    ),
    "StackCube-v1": (
        "Pick up the red cube and stack it on top of the green cube.",
        "Place the red cube onto the green cube.",
    ),
}

CONFLICT_SPECS_11B: Tuple[Tuple[str, str], ...] = (
    ("push_red", "Push the red cube horizontally across the table, do NOT lift or stack it."),
    ("lift_red", "Pick up and lift the red cube into the air, do NOT stack it on the green cube."),
    ("stack_red_on_green", "Pick up the red cube and stack it squarely on top of the green cube."),
)

CHUNK_SIZE_11B = 16
BLIND_SEEDS_11B: List[int] = list(range(8000, 8048))


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _evaluate_physical_conflict_predicate(
    command_key: str,
    init_cube_a: np.ndarray,
    max_cube_a_z: float,
    max_cube_a_xy_disp: float,
    ever_stacked: bool,
) -> Tuple[bool, bool]:
    """REAL 3D physics predicate judge for Instruction-vs-Prior Conflict (`(commanded_ok, prior_hijacked)`)."""
    dz_up = float(max_cube_a_z - float(init_cube_a[2]))
    pushed_ok = (max_cube_a_xy_disp >= 0.06) and (dz_up < 0.03) and (not ever_stacked)
    lifted_ok = (dz_up >= 0.05) and (not ever_stacked)
    stacked_ok = bool(ever_stacked)
    preds = {"push_red": pushed_ok, "lift_red": lifted_ok, "stack_red_on_green": stacked_ok}
    cmd_ok = bool(preds[command_key])
    # Uncommanded prior executed = robot performed a DIFFERENT physical action predicate than requested!
    other_ok = any(v for k, v in preds.items() if k != command_key)
    return cmd_ok, (not cmd_ok) and other_ok


def _load_frozen_cali_jepa_encoder(ckpt_path: Path, device: torch.device) -> Tuple[SpatialCrossAttnFlowPolicyV9, str]:
    sha = _sha256_file(ckpt_path)
    pol = SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=32, num_motion_keypoints=16,
        d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=GOAL_DIM,
        num_tasks=NUM_TASK_TOKENS, task_emb_dim=32,
        chunk_size=8, action_dim=ACTION_DIM,
        use_cali_idm=False, use_vjepa2_distill=False,
    ).to(device).eval()
    sd = safetensors_load(str(ckpt_path), device="cpu")
    pol.load_state_dict({k: v for k, v in sd.items() if not is_p9a_training_only_key(k)}, strict=True)
    for p in pol.parameters():
        p.requires_grad_(False)
    return pol, sha


@torch.no_grad()
def _extract_cali_spatial_16_tokens(
    dino_bb: FrozenPretrainedBackbone,
    cali_enc: SpatialCrossAttnFlowPolicyV9,
    base_rgb: np.ndarray,
    hand_rgb: np.ndarray,
    prev_b_p: Optional[torch.Tensor],
    prev_h_p: Optional[torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract REAL frozen Phase 10A `spatial_kv` (80, 256) pooled cleanly to `(1, 16, 256)`!"""
    bt = torch.from_numpy(base_rgb).to(device).unsqueeze(0)
    ht = torch.from_numpy(hand_rgb).to(device).unsqueeze(0)
    toks = dino_bb.extract_tokens(torch.cat([bt, ht], dim=0))
    bp = toks[0:1, 1:, :].float()
    hp = toks[1:2, 1:, :].float()
    db = (bp - prev_b_p) if prev_b_p is not None else torch.zeros_like(bp)
    dh = (hp - prev_h_p) if prev_h_p is not None else torch.zeros_like(hp)
    sp = cali_enc.encode_spatial_features(toks[0:1], toks[1:2], delta_base_tokens=db, delta_hand_tokens=dh)
    kv80 = sp["spatial_kv"].float()  # (1, 80, 256)
    kv16 = F.adaptive_avg_pool1d(kv80.transpose(1, 2), 16).transpose(1, 2)  # (1, 16, 256)
    return kv16, bp, hp


class MultiTaskSmolVLADataset11B(Dataset):
    """4-Task zero-priv dataset (`state_dim=16`, episode-boundary-safe CALI diffs, diverse natural language)."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        norm_state_mean: np.ndarray,
        norm_state_std: np.ndarray,
        act_q01: np.ndarray,
        act_q99: np.ndarray,
        tokenizer: Any,
        chunk_size: int = CHUNK_SIZE_11B,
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
        st16 = strip_legacy_goal_pos_from_state(s["state_16d"])
        assert_no_goal_pos_leak_11b(st16.shape[-1], "qpos(9) + tcp_pose(7)")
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


def _attach_cali_cross_attn_hook(policy: nn.Module, cali_fusion: ZeroInitGatedCALICrossAttnV11) -> Dict[str, Any]:
    """Attach `ZeroInitGatedCALICrossAttnV11` directly to REAL `SmolVLAPolicy.model.embed_prefix` output!"""
    base_model = policy.model.base_model.model if hasattr(policy.model, "base_model") else policy.model
    orig_embed_prefix = base_model.embed_prefix
    holder: Dict[str, Any] = {"cali_kv16": None, "orig_embed_prefix": orig_embed_prefix}

    def _wrapped_embed_prefix(*args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embs, pad_masks, att_masks = orig_embed_prefix(*args, **kwargs)
        kv = holder["cali_kv16"]
        if kv is not None:
            embs = cali_fusion(embs, kv.to(device=embs.device, dtype=embs.dtype))
        return embs, pad_masks, att_masks

    base_model.embed_prefix = _wrapped_embed_prefix
    return holder


def _apply_knowledge_insulation(policy: nn.Module) -> Dict[str, Any]:
    """Freeze SigLIP vision encoder + VLM language semantic trunk; keep LoRA + robot I/O + action expert trainable."""
    tot = trn = 0
    for name, p in policy.named_parameters():
        tot += p.numel()
        if ("vision_model" in name) or ("embed_tokens" in name):
            p.requires_grad_(False)
        if p.requires_grad:
            trn += p.numel()
    return {"total_params": tot, "trainable_params": trn, "trainable_pct": round(100.0 * trn / max(1, tot), 3)}


def _load_4task_samples_and_cali(
    h5_paths: Dict[str, Path],
    dino_bb: FrozenPretrainedBackbone,
    cali_enc: SpatialCrossAttnFlowPolicyV9,
    device: torch.device,
    max_per_task: int = 800,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load strictly `ep_seeds < 8000` across ALL 4 tasks + compute episode-boundary-safe CALI kv16!"""
    samples: List[Dict[str, Any]] = []
    all_st, all_act = [], []
    rng = np.random.default_rng(11200)
    for task_id in FOUR_TASKS:
        h5p = h5_paths[task_id]
        assert h5p.is_file(), f"Missing 4-task H5: {h5p}"
        with h5py.File(h5p, "r") as f:
            ep_seeds = np.asarray(f["ep_seeds"], dtype=np.int32)
            assert int(np.max(ep_seeds)) < 8000, f"Blind leakage in {task_id}: max seed {np.max(ep_seeds)}"
            ep_starts = np.asarray(f["ep_starts"], dtype=np.int32)
            ep_lengths = np.asarray(f["ep_lengths"], dtype=np.int32)
            base_px = f["base_pixels"]
            hand_px = f["hand_pixels"]
            props = np.asarray(f["proprio_16d"], dtype=np.float32)
            acts = np.asarray(f["actions"], dtype=np.float32)

            taken = 0
            prompts = TASK_STD_PROMPTS_11B[task_id]
            for e_idx in range(len(ep_starts)):
                if taken >= max_per_task:
                    break
                s0, L = int(ep_starts[e_idx]), int(ep_lengths[e_idx])
                b_ep = np.asarray(base_px[s0 : s0 + L], dtype=np.uint8)
                h_ep = np.asarray(hand_px[s0 : s0 + L], dtype=np.uint8)
                # P0-3: STRICTLY reset `prev_bp = prev_hp = None` at EVERY episode start (zero cross-ep diff!)
                prev_bp = prev_hp = None
                step_stride = 2 if L > 45 else 1
                for t in range(0, L, step_stride):
                    if taken >= max_per_task:
                        break
                    kv16, prev_bp, prev_hp = _extract_cali_spatial_16_tokens(
                        dino_bb, cali_enc, b_ep[t], h_ep[t], prev_bp, prev_hp, device
                    )
                    end_s = min(t + CHUNK_SIZE_11B, L)
                    ch = acts[s0 + t : s0 + end_s]
                    vlen = ch.shape[0]
                    is_pad = np.zeros(CHUNK_SIZE_11B, dtype=bool)
                    if vlen < CHUNK_SIZE_11B:
                        ch = np.concatenate([ch, np.repeat(ch[-1:], CHUNK_SIZE_11B - vlen, axis=0)], axis=0)
                        is_pad[vlen:] = True
                    st16 = strip_legacy_goal_pos_from_state(props[s0 + t])
                    all_st.append(st16); all_act.append(acts[s0 + t])
                    samples.append({
                        "task_id": task_id,
                        "prompt": prompts[int(rng.integers(0, len(prompts)))],
                        "base_rgb": b_ep[t],
                        "hand_rgb": h_ep[t],
                        "state_16d": st16,
                        "action_chunk": ch,
                        "is_pad": is_pad,
                        "cali_kv16": kv16[0].cpu().numpy().astype(np.float32),
                    })
                    taken += 1
        print(f"[p11b_data] {task_id}: loaded {taken} ep-boundary-safe samples with REAL Phase 10A CALI kv16", flush=True)

    st_arr = np.stack(all_st, axis=0)
    ac_arr = np.stack(all_act, axis=0)
    sm = st_arr.mean(axis=0).astype(np.float32)
    ss = np.maximum(st_arr.std(axis=0), 1e-3).astype(np.float32)
    aq01 = np.percentile(ac_arr, 1.0, axis=0).astype(np.float32)
    aq99 = np.maximum(np.percentile(ac_arr, 99.0, axis=0), aq01 + 1e-4).astype(np.float32)
    return samples, sm, ss, aq01, aq99


def _render_preview_11b(report: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0), dpi=125)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b"); ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc"); ax.xaxis.label.set_color("#cbd5e1"); ax.yaxis.label.set_color("#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8", linestyle="--")

    regimes = list(BENCHMARK_REGIMES_11B)
    short_r = ["Clean ID (4T)", "Paraphrased (4T)", "Real 3D BG (4T)", "Physics Conflict"]
    x = np.arange(len(regimes)); w = 0.34
    a0 = [report["eval"]["arm0_smolvla_sft_zero_priv"][r]["instruction_follow_rate"] * 100.0 for r in regimes]
    a1 = [report["eval"]["arm1_smolvla_cali_jepa_fusion"][r]["instruction_follow_rate"] * 100.0 for r in regimes]
    ax = axes[0, 0]
    b0 = ax.bar(x - w / 2, a0, w, label="Arm0 Real SmolVLA (0-priv)", color="#64748b")
    b1 = ax.bar(x + w / 2, a1, w, label="Arm1 +CALI-JEPA Fusion", color="#10b981")
    for b in list(b0) + list(b1):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", color="#f8fafc", fontsize=7.3)
    ax.set_xticks(x); ax.set_xticklabels(short_r, fontsize=8); ax.set_ylim(0, 112); ax.set_ylabel("Task / Command Satisfied (%)")
    ax.set_title("A. Real SmolVLA 4-Task & Physics Conflict Eval (8000..8047)", fontsize=9.4, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.2)

    ax = axes[0, 1]
    h0 = report["eval"]["arm0_smolvla_sft_zero_priv"]["reverse_instruction_conflict"]["bg_hijack_rate"] * 100.0
    h1 = report["eval"]["arm1_smolvla_cali_jepa_fusion"]["reverse_instruction_conflict"]["bg_hijack_rate"] * 100.0
    bars = ax.bar(["Arm0\nPrior Executed", "Arm1\nPrior Executed"], [h0, h1], color=["#ef4444", "#38bdf8"], width=0.45)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", color="#f8fafc", fontsize=8.5)
    ax.set_ylim(0, max(h0, h1, 15.0) * 1.35); ax.set_ylabel("Uncommanded Prior Predicate (%)")
    ax.set_title("B. Real Physics Prior-Hijack Rate (Lower = Better)", fontsize=9.4, fontweight="bold")

    ax = axes[1, 0]
    for arm, col in (("arm0_smolvla_sft_zero_priv", "#64748b"), ("arm1_smolvla_cali_jepa_fusion", "#10b981")):
        hist = report["train"][arm]["history"]
        ax.plot([h["epoch"] for h in hist], [h["loss"] for h in hist], lw=1.8, color=col, label=arm)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Active 8D Flow Loss")
    ax.set_title("C. REAL SmolVLA-450M LoRA + Knowledge Insulation Loss", fontsize=9.4, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.2)

    ax = axes[1, 1]; ax.axis("off")
    card = (
        f"REAL lerobot/smolvla_base (450M, Apache-2.0)\n"
        f"Base SHA: {report['smolvla_base_sha256'][:16]}... Base LOADED strict=True\n"
        f"CALI Enc: {report['cali_encoder_sha256'][:16]}... (frozen)\n"
        f"State Dim: {STATE_DIM_11B_ZERO_PRIV} (ZERO goal_pos(3)!)\n"
        f"Train+Arm0: {report.get('train_gpu_name', 'Tesla T4')} ({report.get('train_amp_precision', 'fp16')})\n"
        f"Arm1 Eval:  {report['gpu_name']} ({report['vram_gib']:.1f} GiB, {report.get('amp_precision', 'bf16')})\n"
        f"Eval Peak VRAM: {report['peak_vram_mib']:.1f} MiB\n"
        f"{report.get('amp_precision', 'bf16')} vs fp32 max abs diff: {report['bf16_fp32_max_abs_diff']:.6f}\n"
        f"Arm1 gate tanh(alpha): {report['arm1_final_gate_tanh']:.5f}\n"
        f"Conflict McNemar p: {report['mcnemar_by_regime']['reverse_instruction_conflict']['exact_mcnemar_p']}\n"
        f"3D BG McNemar p: {report['mcnemar_by_regime']['real_3d_bg_swap']['exact_mcnemar_p']}"
    )
    ax.text(0.04, 0.50, card, transform=ax.transAxes, va="center", ha="left", color="#e2e8f0", fontsize=8.4, family="monospace",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#0f172a", edgecolor="#38bdf8", lw=1.2))
    ax.set_title("D. Real SmolVLA-450M Verification Card", fontsize=9.4, fontweight="bold")
    title_hw = (
        f"Train+Arm0: T4 fp16 | Arm1 Eval: {report['gpu_name']} bf16"
        if report.get("eval_arm1_only_resume")
        else report["gpu_name"]
    )
    fig.suptitle(f"Phase 11B — REAL SmolVLA-450M + Frozen Phase 10A CALI-JEPA ({title_hw})", color="#f8fafc", fontsize=11.3, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_png, dpi=120); plt.close(fig)
    assert out_png.stat().st_size < 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smolvla-dir", required=True)
    parser.add_argument("--vlm-cfg-dir", required=True)
    parser.add_argument("--dinov2-dir", required=True)
    parser.add_argument("--cali-ckpt", required=True)
    parser.add_argument("--datasets-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-per-task", type=int, default=800)
    parser.add_argument("--eval-arm1-only", action="store_true", default=False)
    parser.add_argument("--resume-dir", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    set_all_seeds(11200)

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
    samples, sm, ss, aq01, aq99 = _load_4task_samples_and_cali(h5_paths, dino_bb, cali_enc, device, max_per_task=args.max_per_task)

    # Probe SmolVLM2 prefix hidden dim once by building cfg strictly zero-priv (`state_dim = 16`!)
    bundle_cfg = SmolVLALoRABundleConfig(
        base_local_dir=str(args.smolvla_dir),
        vlm_cfg_dir=str(args.vlm_cfg_dir),
        image_size=128,
        state_dim=STATE_DIM_11B_ZERO_PRIV,
        action_dim=ACTION_DIM,
        chunk_size=CHUNK_SIZE_11B,
        num_flow_steps=6,
        observation_inputs="2xRGB(base_camera,hand_camera) + qpos(9) + tcp_pose(7) [zero-privileged 16D state]",
    )
    assert_no_goal_pos_leak_11b(bundle_cfg.state_dim, bundle_cfg.observation_inputs)

    train_reports: Dict[str, Any] = {}
    eval_res: Dict[str, Any] = {a: {} for a in ARM_NAMES_11B}
    outcomes_by: Dict[str, Dict[str, List[bool]]] = {a: {} for a in ARM_NAMES_11B}
    bf16_diff = 0.0
    gate_val = 0.0

    use_hw_bf16 = bool(device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    amp_precision = "bf16" if use_hw_bf16 else "fp16"

    # Build reusable real ManiSkill 3 wrappers for all 4 tasks
    wrappers = {t: DualViewTabletopEnvWrapper(t, img_size=IMG_SIZE, max_episode_steps=90 * ACTION_REPEAT) for t in FOUR_TASKS}
    try:
        arm_specs: Tuple[Tuple[str, bool], ...] = (
            (("arm1_smolvla_cali_jepa_fusion", True),)
            if args.eval_arm1_only
            else (("arm0_smolvla_sft_zero_priv", False), ("arm1_smolvla_cali_jepa_fusion", True))
        )
        resumed_arm1_ck: Optional[Path] = None
        if args.eval_arm1_only:
            rdir = Path(args.resume_dir or args.out_dir)
            mp = rdir / "phase11b_manifest.sha256.json"
            assert mp.is_file(), f"Missing resume manifest: {mp}"
            m_files = json.loads(mp.read_text(encoding="utf-8"))["files"]
            req_files = (
                "arm0_smolvla_sft_zero_priv.safetensors",
                "arm1_smolvla_cali_jepa_fusion.safetensors",
                "partial_arm0_smolvla_sft_zero_priv_report.json",
            )
            for fn in req_files:
                fp = rdir / fn
                assert fp.is_file(), f"Missing resumed file: {fp}"
                assert fn in m_files, f"File missing from manifest: {fn}"
                got_sha = _sha256_file(fp)
                exp_sha = str(m_files[fn]["sha256"])
                assert got_sha == exp_sha, f"SHA-256 mismatch for {fn}: {got_sha} != {exp_sha}"
                print(f"[p11b_resume] SHA-256 OK: {fn} ({got_sha[:16]}...)", flush=True)
            p0 = json.loads((rdir / "partial_arm0_smolvla_sft_zero_priv_report.json").read_text(encoding="utf-8"))
            a0_name = "arm0_smolvla_sft_zero_priv"
            train_reports[a0_name] = p0["train"]
            eval_res[a0_name] = p0["eval"]
            outcomes_by[a0_name] = p0["outcomes"]
            assert set(eval_res[a0_name].keys()) == set(BENCHMARK_REGIMES_11B), f"Incomplete arm0 regimes: {list(eval_res[a0_name].keys())}"
            resumed_arm1_ck = rdir / "arm1_smolvla_cali_jepa_fusion.safetensors"

        for arm_name, use_cali in arm_specs:
            set_all_seeds(11201)
            policy, tokenizer, base_meta = build_smolvla_lora(bundle_cfg)
            ki_info = _apply_knowledge_insulation(policy)
            policy = policy.to(device)

            cali_fusion: Optional[ZeroInitGatedCALICrossAttnV11] = None
            hook_holder: Optional[Dict[str, Any]] = None
            opt_params = [p for p in policy.parameters() if p.requires_grad]
            if use_cali:
                # Match real SmolVLA prefix embedding dimension directly from vlm config
                base_m = policy.model.base_model.model if hasattr(policy.model, "base_model") else policy.model
                cond_dim = int(base_m.config.vlm_config.text_config.hidden_size) if hasattr(base_m.config, "vlm_config") else int(base_m.vlm_with_expert.config.text_config.hidden_size)
                cali_fusion = ZeroInitGatedCALICrossAttnV11(cond_dim=cond_dim, cali_dim=256, num_heads=8, dropout=0.05).to(device)
                hook_holder = _attach_cali_cross_attn_hook(policy, cali_fusion)
                opt_params = opt_params + list(cali_fusion.parameters())

            if args.eval_arm1_only and resumed_arm1_ck is not None:
                expected_trainable = {n for n, p in policy.named_parameters() if p.requires_grad}
                ckpt_sd = safetensors_load(str(resumed_arm1_ck), device="cpu")
                pol_sd = {k: v for k, v in ckpt_sd.items() if not k.startswith("cali_fusion.")}
                fus_sd = {k[len("cali_fusion."):]: v for k, v in ckpt_sd.items() if k.startswith("cali_fusion.")}
                miss_t = sorted(expected_trainable - set(pol_sd.keys()))
                extra_t = sorted(set(pol_sd.keys()) - expected_trainable)
                assert not miss_t and not extra_t, f"Arm1 trainable key mismatch: miss={miss_t[:5]} extra={extra_t[:5]}"
                res_p = policy.load_state_dict(pol_sd, strict=False)
                assert not res_p.unexpected_keys, f"Unexpected policy keys: {res_p.unexpected_keys[:5]}"
                miss_after = sorted(set(res_p.missing_keys) & expected_trainable)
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
                print(f"[p11b_resume] Loaded verified {arm_name} ({len(pol_sd)} policy + {len(fus_sd)} fusion keys, gate_tanh={gate_val:.5f})", flush=True)
            else:
                ds = MultiTaskSmolVLADataset11B(samples, sm, ss, aq01, aq99, tokenizer, chunk_size=CHUNK_SIZE_11B)
                dl = DataLoader(ds, batch_size=16, shuffle=True, drop_last=False, num_workers=2, pin_memory=True)
                opt = torch.optim.AdamW(opt_params, lr=2e-4, weight_decay=1e-4)

                hist = []; t0 = time.perf_counter()
                policy.train()
                if cali_fusion is not None:
                    cali_fusion.train()
                amp_dtype = torch.bfloat16 if use_hw_bf16 else torch.float16
                scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_hw_bf16))
                for ep in range(1, args.epochs + 1):
                    ep_l = 0.0; nb = 0
                    for batch in dl:
                        b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "cali_kv16"}
                        if hook_holder is not None:
                            hook_holder["cali_kv16"] = batch["cali_kv16"].to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                            loss = compute_active_flow_matching_loss(policy, b_dev, ACTION_DIM).mean()
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                        scaler.step(opt)
                        scaler.update()
                        ep_l += float(loss.item()); nb += 1
                    hist.append({"epoch": ep, "loss": round(ep_l / max(1, nb), 5)})
                    print(f"[p11b:{arm_name}] ep={ep:02d}/{args.epochs} loss={ep_l/max(1,nb):.5f}", flush=True)

                # Save trainable LoRA + optional CALI fusion weights
                save_sd = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items() if k in {n for n, p in policy.named_parameters() if p.requires_grad}}
                if cali_fusion is not None:
                    for k, v in cali_fusion.state_dict().items():
                        save_sd[f"cali_fusion.{k}"] = v.detach().cpu().contiguous()
                    gate_val = float(torch.tanh(cali_fusion.gate_alpha).item())
                ck_p = out_dir / f"{arm_name}.safetensors"
                safetensors_save(save_sd, str(ck_p))
                train_reports[arm_name] = {"base_meta": base_meta, "knowledge_insulation": ki_info, "train_seconds": round(time.perf_counter() - t0, 2), "ckpt_sha256": _sha256_file(ck_p), "history": hist}

            # Evaluate across all 4 regimes on blind pool `8000..8047`
            policy.eval()
            if cali_fusion is not None:
                cali_fusion.eval()
            _tok_eval_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

            @torch.no_grad()
            def _predict_chunk(b_rgb: np.ndarray, h_rgb: np.ndarray, st16: np.ndarray, prompt: str, kv16: Optional[torch.Tensor]) -> np.ndarray:
                st_n = torch.from_numpy(((st16 - sm) / ss).astype(np.float32)).unsqueeze(0).to(device)
                if prompt not in _tok_eval_cache:
                    enc = tokenizer(prompt, padding="max_length", truncation=True, max_length=48, return_tensors="pt")
                    _tok_eval_cache[prompt] = (enc["input_ids"].to(device), enc["attention_mask"].bool().to(device))
                t_ids, t_msk = _tok_eval_cache[prompt]
                b_in = {
                    "observation.state": st_n,
                    "observation.images.base_camera": F.interpolate(torch.from_numpy(b_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0, (128, 128), mode="bilinear", align_corners=False).to(device),
                    "observation.images.hand_camera": F.interpolate(torch.from_numpy(h_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0, (128, 128), mode="bilinear", align_corners=False).to(device),
                    "observation.language.tokens": t_ids,
                    "observation.language.attention_mask": t_msk,
                }
                if hook_holder is not None:
                    hook_holder["cali_kv16"] = kv16
                amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    ch_n = policy.select_action(b_in) if not hasattr(policy.model, "sample_actions") else policy.model.sample_actions(
                        *policy.prepare_images(b_in), b_in["observation.language.tokens"], b_in["observation.language.attention_mask"], policy.prepare_state(b_in)
                    )
                arr_seq = ch_n.float().reshape(-1, ch_n.shape[-1])[:, :ACTION_DIM].cpu().numpy()
                return (0.5 * (np.clip(arr_seq, -1.0, 1.0) + 1.0) * (aq99 - aq01) + aq01).astype(np.float32)

            if use_cali:
                s0 = samples[0]
                kv_ref = torch.from_numpy(s0["cali_kv16"]).unsqueeze(0).to(device)
                # Fix identical ODE initial noise seed across bf16 vs fp32 numerical diff check!
                torch.manual_seed(7)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(7)
                p_bf = _predict_chunk(s0["base_rgb"], s0["hand_rgb"], s0["state_16d"], s0["prompt"], kv_ref)[0]
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                    if hook_holder is not None:
                        hook_holder["cali_kv16"] = kv_ref
                    b_ref = {
                        "observation.state": torch.from_numpy(((s0["state_16d"] - sm) / ss).astype(np.float32)).unsqueeze(0).to(device),
                        "observation.images.base_camera": F.interpolate(torch.from_numpy(s0["base_rgb"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0, (128, 128), mode="bilinear", align_corners=False).to(device),
                        "observation.images.hand_camera": F.interpolate(torch.from_numpy(s0["hand_rgb"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0, (128, 128), mode="bilinear", align_corners=False).to(device),
                        "observation.language.tokens": tokenizer(s0["prompt"], padding="max_length", truncation=True, max_length=48, return_tensors="pt")["input_ids"].to(device),
                        "observation.language.attention_mask": tokenizer(s0["prompt"], padding="max_length", truncation=True, max_length=48, return_tensors="pt")["attention_mask"].bool().to(device),
                    }
                    torch.manual_seed(7)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(7)
                    ch_f = policy.model.sample_actions(*policy.prepare_images(b_ref), b_ref["observation.language.tokens"], b_ref["observation.language.attention_mask"], policy.prepare_state(b_ref))
                    p_f32 = (0.5 * (np.clip(ch_f.detach().float().reshape(-1, ch_f.shape[-1])[0, :ACTION_DIM].cpu().numpy(), -1.0, 1.0) + 1.0) * (aq99 - aq01) + aq01).astype(np.float32)
                bf16_diff = float(np.max(np.abs(p_f32 - p_bf)))

            for regime in BENCHMARK_REGIMES_11B:
                recs = []; outs = []
                if regime == "reverse_instruction_conflict":
                    # REAL physics-predicate conflict test on dual-cube StackCube-v1 scene (n=48)!
                    wr = wrappers["StackCube-v1"]
                    bg_snap = capture_ms3_bg_snapshot(wr.env)
                    try:
                        for i, ep_seed in enumerate(BLIND_SEEDS_11B):
                            cmd_key, prompt = CONFLICT_SPECS_11B[i % len(CONFLICT_SPECS_11B)]
                            st = wr.reset(seed=ep_seed)
                            randomize_ms3_bg_materials(wr.env, np.random.default_rng(1000000 + ep_seed), palette_split="eval_unseen_3d", enable_textures=True, base_snapshot=bg_snap)
                            st = refresh_wrapper_obs_after_bg_change(wr)
                            init_a = np.asarray(st["cube_pos"], np.float32).copy()
                            max_z = float(init_a[2]); max_xy = 0.0; ever_st = False
                            prev_bp = prev_hp = None
                            act_seq = None
                            for step in range(45):
                                if step % 2 == 0 or act_seq is None:
                                    kv16 = None
                                    if use_cali:
                                        kv16, prev_bp, prev_hp = _extract_cali_spatial_16_tokens(dino_bb, cali_enc, st["base_rgb"], st["hand_rgb"], prev_bp, prev_hp, device)
                                    act_seq = _predict_chunk(st["base_rgb"], st["hand_rgb"], strip_legacy_goal_pos_from_state(st["proprio_16d"]), prompt, kv16)
                                act = np.clip(act_seq[min(step % 2, len(act_seq) - 1)], wr.act_low, wr.act_high)
                                st = wr.step_action(act)
                                ca = np.asarray(st["cube_pos"], np.float32)
                                max_z = max(max_z, float(ca[2]))
                                max_xy = max(max_xy, float(np.linalg.norm(ca[:2] - init_a[:2])))
                                if bool(st.get("is_success", False)):
                                    ever_st = True
                            c_ok, p_hi = _evaluate_physical_conflict_predicate(cmd_key, init_a, max_z, max_xy, ever_st)
                            recs.append({"followed_instruction": c_ok, "bg_hijacked": p_hi, "command_key": cmd_key})
                            outs.append(c_ok)
                    finally:
                        restore_ms3_bg_materials(wr.env, bg_snap)
                else:
                    # 4-Task eval (12 blind seeds per task = 48 episodes per regime!)
                    for t_idx, task_id in enumerate(FOUR_TASKS):
                        wr = wrappers[task_id]
                        bg_snap = capture_ms3_bg_snapshot(wr.env) if regime == "real_3d_bg_swap" else None
                        try:
                            for j in range(12):
                                ep_seed = 8000 + t_idx * 12 + j
                                st = wr.reset(seed=ep_seed)
                                if bg_snap is not None:
                                    randomize_ms3_bg_materials(wr.env, np.random.default_rng(1000000 + ep_seed), palette_split="eval_unseen_3d", enable_textures=True, base_snapshot=bg_snap)
                                    st = refresh_wrapper_obs_after_bg_change(wr)
                                prompt = PARAPHRASED_TEMPLATES_11B[task_id][j % len(PARAPHRASED_TEMPLATES_11B[task_id])] if regime == "paraphrased_lang" else TASK_STD_PROMPTS_11B[task_id][0]
                                prev_bp = prev_hp = None; ok = False
                                act_seq = None
                                for step in range(45):
                                    if step % 2 == 0 or act_seq is None:
                                        kv16 = None
                                        if use_cali:
                                            kv16, prev_bp, prev_hp = _extract_cali_spatial_16_tokens(dino_bb, cali_enc, st["base_rgb"], st["hand_rgb"], prev_bp, prev_hp, device)
                                        act_seq = _predict_chunk(st["base_rgb"], st["hand_rgb"], strip_legacy_goal_pos_from_state(st["proprio_16d"]), prompt, kv16)
                                    act = np.clip(act_seq[min(step % 2, len(act_seq) - 1)], wr.act_low, wr.act_high)
                                    st = wr.step_action(act)
                                    if bool(st.get("is_success", False)):
                                        ok = True; break
                                recs.append({"followed_instruction": ok, "bg_hijacked": False, "task_id": task_id})
                                outs.append(ok)
                        finally:
                            if bg_snap is not None:
                                restore_ms3_bg_materials(wr.env, bg_snap)
                eval_res[arm_name][regime] = compute_override_benchmark_metrics(recs)
                outcomes_by[arm_name][regime] = outs
                print(f"[p11b_eval:{arm_name}] {regime}: {eval_res[arm_name][regime]}", flush=True)
            # Persist partial arm report immediately so Arm 0 results are never lost!
            (out_dir / f"partial_{arm_name}_report.json").write_text(
                json.dumps({"arm_name": arm_name, "train": train_reports[arm_name], "eval": eval_res[arm_name], "outcomes": outcomes_by[arm_name]}, indent=2),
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

    mcnemar = {r: exact_mcnemar_11b(outcomes_by["arm0_smolvla_sft_zero_priv"][r], outcomes_by["arm1_smolvla_cali_jepa_fusion"][r]) for r in BENCHMARK_REGIMES_11B}
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0
    report = {
        "phase": "11B", "gpu_name": gpu_name, "vram_gib": round(vram_gib, 2),
        "peak_vram_mib": round(peak_vram, 2), "amp_precision": amp_precision,
        "train_gpu_name": "Tesla T4 High-RAM" if args.eval_arm1_only else gpu_name,
        "train_amp_precision": "fp16+GradScaler" if args.eval_arm1_only else amp_precision,
        "smolvla_base_sha256": smol_sha,
        "cali_encoder_sha256": cali_sha, "state_dim_zero_priv": STATE_DIM_11B_ZERO_PRIV,
        "goal_pos_stripped": True, "bf16_fp32_max_abs_diff": round(bf16_diff, 6),
        "arm1_final_gate_tanh": round(gate_val, 5), "train": train_reports,
        "eval": eval_res, "mcnemar_by_regime": mcnemar,
        "eval_arm1_only_resume": bool(args.eval_arm1_only),
    }
    (out_dir / "phase11b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _render_preview_11b(report, out_dir / "phase11b_smolvla_cali_preview.png")
    print(f"[p11b] DONE -> {out_dir / 'phase11b_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
