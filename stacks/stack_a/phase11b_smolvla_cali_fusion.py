#!/usr/bin/env python3
"""Phase 11B Core Module: Commercial-Safe SmolVLA (Apache-2.0) + CALI-JEPA Gated Cross-Attention Fusion.

Pure new module (ZERO edits to historical Phase 1-10 files!).
Key guarantees strictly aligned with Phase 11 Supervisor Charter:
  1. **Completely strips Phase 2 legacy `goal_pos(3)` leak**:
       - `STATE_DIM_11B = 16` (`qpos(9) + tcp_pose(7)`) — 100% pure vision + natural language!
       - Hard-asserted via `assert_no_goal_pos_leak_11b(...)`.
  2. **Knowledge Insulation + Zero-Init Gated Cross-Attention (`ZeroInitGatedCALICrossAttnV11`)**:
       - Freezes/stop-grads VLM semantic trunk (`requires_grad=False`) while injecting frozen CALI-JEPA
         spatial-diff tokens `(B, N_tok, cali_dim)` via scalar zero-init gate `tanh(gate_alpha)` (`alpha=0`
         at step 0 -> bit-identical match with native SmolVLA SFT at initialization!).
  3. **Instruction-vs-Background Override Benchmark (`8000..8047`)**:
       - Regime 1: `clean_id` (standard instruction)
       - Regime 2: `paraphrased_lang` (unseen paraphrased language templates)
       - Regime 3: `real_3d_bg_swap` (disjoint `eval_unseen_3d` SAPIEN BG)
       - Regime 4: `reverse_instruction_conflict` (distractor/reverse-instruction conflict measuring
         `instruction_follow_rate` vs `bg_hijack_rate`!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM_11B_ZERO_PRIV = 16  # STRICTLY qpos(9) + tcp_pose(7), ZERO goal_pos(3)!
LEGACY_LEAKED_STATE_DIM = 19  # Forbidden Phase 2 state dim!

ARM_NAMES_11B: Tuple[str, ...] = (
    "arm0_smolvla_sft_zero_priv",
    "arm1_smolvla_cali_jepa_fusion",
)

BENCHMARK_REGIMES_11B: Tuple[str, ...] = (
    "clean_id",
    "paraphrased_lang",
    "real_3d_bg_swap",
    "reverse_instruction_conflict",
)

PARAPHRASED_TEMPLATES_11B: Mapping[str, Tuple[str, ...]] = {
    "PickCube-v1": (
        "Lift the red block up to the designated floating marker.",
        "Grasp the crimson cube on the tabletop and elevate it to the goal spot.",
        "Pick up the small red cube and hold it at the target position.",
    ),
    "PushCube-v1": (
        "Slide the red cube across the desk onto the target disc.",
        "Nudge the crimson block forward until it sits on the goal pad.",
    ),
    "PullCube-v1": (
        "Pull the blue-red target block toward the marked floor patch on the table.",
        "Drag the cube back into the goal zone.",
    ),
    "StackCube-v1": (
        "Pick up the red cube and stack it carefully on top of the green cube.",
        "Place the crimson block squarely above the green block.",
    ),
}

REVERSE_CONFLICT_TEMPLATES_11B: Mapping[str, Tuple[str, ...]] = {
    "PickCube-v1": (
        "Ignore the background pattern and lift the red cube, NOT the distractor block.",
        "Do not touch the green distractor; pick up the red cube only.",
    ),
    "StackCube-v1": (
        "Put the GREEN cube aside and place the RED cube on top of the green cube — do NOT stack green on red.",
        "Ignore the blue-purple floor tint; stack the red block onto the green block.",
    ),
}


def strip_legacy_goal_pos_from_state(state_vec: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Safely strip Phase 2 legacy `goal_pos(3)` tail if fed a 19D vector, returning pure 16D proprio."""
    if isinstance(state_vec, torch.Tensor):
        assert state_vec.shape[-1] in (STATE_DIM_11B_ZERO_PRIV, LEGACY_LEAKED_STATE_DIM), (
            f"Unexpected state dim {state_vec.shape[-1]}"
        )
        return state_vec[..., :STATE_DIM_11B_ZERO_PRIV]
    arr = np.asarray(state_vec, dtype=np.float32)
    assert arr.shape[-1] in (STATE_DIM_11B_ZERO_PRIV, LEGACY_LEAKED_STATE_DIM), f"Unexpected state dim {arr.shape[-1]}"
    return arr[..., :STATE_DIM_11B_ZERO_PRIV].copy()


def assert_no_goal_pos_leak_11b(state_dim: int, state_description: str = "") -> None:
    """Hard assertion guaranteeing `goal_pos(3)` is 100% purged from Track 11B."""
    if int(state_dim) != STATE_DIM_11B_ZERO_PRIV:
        raise AssertionError(
            f"Track 11B forbids legacy goal_pos(3)! Expected state_dim={STATE_DIM_11B_ZERO_PRIV}, got {state_dim}"
        )
    if "goal_pos" in state_description.lower():
        raise AssertionError(f"Track 11B state description mentions forbidden goal_pos: {state_description!r}")


class ZeroInitGatedCALICrossAttnV11(nn.Module):
    """Knowledge-Insulated Zero-Init Gated Cross-Attention injecting frozen CALI-JEPA spatial-diff tokens.

    Design guarantees:
      - `gate_alpha` initialized to exact `0.0` -> `tanh(0.0) == 0.0`, so fusion output equals `base_tokens`
        bit-identically at step 0 (protects pretrained Apache-2.0 SmolVLA semantics from random-init shock!).
      - Treats CALI-JEPA spatial-diff tokens strictly as read-only stop-grad keys/values.
    """

    def __init__(
        self,
        *,
        cond_dim: int = 512,
        cali_dim: int = 128,
        num_heads: int = 8,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert cond_dim % num_heads == 0, f"cond_dim={cond_dim} must be divisible by num_heads={num_heads}"
        self.cond_dim = int(cond_dim)
        self.cali_dim = int(cali_dim)
        self.norm_q = nn.LayerNorm(self.cond_dim)
        self.kv_proj = nn.Sequential(
            nn.LayerNorm(self.cali_dim),
            nn.Linear(self.cali_dim, self.cond_dim),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.cond_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        # Zero-init scalar gate: step 0 == exact pass-through of native SmolVLA conditioning!
        self.gate_alpha = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, base_cond_tokens: torch.Tensor, cali_spatial_tokens: torch.Tensor) -> torch.Tensor:
        # Stop-grad on CALI-JEPA tokens (frozen foundation teacher / world model!)
        kv = self.kv_proj(cali_spatial_tokens.detach().to(dtype=base_cond_tokens.dtype))
        q = self.norm_q(base_cond_tokens)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        delta = self.out_proj(attn_out)
        gate = torch.tanh(self.gate_alpha).to(dtype=base_cond_tokens.dtype)
        return base_cond_tokens + gate * delta


def freeze_vlm_semantic_trunk(model: nn.Module, *, trainable_substrings: Sequence[str] = ("cali_fusion", "state_proj", "action_in_proj", "action_out_proj", "lora_")) -> Dict[str, Any]:
    """Apply Knowledge Insulation: freeze VLM semantic trunk, keep action-expert/LoRA/fusion trainable."""
    total = 0
    trainable = 0
    frozen = 0
    for name, p in model.named_parameters():
        total += p.numel()
        keep = any(sub in name for sub in trainable_substrings)
        p.requires_grad_(keep)
        if keep:
            trainable += p.numel()
        else:
            frozen += p.numel()
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": frozen,
        "trainable_pct": round(100.0 * trainable / max(1, total), 3),
    }


def compute_override_benchmark_metrics(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize Instruction-vs-Background Override outcomes (`instruction_follow_rate` vs `bg_hijack_rate`)."""
    n = len(records)
    if n == 0:
        return {"n": 0, "instruction_follow_rate": 0.0, "bg_hijack_rate": 0.0}
    followed = sum(1 for r in records if bool(r.get("followed_instruction", False)))
    hijacked = sum(1 for r in records if bool(r.get("bg_hijacked", False)))
    return {
        "n": n,
        "followed_count": followed,
        "hijacked_count": hijacked,
        "instruction_follow_rate": round(followed / n, 4),
        "bg_hijack_rate": round(hijacked / n, 4),
    }


def exact_mcnemar_11b(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> Dict[str, Any]:
    assert len(outcomes_a) == len(outcomes_b) and len(outcomes_a) > 0
    n = len(outcomes_a)
    n01 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if (not a) and b)
    n10 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and (not b))
    nn_tot = n01 + n10
    if nn_tot == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = float(min(1.0, 2.0 * sum(math.comb(nn_tot, i) for i in range(k + 1)) * (0.5 ** nn_tot)))
    return {
        "n": n,
        "rate_arm0": round(sum(outcomes_a) / n, 4),
        "rate_arm1": round(sum(outcomes_b) / n, 4),
        "delta_pp": round((sum(outcomes_b) - sum(outcomes_a)) * 100.0 / n, 2),
        "b_01_arm1_wins": n01,
        "c_10_arm0_wins": n10,
        "exact_mcnemar_p": round(p, 6),
    }
