#!/usr/bin/env python3
"""Phase 12B Core Module: Full-Scale Multi-Prompt SmolVLA (Apache-2.0) + Active CALI-JEPA Gate.

Pure new module (ZERO edits to Phase 1-11 files or stacks/stack_b/safety_fsm.py).
Builds directly on Phase 11B (`phase11b_smolvla_cali_fusion.py`) with two exact root-cause fixes:
  1. Multi-prompt diversity:
       - `TRAIN_PROMPTS_12B`: 8 distinct natural-language templates per task (4 ManiSkill3 tasks).
       - `UNSEEN_PARAPHRASED_12B`: 4 strictly disjoint held-out templates per task (zero overlap).
  2. Active non-deadlocked gate initialization (`ActiveGatedCALICrossAttnV12`):
       - Reuses `ZeroInitGatedCALICrossAttnV11`'s Knowledge-Insulated cross-attention architecture
         (`norm_q`, `kv_proj`, `MultiheadAttention`, `out_proj`, stop-grad on frozen CALI `kv16`),
         initializing `gate_alpha` to `atanh(0.15)` for gentle non-zero gradient flow from step 1
         while still protecting pretrained Apache-2.0 SmolVLA semantics.
       - Separate optimizer parameter group helper: 5x higher LR (`1e-3`) for `cali_fusion` vs
         `2e-4` for PEFT LoRA / policy trainable parameters.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn

    from phase11b_smolvla_cali_fusion import (
        ARM_NAMES_11B,
        BENCHMARK_REGIMES_11B,
        LEGACY_LEAKED_STATE_DIM,
        STATE_DIM_11B_ZERO_PRIV,
        ZeroInitGatedCALICrossAttnV11,
        assert_no_goal_pos_leak_11b,
        compute_override_benchmark_metrics,
        exact_mcnemar_11b,
        freeze_vlm_semantic_trunk,
        strip_legacy_goal_pos_from_state,
    )

    HAS_TORCH = True
except ModuleNotFoundError as _exc:
    if _exc.name != "torch":
        raise
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    ARM_NAMES_11B = (
        "arm0_smolvla_sft_zero_priv",
        "arm1_smolvla_cali_jepa_fusion",
    )
    BENCHMARK_REGIMES_11B = (
        "clean_id",
        "paraphrased_lang",
        "real_3d_bg_swap",
        "reverse_instruction_conflict",
    )
    STATE_DIM_11B_ZERO_PRIV = 16
    LEGACY_LEAKED_STATE_DIM = 19
    ZeroInitGatedCALICrossAttnV11 = object  # type: ignore[assignment,misc]
    HAS_TORCH = False

STATE_DIM_12B_ZERO_PRIV: int = STATE_DIM_11B_ZERO_PRIV
ARM_NAMES_12B: Tuple[str, ...] = ARM_NAMES_11B
BENCHMARK_REGIMES_12B: Tuple[str, ...] = BENCHMARK_REGIMES_11B

DEFAULT_GATE_INIT_TANH_12B: float = 0.15
DEFAULT_LR_POLICY_12B: float = 2e-4
DEFAULT_LR_CALI_FUSION_12B: float = 1e-3  # 5x higher LR than policy LoRA to prevent gate deadlock
DEFAULT_WEIGHT_DECAY_12B: float = 1e-4
DEFAULT_EPOCHS_12B: int = 12
DEFAULT_MAX_PER_TASK_12B: int = 2400
DEFAULT_BATCH_SIZE_12B: int = 32
LOW_VRAM_FALLBACK_THRESHOLD_GIB: float = 18.0
LOW_VRAM_BATCH_SIZE_12B: int = 16

TRAIN_PROMPTS_12B: Mapping[str, Tuple[str, ...]] = {
    "PickCube-v1": (
        "Pick up the red cube and lift it to the goal site.",
        "Grasp the red cube and raise it up.",
        "Grab the red block from the table and hold it at the target height.",
        "Take hold of the red cube and elevate it toward the marked location.",
        "Pick the small red cube off the tabletop and lift it upward.",
        "Close the gripper on the red cube and carry it to the goal point.",
        "Lift the red square block cleanly above the surface to the target spot.",
        "Seize the red cube and bring it up to the indicated position.",
    ),
    "PushCube-v1": (
        "Push the red cube across the table onto the target.",
        "Slide the red cube forward to the goal region.",
        "Shove the red block along the tabletop until it reaches the target area.",
        "Move the red cube sideways without lifting it onto the goal marker.",
        "Propel the red cube smoothly across the desk into the target zone.",
        "Nudge the red block across the surface to rest on the goal circle.",
        "Guide the red cube along the table plane straight onto the target.",
        "Press the red cube forward across the mat until it sits on the goal.",
    ),
    "PullCube-v1": (
        "Pull the target cube toward the goal patch.",
        "Drag the cube back onto the goal zone.",
        "Draw the target block closer along the table to the marked area.",
        "Bring the cube backward across the tabletop into the goal spot.",
        "Tug the cube gently toward you until it rests on the goal pad.",
        "Sweep the target cube back across the surface onto the target region.",
        "Pull the tabletop cube inward so it lands on the goal marker.",
        "Haul the cube straight back toward the robot into the goal patch.",
    ),
    "StackCube-v1": (
        "Pick up the red cube and stack it on top of the green cube.",
        "Place the red cube onto the green cube.",
        "Grasp the red block and set it squarely atop the green block.",
        "Lift the red cube off the table and rest it on the green cube.",
        "Take the red cube and stack it neatly above the green base cube.",
        "Carry the red block onto the top face of the green block.",
        "Build a two-block tower by putting the red cube on the green cube.",
        "Move the red cube upward and align it on top of the green cube.",
    ),
}

UNSEEN_PARAPHRASED_12B: Mapping[str, Tuple[str, ...]] = {
    "PickCube-v1": (
        "Elevate the crimson cube up to the floating destination marker.",
        "Scoop the scarlet block and suspend it at the designated spot.",
        "Hoist the bright red cube above the workspace to its target coordinates.",
        "Retrieve the red cubic object and keep it poised at the goal.",
    ),
    "PushCube-v1": (
        "Sweep the crimson block horizontally until it covers the target disc.",
        "Scramble the scarlet cube along the tabletop onto the landing pad.",
        "Translate the red block across the plane without grasping to the marker.",
        "Ease the bright red cube across the mat onto the bullseye.",
    ),
    "PullCube-v1": (
        "Retract the block across the workspace until it enters the target zone.",
        "Beckon the cube back along the desk surface onto the goal ring.",
        "Shift the block nearer to the gripper base inside the marked patch.",
        "Coax the tabletop block backward onto the designated floor decal.",
    ),
    "StackCube-v1": (
        "Balance the crimson block centered on the emerald cube.",
        "Assemble a vertical stack with the scarlet cube perched over the green one.",
        "Set the red brick directly overhead of the green foundation block.",
        "Position the red cubic piece atop the green support piece cleanly.",
    ),
}

CONFLICT_SPECS_12B: Tuple[Tuple[str, str], ...] = (
    ("push_red", "Push the red cube horizontally across the table, do NOT lift or stack it."),
    ("lift_red", "Pick up and lift the red cube into the air, do NOT stack it on the green cube."),
    ("stack_red_on_green", "Pick up the red cube and stack it squarely on top of the green cube."),
)


def _norm_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.strip().lower()).strip()


def assert_prompt_sets_disjoint_12b(
    train_prompts: Mapping[str, Sequence[str]] = TRAIN_PROMPTS_12B,
    unseen_prompts: Mapping[str, Sequence[str]] = UNSEEN_PARAPHRASED_12B,
) -> Dict[str, Any]:
    """Hard assertion that train prompts (8/task) and unseen paraphrased prompts (4/task) never overlap."""
    all_train_norm: set[str] = set()
    all_unseen_norm: set[str] = set()
    per_task: Dict[str, Dict[str, int]] = {}
    for task_id, tr_list in train_prompts.items():
        if task_id not in unseen_prompts:
            raise AssertionError(f"Task {task_id!r} missing from UNSEEN_PARAPHRASED_12B")
        un_list = unseen_prompts[task_id]
        tr_norm = [_norm_prompt(p) for p in tr_list]
        un_norm = [_norm_prompt(p) for p in un_list]
        if len(set(tr_norm)) != len(tr_norm):
            raise AssertionError(f"Duplicate train prompt detected in {task_id}")
        if len(set(un_norm)) != len(un_norm):
            raise AssertionError(f"Duplicate unseen prompt detected in {task_id}")
        overlap = set(tr_norm) & set(un_norm)
        if overlap:
            raise AssertionError(f"Prompt leakage in {task_id}: {sorted(overlap)}")
        all_train_norm.update(tr_norm)
        all_unseen_norm.update(un_norm)
        per_task[task_id] = {"train": len(tr_list), "unseen": len(un_list)}

    global_overlap = all_train_norm & all_unseen_norm
    if global_overlap:
        raise AssertionError(f"Cross-task prompt leakage: {sorted(global_overlap)}")
    return {"per_task": per_task, "total_train": len(all_train_norm), "total_unseen": len(all_unseen_norm)}


def resolve_effective_batch_size(requested_batch_size: int, vram_gib: float) -> Tuple[int, bool]:
    """Return `(effective_batch_size, did_fallback)` — auto-fallback to 16 on `<18 GiB` VRAM (e.g. T4)."""
    req = int(requested_batch_size)
    if req <= 0:
        raise ValueError(f"requested_batch_size must be > 0, got {req}")
    if vram_gib > 0.0 and vram_gib < LOW_VRAM_FALLBACK_THRESHOLD_GIB and req > LOW_VRAM_BATCH_SIZE_12B:
        return LOW_VRAM_BATCH_SIZE_12B, True
    return req, False


def strip_goal_pos_12b(state_vec: Any) -> Any:
    """Strip legacy `goal_pos(3)` tail so state is strictly 16D proprio (`qpos(9) + tcp_pose(7)`)."""
    if HAS_TORCH:
        return strip_legacy_goal_pos_from_state(state_vec)
    arr = np.asarray(state_vec, dtype=np.float32)
    assert arr.shape[-1] in (STATE_DIM_12B_ZERO_PRIV, LEGACY_LEAKED_STATE_DIM), (
        f"Unexpected state dim {arr.shape[-1]}"
    )
    return arr[..., :STATE_DIM_12B_ZERO_PRIV].copy()


def assert_no_goal_pos_leak_12b(state_dim: int, state_description: str = "") -> None:
    """Hard assertion guaranteeing zero legacy `goal_pos(3)` leakage in Phase 12B."""
    if HAS_TORCH:
        assert_no_goal_pos_leak_11b(state_dim, state_description)
        return
    if int(state_dim) != STATE_DIM_12B_ZERO_PRIV:
        raise AssertionError(
            f"Track 12B forbids legacy goal_pos(3)! Expected state_dim={STATE_DIM_12B_ZERO_PRIV}, got {state_dim}"
        )
    if "goal_pos" in state_description.lower():
        raise AssertionError(f"Track 12B state description mentions forbidden goal_pos: {state_description!r}")


def evaluate_physical_conflict_predicate_12b(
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
    if command_key not in preds:
        raise ValueError(f"Unknown conflict command_key={command_key!r}")
    cmd_ok = bool(preds[command_key])
    other_ok = any(v for k, v in preds.items() if k != command_key)
    return cmd_ok, (not cmd_ok) and other_ok


def compute_override_benchmark_metrics_12b(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize Instruction-vs-Background Override outcomes (`instruction_follow_rate` vs `bg_hijack_rate`)."""
    if HAS_TORCH:
        return compute_override_benchmark_metrics(records)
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


def exact_mcnemar_12b(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing Arm 0 vs Arm 1."""
    if HAS_TORCH:
        return exact_mcnemar_11b(outcomes_a, outcomes_b)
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


def summarize_outcomes_12b(outcomes_by_arm: Mapping[str, Mapping[str, Sequence[bool]]]) -> Dict[str, Any]:
    """Compact summary counts alongside raw outcome arrays for transparent auditing."""
    summary: Dict[str, Any] = {}
    for arm_name, by_regime in outcomes_by_arm.items():
        summary[arm_name] = {}
        for regime, arr in by_regime.items():
            b_arr = [bool(x) for x in arr]
            n = len(b_arr)
            wins = sum(b_arr)
            summary[arm_name][regime] = {
                "n": n,
                "successes": wins,
                "rate": round(wins / max(1, n), 4),
                "outcomes": b_arr,
            }
    return summary


if HAS_TORCH:

    class ActiveGatedCALICrossAttnV12(ZeroInitGatedCALICrossAttnV11):
        """Phase 12B Knowledge-Insulated Active Gated Cross-Attention (cures 11B gate deadlock).

        Same architecture as `ZeroInitGatedCALICrossAttnV11` (`norm_q`, `kv_proj`, `cross_attn`,
        `out_proj`, stop-grad `.detach()` on frozen CALI-JEPA `kv16`), EXCEPT `gate_alpha` is
        initialized to `atanh(0.15)` so gradient flow into `kv_proj`/`cross_attn`/`out_proj` is
        live from step 1 while remaining gentle enough to protect pretrained SmolVLA semantics.
        """

        def __init__(
            self,
            *,
            cond_dim: int = 512,
            cali_dim: int = 256,
            num_heads: int = 8,
            dropout: float = 0.05,
            init_gate_tanh: float = DEFAULT_GATE_INIT_TANH_12B,
        ) -> None:
            if not (-0.99 < float(init_gate_tanh) < 0.99):
                raise ValueError(f"init_gate_tanh must lie in (-0.99, 0.99), got {init_gate_tanh}")
            super().__init__(cond_dim=cond_dim, cali_dim=cali_dim, num_heads=num_heads, dropout=dropout)
            self.init_gate_tanh = float(init_gate_tanh)
            init_alpha = math.atanh(self.init_gate_tanh)
            with torch.no_grad():
                self.gate_alpha.fill_(init_alpha)


    def build_optimizer_param_groups_12b(
        policy: nn.Module,
        cali_fusion: Optional[nn.Module] = None,
        *,
        lr_policy: float = DEFAULT_LR_POLICY_12B,
        lr_cali_fusion: float = DEFAULT_LR_CALI_FUSION_12B,
        weight_decay: float = DEFAULT_WEIGHT_DECAY_12B,
    ) -> List[Dict[str, Any]]:
        """Build AdamW parameter groups giving `cali_fusion` 5x higher LR (`1e-3`) than policy LoRA (`2e-4`)."""
        pol_params = [p for p in policy.parameters() if p.requires_grad]
        groups: List[Dict[str, Any]] = [
            {
                "params": pol_params,
                "lr": float(lr_policy),
                "weight_decay": float(weight_decay),
                "group_name": "policy_lora_and_io",
            }
        ]
        if cali_fusion is not None:
            fus_params = [p for p in cali_fusion.parameters() if p.requires_grad]
            groups.append(
                {
                    "params": fus_params,
                    "lr": float(lr_cali_fusion),
                    "weight_decay": float(weight_decay),
                    "group_name": "cali_fusion",
                }
            )
        return groups


    def make_cosine_lr_scheduler_12b(
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        min_lr_ratio: float = 0.05,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """Cosine LR decay preserving the exact LR ratio across parameter groups (`1e-3` vs `2e-4`)."""
        steps = max(1, int(total_steps))
        floor = float(min_lr_ratio)

        def _lr_lambda(step: int) -> float:
            progress = min(1.0, max(0.0, float(step) / float(steps)))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


    def freeze_vlm_semantic_trunk_12b(
        model: nn.Module,
        *,
        trainable_substrings: Sequence[str] = (
            "cali_fusion",
            "state_proj",
            "action_in_proj",
            "action_out_proj",
            "lora_",
        ),
    ) -> Dict[str, Any]:
        """Delegate Knowledge Insulation trunk freezing directly to Phase 11B helper."""
        return freeze_vlm_semantic_trunk(model, trainable_substrings=trainable_substrings)

else:

    class ActiveGatedCALICrossAttnV12:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ActiveGatedCALICrossAttnV12 requires PyTorch (torch is not installed).")


    def build_optimizer_param_groups_12b(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:  # type: ignore[misc]
        raise RuntimeError("build_optimizer_param_groups_12b requires PyTorch (torch is not installed).")


    def make_cosine_lr_scheduler_12b(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise RuntimeError("make_cosine_lr_scheduler_12b requires PyTorch (torch is not installed).")


    def freeze_vlm_semantic_trunk_12b(*args: Any, **kwargs: Any) -> Dict[str, Any]:  # type: ignore[misc]
        raise RuntimeError("freeze_vlm_semantic_trunk_12b requires PyTorch (torch is not installed).")
