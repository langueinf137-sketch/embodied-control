#!/usr/bin/env python3
"""CPU Unit Tests for Phase 12B (Prompt Disjointness, Active Gate v12, Stop-Grad, Zero-Priv, Conflict Predicate, McNemar)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12b_fusion import (  # noqa: E402
    DEFAULT_GATE_INIT_TANH_12B,
    DEFAULT_LR_CALI_FUSION_12B,
    DEFAULT_LR_POLICY_12B,
    HAS_TORCH,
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


def test_prompts_counts_and_strict_disjointness() -> None:
    expected_tasks = {"PickCube-v1", "PushCube-v1", "PullCube-v1", "StackCube-v1"}
    assert set(TRAIN_PROMPTS_12B.keys()) == expected_tasks
    assert set(UNSEEN_PARAPHRASED_12B.keys()) == expected_tasks
    for t in expected_tasks:
        assert len(TRAIN_PROMPTS_12B[t]) == 8, f"{t} expected 8 train prompts, got {len(TRAIN_PROMPTS_12B[t])}"
        assert len(UNSEEN_PARAPHRASED_12B[t]) == 4, f"{t} expected 4 unseen prompts, got {len(UNSEEN_PARAPHRASED_12B[t])}"
    audit = assert_prompt_sets_disjoint_12b(TRAIN_PROMPTS_12B, UNSEEN_PARAPHRASED_12B)
    assert audit["total_train"] == 32 and audit["total_unseen"] == 16

    # Negative test: overlapping prompt must raise AssertionError
    bad_unseen = dict(UNSEEN_PARAPHRASED_12B)
    bad_unseen["PickCube-v1"] = (TRAIN_PROMPTS_12B["PickCube-v1"][0].upper(),) + UNSEEN_PARAPHRASED_12B["PickCube-v1"][1:]
    try:
        assert_prompt_sets_disjoint_12b(TRAIN_PROMPTS_12B, bad_unseen)
        raise AssertionError("Expected overlap assertion!")
    except AssertionError:
        pass


def test_goal_pos_stripped_and_asserted() -> None:
    s19 = np.arange(19, dtype=np.float32)
    s16 = strip_goal_pos_12b(s19)
    assert s16.shape == (STATE_DIM_12B_ZERO_PRIV,)
    assert np.allclose(s16, np.arange(16, dtype=np.float32))
    assert_no_goal_pos_leak_12b(16, "qpos(9) + tcp_pose(7)")
    for bad_dim, bad_desc in ((19, "qpos(9)+tcp_pose(7)"), (16, "includes goal_pos(3)")):
        try:
            assert_no_goal_pos_leak_12b(bad_dim, bad_desc)
            raise AssertionError(f"Expected assertion for ({bad_dim}, {bad_desc!r})")
        except AssertionError:
            pass


def test_conflict_predicate_judge() -> None:
    a0 = np.array([0.0, 0.0, 0.02], np.float32)
    assert evaluate_physical_conflict_predicate_12b("push_red", a0, 0.03, 0.09, False) == (True, False)
    assert evaluate_physical_conflict_predicate_12b("push_red", a0, 0.12, 0.09, True) == (False, True)
    assert evaluate_physical_conflict_predicate_12b("lift_red", a0, 0.10, 0.02, False) == (True, False)
    assert evaluate_physical_conflict_predicate_12b("lift_red", a0, 0.03, 0.08, False) == (False, True)
    assert evaluate_physical_conflict_predicate_12b("stack_red_on_green", a0, 0.12, 0.08, True) == (True, False)
    assert evaluate_physical_conflict_predicate_12b("stack_red_on_green", a0, 0.09, 0.01, False) == (False, True)


def test_mcnemar_and_metrics_and_batch_fallback() -> None:
    om = compute_override_benchmark_metrics_12b([
        {"followed_instruction": True, "bg_hijacked": False},
        {"followed_instruction": False, "bg_hijacked": True},
        {"followed_instruction": True, "bg_hijacked": False},
        {"followed_instruction": True, "bg_hijacked": False},
    ])
    assert om["instruction_follow_rate"] == 0.75 and om["bg_hijack_rate"] == 0.25

    mc = exact_mcnemar_12b([False] * 8 + [True] * 2, [True] * 10)
    assert mc["b_01_arm1_wins"] == 8 and mc["c_10_arm0_wins"] == 0 and mc["exact_mcnemar_p"] < 0.01

    mc_tie = exact_mcnemar_12b([True, False, True, False], [True, False, True, False])
    assert mc_tie["exact_mcnemar_p"] == 1.0 and mc_tie["delta_pp"] == 0.0

    summ = summarize_outcomes_12b({"arm0": {"clean_id": [True, False, True]}})
    assert summ["arm0"]["clean_id"]["successes"] == 2 and summ["arm0"]["clean_id"]["n"] == 3

    assert resolve_effective_batch_size(32, 40.0) == (32, False)
    assert resolve_effective_batch_size(32, 22.0) == (32, False)
    assert resolve_effective_batch_size(32, 15.0) == (16, True)
    assert resolve_effective_batch_size(16, 15.0) == (16, False)


def test_active_gated_cali_cross_attn_and_optimizer_groups() -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    base = torch.randn(3, 12, 64)
    cali = torch.randn(3, 16, 128, requires_grad=True)
    blk = ActiveGatedCALICrossAttnV12(cond_dim=64, cali_dim=128, num_heads=4, dropout=0.0)

    init_g = float(torch.tanh(blk.gate_alpha).item())
    assert abs(init_g - DEFAULT_GATE_INIT_TANH_12B) < 1e-5, f"Expected tanh(gate_alpha)~0.15, got {init_g}"

    out = blk(base, cali)
    assert out.shape == base.shape
    assert not torch.allclose(out, base, atol=1e-6), "Active gate at init=0.15 must contribute immediately!"

    out.pow(2).sum().backward()
    assert blk.kv_proj[1].weight.grad is not None and blk.kv_proj[1].weight.grad.abs().sum().item() > 0.0
    assert blk.out_proj[1].weight.grad is not None and blk.out_proj[1].weight.grad.abs().sum().item() > 0.0
    assert blk.gate_alpha.grad is not None and blk.gate_alpha.grad.abs().sum().item() > 0.0
    assert cali.grad is None, "CALI-JEPA tokens must remain strictly stop-grad!"

    # Verify 5x LR ratio and cosine decay preserving ratio
    toy_pol = nn.Linear(8, 8)
    groups = build_optimizer_param_groups_12b(toy_pol, blk)
    assert len(groups) == 2
    assert abs(groups[0]["lr"] - DEFAULT_LR_POLICY_12B) < 1e-12
    assert abs(groups[1]["lr"] - DEFAULT_LR_CALI_FUSION_12B) < 1e-12
    assert abs(groups[1]["lr"] / groups[0]["lr"] - 5.0) < 1e-9

    opt = torch.optim.AdamW(groups)
    sched = make_cosine_lr_scheduler_12b(opt, total_steps=100, min_lr_ratio=0.05)
    for _ in range(50):
        sched.step()
    assert abs(opt.param_groups[1]["lr"] / opt.param_groups[0]["lr"] - 5.0) < 1e-6
    assert opt.param_groups[0]["lr"] < DEFAULT_LR_POLICY_12B
    for _ in range(50):
        sched.step()
    assert abs(opt.param_groups[0]["lr"] - DEFAULT_LR_POLICY_12B * 0.05) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - DEFAULT_LR_CALI_FUSION_12B * 0.05) < 1e-9


def run_all_tests(require_torch: bool = False) -> int:
    pure_tests = (
        test_prompts_counts_and_strict_disjointness,
        test_goal_pos_stripped_and_asserted,
        test_conflict_predicate_judge,
        test_mcnemar_and_metrics_and_batch_fallback,
    )
    for fn in pure_tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)

    if HAS_TORCH:
        test_active_gated_cali_cross_attn_and_optimizer_groups()
        print("PASS test_active_gated_cali_cross_attn_and_optimizer_groups", flush=True)
        print("ALL 5 PHASE 12B UNIT TESTS PASSED (torch enabled)", flush=True)
    else:
        if require_torch:
            raise RuntimeError("torch is required (--require-torch) to run ActiveGatedCALICrossAttnV12 tests!")
        print("SKIP test_active_gated_cali_cross_attn_and_optimizer_groups (torch not installed on this host)", flush=True)
        print("ALL 4 PURE-PYTHON/NUMPY PHASE 12B UNIT TESTS PASSED (1 torch test skipped on Mac CPU)", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-torch", action="store_true", default=False)
    args = parser.parse_args()
    return run_all_tests(require_torch=args.require_torch)


if __name__ == "__main__":
    raise SystemExit(main())
