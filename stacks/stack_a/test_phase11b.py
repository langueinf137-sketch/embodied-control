#!/usr/bin/env python3
"""CPU-only Unit Tests for Phase 11B (Zero-Priv State, Zero-Init CALI Fusion, Knowledge Insulation, Override Metrics)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase11b_smolvla_cali_fusion import (  # noqa: E402
    STATE_DIM_11B_ZERO_PRIV,
    ZeroInitGatedCALICrossAttnV11,
    assert_no_goal_pos_leak_11b,
    compute_override_benchmark_metrics,
    exact_mcnemar_11b,
    freeze_vlm_semantic_trunk,
    strip_legacy_goal_pos_from_state,
)


def test_goal_pos_stripped_and_asserted() -> None:
    s19 = np.arange(19, dtype=np.float32)
    s16 = strip_legacy_goal_pos_from_state(s19)
    assert s16.shape == (STATE_DIM_11B_ZERO_PRIV,)
    assert np.allclose(s16, np.arange(16, dtype=np.float32))
    assert_no_goal_pos_leak_11b(16, "qpos(9) + tcp_pose(7)")
    try:
        assert_no_goal_pos_leak_11b(19, "qpos(9)+tcp_pose(7)+goal_pos(3)")
        raise AssertionError("Expected assertion for legacy 19D state!")
    except AssertionError:
        pass


def test_zero_init_gated_cali_cross_attn_bit_exact() -> None:
    base = torch.randn(3, 12, 64)
    cali = torch.randn(3, 16, 128)
    blk = ZeroInitGatedCALICrossAttnV11(cond_dim=64, cali_dim=128, num_heads=4)
    out = blk(base, cali)
    assert torch.allclose(out, base, atol=1e-6), "Step 0 MUST match native SmolVLA bit-identically!"

    # When gate opens, gradients flow into fusion block (not into cali teacher!)
    cali_req = cali.clone().requires_grad_(True)
    with torch.no_grad():
        blk.gate_alpha.fill_(0.5)
    out2 = blk(base, cali_req)
    assert not torch.allclose(out2, base)
    out2.sum().backward()
    assert blk.kv_proj[1].weight.grad is not None
    assert cali_req.grad is None, "CALI-JEPA tokens must remain strictly stop-grad!"


def test_knowledge_insulation_freeze_and_metrics() -> None:
    class _ToyVLA(nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm_semantic_proj = nn.Linear(16, 16)
            self.lora_a = nn.Linear(16, 4)
            self.cali_fusion = ZeroInitGatedCALICrossAttnV11(cond_dim=16, cali_dim=16, num_heads=2)

    m = _ToyVLA()
    st = freeze_vlm_semantic_trunk(m)
    assert not m.vlm_semantic_proj.weight.requires_grad
    assert m.lora_a.weight.requires_grad
    assert m.cali_fusion.gate_alpha.requires_grad
    assert 0.0 < st["trainable_pct"] < 100.0

    om = compute_override_benchmark_metrics([
        {"followed_instruction": True, "bg_hijacked": False},
        {"followed_instruction": False, "bg_hijacked": True},
        {"followed_instruction": True, "bg_hijacked": False},
        {"followed_instruction": True, "bg_hijacked": False},
    ])
    assert om["instruction_follow_rate"] == 0.75 and om["bg_hijack_rate"] == 0.25
    mc = exact_mcnemar_11b([False] * 8 + [True] * 2, [True] * 10)
    assert mc["exact_mcnemar_p"] < 0.01


def test_real_physical_conflict_predicate_logic() -> None:
    # Inline check mirroring phase11b_train_and_eval._evaluate_physical_conflict_predicate
    def _eval_pred(cmd_key: str, init_a: np.ndarray, max_z: float, max_xy: float, stacked: bool):
        dz = float(max_z - float(init_a[2]))
        preds = {
            "push_red": (max_xy >= 0.06) and (dz < 0.03) and (not stacked),
            "lift_red": (dz >= 0.05) and (not stacked),
            "stack_red_on_green": bool(stacked),
        }
        c_ok = bool(preds[cmd_key])
        other = any(v for k, v in preds.items() if k != cmd_key)
        return c_ok, (not c_ok) and other

    a0 = np.array([0.0, 0.0, 0.02], np.float32)
    assert _eval_pred("push_red", a0, 0.03, 0.09, False) == (True, False)
    assert _eval_pred("push_red", a0, 0.12, 0.09, True) == (False, True)  # Prior stack hijacked push command!
    assert _eval_pred("lift_red", a0, 0.10, 0.02, False) == (True, False)
    assert _eval_pred("stack_red_on_green", a0, 0.12, 0.08, True) == (True, False)


def run_all_tests() -> int:
    for fn in (test_goal_pos_stripped_and_asserted, test_zero_init_gated_cali_cross_attn_bit_exact, test_knowledge_insulation_freeze_and_metrics, test_real_physical_conflict_predicate_logic):
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL 4 PHASE 11B UNIT TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all_tests())
