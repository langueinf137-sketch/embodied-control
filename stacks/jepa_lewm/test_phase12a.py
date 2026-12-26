#!/usr/bin/env python3
"""CPU-only Unit Tests for Phase 12A (7D Tactile Wrench, Cured Residual Head, KL Cosine, McNemar, Preview).

Runs cleanly on Mac CPU (without torch for NumPy/Matplotlib checks, clearly reporting skipped
torch-only tests unless `--require-torch` is passed on Colab preflight!).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import (  # noqa: E402
    DEFAULT_RESIDUAL_SCALE_12A,
    LOG_STD_MAX_12A,
    LOG_STD_MIN_12A,
    apply_residual_in_norm_space,
    compare_paired_binary_12a,
    compute_all_mcnemar_12a,
    compute_force_barrier_penalty,
    cosine_kl_coef,
    embed_tactile_wrench_7d,
    enforce_non_pickcube_zero_goal_12a,
    exact_mcnemar_pvalue_12a,
    render_preview_12a,
    sha256_file_12a,
    verify_frozen_base_sha256_12a,
)


def test_tactile_embedding_7d_numpy() -> None:
    z = embed_tactile_wrench_7d(np.zeros(6, dtype=np.float32))
    assert z.shape == (7,), f"Expected shape (7,), got {z.shape}"
    assert np.allclose(z, 0.0, atol=1e-7), f"0 wrench must map to exact 0 vector, got {z}"

    f10 = embed_tactile_wrench_7d(np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert math.isclose(float(f10[0]), math.asinh(1.0), rel_tol=1e-5, abs_tol=1e-5)
    assert np.allclose(f10[1:6], 0.0, atol=1e-7)
    assert float(f10[6]) == 1.0

    # Threshold boundary at 0.5 N
    below = embed_tactile_wrench_7d(np.array([0.49, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    above = embed_tactile_wrench_7d(np.array([0.51, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert float(below[6]) == 0.0 and float(above[6]) == 1.0

    # Torque scale = 1.0 Nm
    tau1 = embed_tactile_wrench_7d(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    assert math.isclose(float(tau1[3]), math.asinh(1.0), rel_tol=1e-5, abs_tol=1e-5)
    assert float(tau1[6]) == 0.0  # ||F|| == 0 -> contact_flag == 0

    # Extreme wrench clipped strictly to [-4, 4], flag == 1.0
    huge = embed_tactile_wrench_7d(
        np.array([[1e6, -1e6, 1e6, 1e6, -1e6, 1e6], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    )
    assert huge.shape == (2, 7)
    assert np.all(huge[0, :6] <= 4.0) and np.all(huge[0, :6] >= -4.0)
    assert np.allclose(huge[0, :6], [4.0, -4.0, 4.0, 4.0, -4.0, 4.0])
    assert float(huge[0, 6]) == 1.0 and np.allclose(huge[1], 0.0)


def test_kl_cosine_decay_and_force_barrier() -> None:
    vals = [cosine_kl_coef(i, 40, kl_start=0.030, kl_end=0.005, critic_warmup_iters=3) for i in range(1, 41)]
    assert all(math.isclose(v, 0.030, abs_tol=1e-9) for v in vals[:4]), f"Warmup/start wrong: {vals[:5]}"
    assert math.isclose(vals[-1], 0.005, abs_tol=1e-9), f"End wrong: {vals[-1]}"
    for a, b in zip(vals, vals[1:]):
        assert b <= a + 1e-12, f"KL cosine must be non-increasing: {a} -> {b}"
    mid = cosine_kl_coef(22, 40, kl_start=0.030, kl_end=0.005, critic_warmup_iters=3)
    assert 0.015 < mid < 0.020, f"Midpoint out of range: {mid}"

    # Softer contact force barrier: 0.005 * min(max(f_norm - 30, 0), 80)
    assert compute_force_barrier_penalty(0.0) == 0.0
    assert compute_force_barrier_penalty(30.0) == 0.0
    assert math.isclose(compute_force_barrier_penalty(50.0), 0.10, abs_tol=1e-9)
    assert math.isclose(compute_force_barrier_penalty(110.0), 0.40, abs_tol=1e-9)
    assert math.isclose(compute_force_barrier_penalty(500.0), 0.40, abs_tol=1e-9)


def test_anti_leakage_sha_and_norm_stats() -> None:
    for t in ("PushCube-v1", "PullCube-v1", "StackCube-v1"):
        enforce_non_pickcube_zero_goal_12a(t, np.zeros(3, np.float32))
        try:
            enforce_non_pickcube_zero_goal_12a(t, np.array([0.01, 0.0, 0.0], np.float32))
            raise AssertionError(f"Expected goal leak assertion on {t}")
        except AssertionError:
            pass
    enforce_non_pickcube_zero_goal_12a("PickCube-v1", np.array([0.1, 0.2, 0.3], np.float32))

    stats_path = THIS_DIR / "p10a_4task_norm_stats.json"
    assert stats_path.is_file(), f"Missing {stats_path}"
    doc = json.loads(stats_path.read_text(encoding="utf-8"))
    a_q01 = np.asarray(doc["a_q01"], dtype=np.float32)
    a_q99 = np.asarray(doc["a_q99"], dtype=np.float32)
    assert float(np.max(np.abs(a_q01[:7]))) < 1.5 and float(np.max(np.abs(a_q99[:7]))) < 1.5

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"frozen_p10a_12a_test")
        p = Path(tf.name)
    try:
        sha = sha256_file_12a(p)
        assert verify_frozen_base_sha256_12a(p, sha, required_prefix=sha[:8]) == sha
        try:
            verify_frozen_base_sha256_12a(p, sha, required_prefix="deadbeef")
            raise AssertionError("Expected prefix mismatch RuntimeError")
        except RuntimeError:
            pass
    finally:
        p.unlink(missing_ok=True)


def test_mcnemar_exact_and_all_6_pairs() -> None:
    assert exact_mcnemar_pvalue_12a(0, 0) == 1.0
    assert math.isclose(exact_mcnemar_pvalue_12a(10, 0), 2.0 * (0.5 ** 10), rel_tol=1e-9)
    res = compare_paired_binary_12a("a0", "a2", [False] * 10 + [True] * 38, [True] * 48)
    assert res["b_01_b_wins"] == 10 and res["c_10_a_wins"] == 0 and res["exact_mcnemar_p"] < 0.01

    ev = {
        "arm0_frozen_p10a_bc": {
            "clean_id": {"outcomes": [True] * 30 + [False] * 18},
            "real_3d_bg_swap": {"outcomes": [True] * 20 + [False] * 28},
        },
        "arm1_residual_vis_proprio": {
            "clean_id": {"outcomes": [True] * 34 + [False] * 14},
            "real_3d_bg_swap": {"outcomes": [True] * 25 + [False] * 23},
        },
        "arm2_residual_vis_proprio_force": {
            "clean_id": {"outcomes": [True] * 39 + [False] * 9},
            "real_3d_bg_swap": {"outcomes": [True] * 31 + [False] * 17},
        },
    }
    stats = compute_all_mcnemar_12a(ev)
    expected_keys = {
        "clean_arm1_vs_arm0",
        "clean_arm2_vs_arm0",
        "clean_arm2_vs_arm1",
        "bg3d_arm1_vs_arm0",
        "bg3d_arm2_vs_arm0",
        "bg3d_arm2_vs_arm1",
    }
    assert set(stats.keys()) == expected_keys, f"Unexpected keys: {stats.keys()}"
    assert stats["clean_arm2_vs_arm0"]["delta_pp"] > 0.0


def test_single_scaling_helper_numpy() -> None:
    base = np.zeros((1, 8, 8), dtype=np.float32)
    da = np.full((1, 8), 0.22, dtype=np.float32)
    eff = apply_residual_in_norm_space(base, da)
    # Applied ONCE (no * 0.25 factor!)
    assert np.allclose(eff, 0.22, atol=1e-6), f"Expected exact single scaling 0.22, got {eff.min()}..{eff.max()}"
    clipped = apply_residual_in_norm_space(np.full((1, 8, 8), 0.90, np.float32), da)
    assert np.allclose(clipped, 1.0, atol=1e-6)


def test_preview_render_helper() -> None:
    hist1 = [{"iter": i, "train_sr": min(0.95, 0.55 + 0.01 * i), "val_sr": (0.65 + 0.005 * i if i % 8 == 0 else None)} for i in range(1, 41)]
    hist2 = [{"iter": i, "train_sr": min(0.98, 0.60 + 0.01 * i), "val_sr": (0.70 + 0.005 * i if i % 8 == 0 else None)} for i in range(1, 41)]
    mock_report = {
        "gpu_name": "NVIDIA L4 (mock)",
        "wrench_gate": {"free_space_max_norm": 0.0, "contact_max_norm": 24.5, "passed": True},
        "latency_summary": {"arm2_mean_step_ms_replan4": 8.4},
        "train": {
            "arm1_residual_vis_proprio": {"history": hist1},
            "arm2_residual_vis_proprio_force": {"history": hist2},
        },
        "eval": {
            "arm0_frozen_p10a_bc": {
                "clean_id": {"success_rate": 0.646, "mean_step_ms_replan2": 16.2, "nonzero_contact_step_ratio": 0.21},
                "real_3d_bg_swap": {"success_rate": 0.417},
            },
            "arm1_residual_vis_proprio": {
                "clean_id": {"success_rate": 0.708, "mean_step_ms_replan2": 16.6, "nonzero_contact_step_ratio": 0.25},
                "real_3d_bg_swap": {"success_rate": 0.479},
            },
            "arm2_residual_vis_proprio_force": {
                "clean_id": {"success_rate": 0.812, "mean_step_ms_replan2": 16.9, "nonzero_contact_step_ratio": 0.34},
                "real_3d_bg_swap": {"success_rate": 0.562},
                "clean_id_replan4": {"mean_step_ms_replan4": 8.4},
            },
        },
    }
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        out_png = Path(tf.name)
    try:
        render_preview_12a(mock_report, out_png)
        data = out_png.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n", "Output is not a valid PNG"
        assert len(data) < 1024 * 1024, f"Preview PNG too large: {len(data)} bytes"
    finally:
        out_png.unlink(missing_ok=True)


def test_residual_head_v12_torch() -> None:
    from phase12a_residual_force import SafeResidualRLHeadV12

    vis = torch.randn(4, 256)
    prop = torch.randn(4, 16)
    ba = torch.randn(4, 8)
    w_zero = torch.zeros(4, 6)
    w_big = torch.tensor([[1e5, -1e5, 50.0, 20.0, -20.0, 5.0]] * 4, dtype=torch.float32)

    # Torch 7D tactile embedding parity
    e0 = embed_tactile_wrench_7d(w_zero)
    eb = embed_tactile_wrench_7d(w_big)
    assert e0.shape == (4, 7) and torch.allclose(e0, torch.zeros_like(e0))
    assert float(eb[:, :6].abs().max()) <= 4.0 and torch.allclose(eb[:, 6], torch.ones(4))

    # Arm 1 vs Arm 2 input dim diff == +7 dims!
    arm1 = SafeResidualRLHeadV12(use_force=False)
    arm2 = SafeResidualRLHeadV12(use_force=True)
    assert arm2.input_dim - arm1.input_dim == 7, f"Expected +7 dims, got {arm2.input_dim} - {arm1.input_dim}"
    assert arm1.residual_scale == DEFAULT_RESIDUAL_SCALE_12A
    assert arm2.residual_scale == DEFAULT_RESIDUAL_SCALE_12A

    # Step 0 zero-init identity
    da1, _, _, mu1 = arm1.act(vis, prop, ba, deterministic=True)
    da2, lp2, _, mu2 = arm2.act(vis, prop, ba, w_zero, deterministic=True)
    assert torch.allclose(da1, torch.zeros_like(da1), atol=1e-7)
    assert torch.allclose(mu1, torch.zeros_like(mu1), atol=1e-7)
    assert torch.allclose(da2, torch.zeros_like(da2), atol=1e-7)
    assert torch.allclose(mu2, torch.zeros_like(mu2), atol=1e-7)

    # Arm 2 requires wrench_6d
    try:
        arm2.act(vis, prop, ba, wrench_6d=None, deterministic=True)
        raise AssertionError("Expected ValueError when wrench_6d omitted for Arm 2")
    except ValueError:
        pass

    # log_std clamp [-4.50, -2.80] (init -3.70 -> std ~= 0.025)
    with torch.no_grad():
        assert torch.allclose(arm2.log_std, torch.full((8,), -3.70))
        arm2.log_std.fill_(5.0)
    _, std_hi, _ = arm2(vis, prop, ba, w_zero)
    assert torch.allclose(std_hi, torch.full_like(std_hi, math.exp(LOG_STD_MAX_12A)), atol=1e-6)
    with torch.no_grad():
        arm2.log_std.fill_(-10.0)
    _, std_lo, _ = arm2(vis, prop, ba, w_zero)
    assert torch.allclose(std_lo, torch.full_like(std_lo, math.exp(LOG_STD_MIN_12A)), atol=1e-6)
    with torch.no_grad():
        arm2.log_std.fill_(-3.70)

    # Single scaling bound: |da| <= residual_scale even with huge mu_head weights
    with torch.no_grad():
        arm2.mu_head.weight.fill_(10.0)
    da_sat, _, _, mu_sat = arm2.act(vis, prop, ba, w_big, deterministic=True)
    assert float(mu_sat.abs().max()) <= DEFAULT_RESIDUAL_SCALE_12A + 1e-6
    assert float(da_sat.abs().max()) <= DEFAULT_RESIDUAL_SCALE_12A + 1e-6
    assert float(da_sat.abs().max()) > 0.20, "Residual should reach near 0.22 (no 0.25 double-scaling!)"

    # Critic warmup freezes actor grads cleanly
    arm2.zero_grad(set_to_none=True)
    arm2.set_actor_trainable(False)
    adv = torch.randn(4)
    ret = torch.randn(4)
    loss_cw, st_cw = arm2.compute_kl_anchored_ppo_loss(
        vis, prop, ba, da2.detach(), lp2.detach(), adv, ret, wrench_6d=w_zero, critic_only=True
    )
    loss_cw.backward()
    assert st_cw["critic_only"] is True and torch.isfinite(loss_cw)
    assert arm2.mu_head.weight.grad is None
    assert arm2.critic[0].weight.grad is not None

    # Full PPO update trains actor & critic with finite loss
    arm2.zero_grad(set_to_none=True)
    arm2.set_actor_trainable(True)
    loss_full, st_full = arm2.compute_kl_anchored_ppo_loss(
        vis, prop, ba, da2.detach(), lp2.detach(), adv, ret, wrench_6d=w_zero,
        kl_coef=0.030, vf_coef=0.25, critic_only=False,
    )
    loss_full.backward()
    assert st_full["critic_only"] is False and torch.isfinite(loss_full)
    assert arm2.mu_head.weight.grad is not None


def run_all_tests(*, require_torch: bool = False) -> int:
    tests = [
        test_tactile_embedding_7d_numpy,
        test_kl_cosine_decay_and_force_barrier,
        test_anti_leakage_sha_and_norm_stats,
        test_mcnemar_exact_and_all_6_pairs,
        test_single_scaling_helper_numpy,
        test_preview_render_helper,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)

    if _HAS_TORCH:
        test_residual_head_v12_torch()
        print("PASS test_residual_head_v12_torch", flush=True)
        print("ALL 7 PHASE 12A UNIT TESTS PASSED", flush=True)
    elif require_torch:
        raise RuntimeError("--require-torch passed, but torch is NOT installed!")
    else:
        print(
            "SKIP test_residual_head_v12_torch (torch not installed in local Mac Python; "
            "enforced via --require-torch on Colab)",
            flush=True,
        )
        print("ALL 6 CPU NUMPY/MATPLOTLIB PHASE 12A UNIT TESTS PASSED", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-torch", action="store_true")
    args = parser.parse_args()
    return run_all_tests(require_torch=args.require_torch)


if __name__ == "__main__":
    raise SystemExit(main())
