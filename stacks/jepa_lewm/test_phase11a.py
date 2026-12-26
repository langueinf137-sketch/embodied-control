#!/usr/bin/env python3
"""CPU-only Unit Tests for Phase 11A (Safe Residual RL, Real Wrench Audit, Anti-Leakage, Exact McNemar)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase11a_residual_force import (  # noqa: E402
    SafeResidualRLHeadV11,
    compare_paired_binary_11a,
    enforce_non_pickcube_zero_goal,
    extract_real_sapien_ee_wrench,
    normalize_wrench_6d,
    sha256_file_11a,
    verify_contact_wrench_free_space_vs_contact,
    verify_frozen_base_sha256,
)


def test_anti_leakage_zero_goal() -> None:
    for t in ("PushCube-v1", "PullCube-v1", "StackCube-v1"):
        enforce_non_pickcube_zero_goal(t, np.zeros(3, np.float32))
        try:
            enforce_non_pickcube_zero_goal(t, np.array([0.01, 0.0, 0.0], np.float32))
            raise AssertionError(f"Expected goal leak assertion on {t}")
        except AssertionError:
            pass
    # PickCube-v1 permits goal
    enforce_non_pickcube_zero_goal("PickCube-v1", np.array([0.1, 0.2, 0.3], np.float32))


def test_zero_init_bounded_residual_head() -> None:
    vis = torch.randn(4, 256)
    prop = torch.randn(4, 16)
    ba = torch.randn(4, 8)
    w = torch.zeros(4, 6)

    # Arm 1 (no force)
    arm1 = SafeResidualRLHeadV11(use_force=False, residual_scale=0.18)
    da1, _, _, mu1 = arm1.act(vis, prop, ba, deterministic=True)
    assert torch.allclose(da1, torch.zeros_like(da1), atol=1e-7)
    assert torch.allclose(mu1, torch.zeros_like(mu1), atol=1e-7)

    # Arm 2 (with real 6-DoF wrench)
    arm2 = SafeResidualRLHeadV11(use_force=True, residual_scale=0.18)
    da2, lp2, val2, mu2 = arm2.act(vis, prop, ba, w, deterministic=True)
    assert torch.allclose(da2, torch.zeros_like(da2), atol=1e-7)
    # Must raise if wrench omitted for Arm 2!
    try:
        arm2.act(vis, prop, ba, wrench_6d=None, deterministic=True)
        raise AssertionError("Expected ValueError when wrench omitted for Arm 2")
    except ValueError:
        pass

    # KL-anchored PPO step produces finite loss & stays bounded
    adv = torch.randn(4)
    ret = torch.randn(4)
    loss, stats = arm2.compute_kl_anchored_ppo_loss(vis, prop, ba, da2, lp2.detach(), adv, ret, wrench_6d=w)
    assert torch.isfinite(loss) and stats["anchor_kl"] >= 0.0


def test_real_sapien_wrench_mock_free_vs_contact() -> None:
    class _Pose:
        def __init__(self, p):
            self.p = np.array(p, dtype=np.float32)

    class _Link:
        def __init__(self, name, p):
            self.name = name
            self.pose = _Pose(p)

    class _Robot:
        def __init__(self, f_map):
            self.links = [_Link("panda_hand_tcp", [0.0, 0.0, 0.2]), _Link("panda_leftfinger", [0.0, 0.02, 0.2])]
            self._f_map = f_map

        def get_net_contact_forces(self, names):
            return self._f_map[names[0]]

    class _Env:
        def __init__(self, f_map):
            self.agent = type("A", (), {"robot": _Robot(f_map), "tcp": _Link("panda_hand_tcp", [0.0, 0.0, 0.2])})()
            self.scene = object()

    w_free = extract_real_sapien_ee_wrench(_Env({"panda_hand_tcp": [0, 0, 0], "panda_leftfinger": [0, 0, 0]}))
    w_cont = extract_real_sapien_ee_wrench(_Env({"panda_hand_tcp": [0, 0, 0], "panda_leftfinger": [5.0, 0, -2.0]}))
    assert np.allclose(w_free, 0.0)
    assert float(np.linalg.norm(w_cont[:3])) > 5.0
    assert float(np.linalg.norm(w_cont[3:])) > 0.0  # r x F nonzero!

    chk = verify_contact_wrench_free_space_vs_contact([w_free], [w_cont])
    assert chk["passed"] is True
    assert np.allclose(normalize_wrench_6d(w_free), 0.0)


def test_sha256_and_mcnemar() -> None:
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(b"frozen_p10a_test")
        p = Path(tf.name)
    try:
        sha = sha256_file_11a(p)
        assert verify_frozen_base_sha256(p, sha) == sha
    finally:
        p.unlink(missing_ok=True)
    res = compare_paired_binary_11a("a0", "a2", [False] * 10 + [True] * 38, [True] * 48)
    assert res["b_01_b_wins"] == 10 and res["exact_mcnemar_p"] < 0.01


def run_all_tests() -> int:
    for fn in (test_anti_leakage_zero_goal, test_zero_init_bounded_residual_head, test_real_sapien_wrench_mock_free_vs_contact, test_sha256_and_mcnemar):
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL 4 PHASE 11A UNIT TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all_tests())
