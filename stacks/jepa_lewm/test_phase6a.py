#!/usr/bin/env python3
"""CPU-Only Unit-Test Gate for Phase 6A (8 tests: HC-6 StackCube, 0.012m Gate, Dual-View 4-Task).

Verifies ALL Phase 6A invariants before/after GPU execution:
  1. HC-6 `StackCube-v1` procedural Apache-2.0 source audit (zero YCB/NC meshes, zero hidden cubes).
  2. Tightened `0.012 m` causal proprio goal gate:
       - `fw = 0.00846 m` (`step_idx==1` closing transition!) -> `gate == 0.0`!
       - `PushCube / PullCube / StackCube` ALWAYS enforce exact `[0, 0, 0, 0]` (`gate == 0.0`).
       - `PickCube` holding (`0.0183 m`) activates `gate == 1.0` & `delta_goal == goal - tcp`.
  3. `REM-P4-3` bit-identical initialization across ALL 3 `DualViewS1DINOv2WorldModel` arms.
  4. `sample_view_dropout_mask` safety invariant (never drops both cameras simultaneously).
  5. `apply_mild_photojitter` strictly global B/C/S only (zero spatial waves or occlusion boxes).
  6. Equal-SNR (`0.0800`) 4-task (`task_dim=4`) Flow dataset & `2x` sample parity across arms.
  7. `PickCubeFunnelTracker` monotonic 4-stage `StackCube` (`Reach A -> Grasp A -> Lift A -> Solved`).
  8. Pooled `n=192` & grand-pooled `n=576` exhaustive `C(3,2)=3` pairwise stats + 4-stage funnel p-values.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from collect_4task_dualview_phase6 import (
    COMMERCIAL_SAFE_PHASE6_TASKS,
    assert_commercial_safe_phase6_task,
    verify_stackcube_procedural_apache2,
)
from phase4_eval_contract import BLIND_EVAL_SEEDS, EVAL_DOMAINS, PROPRIO_DIM, PickCubeFunnelTracker
from phase5b_dualview_multitask import (
    DualViewS1DINOv2WorldModel,
    apply_mild_photojitter,
    sample_view_dropout_mask,
)
from phase6a_4task_dualview import (
    ARM_ORDER,
    FINGER_HOLD_MIN_M_P6,
    FOUR_TASKS,
    build_4task_goal_flow_dataset,
    compute_4task_pooled_summaries,
    compute_causal_goal_feature_p6_np,
    train_4task_equal_snr_flow,
)
from vjepa2_ac_phase3b import set_all_seeds


def test_1_hc6_stackcube_procedural_apache2() -> None:
    assert "StackCube-v1" in COMMERCIAL_SAFE_PHASE6_TASKS
    rejected = False
    try:
        assert_commercial_safe_phase6_task("PickSingleYCB-v1")
    except ValueError:
        rejected = True
    assert rejected, "HC-6 firewall failed to reject YCB task!"
    audit = verify_stackcube_procedural_apache2()
    assert audit["procedural_primitives_only"] is True
    assert audit["cubeA_and_cubeB_physically_visible"] is True
    assert audit["forbidden_asset_hits"] == []
    assert audit["hidden_objects_lines"] == []
    print("[PASS] test_1_hc6_stackcube_procedural_apache2")


def test_2_tightened_0012m_gate_and_zero_non_pickcube() -> None:
    assert abs(FINGER_HOLD_MIN_M_P6 - 0.012) < 1e-9
    p = np.zeros((5, PROPRIO_DIM), dtype=np.float32)
    p[0, 7:9] = 0.00846  # Phase 5B Push/Pull step_idx==1 transition -> MUST be 0.0!
    p[1, 7:9] = 0.01830  # PickCube holding cube -> MUST be 1.0!
    p[2, 7:9] = 0.01830  # StackCube holding cubeA -> MUST be 0.0 (non-PickCube)!
    p[3, 7:9] = 0.04000  # PickCube open -> MUST be 0.0!
    p[4, 7:9] = 0.00050  # PickCube empty-closed -> MUST be 0.0!
    p[:, 9:12] = np.array([[0.1, 0.2, 0.1]], dtype=np.float32)
    g = np.array([[0.3, 0.5, 0.25]] * 5, dtype=np.float32)
    is_pick = np.array([True, True, False, True, True], dtype=bool)
    out = compute_causal_goal_feature_p6_np(p, g, is_pick)
    assert out.shape == (5, 4)
    assert np.allclose(out[0], 0.0), f"0.00846m triggered gate: {out[0]}"
    assert out[1, 3] == 1.0 and np.allclose(out[1, :3], [0.2, 0.3, 0.15], atol=1e-5)
    assert np.allclose(out[2], 0.0), f"StackCube leaked goal: {out[2]}"
    assert np.allclose(out[3], 0.0) and np.allclose(out[4], 0.0)
    print("[PASS] test_2_tightened_0012m_gate_and_zero_non_pickcube")


def test_3_rem_p4_3_identical_init_all_3_dualview_arms() -> None:
    set_all_seeds(6110)
    m1 = DualViewS1DINOv2WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False)
    set_all_seeds(6110)
    m2 = DualViewS1DINOv2WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192)
    set_all_seeds(6110)
    m3 = DualViewS1DINOv2WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=True, s2_dim=192)
    shared = [k for k in m1.state_dict().keys() if not k.startswith("s2_align_head.")]
    assert len(shared) >= 160
    assert all(torch.equal(m1.state_dict()[k], m2.state_dict()[k]) for k in shared)
    assert all(torch.equal(m1.state_dict()[k], m3.state_dict()[k]) for k in shared)
    assert m1.inference_param_count() == m2.inference_param_count() == m3.inference_param_count()
    print(f"[PASS] test_3_rem_p4_3_identical_init_all_3_dualview_arms (shared={len(shared)}, params={m1.inference_param_count()})")


def test_4_view_dropout_never_drops_both() -> None:
    gen = torch.Generator().manual_seed(42)
    m = sample_view_dropout_mask(2048, p_drop=0.20, generator=gen)
    assert m.shape == (2048, 2)
    assert bool((m.sum(dim=-1) >= 1.0).all().item())
    frac_dropped = float((m.sum(dim=-1) < 2.0).float().mean().item())
    assert 0.15 < frac_dropped < 0.25, f"Unexpected dropout frac: {frac_dropped}"
    print(f"[PASS] test_4_view_dropout_never_drops_both (drop_frac={frac_dropped:.3f})")


def test_5_mild_photojitter_strictly_global_no_spatial_waves() -> None:
    # A spatially uniform image MUST remain spatially uniform after global B/C/S jitter!
    uniform_img = np.full((64, 64, 3), [100, 140, 180], dtype=np.uint8)
    rng = np.random.default_rng(7)
    out = apply_mild_photojitter(uniform_img, rng=rng, strength=0.15)
    assert out.shape == uniform_img.shape and out.dtype == np.uint8
    # Spatial std across H, W MUST be exact 0.0 (proves zero waves, gradients, clutter, or occlusion!)
    assert float(out.std(axis=(0, 1)).max()) == 0.0
    print("[PASS] test_5_mild_photojitter_strictly_global_no_spatial_waves")


def test_6_equal_snr_4task_flow_and_2x_parity() -> None:
    rng = np.random.default_rng(123)
    N_ep, L = 12, 10
    N = N_ep * L
    ep_starts = np.arange(0, N, L, dtype=np.int64)
    ep_lengths = np.full((N_ep,), L, dtype=np.int64)
    ep_tids = np.array([i % 4 for i in range(N_ep)], dtype=np.int64)
    tr_mask = np.array([i < 8 for i in range(N_ep)], dtype=bool)
    z1 = rng.normal(scale=4.5, size=(N, 192)).astype(np.float32)
    z2 = rng.normal(scale=4.5, size=(N, 192)).astype(np.float32)
    prop = rng.normal(size=(N, PROPRIO_DIM)).astype(np.float32)
    prop[:, 7:9] = 0.0183
    goal = rng.normal(scale=0.1, size=(N, 3)).astype(np.float32)
    is_pick = np.repeat(ep_tids == 2, L)
    acts = rng.normal(scale=0.1, size=(N, 8)).astype(np.float32)
    qpos = rng.normal(scale=0.1, size=(N, 9)).astype(np.float32)
    data = build_4task_goal_flow_dataset(
        [z1, z2], prop, goal, is_pick, acts, qpos, ep_starts, ep_lengths, ep_tids, tr_mask, chunk_size=8,
    )
    assert data["task_dim"] == 4
    assert data["num_train_views_concatenated"] == 2
    assert data["num_train_samples_per_epoch"] == 8 * L * 2
    assert abs(data["post_norm_z_mean_dim_std"] - 1.0) < 1e-3
    with tempfile.TemporaryDirectory() as td:
        pol, info = train_4task_equal_snr_flow(
            data, epochs=2, batch_size=32, lr=1e-3, latent_noise_std=0.08, goal_noise_std=0.04,
            seed=1, device=torch.device("cpu"), ckpt_path=Path(td) / "fl.safetensors", tag="u",
        )
        assert abs(info["effective_relative_noise_snr"] - 0.08) < 1e-3
        from flow_in_jepa_latent import denorm_q01_q99_torch
        from phase5b_dualview_multitask import make_goal_flow_norm_tensors
        nt = make_goal_flow_norm_tensors(data, torch.device("cpu"))
        assert "q01_f" in nt and "q99_f" in nt
        ch = pol.sample_chunks(torch.zeros(1, 192), torch.zeros(1, PROPRIO_DIM), torch.zeros(1, 4), task_oh=torch.tensor([[1., 0., 0., 0.]]), num_samples=1, ode_steps=2)
        rel = denorm_q01_q99_torch(ch.reshape(1, -1), nt["q01_f"].unsqueeze(0), nt["q99_f"].unsqueeze(0)).reshape(1, 8, 8)
        assert rel.shape == (1, 8, 8)
    print("[PASS] test_6_equal_snr_4task_flow_and_2x_parity")


def test_7_stackcube_4stage_monotonic_funnel() -> None:
    tr = PickCubeFunnelTracker(np.array([0.0, 0.0, 0.02]), np.array([0.1, 0.0, 0.06]), np.array([0.0, 0.0, 0.25]))
    tr.update(np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.04]), is_grasped=False, is_success=False)
    assert tr.reached_cube and not tr.grasped_cube and not tr.lifted_cube and not tr.solved
    tr.update(np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.02]), is_grasped=True, is_success=False)
    assert tr.grasped_cube and not tr.lifted_cube
    tr.update(np.array([0.0, 0.0, 0.10]), np.array([0.0, 0.0, 0.10]), is_grasped=True, is_success=False)
    assert tr.lifted_cube and not tr.solved
    tr.update(np.array([0.1, 0.0, 0.06]), np.array([0.1, 0.0, 0.14]), is_grasped=False, is_success=True)
    assert tr.solved
    print("[PASS] test_7_stackcube_4stage_monotonic_funnel")


def test_8_pooled_n192_and_grand_n576_stats() -> None:
    rng = np.random.default_rng(77)
    ev = {tid: {dom: {} for dom in EVAL_DOMAINS} for tid in FOUR_TASKS}
    for tid in FOUR_TASKS:
        for dom in EVAL_DOMAINS:
            for arm in ARM_ORDER:
                eps = [
                    {
                        "seed": int(es), "reached_cube": True,
                        "grasped_cube": bool(rng.random() < 0.7),
                        "lifted_cube": bool(rng.random() < 0.5),
                        "solved": bool(rng.random() < 0.4),
                        "init_cube_to_goal_dist_m": 0.22,
                        "final_cube_to_goal_dist_m": float(rng.uniform(0.01, 0.18)),
                    }
                    for es in BLIND_EVAL_SEEDS
                ]
                ev[tid][dom][arm] = {
                    "success_rate": float(np.mean([e["solved"] for e in eps])),
                    "mean_step_latency_ms": 9.8,
                    "mean_replan_latency_ms": 19.6,
                    "episodes": eps,
                }
    p_dom, grand = compute_4task_pooled_summaries(ev)
    for dom in EVAL_DOMAINS:
        assert len(p_dom[dom]["paired_stats_n192"]) == 3
        for arm in ARM_ORDER:
            assert p_dom[dom]["arms"][arm]["num_episodes"] == 192
        for pv in p_dom[dom]["paired_stats_n192"].values():
            assert pv["n"] == 192
            assert set(pv["funnel_stage_stats"].keys()) == {"reached_cube", "grasped_cube", "lifted_cube", "solved"}
    assert len(grand["paired_stats_n576"]) == 3
    for arm in ARM_ORDER:
        assert grand["arms"][arm]["num_episodes"] == 576
    print("[PASS] test_8_pooled_n192_and_grand_n576_stats (n=192 & n=576 verified)")


def main() -> int:
    test_1_hc6_stackcube_procedural_apache2()
    test_2_tightened_0012m_gate_and_zero_non_pickcube()
    test_3_rem_p4_3_identical_init_all_3_dualview_arms()
    test_4_view_dropout_never_drops_both()
    test_5_mild_photojitter_strictly_global_no_spatial_waves()
    test_6_equal_snr_4task_flow_and_2x_parity()
    test_7_stackcube_4stage_monotonic_funnel()
    test_8_pooled_n192_and_grand_n576_stats()
    print("[test_phase6a] ALL 8 PHASE 6A UNIT-TEST GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
