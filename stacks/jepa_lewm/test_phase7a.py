#!/usr/bin/env python3
"""CPU-Only Unit-Test Gate for Phase 7A (10 comprehensive tests).

Verifies ALL Phase 7A-1 & 7A-2 contracts BEFORE GPU execution:
  1. `DualViewSplitDistillS1WorldModel` inference param parity (`9,768,290`), zero `s2_*` keys on
     save, strict loadability into Phase 6A `DualViewS1DINOv2WorldModel`, & bit-identical forward.
  2. `REM-P4-3` bit-identical initialization across ALL 3 arms (`173/173` shared tensors).
  3. Split-view masking with dropped `base_camera` (`mb=0`) zeroes ALL `base_proj` & base-head grads!
  4. Split-view masking with dropped `hand_camera` (`mh=0`) zeroes ALL `hand_proj` & hand-head grads!
  5. Mixed-batch per-sample input-gradient isolation (`base_tokens.grad[0]==0` when `mb[0]=0`,
     `hand_tokens.grad[1]==0` when `mh[1]=0`).
  6. Zero blind-test seed leakage (`3000..3699` allowed, `8000..8999` rejected) + HC-6 Apache-2.0 audit.
  7. Blocking `G1-0 >= 95%` open-loop replay gate contract.
  8. `StackCube` `0.000%` goal gate + `Equal-SNR = 0.0800` (`post_norm_std == 1.0000`) + `2x` parity.
  9. Purely causal contact/placement-phase weighting (`zero` privileged inputs in signature & exact weights).
 10. Pooled `n=192` / `n=576` (7A-1) and `n=144` (7A-2) exhaustive `C(3,2)=3` paired stats + 4-stage funnel.
"""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

import numpy as np
import torch

from collect_4task_dualview_phase6 import verify_stackcube_procedural_apache2
from collect_stackcube_p7_400 import (
    assert_no_blind_seed_leakage_p7,
    verify_g10_replay_gate,
)
from phase4_eval_contract import BLIND_EVAL_SEEDS, EVAL_DOMAINS, PROPRIO_DIM
from phase5b_dualview_multitask import DualViewS1DINOv2WorldModel, GoalConditionedFlowPolicy
from phase6a_4task_dualview import FOUR_TASKS, compute_causal_goal_feature_p6_np
from phase7a_splitview_distill import (
    ARM_ORDER_P7A1,
    EXPECTED_INFERENCE_PARAM_COUNT,
    DualViewSplitDistillS1WorldModel,
    compute_4task_pooled_summaries_p7,
    compute_splitview_distill_losses,
    is_s2_training_only_key,
)
from phase7a_stackcube_precision import (
    ARM_ORDER_P7A2,
    build_stackcube_precision_flow_dataset,
    compute_causal_stackcube_sample_weights,
    compute_stackcube_pooled_n144,
    train_stackcube_precision_flow,
)
from vjepa2_ac_phase3b import set_all_seeds


def test_1_inference_param_parity_and_isomorphism() -> None:
    set_all_seeds(7001)
    m_p6 = DualViewS1DINOv2WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_head=False)
    set_all_seeds(7001)
    m_p7 = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True)

    assert m_p6.inference_param_count() == EXPECTED_INFERENCE_PARAM_COUNT
    assert m_p7.inference_param_count() == EXPECTED_INFERENCE_PARAM_COUNT

    inf_sd = m_p7.inference_state_dict()
    assert not any(is_s2_training_only_key(k) for k in inf_sd.keys())
    assert len(inf_sd) == len(m_p6.state_dict())

    # Must load strictly into Phase 6A inference model with zero missing/unexpected keys!
    m_p6.load_state_dict(inf_sd, strict=True)
    m_p6.eval()
    m_p7.eval()
    torch.manual_seed(99)
    bt = torch.randn(2, 3, 257, 384)
    ht = torch.randn(2, 3, 257, 384)
    vm = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    with torch.no_grad():
        z6 = m_p6.encode_dual_tokens(bt, ht, view_mask=vm)
        z7, zb, zh = m_p7.encode_dual_tokens(bt, ht, view_mask=vm, return_views=True)
    assert torch.allclose(z6, z7, atol=1e-6), f"Max diff={float((z6 - z7).abs().max())}"
    assert zb.shape == (2, 3, 192) and zh.shape == (2, 3, 192)
    print(f"[PASS] test_1_inference_param_parity_and_isomorphism (params={m_p7.inference_param_count():,}, tensors={len(inf_sd)})")


def test_2_rem_p4_3_bit_identical_init_3_arms() -> None:
    set_all_seeds(7110)
    a1 = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=False)
    set_all_seeds(7110)
    a2 = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True)
    set_all_seeds(7110)
    a3 = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True)
    shared = [k for k in a1.state_dict().keys() if not is_s2_training_only_key(k)]
    assert len(shared) == 173
    assert all(torch.equal(a1.state_dict()[k], a2.state_dict()[k]) for k in shared)
    assert all(torch.equal(a1.state_dict()[k], a3.state_dict()[k]) for k in shared)
    print(f"[PASS] test_2_rem_p4_3_bit_identical_init_3_arms ({len(shared)}/{len(shared)} bit-identical)")


def _make_dummy_split_batch(B: int = 4, T: int = 7, Bf: int = 4):
    torch.manual_seed(123)
    bt = torch.randn(B, T, 257, 384, requires_grad=True)
    ht = torch.randn(B, T, 257, 384, requires_grad=True)
    s2_b = torch.randn(B, T, 192)
    s2_h = torch.randn(B, T, 192)
    f1_b = torch.randn(Bf, 257, 384)
    f2_b = torch.randn(Bf, 257, 384)
    f1_h = torch.randn(Bf, 257, 384)
    f2_h = torch.randn(Bf, 257, 384)
    s2_b1 = torch.randn(Bf, 192)
    s2_b2 = torch.randn(Bf, 192)
    s2_h1 = torch.randn(Bf, 192)
    s2_h2 = torch.randn(Bf, 192)
    act = torch.randn(B, T, 8)
    return bt, ht, act, s2_b, s2_h, f1_b, f2_b, f1_h, f2_h, s2_b1, s2_b2, s2_h1, s2_h2


def _max_grad_norm(mod: torch.nn.Module) -> float:
    mx = 0.0
    for p in mod.parameters():
        if p.grad is not None:
            mx = max(mx, float(p.grad.abs().max().item()))
    return mx


def test_3_splitview_mask_zeros_dropped_base_grad() -> None:
    set_all_seeds(7003)
    m = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True)
    bt, ht, act, s2_b, s2_h, f1_b, f2_b, f1_h, f2_h, s2_b1, s2_b2, s2_h1, s2_h2 = _make_dummy_split_batch()
    # Drop base_camera across ENTIRE batch: vm = [0, 1]
    vm = torch.tensor([[0.0, 1.0]] * 4)
    z_dual, zb, zh = m.encode_dual_tokens(bt, ht, view_mask=vm, return_views=True)
    aemb = m.action_encoder(act)
    p1 = m.predict(z_dual[:, :3], aemb[:, :3])[:, -1:]
    _, f_zb1, f_zh1 = m.encode_dual_tokens(f1_b, f1_h, view_mask=vm, return_views=True)
    _, f_zb2, f_zh2 = m.encode_dual_tokens(f2_b, f2_h, view_mask=vm, return_views=True)

    loss, parts = compute_splitview_distill_losses(
        m, z_dual, zb, zh, [p1], s2_b, s2_h, vm, f_zb1, f_zb2, f_zh1, f_zh2,
        s2_b1, s2_b2, s2_h1, s2_h2, vm, history_size=3,
    )
    assert parts["l_enc_base"] == 0.0 and parts["l_dyn_base"] == 0.0 and parts["l_fork_base"] == 0.0
    assert parts["l_enc_hand"] > 0.0 and parts["l_dyn_hand"] > 0.0 and parts["l_fork_hand"] > 0.0
    m.zero_grad()
    loss.backward()
    assert _max_grad_norm(m.base_proj) == 0.0, f"base_proj leaked grad when base dropped: {_max_grad_norm(m.base_proj)}"
    assert _max_grad_norm(m.s2_base_align_head) == 0.0
    assert _max_grad_norm(m.s2_pred_base_head) == 0.0
    assert _max_grad_norm(m.hand_proj) > 0.0
    print("[PASS] test_3_splitview_mask_zeros_dropped_base_grad")


def test_4_splitview_mask_zeros_dropped_hand_grad() -> None:
    set_all_seeds(7004)
    m = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True)
    bt, ht, act, s2_b, s2_h, f1_b, f2_b, f1_h, f2_h, s2_b1, s2_b2, s2_h1, s2_h2 = _make_dummy_split_batch()
    # Drop hand_camera across ENTIRE batch: vm = [1, 0]
    vm = torch.tensor([[1.0, 0.0]] * 4)
    z_dual, zb, zh = m.encode_dual_tokens(bt, ht, view_mask=vm, return_views=True)
    aemb = m.action_encoder(act)
    p1 = m.predict(z_dual[:, :3], aemb[:, :3])[:, -1:]
    _, f_zb1, f_zh1 = m.encode_dual_tokens(f1_b, f1_h, view_mask=vm, return_views=True)
    _, f_zb2, f_zh2 = m.encode_dual_tokens(f2_b, f2_h, view_mask=vm, return_views=True)

    loss, parts = compute_splitview_distill_losses(
        m, z_dual, zb, zh, [p1], s2_b, s2_h, vm, f_zb1, f_zb2, f_zh1, f_zh2,
        s2_b1, s2_b2, s2_h1, s2_h2, vm, history_size=3,
    )
    assert parts["l_enc_hand"] == 0.0 and parts["l_dyn_hand"] == 0.0 and parts["l_fork_hand"] == 0.0
    assert parts["l_enc_base"] > 0.0 and parts["l_dyn_base"] > 0.0 and parts["l_fork_base"] > 0.0
    m.zero_grad()
    loss.backward()
    assert _max_grad_norm(m.hand_proj) == 0.0, f"hand_proj leaked grad when hand dropped: {_max_grad_norm(m.hand_proj)}"
    assert _max_grad_norm(m.s2_hand_align_head) == 0.0
    assert _max_grad_norm(m.s2_pred_hand_head) == 0.0
    assert _max_grad_norm(m.base_proj) > 0.0
    print("[PASS] test_4_splitview_mask_zeros_dropped_hand_grad")


def test_5_splitview_per_sample_mixed_mask_input_grad_isolation() -> None:
    set_all_seeds(7005)
    m = DualViewSplitDistillS1WorldModel(token_dim=384, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=True)
    bt, ht, act, s2_b, s2_h, f1_b, f2_b, f1_h, f2_h, s2_b1, s2_b2, s2_h1, s2_h2 = _make_dummy_split_batch()
    # Sample 0: base dropped; Sample 1: hand dropped; Samples 2-3: both active
    vm = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    z_dual, zb, zh = m.encode_dual_tokens(bt, ht, view_mask=vm, return_views=True)
    aemb = m.action_encoder(act)
    p1 = m.predict(z_dual[:, :3], aemb[:, :3])[:, -1:]
    _, f_zb1, f_zh1 = m.encode_dual_tokens(f1_b, f1_h, view_mask=vm, return_views=True)
    _, f_zb2, f_zh2 = m.encode_dual_tokens(f2_b, f2_h, view_mask=vm, return_views=True)
    loss, _ = compute_splitview_distill_losses(
        m, z_dual, zb, zh, [p1], s2_b, s2_h, vm, f_zb1, f_zb2, f_zh1, f_zh2,
        s2_b1, s2_b2, s2_h1, s2_h2, vm, history_size=3,
    )
    loss.backward()
    assert bt.grad is not None and ht.grad is not None
    assert float(bt.grad[0].abs().max().item()) == 0.0, "Dropped base sample 0 got non-zero input grad!"
    assert float(ht.grad[1].abs().max().item()) == 0.0, "Dropped hand sample 1 got non-zero input grad!"
    assert float(ht.grad[0].abs().max().item()) > 0.0
    assert float(bt.grad[1].abs().max().item()) > 0.0
    print("[PASS] test_5_splitview_per_sample_mixed_mask_input_grad_isolation")


def test_6_zero_blind_seed_leakage_and_hc6_stackcube() -> None:
    assert_no_blind_seed_leakage_p7(range(3000, 3699))
    for bad_seed in (2999, 3700, 8000, 8047, 8100):
        raised = False
        try:
            assert_no_blind_seed_leakage_p7([3000, bad_seed])
        except AssertionError:
            raised = True
        assert raised, f"Failed to reject illegal seed {bad_seed}!"
    hc6 = verify_stackcube_procedural_apache2()
    assert hc6["procedural_primitives_only"] is True
    assert hc6["forbidden_asset_hits"] == []
    assert hc6["hidden_objects_lines"] == []
    print("[PASS] test_6_zero_blind_seed_leakage_and_hc6_stackcube")


def test_7_g10_replay_gate_contract() -> None:
    assert abs(verify_g10_replay_gate(48, 50) - 0.96) < 1e-9
    assert abs(verify_g10_replay_gate(50, 50) - 1.00) < 1e-9
    failed = False
    try:
        verify_g10_replay_gate(47, 50)
    except AssertionError:
        failed = True
    assert failed, "G1-0 gate failed to block 94% < 95%!"
    print("[PASS] test_7_g10_replay_gate_contract")


def test_8_stackcube_strict_zero_goal_gate_and_equal_snr() -> None:
    # Verify tightened 0.012m causal gate enforces exact 0.000% on StackCube/PushCube/PullCube
    p = np.zeros((4, PROPRIO_DIM), dtype=np.float32)
    p[:, 7:9] = 0.0183
    g = np.ones((4, 3), dtype=np.float32) * 0.25
    is_pick = np.array([False, False, True, False], dtype=bool)
    cg = compute_causal_goal_feature_p6_np(p, g, is_pick)
    assert np.all(cg[~is_pick] == 0.0) and cg[2, 3] == 1.0

    # Verify StackCube precision dataset enforces strict zero goal & Equal-SNR = 0.0800
    rng = np.random.default_rng(708)
    N_ep, L = 10, 12
    N = N_ep * L
    ep_starts = np.arange(0, N, L, dtype=np.int64)
    ep_lengths = np.full((N_ep,), L, dtype=np.int64)
    tr_mask = np.array([i < 8 for i in range(N_ep)], dtype=bool)
    z1 = rng.normal(scale=3.8, size=(N, 192)).astype(np.float32)
    z2 = rng.normal(scale=3.8, size=(N, 192)).astype(np.float32)
    prop = rng.normal(size=(N, PROPRIO_DIM)).astype(np.float32)
    prop[:, 7:9] = 0.0183
    acts = rng.normal(scale=0.1, size=(N, 8)).astype(np.float32)
    qpos = rng.normal(scale=0.1, size=(N, 9)).astype(np.float32)

    fdata = build_stackcube_precision_flow_dataset([z1, z2], prop, acts, qpos, ep_starts, ep_lengths, tr_mask, chunk_size=8)
    assert fdata["task_dim"] == 0
    assert fdata["num_train_views_concatenated"] == 2
    assert fdata["num_train_samples_per_epoch"] == 8 * L * 2
    assert float(np.abs(fdata["tr_g_norm"]).max()) == 0.0
    assert float(np.abs(fdata["va_g_norm"]).max()) == 0.0
    assert abs(fdata["post_norm_z_mean_dim_std"] - 1.0) < 1e-3

    set_all_seeds(708)
    pol1 = GoalConditionedFlowPolicy(embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, task_dim=0, chunk_size=8, action_dim=8, hidden_dim=512, num_blocks=4)
    set_all_seeds(708)
    pol2 = GoalConditionedFlowPolicy(embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, task_dim=0, chunk_size=8, action_dim=8, hidden_dim=512, num_blocks=4)
    assert all(torch.equal(pol1.state_dict()[k], pol2.state_dict()[k]) for k in pol1.state_dict())

    with tempfile.TemporaryDirectory() as td:
        _, info = train_stackcube_precision_flow(
            fdata, pol1, epochs=2, batch_size=32, lr=5e-4, latent_noise_std=0.08, ode_steps=4,
            seed=708, device=torch.device("cpu"), ckpt_path=Path(td) / "sc.safetensors", tag="u",
        )
        assert abs(info["effective_relative_noise_snr"] - 0.08) < 1e-3
        assert info["zero_goal_coords_hard_asserted"] is True
    print("[PASS] test_8_stackcube_strict_zero_goal_gate_and_equal_snr")


def test_9_causal_contact_phase_weighting_zero_privileged_inputs() -> None:
    sig = inspect.signature(compute_causal_stackcube_sample_weights)
    param_names = set(sig.parameters.keys())
    forbidden = {"cube_pos", "cubeA_pos", "cubeB_pos", "goal_pos", "phys_9d", "is_grasped", "stage_ids"}
    assert param_names.isdisjoint(forbidden), f"Privileged inputs found in weighting signature: {param_names & forbidden}"

    # Single 10-frame synthetic episode testing all 3 causal conditions cleanly
    L = 10
    prop = np.zeros((L, PROPRIO_DIM), dtype=np.float32)
    prop[:, 7:9] = 0.040  # open fingers by default
    prop[3:7, 7:9] = 0.020  # holding cubeA on frames 3..6 (0.012 < fw < 0.032)
    acts = np.zeros((L, 8), dtype=np.float32)
    acts[:3, 7] = 1.0
    acts[3:7, 7] = -1.0  # grasp transition at frames 2 & 3 (|delta| = 2.0 > 0.25)
    acts[7:, 7] = 1.0    # release transition at frames 6 & 7 (|delta| = 2.0 > 0.25)

    w, stats = compute_causal_stackcube_sample_weights(prop, acts, np.array([0]), np.array([L]))
    assert stats["zero_privileged_inputs"] is True
    assert abs(w[0] - 1.0) < 1e-9, f"Frame 0 (approach) expected 1.0, got {w[0]}"
    assert abs(w[2] - 2.5) < 1e-9, f"Frame 2 (pre-grasp trans) expected 2.5, got {w[2]}"
    assert abs(w[3] - 3.5) < 1e-9, f"Frame 3 (hold+grasp trans) expected 3.5, got {w[3]}"
    assert abs(w[4] - 2.0) < 1e-9, f"Frame 4 (hold only) expected 2.0, got {w[4]}"
    assert abs(w[5] - 3.0) < 1e-9, f"Frame 5 (hold + ratio=5/9=0.556>=0.55) expected 3.0, got {w[5]}"
    assert abs(w[6] - 4.5) < 1e-9, f"Frame 6 (hold + terminal + release trans) expected 4.5, got {w[6]}"
    assert abs(w[9] - 2.0) < 1e-9, f"Frame 9 (terminal only) expected 2.0, got {w[9]}"
    print(f"[PASS] test_9_causal_contact_phase_weighting_zero_privileged_inputs ({stats})")


def test_10_pooled_stats_n192_n576_and_stackcube_n144() -> None:
    rng = np.random.default_rng(710)
    ev4 = {tid: {dom: {} for dom in EVAL_DOMAINS} for tid in FOUR_TASKS}
    for tid in FOUR_TASKS:
        for dom in EVAL_DOMAINS:
            for arm in ARM_ORDER_P7A1:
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
                ev4[tid][dom][arm] = {
                    "success_rate": float(np.mean([e["solved"] for e in eps])),
                    "mean_step_latency_ms": 11.5,
                    "mean_replan_latency_ms": 23.0,
                    "episodes": eps,
                }
    p_dom, grand = compute_4task_pooled_summaries_p7(ev4, ARM_ORDER_P7A1)
    for dom in EVAL_DOMAINS:
        assert len(p_dom[dom]["paired_stats_n192"]) == 3
        for arm in ARM_ORDER_P7A1:
            assert p_dom[dom]["arms"][arm]["num_episodes"] == 192
    assert len(grand["paired_stats_n576"]) == 3
    for arm in ARM_ORDER_P7A1:
        assert grand["arms"][arm]["num_episodes"] == 576

    ev_sc = {dom: {} for dom in EVAL_DOMAINS}
    for dom in EVAL_DOMAINS:
        for arm in ARM_ORDER_P7A2:
            eps = [
                {
                    "seed": int(es), "reached_cube": True,
                    "grasped_cube": bool(rng.random() < 0.8),
                    "lifted_cube": bool(rng.random() < 0.7),
                    "solved": bool(rng.random() < 0.5),
                    "init_cube_to_goal_dist_m": 0.20,
                    "final_cube_to_goal_dist_m": float(rng.uniform(0.01, 0.15)),
                }
                for es in BLIND_EVAL_SEEDS
            ]
            ev_sc[dom][arm] = {
                "success_rate": float(np.mean([e["solved"] for e in eps])),
                "mean_step_latency_ms": 25.0,
                "mean_replan_latency_ms": 25.0,
                "episodes": eps,
            }
    p144 = compute_stackcube_pooled_n144(ev_sc, ARM_ORDER_P7A2)
    assert len(p144["paired_stats_n144"]) == 3
    for arm in ARM_ORDER_P7A2:
        assert p144["arms"][arm]["num_episodes"] == 144
    for pv in p144["paired_stats_n144"].values():
        assert pv["n"] == 144
        assert set(pv["funnel_stage_stats"].keys()) == {"reached_cube", "grasped_cube", "lifted_cube", "solved"}
    print("[PASS] test_10_pooled_stats_n192_n576_and_stackcube_n144")


def main() -> int:
    test_1_inference_param_parity_and_isomorphism()
    test_2_rem_p4_3_bit_identical_init_3_arms()
    test_3_splitview_mask_zeros_dropped_base_grad()
    test_4_splitview_mask_zeros_dropped_hand_grad()
    test_5_splitview_per_sample_mixed_mask_input_grad_isolation()
    test_6_zero_blind_seed_leakage_and_hc6_stackcube()
    test_7_g10_replay_gate_contract()
    test_8_stackcube_strict_zero_goal_gate_and_equal_snr()
    test_9_causal_contact_phase_weighting_zero_privileged_inputs()
    test_10_pooled_stats_n192_n576_and_stackcube_n144()
    print("[test_phase7a] ALL 10 PHASE 7A UNIT-TEST GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
