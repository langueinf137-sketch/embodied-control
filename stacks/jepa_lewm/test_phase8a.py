#!/usr/bin/env python3
"""CPU-Only Unit-Test Gate for Phase 8A (13 comprehensive tests).

Verifies ALL Phase 8A + Dec 2026 Anti-Background-Override contracts BEFORE GPU launch:
  1. `SpatialSoftmax2D` exact peak coordinate recovery on synthetic Dirac impulse map (`< 1e-3`) + sub-patch midpoint.
  2. `SpatialCrossAttnFlowPolicy` view-dropout mask zeroes dropped-view appearance+motion tokens, keypoints & grads.
  3. `REM-P4-3` bit-identical initialization across ALL 3 arms + `encode_visual_context` / `sample_chunks` equivalence.
  4. `AbsoluteChunkEnsembleBuffer` exact absolute-joint math (vs relative-delta bug) + crisp latest-2 gripper sharpness.
  5. Strict zero goal coords (`0.000%`), `Equal-SNR = 0.0800` (Arms 1/2), zero `z_dual` (Arm 0), & 2-ep CPU train smoke.
  6. Zero blind-test seed leakage (`8000..8047` rejected) + HC-6 Apache-2.0 `StackCube-v1` audit.
  7. Purely causal contact/placement weighting (`zero` privileged inputs in signature & exact weights).
  8. Pure-model timing isolation audit (perturbation strictly before `t0`, `cuda.synchronize` bracketed).
  9. `float16` token-bank input dtype safety & finite forward/backward pass.
 10. Pooled `n=144` (3 arms), Ablation `n=96` (3 modes), & Phase 8A vs Phase 7A-2 paired exact statistics.
 11. `MotionJEPA` `Delta_phi_t` zeroes static background identically, preserves zero without jitter amplification, & resets at `t=0`.
 12. `CALI` pure-delta `idm_head(h_{t+1} - h_t)` cancels additive static background, rejects static shortcut, & strips at inference.
 13. `Act-to-BG SNR`, `Fork-Rank Geometry Preservation`, & orthogonal `apply_bg_swap_perturbation` exact math.
"""

from __future__ import annotations

import inspect
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from collect_4task_dualview_phase6 import verify_stackcube_procedural_apache2
from collect_stackcube_p7_400 import assert_no_blind_seed_leakage_p7
from phase4_eval_contract import BLIND_EVAL_SEEDS, EVAL_DOMAINS, PROPRIO_DIM
from phase5b_dualview_multitask import sample_view_dropout_mask
from phase7a_stackcube_precision import (
    ARM_ORDER_P7A2,
    compute_causal_stackcube_sample_weights,
    compute_stackcube_pooled_n144,
)
from phase8a_spatial_stackcube import (
    ABLATION_MODES_P8A,
    ARM_ORDER_P8A,
    AbsoluteChunkEnsembleBuffer,
    SpatialCrossAttnFlowPolicy,
    SpatialSoftmax2D,
    _apply_eval_perturbation_p8a,
    _augment_pooled_with_near3cm,
    apply_bg_swap_perturbation,
    build_spatial_stackcube_dataset,
    compute_ablation_pooled_n96,
    compute_bg_override_metrics_from_embeddings,
    compute_patch_delta_bounded,
    compute_phase8a_vs_phase7a2_comparison,
    evaluate_spatial_stackcube_domain,
    is_cali_training_only_key,
    spatial_soft_argmax_2d,
    train_spatial_stackcube_flow,
)
from vjepa2_ac_phase3b import set_all_seeds


def test_1_spatial_softmax_2d_exact_dirac_and_subpatch_accuracy() -> None:
    sm = SpatialSoftmax2D(in_channels=16, num_keypoints=4, grid_hw=(16, 16), init_temp=1.0)
    targets = [(0, 0), (15, 15), (3, 11), (10, 4)]
    logits = torch.zeros((1, 4, 16, 16), dtype=torch.float32)
    for k, (r, c) in enumerate(targets):
        logits[0, k, r, c] = 80.0
    coords = spatial_soft_argmax_2d(logits, sm.log_temperature, sm.pos_u, sm.pos_v).reshape(4, 2)
    for k, (r, c) in enumerate(targets):
        exp_u = -1.0 + 2.0 * float(c) / 15.0
        exp_v = -1.0 + 2.0 * float(r) / 15.0
        assert abs(float(coords[k, 0]) - exp_u) < 1e-5
        assert abs(float(coords[k, 1]) - exp_v) < 1e-5

    # Sub-patch midpoint interpolation between (6, 7) and (6, 8)
    logits_mid = torch.zeros((1, 4, 16, 16), dtype=torch.float32)
    logits_mid[0, 0, 6, 7] = 80.0
    logits_mid[0, 0, 6, 8] = 80.0
    coords_mid = spatial_soft_argmax_2d(logits_mid, sm.log_temperature, sm.pos_u, sm.pos_v).reshape(4, 2)
    exp_u_mid = 0.5 * ((-1.0 + 2.0 * 7.0 / 15.0) + (-1.0 + 2.0 * 8.0 / 15.0))
    exp_v_mid = -1.0 + 2.0 * 6.0 / 15.0
    assert abs(float(coords_mid[0, 0]) - exp_u_mid) < 1e-5
    assert abs(float(coords_mid[0, 1]) - exp_v_mid) < 1e-5

    # End-to-end SpatialSoftmax2D.forward on synthetic (B=1, 256, 16) feature map
    with torch.no_grad():
        sm.in_norm.weight.fill_(1.0)
        sm.in_norm.bias.zero_()
        sm.logit_conv.weight.zero_()
        sm.logit_conv.bias.zero_()
        for k in range(4):
            sm.logit_conv.weight[k, k, 0, 0] = 30.0
    fmap = torch.zeros((1, 16, 16, 16), dtype=torch.float32)
    for k, (r, c) in enumerate(targets):
        fmap[0, k, r, c] = 10.0
        fmap[0, 15, :, :] = 1.0
    tokens = fmap.permute(0, 2, 3, 1).reshape(1, 256, 16)
    out = sm(tokens).reshape(4, 2)
    for k, (r, c) in enumerate(targets):
        exp_u = -1.0 + 2.0 * float(c) / 15.0
        exp_v = -1.0 + 2.0 * float(r) / 15.0
        assert abs(float(out[k, 0]) - exp_u) < 1e-3
        assert abs(float(out[k, 1]) - exp_v) < 1e-3
    print("[PASS] test_1_spatial_softmax_2d_exact_dirac_and_subpatch_accuracy")


def test_2_spatial_cross_attn_view_dropout_mask_zeroing_and_grad_isolation() -> None:
    set_all_seeds(8002)
    pol = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0, use_cali_idm=False,
    )
    pol.eval()

    B = 3
    bt = torch.randn(B, 257, 384, requires_grad=True)
    ht = torch.randn(B, 257, 384, requires_grad=True)
    dbt = torch.randn(B, 256, 384, requires_grad=True)
    dht = torch.randn(B, 256, 384, requires_grad=True)
    z = torch.randn(B, 192)
    p = torch.randn(B, PROPRIO_DIM)
    g = torch.zeros(B, 4)
    yt = torch.randn(B, 8, 8)
    t = torch.tensor([0.2, 0.5, 0.8])
    vm = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

    ctx = pol.encode_visual_context(bt, ht, z, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, view_mask=vm)
    assert float(ctx["kp_base"][0].abs().max()) == 0.0
    assert float(ctx["kp_m_base"][0].abs().max()) == 0.0
    assert float(ctx["spatial_kv"][0, :16].abs().max()) == 0.0
    assert bool(ctx["key_padding_mask"][0, :16].all()) and not bool(ctx["key_padding_mask"][0, 16:].any())

    assert float(ctx["kp_hand"][1].abs().max()) == 0.0
    assert float(ctx["kp_m_hand"][1].abs().max()) == 0.0
    assert float(ctx["spatial_kv"][1, 16:].abs().max()) == 0.0
    assert bool(ctx["key_padding_mask"][1, 16:].all()) and not bool(ctx["key_padding_mask"][1, :16].any())
    assert not bool(ctx["key_padding_mask"][2].any())

    v_clean = pol(yt, t, bt, ht, z, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, view_mask=vm)
    v_clean.pow(2).sum().backward()
    assert float(bt.grad[0].abs().max()) == 0.0 and float(dbt.grad[0].abs().max()) == 0.0
    assert float(ht.grad[1].abs().max()) == 0.0 and float(dht.grad[1].abs().max()) == 0.0
    assert float(ht.grad[0].abs().max()) > 0.0 and float(dht.grad[0].abs().max()) > 0.0
    assert float(bt.grad[1].abs().max()) > 0.0 and float(dbt.grad[1].abs().max()) > 0.0

    with torch.no_grad():
        v_ref = pol(yt, t, bt.detach(), ht.detach(), z, p, g, delta_base_tokens=dbt.detach(), delta_hand_tokens=dht.detach(), view_mask=vm)
        bt_p, ht_p = bt.detach().clone(), ht.detach().clone()
        dbt_p, dht_p = dbt.detach().clone(), dht.detach().clone()
        bt_p[0] += 500.0 * torch.randn_like(bt_p[0])
        dbt_p[0] += 500.0 * torch.randn_like(dbt_p[0])
        ht_p[1] += 500.0 * torch.randn_like(ht_p[1])
        dht_p[1] += 500.0 * torch.randn_like(dht_p[1])
        v_pert = pol(yt, t, bt_p, ht_p, z, p, g, delta_base_tokens=dbt_p, delta_hand_tokens=dht_p, view_mask=vm)
        assert float((v_pert - v_ref).abs().max()) == 0.0
    print("[PASS] test_2_spatial_cross_attn_view_dropout_mask_zeroing_and_grad_isolation")


def test_3_rem_p4_3_bit_identical_init_across_all_3_arms() -> None:
    sds = []
    for _ in ARM_ORDER_P8A:
        set_all_seeds(8900)
        m = SpatialCrossAttnFlowPolicy(
            token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
            embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.10, use_cali_idm=True,
        )
        sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
    ref = sds[0]
    for arm_i in range(1, len(ARM_ORDER_P8A)):
        assert list(sds[arm_i].keys()) == list(ref.keys())
        assert all(torch.equal(ref[k], sds[arm_i][k]) for k in ref)

    # Verify inference-only init with same seed shares 100% bit-identical inference tensors
    set_all_seeds(8900)
    m_inf = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.10, use_cali_idm=False,
    )
    inf_keys = [k for k in ref.keys() if not is_cali_training_only_key(k)]
    assert list(m_inf.state_dict().keys()) == inf_keys
    assert all(torch.equal(ref[k], m_inf.state_dict()[k]) for k in inf_keys)

    m_inf.eval()
    bt257 = torch.randn(2, 257, 384)
    ht257 = torch.randn(2, 257, 384)
    dbt = torch.randn(2, 256, 384)
    dht = torch.randn(2, 256, 384)
    z = torch.zeros(2, 192)
    p = torch.randn(2, PROPRIO_DIM)
    g = torch.zeros(2, 4)
    c1 = m_inf.sample_chunks(bt257, ht257, z, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, ode_steps=4, generator=torch.Generator().manual_seed(42))
    c2 = m_inf.sample_chunks(bt257[:, 1:, :], ht257[:, 1:, :], z, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, ode_steps=4, generator=torch.Generator().manual_seed(42))
    assert c1.shape == (2, 8, 8) and torch.allclose(c1, c2, atol=1e-6)
    print(f"[PASS] test_3_rem_p4_3_bit_identical_init_across_all_3_arms ({len(ref)} train / {len(inf_keys)} inf tensors, inf_params={m_inf.inference_param_count():,})")


def test_4_absolute_chunk_ensemble_buffer_exact_math_and_gripper_sharpness() -> None:
    low = np.full((8,), -2.0, dtype=np.float32)
    high = np.full((8,), 2.0, dtype=np.float32)
    low[7], high[7] = -1.0, 1.0

    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=8, action_dim=8, act_low=low, act_high=high,
        k_ema=0.05, k_grip=0.50, grip_window=2, use_ema=True,
    )
    q0 = np.array([0.0, 0.1, 0.2, -0.3, 0.4, 0.5, -0.1], dtype=np.float32)
    q1 = q0 + 0.10
    q2 = q1 + 0.15

    T0 = np.array([0.50, 0.60, 0.70, 0.20, 0.90, 1.00, 0.40], dtype=np.float32)
    T1 = np.array([0.56, 0.66, 0.76, 0.26, 0.96, 1.06, 0.46], dtype=np.float32)
    T2 = np.array([0.62, 0.72, 0.82, 0.32, 1.02, 1.12, 0.52], dtype=np.float32)

    c_rel_0 = np.zeros((8, 8), dtype=np.float32); c_rel_0[2, :7] = T0 - q0; c_rel_0[:, 7] = -1.0
    c_rel_1 = np.zeros((8, 8), dtype=np.float32); c_rel_1[1, :7] = T1 - q1; c_rel_1[:, 7] = -1.0
    c_rel_2 = np.zeros((8, 8), dtype=np.float32); c_rel_2[0, :7] = T2 - q2; c_rel_2[:, 7] = +1.0

    buf.push_relative_chunk(0, q0, c_rel_0)
    buf.push_relative_chunk(1, q1, c_rel_1)
    buf.push_relative_chunk(2, q2, c_rel_2)
    act2 = buf.get_action(2)

    w_arm = np.array([math.exp(-0.05 * 2), math.exp(-0.05 * 1), math.exp(0.0)], dtype=np.float64)
    w_arm /= w_arm.sum()
    exp_arm = w_arm[0] * T0 + w_arm[1] * T1 + w_arm[2] * T2
    assert np.allclose(act2[:7], exp_arm, atol=1e-6)

    # Confirm naive relative-delta averaging bug would introduce >0.12 rad error
    naive_abs = q2 + (w_arm[0] * (T0 - q0) + w_arm[1] * (T1 - q1) + w_arm[2] * (T2 - q2))
    assert float(np.abs(naive_abs - exp_arm).max()) > 0.12

    # Sharp latest-2 gripper release after 7 prior closed chunks
    buf.reset()
    for t in range(7):
        cr = np.zeros((8, 8), dtype=np.float32); cr[:, 7] = -1.0
        buf.push_relative_chunk(t, q0, cr)
    cr7 = np.zeros((8, 8), dtype=np.float32); cr7[:, 7] = +1.0
    buf.push_relative_chunk(7, q0, cr7)
    act7 = buf.get_action(7)
    w_g0 = 1.0 / (1.0 + math.exp(-0.50))
    w_g1 = math.exp(-0.50) / (1.0 + math.exp(-0.50))
    exp_g7 = w_g0 * (+1.0) + w_g1 * (-1.0)
    assert abs(float(act7[7]) - exp_g7) < 1e-6 and float(act7[7]) > 0.20

    # Non-EMA mode reproduces exact replan=2 indexing
    buf_no = AbsoluteChunkEnsembleBuffer(chunk_size=8, action_dim=8, act_low=low, act_high=high, use_ema=False)
    c_rep2 = np.zeros((8, 8), dtype=np.float32)
    c_rep2[0, :7] = 0.05; c_rep2[1, :7] = 0.15; c_rep2[0, 7] = -1.0; c_rep2[1, 7] = 1.0
    buf_no.push_relative_chunk(0, q0, c_rep2)
    assert np.allclose(buf_no.get_action(0)[:7], q0 + 0.05, atol=1e-6)
    assert np.allclose(buf_no.get_action(1)[:7], q0 + 0.15, atol=1e-6)
    print("[PASS] test_4_absolute_chunk_ensemble_buffer_exact_math_and_gripper_sharpness")


def test_5_zero_goal_equal_snr_arm0_and_cpu_train_smoke() -> None:
    rng = np.random.default_rng(805)
    N_ep, L = 10, 10
    N = N_ep * L
    ep_starts = np.arange(0, N, L, dtype=np.int64)
    ep_lengths = np.full((N_ep,), L, dtype=np.int64)
    tr_mask = np.array([i < 8 for i in range(N_ep)], dtype=bool)

    vm0 = np.ones((N, 2), dtype=np.float32)
    vm1 = sample_view_dropout_mask(N, p_drop=0.20, generator=torch.Generator().manual_seed(805)).numpy()
    z1 = rng.normal(scale=4.2, size=(N, 192)).astype(np.float32)
    z2 = rng.normal(scale=4.2, size=(N, 192)).astype(np.float32)
    prop = rng.normal(size=(N, PROPRIO_DIM)).astype(np.float32)
    prop[:, 7:9] = 0.020
    acts = rng.normal(scale=0.1, size=(N, 8)).astype(np.float32)
    qpos = rng.normal(scale=0.1, size=(N, 9)).astype(np.float32)

    fd0 = build_spatial_stackcube_dataset(None, [vm0, vm1], prop, acts, qpos, ep_starts, ep_lengths, tr_mask, chunk_size=8)
    assert fd0["use_z_dual"] is False
    assert float(np.abs(fd0["tr_z_std"]).max()) == 0.0 and float(np.abs(fd0["va_z_std"]).max()) == 0.0
    assert float(np.abs(fd0["tr_g_norm"]).max()) == 0.0 and float(np.abs(fd0["va_g_norm"]).max()) == 0.0

    fd1 = build_spatial_stackcube_dataset([z1, z2], [vm0, vm1], prop, acts, qpos, ep_starts, ep_lengths, tr_mask, chunk_size=8)
    assert fd1["use_z_dual"] is True and abs(fd1["post_norm_z_mean_dim_std"] - 1.0) < 1e-3
    assert float(np.abs(fd1["tr_g_norm"]).max()) == 0.0 and float(np.abs(fd1["va_g_norm"]).max()) == 0.0

    base_bank = torch.randn(N, 256, 384).half()
    hand_bank = torch.randn(N, 256, 384).half()
    set_all_seeds(805)
    pol = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=2, ffn_dim=128,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.10, use_cali_idm=True,
    )
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "p8a_smoke.safetensors"
        pol_inf, info = train_spatial_stackcube_flow(
            fd1, base_bank, hand_bank, pol, epochs=2, batch_size=32, lr=3e-4,
            latent_noise_std=0.08, ode_steps=4, seed=805, device=torch.device("cpu"),
            ckpt_path=ckpt, tag="smoke", lambda_cali_idm=0.15,
        )
        assert ckpt.is_file() and len(info["checkpoint_sha256"]) == 64
        assert pol_inf.cali_idm_head is None and info["cali_idm_stripped_for_inference"] is True
        assert abs(info["effective_relative_noise_snr"] - 0.08) < 1e-3
        assert info["zero_goal_coords_hard_asserted"] is True
        assert math.isfinite(info["best_val_ode_l1"]) and math.isfinite(info["final_train_cali_idm_mse"])
    print("[PASS] test_5_zero_goal_equal_snr_arm0_and_cpu_train_smoke")


def test_6_zero_blind_seed_leakage_and_hc6_apache2_audit() -> None:
    assert_no_blind_seed_leakage_p7(range(3000, 3405))
    for bad in (2999, 3700, 8000, 8023, 8047, 8100, 8111):
        rejected = False
        try:
            assert_no_blind_seed_leakage_p7([3000, bad])
        except AssertionError:
            rejected = True
        assert rejected, f"Failed to reject illegal seed {bad}!"
    hc6 = verify_stackcube_procedural_apache2()
    assert hc6["procedural_primitives_only"] is True
    assert hc6["forbidden_asset_hits"] == []
    assert hc6["hidden_objects_lines"] == []
    print("[PASS] test_6_zero_blind_seed_leakage_and_hc6_apache2_audit")


def test_7_causal_contact_weighting_zero_privileged_inputs() -> None:
    sig = inspect.signature(compute_causal_stackcube_sample_weights)
    forbidden = {"cube_pos", "cubeA_pos", "cubeB_pos", "goal_pos", "phys_9d", "is_grasped", "stage_ids"}
    assert set(sig.parameters.keys()).isdisjoint(forbidden)

    L = 10
    prop = np.zeros((L, PROPRIO_DIM), dtype=np.float32); prop[:, 7:9] = 0.040; prop[3:7, 7:9] = 0.020
    acts = np.zeros((L, 8), dtype=np.float32); acts[:3, 7] = 1.0; acts[3:7, 7] = -1.0; acts[7:, 7] = 1.0
    w, stats = compute_causal_stackcube_sample_weights(prop, acts, np.array([0]), np.array([L]))
    assert stats["zero_privileged_inputs"] is True
    assert abs(w[0] - 1.0) < 1e-9 and abs(w[3] - 3.5) < 1e-9 and abs(w[6] - 4.5) < 1e-9
    print("[PASS] test_7_causal_contact_weighting_zero_privileged_inputs")


def test_8_pure_model_timing_isolation_source_audit() -> None:
    src = inspect.getsource(evaluate_spatial_stackcube_domain)
    idx_pert = src.index("_apply_eval_perturbation_p8a(")
    idx_t0 = src.index("t0 = time.perf_counter()")
    idx_dt = src.index("dt_ms = (time.perf_counter() - t0) * 1000.0")
    idx_step = src.index("wrapper.step_action(")
    assert idx_pert < idx_t0 < idx_dt < idx_step, "Pure-model timing boundary violated!"
    assert src.count("torch.cuda.synchronize()") >= 2
    assert "assert nonzero_goal_count == 0" in src
    assert "apply_domain_perturbation(" in inspect.getsource(_apply_eval_perturbation_p8a)
    print("[PASS] test_8_pure_model_timing_isolation_source_audit")


def test_9_fp16_token_bank_dtype_safety() -> None:
    set_all_seeds(809)
    pol = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=16, num_motion_keypoints=8, d_model=128, num_heads=4, num_blocks=2, ffn_dim=256,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.05, use_cali_idm=True,
    )
    bt16 = torch.randn(4, 256, 384).half()
    ht16 = torch.randn(4, 256, 384).half()
    dbt16 = torch.randn(4, 256, 384).half()
    dht16 = torch.randn(4, 256, 384).half()
    z = torch.randn(4, 192)
    p = torch.randn(4, PROPRIO_DIM)
    g = torch.zeros(4, 4)
    yt = torch.randn(4, 8, 8)
    t = torch.rand(4)
    vm = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    v = pol(yt, t, bt16, ht16, z, p, g, delta_base_tokens=dbt16, delta_hand_tokens=dht16, view_mask=vm)
    assert v.shape == (4, 8, 8) and torch.isfinite(v).all()
    v.pow(2).mean().backward()
    for name, param in pol.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
    print("[PASS] test_9_fp16_token_bank_dtype_safety")


def test_10_pooled_n144_ablation_n96_and_vs_p7a2_paired_stats() -> None:
    rng = np.random.default_rng(810)

    def _mk_eps(p_solve: float):
        eps = []
        for es in BLIND_EVAL_SEEDS:
            solved = bool(rng.random() < p_solve)
            near3 = solved or bool(rng.random() < min(1.0, p_solve + 0.15))
            lifted = near3 or bool(rng.random() < 0.7)
            grasped = lifted or bool(rng.random() < 0.8)
            eps.append({
                "seed": int(es), "reached_cube": True, "grasped_cube": grasped, "lifted_cube": lifted,
                "near_stack_under_3cm": near3, "solved": solved,
                "init_cube_to_goal_dist_m": 0.20,
                "final_cube_to_goal_dist_m": 0.015 if solved else float(rng.uniform(0.04, 0.20)),
            })
        return eps

    ev8 = {dom: {} for dom in EVAL_DOMAINS}
    ev7 = {dom: {} for dom in EVAL_DOMAINS}
    for dom in EVAL_DOMAINS:
        for i, arm in enumerate(ARM_ORDER_P8A):
            eps = _mk_eps(0.35 + 0.1 * i)
            ev8[dom][arm] = {
                "success_count": sum(e["solved"] for e in eps),
                "success_rate": float(np.mean([e["solved"] for e in eps])),
                "funnel": {"reached_cube_rate": 1.0, "grasped_cube_rate": 0.8, "lifted_cube_rate": 0.7, "solved_rate": float(np.mean([e["solved"] for e in eps]))},
                "near_stack_under_3cm_rate": float(np.mean([e["near_stack_under_3cm"] for e in eps])),
                "mean_final_cube_to_goal_dist_m": float(np.mean([e["final_cube_to_goal_dist_m"] for e in eps])),
                "mean_step_latency_ms": 19.0, "mean_replan_latency_ms": 19.0, "episodes": eps,
            }
        for arm7 in ARM_ORDER_P7A2:
            eps7 = _mk_eps(0.02)
            ev7[dom][arm7] = {
                "success_count": sum(e["solved"] for e in eps7),
                "success_rate": float(np.mean([e["solved"] for e in eps7])),
                "funnel": {"reached_cube_rate": 0.4, "grasped_cube_rate": 0.2, "lifted_cube_rate": 0.15, "solved_rate": float(np.mean([e["solved"] for e in eps7]))},
                "near_stack_under_3cm_rate": 0.04, "mean_final_cube_to_goal_dist_m": 0.19,
                "mean_step_latency_ms": 31.0, "mean_replan_latency_ms": 31.0, "episodes": eps7,
            }

    p144 = _augment_pooled_with_near3cm(compute_stackcube_pooled_n144(ev8, ARM_ORDER_P8A), ARM_ORDER_P8A)
    assert len(p144["paired_stats_n144"]) == 3 and len(p144["near_stack_under_3cm_paired_stats_n144"]) == 3
    abl_dom = {dom: {mk: ev8[dom][ARM_ORDER_P8A[i]] for i, mk in enumerate(ABLATION_MODES_P8A)} for dom in ("clean_id", "partial_occlusion")}
    abl96 = compute_ablation_pooled_n96(abl_dom)
    assert len(abl96["paired_stats_n96"]) == 3
    p7_pool = compute_stackcube_pooled_n144(ev7, ARM_ORDER_P7A2)
    with tempfile.TemporaryDirectory() as td:
        p7_path = Path(td) / "p7.json"
        p7_path.write_text(json.dumps({"eval_by_domain_n48": ev7, "pooled_3domains_n144": p7_pool}), encoding="utf-8")
        cmp = compute_phase8a_vs_phase7a2_comparison(ev8, p144, p7_path)
        assert cmp is not None and len(cmp["paired_pooled_n144"]) == 9
    print("[PASS] test_10_pooled_n144_ablation_n96_and_vs_p7a2_paired_stats")


def test_11_motion_jepa_delta_phi_zeroes_static_background_identically() -> None:
    # 11a. Static consecutive frames produce exact zero Delta_phi and zero motion residual
    phi_static = torch.randn(2, 256, 384)
    delta_static = phi_static - phi_static
    assert float(delta_static.abs().max()) == 0.0
    assert float(compute_patch_delta_bounded(delta_static).abs().max()) == 0.0

    # 11b. Tiny jitter (< 1.0) is NEVER amplified by compute_patch_delta_bounded
    tiny_jitter = torch.full((2, 256, 384), 1e-4)
    bounded_jitter = compute_patch_delta_bounded(tiny_jitter)
    assert torch.allclose(bounded_jitter, tiny_jitter, atol=1e-7)

    # 11c. Static Delta_phi produces exact zero motion keypoints (0,0) and zero motion_proj output
    set_all_seeds(811)
    pol = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=16, num_motion_keypoints=8, d_model=128, num_heads=4, num_blocks=2, ffn_dim=256,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0, use_cali_idm=False,
    )
    pol.eval()
    sp = pol.encode_spatial_features(phi_static, phi_static, delta_base_tokens=delta_static, delta_hand_tokens=delta_static)
    assert float(sp["kp_m_base"].abs().max()) < 1e-6, f"Static base motion kp not zero: {sp['kp_m_base'].abs().max()}"
    assert float(sp["kp_m_hand"].abs().max()) < 1e-6, f"Static hand motion kp not zero: {sp['kp_m_hand'].abs().max()}"
    assert float(pol.base_motion_proj(torch.zeros(2, 16, 384)).abs().max()) == 0.0
    assert float(pol.hand_motion_proj(torch.zeros(2, 64, 384)).abs().max()) == 0.0

    # 11d. Episode-local dataset indexing guarantees Delta_phi_0 == 0 at every episode start t=0
    ep_starts = np.array([0, 5, 12], dtype=np.int64)
    ep_lengths = np.array([5, 7, 6], dtype=np.int64)
    N = int(ep_lengths.sum())
    fd = build_spatial_stackcube_dataset(
        None, [np.ones((N, 2), dtype=np.float32)],
        np.zeros((N, PROPRIO_DIM), dtype=np.float32),
        np.zeros((N, 8), dtype=np.float32),
        np.zeros((N, 9), dtype=np.float32),
        ep_starts, ep_lengths, np.array([True, True, False], dtype=bool),
    )
    for fi, pi in zip(fd["tr_fidx"], fd["tr_pidx"]):
        if fi in (0, 5):
            assert pi == fi, f"Episode start frame {fi} leaked cross-episode prev_idx {pi}!"
        else:
            assert pi == fi - 1
    assert fd["va_fidx"][0] == 12 and fd["va_pidx"][0] == 12
    print("[PASS] test_11_motion_jepa_delta_phi_zeroes_static_background_identically")


def test_12_cali_pure_delta_idm_rejects_static_background_shortcut_and_strips_at_inference() -> None:
    set_all_seeds(812)
    pol = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=16, num_motion_keypoints=8, d_model=128, num_heads=4, num_blocks=2, ffn_dim=256,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0, use_cali_idm=True,
    )
    pol.eval()
    # 12a. Input dimension of cali_idm_head MUST be d_model (NEVER 2 * d_model concatenated [h_t, h_{t+1}]!)
    assert pol.cali_idm_head is not None
    assert pol.cali_idm_head[0].normalized_shape == (128,)
    assert pol.cali_idm_head[1].in_features == 128

    # 12b. Additive static background vector `b` cancels identically in h_{t+1} - h_t!
    h_t = torch.randn(8, 128)
    h_next = torch.randn(8, 128)
    bg_bias = torch.randn(8, 128) * 100.0
    a_clean = pol.predict_cali_idm(h_t, h_next)
    a_bg = pol.predict_cali_idm(h_t + bg_bias, h_next + bg_bias)
    assert torch.allclose(a_clean, a_bg, atol=1e-5), f"Static BG failed to cancel: max diff={(a_clean-a_bg).abs().max()}"

    # 12c. Static shortcut rejection: any static state (u, u) vs (v, v) gives identical output!
    u = torch.randn(8, 128) * 50.0
    v = torch.randn(8, 128) * -50.0
    assert torch.equal(pol.predict_cali_idm(u, u), pol.predict_cali_idm(v, v))

    # 12d. Inference state dict strips ALL cali_idm_* keys cleanly (zero test-time cost!)
    inf_sd = pol.inference_state_dict()
    assert not any(is_cali_training_only_key(k) for k in inf_sd.keys())
    pol_inf = SpatialCrossAttnFlowPolicy(
        token_dim=384, num_keypoints=16, num_motion_keypoints=8, d_model=128, num_heads=4, num_blocks=2, ffn_dim=256,
        embed_dim=192, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0, use_cali_idm=False,
    )
    pol_inf.load_state_dict(inf_sd, strict=True)
    assert pol_inf.cali_idm_head is None
    assert pol_inf.inference_param_count() == pol.inference_param_count()
    print("[PASS] test_12_cali_pure_delta_idm_rejects_static_background_shortcut_and_strips_at_inference")


def test_13_act_to_bg_snr_fork_rank_and_bg_swap_perturbation_math() -> None:
    # 13a. Verify orthogonal BG-swap alters outer border & neutral table while leaving saturated cubes untouched!
    img = np.full((224, 224, 3), 180, dtype=np.uint8)  # neutral gray tabletop
    img[90:120, 90:120] = np.array([220, 30, 30], dtype=np.uint8)   # red cubeA in workspace center
    img[130:160, 120:150] = np.array([30, 200, 40], dtype=np.uint8) # green cubeB in workspace center
    sw0 = apply_bg_swap_perturbation(img, bg_seed=0)
    sw1 = apply_bg_swap_perturbation(img, bg_seed=1)
    assert not np.array_equal(sw0[:10, :10], img[:10, :10]), "Outer border must change under BG swap!"
    assert not np.array_equal(sw0[:10, :10], sw1[:10, :10]), "Distinct BG seeds must differ!"
    assert np.array_equal(sw0[90:120, 90:120], img[90:120, 90:120]), "Red cubeA must stay 100% untouched!"
    assert np.array_equal(sw0[130:160, 120:150], img[130:160, 120:150]), "Green cubeB must stay 100% untouched!"
    assert np.array_equal(sw0, apply_bg_swap_perturbation(img, bg_seed=0)), "Must be 100% deterministic (zero flicker)!"

    # 13b. Exact Act-to-BG SNR & Fork-Rank Preservation math on synthetic invariant vs overridden embeddings
    rng = np.random.default_rng(813)
    M, D = 64, 32
    f1_true = rng.normal(size=(M, D))
    scales = np.linspace(0.5, 4.0, M)[:, None]
    f2_true = f1_true + scales * rng.normal(size=(M, D))
    bg0 = np.zeros((1, D))
    bg1 = rng.normal(size=(1, D))
    bg2 = rng.normal(size=(1, D))

    # Invariant rep (action >> bg)
    m_inv = compute_bg_override_metrics_from_embeddings(
        f1_true + 0.02 * bg0, f2_true + 0.02 * bg0,
        f1_true + 0.02 * bg1, f2_true + 0.02 * bg1,
        f1_true + 0.02 * bg2, f2_true + 0.02 * bg2,
    )
    assert m_inv["act_to_bg_snr_bg12"] > 20.0
    assert m_inv["cross_bg_within_fork_match_rate"] == 1.0
    assert m_inv["fork_dist_spearman_clean_vs_bg1"] > 0.999
    assert m_inv["fork_rank_flip_rate_clean_vs_bg1"] == 0.0

    # Background-overridden rep (bg >> action + bg-dependent nonlinear distortion)
    n1 = rng.normal(scale=4.0, size=(M, D))
    n2 = rng.normal(scale=4.0, size=(M, D))
    m_ovr = compute_bg_override_metrics_from_embeddings(
        0.1 * f1_true, 0.1 * f2_true,
        0.1 * f1_true + 6.0 * bg1 + n1, 0.1 * f2_true + 6.0 * bg1 + n2,
        0.1 * f1_true + 6.0 * bg2 - n1, 0.1 * f2_true + 6.0 * bg2 - n2,
    )
    assert m_ovr["act_to_bg_snr_bg12"] < 1.0
    assert m_ovr["fork_rank_flip_rate_clean_vs_bg1"] > 0.15
    print(f"[PASS] test_13_act_to_bg_snr_fork_rank_and_bg_swap_perturbation_math (inv_snr={m_inv['act_to_bg_snr_bg12']:.1f}x, ovr_snr={m_ovr['act_to_bg_snr_bg12']:.2f}x)")


def main() -> int:
    test_1_spatial_softmax_2d_exact_dirac_and_subpatch_accuracy()
    test_2_spatial_cross_attn_view_dropout_mask_zeroing_and_grad_isolation()
    test_3_rem_p4_3_bit_identical_init_across_all_3_arms()
    test_4_absolute_chunk_ensemble_buffer_exact_math_and_gripper_sharpness()
    test_5_zero_goal_equal_snr_arm0_and_cpu_train_smoke()
    test_6_zero_blind_seed_leakage_and_hc6_apache2_audit()
    test_7_causal_contact_weighting_zero_privileged_inputs()
    test_8_pure_model_timing_isolation_source_audit()
    test_9_fp16_token_bank_dtype_safety()
    test_10_pooled_n144_ablation_n96_and_vs_p7a2_paired_stats()
    test_11_motion_jepa_delta_phi_zeroes_static_background_identically()
    test_12_cali_pure_delta_idm_rejects_static_background_shortcut_and_strips_at_inference()
    test_13_act_to_bg_snr_fork_rank_and_bg_swap_perturbation_math()
    print("[test_phase8a] ALL 13 PHASE 8A UNIT-TEST GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
