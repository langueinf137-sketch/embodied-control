#!/usr/bin/env python3
"""Comprehensive CPU-Only Offline Unit-Test Gate for Phase 9A (16 tests).

Verifies ALL Phase 9A scientific, architectural, zero-leakage, stride-alignment, preview,
and Colab A100/H100 security contracts strictly offline (zero GPU, zero Colab sessions, zero network):
   1. `FastSpatialFlowDecoderBlockV9` precomputed KV + fused SDPA exact equivalence & zero NaNs.
   2. 4-step Midpoint / RK2 ODE solver 2nd-order accuracy & 257 vs 256 token strip equivalence.
   3. View-dropout mask zeroing, dropped-view exact zero gradient isolation & perturbation invariance.
   4. `is_p9a_training_only_key` strips `cali_idm_*`, `vjepa2_spatial_distill_*`, `vjepa2_motion_distill_*`
      -> exact 100% inference param parity across ALL 3 arms & `strict=True` reload.
   5. `REM-P4-3` bit-identical initialization & checksum across Arms 0, 1, 2 (both inference & CALI tensors).
   6. Dense `80`-token split-view masked `V-JEPA 2-AC` spatial & motion distillation loss zeros grads
      on dropped views and `has_next == 0`, with strictly positive grads on active views & zero NaNs.
   7. Zero-leakage orthogonality of `apply_orthogonal_global_photometric_jitter` (strictly global channel
      transform; zero spatial variance on uniform images -> zero waves/gradients/noise/clutter).
   8. Unsupervised motion-gated `perturb_static_background_tokens` (`||Delta_phi||` low-motion masking,
      zero privileged inputs, leaves high-motion patches untouched by static-BG shift).
   9. 4-task tightened causal goal contract (`0.000%` goal coords on Push/Pull/Stack; `0.012..0.032 m`
      proprio gate ONLY on PickCube) + exact `1:1:1:1` task balance + StackCube contact weighting.
  10. Exact `stride = 1` macro-step `Delta_phi` alignment under BOTH `replan_every = 2` AND `replan_every = 1`.
  11. Pure-model timing isolation audit (`_apply_eval_perturbation_p9a` strictly before `t0`) &
      `PatchSpatialRMSNorm` illumination/contrast invariance + exact static zero preservation.
  12. End-to-end 3-arm CPU training smoke (`ZeroAug`, `OrthoReg`, `V-JEPA2-Distill`) + `.safetensors`
      strip & strict reload verification.
  13. 4-task pooled summaries (`n=192` per domain & `n=576` grand pooled with `funnel_stage_stats`) +
      `write_phase9a_manifest` SHA-256 verification.
  14. `phase9a_make_preview.py` smoke test producing valid `< 1 MB` 4-panel PNG from synthetic JSON.
  15. `phase9a_colab_runner.py` & `phase9a_colab_launch.py` static & behavioral security audit
      (`HC-1 >= 75 GiB` fail-fast, `validate_drive_target`, RAM-only `/dev/shm/.rclone_refresh.json`,
      minimal `access_token`-only payload, unconditional zero-shred in `finally:`, `>= 135 s` backoff,
      zero `rclone` binary call in runner, direct subprocess import & `WORKSPACE` depth check).
  16. Disk-backed fp16 memmap DINOv2 extraction bit-exact parity vs in-memory & chunked photojitter training smoke.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
BIN_DIR = ROOT_DIR / "bin"
for _p in (str(THIS_DIR), str(BIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase9a_colab_launch as p9l  # noqa: E402
import phase9a_colab_runner as p9r  # noqa: E402
import phase9a_make_preview as p9prev  # noqa: E402


def _import_torch_suite():
    import torch
    from safetensors.torch import load_file as safetensors_load
    import phase9a_vjepa2_spatial_4task as p9m
    from phase4_eval_contract import BLIND_EVAL_SEEDS, EVAL_DOMAINS, PROPRIO_DIM
    from phase5b_dualview_multitask import make_goal_flow_norm_tensors, sample_view_dropout_mask
    from phase6a_4task_dualview import FOUR_TASKS, TASK_TO_IDX
    from vjepa2_ac_phase3b import set_all_seeds
    return {
        "torch": torch,
        "safetensors_load": safetensors_load,
        "p9m": p9m,
        "BLIND_EVAL_SEEDS": BLIND_EVAL_SEEDS,
        "EVAL_DOMAINS": EVAL_DOMAINS,
        "PROPRIO_DIM": PROPRIO_DIM,
        "make_goal_flow_norm_tensors": make_goal_flow_norm_tensors,
        "sample_view_dropout_mask": sample_view_dropout_mask,
        "FOUR_TASKS": FOUR_TASKS,
        "TASK_TO_IDX": TASK_TO_IDX,
        "set_all_seeds": set_all_seeds,
    }


def test_01_fast_decoder_precomputed_kv_sdpa_exact_equivalence_and_zero_nans() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds = env["torch"], env["p9m"], env["set_all_seeds"]
    set_all_seeds(9001)

    blk = p9m.FastSpatialFlowDecoderBlockV9(d_model=128, num_heads=4, ffn_dim=256, dropout=0.0)
    blk.eval()
    B, L, S, D = 3, 8, 80, 128
    x = torch.randn(B, L, D)
    kv = torch.randn(B, S, D)
    cond = torch.randn(B, D)

    # Case A: All views active (attn_mask=None fast path)
    pkv = blk.precompute_kv(kv)
    out_cached = blk(x, None, cond, key_padding_mask=None, precomputed_kv=pkv, sdpa_attn_mask=None)
    out_uncached = blk(x, kv, cond, key_padding_mask=None, precomputed_kv=None, sdpa_attn_mask=None)
    assert torch.isfinite(out_cached).all() and torch.isfinite(out_uncached).all()
    assert torch.allclose(out_cached, out_uncached, atol=1e-5), f"Max diff={(out_cached - out_uncached).abs().max()}"

    # Case B: Mixed dropped-view boolean key_padding_mask (True = ignored!)
    kpm = torch.zeros((B, S), dtype=torch.bool)
    kpm[0, :16] = True   # base dropped
    kpm[1, 16:] = True   # hand dropped
    # sample 2: all active
    sdpa_mask = (~kpm).unsqueeze(1).unsqueeze(2)
    out_m_cached = blk(x, None, cond, precomputed_kv=pkv, sdpa_attn_mask=sdpa_mask)
    out_m_kpm = blk(x, kv, cond, key_padding_mask=kpm, precomputed_kv=None, sdpa_attn_mask=None)
    assert torch.isfinite(out_m_cached).all() and torch.isfinite(out_m_kpm).all()
    assert torch.allclose(out_m_cached, out_m_kpm, atol=1e-5)

    # Perturbing masked-out KV tokens must have ZERO effect on output!
    kv_pert = kv.clone()
    kv_pert[0, :16] += 1000.0
    kv_pert[1, 16:] -= 1000.0
    out_m_pert = blk(x, None, cond, precomputed_kv=blk.precompute_kv(kv_pert), sdpa_attn_mask=sdpa_mask)
    assert torch.allclose(out_m_pert, out_m_cached, atol=1e-5)
    print("[PASS] test_01_fast_decoder_precomputed_kv_sdpa_exact_equivalence_and_zero_nans")


def test_02_rk2_4step_ode_solver_second_order_exactness_and_sample_chunks() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds, PROPRIO_DIM = env["torch"], env["p9m"], env["set_all_seeds"], env["PROPRIO_DIM"]
    set_all_seeds(9002)

    pol = p9m.SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=2, ffn_dim=128,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0,
        use_cali_idm=False, use_vjepa2_distill=False,
    )
    pol.eval()

    # 2a. Verify 257-token vs 256-token strip equivalence & finite RK2-4 output
    bt257 = torch.randn(2, 257, 384)
    ht257 = torch.randn(2, 257, 384)
    dbt = torch.randn(2, 256, 384)
    dht = torch.randn(2, 256, 384)
    p = torch.randn(2, PROPRIO_DIM)
    g = torch.zeros(2, 4)
    tids = torch.tensor([0, 3], dtype=torch.long)

    c1 = pol.sample_chunks(bt257, ht257, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, task_ids=tids, ode_steps=4, ode_solver="rk2", generator=torch.Generator().manual_seed(42))
    c2 = pol.sample_chunks(bt257[:, 1:, :], ht257[:, 1:, :], p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, task_ids=tids, ode_steps=4, ode_solver="rk2", generator=torch.Generator().manual_seed(42))
    assert c1.shape == (2, 8, 8) and torch.isfinite(c1).all()
    assert torch.allclose(c1, c2, atol=1e-6)

    # 2b. Verify Midpoint RK2 achieves true 2nd-order ODE accuracy on dy/dt = y (exact y(1) = e * y(0))
    orig_pred = pol.predict_velocity_from_context
    try:
        pol.predict_velocity_from_context = lambda y_t, t, ctx: y_t  # type: ignore[method-assign]
        y0_ref = torch.randn((2, 8, 8), generator=torch.Generator().manual_seed(99), dtype=torch.float32)
        y_rk2 = pol.sample_chunks(bt257[:, 1:], ht257[:, 1:], p, g, ode_steps=4, ode_solver="rk2", generator=torch.Generator().manual_seed(99))
        y_eul = pol.sample_chunks(bt257[:, 1:], ht257[:, 1:], p, g, ode_steps=4, ode_solver="euler", generator=torch.Generator().manual_seed(99))
        y_exact = y0_ref * math.e
        y_rk2_analytic = y0_ref * ((1.0 + 0.25 + 0.5 * 0.25 * 0.25) ** 4)
        err_rk2 = float((y_rk2 - y_exact).abs().max())
        err_eul = float((y_eul - y_exact).abs().max())
        assert torch.allclose(y_rk2, y_rk2_analytic, atol=1e-5), "RK2-4 must match exact analytic Midpoint ODE formula!"
        assert err_rk2 < 0.10 * err_eul, f"Expected RK2-4 >10x tighter than Euler-4 (analytic ratio 0.0846): rk2={err_rk2}, euler={err_eul}"
    finally:
        pol.predict_velocity_from_context = orig_pred  # type: ignore[method-assign]
    print("[PASS] test_02_rk2_4step_ode_solver_second_order_exactness_and_sample_chunks")


def test_03_view_dropout_mask_zeroing_and_dropped_view_grad_isolation() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds, PROPRIO_DIM = env["torch"], env["p9m"], env["set_all_seeds"], env["PROPRIO_DIM"]
    set_all_seeds(9003)

    pol = p9m.SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=16, num_motion_keypoints=8, d_model=128, num_heads=4, num_blocks=2, ffn_dim=256,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0,
        use_cali_idm=False, use_vjepa2_distill=False,
    )
    pol.eval()

    B = 3
    bt = torch.randn(B, 257, 384, requires_grad=True)
    ht = torch.randn(B, 257, 384, requires_grad=True)
    dbt = torch.randn(B, 256, 384, requires_grad=True)
    dht = torch.randn(B, 256, 384, requires_grad=True)
    p = torch.randn(B, PROPRIO_DIM)
    g = torch.zeros(B, 4)
    yt = torch.randn(B, 8, 8)
    t = torch.tensor([0.2, 0.5, 0.8])
    vm = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

    ctx = pol.encode_visual_context(bt, ht, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, view_mask=vm)
    assert float(ctx["kp_base"][0].abs().max()) == 0.0
    assert float(ctx["kp_m_base"][0].abs().max()) == 0.0
    assert float(ctx["spatial_kv"][0, :16].abs().max()) == 0.0
    assert float(ctx["kp_hand"][1].abs().max()) == 0.0
    assert float(ctx["kp_m_hand"][1].abs().max()) == 0.0
    assert float(ctx["spatial_kv"][1, 16:].abs().max()) == 0.0

    v = pol(yt, t, bt, ht, p, g, delta_base_tokens=dbt, delta_hand_tokens=dht, view_mask=vm)
    assert torch.isfinite(v).all()
    v.pow(2).sum().backward()

    assert float(bt.grad[0].abs().max()) == 0.0 and float(dbt.grad[0].abs().max()) == 0.0
    assert float(ht.grad[1].abs().max()) == 0.0 and float(dht.grad[1].abs().max()) == 0.0
    assert float(ht.grad[0].abs().max()) > 0.0 and float(dht.grad[0].abs().max()) > 0.0
    assert float(bt.grad[1].abs().max()) > 0.0 and float(dbt.grad[1].abs().max()) > 0.0

    with torch.no_grad():
        v_ref = pol(yt, t, bt.detach(), ht.detach(), p, g, delta_base_tokens=dbt.detach(), delta_hand_tokens=dht.detach(), view_mask=vm)
        bt_p, ht_p = bt.detach().clone(), ht.detach().clone()
        dbt_p, dht_p = dbt.detach().clone(), dht.detach().clone()
        bt_p[0] += 500.0
        dbt_p[0] += 500.0
        ht_p[1] -= 500.0
        dht_p[1] -= 500.0
        v_pert = pol(yt, t, bt_p, ht_p, p, g, delta_base_tokens=dbt_p, delta_hand_tokens=dht_p, view_mask=vm)
        assert float((v_pert - v_ref).abs().max()) == 0.0
    print("[PASS] test_03_view_dropout_mask_zeroing_and_dropped_view_grad_isolation")


def test_04_training_only_key_stripping_and_100pct_inference_param_parity() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds, PROPRIO_DIM = env["torch"], env["p9m"], env["set_all_seeds"], env["PROPRIO_DIM"]

    assert p9m.is_p9a_training_only_key("cali_idm_head.0.weight") is True
    assert p9m.is_p9a_training_only_key("vjepa2_spatial_distill_head.weight") is True
    assert p9m.is_p9a_training_only_key("vjepa2_motion_distill_head.bias") is True
    assert p9m.is_p9a_training_only_key("patch_inst_norm.gate_logit") is False
    assert p9m.is_p9a_training_only_key("blocks.0.ca_kv.weight") is False

    inf_counts = []
    inf_key_lists = []
    for arm_name in p9m.ARM_ORDER_P9A:
        cfg = p9m.ARM_CONFIGS_P9A[arm_name]
        set_all_seeds(9004)
        m = p9m.SpatialCrossAttnFlowPolicyV9(
            token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
            embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8,
            use_cali_idm=True, use_vjepa2_distill=(cfg["lambda_vjepa2"] > 0.0),
        )
        inf_sd = m.inference_state_dict()
        assert not any(p9m.is_p9a_training_only_key(k) for k in inf_sd.keys())
        inf_counts.append(m.inference_param_count())
        inf_key_lists.append(list(inf_sd.keys()))

        # Verify Arm 2 really has training-only heads in full state_dict that get stripped
        if cfg["lambda_vjepa2"] > 0.0:
            assert any(k.startswith("vjepa2_spatial_distill_") for k in m.state_dict().keys())
            assert any(k.startswith("vjepa2_motion_distill_") for k in m.state_dict().keys())
            assert sum(p.numel() for p in m.parameters()) > m.inference_param_count()

        # Verify strict=True reload into clean inference policy
        m_inf = p9m.SpatialCrossAttnFlowPolicyV9(
            token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
            embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8,
            use_cali_idm=False, use_vjepa2_distill=False,
        )
        m_inf.load_state_dict(inf_sd, strict=True)
        assert m_inf.cali_idm_head is None
        assert m_inf.vjepa2_spatial_distill_head is None
        assert m_inf.vjepa2_motion_distill_head is None
        assert sum(p.numel() for p in m_inf.parameters()) == m.inference_param_count()

    assert len(set(inf_counts)) == 1, f"Inference param mismatch across arms: {inf_counts}"
    assert inf_key_lists[0] == inf_key_lists[1] == inf_key_lists[2]
    print(f"[PASS] test_04_training_only_key_stripping_and_100pct_inference_param_parity (inf_params={inf_counts[0]:,})")


def test_05_rem_p4_3_bit_identical_init_and_checksum_across_all_3_arms() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds, PROPRIO_DIM = env["torch"], env["p9m"], env["set_all_seeds"], env["PROPRIO_DIM"]

    inf_sds = []
    full_sds = []
    shas = []
    for arm_name in p9m.ARM_ORDER_P9A:
        cfg = p9m.ARM_CONFIGS_P9A[arm_name]
        set_all_seeds(9900)
        m = p9m.SpatialCrossAttnFlowPolicyV9(
            token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
            embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8,
            use_cali_idm=True, use_vjepa2_distill=(cfg["lambda_vjepa2"] > 0.0),
        )
        inf_sd = m.inference_state_dict()
        inf_sds.append(inf_sd)
        full_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        shas.append(p9m.inference_state_checksum(m.state_dict()))

    assert shas[0] == shas[1] == shas[2], f"REM-P4-3 checksum mismatch across arms: {shas}"
    ref = inf_sds[0]
    for i in (1, 2):
        assert list(inf_sds[i].keys()) == list(ref.keys())
        assert all(torch.equal(ref[k], inf_sds[i][k]) for k in ref)
        # Also verify cali_idm_head weights are bit-identical across ALL 3 arms (V-JEPA2 heads instantiated strictly LAST!)
        cali_keys = [k for k in full_sds[0].keys() if k.startswith("cali_idm_")]
        assert len(cali_keys) > 0
        assert all(torch.equal(full_sds[0][k], full_sds[i][k]) for k in cali_keys)
    print(f"[PASS] test_05_rem_p4_3_bit_identical_init_and_checksum_across_all_3_arms ({len(ref)} inf tensors, sha={shas[0][:12]})")


def test_06_dense80_splitview_vjepa2_distill_loss_view_mask_and_has_next_isolation() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds, PROPRIO_DIM = env["torch"], env["p9m"], env["set_all_seeds"], env["PROPRIO_DIM"]
    set_all_seeds(9006)

    pol = p9m.SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=2, ffn_dim=128,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8,
        use_cali_idm=True, use_vjepa2_distill=True, vjepa2_dim=1408,
    )
    B = 4
    stu_t = torch.randn(B, 80, 64, requires_grad=True)
    stu_n = torch.randn(B, 80, 64, requires_grad=True)
    tea_t = torch.randn(B, 80, 1408)
    tea_n = torch.randn(B, 80, 1408)
    vm = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    hnext = torch.tensor([1.0, 1.0, 0.0, 1.0])

    loss, parts = p9m.compute_dense_vjepa2_spatial_distill_loss(
        pol, stu_t, tea_t, vm, student_kv_next=stu_n, teacher_tok_next=tea_n, has_next=hnext, motion_weight=0.50,
    )
    assert torch.isfinite(loss) and parts["static_loss"] > 0.0 and parts["motion_loss"] > 0.0
    loss.backward()

    # Dropped views MUST have exact 0.0 gradient!
    assert float(stu_t.grad[0, :16].abs().max()) == 0.0 and float(stu_n.grad[0, :16].abs().max()) == 0.0
    assert float(stu_t.grad[1, 16:].abs().max()) == 0.0 and float(stu_n.grad[1, 16:].abs().max()) == 0.0
    assert float(stu_t.grad[3, :16].abs().max()) == 0.0 and float(stu_n.grad[3, :16].abs().max()) == 0.0
    # Sample 2 has has_next=0 -> student_kv_next[2] MUST have exact 0.0 gradient!
    assert float(stu_n.grad[2].abs().max()) == 0.0

    # Active views MUST have strictly positive gradient!
    assert float(stu_t.grad[0, 16:].abs().max()) > 0.0 and float(stu_n.grad[0, 16:].abs().max()) > 0.0
    assert float(stu_t.grad[1, :16].abs().max()) > 0.0 and float(stu_n.grad[1, :16].abs().max()) > 0.0
    assert float(stu_t.grad[2, :16].abs().max()) > 0.0 and float(stu_t.grad[2, 16:].abs().max()) > 0.0

    # Edge cases: all-base-dropped batch & all-hand-dropped batch must produce zero NaNs!
    for vm_edge in (torch.tensor([[0.0, 1.0]] * B), torch.tensor([[1.0, 0.0]] * B)):
        l_e, _ = p9m.compute_dense_vjepa2_spatial_distill_loss(
            pol, stu_t.detach(), tea_t, vm_edge,
            student_kv_next=stu_n.detach(), teacher_tok_next=tea_n, has_next=torch.zeros(B),
        )
        assert torch.isfinite(l_e)
    print("[PASS] test_06_dense80_splitview_vjepa2_distill_loss_view_mask_and_has_next_isolation")


def test_07_zero_leakage_orthogonal_photometric_jitter_global_only() -> None:
    env = _import_torch_suite()
    p9m = env["p9m"]

    # 7a. On spatially uniform RGB images, purely global transform MUST preserve exact 0.0 spatial variance!
    rng = np.random.default_rng(9007)
    uniform_img = np.full((64, 64, 3), [132, 96, 178], dtype=np.uint8)
    for _ in range(50):
        out = p9m.apply_orthogonal_global_photometric_jitter(uniform_img, rng)
        assert out.shape == uniform_img.shape and out.dtype == np.uint8
        assert float(out.std(axis=(0, 1)).max()) == 0.0, "Spatial variation detected! Violates global-only contract!"

    # 7b. Identical pixels at distinct (x, y) coordinates must map to identical output values!
    pat = np.full((64, 64, 3), 120, dtype=np.uint8)
    pat[4:12, 4:12] = [210, 45, 60]
    pat[50:58, 50:58] = [210, 45, 60]
    out_p = p9m.apply_orthogonal_global_photometric_jitter(pat, np.random.default_rng(123))
    assert np.array_equal(out_p[4:12, 4:12], out_p[50:58, 50:58]), "Position-dependent transform leaked!"

    # 7c. AST code-only audit (excluding docstrings): ZERO visual_ood / BG-swap / noise / wave / shape operators!
    import ast

    def _code_only_source(fn: Any) -> str:
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                    node.body = node.body[1:]
        return ast.unparse(tree)

    src = _code_only_source(p9m.apply_orthogonal_global_photometric_jitter) + "\n" + _code_only_source(p9m.sample_orthogonal_photometric_params)
    for forbidden in ("np.sin", "np.cos", "normal(", "_BG_SWAP_PALETTE", "apply_visual_ood", "border_mask", "distractor"):
        assert forbidden not in src, f"Forbidden operator '{forbidden}' leaked into orthogonal photometric jitter!"
    print("[PASS] test_07_zero_leakage_orthogonal_photometric_jitter_global_only")


def test_08_unsupervised_motion_gated_static_bg_token_perturbation() -> None:
    env = _import_torch_suite()
    torch, p9m = env["torch"], env["p9m"]

    # 8a. Signature audit: ZERO privileged arguments!
    sig = inspect.signature(p9m.perturb_static_background_tokens)
    forbidden = {"cube_pos", "cubeA_pos", "cubeB_pos", "goal_pos", "phys_9d", "mask", "bg_mask", "seg", "bbox"}
    assert set(sig.parameters.keys()).isdisjoint(forbidden)

    # 8b. Isolate unsupervised ||Delta_phi|| static-patch gating: ONLY low-motion patches shifted!
    B, N_p, C = 2, 256, 384
    bp = torch.randn(B, N_p, C)
    hp = torch.randn(B, N_p, C)
    dbp = torch.zeros(B, N_p, C)
    dhp = torch.zeros(B, N_p, C)
    dbp[:, :128, :] = 0.01   # low-motion static background patches
    dbp[:, 128:, :] = 5.00   # high-motion foreground robot/cube patches
    dhp[:, :128, :] = 0.01
    dhp[:, 128:, :] = 5.00

    gen = torch.Generator().manual_seed(9008)
    bp_p, hp_p = p9m.perturb_static_background_tokens(
        bp, hp, dbp, dhp, gen,
        style_scale_range=(1.0, 1.0), style_shift_std=0.0, patch_dropout_p=0.0,
    )
    assert float((bp_p[:, 128:] - bp[:, 128:]).abs().max()) == 0.0, "High-motion foreground base patches were altered!"
    assert float((hp_p[:, 128:] - hp[:, 128:]).abs().max()) == 0.0, "High-motion foreground hand patches were altered!"
    assert float((bp_p[:, :128] - bp[:, :128]).abs().mean()) > 0.05, "Low-motion static base patches were NOT perturbed!"
    assert float((hp_p[:, :128] - hp[:, :128]).abs().mean()) > 0.05, "Low-motion static hand patches were NOT perturbed!"

    # 8c. Default full regularization (static-BG + global style + 10% dropout) runs cleanly & accepts np.random.Generator too
    bp_full, hp_full = p9m.perturb_static_background_tokens(bp, hp, dbp, dhp, np.random.default_rng(9008))
    assert bp_full.shape == bp.shape and hp_full.shape == hp.shape
    assert torch.isfinite(bp_full).all() and torch.isfinite(hp_full).all()
    zero_frac = float((bp_full.abs().sum(dim=-1) == 0.0).float().mean())
    assert 0.03 <= zero_frac <= 0.22, f"Unexpected spatial patch dropout fraction: {zero_frac}"
    print("[PASS] test_08_unsupervised_motion_gated_static_bg_token_perturbation")


def test_09_4task_causal_goal_contract_and_exact_1_1_1_1_task_balance() -> None:
    env = _import_torch_suite()
    torch, p9m = env["torch"], env["p9m"]
    PROPRIO_DIM, FOUR_TASKS, TASK_TO_IDX = env["PROPRIO_DIM"], env["FOUR_TASKS"], env["TASK_TO_IDX"]
    sample_view_dropout_mask = env["sample_view_dropout_mask"]

    rng = np.random.default_rng(9009)
    # Deliberately imbalanced frame counts across the 4 tasks (StackCube has 2x episodes!)
    ep_counts = {"PushCube-v1": 4, "PullCube-v1": 4, "PickCube-v1": 4, "StackCube-v1": 8}
    ep_len = 10
    props, goals, is_picks, acts, qpos_l = [], [], [], [], []
    ep_starts, ep_lengths, ep_tids, tr_mask = [], [], [], []
    off = 0
    for tid in FOUR_TASKS:
        t_idx = TASK_TO_IDX[tid]
        n_ep = ep_counts[tid]
        for ep_i in range(n_ep):
            p = rng.normal(scale=0.1, size=(ep_len, PROPRIO_DIM)).astype(np.float32)
            # Set finger width inside (0.012, 0.032) on steps 3..6 for ALL tasks (incl. Push/Pull/Stack!)
            p[:, 7:9] = 0.040
            p[1, 7:9] = 0.009   # below 0.012 threshold -> must stay gated OFF even on PickCube!
            p[3:7, 7:9] = 0.020 # inside (0.012, 0.032) -> active ONLY on PickCube!
            g = rng.normal(loc=0.5, scale=0.2, size=(ep_len, 3)).astype(np.float32)
            a = rng.normal(scale=0.1, size=(ep_len, 8)).astype(np.float32)
            a[:3, 7] = 1.0
            a[3:7, 7] = -1.0
            a[7:, 7] = 1.0
            q = rng.normal(scale=0.1, size=(ep_len, 9)).astype(np.float32)

            props.append(p); goals.append(g)
            is_picks.append(np.full((ep_len,), tid == "PickCube-v1", dtype=bool))
            acts.append(a); qpos_l.append(q)
            ep_starts.append(off); ep_lengths.append(ep_len); ep_tids.append(t_idx)
            tr_mask.append(ep_i < n_ep - 1)
            off += ep_len

    N = off
    vm0 = np.ones((N, 2), dtype=np.float32)
    vm1 = sample_view_dropout_mask(N, p_drop=0.20, generator=torch.Generator().manual_seed(9009)).numpy()
    fd = p9m.build_spatial_4task_dataset(
        [vm0, vm1],
        np.concatenate(props, axis=0),
        np.concatenate(goals, axis=0),
        np.concatenate(is_picks, axis=0),
        np.concatenate(acts, axis=0),
        np.concatenate(qpos_l, axis=0),
        np.asarray(ep_starts, dtype=np.int64),
        np.asarray(ep_lengths, dtype=np.int64),
        np.asarray(ep_tids, dtype=np.int64),
        np.asarray(tr_mask, dtype=bool),
        chunk_size=8,
    )

    # 9a. Exact 0.000% goal coords on PushCube, PullCube, AND StackCube!
    for tid in ("PushCube-v1", "PullCube-v1", "StackCube-v1"):
        ti = TASK_TO_IDX[tid]
        assert fd["train_gate_active_rate_by_task"][tid] == 0.0
        assert float(np.abs(fd["tr_g_norm"][fd["tr_tid"] == ti]).max()) == 0.0
        assert float(np.abs(fd["va_g_norm"][fd["va_tid"] == ti]).max()) == 0.0
    # 9b. PickCube gate active on steps 3..6 ONLY (4/10 = 0.4000)!
    assert abs(fd["train_gate_active_rate_by_task"]["PickCube-v1"] - 0.4) < 1e-5
    # 9c. Exact 1:1:1:1 task sampling mass share despite StackCube having 2x demos!
    for tid in FOUR_TASKS:
        assert abs(fd["task_sampling_mass_share"][tid] - 0.25) < 1e-5, fd["task_sampling_mass_share"]
    assert fd["stackcube_causal_weight_audit"]["zero_privileged_inputs"] is True
    assert fd["stackcube_causal_weight_audit"]["max_weight"] > fd["stackcube_causal_weight_audit"]["min_weight"]
    print("[PASS] test_09_4task_causal_goal_contract_and_exact_1_1_1_1_task_balance")


def test_10_stride1_macro_step_delta_phi_alignment_replan2_vs_replan1() -> None:
    env = _import_torch_suite()
    torch, p9m, set_all_seeds, PROPRIO_DIM = env["torch"], env["p9m"], env["set_all_seeds"], env["PROPRIO_DIM"]
    make_goal_flow_norm_tensors = env["make_goal_flow_norm_tensors"]
    set_all_seeds(9010)

    class _MockEnvWrapper:
        act_low = np.full((8,), -2.0, dtype=np.float32)
        act_high = np.full((8,), 2.0, dtype=np.float32)

        def __init__(self):
            self.t = 0

        def _state(self) -> Dict[str, Any]:
            # Encode exact macro-step index t into pixel intensity so phi(I_t) == t identically!
            val = int(self.t)
            return {
                "base_rgb": np.full((224, 224, 3), val, dtype=np.uint8),
                "hand_rgb": np.full((224, 224, 3), val + 100, dtype=np.uint8),
                "proprio_16d": np.zeros((PROPRIO_DIM,), dtype=np.float32),
                "qpos": np.zeros((9,), dtype=np.float32),
                "cube_pos": np.array([0.0, 0.0, 0.02], dtype=np.float32),
                "goal_pos": np.array([0.1, 0.1, 0.02], dtype=np.float32),
                "tcp_pose": np.array([0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "is_grasped": False,
                "is_success": False,
            }

        def reset(self, seed: int) -> Dict[str, Any]:
            self.t = 0
            return self._state()

        def step_action(self, act: np.ndarray, repeat: int = 2) -> Dict[str, Any]:
            self.t += 1
            return self._state()

    class _MockDinoBackbone:
        def extract_tokens(self, rgb_batch: torch.Tensor) -> torch.Tensor:
            # Map each (H, W, 3) uint8 image -> constant patch value equal to pixel intensity!
            vals = rgb_batch[:, 0, 0, 0].float().view(-1, 1, 1)
            return vals.expand(-1, 257, 384).clone()

    pol = p9m.SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=1, ffn_dim=128,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0,
        use_cali_idm=False, use_vjepa2_distill=False,
    )
    pol.eval()

    norm_t = make_goal_flow_norm_tensors(
        {
            "chunk_size": 8,
            "z_mean": np.zeros(1, dtype=np.float32), "z_std": np.ones(1, dtype=np.float32),
            "p_mean": np.zeros(PROPRIO_DIM, dtype=np.float32), "p_std": np.ones(PROPRIO_DIM, dtype=np.float32),
            "g_mean": np.zeros(4, dtype=np.float32), "g_std": np.ones(4, dtype=np.float32),
            "a_q01": np.full(8, -1.0, dtype=np.float32), "a_q99": np.full(8, 1.0, dtype=np.float32),
        },
        torch.device("cpu"),
    )

    for rep_every in (2, 1):
        recorded: List[Tuple[float, float, float]] = []
        orig_sample = pol.sample_chunks

        def _spy_sample(base_tokens, hand_tokens, prop_norm, goal_norm, delta_base_tokens=None, delta_hand_tokens=None, **kw):
            recorded.append((
                float(base_tokens[0, 1, 0].item()),
                float(delta_base_tokens[0, 0, 0].item()),
                float(delta_hand_tokens[0, 0, 0].item()),
            ))
            return orig_sample(
                base_tokens, hand_tokens, prop_norm, goal_norm,
                delta_base_tokens=delta_base_tokens, delta_hand_tokens=delta_hand_tokens, **kw,
            )

        pol.sample_chunks = _spy_sample  # type: ignore[method-assign]
        try:
            res = p9m.evaluate_spatial_4task_domain(
                arm_name="mock_arm",
                task_id="StackCube-v1",
                domain="clean_id",
                wrapper=_MockEnvWrapper(),
                dino_bb=_MockDinoBackbone(),
                pol=pol,
                norm_t=norm_t,
                test_seeds=[8000],
                max_macro_steps=8,
                replan_every=rep_every,
                ode_steps=2,
                use_ema=False,
                k_ema=0.0,
                k_grip=0.0,
                grip_window=1,
                device=torch.device("cpu"),
            )
        finally:
            pol.sample_chunks = orig_sample  # type: ignore[method-assign]

        assert res["delta_stride_macro_steps"] == 1
        assert res["delta_stride_verified_all_eq_1"] is True
        assert recorded[0] == (0.0, 0.0, 0.0), f"Step 0 must have zero Delta_phi, got {recorded[0]}"
        for step_val, db_val, dh_val in recorded[1:]:
            assert abs(db_val - 1.0) < 1e-6 and abs(dh_val - 1.0) < 1e-6, (
                f"replan_every={rep_every} step={step_val} produced non-stride-1 Delta_phi: db={db_val}, dh={dh_val}!"
            )
    print("[PASS] test_10_stride1_macro_step_delta_phi_alignment_replan2_vs_replan1")


def test_11_pure_model_timing_isolation_and_patch_inst_norm_illumination_invariance() -> None:
    env = _import_torch_suite()
    torch, p9m = env["torch"], env["p9m"]

    # 11a. Pure-model timing isolation audit (inspect actual rollout loop body, excluding docstring!)
    src = inspect.getsource(p9m.evaluate_spatial_4task_domain)
    loop_src = src[src.index("for step in range("):]
    idx_pert = loop_src.index("_apply_eval_perturbation_p9a(")
    idx_t0 = loop_src.index("t0 = time.perf_counter()")
    idx_dt = loop_src.index("dt_ms = (time.perf_counter() - t0) * 1000.0")
    idx_step = loop_src.index("wrapper.step_action(")
    assert idx_pert < idx_t0 < idx_dt < idx_step, "Pure-model timing boundary violated!"
    assert loop_src.count("torch.cuda.synchronize()") >= 2
    assert "assert non_pickcube_nonzero_goal_count == 0" in src

    # 11b. PatchSpatialRMSNorm illumination invariance & exact zero on dropped views
    norm = p9m.PatchSpatialRMSNorm(dim=384, eps=1e-5, init_gate_logit=0.0)
    assert torch.allclose(torch.sigmoid(norm.gate_logit), torch.full_like(norm.gate_logit, 0.5), atol=1e-6)
    z0 = torch.zeros(2, 256, 384)
    assert float(norm(z0).abs().max()) == 0.0, "Dropped-view zero input must remain exact zero!"

    x = torch.randn(2, 256, 384)
    x_shift = 2.8 * x + 1.5  # strong global contrast + brightness shift
    # Verify normalized branch (gate -> 1) is invariant to positive affine contrast+brightness shifts
    with torch.no_grad():
        norm_full = p9m.PatchSpatialRMSNorm(dim=384, eps=1e-5, init_gate_logit=20.0)
        y_clean = norm_full(x)
        y_shift = norm_full(x_shift)
        assert float((y_clean - y_shift).abs().max()) < 1e-3, f"Normalized branch not invariant: {(y_clean - y_shift).abs().max()}"
        # Default blended gate (~0.5) reduces relative shift norm vs raw
        raw_rel_err = float((x_shift - x).norm() / x.norm())
        blend_rel_err = float((norm(x_shift) - norm(x)).norm() / norm(x).norm())
        assert blend_rel_err < 0.75 * raw_rel_err
    print("[PASS] test_11_pure_model_timing_isolation_and_patch_inst_norm_illumination_invariance")


def test_12_end_to_end_cpu_train_smoke_cali_orthoreg_vjepa2_strip_and_strict_reload() -> None:
    env = _import_torch_suite()
    torch, safetensors_load, p9m = env["torch"], env["safetensors_load"], env["p9m"]
    PROPRIO_DIM, FOUR_TASKS, TASK_TO_IDX = env["PROPRIO_DIM"], env["FOUR_TASKS"], env["TASK_TO_IDX"]
    sample_view_dropout_mask, set_all_seeds = env["sample_view_dropout_mask"], env["set_all_seeds"]

    rng = np.random.default_rng(9012)
    ep_len = 8
    n_ep_per_task = 3
    props, goals, is_picks, acts, qpos_l = [], [], [], [], []
    ep_starts, ep_lengths, ep_tids, tr_mask = [], [], [], []
    off = 0
    for tid in FOUR_TASKS:
        ti = TASK_TO_IDX[tid]
        for ei in range(n_ep_per_task):
            p = rng.normal(scale=0.1, size=(ep_len, PROPRIO_DIM)).astype(np.float32)
            p[:, 7:9] = 0.020
            props.append(p)
            goals.append(rng.normal(scale=0.1, size=(ep_len, 3)).astype(np.float32))
            is_picks.append(np.full((ep_len,), tid == "PickCube-v1", dtype=bool))
            acts.append(rng.normal(scale=0.1, size=(ep_len, 8)).astype(np.float32))
            qpos_l.append(rng.normal(scale=0.1, size=(ep_len, 9)).astype(np.float32))
            ep_starts.append(off); ep_lengths.append(ep_len); ep_tids.append(ti)
            tr_mask.append(ei < n_ep_per_task - 1)
            off += ep_len

    N = off
    vm0 = np.ones((N, 2), dtype=np.float32)
    vm1 = sample_view_dropout_mask(N, p_drop=0.20, generator=torch.Generator().manual_seed(9012)).numpy()
    fd = p9m.build_spatial_4task_dataset(
        [vm0, vm1],
        np.concatenate(props, axis=0), np.concatenate(goals, axis=0), np.concatenate(is_picks, axis=0),
        np.concatenate(acts, axis=0), np.concatenate(qpos_l, axis=0),
        np.asarray(ep_starts, dtype=np.int64), np.asarray(ep_lengths, dtype=np.int64),
        np.asarray(ep_tids, dtype=np.int64), np.asarray(tr_mask, dtype=bool), chunk_size=8,
    )

    base_bank = torch.randn(N, 256, 384).half()
    hand_bank = torch.randn(N, 256, 384).half()
    pj_base_bank = torch.randn(N, 256, 384).half()
    pj_hand_bank = torch.randn(N, 256, 384).half()
    vj_bank = torch.randn(N, 80, 1408).half()

    saved_param_counts = []
    with tempfile.TemporaryDirectory() as td:
        for arm_name in p9m.ARM_ORDER_P9A:
            cfg = p9m.ARM_CONFIGS_P9A[arm_name]
            set_all_seeds(9012)
            pol = p9m.SpatialCrossAttnFlowPolicyV9(
                token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=2, ffn_dim=128,
                embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.10,
                use_cali_idm=True, use_vjepa2_distill=(cfg["lambda_vjepa2"] > 0.0), vjepa2_dim=1408,
            )
            ckpt = Path(td) / f"flow_{arm_name}.safetensors"
            pol_inf, meta = p9m.train_spatial_4task_flow_v9(
                fd, base_bank, hand_bank, pol,
                epochs=2, batch_size=32, lr=3e-4, ode_steps=4, seed=9012,
                device=torch.device("cpu"), ckpt_path=ckpt, tag=arm_name,
                use_orthoreg=cfg["use_orthoreg"],
                pj_base_patches_bank=pj_base_bank if cfg["use_orthoreg"] else None,
                pj_hand_patches_bank=pj_hand_bank if cfg["use_orthoreg"] else None,
                vjepa2_dense80_bank=vj_bank if cfg["lambda_vjepa2"] > 0.0 else None,
                lambda_cali_idm=0.15,
                lambda_invar=cfg["lambda_invar"],
                lambda_vjepa2=cfg["lambda_vjepa2"],
            )
            assert ckpt.is_file() and len(meta["checkpoint_sha256"]) == 64
            sd_disk = safetensors_load(str(ckpt))
            assert not any(p9m.is_p9a_training_only_key(k) for k in sd_disk.keys())
            assert pol_inf.cali_idm_head is None and pol_inf.vjepa2_spatial_distill_head is None
            assert math.isfinite(meta["best_val_ode_l1"]) and math.isfinite(meta["final_train_flow_mse"])
            if cfg["use_orthoreg"]:
                assert meta["final_train_invar_loss"] > 0.0
            if cfg["lambda_vjepa2"] > 0.0:
                assert meta["final_train_vjepa2_distill_loss"] > 0.0
            saved_param_counts.append(meta["inference_policy_params"])

    assert len(set(saved_param_counts)) == 1, f"Inference param parity broken: {saved_param_counts}"
    print(f"[PASS] test_12_end_to_end_cpu_train_smoke_cali_orthoreg_vjepa2_strip_and_strict_reload (params={saved_param_counts[0]:,})")


def _make_synthetic_phase9a_report() -> Dict[str, Any]:
    rng = np.random.default_rng(9014)
    tasks = ("PushCube-v1", "PullCube-v1", "PickCube-v1", "StackCube-v1")
    domains = ("clean_id", "visual_ood", "partial_occlusion")
    arms = ("p9a_spatial_zeroaug_v9", "p9a_spatial_orthoreg_v9", "p9a_spatial_vjepa2_distill_v9")
    seeds = list(range(8000, 8012))

    def _mk_rec(arm: str, tid: str, dom: str, p_solve: float, lat_step: float, lat_rep: float) -> Dict[str, Any]:
        eps = []
        for s in seeds:
            solved = bool(rng.random() < p_solve)
            lifted = solved or bool(rng.random() < 0.7)
            grasped = lifted or bool(rng.random() < 0.85)
            eps.append({
                "seed": int(s), "task_id": tid,
                "reached_cube": True, "grasped_cube": grasped, "lifted_cube": lifted, "solved": solved,
                "init_cube_to_goal_dist_m": 0.20,
                "final_cube_to_goal_dist_m": 0.015 if solved else float(rng.uniform(0.05, 0.18)),
                "near_stack_under_3cm": solved,
            })
        sr = float(np.mean([e["solved"] for e in eps]))
        return {
            "method": f"{arm}__{tid}__{dom}", "domain": dom, "num_episodes": len(eps),
            "success_count": int(sum(e["solved"] for e in eps)), "success_rate": round(sr, 4),
            "funnel": {
                "reached_cube_rate": 1.0,
                "grasped_cube_rate": round(float(np.mean([e["grasped_cube"] for e in eps])), 4),
                "lifted_cube_rate": round(float(np.mean([e["lifted_cube"] for e in eps])), 4),
                "solved_rate": round(sr, 4),
            },
            "mean_final_cube_to_goal_dist_m": round(float(np.mean([e["final_cube_to_goal_dist_m"] for e in eps])), 5),
            "mean_step_latency_ms": lat_step, "mean_replan_latency_ms": lat_rep,
            "delta_stride_macro_steps": 1, "episodes": eps,
        }

    eval_matrix: Dict[str, Any] = {t: {d: {} for d in domains} for t in tasks}
    for t in tasks:
        for d in domains:
            base_p = 0.72 if d == "clean_id" else (0.30 if d == "visual_ood" else 0.55)
            for i, a in enumerate(arms):
                eval_matrix[t][d][a] = _mk_rec(a, t, d, min(0.95, base_p + 0.08 * i), 13.8 + 0.2 * i, 13.8 + 0.2 * i)

    def _pair_stub(sr_a: float, sr_b: float) -> Dict[str, Any]:
        return {
            "sr_diff_pct_pts": round((sr_a - sr_b) * 100.0, 2),
            "mcnemar_exact_p_2sided": 0.012,
            "fisher_exact_p_2sided": 0.018,
            "dist_paired_t_p": 0.004,
            "funnel_stage_stats": {"solved": {"diff_pct_pts": round((sr_a - sr_b) * 100.0, 2)}},
        }

    pooled_dom: Dict[str, Any] = {}
    for d in domains:
        d_arms = {}
        for i, a in enumerate(arms):
            sr = float(np.mean([eval_matrix[t][d][a]["success_rate"] for t in tasks]))
            d_arms[a] = {
                "success_rate": round(sr, 4),
                "success_count": int(round(sr * len(seeds) * 4)),
                "num_episodes": len(seeds) * 4,
                "mean_step_latency_ms": 13.8 + 0.2 * i,
                "mean_replan_latency_ms": 13.8 + 0.2 * i,
            }
        pooled_dom[d] = {"arms": d_arms, "paired_stats_n192": {}}

    grand_arms = {}
    for i, a in enumerate(arms):
        sr = float(np.mean([pooled_dom[d]["arms"][a]["success_rate"] for d in domains]))
        grand_arms[a] = {
            "success_rate": round(sr, 4),
            "success_count": int(round(sr * len(seeds) * 12)),
            "num_episodes": len(seeds) * 12,
            "mean_step_latency_ms": 13.8 + 0.2 * i,
            "mean_replan_latency_ms": 13.8 + 0.2 * i,
        }
    grand_pooled = {
        "arms": grand_arms,
        "paired_stats_n576": {
            f"{arms[0]}__vs__{arms[1]}": _pair_stub(grand_arms[arms[0]]["success_rate"], grand_arms[arms[1]]["success_rate"]),
            f"{arms[0]}__vs__{arms[2]}": _pair_stub(grand_arms[arms[0]]["success_rate"], grand_arms[arms[2]]["success_rate"]),
            f"{arms[1]}__vs__{arms[2]}": _pair_stub(grand_arms[arms[1]]["success_rate"], grand_arms[arms[2]]["success_rate"]),
        },
    }

    bg_arms = {a: _mk_rec(a, "StackCube-v1", "bg_swap_stress", 0.50 + 0.12 * i, 14.0, 14.0) for i, a in enumerate(arms)}
    bg_vs_cl = {a: {"task_retention_vs_clean_pct": 78.0 + 7.5 * i} for i, a in enumerate(arms)}

    abl_modes = {
        "replan2_no_ema": _mk_rec(arms[2], "StackCube-v1", "clean_id", 0.65, 8.9, 17.8),
        "replan1_no_ema": _mk_rec(arms[2], "StackCube-v1", "clean_id", 0.72, 14.1, 14.1),
        "replan1_act_ema": _mk_rec(arms[2], "StackCube-v1", "clean_id", 0.80, 14.2, 14.2),
    }

    macro_bg = {
        "dinov2_raw_phi_appearance": {"mean_act_to_bg_snr_bg12": 0.42, "mean_fork_dist_spearman_clean_vs_bg1": 0.61, "mean_cross_bg_within_fork_match_rate": 0.52},
        "dinov2_raw_delta_phi_motion": {"mean_act_to_bg_snr_bg12": 2.45, "mean_fork_dist_spearman_clean_vs_bg1": 0.94, "mean_cross_bg_within_fork_match_rate": 0.96},
        "p9a_spatial_zeroaug_v9__h_spatial": {"mean_act_to_bg_snr_bg12": 1.15, "mean_fork_dist_spearman_clean_vs_bg1": 0.84, "mean_cross_bg_within_fork_match_rate": 0.81},
        "p9a_spatial_zeroaug_v9__cali_delta_h": {"mean_act_to_bg_snr_bg12": 2.85, "mean_fork_dist_spearman_clean_vs_bg1": 0.95, "mean_cross_bg_within_fork_match_rate": 0.97},
        "p9a_spatial_orthoreg_v9__h_spatial": {"mean_act_to_bg_snr_bg12": 1.92, "mean_fork_dist_spearman_clean_vs_bg1": 0.91, "mean_cross_bg_within_fork_match_rate": 0.92},
        "p9a_spatial_orthoreg_v9__cali_delta_h": {"mean_act_to_bg_snr_bg12": 3.40, "mean_fork_dist_spearman_clean_vs_bg1": 0.97, "mean_cross_bg_within_fork_match_rate": 0.99},
        "p9a_spatial_vjepa2_distill_v9__h_spatial": {"mean_act_to_bg_snr_bg12": 2.30, "mean_fork_dist_spearman_clean_vs_bg1": 0.93, "mean_cross_bg_within_fork_match_rate": 0.95},
        "p9a_spatial_vjepa2_distill_v9__cali_delta_h": {"mean_act_to_bg_snr_bg12": 3.85, "mean_fork_dist_spearman_clean_vs_bg1": 0.98, "mean_cross_bg_within_fork_match_rate": 0.99},
    }

    return {
        "phase": "9A",
        "status": "PASS",
        "gpu_name": "NVIDIA A100-SXM4-80GB",
        "best_arm": arms[2],
        "total_demo_frames": 29625,
        "blind_eval_pool": {"seed_start": 8000, "seed_end": 8011, "n_per_task": len(seeds), "n_pooled_domain": len(seeds) * 4, "n_grand_pooled": len(seeds) * 12},
        "architecture_and_contract": {"ode_steps": 4, "ode_solver": "rk2"},
        "rem_p4_3_identical_init": {"inference_tensors_equal_across_all_3_arms": 124, "inference_param_count_equal_across_all_3_arms": 3421696},
        "vjepa2_ac_dense80_teacher": {"ckpt_sha256": "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b", "num_frames": 29625},
        "eval_matrix": eval_matrix,
        "pooled_by_domain_n192": pooled_dom,
        "grand_pooled_n576": grand_pooled,
        "stackcube_bg_swap_stress_all_3_arms_n24": {"n_per_arm": 12, "arms": bg_arms, "vs_clean_n24_by_arm": bg_vs_cl},
        "stride1_aligned_ablation_stackcube_clean_id": {"best_arm": arms[2], "by_mode": abl_modes},
        "anti_bg_override_fork_audit_4task": {"macro_4task_avg": macro_bg},
    }


def test_13_pooled_4task_summaries_and_manifest_sha256() -> None:
    env = _import_torch_suite()
    p9m = env["p9m"]
    syn = _make_synthetic_phase9a_report()
    pooled_dom, grand = p9m.compute_4task_pooled_summaries_p9a(syn["eval_matrix"], p9m.ARM_ORDER_P9A)
    assert len(pooled_dom) == 3
    for dom in env["EVAL_DOMAINS"]:
        assert len(pooled_dom[dom]["paired_stats_n192"]) == 3
        first_pair = next(iter(pooled_dom[dom]["paired_stats_n192"].values()))
        assert "funnel_stage_stats" in first_pair and "solved" in first_pair["funnel_stage_stats"]
    assert len(grand["paired_stats_n576"]) == 3

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        f1 = td_p / "a.json"
        f2 = td_p / "b.bin"
        f1.write_text('{"ok": true}', encoding="utf-8")
        f2.write_bytes(b"phase9a-test-bytes")
        mp = p9m.write_phase9a_manifest(td_p, [f1, f2])
        mdoc = json.loads(mp.read_text(encoding="utf-8"))
        assert mdoc["phase"] == "9A" and "a.json" in mdoc["files"] and "b.bin" in mdoc["files"]
        assert len(mdoc["files"]["a.json"]["sha256"]) == 64
    print("[PASS] test_13_pooled_4task_summaries_and_manifest_sha256")


def test_14_phase9a_make_preview_smoke_under_1mb_valid_png() -> None:
    syn = _make_synthetic_phase9a_report()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep_p = td_p / "phase9a_4task_vjepa2_report.json"
        out_png = td_p / "phase9a_preview.png"
        rep_p.write_text(json.dumps(syn, indent=2), encoding="utf-8")
        meta = p9prev.generate_phase9a_preview(rep_p, out_png)
        assert out_png.is_file()
        raw = out_png.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header!"
        kb = len(raw) / 1024.0
        assert 20.0 < kb < 1024.0, f"Unexpected preview PNG size: {kb:.1f} KB"
        assert abs(meta["size_kb"] - kb) < 0.2
    print(f"[PASS] test_14_phase9a_make_preview_smoke_under_1mb_valid_png ({kb:.1f} KB)")


def test_15_colab_runner_and_launcher_security_and_hc1_audit() -> None:
    # 15a. HC-1 >= 75 GiB fail-fast gate
    for bad_gpu in (
        {"gpu_available": False, "gpu_name": None, "gpu_tier": "CPU", "vram_bytes": 0, "vram_gib": 0.0, "meets_hc1_75gib": False},
        {"gpu_available": True, "gpu_name": "Tesla T4", "gpu_tier": "T4", "vram_bytes": 15 * 1024**3, "vram_gib": 15.0, "meets_hc1_75gib": False},
        {"gpu_available": True, "gpu_name": "NVIDIA L4", "gpu_tier": "L4", "vram_bytes": 22 * 1024**3, "vram_gib": 22.0, "meets_hc1_75gib": False},
        {"gpu_available": True, "gpu_name": "NVIDIA A100-SXM4-40GB", "gpu_tier": "A100_40GB", "vram_bytes": 40 * 1024**3, "vram_gib": 40.0, "meets_hc1_75gib": False},
        {"gpu_available": True, "gpu_name": "Spoofed", "gpu_tier": "A100_80GB", "vram_bytes": 40 * 1024**3, "vram_gib": 40.0, "meets_hc1_75gib": True},
    ):
        failed = False
        try:
            p9r.assert_hc1_vram_75gib(bad_gpu)
        except RuntimeError:
            failed = True
        assert failed, f"HC-1 gate failed to reject {bad_gpu}!"

    for good_gpu in (
        {"gpu_available": True, "gpu_name": "NVIDIA A100-SXM4-80GB", "gpu_tier": "A100_80GB", "vram_bytes": int(79.2 * 1024**3), "vram_gib": 79.2, "meets_hc1_75gib": True},
        {"gpu_available": True, "gpu_name": "NVIDIA H100 80GB", "gpu_tier": "H100_80GB", "vram_bytes": int(79.6 * 1024**3), "vram_gib": 79.6, "meets_hc1_75gib": True},
    ):
        p9r.assert_hc1_vram_75gib(good_gpu)

    # 15b. Runner source security audit: HC-1 before downloads/installs, >=135s backoff, zero rclone binary, unconditional shred!
    runner_src = (THIS_DIR / "phase9a_colab_runner.py").read_text(encoding="utf-8")
    main_src = inspect.getsource(p9r.main)
    assert main_src.index("assert_hc1_vram_75gib(gpu_info)") < main_src.index("setup_system_vulkan_and_egl(")
    assert main_src.index("assert_hc1_vram_75gib(gpu_info)") < main_src.index("restore_ms3_env_pack(")
    assert main_src.index("assert_hc1_vram_75gib(gpu_info)") < main_src.index("restore_weights_and_datasets(")
    assert str(p9r.RCLONE_REFRESH_CONF) == "/dev/shm/.rclone_refresh.json"
    assert sum(p9r.RATE_LIMIT_BACKOFF_SCHEDULE_S) >= 135.0
    assert "google.colab.drive" not in runner_src and "drive.mount" not in runner_src
    # Zero rclone binary invocation inside runner
    assert '["rclone"' not in runner_src and "'rclone'" not in runner_src and "rclone copy" not in runner_src
    # Unconditional shred_secret_file in finally: NOT gated on `if auto_unassign:`!
    shred_idx = main_src.index("for secret_p in (")
    assert "if auto_unassign:" not in main_src[max(0, shred_idx - 250) : shred_idx]
    assert len(p9r.CORE_4TASK_DATASETS) == 8

    # 15c. Phase9AGDriveClient blocks ALL forbidden Drive targets with zero HTTP requests!
    fake_requests = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"requests": fake_requests}):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_conf = td_p / "rclone.conf"
            fake_conf.write_text('[gdrive]\ntoken = {"access_token":"tok_p9a_test"}\n', encoding="utf-8")
            cli = p9r.Phase9AGDriveClient(conf_path=fake_conf)
            dummy = td_p / "x.bin"
            dummy.write_bytes(b"hello")
            for bad in ("Restricted_Tenant/a", "../Restricted_Tenant/b", "Embodied_AI_Cloud/../Private_Cloud/c", "OtherRoot/d"):
                for fn in (lambda b=bad: cli.download_file(b, td_p / "o.bin", 9e9), lambda b=bad: cli.upload_file(dummy, b, 9e9)):
                    raised = False
                    try:
                        fn()
                    except ValueError:
                        raised = True
                    assert raised, f"Drive target isolation failed for {bad}!"
            assert not fake_requests.Session.return_value.request.called

    # 15d. Launcher minimal access_token-only payload (strips refresh_token & client_secret!) + shred + up args
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        full_conf = td_p / "full_rclone.conf"
        full_conf.write_text(
            "[gdrive]\n"
            "type = drive\n"
            "client_id = SECRET_CID\n"
            "client_secret = SECRET_CSEC\n"
            'token = {"access_token":"tok_short_123","refresh_token":"SECRET_RT","expiry":"2099-01-01T00:00:00Z"}\n',
            encoding="utf-8",
        )
        payload = p9l.build_minimal_access_token_payload(full_conf)
        assert payload is not None and payload["access_token"] == "tok_short_123"
        assert "refresh_token" not in payload and "client_secret" not in payload
        min_ini = p9l.build_minimal_rclone_conf_text(full_conf)
        assert min_ini is not None and "tok_short_123" in min_ini
        for leak in ("SECRET_RT", "SECRET_CSEC", "SECRET_CID", "refresh_token", "client_secret"):
            assert leak not in min_ini, f"Secret '{leak}' leaked into minimal rclone conf!"

        sec_file = td_p / "sec.json"
        sec_file.write_text(min_ini, encoding="utf-8")
        assert p9r.shred_secret_file(sec_file) is True and not sec_file.exists()

        up_cmd = p9l.build_up_cmd(
            session="emb_p9a_a100", gpu="A100", fallback_gpu="H100",
            high_mem=True, allow_dual_tier=True, cu_budget=45.0, minimal_rclone_conf=td_p / "min.conf",
        )
        for tok in ("--gpu", "A100", "--fallback-gpu", "H100", "--high-mem", "--allow-dual-tier", "--cu-budget", "45.0", "--rclone-conf"):
            assert tok in up_cmd, f"Missing expected launcher flag '{tok}' in {up_cmd}"

    launch_src = (THIS_DIR / "phase9a_colab_launch.py").read_text(encoding="utf-8")
    assert "finally:" in launch_src and '"stop"' in launch_src and '"status"' in launch_src
    assert "/dev/shm/.rclone_refresh.json" in launch_src

    # 15e. Direct subprocess import of phase9a_colab_runner.py WITHOUT pre-seeding `bin/` on sys.path (REM-P9-3)
    import os
    import subprocess
    repo_root = THIS_DIR.parent.parent.resolve()
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    chk_out = subprocess.check_output(
        [
            sys.executable, "-c",
            f"import sys; sys.path.insert(0, {str(THIS_DIR)!r}); import phase9a_colab_runner as r; "
            f"assert str(r.WORKSPACE.resolve()) == {str(repo_root)!r}, f'bad WORKSPACE: {{r.WORKSPACE}}'; print('P9A_IMPORT_OK')",
        ],
        env=clean_env,
        text=True,
    )
    assert "P9A_IMPORT_OK" in chk_out
    print("[PASS] test_15_colab_runner_and_launcher_security_and_hc1_audit")


def test_16_memmap_streaming_and_bit_exact_chunked_photojitter() -> None:
    """Verify disk-backed fp16 memmap DINOv2 extraction is 100% bit-exact vs in-memory & trains identically."""
    env = _import_torch_suite()
    torch, p9m = env["torch"], env["p9m"]
    PROPRIO_DIM, FOUR_TASKS, TASK_TO_IDX = env["PROPRIO_DIM"], env["FOUR_TASKS"], env["TASK_TO_IDX"]
    set_all_seeds = env["set_all_seeds"]

    class _DetMockDino:
        token_dim = 16

        def __call__(self, x):
            return x

        def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
            # Deterministic pixel-dependent projection -> (B, 257, 16)
            B = x.shape[0]
            mean_val = x.float().mean(dim=(1, 2, 3), keepdim=True).view(B, 1, 1)
            idx = torch.arange(257 * 16, device=x.device, dtype=torch.float32).view(1, 257, 16) / 4096.0
            return (mean_val + idx).to(torch.float32)

    orig_enc = p9m.encode_images_dinov2_tokens

    def _mock_enc(dino_bb, imgs_u8, device, batch_size=64):
        B = len(imgs_u8)
        out = np.zeros((B, 257, dino_bb.token_dim), dtype=np.float16)
        for i in range(B):
            m = float(imgs_u8[i].mean()) / 255.0
            out[i] = np.float16(m)
        return out

    p9m.encode_images_dinov2_tokens = _mock_enc  # type: ignore[assignment]
    try:
        rng = np.random.default_rng(9016)
        px = rng.integers(0, 256, size=(12, 32, 32, 3), dtype=np.uint8)
        ep_s = np.array([0, 4, 8], dtype=np.int64)
        ep_l = np.array([4, 4, 4], dtype=np.int64)
        ref_pj = p9m.make_orthogonal_photojitter_copy_array(px, seed=9701, ep_starts=ep_s, ep_lengths=ep_l)
        ref_tok = _mock_enc(_DetMockDino(), ref_pj, torch.device("cpu"))[:, 1:, :]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mm_tok = p9m.extract_dinov2_patches_to_memmap(
                _DetMockDino(), px, torch.device("cpu"),
                batch_size=4, chunk_frames=5, cache_npy=td_p / "pj.npy",
                photojitter_seed=9701, ep_starts=ep_s, ep_lengths=ep_l,
            )
            assert isinstance(mm_tok, np.memmap)
            assert mm_tok.dtype == np.float16 and mm_tok.shape == (12, 256, 16)
            assert np.array_equal(np.asarray(mm_tok), ref_tok), "Chunked photojitter memmap drifted from reference!"

            # Also verify train_spatial_4task_flow_v9 trains cleanly with np.memmap banks (0 OOM streaming path)
            vj_mm = np.lib.format.open_memmap(str(td_p / "vj.npy"), mode="w+", dtype=np.float16, shape=(12, 80, 32))
            vj_mm[:] = rng.normal(scale=0.2, size=(12, 80, 32)).astype(np.float16)
            vj_mm.flush()
            vj_r = np.load(str(td_p / "vj.npy"), mmap_mode="r")

            props = rng.normal(scale=0.1, size=(12, PROPRIO_DIM)).astype(np.float32)
            goals = np.zeros((12, 3), dtype=np.float32)
            is_pick = np.zeros((12,), dtype=bool)
            acts = rng.uniform(-0.3, 0.3, size=(12, 8)).astype(np.float32)
            qpos = rng.normal(scale=0.1, size=(12, 9)).astype(np.float32)
            ep_tids = np.array([0, 1, 3], dtype=np.int64)
            tr_mask = np.array([True, True, False], dtype=bool)
            vm = np.ones((12, 2), dtype=np.float32)
            fdata = p9m.build_spatial_4task_dataset(
                [vm], props, goals, is_pick, acts, qpos, ep_s, ep_l, ep_tids, tr_mask, chunk_size=4,
            )
            set_all_seeds(9016)
            pol = p9m.SpatialCrossAttnFlowPolicyV9(
                token_dim=16, num_keypoints=4, num_motion_keypoints=2, d_model=32, num_heads=4, num_blocks=1,
                ffn_dim=64, embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=4, action_dim=8,
                use_cali_idm=True, use_vjepa2_distill=True, vjepa2_dim=32,
            )
            pol_inf, fm = p9m.train_spatial_4task_flow_v9(
                fdata, mm_tok, mm_tok, pol, epochs=1, batch_size=4, lr=1e-3, ode_steps=2, seed=9016,
                device=torch.device("cpu"), ckpt_path=td_p / "mm.safetensors", tag="mm_smoke",
                use_orthoreg=True, pj_base_patches_bank=mm_tok, pj_hand_patches_bank=mm_tok,
                vjepa2_dense80_bank=vj_r, lambda_invar=0.2, lambda_vjepa2=0.3,
            )
            assert fm["training_only_heads_stripped"] is True and pol_inf.inference_param_count() > 0
    finally:
        p9m.encode_images_dinov2_tokens = orig_enc  # type: ignore[assignment]
    print("[PASS] test_16_memmap_streaming_and_bit_exact_chunked_photojitter")


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9A CPU-only offline unit-test suite (16 tests)")
    ap.add_argument("--mac-no-torch", action="store_true", help="Run only pure-Python/NumPy/Matplotlib tests (14 & 15) on Mac without torch")
    args, _unknown = ap.parse_known_args()

    if args.mac_no_torch:
        test_14_phase9a_make_preview_smoke_under_1mb_valid_png()
        test_15_colab_runner_and_launcher_security_and_hc1_audit()
        print("[test_phase9a] MAC NO-TORCH SUBSET (tests 14-15) PASSED 100%!")
        return 0

    test_01_fast_decoder_precomputed_kv_sdpa_exact_equivalence_and_zero_nans()
    test_02_rk2_4step_ode_solver_second_order_exactness_and_sample_chunks()
    test_03_view_dropout_mask_zeroing_and_dropped_view_grad_isolation()
    test_04_training_only_key_stripping_and_100pct_inference_param_parity()
    test_05_rem_p4_3_bit_identical_init_and_checksum_across_all_3_arms()
    test_06_dense80_splitview_vjepa2_distill_loss_view_mask_and_has_next_isolation()
    test_07_zero_leakage_orthogonal_photometric_jitter_global_only()
    test_08_unsupervised_motion_gated_static_bg_token_perturbation()
    test_09_4task_causal_goal_contract_and_exact_1_1_1_1_task_balance()
    test_10_stride1_macro_step_delta_phi_alignment_replan2_vs_replan1()
    test_11_pure_model_timing_isolation_and_patch_inst_norm_illumination_invariance()
    test_12_end_to_end_cpu_train_smoke_cali_orthoreg_vjepa2_strip_and_strict_reload()
    test_13_pooled_4task_summaries_and_manifest_sha256()
    test_14_phase9a_make_preview_smoke_under_1mb_valid_png()
    test_15_colab_runner_and_launcher_security_and_hc1_audit()
    test_16_memmap_streaming_and_bit_exact_chunked_photojitter()
    print("[test_phase9a] ALL 16 PHASE 9A UNIT-TEST GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
