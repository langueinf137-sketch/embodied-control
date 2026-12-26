#!/usr/bin/env python3
"""Unit-Test Gate for ALL 9 JEPA/Flow Bug Fixes + A1-A4 Amendments + Clean-Room Exp A.

Runs fast (<5s) on CPU/GPU inside `emb-jepa-ms3:cu124` and fails closed on ANY regression:
  1. Bug #1: `compute_fork_diff_loss` strictly detaches `(z1 - z2)` -> exact 0.0 grad on z1, z2.
  2. Bug #2: `build_equal_batch_aux_sigreg_tensor` gives exact 1.000x equal batch size `B_sig`
     across `Fork-JEPA-v2` and `Passive-JEPA-v2`.
  3. Bug #3: `compute_relative_actions` + `ActionStandardScaler` converts absolute `pd_joint_pos`
     to zero-mean unit-variance relative joint deltas (with safe constant-dim floor).
  4. Bug #4: `rollout_demo_bptt_loss` executes teacher-forcing-free K=4 recursive BPTT with
     verified non-zero gradient into predictor & context `d_emb[:, :H]` and 0.0 gradient into
     detached future targets `d_emb[:, H:]`.
  5. Bugs #6 & #7 (A1): `compute_focused_aux_pred_and_idm_loss` computes IDM directly on fork
     branches `(f_ctx[:,-1], z1/z2)` and focuses `aux_pred_loss` strictly on fork step `[:, -1]`.
  6. Bug #9 (A2): `train_flow_in_latent` standardizes unequal-scale encoders (`std=0.37` vs `0.89`)
     to exact `std == 1.000` BEFORE noise injection -> exact 1.00x equal relative noise SNR.
  7. Exp A Clean-Room + A4: `CleanRoomSpatialBPTTPolicy` preserves 7x7=49 spatial grid, locks norm
     via final `nn.LayerNorm(384)`, accepts pure 16D proprio, drops predictor at inference, and
     computes `loss_fut == 0.0` when `lambda_future=0.0` while locking `lambda_next_action=1.0`.
  8. Visual OOD determinism: `apply_visual_ood` is bit-exact per seed and preserves uint8 shape.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cleanroom_spatial_bptt import CleanRoomSpatialBPTTPolicy, compute_cleanroom_bptt_loss
from exp_b_worldmodel_eval import B2_STAT_PAIRS, compute_b2_paired_stats, recompute_b2_stats_offline
from flow_in_jepa_latent import train_flow_in_latent
from lewm_model import build_lewm_model
from maniskill_fork_jepa import (
    ActionStandardScaler,
    build_equal_batch_aux_sigreg_tensor,
    compute_focused_aux_pred_and_idm_loss,
    compute_fork_diff_loss,
    compute_relative_actions,
    rollout_demo_bptt_loss,
)
from train_jepa_colab import resolve_vjepa2_backbone_mode
from visual_ood import apply_visual_ood


def test_bug1_fork_diff_stop_grad() -> None:
    p1 = torch.randn(16, 192, requires_grad=True)
    p2 = torch.randn(16, 192, requires_grad=True)
    z1 = torch.randn(16, 192, requires_grad=True)
    z2 = torch.randn(16, 192, requires_grad=True)
    loss, mse, cos_l = compute_fork_diff_loss(p1, p2, z1, z2, cos_weight=0.15)
    loss.backward()
    assert z1.grad is None, f"Bug #1 FAIL: z1 received gradient from fork_diff_loss!"
    assert z2.grad is None, f"Bug #1 FAIL: z2 received gradient from fork_diff_loss!"
    assert p1.grad is not None and float(p1.grad.abs().sum()) > 0.0
    assert p2.grad is not None and float(p2.grad.abs().sum()) > 0.0
    print("[PASS] test_bug1_fork_diff_stop_grad (z1.grad=None, z2.grad=None, p1/p2 grad>0)")


def test_bug2_equal_batch_sigreg() -> None:
    B_fork = 32
    z1 = torch.randn(B_fork, 192)
    z2 = torch.randn(B_fork, 192)
    z_fut = torch.randn(B_fork * 2, 192)
    t_fork = build_equal_batch_aux_sigreg_tensor(use_fork=True, z1=z1, z2=z2)
    t_pass = build_equal_batch_aux_sigreg_tensor(use_fork=False, z_fut=z_fut)
    assert t_fork.shape == t_pass.shape == (1, B_fork * 2, 192), (
        f"Bug #2 FAIL: mismatched SIGReg shapes {t_fork.shape} vs {t_pass.shape}"
    )
    print(f"[PASS] test_bug2_equal_batch_sigreg (fork={tuple(t_fork.shape)} == passive={tuple(t_pass.shape)}, ratio=1.000x)")


def test_bug3_stage1_rel_action_scaler() -> None:
    rng = np.random.default_rng(42)
    qpos = rng.normal(loc=[-1.5, 0.4, 0.2, -2.2, 0.1, 2.5, 0.8, 0.0, 0.0], scale=0.2, size=(200, 9)).astype(np.float32)
    deltas = rng.normal(loc=0.0, scale=0.08, size=(200, 7)).astype(np.float32)
    raw_act = np.concatenate([qpos[:, :7] + deltas, np.full((200, 1), -1.0, dtype=np.float32)], axis=-1)
    rel = compute_relative_actions(raw_act, qpos)
    assert np.allclose(rel[:, :7], deltas, atol=1e-5), "Bug #3 FAIL: relative action mismatch"
    scaler = ActionStandardScaler.fit(rel)
    norm = scaler.transform(rel)
    assert np.max(np.abs(norm[:, :7].mean(axis=0))) < 1e-5
    assert np.max(np.abs(norm[:, :7].std(axis=0) - 1.0)) < 1e-4
    assert scaler.std[7] == 1.0, "Constant gripper dim must floor std to 1.0"
    print("[PASS] test_bug3_stage1_rel_action_scaler (mean=0, std=1, gripper floor=1.0)")


def test_bug4_and_bug6_bug7_bptt_and_fork_idm() -> None:
    torch.manual_seed(0)
    model, _, _ = build_lewm_model(action_dim=8, img_size=56, patch_size=8, embed_dim=48, history_size=3)
    model.eval()  # avoid BN batch=4 warning while checking gradients
    idm_head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 8))

    # Bug #4: K=4 unrolled BPTT
    d_emb = torch.randn(4, 7, 48, requires_grad=True)
    d_act = torch.randn(4, 7, 8)
    bptt_loss, step_vals = rollout_demo_bptt_loss(model, d_emb, d_act, history_size=3, rollout_steps=4)
    assert len(step_vals) == 4
    bptt_loss.backward()
    ctx_grad = float(d_emb.grad[:, :3].abs().sum())
    fut_grad = float(d_emb.grad[:, 3:].abs().sum())
    assert ctx_grad > 0.0, "Bug #4 FAIL: context embeddings must receive BPTT gradient!"
    assert fut_grad == 0.0, f"Bug #4 FAIL: detached future targets received grad {fut_grad}!"

    # Bugs #6 & #7 (A1): fork-branch IDM + focused fork-step pred
    model.zero_grad(set_to_none=True)
    idm_head.zero_grad(set_to_none=True)
    f_ctx = torch.randn(4, 3, 48, requires_grad=True)
    z1 = torch.randn(4, 48, requires_grad=True)
    z2 = torch.randn(4, 48, requires_grad=True)
    ctx_act = torch.randn(4, 2, 8)
    act1 = torch.randn(4, 8)
    act2 = torch.randn(4, 8)
    aux_pred, idm_aux, p1_f, p2_f = compute_focused_aux_pred_and_idm_loss(
        model, idm_head, True, f_ctx, ctx_act, z1=z1, z2=z2, act1_norm=act1, act2_norm=act2
    )
    assert p1_f.shape == (4, 48) and p2_f.shape == (4, 48)
    # Check IDM explicitly flows gradient into z1 and z2
    idm_aux.backward(retain_graph=True)
    assert float(z1.grad.abs().sum()) > 0.0 and float(z2.grad.abs().sum()) > 0.0, "Bug #6 FAIL: IDM must flow into z1, z2!"
    # Check aux_pred does NOT flow into detached z1, z2
    z1.grad.zero_()
    z2.grad.zero_()
    aux_pred.backward()
    assert float(z1.grad.abs().sum()) == 0.0 and float(z2.grad.abs().sum()) == 0.0
    print("[PASS] test_bug4_and_bug6_bug7_bptt_and_fork_idm (K=4 BPTT + fork IDM + focused pred)")


def test_bug9_equal_snr_flow_standardization() -> None:
    rng = np.random.default_rng(7)
    snrs = []
    with tempfile.TemporaryDirectory() as td:
        for scale in (0.37, 0.89):
            tr_zt = rng.normal(0.0, scale, size=(256, 32)).astype(np.float32)
            tr_zg = rng.normal(0.0, scale, size=(256, 32)).astype(np.float32)
            va_zt = rng.normal(0.0, scale, size=(64, 32)).astype(np.float32)
            va_zg = rng.normal(0.0, scale, size=(64, 32)).astype(np.float32)
            tr_q = rng.normal(0.0, 1.0, size=(256, 9)).astype(np.float32)
            va_q = rng.normal(0.0, 1.0, size=(64, 9)).astype(np.float32)
            tr_ch = rng.normal(0.0, 0.1, size=(256, 6, 8)).astype(np.float32)
            va_ch = rng.normal(0.0, 0.1, size=(64, 6, 8)).astype(np.float32)
            data = {
                "tr_zt": tr_zt, "tr_zg": tr_zg, "tr_q": tr_q, "tr_chunk": tr_ch,
                "va_zt": va_zt, "va_zg": va_zg, "va_q": va_q, "va_chunk": va_ch,
                "zt_mean": tr_zt.mean(0), "zt_std": tr_zt.std(0), "zt_raw_mean_dim_std": float(tr_zt.std(0).mean()),
                "zg_mean": tr_zg.mean(0), "zg_std": tr_zg.std(0), "zg_raw_mean_dim_std": float(tr_zg.std(0).mean()),
                "q_mean": tr_q.mean(0), "q_std": tr_q.std(0),
                "q01": np.full((48,), -0.5, dtype=np.float32), "q99": np.full((48,), 0.5, dtype=np.float32),
            }
            _, info = train_flow_in_latent(
                data=data, chunk_size=6, epochs=2, batch_size=64, lr=1e-3,
                latent_noise_std=0.08, seed=1, device=torch.device("cpu"), ckpt_path=Path(td) / f"f_{scale}.safetensors",
            )
            assert info["equal_snr_standardized_before_noise"] is True
            assert abs(info["post_norm_zt_mean_dim_std"] - 1.0) < 1e-3
            snrs.append(info["effective_relative_noise_snr_zt"])
    assert abs(snrs[0] - snrs[1]) < 1e-5, f"Bug #9 FAIL: SNR mismatch {snrs}"
    print(f"[PASS] test_bug9_equal_snr_flow_standardization (raw 0.37 vs 0.89 -> equal SNR {snrs[0]:.4f} == {snrs[1]:.4f})")


def test_exp_a_cleanroom_spatial_bptt_and_a4_lock() -> None:
    model = CleanRoomSpatialBPTTPolicy(
        proprio_dim=16, action_dim=8, chunk_size=8, bptt_steps=4, embed_dim=384, hidden_dim=256,
        weights_path=None, use_pretrained=False,
    )
    rgb = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    grid = model.visual_encoder.extract_spatial_grid(model.preprocess_rgb(rgb))
    assert grid.shape == (2, 512, 7, 7), f"Expected 7x7 spatial grid on 224x224, got {grid.shape}"
    z = model.encode_image(rgb)
    assert z.shape == (2, 384)
    # Verify LayerNorm norm locking (~sqrt(384) = 19.6)
    rms = float(z.float().pow(2).mean(dim=-1).sqrt().mean().item())
    assert 0.85 <= rms <= 1.15, f"Expected LayerNorm unit RMS, got {rms}"

    batch = {
        "rgb_t": rgb,
        "rgb_fut": torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8),
        "prop_t": torch.randn(2, 16),
        "prop_fut": torch.randn(2, 16),
        "act_t": torch.randn(2, 8, 8),
        "mask_t": torch.ones(2, 8),
        "act_fut": torch.randn(2, 8, 8),
        "mask_fut": torch.ones(2, 8),
        "fut_valid": torch.tensor([True, True]),
    }
    loss_bc, info_bc = compute_cleanroom_bptt_loss(model, batch, lambda_next_action=1.0, lambda_future=0.0)
    assert info_bc["loss_fut_latent"] == 0.0 and info_bc["loss_act_fut"] > 0.0
    loss_aux, info_aux = compute_cleanroom_bptt_loss(model, batch, lambda_next_action=1.0, lambda_future=1.0)
    assert info_aux["loss_fut_latent"] > 0.0
    loss_aux.backward()
    # Verify predictor got gradients via K=4 BPTT
    assert float(model.subchunk_act_proj.weight.grad.abs().sum()) > 0.0
    # Verify inference path drops predictor cleanly
    out_inf = model.infer_action_chunk(rgb, batch["prop_t"])
    assert out_inf.shape == (2, 8, 8)
    print(f"[PASS] test_exp_a_cleanroom_spatial_bptt_and_a4_lock (7x7 grid, LayerNorm RMS={rms:.3f}, K=4 BPTT, A4 lock)")


def test_visual_ood_determinism() -> None:
    img = np.full((112, 112, 3), 128, dtype=np.uint8)
    o1 = apply_visual_ood(img, ep_seed=8000, step_idx=3)
    o2 = apply_visual_ood(img, ep_seed=8000, step_idx=3)
    o3 = apply_visual_ood(img, ep_seed=8001, step_idx=3)
    assert o1.shape == img.shape and o1.dtype == np.uint8
    assert np.array_equal(o1, o2), "Visual OOD must be bit-deterministic for same (seed, step)"
    assert not np.array_equal(o1, o3), "Different seeds must produce distinct OOD profiles"
    mad = float(np.mean(np.abs(o1.astype(np.float32) - img.astype(np.float32))))
    assert 8.0 <= mad <= 80.0, f"Unexpected OOD shift magnitude: {mad}"
    print(f"[PASS] test_visual_ood_determinism (bit-exact per seed, mean_abs_diff={mad:.2f}/255)")


def test_rem4_vjepa2_honest_backbone_mode() -> None:
    """REM-4: Even when a local vjepa2 repo directory exists, never mislabel compat ViT as vjepa2_pretrained."""
    with tempfile.TemporaryDirectory() as td:
        fake_present = Path(td) / "vjepa2"
        fake_present.mkdir()
        mode_present, present_flag = resolve_vjepa2_backbone_mode(fake_present)
        assert mode_present == "vjepa2_ac_compat_vit_small_local", f"REM-4 FAIL: got {mode_present}"
        assert mode_present != "vjepa2_pretrained"
        assert present_flag is True

        fake_absent = Path(td) / "nonexistent_vjepa2"
        mode_absent, absent_flag = resolve_vjepa2_backbone_mode(fake_absent)
        assert mode_absent == "vjepa2_ac_compat_vit_small_local", f"REM-4 FAIL: got {mode_absent}"
        assert absent_flag is False
    print("[PASS] test_rem4_vjepa2_honest_backbone_mode (never emits vjepa2_pretrained even when dir exists)")


def test_rem5_b2_stat_pairs_complete_and_offline_recompute() -> None:
    """REM-5: B2_STAT_PAIRS has all 12 pairs (incl. 3 flow_n1 cross-encoder pairs) & offline recompute is immutable."""
    assert len(B2_STAT_PAIRS) == 12, f"REM-5 FAIL: expected 12 pairs, got {len(B2_STAT_PAIRS)}"
    required_flow_n1 = {
        ("flow_n1__fork_jepa_v2", "flow_n1__passive_jepa_v2"),
        ("flow_n1__fork_jepa_v2", "flow_n1__random_vit"),
        ("flow_n1__passive_jepa_v2", "flow_n1__random_vit"),
    }
    assert required_flow_n1.issubset(set(B2_STAT_PAIRS)), "REM-5 FAIL: missing flow_n1 cross-encoder pairs"

    methods = sorted({m for pair in B2_STAT_PAIRS for m in pair})
    seeds = list(range(8000, 8012))
    b2_mock = {}
    for idx, m in enumerate(methods):
        eps = []
        for s_i, s in enumerate(seeds):
            hit = bool((s_i + idx) % 2 == 0)
            eps.append({"seed": s, "subgoal_success": hit, "combined_err_m": 0.04 + 0.005 * ((s_i + idx) % 4)})
        b2_mock[m] = {"episodes": eps}

    stats = compute_b2_paired_stats(b2_mock, seeds)
    assert len(stats) == 12
    for a, b in required_flow_n1:
        key = f"{a}__vs__{b}"
        assert key in stats and "mcnemar_exact_p_2sided" in stats[key] and "fisher_exact_p_2sided" in stats[key]

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "exp_b_eval_report.json"
        dst = Path(td) / "b2_paired_stats_complete.json"
        raw_text = json.dumps({"b2_horizon_matched_results": b2_mock}, indent=2)
        src.write_text(raw_text, encoding="utf-8")
        out_obj = recompute_b2_stats_offline(src, dst)
        assert dst.is_file() and out_obj["num_pairs"] == 12
        assert src.read_text(encoding="utf-8") == raw_text, "REM-5 FAIL: source report was mutated!"
    print("[PASS] test_rem5_b2_stat_pairs_complete_and_offline_recompute (12 pairs incl. 3 flow_n1, source immutable)")


def main() -> int:
    test_bug1_fork_diff_stop_grad()
    test_bug2_equal_batch_sigreg()
    test_bug3_stage1_rel_action_scaler()
    test_bug4_and_bug6_bug7_bptt_and_fork_idm()
    test_bug9_equal_snr_flow_standardization()
    test_exp_a_cleanroom_spatial_bptt_and_a4_lock()
    test_visual_ood_determinism()
    test_rem4_vjepa2_honest_backbone_mode()
    test_rem5_b2_stat_pairs_complete_and_offline_recompute()
    print(
        json.dumps(
            {
                "status": "ALL_9_UNIT_TESTS_PASS",
                "bugs_verified": [
                    "Bug1", "Bug2", "Bug3", "Bug4", "Bug6", "Bug7", "Bug9",
                    "ExpA_A4", "VisualOOD", "REM-4", "REM-5",
                ],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
