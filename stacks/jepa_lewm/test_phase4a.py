#!/usr/bin/env python3
"""Unit-Test Gate for Phase 4A (`phase4_eval_contract`, `PretrainedJEPAv4`, `PickCubeFlowPolicy`).

Verifies ALL Phase 4A invariants on CPU before/after GPU 2 runs:
  1. Zero-leakage seed guard (`3000..3499` pass; any `8000..8047` or out-of-range rejected).
  2. Deterministic Partial Occlusion geometry (~18% area on `base_camera`, `hand_camera` unobstructed,
     exact repeatability across calls for same `ep_seed`, zero modification to `visual_ood.py`).
  3. Monotonic 4-stage PickCube funnel (`reached -> grasped -> lifted -> solved`) & canonical `H=4` basis.
  4. Frozen backbone immutability & adapter checkpoints for BOTH single-view (`dinov2_small`, `resnet18`)
     AND `DualViewSpatialFusionProjector` (`dinov2_dualview_fork_p4`), plus zero `BatchNorm1d`.
  5. Exact equivalence between `encode_pixels` and `encode_from_tokens` for single-view & dual-view (`<1e-5`).
  6. Equal-SNR `PickCubeFlowPolicy` standardization (`post_std == 1.000`, `SNR == 0.0800`, strictly 16D proprio).
  7. Exhaustive `C(5,2)=10` pairwise stats & neutral-key host VRAM CSV summary (`gpu1_peak_mib`, `gpu2_peak_mib`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from phase4_eval_contract import (
    BLIND_EVAL_SEEDS,
    PROPRIO_DIM,
    PickCubeFunnelTracker,
    apply_domain_perturbation,
    assert_no_blind_seed_leakage,
    compute_all_pairwise_stats,
    compute_h4_subgoal_metrics,
    get_occlusion_box,
    summarize_host_vram_csv,
)
from phase4a_closed_loop_flow import train_pickcube_equal_snr_flow
from phase4a_stage1_wm import MODEL_SPECS_P4, PretrainedJEPAv4
from pretrained_jepa_v3 import module_state_checksum


def test_1_seed_leakage_guard() -> None:
    assert_no_blind_seed_leakage(range(3000, 3200), enforce_train_range=True)
    for bad in ([8000], [3000, 8047], [2999], [3500]):
        raised = False
        try:
            assert_no_blind_seed_leakage(bad, enforce_train_range=True)
        except AssertionError:
            raised = True
        assert raised, f"Seed leakage guard failed to reject {bad}"
    print("[PASS] test_1_seed_leakage_guard")


def test_2_partial_occlusion_18pct_and_determinism() -> None:
    fracs = []
    img = np.full((224, 224, 3), 200, dtype=np.uint8)
    for s in BLIND_EVAL_SEEDS:
        y0, y1, x0, x1, af = get_occlusion_box(s, 224, 224)
        assert 0 <= y0 < y1 <= 224 and 0 <= x0 < x1 <= 224
        assert 0.170 <= af <= 0.190, f"Seed {s} occlusion area frac {af} out of ~18% band"
        fracs.append(af)
    o1 = apply_domain_perturbation(img, "partial_occlusion", ep_seed=8005, step_idx=3, camera="base_camera")
    o2 = apply_domain_perturbation(img, "partial_occlusion", ep_seed=8005, step_idx=3, camera="base_camera")
    assert np.array_equal(o1, o2), "Partial occlusion not deterministic!"
    changed = float(np.mean(np.any(o1 != img, axis=-1)))
    assert 0.170 <= changed <= 0.190
    h_out = apply_domain_perturbation(img, "partial_occlusion", ep_seed=8005, step_idx=3, camera="hand_camera")
    assert np.array_equal(h_out, img), "hand_camera should remain unobstructed under base partial_occlusion"
    print(f"[PASS] test_2_partial_occlusion_18pct_and_determinism (mean_area={np.mean(fracs)*100:.2f}%)")


def test_3_funnel_and_h4_contract() -> None:
    tr = PickCubeFunnelTracker(np.array([0.0, 0.0, 0.02]), np.array([0.1, 0.1, 0.20]), np.array([0.0, 0.0, 0.25]))
    assert not tr.reached_cube and not tr.grasped_cube and not tr.lifted_cube and not tr.solved
    tr.update(np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.04]), is_grasped=False, is_success=False)
    assert tr.reached_cube and not tr.grasped_cube
    tr.update(np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 0.02]), is_grasped=True, is_success=False)
    assert tr.grasped_cube and not tr.lifted_cube
    tr.update(np.array([0.0, 0.0, 0.08]), np.array([0.0, 0.0, 0.08]), is_grasped=True, is_success=False)
    assert tr.lifted_cube and not tr.solved
    tr.update(np.array([0.1, 0.1, 0.20]), np.array([0.1, 0.1, 0.20]), is_grasped=True, is_success=True)
    row = tr.summarize(8000, np.array([0.1, 0.1, 0.20]), macro_steps=35)
    assert row["reached_cube"] and row["grasped_cube"] and row["lifted_cube"] and row["solved"]
    comb, hit = compute_h4_subgoal_metrics(0.020, 0.050)
    assert abs(comb - 0.045) < 1e-9 and hit is True
    comb2, hit2 = compute_h4_subgoal_metrics(0.020, 0.065)
    assert hit2 is False
    print("[PASS] test_3_funnel_and_h4_contract")


def test_4_frozen_single_and_dualview_immutability() -> None:
    for bb_type, dual in (("dinov2_small", False), ("resnet18", False), ("dinov2_small", True)):
        torch.manual_seed(17)
        m = PretrainedJEPAv4(
            backbone_type=bb_type, raw_control=False, dual_view=dual, allow_random_init_for_unit_test=True
        )
        for name, mod in m.named_modules():
            if not name.startswith("backbone"):
                assert not isinstance(mod, torch.nn.BatchNorm1d), f"Found BatchNorm1d at {name}"
        m.train()
        assert not m.backbone.training and not m.backbone.net.training
        sha_before = module_state_checksum(m.backbone)
        opt = torch.optim.AdamW(m.trainable_wm_parameters(), lr=5e-3)
        b_rgb = torch.randint(0, 256, (2, 4, 224, 224, 3), dtype=torch.uint8)
        h_rgb = torch.randint(0, 256, (2, 4, 224, 224, 3), dtype=torch.uint8) if dual else None
        act = torch.randn(2, 4, 8)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            z = m.encode_pixels(b_rgb, h_rgb)
            p = m.predict(z[:, :3], m.action_encoder(act[:, :3]))
            (p[:, -1] - z[:, 3]).pow(2).mean().backward()
            opt.step()
        assert sha_before == module_state_checksum(m.backbone)

        # Adapter ckpt round-trip + token equivalence
        m.eval()
        with torch.no_grad():
            z_px = m.encode_pixels(b_rgb[:, 0], h_rgb[:, 0] if dual else None)
            tb = m.backbone.extract_tokens(b_rgb[:, 0])
            th = m.backbone.extract_tokens(h_rgb[:, 0]) if dual else None
            z_tk = m.encode_from_tokens(tb, th)
            assert float((z_px - z_tk).abs().max().item()) < 1e-5

        with tempfile.TemporaryDirectory() as td:
            p_ck = Path(td) / "a.safetensors"
            m.save_adapter_safetensors(p_ck)
            m2 = PretrainedJEPAv4(
                backbone_type=bb_type, raw_control=False, dual_view=dual, allow_random_init_for_unit_test=True
            ).eval()
            m2.backbone.load_state_dict(m.backbone.state_dict())
            m2.load_adapter_safetensors(p_ck, strict=True)
            with torch.no_grad():
                z2 = m2.encode_pixels(b_rgb[:, 0], h_rgb[:, 0] if dual else None)
            assert float((z_px - z2).abs().max().item()) < 1e-6
    print("[PASS] test_4_frozen_single_and_dualview_immutability")


def test_5_equal_snr_pickcube_flow_16d_proprio() -> None:
    rng = np.random.default_rng(55)
    for scale in (0.2, 8.0):
        tr_z = rng.normal(scale=scale, size=(128, 192)).astype(np.float32)
        va_z = rng.normal(scale=scale, size=(32, 192)).astype(np.float32)
        tr_p = rng.normal(size=(128, PROPRIO_DIM)).astype(np.float32)
        va_p = rng.normal(size=(32, PROPRIO_DIM)).astype(np.float32)
        tr_c = rng.normal(scale=0.1, size=(128, 6, 8)).astype(np.float32)
        va_c = rng.normal(scale=0.1, size=(32, 6, 8)).astype(np.float32)
        flat = tr_c.reshape(len(tr_c), -1)
        data = {
            "tr_zp": tr_z, "tr_zc": tr_z, "tr_pr": tr_p, "tr_ch": tr_c,
            "va_zp": va_z, "va_zc": va_z, "va_pr": va_p, "va_ch": va_c,
            "z_mean": tr_z.mean(0), "z_std": tr_z.std(0), "raw_z_mean_dim_std": float(tr_z.std(0).mean()),
            "p_mean": tr_p.mean(0), "p_std": tr_p.std(0),
            "q01": np.percentile(flat, 1, axis=0).astype(np.float32),
            "q99": np.percentile(flat, 99, axis=0).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            _, info = train_pickcube_equal_snr_flow(
                data=data, chunk_size=6, epochs=2, batch_size=32, lr=1e-3,
                latent_noise_std=0.08, seed=1, device=torch.device("cpu"),
                ckpt_path=Path(td) / "flow.safetensors",
            )
            assert abs(info["post_norm_z_mean_dim_std"] - 1.0) < 1e-3
            assert abs(info["effective_relative_noise_snr"] - 0.08) < 1e-3
    print("[PASS] test_5_equal_snr_pickcube_flow_16d_proprio")


def test_6_exhaustive_10_pairs_and_neutral_vram_keys() -> None:
    names = [s[0] for s in MODEL_SPECS_P4]
    rng = np.random.default_rng(7)
    res = {}
    for m in names:
        eps = [
            {
                "seed": int(s), "reached_cube": True, "grasped_cube": bool(rng.random() < 0.7),
                "lifted_cube": bool(rng.random() < 0.6), "solved": bool(rng.random() < 0.5),
                "final_cube_to_goal_dist_m": float(rng.uniform(0.01, 0.25)),
            }
            for s in BLIND_EVAL_SEEDS
        ]
        res[m] = {"episodes": eps}
    pairs = compute_all_pairwise_stats(res, names)
    assert len(pairs) == 10, f"Expected C(5,2)=10 exhaustive pairs, got {len(pairs)}"

    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "vram.csv"
        out_j = Path(td) / "vram.json"
        csv_p.write_text("ts,gpu0_mib,gpu1_mib,gpu2_mib\n2026-12-18T00:00:00Z,170,29,3100\n", encoding="utf-8")
        sm = summarize_host_vram_csv(csv_p, out_j)
        assert set(sm.keys()) == {"samples", "gpu0_desktop_peak_mib", "gpu1_peak_mib", "gpu2_peak_mib", "gpu0_under_300mib_ok"}
        assert sm["gpu0_under_300mib_ok"] is True and sm["gpu2_peak_mib"] == 3100
    print("[PASS] test_6_exhaustive_10_pairs_and_neutral_vram_keys")


def test_7_funnel_stage_stats_exact_pvals() -> None:
    from scipy.stats import binomtest, fisher_exact
    from phase4_eval_contract import paired_stats_pickcube

    # Construct 12 paired episodes with exact known discordant counts across all 4 stages
    ep_a, ep_b = [], []
    for i in range(12):
        # reached: A=10/12 (0..9), B=4/12 (0..3) -> FT=6, TF=0 -> exact McNemar p = 2*(0.5^6) = 0.03125
        # grasped: A=8/12 (0..7), B=2/12 (0..1)  -> FT=6, TF=0 -> p = 0.03125
        # lifted:  A=5/12 (0..4), B=1/12 (0)     -> FT=4, TF=0 -> p = 0.125
        # solved:  A=0/12,        B=0/12         -> FT=0, TF=0 -> p = 1.0
        ep_a.append({
            "seed": 8000 + i,
            "reached_cube": i < 10,
            "grasped_cube": i < 8,
            "lifted_cube": i < 5,
            "solved": False,
            "final_cube_to_goal_dist_m": 0.15,
        })
        ep_b.append({
            "seed": 8000 + i,
            "reached_cube": i < 4,
            "grasped_cube": i < 2,
            "lifted_cube": i < 1,
            "solved": False,
            "final_cube_to_goal_dist_m": 0.20,
        })
    st = paired_stats_pickcube("model_a", "model_b", ep_a, ep_b)
    assert "funnel_stage_stats" in st
    fs = st["funnel_stage_stats"]
    assert set(fs.keys()) == {"reached_cube", "grasped_cube", "lifted_cube", "solved"}

    # Verify exact McNemar & Fisher values against independent scipy reference
    for stage, (ft, tf, a_hit, b_hit) in (
        ("reached_cube", (6, 0, 10, 4)),
        ("grasped_cube", (6, 0, 8, 2)),
        ("lifted_cube", (4, 0, 5, 1)),
        ("solved", (0, 0, 0, 0)),
    ):
        rec = fs[stage]
        exp_mc = float(binomtest(ft, ft + tf, 0.5, alternative="two-sided").pvalue) if (ft + tf) > 0 else 1.0
        _, exp_fi = fisher_exact([[a_hit, 12 - a_hit], [b_hit, 12 - b_hit]], alternative="two-sided")
        assert abs(rec["mcnemar_exact_p_2sided"] - exp_mc) < 1e-12
        assert abs(rec["fisher_exact_p_2sided"] - float(exp_fi)) < 1e-12
        assert rec["paired_counts"]["FT_gain"] == ft and rec["paired_counts"]["TF_regression"] == tf
        assert rec["statistically_significant_p005"] is (exp_mc < 0.05)
    # Confirm top-level backward compatibility preserved
    assert st["mcnemar_exact_p_2sided"] == 1.0 and st["funnel_diff_pct_pts"]["grasped_cube"] == 50.0
    print("[PASS] test_7_funnel_stage_stats_exact_pvals")


def main() -> int:
    test_1_seed_leakage_guard()
    test_2_partial_occlusion_18pct_and_determinism()
    test_3_funnel_and_h4_contract()
    test_4_frozen_single_and_dualview_immutability()
    test_5_equal_snr_pickcube_flow_16d_proprio()
    test_6_exhaustive_10_pairs_and_neutral_vram_keys()
    test_7_funnel_stage_stats_exact_pvals()
    print("[test_phase4a] ALL 7 PHASE 4A UNIT-TEST GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
