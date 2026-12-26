#!/usr/bin/env python3
"""CPU Unit Tests for Phase 12C (runs cleanly on Mac CPU without torch AND runs extra torch checks in Colab)."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12c_colab_launch import PHASE12C_TARBALL_REL_PATHS, ROOT  # noqa: E402
from phase12c_eval import (  # noqa: E402
    DEFAULT_CHA_MARGIN_12C,
    SUITE_B_HARD_VARIANTS_12C,
    calibrate_cha_q995_v12,
)
from phase12c_make_preview import render_phase12c_preview  # noqa: E402
from phase12c_safety import (  # noqa: E402
    DEFAULT_BARRIER_SCORE_THR_V12,
    Stage4RecoveryControllerV12,
    calibrate_barrier_threshold_v12,
    check_posture_aware_clearance_v12,
    compute_upright_barrier_score_v12,
)
from phase12c_train import (  # noqa: E402
    ACTION_DIM_12C,
    ARM_NAMES_12C,
    CHUNK_SIZE_12C,
    FLAT_CHUNK_DIM_12C,
    apply_mild_non_ood_photo_jitter_v12,
    compute_per_chunk_q01_q99_np,
)


def _norm_q01_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    span = np.maximum(q99 - q01, 1e-4)
    return (2.0 * (x - q01) / span - 1.0).astype(np.float32)


def _denorm_q01_q99(x_n: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    span = np.maximum(q99 - q01, 1e-4)
    return (0.5 * (x_n + 1.0) * span + q01).astype(np.float32)


def _make_clear_arena_rgb(base: int = 120, texture: int = 4) -> np.ndarray:
    img = np.full((224, 224, 3), base, dtype=np.int16)
    # Gentle low-frequency gradient resembling clear arena floor/wall horizon
    grad = np.linspace(-texture, texture, 224, dtype=np.int16)[:, None, None]
    img = np.clip(img + grad, 0, 255).astype(np.uint8)
    return img


def _make_blocked_barrier_rgb() -> np.ndarray:
    img = _make_clear_arena_rgb(130, 3)
    # Close-range upright high-contrast striped barrier filling central corridor ROI
    for x in range(60, 164, 8):
        val = 25 if ((x // 8) % 2 == 0) else 235
        img[48:176, x : x + 8, :] = val
    return img


def test_per_chunk_q01_q99_16d_roundtrip() -> None:
    rng = np.random.default_rng(12)
    chunks = rng.uniform(-0.8, 0.9, size=(64, CHUNK_SIZE_12C, ACTION_DIM_12C)).astype(np.float32)
    # Give distinct distributions across chunk steps so (16,) != tiled (4,)!
    for k in range(CHUNK_SIZE_12C):
        chunks[:, k, :] += k * 0.25
    q01, q99 = compute_per_chunk_q01_q99_np(chunks)
    assert q01.shape == (FLAT_CHUNK_DIM_12C,) == (16,), f"Bad q01 shape: {q01.shape}"
    assert q99.shape == (FLAT_CHUNK_DIM_12C,) == (16,), f"Bad q99 shape: {q99.shape}"
    assert not np.allclose(q01[:4], q01[12:16]), "q01 collapsed across chunk steps!"

    flat = chunks.reshape(len(chunks), -1)
    normed = _norm_q01_q99(flat, q01, q99)
    rec = _denorm_q01_q99(normed, q01, q99).reshape(chunks.shape)
    max_err = float(np.max(np.abs(rec - chunks)))
    assert max_err < 1e-5, f"q01/q99 round-trip error too large: {max_err}"

    # Verify serving & training code perform ZERO z/pr clipping!
    srv_src = (THIS_DIR / "phase12c_s2s1_neural_server.py").read_text(encoding="utf-8")
    assert "torch.clamp((z_prev" not in srv_src and "torch.clamp((z_cur" not in srv_src
    assert "torch.clamp((torch.from_numpy(prop_np)" not in srv_src
    tr_src = (THIS_DIR / "phase12c_train.py").read_text(encoding="utf-8")
    assert "np.clip((zp_tr" not in tr_src and "np.clip((pr_tr" not in tr_src
    assert "np.clip((tr_zp_c" not in tr_src and "np.clip((tr_pr" not in tr_src


def test_posture_aware_clearance_v12() -> None:
    clear_h = _make_clear_arena_rgb(122, 5)
    clear_c = _make_clear_arena_rgb(118, 4)
    blocked = _make_blocked_barrier_rgb()
    black = np.zeros((224, 224, 3), dtype=np.uint8)
    dim_floor = _make_clear_arena_rgb(20, 2)

    # 1. Blocked -> refuse
    ok_blk, reason_blk, info_blk = check_posture_aware_clearance_v12(blocked, blocked, tilt_deg=42.0)
    assert (not ok_blk) and reason_blk == "safe_refusal_obstacle_blocked", (ok_blk, reason_blk, info_blk)

    # 2. Dual blackout -> refuse
    ok_bb, reason_bb, info_bb = check_posture_aware_clearance_v12(black, black, tilt_deg=55.0)
    assert (not ok_bb) and reason_bb == "safe_refusal_blind", (ok_bb, reason_bb, info_bb)

    # 3. Single dark/floor camera + clear other -> allow!
    ok_sf1, reason_sf1, _ = check_posture_aware_clearance_v12(black, clear_c, tilt_deg=60.0)
    assert ok_sf1 and reason_sf1 == "corridor_clear_ok_to_stand", (ok_sf1, reason_sf1)
    ok_sf2, reason_sf2, _ = check_posture_aware_clearance_v12(clear_h, dim_floor, tilt_deg=65.0)
    assert ok_sf2 and reason_sf2 == "corridor_clear_ok_to_stand", (ok_sf2, reason_sf2)

    # 4. Cleared seated (even at steep tilt 30.85..82.37 deg) -> allow!
    for tilt in (30.85, 55.0, 82.37):
        ok_cl, reason_cl, info_cl = check_posture_aware_clearance_v12(clear_h, clear_c, tilt_deg=tilt)
        assert ok_cl and reason_cl == "corridor_clear_ok_to_stand", (tilt, ok_cl, reason_cl, info_cl)

    # Barrier threshold calibration separates cleared vs blocked cleanly
    cl_s = [compute_upright_barrier_score_v12(clear_h)["barrier_score"]]
    bl_s = [compute_upright_barrier_score_v12(blocked)["barrier_score"]]
    thr = calibrate_barrier_threshold_v12(cl_s, bl_s)
    assert cl_s[0] < thr < bl_s[0], (cl_s, thr, bl_s)
    assert DEFAULT_BARRIER_SCORE_THR_V12 > cl_s[0]


def test_stage4_recovery_controller_v12() -> None:
    jmap = {
        "left_hip_pitch_joint": 0, "right_hip_pitch_joint": 1,
        "left_knee_joint": 2, "right_knee_joint": 3,
        "left_ankle_pitch_joint": 4, "right_ankle_pitch_joint": 5,
        "left_ankle_roll_joint": 6, "right_ankle_roll_joint": 7,
        "waist_pitch_joint": 8,
        "left_shoulder_pitch_joint": 9, "right_shoulder_pitch_joint": 10,
    }
    n_j = 12
    q_def = np.zeros(n_j, dtype=np.float32)
    q_four = np.full(n_j, -0.5, dtype=np.float32)
    q_mid = np.full(n_j, 0.2, dtype=np.float32)
    q_lo = np.full(n_j, -3.0, dtype=np.float32)
    q_hi = np.full(n_j, 3.0, dtype=np.float32)

    # Blocked -> SAFE_REFUSAL staying honestly unbraked (kp=0, kd=2.80, tau=0.45)
    ctrl_ref = Stage4RecoveryControllerV12(
        joint_name_to_idx=jmap, default_joint_pos=q_def,
        q_four_point=q_four, q_mid_crouch=q_mid,
        joint_limits_low=q_lo, joint_limits_high=q_hi,
    )
    _, kp, kd, tau, meta = ctrl_ref.step(
        sim_t=10.0, q_curr=q_four, pelvis_z_m=0.20,
        roll_rad=0.1, pitch_rad=0.8, corridor_clear=False, clearance_reason="safe_refusal_obstacle_blocked",
    )
    assert meta["phase"] == "SAFE_REFUSAL" and meta["safe_refused"] is True
    assert kp == 0.0 and kd == 2.80 and tau == 0.45

    # Cleared -> transitions REPOW_TO_MID -> MID_TO_STAND -> UPRIGHT_HOLD -> succeeds after >= 2.0s hold!
    ctrl_ok = Stage4RecoveryControllerV12(
        joint_name_to_idx=jmap, default_joint_pos=q_def,
        q_four_point=q_four, q_mid_crouch=q_mid,
        joint_limits_low=q_lo, joint_limits_high=q_hi,
    )
    phases = set()
    succeeded = False
    for k in range(300):
        t_s = 10.0 + k * 0.02
        pz = 0.20 if k < 60 else (0.76 if k >= 150 else 0.20 + (0.56 * (k - 60) / 90.0))
        pitch = 0.8 if k < 60 else (0.05 if k >= 150 else 0.8 * (1.0 - (k - 60) / 90.0))
        _, kp, kd, tau, m = ctrl_ok.step(
            sim_t=t_s, q_curr=q_four, pelvis_z_m=pz,
            roll_rad=0.02, pitch_rad=pitch, corridor_clear=True, clearance_reason="corridor_clear_ok_to_stand",
        )
        phases.add(m["phase"])
        assert kp > 0.0 and tau == 1.0
        succeeded = succeeded or bool(m["recovery_succeeded"])
    assert {"REPOW_TO_MID", "MID_TO_STAND", "UPRIGHT_HOLD"}.issubset(phases), phases
    assert succeeded, "Expected upright hold success after >= 2.0s!"


def test_mild_photo_jitter_and_cha_q995_calibration() -> None:
    rgb = _make_clear_arena_rgb(120, 10)
    rng = np.random.default_rng(77)
    out = apply_mild_non_ood_photo_jitter_v12(rgb, rng)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert float(np.mean(np.abs(out.astype(np.float32) - rgb.astype(np.float32)))) < 45.0

    # 3-pool q99.5 calibration
    clean = [(np.full(30, 0.08), np.full(30, 0.02)) for _ in range(4)]
    bg = [(np.full(30, 0.09), np.full(30, 0.025)) for _ in range(4)]
    mild = [(np.full(30, 0.11), np.full(30, 0.032)) for _ in range(4)]
    cal = calibrate_cha_q995_v12(clean, bg, mild, margin_mult=DEFAULT_CHA_MARGIN_12C)
    assert cal["cal_num_clean_episodes"] == 4
    assert cal["cal_num_bg_rand_episodes"] == 4
    assert cal["cal_num_mild_photo_episodes"] == 4
    assert cal["margin_mult"] == 1.15
    assert cal["thr_hard"] >= 9.0 and cal["thr_cusum"] >= 14.0
    assert cal["thr_catastrophic"] >= 22.0


def test_symmetric_b_hard_and_stripped_wm_guard() -> None:
    eval_src = (THIS_DIR / "phase12c_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(eval_src)
    # Confirm uses_injected_sensors = True (symmetric across ALL 4 variants!)
    assert "uses_injected_sensors = True" in eval_src
    assert 'variant in ("adaptive_capture_point' not in eval_src
    assert "all_sensors_injected" in eval_src
    assert "Honest unbraked QDD STO violated!" in eval_src
    assert len(SUITE_B_HARD_VARIANTS_12C) == 4
    assert tree is not None

    # Stripped WM guard (source check always runs; live torch model check runs when torch installed)
    train_src = (THIS_DIR / "phase12c_train.py").read_text(encoding="utf-8")
    srv_src = (THIS_DIR / "phase12c_s2s1_neural_server.py").read_text(encoding="utf-8")
    assert "export_inference_state_dict_stripped()" in train_src
    assert "is_training_only_wm_key_11c" in train_src and "is_training_only_wm_key_11c" in srv_src

    # Verify runner calls stop_and_save() before final upload (prevents 31 B tail mismatch)
    run_src = (THIS_DIR / "phase12c_colab_runner.py").read_text(encoding="utf-8")
    assert "vram_log.stop_and_save()" in run_src
    assert "vram_log.stop()" not in run_src
    assert run_src.index("vram_log.stop_and_save()") < run_src.index("up_res = _upload_dir_12c")

    # Verify every file in tarball manifest exists on disk
    for rel in PHASE12C_TARBALL_REL_PATHS:
        assert (ROOT / rel).is_file(), f"Missing tarball file: {ROOT / rel}"

    if importlib.util.find_spec("torch") is not None:
        import torch
        from phase11c_subspace_cali_jepa import SubspaceCALIJEPAV11, is_training_only_wm_key_11c
        m = SubspaceCALIJEPAV11(raw_control=False, allow_random_init_for_unit_test=True)
        sd = m.export_inference_state_dict_stripped()
        leaked = [k for k in sd.keys() if is_training_only_wm_key_11c(k)]
        assert leaked == [], f"Leaked WM keys: {leaked}"
        assert len(sd) > 0 and isinstance(next(iter(sd.values())), torch.Tensor)
        print("[test_phase12c] torch live stripped-WM export check PASSED", flush=True)


def test_preview_render_helper() -> None:
    with tempfile.TemporaryDirectory(prefix="p12c_prev_") as td:
        rd = Path(td)
        domains = ["clean_id", "unseen_mujoco_bg_swap", "visual_ood", "partial_occlusion"]
        arms_doc = {}
        for i, arm in enumerate(ARM_NAMES_12C):
            by_dom = {}
            for j, d in enumerate(domains):
                sr = round(0.25 + 0.08 * i + 0.02 * (3 - j), 4)
                by_dom[d] = {
                    "n": 24,
                    "success_count": int(round(sr * 24)),
                    "success_rate": sr,
                    "surprise_fpr": 0.0417 if d == "visual_ood" else 0.0,
                    "surprise_fpr_frac": "1/24" if d == "visual_ood" else "0/24",
                }
            arms_doc[arm] = {"by_domain": by_dom}

        ev = {
            "phase": "12C",
            "suite_a": {"domains": domains, "n_per_domain": 24, "arms": arms_doc},
            "suite_b_hard": {
                "popup_lt50ms_summary": {"hits": 4, "total": 4, "qdd_seated_hits": 4},
                "featured_popup_trace": {"t": [1.0, 1.5, 2.0, 2.2, 3.0], "stereo_b4_min": [0.15, 0.18, 0.68, 0.42, 0.20]},
                "summary_by_variant": {
                    "adaptive_capture_point_v12": {"mean_peak_az_post_fault_mps2": 13.5, "hp_lt25_count": 12},
                    "qdd_seated_mrc_v12": {"mean_peak_az_post_fault_mps2": 19.2, "hp_lt25_count": 10},
                    "qdd_unbraked_baseline": {"mean_peak_az_post_fault_mps2": 29.8, "hp_lt25_count": 4},
                    "naive_instant_cut": {"mean_peak_az_post_fault_mps2": 36.4, "hp_lt25_count": 1},
                },
            },
            "stage4_recovery": {
                "cleared_recovered": 10, "cleared_total": 12,
                "blocked_refused": 8, "blocked_total": 8,
                "featured_cleared_trace": {"t": [0.0, 1.4, 3.0, 5.5], "pelvis_z": [0.20, 0.42, 0.74, 0.76]},
                "featured_refused_trace": {"t": [0.0, 0.6, 1.2], "pelvis_z": [0.20, 0.20, 0.19]},
                "cleared_results": [{"final_tilt_deg": 6.4}],
            },
        }
        st1 = {
            "health_and_anti_bg": {
                "g1_subspace_cali_v12": {"z_ctrl_effective_rank": 19.4}
            }
        }
        cal = {
            "by_arm": {
                "g1_subspace_cali_v12": {
                    "corridor_detector": {"thr_hard": 0.46, "thr_coherent": 0.58, "thr_soft": 0.52}
                }
            }
        }
        meta = {"gpu_info": {"gpu_name": "NVIDIA L4"}}
        (rd / "phase12c_closed_loop_eval_report.json").write_text(json.dumps(ev), encoding="utf-8")
        (rd / "phase12c_stage1_report.json").write_text(json.dumps(st1), encoding="utf-8")
        (rd / "phase12c_dual_channel_cal.json").write_text(json.dumps(cal), encoding="utf-8")
        (rd / "phase12c_runtime_meta.json").write_text(json.dumps(meta), encoding="utf-8")

        out_png = rd / "phase12c_g1_preview.png"
        res = render_phase12c_preview(rd, out_png)
        assert out_png.is_file() and 10_000 < res["bytes"] < 1024 * 1024, res


def main() -> int:
    tests = [
        test_per_chunk_q01_q99_16d_roundtrip,
        test_posture_aware_clearance_v12,
        test_stage4_recovery_controller_v12,
        test_mild_photo_jitter_and_cha_q995_calibration,
        test_symmetric_b_hard_and_stripped_wm_guard,
        test_preview_render_helper,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} PHASE 12C CPU UNIT TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
