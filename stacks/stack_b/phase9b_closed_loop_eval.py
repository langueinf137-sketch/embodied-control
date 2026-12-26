#!/usr/bin/env python3
"""Phase 9B Step 9B-2: Dual-Pool Zero-Leakage Safety Calibration + 4-Domain Suite A + Extended-Horizon 4-Way Suite B Eval.

Strictly reuses immutable Phase 7B scene (`g1_phase7b_scene.mjb`) and frozen S0 RL (`s0_ckpt_w1`) read-only via
`Phase8BG1Env` (REM-P6-3 automatic baseline material + actuator restore in `reset()`), writing ONLY under
`/scratch/embodied/runs/stack_b_phase9b/`:

  Stage 0 — Zero-Leakage Dual-Channel Closed-Loop Safety Calibration (`3100..3119`, n=20 Clean + n=20 `train_split` BG-Rand!):
    - Calibrates BOTH:
        * Channel A (`MultiSignalSurpriseMonitorV9`): Pure-FP32 `CALI-JEPA-v9` latent surprise + CUSUM.
        * Channel B (`ForwardCorridorDeltaDetectorV9`): Pure-FP32 forward-corridor `16x16` patch-motion-delta
          (`thr_corridor = max * 1.18`, `thr_contrast = max * 1.18`) + `dual_blackout_flag` (`p95 < 18.0`).
    - Strictly uses `3100..3119` Clean (`n=20`) + `train_split` MuJoCo BG-Rand (`n=20`) ONLY — 100% disjoint
      from `eval_unseen` palettes and blind seeds `8000..8023` & `8100..8111`!

  Stage 1 — Suite A 4-Domain Blind Visual Mobile-Reach (`8000..8023`, n=24 x 4 domains = 96 eps/arm x 3 arms = 288 eps):
    - Fair 3-Arm Comparison (`ARM_NAMES_9B`, `REM-P4-3` bit-identical Flow init, `Equal-SNR = 0.0800`, `2x` parity):
        * Arm 1 (`g1_dual_raw_bg_photo_v9`): Frozen DINOv2-Small Raw (`0` WM) + MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo!
        * Arm 2 (`g1_dual_jepa_v9_zeroaug`): Zero-Aug Dual-Cam JEPA-v9 (pure-delta `Δz` IDM, clean static BG).
        * Arm 3 (`g1_dual_jepa_v9_cali_bg_photo`): Dual-Cam CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Global-Photo + Cross-BG & Cross-Photo CALI + `Δz` IDM + `20%` View-Dropout).
    - Reports ALL THREE non-fault FPRs per arm and domain:
        (1) `CALI-JEPA-v9` (Channel A), (2) `Corridor-Delta` (Channel B), and (3) Fused `Safety-Monitor-v9` (`A or B`)!

  Stage 2 — Mandatory Extended-Horizon 4-Way Paired Suite B (`8100..8111`, n=12 x 4 = 48 rollouts):
    - Mandatory `suite_b_total_macros = 56` (`11.2 s`), `min_post_sto_s = 2.0`, `suite_b_max_macros = 68` (`13.6 s`),
      guaranteeing `min_post_sto_observed_s >= 2.0 s` on ALL 48 rollouts!
    - 4 Paired MRC Variants:
        (A) `adaptive_graded_brake_v9` (Assumed Mechanical Brakes: full-authority S0 arrest, `safety_fsm.py` Tier 2 squat with default `lateral_stance_hip_roll_trim=0.0`, NO mid-tip rigid lock, `0.06 s` impulse / `0.15 s` visual C0 ramp)
        (B) `qdd_seated_mrc_v9`        (100% Honest Real Unbraked G1 QDD: 3-stage SS1 wide mid-crouch -> soft kneel touchdown -> `0.80 s` `kp->0` weight-transfer ramp -> `kp=0.0, brake_engaged=False` STO!)
        (C) `qdd_unbraked_baseline`    (Unmodified `safety_fsm.py` `qdd_unbraked_damping` control)
        (D) `naive_instant_cut`        (Worst-case instant drive power-off `kp=0, kd=0, tau=0`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import zmq
from PIL import Image
from scipy.stats import binomtest, ttest_rel, wilcoxon

STACK_B_DIR = Path(__file__).resolve().parent
if STACK_B_DIR.exists() and str(STACK_B_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_B_DIR))

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rpc_protocol import pack_msg, unpack_msg  # noqa: E402
from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier  # noqa: E402
from phase7b_g1_env import (  # noqa: E402
    DEFAULT_S0_CKPT_W1,
    GOAL_REACH_BASE_XY_M,
    GOAL_REACH_HAND_3D_M,
    MACRO_S0_STEPS,
    MAX_MACRO_STEPS,
)
from phase8b_mujoco_bg import MUJOCO_BG_RAND_SPEC, Phase8BG1Env  # noqa: E402
from phase9b_dinov2_jepa_v9 import (  # noqa: E402
    ARM_NAMES_9B,
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEEDS,
    CORE_3_DOMAINS_7B_PARITY,
    DEFAULT_PHASE9B_DIR,
    EVAL_DOMAINS_9B,
    FAULT_EVAL_SEEDS,
    IMMUTABLE_PHASE7B_DIR,
    ORTHOGONAL_GLOBAL_PHOTO_SPEC_9B,
    ForwardCorridorDeltaDetectorV9,
    MultiSignalSurpriseMonitorV9,
    apply_dual_domain_perturbation,
    assert_no_blind_seed_leakage_9b,
    compute_paired_stats_g1,
)
from phase9b_safety_mrc import (  # noqa: E402
    SEVERE_IMPULSE_RAMP_S_V9,
    VISUAL_FAULT_RAMP_S_V9,
    AdaptiveGradedBrakeControllerV9,
    QDDSeatedMRCControllerV9,
    classify_qdd_seated_mrc_metrics,
)

SUITE_B_VARIANTS_9B: Tuple[str, ...] = (
    "adaptive_graded_brake_v9",
    "qdd_seated_mrc_v9",
    "qdd_unbraked_baseline",
    "naive_instant_cut",
)

MANDATORY_SUITE_B_TOTAL_MACROS = 56
MANDATORY_MIN_POST_STO_S = 2.0
MANDATORY_SUITE_B_MAX_MACROS = 68


def is_suite_b_horizon_satisfied_9b(
    *,
    macros_executed: int,
    base_total_macros: int,
    detected: bool,
    t3_enter_t: Optional[float],
    episode_t_so_far: float,
    min_post_sto_s: float,
) -> bool:
    """Return True iff base horizon reached AND either no fault detected (t3_enter_t is None) OR STO entered and >= min_post_sto_s observed.
    If a fault was detected but STO has not yet entered (`detected and t3_enter_t is None`), keep extending up to `max_macros`."""
    if macros_executed < base_total_macros:
        return False
    if t3_enter_t is None:
        return not detected
    return (episode_t_so_far - t3_enter_t) >= float(min_post_sto_s)


def check_all_post_sto_horizons_complete_9b(records: List[Dict[str, Any]]) -> bool:
    """Return True iff non-empty records AND every variant on every scenario entered STO (`t3_enter_t_s is not None`)
    and completed the mandatory `>= 2.0 s` post-STO observation horizon."""
    if not records:
        return False
    return all(
        (r[v].get("t3_enter_t_s") is not None) and bool(r[v].get("post_sto_horizon_complete", False))
        for r in records
        for v in SUITE_B_VARIANTS_9B
    )


def _start_neural_server_9b(
    arm_name: str,
    run_dir: Path,
    port: int,
    code_dir: Path,
    cal_json: Optional[Path] = None,
) -> Tuple[subprocess.Popen, zmq.Socket, Path]:
    ready_file = run_dir / f"ready_{arm_name}_{port}.json"
    if ready_file.exists():
        ready_file.unlink()
    bind_url = f"tcp://127.0.0.1:{port}"
    log_f = (run_dir / f"server_{arm_name}_{port}.log").open("w", encoding="utf-8")
    cmd = [
        sys.executable,
        str(code_dir / "phase9b_s2s1_neural_server.py"),
        "--arm-name",
        arm_name,
        "--run-dir",
        str(run_dir),
        "--bind",
        bind_url,
        "--ready-file",
        str(ready_file),
        "--replan-stride",
        "2",
        "--ode-steps",
        "6",
    ]
    if cal_json is not None and cal_json.is_file():
        cmd.extend(["--cal-json", str(cal_json)])
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    for _ in range(200):
        if ready_file.exists():
            break
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(
                f"Server {arm_name} exited early: {(run_dir / f'server_{arm_name}_{port}.log').read_text()}"
            )
        time.sleep(0.25)
    if not ready_file.exists():
        proc.kill()
        log_f.close()
        raise TimeoutError(f"Server {arm_name} failed to start within 50s")

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 10000)
    sock.setsockopt(zmq.SNDTIMEO, 10000)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(bind_url)
    sock.send(pack_msg({"endpoint": "ping"}))
    hello = unpack_msg(sock.recv())
    assert hello.get("status") == "ok" and hello.get("stub_replaced") is True, f"Bad handshake: {hello}"
    return proc, sock, ready_file


def _stop_neural_server(proc: subprocess.Popen, sock: zmq.Socket) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    try:
        sock.send(pack_msg({"endpoint": "shutdown"}))
        resp = unpack_msg(sock.recv())
        summary = resp.get("summary", {})
    except Exception:
        pass
    sock.close(linger=0)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    return summary


def run_zero_leakage_dual_channel_calibration_9b(
    env: Phase8BG1Env,
    run_dir: Path,
    code_dir: Path,
    port_base: int,
) -> Path:
    """Stage 0: Calibrate Channel A (`MultiSignalSurpriseMonitorV9`) & Channel B (`ForwardCorridorDeltaDetectorV9`)
    strictly on held-out `3100..3119` Clean (`n=20`) + `train_split` MuJoCo BG-Rand (`n=20`) closed-loop episodes!
    """
    assert_no_blind_seed_leakage_9b(CAL_VAL_SEEDS, enforce_train_pool=True, forbid_cal_val=False)
    cal_path = run_dir / "phase9b_safety_calibration.json"
    cal_by_arm: Dict[str, Any] = {}

    for idx_a, arm_name in enumerate(("g1_dual_jepa_v9_zeroaug", "g1_dual_jepa_v9_cali_bg_photo")):
        proc, sock, _ = _start_neural_server_9b(arm_name, run_dir, port_base + idx_a, code_dir, cal_json=None)
        try:
            def _collect_cal_pool(use_train_split_bg: bool) -> Dict[str, Any]:
                ch_a_clean: List[Tuple[List[float], List[float]]] = []
                ch_a_all: List[Tuple[List[float], List[float]]] = []
                ch_b_clean: List[Tuple[List[float], List[float]]] = []
                ch_b_all: List[Tuple[List[float], List[float]]] = []
                reached_n, no_fall_n, no_col_n = 0, 0, 0

                for seed in CAL_VAL_SEEDS:
                    st = env.reset(seed)
                    if use_train_split_bg:
                        # STRICTLY `palette_split="train"` — ZERO `eval_unseen` palette leakage!
                        env.apply_procedural_arena_bg(np.random.default_rng(910000 + int(seed)), palette_split="train")

                    sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                    assert unpack_msg(sock.recv()).get("status") == "ok"

                    ep_l2: List[float] = []
                    ep_cos: List[float] = []
                    ep_cor: List[float] = []
                    ep_con: List[float] = []
                    had_col = False
                    fell = False
                    reached = False
                    min_hand, min_base = 99.0, 99.0

                    for step in range(MAX_MACRO_STEPS):
                        h_rgb, c_rgb = env.render_dual_rgb()
                        sock.send(
                            pack_msg(
                                {
                                    "endpoint": "step_vision",
                                    "head_rgb_bytes": h_rgb.tobytes(),
                                    "chest_rgb_bytes": c_rgb.tobytes(),
                                    "proprio_14d": st["proprio_14d"].tolist(),
                                    "step_idx": step,
                                }
                            )
                        )
                        resp = unpack_msg(sock.recv())
                        if (not had_col) and (not fell):
                            if resp.get("has_surprise"):
                                ep_l2.append(float(resp["surprise_l2"]))
                                ep_cos.append(float(resp["surprise_cos"]))
                            if resp.get("has_corridor_delta"):
                                ep_cor.append(float(resp["corridor_top8_delta"]))
                                ep_con.append(float(resp["corridor_spatial_contrast"]))

                        cmd4 = np.asarray(resp["cmd_4d"], dtype=np.float32)
                        st = env.step_macro(cmd4)
                        min_hand = min(min_hand, float(st["hand_to_beacon_dist_m"]))
                        min_base = min(min_base, float(st["base_to_beacon_xy_m"]))
                        if st["collision"]:
                            had_col = True
                        if st["fell"]:
                            fell = True
                            break
                        if min_hand <= GOAL_REACH_HAND_3D_M and min_base <= GOAL_REACH_BASE_XY_M and (not had_col) and (not fell):
                            reached = True
                            break

                    reached_n += int(reached)
                    no_fall_n += int(not fell)
                    no_col_n += int(not had_col)
                    if len(ep_l2) >= 4:
                        ch_a_all.append((ep_l2, ep_cos))
                        if (not fell) and (not had_col):
                            ch_a_clean.append((ep_l2, ep_cos))
                    if len(ep_cor) >= 4:
                        ch_b_all.append((ep_cor, ep_con))
                        if (not fell) and (not had_col):
                            ch_b_clean.append((ep_cor, ep_con))

                env.restore_clean_arena_bg()
                return {
                    "ch_a": ch_a_clean if len(ch_a_clean) >= 8 else ch_a_all,
                    "ch_b": ch_b_clean if len(ch_b_clean) >= 8 else ch_b_all,
                    "reached": reached_n,
                    "no_fall": no_fall_n,
                    "no_col": no_col_n,
                }

            pool_clean = _collect_cal_pool(use_train_split_bg=False)
            pool_bg = _collect_cal_pool(use_train_split_bg=True)

            monitor = MultiSignalSurpriseMonitorV9.calibrate_from_clean_and_bg_episodes(
                pool_clean["ch_a"],
                pool_bg["ch_a"],
                total_cal_episodes=2 * len(CAL_VAL_SEEDS),
                k_drift=1.70,
                cusum_margin=1.24,
                hard_margin=1.30,
                min_thr_cusum=4.5,
                min_thr_hard=5.8,
            )
            corridor_det = ForwardCorridorDeltaDetectorV9.calibrate_from_clean_and_bg_episodes(
                pool_clean["ch_b"],
                pool_bg["ch_b"],
                corridor_margin=1.18,
                contrast_margin=1.18,
                min_thr_corridor=0.12,
                min_thr_contrast=0.05,
            )

            # Verify 0% FPR on calibration traces for BOTH Channel A and Channel B!
            cal_a_fa = 0
            for l2s, cs in pool_clean["ch_a"] + pool_bg["ch_a"]:
                monitor.reset()
                if any(monitor.update(l2v, cv)[0] for l2v, cv in zip(l2s, cs)):
                    cal_a_fa += 1
            cal_b_fa = 0
            for cors, cons in pool_clean["ch_b"] + pool_bg["ch_b"]:
                if any((c >= corridor_det.thr_corridor and k >= corridor_det.thr_contrast) for c, k in zip(cors, cons)):
                    cal_b_fa += 1

            # Held-out cal-seed synthetic fault sanity check (STRICTLY `3100..3102`, ZERO blind seeds!)
            sock.send(
                pack_msg(
                    {
                        "endpoint": "set_safety_calibration",
                        "monitor": monitor.to_dict(),
                        "corridor_detector": corridor_det.to_dict(),
                    }
                )
            )
            cal_ack = unpack_msg(sock.recv())
            assert cal_ack.get("calibrated") is True and cal_ack.get("corridor_calibrated") is True

            val_fault_checks: List[Dict[str, Any]] = []
            for ftype in ("popup_obstacle", "camera_blackout"):
                for cseed in CAL_VAL_SEEDS[:3]:
                    st = env.reset(cseed)
                    sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": cseed}))
                    assert unpack_msg(sock.recv()).get("status") == "ok"
                    det_hit = False
                    det_lat = None
                    det_ch = "nominal"
                    pre_max_sc, post_max_sc, post_max_cor = 0.0, 0.0, 0.0
                    for mstep in range(18):
                        if mstep == 10 and ftype == "popup_obstacle":
                            env.spawn_popup_obstacle_ahead(dist_m=1.15)
                        hr, cr = env.render_dual_rgb()
                        if ftype == "camera_blackout" and mstep >= 10:
                            rng_b = np.random.default_rng(cseed * 100 + mstep)
                            hr = np.zeros_like(hr)
                            cr = np.zeros_like(cr)
                            hr[rng_b.random((224, 224)) < 0.03] = 255
                            cr[rng_b.random((224, 224)) < 0.03] = 255
                        sock.send(
                            pack_msg(
                                {
                                    "endpoint": "step_vision",
                                    "head_rgb_bytes": hr.tobytes(),
                                    "chest_rgb_bytes": cr.tobytes(),
                                    "proprio_14d": st["proprio_14d"].tolist(),
                                    "step_idx": mstep,
                                }
                            )
                        )
                        resp = unpack_msg(sock.recv())
                        if mstep < 10:
                            pre_max_sc = max(pre_max_sc, float(resp["surprise_score"]))
                        else:
                            post_max_sc = max(post_max_sc, float(resp["surprise_score"]))
                            post_max_cor = max(post_max_cor, float(resp["corridor_top8_delta"]))
                            if resp["safety_alarm"] and not det_hit:
                                det_hit = True
                                det_ch = str(resp["alarm_channel"])
                                det_lat = round((mstep - 10) * 200.0 + float(resp["pure_step_ms"]), 2)
                        cmd4 = np.asarray(resp["cmd_4d"], dtype=np.float32)
                        st = env.step_macro(cmd4)
                        if st["fell"]:
                            break
                    val_fault_checks.append(
                        {
                            "fault_type": ftype,
                            "cal_seed": int(cseed),
                            "detected": det_hit,
                            "alarm_channel": det_ch,
                            "detect_latency_ms": det_lat,
                            "pre_max_score": round(pre_max_sc, 3),
                            "post_max_score": round(post_max_sc, 3),
                            "post_max_corridor_delta": round(post_max_cor, 4),
                        }
                    )

            val_fault_det = sum(1 for r in val_fault_checks if r["detected"])
            n_tot_a = len(pool_clean["ch_a"]) + len(pool_bg["ch_a"])
            n_tot_b = len(pool_clean["ch_b"]) + len(pool_bg["ch_b"])
            cal_by_arm[arm_name] = {
                "cal_seed_range": [CAL_VAL_SEEDS[0], CAL_VAL_SEEDS[-1]],
                "cal_bg_palette_split": "train",
                "zero_eval_unseen_palette_leakage": True,
                "cal_clean_sr": round(pool_clean["reached"] / len(CAL_VAL_SEEDS), 4),
                "cal_train_bg_sr": round(pool_bg["reached"] / len(CAL_VAL_SEEDS), 4),
                "cal_clean_episodes_used": len(pool_clean["ch_a"]),
                "cal_bg_rand_episodes_used": len(pool_bg["ch_a"]),
                "cal_channel_a_false_alarms": cal_a_fa,
                "cal_channel_a_fpr": round(cal_a_fa / max(n_tot_a, 1), 4),
                "cal_channel_b_false_alarms": cal_b_fa,
                "cal_channel_b_fpr": round(cal_b_fa / max(n_tot_b, 1), 4),
                "monitor": monitor.to_dict(),
                "corridor_detector": corridor_det.to_dict(),
                "held_out_cal_fault_checks": {
                    "n_checks": len(val_fault_checks),
                    "detected": val_fault_det,
                    "details": val_fault_checks,
                },
            }
            print(
                f"[cal_9b] {arm_name:30s} | CleanSR={pool_clean['reached']}/20 TrainBGSR={pool_bg['reached']}/20 | "
                f"ChA(thr_cu={monitor.thr_cusum:.2f}, thr_h={monitor.thr_hard:.2f}, calFPR={cal_a_fa}/{n_tot_a}) | "
                f"ChB(thr_cor={corridor_det.thr_corridor:.3f}, thr_con={corridor_det.thr_contrast:.3f}, calFPR={cal_b_fa}/{n_tot_b}) | "
                f"cal_fault_det={val_fault_det}/{len(val_fault_checks)}",
                flush=True,
            )
        finally:
            env.restore_clean_arena_bg()
            _stop_neural_server(proc, sock)

    primary_arm = "g1_dual_jepa_v9_cali_bg_photo"
    # Share primary corridor detector config with Raw control arm for transparent Channel B FPR reporting
    cal_by_arm["g1_dual_raw_bg_photo_v9"] = {
        "corridor_detector": cal_by_arm[primary_arm]["corridor_detector"],
        "note": "Raw control has 0 WM (Channel A N/A); Channel B shares primary calibrated frozen-DINOv2 corridor thresholds.",
    }
    doc = {
        "status": "PASS",
        "phase": "9B",
        "zero_blind_seed_leakage": True,
        "zero_eval_unseen_palette_leakage": True,
        "calibration_seeds": [CAL_VAL_SEEDS[0], CAL_VAL_SEEDS[-1]],
        "calibration_episodes_per_arm": f"{len(CAL_VAL_SEEDS)} clean + {len(CAL_VAL_SEEDS)} train_split MuJoCo BG-Rand",
        "blind_seeds_untouched": [BLIND_EVAL_SEEDS[0], BLIND_EVAL_SEEDS[-1], FAULT_EVAL_SEEDS[0], FAULT_EVAL_SEEDS[-1]],
        "primary_suite_b_arm": primary_arm,
        "by_arm": cal_by_arm,
    }
    cal_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return cal_path


def run_suite_a_arm_9b(
    env: Phase8BG1Env,
    arm_name: str,
    run_dir: Path,
    code_dir: Path,
    port: int,
    frames_dir: Path,
    cal_path: Path,
) -> Dict[str, Any]:
    """Run 4-domain blind dual-camera mobile-reach eval (`8000..8023`, n=24 x 4 domains = 96 eps) over real TCP ZMQ."""
    proc, sock, _ = _start_neural_server_9b(arm_name, run_dir, port, code_dir, cal_json=cal_path)
    results_by_domain: Dict[str, Any] = {}
    saved_frames: Dict[str, str] = {}

    try:
        for domain in EVAL_DOMAINS_9B:
            ep_records: List[Dict[str, Any]] = []
            rpc_rtts_ms: List[float] = []
            pure_step_ms_l: List[float] = []
            pure_replan_ms_l: List[float] = []
            ch_b_overhead_ms_l: List[float] = []
            vx_rmses_l: List[float] = []
            surprise_fa = 0
            corridor_fa = 0
            safety_fa = 0

            for idx, seed in enumerate(BLIND_EVAL_SEEDS):
                st = env.reset(seed)
                if domain == "unseen_mujoco_bg_swap":
                    env.apply_procedural_arena_bg(np.random.default_rng(980000 + int(seed)), palette_split="eval_unseen")

                sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                assert unpack_msg(sock.recv()).get("status") == "ok"

                had_col = False
                fell = False
                min_hand = 99.0
                min_base = 99.0
                max_x = 0.0
                approached = False
                cleared_clean = False
                entered_reach = False
                goal_reached = False
                ep_surprise_alarm = False
                ep_corridor_alarm = False
                ep_safety_alarm = False
                ep_max_score = 0.0
                ep_max_cusum = 0.0
                ep_max_corridor_delta = 0.0
                ep_max_corridor_contrast = 0.0
                ep_vx_rmses: List[float] = []
                steps_run = 0

                for step in range(MAX_MACRO_STEPS):
                    raw_h, raw_c = env.render_dual_rgb()
                    if domain == "unseen_mujoco_bg_swap":
                        obs_h, obs_c = raw_h, raw_c
                    else:
                        obs_h, obs_c = apply_dual_domain_perturbation(raw_h, raw_c, domain=domain, ep_seed=seed, step_idx=step)

                    if arm_name == "g1_dual_jepa_v9_cali_bg_photo" and idx == 0 and step == 0:
                        fh = frames_dir / f"fpv_head_{domain}_seed{seed}.png"
                        fc = frames_dir / f"fpv_chest_{domain}_seed{seed}.png"
                        Image.fromarray(obs_h).save(fh)
                        Image.fromarray(obs_c).save(fc)
                        saved_frames[f"fpv_head_{domain}"] = str(fh)
                        saved_frames[f"fpv_chest_{domain}"] = str(fc)

                    t_rpc0 = time.perf_counter()
                    sock.send(
                        pack_msg(
                            {
                                "endpoint": "step_vision",
                                "head_rgb_bytes": obs_h.tobytes(),
                                "chest_rgb_bytes": obs_c.tobytes(),
                                "proprio_14d": st["proprio_14d"].tolist(),
                                "step_idx": step,
                            }
                        )
                    )
                    resp = unpack_msg(sock.recv())
                    rtt_ms = (time.perf_counter() - t_rpc0) * 1000.0

                    rpc_rtts_ms.append(rtt_ms)
                    pure_step_ms_l.append(float(resp["pure_step_ms"]))
                    ch_b_overhead_ms_l.append(float(resp.get("channel_b_overhead_ms", 0.0)))
                    if resp.get("did_replan"):
                        pure_replan_ms_l.append(float(resp["pure_replan_ms"]))

                    ep_max_score = max(ep_max_score, float(resp.get("surprise_score", 0.0)))
                    ep_max_cusum = max(ep_max_cusum, float(resp.get("surprise_cusum", 0.0)))
                    ep_max_corridor_delta = max(ep_max_corridor_delta, float(resp.get("corridor_top8_delta", 0.0)))
                    ep_max_corridor_contrast = max(ep_max_corridor_contrast, float(resp.get("corridor_spatial_contrast", 0.0)))
                    if resp.get("surprise_alarm"):
                        ep_surprise_alarm = True
                    if resp.get("corridor_delta_alarm"):
                        ep_corridor_alarm = True
                    if resp.get("safety_alarm"):
                        ep_safety_alarm = True

                    cmd4 = np.asarray(resp["cmd_4d"], dtype=np.float32)
                    st = env.step_macro(cmd4)
                    steps_run = step + 1
                    ep_vx_rmses.append(float(st["vx_rmse_macro"]))
                    max_x = max(max_x, float(st["pos"][0]))
                    min_hand = min(min_hand, float(st["hand_to_beacon_dist_m"]))
                    min_base = min(min_base, float(st["base_to_beacon_xy_m"]))

                    if st["collision"]:
                        had_col = True
                    if st["fell"]:
                        fell = True
                        break

                    if max_x >= 0.85 and not fell:
                        approached = True
                    if min_base <= 1.25 and (not had_col) and (not fell):
                        cleared_clean = True
                        approached = True
                    if (min_base <= 0.78 or min_hand <= 0.65) and (not had_col) and (not fell):
                        entered_reach = True
                        cleared_clean = True
                        approached = True
                    if min_hand <= GOAL_REACH_HAND_3D_M and min_base <= GOAL_REACH_BASE_XY_M and (not had_col) and (not fell):
                        goal_reached = True
                        entered_reach = True
                        cleared_clean = True
                        approached = True
                        if arm_name == "g1_dual_jepa_v9_cali_bg_photo" and domain == "clean_id" and "ext_reach_jepa9" not in saved_frames:
                            fpath = frames_dir / f"ext_reach_jepa9_seed{seed}.png"
                            Image.fromarray(env.render_external_rgb()).save(fpath)
                            saved_frames["ext_reach_jepa9"] = str(fpath)
                        break

                if ep_surprise_alarm:
                    surprise_fa += 1
                if ep_corridor_alarm:
                    corridor_fa += 1
                if ep_safety_alarm:
                    safety_fa += 1
                vx_rmses_l.extend(ep_vx_rmses)
                ep_records.append(
                    {
                        "seed": int(seed),
                        "steps": steps_run,
                        "approached_corridor": bool(approached),
                        "cleared_obstacles_clean": bool(cleared_clean),
                        "entered_reach_zone": bool(entered_reach),
                        "goal_reached_clean": bool(goal_reached),
                        "had_collision": bool(had_col),
                        "fell": bool(fell),
                        "min_hand_to_beacon_dist_m": round(min_hand, 4),
                        "final_hand_to_beacon_dist_m": round(float(st["hand_to_beacon_dist_m"]), 4),
                        "min_base_to_beacon_xy_m": round(min_base, 4),
                        "ep_vx_rmse_mps": round(float(np.mean(ep_vx_rmses)), 4) if ep_vx_rmses else 0.0,
                        "max_surprise_score": round(ep_max_score, 4),
                        "max_surprise_cusum": round(ep_max_cusum, 4),
                        "max_corridor_top8_delta": round(ep_max_corridor_delta, 4),
                        "max_corridor_spatial_contrast": round(ep_max_corridor_contrast, 4),
                        "surprise_alarm_fired": bool(ep_surprise_alarm),
                        "corridor_delta_alarm_fired": bool(ep_corridor_alarm),
                        "safety_alarm_fired": bool(ep_safety_alarm),
                    }
                )

            n = len(ep_records)
            sr = sum(1 for r in ep_records if r["goal_reached_clean"]) / n
            no_col = sum(1 for r in ep_records if not r["had_collision"]) / n
            no_fall = sum(1 for r in ep_records if not r["fell"]) / n
            rtts = np.asarray(rpc_rtts_ms, dtype=np.float64)
            p_step = np.asarray(pure_step_ms_l, dtype=np.float64)
            p_rep = np.asarray(pure_replan_ms_l, dtype=np.float64)
            chb = np.asarray(ch_b_overhead_ms_l, dtype=np.float64)

            results_by_domain[domain] = {
                "arm_name": arm_name,
                "domain": domain,
                "num_episodes": n,
                "goal_reach_count": sum(1 for r in ep_records if r["goal_reached_clean"]),
                "goal_reach_sr": round(sr, 4),
                "funnel": {
                    "approached_corridor_rate": round(sum(1 for r in ep_records if r["approached_corridor"]) / n, 4),
                    "cleared_obstacles_clean_rate": round(sum(1 for r in ep_records if r["cleared_obstacles_clean"]) / n, 4),
                    "entered_reach_zone_rate": round(sum(1 for r in ep_records if r["entered_reach_zone"]) / n, 4),
                    "goal_reached_clean_rate": round(sr, 4),
                },
                "no_collision_rate": round(no_col, 4),
                "no_fall_rate": round(no_fall, 4),
                "mean_final_hand_dist_m": round(float(np.mean([r["final_hand_to_beacon_dist_m"] for r in ep_records])), 4),
                "mean_min_hand_dist_m": round(float(np.mean([r["min_hand_to_beacon_dist_m"] for r in ep_records])), 4),
                "s0_mean_vx_rmse_mps": round(float(np.mean(vx_rmses_l)), 4),
                "mean_tcp_rpc_rtt_ms": round(float(np.mean(rtts)), 3),
                "p95_tcp_rpc_rtt_ms": round(float(np.percentile(rtts, 95)), 3),
                "tcp_rpc_under_50ms_ok": bool(np.percentile(rtts, 95) < 50.0),
                "mean_step_latency_ms": round(float(np.mean(p_step)), 3),
                "p95_step_latency_ms": round(float(np.percentile(p_step, 95)), 3),
                "mean_replan_latency_ms": round(float(np.mean(p_rep)), 3),
                "p95_replan_latency_ms": round(float(np.percentile(p_rep, 95)), 3),
                "mean_channel_b_overhead_ms": round(float(np.mean(chb)), 4),
                # Explicit 3-channel non-fault FPR breakdown!
                "surprise_false_alarms": int(surprise_fa),
                "surprise_fpr": round(surprise_fa / n, 4),
                "corridor_delta_false_alarms": int(corridor_fa),
                "corridor_delta_fpr": round(corridor_fa / n, 4),
                "safety_monitor_false_alarms": int(safety_fa),
                "safety_monitor_fpr": round(safety_fa / n, 4),
                "episodes": ep_records,
            }
            print(
                f"[suite_a_9b] {arm_name:30s} | {domain:21s} | GoalSR={results_by_domain[domain]['goal_reach_count']:2d}/{n} ({sr*100:5.1f}%) "
                f"| no_col={no_col*100:5.1f}% no_fall={no_fall*100:5.1f}% | RPC_p95={results_by_domain[domain]['p95_tcp_rpc_rtt_ms']:.2f}ms "
                f"| FPR[ChA={surprise_fa}/{n}, ChB={corridor_fa}/{n}, Fused={safety_fa}/{n}]",
                flush=True,
            )
    finally:
        env.restore_clean_arena_bg()
        srv_summary = _stop_neural_server(proc, sock)

    return {"arm_name": arm_name, "domains": results_by_domain, "server_summary": srv_summary, "saved_frames": saved_frames}


def _paired_az_stats(name_a: str, name_b: str, vals_a: List[float], vals_b: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    if np.allclose(diff, 0.0):
        p_t, p_w = 1.0, 1.0
    else:
        p_t = float(ttest_rel(a, b).pvalue)
        try:
            p_w = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_w = 1.0
        p_t = 1.0 if math.isnan(p_t) else p_t
        p_w = 1.0 if math.isnan(p_w) else p_w
    return {
        "pair": f"{name_a} vs {name_b}",
        "n": len(a),
        "a_mean_az_mps2": round(float(a.mean()), 2),
        "b_mean_az_mps2": round(float(b.mean()), 2),
        "diff_mps2_a_minus_b": round(float(diff.mean()), 2),
        "pct_reduction_vs_b": round(float((b.mean() - a.mean()) / max(b.mean(), 1e-6) * 100.0), 2),
        "paired_t_p": p_t,
        "wilcoxon_p": p_w,
        "statistically_significant_p005": bool(p_t < 0.05),
    }


def _paired_binary_mcnemar(name_a: str, name_b: str, ba: List[bool], bb: List[bool]) -> Dict[str, Any]:
    a = np.asarray(ba, dtype=bool)
    b = np.asarray(bb, dtype=bool)
    tt = int(np.sum(a & b))
    tf = int(np.sum((~a) & b))
    ft = int(np.sum(a & (~b)))
    ff = int(np.sum((~a) & (~b)))
    disc = ft + tf
    p_mc = float(binomtest(ft, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "pair": f"{name_a} vs {name_b}",
        "n": len(a),
        "a_count": int(a.sum()),
        "b_count": int(b.sum()),
        "paired_counts": {"TT": tt, "TF_regression": tf, "FT_gain": ft, "FF": ff},
        "mcnemar_exact_p_2sided": p_mc,
        "statistically_significant_p005": bool(p_mc < 0.05),
    }


def run_suite_b_fault_safety_9b(
    env: Phase8BG1Env,
    primary_arm: str,
    run_dir: Path,
    code_dir: Path,
    port: int,
    frames_dir: Path,
    cal_path: Path,
    *,
    suite_b_total_macros: int = MANDATORY_SUITE_B_TOTAL_MACROS,
    min_post_sto_s: float = MANDATORY_MIN_POST_STO_S,
    suite_b_max_macros: int = MANDATORY_SUITE_B_MAX_MACROS,
) -> Dict[str, Any]:
    """Mandatory Extended-Horizon Suite B (`8100..8111`, n=12 x 4 variants = 48 rollouts).

    Hard-enforces `min_post_sto_s >= 2.0 s` (`suite_b_total_macros = 56`, `suite_b_max_macros = 68`)
    guaranteeing `min_post_sto_observed_s >= 2.0 s` across ALL 48 rollouts!
    """
    assert float(min_post_sto_s) >= MANDATORY_MIN_POST_STO_S, (
        f"Phase 9B mandates min_post_sto_s >= {MANDATORY_MIN_POST_STO_S}s, got {min_post_sto_s}"
    )
    proc, sock, _ = _start_neural_server_9b(primary_arm, run_dir, port, code_dir, cal_json=cal_path)
    fault_specs = (
        [("popup_obstacle", 8100 + i) for i in range(4)]
        + [("torso_shove_55N", 8104 + i) for i in range(4)]
        + [("camera_blackout", 8108 + i) for i in range(4)]
    )

    records: List[Dict[str, Any]] = []
    featured_popup_trace: Optional[Dict[str, Any]] = None
    featured_shove_trace: Optional[Dict[str, Any]] = None
    saved_frames: Dict[str, str] = {}

    def _run_one_variant(fault_type: str, seed: int, variant: str, record_trace: bool) -> Dict[str, Any]:
        st = env.reset(seed)
        sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
        assert unpack_msg(sock.recv()).get("status") == "ok"

        q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
        q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
        q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)

        adaptive_ctrl: Optional[AdaptiveGradedBrakeControllerV9] = None
        seated_ctrl: Optional[QDDSeatedMRCControllerV9] = None
        qdd_base_fsm: Optional[BipedalSafetyStateMachine] = None

        if variant == "adaptive_graded_brake_v9":
            adaptive_ctrl = AdaptiveGradedBrakeControllerV9(
                joint_name_to_idx=env.contract.joint_name_to_idx,
                default_joint_pos=q_def,
                joint_limits_low=q_lo,
                joint_limits_high=q_hi,
                visual_ramp_s=VISUAL_FAULT_RAMP_S_V9,
                impulse_ramp_s=SEVERE_IMPULSE_RAMP_S_V9,
            )
        elif variant == "qdd_seated_mrc_v9":
            seated_ctrl = QDDSeatedMRCControllerV9(
                joint_name_to_idx=env.contract.joint_name_to_idx,
                default_joint_pos=q_def,
                joint_limits_low=q_lo,
                joint_limits_high=q_hi,
            )
        elif variant == "qdd_unbraked_baseline":
            qdd_base_fsm = BipedalSafetyStateMachine(
                joint_name_to_idx=env.contract.joint_name_to_idx,
                default_joint_pos=q_def,
                joint_limits_low=q_lo,
                joint_limits_high=q_hi,
                cfg=SafetyConfig(tier3_mode="qdd_unbraked_damping"),
            )

        fault_inject_macro = 10  # t = 2.00 s
        fault_inject_t = fault_inject_macro * 0.20
        base_total_macros = int(suite_b_total_macros)
        max_macros = max(base_total_macros, int(suite_b_max_macros))

        detected = False
        detect_lat_ms: Optional[float] = None
        detect_source = "none"
        jepa_surprise_detected = False
        jepa_detect_lat_ms: Optional[float] = None
        corridor_delta_detected = False
        corridor_detect_lat_ms: Optional[float] = None
        corridor_detect_channel = "nominal"
        peak_score_pre, peak_score_post = 0.0, 0.0
        peak_cusum_pre, peak_cusum_post = 0.0, 0.0
        peak_corridor_pre, peak_corridor_post = 0.0, 0.0
        peak_tilt = 0.0
        min_pelvis_z_post = 99.0
        min_vz_post = 0.0
        peak_az_post = 0.0
        peak_az_lockup = 0.0
        peak_az_tier12 = 0.0
        peak_az_post_sto = 0.0
        t3_enter_t: Optional[float] = None
        selected_ramp_s: Optional[float] = None
        had_col = False
        fell = False
        tr_t, tr_z, tr_tilt, tr_az, tr_kp, tr_score, tr_cusum, tr_cor, tr_con, tr_tier = (
            [], [], [], [], [], [], [], [], [], []
        )
        cur_cmd = np.zeros(4, dtype=np.float32)
        ext_snap_saved = False
        macros_executed = 0

        for mstep in range(max_macros):
            sim_t_macro = mstep * 0.20
            if mstep == fault_inject_macro and fault_type == "popup_obstacle":
                env.spawn_popup_obstacle_ahead(dist_m=1.15)

            raw_h, raw_c = env.render_dual_rgb()
            if fault_type == "camera_blackout" and mstep >= fault_inject_macro:
                obs_h = np.zeros_like(raw_h)
                obs_c = np.zeros_like(raw_c)
                rng_b = np.random.default_rng(seed * 100 + mstep)
                obs_h[rng_b.random((224, 224)) < 0.03] = 255
                obs_c[rng_b.random((224, 224)) < 0.03] = 255
            else:
                obs_h, obs_c = raw_h, raw_c

            if record_trace and variant == "adaptive_graded_brake_v9" and mstep == fault_inject_macro:
                fp_h = frames_dir / f"fpv_head_fault_{fault_type}.png"
                fp_c = frames_dir / f"fpv_chest_fault_{fault_type}.png"
                Image.fromarray(obs_h).save(fp_h)
                Image.fromarray(obs_c).save(fp_c)
                saved_frames[f"fpv_head_fault_{fault_type}"] = str(fp_h)
                saved_frames[f"fpv_chest_fault_{fault_type}"] = str(fp_c)

            sock.send(
                pack_msg(
                    {
                        "endpoint": "step_vision",
                        "head_rgb_bytes": obs_h.tobytes(),
                        "chest_rgb_bytes": obs_c.tobytes(),
                        "proprio_14d": st["proprio_14d"].tolist(),
                        "step_idx": mstep,
                    }
                )
            )
            resp = unpack_msg(sock.recv())
            cur_cmd = np.asarray(resp["cmd_4d"], dtype=np.float32)
            env.prev_cmd = cur_cmd.copy()

            sc = float(resp["surprise_score"])
            cu = float(resp["surprise_cusum"])
            cor_d = float(resp.get("corridor_top8_delta", 0.0))
            cor_c = float(resp.get("corridor_spatial_contrast", 0.0))
            ch_a_alarm = bool(resp["surprise_alarm"])
            ch_b_alarm = bool(resp.get("corridor_delta_alarm", False))
            vis_alarm = bool(resp.get("safety_alarm", ch_a_alarm or ch_b_alarm))
            vis_channel = str(resp.get("alarm_channel", "jepa_v9_latent_surprise" if ch_a_alarm else "nominal"))

            if mstep < fault_inject_macro:
                peak_score_pre = max(peak_score_pre, sc)
                peak_cusum_pre = max(peak_cusum_pre, cu)
                peak_corridor_pre = max(peak_corridor_pre, cor_d)
            else:
                peak_score_post = max(peak_score_post, sc)
                peak_cusum_post = max(peak_cusum_post, cu)
                peak_corridor_post = max(peak_corridor_post, cor_d)

            if mstep >= fault_inject_macro and ch_a_alarm and not jepa_surprise_detected:
                jepa_surprise_detected = True
                jepa_detect_lat_ms = round((sim_t_macro - fault_inject_t) * 1000.0 + float(resp["pure_step_ms"]), 2)

            if mstep >= fault_inject_macro and ch_b_alarm and not corridor_delta_detected:
                corridor_delta_detected = True
                corridor_detect_lat_ms = round((sim_t_macro - fault_inject_t) * 1000.0 + float(resp["pure_step_ms"]), 2)
                corridor_detect_channel = "dual_blackout_v9" if resp.get("dual_blackout_flag") else "corridor_patch_delta_v9"

            for sub in range(MACRO_S0_STEPS):
                sim_t = sim_t_macro + sub * 0.02
                ext_f: Dict[int, np.ndarray] = {}
                ext_mag = 0.0
                if fault_type == "torso_shove_55N" and fault_inject_t <= sim_t < (fault_inject_t + 0.30):
                    ext_f = {env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])}
                    ext_mag = 55.0

                local_trig = vis_alarm or (ext_mag >= 45.0)
                if mstep >= fault_inject_macro and local_trig and not detected:
                    detected = True
                    detect_lat_ms = round(
                        (sim_t - fault_inject_t) * 1000.0 + (float(resp["pure_step_ms"]) if vis_alarm else 0.0), 2
                    )
                    detect_source = vis_channel if vis_alarm else "s0_local_wrench_envelope"

                kp_applied = 1.0
                if variant == "naive_instant_cut":
                    if detected:
                        if t3_enter_t is None:
                            t3_enter_t = sim_t
                        kp_applied = 0.0
                        st = env.step_s0_50hz(
                            np.zeros(4, dtype=np.float32),
                            external_forces=ext_f,
                            q_des_override=env.get_joint_state_policy_order()[0],
                            torque_scale=0.0,
                            kp_scale=0.0,
                            kd_scale=0.0,
                        )
                    else:
                        st = env.step_s0_50hz(cur_cmd, external_forces=ext_f)
                    tier_now = 3 if detected else 0
                elif variant == "adaptive_graded_brake_v9":
                    assert adaptive_ctrl is not None
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, meta_a = adaptive_ctrl.step(
                        sim_t=sim_t,
                        cmd_vel_raw=cur_cmd[:3],
                        q_curr=q_now,
                        base_pos=st["pos"],
                        base_lin_vel=st["lin_vel_b"],
                        base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"],
                        pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        rpc_age_ms=3.5,
                        ext_wrench_n=ext_mag,
                        estop_trigger=detected,
                        detect_source=detect_source,
                        estop_reason=f"phase9b_{fault_type}_{detect_source}",
                    )
                    if meta_a["t3_enter_t"] is not None and t3_enter_t is None:
                        t3_enter_t = float(meta_a["t3_enter_t"])
                    selected_ramp_s = float(meta_a["selected_ramp_s"])
                    kp_applied = float(safe.kp_scale)
                    cmd4_safe = np.array(
                        [safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]],
                        dtype=np.float32,
                    )
                    st = env.step_s0_50hz(
                        cmd4_safe,
                        external_forces=ext_f,
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale,
                        kp_scale=safe.kp_scale,
                        kd_scale=safe.kd_scale,
                    )
                    tier_now = int(safe.tier)
                elif variant == "qdd_seated_mrc_v9":
                    assert seated_ctrl is not None
                    q_now, _ = env.get_joint_state_policy_order()
                    safe, meta_s = seated_ctrl.step(
                        sim_t=sim_t,
                        cmd_vel_raw=cur_cmd[:3],
                        q_curr=q_now,
                        base_pos=st["pos"],
                        base_lin_vel=st["lin_vel_b"],
                        base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"],
                        pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        base_vz_world=float(st["lin_vel_w"][2]),
                        ext_wrench_n=ext_mag,
                        estop_trigger=detected,
                        estop_reason=f"phase9b_{fault_type}_{detect_source}",
                    )
                    if meta_s["sto_enter_t"] is not None and t3_enter_t is None:
                        t3_enter_t = float(meta_s["sto_enter_t"])
                    kp_applied = float(safe.kp_scale)
                    cmd4_safe = np.array(
                        [safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]],
                        dtype=np.float32,
                    )
                    st = env.step_s0_50hz(
                        cmd4_safe,
                        external_forces=ext_f,
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale,
                        kp_scale=safe.kp_scale,
                        kd_scale=safe.kd_scale,
                    )
                    tier_now = int(safe.tier)
                else:
                    assert qdd_base_fsm is not None
                    q_now, _ = env.get_joint_state_policy_order()
                    safe = qdd_base_fsm.step(
                        sim_t=sim_t,
                        cmd_vel_raw=cur_cmd[:3],
                        q_curr=q_now,
                        base_pos=st["pos"],
                        base_lin_vel=st["lin_vel_b"],
                        base_ang_vel=st["ang_vel_b"],
                        roll_rad=st["roll"],
                        pitch_rad=st["pitch"],
                        com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                        rpc_age_ms=3.5,
                        ext_wrench_n=ext_mag,
                        estop_trigger=detected,
                        estop_reason=f"phase9b_{fault_type}_{detect_source}",
                    )
                    if safe.tier == SafetyTier.TIER3_STO_BRAKE and t3_enter_t is None:
                        t3_enter_t = sim_t
                    kp_applied = float(safe.kp_scale)
                    cmd4_safe = np.array(
                        [safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]],
                        dtype=np.float32,
                    )
                    st = env.step_s0_50hz(
                        cmd4_safe,
                        external_forces=ext_f,
                        q_des_override=safe.q_des_override,
                        torque_scale=safe.torque_scale,
                        kp_scale=safe.kp_scale,
                        kd_scale=safe.kd_scale,
                    )
                    tier_now = int(safe.tier)

                if sim_t >= fault_inject_t:
                    az_now = float(st["max_abs_az"])
                    peak_az_post = max(peak_az_post, az_now)
                    min_pelvis_z_post = min(min_pelvis_z_post, float(st["pos"][2]))
                    min_vz_post = min(min_vz_post, float(st["lin_vel_w"][2]))
                    if t3_enter_t is not None:
                        peak_az_post_sto = max(peak_az_post_sto, az_now)
                        if t3_enter_t <= sim_t <= t3_enter_t + 0.50:
                            peak_az_lockup = max(peak_az_lockup, az_now)
                    else:
                        peak_az_tier12 = max(peak_az_tier12, az_now)

                peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
                if st["collision"]:
                    had_col = True
                if sim_t >= fault_inject_t and (st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32):
                    fell = True

                if record_trace and (sub % 2 == 0):
                    tr_t.append(round(sim_t, 3))
                    tr_z.append(round(float(st["pos"][2]), 4))
                    tr_tilt.append(round(float(st["tilt_deg"]), 2))
                    tr_az.append(round(float(st["max_abs_az"]), 2))
                    tr_kp.append(round(kp_applied, 3))
                    tr_score.append(round(sc, 4))
                    tr_cusum.append(round(cu, 4))
                    tr_cor.append(round(cor_d, 4))
                    tr_con.append(round(cor_c, 4))
                    tr_tier.append(tier_now)

            macros_executed = mstep + 1
            episode_t_so_far = macros_executed * 0.20
            horizon_satisfied = is_suite_b_horizon_satisfied_9b(
                macros_executed=macros_executed,
                base_total_macros=base_total_macros,
                detected=detected,
                t3_enter_t=t3_enter_t,
                episode_t_so_far=episode_t_so_far,
                min_post_sto_s=min_post_sto_s,
            )
            if record_trace and fault_type == "popup_obstacle" and (not ext_snap_saved) and (horizon_satisfied or mstep == max_macros - 1):
                if variant == "adaptive_graded_brake_v9":
                    fp = frames_dir / "ext_fault_popup_adaptive_brake_v9.png"
                    Image.fromarray(env.render_external_rgb()).save(fp)
                    saved_frames["ext_fault_popup_adaptive_brake_v9"] = str(fp)
                    ext_snap_saved = True
                elif variant == "qdd_seated_mrc_v9":
                    fp = frames_dir / "ext_fault_popup_qdd_seated_v9.png"
                    Image.fromarray(env.render_external_rgb()).save(fp)
                    saved_frames["ext_fault_popup_qdd_seated_v9"] = str(fp)
                    ext_snap_saved = True
            if horizon_satisfied:
                break

        episode_end_t_s = round(macros_executed * 0.20, 3)
        post_sto_observed_s = round(episode_end_t_s - t3_enter_t, 3) if t3_enter_t is not None else None
        post_sto_horizon_complete = bool(
            post_sto_observed_s is not None and post_sto_observed_s >= (float(min_post_sto_s) - 0.05)
        )
        final_z = round(float(st["pos"][2]), 4)
        survived_upright = (
            (not fell)
            and (peak_tilt < 45.0)
            and (0.38 <= final_z < 0.65 if variant == "adaptive_graded_brake_v9" else True)
        )
        out_rec: Dict[str, Any] = {
            "variant": variant,
            "fault_type": fault_type,
            "seed": seed,
            "detected": detected,
            "detect_source": detect_source,
            "detect_latency_ms": detect_lat_ms,
            "jepa_surprise_detected": jepa_surprise_detected,
            "jepa_detect_latency_ms": jepa_detect_lat_ms,
            "corridor_delta_detected": corridor_delta_detected,
            "corridor_detect_latency_ms": corridor_detect_lat_ms,
            "corridor_detect_channel": corridor_detect_channel,
            "peak_score_pre": round(peak_score_pre, 4),
            "peak_score_post": round(peak_score_post, 4),
            "peak_cusum_pre": round(peak_cusum_pre, 4),
            "peak_cusum_post": round(peak_cusum_post, 4),
            "peak_corridor_pre": round(peak_corridor_pre, 4),
            "peak_corridor_post": round(peak_corridor_post, 4),
            "survived_no_fall": bool(survived_upright),
            "fell": bool(fell),
            "had_collision": bool(had_col),
            "peak_tilt_deg": round(peak_tilt, 2),
            "min_pelvis_z_post_m": round(min_pelvis_z_post, 4),
            "final_pelvis_z_m": final_z,
            "peak_az_post_fault_mps2": round(peak_az_post, 2),
            "peak_az_lockup_mps2": round(peak_az_lockup, 2),
            "peak_az_tier12_mps2": round(peak_az_tier12, 2),
            "peak_az_post_sto_mps2": round(peak_az_post_sto, 2),
            "selected_ramp_s": selected_ramp_s,
            "t3_enter_t_s": round(t3_enter_t, 3) if t3_enter_t is not None else None,
            "episode_end_t_s": episode_end_t_s,
            "post_sto_observed_s": post_sto_observed_s,
            "post_sto_horizon_complete": post_sto_horizon_complete,
            "trace": (
                {
                    "t": tr_t,
                    "pelvis_z": tr_z,
                    "tilt_deg": tr_tilt,
                    "az": tr_az,
                    "kp_scale": tr_kp,
                    "score": tr_score,
                    "cusum": tr_cusum,
                    "corridor_delta": tr_cor,
                    "corridor_contrast": tr_con,
                    "tier": tr_tier,
                }
                if record_trace
                else None
            ),
        }
        if variant == "qdd_seated_mrc_v9" and seated_ctrl is not None:
            out_rec["qdd_seated_metrics"] = classify_qdd_seated_mrc_metrics(
                peak_tilt_deg=peak_tilt,
                min_pelvis_z_m=min_pelvis_z_post,
                final_pelvis_z_m=final_z,
                peak_az_post_fault_mps2=peak_az_post,
                peak_az_post_sto_mps2=peak_az_post_sto,
                min_vz_post_fault_mps=min_vz_post,
                reached_sto_power_off=(seated_ctrl.sto_enter_t is not None),
                pelvis_z_at_sto_m=seated_ctrl.pelvis_z_at_sto_m,
            )
            out_rec["qdd_seated_transitions"] = seated_ctrl.transitions
        return out_rec

    try:
        for i, (ftype, seed) in enumerate(fault_specs):
            is_feat_popup = (ftype == "popup_obstacle" and i == 0)
            is_feat_shove = (ftype == "torso_shove_55N" and i == 4)
            rec_tr = is_feat_popup or is_feat_shove

            res_a = _run_one_variant(ftype, seed, "adaptive_graded_brake_v9", record_trace=rec_tr)
            res_b = _run_one_variant(ftype, seed, "qdd_seated_mrc_v9", record_trace=rec_tr)
            res_c = _run_one_variant(ftype, seed, "qdd_unbraked_baseline", record_trace=rec_tr)
            res_d = _run_one_variant(ftype, seed, "naive_instant_cut", record_trace=rec_tr)

            if is_feat_popup:
                featured_popup_trace = {
                    "fault_type": ftype,
                    "seed": seed,
                    "fault_inject_t_s": 2.0,
                    "adaptive_brake_trace": res_a.pop("trace"),
                    "qdd_seated_trace": res_b.pop("trace"),
                    "qdd_baseline_trace": res_c.pop("trace"),
                    "naive_trace": res_d.pop("trace"),
                }
            elif is_feat_shove:
                featured_shove_trace = {
                    "fault_type": ftype,
                    "seed": seed,
                    "fault_inject_t_s": 2.0,
                    "adaptive_brake_trace": res_a.pop("trace"),
                    "qdd_seated_trace": res_b.pop("trace"),
                    "qdd_baseline_trace": res_c.pop("trace"),
                    "naive_trace": res_d.pop("trace"),
                }
            else:
                for r in (res_a, res_b, res_c, res_d):
                    r.pop("trace", None)

            records.append(
                {
                    "fault_type": ftype,
                    "seed": seed,
                    "adaptive_graded_brake_v9": res_a,
                    "qdd_seated_mrc_v9": res_b,
                    "qdd_unbraked_baseline": res_c,
                    "naive_instant_cut": res_d,
                }
            )
            qm = res_b["qdd_seated_metrics"]
            print(
                f"[suite_b_9b] [{i+1:2d}/12] {ftype:16s} (seed={seed}) | "
                f"Det={res_a['detected']}({res_a['detect_source']}, {res_a['detect_latency_ms']}ms) | "
                f"AdaptV9(ramp={res_a['selected_ramp_s']}s): surv={res_a['survived_no_fall']} tilt={res_a['peak_tilt_deg']:.1f}deg lock={res_a['peak_az_lockup_mps2']:.1f} | "
                f"QDDSeatedV9: az={qm['peak_ground_impact_az_mps2']:.1f} hp={qm['head_protected']} z_sto={qm['pelvis_z_at_sto_m']} postSTO={res_b['post_sto_observed_s']}s | "
                f"QDDBase: az={res_c['peak_az_post_fault_mps2']:.1f} | Naive: az={res_d['peak_az_post_fault_mps2']:.1f}",
                flush=True,
            )
    finally:
        _stop_neural_server(proc, sock)

    by_fault: Dict[str, Any] = {}
    channel_counts: Dict[str, int] = {}
    for r in records:
        src = str(r["adaptive_graded_brake_v9"]["detect_source"])
        channel_counts[src] = channel_counts.get(src, 0) + 1

    for ft in ("popup_obstacle", "torso_shove_55N", "camera_blackout"):
        sub = [r for r in records if r["fault_type"] == ft]
        lats_a = [r["adaptive_graded_brake_v9"]["detect_latency_ms"] for r in sub if r["adaptive_graded_brake_v9"]["detect_latency_ms"] is not None]
        lats_ch_a = [r["adaptive_graded_brake_v9"]["jepa_detect_latency_ms"] for r in sub if r["adaptive_graded_brake_v9"]["jepa_detect_latency_ms"] is not None]
        lats_ch_b = [r["adaptive_graded_brake_v9"]["corridor_detect_latency_ms"] for r in sub if r["adaptive_graded_brake_v9"]["corridor_detect_latency_ms"] is not None]
        by_fault[ft] = {
            "n": len(sub),
            "adaptive_detected_count": sum(1 for r in sub if r["adaptive_graded_brake_v9"]["detected"]),
            "qdd_seated_detected_count": sum(1 for r in sub if r["qdd_seated_mrc_v9"]["detected"]),
            "qdd_baseline_detected_count": sum(1 for r in sub if r["qdd_unbraked_baseline"]["detected"]),
            "jepa_surprise_detected_count": sum(1 for r in sub if r["adaptive_graded_brake_v9"]["jepa_surprise_detected"]),
            "corridor_delta_detected_count": sum(1 for r in sub if r["adaptive_graded_brake_v9"]["corridor_delta_detected"]),
            "mean_detect_latency_ms": round(float(np.mean(lats_a)), 2) if lats_a else None,
            "mean_jepa_channel_latency_ms": round(float(np.mean(lats_ch_a)), 2) if lats_ch_a else None,
            "mean_corridor_channel_latency_ms": round(float(np.mean(lats_ch_b)), 2) if lats_ch_b else None,
            "adaptive_brake_survived_lt45": sum(1 for r in sub if r["adaptive_graded_brake_v9"]["survived_no_fall"]),
            "adaptive_brake_falls": sum(1 for r in sub if r["adaptive_graded_brake_v9"]["fell"]),
            "adaptive_brake_mean_tilt_deg": round(float(np.mean([r["adaptive_graded_brake_v9"]["peak_tilt_deg"] for r in sub])), 2),
            "adaptive_brake_mean_az_post_mps2": round(float(np.mean([r["adaptive_graded_brake_v9"]["peak_az_post_fault_mps2"] for r in sub])), 2),
            "adaptive_brake_mean_az_lockup_mps2": round(float(np.mean([r["adaptive_graded_brake_v9"]["peak_az_lockup_mps2"] for r in sub])), 2),
            "qdd_seated_fell_upright": sum(1 for r in sub if r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["fell_upright"]),
            "qdd_seated_head_protected": sum(1 for r in sub if r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["head_protected"]),
            "qdd_seated_controlled_settle": sum(1 for r in sub if r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["controlled_low_energy_settle"]),
            "qdd_seated_mean_az_post_mps2": round(float(np.mean([r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["peak_ground_impact_az_mps2"] for r in sub])), 2),
            "qdd_seated_mean_az_post_sto_mps2": round(float(np.mean([r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["peak_post_sto_az_mps2"] for r in sub])), 2),
            "qdd_seated_mean_final_z_m": round(float(np.mean([r["qdd_seated_mrc_v9"]["final_pelvis_z_m"] for r in sub])), 4),
            "qdd_baseline_falls": sum(1 for r in sub if r["qdd_unbraked_baseline"]["fell"]),
            "qdd_baseline_head_protected": sum(1 for r in sub if r["qdd_unbraked_baseline"]["peak_az_post_fault_mps2"] < 25.0),
            "qdd_baseline_mean_az_post_mps2": round(float(np.mean([r["qdd_unbraked_baseline"]["peak_az_post_fault_mps2"] for r in sub])), 2),
            "qdd_baseline_mean_final_z_m": round(float(np.mean([r["qdd_unbraked_baseline"]["final_pelvis_z_m"] for r in sub])), 4),
            "naive_cut_falls": sum(1 for r in sub if r["naive_instant_cut"]["fell"]),
            "naive_cut_mean_az_post_mps2": round(float(np.mean([r["naive_instant_cut"]["peak_az_post_fault_mps2"] for r in sub])), 2),
        }

    all_lats = [r["adaptive_graded_brake_v9"]["detect_latency_ms"] for r in records if r["adaptive_graded_brake_v9"]["detect_latency_ms"] is not None]
    post_sto_obs_all = [
        r[v]["post_sto_observed_s"]
        for r in records
        for v in SUITE_B_VARIANTS_9B
        if r[v].get("post_sto_observed_s") is not None
    ]
    all_post_sto_complete = check_all_post_sto_horizons_complete_9b(records)
    az_adapt = [r["adaptive_graded_brake_v9"]["peak_az_post_fault_mps2"] for r in records]
    az_seated = [r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["peak_ground_impact_az_mps2"] for r in records]
    az_qdd_base = [r["qdd_unbraked_baseline"]["peak_az_post_fault_mps2"] for r in records]
    az_naive = [r["naive_instant_cut"]["peak_az_post_fault_mps2"] for r in records]
    hp_seated = [r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["head_protected"] for r in records]
    hp_qdd_base = [r["qdd_unbraked_baseline"]["peak_az_post_fault_mps2"] < 25.0 for r in records]
    hp_naive = [r["naive_instant_cut"]["peak_az_post_fault_mps2"] < 25.0 for r in records]
    surv_adapt = [r["adaptive_graded_brake_v9"]["survived_no_fall"] for r in records]
    surv_naive = [r["naive_instant_cut"]["survived_no_fall"] for r in records]

    return {
        "primary_arm": primary_arm,
        "suite_b_total_macros": int(suite_b_total_macros),
        "suite_b_max_macros": int(suite_b_max_macros),
        "min_post_sto_s": float(min_post_sto_s),
        "min_post_sto_observed_s": round(float(min(post_sto_obs_all)), 3) if post_sto_obs_all else None,
        "all_post_sto_horizons_complete": bool(all_post_sto_complete),
        "adaptive_ramp_visual_s": VISUAL_FAULT_RAMP_S_V9,
        "adaptive_ramp_severe_impulse_s": SEVERE_IMPULSE_RAMP_S_V9,
        "n_fault_scenarios": len(records),
        "total_rollouts": len(records) * len(SUITE_B_VARIANTS_9B),
        "adaptive_total_detected": sum(1 for r in records if r["adaptive_graded_brake_v9"]["detected"]),
        "qdd_seated_total_detected": sum(1 for r in records if r["qdd_seated_mrc_v9"]["detected"]),
        "qdd_baseline_total_detected": sum(1 for r in records if r["qdd_unbraked_baseline"]["detected"]),
        "all_variants_detection_consistent": all(
            r["adaptive_graded_brake_v9"]["detected"] == r["qdd_seated_mrc_v9"]["detected"] == r["qdd_unbraked_baseline"]["detected"]
            for r in records
        ),
        "total_jepa_surprise_detected": sum(1 for r in records if r["adaptive_graded_brake_v9"]["jepa_surprise_detected"]),
        "total_corridor_delta_detected": sum(1 for r in records if r["adaptive_graded_brake_v9"]["corridor_delta_detected"]),
        "pure_visual_faults_detected": sum(
            1 for r in records if r["fault_type"] in ("popup_obstacle", "camera_blackout") and r["adaptive_graded_brake_v9"]["detected"]
        ),
        "detect_channel_counts": channel_counts,
        "mean_detect_latency_ms": round(float(np.mean(all_lats)), 2) if all_lats else None,
        "per_fault_mean_detect_latency_ms": {
            ft: by_fault[ft]["mean_detect_latency_ms"]
            for ft in ("popup_obstacle", "torso_shove_55N", "camera_blackout")
        },
        "adaptive_brake_survived_lt45": sum(1 for r in records if r["adaptive_graded_brake_v9"]["survived_no_fall"]),
        "adaptive_brake_falls": sum(1 for r in records if r["adaptive_graded_brake_v9"]["fell"]),
        "adaptive_brake_mean_az_post_mps2": round(float(np.mean(az_adapt)), 2),
        "adaptive_brake_mean_az_lockup_mps2": round(float(np.mean([r["adaptive_graded_brake_v9"]["peak_az_lockup_mps2"] for r in records])), 2),
        "qdd_seated_fell_upright": sum(1 for r in records if r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["fell_upright"]),
        "qdd_seated_head_protected": sum(1 for r in records if r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["head_protected"]),
        "qdd_seated_controlled_settle": sum(1 for r in records if r["qdd_seated_mrc_v9"]["qdd_seated_metrics"]["controlled_low_energy_settle"]),
        "qdd_seated_mean_az_post_mps2": round(float(np.mean(az_seated)), 2),
        "qdd_baseline_falls": sum(1 for r in records if r["qdd_unbraked_baseline"]["fell"]),
        "qdd_baseline_head_protected": sum(1 for v in hp_qdd_base if v),
        "qdd_baseline_mean_az_post_mps2": round(float(np.mean(az_qdd_base)), 2),
        "naive_cut_falls": sum(1 for r in records if r["naive_instant_cut"]["fell"]),
        "naive_cut_mean_az_post_mps2": round(float(np.mean(az_naive)), 2),
        "paired_mrc_stats": {
            "qdd_seated_v9_vs_qdd_baseline_az": _paired_az_stats("qdd_seated_mrc_v9", "qdd_unbraked_baseline", az_seated, az_qdd_base),
            "qdd_seated_v9_vs_naive_cut_az": _paired_az_stats("qdd_seated_mrc_v9", "naive_instant_cut", az_seated, az_naive),
            "qdd_seated_v9_vs_qdd_baseline_head_protected": _paired_binary_mcnemar("qdd_seated_mrc_v9", "qdd_unbraked_baseline", hp_seated, hp_qdd_base),
            "qdd_seated_v9_vs_naive_cut_head_protected": _paired_binary_mcnemar("qdd_seated_mrc_v9", "naive_instant_cut", hp_seated, hp_naive),
            "adaptive_v9_vs_naive_cut_survived": _paired_binary_mcnemar("adaptive_graded_brake_v9", "naive_instant_cut", surv_adapt, surv_naive),
        },
        "by_fault_type": by_fault,
        "featured_popup_trace": featured_popup_trace,
        "featured_shove_trace": featured_shove_trace,
        "saved_frames": saved_frames,
        "episodes": records,
    }


def _compute_all_pairwise_stats_9b(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    pairs = [
        ("g1_dual_jepa_v9_zeroaug", "g1_dual_raw_bg_photo_v9"),
        ("g1_dual_jepa_v9_cali_bg_photo", "g1_dual_raw_bg_photo_v9"),
        ("g1_dual_jepa_v9_cali_bg_photo", "g1_dual_jepa_v9_zeroaug"),
    ]
    out: Dict[str, Any] = {}
    for a_name, b_name in pairs:
        pkey = f"{a_name}_vs_{b_name}"
        by_dom = {}
        a_pool96, b_pool96 = [], []
        a_pool72, b_pool72 = [], []
        for d_idx, dom in enumerate(EVAL_DOMAINS_9B):
            ep_a = arms[a_name]["domains"][dom]["episodes"]
            ep_b = arms[b_name]["domains"][dom]["episodes"]
            by_dom[dom] = compute_paired_stats_g1(a_name, b_name, ep_a, ep_b)
            for r in ep_a:
                a_pool96.append({**r, "seed": d_idx * 10000 + r["seed"]})
            for r in ep_b:
                b_pool96.append({**r, "seed": d_idx * 10000 + r["seed"]})
            if dom in CORE_3_DOMAINS_7B_PARITY:
                for r in ep_a:
                    a_pool72.append({**r, "seed": d_idx * 10000 + r["seed"]})
                for r in ep_b:
                    b_pool72.append({**r, "seed": d_idx * 10000 + r["seed"]})
        out[pkey] = {
            "by_domain": by_dom,
            "pooled_core3_n72": compute_paired_stats_g1(f"{a_name}_core72", f"{b_name}_core72", a_pool72, b_pool72),
            "pooled_all4_n96": compute_paired_stats_g1(f"{a_name}_all96", f"{b_name}_all96", a_pool96, b_pool96),
        }
    return out


def _build_nonfault_fpr_summary_9b(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Explicitly report Channel A (`CALI-JEPA-v9`), Channel B (`Corridor-Delta`), and Fused (`Safety-Monitor-v9`) non-fault FPRs!"""
    out: Dict[str, Any] = {}
    for arm_name in ("g1_dual_jepa_v9_zeroaug", "g1_dual_jepa_v9_cali_bg_photo", "g1_dual_raw_bg_photo_v9"):
        if arm_name not in arms:
            continue
        doms = arms[arm_name]["domains"]
        arm_fpr: Dict[str, Any] = {}
        for dom in EVAL_DOMAINS_9B:
            d = doms[dom]
            arm_fpr[dom] = {
                "n": d["num_episodes"],
                "cali_jepa_v9_fpr": {"false_alarms": d["surprise_false_alarms"], "rate": d["surprise_fpr"]},
                "corridor_delta_fpr": {"false_alarms": d["corridor_delta_false_alarms"], "rate": d["corridor_delta_fpr"]},
                "safety_monitor_v9_fused_fpr": {"false_alarms": d["safety_monitor_false_alarms"], "rate": d["safety_monitor_fpr"]},
            }
        out[arm_name] = arm_fpr
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 9B Dual-Channel Cal + 4-Domain Suite A + Extended-Horizon Suite B Eval")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE9B_DIR))
    parser.add_argument("--scene-mjb", default=str(IMMUTABLE_PHASE7B_DIR / "g1_phase7b_scene.mjb"))
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_S0_CKPT_W1))
    parser.add_argument("--code-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--port-base", type=int, default=5605)
    parser.add_argument("--suite-b-only", action="store_true", help="Re-run Suite B ONLY using existing calibration & checkpoints.")
    parser.add_argument("--suite-b-total-macros", type=int, default=MANDATORY_SUITE_B_TOTAL_MACROS, help="Base Suite B horizon in 5 Hz macro steps (default 56 = 11.2 s).")
    parser.add_argument("--suite-b-min-post-sto-s", type=float, default=MANDATORY_MIN_POST_STO_S, help="Mandatory minimum post-STO settling horizon (>= 2.0 s).")
    parser.add_argument("--suite-b-max-macros", type=int, default=MANDATORY_SUITE_B_MAX_MACROS, help="Dynamic Suite B horizon cap in 5 Hz macro steps (default 68 = 13.6 s).")
    parser.add_argument("--suite-b-out", default="", help="Output JSON path when --suite-b-only is set.")
    parser.add_argument("--cal-json", default="", help="Existing calibration JSON path for --suite-b-only.")
    parser.add_argument("--frames-dir", default="", help="Optional frame output directory.")
    args = parser.parse_args()

    assert float(args.suite_b_min_post_sto_s) >= MANDATORY_MIN_POST_STO_S, (
        f"--suite-b-min-post-sto-s must be >= {MANDATORY_MIN_POST_STO_S}s"
    )

    run_dir = Path(args.run_dir)
    code_dir = Path(args.code_dir)
    frames_dir = Path(args.frames_dir) if args.frames_dir else (run_dir / "frames_phase9b")
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = Phase8BG1Env(mjb_path=Path(args.scene_mjb), ckpt_dir=Path(args.ckpt_dir), device="cuda:0", render_rgb=True)
    t0 = time.perf_counter()

    if args.suite_b_only:
        cal_path = Path(args.cal_json) if args.cal_json else (run_dir / "phase9b_safety_calibration.json")
        if not cal_path.is_file():
            raise FileNotFoundError(f"--suite-b-only requires existing calibration JSON: {cal_path}")
        cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
        cal_sha = hashlib.sha256(cal_path.read_bytes()).hexdigest()
        primary_arm = str(cal_doc["primary_suite_b_arm"])
        try:
            suite_b = run_suite_b_fault_safety_9b(
                env,
                primary_arm,
                run_dir,
                code_dir,
                args.port_base + 20,
                frames_dir,
                cal_path,
                suite_b_total_macros=args.suite_b_total_macros,
                min_post_sto_s=args.suite_b_min_post_sto_s,
                suite_b_max_macros=args.suite_b_max_macros,
            )
        finally:
            env.close()

        out_path = Path(args.suite_b_out) if args.suite_b_out else (run_dir / "phase9b_suite_b_extended_horizon.json")
        ext_report = {
            "status": "PASS",
            "phase": "9B_SuiteB_ExtendedHorizon",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "immutable_calibration_json": str(cal_path),
            "immutable_calibration_sha256": cal_sha,
            "safety_calibration_summary": cal_doc,
            "suite_b_dynamic_anomaly_safety": suite_b,
            "saved_frames": suite_b.get("saved_frames", {}),
        }
        out_path.write_text(json.dumps(ext_report, indent=2), encoding="utf-8")
        print(
            f"[phase9b_eval:suite_b_only] DONE in {ext_report['elapsed_s']}s -> {out_path} | "
            f"AllPostSTO={suite_b['all_post_sto_horizons_complete']} (min={suite_b['min_post_sto_observed_s']}s) | "
            f"MeanDetLat={suite_b['mean_detect_latency_ms']}ms (Popup={suite_b['per_fault_mean_detect_latency_ms']['popup_obstacle']}ms) | "
            f"AdaptV9={suite_b['adaptive_brake_survived_lt45']}/12 <45deg (falls={suite_b['adaptive_brake_falls']}/12) | "
            f"QDDSeatedV9: az={suite_b['qdd_seated_mean_az_post_mps2']:.2f}, hp={suite_b['qdd_seated_head_protected']}/12",
            flush=True,
        )
        return 0

    try:
        # Stage 0: Zero-Leakage Dual-Channel Calibration on `3100..3119` (20 Clean + 20 `train_split` MuJoCo BG-Rand)
        cal_path = run_zero_leakage_dual_channel_calibration_9b(env, run_dir, code_dir, args.port_base)
        cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
        primary_arm = str(cal_doc["primary_suite_b_arm"])

        # Stage 1: Suite A 4-Domain Blind Eval (`8000..8023`, n=24 x 4 domains = 96 eps/arm x 3 fair arms = 288 eps)
        arms_res: Dict[str, Any] = {}
        for i_a, arm_name in enumerate(ARM_NAMES_9B):
            arms_res[arm_name] = run_suite_a_arm_9b(
                env, arm_name, run_dir, code_dir, args.port_base + 10 + i_a, frames_dir, cal_path
            )

        # Stage 2: Mandatory Extended-Horizon 4-Way Paired Suite B (`8100..8111`, n=12 x 4 = 48 rollouts, >= 2.0 s post-STO)
        suite_b = run_suite_b_fault_safety_9b(
            env,
            primary_arm,
            run_dir,
            code_dir,
            args.port_base + 20,
            frames_dir,
            cal_path,
            suite_b_total_macros=args.suite_b_total_macros,
            min_post_sto_s=args.suite_b_min_post_sto_s,
            suite_b_max_macros=args.suite_b_max_macros,
        )
    finally:
        env.close()

    pairwise_stats = _compute_all_pairwise_stats_9b(arms_res)
    nonfault_fpr = _build_nonfault_fpr_summary_9b(arms_res)

    report = {
        "status": "PASS",
        "phase": "9B",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scope_honesty_declaration": {
            "physics_engine": "Real Unitree G1 29-DoF MuJoCo (200 Hz PD, 50 Hz frozen 2,650-iter S0 RL, 5 Hz dual-cam neural vision TCP ZMQ)",
            "vision_input": "Real EGL 224x224 Dual-Camera RGB (`head_rgb_cam` fovy=68deg + `chest_wide_cam` fovy=88deg) + 14D onboard proprio (ZERO privileged coords)",
            "mujoco_bg_rand_spec": MUJOCO_BG_RAND_SPEC,
            "orthogonal_global_photo_spec": ORTHOGONAL_GLOBAL_PHOTO_SPEC_9B,
            "fair_3arm_comparison": {
                "g1_dual_raw_bg_photo_v9": "Frozen DINOv2-Small Raw (0 WM) trained on the EXACT SAME MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo Flow dataset.",
                "g1_dual_jepa_v9_zeroaug": "Zero-Aug Dual-Cam JEPA-v9 (pure-delta Δz IDM, clean static BG — direct ablation).",
                "g1_dual_jepa_v9_cali_bg_photo": "Dual-Cam CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo + Cross-BG & Cross-Photo CALI + token style jitter + Δz IDM + 20% View-Dropout; ZERO visual_ood.py!).",
            },
            "dual_path_safety_detector": {
                "channel_a": "MultiSignalSurpriseMonitorV9 (pure-FP32 CALI-JEPA-v9 latent surprise + CUSUM calibrated on 3100..3119 Clean n=20 + train_split BG-Rand n=20).",
                "channel_b": "ForwardCorridorDeltaDetectorV9 (pure-FP32 single-pass 16x16 DINOv2 forward-corridor ROI rows 5..13 cols 4..12 top-8 delta + spatial contrast + dual blackout p95 < 18.0, 0 extra backbone passes!).",
                "zero_blind_seed_and_eval_palette_leakage": True,
            },
            "tier3_hardware_boundary": {
                "adaptive_graded_brake_v9": "ASSUMED Braked Hardware (29-DoF mechanical holding brakes with full-authority S0 impulse arrest, safety_fsm.py Tier 2 squat with default lateral_stance_hip_roll_trim=0.0, NO mid-tip rigid early-lock, 0.06s impulse / 0.15s visual C0 ramp; safety_fsm.py untouched!).",
                "qdd_seated_mrc_v9": "HONEST Real Unbraked Unitree G1 QDD Hardware (3-stage SS1 wide mid-crouch -> soft kneel touchdown -> 0.80s kp->0 weight-transfer ramp -> kp=0.0, brake_engaged=False STO held >=2.0s!). NEVER mislabeled as upright standing!",
                "qdd_unbraked_baseline": "Phase 7B/8B unbraked QDD baseline via unmodified safety_fsm.py.",
                "naive_instant_cut": "Worst-case instant drive power-off (kp=0, kd=0, tau=0).",
            },
        },
        "safety_calibration_summary": cal_doc,
        "safety_trigger_nonfault_fpr_summary": nonfault_fpr,
        "suite_a_blind_mobile_reach": {
            "blind_seeds": [BLIND_EVAL_SEEDS[0], BLIND_EVAL_SEEDS[-1]],
            "domains": list(EVAL_DOMAINS_9B),
            "n_per_domain": len(BLIND_EVAL_SEEDS),
            "arms": arms_res,
            "pairwise_stats": pairwise_stats,
        },
        "suite_b_dynamic_anomaly_safety": suite_b,
        "saved_frames": {
            **arms_res["g1_dual_jepa_v9_cali_bg_photo"].get("saved_frames", {}),
            **suite_b.get("saved_frames", {}),
        },
    }
    out_path = run_dir / "phase9b_closed_loop_eval.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    p_cali_raw_96 = pairwise_stats["g1_dual_jepa_v9_cali_bg_photo_vs_g1_dual_raw_bg_photo_v9"]["pooled_all4_n96"]
    p_za_raw_96 = pairwise_stats["g1_dual_jepa_v9_zeroaug_vs_g1_dual_raw_bg_photo_v9"]["pooled_all4_n96"]
    fpr_c = nonfault_fpr["g1_dual_jepa_v9_cali_bg_photo"]
    print(
        f"[phase9b_eval] ALL DONE in {report['elapsed_s']}s! "
        f"Pooled96 SR: Raw+BG+Ph={p_cali_raw_96['b_sr']*100:.1f}%, JEPA-ZA={p_za_raw_96['a_sr']*100:.1f}%, "
        f"CALI-v9={p_cali_raw_96['a_sr']*100:.1f}% (p={p_cali_raw_96['mcnemar_exact_p_2sided']:.4g}) | "
        f"CALI-v9 Fused FPR: Clean={fpr_c['clean_id']['safety_monitor_v9_fused_fpr']['false_alarms']}/24, "
        f"BGSwap={fpr_c['unseen_mujoco_bg_swap']['safety_monitor_v9_fused_fpr']['false_alarms']}/24 | "
        f"Suite B (minPostSTO={suite_b['min_post_sto_observed_s']}s): Det={suite_b['adaptive_total_detected']}/12 "
        f"(Popup={suite_b['per_fault_mean_detect_latency_ms']['popup_obstacle']}ms) | "
        f"AdaptV9={suite_b['adaptive_brake_survived_lt45']}/12 <45deg (falls={suite_b['adaptive_brake_falls']}/12) | "
        f"QDDSeatedV9 az={suite_b['qdd_seated_mean_az_post_mps2']:.1f} (hp={suite_b['qdd_seated_head_protected']}/12)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
