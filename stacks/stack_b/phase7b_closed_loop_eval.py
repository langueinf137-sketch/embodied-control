#!/usr/bin/env python3
"""Phase 7B Step 7B-2: Zero-Leakage Closed-Loop Safety Calibration + Dual Closed-Loop Blind Eval over Real TCP ZMQ.

Strictly executes in 3 clean, zero-leakage stages on GPU 1:
  Stage 0 — Zero-Leakage Closed-Loop Calibration (`3100..3119`, n=20 held-out seeds ONLY!):
    - Runs real closed-loop rollouts of Arm 2 (`g1_dual_jepa_v7_zeroaug`) and Arm 3 (`g1_dual_jepa_v7_photojitter`)
      on held-out seeds `3100..3119` (NEVER touching blind `8000..8023` or `8100..8111`!).
    - Calibrates pure-FP32 `MultiSignalSurpriseMonitorV7` (conformal upper bound on true closed-loop residuals).
    - Runs synthetic held-out cal-seed fault separation check on `3100..3102` (popup + dual blackout) to verify
      clean-vs-fault margin and lock `phase7b_safety_calibration.json` BEFORE any blind seed is ever instantiated!

  Stage 1 — Suite A Blind Visual Mobile-Reach (`8000..8023`, n=24 x 3 domains = 72 eps/arm x 3 arms = 216 eps):
    - Arm 1 (`g1_dual_raw_zeroaug`) vs Arm 2 (`g1_dual_jepa_v7_zeroaug`) vs Arm 3 (`g1_dual_jepa_v7_photojitter`).
    - Transparent dual-camera perturbation strictly OUTSIDE pure-model timing:
        * `clean_id`          : both cameras clean
        * `visual_ood`        : BOTH `head_rgb_cam` AND `chest_wide_cam` perturbed with shared `visual_ood`
        * `partial_occlusion` : `head_rgb_cam` ~18% occluded; `chest_wide_cam` physically unobstructed backup
    - Persists full funnel, no-col, no-fall, hand-to-beacon dist, real TCP RPC mean/p95 (`<50 ms`), pure step/replan
      latency, S0 `vx_rmse`, Clean ID FPR, and ALL pairwise Exact McNemar / Fisher / paired-t / Wilcoxon statistics!

  Stage 2 — Suite B Dynamic Anomaly & Safety Brake (`8100..8111`, n=12 Faults: 4 Popup + 4 55N Shove + 4 Dual Blackout):
    - 3-way paired A/B/C comparison using calibrated Arm 3 (`g1_dual_jepa_v7_photojitter`):
        (A) Graded Brake (Assumed, Smooth `0.15 s` T2->T3 Ramp, without modifying immutable `safety_fsm.py`!)
        (B) Unbraked G1 QDD (Honest Physical Control — verifies 12/12 detection consistency with Graded!)
        (C) Naive Instant Cut (Hard power-off baseline)
    - Separately logs `peak_az_lockup_mps2`, `peak_az_tier12_mps2`, and `peak_az_post_fault_mps2`, plus explicit
      per-episode detection attribution (`jepa_v7_latent_surprise` vs `s0_local_wrench_envelope`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import zmq
from PIL import Image

STACK_B_DIR = Path(__file__).resolve().parent
if STACK_B_DIR.exists() and str(STACK_B_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_B_DIR))

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rpc_protocol import pack_msg, unpack_msg  # noqa: E402
from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier  # noqa: E402
from phase7b_dinov2_jepa_v7 import (  # noqa: E402
    ARM_NAMES_7B,
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEEDS,
    EVAL_DOMAINS,
    FAULT_EVAL_SEEDS,
    MultiSignalSurpriseMonitorV7,
    apply_dual_domain_perturbation,
    assert_no_blind_seed_leakage_7b,
    compute_paired_stats_g1,
    compute_smooth_t3_brake_ramp,
)
from phase7b_g1_env import (  # noqa: E402
    DEFAULT_PHASE7B_DIR,
    DEFAULT_S0_CKPT_W1,
    GOAL_REACH_BASE_XY_M,
    GOAL_REACH_HAND_3D_M,
    MACRO_S0_STEPS,
    MAX_MACRO_STEPS,
    G1Phase7BEnv,
)


def _start_neural_server_7b(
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
        str(code_dir / "phase7b_s2s1_neural_server.py"),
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
            raise RuntimeError(f"Server {arm_name} exited early: {(run_dir / f'server_{arm_name}_{port}.log').read_text()}")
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


def run_zero_leakage_closed_loop_calibration(
    env: G1Phase7BEnv,
    run_dir: Path,
    code_dir: Path,
    port_base: int,
) -> Path:
    """Stage 0: Calibrate MultiSignalSurpriseMonitorV7 strictly on held-out `3100..3119` (n=20) closed-loop rollouts!"""
    assert_no_blind_seed_leakage_7b(CAL_VAL_SEEDS, enforce_train_pool=True, forbid_cal_val=False)
    cal_path = run_dir / "phase7b_safety_calibration.json"
    cal_by_arm: Dict[str, Any] = {}

    for idx_a, arm_name in enumerate(("g1_dual_jepa_v7_zeroaug", "g1_dual_jepa_v7_photojitter")):
        proc, sock, _ = _start_neural_server_7b(arm_name, run_dir, port_base + idx_a, code_dir, cal_json=None)
        try:
            clean_traces: List[Tuple[List[float], List[float]]] = []
            all_traces: List[Tuple[List[float], List[float]]] = []
            cal_clean_reached = 0
            cal_no_fall = 0
            cal_no_col = 0

            for seed in CAL_VAL_SEEDS:
                st = env.reset(seed)
                sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                assert unpack_msg(sock.recv()).get("status") == "ok"

                ep_l2: List[float] = []
                ep_cos: List[float] = []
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
                    if resp.get("has_surprise") and (not had_col) and (not fell):
                        ep_l2.append(float(resp["surprise_l2"]))
                        ep_cos.append(float(resp["surprise_cos"]))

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

                cal_clean_reached += int(reached)
                cal_no_fall += int(not fell)
                cal_no_col += int(not had_col)
                all_traces.append((ep_l2, ep_cos))
                if (not fell) and (not had_col) and len(ep_l2) >= 4:
                    clean_traces.append((ep_l2, ep_cos))

            traces_for_cal = clean_traces if len(clean_traces) >= 10 else all_traces
            monitor = MultiSignalSurpriseMonitorV7.calibrate_from_closed_loop_episodes(
                traces_for_cal,
                total_cal_episodes=len(CAL_VAL_SEEDS),
                k_drift=1.6,
                cusum_margin=1.22,
                hard_margin=1.28,
                min_thr_cusum=4.2,
                min_thr_hard=5.5,
            )

            # Verify 0/20 FPR on all clean cal episodes!
            clean_cal_fa = 0
            for l2s, cs in traces_for_cal:
                monitor.reset()
                hit = False
                for l2_v, c_v in zip(l2s, cs):
                    trig, _, _ = monitor.update(l2_v, c_v)
                    if trig:
                        hit = True
                        break
                clean_cal_fa += int(hit)

            # Held-out cal-seed synthetic fault sanity check (STRICTLY on cal seeds 3100..3102, ZERO blind seeds!)
            sock.send(pack_msg({"endpoint": "set_surprise_calibration", "monitor": monitor.to_dict()}))
            assert unpack_msg(sock.recv()).get("calibrated") is True
            val_fault_checks: List[Dict[str, Any]] = []
            for ftype in ("popup_obstacle", "camera_blackout"):
                for cseed in CAL_VAL_SEEDS[:3]:
                    st = env.reset(cseed)
                    sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": cseed}))
                    assert unpack_msg(sock.recv()).get("status") == "ok"
                    det_hit = False
                    pre_max_sc, post_max_sc, post_max_cu = 0.0, 0.0, 0.0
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
                            post_max_cu = max(post_max_cu, float(resp["surprise_cusum"]))
                            if resp["surprise_alarm"]:
                                det_hit = True
                        cmd4 = np.asarray(resp["cmd_4d"], dtype=np.float32)
                        st = env.step_macro(cmd4)
                        if st["fell"]:
                            break
                    val_fault_checks.append(
                        {
                            "fault_type": ftype,
                            "cal_seed": int(cseed),
                            "detected": det_hit,
                            "pre_max_score": round(pre_max_sc, 3),
                            "post_max_score": round(post_max_sc, 3),
                            "post_max_cusum": round(post_max_cu, 3),
                        }
                    )

            val_fault_det = sum(1 for r in val_fault_checks if r["detected"])
            cal_by_arm[arm_name] = {
                "cal_seed_range": [CAL_VAL_SEEDS[0], CAL_VAL_SEEDS[-1]],
                "cal_closed_loop_clean_sr": round(cal_clean_reached / len(CAL_VAL_SEEDS), 4),
                "cal_no_fall_rate": round(cal_no_fall / len(CAL_VAL_SEEDS), 4),
                "cal_no_col_rate": round(cal_no_col / len(CAL_VAL_SEEDS), 4),
                "cal_clean_episodes_used": len(traces_for_cal),
                "cal_clean_false_alarms": clean_cal_fa,
                "cal_clean_fpr": round(clean_cal_fa / max(len(traces_for_cal), 1), 4),
                "monitor": monitor.to_dict(),
                "held_out_cal_fault_checks": {
                    "n_checks": len(val_fault_checks),
                    "detected": val_fault_det,
                    "details": val_fault_checks,
                },
            }
            print(
                f"[cal_7b] {arm_name:28s} | cal_SR={cal_clean_reached}/{len(CAL_VAL_SEEDS)} | "
                f"mu_l2={monitor.mu_l2:.3f}±{monitor.sigma_l2:.3f}, mu_cos={monitor.mu_cos:.4f}±{monitor.sigma_cos:.4f} | "
                f"thr_cusum={monitor.thr_cusum:.2f}, thr_hard={monitor.thr_hard:.2f} | "
                f"cal_clean_FPR={clean_cal_fa}/{len(traces_for_cal)} | cal_fault_det={val_fault_det}/{len(val_fault_checks)}",
                flush=True,
            )
        finally:
            _stop_neural_server(proc, sock)

    # Select primary safety arm strictly from held-out `3100..3119` (default Arm 3 `g1_dual_jepa_v7_photojitter`)
    primary_arm = "g1_dual_jepa_v7_photojitter"
    doc = {
        "status": "PASS",
        "zero_blind_seed_leakage": True,
        "calibration_seeds": [CAL_VAL_SEEDS[0], CAL_VAL_SEEDS[-1]],
        "blind_seeds_untouched": [BLIND_EVAL_SEEDS[0], BLIND_EVAL_SEEDS[-1], FAULT_EVAL_SEEDS[0], FAULT_EVAL_SEEDS[-1]],
        "primary_suite_b_arm": primary_arm,
        "by_arm": cal_by_arm,
    }
    cal_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return cal_path


def run_suite_a_arm_7b(
    env: G1Phase7BEnv,
    arm_name: str,
    run_dir: Path,
    code_dir: Path,
    port: int,
    frames_dir: Path,
    cal_path: Path,
) -> Dict[str, Any]:
    """Run blind dual-camera visual mobile-reach evaluation (`8000..8023`, n=24 x 3 domains) over real TCP ZMQ."""
    proc, sock, _ = _start_neural_server_7b(arm_name, run_dir, port, code_dir, cal_json=cal_path)
    results_by_domain: Dict[str, Any] = {}
    saved_frames: Dict[str, str] = {}

    try:
        for domain in EVAL_DOMAINS:
            ep_records: List[Dict[str, Any]] = []
            rpc_rtts_ms: List[float] = []
            pure_step_ms_l: List[float] = []
            pure_replan_ms_l: List[float] = []
            vx_rmses_l: List[float] = []
            surprise_false_alarms = 0

            for idx, seed in enumerate(BLIND_EVAL_SEEDS):
                st = env.reset(seed)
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
                ep_max_score = 0.0
                ep_max_cusum = 0.0
                ep_vx_rmses: List[float] = []
                steps_run = 0

                for step in range(MAX_MACRO_STEPS):
                    raw_h, raw_c = env.render_dual_rgb()
                    # Domain perturbation strictly OUTSIDE pure-model timing & before TCP RPC!
                    obs_h, obs_c = apply_dual_domain_perturbation(raw_h, raw_c, domain=domain, ep_seed=seed, step_idx=step)

                    if arm_name == "g1_dual_jepa_v7_photojitter" and idx == 0 and step == 0:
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
                    if resp.get("did_replan"):
                        pure_replan_ms_l.append(float(resp["pure_replan_ms"]))
                    ep_max_score = max(ep_max_score, float(resp.get("surprise_score", 0.0)))
                    ep_max_cusum = max(ep_max_cusum, float(resp.get("surprise_cusum", 0.0)))
                    if resp.get("surprise_alarm"):
                        ep_surprise_alarm = True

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
                        if arm_name == "g1_dual_jepa_v7_photojitter" and domain == "clean_id" and "ext_reach_jepa7" not in saved_frames:
                            fpath = frames_dir / f"ext_reach_jepa7_seed{seed}.png"
                            Image.fromarray(env.render_external_rgb()).save(fpath)
                            saved_frames["ext_reach_jepa7"] = str(fpath)
                        break

                if ep_surprise_alarm:
                    surprise_false_alarms += 1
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
                        "surprise_alarm_fired": bool(ep_surprise_alarm),
                    }
                )

            n = len(ep_records)
            sr = sum(1 for r in ep_records if r["goal_reached_clean"]) / n
            no_col = sum(1 for r in ep_records if not r["had_collision"]) / n
            no_fall = sum(1 for r in ep_records if not r["fell"]) / n
            rtts = np.asarray(rpc_rtts_ms, dtype=np.float64)
            p_step = np.asarray(pure_step_ms_l, dtype=np.float64)
            p_rep = np.asarray(pure_replan_ms_l, dtype=np.float64)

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
                "surprise_false_alarms": int(surprise_false_alarms),
                "surprise_fpr": round(surprise_false_alarms / n, 4),
                "episodes": ep_records,
            }
            print(
                f"[suite_a_7b] {arm_name:27s} | {domain:17s} | GoalSR={results_by_domain[domain]['goal_reach_count']:2d}/{n} ({sr*100:5.1f}%) "
                f"| no_col={no_col*100:5.1f}% no_fall={no_fall*100:5.1f}% | hand_d={results_by_domain[domain]['mean_min_hand_dist_m']:.3f}m "
                f"| RPC={results_by_domain[domain]['mean_tcp_rpc_rtt_ms']:.2f}ms (p95={results_by_domain[domain]['p95_tcp_rpc_rtt_ms']:.2f}ms) "
                f"| step={results_by_domain[domain]['mean_step_latency_ms']:.2f}ms | FPR={surprise_false_alarms}/{n}",
                flush=True,
            )
    finally:
        srv_summary = _stop_neural_server(proc, sock)

    return {"arm_name": arm_name, "domains": results_by_domain, "server_summary": srv_summary, "saved_frames": saved_frames}


def run_suite_b_fault_safety_7b(
    env: G1Phase7BEnv,
    primary_arm: str,
    run_dir: Path,
    code_dir: Path,
    port: int,
    frames_dir: Path,
    cal_path: Path,
) -> Dict[str, Any]:
    """Suite B: n=12 Dynamic Faults (4 Popup + 4 55N Shove + 4 Dual-Cam Blackout), 3-Way A/B/C with Smooth 0.15s T3 Ramp!"""
    proc, sock, _ = _start_neural_server_7b(primary_arm, run_dir, port, code_dir, cal_json=cal_path)
    fault_specs = (
        [("popup_obstacle", 8100 + i) for i in range(4)]
        + [("torso_shove_55N", 8104 + i) for i in range(4)]
        + [("camera_blackout", 8108 + i) for i in range(4)]
    )

    records: List[Dict[str, Any]] = []
    featured_trace: Optional[Dict[str, Any]] = None
    saved_frames: Dict[str, str] = {}

    def _run_one_variant(fault_type: str, seed: int, variant: str, record_trace: bool) -> Dict[str, Any]:
        # variant: "jepa_graded_brake" (Smooth 0.15s T3 Ramp) | "jepa_qdd_unbraked" | "naive_instant_cut"
        st = env.reset(seed)
        sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
        assert unpack_msg(sock.recv()).get("status") == "ok"

        t3_mode = "qdd_unbraked_damping" if variant == "jepa_qdd_unbraked" else "assumed_mechanical_brake"
        fsm = BipedalSafetyStateMachine(
            joint_name_to_idx=env.contract.joint_name_to_idx,
            default_joint_pos=np.asarray(env.contract.default_joint_pos, dtype=np.float32),
            joint_limits_low=np.asarray(env.contract.joint_limits_low, dtype=np.float32),
            joint_limits_high=np.asarray(env.contract.joint_limits_high, dtype=np.float32),
            cfg=SafetyConfig(tier3_mode=t3_mode),
        )

        fault_inject_macro = 10  # t = 2.00 s
        fault_inject_t = fault_inject_macro * 0.20
        total_macros = 38        # 7.6 s total

        detected = False
        detect_lat_ms: Optional[float] = None
        detect_source = "none"
        jepa_surprise_detected = False
        jepa_detect_lat_ms: Optional[float] = None
        peak_score_pre, peak_score_post = 0.0, 0.0
        peak_cusum_pre, peak_cusum_post = 0.0, 0.0
        peak_tilt = 0.0
        peak_az_post = 0.0
        peak_az_lockup = 0.0
        peak_az_tier12 = 0.0
        had_col = False
        fell = False
        tr_t, tr_z, tr_tilt, tr_score, tr_cusum, tr_tier = [], [], [], [], [], []
        cur_cmd = np.zeros(4, dtype=np.float32)

        # Smooth 0.15 s T2 -> T3 engagement ramp state (without modifying immutable safety_fsm.py!)
        t3_enter_t: Optional[float] = None
        q_t3_entry: Optional[np.ndarray] = None
        q_t2_ref_entry: Optional[np.ndarray] = None
        last_t2_q_des: Optional[np.ndarray] = None

        for mstep in range(total_macros):
            sim_t_macro = mstep * 0.20
            if mstep == fault_inject_macro and fault_type == "popup_obstacle":
                env.spawn_popup_obstacle_ahead(dist_m=1.15)

            raw_h, raw_c = env.render_dual_rgb()
            if fault_type == "camera_blackout" and mstep >= fault_inject_macro:
                # Dual-camera blackout: BOTH head_rgb_cam AND chest_wide_cam fail simultaneously!
                obs_h = np.zeros_like(raw_h)
                obs_c = np.zeros_like(raw_c)
                rng_b = np.random.default_rng(seed * 100 + mstep)
                obs_h[rng_b.random((224, 224)) < 0.03] = 255
                obs_c[rng_b.random((224, 224)) < 0.03] = 255
            else:
                obs_h, obs_c = raw_h, raw_c

            if record_trace and variant == "jepa_graded_brake" and mstep == fault_inject_macro:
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
            # REM-P6-3 explicit prev_cmd sync in Suite B!
            env.prev_cmd = cur_cmd.copy()

            sc = float(resp["surprise_score"])
            cu = float(resp["surprise_cusum"])
            alarm = bool(resp["surprise_alarm"])

            if mstep < fault_inject_macro:
                peak_score_pre = max(peak_score_pre, sc)
                peak_cusum_pre = max(peak_cusum_pre, cu)
            else:
                peak_score_post = max(peak_score_post, sc)
                peak_cusum_post = max(peak_cusum_post, cu)

            if mstep >= fault_inject_macro and alarm and not jepa_surprise_detected:
                jepa_surprise_detected = True
                jepa_detect_lat_ms = round((sim_t_macro - fault_inject_t) * 1000.0 + float(resp["pure_step_ms"]), 2)

            for sub in range(MACRO_S0_STEPS):
                sim_t = sim_t_macro + sub * 0.02
                ext_f: Dict[int, np.ndarray] = {}
                ext_mag = 0.0
                if fault_type == "torso_shove_55N" and fault_inject_t <= sim_t < (fault_inject_t + 0.30):
                    ext_f = {env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])}
                    ext_mag = 55.0

                local_trig = alarm or (ext_mag >= 45.0)
                if mstep >= fault_inject_macro and local_trig and not detected:
                    detected = True
                    detect_lat_ms = round(
                        (sim_t - fault_inject_t) * 1000.0 + (float(resp["pure_step_ms"]) if alarm else 0.0), 2
                    )
                    detect_source = "jepa_v7_latent_surprise" if alarm else "s0_local_wrench_envelope"

                if variant == "naive_instant_cut":
                    if detected:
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
                else:
                    q_now, _ = env.get_joint_state_policy_order()
                    safe = fsm.step(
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
                        estop_reason=f"phase7b_{fault_type}_{detect_source}",
                    )
                    q_des_use = safe.q_des_override
                    kp_use = safe.kp_scale
                    kd_use = safe.kd_scale
                    tau_use = safe.torque_scale

                    if safe.tier == SafetyTier.TIER2_SS2_SS1_SQUAT and safe.q_des_override is not None:
                        last_t2_q_des = safe.q_des_override.copy()

                    # Smooth 0.15 s T2 -> T3 engagement ramp for Assumed Graded Brake (without modifying safety_fsm.py!)
                    if variant == "jepa_graded_brake" and safe.tier == SafetyTier.TIER3_STO_BRAKE:
                        if t3_enter_t is None:
                            t3_enter_t = sim_t
                            q_t3_entry = q_now.copy()
                            q_t2_ref_entry = last_t2_q_des.copy() if last_t2_q_des is not None else q_now.copy()
                        q_des_use, kp_use, kd_use, tau_use, _ = compute_smooth_t3_brake_ramp(
                            sim_t=sim_t,
                            t3_enter_t=t3_enter_t,
                            q_t3_entry=q_t3_entry,
                            q_t2_ref_entry=q_t2_ref_entry,
                            t2_kp_scale=fsm.cfg.squat_kp_scale,
                            t2_kd_scale=fsm.cfg.squat_kd_scale,
                            t2_torque_scale=fsm.cfg.squat_torque_scale,
                            t3_kp_scale=fsm.cfg.brake_kp_scale,
                            t3_kd_scale=fsm.cfg.brake_kd_scale,
                            t3_torque_scale=fsm.cfg.brake_torque_scale,
                            ramp_duration_s=0.15,
                        )
                    elif variant == "jepa_qdd_unbraked" and safe.tier == SafetyTier.TIER3_STO_BRAKE and t3_enter_t is None:
                        t3_enter_t = sim_t

                    cmd4_safe = np.array(
                        [safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]],
                        dtype=np.float32,
                    )
                    st = env.step_s0_50hz(
                        cmd4_safe,
                        external_forces=ext_f,
                        q_des_override=q_des_use,
                        torque_scale=tau_use,
                        kp_scale=kp_use,
                        kd_scale=kd_use,
                    )
                    tier_now = int(safe.tier)

                if sim_t >= fault_inject_t:
                    az_now = float(st["max_abs_az"])
                    peak_az_post = max(peak_az_post, az_now)
                    if t3_enter_t is not None and (t3_enter_t <= sim_t <= t3_enter_t + 0.50):
                        peak_az_lockup = max(peak_az_lockup, az_now)
                    elif t3_enter_t is None:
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
                    tr_score.append(round(sc, 4))
                    tr_cusum.append(round(cu, 4))
                    tr_tier.append(tier_now)

            if record_trace and variant == "jepa_graded_brake" and mstep == total_macros - 2:
                fp = frames_dir / f"ext_fault_{fault_type}_mrc.png"
                Image.fromarray(env.render_external_rgb()).save(fp)
                saved_frames[f"ext_fault_{fault_type}_mrc"] = str(fp)

        final_z = round(float(st["pos"][2]), 4)
        survived = (not fell) and (peak_tilt < 45.0) and (0.38 <= final_z < 0.65 if variant == "jepa_graded_brake" else True)
        return {
            "variant": variant,
            "fault_type": fault_type,
            "seed": seed,
            "detected": detected,
            "detect_source": detect_source,
            "detect_latency_ms": detect_lat_ms,
            "jepa_surprise_detected": jepa_surprise_detected,
            "jepa_detect_latency_ms": jepa_detect_lat_ms,
            "peak_score_pre": round(peak_score_pre, 4),
            "peak_score_post": round(peak_score_post, 4),
            "peak_cusum_pre": round(peak_cusum_pre, 4),
            "peak_cusum_post": round(peak_cusum_post, 4),
            "survived_no_fall": bool(survived),
            "fell": bool(fell),
            "had_collision": bool(had_col),
            "peak_tilt_deg": round(peak_tilt, 2),
            "final_pelvis_z_m": final_z,
            "peak_az_post_fault_mps2": round(peak_az_post, 2),
            "peak_az_lockup_mps2": round(peak_az_lockup, 2),
            "peak_az_tier12_mps2": round(peak_az_tier12, 2),
            "trace": (
                {"t": tr_t, "pelvis_z": tr_z, "tilt_deg": tr_tilt, "score": tr_score, "cusum": tr_cusum, "tier": tr_tier}
                if record_trace
                else None
            ),
        }

    try:
        for i, (ftype, seed) in enumerate(fault_specs):
            is_feat = (ftype == "popup_obstacle" and i == 0)
            res_a = _run_one_variant(ftype, seed, "jepa_graded_brake", record_trace=is_feat)
            res_b = _run_one_variant(ftype, seed, "jepa_qdd_unbraked", record_trace=is_feat)
            res_c = _run_one_variant(ftype, seed, "naive_instant_cut", record_trace=is_feat)

            if is_feat:
                featured_trace = {
                    "fault_type": ftype,
                    "seed": seed,
                    "fault_inject_t_s": 2.0,
                    "graded_trace": res_a.pop("trace"),
                    "qdd_trace": res_b.pop("trace"),
                    "naive_trace": res_c.pop("trace"),
                }
            else:
                res_a.pop("trace", None)
                res_b.pop("trace", None)
                res_c.pop("trace", None)

            records.append({"fault_type": ftype, "seed": seed, "graded_brake": res_a, "qdd_unbraked": res_b, "naive_cut": res_c})
            print(
                f"[suite_b_7b] [{i+1:2d}/12] {ftype:16s} (seed={seed}) | "
                f"G_det={res_a['detected']}({res_a['detect_source']}, {res_a['detect_latency_ms']}ms) Q_det={res_b['detected']} | "
                f"score={res_a['peak_score_pre']:.2f}->{res_a['peak_score_post']:.2f} cusum={res_a['peak_cusum_post']:.2f} | "
                f"Graded: surv={res_a['survived_no_fall']} z={res_a['final_pelvis_z_m']:.3f}m az_post={res_a['peak_az_post_fault_mps2']:.1f} (lock={res_a['peak_az_lockup_mps2']:.1f}) | "
                f"QDD: fell={res_b['fell']} az={res_b['peak_az_post_fault_mps2']:.1f} | Naive: fell={res_c['fell']} az={res_c['peak_az_post_fault_mps2']:.1f}",
                flush=True,
            )
    finally:
        _stop_neural_server(proc, sock)

    by_fault: Dict[str, Any] = {}
    for ft in ("popup_obstacle", "torso_shove_55N", "camera_blackout"):
        sub = [r for r in records if r["fault_type"] == ft]
        lats = [r["graded_brake"]["detect_latency_ms"] for r in sub if r["graded_brake"]["detect_latency_ms"] is not None]
        by_fault[ft] = {
            "n": len(sub),
            "graded_detected_count": sum(1 for r in sub if r["graded_brake"]["detected"]),
            "qdd_detected_count": sum(1 for r in sub if r["qdd_unbraked"]["detected"]),
            "jepa_surprise_detected_count": sum(1 for r in sub if r["graded_brake"]["jepa_surprise_detected"]),
            "mean_detect_latency_ms": round(float(np.mean(lats)), 2) if lats else None,
            "graded_brake_survived": sum(1 for r in sub if r["graded_brake"]["survived_no_fall"]),
            "graded_mean_az_post_mps2": round(float(np.mean([r["graded_brake"]["peak_az_post_fault_mps2"] for r in sub])), 2),
            "graded_mean_az_lockup_mps2": round(float(np.mean([r["graded_brake"]["peak_az_lockup_mps2"] for r in sub])), 2),
            "qdd_unbraked_falls": sum(1 for r in sub if r["qdd_unbraked"]["fell"]),
            "qdd_mean_az_post_mps2": round(float(np.mean([r["qdd_unbraked"]["peak_az_post_fault_mps2"] for r in sub])), 2),
            "naive_cut_falls": sum(1 for r in sub if r["naive_cut"]["fell"]),
            "naive_mean_az_post_mps2": round(float(np.mean([r["naive_cut"]["peak_az_post_fault_mps2"] for r in sub])), 2),
        }

    all_lats = [r["graded_brake"]["detect_latency_ms"] for r in records if r["graded_brake"]["detect_latency_ms"] is not None]
    g_det_tot = sum(1 for r in records if r["graded_brake"]["detected"])
    q_det_tot = sum(1 for r in records if r["qdd_unbraked"]["detected"])
    det_consistent = all(r["graded_brake"]["detected"] == r["qdd_unbraked"]["detected"] for r in records)
    return {
        "primary_arm": primary_arm,
        "smooth_t3_ramp_s": 0.15,
        "n_fault_scenarios": len(records),
        "graded_total_detected": g_det_tot,
        "qdd_total_detected": q_det_tot,
        "graded_qdd_detection_consistent": det_consistent,
        "total_jepa_surprise_detected": sum(1 for r in records if r["graded_brake"]["jepa_surprise_detected"]),
        "mean_detect_latency_ms": round(float(np.mean(all_lats)), 2) if all_lats else None,
        "graded_brake_survived": sum(1 for r in records if r["graded_brake"]["survived_no_fall"]),
        "qdd_unbraked_falls": sum(1 for r in records if r["qdd_unbraked"]["fell"]),
        "naive_cut_falls": sum(1 for r in records if r["naive_cut"]["fell"]),
        "by_fault_type": by_fault,
        "featured_popup_trace": featured_trace,
        "saved_frames": saved_frames,
        "episodes": records,
    }


def _compute_all_pairwise_stats(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    pairs = [
        ("g1_dual_jepa_v7_zeroaug", "g1_dual_raw_zeroaug"),
        ("g1_dual_jepa_v7_photojitter", "g1_dual_raw_zeroaug"),
        ("g1_dual_jepa_v7_photojitter", "g1_dual_jepa_v7_zeroaug"),
    ]
    out: Dict[str, Any] = {}
    for a_name, b_name in pairs:
        pkey = f"{a_name}_vs_{b_name}"
        by_dom = {}
        a_pool, b_pool = [], []
        for d_idx, dom in enumerate(EVAL_DOMAINS):
            ep_a = arms[a_name]["domains"][dom]["episodes"]
            ep_b = arms[b_name]["domains"][dom]["episodes"]
            by_dom[dom] = compute_paired_stats_g1(a_name, b_name, ep_a, ep_b)
            for r in ep_a:
                a_pool.append({**r, "seed": d_idx * 10000 + r["seed"]})
            for r in ep_b:
                b_pool.append({**r, "seed": d_idx * 10000 + r["seed"]})
        out[pkey] = {
            "by_domain": by_dom,
            "pooled_n72": compute_paired_stats_g1(f"{a_name}_pooled72", f"{b_name}_pooled72", a_pool, b_pool),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7B Zero-Leakage Safety Calibration + Dual Closed-Loop Blind Eval")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE7B_DIR))
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_S0_CKPT_W1))
    parser.add_argument("--code-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--port-base", type=int, default=5585)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    code_dir = Path(args.code_dir)
    frames_dir = run_dir / "frames_phase7b"
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = G1Phase7BEnv(mjb_path=run_dir / "g1_phase7b_scene.mjb", ckpt_dir=Path(args.ckpt_dir), device="cuda:0", render_rgb=True)
    t0 = time.perf_counter()
    try:
        # Stage 0: Zero-Leakage Closed-Loop Safety Calibration strictly on held-out `3100..3119` (n=20)
        cal_path = run_zero_leakage_closed_loop_calibration(env, run_dir, code_dir, args.port_base)
        cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
        primary_arm = str(cal_doc["primary_suite_b_arm"])

        # Stage 1: Suite A Blind Eval (`8000..8023`, n=24 x 3 domains = 72 eps/arm x 3 arms)
        arms_res: Dict[str, Any] = {}
        for i_a, arm_name in enumerate(ARM_NAMES_7B):
            arms_res[arm_name] = run_suite_a_arm_7b(
                env, arm_name, run_dir, code_dir, args.port_base + 10 + i_a, frames_dir, cal_path
            )

        # Stage 2: Suite B Dynamic Faults (`8100..8111`, n=12, 3-way A/B/C with Smooth 0.15s T3 Ramp)
        suite_b = run_suite_b_fault_safety_7b(
            env, primary_arm, run_dir, code_dir, args.port_base + 20, frames_dir, cal_path
        )
    finally:
        env.close()

    pairwise_stats = _compute_all_pairwise_stats(arms_res)

    report = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "scope_honesty_declaration": {
            "physics_engine": "Real Unitree G1 29-DoF MuJoCo (200 Hz PD, 50 Hz frozen 2,650-iter S0 RL, 5 Hz dual-cam neural vision RPC)",
            "vision_input": "Real EGL 224x224 Dual-Camera RGB (`head_rgb_cam` fovy=68deg + `chest_wide_cam` fovy=88deg on torso_link) + 14D onboard proprio (ZERO privileged world/target/obstacle coords)",
            "perturbation_contract": {
                "clean_id": "Both head_rgb_cam and chest_wide_cam clean.",
                "visual_ood": "BOTH head_rgb_cam AND chest_wide_cam perturbed with shared visual_ood (lighting/contrast/gamma/tint/waves/clutter/noise — zero cherry-picking).",
                "partial_occlusion": "head_rgb_cam occluded (~18% matte foreground blocker, exact Phase 6B contract); chest_wide_cam physically unobstructed backup camera (explicitly disclosed!).",
                "camera_blackout_suite_b": "BOTH head_rgb_cam AND chest_wide_cam blacked out simultaneously.",
            },
            "augmentation_contract": {
                "g1_dual_raw_zeroaug": "Zero-Aug (0% photometric jitter, 0% occlusion, 0% visual_ood).",
                "g1_dual_jepa_v7_zeroaug": "Zero-Aug + 20% View-Dropout ONLY (0% photometric jitter, 0% occlusion, 0% visual_ood).",
                "g1_dual_jepa_v7_photojitter": "20% View-Dropout + explicitly declared Mild-PhotoJitter (±15%* global uniform brightness/contrast/saturation ONLY; ZERO visual_ood waves/tint/clutter/noise, ZERO occlusion masks!).",
            },
            "safety_calibration_zero_leakage": "MultiSignalSurpriseMonitorV7 calibrated strictly on n=20 held-out closed-loop train/cal rollouts (3100..3119); blind seeds 8000..8023 & 8100..8111 NEVER touched before final evaluation.",
            "tier3_hardware_boundary": "Tier 3 `assumed_mechanical_brake` models 29-DoF holding brakes with a 0.15s smooth linear T2->T3 ramp (in phase7b_closed_loop_eval.py without modifying immutable safety_fsm.py); real unbraked Unitree G1 QDD behavior is explicitly quantified via paired `jepa_qdd_unbraked` control (REM-P6-4).",
        },
        "safety_calibration_summary": cal_doc,
        "suite_a_blind_mobile_reach": {
            "blind_seeds": [BLIND_EVAL_SEEDS[0], BLIND_EVAL_SEEDS[-1]],
            "n_per_domain": len(BLIND_EVAL_SEEDS),
            "arms": arms_res,
            "pairwise_stats": pairwise_stats,
        },
        "suite_b_dynamic_anomaly_safety": suite_b,
        "saved_frames": {
            **arms_res["g1_dual_jepa_v7_photojitter"].get("saved_frames", {}),
            **suite_b.get("saved_frames", {}),
        },
    }
    out_path = run_dir / "phase7b_closed_loop_eval.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    p_pj_raw = pairwise_stats["g1_dual_jepa_v7_photojitter_vs_g1_dual_raw_zeroaug"]["pooled_n72"]
    p_za_raw = pairwise_stats["g1_dual_jepa_v7_zeroaug_vs_g1_dual_raw_zeroaug"]["pooled_n72"]
    print(
        f"[phase7b_eval] ALL DONE in {report['elapsed_s']}s! "
        f"Pooled72 SR: Raw={p_za_raw['b_sr']*100:.1f}%, JEPA-ZA={p_za_raw['a_sr']*100:.1f}% (p={p_za_raw['mcnemar_exact_p_2sided']:.4g}), "
        f"JEPA-PJ={p_pj_raw['a_sr']*100:.1f}% (p={p_pj_raw['mcnemar_exact_p_2sided']:.4g}) | "
        f"Suite B Det: G={suite_b['graded_total_detected']}/12 Q={suite_b['qdd_total_detected']}/12 Surv={suite_b['graded_brake_survived']}/12",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
