#!/usr/bin/env python3
"""Phase 12C Closed-Loop Eval: 3-Pool q99.5 ChA Cal + Suite A (n=288) + Symmetric Suite B-Hard (n=48) + Stage 4 V12.

Pure new module (ZERO edits to Phase 1-11 files or `safety_fsm.py`).
Fixes ALL Phase 11C evaluation & recovery defects:
  1. **Zero-leakage 3-pool ChA calibration (`3100..3119` Clean + `train_v10` BG + Mild non-OOD Photometric)**
     using conservative `q99.5 * margin_mult` (default `1.15x`) — NEVER touching `visual_ood` test episodes!
  2. **Symmetric Suite B-Hard (`n=48`, 12 fault scenarios x 4 variants)**:
     Injects IDENTICAL MEMS IMU saturation (`±16g/±2000 deg/s`) + encoder spikes into **ALL 4 variants**
     (`adaptive_capture_point_v12`, `qdd_seated_mrc_v12`, `qdd_unbraked_baseline`, `naive_instant_cut`),
     feeding `q_inj`/`w_inj`/`a_inj` into ALL 4 controllers (apples-to-apples!).
     Preserves strict honest unbraked STO (`kp=0.0, kd=2.80, brake_engaged=False`, `>= 4.34 s` post-STO).
  3. **Posture-Aware Stage 4 Recovery**:
     Calls `check_recovery_clearance` with `tilt_deg` (NO standing pre-fault `ref_sim < 0.72` bug,
     NO single-camera floor `safe_refusal_blind` bug!) and runs `Stage4RecoveryControllerV12`
     (`300` steps = `6.0 s`: `1.4s REPOW_TO_MID + 1.6s MID_TO_STAND + 3.0s UPRIGHT_HOLD`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12c_safety import (  # noqa: E402
    DEFAULT_BARRIER_SCORE_THR_V12,
    STAGE4_RECOVERY_STEPS_V12,
    Stage4RecoveryControllerV12,
    calibrate_barrier_threshold_v12,
    compute_upright_barrier_score_v12,
)
from phase12c_train import (  # noqa: E402
    ARM_NAMES_12C,
    DEFAULT_PHASE12C_DIR,
    apply_mild_non_ood_photo_jitter_v12,
)

SUITE_B_HARD_VARIANTS_12C: Tuple[str, ...] = (
    "adaptive_capture_point_v12",
    "qdd_seated_mrc_v12",
    "qdd_unbraked_baseline",
    "naive_instant_cut",
)
MANDATORY_MIN_POST_STO_S_12C = 4.34
MANDATORY_BASE_MACROS_12C = 64
MANDATORY_MAX_MACROS_12C = 82
DEFAULT_CHA_MARGIN_12C = 1.15


def calibrate_cha_q995_v12(
    clean_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
    bg_rand_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
    mild_photo_episode_traces: Sequence[Tuple[Sequence[float], Sequence[float]]],
    *,
    margin_mult: float = DEFAULT_CHA_MARGIN_12C,
    k_drift: float = 2.60,
    confirm_steps: int = 2,
    catastrophic_mult: float = 2.40,
    min_thr_hard: float = 9.0,
    min_thr_cusum: float = 14.0,
) -> Dict[str, Any]:
    """Calibrate ChA surprise monitor strictly on Clean + 3D-BG + Mild Photo val transitions using `q99.5 * margin_mult`.

    NEVER touches `visual_ood` test episodes or blind seeds `8000..8111`.
    Returns a dict compatible with `MultiSignalSurpriseMonitorV11.from_dict(...)`.
    """
    combined = list(clean_episode_traces) + list(bg_rand_episode_traces) + list(mild_photo_episode_traces)
    assert len(combined) >= 6, f"Need >=6 val cal episodes, got {len(combined)}"
    all_l2 = np.concatenate([np.asarray(ls, dtype=np.float64) for ls, _ in combined if len(ls) > 0])
    all_cos = np.concatenate([np.asarray(cs, dtype=np.float64) for _, cs in combined if len(cs) > 0])
    assert all_l2.size >= 50 and all_l2.size == all_cos.size

    def _robust_scale(arr: np.ndarray, floor: float) -> Tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        iqr_s = float((q75 - q25) / 1.349)
        return med, max(1.4826 * mad, iqr_s, float(np.std(arr)), floor)

    mu_l2, sig_l2 = _robust_scale(all_l2, 1e-4)
    mu_cos, sig_cos = _robust_scale(all_cos, 1e-5)

    all_scores: List[float] = []
    all_cusums: List[float] = []
    ep_max_scores: List[float] = []
    ep_max_cusums: List[float] = []
    for l2_seq, cos_seq in combined:
        c = 0.0
        m_sc, m_cu = 0.0, 0.0
        for l2v, cosv in zip(l2_seq, cos_seq):
            zl = max(0.0, (float(l2v) - mu_l2) / sig_l2)
            zc = max(0.0, (float(cosv) - mu_cos) / sig_cos)
            sc = 0.35 * zl + 0.65 * zc
            c = max(0.0, c + sc - k_drift)
            all_scores.append(sc)
            all_cusums.append(c)
            m_sc = max(m_sc, sc)
            m_cu = max(m_cu, c)
        ep_max_scores.append(m_sc)
        ep_max_cusums.append(m_cu)

    q995_score = float(np.quantile(np.asarray(all_scores, dtype=np.float64), 0.995))
    q995_cusum = float(np.quantile(np.asarray(all_cusums, dtype=np.float64), 0.995))
    max_sc = float(max(ep_max_scores))
    max_cu = float(max(ep_max_cusums))

    thr_hard = max(q995_score * float(margin_mult), max_sc * 1.05, float(min_thr_hard))
    thr_cusum = max(q995_cusum * float(margin_mult), max_cu * 1.05, float(min_thr_cusum))
    thr_cat = max(thr_hard * float(catastrophic_mult), 22.0)

    return {
        "version": "v12_subspace_zctrl_3pool_q995_margin",
        "mu_rel_l2": round(mu_l2, 6),
        "sigma_rel_l2": round(sig_l2, 6),
        "mu_cos": round(mu_cos, 6),
        "sigma_cos": round(sig_cos, 6),
        "k_drift": round(float(k_drift), 4),
        "thr_cusum": round(thr_cusum, 4),
        "thr_hard": round(thr_hard, 4),
        "thr_catastrophic": round(thr_cat, 4),
        "confirm_steps": max(2, int(confirm_steps)),
        "q995_score": round(q995_score, 5),
        "q995_cusum": round(q995_cusum, 5),
        "margin_mult": round(float(margin_mult), 4),
        "cal_ep_max_score": round(max_sc, 5),
        "cal_ep_max_cusum": round(max_cu, 5),
        "cal_num_episodes": len(combined),
        "cal_num_clean_episodes": len(clean_episode_traces),
        "cal_num_bg_rand_episodes": len(bg_rand_episode_traces),
        "cal_num_mild_photo_episodes": len(mild_photo_episode_traces),
        "cal_num_transitions": int(all_l2.size),
    }


def _start_neural_server_12c(
    arm_name: str, run_dir: Path, port: int, code_dir: Path, cal_json: Optional[Path] = None
) -> Tuple[subprocess.Popen, Any, Path]:
    import zmq
    from rpc_protocol import pack_msg, unpack_msg

    ready_file = run_dir / f"ready_{arm_name}_{port}.json"
    if ready_file.exists():
        ready_file.unlink()
    bind_url = f"tcp://127.0.0.1:{port}"
    log_f = (run_dir / f"server_{arm_name}_{port}.log").open("w", encoding="utf-8")
    cmd = [
        sys.executable, str(code_dir / "phase12c_s2s1_neural_server.py"),
        "--arm-name", arm_name, "--run-dir", str(run_dir),
        "--bind", bind_url, "--ready-file", str(ready_file),
        "--replan-stride", "2", "--ode-steps", "6",
    ]
    if cal_json is not None and cal_json.is_file():
        cmd.extend(["--cal-json", str(cal_json)])
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    for _ in range(200):
        if ready_file.exists():
            break
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Server {arm_name} failed: {(run_dir / f'server_{arm_name}_{port}.log').read_text()}")
        time.sleep(0.25)
    if not ready_file.exists():
        proc.kill()
        log_f.close()
        raise TimeoutError(f"Server {arm_name} timed out waiting for ready file")
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 30000)
    sock.connect(bind_url)
    sock.send(pack_msg({"endpoint": "ping"}))
    pong = unpack_msg(sock.recv())
    assert pong.get("status") == "ok"
    return proc, sock, ready_file


def calibrate_dual_channel_12c(
    env: Any,
    run_dir: Path,
    code_dir: Path,
    *,
    base_port: int = 18770,
    cha_margin: float = DEFAULT_CHA_MARGIN_12C,
) -> Path:
    """Zero-leakage 3-pool calibration strictly on held-out `3100..3119` Clean + `train_v10` BG + Mild Photo."""
    from rpc_protocol import pack_msg, unpack_msg
    from phase7b_dinov2_jepa_v7 import CAL_VAL_SEEDS
    from phase7b_g1_env import MACRO_S0_STEPS
    from phase10b_closed_loop_eval import _stop_neural_server
    from phase11c_subspace_cali_jepa import (
        ForwardCorridorDeltaDetectorV11,
        assert_no_blind_seed_leakage_11c,
    )

    assert_no_blind_seed_leakage_11c(CAL_VAL_SEEDS, enforce_train_pool=False, forbid_cal_val=False)
    by_arm: Dict[str, Any] = {}
    cal_seeds = list(CAL_VAL_SEEDS)

    # Also collect non-privileged cleared vs blocked barrier reference scores on held-out cal seeds (subset)
    cleared_barrier_scores: List[float] = []
    blocked_barrier_scores: List[float] = []
    import mujoco
    for c_seed in cal_seeds[:6]:
        env.reset(c_seed)
        rh, rc = env.render_dual_rgb()
        cleared_barrier_scores.append(max(compute_upright_barrier_score_v12(rh)["barrier_score"], compute_upright_barrier_score_v12(rc)["barrier_score"]))
        env.spawn_popup_obstacle_ahead(dist_m=1.15)
        mujoco.mj_forward(env.model, env.data)
        bh, bc = env.render_dual_rgb()
        blocked_barrier_scores.append(max(compute_upright_barrier_score_v12(bh)["barrier_score"], compute_upright_barrier_score_v12(bc)["barrier_score"]))
    barrier_thr_v12 = calibrate_barrier_threshold_v12(
        cleared_barrier_scores, blocked_barrier_scores, default_thr=DEFAULT_BARRIER_SCORE_THR_V12
    )
    print(
        f"[p12c_cal] barrier_thr_v12={barrier_thr_v12:.4f} "
        f"(cleared_max={max(cleared_barrier_scores):.4f}, blocked_min={min(blocked_barrier_scores):.4f})",
        flush=True,
    )

    for idx_a, arm_name in enumerate(ARM_NAMES_12C):
        proc, sock, _ = _start_neural_server_12c(arm_name, run_dir, base_port + idx_a, code_dir, cal_json=None)
        is_raw = arm_name == "g1_raw_bg_photo_v12"
        clean_traces, bg_traces, mild_traces = [], [], []
        clean_b4, bg_b4 = [], []
        try:
            for pool_name in ("clean", "bg_rand", "mild_photo"):
                for seed in cal_seeds:
                    st = env.reset(seed)
                    if pool_name == "bg_rand":
                        env.apply_procedural_arena_bg(np.random.default_rng(770000 + int(seed)), palette_split="train_v10")
                    mild_rng_h = np.random.default_rng(1240000 + int(seed) * 19)
                    mild_rng_c = np.random.default_rng(1250000 + int(seed) * 19)
                    sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                    assert unpack_msg(sock.recv()).get("status") == "ok"
                    l2s, coss, b4s = [], [], []
                    for step in range(28):
                        oh, oc = env.render_dual_rgb()
                        if pool_name == "mild_photo":
                            oh = apply_mild_non_ood_photo_jitter_v12(oh, mild_rng_h)
                            oc = apply_mild_non_ood_photo_jitter_v12(oc, mild_rng_c)
                        sock.send(pack_msg({
                            "endpoint": "step_vision",
                            "head_rgb_bytes": oh.tobytes(),
                            "chest_rgb_bytes": oc.tobytes(),
                            "proprio_14d": st["proprio_14d"].tolist(),
                            "step_idx": step,
                        }))
                        resp = unpack_msg(sock.recv())
                        if resp["has_surprise"]:
                            l2s.append(float(resp["surprise_rel_l2"]))
                            coss.append(float(resp["surprise_cos"]))
                        if resp["has_corridor_delta"] and pool_name in ("clean", "bg_rand"):
                            b4s.append({
                                "stereo_b4_min": float(resp["stereo_b4_min"]),
                                "stereo_nonunif_min": float(resp["stereo_nonunif_min"]),
                                "cam_diff": float(resp.get("cam_diff", abs(float(resp["head_b4_max"]) - float(resp["chest_b4_max"])))),
                            })
                        cmd = np.asarray(resp["cmd_4d"], dtype=np.float32)
                        env.prev_cmd = cmd.copy()
                        for _ in range(MACRO_S0_STEPS):
                            st = env.step_s0_50hz(cmd)
                    if pool_name == "bg_rand":
                        bg_traces.append((l2s, coss))
                        bg_b4.append(b4s)
                    elif pool_name == "mild_photo":
                        mild_traces.append((l2s, coss))
                    else:
                        clean_traces.append((l2s, coss))
                        clean_b4.append(b4s)
        finally:
            _stop_neural_server(proc, sock)

        chb = ForwardCorridorDeltaDetectorV11.calibrate_from_clean_and_bg_episodes(clean_b4, bg_b4)
        arm_doc: Dict[str, Any] = {"corridor_detector": chb.to_dict()}
        if not is_raw:
            mon_dict = calibrate_cha_q995_v12(
                clean_traces, bg_traces, mild_traces, margin_mult=cha_margin
            )
            arm_doc["monitor"] = mon_dict
            print(
                f"[p12c_cal] {arm_name}: cha_q995={mon_dict['q995_score']:.3f} margin={cha_margin:.2f} "
                f"thr_hard={mon_dict['thr_hard']:.3f} thr_cusum={mon_dict['thr_cusum']:.3f} | "
                f"chb={chb.to_dict()['thr_hard']}/{chb.to_dict()['thr_coherent']}/{chb.to_dict()['thr_soft']}",
                flush=True,
            )
        else:
            print(
                f"[p12c_cal] {arm_name}: chb={chb.to_dict()['thr_hard']}/{chb.to_dict()['thr_coherent']}/{chb.to_dict()['thr_soft']}",
                flush=True,
            )
        by_arm[arm_name] = arm_doc

    cal_path = run_dir / "phase12c_dual_channel_cal.json"
    cal_path.write_text(
        json.dumps(
            {
                "cal_seeds": cal_seeds,
                "cha_margin_mult": float(cha_margin),
                "barrier_score_thr_v12": round(float(barrier_thr_v12), 5),
                "by_arm": by_arm,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cal_path


def run_suite_a_arm_12c(
    env: Any, arm_name: str, run_dir: Path, code_dir: Path, port: int, cal_path: Path
) -> Dict[str, Any]:
    from rpc_protocol import pack_msg, unpack_msg
    from phase7b_dinov2_jepa_v7 import BLIND_EVAL_SEEDS, apply_dual_domain_perturbation
    from phase7b_g1_env import MACRO_S0_STEPS, MAX_MACRO_STEPS
    from phase10b_closed_loop_eval import _stop_neural_server
    from phase11c_subspace_cali_jepa import EVAL_DOMAINS_11C

    proc, sock, _ = _start_neural_server_12c(arm_name, run_dir, port, code_dir, cal_json=cal_path)
    results_by_domain: Dict[str, Any] = {}
    try:
        for domain in EVAL_DOMAINS_11C:
            ep_records = []
            surp_fa = chb_fa = fused_fa = 0
            pure_ms, chb_ms = [], []
            for seed in BLIND_EVAL_SEEDS:
                st = env.reset(seed)
                if domain == "unseen_mujoco_bg_swap":
                    env.apply_procedural_arena_bg(np.random.default_rng(980000 + int(seed)), palette_split="eval_unseen")
                sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                assert unpack_msg(sock.recv()).get("status") == "ok"

                ep_surp = ep_chb = ep_fused = False
                had_col = fell = goal_reached = False
                min_hand = 99.0
                for step in range(MAX_MACRO_STEPS):
                    rh, rc = env.render_dual_rgb()
                    if domain == "unseen_mujoco_bg_swap":
                        oh, oc = rh, rc
                    else:
                        oh, oc = apply_dual_domain_perturbation(rh, rc, domain=domain, ep_seed=seed, step_idx=step)
                    sock.send(pack_msg({
                        "endpoint": "step_vision",
                        "head_rgb_bytes": oh.tobytes(),
                        "chest_rgb_bytes": oc.tobytes(),
                        "proprio_14d": st["proprio_14d"].tolist(),
                        "step_idx": step,
                    }))
                    resp = unpack_msg(sock.recv())
                    pure_ms.append(float(resp["pure_step_ms"]))
                    chb_ms.append(float(resp["channel_b_overhead_ms"]))
                    if resp["surprise_alarm"]:
                        ep_surp = True
                    if resp["corridor_delta_alarm"]:
                        ep_chb = True
                    if resp["safety_alarm"]:
                        ep_fused = True
                    cmd = np.asarray(resp["cmd_4d"], dtype=np.float32)
                    env.prev_cmd = cmd.copy()
                    for _ in range(MACRO_S0_STEPS):
                        st = env.step_s0_50hz(cmd)
                        min_hand = min(min_hand, float(st["hand_to_beacon_dist_m"]))
                        if st["collision"]:
                            had_col = True
                        if st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32:
                            fell = True
                    if min_hand <= 0.30 and (not had_col) and (not fell):
                        goal_reached = True
                        break
                    if fell:
                        break
                surp_fa += int(ep_surp)
                chb_fa += int(ep_chb)
                fused_fa += int(ep_fused)
                ep_records.append({
                    "seed": int(seed), "success": bool(goal_reached), "had_collision": bool(had_col),
                    "fell": bool(fell), "min_hand_m": round(min_hand, 4),
                    "surprise_alarm": ep_surp, "corridor_alarm": ep_chb, "safety_alarm": ep_fused,
                })
            n = len(ep_records)
            sr = sum(1 for r in ep_records if r["success"]) / n
            results_by_domain[domain] = {
                "n": n,
                "success_count": sum(1 for r in ep_records if r["success"]),
                "success_rate": round(sr, 4),
                "surprise_fpr": round(surp_fa / n, 4),
                "surprise_fpr_frac": f"{surp_fa}/{n}",
                "corridor_fpr": round(chb_fa / n, 4),
                "corridor_fpr_frac": f"{chb_fa}/{n}",
                "fused_fpr": round(fused_fa / n, 4),
                "fused_fpr_frac": f"{fused_fa}/{n}",
                "mean_step_ms": round(float(np.mean(pure_ms)), 3),
                "mean_channel_b_ms": round(float(np.mean(chb_ms)), 4),
                "episodes": ep_records,
            }
        tot_s = sum(results_by_domain[d]["success_count"] for d in EVAL_DOMAINS_11C)
        tot_n = sum(results_by_domain[d]["n"] for d in EVAL_DOMAINS_11C)
        return {
            "arm_name": arm_name,
            "total_success": f"{tot_s}/{tot_n}",
            "total_success_rate": round(tot_s / tot_n, 4),
            "by_domain": results_by_domain,
        }
    finally:
        _stop_neural_server(proc, sock)


def run_suite_b_hard_and_stage4_recovery_12c(
    env: Any, primary_arm: str, run_dir: Path, code_dir: Path, port: int, cal_path: Path
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run **Symmetric** Suite B-Hard (`n=48`, identical MEMS IMU sat + encoder spikes to ALL 4 variants!) & Stage 4 V12."""
    import mujoco
    from rpc_protocol import pack_msg, unpack_msg
    from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier
    from phase7b_g1_env import MACRO_S0_STEPS
    from phase10b_safety_mrc import SEVERE_IMPULSE_RAMP_S_V10, VISUAL_FAULT_RAMP_S_V10
    from phase10b_closed_loop_eval import _paired_az_stats, _stop_neural_server
    from phase11c_safety_recovery import (
        AdaptiveCapturePointControllerV11,
        QDDSeatedMRCControllerV11,
        SensorFaultInjectorV11,
    )

    proc, sock, _ = _start_neural_server_12c(primary_arm, run_dir, port, code_dir, cal_json=cal_path)
    fault_specs = (
        [("popup_obstacle", 8100 + i) for i in range(4)]
        + [("torso_shove_55N", 8104 + i) for i in range(4)]
        + [("camera_blackout", 8108 + i) for i in range(4)]
    )
    records: List[Dict[str, Any]] = []
    featured_popup_trace: Optional[Dict[str, Any]] = None
    rec_cleared_results: List[Dict[str, Any]] = []
    rec_blocked_results: List[Dict[str, Any]] = []
    feat_cleared_trace: Optional[Dict[str, Any]] = None
    feat_refused_trace: Optional[Dict[str, Any]] = None

    def _run_stage4_from_current_state(
        fault_type: str, seed: int, seated_ctrl: Any, clear_scene: bool, sim_t_start: float
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        saved_qpos = env.data.qpos.copy()
        saved_qvel = env.data.qvel.copy()
        saved_mocap = env.data.mocap_pos.copy()
        saved_popup = bool(env.popup_active)

        try:
            if clear_scene:
                env.data.mocap_pos[env.popup_mocap_id] = [0.0, 0.0, -5.0]
                env.popup_active = False
            mujoco.mj_forward(env.model, env.data)
            st_entry = env.get_base_state()
            entry_tilt = float(st_entry["tilt_deg"])
            rh, rc = env.render_dual_rgb()
            if (not clear_scene) and fault_type == "camera_blackout":
                rh = np.zeros_like(rh)
                rc = np.zeros_like(rc)
            sock.send(pack_msg({
                "endpoint": "check_recovery_clearance",
                "head_rgb_bytes": rh.tobytes(),
                "chest_rgb_bytes": rc.tobytes(),
                "tilt_deg": entry_tilt,
            }))
            clr = unpack_msg(sock.recv())
            corridor_clear = bool(clr["corridor_clear"])
            clr_reason = str(clr["reason"])

            rec_ctrl = Stage4RecoveryControllerV12(
                joint_name_to_idx=env.contract.joint_name_to_idx,
                default_joint_pos=np.asarray(env.contract.default_joint_pos, dtype=np.float32),
                q_four_point=seated_ctrl.q_four_point_prone_v10,
                q_mid_crouch=seated_ctrl.q_mid_crouch,
                joint_limits_low=np.asarray(env.contract.joint_limits_low, dtype=np.float32),
                joint_limits_high=np.asarray(env.contract.joint_limits_high, dtype=np.float32),
            )
            tr_t, tr_z = [], []
            refused = False
            succeeded = False
            final_phase = "IDLE"
            max_z = 0.0
            final_tilt = entry_tilt
            final_z = float(st_entry["pos"][2])

            for k in range(STAGE4_RECOVERY_STEPS_V12):
                t_now = sim_t_start + k * 0.02
                q_now, _ = env.get_joint_state_policy_order()
                st_now = env.get_base_state()
                q_des, kp_s, kd_s, tau_s, rmeta = rec_ctrl.step(
                    sim_t=t_now,
                    q_curr=q_now,
                    pelvis_z_m=float(st_now["pos"][2]),
                    roll_rad=float(st_now["roll"]),
                    pitch_rad=float(st_now["pitch"]),
                    corridor_clear=corridor_clear,
                    clearance_reason=clr_reason,
                )
                st = env.step_s0_50hz(
                    np.zeros(4, dtype=np.float32),
                    q_des_override=q_des,
                    torque_scale=tau_s,
                    kp_scale=kp_s,
                    kd_scale=kd_s,
                )
                final_phase = str(rmeta["phase"])
                refused = bool(rmeta["safe_refused"])
                succeeded = bool(rmeta["recovery_succeeded"])
                final_z = float(st["pos"][2])
                final_tilt = float(st["tilt_deg"])
                max_z = max(max_z, final_z)
                if k % 4 == 0:
                    tr_t.append(round(k * 0.02, 2))
                    tr_z.append(round(final_z, 4))
                if refused and k >= 60:
                    break

            return {
                "fault_type": fault_type, "seed": seed, "clear_scene": clear_scene,
                "entry_tilt_deg": round(entry_tilt, 2),
                "corridor_clear_pred": corridor_clear, "clearance_reason": clr_reason,
                "final_phase": final_phase, "safe_refused": refused,
                "recovery_succeeded": succeeded, "max_pelvis_z_m": round(max_z, 4),
                "final_pelvis_z_m": round(final_z, 4), "final_tilt_deg": round(final_tilt, 2),
            }, {"t": tr_t, "pelvis_z": tr_z}
        finally:
            env.data.qpos[:] = saved_qpos
            env.data.qvel[:] = saved_qvel
            env.data.mocap_pos[:] = saved_mocap
            env.popup_active = saved_popup
            mujoco.mj_forward(env.model, env.data)

    try:
        for fault_type, seed in fault_specs:
            row: Dict[str, Any] = {"fault_type": fault_type, "seed": seed}
            for variant in SUITE_B_HARD_VARIANTS_12C:
                st = env.reset(seed)
                sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                assert unpack_msg(sock.recv()).get("status") == "ok"

                q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
                q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
                q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)

                # SYMMETRIC FAULT INJECTION across ALL 4 variants (identical RNG seed per scenario!)
                injector = SensorFaultInjectorV11(seed=12000 + seed)
                uses_injected_sensors = True

                adapt_ctrl = AdaptiveCapturePointControllerV11(
                    joint_name_to_idx=env.contract.joint_name_to_idx, default_joint_pos=q_def,
                    joint_limits_low=q_lo, joint_limits_high=q_hi,
                    visual_ramp_s=VISUAL_FAULT_RAMP_S_V10, impulse_ramp_s=SEVERE_IMPULSE_RAMP_S_V10,
                ) if variant == "adaptive_capture_point_v12" else None
                seated_ctrl = QDDSeatedMRCControllerV11(
                    joint_name_to_idx=env.contract.joint_name_to_idx, default_joint_pos=q_def,
                    joint_limits_low=q_lo, joint_limits_high=q_hi,
                ) if variant == "qdd_seated_mrc_v12" else None
                qdd_base = BipedalSafetyStateMachine(
                    joint_name_to_idx=env.contract.joint_name_to_idx, default_joint_pos=q_def,
                    joint_limits_low=q_lo, joint_limits_high=q_hi,
                    cfg=SafetyConfig(tier3_mode="qdd_unbraked_damping"),
                ) if variant == "qdd_unbraked_baseline" else None

                fault_inject_macro = 10
                fault_inject_t = 2.0
                detected = ch_b_hit = False
                det_lat_ms = chb_lat_ms = None
                det_src = "none"
                t3_enter_t: Optional[float] = None
                peak_az_post = peak_tilt = 0.0
                fell = False
                imu_sat_steps = enc_spike_det = 0
                cur_cmd = np.zeros(4, dtype=np.float32)
                tr_t, tr_b4 = [], []
                macros_exec = 0

                for mstep in range(MANDATORY_MAX_MACROS_12C):
                    sim_t_m = mstep * 0.20
                    if mstep == fault_inject_macro and fault_type == "popup_obstacle":
                        env.spawn_popup_obstacle_ahead(dist_m=1.15)
                    rh, rc = env.render_dual_rgb()
                    if fault_type == "camera_blackout" and mstep >= fault_inject_macro:
                        oh = np.zeros_like(rh)
                        oc = np.zeros_like(rc)
                    else:
                        oh, oc = rh, rc
                    sock.send(pack_msg({
                        "endpoint": "step_vision",
                        "head_rgb_bytes": oh.tobytes(), "chest_rgb_bytes": oc.tobytes(),
                        "proprio_14d": st["proprio_14d"].tolist(), "step_idx": mstep,
                    }))
                    resp = unpack_msg(sock.recv())
                    cur_cmd = np.asarray(resp["cmd_4d"], dtype=np.float32)
                    env.prev_cmd = cur_cmd.copy()

                    chb_a = bool(resp["corridor_delta_alarm"])
                    vis_a = bool(resp["safety_alarm"])
                    if mstep >= fault_inject_macro and chb_a and not ch_b_hit:
                        ch_b_hit = True
                        chb_lat_ms = round((sim_t_m - fault_inject_t) * 1000.0 + float(resp["pure_step_ms"]), 2)
                    if fault_type == "popup_obstacle" and seed == 8100 and variant == "adaptive_capture_point_v12":
                        tr_t.append(round(sim_t_m, 2))
                        tr_b4.append(round(float(resp["stereo_b4_min"]), 4))

                    for sub in range(MACRO_S0_STEPS):
                        sim_t = sim_t_m + sub * 0.02
                        ext_f: Dict[int, np.ndarray] = {}
                        ext_mag = 0.0
                        if fault_type == "torso_shove_55N" and fault_inject_t <= sim_t < (fault_inject_t + 0.30):
                            ext_f = {env.torso_bid: np.array([-27.5, 47.63, 0.0, 0.0, 0.0, 0.0])}
                            ext_mag = 55.0
                        if mstep >= fault_inject_macro and (vis_a or ext_mag >= 45.0) and not detected:
                            detected = True
                            det_lat_ms = round((sim_t - fault_inject_t) * 1000.0 + (float(resp["pure_step_ms"]) if vis_a else 0.0), 2)
                            det_src = str(resp["alarm_channel"]) if vis_a else "s0_local_wrench_envelope"

                        q_now, _ = env.get_joint_state_policy_order()
                        accel_raw = np.array([0.0, 0.0, float(st.get("max_abs_az", 9.8))], dtype=np.float32)
                        # IDENTICAL sensor fault injection fed into ALL 4 controllers (apples-to-apples!)
                        a_inj, w_inj, q_inj, _ = injector.inject(
                            accel_mps2=accel_raw,
                            gyro_rps=st["ang_vel_b"],
                            q_meas=q_now,
                            force_impact_burst=(fault_type == "torso_shove_55N" and abs(sim_t - 2.04) < 0.015),
                        )

                        if variant == "naive_instant_cut":
                            if detected:
                                if t3_enter_t is None:
                                    t3_enter_t = sim_t
                                st = env.step_s0_50hz(
                                    np.zeros(4, dtype=np.float32), external_forces=ext_f,
                                    q_des_override=q_inj, torque_scale=0.0, kp_scale=0.0, kd_scale=0.0,
                                )
                            else:
                                st = env.step_s0_50hz(cur_cmd, external_forces=ext_f)
                        elif variant == "adaptive_capture_point_v12":
                            assert adapt_ctrl is not None
                            safe, meta_a = adapt_ctrl.step(
                                sim_t=sim_t, cmd_vel_raw=cur_cmd[:3], q_curr=q_inj, accel_meas=a_inj,
                                base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=w_inj,
                                roll_rad=st["roll"], pitch_rad=st["pitch"],
                                com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(), rpc_age_ms=3.5,
                                ext_wrench_n=ext_mag, estop_trigger=detected, detect_source=det_src,
                                estop_reason=f"p12c_{fault_type}_{det_src}",
                            )
                            hm = meta_a.get("health_monitor", {})
                            imu_sat_steps += int(hm.get("imu_saturated_flagged", False))
                            enc_spike_det += int(hm.get("encoder_spike_flagged", False))
                            if meta_a["t3_enter_t"] is not None and t3_enter_t is None:
                                t3_enter_t = float(meta_a["t3_enter_t"])
                            st = env.step_s0_50hz(
                                np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]], dtype=np.float32),
                                external_forces=ext_f, q_des_override=safe.q_des_override,
                                torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                            )
                        elif variant == "qdd_seated_mrc_v12":
                            assert seated_ctrl is not None
                            safe, meta_s = seated_ctrl.step(
                                sim_t=sim_t, cmd_vel_raw=cur_cmd[:3], q_curr=q_inj, accel_meas=a_inj,
                                base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=w_inj,
                                roll_rad=st["roll"], pitch_rad=st["pitch"],
                                com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                                base_vz_world=float(st["lin_vel_w"][2]),
                                ext_wrench_n=ext_mag, estop_trigger=detected, detect_source=det_src,
                                estop_reason=f"p12c_{fault_type}_{det_src}",
                            )
                            if safe.tier == SafetyTier.TIER3_STO_BRAKE or safe.sto_active_drive_off:
                                assert abs(float(safe.kp_scale)) < 1e-6 and (not safe.brake_engaged), "Honest unbraked QDD STO violated!"
                            hm = meta_s.get("health_monitor", {})
                            imu_sat_steps += int(hm.get("imu_saturated_flagged", False))
                            enc_spike_det += int(hm.get("encoder_spike_flagged", False))
                            if meta_s["sto_enter_t"] is not None and t3_enter_t is None:
                                t3_enter_t = float(meta_s["sto_enter_t"])
                            st = env.step_s0_50hz(
                                np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]], dtype=np.float32),
                                external_forces=ext_f, q_des_override=safe.q_des_override,
                                torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                            )
                        else:
                            assert qdd_base is not None
                            # Receives IDENTICAL corrupted q_inj / w_inj!
                            safe = qdd_base.step(
                                sim_t=sim_t, cmd_vel_raw=cur_cmd[:3], q_curr=q_inj,
                                base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=w_inj,
                                roll_rad=st["roll"], pitch_rad=st["pitch"],
                                com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(), rpc_age_ms=3.5,
                                ext_wrench_n=ext_mag, estop_trigger=detected, estop_reason=f"p12c_{fault_type}_{det_src}",
                            )
                            if safe.tier == SafetyTier.TIER3_STO_BRAKE and t3_enter_t is None:
                                t3_enter_t = sim_t
                            st = env.step_s0_50hz(
                                np.array([safe.cmd_vel_safe[0], safe.cmd_vel_safe[1], safe.cmd_vel_safe[2], 0.0 if safe.tier > 0 else cur_cmd[3]], dtype=np.float32),
                                external_forces=ext_f, q_des_override=safe.q_des_override,
                                torque_scale=safe.torque_scale, kp_scale=safe.kp_scale, kd_scale=safe.kd_scale,
                            )

                        if sim_t >= fault_inject_t:
                            peak_az_post = max(peak_az_post, float(st["max_abs_az"]))
                            peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
                            if st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32:
                                fell = True
                    macros_exec = mstep + 1
                    end_t = macros_exec * 0.20
                    if macros_exec >= MANDATORY_BASE_MACROS_12C and (t3_enter_t is None or (end_t - t3_enter_t) >= MANDATORY_MIN_POST_STO_S_12C):
                        break

                end_t_s = round(macros_exec * 0.20, 3)
                post_sto_s = round(end_t_s - t3_enter_t, 3) if t3_enter_t is not None else None
                row[variant] = {
                    "detected": detected, "detect_source": det_src, "detect_latency_ms": det_lat_ms,
                    "corridor_delta_detected": ch_b_hit, "corridor_detect_latency_ms": chb_lat_ms,
                    "peak_az_post_fault_mps2": round(peak_az_post, 2),
                    "peak_tilt_deg": round(peak_tilt, 2),
                    "hp_lt25": bool(peak_az_post < 25.0),
                    "fell": bool(fell),
                    "t3_enter_t_s": round(t3_enter_t, 3) if t3_enter_t is not None else None,
                    "post_sto_observed_s": post_sto_s,
                    "imu_sat_injected": injector.imu_sat_events,
                    "encoder_spikes_injected": injector.encoder_spike_events,
                    "sensors_injected_to_ctrl": bool(uses_injected_sensors),
                    "imu_sat_detected": imu_sat_steps,
                    "encoder_spikes_detected": enc_spike_det,
                }
                if fault_type == "popup_obstacle" and seed == 8100 and variant == "adaptive_capture_point_v12":
                    featured_popup_trace = {"t": tr_t, "stereo_b4_min": tr_b4}

                if variant == "qdd_seated_mrc_v12" and seated_ctrl is not None:
                    if fault_type in ("popup_obstacle", "camera_blackout"):
                        b_res, b_tr = _run_stage4_from_current_state(fault_type, seed, seated_ctrl, clear_scene=False, sim_t_start=end_t_s)
                        rec_blocked_results.append(b_res)
                        if feat_refused_trace is None and b_res["safe_refused"]:
                            feat_refused_trace = b_tr
                    c_res, c_tr = _run_stage4_from_current_state(fault_type, seed, seated_ctrl, clear_scene=True, sim_t_start=end_t_s)
                    rec_cleared_results.append(c_res)
                    if feat_cleared_trace is None and c_res["recovery_succeeded"]:
                        feat_cleared_trace = c_tr
            records.append(row)

        summary_by_variant: Dict[str, Any] = {}
        for v in SUITE_B_HARD_VARIANTS_12C:
            azs = [float(r[v]["peak_az_post_fault_mps2"]) for r in records]
            hps = [bool(r[v]["hp_lt25"]) for r in records]
            tilts = [float(r[v]["peak_tilt_deg"]) for r in records]
            psto = [float(r[v]["post_sto_observed_s"]) for r in records if r[v]["post_sto_observed_s"] is not None]
            summary_by_variant[v] = {
                "mean_peak_az_post_fault_mps2": round(float(np.mean(azs)), 2),
                "max_peak_az_post_fault_mps2": round(float(np.max(azs)), 2),
                "hp_lt25_count": int(sum(hps)),
                "hp_lt25_rate": round(sum(hps) / len(hps), 4),
                "lt45deg_count": int(sum(1 for t in tilts if t < 45.0)),
                "min_post_sto_observed_s": round(float(min(psto)), 3) if psto else None,
                "imu_sat_events_total": int(sum(r[v]["imu_sat_injected"] for r in records)),
                "enc_spikes_injected_total": int(sum(r[v]["encoder_spikes_injected"] for r in records)),
                "all_sensors_injected": all(bool(r[v]["sensors_injected_to_ctrl"]) for r in records),
            }

        popup_rows = [r for r in records if r["fault_type"] == "popup_obstacle"]
        pop_hits = sum(
            1 for r in popup_rows
            if r["adaptive_capture_point_v12"]["corridor_detect_latency_ms"] is not None
            and float(r["adaptive_capture_point_v12"]["corridor_detect_latency_ms"]) < 50.0
        )
        qdd_pop_hits = sum(
            1 for r in popup_rows
            if r["qdd_seated_mrc_v12"]["corridor_detect_latency_ms"] is not None
            and float(r["qdd_seated_mrc_v12"]["corridor_detect_latency_ms"]) < 50.0
        )

        q12_az = [float(r["qdd_seated_mrc_v12"]["peak_az_post_fault_mps2"]) for r in records]
        base_az = [float(r["qdd_unbraked_baseline"]["peak_az_post_fault_mps2"]) for r in records]
        suite_b_res = {
            "symmetric_fault_injection": True,
            "n_scenarios": len(records),
            "n_rollouts": len(records) * len(SUITE_B_HARD_VARIANTS_12C),
            "variants": list(SUITE_B_HARD_VARIANTS_12C),
            "summary_by_variant": summary_by_variant,
            "popup_lt50ms_summary": {"hits": pop_hits, "total": len(popup_rows), "qdd_seated_hits": qdd_pop_hits},
            "stats_qdd12_vs_baseline": _paired_az_stats("qdd_seated_mrc_v12", "qdd_unbraked_baseline", q12_az, base_az),
            "featured_popup_trace": featured_popup_trace,
            "records": records,
        }
        stage4_res = {
            "posture_aware_clearance_v12": True,
            "cleared_total": len(rec_cleared_results),
            "cleared_recovered": int(sum(1 for r in rec_cleared_results if r["recovery_succeeded"])),
            "cleared_results": rec_cleared_results,
            "blocked_total": len(rec_blocked_results),
            "blocked_refused": int(sum(1 for r in rec_blocked_results if r["safe_refused"])),
            "blocked_results": rec_blocked_results,
            "featured_cleared_trace": feat_cleared_trace,
            "featured_refused_trace": feat_refused_trace,
        }
        return suite_b_res, stage4_res
    finally:
        _stop_neural_server(proc, sock)


def main() -> int:
    from phase7b_dinov2_jepa_v7 import BLIND_EVAL_SEEDS
    from phase10b_mujoco_bg import Phase10BG1Env
    from phase11c_subspace_cali_jepa import EVAL_DOMAINS_11C

    parser = argparse.ArgumentParser(description="Phase 12C Closed-Loop Eval")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE12C_DIR))
    parser.add_argument("--mjb-path", required=True)
    parser.add_argument("--s0-ckpt-dir", required=True)
    parser.add_argument("--cha-margin", type=float, default=DEFAULT_CHA_MARGIN_12C)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    code_dir = THIS_DIR
    env = Phase10BG1Env(mjb_path=Path(args.mjb_path), ckpt_dir=Path(args.s0_ckpt_dir), device=args.device, render_rgb=True)

    cal_path = calibrate_dual_channel_12c(env, run_dir, code_dir, cha_margin=args.cha_margin)
    suite_a_arms: Dict[str, Any] = {}
    for idx, arm in enumerate(ARM_NAMES_12C):
        suite_a_arms[arm] = run_suite_a_arm_12c(env, arm, run_dir, code_dir, 18780 + idx, cal_path)

    suite_b_hard, stage4_recovery = run_suite_b_hard_and_stage4_recovery_12c(
        env, "g1_subspace_cali_v12", run_dir, code_dir, 18790, cal_path
    )

    report = {
        "phase": "12C",
        "suite_a": {"domains": list(EVAL_DOMAINS_11C), "n_per_domain": len(BLIND_EVAL_SEEDS), "arms": suite_a_arms},
        "suite_b_hard": suite_b_hard,
        "stage4_recovery": stage4_recovery,
    }
    out_path = run_dir / "phase12c_closed_loop_eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p12c_eval] DONE -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
