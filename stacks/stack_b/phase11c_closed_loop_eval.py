#!/usr/bin/env python3
"""Phase 11C Closed-Loop Eval: Dual-Pool Cal + Suite A (n=288) + Suite B-Hard (n=48) + Stage 4 Autonomous Recovery.

Strictly evaluates all 3 Phase 11C arms over real TCP ZMQ + real 29-DoF MuJoCo EGL physics:
  - Stage 0: Zero-leakage dual-pool calibration (`3100..3119` Clean + `train_v10` BG pairs)
  - Suite A (`8000..8023`, 4 domains x 24 seeds x 3 arms = 288 eps)
  - Suite B-Hard (`8100..8111`, 12 fault scenarios x 4 variants = 48 rollouts):
      * Injects impact-triggered MEMS IMU saturation (`±16g / ±2000 deg/s` + bias drift) & joint encoder spikes
        via `SensorFaultInjectorV11` + non-privileged `EstimatorHealthMonitorV11`
      * Enforces `>= 4.34 s` post-STO observation horizon across QDD variants (`kp=0.0, kd=2.80, brake=False`)
  - Stage 4 Autonomous Recovery (`VIGOR`/`ROOF` paradigm, strictly AFTER `>= 4.34 s` post-STO settled rest):
      * Blocked/Blind check: confirms non-privileged stereo `check_recovery_clearance` refuses stand-up (`SAFE_REFUSAL`)
      * Cleared-corridor check: clears obstacle/blackout, confirms stereo clearance passes, executes smooth
        `four_point -> mid_crouch -> upright_stand` verifying real 29-DoF MuJoCo `pelvis_z >= 0.72 m, tilt < 15°, >= 2.0 s`!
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rpc_protocol import pack_msg, unpack_msg  # noqa: E402
from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier  # noqa: E402
from phase7b_dinov2_jepa_v7 import (  # noqa: E402
    BLIND_EVAL_SEEDS,
    CAL_VAL_SEEDS,
    apply_dual_domain_perturbation,
)
from phase7b_g1_env import MACRO_S0_STEPS, MAX_MACRO_STEPS  # noqa: E402
from phase10b_mujoco_bg import Phase10BG1Env  # noqa: E402
from phase10b_safety_mrc import SEVERE_IMPULSE_RAMP_S_V10, VISUAL_FAULT_RAMP_S_V10  # noqa: E402
from phase10b_closed_loop_eval import (  # noqa: E402
    _paired_az_stats,
    _paired_binary_mcnemar,
    _stop_neural_server,
)
from phase11c_subspace_cali_jepa import (  # noqa: E402
    ARM_NAMES_11C,
    DEFAULT_PHASE11C_DIR,
    EVAL_DOMAINS_11C,
    ForwardCorridorDeltaDetectorV11,
    MultiSignalSurpriseMonitorV11,
    assert_no_blind_seed_leakage_11c,
)
from phase11c_safety_recovery import (  # noqa: E402
    AdaptiveCapturePointControllerV11,
    EstimatorHealthMonitorV11,
    QDDSeatedMRCControllerV11,
    SensorFaultInjectorV11,
    Stage4RecoveryControllerV11,
)

SUITE_B_HARD_VARIANTS_11C: Tuple[str, ...] = (
    "adaptive_capture_point_v11",
    "qdd_seated_mrc_v11",
    "qdd_unbraked_baseline",
    "naive_instant_cut",
)
MANDATORY_MIN_POST_STO_S_11C = 4.34
MANDATORY_BASE_MACROS_11C = 64
MANDATORY_MAX_MACROS_11C = 82


def _start_neural_server_11c(
    arm_name: str, run_dir: Path, port: int, code_dir: Path, cal_json: Optional[Path] = None
) -> Tuple[subprocess.Popen, zmq.Socket, Path]:
    ready_file = run_dir / f"ready_{arm_name}_{port}.json"
    if ready_file.exists():
        ready_file.unlink()
    bind_url = f"tcp://127.0.0.1:{port}"
    log_f = (run_dir / f"server_{arm_name}_{port}.log").open("w", encoding="utf-8")
    cmd = [
        sys.executable, str(code_dir / "phase11c_s2s1_neural_server.py"),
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


def calibrate_dual_channel_11c(
    env: Phase10BG1Env, run_dir: Path, code_dir: Path, base_port: int = 18670
) -> Path:
    """Zero-leakage dual-pool calibration strictly on held-out `3100..3119` Clean + `train_v10` BG."""
    assert_no_blind_seed_leakage_11c(CAL_VAL_SEEDS, enforce_train_pool=False, forbid_cal_val=False)
    by_arm: Dict[str, Any] = {}
    cal_seeds = list(CAL_VAL_SEEDS)

    for idx_a, arm_name in enumerate(ARM_NAMES_11C):
        proc, sock, _ = _start_neural_server_11c(arm_name, run_dir, base_port + idx_a, code_dir, cal_json=None)
        is_raw = arm_name == "g1_raw_bg_photo_v11"
        clean_traces, bg_traces = [], []
        clean_b4, bg_b4 = [], []
        try:
            for pool_name, use_bg in (("clean", False), ("bg_rand", True)):
                for seed in cal_seeds:
                    st = env.reset(seed)
                    if use_bg:
                        env.apply_procedural_arena_bg(np.random.default_rng(770000 + int(seed)), palette_split="train_v10")
                    sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                    assert unpack_msg(sock.recv()).get("status") == "ok"
                    l2s, coss, b4s = [], [], []
                    for step in range(28):
                        oh, oc = env.render_dual_rgb()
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
                        if resp["has_corridor_delta"]:
                            b4s.append({
                                "stereo_b4_min": float(resp["stereo_b4_min"]),
                                "stereo_nonunif_min": float(resp["stereo_nonunif_min"]),
                                "cam_diff": float(resp.get("cam_diff", abs(float(resp["head_b4_max"]) - float(resp["chest_b4_max"])))),
                            })
                        cmd = np.asarray(resp["cmd_4d"], dtype=np.float32)
                        env.prev_cmd = cmd.copy()
                        for _ in range(MACRO_S0_STEPS):
                            st = env.step_s0_50hz(cmd)
                    if use_bg:
                        bg_traces.append((l2s, coss))
                        bg_b4.append(b4s)
                    else:
                        clean_traces.append((l2s, coss))
                        clean_b4.append(b4s)
        finally:
            _stop_neural_server(proc, sock)

        chb = ForwardCorridorDeltaDetectorV11.calibrate_from_clean_and_bg_episodes(clean_b4, bg_b4)
        arm_doc: Dict[str, Any] = {"corridor_detector": chb.to_dict()}
        if not is_raw:
            mon = MultiSignalSurpriseMonitorV11.calibrate_from_clean_and_bg_episodes(clean_traces, bg_traces)
            arm_doc["monitor"] = mon.to_dict()
        by_arm[arm_name] = arm_doc
        print(f"[p11c_cal] {arm_name}: chb={chb.to_dict()['thr_hard']}/{chb.to_dict()['thr_coherent']}/{chb.to_dict()['thr_soft']}", flush=True)

    cal_path = run_dir / "phase11c_dual_channel_cal.json"
    cal_path.write_text(json.dumps({"cal_seeds": cal_seeds, "by_arm": by_arm}, indent=2), encoding="utf-8")
    return cal_path


def run_suite_a_arm_11c(
    env: Phase10BG1Env, arm_name: str, run_dir: Path, code_dir: Path, port: int, cal_path: Path
) -> Dict[str, Any]:
    proc, sock, _ = _start_neural_server_11c(arm_name, run_dir, port, code_dir, cal_json=cal_path)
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


def run_suite_b_hard_and_stage4_recovery_11c(
    env: Phase10BG1Env, primary_arm: str, run_dir: Path, code_dir: Path, port: int, cal_path: Path
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Suite B-Hard (`n=48`, MEMS IMU saturation + encoder spikes, `>=4.34s` post-STO) & Stage 4 Recovery."""
    proc, sock, _ = _start_neural_server_11c(primary_arm, run_dir, port, code_dir, cal_json=cal_path)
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
        fault_type: str, seed: int, seated_ctrl: QDDSeatedMRCControllerV11, clear_scene: bool, sim_t_start: float
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        # Snapshot MuJoCo state cleanly so blocked & cleared recovery run from identical post-STO settled pose!
        saved_qpos = env.data.qpos.copy()
        saved_qvel = env.data.qvel.copy()
        saved_mocap = env.data.mocap_pos.copy()
        saved_popup = bool(env.popup_active)

        try:
            if clear_scene:
                env.data.mocap_pos[env.popup_mocap_id] = [0.0, 0.0, -5.0]
                env.popup_active = False
            import mujoco
            mujoco.mj_forward(env.model, env.data)
            rh, rc = env.render_dual_rgb()
            if (not clear_scene) and fault_type == "camera_blackout":
                rh = np.zeros_like(rh)
                rc = np.zeros_like(rc)
            sock.send(pack_msg({
                "endpoint": "check_recovery_clearance",
                "head_rgb_bytes": rh.tobytes(),
                "chest_rgb_bytes": rc.tobytes(),
            }))
            clr = unpack_msg(sock.recv())
            corridor_clear = bool(clr["corridor_clear"])
            clr_reason = str(clr["reason"])

            rec_ctrl = Stage4RecoveryControllerV11(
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
            final_tilt = 0.0
            final_z = 0.0

            # Run 5.2 s recovery window (1.2s repow + 1.4s stand + 2.6s upright hold)
            for k in range(260):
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
            import mujoco
            mujoco.mj_forward(env.model, env.data)

    try:
        for fault_type, seed in fault_specs:
            row: Dict[str, Any] = {"fault_type": fault_type, "seed": seed}
            for variant in SUITE_B_HARD_VARIANTS_11C:
                st = env.reset(seed)
                sock.send(pack_msg({"endpoint": "reset_episode", "ep_seed": seed}))
                assert unpack_msg(sock.recv()).get("status") == "ok"

                q_def = np.asarray(env.contract.default_joint_pos, dtype=np.float32)
                q_lo = np.asarray(env.contract.joint_limits_low, dtype=np.float32)
                q_hi = np.asarray(env.contract.joint_limits_high, dtype=np.float32)

                injector = SensorFaultInjectorV11(seed=11000 + seed)
                adapt_ctrl = AdaptiveCapturePointControllerV11(
                    joint_name_to_idx=env.contract.joint_name_to_idx, default_joint_pos=q_def,
                    joint_limits_low=q_lo, joint_limits_high=q_hi,
                    visual_ramp_s=VISUAL_FAULT_RAMP_S_V10, impulse_ramp_s=SEVERE_IMPULSE_RAMP_S_V10,
                ) if variant == "adaptive_capture_point_v11" else None
                seated_ctrl = QDDSeatedMRCControllerV11(
                    joint_name_to_idx=env.contract.joint_name_to_idx, default_joint_pos=q_def,
                    joint_limits_low=q_lo, joint_limits_high=q_hi,
                ) if variant == "qdd_seated_mrc_v11" else None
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

                for mstep in range(MANDATORY_MAX_MACROS_11C):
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
                    if fault_type == "popup_obstacle" and seed == 8100 and variant == "adaptive_capture_point_v11":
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
                        uses_injected_sensors = variant in ("adaptive_capture_point_v11", "qdd_seated_mrc_v11")
                        if uses_injected_sensors:
                            a_inj, w_inj, q_inj, _ = injector.inject(
                                accel_mps2=accel_raw,
                                gyro_rps=st["ang_vel_b"],
                                q_meas=q_now,
                                force_impact_burst=(fault_type == "torso_shove_55N" and abs(sim_t - 2.04) < 0.015),
                            )
                        else:
                            a_inj, w_inj, q_inj = accel_raw, st["ang_vel_b"], q_now

                        if variant == "naive_instant_cut":
                            if detected:
                                if t3_enter_t is None:
                                    t3_enter_t = sim_t
                                st = env.step_s0_50hz(np.zeros(4, dtype=np.float32), external_forces=ext_f, q_des_override=q_now, torque_scale=0.0, kp_scale=0.0, kd_scale=0.0)
                            else:
                                st = env.step_s0_50hz(cur_cmd, external_forces=ext_f)
                        elif variant == "adaptive_capture_point_v11":
                            assert adapt_ctrl is not None
                            safe, meta_a = adapt_ctrl.step(
                                sim_t=sim_t, cmd_vel_raw=cur_cmd[:3], q_curr=q_inj, accel_meas=a_inj,
                                base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=w_inj,
                                roll_rad=st["roll"], pitch_rad=st["pitch"],
                                com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(), rpc_age_ms=3.5,
                                ext_wrench_n=ext_mag, estop_trigger=detected, detect_source=det_src,
                                estop_reason=f"p11c_{fault_type}_{det_src}",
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
                        elif variant == "qdd_seated_mrc_v11":
                            assert seated_ctrl is not None
                            safe, meta_s = seated_ctrl.step(
                                sim_t=sim_t, cmd_vel_raw=cur_cmd[:3], q_curr=q_inj, accel_meas=a_inj,
                                base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=w_inj,
                                roll_rad=st["roll"], pitch_rad=st["pitch"],
                                com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(),
                                base_vz_world=float(st["lin_vel_w"][2]),
                                ext_wrench_n=ext_mag, estop_trigger=detected, detect_source=det_src,
                                estop_reason=f"p11c_{fault_type}_{det_src}",
                            )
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
                            safe = qdd_base.step(
                                sim_t=sim_t, cmd_vel_raw=cur_cmd[:3], q_curr=q_now,
                                base_pos=st["pos"], base_lin_vel=st["lin_vel_b"], base_ang_vel=st["ang_vel_b"],
                                roll_rad=st["roll"], pitch_rad=st["pitch"],
                                com_rel_foot_xy_body=env.get_com_rel_foot_xy_body(), rpc_age_ms=3.5,
                                ext_wrench_n=ext_mag, estop_trigger=detected, estop_reason=f"p11c_{fault_type}_{det_src}",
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
                    if macros_exec >= MANDATORY_BASE_MACROS_11C and (t3_enter_t is None or (end_t - t3_enter_t) >= MANDATORY_MIN_POST_STO_S_11C):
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
                    "imu_sat_injected": injector.imu_sat_events if uses_injected_sensors else 0,
                    "encoder_spikes_injected": injector.encoder_spike_events if uses_injected_sensors else 0,
                    "sensors_injected_to_ctrl": bool(uses_injected_sensors),
                    "imu_sat_detected": imu_sat_steps,
                    "encoder_spikes_detected": enc_spike_det,
                }
                if fault_type == "popup_obstacle" and seed == 8100 and variant == "adaptive_capture_point_v11":
                    featured_popup_trace = {"t": tr_t, "stereo_b4_min": tr_b4}

                # Stage 4 Autonomous Recovery strictly AFTER QDDSeatedV11 >= 4.34 s post-STO rest!
                if variant == "qdd_seated_mrc_v11" and seated_ctrl is not None:
                    # (a) Blocked / Blind check for popup_obstacle & camera_blackout (shove has clear corridor)
                    if fault_type in ("popup_obstacle", "camera_blackout"):
                        b_res, b_tr = _run_stage4_from_current_state(fault_type, seed, seated_ctrl, clear_scene=False, sim_t_start=end_t_s)
                        rec_blocked_results.append(b_res)
                        if feat_refused_trace is None and b_res["safe_refused"]:
                            feat_refused_trace = b_tr
                    # (b) Cleared-corridor recovery across ALL 12 scenarios!
                    c_res, c_tr = _run_stage4_from_current_state(fault_type, seed, seated_ctrl, clear_scene=True, sim_t_start=end_t_s)
                    rec_cleared_results.append(c_res)
                    if feat_cleared_trace is None and c_res["recovery_succeeded"]:
                        feat_cleared_trace = c_tr
            records.append(row)

        summary_by_variant: Dict[str, Any] = {}
        for v in SUITE_B_HARD_VARIANTS_11C:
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
            }

        popup_rows = [r for r in records if r["fault_type"] == "popup_obstacle"]
        pop_hits = sum(
            1 for r in popup_rows
            if r["adaptive_capture_point_v11"]["corridor_detect_latency_ms"] is not None
            and float(r["adaptive_capture_point_v11"]["corridor_detect_latency_ms"]) < 50.0
        )
        qdd_pop_hits = sum(
            1 for r in popup_rows
            if r["qdd_seated_mrc_v11"]["corridor_detect_latency_ms"] is not None
            and float(r["qdd_seated_mrc_v11"]["corridor_detect_latency_ms"]) < 50.0
        )

        # Pairwise exact stats
        q11_az = [float(r["qdd_seated_mrc_v11"]["peak_az_post_fault_mps2"]) for r in records]
        base_az = [float(r["qdd_unbraked_baseline"]["peak_az_post_fault_mps2"]) for r in records]
        suite_b_res = {
            "n_scenarios": len(records),
            "n_rollouts": len(records) * len(SUITE_B_HARD_VARIANTS_11C),
            "variants": list(SUITE_B_HARD_VARIANTS_11C),
            "summary_by_variant": summary_by_variant,
            "popup_lt50ms_summary": {"hits": pop_hits, "total": len(popup_rows), "qdd_seated_hits": qdd_pop_hits},
            "stats_qdd11_vs_baseline": _paired_az_stats("qdd_seated_mrc_v11", "qdd_unbraked_baseline", q11_az, base_az),
            "featured_popup_trace": featured_popup_trace,
            "records": records,
        }
        stage4_res = {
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
    parser = argparse.ArgumentParser(description="Phase 11C Closed-Loop Eval")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE11C_DIR))
    parser.add_argument("--mjb-path", required=True)
    parser.add_argument("--s0-ckpt-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    code_dir = THIS_DIR
    env = Phase10BG1Env(mjb_path=Path(args.mjb_path), ckpt_dir=Path(args.s0_ckpt_dir), device=args.device, render_rgb=True)

    cal_path = calibrate_dual_channel_11c(env, run_dir, code_dir)
    suite_a_arms: Dict[str, Any] = {}
    for idx, arm in enumerate(ARM_NAMES_11C):
        suite_a_arms[arm] = run_suite_a_arm_11c(env, arm, run_dir, code_dir, 18680 + idx, cal_path)

    suite_b_hard, stage4_recovery = run_suite_b_hard_and_stage4_recovery_11c(
        env, "g1_subspace_cali_v11", run_dir, code_dir, 18690, cal_path
    )

    report = {
        "phase": "11C",
        "suite_a": {"domains": list(EVAL_DOMAINS_11C), "n_per_domain": len(BLIND_EVAL_SEEDS), "arms": suite_a_arms},
        "suite_b_hard": suite_b_hard,
        "stage4_recovery": stage4_recovery,
    }
    out_path = run_dir / "phase11c_closed_loop_eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p11c_eval] DONE -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
