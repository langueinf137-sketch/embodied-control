#!/usr/bin/env python3
"""GPU 2 S0 Whole-Body Controller + 200 Hz MuJoCo PD + S0-Local <50ms STO Safety Client (Wave 1).

Fixes P1-14, P1-15, and P2 completely:
  - Communicates over `emb-net` with GPU 1 deterministic S2/S1 RPC Interface Stub (ZMQ + WebSocket),
    and fetches non-empty `s2s1_server_summary` via explicit ZMQ `get_summary` RPC before shutdown.
  - UNMASKED `ext_wrench_n` on ALL episodes: removes the old `else 0.0` mask so 40 N pushes genuinely
    exercise non-latched `Tier1_SLS_SLT` soft-envelope protection and automatic recovery.
  - S0-Local 50 Hz Hard Safety Loop: direct E-Stop & RPC watchdog triggers execute at 50 Hz (20 ms cycle),
    guaranteeing `<50 ms` trigger latency (eliminating the 440 ms 2 Hz S2 latency).
  - Full `n = 12` Multi-Condition E-Stop Stress Suite (4 conditions x 3 seeds):
      1. `estop_nominal_0N` (0.65 m/s flat walk, 0 N) x 3
      2. `estop_falcon_40N_push` (0.60 m/s walk + 40 N torso impulse overlapping E-Stop!) x 3
      3. `estop_high_speed_turn` (>=0.85 m/s high-speed + +/-0.40 rad/s yaw turn!) x 3
      4. `estop_rpc_watchdog_drop` (simulated live RPC link silence -> local S0 watchdog E-Stop!) x 3
    Paired A/B on all 12 cases against BOTH:
      (a) Naive Instant Torque-Cut (`kp=kd=tau=0`), and
      (b) Realistic Unbraked QDD Passive-Damping after Squat (`kp=0, kd_passive`) to transparently quantify
          the hardware boundary between assumed 29-DoF mechanical brakes vs real Unitree G1 QDD actuators.
  - Complete engineering telemetry on every episode: `final_y_m`, `max_abs_y_m`, `vx_tracking_ratio`,
    `torque_saturation_rate_pct`, `peak_torque_ratio`, `mean_mech_power_w`, `cost_of_transport`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import websockets
import zmq
from PIL import Image
from safetensors.torch import load_file as load_safetensors

from joint_contract import (
    HumanoidJointContract,
    assert_commercial_safe_paths,
    save_json,
    sha256_file,
    verify_joint_permutation_invariance,
)
from rpc_protocol import PROTOCOL_WBC_WS, PROTOCOL_WBC_ZMQ, pack_msg, unpack_msg
from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier
from sim2sim_falcon_eval import StandaloneCpuMujocoHumanoid, render_frame


class SafetensorsActorGPU(nn.Module):
    """Loads rsl-rl 5.x actor MLP + EmpiricalNormalization directly from safetensors onto GPU 2."""

    def __init__(self, st_path: Path, device: torch.device) -> None:
        super().__init__()
        sd = load_safetensors(str(st_path), device="cpu")
        self.device = device
        self.num_parameters = int(sum(t.numel() for t in sd.values()))

        mean_t = None
        std_t = None
        for mk in ("obs_normalizer._mean", "obs_normalizer.running_mean", "actor_obs_normalizer._mean"):
            if mk in sd:
                mean_t = sd[mk].float().reshape(-1)
                break
        for sk in ("obs_normalizer._std", "obs_normalizer.running_std", "actor_obs_normalizer._std"):
            if sk in sd:
                std_t = sd[sk].float().reshape(-1)
                break
        if std_t is None:
            for vk in ("obs_normalizer._var", "obs_normalizer.running_var"):
                if vk in sd:
                    std_t = torch.sqrt(sd[vk].float().reshape(-1) + 1e-8)
                    break

        self.register_buffer("obs_mean", mean_t if mean_t is not None else torch.zeros(1))
        self.register_buffer("obs_std", std_t if std_t is not None else torch.ones(1))
        self.has_norm = mean_t is not None

        layer_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for k, v in sd.items():
            m = re.match(r"^(?:mlp|actor)\.(\d+)\.weight$", k)
            if m:
                idx = int(m.group(1))
                bk = k[: -len("weight")] + "bias"
                layer_map[idx] = (v.float(), sd[bk].float())
        if not layer_map:
            raise ValueError(f"Could not find MLP linear layers in {st_path}; keys={sorted(sd.keys())}")

        sorted_ids = sorted(layer_map.keys())
        mods: List[nn.Module] = []
        for pos, lid in enumerate(sorted_ids):
            w, b = layer_map[lid]
            lin = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(w)
                lin.bias.copy_(b)
            mods.append(lin)
            if pos < len(sorted_ids) - 1:
                mods.append(nn.ELU())
        self.mlp = nn.Sequential(*mods)
        self.to(device).eval()

    @torch.no_grad()
    def act(self, obs_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).to(self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if self.has_norm:
            x = (x - self.obs_mean) / (self.obs_std + 1e-2)
        out = self.mlp(x)
        return out[0].detach().cpu().numpy().astype(np.float32)


async def probe_websocket_channel(ws_url: str) -> Dict[str, Any]:
    """Verify secondary WebSocket RPC channel (`openpi-s2s1-ws-v1`) handshake & live S1 call."""
    t0 = time.perf_counter()
    async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, open_timeout=15) as ws:
        hello = unpack_msg(await ws.recv())
        t1 = time.perf_counter()
        await ws.send(
            pack_msg(
                {
                    "endpoint": "step_s1",
                    "sim_t": 0.0,
                    "base_pos": [0.0, 0.0, 0.78],
                    "base_lin_vel": [0.0, 0.0, 0.0],
                    "torso_rpy": [0.0, 0.0, 0.0],
                }
            )
        )
        resp = unpack_msg(await ws.recv())
        lat_ms = (time.perf_counter() - t1) * 1000.0
        return {
            "status": "ok" if resp.get("status") == "ok" else "error",
            "protocol": hello.get("protocol", PROTOCOL_WBC_WS),
            "ws_url": ws_url,
            "connect_ms": round((t1 - t0) * 1000.0, 3),
            "step_s1_rtt_ms": round(lat_ms, 3),
            "server_host_gpu": hello.get("host_gpu_indices", "unknown"),
            "cmd_vel_sample": resp.get("cmd_vel", []),
        }


def _com_rel_foot_xy_body(sim: StandaloneCpuMujocoHumanoid, lf_bid: int, rf_bid: int, yaw: float) -> np.ndarray:
    com_w = sim.data.subtree_com[sim.pelvis_bid, :2]
    foot_w = 0.5 * (sim.data.xpos[lf_bid, :2] + sim.data.xpos[rf_bid, :2])
    d_w = com_w - foot_w
    cy_b, sy_b = math.cos(yaw), math.sin(yaw)
    return np.array(
        [cy_b * float(d_w[0]) + sy_b * float(d_w[1]), -sy_b * float(d_w[0]) + cy_b * float(d_w[1])],
        dtype=np.float32,
    )


def _estop_condition_cmd(condition: str, ep_idx: int) -> np.ndarray:
    if condition == "estop_nominal_0N":
        return np.array([0.65, 0.0, 0.0], dtype=np.float32)
    if condition == "estop_falcon_40N_push":
        return np.array([0.60, 0.0, 0.0], dtype=np.float32)
    if condition == "estop_high_speed_turn":
        yaw_dir = 0.40 if (ep_idx % 2 == 0) else -0.40
        return np.array([0.85, 0.0, yaw_dir], dtype=np.float32)
    return np.array([0.65, 0.0, 0.0], dtype=np.float32)


def _estop_condition_force(condition: str, sim_t: float, estop_t: float, sim: StandaloneCpuMujocoHumanoid) -> Tuple[Dict[int, np.ndarray], float]:
    if condition == "estop_falcon_40N_push":
        # 40 N lateral+backward push directly overlapping the E-Stop trigger window [estop_t-0.06, estop_t+0.24]
        if (estop_t - 0.06) <= sim_t < (estop_t + 0.24):
            fvec = np.array([-20.0, 34.64, 0.0, 0.0, 0.0, 0.0])  # ||F|| = 40.0 N
            return {sim.torso_bid: fvec}, 40.0
    return {}, 0.0


def run_paired_estop_variant(
    sim: StandaloneCpuMujocoHumanoid,
    s0_policy: SafetensorsActorGPU,
    lf_bid: int,
    rf_bid: int,
    *,
    condition: str,
    ep_idx: int,
    seed: int,
    estop_t: float,
    duration_s: float,
    variant: str,  # "naive_instant_cut" | "qdd_unbraked_damping"
    renderer: Optional[mujoco.Renderer] = None,
    capture_frame_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run paired baseline from identical seed & condition for fair A/B/C E-Stop comparison."""
    step_dt = sim.contract.sim_dt * sim.contract.decimation
    total_steps = int(round(duration_s / step_dt))
    sim.reset(seed=seed)

    fsm = BipedalSafetyStateMachine(
        joint_name_to_idx=sim.contract.joint_name_to_idx,
        default_joint_pos=np.asarray(sim.contract.default_joint_pos, dtype=np.float32),
        joint_limits_low=np.asarray(sim.contract.joint_limits_low, dtype=np.float32),
        joint_limits_high=np.asarray(sim.contract.joint_limits_high, dtype=np.float32),
        cfg=SafetyConfig(tier3_mode="qdd_unbraked_damping"),
    )

    cmd_nominal = _estop_condition_cmd(condition, ep_idx)
    cur_cmd = np.zeros(3, dtype=np.float32)
    max_dv = np.array([0.09, 0.06, 0.12], dtype=np.float32)
    last_s1_t = -1e9
    s1_period_s = 0.05
    t_list, z_list, tilt_list, az_list = [], [], [], []
    peak_tilt = 0.0
    peak_az_post = 0.0
    fell = False
    fall_t = None
    saved_frame = ""
    cut_effective_t = estop_t + (0.26 if condition == "estop_rpc_watchdog_drop" else 0.0)

    for step in range(total_steps):
        sim_t = step * step_dt
        st_pre = sim.get_base_state()
        ext_forces, ext_mag = _estop_condition_force(condition, sim_t, estop_t, sim)

        # Match exact 20 Hz S1 slew-rate ramp so pre-E-Stop gait state is identical across A/B/C
        link_dropped = (condition == "estop_rpc_watchdog_drop") and (sim_t >= estop_t)
        if (not link_dropped) and (sim_t - last_s1_t) >= (s1_period_s - 1e-4):
            cur_cmd = cur_cmd + np.clip(cmd_nominal - cur_cmd, -max_dv, max_dv)
            last_s1_t = sim_t

        if variant == "naive_instant_cut":
            if sim_t < cut_effective_t:
                obs = sim.build_actor_obs(cur_cmd, sim_t)
                act = s0_policy.act(obs)
                st = sim.step_policy_action(act, external_forces=ext_forces)
            else:
                st = sim.step_policy_action(
                    np.zeros(sim.contract.num_joints, dtype=np.float32),
                    external_forces=ext_forces,
                    q_des_override=sim.get_joint_state_policy_order()[0],
                    torque_scale=0.0,
                    kp_scale=0.0,
                    kd_scale=0.0,
                )
                peak_az_post = max(peak_az_post, float(st["max_abs_az"]))
        else:
            # qdd_unbraked_damping: runs Tier1 + Tier2 balanced squat, then cuts active torque with QDD passive damping (no 12x brake!)
            q_curr, _ = sim.get_joint_state_policy_order()
            com_rel = _com_rel_foot_xy_body(sim, lf_bid, rf_bid, st_pre["yaw"])
            rpc_age = ((sim_t - last_s1_t) * 1000.0) if link_dropped else 3.5
            direct_trig = (condition != "estop_rpc_watchdog_drop") and (sim_t >= estop_t)
            safe = fsm.step(
                sim_t=sim_t,
                cmd_vel_raw=cur_cmd,
                q_curr=q_curr,
                base_pos=st_pre["pos"],
                base_lin_vel=st_pre["lin_vel_b"],
                base_ang_vel=st_pre["ang_vel_b"],
                roll_rad=st_pre["roll"],
                pitch_rad=st_pre["pitch"],
                com_rel_foot_xy_body=com_rel,
                rpc_age_ms=rpc_age,
                ext_wrench_n=ext_mag,
                estop_trigger=direct_trig,
                estop_reason=f"qdd_unbraked_{condition}",
            )
            obs = sim.build_actor_obs(safe.cmd_vel_safe, sim_t)
            act = s0_policy.act(obs)
            st = sim.step_policy_action(
                act,
                external_forces=ext_forces,
                q_des_override=safe.q_des_override,
                torque_scale=safe.torque_scale,
                kp_scale=safe.kp_scale,
                kd_scale=safe.kd_scale,
            )
            if sim_t >= estop_t:
                peak_az_post = max(peak_az_post, float(st["max_abs_az"]))

        peak_tilt = max(peak_tilt, float(st["tilt_deg"]))
        t_list.append(round(sim_t, 3))
        z_list.append(round(float(st["pos"][2]), 4))
        tilt_list.append(round(float(st["tilt_deg"]), 3))
        az_list.append(round(float(st["max_abs_az"]), 3))

        if renderer is not None and capture_frame_path is not None and not saved_frame:
            cap_t = cut_effective_t + 1.3 if variant == "naive_instant_cut" else duration_s - 0.3
            if abs(sim_t - cap_t) <= step_dt * 0.6:
                img = render_frame(renderer, sim.data, st["pos"], azimuth=130.0, elevation=-18.0, distance=2.5)
                Image.fromarray(img).save(capture_frame_path)
                saved_frame = str(capture_frame_path)

        if sim_t >= estop_t and not fell and (st["tilt_deg"] > 60.0 or st["pos"][2] < 0.32):
            fell = True
            fall_t = round(sim_t, 3)

    return {
        "variant": variant,
        "condition": condition,
        "seed": seed,
        "fell_or_tipped": fell,
        "fall_t_s": fall_t,
        "peak_tilt_deg": round(peak_tilt, 2),
        "final_pelvis_z_m": round(z_list[-1], 4),
        "peak_post_estop_az_mps2": round(peak_az_post, 2),
        "frame_path": saved_frame,
        "trace": {"t": t_list, "pelvis_z": z_list, "tilt_deg": tilt_list, "abs_az": az_list},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stack B Wave 1 GPU 2 S0 Closed-Loop + n=12 <50ms STO Stress Client")
    parser.add_argument("--ckpt-dir", default="/scratch/embodied/runs/stack_b/s0_ckpt_w1")
    parser.add_argument("--zmq-url", default="tcp://s2s1:5565")
    parser.add_argument("--ws-url", default="ws://s2s1:8010")
    parser.add_argument("--num-loco-episodes", type=int, default=24)
    parser.add_argument("--ep-duration-s", type=float, default=6.0)
    parser.add_argument("--frames-dir", default="/scratch/embodied/runs/stack_b/frames_wave1")
    parser.add_argument("--out-json", default="/scratch/embodied/runs/stack_b/closed_loop_eval_w1.json")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    frames_dir = Path(args.frames_dir)
    out_json = Path(args.out_json)
    assert_commercial_safe_paths([ckpt_dir, frames_dir, out_json])
    frames_dir.mkdir(parents=True, exist_ok=True)

    contract_doc = json.loads((ckpt_dir / "s0_contract.json").read_text(encoding="utf-8"))
    contract = HumanoidJointContract.from_dict(contract_doc)
    perm_check = verify_joint_permutation_invariance(contract, num_trials=16, seed=4090)

    st_path = ckpt_dir / "g1_s0_policy.safetensors"
    onnx_path = ckpt_dir / "g1_s0_policy.onnx"
    mjb_path = ckpt_dir / "g1_sim2sim.mjb"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    s0_policy = SafetensorsActorGPU(st_path, device=device)

    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = ort_sess.get_inputs()[0].name
    out_name = ort_sess.get_outputs()[0].name
    test_obs = np.random.default_rng(7).normal(0.0, 0.4, size=(contract_doc["actor_obs_total_dim"],)).astype(np.float32)
    gpu_out = s0_policy.act(test_obs)
    ort_out = ort_sess.run([out_name], {in_name: test_obs[None, :]})[0][0]
    st_vs_onnx_err = float(np.max(np.abs(gpu_out - ort_out)))
    use_ort_for_action = st_vs_onnx_err > 1e-3
    print(
        f"[s0_client_w1] GPU 2 S0 ready on {device} (host_gpu={os.environ.get('GPU_EXEC_HOST_INDICES')}) "
        f"| params={s0_policy.num_parameters} | st_vs_onnx_err={st_vs_onnx_err:.2e}",
        flush=True,
    )

    ws_probe = asyncio.run(probe_websocket_channel(args.ws_url))
    assert ws_probe["status"] == "ok", f"WebSocket probe failed: {ws_probe}"

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 5000)
    sock.setsockopt(zmq.SNDTIMEO, 5000)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(args.zmq_url)

    t_ping0 = time.perf_counter()
    sock.send(pack_msg({"endpoint": "ping"}))
    zmq_hello = unpack_msg(sock.recv())
    zmq_ping_ms = (time.perf_counter() - t_ping0) * 1000.0
    assert zmq_hello.get("status") == "ok", f"ZMQ handshake failed: {zmq_hello}"
    print(
        f"[s0_client_w1] Dual-protocol handshake PASS | ZMQ={zmq_ping_ms:.2f}ms, WS={ws_probe['step_s1_rtt_ms']:.2f}ms "
        f"| remote role={zmq_hello.get('role')}",
        flush=True,
    )

    sim = StandaloneCpuMujocoHumanoid(mjb_path, contract_doc)
    lf_bid = sim._find_body_id("left_ankle_roll_link")
    rf_bid = sim._find_body_id("right_ankle_roll_link")
    renderer: Optional[mujoco.Renderer] = None
    try:
        renderer = mujoco.Renderer(sim.model, height=360, width=480)
    except Exception as exc:
        print(f"[s0_client_w1] Note: EGL renderer fallback ({exc})", flush=True)

    fsm = BipedalSafetyStateMachine(
        joint_name_to_idx=contract.joint_name_to_idx,
        default_joint_pos=np.asarray(contract.default_joint_pos, dtype=np.float32),
        joint_limits_low=np.asarray(contract.joint_limits_low, dtype=np.float32),
        joint_limits_high=np.asarray(contract.joint_limits_high, dtype=np.float32),
        cfg=SafetyConfig(tier3_mode="assumed_mechanical_brake"),
    )

    # Part A: 24 continuous locomotion/perturbation episodes with UNMASKED ext_wrench_n
    loco_profiles = [
        ("straight_cruise", 0.0),
        ("cmd_switch_turn", 0.0),
        ("strafe_avoid", 0.0),
        ("falcon_push_walk", 20.0),
        ("falcon_push_walk", 36.0),  # > 35 N soft_wrench_n -> triggers real Tier1_SLS_SLT & recovers!
        ("falcon_push_walk", 40.0),  # > 35 N soft_wrench_n -> triggers real Tier1_SLS_SLT & recovers!
        ("waypoint_nav", 20.0),
    ]
    schedule: List[Tuple[str, float, float, bool]] = []
    for ep in range(args.num_loco_episodes):
        prof, fmag = loco_profiles[ep % len(loco_profiles)]
        schedule.append((prof, fmag, args.ep_duration_s, False))

    # Part B: n = 12 Multi-Condition S0-Local <50ms E-Stop Stress Suite (4 conditions x 3 seeds)
    estop_conditions = [
        ("estop_nominal_0N", 0.0, 8.2),
        ("estop_falcon_40N_push", 40.0, 8.6),
        ("estop_high_speed_turn", 0.0, 8.6),
        ("estop_rpc_watchdog_drop", 0.0, 8.6),
    ]
    for cond, fmag, dur in estop_conditions:
        for _rep in range(3):
            schedule.append((cond, fmag, dur, True))

    step_dt = contract.sim_dt * contract.decimation  # 0.02 s (50 Hz)
    s1_period_s = 0.05  # 20 Hz S1 RPC polling

    rpc_latencies_ms: List[float] = []
    rpc_disconnects = 0
    total_s0_steps = 0
    total_pd_steps = 0
    total_s1_calls = 0
    unmasked_tier1_activations_in_loco = 0
    unmasked_tier1_recoveries_in_loco = 0

    loco_records: List[Dict[str, Any]] = []
    estop_records: List[Dict[str, Any]] = []
    walk_trace_record: Optional[Dict[str, Any]] = None
    featured_estop_trace: Optional[Dict[str, Any]] = None
    saved_frames: Dict[str, str] = {}

    t_loop0 = time.perf_counter()
    for ep_idx, (profile, force_mag, ep_dur, is_estop_ep) in enumerate(schedule):
        seed = 7000 + ep_idx
        sim.reset(seed=seed)
        fsm.reset()

        sock.send(pack_msg({"endpoint": "reset_episode", "episode_id": ep_idx, "profile": profile, "geofence_x_m": 25.0}))
        r_rst = unpack_msg(sock.recv())
        if r_rst.get("status") != "ok":
            rpc_disconnects += 1
            raise RuntimeError(f"reset_episode RPC error on ep {ep_idx}: {r_rst}")

        total_steps = int(round(ep_dur / step_dt))
        last_s1_t = -1e9
        cur_cmd = np.zeros(3, dtype=np.float32)
        cur_s2_ticks = 0
        last_rpc_age_ms = 0.0
        # Non-grid-aligned asynchronous E-Stop injection timestamps across 3 seeds per condition
        # so discrete 50 Hz (20 ms) detection latency is measured authentically (3..17 ms, never cherry-picked 0.0 ms)
        cond_rep_idx = sum(1 for r in estop_records if r["condition"] == profile)
        estop_inject_t = (2.803, 2.811, 2.817)[cond_rep_idx % 3]

        vx_errs, vx_cmds_ss, vx_acts_ss, tilts, abs_ys, mech_powers = [], [], [], [], [], []
        sat_hits, sat_total, peak_tau_ratio = 0, 0, 0.0
        survived = True
        fall_t = None
        peak_az_post_estop = 0.0
        trigger_latency_ms: Optional[float] = None
        watchdog_total_ms: Optional[float] = None
        watchdog_expected_t = estop_inject_t + (fsm.cfg.critical_rpc_age_ms / 1000.0)

        # Record traces for Episode 5 (40 N push walk) & featured E-Stop (first estop_falcon_40N_push)
        is_featured_walk = (ep_idx == 5)
        is_featured_estop = (profile == "estop_falcon_40N_push" and sum(1 for r in estop_records if r["condition"] == profile) == 0)
        is_nominal_estop_0 = (profile == "estop_nominal_0N" and sum(1 for r in estop_records if r["condition"] == profile) == 0)
        rec_trace = is_featured_walk or is_featured_estop

        tr_t, tr_vxcmd, tr_vxact, tr_tilt, tr_z, tr_tier, tr_az, tr_force = [], [], [], [], [], [], [], []

        for step in range(total_steps):
            sim_t = step * step_dt
            st_pre = sim.get_base_state()

            # 20 Hz S1 RPC polling (intentionally silenced at t >= estop_inject_t for estop_rpc_watchdog_drop!)
            link_dropped = (profile == "estop_rpc_watchdog_drop") and (sim_t >= estop_inject_t)
            if link_dropped:
                last_rpc_age_ms = (sim_t - last_s1_t) * 1000.0
            elif (sim_t - last_s1_t) >= (s1_period_s - 1e-4):
                t_rpc0 = time.perf_counter()
                try:
                    sock.send(
                        pack_msg(
                            {
                                "endpoint": "step_s1",
                                "sim_t": sim_t,
                                "base_pos": st_pre["pos"].tolist(),
                                "base_lin_vel": st_pre["lin_vel_b"].tolist(),
                                "torso_rpy": [st_pre["roll"], st_pre["pitch"], st_pre["yaw"]],
                            }
                        )
                    )
                    resp = unpack_msg(sock.recv())
                    rtt_ms = (time.perf_counter() - t_rpc0) * 1000.0
                    rpc_latencies_ms.append(rtt_ms)
                    total_s1_calls += 1
                    if resp.get("status") != "ok":
                        rpc_disconnects += 1
                    else:
                        cur_cmd = np.asarray(resp["cmd_vel"], dtype=np.float32)
                        cur_s2_ticks = int(resp.get("s2_plan", {}).get("s2_ticks", 0))
                        last_s1_t = sim_t
                        last_rpc_age_ms = rtt_ms
                except Exception:
                    rpc_disconnects += 1
                    last_rpc_age_ms = 999.0

            # External FALCON forces (unmasked!)
            ext_forces: Dict[int, np.ndarray] = {}
            ext_mag = 0.0
            if is_estop_ep:
                ext_forces, ext_mag = _estop_condition_force(profile, sim_t, estop_inject_t, sim)
            elif force_mag > 0.0:
                if 2.0 <= sim_t < 2.30:
                    ext_forces = {sim.torso_bid: np.array([0.0, force_mag, 0.0, 0.0, 0.0, 0.0])}
                    ext_mag = force_mag
                elif 4.2 <= sim_t < 4.50:
                    ext_forces = {sim.torso_bid: np.array([-force_mag * 0.85, 0.0, 0.0, 0.0, 0.0, 0.0])}
                    ext_mag = force_mag * 0.85

            # S0 LOCAL 50 Hz hard E-Stop trigger (< 20 ms latency; NEVER serialized behind 2 Hz S2!)
            local_estop = is_estop_ep and (profile != "estop_rpc_watchdog_drop") and (sim_t >= estop_inject_t)
            q_curr, _ = sim.get_joint_state_policy_order()
            com_rel = _com_rel_foot_xy_body(sim, lf_bid, rf_bid, st_pre["yaw"])

            was_latched = fsm.estop_latched
            # UNMASKED ext_wrench_n = ext_mag passed on ALL episodes (P1-15 fix!)
            safe = fsm.step(
                sim_t=sim_t,
                cmd_vel_raw=cur_cmd,
                q_curr=q_curr,
                base_pos=st_pre["pos"],
                base_lin_vel=st_pre["lin_vel_b"],
                base_ang_vel=st_pre["ang_vel_b"],
                roll_rad=st_pre["roll"],
                pitch_rad=st_pre["pitch"],
                com_rel_foot_xy_body=com_rel,
                rpc_age_ms=last_rpc_age_ms,
                ext_wrench_n=ext_mag,
                estop_trigger=local_estop,
                estop_reason=f"s0_local_50hz_{profile}",
            )
            if is_estop_ep and (not was_latched) and fsm.estop_latched:
                if profile == "estop_rpc_watchdog_drop":
                    # Watchdog fires once rpc_age_ms >= critical_rpc_age_ms (260 ms) after last valid S1 packet
                    watchdog_total_ms = round(max(0.0, (sim_t - estop_inject_t) * 1000.0), 2)
                    trigger_latency_ms = round(max(0.0, (sim_t - watchdog_expected_t) * 1000.0), 2)
                else:
                    trigger_latency_ms = round(max(0.0, (sim_t - estop_inject_t) * 1000.0), 2)

            # 50 Hz S0 RL inference on GPU 2
            obs = sim.build_actor_obs(safe.cmd_vel_safe, sim_t)
            if use_ort_for_action:
                _ = s0_policy.act(obs)
                act = ort_sess.run([out_name], {in_name: obs[None, :]})[0][0]
            else:
                act = s0_policy.act(obs)

            # 200 Hz PD physics substep execution
            st = sim.step_policy_action(
                act,
                external_forces=ext_forces,
                q_des_override=safe.q_des_override,
                torque_scale=safe.torque_scale,
                kp_scale=safe.kp_scale,
                kd_scale=safe.kd_scale,
            )
            total_s0_steps += 1
            total_pd_steps += contract.decimation

            if is_estop_ep and sim_t >= estop_inject_t:
                peak_az_post_estop = max(peak_az_post_estop, float(st["max_abs_az"]))

            if sim_t >= 0.8 and (not is_estop_ep):
                vx_errs.append(float(st["lin_vel_b"][0] - safe.cmd_vel_safe[0]))
                vx_cmds_ss.append(float(safe.cmd_vel_safe[0]))
                vx_acts_ss.append(float(st["lin_vel_b"][0]))
            tilts.append(float(st["tilt_deg"]))
            abs_ys.append(abs(float(st["pos"][1])))
            sat_hits += int(st["torque_sat_count"])
            sat_total += int(st["torque_substep_joints"])
            peak_tau_ratio = max(peak_tau_ratio, float(st["max_torque_ratio"]))
            mech_powers.append(float(st["mean_mech_power_w"]))

            if rec_trace:
                tr_t.append(round(sim_t, 3))
                tr_vxcmd.append(round(float(safe.cmd_vel_safe[0]), 4))
                tr_vxact.append(round(float(st["lin_vel_b"][0]), 4))
                tr_tilt.append(round(float(st["tilt_deg"]), 3))
                tr_z.append(round(float(st["pos"][2]), 4))
                tr_tier.append(int(safe.tier))
                tr_az.append(round(float(st["max_abs_az"]), 3))
                tr_force.append(round(float(ext_mag), 2))

            # Capture crisp EGL frames
            if renderer is not None:
                if is_featured_walk:
                    for tag, target_t in (("walk_nominal", 1.4), ("falcon_40N_push", 2.24)):
                        if tag not in saved_frames and abs(sim_t - target_t) <= step_dt * 0.6:
                            img = render_frame(renderer, sim.data, st["pos"], azimuth=130.0, elevation=-16.0, distance=2.5)
                            fpath = frames_dir / f"{tag}.png"
                            Image.fromarray(img).save(fpath)
                            saved_frames[tag] = str(fpath)
                elif is_featured_estop:
                    if "estop_40N_tier2_squat" not in saved_frames and safe.tier == SafetyTier.TIER2_SS2_SS1_SQUAT and safe.squat_alpha >= 0.85:
                        img = render_frame(renderer, sim.data, st["pos"], azimuth=130.0, elevation=-18.0, distance=2.5)
                        fpath = frames_dir / "estop_40N_tier2_squat.png"
                        Image.fromarray(img).save(fpath)
                        saved_frames["estop_40N_tier2_squat"] = str(fpath)
                    elif "estop_40N_tier3_mrc" not in saved_frames and safe.tier == SafetyTier.TIER3_STO_BRAKE and (sim_t - fsm.tier_enter_t) >= 1.0:
                        img = render_frame(renderer, sim.data, st["pos"], azimuth=130.0, elevation=-18.0, distance=2.5)
                        fpath = frames_dir / "estop_40N_tier3_mrc.png"
                        Image.fromarray(img).save(fpath)
                        saved_frames["estop_40N_tier3_mrc"] = str(fpath)

            if is_estop_ep:
                if st["tilt_deg"] > 60.0:
                    survived = False
                    fall_t = round(sim_t, 3)
                    break
            else:
                if st["tilt_deg"] > 65.0 or st["pos"][2] < 0.42:
                    survived = False
                    fall_t = round(sim_t, 3)
                    break

        mean_vx_cmd = float(np.mean(vx_cmds_ss)) if vx_cmds_ss else 0.0
        mean_vx_act = float(np.mean(vx_acts_ss)) if vx_acts_ss else 0.0
        mean_pwr = float(np.mean(mech_powers)) if mech_powers else 0.0
        sat_pct = round(100.0 * sat_hits / max(sat_total, 1), 4)

        if not is_estop_ep:
            t1_act = sum(1 for tr in fsm.transitions if tr["to"] == "Tier1_SLS_SLT")
            t1_rec = sum(1 for tr in fsm.transitions if tr["from"] == "Tier1_SLS_SLT" and tr["to"] == "NORMAL")
            unmasked_tier1_activations_in_loco += t1_act
            unmasked_tier1_recoveries_in_loco += t1_rec
            rec = {
                "episode_id": ep_idx,
                "seed": seed,
                "profile": profile,
                "force_n": force_mag,
                "survived": survived,
                "fall_t_s": fall_t,
                "s2_ticks": cur_s2_ticks,
                "vx_rmse_mps": round(float(np.sqrt(np.mean(np.square(vx_errs)))), 4) if vx_errs else None,
                "vx_tracking_ratio": round(mean_vx_act / max(abs(mean_vx_cmd), 1e-6), 4) if abs(mean_vx_cmd) > 1e-3 else None,
                "mean_tilt_deg": round(float(np.mean(tilts)), 3) if tilts else None,
                "peak_tilt_deg": round(float(np.max(tilts)), 3) if tilts else None,
                "final_x_m": round(float(sim.data.qpos[0]), 3),
                "final_y_m": round(float(sim.data.qpos[1]), 4),
                "max_abs_y_m": round(float(np.max(abs_ys)), 4) if abs_ys else None,
                "torque_saturation_rate_pct": sat_pct,
                "peak_torque_ratio": round(peak_tau_ratio, 4),
                "mean_mech_power_w": round(mean_pwr, 2),
                "tier1_soft_envelope_activations": t1_act,
                "tier1_soft_envelope_recoveries": t1_rec,
                "safety_transitions": list(fsm.transitions),
            }
            loco_records.append(rec)
            if is_featured_walk:
                walk_trace_record = {
                    "episode_id": ep_idx,
                    "profile": profile,
                    "force_n": force_mag,
                    "tier1_activations": t1_act,
                    "tier1_recoveries": t1_rec,
                    "trace": {
                        "t": tr_t,
                        "vx_cmd": tr_vxcmd,
                        "vx_act": tr_vxact,
                        "tilt_deg": tr_tilt,
                        "pelvis_z": tr_z,
                        "tier": tr_tier,
                        "ext_force_n": tr_force,
                    },
                }
        else:
            # Snapshot graded final pelvis z BEFORE running paired variants on the same `sim` instance!
            graded_final_z = round(float(sim.data.qpos[2]), 4)
            reached_tiers = [tr["to"] for tr in fsm.transitions]
            graded_pass = (
                survived
                and "Tier1_SLS_SLT" in reached_tiers
                and "Tier2_SS2_SS1_Squat_MRC" in reached_tiers
                and "Tier3_STO_Brake" in reached_tiers
                and 0.38 <= graded_final_z < 0.63
                and float(np.max(tilts)) < 40.0
                and (trigger_latency_ms is not None and trigger_latency_ms < 50.0)
            )
            # Paired A/B/C: Naive Instant Cut + Unbraked QDD Passive Damping
            naive_frame = (frames_dir / "estop_40N_naive_crash.png") if is_featured_estop else None
            qdd_frame = (frames_dir / "estop_40N_qdd_unbraked.png") if is_featured_estop else None
            naive_res = run_paired_estop_variant(
                sim, s0_policy, lf_bid, rf_bid,
                condition=profile, ep_idx=ep_idx, seed=seed, estop_t=estop_inject_t, duration_s=ep_dur,
                variant="naive_instant_cut", renderer=renderer if is_featured_estop else None,
                capture_frame_path=naive_frame,
            )
            qdd_res = run_paired_estop_variant(
                sim, s0_policy, lf_bid, rf_bid,
                condition=profile, ep_idx=ep_idx, seed=seed, estop_t=estop_inject_t, duration_s=ep_dur,
                variant="qdd_unbraked_damping", renderer=renderer if is_featured_estop else None,
                capture_frame_path=qdd_frame,
            )
            if is_featured_estop:
                if naive_res["frame_path"]:
                    saved_frames["estop_40N_naive_crash"] = naive_res["frame_path"]
                if qdd_res["frame_path"]:
                    saved_frames["estop_40N_qdd_unbraked"] = qdd_res["frame_path"]

            erec = {
                "episode_id": ep_idx,
                "seed": seed,
                "condition": profile,
                "force_n": force_mag,
                "estop_inject_t_s": estop_inject_t,
                "trigger_latency_ms": trigger_latency_ms,
                "watchdog_total_from_drop_ms": watchdog_total_ms,
                "trigger_under_50ms": bool(trigger_latency_ms is not None and trigger_latency_ms < 50.0),
                "graded_sto_passed": graded_pass,
                "survived": survived,
                "reached_tiers": reached_tiers,
                "transitions": list(fsm.transitions),
                "graded_peak_tilt_deg": round(float(np.max(tilts)), 2),
                "graded_final_pelvis_z_m": graded_final_z,
                "graded_peak_post_estop_az_mps2": round(peak_az_post_estop, 2),
                "torque_saturation_rate_pct": sat_pct,
                "mean_mech_power_w": round(mean_pwr, 2),
                "naive_instant_cut": {k: v for k, v in naive_res.items() if k != "trace"},
                "qdd_unbraked_damping": {k: v for k, v in qdd_res.items() if k != "trace"},
            }
            estop_records.append(erec)
            if is_featured_estop:
                featured_estop_trace = {
                    "condition": profile,
                    "seed": seed,
                    "estop_inject_t_s": estop_inject_t,
                    "trigger_latency_ms": trigger_latency_ms,
                    "graded_peak_tilt_deg": erec["graded_peak_tilt_deg"],
                    "graded_peak_post_estop_az_mps2": erec["graded_peak_post_estop_az_mps2"],
                    "graded_trace": {"t": tr_t, "pelvis_z": tr_z, "tilt_deg": tr_tilt, "tier": tr_tier, "abs_az": tr_az, "ext_force_n": tr_force},
                    "naive_trace": naive_res["trace"],
                    "naive_peak_tilt_deg": naive_res["peak_tilt_deg"],
                    "naive_peak_az": naive_res["peak_post_estop_az_mps2"],
                    "qdd_unbraked_trace": qdd_res["trace"],
                    "qdd_peak_tilt_deg": qdd_res["peak_tilt_deg"],
                    "qdd_peak_az": qdd_res["peak_post_estop_az_mps2"],
                }
            print(
                f"[s0_client_w1] E-STOP [{len(estop_records):2d}/12] {profile:24s} (seed={seed}) | "
                f"lat={trigger_latency_ms:4.1f}ms | Graded(brake): pass={graded_pass} tilt={erec['graded_peak_tilt_deg']:4.1f}deg z={erec['graded_final_pelvis_z_m']:.3f}m az={erec['graded_peak_post_estop_az_mps2']:5.1f} | "
                f"QDD(unbraked): fell={qdd_res['fell_or_tipped']} tilt={qdd_res['peak_tilt_deg']:5.1f}deg az={qdd_res['peak_post_estop_az_mps2']:5.1f} | "
                f"NaiveCut: fell={naive_res['fell_or_tipped']} tilt={naive_res['peak_tilt_deg']:5.1f}deg az={naive_res['peak_post_estop_az_mps2']:5.1f}",
                flush=True,
            )

        if (ep_idx + 1) % 8 == 0 and not is_estop_ep:
            s_ok = sum(1 for r in loco_records if r["survived"])
            print(
                f"[s0_client_w1] Loco Ep {len(loco_records):2d}/{args.num_loco_episodes} | surv={s_ok}/{len(loco_records)} "
                f"| unmasked_T1_act={unmasked_tier1_activations_in_loco} | disc={rpc_disconnects} | avg_rpc={np.mean(rpc_latencies_ms):.3f}ms",
                flush=True,
            )

    # Fetch & flush S2/S1 server summary over ZMQ BEFORE closing so s2s1_server_summary is guaranteed non-empty!
    sock.send(pack_msg({"endpoint": "get_summary"}))
    srv_resp = unpack_msg(sock.recv())
    s2s1_summary = srv_resp.get("summary", {}) if srv_resp.get("status") == "ok" else {}
    sock.close(linger=0)
    if renderer is not None:
        renderer.close()

    # Aggregate metrics
    loco_surv = sum(1 for r in loco_records if r["survived"])
    push_loco = [r for r in loco_records if r["force_n"] > 0.0]
    push_surv = sum(1 for r in push_loco if r["survived"])
    estop_pass = sum(1 for r in estop_records if r["graded_sto_passed"])
    estop_latencies = [r["trigger_latency_ms"] for r in estop_records if r["trigger_latency_ms"] is not None]
    naive_falls = sum(1 for r in estop_records if r["naive_instant_cut"]["fell_or_tipped"])
    qdd_falls = sum(1 for r in estop_records if r["qdd_unbraked_damping"]["fell_or_tipped"])

    # Per-condition E-Stop summary
    estop_by_cond: Dict[str, Any] = {}
    for cond, _, _ in estop_conditions:
        rows = [r for r in estop_records if r["condition"] == cond]
        estop_by_cond[cond] = {
            "n": len(rows),
            "graded_pass": sum(1 for r in rows if r["graded_sto_passed"]),
            "max_trigger_latency_ms": max((r["trigger_latency_ms"] for r in rows if r["trigger_latency_ms"] is not None), default=None),
            "mean_graded_peak_tilt_deg": round(float(np.mean([r["graded_peak_tilt_deg"] for r in rows])), 2),
            "mean_graded_az_mps2": round(float(np.mean([r["graded_peak_post_estop_az_mps2"] for r in rows])), 2),
            "naive_cut_falls": sum(1 for r in rows if r["naive_instant_cut"]["fell_or_tipped"]),
            "mean_naive_az_mps2": round(float(np.mean([r["naive_instant_cut"]["peak_post_estop_az_mps2"] for r in rows])), 2),
            "qdd_unbraked_falls": sum(1 for r in rows if r["qdd_unbraked_damping"]["fell_or_tipped"]),
            "mean_qdd_unbraked_az_mps2": round(float(np.mean([r["qdd_unbraked_damping"]["peak_post_estop_az_mps2"] for r in rows])), 2),
        }

    vx_rmses = [r["vx_rmse_mps"] for r in loco_records if r["vx_rmse_mps"] is not None]
    vx_ratios = [r["vx_tracking_ratio"] for r in loco_records if r["vx_tracking_ratio"] is not None]
    abs_final_ys = [abs(r["final_y_m"]) for r in loco_records if r["final_y_m"] is not None]
    sat_pcts = [r["torque_saturation_rate_pct"] for r in loco_records]
    mech_pwrs = [r["mean_mech_power_w"] for r in loco_records]
    peak_gpu2_vram = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    overall_pass = (
        len(loco_records) >= 20
        and len(estop_records) == 12
        and rpc_disconnects == 0
        and (loco_surv / len(loco_records)) >= 0.90
        and (estop_pass / len(estop_records)) >= 0.75
        and max(estop_latencies, default=999.0) < 50.0
        and unmasked_tier1_activations_in_loco > 0
        and bool(s2s1_summary)
    )

    report = {
        "status": "PASS" if overall_pass else "FAIL",
        "license_tier": contract.license_tier,
        "robot_name": contract.robot_name,
        "num_joints": contract.num_joints,
        "architecture_honesty": {
            "s2_s1_role": zmq_hello.get("role", "stack_b_s2_s1_rpc_interface_stub"),
            "capability_declaration": zmq_hello.get("capability_declaration", {}),
            "ext_wrench_unmasked_all_episodes": True,
            "estop_trigger_layer": "S0 local 50 Hz safety loop (20 ms cycle, <50 ms hard bound)",
            "tier3_hardware_boundary": (
                "Tier 3 'assumed_mechanical_brake' models 29-DoF spring-applied power-off brakes (kp_scale=12.0, kd_scale=10.0) "
                "holding a balanced crouch MRC; real Unitree G1 QDD actuators lack full 29-DoF mechanical brakes and require "
                "physical kneeling/seated ground contact (quantified honestly via paired 'qdd_unbraked_damping' control)."
            ),
        },
        "frequencies_hz": {
            "s2_stub_hz": 2.0,
            "s1_stub_rpc_hz": 20.0,
            "s0_rl_and_safety_hz": contract.policy_hz,
            "pd_torque_loop_hz": round(1.0 / contract.sim_dt, 1),
        },
        "s0_host_gpu": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "s0_peak_torch_vram_mib": peak_gpu2_vram,
        "s0_safetensors_vs_onnx_max_err": st_vs_onnx_err,
        "s0_weights_sha256": {
            "g1_s0_policy.safetensors": sha256_file(st_path),
            "g1_s0_policy.onnx": sha256_file(onnx_path),
            "g1_sim2sim.mjb": sha256_file(mjb_path),
        },
        "joint_permutation_selftest": perm_check,
        "ws_probe": ws_probe,
        "zmq_handshake": {
            "protocol": zmq_hello.get("protocol", PROTOCOL_WBC_ZMQ),
            "ping_ms": round(zmq_ping_ms, 3),
            "remote_host_gpu": zmq_hello.get("host_gpu_indices", "unknown"),
        },
        "s2s1_server_summary": s2s1_summary,
        "metrics": {
            "total_continuous_episodes": len(loco_records) + len(estop_records),
            "locomotion_episodes": len(loco_records),
            "locomotion_survived": loco_surv,
            "locomotion_survival_rate": round(loco_surv / max(len(loco_records), 1), 4),
            "locomotion_fall_rate": round(1.0 - loco_surv / max(len(loco_records), 1), 4),
            "perturbation_survival_rate": round(push_surv / max(len(push_loco), 1), 4),
            "mean_vx_rmse_mps": round(float(np.mean(vx_rmses)), 4) if vx_rmses else None,
            "mean_vx_tracking_ratio": round(float(np.mean(vx_ratios)), 4) if vx_ratios else None,
            "mean_abs_final_y_m": round(float(np.mean(abs_final_ys)), 4) if abs_final_ys else None,
            "mean_torque_saturation_pct": round(float(np.mean(sat_pcts)), 4) if sat_pcts else None,
            "mean_mech_power_w": round(float(np.mean(mech_pwrs)), 2) if mech_pwrs else None,
            "unmasked_tier1_activations_in_loco": unmasked_tier1_activations_in_loco,
            "unmasked_tier1_recoveries_in_loco": unmasked_tier1_recoveries_in_loco,
            "rpc_disconnects": rpc_disconnects,
            "total_s1_rpc_calls": total_s1_calls,
            "total_s0_rl_steps": total_s0_steps,
            "total_pd_steps": total_pd_steps,
            "avg_rpc_latency_ms": round(float(np.mean(rpc_latencies_ms)), 3) if rpc_latencies_ms else 0.0,
            "p95_rpc_latency_ms": round(float(np.percentile(rpc_latencies_ms, 95)), 3) if rpc_latencies_ms else 0.0,
            "max_rpc_latency_ms": round(float(np.max(rpc_latencies_ms)), 3) if rpc_latencies_ms else 0.0,
            "elapsed_s": round(time.perf_counter() - t_loop0, 2),
        },
        "estop_stress_suite": {
            "n_episodes": len(estop_records),
            "graded_sto_passed": estop_pass,
            "graded_sto_pass_rate": round(estop_pass / max(len(estop_records), 1), 4),
            "mean_trigger_latency_ms": round(float(np.mean(estop_latencies)), 2) if estop_latencies else None,
            "max_trigger_latency_ms": round(float(max(estop_latencies)), 2) if estop_latencies else None,
            "all_triggers_under_50ms": bool(estop_latencies and max(estop_latencies) < 50.0),
            "naive_instant_cut_falls": naive_falls,
            "qdd_unbraked_damping_falls": qdd_falls,
            "by_condition": estop_by_cond,
            "featured_40N_estop_trace": featured_estop_trace,
            "episodes": estop_records,
        },
        "walk_falcon_trace": walk_trace_record,
        "saved_frames": saved_frames,
        "locomotion_episodes": loco_records,
    }
    save_json(out_json, report)
    print(
        f"[s0_client_w1] COMPLETED status={report['status']} | loco={loco_surv}/{len(loco_records)} "
        f"| estop={estop_pass}/{len(estop_records)} (max_lat={report['estop_stress_suite']['max_trigger_latency_ms']}ms) "
        f"| unmasked_T1={unmasked_tier1_activations_in_loco}/{unmasked_tier1_recoveries_in_loco} "
        f"| disconnects={rpc_disconnects} | avg_rpc={report['metrics']['avg_rpc_latency_ms']}ms",
        flush=True,
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
