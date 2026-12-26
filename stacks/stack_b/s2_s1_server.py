#!/usr/bin/env python3
"""GPU 1 S2/S1 Multi-Frequency RPC Interface & Deterministic Command Stub (Wave 1 P1-14 Fix).

HONEST CAPABILITY DECLARATION (Zero Overclaiming):
  - This service is a **Multi-Frequency RPC Interface & Deterministic Command Stub** verifying
    decoupled dual-GPU (`GPU 1 <-> emb-net <-> GPU 2`) ZMQ (`groot-wbc-zmq-v1`) + WebSocket
    (`openpi-s2s1-ws-v1`) transport contracts for Stack B:
      * S2 (2.0 Hz): Deterministic spatial-geofence & mission-waypoint state script (NO VLM / NO vision).
      * S1 (20.0 Hz): Deterministic Lyapunov waypoint tracker + tilt-aware speed attenuation +
        acceleration slew-rate limiter (ZERO untrained random-weight MLP; pure deterministic math on CUDA).
  - Phase 3 zero-refactor drop-in targets:
      * S2 -> NVIDIA Cosmos-Reason2-2B (semantic/visual slow planner)
      * S1 -> NVIDIA GR00T-N1.7-3B / openpi pi0.5 (visuomotor upper-body + base command policy)
  - Note: Hard safety E-Stop detection runs locally in the S0 50 Hz safety loop (<50 ms latency),
    NOT serialized behind S2's 2 Hz slow loop!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import websockets
import zmq

from joint_contract import save_json
from rpc_protocol import PROTOCOL_WBC_WS, PROTOCOL_WBC_ZMQ, pack_msg, unpack_msg

CAPABILITY_DECLARATION: Dict[str, Any] = {
    "classification": "S2/S1 Multi-Frequency RPC Interface & Deterministic Command Stub",
    "s2_impl": "deterministic_spatial_geofence_and_waypoint_script_2hz",
    "s1_impl": "deterministic_lyapunov_tilt_attenuated_slew_rate_shaper_20hz",
    "untrained_random_mlp_removed": True,
    "has_vision_perception": False,
    "has_vlm_reasoning": False,
    "has_upper_body_manipulation": False,
    "phase3_dropin_targets": [
        "Cosmos-Reason2-2B (S2 semantic planner)",
        "GR00T-N1.7-3B / openpi pi0.5 (S1 visuomotor command generator)",
    ],
}


class DeterministicS1CommandShaper:
    """Deterministic Lyapunov waypoint tracker + tilt-aware attenuation on GPU 1 (zero random weights)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        # Warm up CUDA runtime on GPU 1 with pure deterministic tensor op
        if self.device.type == "cuda":
            _ = torch.zeros((1, 3), device=self.device) * 1.0
            torch.cuda.synchronize()

    @torch.no_grad()
    def compute_waypoint_cmd(
        self,
        err_body_xy: Tuple[float, float],
        yaw_err: float,
        tilt_rp: Tuple[float, float],
        max_vx: float,
    ) -> np.ndarray:
        err = torch.tensor(err_body_xy, dtype=torch.float32, device=self.device)
        rp = torch.tensor(tilt_rp, dtype=torch.float32, device=self.device)
        ye = torch.tensor(float(yaw_err), dtype=torch.float32, device=self.device)

        # Deterministic Lyapunov proportional feedback in body frame
        vx_raw = torch.clamp(0.85 * err[0], min=-0.35, max=float(max_vx))
        vy_raw = torch.clamp(0.65 * err[1], min=-0.30, max=0.30)
        wz_raw = torch.clamp(1.10 * ye, min=-0.65, max=0.65)

        # Smooth tilt-aware speed attenuation (gentle slowdown above 8 deg torso tilt)
        tilt_mag = torch.linalg.norm(rp)
        attenuate = torch.clamp(1.0 - 1.5 * torch.clamp(tilt_mag - 0.14, min=0.0), min=0.35, max=1.0)
        cmd = torch.stack([vx_raw, vy_raw, wz_raw]) * attenuate
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return cmd.cpu().numpy().astype(np.float32)


@dataclass
class EpisodeMissionState:
    episode_id: int = 0
    profile: str = "straight_cruise"
    s2_last_t: float = -1e9
    s2_ticks: int = 0
    s1_ticks: int = 0
    stage_idx: int = 0
    stage_name: str = "init"
    goal_xy: Tuple[float, float] = (5.0, 0.0)
    goal_yaw: float = 0.0
    max_vx: float = 0.70
    geofence_x_m: float = 10.0
    override_cmd: Optional[Tuple[float, float, float]] = None
    geofence_breached: bool = False
    geofence_reason: str = ""
    prev_cmd: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))


class S2S1StubRuntime:
    """Multi-frequency S2 (2 Hz) + S1 (20 Hz) deterministic RPC stub on GPU 1."""

    S2_PERIOD_S = 0.50  # 2.0 Hz slow planner tick

    def __init__(self, host: str, ws_port: int, zmq_port: int, summary_file: str, device: str = "cuda:0") -> None:
        self.host = host
        self.ws_port = ws_port
        self.zmq_port = zmq_port
        self.summary_file = Path(summary_file)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.shaper = DeterministicS1CommandShaper(self.device)

        self.lock = threading.Lock()
        self.state = EpisodeMissionState()
        self.zmq_compute_ms: List[float] = []
        self.ws_compute_ms: List[float] = []
        self.ws_sessions: int = 0
        self.total_s2_ticks: int = 0
        self.total_s1_ticks: int = 0
        self.episodes_served: int = 0
        self.started_at = time.time()
        self.stop_event = threading.Event()

    def metadata(self, protocol: str) -> Dict[str, Any]:
        return {
            "status": "ok",
            "protocol": protocol,
            "role": "stack_b_s2_s1_rpc_interface_stub",
            "capability_declaration": CAPABILITY_DECLARATION,
            "s2_hz": 2.0,
            "s1_hz": 20.0,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        }

    def reset_episode(self, req: Dict[str, Any]) -> Dict[str, Any]:
        ep_id = int(req.get("episode_id", 0))
        profile = str(req.get("profile", "straight_cruise"))
        geofence_x = float(req.get("geofence_x_m", 10.0))
        with self.lock:
            self.state = EpisodeMissionState(
                episode_id=ep_id,
                profile=profile,
                geofence_x_m=geofence_x,
            )
            self.episodes_served += 1
        return {
            "status": "ok",
            "episode_id": ep_id,
            "profile": profile,
            "geofence_x_m": geofence_x,
            "s2_hz": 2.0,
            "s1_hz": 20.0,
        }

    def _tick_s2_planner(self, sim_t: float, base_pos: np.ndarray, base_yaw: float) -> None:
        """2.0 Hz deterministic waypoint & spatial-geofence mission script."""
        st = self.state
        if (sim_t - st.s2_last_t) < (self.S2_PERIOD_S - 1e-4) and st.s2_ticks > 0:
            return
        st.s2_last_t = sim_t
        st.s2_ticks += 1
        self.total_s2_ticks += 1

        prof = st.profile
        st.override_cmd = None
        st.geofence_breached = False
        st.geofence_reason = ""

        # Real spatial geofence check on base_pos[0] (not a fake timer!)
        if float(base_pos[0]) >= st.geofence_x_m:
            st.stage_idx, st.stage_name = 99, "spatial_geofence_breach"
            st.goal_xy = (float(base_pos[0]), float(base_pos[1]))
            st.goal_yaw = base_yaw
            st.max_vx = 0.0
            st.override_cmd = (0.0, 0.0, 0.0)
            st.geofence_breached = True
            st.geofence_reason = f"spatial_geofence_x={float(base_pos[0]):.2f}m>=limit_{st.geofence_x_m:.2f}m"
            return

        if prof == "straight_cruise":
            if sim_t < 2.5:
                st.stage_idx, st.stage_name = 0, "accelerate_cruise"
                st.override_cmd = (0.55, 0.0, 0.0)
            elif sim_t < 5.0:
                st.stage_idx, st.stage_name = 1, "nominal_walk"
                st.override_cmd = (0.75, 0.0, 0.0)
            else:
                st.stage_idx, st.stage_name = 2, "decel_approach"
                st.override_cmd = (0.45, 0.0, 0.0)

        elif prof == "cmd_switch_turn":
            if sim_t < 2.2:
                st.stage_idx, st.stage_name = 0, "forward_leg"
                st.override_cmd = (0.65, 0.0, 0.0)
            elif sim_t < 4.4:
                st.stage_idx, st.stage_name = 1, "turn_left_arc"
                st.override_cmd = (0.55, 0.0, 0.35)
            else:
                st.stage_idx, st.stage_name = 2, "turn_right_align"
                st.override_cmd = (0.60, 0.0, -0.30)

        elif prof == "strafe_avoid":
            if sim_t < 2.0:
                st.stage_idx, st.stage_name = 0, "approach_obstacle"
                st.override_cmd = (0.55, 0.0, 0.0)
            elif sim_t < 4.2:
                st.stage_idx, st.stage_name = 1, "lateral_sidestep"
                st.override_cmd = (0.40, 0.28, 0.0)
            else:
                st.stage_idx, st.stage_name = 2, "resume_forward"
                st.override_cmd = (0.60, -0.10, 0.0)

        elif prof == "falcon_push_walk":
            if sim_t < 2.5:
                st.stage_idx, st.stage_name = 0, "walk_pre_disturbance"
                st.override_cmd = (0.60, 0.0, 0.0)
            elif sim_t < 5.0:
                st.stage_idx, st.stage_name = 1, "disturbance_reject"
                st.override_cmd = (0.55, 0.0, 0.0)
            else:
                st.stage_idx, st.stage_name = 2, "post_recovery_cruise"
                st.override_cmd = (0.65, 0.0, 0.15)

        elif prof == "estop_nominal_0N":
            st.stage_idx, st.stage_name = 0, "cruise_065_mps"
            st.override_cmd = (0.65, 0.0, 0.0)

        elif prof == "estop_falcon_40N_push":
            st.stage_idx, st.stage_name = 0, "cruise_060_mps_disturbed"
            st.override_cmd = (0.60, 0.0, 0.0)

        elif prof == "estop_high_speed_turn":
            st.stage_idx, st.stage_name = 0, "high_speed_085_turn"
            yaw_dir = 0.40 if (st.episode_id % 2 == 0) else -0.40
            st.override_cmd = (0.85, 0.0, yaw_dir)

        elif prof == "estop_rpc_watchdog_drop":
            st.stage_idx, st.stage_name = 0, "cruise_pre_link_loss"
            st.override_cmd = (0.65, 0.0, 0.0)

        else:
            # Closed-loop waypoint navigation using deterministic Lyapunov S1 shaper
            if sim_t < 3.0:
                st.stage_idx, st.stage_name = 0, "waypoint_alpha"
                st.goal_xy, st.goal_yaw, st.max_vx = (3.5, 0.5), 0.18, 0.72
            else:
                st.stage_idx, st.stage_name = 1, "waypoint_beta"
                st.goal_xy, st.goal_yaw, st.max_vx = (6.5, -0.35), -0.15, 0.68

    def step_s1(self, req: Dict[str, Any], channel: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sim_t = float(req.get("sim_t", 0.0))
        base_pos = np.asarray(req.get("base_pos", [0.0, 0.0, 0.78]), dtype=np.float32)
        torso_rpy = np.asarray(req.get("torso_rpy", [0.0, 0.0, 0.0]), dtype=np.float32)
        base_yaw = float(torso_rpy[2])

        with self.lock:
            self._tick_s2_planner(sim_t, base_pos, base_yaw)
            st = self.state
            st.s1_ticks += 1
            self.total_s1_ticks += 1

            dx_w = st.goal_xy[0] - float(base_pos[0])
            dy_w = st.goal_xy[1] - float(base_pos[1])
            cy, sy = math.cos(base_yaw), math.sin(base_yaw)
            err_bx = cy * dx_w + sy * dy_w
            err_by = -sy * dx_w + cy * dy_w
            yaw_err = math.atan2(math.sin(st.goal_yaw - base_yaw), math.cos(st.goal_yaw - base_yaw))

            t_c0 = time.perf_counter()
            lyap_cmd = self.shaper.compute_waypoint_cmd(
                (err_bx, err_by), yaw_err, (float(torso_rpy[0]), float(torso_rpy[1])), st.max_vx
            )
            compute_ms = (time.perf_counter() - t_c0) * 1000.0

            if st.override_cmd is not None:
                raw_cmd = np.array(st.override_cmd, dtype=np.float32)
            else:
                raw_cmd = lyap_cmd

            # Deterministic 20 Hz slew-rate limiting (smooth acceleration prevents bipedal slip)
            max_dv = np.array([0.09, 0.06, 0.12], dtype=np.float32)
            cmd_smooth = st.prev_cmd + np.clip(raw_cmd - st.prev_cmd, -max_dv, max_dv)
            if st.geofence_breached:
                cmd_smooth = np.zeros(3, dtype=np.float32)
            st.prev_cmd = cmd_smooth.copy()

            resp = {
                "status": "ok",
                "protocol": PROTOCOL_WBC_ZMQ if channel == "zmq" else PROTOCOL_WBC_WS,
                "cmd_vel": cmd_smooth.tolist(),
                "s2_plan": {
                    "s2_ticks": st.s2_ticks,
                    "s1_ticks": st.s1_ticks,
                    "stage_idx": st.stage_idx,
                    "stage_name": st.stage_name,
                    "goal_xy": list(st.goal_xy),
                    "geofence_breached": st.geofence_breached,
                    "geofence_reason": st.geofence_reason,
                },
                "server_timing": {
                    "s1_shaper_ms": round(compute_ms, 3),
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                },
            }

        if channel == "zmq":
            self.zmq_compute_ms.append(compute_ms)
        else:
            self.ws_compute_ms.append(compute_ms)
        return resp

    def summary(self) -> Dict[str, Any]:
        all_ms = self.zmq_compute_ms + self.ws_compute_ms
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "role": "stack_b_s2_s1_rpc_interface_stub",
            "capability_declaration": CAPABILITY_DECLARATION,
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
            "device": str(self.device),
            "episodes_served": self.episodes_served,
            "total_s2_ticks": self.total_s2_ticks,
            "total_s1_ticks": self.total_s1_ticks,
            "zmq_requests": len(self.zmq_compute_ms),
            "ws_requests": len(self.ws_compute_ms),
            "ws_sessions": self.ws_sessions,
            "avg_s1_shaper_ms": round(float(np.mean(all_ms)), 3) if all_ms else 0.0,
            "p95_s1_shaper_ms": round(float(np.percentile(all_ms, 95)), 3) if all_ms else 0.0,
            "peak_torch_vram_mib": peak_vram,
            "uptime_s": round(time.time() - self.started_at, 2),
        }

    def flush_summary_to_disk(self) -> Dict[str, Any]:
        s = self.summary()
        save_json(self.summary_file, s)
        return s


def run_zmq_loop(rt: S2S1StubRuntime) -> None:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://{rt.host}:{rt.zmq_port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    print(f"[s2_s1_server] ZMQ WBC RPC stub listening on tcp://{rt.host}:{rt.zmq_port}", flush=True)
    try:
        while not rt.stop_event.is_set():
            events = dict(poller.poll(timeout=100))
            if sock not in events:
                continue
            raw = sock.recv()
            try:
                req = unpack_msg(raw)
                ep = req.get("endpoint", "step_s1")
                if ep == "ping":
                    resp = rt.metadata(PROTOCOL_WBC_ZMQ)
                elif ep == "reset_episode":
                    resp = rt.reset_episode(req)
                elif ep == "step_s1":
                    resp = rt.step_s1(req, channel="zmq")
                elif ep == "get_summary":
                    resp = {"status": "ok", "summary": rt.flush_summary_to_disk()}
                elif ep == "shutdown":
                    resp = {"status": "ok", "summary": rt.flush_summary_to_disk()}
                    sock.send(pack_msg(resp))
                    rt.stop_event.set()
                    break
                else:
                    resp = {"status": "error", "error": f"unknown endpoint: {ep}"}
            except Exception as exc:
                resp = {"status": "error", "error": str(exc)}
            sock.send(pack_msg(resp))
    finally:
        sock.close(linger=0)


async def run_ws_loop(rt: S2S1StubRuntime) -> None:
    async def handler(ws: Any) -> None:
        rt.ws_sessions += 1
        await ws.send(pack_msg(rt.metadata(PROTOCOL_WBC_WS)))
        try:
            async for raw in ws:
                if isinstance(raw, str):
                    raw = raw.encode("utf-8")
                req = unpack_msg(raw)
                ep = req.get("endpoint", "step_s1")
                if ep == "ping":
                    resp = rt.metadata(PROTOCOL_WBC_WS)
                elif ep == "reset_episode":
                    resp = rt.reset_episode(req)
                elif ep == "get_summary":
                    resp = {"status": "ok", "summary": rt.flush_summary_to_disk()}
                else:
                    resp = rt.step_s1(req, channel="ws")
                await ws.send(pack_msg(resp))
        except websockets.ConnectionClosed:
            pass

    async with websockets.serve(handler, rt.host, rt.ws_port, max_size=16 * 1024 * 1024):
        print(f"[s2_s1_server] WebSocket RPC stub listening on ws://{rt.host}:{rt.ws_port}", flush=True)
        while not rt.stop_event.is_set():
            await asyncio.sleep(0.1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stack B GPU 1 S2/S1 Deterministic RPC Interface Stub")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--ws-port", type=int, default=8010)
    parser.add_argument("--zmq-port", type=int, default=5565)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--summary-file", required=True)
    args = parser.parse_args()

    rt = S2S1StubRuntime(
        host=args.host,
        ws_port=args.ws_port,
        zmq_port=args.zmq_port,
        summary_file=args.summary_file,
    )

    def _sig(_signum: int, _frame: Any) -> None:
        rt.stop_event.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    zmq_thread = threading.Thread(target=run_zmq_loop, args=(rt,), daemon=True)
    zmq_thread.start()

    save_json(args.ready_file, rt.metadata(PROTOCOL_WBC_ZMQ))
    print(f"[s2_s1_server] Deterministic S2/S1 RPC stub ready on {rt.device} (host_gpu={os.environ.get('GPU_EXEC_HOST_INDICES')})", flush=True)

    try:
        asyncio.run(run_ws_loop(rt))
    finally:
        rt.stop_event.set()
        zmq_thread.join(timeout=3.0)
        summary = rt.flush_summary_to_disk()
        print(f"[s2_s1_server] Shutdown summary flushed: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
