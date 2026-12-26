#!/usr/bin/env python3
"""Dual-Protocol Isolated Neural Policy Server for Stack A (emb-policy-a:cu124 on GPU 1).

Serves a real GPU neural network policy over Docker bridge `emb-net` speaking BOTH Phase 2 standard contracts:
  1. openpi-compatible WebSocket binary msgpack RPC: ws://0.0.0.0:8000 (alias ws://policy:8000)
  2. GR00T N1.7-compatible ZMQ REQ/REP msgpack RPC:  tcp://0.0.0.0:5555 (alias tcp://policy:5555)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import websockets
import zmq

from contract import save_json
from neural_policy import LoadedPolicyBundle
from rpc_protocol import PROTOCOL_GROOT_ZMQ, PROTOCOL_OPENPI_WS, pack_msg, unpack_msg


class PolicyServerRuntime:
    def __init__(self, bundle: LoadedPolicyBundle, host: str, ws_port: int, zmq_port: int):
        self.bundle = bundle
        self.host = host
        self.ws_port = ws_port
        self.zmq_port = zmq_port
        self.infer_lock = threading.Lock()
        self.ws_infer_ms: List[float] = []
        self.zmq_infer_ms: List[float] = []
        self.ws_sessions = 0
        self.started_at = time.time()
        self.stop_event = threading.Event()

    def metadata(self, protocol: str) -> Dict[str, Any]:
        return {
            "status": "ok",
            "protocol": protocol,
            "arch": self.bundle.cfg.arch,
            "task_id": self.bundle.cfg.task_id,
            "control_mode": self.bundle.cfg.control_mode,
            "normalization": self.bundle.cfg.normalization,
            "license_tier": self.bundle.cfg.license_tier,
            "num_parameters": self.bundle.num_parameters,
            "weights_sha256": self.bundle.weights_sha256,
            "camera_names": list(self.bundle.cfg.camera_names),
            "image_size": self.bundle.cfg.image_size,
            "state_dim": self.bundle.cfg.state_dim,
            "action_dim": self.bundle.cfg.action_dim,
            "chunk_size": self.bundle.cfg.chunk_size,
            "action_joint_names": list(self.bundle.joint_contract.action_names),
            "state_joint_names": list(self.bundle.joint_contract.state_joint_names),
            "gripper_convention": dict(self.bundle.joint_contract.gripper_convention),
            "device": str(self.bundle.device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        }

    def run_infer(self, obs: Dict[str, Any], channel: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        images = obs["images"]
        state = np.asarray(obs["state"], dtype=np.float32)
        with self.infer_lock:
            t_inf0 = time.perf_counter()
            chunk = self.bundle.predict_action_chunk(images, state)
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        if channel == "ws":
            self.ws_infer_ms.append(infer_ms)
        else:
            self.zmq_infer_ms.append(infer_ms)

        protocol = PROTOCOL_OPENPI_WS if channel == "ws" else PROTOCOL_GROOT_ZMQ
        return {
            "status": "ok",
            "protocol": protocol,
            "actions": chunk,
            "action_joint_names": list(self.bundle.joint_contract.action_names),
            "action_space": self.bundle.cfg.control_mode,
            "gripper_convention": dict(self.bundle.joint_contract.gripper_convention),
            "server_timing": {
                "infer_ms": round(infer_ms, 3),
                "total_ms": round(total_ms, 3),
            },
            "policy_info": {
                "arch": self.bundle.cfg.arch,
                "num_parameters": self.bundle.num_parameters,
                "weights_sha256": self.bundle.weights_sha256,
                "device": str(self.bundle.device),
            },
        }

    def summary(self) -> Dict[str, Any]:
        all_ms = self.ws_infer_ms + self.zmq_infer_ms
        peak_vram_mib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        cur_vram_mib = (
            round(torch.cuda.memory_allocated() / (1024.0 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "arch": self.bundle.cfg.arch,
            "num_parameters": self.bundle.num_parameters,
            "weights_sha256": self.bundle.weights_sha256,
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
            "ws_requests": len(self.ws_infer_ms),
            "zmq_requests": len(self.zmq_infer_ms),
            "total_infer_requests": len(all_ms),
            "ws_sessions": self.ws_sessions,
            "avg_server_infer_ms": round(float(np.mean(all_ms)), 3) if all_ms else 0.0,
            "p95_server_infer_ms": round(float(np.percentile(all_ms, 95)), 3) if all_ms else 0.0,
            "peak_torch_vram_mib": peak_vram_mib,
            "cur_torch_vram_mib": cur_vram_mib,
            "uptime_s": round(time.time() - self.started_at, 2),
        }


def run_zmq_groot_loop(rt: PolicyServerRuntime) -> None:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://{rt.host}:{rt.zmq_port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    print(f"[policy_server] GR00T N1.7 ZMQ RPC listening on tcp://{rt.host}:{rt.zmq_port}", flush=True)
    try:
        while not rt.stop_event.is_set():
            events = dict(poller.poll(timeout=100))
            if sock not in events:
                continue
            raw = sock.recv()
            try:
                req = unpack_msg(raw)
                ep = req.get("endpoint", "get_action")
                if ep == "ping":
                    resp = {
                        "status": "ok",
                        "pong": True,
                        "protocol": PROTOCOL_GROOT_ZMQ,
                        "weights_sha256": rt.bundle.weights_sha256,
                    }
                elif ep == "get_modality_config":
                    resp = rt.metadata(PROTOCOL_GROOT_ZMQ)
                elif ep == "reset":
                    resp = {"status": "ok", "reset": True, "protocol": PROTOCOL_GROOT_ZMQ}
                elif ep == "get_action":
                    obs = req.get("data", req.get("observation", {}))
                    resp = rt.run_infer(obs, channel="zmq")
                else:
                    resp = {"status": "error", "error": f"Unknown GR00T endpoint: {ep}"}
            except Exception as exc:
                resp = {"status": "error", "error": repr(exc)}
            sock.send(pack_msg(resp))
    finally:
        sock.close()


async def serve_ws_openpi(rt: PolicyServerRuntime, ready_file: str, summary_file: str) -> None:
    async def handler(ws):
        rt.ws_sessions += 1
        # openpi-client WebsocketClientPolicy expects server metadata handshake immediately on connect
        await ws.send(pack_msg(rt.metadata(PROTOCOL_OPENPI_WS)))
        async for raw_msg in ws:
            try:
                req = unpack_msg(raw_msg)
                req_type = req.get("type", "infer")
                if req_type == "ping":
                    resp = {
                        "status": "ok",
                        "pong": True,
                        "protocol": PROTOCOL_OPENPI_WS,
                        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
                    }
                elif req_type == "reset":
                    resp = {"status": "ok", "reset": True, "protocol": PROTOCOL_OPENPI_WS}
                elif req_type == "infer":
                    obs = req["observation"]
                    resp = rt.run_infer(obs, channel="ws")
                else:
                    resp = {"status": "error", "error": f"Unknown request type: {req_type}"}
            except Exception as exc:
                resp = {"status": "error", "error": repr(exc)}
            await ws.send(pack_msg(resp))

    stop_future = asyncio.get_running_loop().create_future()

    def _on_signal(_sig, _frame):
        rt.stop_event.set()
        if not stop_future.done():
            stop_future.get_loop().call_soon_threadsafe(stop_future.set_result, True)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    async with websockets.serve(handler, rt.host, rt.ws_port, max_size=16 * 1024 * 1024):
        print(f"[policy_server] openpi WebSocket RPC listening on ws://{rt.host}:{rt.ws_port}", flush=True)
        if ready_file:
            save_json(
                ready_file,
                {
                    "ready": True,
                    "ws_url": f"ws://policy:{rt.ws_port}",
                    "zmq_url": f"tcp://policy:{rt.zmq_port}",
                    "metadata": rt.metadata(PROTOCOL_OPENPI_WS),
                    "ts": time.time(),
                },
            )
        await stop_future

    if summary_file:
        save_json(summary_file, rt.summary())
    print(f"[policy_server] Shutdown cleanly: {json.dumps(rt.summary())}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stack A Dual-Protocol Neural Policy Server")
    parser.add_argument("--checkpoint-dir", required=True, help="Directory with model.safetensors + stats.json")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--ws-port", type=int, default=8000)
    parser.add_argument("--zmq-port", type=int, default=5555)
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--summary-file", default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    bundle = LoadedPolicyBundle(args.checkpoint_dir, device=args.device)
    print(
        f"[policy_server] Loaded {bundle.cfg.arch} ({bundle.num_parameters:,} params, "
        f"sha256={bundle.weights_sha256[:16]}...) on {bundle.device} "
        f"(host GPU {os.environ.get('GPU_EXEC_HOST_INDICES', 'unknown')})",
        flush=True,
    )

    rt = PolicyServerRuntime(bundle, args.host, args.ws_port, args.zmq_port)
    zmq_thread = threading.Thread(target=run_zmq_groot_loop, args=(rt,), daemon=True)
    zmq_thread.start()

    try:
        asyncio.run(serve_ws_openpi(rt, args.ready_file, args.summary_file))
    finally:
        rt.stop_event.set()
        zmq_thread.join(timeout=3.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
