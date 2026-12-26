#!/usr/bin/env python3
"""Phase 6B Real TCP ZMQ Neural S2/S1 Vision World-Model Service (Replaces Wave 1 Deterministic Stub!).

Runs frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`) + 9-Bug `K=4` `JEPA-v6` World Model (or Arm 1
`DINOv2-Raw` control) + Equal-SNR Rectified Flow Navigation/Reach Policy on GPU 1 over real TCP ZMQ!
  - Pure-model dual-latency timing with `torch.cuda.synchronize()` before & after GPU forward
    (strictly excluding perturbation and TCP serialization):
      * `pure_step_ms`   : every visual step (DINOv2 + projector + 1-step JEPA surprise + action lookup)
      * `pure_replan_ms` : replan steps where Flow ODE executes
  - Online Arm 3 `LatentSurpriseMonitor`: computes 1-step JEPA prediction residual `||z_pred - z_obs||_2`
    using strictly train-calibrated thresholds (zero blind-test leakage).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch
import zmq
from safetensors.torch import load_file as safetensors_load

STACK_B_DIR = Path(__file__).resolve().parent
if STACK_B_DIR.exists() and str(STACK_B_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_B_DIR))

from rpc_protocol import pack_msg, unpack_msg  # noqa: E402

from phase6b_dinov2_jepa_v6 import (
    ACTION_DIM,
    DEFAULT_DINOV2_DIR,
    EMBED_DIM,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ActionStandardScaler,
    G1Dinov2JEPAv6,
    G1NavReachFlowPolicy,
    LatentSurpriseMonitor,
    denorm_q01_q99_np,
)
from phase6b_g1_env import DEFAULT_PHASE6B_DIR


class NeuralS2S1Service:
    """Real Neural Vision + JEPA-v6 World Model + Equal-SNR Flow S2/S1 TCP ZMQ Server."""

    def __init__(
        self,
        *,
        mode: str,  # "neural_jepa_v6" | "neural_dinov2_raw"
        run_dir: Path,
        replan_stride: int = 2,
        ode_steps: int = 6,
        device: str = "cuda:0",
    ):
        assert mode in ("neural_jepa_v6", "neural_dinov2_raw")
        self.mode = mode
        self.run_dir = Path(run_dir)
        self.replan_stride = int(replan_stride)
        self.ode_steps = int(ode_steps)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        report = json.loads((self.run_dir / "phase6b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
        self.act_scaler = ActionStandardScaler.from_dict(report["action_scaler"])
        self.surprise_cal = report["latent_surprise_calibration"]
        self.surprise_monitor = LatentSurpriseMonitor.from_dict(self.surprise_cal)

        # Load frozen DINOv2-Small + JEPA-v6 (or Raw) projector & predictor
        is_raw = (mode == "neural_dinov2_raw")
        self.wm = G1Dinov2JEPAv6(raw_control=is_raw, dinov2_dir=DEFAULT_DINOV2_DIR).to(self.device).eval()
        if not is_raw:
            wm_sd = safetensors_load(str(self.run_dir / "g1_dinov2_jepa_v6_wm.safetensors"), device="cpu")
            missing, unexpected = self.wm.load_state_dict(wm_sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith("backbone.")]
            assert not bad_missing and not unexpected, f"WM load error: missing={bad_missing}, unexpected={unexpected}"

        arm_key = "g1_dinov2_raw" if is_raw else "g1_dinov2_jepa_v6"
        stats = json.loads((self.run_dir / f"flow_stats_{arm_key}.json").read_text(encoding="utf-8"))
        self.chunk_size = int(stats["chunk_size"])
        self.z_mean = torch.tensor(stats["z_mean"], dtype=torch.float32, device=self.device)
        self.z_std = torch.tensor(stats["z_std"], dtype=torch.float32, device=self.device)
        self.p_mean = torch.tensor(stats["p_mean"], dtype=torch.float32, device=self.device)
        self.p_std = torch.tensor(stats["p_std"], dtype=torch.float32, device=self.device)
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)

        self.policy = G1NavReachFlowPolicy(
            embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=self.chunk_size, action_dim=ACTION_DIM
        ).to(self.device).eval()
        p_sd = safetensors_load(str(self.run_dir / f"flow_policy_{arm_key}.safetensors"), device="cpu")
        self.policy.load_state_dict(p_sd, strict=True)

        # Warm up CUDA kernels so first episode timing is steady-state
        with torch.no_grad():
            dummy_rgb = torch.zeros((1, 224, 224, 3), dtype=torch.uint8, device=self.device)
            z0 = self.wm.encode_pixels(dummy_rgb)
            zp = (z0 - self.z_mean) / self.z_std
            pr = torch.zeros((1, PROPRIO_DIM), dtype=torch.float32, device=self.device)
            _ = self.policy.sample_chunk(zp, zp, pr, ode_steps=self.ode_steps)
            if not is_raw:
                zh = z0.unsqueeze(1).expand(1, HISTORY_SIZE, -1)
                ah = torch.zeros((1, HISTORY_SIZE, ACTION_DIM), dtype=torch.float32, device=self.device)
                _ = self.wm.predict_next(zh, ah)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

        self.z_hist: Deque[torch.Tensor] = deque(maxlen=HISTORY_SIZE)
        self.act_hist: Deque[np.ndarray] = deque(maxlen=HISTORY_SIZE)
        self.chunk_queue: Deque[np.ndarray] = deque()
        self.step_count = 0
        self.ep_seed = 0
        self.step_lat_ms: List[float] = []
        self.replan_lat_ms: List[float] = []
        self.total_episodes = 0

    def reset_episode(self, ep_seed: int) -> Dict[str, Any]:
        self.z_hist.clear()
        self.act_hist.clear()
        self.chunk_queue.clear()
        self.surprise_monitor.reset()
        self.step_count = 0
        self.ep_seed = int(ep_seed)
        self.total_episodes += 1
        return {"status": "ok", "mode": self.mode, "ep_seed": self.ep_seed}

    @torch.no_grad()
    def step_vision(self, req: Dict[str, Any]) -> Dict[str, Any]:
        rgb_bytes = req["rgb_bytes"]
        rgb_np = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(224, 224, 3).copy()
        prop_np = np.asarray(req["proprio_14d"], dtype=np.float32)
        step_idx = int(req.get("step_idx", self.step_count))
        force_replan = bool(req.get("force_replan", False))

        # Pure-model GPU forward timing with explicit cuda.synchronize() before & after
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        rgb_t = torch.from_numpy(rgb_np).unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_cur = self.wm.encode_pixels(rgb_t).float()  # (1, 192)

        # Online 1-step JEPA Latent Surprise (Arm 2 & Arm 3)
        latent_surprise = 0.0
        surprise_alarm = False
        surprise_reason = "raw_mode_no_wm"
        if self.mode == "neural_jepa_v6":
            if len(self.z_hist) >= HISTORY_SIZE and len(self.act_hist) >= HISTORY_SIZE:
                zh = torch.cat(list(self.z_hist), dim=0).unsqueeze(0)  # (1, H, 192)
                ah_np = self.act_scaler.transform(np.stack(list(self.act_hist), axis=0))[None, :, :]
                ah = torch.from_numpy(ah_np).to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_pred = self.wm.predict_next(zh, ah)[:, -1, :].float()
                latent_surprise = float(torch.linalg.norm(z_pred - z_cur, dim=-1).item())
                surprise_alarm, surprise_reason = self.surprise_monitor.update(latent_surprise)
            else:
                surprise_reason = "warmup_history"

        z_prev = self.z_hist[-1] if len(self.z_hist) > 0 else z_cur
        self.z_hist.append(z_cur)

        did_replan = False
        replan_ms = 0.0
        if force_replan or len(self.chunk_queue) == 0:
            did_replan = True
            t_r0 = time.perf_counter()
            zp_s = torch.clamp((z_prev - self.z_mean) / self.z_std, -3.5, 3.5)
            zc_s = torch.clamp((z_cur - self.z_mean) / self.z_std, -3.5, 3.5)
            pr_s = torch.clamp((torch.from_numpy(prop_np).unsqueeze(0).to(self.device) - self.p_mean) / self.p_std, -4.0, 4.0)
            gen = torch.Generator(device=self.device).manual_seed(800000 + self.ep_seed * 1000 + step_idx)
            chunk_n = self.policy.sample_chunk(zp_s, zc_s, pr_s, ode_steps=self.ode_steps, generator=gen)
            chunk_np = denorm_q01_q99_np(chunk_n.reshape(-1).cpu().numpy(), self.q01, self.q99).reshape(self.chunk_size, ACTION_DIM)
            self.chunk_queue.clear()
            for k in range(min(self.replan_stride, self.chunk_size)):
                self.chunk_queue.append(chunk_np[k])
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            replan_ms = (time.perf_counter() - t_r0) * 1000.0

        cmd = self.chunk_queue.popleft()
        cmd = np.array(
            [
                float(np.clip(cmd[0], -0.15, 0.80)),
                float(np.clip(cmd[1], -0.25, 0.25)),
                float(np.clip(cmd[2], -0.68, 0.68)),
                float(np.clip(cmd[3], 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
        self.act_hist.append(cmd.copy())
        self.step_count += 1

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        pure_step_ms = (time.perf_counter() - t0) * 1000.0

        self.step_lat_ms.append(pure_step_ms)
        if did_replan:
            self.replan_lat_ms.append(pure_step_ms)  # Full replan wall = encode + surprise + Flow ODE

        return {
            "status": "ok",
            "cmd_4d": cmd.tolist(),
            "latent_surprise": round(latent_surprise, 5),
            "surprise_alarm": bool(surprise_alarm),
            "surprise_reason": surprise_reason,
            "did_replan": did_replan,
            "pure_step_ms": round(pure_step_ms, 3),
            "pure_replan_ms": round(pure_step_ms if did_replan else 0.0, 3),
            "flow_ode_only_ms": round(replan_ms, 3),
        }

    def summary(self) -> Dict[str, Any]:
        sl = np.asarray(self.step_lat_ms, dtype=np.float64) if self.step_lat_ms else np.zeros(1)
        rl = np.asarray(self.replan_lat_ms, dtype=np.float64) if self.replan_lat_ms else np.zeros(1)
        return {
            "role": "phase6b_neural_vision_jepa_v6_s2_s1_server",
            "mode": self.mode,
            "stub_replaced": True,
            "dinov2_sha256": self.wm.backbone.weights_sha256,
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
            "episodes_served": self.total_episodes,
            "total_vision_steps": len(self.step_lat_ms),
            "total_replans": len(self.replan_lat_ms),
            "replan_stride": self.replan_stride,
            "mean_step_latency_ms": round(float(np.mean(sl)), 3),
            "p95_step_latency_ms": round(float(np.percentile(sl, 95)), 3),
            "mean_replan_latency_ms": round(float(np.mean(rl)), 3),
            "p95_replan_latency_ms": round(float(np.percentile(rl, 95)), 3),
            "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6B Neural S2/S1 TCP ZMQ Server")
    parser.add_argument("--mode", choices=("neural_jepa_v6", "neural_dinov2_raw"), default="neural_jepa_v6")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE6B_DIR))
    parser.add_argument("--bind", default="tcp://127.0.0.1:5575")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--replan-stride", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=6)
    args = parser.parse_args()

    srv = NeuralS2S1Service(
        mode=args.mode,
        run_dir=Path(args.run_dir),
        replan_stride=args.replan_stride,
        ode_steps=args.ode_steps,
    )
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(args.bind)

    stop = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    if args.ready_file:
        Path(args.ready_file).write_text(json.dumps({"ready": True, "mode": args.mode, "bind": args.bind}), encoding="utf-8")
    print(f"[phase6b_server] READY mode={args.mode} bind={args.bind} dinov2={srv.wm.backbone.weights_sha256[:16]}...", flush=True)

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    while not stop:
        ev = dict(poller.poll(200))
        if sock not in ev:
            continue
        req = unpack_msg(sock.recv())
        ep = req.get("endpoint", "")
        if ep == "ping":
            resp = {
                "status": "ok",
                "role": "phase6b_neural_vision_jepa_v6_s2_s1_server",
                "mode": args.mode,
                "stub_replaced": True,
                "dinov2_sha256": srv.wm.backbone.weights_sha256,
            }
        elif ep == "reset_episode":
            resp = srv.reset_episode(int(req.get("ep_seed", 0)))
        elif ep == "step_vision":
            resp = srv.step_vision(req)
        elif ep == "get_summary":
            resp = {"status": "ok", "summary": srv.summary()}
        elif ep == "shutdown":
            resp = {"status": "ok", "summary": srv.summary()}
            sock.send(pack_msg(resp))
            break
        else:
            resp = {"status": "error", "error": f"unknown endpoint '{ep}'"}
        sock.send(pack_msg(resp))

    sock.close(linger=0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
