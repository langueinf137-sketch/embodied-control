#!/usr/bin/env python3
"""Phase 7B Real TCP ZMQ Dual-Camera Neural S2/S1 Vision World-Model Server.

Serves all 3 isomorphic Phase 7B arms on GPU 1 over real TCP ZMQ:
  - `g1_dual_raw_zeroaug`
  - `g1_dual_jepa_v7_zeroaug`
  - `g1_dual_jepa_v7_photojitter`

Key guarantees:
  1. Single-batch `(2, 3, 224, 224)` frozen `DINOv2-Small` (`ae1e99fc...`) forward in `bf16` for `< 50 ms` TCP RPC p95.
  2. Pure FP32 latent projection, 1-step `predict_next`, and `(l2_err, cos_err, score, cusum)` surprise calculation
     strictly OUTSIDE `bf16` autocast (eliminates Phase 6B's `seed 8100` bf16 non-determinism!).
  3. Pure-model dual-latency timing with explicit `torch.cuda.synchronize()` before & after GPU forward
     (strictly excluding perturbation & TCP serialization).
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rpc_protocol import pack_msg, unpack_msg  # noqa: E402
from phase7b_dinov2_jepa_v7 import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_7B,
    DEFAULT_DINOV2_DIR,
    EMBED_DIM,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ActionStandardScaler,
    DualViewG1Dinov2JEPAv7,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV7,
    compute_fp32_latent_surprise_metrics,
    denorm_q01_q99_np,
)
from phase7b_g1_env import DEFAULT_PHASE7B_DIR  # noqa: E402


class NeuralDualS2S1ServiceV7:
    """Real Dual-Camera Vision + JEPA-v7 World Model + Equal-SNR Flow S2/S1 TCP ZMQ Server."""

    def __init__(
        self,
        *,
        arm_name: str,
        run_dir: Path,
        replan_stride: int = 2,
        ode_steps: int = 6,
        device: str = "cuda:0",
        cal_json_path: Optional[Path] = None,
    ):
        assert arm_name in ARM_NAMES_7B, f"Unknown arm '{arm_name}', expected one of {ARM_NAMES_7B}"
        self.arm_name = arm_name
        self.run_dir = Path(run_dir)
        self.replan_stride = int(replan_stride)
        self.ode_steps = int(ode_steps)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        report = json.loads((self.run_dir / "phase7b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
        self.act_scaler = ActionStandardScaler.from_dict(report["action_scaler"])
        self.is_raw = (arm_name == "g1_dual_raw_zeroaug")

        # Load optional closed-loop calibrated MultiSignalSurpriseMonitorV7 (if already calibrated!)
        self.surprise_monitor: Optional[MultiSignalSurpriseMonitorV7] = None
        if (not self.is_raw) and cal_json_path is not None and Path(cal_json_path).is_file():
            cal_doc = json.loads(Path(cal_json_path).read_text(encoding="utf-8"))
            if arm_name in cal_doc.get("by_arm", {}):
                self.surprise_monitor = MultiSignalSurpriseMonitorV7.from_dict(cal_doc["by_arm"][arm_name]["monitor"])

        self.wm = DualViewG1Dinov2JEPAv7(raw_control=self.is_raw, dinov2_dir=DEFAULT_DINOV2_DIR).to(self.device).eval()
        if not self.is_raw:
            wm_path = self.run_dir / f"{arm_name}_wm.safetensors"
            wm_sd = safetensors_load(str(wm_path), device="cpu")
            missing, unexpected = self.wm.load_state_dict(wm_sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith("backbone.")]
            assert not bad_missing and not unexpected, f"WM load error: missing={bad_missing}, unexpected={unexpected}"

        stats = json.loads((self.run_dir / f"flow_stats_{arm_name}.json").read_text(encoding="utf-8"))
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
        p_sd = safetensors_load(str(self.run_dir / f"flow_policy_{arm_name}.safetensors"), device="cpu")
        self.policy.load_state_dict(p_sd, strict=True)

        # Warm up CUDA kernels for steady-state latency
        with torch.no_grad():
            d_h = torch.zeros((1, 224, 224, 3), dtype=torch.uint8, device=self.device)
            d_c = torch.zeros((1, 224, 224, 3), dtype=torch.uint8, device=self.device)
            z0 = self.wm.encode_dual_pixels(d_h, d_c, backbone_bf16=True, force_fp32_latent=True)
            zp = (z0 - self.z_mean) / self.z_std
            pr = torch.zeros((1, PROPRIO_DIM), dtype=torch.float32, device=self.device)
            _ = self.policy.sample_chunk(zp, zp, pr, ode_steps=self.ode_steps)
            if not self.is_raw:
                zh = z0.unsqueeze(1).expand(1, HISTORY_SIZE, -1)
                ah = torch.zeros((1, HISTORY_SIZE, ACTION_DIM), dtype=torch.float32, device=self.device)
                _ = self.wm.predict_next(zh, ah, force_fp32=True)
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
        if self.surprise_monitor is not None:
            self.surprise_monitor.reset()
        self.step_count = 0
        self.ep_seed = int(ep_seed)
        self.total_episodes += 1
        return {"status": "ok", "arm_name": self.arm_name, "ep_seed": self.ep_seed}

    def set_surprise_calibration(self, monitor_dict: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_raw:
            self.surprise_monitor = MultiSignalSurpriseMonitorV7.from_dict(monitor_dict)
            self.surprise_monitor.reset()
        return {"status": "ok", "calibrated": self.surprise_monitor is not None}

    @torch.no_grad()
    def step_vision(self, req: Dict[str, Any]) -> Dict[str, Any]:
        h_np = np.frombuffer(req["head_rgb_bytes"], dtype=np.uint8).reshape(224, 224, 3).copy()
        c_np = np.frombuffer(req["chest_rgb_bytes"], dtype=np.uint8).reshape(224, 224, 3).copy()
        prop_np = np.asarray(req["proprio_14d"], dtype=np.float32)
        step_idx = int(req.get("step_idx", self.step_count))
        force_replan = bool(req.get("force_replan", False))

        # Pure-model GPU forward timing with explicit torch.cuda.synchronize()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        h_t = torch.from_numpy(h_np).unsqueeze(0).to(self.device)
        c_t = torch.from_numpy(c_np).unsqueeze(0).to(self.device)
        # Batched DINOv2 (2,3,224,224) in bf16 + pure FP32 projector & fusion!
        z_cur = self.wm.encode_dual_pixels(h_t, c_t, backbone_bf16=True, force_fp32_latent=True)

        l2_err = 0.0
        cos_err = 0.0
        score = 0.0
        cusum = 0.0
        surprise_alarm = False
        surprise_reason = "raw_mode_no_wm" if self.is_raw else "warmup_history"
        has_surprise = False

        if (not self.is_raw) and len(self.z_hist) >= HISTORY_SIZE and len(self.act_hist) >= HISTORY_SIZE:
            zh = torch.cat(list(self.z_hist), dim=0).unsqueeze(0).float()  # (1, H, 192) FP32
            ah_np = self.act_scaler.transform(np.stack(list(self.act_hist), axis=0))[None, :, :]
            ah = torch.from_numpy(ah_np).to(self.device, dtype=torch.float32)
            # Strictly FP32 predictor & surprise metrics (zero bf16 jitter!)
            z_pred = self.wm.predict_next(zh, ah, force_fp32=True)[:, -1, :]
            l2_err, cos_err = compute_fp32_latent_surprise_metrics(z_pred[0], z_cur[0])
            has_surprise = True
            if self.surprise_monitor is not None:
                surprise_alarm, surprise_reason, sinfo = self.surprise_monitor.update(l2_err, cos_err)
                score = float(sinfo["score"])
                cusum = float(sinfo["cusum"])
            else:
                surprise_reason = "uncalibrated_collect_only"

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
            chunk_np = denorm_q01_q99_np(chunk_n.reshape(-1).cpu().numpy(), self.q01, self.q99).reshape(
                self.chunk_size, ACTION_DIM
            )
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
            self.replan_lat_ms.append(pure_step_ms)

        return {
            "status": "ok",
            "cmd_4d": cmd.tolist(),
            "has_surprise": has_surprise,
            "surprise_l2": round(l2_err, 6),
            "surprise_cos": round(cos_err, 6),
            "surprise_score": round(score, 5),
            "surprise_cusum": round(cusum, 5),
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
            "role": "phase7b_dual_cam_jepa_v7_s2_s1_server",
            "arm_name": self.arm_name,
            "stub_replaced": True,
            "dual_camera_batched_dinov2": True,
            "fp32_surprise_deterministic": True,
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
    parser = argparse.ArgumentParser(description="Phase 7B Dual-Camera Neural S2/S1 TCP ZMQ Server")
    parser.add_argument("--arm-name", choices=ARM_NAMES_7B, default="g1_dual_jepa_v7_photojitter")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE7B_DIR))
    parser.add_argument("--cal-json", default="")
    parser.add_argument("--bind", default="tcp://127.0.0.1:5585")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--replan-stride", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=6)
    args = parser.parse_args()

    cal_p = Path(args.cal_json) if args.cal_json else None
    srv = NeuralDualS2S1ServiceV7(
        arm_name=args.arm_name,
        run_dir=Path(args.run_dir),
        replan_stride=args.replan_stride,
        ode_steps=args.ode_steps,
        cal_json_path=cal_p,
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
        Path(args.ready_file).write_text(
            json.dumps({"ready": True, "arm_name": args.arm_name, "bind": args.bind}), encoding="utf-8"
        )
    print(f"[phase7b_server] READY arm={args.arm_name} bind={args.bind} dinov2={srv.wm.backbone.weights_sha256[:16]}...", flush=True)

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
                "role": "phase7b_dual_cam_jepa_v7_s2_s1_server",
                "arm_name": args.arm_name,
                "stub_replaced": True,
                "dinov2_sha256": srv.wm.backbone.weights_sha256,
            }
        elif ep == "reset_episode":
            resp = srv.reset_episode(int(req.get("ep_seed", 0)))
        elif ep == "set_surprise_calibration":
            resp = srv.set_surprise_calibration(req["monitor"])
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
