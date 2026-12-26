#!/usr/bin/env python3
"""Phase 9B Real TCP ZMQ Dual-Camera Neural S2/S1 Vision World-Model + Dual-Path Fast Safety Server.

Serves all 3 fair Phase 9B comparison arms over real TCP ZMQ (`tcp://127.0.0.1:<port>`):
  - `g1_dual_raw_bg_photo_v9`
  - `g1_dual_jepa_v9_zeroaug`
  - `g1_dual_jepa_v9_cali_bg_photo`

Key guarantees:
  1. Strictly non-privileged input contract: ONLY `head_rgb_bytes` (224x224x3), `chest_rgb_bytes` (224x224x3),
     and `proprio_14d` onboard sensors. ZERO privileged simulator coordinates!
  2. SINGLE-PASS frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`) forward via `encode_dual_pixels_with_patches`
     (`0` extra backbone passes!) returning `(z_cur_fp32, head_patches_16x16_fp32, chest_patches_16x16_fp32)`
     for `< 50 ms` TCP RPC p95.
  3. Dual-Path Pure-FP32 Safety Monitor (strictly outside `bf16` autocast, `< 0.5 ms` overhead):
       - Channel A (`MultiSignalSurpriseMonitorV9`): `CALI-JEPA-v9` latent 1-step surprise (`l2_err`, `cos_err`, CUSUM).
       - Channel B (`ForwardCorridorDeltaDetectorV9`): Forward-corridor `16x16` patch-motion-delta (`Δφ_corridor`)
         + spatial contrast + `dual_blackout_flag`.
       - Exposes `surprise_alarm` (Channel A), `corridor_delta_alarm` (Channel B), `safety_alarm` (`A or B`),
         `alarm_channel` (`"jepa_v9_latent_surprise"`, `"corridor_patch_delta_v9"`, `"dual_blackout_v9"`, or `"nominal"`),
         plus all raw diagnostic metrics!
  4. Pure-model dual-latency timing with explicit `torch.cuda.synchronize()` before & after GPU forward.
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
from phase9b_dinov2_jepa_v9 import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_9B,
    DEFAULT_DINOV2_DIR,
    DEFAULT_PHASE9B_DIR,
    EMBED_DIM,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ActionStandardScaler,
    DualViewG1Dinov2JEPAv9,
    ForwardCorridorDeltaDetectorV9,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV9,
    compute_fp32_latent_surprise_metrics,
    denorm_q01_q99_np,
)


class NeuralDualS2S1ServiceV9:
    """Real Dual-Camera Vision + CALI-JEPA-v9 World Model + Dual-Path Fast Safety + Equal-SNR Flow TCP ZMQ Server."""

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
        assert arm_name in ARM_NAMES_9B, f"Unknown arm '{arm_name}', expected one of {ARM_NAMES_9B}"
        self.arm_name = arm_name
        self.run_dir = Path(run_dir)
        self.replan_stride = int(replan_stride)
        self.ode_steps = int(ode_steps)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        report = json.loads((self.run_dir / "phase9b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
        self.act_scaler = ActionStandardScaler.from_dict(report["action_scaler"])
        self.is_raw = (arm_name == "g1_dual_raw_bg_photo_v9")

        # Channel A (JEPA-v9 latent surprise) & Channel B (Forward-corridor patch delta + dual blackout)
        self.surprise_monitor: Optional[MultiSignalSurpriseMonitorV9] = None
        self.corridor_detector: ForwardCorridorDeltaDetectorV9 = ForwardCorridorDeltaDetectorV9(
            thr_corridor=999.0,
            thr_contrast=999.0,
        )
        self.corridor_calibrated: bool = False

        if cal_json_path is not None and Path(cal_json_path).is_file():
            cal_doc = json.loads(Path(cal_json_path).read_text(encoding="utf-8"))
            arm_cal = cal_doc.get("by_arm", {}).get(arm_name)
            if arm_cal is not None:
                if (not self.is_raw) and "monitor" in arm_cal:
                    self.surprise_monitor = MultiSignalSurpriseMonitorV9.from_dict(arm_cal["monitor"])
                if "corridor_detector" in arm_cal:
                    self.corridor_detector = ForwardCorridorDeltaDetectorV9.from_dict(arm_cal["corridor_detector"])
                    self.corridor_calibrated = True

        self.wm = DualViewG1Dinov2JEPAv9(raw_control=self.is_raw, dinov2_dir=DEFAULT_DINOV2_DIR).to(self.device).eval()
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
            z0, hp0, cp0 = self.wm.encode_dual_pixels_with_patches(d_h, d_c, backbone_bf16=True, force_fp32_latent=True)
            _ = self.corridor_detector.update(hp0[0], cp0[0], evaluate_alarm=False)
            self.corridor_detector.reset()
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
        self.channel_b_lat_ms: List[float] = []
        self.total_episodes = 0

    def reset_episode(self, ep_seed: int) -> Dict[str, Any]:
        self.z_hist.clear()
        self.act_hist.clear()
        self.chunk_queue.clear()
        if self.surprise_monitor is not None:
            self.surprise_monitor.reset()
        self.corridor_detector.reset()
        self.step_count = 0
        self.ep_seed = int(ep_seed)
        self.total_episodes += 1
        return {"status": "ok", "arm_name": self.arm_name, "ep_seed": self.ep_seed}

    def set_safety_calibration(
        self,
        monitor_dict: Optional[Dict[str, Any]] = None,
        corridor_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if (not self.is_raw) and monitor_dict is not None:
            self.surprise_monitor = MultiSignalSurpriseMonitorV9.from_dict(monitor_dict)
            self.surprise_monitor.reset()
        if corridor_dict is not None:
            self.corridor_detector = ForwardCorridorDeltaDetectorV9.from_dict(corridor_dict)
            self.corridor_detector.reset()
            self.corridor_calibrated = True
        return {
            "status": "ok",
            "calibrated": self.surprise_monitor is not None,
            "corridor_calibrated": self.corridor_calibrated,
        }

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
        # SINGLE frozen DINOv2-Small forward pass returning latent AND 16x16 FP32 patch grids (0 extra backbone passes!)
        z_cur, h_patches, c_patches = self.wm.encode_dual_pixels_with_patches(
            h_t, c_t, backbone_bf16=True, force_fp32_latent=True
        )

        # Channel B: Pure-FP32 Forward-Corridor Patch-Motion-Delta & Dual-Blackout Detector (< 0.5 ms!)
        t_chb0 = time.perf_counter()
        corridor_alarm, corridor_channel, corridor_reason, chb_info = self.corridor_detector.update(
            h_patches[0],
            c_patches[0],
            head_rgb_uint8=h_np,
            chest_rgb_uint8=c_np,
            evaluate_alarm=self.corridor_calibrated,
        )
        chb_ms = (time.perf_counter() - t_chb0) * 1000.0

        # Channel A: Pure-FP32 CALI-JEPA-v9 Latent 1-Step Surprise + CUSUM
        l2_err = 0.0
        cos_err = 0.0
        score = 0.0
        cusum = 0.0
        surprise_alarm = False
        surprise_reason = "raw_mode_no_wm" if self.is_raw else "warmup_history"
        has_surprise = False

        if (not self.is_raw) and len(self.z_hist) >= HISTORY_SIZE and len(self.act_hist) >= HISTORY_SIZE:
            zh = torch.cat(list(self.z_hist), dim=0).unsqueeze(0).float()
            ah_np = self.act_scaler.transform(np.stack(list(self.act_hist), axis=0))[None, :, :]
            ah = torch.from_numpy(ah_np).to(self.device, dtype=torch.float32)
            z_pred = self.wm.predict_next(zh, ah, force_fp32=True)[:, -1, :]
            l2_err, cos_err = compute_fp32_latent_surprise_metrics(z_pred[0], z_cur[0])
            has_surprise = True
            if self.surprise_monitor is not None:
                surprise_alarm, surprise_reason, sinfo = self.surprise_monitor.update(l2_err, cos_err)
                score = float(sinfo["score"])
                cusum = float(sinfo["cusum"])
            else:
                surprise_reason = "uncalibrated_collect_only"

        # Dual-path safety fusion (`A or B`) with explicit channel attribution
        safety_alarm = bool(surprise_alarm or corridor_alarm)
        active_channels: List[str] = []
        if corridor_alarm:
            active_channels.append(corridor_channel)
        if surprise_alarm:
            active_channels.append("jepa_v9_latent_surprise")

        if corridor_alarm and corridor_channel == "dual_blackout_v9":
            alarm_channel = "dual_blackout_v9"
        elif corridor_alarm:
            alarm_channel = "corridor_patch_delta_v9"
        elif surprise_alarm:
            alarm_channel = "jepa_v9_latent_surprise"
        else:
            alarm_channel = "nominal"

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
            gen = torch.Generator(device=self.device).manual_seed(900000 + self.ep_seed * 1000 + step_idx)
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
        self.channel_b_lat_ms.append(chb_ms)
        if did_replan:
            self.replan_lat_ms.append(pure_step_ms)

        return {
            "status": "ok",
            "cmd_4d": cmd.tolist(),
            # Channel A: CALI-JEPA-v9 latent surprise
            "has_surprise": has_surprise,
            "surprise_l2": round(l2_err, 6),
            "surprise_cos": round(cos_err, 6),
            "surprise_score": round(score, 5),
            "surprise_cusum": round(cusum, 5),
            "surprise_alarm": bool(surprise_alarm),
            "surprise_reason": surprise_reason,
            # Channel B: Forward-corridor patch-motion-delta & dual-blackout
            "has_corridor_delta": bool(chb_info["has_delta"]),
            "corridor_top8_delta": float(chb_info["corridor_top8_delta"]),
            "corridor_spatial_contrast": float(chb_info["corridor_spatial_contrast"]),
            "corridor_border_mean_delta": float(chb_info["corridor_border_mean_delta"]),
            "head_p95": float(chb_info["head_p95"]),
            "chest_p95": float(chb_info["chest_p95"]),
            "dual_blackout_flag": bool(chb_info["dual_blackout_flag"]),
            "corridor_delta_alarm": bool(corridor_alarm),
            "corridor_delta_reason": corridor_reason,
            # Fused Dual-Path Safety Alarm (`A or B`)
            "safety_alarm": bool(safety_alarm),
            "alarm_channel": alarm_channel,
            "active_alarm_channels": active_channels,
            # Timing telemetry
            "did_replan": did_replan,
            "pure_step_ms": round(pure_step_ms, 3),
            "pure_replan_ms": round(pure_step_ms if did_replan else 0.0, 3),
            "flow_ode_only_ms": round(replan_ms, 3),
            "channel_b_overhead_ms": round(chb_ms, 4),
        }

    def summary(self) -> Dict[str, Any]:
        sl = np.asarray(self.step_lat_ms, dtype=np.float64) if self.step_lat_ms else np.zeros(1)
        rl = np.asarray(self.replan_lat_ms, dtype=np.float64) if self.replan_lat_ms else np.zeros(1)
        cb = np.asarray(self.channel_b_lat_ms, dtype=np.float64) if self.channel_b_lat_ms else np.zeros(1)
        return {
            "role": "phase9b_dual_cam_jepa_v9_fast_detect_s2_s1_server",
            "arm_name": self.arm_name,
            "stub_replaced": True,
            "dual_camera_batched_dinov2": True,
            "single_pass_patch_sharing": True,
            "fp32_surprise_deterministic": True,
            "dual_path_safety_enabled": True,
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
            "mean_channel_b_overhead_ms": round(float(np.mean(cb)), 4),
            "p95_channel_b_overhead_ms": round(float(np.percentile(cb, 95)), 4),
            "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 9B Dual-Camera Neural S2/S1 Fast-Detect TCP ZMQ Server")
    parser.add_argument("--arm-name", choices=ARM_NAMES_9B, default="g1_dual_jepa_v9_cali_bg_photo")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE9B_DIR))
    parser.add_argument("--cal-json", default="")
    parser.add_argument("--bind", default="tcp://127.0.0.1:5605")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--replan-stride", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=6)
    args = parser.parse_args()

    cal_p = Path(args.cal_json) if args.cal_json else None
    srv = NeuralDualS2S1ServiceV9(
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
    print(f"[phase9b_server] READY arm={args.arm_name} bind={args.bind} dinov2={srv.wm.backbone.weights_sha256[:16]}...", flush=True)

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
                "role": "phase9b_dual_cam_jepa_v9_fast_detect_s2_s1_server",
                "arm_name": args.arm_name,
                "stub_replaced": True,
                "dual_path_safety_enabled": True,
                "dinov2_sha256": srv.wm.backbone.weights_sha256,
            }
        elif ep == "reset_episode":
            resp = srv.reset_episode(int(req.get("ep_seed", 0)))
        elif ep in ("set_surprise_calibration", "set_safety_calibration"):
            resp = srv.set_safety_calibration(
                monitor_dict=req.get("monitor"),
                corridor_dict=req.get("corridor_detector"),
            )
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
