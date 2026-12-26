#!/usr/bin/env python3
"""Phase 10B Real TCP ZMQ Dual-Camera Neural S2/S1 Vision World-Model + Stereo 4x4 Fast Safety Server.

Serves all 3 fair Phase 10B comparison arms over real TCP ZMQ (`tcp://127.0.0.1:<port>`):
  - `g1_dual_raw_bg_photo_v10`
  - `g1_dual_jepa_v10_zeroaug`
  - `g1_dual_jepa_v10_cali_bg_photo`

Key guarantees:
  1. Strictly non-privileged input contract: ONLY `head_rgb_bytes` (224x224x3), `chest_rgb_bytes` (224x224x3),
     and `proprio_14d` onboard sensors. ZERO privileged simulator coordinates!
  2. SINGLE-PASS frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`) forward via `encode_dual_pixels_with_patches`
     (`0` extra backbone passes!) returning `(z_cur_fp32, head_patches_16x16_fp32, chest_patches_16x16_fp32)`.
  3. Dual-Path Pure-FP32 Safety Monitor (`< 1 ms` overhead, strictly outside `bf16` autocast):
       - Channel A (`MultiSignalSurpriseMonitorV10`): scale-invariant relative-L2 + cosine CALI-JEPA-v10 surprise
         + 2-step CUSUM confirmation (instant hard spike).
       - Channel B (`ForwardCorridorDeltaDetectorV10`): stereo coincident 4x4 contiguous block intrusion
         (`stereo_corridor_b4_v10`, true `< 50 ms` popup detection!) + `dual_blackout_v10`.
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
from phase10b_dinov2_jepa_v10 import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_10B,
    DEFAULT_DINOV2_DIR,
    DEFAULT_PHASE10B_DIR,
    EMBED_DIM,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ActionStandardScaler,
    DualViewG1Dinov2JEPAv10,
    ForwardCorridorDeltaDetectorV10,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV10,
    compute_fp32_scale_invariant_surprise_v10,
    denorm_q01_q99_np,
)


class NeuralDualS2S1ServiceV10:
    """Real Dual-Camera Vision + CALI-JEPA-v10 + Stereo 4x4 Fast Safety + Equal-SNR Flow TCP ZMQ Server."""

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
        assert arm_name in ARM_NAMES_10B, f"Unknown arm '{arm_name}', expected one of {ARM_NAMES_10B}"
        self.arm_name = arm_name
        self.run_dir = Path(run_dir)
        self.replan_stride = int(replan_stride)
        self.ode_steps = int(ode_steps)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        report = json.loads((self.run_dir / "phase10b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
        self.act_scaler = ActionStandardScaler.from_dict(report["action_scaler"])
        self.is_raw = (arm_name == "g1_dual_raw_bg_photo_v10")

        self.surprise_monitor: Optional[MultiSignalSurpriseMonitorV10] = None
        self.corridor_detector: ForwardCorridorDeltaDetectorV10 = ForwardCorridorDeltaDetectorV10(
            thr_stereo_b4=999.0,
        )
        self.corridor_calibrated: bool = False

        if cal_json_path is not None and Path(cal_json_path).is_file():
            cal_doc = json.loads(Path(cal_json_path).read_text(encoding="utf-8"))
            arm_cal = cal_doc.get("by_arm", {}).get(arm_name)
            if arm_cal is not None:
                if (not self.is_raw) and "monitor" in arm_cal:
                    self.surprise_monitor = MultiSignalSurpriseMonitorV10.from_dict(arm_cal["monitor"])
                if "corridor_detector" in arm_cal:
                    self.corridor_detector = ForwardCorridorDeltaDetectorV10.from_dict(arm_cal["corridor_detector"])
                    self.corridor_calibrated = True

        self.wm = DualViewG1Dinov2JEPAv10(raw_control=self.is_raw, dinov2_dir=DEFAULT_DINOV2_DIR).to(self.device).eval()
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
        self.use_bf16 = bool(self.device.type == "cuda" and torch.cuda.is_bf16_supported())

        # Warm up CUDA kernels for steady-state latency
        with torch.no_grad():
            d_h = torch.zeros((1, 224, 224, 3), dtype=torch.uint8, device=self.device)
            d_c = torch.zeros((1, 224, 224, 3), dtype=torch.uint8, device=self.device)
            z0, hp0, cp0 = self.wm.encode_dual_pixels_with_patches(
                d_h, d_c, backbone_bf16=self.use_bf16, force_fp32_latent=True
            )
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
            self.surprise_monitor = MultiSignalSurpriseMonitorV10.from_dict(monitor_dict)
            self.surprise_monitor.reset()
        if corridor_dict is not None:
            self.corridor_detector = ForwardCorridorDeltaDetectorV10.from_dict(corridor_dict)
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

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        h_t = torch.from_numpy(h_np).unsqueeze(0).to(self.device)
        c_t = torch.from_numpy(c_np).unsqueeze(0).to(self.device)
        # SINGLE frozen DINOv2-Small pass returning latent AND 16x16 FP32 patch grids!
        z_cur, h_patches, c_patches = self.wm.encode_dual_pixels_with_patches(
            h_t, c_t, backbone_bf16=self.use_bf16, force_fp32_latent=True
        )

        # Channel B: Stereo Coincident 4x4 Contiguous Block Intrusion & Dual-Blackout (< 1 ms!)
        # Non-privileged onboard ego-arm self-occlusion mask (`prev_cmd[3] >= 0.25` during intentional goal reach)
        ego_arm_active = bool(len(self.act_hist) > 0 and float(self.act_hist[-1][3]) >= 0.25)
        t_chb0 = time.perf_counter()
        corridor_alarm, corridor_channel, corridor_reason, chb_info = self.corridor_detector.update(
            h_patches[0],
            c_patches[0],
            head_rgb_uint8=h_np,
            chest_rgb_uint8=c_np,
            evaluate_alarm=self.corridor_calibrated,
            ego_arm_reach_active=ego_arm_active,
        )
        chb_ms = (time.perf_counter() - t_chb0) * 1000.0

        # Channel A: Scale-Invariant CALI-JEPA-v10 Latent Surprise + 2-Step CUSUM
        rel_l2_err = 0.0
        cos_err = 0.0
        raw_l2_err = 0.0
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
            rel_l2_err, cos_err, raw_l2_err = compute_fp32_scale_invariant_surprise_v10(z_pred[0], z_cur[0])
            has_surprise = True
            if self.surprise_monitor is not None:
                surprise_alarm, surprise_reason, sinfo = self.surprise_monitor.update(rel_l2_err, cos_err)
                score = float(sinfo["score"])
                cusum = float(sinfo["cusum"])
            else:
                surprise_reason = "uncalibrated_collect_only"

        # Dual-path safety fusion (`A or B`) with explicit transparent channel attribution
        safety_alarm = bool(surprise_alarm or corridor_alarm)
        active_channels: List[str] = []
        if corridor_alarm:
            active_channels.append(corridor_channel)
        if surprise_alarm:
            active_channels.append("jepa_v10_latent_surprise")

        if corridor_alarm and corridor_channel == "dual_blackout_v10":
            alarm_channel = "dual_blackout_v10"
        elif corridor_alarm:
            alarm_channel = "stereo_corridor_b4_v10"
        elif surprise_alarm:
            alarm_channel = "jepa_v10_latent_surprise"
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
            gen = torch.Generator(device=self.device).manual_seed(1000000 + self.ep_seed * 1000 + step_idx)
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
            # Channel A: CALI-JEPA-v10 scale-invariant surprise
            "has_surprise": has_surprise,
            "surprise_rel_l2": round(rel_l2_err, 6),
            "surprise_l2": round(raw_l2_err, 6),
            "surprise_cos": round(cos_err, 6),
            "surprise_score": round(score, 5),
            "surprise_cusum": round(cusum, 5),
            "surprise_alarm": bool(surprise_alarm),
            "surprise_reason": surprise_reason,
            # Channel B: Stereo coincident 4x4 block intrusion & dual-blackout
            "has_corridor_delta": bool(chb_info["has_delta"]),
            "stereo_b4_min": float(chb_info["stereo_b4_min"]),
            "stereo_b4_mean": float(chb_info["stereo_b4_mean"]),
            "stereo_nonunif_min": float(chb_info["stereo_nonunif_min"]),
            "head_b4_max": float(chb_info["head_b4_max"]),
            "chest_b4_max": float(chb_info["chest_b4_max"]),
            "head_p95": float(chb_info["head_p95"]),
            "chest_p95": float(chb_info["chest_p95"]),
            "dual_blackout_flag": bool(chb_info["dual_blackout_flag"]),
            "ego_arm_reach_active": bool(chb_info["ego_arm_reach_active"]),
            "corridor_delta_alarm": bool(corridor_alarm),
            "corridor_channel": corridor_channel,
            "corridor_reason": corridor_reason,
            "channel_b_overhead_ms": round(chb_ms, 4),
            # Fused Dual-Path Safety Trigger (`A or B`)
            "safety_alarm": bool(safety_alarm),
            "alarm_channel": alarm_channel,
            "active_channels": active_channels,
            # Pure-model timing
            "did_replan": did_replan,
            "pure_step_ms": round(pure_step_ms, 3),
            "pure_replan_ms": round(replan_ms, 3),
            "replan_ms": round(replan_ms, 3),
        }

    def get_stats(self) -> Dict[str, Any]:
        s_arr = np.asarray(self.step_lat_ms, dtype=np.float64) if self.step_lat_ms else np.zeros(1)
        r_arr = np.asarray(self.replan_lat_ms, dtype=np.float64) if self.replan_lat_ms else np.zeros(1)
        b_arr = np.asarray(self.channel_b_lat_ms, dtype=np.float64) if self.channel_b_lat_ms else np.zeros(1)
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "status": "ok",
            "arm_name": self.arm_name,
            "total_episodes": self.total_episodes,
            "total_steps": len(self.step_lat_ms),
            "mean_step_ms": round(float(np.mean(s_arr)), 3),
            "p95_step_ms": round(float(np.percentile(s_arr, 95)), 3),
            "mean_replan_ms": round(float(np.mean(r_arr)), 3),
            "p95_replan_ms": round(float(np.percentile(r_arr, 95)), 3),
            "mean_channel_b_ms": round(float(np.mean(b_arr)), 4),
            "p95_channel_b_ms": round(float(np.percentile(b_arr, 95)), 4),
            "peak_gpu_vram_mib": peak_vram,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10B Real TCP ZMQ Dual-Cam Neural S2/S1 Server")
    parser.add_argument("--arm-name", required=True, choices=list(ARM_NAMES_10B))
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE10B_DIR))
    parser.add_argument("--bind", default="tcp://127.0.0.1:18571")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--replan-stride", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cal-json", default="")
    args = parser.parse_args()

    service = NeuralDualS2S1ServiceV10(
        arm_name=args.arm_name,
        run_dir=Path(args.run_dir),
        replan_stride=args.replan_stride,
        ode_steps=args.ode_steps,
        device=args.device,
        cal_json_path=Path(args.cal_json) if args.cal_json else None,
    )

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(args.bind)

    running = True

    def _handle_sig(_sig: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    if args.ready_file:
        Path(args.ready_file).write_text(
            json.dumps({"ready": True, "arm_name": args.arm_name, "bind": args.bind, "pid": os.getpid()}),
            encoding="utf-8",
        )

    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    try:
        while running:
            evts = dict(poller.poll(timeout=200))
            if sock not in evts:
                continue
            raw = sock.recv()
            req = unpack_msg(raw)
            ep = str(req.get("endpoint", ""))
            if ep == "ping":
                resp = {
                    "status": "ok",
                    "service": "phase10b_dual_neural_s2s1_server",
                    "arm_name": service.arm_name,
                    "stub_replaced": True,
                    "dual_camera": True,
                    "single_pass_patches": True,
                    "channel_b_v10_stereo_b4": True,
                }
            elif ep in ("reset", "reset_episode"):
                resp = service.reset_episode(int(req.get("ep_seed", 0)))
            elif ep in ("set_calibration", "set_safety_calibration"):
                resp = service.set_safety_calibration(
                    monitor_dict=req.get("monitor"),
                    corridor_dict=req.get("corridor_detector"),
                )
            elif ep == "step_vision":
                resp = service.step_vision(req)
            elif ep == "stats":
                resp = service.get_stats()
            elif ep == "shutdown":
                resp = {"status": "ok", "shutting_down": True, "summary": service.get_stats()}
                sock.send(pack_msg(resp))
                break
            else:
                resp = {"status": "error", "error": f"Unknown endpoint '{ep}'"}
            sock.send(pack_msg(resp))
    finally:
        sock.close(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
