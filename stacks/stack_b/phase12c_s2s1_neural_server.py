#!/usr/bin/env python3
"""Phase 12C Real TCP ZMQ Dual-Camera Neural S2/S1 Server.

Serves all 3 Phase 12C arms (`ARM_NAMES_12C`) over `tcp://127.0.0.1:<port>`, fixing Phase 11C:
  1. Loads `(16,)` per-chunk-step `q01`/`q99` cleanly and asserts exact flat shape `(chunk_size * action_dim,)`.
  2. **ZERO `z`/`pr` clipping** during serving (exact match with `phase12c_train.py` & `10B`).
  3. Loads strictly stripped WM `.safetensors` (asserts ZERO `backbone.*`, `idm_head.*`, `nuis_head.*`, `nuis_recon.*`!).
  4. `check_recovery_clearance` endpoint runs **posture-aware** `check_posture_aware_clearance_v12`
     (accepts `tilt_deg`, ZERO standing pre-fault patch comparison `ref_sim < 0.72`!).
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rpc_protocol import pack_msg, unpack_msg  # noqa: E402
from phase11c_subspace_cali_jepa import (  # noqa: E402
    ACTION_DIM,
    DEFAULT_DINOV2_DIR,
    HISTORY_SIZE,
    PROPRIO_DIM,
    Z_CTRL_DIM,
    ActionStandardScaler,
    ForwardCorridorDeltaDetectorV11,
    G1NavReachFlowPolicy,
    MultiSignalSurpriseMonitorV11,
    SubspaceCALIJEPAV11,
    compute_fp32_scale_invariant_surprise_v10,
    denorm_q01_q99_np,
    is_training_only_wm_key_11c,
)
from phase12c_safety import (  # noqa: E402
    DEFAULT_BARRIER_SCORE_THR_V12,
    check_posture_aware_clearance_v12,
)
from phase12c_train import ARM_NAMES_12C, DEFAULT_PHASE12C_DIR  # noqa: E402


class NeuralDualS2S1ServiceV12:
    """Real Dual-Camera Subspace-CALI-JEPA-v12 + Exact 10B Flow Serving + Posture-Aware Clearance Server."""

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
        assert arm_name in ARM_NAMES_12C, f"Unknown arm '{arm_name}', expected one of {ARM_NAMES_12C}"
        self.arm_name = arm_name
        self.run_dir = Path(run_dir)
        self.replan_stride = int(replan_stride)
        self.ode_steps = int(ode_steps)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        report = json.loads((self.run_dir / "phase12c_stage1_report.json").read_text(encoding="utf-8"))
        self.act_scaler = ActionStandardScaler.from_dict(report["action_scaler"])
        self.is_raw = arm_name == "g1_raw_bg_photo_v12"

        self.surprise_monitor: Optional[MultiSignalSurpriseMonitorV11] = None
        self.corridor_detector = ForwardCorridorDeltaDetectorV11(
            thr_hard=999.0, thr_coherent=999.0, thr_soft=999.0
        )
        self.corridor_calibrated = False
        self.barrier_score_thr = DEFAULT_BARRIER_SCORE_THR_V12

        if cal_json_path is not None and Path(cal_json_path).is_file():
            cal_doc = json.loads(Path(cal_json_path).read_text(encoding="utf-8"))
            self.barrier_score_thr = float(cal_doc.get("barrier_score_thr_v12", DEFAULT_BARRIER_SCORE_THR_V12))
            arm_cal = cal_doc.get("by_arm", {}).get(arm_name)
            if arm_cal is not None:
                if (not self.is_raw) and "monitor" in arm_cal:
                    self.surprise_monitor = MultiSignalSurpriseMonitorV11.from_dict(arm_cal["monitor"])
                if "corridor_detector" in arm_cal:
                    self.corridor_detector = ForwardCorridorDeltaDetectorV11.from_dict(arm_cal["corridor_detector"])
                    self.corridor_calibrated = True

        self.wm = SubspaceCALIJEPAV11(raw_control=self.is_raw, dinov2_dir=DEFAULT_DINOV2_DIR).to(self.device).eval()
        if not self.is_raw:
            wm_path = self.run_dir / f"{arm_name}_wm.safetensors"
            wm_sd = safetensors_load(str(wm_path), device="cpu")
            leaked = [k for k in wm_sd.keys() if is_training_only_wm_key_11c(k)]
            assert not leaked, f"Refusing unstripped WM checkpoint with training-only keys: {leaked}"
            missing, unexpected = self.wm.load_state_dict(wm_sd, strict=False)
            bad_missing = [k for k in missing if not is_training_only_wm_key_11c(k)]
            assert not bad_missing and not unexpected, f"WM load error: missing={bad_missing}, unexpected={unexpected}"

        stats = json.loads((self.run_dir / f"flow_stats_{arm_name}.json").read_text(encoding="utf-8"))
        self.chunk_size = int(stats["chunk_size"])
        self.z_mean = torch.tensor(stats["z_mean"], dtype=torch.float32, device=self.device)
        self.z_std = torch.tensor(stats["z_std"], dtype=torch.float32, device=self.device)
        self.p_mean = torch.tensor(stats["p_mean"], dtype=torch.float32, device=self.device)
        self.p_std = torch.tensor(stats["p_std"], dtype=torch.float32, device=self.device)
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)
        expected_flat = self.chunk_size * ACTION_DIM
        assert self.q01.shape == (expected_flat,), f"Expected q01 shape ({expected_flat},), got {self.q01.shape}"
        assert self.q99.shape == (expected_flat,), f"Expected q99 shape ({expected_flat},), got {self.q99.shape}"

        self.policy = G1NavReachFlowPolicy(
            embed_dim=Z_CTRL_DIM, proprio_dim=PROPRIO_DIM, chunk_size=self.chunk_size, action_dim=ACTION_DIM
        ).to(self.device).eval()
        p_sd = safetensors_load(str(self.run_dir / f"flow_policy_{arm_name}.safetensors"), device="cpu")
        self.policy.load_state_dict(p_sd, strict=True)
        self.use_bf16 = bool(self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8)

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
        barrier_score_thr: Optional[float] = None,
    ) -> Dict[str, Any]:
        if (not self.is_raw) and monitor_dict is not None:
            self.surprise_monitor = MultiSignalSurpriseMonitorV11.from_dict(monitor_dict)
            self.surprise_monitor.reset()
        if corridor_dict is not None:
            self.corridor_detector = ForwardCorridorDeltaDetectorV11.from_dict(corridor_dict)
            self.corridor_detector.reset()
            self.corridor_calibrated = True
        if barrier_score_thr is not None:
            self.barrier_score_thr = float(barrier_score_thr)
        return {
            "status": "ok",
            "calibrated": self.surprise_monitor is not None,
            "corridor_calibrated": self.corridor_calibrated,
            "barrier_score_thr": self.barrier_score_thr,
        }

    @torch.no_grad()
    def check_recovery_clearance(self, req: Dict[str, Any]) -> Dict[str, Any]:
        h_np = np.frombuffer(req["head_rgb_bytes"], dtype=np.uint8).reshape(224, 224, 3).copy()
        c_np = np.frombuffer(req["chest_rgb_bytes"], dtype=np.uint8).reshape(224, 224, 3).copy()
        tilt_deg = float(req.get("tilt_deg", 0.0))
        thr = float(req.get("barrier_score_thr", self.barrier_score_thr))
        clear, reason, info = check_posture_aware_clearance_v12(
            h_np,
            c_np,
            tilt_deg=tilt_deg,
            barrier_score_thr=thr,
        )
        return {"status": "ok", "corridor_clear": bool(clear), "reason": reason, "info": info}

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
        z_cur, h_patches, c_patches = self.wm.encode_dual_pixels_with_patches(
            h_t, c_t, backbone_bf16=self.use_bf16, force_fp32_latent=True
        )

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

        safety_alarm = bool(surprise_alarm or corridor_alarm)
        active_channels: List[str] = []
        if corridor_alarm:
            active_channels.append(corridor_channel)
        if surprise_alarm:
            active_channels.append("jepa_v12_latent_surprise")
        if corridor_alarm and corridor_channel == "dual_blackout_v11":
            alarm_channel = "dual_blackout_v12"
        elif corridor_alarm:
            alarm_channel = "stereo_corridor_b4_v12"
        elif surprise_alarm:
            alarm_channel = "jepa_v12_latent_surprise"
        else:
            alarm_channel = "nominal"

        z_prev = self.z_hist[-1] if len(self.z_hist) > 0 else z_cur
        self.z_hist.append(z_cur)

        did_replan = False
        replan_ms = 0.0
        if force_replan or len(self.chunk_queue) == 0:
            did_replan = True
            t_r0 = time.perf_counter()
            # ZERO z/pr clipping — exact parity with phase12c_train.py & proven Phase 10B recipe!
            zp_s = (z_prev - self.z_mean) / self.z_std
            zc_s = (z_cur - self.z_mean) / self.z_std
            pr_s = (torch.from_numpy(prop_np).unsqueeze(0).to(self.device) - self.p_mean) / self.p_std
            gen = torch.Generator(device=self.device).manual_seed(1200000 + self.ep_seed * 1000 + step_idx)
            chunk_n = self.policy.sample_chunk(zp_s, zc_s, pr_s, ode_steps=self.ode_steps, generator=gen)
            chunk_np = denorm_q01_q99_np(
                chunk_n.reshape(-1).cpu().numpy(), self.q01, self.q99
            ).reshape(self.chunk_size, ACTION_DIM)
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
            "has_surprise": has_surprise,
            "surprise_rel_l2": round(rel_l2_err, 6),
            "surprise_l2": round(raw_l2_err, 6),
            "surprise_cos": round(cos_err, 6),
            "surprise_score": round(score, 5),
            "surprise_cusum": round(cusum, 5),
            "surprise_alarm": bool(surprise_alarm),
            "surprise_reason": surprise_reason,
            "has_corridor_delta": bool(chb_info["has_delta"]),
            "stereo_b4_min": float(chb_info["stereo_b4_min"]),
            "stereo_b4_mean": float(chb_info["stereo_b4_mean"]),
            "stereo_nonunif_min": float(chb_info["stereo_nonunif_min"]),
            "head_b4_max": float(chb_info["head_b4_max"]),
            "chest_b4_max": float(chb_info["chest_b4_max"]),
            "cam_diff": float(chb_info["cam_diff"]),
            "head_p95": float(chb_info["head_p95"]),
            "chest_p95": float(chb_info["chest_p95"]),
            "dual_blackout_flag": bool(chb_info["dual_blackout_flag"]),
            "ego_arm_reach_active": bool(chb_info["ego_arm_reach_active"]),
            "corridor_delta_alarm": bool(corridor_alarm),
            "corridor_channel": corridor_channel,
            "corridor_reason": corridor_reason,
            "channel_b_overhead_ms": round(chb_ms, 4),
            "safety_alarm": bool(safety_alarm),
            "alarm_channel": alarm_channel,
            "active_channels": active_channels,
            "did_replan": did_replan,
            "pure_step_ms": round(pure_step_ms, 3),
            "pure_replan_ms": round(replan_ms, 3),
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
    parser = argparse.ArgumentParser(description="Phase 12C Real TCP ZMQ Dual-Cam Neural S2/S1 Server")
    parser.add_argument("--arm-name", required=True, choices=list(ARM_NAMES_12C))
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE12C_DIR))
    parser.add_argument("--bind", default="tcp://127.0.0.1:18771")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--replan-stride", type=int, default=2)
    parser.add_argument("--ode-steps", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cal-json", default="")
    args = parser.parse_args()

    service = NeuralDualS2S1ServiceV12(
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
            req = unpack_msg(sock.recv())
            ep = str(req.get("endpoint", ""))
            if ep == "ping":
                resp = {
                    "status": "ok",
                    "service": "phase12c_subspace_neural_s2s1_server",
                    "arm_name": service.arm_name,
                    "z_ctrl_dim": Z_CTRL_DIM,
                    "q01_q99_flat_dim": int(service.q01.shape[0]),
                    "z_pr_clipped": False,
                    "posture_aware_clearance_v12": True,
                }
            elif ep in ("reset", "reset_episode"):
                resp = service.reset_episode(int(req.get("ep_seed", 0)))
            elif ep in ("set_calibration", "set_safety_calibration"):
                resp = service.set_safety_calibration(
                    monitor_dict=req.get("monitor"),
                    corridor_dict=req.get("corridor_detector"),
                    barrier_score_thr=req.get("barrier_score_thr"),
                )
            elif ep == "step_vision":
                resp = service.step_vision(req)
            elif ep == "check_recovery_clearance":
                resp = service.check_recovery_clearance(req)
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
