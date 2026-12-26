#!/usr/bin/env python3
"""Dual-GPU Decoupled OOD Evaluation Client for Phase 2 Track 1 (`emb-sim-ms3:cu124` on GPU 2).

Evaluates a SmolVLA-450M LoRA policy server (`ws://policy:8000` + `tcp://policy:5555`) on
>= 20 completely unseen OOD-lit PickCube-v1 episodes (default 24 episodes, seeds 7000..7023)
over a single persistent openpi WebSocket connection (zero disconnects), plus live GR00T ZMQ probe.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import websockets
import zmq

from contract import assert_commercial_safe_task, map_vector_by_joint_names, save_json
from g10_expert_replay import _to_np, extract_joint_contract
from ood_env import OODPickCubeEnv
from rpc_protocol import PROTOCOL_GROOT_ZMQ, PROTOCOL_OPENPI_WS, pack_msg, unpack_msg


def probe_groot_zmq(zmq_url: str, sample_obs: Dict[str, Any]) -> Dict[str, Any]:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 15000)
    sock.setsockopt(zmq.SNDTIMEO, 15000)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(zmq_url)
    try:
        t0 = time.perf_counter()
        sock.send(pack_msg({"endpoint": "ping"}))
        ping_resp = unpack_msg(sock.recv())
        ping_ms = (time.perf_counter() - t0) * 1000.0
        if ping_resp.get("status") != "ok":
            raise RuntimeError(f"GR00T ZMQ ping failed: {ping_resp}")

        sock.send(pack_msg({"endpoint": "get_modality_config"}))
        mod_resp = unpack_msg(sock.recv())
        if mod_resp.get("status") != "ok":
            raise RuntimeError(f"GR00T ZMQ get_modality_config failed: {mod_resp}")

        t1 = time.perf_counter()
        sock.send(pack_msg({"endpoint": "get_action", "data": sample_obs}))
        act_resp = unpack_msg(sock.recv())
        rtt_ms = (time.perf_counter() - t1) * 1000.0
        if act_resp.get("status") != "ok":
            raise RuntimeError(f"GR00T ZMQ get_action failed: {act_resp}")
        chunk = np.asarray(act_resp["actions"], dtype=np.float32)
        return {
            "protocol": PROTOCOL_GROOT_ZMQ,
            "url": zmq_url,
            "passed": True,
            "ping_ms": round(ping_ms, 3),
            "infer_rtt_ms": round(rtt_ms, 3),
            "server_infer_ms": act_resp["server_timing"]["infer_ms"],
            "chunk_shape": list(chunk.shape),
            "base_weights_sha256": act_resp["policy_info"].get("base_weights_sha256", ""),
            "lora_adapter_sha256": act_resp["policy_info"].get("lora_adapter_sha256", ""),
            "rl_head_sha256": act_resp["policy_info"].get("rl_head_sha256", ""),
        }
    finally:
        sock.close()


async def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    license_info = assert_commercial_safe_task(args.task_id, [args.out_json])
    ood_env = OODPickCubeEnv(
        task_id=args.task_id,
        robot_uid=args.robot_uid,
        control_mode=args.control_mode,
        ood_visual=not args.clean_visual,
        image_size=128,
    )
    sim_contract = extract_joint_contract(ood_env.env, args.control_mode)

    init_state, init_imgs, _ = ood_env.reset(seed=args.seed_start)
    groot_probe = probe_groot_zmq(
        args.zmq_url,
        {
            "images": init_imgs,
            "state": init_state,
            "joint_names": sim_contract.state_joint_names,
            "prompt": license_info["default_prompt"],
        },
    )
    print(f"[vla_rpc_eval] GR00T ZMQ probe PASS: {json.dumps(groot_probe)}", flush=True)

    rpc_rtts_ms: List[float] = []
    server_infer_ms: List[float] = []
    episode_records: List[Dict[str, Any]] = []
    saved_keyframes: Optional[Dict[str, Any]] = None
    disconnects = 0
    handshake_meta: Dict[str, Any] = {}
    t_start = time.time()

    try:
        async with websockets.connect(
            args.ws_url,
            max_size=64 * 1024 * 1024,
            ping_interval=30,
            ping_timeout=60,
        ) as ws:
            handshake_meta = unpack_msg(await ws.recv())
            if handshake_meta.get("protocol") != PROTOCOL_OPENPI_WS:
                raise RuntimeError(f"Unexpected handshake protocol: {handshake_meta}")
            print(
                f"[vla_rpc_eval] Connected {args.ws_url} | label={args.label} | "
                f"arch={handshake_meta['arch']} params={handshake_meta['num_parameters']:,} "
                f"lora_sha={handshake_meta['lora_adapter_sha256'][:12]}... "
                f"rl_head={handshake_meta['enable_rl_head']}",
                flush=True,
            )

            for ep_i in range(args.num_episodes):
                seed = args.seed_start + ep_i
                state, images, info = ood_env.reset(seed=seed)

                await ws.send(pack_msg({"type": "reset", "episode_id": ep_i}))
                reset_resp = unpack_msg(await ws.recv())
                if reset_resp.get("status") != "ok":
                    raise RuntimeError(f"RPC reset failed on ep {ep_i}: {reset_resp}")

                pending_chunks: List[Tuple[int, np.ndarray]] = []
                ep_rtts: List[float] = []
                ep_return = 0.0
                ep_success = False
                ep_grasped = False
                ep_placed = False
                success_step = -1
                frames_buf: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
                want_frames = bool(args.save_keyframes_npz) and (
                    saved_keyframes is None or not saved_keyframes["success"]
                )

                for step in range(args.max_steps):
                    if step == 0 or step % args.replan_every == 0:
                        req = {
                            "type": "infer",
                            "protocol": PROTOCOL_OPENPI_WS,
                            "episode_id": ep_i,
                            "step": step,
                            "deterministic": True,
                            "return_rl_extras": False,
                            "observation": {
                                "images": images,
                                "state": state,
                                "joint_names": sim_contract.state_joint_names,
                                "prompt": license_info["default_prompt"],
                            },
                        }
                        t0 = time.perf_counter()
                        await ws.send(pack_msg(req))
                        resp = unpack_msg(await ws.recv())
                        rtt_ms = (time.perf_counter() - t0) * 1000.0
                        if resp.get("status") != "ok":
                            raise RuntimeError(f"RPC infer failed at ep={ep_i} step={step}: {resp}")
                        rpc_rtts_ms.append(rtt_ms)
                        ep_rtts.append(rtt_ms)
                        server_infer_ms.append(float(resp["server_timing"]["infer_ms"]))

                        raw_chunk = np.asarray(resp["actions"], dtype=np.float32)
                        mapped_chunk = map_vector_by_joint_names(
                            raw_chunk,
                            source_names=resp["action_joint_names"],
                            target_name_to_idx=sim_contract.action_name_to_idx,
                            limits_low=sim_contract.action_limits_low,
                            limits_high=sim_contract.action_limits_high,
                            clip_to_limits=True,
                        )
                        pending_chunks.append((step, mapped_chunk))

                    preds, weights = [], []
                    for c_start, c_arr in pending_chunks:
                        off = step - c_start
                        if 0 <= off < c_arr.shape[0]:
                            preds.append(c_arr[off])
                            weights.append(np.exp(-args.ensemble_k * (step - c_start)))
                    w = np.asarray(weights, dtype=np.float32)
                    w /= np.sum(w)
                    action = np.sum(np.stack(preds, axis=0) * w[:, None], axis=0).astype(np.float32)
                    action = np.clip(
                        action,
                        np.asarray(sim_contract.action_limits_low, dtype=np.float32),
                        np.asarray(sim_contract.action_limits_high, dtype=np.float32),
                    )

                    if want_frames:
                        frames_buf.append(
                            (step, ood_env.render_rgb(), images["base_camera"].copy(), images["hand_camera"].copy())
                        )

                    state, images, r_val, is_succ, info = ood_env.step(action)
                    ep_return += r_val
                    ep_grasped = ep_grasped or bool(_to_np(info.get("is_grasped", False)))
                    ep_placed = ep_placed or bool(_to_np(info.get("is_obj_placed", False)))
                    if is_succ:
                        ep_success = True
                        success_step = step + 1
                        if want_frames:
                            frames_buf.append(
                                (step + 1, ood_env.render_rgb(), images["base_camera"].copy(), images["hand_camera"].copy())
                            )
                        break

                final_dist = ood_env.cube_goal_dist()
                rec = {
                    "episode_index": ep_i,
                    "seed": seed,
                    "steps": success_step if ep_success else args.max_steps,
                    "success": ep_success,
                    "ever_grasped": ep_grasped,
                    "ever_placed": ep_placed,
                    "episode_return": round(ep_return, 4),
                    "final_cube_goal_dist_m": round(final_dist, 5),
                    "rpc_calls": len(ep_rtts),
                    "avg_rpc_ms": round(float(np.mean(ep_rtts)), 2) if ep_rtts else 0.0,
                }
                episode_records.append(rec)

                if want_frames and frames_buf and (
                    saved_keyframes is None or (ep_success and not saved_keyframes["success"])
                ):
                    n_b = len(frames_buf)
                    idxs = [0, n_b // 3, (2 * n_b) // 3, n_b - 1]
                    saved_keyframes = {
                        "seed": seed,
                        "success": ep_success,
                        "steps": [frames_buf[i][0] for i in idxs],
                        "renders": np.stack([frames_buf[i][1] for i in idxs], axis=0),
                        "base_cams": np.stack([frames_buf[i][2] for i in idxs], axis=0),
                        "hand_cams": np.stack([frames_buf[i][3] for i in idxs], axis=0),
                    }

                print(
                    f"[vla_rpc_eval:{args.label}] ep {ep_i+1:02d}/{args.num_episodes} (seed={seed}) | "
                    f"succ={ep_success} | grasp={ep_grasped} | ret={ep_return:.2f} | "
                    f"dist={final_dist:.4f}m | rpc={rec['avg_rpc_ms']:.1f}ms",
                    flush=True,
                )
    except websockets.ConnectionClosed:
        disconnects += 1
        raise
    finally:
        ood_env.close()

    if args.save_keyframes_npz and saved_keyframes is not None:
        kp = Path(args.save_keyframes_npz)
        kp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(kp),
            seed=np.array([saved_keyframes["seed"]]),
            success=np.array([int(saved_keyframes["success"])]),
            steps=np.asarray(saved_keyframes["steps"], dtype=np.int32),
            renders=saved_keyframes["renders"],
            base_cams=saved_keyframes["base_cams"],
            hand_cams=saved_keyframes["hand_cams"],
        )

    n_eps = len(episode_records)
    n_succ = sum(1 for r in episode_records if r["success"])
    n_grasp = sum(1 for r in episode_records if r["ever_grasped"])
    report = {
        "label": args.label,
        "status": "PASS" if (n_eps >= 20 and disconnects == 0) else "FAIL",
        "task_id": args.task_id,
        "ood_visual": not args.clean_visual,
        "seed_range": [args.seed_start, args.seed_start + n_eps - 1],
        "license_tier": license_info["license_tier"],
        "sim_host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "policy_host_gpu_indices": handshake_meta.get("host_gpu_indices", "unknown"),
        "policy_handshake": handshake_meta,
        "groot_zmq_probe": groot_probe,
        "metrics": {
            "episodes": n_eps,
            "successes": n_succ,
            "success_rate": round(n_succ / max(1, n_eps), 4),
            "ever_grasped_count": n_grasp,
            "ever_grasped_rate": round(n_grasp / max(1, n_eps), 4),
            "mean_episode_return": round(float(np.mean([r["episode_return"] for r in episode_records])), 4),
            "mean_final_dist_m": round(float(np.mean([r["final_cube_goal_dist_m"] for r in episode_records])), 5),
            "disconnects": disconnects,
            "total_rpc_calls": len(rpc_rtts_ms),
            "avg_rpc_latency_ms": round(float(np.mean(rpc_rtts_ms)), 3),
            "p95_rpc_latency_ms": round(float(np.percentile(rpc_rtts_ms, 95)), 3),
            "avg_server_infer_ms": round(float(np.mean(server_infer_ms)), 3),
            "p95_server_infer_ms": round(float(np.percentile(server_infer_ms, 95)), 3),
            "replan_every_steps": args.replan_every,
            "eval_elapsed_s": round(time.time() - t_start, 2),
        },
        "episodes": episode_records,
    }
    save_json(args.out_json, report)
    print(
        f"[vla_rpc_eval:{args.label}] DONE | SR={n_succ}/{n_eps} ({report['metrics']['success_rate']:.1%}) | "
        f"grasp={n_grasp}/{n_eps} | ret={report['metrics']['mean_episode_return']:.2f} | "
        f"disconnects={disconnects} | rpc_avg={report['metrics']['avg_rpc_latency_ms']:.1f}ms",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stack A Phase 2 OOD Dual-GPU VLA RPC Evaluator")
    parser.add_argument("--label", default="pre_rl_sft")
    parser.add_argument("--ws-url", default="ws://policy:8000")
    parser.add_argument("--zmq-url", default="tcp://policy:5555")
    parser.add_argument("--task-id", default="PickCube-v1")
    parser.add_argument("--robot-uid", default="panda_wristcam")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--num-episodes", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=104)
    parser.add_argument("--replan-every", type=int, default=8)
    parser.add_argument("--ensemble-k", type=float, default=0.05)
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--clean-visual", action="store_true")
    parser.add_argument("--save-keyframes-npz", default="")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    rep = asyncio.run(run_eval(args))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
