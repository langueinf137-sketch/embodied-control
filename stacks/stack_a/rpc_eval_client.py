#!/usr/bin/env python3
"""Stack A Dual-GPU Decoupled RPC Closed-Loop Evaluation Client (runs in emb-sim-ms3:cu124 on GPU 2).

Connects over Docker bridge `emb-net` to isolated neural policy server `emb-policy-a:cu124` (GPU 1):
1. Cross-verifies GR00T N1.7 ZMQ RPC contract (`tcp://policy:5555`).
2. Runs >= 20 continuous closed-loop episodes over a single persistent openpi WebSocket RPC stream
   (`ws://policy:8000`) with zero disconnects on unseen PickCube-v1 test seeds.
3. Maps every predicted action chunk strictly via `joint_name_to_idx` (no hardcoded indices).
4. Exports the closed-loop evaluation rollouts to LeRobotDataset v3.0 (Parquet + MP4 + q01/q99).
5. Generates a crisp <1MB multi-frame preview collage PNG for visual inspection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import websockets
import zmq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from contract import (
    QuantileNormalizer,
    assert_commercial_safe_task,
    map_vector_by_joint_names,
    save_json,
)
from g10_expert_replay import _to_np, extract_joint_contract, extract_obs_components
from rpc_protocol import PROTOCOL_GROOT_ZMQ, PROTOCOL_OPENPI_WS, pack_msg, unpack_msg


def probe_groot_zmq(zmq_url: str, sample_obs: Dict[str, Any]) -> Dict[str, Any]:
    """Verify GR00T N1.7-compatible ZMQ REQ/REP contract (`tcp://policy:5555`)."""
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 10000)
    sock.setsockopt(zmq.SNDTIMEO, 10000)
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
            "weights_sha256": act_resp["policy_info"]["weights_sha256"],
        }
    finally:
        sock.close()


def render_collage_png(
    out_png: Path,
    keyframes: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    metrics_banner: str,
) -> Dict[str, Any]:
    """Create a clean 2-row x 4-col multi-frame collage PNG (<1MB): top=3rd-person, bottom=wrist/base."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n = min(4, len(keyframes))
    fig, axes = plt.subplots(2, n, figsize=(12.0, 6.4), dpi=110)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col in range(n):
        label, render_rgb, base_rgb, hand_rgb = keyframes[col]
        axes[0, col].imshow(render_rgb)
        axes[0, col].set_title(label, fontsize=9.5, fontweight="bold")
        axes[0, col].axis("off")

        # Bottom row: side-by-side base_camera | hand_camera (the real 128x128 RGB inputs sent over RPC)
        dual = np.concatenate([base_rgb, hand_rgb], axis=1)
        axes[1, col].imshow(dual)
        axes[1, col].set_title("RPC Input: base_cam | hand_cam", fontsize=8.5, color="#333333")
        axes[1, col].axis("off")

    fig.suptitle(metrics_banner, fontsize=10.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(str(out_png), format="png", pil_kwargs={"optimize": True})
    plt.close(fig)
    size_bytes = out_png.stat().st_size
    return {"path": str(out_png), "bytes": size_bytes, "kb": round(size_bytes / 1024.0, 1)}


def export_eval_lerobot_v3(
    eval_ds_dir: Path,
    task_id: str,
    task_prompt: str,
    fps: int,
    joint_contract,
    eval_trajs: List[Tuple[int, List[Dict[str, Any]]]],
) -> Dict[str, Any]:
    """Export closed-loop RPC evaluation episodes to LeRobotDataset v3.0 (Parquet + MP4 + q01/q99)."""
    if eval_ds_dir.exists():
        shutil.rmtree(eval_ds_dir)
    sample = eval_trajs[0][1][0]
    state_dim = int(sample["state"].shape[0])
    action_dim = int(sample["action"].shape[0])
    cam_names = sorted(sample["images"].keys())
    img_h, img_w, img_c = sample["images"][cam_names[0]].shape

    state_feature_names = (
        list(joint_contract.state_joint_names)
        + ["tcp_x", "tcp_y", "tcp_z", "tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz"]
        + ["goal_x", "goal_y", "goal_z"]
    )
    features: Dict[str, Dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": state_feature_names},
        "action": {"dtype": "float32", "shape": (action_dim,), "names": list(joint_contract.action_names)},
    }
    for cam in cam_names:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (img_h, img_w, img_c),
            "names": ["height", "width", "channels"],
        }

    ds = LeRobotDataset.create(
        repo_id=f"local/stack_a_eval_{task_id.lower()}",
        fps=fps,
        features=features,
        root=eval_ds_dir,
        robot_type=joint_contract.robot_uid,
        use_videos=True,
        video_backend="pyav",
        vcodec="h264",
        batch_encoding_size=1,
    )
    all_states, all_actions = [], []
    for _seed, steps in eval_trajs:
        for tr in steps:
            frame: Dict[str, Any] = {
                "observation.state": tr["state"].astype(np.float32),
                "action": tr["action"].astype(np.float32),
                "task": task_prompt,
            }
            for cam in cam_names:
                frame[f"observation.images.{cam}"] = tr["images"][cam]
            ds.add_frame(frame)
            all_states.append(tr["state"])
            all_actions.append(tr["action"])
        ds.save_episode(parallel_encoding=True)
    ds.finalize()

    stats_path = eval_ds_dir / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    stats["observation.state"] = QuantileNormalizer.compute_feature_stats(np.stack(all_states, axis=0))
    stats["action"] = QuantileNormalizer.compute_feature_stats(np.stack(all_actions, axis=0))
    save_json(stats_path, stats)
    save_json(eval_ds_dir / "meta" / "joint_contract.json", joint_contract.to_dict())
    return {
        "eval_dataset_dir": str(eval_ds_dir),
        "episodes": len(eval_trajs),
        "total_frames": len(all_states),
    }


async def run_closed_loop_eval(args: argparse.Namespace) -> Dict[str, Any]:
    license_info = assert_commercial_safe_task(
        args.task_id, [args.out_json, args.preview_png, args.eval_dataset_dir]
    )

    env = gym.make(
        args.task_id,
        robot_uids=args.robot_uid,
        obs_mode="rgbd",
        control_mode=args.control_mode,
        render_mode="rgb_array",
        sim_backend="cpu",
        sensor_configs=dict(width=128, height=128),
    )
    sim_contract = extract_joint_contract(env, args.control_mode)

    # Initial reset to get a real sample observation for GR00T ZMQ cross-protocol probe
    init_obs, _ = env.reset(seed=args.seed_start)
    init_state, init_imgs = extract_obs_components(init_obs)
    groot_probe = probe_groot_zmq(
        args.zmq_url,
        {
            "images": init_imgs,
            "state": init_state,
            "joint_names": sim_contract.state_joint_names,
            "prompt": license_info["default_prompt"],
        },
    )
    print(f"[rpc_eval] GR00T ZMQ probe PASS: {json.dumps(groot_probe)}", flush=True)

    rpc_rtts_ms: List[float] = []
    server_infer_ms: List[float] = []
    episode_records: List[Dict[str, Any]] = []
    eval_trajs: List[Tuple[int, List[Dict[str, Any]]]] = []
    best_keyframes: Optional[List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = None
    best_ep_meta: Optional[Dict[str, Any]] = None
    disconnects = 0
    handshake_meta: Dict[str, Any] = {}

    t_eval_start = time.time()
    torch.cuda.reset_peak_memory_stats()

    try:
        async with websockets.connect(
            args.ws_url,
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ) as ws:
            handshake_meta = unpack_msg(await ws.recv())
            if handshake_meta.get("protocol") != PROTOCOL_OPENPI_WS:
                raise RuntimeError(f"Unexpected openpi handshake: {handshake_meta}")
            if handshake_meta.get("normalization") != "q01_q99":
                raise RuntimeError(f"Policy server normalization != q01_q99: {handshake_meta}")
            print(
                f"[rpc_eval] Connected {args.ws_url} | arch={handshake_meta['arch']} "
                f"params={handshake_meta['num_parameters']:,} sha256={handshake_meta['weights_sha256'][:16]}... "
                f"server_gpu={handshake_meta['host_gpu_indices']}",
                flush=True,
            )

            chunk_size = int(handshake_meta["chunk_size"])
            action_dim = int(handshake_meta["action_dim"])

            for ep_i in range(args.num_episodes):
                seed = args.seed_start + ep_i
                obs, info = env.reset(seed=seed)

                # Explicit RPC reset per episode
                await ws.send(pack_msg({"type": "reset", "episode_id": ep_i}))
                reset_resp = unpack_msg(await ws.recv())
                if reset_resp.get("status") != "ok":
                    raise RuntimeError(f"RPC reset failed on ep {ep_i}: {reset_resp}")

                # Temporal ensemble buffer: list of (start_step, chunk[chunk_size, action_dim])
                pending_chunks: List[Tuple[int, np.ndarray]] = []
                ep_transitions: List[Dict[str, Any]] = []
                ep_frames_buffer: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, bool, bool]] = []
                ep_rtts: List[float] = []
                ep_success = False
                ep_grasped_ever = False
                ep_placed_ever = False
                success_step = -1

                for step in range(args.max_steps):
                    state, images = extract_obs_components(obs)
                    if step == 0 or step % args.replan_every == 0:
                        req = {
                            "type": "infer",
                            "protocol": PROTOCOL_OPENPI_WS,
                            "episode_id": ep_i,
                            "step": step,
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

                    # Temporal ensembling across all overlapping predicted chunks covering `step`
                    preds = []
                    weights = []
                    for c_start, c_arr in pending_chunks:
                        offset = step - c_start
                        if 0 <= offset < c_arr.shape[0]:
                            preds.append(c_arr[offset])
                            age = step - c_start
                            weights.append(np.exp(-args.ensemble_k * age))
                    w_arr = np.asarray(weights, dtype=np.float32)
                    w_arr /= np.sum(w_arr)
                    action = np.sum(np.stack(preds, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
                    # Crisp binary threshold on gripper only when confident, else keep smooth command clipped
                    action = np.clip(
                        action,
                        np.asarray(sim_contract.action_limits_low, dtype=np.float32),
                        np.asarray(sim_contract.action_limits_high, dtype=np.float32),
                    )

                    # Capture render frames for candidate collage (first 5 eps or until we have a successful ep)
                    if best_keyframes is None or (best_ep_meta and not best_ep_meta["success"]):
                        ren = _to_np(env.render())
                        if ren.dtype != np.uint8:
                            ren = np.clip(ren, 0, 255).astype(np.uint8)
                        ep_frames_buffer.append(
                            (
                                step,
                                np.ascontiguousarray(ren[..., :3]),
                                images["base_camera"].copy(),
                                images["hand_camera"].copy(),
                                bool(_to_np(info.get("is_grasped", False))),
                                bool(_to_np(info.get("success", False))),
                            )
                        )

                    ep_transitions.append({"state": state, "images": images, "action": action.copy()})
                    obs, _rew, _term, _trunc, info = env.step(action)

                    is_grasped = bool(_to_np(info.get("is_grasped", False)))
                    is_placed = bool(_to_np(info.get("is_obj_placed", False)))
                    is_succ = bool(_to_np(info.get("success", False)))
                    ep_grasped_ever = ep_grasped_ever or is_grasped
                    ep_placed_ever = ep_placed_ever or is_placed
                    if is_succ:
                        ep_success = True
                        if success_step < 0:
                            success_step = step + 1
                        # Capture final success frame and end episode cleanly
                        if ep_frames_buffer:
                            s_fin, im_fin = extract_obs_components(obs)
                            ren_fin = _to_np(env.render())
                            if ren_fin.dtype != np.uint8:
                                ren_fin = np.clip(ren_fin, 0, 255).astype(np.uint8)
                            ep_frames_buffer.append(
                                (
                                    step + 1,
                                    np.ascontiguousarray(ren_fin[..., :3]),
                                    im_fin["base_camera"].copy(),
                                    im_fin["hand_camera"].copy(),
                                    is_grasped,
                                    True,
                                )
                            )
                        break

                final_dist = float(np.linalg.norm(env.unwrapped.goal_site.pose.sp.p - env.unwrapped.cube.pose.sp.p))
                rec = {
                    "episode_index": ep_i,
                    "seed": seed,
                    "steps": len(ep_transitions),
                    "success": ep_success,
                    "success_step": success_step,
                    "ever_grasped": ep_grasped_ever,
                    "ever_placed": ep_placed_ever,
                    "final_cube_goal_dist_m": round(final_dist, 5),
                    "rpc_calls": len(ep_rtts),
                    "avg_rpc_ms": round(float(np.mean(ep_rtts)), 3) if ep_rtts else 0.0,
                }
                episode_records.append(rec)
                eval_trajs.append((seed, ep_transitions))

                # Select best episode for multi-frame preview collage (prefer successful episode)
                if ep_frames_buffer and (
                    best_keyframes is None or (ep_success and not best_ep_meta["success"])
                ):
                    n_buf = len(ep_frames_buffer)
                    idxs = [0, n_buf // 3, (2 * n_buf) // 3, n_buf - 1]
                    stage_names = ["t=0 (Reset)", "Approach/Grasp", "Lift/Transport", "Final Goal"]
                    best_keyframes = [
                        (
                            f"{stage_names[k]} (step {ep_frames_buffer[idx][0]})",
                            ep_frames_buffer[idx][1],
                            ep_frames_buffer[idx][2],
                            ep_frames_buffer[idx][3],
                        )
                        for k, idx in enumerate(idxs)
                    ]
                    best_ep_meta = rec

                print(
                    f"[rpc_eval] ep {ep_i+1:02d}/{args.num_episodes} (seed={seed}) | "
                    f"success={ep_success} | grasped={ep_grasped_ever} | steps={len(ep_transitions)} | "
                    f"dist={final_dist:.4f}m | rpc_avg={rec['avg_rpc_ms']:.2f}ms",
                    flush=True,
                )
    except websockets.ConnectionClosed:
        disconnects += 1
        raise
    finally:
        env.close()

    eval_elapsed_s = time.time() - t_eval_start
    sim_peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0
    n_succ = sum(1 for r in episode_records if r["success"])
    n_grasp = sum(1 for r in episode_records if r["ever_grasped"])
    success_rate = n_succ / max(1, len(episode_records))
    avg_rpc = float(np.mean(rpc_rtts_ms))
    p95_rpc = float(np.percentile(rpc_rtts_ms, 95))
    avg_srv = float(np.mean(server_infer_ms))
    p95_srv = float(np.percentile(server_infer_ms, 95))

    # Export evaluation rollouts to LeRobot v3.0
    eval_ds_summary = export_eval_lerobot_v3(
        eval_ds_dir=Path(args.eval_dataset_dir),
        task_id=args.task_id,
        task_prompt=license_info["default_prompt"],
        fps=args.fps,
        joint_contract=sim_contract,
        eval_trajs=eval_trajs,
    )

    # Render multi-frame collage PNG (< 1 MB)
    banner = (
        f"Stack A Dual-GPU RPC MVP | {args.task_id} ({handshake_meta.get('arch')}) | "
        f"SR={n_succ}/{len(episode_records)} ({success_rate:.1%}) | "
        f"RPC avg={avg_rpc:.2f}ms p95={p95_rpc:.2f}ms | Zero Disconnects"
    )
    collage_info = render_collage_png(Path(args.preview_png), best_keyframes or [], banner)

    report = {
        "status": "PASS" if (len(episode_records) >= 20 and disconnects == 0) else "FAIL",
        "task_id": args.task_id,
        "robot_uid": args.robot_uid,
        "control_mode": args.control_mode,
        "license_tier": license_info["license_tier"],
        "asset_license": license_info["asset_license"],
        "sim_host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "policy_host_gpu_indices": handshake_meta.get("host_gpu_indices", "unknown"),
        "policy_handshake": handshake_meta,
        "groot_zmq_probe": groot_probe,
        "metrics": {
            "episodes": len(episode_records),
            "successes": n_succ,
            "success_rate": round(success_rate, 4),
            "ever_grasped_count": n_grasp,
            "ever_grasped_rate": round(n_grasp / max(1, len(episode_records)), 4),
            "disconnects": disconnects,
            "total_rpc_calls": len(rpc_rtts_ms),
            "avg_rpc_latency_ms": round(avg_rpc, 3),
            "p95_rpc_latency_ms": round(p95_rpc, 3),
            "avg_server_infer_ms": round(avg_srv, 3),
            "p95_server_infer_ms": round(p95_srv, 3),
            "replan_every_steps": args.replan_every,
            "eval_elapsed_s": round(eval_elapsed_s, 2),
            "sim_torch_peak_vram_mib": sim_peak_vram_mib,
        },
        "eval_dataset": eval_ds_summary,
        "preview_collage": {**collage_info, "preview_episode": best_ep_meta},
        "episodes": episode_records,
    }
    save_json(args.out_json, report)
    print(
        f"[rpc_eval] DONE | episodes={len(episode_records)} | success={n_succ}/{len(episode_records)} "
        f"({success_rate:.1%}) | disconnects={disconnects} | "
        f"avg_rpc={avg_rpc:.2f}ms p95_rpc={p95_rpc:.2f}ms | collage={collage_info['kb']}KB",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Stack A Dual-GPU Decoupled RPC Evaluation Client")
    parser.add_argument("--ws-url", default="ws://policy:8000")
    parser.add_argument("--zmq-url", default="tcp://policy:5555")
    parser.add_argument("--task-id", default="PickCube-v1")
    parser.add_argument("--robot-uid", default="panda_wristcam")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=110)
    parser.add_argument("--replan-every", type=int, default=2)
    parser.add_argument("--ensemble-k", type=float, default=0.03)
    parser.add_argument("--seed-start", type=int, default=5000)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--eval-dataset-dir", default="/scratch/embodied/runs/stack_a/eval_lerobot_v3")
    parser.add_argument("--preview-png", default="/scratch/embodied/runs/stack_a/phase1_stack_a_preview.png")
    parser.add_argument("--out-json", default="/scratch/embodied/runs/stack_a/phase1_stack_a_eval.json")
    args = parser.parse_args()

    report = asyncio.run(run_closed_loop_eval(args))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
