#!/usr/bin/env python3
"""G1-0 (HC-5) Blocking Gate for PushCube-v1: LeRobotDataset v3.0 Export & Open-Loop Replay Audit.

Closes Phase 2 audit gap P1-16 (HC-5):
  1. Enforces HC-6 commercial-safe task firewall (PushCube-v1 Apache-2.0/BSD only).
  2. Collects verified successful PushCube-v1 expert demos (pd_joint_pos, 8-DoF, sim_backend="cpu",
     render_backend="gpu", 112x112 RGB) with STRICTLY PROPRIOCEPTIVE 16D state [qpos(9), tcp_pose(7)]
     (ZERO privileged cube_pos or goal_pos leakage into observation.state).
  3. Exports to genuine LeRobotDataset v3.0 format (Parquet + H.264 MP4 via pyav + meta/stats.json
     with q01/q99 quantiles + meta/joint_contract.json with dynamic joint_name_to_idx).
  4. Reloads strictly from disk (Parquet + decoded H.264 MP4 frame-count parity), runs 16-trial
     joint_name_to_idx permutation invariance + 4 negative rejection assertions, normalizes via
     q01/q99 -> denormalizes -> maps permuted columns via joint_name_to_idx -> replays open-loop
     into fresh ManiSkill 3 PushCube-v1 resets.
  5. Hard-blocks (exit 1) unless replay_success_rate >= 0.95 (target 20/20 = 100%).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from maniskill_fork_adapter import (
    GRIPPER_CLOSED_VALUE,
    GRIPPER_OPEN_VALUE,
    ManiSkillForkAdapter,
    assert_commercial_safe_task,
)


def compute_quantile_stats(arr: np.ndarray) -> Dict[str, List[float]]:
    x = np.asarray(arr, dtype=np.float64)
    return {
        "min": [float(v) for v in np.min(x, axis=0)],
        "max": [float(v) for v in np.max(x, axis=0)],
        "mean": [float(v) for v in np.mean(x, axis=0)],
        "std": [float(v) for v in np.std(x, axis=0)],
        "q01": [float(v) for v in np.percentile(x, 1, axis=0)],
        "q99": [float(v) for v in np.percentile(x, 99, axis=0)],
    }


def _safe_q01_q99_bounds(stats_entry: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    q01 = np.asarray(stats_entry["q01"], dtype=np.float64)
    q99 = np.asarray(stats_entry["q99"], dtype=np.float64)
    degenerate = (q99 - q01) < 1e-6
    lo = np.where(degenerate, q01 - 1.0, q01)
    hi = np.where(degenerate, q99 + 1.0, q99)
    return lo, hi


def normalize_q01_q99(arr: np.ndarray, stats_entry: Dict[str, Any]) -> np.ndarray:
    lo, hi = _safe_q01_q99_bounds(stats_entry)
    return (2.0 * (np.asarray(arr, dtype=np.float64) - lo) / (hi - lo) - 1.0).astype(np.float32)


def denormalize_q01_q99(arr_norm: np.ndarray, stats_entry: Dict[str, Any]) -> np.ndarray:
    lo, hi = _safe_q01_q99_bounds(stats_entry)
    return (0.5 * (np.asarray(arr_norm, dtype=np.float64) + 1.0) * (hi - lo) + lo).astype(np.float32)


def map_by_joint_names(
    vec: np.ndarray,
    source_names: List[str],
    target_name_to_idx: Dict[str, int],
    limits_low: List[float],
    limits_high: List[float],
    limit_tol: float = 1e-2,
) -> np.ndarray:
    """Strict dynamic joint_name_to_idx routing with NaN, unknown-joint, missing-dim & limit guards."""
    x = np.asarray(vec, dtype=np.float32)
    if x.ndim == 1:
        x_2d = x[None, :]
        squeeze = True
    else:
        x_2d = x
        squeeze = False

    if not np.all(np.isfinite(x_2d)):
        raise ValueError("Non-finite (NaN/Inf) value detected in action/state vector")
    if len(source_names) != x_2d.shape[1]:
        raise ValueError(f"source_names len {len(source_names)} != vector dim {x_2d.shape[1]}")
    if set(source_names) != set(target_name_to_idx.keys()):
        missing = set(target_name_to_idx.keys()) - set(source_names)
        unknown = set(source_names) - set(target_name_to_idx.keys())
        raise ValueError(f"Joint contract mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")

    out = np.empty((x_2d.shape[0], len(target_name_to_idx)), dtype=np.float32)
    for src_i, name in enumerate(source_names):
        dst_i = target_name_to_idx[name]
        out[:, dst_i] = x_2d[:, src_i]

    lo = np.asarray(limits_low, dtype=np.float32) - limit_tol
    hi = np.asarray(limits_high, dtype=np.float32) + limit_tol
    if np.any(out < lo) or np.any(out > hi):
        raise ValueError("Action vector violates joint limits contract")
    return out[0] if squeeze else out


def verify_permutation_and_negative_guards(
    sample_actions: np.ndarray,
    action_names: List[str],
    action_name_to_idx: Dict[str, int],
    limits_low: List[float],
    limits_high: List[float],
    trials: int = 16,
) -> Dict[str, Any]:
    rng = np.random.default_rng(2026)
    max_err = 0.0
    for _ in range(trials):
        perm = rng.permutation(len(action_names))
        perm_names = [action_names[i] for i in perm]
        permuted = sample_actions[:, perm]
        restored = map_by_joint_names(permuted, perm_names, action_name_to_idx, limits_low, limits_high)
        max_err = max(max_err, float(np.max(np.abs(restored - sample_actions))))

    neg_checks: Dict[str, bool] = {}
    # 1. Unknown joint name rejected
    try:
        bad_names = list(action_names)
        bad_names[0] = "bogus_joint_999"
        map_by_joint_names(sample_actions[:1], bad_names, action_name_to_idx, limits_low, limits_high)
        neg_checks["reject_unknown_joint"] = False
    except ValueError:
        neg_checks["reject_unknown_joint"] = True

    # 2. Missing joint dim rejected
    try:
        map_by_joint_names(sample_actions[:1, :-1], action_names[:-1], action_name_to_idx, limits_low, limits_high)
        neg_checks["reject_missing_dim"] = False
    except ValueError:
        neg_checks["reject_missing_dim"] = True

    # 3. NaN rejected
    try:
        nan_vec = sample_actions[:1].copy()
        nan_vec[0, 0] = np.nan
        map_by_joint_names(nan_vec, action_names, action_name_to_idx, limits_low, limits_high)
        neg_checks["reject_nan"] = False
    except ValueError:
        neg_checks["reject_nan"] = True

    # 4. Out-of-limits rejected
    try:
        oob_vec = sample_actions[:1].copy()
        oob_vec[0, 0] = float(limits_high[0]) + 5.0
        map_by_joint_names(oob_vec, action_names, action_name_to_idx, limits_low, limits_high)
        neg_checks["reject_out_of_limits"] = False
    except ValueError:
        neg_checks["reject_out_of_limits"] = True

    passed = (max_err == 0.0) and all(neg_checks.values())
    assert passed, f"Joint permutation/negative audit failed: max_err={max_err}, neg={neg_checks}"
    return {
        "passed": passed,
        "trials": trials,
        "permutation_max_abs_diff": max_err,
        "negative_guards": neg_checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="PushCube-v1 G1-0 (HC-5) LeRobot v3.0 Export & Open-Loop Replay Gate")
    parser.add_argument("--env-id", type=str, default="PushCube-v1")
    parser.add_argument("--num-episodes", type=int, default=60)
    parser.add_argument("--replay-episodes", type=int, default=20)
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=75)
    parser.add_argument("--dataset-dir", type=Path, default=Path("/scratch/embodied/datasets/jepa_pushcube_v1_lerobot"))
    parser.add_argument("--out-json", type=Path, default=Path("/scratch/embodied/runs/jepa_wave1/g10_pushcube_report.json"))
    args = parser.parse_args()

    assert_commercial_safe_task(args.env_id)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Collect successful single-step PushCube-v1 expert demos (pure proprioceptive state)
    t0 = time.perf_counter()
    adapter = ManiSkillForkAdapter(env_id=args.env_id, img_size=args.img_size, max_episode_steps=args.max_steps + 10)
    contract = adapter.get_joint_contract()
    collected: List[Tuple[int, List[Dict[str, Any]], Dict[str, Any]]] = []
    attempts = 0
    seed = args.seed_start
    while len(collected) < args.num_episodes and attempts < args.num_episodes * 2:
        attempts += 1
        adapter.reset(seed=seed)
        phase = 0
        transitions: List[Dict[str, Any]] = []
        solved = False
        for _ in range(args.max_steps):
            rgb = adapter.render_rgb()
            qpos = adapter.get_qpos()
            tcp_raw = adapter.u.agent.tcp.pose.raw_pose
            tcp_pose = (tcp_raw.detach().cpu().numpy() if hasattr(tcp_raw, "detach") else np.asarray(tcp_raw)).reshape(-1).astype(np.float32)
            # Strictly proprioceptive 16D state: qpos(9) + tcp_pose(7) (ZERO cube_pos / goal_pos)
            state = np.concatenate([qpos, tcp_pose], axis=0).astype(np.float32)
            act, phase = adapter.expert_push_step(phase, max_step=0.15)
            transitions.append({"state": state, "rgb": rgb, "action": act.copy()})
            _, _, succ, _ = adapter.step_action(act, repeat=1)
            cur_dist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - adapter.get_goal_pos()[:2]))
            if succ and cur_dist < 0.045:
                solved = True
                break
        if not solved and bool(succ):
            solved = True
        if solved:
            final_dist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - adapter.get_goal_pos()[:2]))
            collected.append(
                (
                    seed,
                    transitions,
                    {"seed": int(seed), "steps": len(transitions), "success": True, "final_cube_goal_dist_m": round(final_dist, 5)},
                )
            )
        seed += 1
    adapter.close()
    collect_s = time.perf_counter() - t0
    assert len(collected) == args.num_episodes, f"Collected only {len(collected)}/{args.num_episodes}"
    print(f"[G1-0 PushCube] Collected {len(collected)}/{attempts} demos in {collect_s:.1f}s", flush=True)

    # 2. Export to genuine LeRobotDataset v3.0 (Parquet + H.264 MP4 + q01/q99 + joint_contract.json)
    t_exp = time.perf_counter()
    if args.dataset_dir.exists():
        shutil.rmtree(args.dataset_dir)

    state_names = list(contract["state_joint_names"]) + ["tcp_x", "tcp_y", "tcp_z", "tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz"]
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "action": {"dtype": "float32", "shape": (len(contract["action_names"]),), "names": list(contract["action_names"])},
        "observation.images.base_camera": {
            "dtype": "video",
            "shape": (args.img_size, args.img_size, 3),
            "names": ["height", "width", "channels"],
        },
    }
    ds = LeRobotDataset.create(
        repo_id=f"local/jepa_{args.env_id.lower()}",
        fps=args.fps,
        features=features,
        root=args.dataset_dir,
        robot_type="panda",
        use_videos=True,
        video_backend="pyav",
        vcodec="h264",
        batch_encoding_size=1,
    )

    all_states, all_actions = [], []
    ep_records = []
    for ep_idx, (_seed, trs, ep_meta) in enumerate(collected):
        for tr in trs:
            ds.add_frame(
                {
                    "observation.state": tr["state"],
                    "action": tr["action"],
                    "observation.images.base_camera": tr["rgb"],
                    "task": "Push the red cube to the target circle.",
                }
            )
            all_states.append(tr["state"])
            all_actions.append(tr["action"])
        ds.save_episode(parallel_encoding=True)
        ep_records.append({"episode_index": ep_idx, **ep_meta})
    ds.finalize()

    states_mat = np.stack(all_states, axis=0)
    actions_mat = np.stack(all_actions, axis=0)
    meta_dir = args.dataset_dir / "meta"
    stats_path = meta_dir / "stats.json"
    existing_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    existing_stats["observation.state"] = compute_quantile_stats(states_mat)
    existing_stats["action"] = compute_quantile_stats(actions_mat)
    stats_path.write_text(json.dumps(existing_stats, indent=2), encoding="utf-8")
    (meta_dir / "joint_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    (meta_dir / "episode_seeds.json").write_text(
        json.dumps(
            {
                "env_id": args.env_id,
                "license_tier": "commercial_safe",
                "state_semantics": "strictly_proprioceptive_qpos9_tcppose7_no_goal_or_cube",
                "episodes": ep_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    export_s = time.perf_counter() - t_exp
    print(f"[G1-0 PushCube] Exported LeRobotDataset v3.0 ({len(states_mat)} frames) in {export_s:.1f}s", flush=True)

    # 3. Reload strictly from disk (Parquet + H.264 MP4) & run G1-0 Open-Loop Replay Gate
    t_rep = time.perf_counter()
    parquet_files = sorted((args.dataset_dir / "data").glob("chunk-*/*.parquet"))
    assert parquet_files, "No Parquet files found"
    tables = [pq.read_table(str(p)) for p in parquet_files]
    actions_disk = np.concatenate([np.asarray(t["action"].to_pylist(), dtype=np.float32) for t in tables], axis=0)
    states_disk = np.concatenate([np.asarray(t["observation.state"].to_pylist(), dtype=np.float32) for t in tables], axis=0)
    ep_idx_disk = np.concatenate([np.asarray(t["episode_index"].to_pylist(), dtype=np.int64) for t in tables], axis=0)

    mp4_files = sorted((args.dataset_dir / "videos" / "observation.images.base_camera").glob("chunk-*/*.mp4"))
    assert mp4_files, "No H.264 MP4 video files found"
    decoded_frames = 0
    for mp4 in mp4_files:
        with av.open(str(mp4)) as container:
            for _frame in container.decode(video=0):
                decoded_frames += 1
    assert decoded_frames == actions_disk.shape[0], f"MP4 frames {decoded_frames} != Parquet rows {actions_disk.shape[0]}"

    disk_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    disk_contract = json.loads((meta_dir / "joint_contract.json").read_text(encoding="utf-8"))
    norm_all = normalize_q01_q99(actions_disk, disk_stats["action"])
    denorm_all = denormalize_q01_q99(norm_all, disk_stats["action"])
    q01_q99_err = float(np.max(np.abs(denorm_all - actions_disk)))
    assert q01_q99_err < 1e-5, f"q01/q99 roundtrip error {q01_q99_err} >= 1e-5"

    perm_audit = verify_permutation_and_negative_guards(
        sample_actions=actions_disk[: min(256, len(actions_disk))],
        action_names=disk_contract["action_names"],
        action_name_to_idx=disk_contract["action_name_to_idx"],
        limits_low=disk_contract["action_low"],
        limits_high=disk_contract["action_high"],
        trials=16,
    )

    # Deliberately permute disk columns before joint_name_to_idx mapping during live replay
    rng = np.random.default_rng(777)
    perm = rng.permutation(len(disk_contract["action_names"]))
    permuted_names = [disk_contract["action_names"][i] for i in perm]

    rep_adapter = ManiSkillForkAdapter(env_id=args.env_id, img_size=args.img_size, max_episode_steps=args.max_steps + 10)
    sim_contract = rep_adapter.get_joint_contract()
    n_replay = min(args.replay_episodes, len(ep_records))
    replay_eps = []
    successes = 0
    try:
        for i in range(n_replay):
            rec = ep_records[i]
            ep_id = int(rec["episode_index"])
            ep_seed = int(rec["seed"])
            mask = ep_idx_disk == ep_id
            ep_acts = actions_disk[mask]
            ep_states = states_disk[mask]

            ep_norm = normalize_q01_q99(ep_acts, disk_stats["action"])
            ep_denorm = denormalize_q01_q99(ep_norm, disk_stats["action"])
            ep_mapped = map_by_joint_names(
                ep_denorm[:, perm],
                source_names=permuted_names,
                target_name_to_idx=sim_contract["action_name_to_idx"],
                limits_low=sim_contract["action_low"],
                limits_high=sim_contract["action_high"],
            )

            rep_adapter.reset(seed=ep_seed)
            max_qpos_err = 0.0
            ok = False
            for t in range(ep_mapped.shape[0]):
                cur_qpos = rep_adapter.get_qpos()
                max_qpos_err = max(max_qpos_err, float(np.max(np.abs(cur_qpos - ep_states[t, : len(cur_qpos)]))))
                _, _, succ, _ = rep_adapter.step_action(ep_mapped[t], repeat=1)
                if succ:
                    ok = True
            final_dist = float(np.linalg.norm(rep_adapter.get_cube_pos()[:2] - rep_adapter.get_goal_pos()[:2]))
            if ok:
                successes += 1
            replay_eps.append(
                {
                    "episode_index": ep_id,
                    "seed": ep_seed,
                    "steps": int(ep_mapped.shape[0]),
                    "replay_success": ok,
                    "final_cube_goal_dist_m": round(final_dist, 5),
                    "max_qpos_err_rad": round(max_qpos_err, 6),
                }
            )
    finally:
        rep_adapter.close()
    replay_s = time.perf_counter() - t_rep

    sr = successes / float(max(1, n_replay))
    passed = (n_replay >= 10) and (sr >= 0.95)
    report = {
        "gate": "G1-0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "env_id": args.env_id,
        "license_tier": "commercial_safe",
        "state_semantics": "strictly_proprioceptive_qpos9_tcppose7_zero_goal_or_cube",
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "dataset_dir": str(args.dataset_dir),
        "collection": {
            "collected_episodes": len(collected),
            "attempts": attempts,
            "expert_success_rate": round(len(collected) / float(attempts), 4),
            "total_frames": int(actions_disk.shape[0]),
            "elapsed_s": round(collect_s, 2),
        },
        "export": {
            "lerobot_format": "v3.0_parquet_h264_mp4",
            "parquet_files": [str(p.relative_to(args.dataset_dir)) for p in parquet_files],
            "mp4_file_count": len(mp4_files),
            "decoded_video_frames": decoded_frames,
            "video_parquet_frame_match": decoded_frames == int(actions_disk.shape[0]),
            "elapsed_s": round(export_s, 2),
        },
        "replay_gate": {
            "min_required_success_rate": 0.95,
            "replayed_episodes": n_replay,
            "replay_successes": successes,
            "replay_success_rate": round(sr, 4),
            "q01_q99_roundtrip_max_err": q01_q99_err,
            "joint_permutation_audit": perm_audit,
            "max_qpos_err_across_episodes_rad": round(max(r["max_qpos_err_rad"] for r in replay_eps), 6),
            "elapsed_s": round(replay_s, 2),
            "episodes": replay_eps,
        },
    }
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[G1-0 PushCube] RESULT={report['status']} | replay={successes}/{n_replay} ({sr*100:.1f}%) | "
        f"frames={decoded_frames} | q01_q99_err={q01_q99_err:.2e} | perm_err={perm_audit['permutation_max_abs_diff']} | "
        f"report={args.out_json}",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
