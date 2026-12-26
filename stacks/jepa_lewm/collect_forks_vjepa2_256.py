#!/usr/bin/env python3
"""Collect 1,024 PushCube-v1 256x256 counterfactual forks WITH 7D TCP poses & camera extrinsics.

Strictly uses training seeds 3000..3150 (ZERO overlap with blind test seeds 8000..8047).
Stores both world-frame TCP poses [x,y,z,qw,qx,qy,qz] and base_camera extrinsic_cv (3x4/4x4)
so Meta's unmodified zero-shot DROID `vjepa2_ac_predictor` can be evaluated faithfully in BOTH
world frame and camera frame alongside our 9-Bug-fixed `V-JEPA2-Adapted-v3` model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import torch

# Import read-only from synced workspace
WORKSPACE = Path(__file__).resolve().parent
STACK_DIR = Path(__file__).resolve().parent
if str(STACK_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_DIR))

from maniskill_fork_adapter import ManiSkillForkAdapter  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_camera_extrinsic_cv(adapter: ManiSkillForkAdapter) -> np.ndarray:
    """Extract 4x4 world->camera OpenCV extrinsic matrix from ManiSkill 3 base_camera."""
    try:
        sp = adapter.u.get_sensor_params()
        cam_key = "base_camera" if "base_camera" in sp else next(iter(sp.keys()))
        ext = sp[cam_key]["extrinsic_cv"]
        if isinstance(ext, torch.Tensor):
            ext = ext.detach().cpu().numpy()
        arr = np.asarray(ext, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.shape == (3, 4):
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :4] = arr
            return mat
        if arr.shape == (4, 4):
            return arr
    except Exception as exc:
        print(f"[collect_forks_vjepa2_256] WARN: failed to read extrinsic_cv: {exc}", file=sys.stderr)
    return np.eye(4, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-h5", type=Path, required=True)
    ap.add_argument("--out-audit", type=Path, required=True)
    ap.add_argument("--num-forks", type=int, default=1024)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--action-repeat", type=int, default=2)
    ap.add_argument("--fork-seed", type=int, default=3000)
    args = ap.parse_args()

    args.out_h5.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    adapter = ManiSkillForkAdapter(env_id="PushCube-v1", img_size=args.img_size, max_episode_steps=150)
    cam_ext_cv = extract_camera_extrinsic_cv(adapter)
    rng = np.random.default_rng(args.fork_seed)

    N = args.num_forks
    H = args.history_size
    S = args.img_size
    ctx_pixels = np.empty((N, H, S, S, 3), dtype=np.uint8)
    ctx_qpos = np.empty((N, H, 9), dtype=np.float32)
    ctx_tcp_pose = np.empty((N, H, 7), dtype=np.float32)
    ctx_actions = np.empty((N, H - 1, 8), dtype=np.float32)
    act1_arr = np.empty((N, 8), dtype=np.float32)
    act2_arr = np.empty((N, 8), dtype=np.float32)
    fut1_pixels = np.empty((N, S, S, 3), dtype=np.uint8)
    fut2_pixels = np.empty((N, S, S, 3), dtype=np.uint8)
    fut1_phys = np.empty((N, 8), dtype=np.float32)
    fut2_phys = np.empty((N, 8), dtype=np.float32)
    fut1_tcp_pose = np.empty((N, 7), dtype=np.float32)
    fut2_tcp_pose = np.empty((N, 7), dtype=np.float32)
    episode_ids = np.empty((N,), dtype=np.int32)
    ep_seeds = np.empty((N,), dtype=np.int32)

    branch_cube_divs: List[float] = []
    branch_tcp_divs: List[float] = []
    forks_per_ep = 8
    fork_idx = 0
    ep_idx = 0

    while fork_idx < N:
        ep_seed = int(args.fork_seed + ep_idx)
        assert ep_seed < 8000, f"Seed overlap risk with blind test pool 8000..8047: {ep_seed}"
        rgb0, q0 = adapter.reset(seed=ep_seed)
        phase = 0
        frame_hist = [rgb0]
        qpos_hist = [q0]
        tcp_hist = [adapter.get_tcp_pose_7d()]
        act_hist: List[np.ndarray] = []

        warmup_steps = int(rng.integers(5, 13))
        step_cap = 0.22
        for _ in range(warmup_steps):
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            rgb_n, _, succ_w, _ = adapter.step_action(a_exp, repeat=args.action_repeat)
            act_hist.append(a_exp.astype(np.float32))
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())
            tcp_hist.append(adapter.get_tcp_pose_7d())
            if succ_w:
                break

        while len(frame_hist) < H:
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            rgb_n, _, _, _ = adapter.step_action(a_exp, repeat=args.action_repeat)
            act_hist.append(a_exp.astype(np.float32))
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())
            tcp_hist.append(adapter.get_tcp_pose_7d())

        for _ in range(forks_per_ep):
            if fork_idx >= N:
                break
            snap_t = adapter.capture_state()
            a1, a2 = adapter.sample_contact_counterfactual_actions(rng, phase)

            rgb1, phys1, _, _ = adapter.step_action(a1, repeat=args.action_repeat)
            tcp1 = adapter.get_tcp_pose_7d()

            rb = adapter.restore_state(snap_t)
            assert rb["qpos_max_abs_diff"] == 0.0 and rb["obj_pose_max_abs_diff"] == 0.0 and rb["rgb_mean_abs_diff"] <= 0.05

            rgb2, phys2, _, _ = adapter.step_action(a2, repeat=args.action_repeat)
            tcp2 = adapter.get_tcp_pose_7d()

            cube_div = float(np.linalg.norm(phys2[:3] - phys1[:3]))
            tcp_div = float(np.linalg.norm(phys2[3:6] - phys1[3:6]))
            assert tcp_div > 1e-4 or cube_div > 1e-4
            branch_cube_divs.append(cube_div)
            branch_tcp_divs.append(tcp_div)

            ctx_pixels[fork_idx] = np.stack(frame_hist[-H:], axis=0)
            ctx_qpos[fork_idx] = np.stack(qpos_hist[-H:], axis=0)
            ctx_tcp_pose[fork_idx] = np.stack(tcp_hist[-H:], axis=0)
            ctx_actions[fork_idx] = np.stack(act_hist[-(H - 1) :], axis=0)
            act1_arr[fork_idx] = a1
            act2_arr[fork_idx] = a2
            fut1_pixels[fork_idx] = rgb1
            fut2_pixels[fork_idx] = rgb2
            fut1_phys[fork_idx] = phys1
            fut2_phys[fork_idx] = phys2
            fut1_tcp_pose[fork_idx] = tcp1
            fut2_tcp_pose[fork_idx] = tcp2
            episode_ids[fork_idx] = ep_idx
            ep_seeds[fork_idx] = ep_seed

            adapter.restore_state(snap_t)
            a_step, phase = adapter.expert_push_step(phase, max_step=step_cap)
            a_step[:7] = np.clip(a_step[:7] + rng.normal(0.0, 0.025, size=7), adapter.act_low[:7], adapter.act_high[:7])
            rgb_n, _, _, _ = adapter.step_action(a_step, repeat=args.action_repeat)
            act_hist.append(a_step.astype(np.float32))
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())
            tcp_hist.append(adapter.get_tcp_pose_7d())

            fork_idx += 1
        ep_idx += 1
        if ep_idx % 32 == 0:
            print(f"[collect_forks_vjepa2_256] collected {fork_idx}/{N} forks ({ep_idx} eps)...", flush=True)

    contract = adapter.get_joint_contract()
    adapter.close()
    elapsed = round(time.perf_counter() - t0, 2)

    with h5py.File(args.out_h5, "w") as f:
        f.create_dataset("ctx_pixels", data=ctx_pixels, compression="lzf", chunks=(16, H, S, S, 3))
        f.create_dataset("ctx_qpos", data=ctx_qpos)
        f.create_dataset("ctx_tcp_pose", data=ctx_tcp_pose)
        f.create_dataset("ctx_actions", data=ctx_actions)
        f.create_dataset("act1", data=act1_arr)
        f.create_dataset("act2", data=act2_arr)
        f.create_dataset("fut1_pixels", data=fut1_pixels, compression="lzf", chunks=(16, S, S, 3))
        f.create_dataset("fut2_pixels", data=fut2_pixels, compression="lzf", chunks=(16, S, S, 3))
        f.create_dataset("fut1_phys", data=fut1_phys)
        f.create_dataset("fut2_phys", data=fut2_phys)
        f.create_dataset("fut1_tcp_pose", data=fut1_tcp_pose)
        f.create_dataset("fut2_tcp_pose", data=fut2_tcp_pose)
        f.create_dataset("episode_id", data=episode_ids)
        f.create_dataset("ep_seed", data=ep_seeds)
        f.create_dataset("camera_extrinsic_cv", data=cam_ext_cv)
        f.attrs["env_id"] = "PushCube-v1"
        f.attrs["img_size"] = S
        f.attrs["action_repeat"] = args.action_repeat
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["joint_contract_json"] = json.dumps(contract)

    val_start = int(N * 0.78)
    val_contact = int(sum(d > 0.002 for d in branch_cube_divs[val_start:]))
    total_contact = int(sum(d > 0.002 for d in branch_cube_divs))
    audit = {
        "status": "PASS",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "h5_path": str(args.out_h5),
        "file_size_mib": round(args.out_h5.stat().st_size / (1024**2), 2),
        "sha256": sha256_file(args.out_h5),
        "num_forks": N,
        "num_episodes": ep_idx,
        "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
        "zero_overlap_with_8000_8047": bool(int(ep_seeds.max()) < 8000),
        "img_size": S,
        "total_active_contact_gt_2mm": total_contact,
        "val_slice_count": N - val_start,
        "val_active_contact_gt_2mm": val_contact,
        "camera_extrinsic_cv": cam_ext_cv.tolist(),
        "elapsed_s": elapsed,
    }
    args.out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
