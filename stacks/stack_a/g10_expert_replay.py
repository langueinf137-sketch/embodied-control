#!/usr/bin/env python3
"""G1-0 (HC-5) Blocking Expert Demonstration Collection, LeRobot v3.0 Export & Replay Sanity Gate.

Pipeline executed end-to-end on GPU 2 inside `emb-sim-ms3:cu124`:
1. HC-6 License Firewall check (PickCube-v1 / PushCube-v1 commercial-safe whitelist only).
2. Run deterministic SAPIEN Pinocchio IK expert in `pd_joint_pos` on `PickCube-v1` (`panda_wristcam`,
   128x128 RGB from `base_camera` + `hand_camera`).
3. Export all successful episodes to genuine `LeRobotDataset v3.0` format (Parquet + H.264 MP4).
4. Compute & persist exact `q01/q99` quantile normalization stats (`meta/stats.json`) and dynamic
   `joint_name_to_idx` + gripper sign contract (`meta/joint_contract.json`).
5. Reload exported Parquet + MP4 strictly from disk -> run `joint_name_to_idx` permutation-invariance
   audit -> normalize (`q01/q99`) -> map via `joint_name_to_idx` -> denormalize -> replay open-loop
   into fresh ManiSkill 3 resets.
6. Enforce hard blocking gate: replay_success_rate >= 0.95 (exit 1 on failure).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import pyarrow.parquet as pq
import sapien
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from contract import (
    GRIPPER_CLOSED_VALUE,
    GRIPPER_OPEN_VALUE,
    GRIPPER_SIGN_DECLARATION,
    JointContract,
    QuantileNormalizer,
    assert_commercial_safe_task,
    map_vector_by_joint_names,
    save_json,
    verify_joint_permutation_invariance,
)


def extract_joint_contract(env: gym.Env, control_mode: str) -> JointContract:
    """Dynamically extract joint names, indices, limits, and gripper convention from simulator."""
    u = env.unwrapped
    robot = u.agent.robot
    active_joints = robot.get_active_joints()
    state_joint_names = [str(j.name) for j in active_joints]
    joint_name_to_idx = {name: i for i, name in enumerate(state_joint_names)}

    qlim_lo, qlim_hi = [], []
    for j in active_joints:
        lim = j.get_limits()[0]
        if hasattr(lim, "cpu"):
            lim = lim.cpu().numpy()
        qlim_lo.append(float(lim[0]))
        qlim_hi.append(float(lim[1]))

    arm_joint_names = [n for n in state_joint_names if "finger" not in n]
    action_names = arm_joint_names + ["panda_gripper"]
    action_name_to_idx = {name: i for i, name in enumerate(action_names)}

    act_low = [float(x) for x in np.asarray(env.action_space.low, dtype=np.float64).reshape(-1)]
    act_high = [float(x) for x in np.asarray(env.action_space.high, dtype=np.float64).reshape(-1)]
    if len(action_names) != len(act_low):
        raise RuntimeError(
            f"Dynamic action_names ({len(action_names)}) != env.action_space dim ({len(act_low)})"
        )

    # Verify gripper sign bounds match contract [-1.0, +1.0]
    if not (act_low[-1] <= GRIPPER_CLOSED_VALUE + 1e-6 and act_high[-1] >= GRIPPER_OPEN_VALUE - 1e-6):
        raise RuntimeError(
            f"Gripper action bounds [{act_low[-1]}, {act_high[-1]}] incompatible with "
            f"contract closed={GRIPPER_CLOSED_VALUE}, open={GRIPPER_OPEN_VALUE}"
        )

    return JointContract(
        robot_uid=str(u.agent.uid),
        control_mode=control_mode,
        state_joint_names=state_joint_names,
        action_names=action_names,
        joint_name_to_idx=joint_name_to_idx,
        action_name_to_idx=action_name_to_idx,
        joint_limits_low=qlim_lo,
        joint_limits_high=qlim_hi,
        action_limits_low=act_low,
        action_limits_high=act_high,
        gripper_convention=dict(GRIPPER_SIGN_DECLARATION),
    )


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def extract_obs_components(obs: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract 19D state [qpos(9), tcp_pose(7), goal_pos(3)] and uint8 RGB camera frames."""
    qpos = _to_np(obs["agent"]["qpos"]).astype(np.float32).reshape(-1)
    tcp_pose = _to_np(obs["extra"]["tcp_pose"]).astype(np.float32).reshape(-1)
    goal_pos = _to_np(obs["extra"]["goal_pos"]).astype(np.float32).reshape(-1)
    state = np.concatenate([qpos, tcp_pose, goal_pos], axis=0).astype(np.float32)

    images: Dict[str, np.ndarray] = {}
    for cam_name, cam_dict in obs["sensor_data"].items():
        if "rgb" in cam_dict:
            rgb = _to_np(cam_dict["rgb"])
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            images[cam_name] = np.ascontiguousarray(rgb[..., :3])
    return state, images


def compute_topdown_grasp_quat(cube_quat_wxyz: np.ndarray) -> np.ndarray:
    """Compute top-down Panda TCP quaternion aligned with cube's nearest 90-degree yaw."""
    w, x, y, z = [float(v) for v in cube_quat_wxyz]
    # Extract yaw from cube quaternion
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    # Fold yaw into [-pi/4, pi/4] since cube has 4-fold symmetry and Panda wrist avoids joint limits
    while yaw > np.pi / 4.0:
        yaw -= np.pi / 2.0
    while yaw < -np.pi / 4.0:
        yaw += np.pi / 2.0

    # Top-down gripper frame: +z down (0,0,-1), +x along cos(yaw), sin(yaw), 0
    cy, sy = np.cos(yaw), np.sin(yaw)
    rot = np.array(
        [
            [cy, sy, 0.0],
            [sy, -cy, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    # Convert 3x3 rotation matrix to wxyz quaternion via sapien.Pose
    mat4 = np.eye(4, dtype=np.float64)
    mat4[:3, :3] = rot
    return np.asarray(sapien.Pose(mat4).q, dtype=np.float64)


class SapienPinocchioPickCubeExpert:
    """Deterministic SAPIEN 3 Pinocchio IK expert for PickCube-v1 in `pd_joint_pos`."""

    def __init__(self, env: gym.Env, max_joint_step: float = 0.09):
        self.env = env
        self.u = env.unwrapped
        self.robot = self.u.agent.robot
        self.pmodel = self.robot.create_pinocchio_model()
        links = [l.name for l in self.robot.get_links()]
        self.tcp_idx = links.index(self.u.agent.tcp.name)
        self.active_qmask = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)
        self.max_joint_step = float(max_joint_step)
        self.arm_lo = np.asarray(env.action_space.low[:7], dtype=np.float32)
        self.arm_hi = np.asarray(env.action_space.high[:7], dtype=np.float32)

    def solve_ik(self, target_world_pose: sapien.Pose, init_qpos: np.ndarray) -> Tuple[np.ndarray, bool]:
        base_inv = self.robot.pose.sp.inv()
        target_local = base_inv * target_world_pose
        res_q, ok, _err = self.pmodel.compute_inverse_kinematics(
            self.tcp_idx,
            target_local,
            initial_qpos=np.asarray(init_qpos, dtype=np.float64),
            active_qmask=self.active_qmask,
            eps=1e-4,
            max_iterations=150,
            dt=0.1,
            damp=1e-4,
        )
        q_arm = np.clip(np.asarray(res_q[:7], dtype=np.float32), self.arm_lo, self.arm_hi)
        return q_arm, bool(ok)

    def rollout_episode(
        self,
        seed: int,
        max_steps: int = 120,
    ) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed)
        transitions: List[Dict[str, Any]] = []

        cube_p = np.asarray(self.u.cube.pose.sp.p, dtype=np.float64).copy()
        cube_q = np.asarray(self.u.cube.pose.sp.q, dtype=np.float64).copy()
        goal_p = np.asarray(self.u.goal_site.pose.sp.p, dtype=np.float64).copy()
        grasp_q = compute_topdown_grasp_quat(cube_q)

        # Build clean multi-stage waypoint schedule
        pregrasp_p = cube_p + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        grasp_p = cube_p + np.array([0.0, 0.0, -0.002], dtype=np.float64)
        lift_p = cube_p + np.array([0.0, 0.0, max(0.08, goal_p[2] - cube_p[2] + 0.02)], dtype=np.float64)

        def step_toward_pose(
            target_p: np.ndarray,
            target_q: np.ndarray,
            gripper_val: float,
            n_max: int,
            pos_tol: float,
            stop_on_success: bool = False,
        ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            nonlocal obs, info
            for _ in range(n_max):
                if len(transitions) >= max_steps:
                    break
                cur_qpos = _to_np(obs["agent"]["qpos"]).astype(np.float32)
                cur_tcp_p = _to_np(obs["extra"]["tcp_pose"])[:3].astype(np.float64)
                q_goal, _ok = self.solve_ik(sapien.Pose(target_p, target_q), cur_qpos)
                delta = q_goal - cur_qpos[:7]
                max_abs = float(np.max(np.abs(delta)))
                if max_abs > self.max_joint_step:
                    q_cmd = cur_qpos[:7] + delta * (self.max_joint_step / max_abs)
                else:
                    q_cmd = q_goal
                q_cmd = np.clip(q_cmd, self.arm_lo, self.arm_hi)
                action = np.concatenate([q_cmd, np.array([gripper_val], dtype=np.float32)], axis=0)

                state, images = extract_obs_components(obs)
                transitions.append({"state": state, "images": images, "action": action.copy()})
                obs, _rew, _term, _trunc, info = self.env.step(action)

                if stop_on_success and bool(_to_np(info["success"])):
                    break
                new_tcp_p = _to_np(obs["extra"]["tcp_pose"])[:3].astype(np.float64)
                if np.linalg.norm(new_tcp_p - target_p) <= pos_tol and max_abs <= 0.03:
                    break
            return obs, info

        def hold_current(gripper_val: float, n_steps: int, stop_on_success: bool = False) -> None:
            nonlocal obs, info
            q_hold = _to_np(obs["agent"]["qpos"])[:7].astype(np.float32).copy()
            for _ in range(n_steps):
                if len(transitions) >= max_steps:
                    break
                action = np.concatenate([q_hold, np.array([gripper_val], dtype=np.float32)], axis=0)
                state, images = extract_obs_components(obs)
                transitions.append({"state": state, "images": images, "action": action.copy()})
                obs, _rew, _term, _trunc, info = self.env.step(action)
                if stop_on_success and bool(_to_np(info["success"])):
                    break

        # Stage 1: Approach above cube (gripper open = +1.0)
        step_toward_pose(pregrasp_p, grasp_q, GRIPPER_OPEN_VALUE, n_max=28, pos_tol=0.012)
        # Stage 2: Descend onto cube (gripper open = +1.0)
        step_toward_pose(grasp_p, grasp_q, GRIPPER_OPEN_VALUE, n_max=18, pos_tol=0.008)
        # Stage 3: Close gripper (gripper closed = -1.0)
        hold_current(GRIPPER_CLOSED_VALUE, n_steps=8, stop_on_success=False)
        # Stage 4: Lift smoothly
        step_toward_pose(lift_p, grasp_q, GRIPPER_CLOSED_VALUE, n_max=16, pos_tol=0.025)
        # Stage 5: Move cube to goal_pos
        step_toward_pose(goal_p, grasp_q, GRIPPER_CLOSED_VALUE, n_max=35, pos_tol=0.010, stop_on_success=False)
        # Stage 6: Hold static at goal_pos until success (is_obj_placed & is_robot_static)
        hold_current(GRIPPER_CLOSED_VALUE, n_steps=12, stop_on_success=True)

        success = bool(_to_np(info["success"]))
        final_dist = float(np.linalg.norm(self.u.goal_site.pose.sp.p - self.u.cube.pose.sp.p))
        ep_meta = {
            "seed": int(seed),
            "steps": len(transitions),
            "success": success,
            "final_cube_goal_dist_m": round(final_dist, 5),
            "is_grasped": bool(_to_np(info.get("is_grasped", False))),
            "is_obj_placed": bool(_to_np(info.get("is_obj_placed", False))),
            "is_robot_static": bool(_to_np(info.get("is_robot_static", False))),
        }
        return success, transitions, ep_meta


def export_lerobot_v3_dataset(
    dataset_dir: Path,
    task_id: str,
    task_prompt: str,
    fps: int,
    joint_contract: JointContract,
    episodes_data: List[Tuple[int, List[Dict[str, Any]], Dict[str, Any]]],
    license_info: Dict[str, str],
) -> Dict[str, Any]:
    """Export collected trajectories to genuine LeRobotDataset v3.0 (Parquet + MP4 + q01/q99 stats)."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    sample_tr = episodes_data[0][1][0]
    state_dim = int(sample_tr["state"].shape[0])
    action_dim = int(sample_tr["action"].shape[0])
    cam_names = sorted(sample_tr["images"].keys())
    img_h, img_w, img_c = sample_tr["images"][cam_names[0]].shape

    state_feature_names = (
        list(joint_contract.state_joint_names)
        + ["tcp_x", "tcp_y", "tcp_z", "tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz"]
        + ["goal_x", "goal_y", "goal_z"]
    )
    features: Dict[str, Dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_feature_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": list(joint_contract.action_names),
        },
    }
    for cam in cam_names:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (img_h, img_w, img_c),
            "names": ["height", "width", "channels"],
        }

    ds = LeRobotDataset.create(
        repo_id=f"local/stack_a_{task_id.lower()}",
        fps=fps,
        features=features,
        root=dataset_dir,
        robot_type=joint_contract.robot_uid,
        use_videos=True,
        video_backend="pyav",
        vcodec="h264",
        batch_encoding_size=1,
    )

    all_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    episode_seed_records: List[Dict[str, Any]] = []

    for ep_idx, (seed, transitions, ep_meta) in enumerate(episodes_data):
        for tr in transitions:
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
        episode_seed_records.append({"episode_index": ep_idx, **ep_meta})

    ds.finalize()

    # Compute exact q01/q99 statistics and merge into meta/stats.json (HC-5 / cloud_contract.yaml)
    states_mat = np.stack(all_states, axis=0)
    actions_mat = np.stack(all_actions, axis=0)
    stats_path = dataset_dir / "meta" / "stats.json"
    existing_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    existing_stats["observation.state"] = QuantileNormalizer.compute_feature_stats(states_mat)
    existing_stats["action"] = QuantileNormalizer.compute_feature_stats(actions_mat)
    save_json(stats_path, existing_stats)

    save_json(dataset_dir / "meta" / "joint_contract.json", joint_contract.to_dict())
    save_json(
        dataset_dir / "meta" / "episode_seeds.json",
        {
            "task_id": task_id,
            "license_tier": license_info["license_tier"],
            "asset_license": license_info["asset_license"],
            "episodes": episode_seed_records,
        },
    )

    parquet_files = sorted((dataset_dir / "data").glob("chunk-*/*.parquet"))
    video_files = {
        cam: sorted((dataset_dir / "videos" / f"observation.images.{cam}").glob("chunk-*/*.mp4"))
        for cam in cam_names
    }
    return {
        "dataset_dir": str(dataset_dir),
        "total_episodes": len(episodes_data),
        "total_frames": int(states_mat.shape[0]),
        "camera_names": cam_names,
        "parquet_files": [str(p.relative_to(dataset_dir)) for p in parquet_files],
        "video_file_counts": {k: len(v) for k, v in video_files.items()},
    }


def run_g10_replay_gate(
    dataset_dir: Path,
    task_id: str,
    robot_uid: str,
    control_mode: str,
    replay_episodes: int,
    min_success_rate: float = 0.95,
) -> Dict[str, Any]:
    """Reload LeRobot v3.0 Parquet+MP4 from disk, apply q01/q99 + joint_name_to_idx, and replay in ManiSkill 3."""
    meta_dir = dataset_dir / "meta"
    stats = json.loads((meta_dir / "stats.json").read_text(encoding="utf-8"))
    joint_contract = JointContract.from_dict(
        json.loads((meta_dir / "joint_contract.json").read_text(encoding="utf-8"))
    )
    ep_seeds_doc = json.loads((meta_dir / "episode_seeds.json").read_text(encoding="utf-8"))
    ep_records = ep_seeds_doc["episodes"]

    # 1. Reload Parquet strictly from disk
    parquet_files = sorted((dataset_dir / "data").glob("chunk-*/*.parquet"))
    tables = [pq.read_table(str(p)) for p in parquet_files]
    actions_disk = np.concatenate([np.asarray(t["action"].to_pylist(), dtype=np.float32) for t in tables], axis=0)
    states_disk = np.concatenate(
        [np.asarray(t["observation.state"].to_pylist(), dtype=np.float32) for t in tables], axis=0
    )
    ep_idx_disk = np.concatenate([np.asarray(t["episode_index"].to_pylist(), dtype=np.int64) for t in tables], axis=0)

    # 2. Verify MP4 videos decode cleanly and match exact Parquet frame count
    video_frame_audit: Dict[str, int] = {}
    for cam_dir in sorted((dataset_dir / "videos").glob("observation.images.*")):
        cam_key = cam_dir.name
        n_frames = 0
        for mp4 in sorted(cam_dir.glob("chunk-*/*.mp4")):
            with av.open(str(mp4)) as container:
                for _frame in container.decode(video=0):
                    n_frames += 1
        if n_frames != actions_disk.shape[0]:
            raise RuntimeError(
                f"Video frame count mismatch for {cam_key}: decoded {n_frames} vs parquet {actions_disk.shape[0]}"
            )
        video_frame_audit[cam_key] = n_frames

    # 3. Verify q01/q99 QuantileNormalizer exists and round-trips accurately
    normalizer = QuantileNormalizer(stats)
    norm_all = normalizer.normalize("action", actions_disk, clip=None)
    denorm_all = normalizer.denormalize("action", norm_all)
    q01_q99_roundtrip_max_err = float(np.max(np.abs(denorm_all - actions_disk)))
    pct_within_unit = float(np.mean((norm_all >= -1.0) & (norm_all <= 1.0)) * 100.0)

    # 4. Verify strict joint_name_to_idx permutation invariance & negative rejection
    perm_audit = verify_joint_permutation_invariance(
        sample_actions=actions_disk[: min(256, len(actions_disk))],
        canonical_names=joint_contract.action_names,
        name_to_idx=joint_contract.action_name_to_idx,
        limits_low=joint_contract.action_limits_low,
        limits_high=joint_contract.action_limits_high,
    )

    # 5. Replay selected episodes through full normalize -> joint_name_to_idx -> denormalize -> sim loop
    env = gym.make(
        task_id,
        robot_uids=robot_uid,
        obs_mode="rgbd",
        control_mode=control_mode,
        render_mode="rgb_array",
        sim_backend="cpu",
        sensor_configs=dict(width=128, height=128),
    )
    sim_contract = extract_joint_contract(env, control_mode)
    # Deliberately permute action column order before joint_name_to_idx mapping to prove non-hardcoded routing
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(joint_contract.action_names))
    permuted_names = [joint_contract.action_names[i] for i in perm]

    n_replay = min(replay_episodes, len(ep_records))
    replay_results: List[Dict[str, Any]] = []
    successes = 0
    try:
        for i in range(n_replay):
            rec = ep_records[i]
            ep_id = int(rec["episode_index"])
            seed = int(rec["seed"])
            mask = ep_idx_disk == ep_id
            ep_actions = actions_disk[mask]
            ep_states = states_disk[mask]

            # Full HC-5 data path: Parquet -> q01/q99 normalize -> denormalize -> permuted joint_name_to_idx -> sim
            ep_norm = normalizer.normalize("action", ep_actions, clip=None)
            ep_denorm = normalizer.denormalize("action", ep_norm)
            ep_permuted = ep_denorm[:, perm]
            ep_mapped = map_vector_by_joint_names(
                ep_permuted,
                source_names=permuted_names,
                target_name_to_idx=sim_contract.action_name_to_idx,
                limits_low=sim_contract.action_limits_low,
                limits_high=sim_contract.action_limits_high,
                limit_tol=1e-2,
            )

            obs, info = env.reset(seed=seed)
            max_qpos_err = 0.0
            for t in range(ep_mapped.shape[0]):
                cur_qpos = _to_np(obs["agent"]["qpos"]).astype(np.float32)
                max_qpos_err = max(max_qpos_err, float(np.max(np.abs(cur_qpos - ep_states[t, : len(cur_qpos)]))))
                obs, _rew, _term, _trunc, info = env.step(ep_mapped[t])

            ok = bool(_to_np(info["success"]))
            final_dist = float(np.linalg.norm(env.unwrapped.goal_site.pose.sp.p - env.unwrapped.cube.pose.sp.p))
            if ok:
                successes += 1
            replay_results.append(
                {
                    "episode_index": ep_id,
                    "seed": seed,
                    "steps": int(ep_mapped.shape[0]),
                    "replay_success": ok,
                    "final_cube_goal_dist_m": round(final_dist, 5),
                    "max_qpos_err_rad": round(max_qpos_err, 6),
                }
            )
    finally:
        env.close()

    success_rate = successes / max(1, n_replay)
    passed = (n_replay >= 10) and (success_rate >= min_success_rate)
    return {
        "gate": "G1-0",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "min_required_success_rate": min_success_rate,
        "replayed_episodes": n_replay,
        "replay_successes": successes,
        "replay_success_rate": round(success_rate, 4),
        "q01_q99_roundtrip_max_err": q01_q99_roundtrip_max_err,
        "pct_actions_within_q01_q99_unit_interval": round(pct_within_unit, 2),
        "joint_permutation_audit": perm_audit,
        "video_frame_audit": video_frame_audit,
        "gripper_convention": sim_contract.gripper_convention,
        "episodes": replay_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="G1-0 Expert Collection + LeRobot v3.0 Export + Replay Gate")
    parser.add_argument("--task-id", default="PickCube-v1")
    parser.add_argument("--robot-uid", default="panda_wristcam")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--num-episodes", type=int, default=80, help="Number of successful expert demos to export")
    parser.add_argument("--replay-episodes", type=int, default=20, help="Number of episodes to replay in G1-0 gate")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--dataset-dir", default="/scratch/embodied/datasets/stack_a_pickcube_v1")
    parser.add_argument("--out-json", default="/scratch/embodied/runs/stack_a/g10_replay_report.json")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    out_json = Path(args.out_json)
    license_info = assert_commercial_safe_task(args.task_id, [dataset_dir, out_json])

    t0 = time.time()
    env = gym.make(
        args.task_id,
        robot_uids=args.robot_uid,
        obs_mode="rgbd",
        control_mode=args.control_mode,
        render_mode="rgb_array",
        sim_backend="cpu",
        sensor_configs=dict(width=128, height=128),
    )
    joint_contract = extract_joint_contract(env, args.control_mode)
    expert = SapienPinocchioPickCubeExpert(env, max_joint_step=0.09)

    collected: List[Tuple[int, List[Dict[str, Any]], Dict[str, Any]]] = []
    attempts = 0
    seed = args.seed_start
    max_attempts = args.num_episodes * 3
    try:
        while len(collected) < args.num_episodes and attempts < max_attempts:
            ok, transitions, ep_meta = expert.rollout_episode(seed=seed)
            attempts += 1
            if ok:
                collected.append((seed, transitions, ep_meta))
                if len(collected) % 10 == 0 or len(collected) == args.num_episodes:
                    print(
                        f"[G1-0 collect] {len(collected)}/{args.num_episodes} successful demos "
                        f"(attempts={attempts}, expert_sr={len(collected)/attempts:.1%}, "
                        f"last_steps={ep_meta['steps']}, dist={ep_meta['final_cube_goal_dist_m']}m)",
                        flush=True,
                    )
            seed += 1
    finally:
        env.close()

    if len(collected) < args.num_episodes:
        raise RuntimeError(f"Only collected {len(collected)}/{args.num_episodes} expert demos after {attempts} attempts")

    collect_s = time.time() - t0
    print(f"[G1-0] Exporting {len(collected)} episodes to LeRobotDataset v3.0 at {dataset_dir}...", flush=True)
    t_exp = time.time()
    export_summary = export_lerobot_v3_dataset(
        dataset_dir=dataset_dir,
        task_id=args.task_id,
        task_prompt=license_info["default_prompt"],
        fps=args.fps,
        joint_contract=joint_contract,
        episodes_data=collected,
        license_info=license_info,
    )
    export_s = time.time() - t_exp
    print(f"[G1-0] Export done in {export_s:.1f}s: {json.dumps(export_summary)}", flush=True)

    print(f"[G1-0] Running HC-5 Replay Sanity Gate on {args.replay_episodes} reloaded episodes...", flush=True)
    t_rep = time.time()
    replay_summary = run_g10_replay_gate(
        dataset_dir=dataset_dir,
        task_id=args.task_id,
        robot_uid=args.robot_uid,
        control_mode=args.control_mode,
        replay_episodes=args.replay_episodes,
        min_success_rate=0.95,
    )
    replay_s = time.time() - t_rep

    full_report = {
        "gate": "G1-0",
        "status": replay_summary["status"],
        "task_id": args.task_id,
        "robot_uid": args.robot_uid,
        "control_mode": args.control_mode,
        "license_tier": license_info["license_tier"],
        "asset_license": license_info["asset_license"],
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "collection": {
            "target_episodes": args.num_episodes,
            "collected_episodes": len(collected),
            "attempts": attempts,
            "expert_success_rate": round(len(collected) / max(1, attempts), 4),
            "avg_episode_steps": round(float(np.mean([len(tr) for _, tr, _ in collected])), 2),
            "elapsed_s": round(collect_s, 2),
        },
        "export": {**export_summary, "elapsed_s": round(export_s, 2)},
        "replay_gate": {**replay_summary, "elapsed_s": round(replay_s, 2)},
    }
    save_json(out_json, full_report)
    print(
        f"[G1-0] RESULT={replay_summary['status']} | "
        f"replay={replay_summary['replay_successes']}/{replay_summary['replayed_episodes']} "
        f"({replay_summary['replay_success_rate']:.1%}) | "
        f"q01_q99_err={replay_summary['q01_q99_roundtrip_max_err']:.2e} | "
        f"perm_audit={replay_summary['joint_permutation_audit']['passed']} | "
        f"report={out_json}",
        flush=True,
    )
    return 0 if replay_summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
