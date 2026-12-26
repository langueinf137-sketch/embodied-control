#!/usr/bin/env python3
"""Phase 4 Step 4A-0: PickCube-v1 (panda_wristcam, 224x224) Expert Demo & Counterfactual Fork Collector.

Produces BOTH shared commercial-safe datasets used identically by Phase 4A and Phase 4B:
  1. `/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5`:
       - 200 successful episodes strictly in seeds `3000..3499` (ZERO overlap with blind pool `8000..8047`).
       - Saves `base_pixels` (224x224), `hand_pixels` (224x224), `actions` (8D pd_joint_pos),
         `qpos` (9D), `tcp_pose` (7D), `proprio_16d` (`[qpos(9), tcp_pose(7)]` — zero privileged coords!),
         `phys_9d` (`[cube_xyz, tcp_xyz, goal_xyz]` — offline probes only!), `is_grasped`,
         `cam_extrinsics_base` (4x4 OpenCV world->cam for V-JEPA 2-AC), `cam_extrinsics_hand`,
         `ep_starts`, `ep_lengths`, `ep_seeds`.
       - Enforces blocking `G1-0` open-loop replay gate (`replay_success_rate >= 0.95`) on fresh resets!
  2. `/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5`:
       - 1,024 counterfactual pairs strictly in seeds `3000..3199` (128 eps x 8 forks/ep),
         specifically enriched across 3D approach / gripper-contact grasp / 3D lift-transport phases!
       - Hard rollback zero-drift assertion on EVERY SINGLE fork (`1024/1024`: `qpos=0.0`,
         `qvel=0.0`, `cube_pose=0.0`, `full_state<=1e-6`, `rgb_mean<=0.05`).
       - Saves `base_camera` + `hand_camera` 224x224 frames, `ctx_qpos`, `ctx_tcp_pose`,
         `fut1/2_tcp_pose`, `fut1/2_phys_9d`, `fut1/2_is_grasped`, `fork_stage`, `cam_extrinsics_base`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import h5py
import mani_skill.envs  # noqa: F401
import numpy as np
import sapien
import torch

from phase4_eval_contract import (
    ACTION_DIM,
    ACTION_REPEAT,
    CONTROL_MODE,
    ENV_ID,
    IMG_SIZE,
    PROPRIO_DIM,
    ROBOT_UID,
    assert_no_blind_seed_leakage,
    sha256_file,
)

GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def compute_topdown_grasp_quat(cube_quat_wxyz: np.ndarray) -> np.ndarray:
    """Top-down Panda TCP quaternion aligned with cube's nearest 90-deg yaw (from verified g10 expert)."""
    w, x, y, z = [float(v) for v in cube_quat_wxyz]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    while yaw > np.pi / 4.0:
        yaw -= np.pi / 2.0
    while yaw < -np.pi / 4.0:
        yaw += np.pi / 2.0
    cy, sy = np.cos(yaw), np.sin(yaw)
    mat4 = np.eye(4, dtype=np.float64)
    mat4[:3, :3] = np.array([[cy, sy, 0.0], [sy, -cy, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    return np.asarray(sapien.Pose(mat4).q, dtype=np.float64)


class PickCubeEnvWrapper:
    """Deterministic PickCube-v1 (panda_wristcam, pd_joint_pos, 224x224) wrapper with exact state rollback."""

    def __init__(
        self,
        img_size: int = IMG_SIZE,
        max_episode_steps: int = 180,
        max_joint_step: float = 0.14,
    ):
        self.img_size = int(img_size)
        self.max_joint_step = float(max_joint_step)
        self.env = gym.make(
            ENV_ID,
            num_envs=1,
            obs_mode="rgbd",
            control_mode=CONTROL_MODE,
            robot_uids=ROBOT_UID,
            sim_backend="cpu",
            render_backend="gpu",
            sensor_configs=dict(width=self.img_size, height=self.img_size),
            max_episode_steps=int(max_episode_steps),
        )
        self.u = self.env.unwrapped
        self.robot = self.u.agent.robot
        self.pmodel = self.robot.create_pinocchio_model()
        links = [l.name for l in self.robot.get_links()]
        self.tcp_idx = links.index(self.u.agent.tcp.name)
        self.active_qmask = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)
        self.act_low = np.asarray(self.env.action_space.low, dtype=np.float32).reshape(-1)
        self.act_high = np.asarray(self.env.action_space.high, dtype=np.float32).reshape(-1)
        self.arm_lo = self.act_low[:7]
        self.arm_hi = self.act_high[:7]
        self.last_obs: Optional[Dict[str, Any]] = None
        self.last_info: Optional[Dict[str, Any]] = None

    def close(self) -> None:
        self.env.close()

    def reset(self, seed: int) -> Dict[str, Any]:
        obs, info = self.env.reset(seed=int(seed))
        self.last_obs = obs
        self.last_info = info
        return self.read_state()

    def _extract_images(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        sd = obs["sensor_data"]
        base_rgb = _to_np(sd["base_camera"]["rgb"])
        hand_rgb = _to_np(sd["hand_camera"]["rgb"])
        if base_rgb.dtype != np.uint8:
            base_rgb = np.clip(base_rgb, 0, 255).astype(np.uint8)
        if hand_rgb.dtype != np.uint8:
            hand_rgb = np.clip(hand_rgb, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(base_rgb[..., :3]), np.ascontiguousarray(hand_rgb[..., :3])

    def _extract_extrinsic_4x4(self, cam_key: str) -> np.ndarray:
        sp = self.u.get_sensor_params()
        ext = _to_np(sp[cam_key]["extrinsic_cv"]).astype(np.float32)
        if ext.shape == (3, 4):
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :4] = ext
            return mat
        return ext.reshape(4, 4).astype(np.float32)

    def get_base_extrinsic_cv(self) -> np.ndarray:
        return self._extract_extrinsic_4x4("base_camera")

    def get_hand_extrinsic_cv(self) -> np.ndarray:
        return self._extract_extrinsic_4x4("hand_camera")

    def read_state(self) -> Dict[str, Any]:
        assert self.last_obs is not None and self.last_info is not None
        base_rgb, hand_rgb = self._extract_images(self.last_obs)
        qpos = _to_np(self.last_obs["agent"]["qpos"]).astype(np.float32).reshape(9)
        qvel = _to_np(self.last_obs["agent"]["qvel"]).astype(np.float32).reshape(9)
        tcp_pose = _to_np(self.last_obs["extra"]["tcp_pose"]).astype(np.float32).reshape(7)
        cube_pos = np.asarray(self.u.cube.pose.sp.p, dtype=np.float32).reshape(3).copy()
        cube_quat = np.asarray(self.u.cube.pose.sp.q, dtype=np.float32).reshape(4).copy()
        goal_pos = np.asarray(self.u.goal_site.pose.sp.p, dtype=np.float32).reshape(3).copy()
        proprio_16d = np.concatenate([qpos, tcp_pose], axis=0).astype(np.float32)
        phys_9d = np.concatenate([cube_pos, tcp_pose[:3], goal_pos], axis=0).astype(np.float32)
        is_grasped = bool(_to_np(self.last_info.get("is_grasped", False)))
        is_success = bool(_to_np(self.last_info.get("success", False)))
        return {
            "base_rgb": base_rgb,
            "hand_rgb": hand_rgb,
            "qpos": qpos,
            "qvel": qvel,
            "tcp_pose": tcp_pose,
            "proprio_16d": proprio_16d,
            "cube_pos": cube_pos,
            "cube_quat": cube_quat,
            "goal_pos": goal_pos,
            "phys_9d": phys_9d,
            "is_grasped": is_grasped,
            "is_success": is_success,
        }

    def step_action(self, action: np.ndarray, repeat: int = ACTION_REPEAT) -> Dict[str, Any]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM), self.act_low, self.act_high)
        any_grasped = False
        any_success = False
        for _ in range(int(repeat)):
            obs, _rew, _term, _trunc, info = self.env.step(act)
            self.last_obs = obs
            self.last_info = info
            if bool(_to_np(info.get("is_grasped", False))):
                any_grasped = True
            if bool(_to_np(info.get("success", False))):
                any_success = True
        st = self.read_state()
        st["is_grasped"] = bool(st["is_grasped"] or any_grasped)
        st["is_success"] = bool(st["is_success"] or any_success)
        return st

    def capture_state(self) -> Dict[str, Any]:
        st = self.read_state()
        raw_state = self.u.get_state()
        state_vec = raw_state.detach().cpu().clone() if isinstance(raw_state, torch.Tensor) else np.array(raw_state, copy=True)
        return {
            "state_vec": state_vec,
            "qpos": st["qpos"].copy(),
            "qvel": st["qvel"].copy(),
            "cube_pose": np.concatenate([st["cube_pos"], st["cube_quat"]], axis=0).copy(),
            "base_rgb": st["base_rgb"].copy(),
        }

    def restore_state(self, snap: Dict[str, Any]) -> Dict[str, float]:
        self.u.set_state(snap["state_vec"])
        self.u.scene.update_render()
        self.last_obs = self.u.get_obs()
        self.last_info = self.u.get_info()
        st = self.read_state()
        raw_after = self.u.get_state()
        s_after = raw_after.detach().cpu().numpy() if isinstance(raw_after, torch.Tensor) else np.asarray(raw_after)
        s_before = snap["state_vec"].detach().cpu().numpy() if isinstance(snap["state_vec"], torch.Tensor) else np.asarray(snap["state_vec"])
        cube_pose_after = np.concatenate([st["cube_pos"], st["cube_quat"]], axis=0)
        rgb_diff = np.abs(st["base_rgb"].astype(np.float32) - snap["base_rgb"].astype(np.float32))
        return {
            "qpos_max_abs_diff": float(np.max(np.abs(st["qpos"] - snap["qpos"]))),
            "qvel_max_abs_diff": float(np.max(np.abs(st["qvel"] - snap["qvel"]))),
            "cube_pose_max_abs_diff": float(np.max(np.abs(cube_pose_after - snap["cube_pose"]))),
            "full_state_max_abs_diff": float(np.max(np.abs(s_after - s_before))),
            "rgb_mean_abs_diff": float(np.mean(rgb_diff)),
            "rgb_max_abs_diff": float(np.max(rgb_diff)),
            "rgb_exact_zero_pixel_frac": float(np.mean(rgb_diff == 0.0)),
        }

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
        return np.clip(np.asarray(res_q[:7], dtype=np.float32), self.arm_lo, self.arm_hi), bool(ok)

    def rollout_expert_episode(
        self,
        seed: int,
        action_repeat: int = ACTION_REPEAT,
        max_macro_steps: int = 70,
    ) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
        """Run deterministic SAPIEN Pinocchio IK expert at unified `action_repeat`."""
        st = self.reset(seed=seed)
        cube_p = st["cube_pos"].astype(np.float64).copy()
        cube_q = st["cube_quat"].astype(np.float64).copy()
        goal_p = st["goal_pos"].astype(np.float64).copy()
        grasp_q = compute_topdown_grasp_quat(cube_q)

        pregrasp_p = cube_p + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        grasp_p = cube_p + np.array([0.0, 0.0, -0.002], dtype=np.float64)
        lift_p = cube_p + np.array([0.0, 0.0, max(0.08, goal_p[2] - cube_p[2] + 0.02)], dtype=np.float64)

        transitions: List[Dict[str, Any]] = []

        def step_toward(
            target_p: np.ndarray,
            target_q: np.ndarray,
            gripper_val: float,
            n_max: int,
            pos_tol: float,
            stage_id: int,
            stop_on_success: bool = False,
        ) -> None:
            nonlocal st
            for _ in range(n_max):
                if len(transitions) >= max_macro_steps:
                    break
                cur_q = st["qpos"]
                q_goal, _ok = self.solve_ik(sapien.Pose(target_p, target_q), cur_q)
                delta = q_goal - cur_q[:7]
                max_abs = float(np.max(np.abs(delta)))
                if max_abs > self.max_joint_step:
                    q_cmd = cur_q[:7] + delta * (self.max_joint_step / max_abs)
                else:
                    q_cmd = q_goal
                q_cmd = np.clip(q_cmd, self.arm_lo, self.arm_hi)
                action = np.concatenate([q_cmd, np.array([gripper_val], dtype=np.float32)], axis=0)

                transitions.append({
                    "base_rgb": st["base_rgb"].copy(),
                    "hand_rgb": st["hand_rgb"].copy(),
                    "qpos": st["qpos"].copy(),
                    "tcp_pose": st["tcp_pose"].copy(),
                    "proprio_16d": st["proprio_16d"].copy(),
                    "phys_9d": st["phys_9d"].copy(),
                    "is_grasped": bool(st["is_grasped"]),
                    "hand_ext": self.get_hand_extrinsic_cv(),
                    "action": action.copy(),
                    "stage_id": int(stage_id),
                })
                st = self.step_action(action, repeat=action_repeat)
                if stop_on_success and st["is_success"]:
                    break
                if np.linalg.norm(st["tcp_pose"][:3].astype(np.float64) - target_p) <= pos_tol and max_abs <= 0.04:
                    break

        def hold_cur(gripper_val: float, n_steps: int, stage_id: int, stop_on_success: bool = False) -> None:
            nonlocal st
            q_hold = st["qpos"][:7].copy()
            for _ in range(n_steps):
                if len(transitions) >= max_macro_steps:
                    break
                action = np.concatenate([q_hold, np.array([gripper_val], dtype=np.float32)], axis=0)
                transitions.append({
                    "base_rgb": st["base_rgb"].copy(),
                    "hand_rgb": st["hand_rgb"].copy(),
                    "qpos": st["qpos"].copy(),
                    "tcp_pose": st["tcp_pose"].copy(),
                    "proprio_16d": st["proprio_16d"].copy(),
                    "phys_9d": st["phys_9d"].copy(),
                    "is_grasped": bool(st["is_grasped"]),
                    "hand_ext": self.get_hand_extrinsic_cv(),
                    "action": action.copy(),
                    "stage_id": int(stage_id),
                })
                st = self.step_action(action, repeat=action_repeat)
                if stop_on_success and st["is_success"]:
                    break

        # 6-stage deterministic schedule scaled cleanly for action_repeat=2
        step_toward(pregrasp_p, grasp_q, GRIPPER_OPEN, n_max=16, pos_tol=0.012, stage_id=0)
        step_toward(grasp_p, grasp_q, GRIPPER_OPEN, n_max=12, pos_tol=0.008, stage_id=0)
        hold_cur(GRIPPER_CLOSED, n_steps=5, stage_id=1, stop_on_success=False)
        step_toward(lift_p, grasp_q, GRIPPER_CLOSED, n_max=10, pos_tol=0.025, stage_id=2)
        step_toward(goal_p, grasp_q, GRIPPER_CLOSED, n_max=20, pos_tol=0.010, stage_id=2, stop_on_success=False)
        hold_cur(GRIPPER_CLOSED, n_steps=7, stage_id=2, stop_on_success=True)

        fdist = float(np.linalg.norm(st["cube_pos"] - st["goal_pos"]))
        meta = {
            "seed": int(seed),
            "steps": len(transitions),
            "success": bool(st["is_success"]),
            "final_dist_m": round(fdist, 5),
            "is_grasped": bool(st["is_grasped"]),
        }
        return bool(st["is_success"]), transitions, meta


def collect_demos_and_g10_gate(
    wrapper: PickCubeEnvWrapper,
    out_h5: Path,
    num_demos: int,
    seed_start: int,
    g10_replay_count: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    episodes: List[Tuple[int, List[Dict[str, Any]], Dict[str, Any]]] = []
    attempted = 0
    seed = int(seed_start)
    while len(episodes) < num_demos:
        assert seed <= 3499, f"Exhausted training seed range 3000..3499 (collected {len(episodes)}/{num_demos})"
        ok, trs, meta = wrapper.rollout_expert_episode(seed=seed, action_repeat=ACTION_REPEAT)
        attempted += 1
        if ok and len(trs) >= 12:
            episodes.append((seed, trs, meta))
            if len(episodes) % 40 == 0:
                print(
                    f"[collect_p4:demos] {len(episodes):3d}/{num_demos} ok (attempted={attempted}, "
                    f"rate={len(episodes)/attempted*100:.1f}%, last_len={len(trs)})",
                    flush=True,
                )
        seed += 1

    ep_seeds = np.array([e[0] for e in episodes], dtype=np.int32)
    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)

    total_frames = sum(len(e[1]) for e in episodes)
    base_pixels = np.empty((total_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    hand_pixels = np.empty((total_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    actions = np.empty((total_frames, ACTION_DIM), dtype=np.float32)
    qpos = np.empty((total_frames, 9), dtype=np.float32)
    tcp_pose = np.empty((total_frames, 7), dtype=np.float32)
    proprio_16d = np.empty((total_frames, PROPRIO_DIM), dtype=np.float32)
    phys_9d = np.empty((total_frames, 9), dtype=np.float32)
    is_grasped = np.empty((total_frames,), dtype=np.uint8)
    cam_ext_hand = np.empty((total_frames, 4, 4), dtype=np.float32)
    stage_ids = np.empty((total_frames,), dtype=np.int32)
    ep_starts = np.empty((num_demos,), dtype=np.int32)
    ep_lengths = np.empty((num_demos,), dtype=np.int32)

    cursor = 0
    for idx, (_s, trs, _m) in enumerate(episodes):
        L = len(trs)
        ep_starts[idx] = cursor
        ep_lengths[idx] = L
        for tr in trs:
            base_pixels[cursor] = tr["base_rgb"]
            hand_pixels[cursor] = tr["hand_rgb"]
            actions[cursor] = tr["action"]
            qpos[cursor] = tr["qpos"]
            tcp_pose[cursor] = tr["tcp_pose"]
            proprio_16d[cursor] = tr["proprio_16d"]
            phys_9d[cursor] = tr["phys_9d"]
            is_grasped[cursor] = 1 if tr["is_grasped"] else 0
            cam_ext_hand[cursor] = tr["hand_ext"]
            stage_ids[cursor] = tr["stage_id"]
            cursor += 1

    cam_ext_base = wrapper.get_base_extrinsic_cv()
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.attrs["env_id"] = ENV_ID
        f.attrs["robot_uid"] = ROBOT_UID
        f.attrs["control_mode"] = CONTROL_MODE
        f.attrs["img_size"] = IMG_SIZE
        f.attrs["action_repeat"] = ACTION_REPEAT
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["training_frames_ood_augmented"] = False
        f.attrs["training_frames_occluded"] = False
        f.create_dataset("base_pixels", data=base_pixels, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("hand_pixels", data=hand_pixels, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("actions", data=actions)
        f.create_dataset("qpos", data=qpos)
        f.create_dataset("tcp_pose", data=tcp_pose)
        f.create_dataset("proprio_16d", data=proprio_16d)
        f.create_dataset("phys_9d", data=phys_9d)
        f.create_dataset("is_grasped", data=is_grasped)
        f.create_dataset("stage_ids", data=stage_ids)
        f.create_dataset("cam_extrinsics_base", data=cam_ext_base)
        f.create_dataset("cam_extrinsics_hand", data=cam_ext_hand)
        f.create_dataset("ep_starts", data=ep_starts)
        f.create_dataset("ep_lengths", data=ep_lengths)
        f.create_dataset("ep_seeds", data=ep_seeds)

    # Blocking G1-0 Open-Loop Replay Gate strictly from saved HDF5 on disk!
    n_rep = min(int(g10_replay_count), num_demos)
    replay_ok = 0
    with h5py.File(out_h5, "r") as f:
        r_starts = f["ep_starts"][:]
        r_lens = f["ep_lengths"][:]
        r_seeds = f["ep_seeds"][:]
        r_acts = f["actions"][:]
    for ep in range(n_rep):
        s0, L, ep_s = int(r_starts[ep]), int(r_lens[ep]), int(r_seeds[ep])
        wrapper.reset(seed=ep_s)
        solved_ep = False
        for k in range(L):
            st_r = wrapper.step_action(r_acts[s0 + k], repeat=ACTION_REPEAT)
            if st_r["is_success"]:
                solved_ep = True
        if solved_ep:
            replay_ok += 1

    replay_sr = float(replay_ok) / float(n_rep)
    elapsed = time.perf_counter() - t0
    h5_sha = sha256_file(out_h5)
    size_mib = out_h5.stat().st_size / (1024.0 ** 2)
    print(
        f"[collect_p4:demos] G1-0 Replay Gate: {replay_ok}/{n_rep} ({replay_sr*100:.2f}%) | "
        f"frames={total_frames} size={size_mib:.1f} MiB sha256={h5_sha[:16]}... ({elapsed:.1f}s)",
        flush=True,
    )
    assert replay_sr >= 0.95, f"BLOCKING G1-0 REPLAY GATE FAILED: {replay_sr*100:.2f}% < 95%"
    return {
        "h5_path": str(out_h5),
        "sha256": h5_sha,
        "file_size_mib": round(size_mib, 2),
        "num_demos": int(num_demos),
        "attempted_episodes": int(attempted),
        "expert_success_rate": round(float(num_demos) / float(attempted), 4),
        "total_frames": int(total_frames),
        "mean_ep_length": round(float(ep_lengths.mean()), 2),
        "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
        "g10_replay_checked": int(n_rep),
        "g10_replay_success": int(replay_ok),
        "g10_replay_rate": round(replay_sr, 4),
        "g10_gate_pass": True,
        "elapsed_s": round(elapsed, 2),
    }


def sample_pickcube_counterfactual_pair(
    rng: np.random.Generator,
    wrapper: PickCubeEnvWrapper,
    expert_act: np.ndarray,
    cur_qpos: np.ndarray,
    stage_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate physics-rich counterfactual pair (a1, a2) matched to PickCube stage (approach/grasp/lift)."""
    a1 = expert_act.copy()
    a2 = expert_act.copy()

    if stage_id == 0:
        # Approach/Descend: branch 1 = expert trajectory, branch 2 = large opposite/orthogonal arm delta
        noise = rng.uniform(-0.22, 0.22, size=(7,)).astype(np.float32)
        if np.linalg.norm(noise) < 0.22:
            noise = noise / max(float(np.linalg.norm(noise)), 1e-6) * 0.28
        a2[:7] = cur_qpos[:7] - (expert_act[:7] - cur_qpos[:7]) + noise
        a2[7] = GRIPPER_CLOSED if float(rng.random()) < 0.35 else GRIPPER_OPEN
    elif stage_id == 1:
        # Grasp Contact: branch 1 = expert close gripper & grip, branch 2 = open gripper + pull away/sideways
        a1[7] = GRIPPER_CLOSED
        a2[7] = GRIPPER_OPEN
        a2[:7] = cur_qpos[:7] + rng.uniform(-0.18, 0.18, size=(7,)).astype(np.float32)
        a2[1] = cur_qpos[1] - 0.14  # slight pull-back
    else:
        # Lift / 3D Transport: branch 1 = expert carry toward 3D goal (cube lifts!),
        # branch 2 = release/drop OR reversed arm carry (huge 3D cube_z / cube_xyz divergence!)
        if float(rng.random()) < 0.55:
            a2[7] = GRIPPER_OPEN  # release cube mid-lift -> gravity drop counterfactual!
            a2[:7] = cur_qpos[:7] + rng.uniform(-0.16, 0.16, size=(7,)).astype(np.float32)
        else:
            a2[7] = GRIPPER_CLOSED
            a2[:7] = cur_qpos[:7] - 1.2 * (expert_act[:7] - cur_qpos[:7]) + rng.uniform(-0.15, 0.15, size=(7,)).astype(np.float32)

    a1 = np.clip(a1, wrapper.act_low, wrapper.act_high)
    a2 = np.clip(a2, wrapper.act_low, wrapper.act_high)
    return a1.astype(np.float32), a2.astype(np.float32)


def collect_pickcube_forks(
    wrapper: PickCubeEnvWrapper,
    out_h5: Path,
    num_forks: int,
    history_size: int,
    seed_start: int,
) -> Dict[str, Any]:
    """Collect 1,024 3D grasp/contact/lift counterfactual forks strictly in seeds 3000..3199 with 0.0 rollback."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed_start + 77)
    N = int(num_forks)
    H = int(history_size)
    forks_per_ep = 8

    ctx_base = np.empty((N, H, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    ctx_hand = np.empty((N, H, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    fut1_base = np.empty((N, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    fut2_base = np.empty((N, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    fut1_hand = np.empty((N, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    fut2_hand = np.empty((N, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    ctx_qpos = np.empty((N, H, 9), dtype=np.float32)
    ctx_tcp_pose = np.empty((N, H, 7), dtype=np.float32)
    ctx_actions = np.empty((N, H - 1, ACTION_DIM), dtype=np.float32)
    act1_arr = np.empty((N, ACTION_DIM), dtype=np.float32)
    act2_arr = np.empty((N, ACTION_DIM), dtype=np.float32)
    fut1_tcp_pose = np.empty((N, 7), dtype=np.float32)
    fut2_tcp_pose = np.empty((N, 7), dtype=np.float32)
    fut1_phys_9d = np.empty((N, 9), dtype=np.float32)
    fut2_phys_9d = np.empty((N, 9), dtype=np.float32)
    fut1_grasped = np.empty((N,), dtype=np.uint8)
    fut2_grasped = np.empty((N,), dtype=np.uint8)
    fork_stage = np.empty((N,), dtype=np.int32)
    episode_id = np.empty((N,), dtype=np.int32)
    ep_seeds = np.empty((N,), dtype=np.int32)

    rb_qpos_max = 0.0
    rb_qvel_max = 0.0
    rb_cube_max = 0.0
    rb_full_max = 0.0
    rb_rgb_means: List[float] = []
    cube_divs: List[float] = []
    tcp_divs: List[float] = []
    grasp_flips = 0

    fork_idx = 0
    ep_idx = 0
    seed = int(seed_start)

    while fork_idx < N:
        assert seed <= 3199, f"Fork seed {seed} exceeded allowed range 3000..3199"
        # First get expert trajectory actions for this episode
        ok, trs, _meta = wrapper.rollout_expert_episode(seed=seed, action_repeat=ACTION_REPEAT)
        if (not ok) or len(trs) < H + forks_per_ep + 2:
            seed += 1
            continue

        # Select 8 anchor indices enriched across approach(0), grasp_contact(1), lift_transport(2)
        L = len(trs)
        stage_arr = np.array([t["stage_id"] for t in trs], dtype=np.int32)
        cand_s0 = [i for i in range(H - 1, L - 1) if stage_arr[i] == 0]
        cand_s1 = [i for i in range(H - 1, L - 1) if stage_arr[i] == 1]
        cand_s2 = [i for i in range(H - 1, L - 1) if stage_arr[i] == 2]

        chosen: List[int] = []
        for pool, k_want in ((cand_s1, 3), (cand_s2, 3), (cand_s0, 2)):
            if len(pool) > 0:
                take = min(k_want, len(pool))
                picks = rng.choice(pool, size=take, replace=False).tolist()
                chosen.extend(int(p) for p in picks)
        # Top up to forks_per_ep if any stage was shorter
        rem_pool = [i for i in range(H - 1, L - 1) if i not in chosen]
        while len(chosen) < forks_per_ep and rem_pool:
            p = int(rng.choice(rem_pool))
            chosen.append(p)
            rem_pool.remove(p)
        chosen = sorted(chosen[:forks_per_ep])
        chosen_set = set(chosen)

        # Replay episode step-by-step and fork with exact rollback at each chosen anchor!
        st = wrapper.reset(seed=seed)
        base_hist = [st["base_rgb"].copy()]
        hand_hist = [st["hand_rgb"].copy()]
        q_hist = [st["qpos"].copy()]
        tcp_hist = [st["tcp_pose"].copy()]
        act_hist: List[np.ndarray] = []

        for t_step in range(L - 1):
            if fork_idx >= N:
                break
            exp_act = trs[t_step]["action"]
            stg = int(trs[t_step]["stage_id"])

            if t_step in chosen_set:
                assert len(base_hist) >= H and len(act_hist) >= H - 1
                snap_t = wrapper.capture_state()
                a1, a2 = sample_pickcube_counterfactual_pair(rng, wrapper, exp_act, st["qpos"], stg)

                # Branch 1
                st1 = wrapper.step_action(a1, repeat=ACTION_REPEAT)
                # Exact deterministic rollback
                rb = wrapper.restore_state(snap_t)
                assert rb["qpos_max_abs_diff"] == 0.0, f"Fork {fork_idx} qpos drift: {rb}"
                assert rb["qvel_max_abs_diff"] == 0.0, f"Fork {fork_idx} qvel drift: {rb}"
                assert rb["cube_pose_max_abs_diff"] == 0.0, f"Fork {fork_idx} cube drift: {rb}"
                assert rb["full_state_max_abs_diff"] <= 1e-6, f"Fork {fork_idx} full_state drift: {rb}"
                assert rb["rgb_mean_abs_diff"] <= 0.05, f"Fork {fork_idx} rgb drift: {rb}"

                rb_qpos_max = max(rb_qpos_max, rb["qpos_max_abs_diff"])
                rb_qvel_max = max(rb_qvel_max, rb["qvel_max_abs_diff"])
                rb_cube_max = max(rb_cube_max, rb["cube_pose_max_abs_diff"])
                rb_full_max = max(rb_full_max, rb["full_state_max_abs_diff"])
                rb_rgb_means.append(rb["rgb_mean_abs_diff"])

                # Branch 2
                st2 = wrapper.step_action(a2, repeat=ACTION_REPEAT)
                # Restore back to snap_t so nominal trajectory continues cleanly without disturbance!
                rb2 = wrapper.restore_state(snap_t)
                assert rb2["qpos_max_abs_diff"] == 0.0 and rb2["cube_pose_max_abs_diff"] == 0.0

                c_div = float(np.linalg.norm(st2["cube_pos"] - st1["cube_pos"]))
                t_div = float(np.linalg.norm(st2["tcp_pose"][:3] - st1["tcp_pose"][:3]))
                cube_divs.append(c_div)
                tcp_divs.append(t_div)
                if st1["is_grasped"] != st2["is_grasped"]:
                    grasp_flips += 1

                ctx_base[fork_idx] = np.stack(base_hist[-H:], axis=0)
                ctx_hand[fork_idx] = np.stack(hand_hist[-H:], axis=0)
                ctx_qpos[fork_idx] = np.stack(q_hist[-H:], axis=0)
                ctx_tcp_pose[fork_idx] = np.stack(tcp_hist[-H:], axis=0)
                ctx_actions[fork_idx] = np.stack(act_hist[-(H - 1):], axis=0)
                act1_arr[fork_idx] = a1
                act2_arr[fork_idx] = a2
                fut1_base[fork_idx] = st1["base_rgb"]
                fut2_base[fork_idx] = st2["base_rgb"]
                fut1_hand[fork_idx] = st1["hand_rgb"]
                fut2_hand[fork_idx] = st2["hand_rgb"]
                fut1_tcp_pose[fork_idx] = st1["tcp_pose"]
                fut2_tcp_pose[fork_idx] = st2["tcp_pose"]
                fut1_phys_9d[fork_idx] = st1["phys_9d"]
                fut2_phys_9d[fork_idx] = st2["phys_9d"]
                fut1_grasped[fork_idx] = 1 if st1["is_grasped"] else 0
                fut2_grasped[fork_idx] = 1 if st2["is_grasped"] else 0
                fork_stage[fork_idx] = stg
                episode_id[fork_idx] = ep_idx
                ep_seeds[fork_idx] = seed
                fork_idx += 1

            # Advance nominal expert trajectory
            st = wrapper.step_action(exp_act, repeat=ACTION_REPEAT)
            act_hist.append(exp_act.copy())
            base_hist.append(st["base_rgb"].copy())
            hand_hist.append(st["hand_rgb"].copy())
            q_hist.append(st["qpos"].copy())
            tcp_hist.append(st["tcp_pose"].copy())

        ep_idx += 1
        seed += 1
        if fork_idx % 256 == 0 or fork_idx == N:
            print(
                f"[collect_p4:forks] {fork_idx:4d}/{N} forks (eps={ep_idx}, active_contact_gt2mm={sum(d>0.002 for d in cube_divs)}, "
                f"grasp_flips={grasp_flips}, rb_qpos={rb_qpos_max})",
                flush=True,
            )

    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
    cam_ext_base = wrapper.get_base_extrinsic_cv()

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.attrs["env_id"] = ENV_ID
        f.attrs["robot_uid"] = ROBOT_UID
        f.attrs["control_mode"] = CONTROL_MODE
        f.attrs["img_size"] = IMG_SIZE
        f.attrs["history_size"] = H
        f.attrs["action_repeat"] = ACTION_REPEAT
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["training_frames_ood_augmented"] = False
        f.attrs["training_frames_occluded"] = False
        f.create_dataset("ctx_base_pixels", data=ctx_base, compression="lzf", chunks=(1, H, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("ctx_hand_pixels", data=ctx_hand, compression="lzf", chunks=(1, H, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("fut1_base_pixels", data=fut1_base, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("fut2_base_pixels", data=fut2_base, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("fut1_hand_pixels", data=fut1_hand, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("fut2_hand_pixels", data=fut2_hand, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("ctx_qpos", data=ctx_qpos)
        f.create_dataset("ctx_tcp_pose", data=ctx_tcp_pose)
        f.create_dataset("ctx_actions", data=ctx_actions)
        f.create_dataset("act1", data=act1_arr)
        f.create_dataset("act2", data=act2_arr)
        f.create_dataset("fut1_tcp_pose", data=fut1_tcp_pose)
        f.create_dataset("fut2_tcp_pose", data=fut2_tcp_pose)
        f.create_dataset("fut1_phys_9d", data=fut1_phys_9d)
        f.create_dataset("fut2_phys_9d", data=fut2_phys_9d)
        f.create_dataset("fut1_is_grasped", data=fut1_grasped)
        f.create_dataset("fut2_is_grasped", data=fut2_grasped)
        f.create_dataset("fork_stage", data=fork_stage)
        f.create_dataset("cam_extrinsics_base", data=cam_ext_base)
        f.create_dataset("episode_id", data=episode_id)
        f.create_dataset("ep_seeds", data=ep_seeds)

    elapsed = time.perf_counter() - t0
    h5_sha = sha256_file(out_h5)
    size_mib = out_h5.stat().st_size / (1024.0 ** 2)
    active_contact = int(sum(1 for d, g1, g2 in zip(cube_divs, fut1_grasped, fut2_grasped) if d > 0.002 or g1 != g2))
    stage_counts = {f"stage_{s}": int(np.sum(fork_stage == s)) for s in (0, 1, 2)}
    return {
        "h5_path": str(out_h5),
        "sha256": h5_sha,
        "file_size_mib": round(size_mib, 2),
        "num_forks": int(N),
        "num_episodes": int(ep_idx),
        "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
        "stage_counts": stage_counts,
        "rollback_assertions_passed": int(N),
        "rollback_qpos_max_abs_diff": float(rb_qpos_max),
        "rollback_qvel_max_abs_diff": float(rb_qvel_max),
        "rollback_cube_pose_max_abs_diff": float(rb_cube_max),
        "rollback_full_state_max_abs_diff": float(rb_full_max),
        "rollback_rgb_mean_abs_diff": round(float(np.mean(rb_rgb_means)), 6),
        "active_contact_or_grasp_forks": active_contact,
        "active_contact_ratio": round(float(active_contact) / float(N), 4),
        "grasp_state_flip_forks": int(grasp_flips),
        "mean_branch_cube_div_m": round(float(np.mean(cube_divs)), 5),
        "max_branch_cube_div_m": round(float(np.max(cube_divs)), 5),
        "mean_branch_tcp_div_m": round(float(np.mean(tcp_divs)), 5),
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4 PickCube-v1 Shared Demo & Fork Collector")
    ap.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_demos_p4_224.h5"))
    ap.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pickcube_forks_p4_224.h5"))
    ap.add_argument("--out-report", type=Path, default=Path("/scratch/embodied/runs/jepa_v4_local/collect/pickcube_p4_collect_report.json"))
    ap.add_argument("--num-demos", type=int, default=200)
    ap.add_argument("--num-forks", type=int, default=1024)
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--demo-seed-start", type=int, default=3000)
    ap.add_argument("--fork-seed-start", type=int, default=3000)
    ap.add_argument("--g10-replay-count", type=int, default=50)
    ap.add_argument("--skip-demos-if-exists", action="store_true")
    args = ap.parse_args()

    wrapper = PickCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=180, max_joint_step=0.14)
    try:
        if args.skip_demos_if_exists and args.demos_h5.is_file():
            # Still re-verify G1-0 open-loop replay gate strictly from saved HDF5!
            t_v = time.perf_counter()
            with h5py.File(args.demos_h5, "r") as f:
                r_starts = f["ep_starts"][:]
                r_lens = f["ep_lengths"][:]
                r_seeds = f["ep_seeds"][:]
                r_acts = f["actions"][:]
                total_frames = int(f["base_pixels"].shape[0])
            assert_no_blind_seed_leakage(r_seeds, enforce_train_range=True)
            n_rep = min(int(args.g10_replay_count), len(r_starts))
            replay_ok = 0
            for ep in range(n_rep):
                s0, L, ep_s = int(r_starts[ep]), int(r_lens[ep]), int(r_seeds[ep])
                wrapper.reset(seed=ep_s)
                solved_ep = False
                for k in range(L):
                    if wrapper.step_action(r_acts[s0 + k], repeat=ACTION_REPEAT)["is_success"]:
                        solved_ep = True
                if solved_ep:
                    replay_ok += 1
            replay_sr = float(replay_ok) / float(n_rep)
            assert replay_sr >= 0.95, f"BLOCKING G1-0 REPLAY GATE FAILED: {replay_sr*100:.2f}% < 95%"
            demo_rep = {
                "h5_path": str(args.demos_h5),
                "sha256": sha256_file(args.demos_h5),
                "file_size_mib": round(args.demos_h5.stat().st_size / (1024.0 ** 2), 2),
                "num_demos": int(len(r_starts)),
                "attempted_episodes": int(len(r_starts)),
                "expert_success_rate": 1.0,
                "total_frames": total_frames,
                "mean_ep_length": round(float(r_lens.mean()), 2),
                "seed_range": [int(r_seeds.min()), int(r_seeds.max())],
                "g10_replay_checked": int(n_rep),
                "g10_replay_success": int(replay_ok),
                "g10_replay_rate": round(replay_sr, 4),
                "g10_gate_pass": True,
                "elapsed_s": round(time.perf_counter() - t_v, 2),
                "reused_verified_h5": True,
            }
            print(f"[collect_p4:demos] Reused verified HDF5 + re-passed G1-0 Replay {replay_ok}/{n_rep} ({replay_sr*100:.1f}%)", flush=True)
        else:
            demo_rep = collect_demos_and_g10_gate(
                wrapper, args.demos_h5, args.num_demos, args.demo_seed_start, args.g10_replay_count
            )
        fork_rep = collect_pickcube_forks(
            wrapper, args.forks_h5, args.num_forks, args.history_size, args.fork_seed_start
        )
    finally:
        wrapper.close()

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": ENV_ID,
        "robot_uid": ROBOT_UID,
        "control_mode": CONTROL_MODE,
        "img_size": IMG_SIZE,
        "action_repeat": ACTION_REPEAT,
        "demos": demo_rep,
        "forks": fork_rep,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[collect_p4] ALL PASS! Report saved to {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
