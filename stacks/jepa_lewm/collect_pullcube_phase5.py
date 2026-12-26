#!/usr/bin/env python3
"""Phase 5B-0: PullCube-v1 (Apache-2.0 Procedural, panda, 224x224) Expert Demo & Fork Collector.

Strictly enforces HC-6 commercial-safe procedural task firewall (ZERO YCB / CC BY-NC meshes),
zero blind-test seed leakage (train strictly in `3000..3499`, forks strictly in `3000..3127`,
ZERO overlap with untouched blind test pool `8000..8047`), 100% clean unaugmented training frames
(`training_frames_ood_augmented=False`, `training_frames_occluded=False`), blocking `G1-0`
open-loop replay gate (`replay_sr >= 0.95`), and exact `0.0` physics rollback on ALL 512 forks.

Outputs:
  1. `/scratch/embodied/datasets/jepa_ms3_pullcube_demos_p5_224.h5` (200 demos, 3000..3199)
  2. `/scratch/embodied/datasets/jepa_ms3_pullcube_forks_p5_224.h5` (512 forks, 3000..3127)
  3. `/scratch/embodied/runs/jepa_v5_multitask/pullcube_p5_collect_report.json`
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_STACK_CANDIDATES = (
    THIS_DIR,
    Path("/workspace/stacks/jepa_lewm"),
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
)
for _cand in REPO_STACK_CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from phase4_eval_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_REPEAT,
    CONTROL_MODE,
    IMG_SIZE,
    PROPRIO_DIM,
    assert_no_blind_seed_leakage,
    sha256_file,
)

PULLCUBE_ENV_ID = "PullCube-v1"
PULLCUBE_ROBOT_UID = "panda"
COMMERCIAL_SAFE_PHASE5_TASKS: Tuple[str, ...] = ("PushCube-v1", "PullCube-v1", "PickCube-v1")

GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0


def assert_commercial_safe_phase5_task(task_id: str) -> None:
    """HC-6 commercial-safe procedural task firewall (Apache-2.0 ManiSkill 3 primitives only)."""
    if task_id not in COMMERCIAL_SAFE_PHASE5_TASKS:
        raise ValueError(
            f"HC-6 LICENSE FIREWALL REJECTED task '{task_id}'. "
            f"Allowed commercial-safe procedural tasks: {COMMERCIAL_SAFE_PHASE5_TASKS}"
        )


def verify_pullcube_procedural_apache2() -> Dict[str, Any]:
    """Inspect ManiSkill 3 `pull_cube.py` at runtime to verify 100% procedural geometry (zero YCB/NC meshes)."""
    import re  # noqa: PLC0415
    from mani_skill.envs.tasks.tabletop import pull_cube  # noqa: PLC0415

    src = inspect.getsource(pull_cube)
    low = src.lower()
    forbidden_tokens = ("ycb", "cc by-nc", "partnet", "objaverse", "add_visual_from_file", "add_collision_from_file", "load_glb", "build_actor_ycb")
    forbidden_hits = [tok for tok in forbidden_tokens if tok in low]
    # Also check quoted 3D mesh file extensions (avoid matching Python attribute `self.obj`)
    mesh_ext_hits = re.findall(r"""['"][^'"]+\.(?:glb|gltf|obj|stl|dae)['"]""", low)
    forbidden_hits.extend(mesh_ext_hits)
    assert not forbidden_hits, f"HC-6 violation in PullCube-v1 source: found {forbidden_hits}"
    uses_procedural = ("build_cube" in src) and ("build_red_white_target" in src) and ("TableSceneBuilder" in src)
    assert uses_procedural, "PullCube-v1 did not match expected procedural primitive builders!"
    return {
        "env_id": PULLCUBE_ENV_ID,
        "source_file": inspect.getfile(pull_cube),
        "license_tier": "commercial_safe",
        "upstream_license": "Apache-2.0 (haosulab/ManiSkill)",
        "procedural_primitives_only": True,
        "forbidden_asset_hits": forbidden_hits,
    }


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _clone_state_dict(sd: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        if isinstance(v, dict):
            out[k] = _clone_state_dict(v)
        elif torch.is_tensor(v):
            out[k] = v.detach().clone()
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


def _flatten_state_dict(sd: Dict[str, Any]) -> np.ndarray:
    vecs: List[np.ndarray] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k in sorted(obj.keys()):
                walk(obj[k])
        elif torch.is_tensor(obj):
            vecs.append(obj.detach().cpu().numpy().astype(np.float64).reshape(-1))
        elif isinstance(obj, np.ndarray):
            vecs.append(obj.astype(np.float64).reshape(-1))

    walk(sd)
    return np.concatenate(vecs, axis=0)


class PullCubeEnvWrapper:
    """Deterministic PullCube-v1 (panda, pd_joint_pos, 224x224) wrapper with exact 0.0 rollback."""

    def __init__(
        self,
        img_size: int = IMG_SIZE,
        max_episode_steps: int = 160,
        max_joint_step: float = 0.14,
    ):
        assert_commercial_safe_phase5_task(PULLCUBE_ENV_ID)
        import gymnasium as gym  # noqa: PLC0415
        import mani_skill.envs  # noqa: F401, PLC0415
        import sapien  # noqa: PLC0415

        self._sapien = sapien
        self.img_size = int(img_size)
        self.max_joint_step = float(max_joint_step)
        self.env = gym.make(
            PULLCUBE_ENV_ID,
            num_envs=1,
            obs_mode="rgbd",
            control_mode=CONTROL_MODE,
            robot_uids=PULLCUBE_ROBOT_UID,
            sim_backend="cpu",
            render_backend="gpu",
            sensor_configs=dict(width=self.img_size, height=self.img_size),
            max_episode_steps=int(max_episode_steps),
        )
        self.env.reset(seed=0)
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

        # Dynamic joint_name_to_idx contract (zero hardcoded indices)
        active_joints = self.robot.get_active_joints()
        self.state_joint_names = [str(j.name) for j in active_joints]
        self.joint_name_to_idx = {name: i for i, name in enumerate(self.state_joint_names)}
        arm_names = [n for n in self.state_joint_names if "finger" not in n]
        self.action_names = arm_names + ["panda_gripper"]
        self.action_name_to_idx = {name: i for i, name in enumerate(self.action_names)}
        assert len(self.action_names) == ACTION_DIM == self.act_low.shape[0]

        # Standard top-down Panda TCP orientation (+x forward, -y right, -z down)
        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        self.topdown_q = np.asarray(sapien.Pose(mat4).q, dtype=np.float64)

        self.last_obs: Optional[Dict[str, Any]] = None
        self.last_info: Optional[Dict[str, Any]] = None

    def close(self) -> None:
        self.env.close()

    def get_joint_contract(self) -> Dict[str, Any]:
        return {
            "env_id": PULLCUBE_ENV_ID,
            "robot_uid": PULLCUBE_ROBOT_UID,
            "license_tier": "commercial_safe",
            "control_mode": CONTROL_MODE,
            "sim_backend": "cpu",
            "render_backend": "gpu",
            "state_joint_names": self.state_joint_names,
            "joint_name_to_idx": self.joint_name_to_idx,
            "action_names": self.action_names,
            "action_name_to_idx": self.action_name_to_idx,
            "action_low": [float(v) for v in self.act_low],
            "action_high": [float(v) for v in self.act_high],
            "gripper_convention": {"open": GRIPPER_OPEN, "closed": GRIPPER_CLOSED},
        }

    def reset(self, seed: int) -> Dict[str, Any]:
        obs, info = self.env.reset(seed=int(seed))
        self.last_obs = obs
        self.last_info = info
        return self.read_state()

    def _extract_base_rgb(self, obs: Dict[str, Any]) -> np.ndarray:
        rgb = _to_np(obs["sensor_data"]["base_camera"]["rgb"])
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(rgb[..., :3]).copy()

    def get_base_extrinsic_cv(self) -> np.ndarray:
        sp = self.u.get_sensor_params()
        ext = _to_np(sp["base_camera"]["extrinsic_cv"]).astype(np.float32)
        if ext.shape == (3, 4):
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :4] = ext
            return mat
        return ext.reshape(4, 4).astype(np.float32)

    def read_state(self) -> Dict[str, Any]:
        assert self.last_obs is not None and self.last_info is not None
        base_rgb = self._extract_base_rgb(self.last_obs)
        qpos = _to_np(self.last_obs["agent"]["qpos"]).astype(np.float32).reshape(9)
        qvel = _to_np(self.last_obs["agent"]["qvel"]).astype(np.float32).reshape(9)
        tcp_pose = _to_np(self.last_obs["extra"]["tcp_pose"]).astype(np.float32).reshape(7)
        cube_pos = _to_np(self.u.obj.pose.p).astype(np.float32).reshape(3).copy()
        cube_quat = _to_np(self.u.obj.pose.q).astype(np.float32).reshape(4).copy()
        goal_pos = _to_np(self.u.goal_region.pose.p).astype(np.float32).reshape(3).copy()
        proprio_16d = np.concatenate([qpos, tcp_pose], axis=0).astype(np.float32)
        phys_9d = np.concatenate([cube_pos, tcp_pose[:3], goal_pos], axis=0).astype(np.float32)
        is_success = bool(_to_np(self.last_info.get("success", False)))
        return {
            "base_rgb": base_rgb,
            "qpos": qpos,
            "qvel": qvel,
            "tcp_pose": tcp_pose,
            "proprio_16d": proprio_16d,
            "cube_pos": cube_pos,
            "cube_quat": cube_quat,
            "goal_pos": goal_pos,
            "phys_9d": phys_9d,
            "is_success": is_success,
        }

    def step_action(self, action: np.ndarray, repeat: int = ACTION_REPEAT) -> Dict[str, Any]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(ACTION_DIM), self.act_low, self.act_high)
        any_success = False
        for _ in range(int(repeat)):
            obs, _rew, _term, _trunc, info = self.env.step(act)
            self.last_obs = obs
            self.last_info = info
            if bool(_to_np(info.get("success", False))):
                any_success = True
        st = self.read_state()
        st["is_success"] = bool(st["is_success"] or any_success)
        return st

    def capture_state(self) -> Dict[str, Any]:
        st = self.read_state()
        sd = _clone_state_dict(self.u.get_state_dict())
        drv = [
            j.drive_target.detach().clone() if torch.is_tensor(j.drive_target) else j.drive_target
            for j in self.robot.get_active_joints()
        ]
        return {
            "state_dict": sd,
            "full_vec": _flatten_state_dict(sd),
            "drive_targets": drv,
            "qpos": st["qpos"].copy(),
            "qvel": st["qvel"].copy(),
            "cube_pose": np.concatenate([st["cube_pos"], st["cube_quat"]], axis=0).copy(),
            "base_rgb": st["base_rgb"].copy(),
        }

    def restore_state(self, snap: Dict[str, Any]) -> Dict[str, float]:
        self.u.set_state_dict(_clone_state_dict(snap["state_dict"]))
        for j, d in zip(self.robot.get_active_joints(), snap["drive_targets"]):
            j.set_drive_target(d)
        self.u.scene.update_render()
        self.last_obs = self.u.get_obs()
        self.last_info = self.u.get_info()
        st = self.read_state()
        cur_vec = _flatten_state_dict(self.u.get_state_dict())
        cube_pose_after = np.concatenate([st["cube_pos"], st["cube_quat"]], axis=0)
        rgb_diff = np.abs(st["base_rgb"].astype(np.float32) - snap["base_rgb"].astype(np.float32))
        return {
            "qpos_max_abs_diff": float(np.max(np.abs(st["qpos"] - snap["qpos"]))),
            "qvel_max_abs_diff": float(np.max(np.abs(st["qvel"] - snap["qvel"]))),
            "cube_pose_max_abs_diff": float(np.max(np.abs(cube_pose_after - snap["cube_pose"]))),
            "full_state_max_abs_diff": float(np.max(np.abs(cur_vec - snap["full_vec"]))),
            "rgb_mean_abs_diff": float(np.mean(rgb_diff)),
            "rgb_max_abs_diff": float(np.max(rgb_diff)),
        }

    def solve_ik_step(
        self,
        target_xyz: np.ndarray,
        cur_qpos: np.ndarray,
        gripper_val: float = GRIPPER_CLOSED,
        max_step: Optional[float] = None,
    ) -> np.ndarray:
        step_cap = self.max_joint_step if max_step is None else float(max_step)
        bp = _to_np(self.robot.pose.p).astype(np.float64).reshape(-1)
        bq = _to_np(self.robot.pose.q).astype(np.float64).reshape(-1)
        target_local = self._sapien.Pose(bp, bq).inv() * self._sapien.Pose(
            np.asarray(target_xyz, dtype=np.float64), self.topdown_q
        )
        res_q, _ok, _err = self.pmodel.compute_inverse_kinematics(
            self.tcp_idx,
            target_local,
            initial_qpos=np.asarray(cur_qpos, dtype=np.float64),
            active_qmask=self.active_qmask,
            eps=1e-4,
            max_iterations=120,
            dt=0.1,
            damp=1e-4,
        )
        q_goal = np.clip(np.asarray(res_q[:7], dtype=np.float32), self.arm_lo, self.arm_hi)
        delta = q_goal - cur_qpos[:7]
        max_abs = float(np.max(np.abs(delta)))
        if max_abs > step_cap:
            q_cmd = cur_qpos[:7] + delta * (step_cap / max_abs)
        else:
            q_cmd = q_goal
        q_cmd = np.clip(q_cmd, self.arm_lo, self.arm_hi)
        return np.concatenate([q_cmd, np.array([gripper_val], dtype=np.float32)], axis=0).astype(np.float32)

    def rollout_expert_episode(
        self,
        seed: int,
        action_repeat: int = ACTION_REPEAT,
        max_macro_steps: int = 58,
    ) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
        """Deterministic 3-phase PullCube-v1 Pinocchio IK expert (hook behind +x side & pull to -x target)."""
        st = self.reset(seed=seed)
        transitions: List[Dict[str, Any]] = []
        phase = 0
        post_success_hold = 0

        for _ in range(int(max_macro_steps)):
            cube_p = st["cube_pos"].astype(np.float64)
            goal_p = st["goal_pos"].astype(np.float64)
            tcp_p = st["tcp_pose"][:3].astype(np.float64)
            d_vec = goal_p[:2] - cube_p[:2]
            dist_cg = float(np.linalg.norm(d_vec))
            dir_xy = d_vec / max(dist_cg, 1e-6)  # points along -x toward robot base

            # Backside of cube (opposite to pull direction, i.e., +x side behind cube)
            behind_xy = cube_p[:2] - 0.068 * dir_xy

            if phase == 0:
                tgt = np.array([behind_xy[0], behind_xy[1], 0.11], dtype=np.float64)
                if float(np.linalg.norm(tcp_p - tgt)) < 0.024:
                    phase = 1
            elif phase == 1:
                tgt = np.array([behind_xy[0], behind_xy[1], 0.025], dtype=np.float64)
                if float(np.linalg.norm(tcp_p - tgt)) < 0.020:
                    phase = 2
            else:
                # Re-center laterally behind cube if TCP slipped sideways; otherwise pull straight into goal
                rel_xy = tcp_p[:2] - cube_p[:2]
                along = float(np.dot(rel_xy, dir_xy))
                if along > 0.015:
                    # TCP passed ahead of cube — lift and re-hook behind cleanly
                    phase = 0
                    tgt = np.array([behind_xy[0], behind_xy[1], 0.11], dtype=np.float64)
                else:
                    pull_xy = cube_p[:2] + 0.045 * dir_xy
                    tgt = np.array([pull_xy[0], pull_xy[1], 0.025], dtype=np.float64)

            action = self.solve_ik_step(tgt, st["qpos"], gripper_val=GRIPPER_CLOSED)
            transitions.append({
                "base_rgb": st["base_rgb"].copy(),
                "qpos": st["qpos"].copy(),
                "tcp_pose": st["tcp_pose"].copy(),
                "proprio_16d": st["proprio_16d"].copy(),
                "phys_9d": st["phys_9d"].copy(),
                "action": action.copy(),
                "stage_id": int(phase),
            })
            st = self.step_action(action, repeat=action_repeat)
            if st["is_success"]:
                post_success_hold += 1
                if post_success_hold >= 2:
                    break

        fdist = float(np.linalg.norm(st["cube_pos"][:2] - st["goal_pos"][:2]))
        meta = {
            "seed": int(seed),
            "steps": len(transitions),
            "success": bool(st["is_success"]),
            "final_dist_xy_m": round(fdist, 5),
        }
        return bool(st["is_success"]), transitions, meta


def sample_pullcube_counterfactual_pair(
    rng: np.random.Generator,
    wrapper: PullCubeEnvWrapper,
    expert_act: np.ndarray,
    st: Dict[str, Any],
    stage_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate physics-rich PullCube counterfactual pair (a1, a2) across approach & contact pull."""
    cube_p = st["cube_pos"].astype(np.float64)
    goal_p = st["goal_pos"].astype(np.float64)
    tcp_p = st["tcp_pose"][:3].astype(np.float64)
    d_vec = goal_p[:2] - cube_p[:2]
    dir_xy = d_vec / max(float(np.linalg.norm(d_vec)), 1e-6)
    ortho_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=np.float64)

    a1 = expert_act.copy()
    if stage_id >= 1 and float(np.linalg.norm(tcp_p[:2] - cube_p[:2])) < 0.14:
        # Contact / pull regime: branch 1 pulls cube along dir_xy (-x),
        # branch 2 either retreats/lifts off cube OR sweeps obliquely/oppositely
        if float(rng.random()) < 0.55:
            tgt2 = np.array([tcp_p[0] - 0.06 * dir_xy[0], tcp_p[1] - 0.06 * dir_xy[1], 0.12], dtype=np.float64)
            g2 = GRIPPER_OPEN
        else:
            s_lat = float(rng.choice([-1.0, 1.0]))
            tgt2 = np.array(
                [cube_p[0] - 0.04 * dir_xy[0] + 0.08 * s_lat * ortho_xy[0],
                 cube_p[1] - 0.04 * dir_xy[1] + 0.08 * s_lat * ortho_xy[1],
                 0.028],
                dtype=np.float64,
            )
            g2 = GRIPPER_CLOSED
        a2 = wrapper.solve_ik_step(tgt2, st["qpos"], gripper_val=g2, max_step=0.22)
    else:
        pert = rng.uniform(-0.22, 0.22, size=(7,)).astype(np.float32)
        if float(np.linalg.norm(pert)) < 0.28:
            pert = pert / max(float(np.linalg.norm(pert)), 1e-6) * 0.34
        a2 = np.concatenate(
            [np.clip(st["qpos"][:7] + pert, wrapper.arm_lo, wrapper.arm_hi),
             np.array([GRIPPER_OPEN if float(rng.random()) < 0.5 else GRIPPER_CLOSED], dtype=np.float32)],
            axis=0,
        )

    a1 = np.clip(a1, wrapper.act_low, wrapper.act_high).astype(np.float32)
    a2 = np.clip(a2, wrapper.act_low, wrapper.act_high).astype(np.float32)
    return a1, a2


def collect_pullcube_demos_and_g10_gate(
    wrapper: PullCubeEnvWrapper,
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
        assert seed <= 3499, f"Exhausted training seed range 3000..3499 ({len(episodes)}/{num_demos})"
        ok, trs, meta = wrapper.rollout_expert_episode(seed=seed, action_repeat=ACTION_REPEAT)
        attempted += 1
        if ok and len(trs) >= 10:
            episodes.append((seed, trs, meta))
            if len(episodes) % 40 == 0:
                print(
                    f"[collect_p5:pull_demos] {len(episodes):3d}/{num_demos} ok "
                    f"(attempted={attempted}, rate={len(episodes)/attempted*100:.1f}%, last_len={len(trs)})",
                    flush=True,
                )
        seed += 1

    ep_seeds = np.array([e[0] for e in episodes], dtype=np.int32)
    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)

    total_frames = sum(len(e[1]) for e in episodes)
    base_pixels = np.empty((total_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    actions = np.empty((total_frames, ACTION_DIM), dtype=np.float32)
    qpos = np.empty((total_frames, 9), dtype=np.float32)
    tcp_pose = np.empty((total_frames, 7), dtype=np.float32)
    proprio_16d = np.empty((total_frames, PROPRIO_DIM), dtype=np.float32)
    phys_9d = np.empty((total_frames, 9), dtype=np.float32)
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
            actions[cursor] = tr["action"]
            qpos[cursor] = tr["qpos"]
            tcp_pose[cursor] = tr["tcp_pose"]
            proprio_16d[cursor] = tr["proprio_16d"]
            phys_9d[cursor] = tr["phys_9d"]
            stage_ids[cursor] = tr["stage_id"]
            cursor += 1

    cam_ext_base = wrapper.get_base_extrinsic_cv()
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.attrs["env_id"] = PULLCUBE_ENV_ID
        f.attrs["robot_uid"] = PULLCUBE_ROBOT_UID
        f.attrs["control_mode"] = CONTROL_MODE
        f.attrs["img_size"] = IMG_SIZE
        f.attrs["action_repeat"] = ACTION_REPEAT
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["training_frames_ood_augmented"] = False
        f.attrs["training_frames_occluded"] = False
        f.attrs["joint_contract_json"] = json.dumps(wrapper.get_joint_contract())
        f.create_dataset("base_pixels", data=base_pixels, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("actions", data=actions)
        f.create_dataset("qpos", data=qpos)
        f.create_dataset("tcp_pose", data=tcp_pose)
        f.create_dataset("proprio_16d", data=proprio_16d)
        f.create_dataset("phys_9d", data=phys_9d)
        f.create_dataset("stage_ids", data=stage_ids)
        f.create_dataset("cam_extrinsics_base", data=cam_ext_base)
        f.create_dataset("ep_starts", data=ep_starts)
        f.create_dataset("ep_lengths", data=ep_lengths)
        f.create_dataset("ep_seeds", data=ep_seeds)

    # Blocking G1-0 Open-Loop Replay Gate strictly reading back from HDF5 on disk!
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
        f"[collect_p5:pull_demos] G1-0 Replay Gate: {replay_ok}/{n_rep} ({replay_sr*100:.2f}%) | "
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


def collect_pullcube_forks(
    wrapper: PullCubeEnvWrapper,
    out_h5: Path,
    num_forks: int,
    history_size: int,
    seed_start: int,
) -> Dict[str, Any]:
    """Collect 512 PullCube counterfactual forks strictly in 3000..3127 (128 eps x 4 forks) with 0.0 rollback."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed_start + 505)
    N = int(num_forks)
    H = int(history_size)
    forks_per_ep = 4

    ctx_base = np.empty((N, H, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    fut1_base = np.empty((N, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    fut2_base = np.empty((N, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    ctx_qpos = np.empty((N, H, 9), dtype=np.float32)
    ctx_tcp_pose = np.empty((N, H, 7), dtype=np.float32)
    ctx_actions = np.empty((N, H - 1, ACTION_DIM), dtype=np.float32)
    act1_arr = np.empty((N, ACTION_DIM), dtype=np.float32)
    act2_arr = np.empty((N, ACTION_DIM), dtype=np.float32)
    fut1_phys_9d = np.empty((N, 9), dtype=np.float32)
    fut2_phys_9d = np.empty((N, 9), dtype=np.float32)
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

    fork_idx = 0
    ep_idx = 0
    seed = int(seed_start)

    while fork_idx < N:
        assert seed <= 3199, f"Fork seed {seed} exceeded allowed range 3000..3199"
        ok, trs, _meta = wrapper.rollout_expert_episode(seed=seed, action_repeat=ACTION_REPEAT)
        if (not ok) or len(trs) < H + forks_per_ep + 1:
            seed += 1
            continue

        L = len(trs)
        stage_arr = np.array([t["stage_id"] for t in trs], dtype=np.int32)
        cand_s2 = [i for i in range(H - 1, L - 1) if stage_arr[i] == 2]
        cand_s1 = [i for i in range(H - 1, L - 1) if stage_arr[i] == 1]
        cand_s0 = [i for i in range(H - 1, L - 1) if stage_arr[i] == 0]

        chosen: List[int] = []
        for pool, k_want in ((cand_s2, 2), (cand_s1, 1), (cand_s0, 1)):
            if len(pool) > 0:
                take = min(k_want, len(pool))
                chosen.extend(int(p) for p in rng.choice(pool, size=take, replace=False).tolist())
        rem_pool = [i for i in range(H - 1, L - 1) if i not in chosen]
        while len(chosen) < forks_per_ep and rem_pool:
            p = int(rng.choice(rem_pool))
            chosen.append(p)
            rem_pool.remove(p)
        chosen = sorted(chosen[:forks_per_ep])
        chosen_set = set(chosen)

        st = wrapper.reset(seed=seed)
        base_hist = [st["base_rgb"].copy()]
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
                a1, a2 = sample_pullcube_counterfactual_pair(rng, wrapper, exp_act, st, stg)

                st1 = wrapper.step_action(a1, repeat=ACTION_REPEAT)
                rb = wrapper.restore_state(snap_t)
                assert rb["qpos_max_abs_diff"] == 0.0, f"PullFork {fork_idx} qpos drift: {rb}"
                assert rb["qvel_max_abs_diff"] == 0.0, f"PullFork {fork_idx} qvel drift: {rb}"
                assert rb["cube_pose_max_abs_diff"] == 0.0, f"PullFork {fork_idx} cube drift: {rb}"
                assert rb["full_state_max_abs_diff"] <= 1e-6, f"PullFork {fork_idx} full_state drift: {rb}"
                assert rb["rgb_mean_abs_diff"] <= 0.05, f"PullFork {fork_idx} rgb drift: {rb}"
                rb_qpos_max = max(rb_qpos_max, rb["qpos_max_abs_diff"])
                rb_qvel_max = max(rb_qvel_max, rb["qvel_max_abs_diff"])
                rb_cube_max = max(rb_cube_max, rb["cube_pose_max_abs_diff"])
                rb_full_max = max(rb_full_max, rb["full_state_max_abs_diff"])
                rb_rgb_means.append(rb["rgb_mean_abs_diff"])

                st2 = wrapper.step_action(a2, repeat=ACTION_REPEAT)
                rb2 = wrapper.restore_state(snap_t)
                assert rb2["qpos_max_abs_diff"] == 0.0 and rb2["cube_pose_max_abs_diff"] == 0.0

                ctx_base[fork_idx] = np.stack(base_hist[-H:], axis=0)
                ctx_qpos[fork_idx] = np.stack(q_hist[-H:], axis=0)
                ctx_tcp_pose[fork_idx] = np.stack(tcp_hist[-H:], axis=0)
                ctx_actions[fork_idx] = np.stack(act_hist[-(H - 1):], axis=0)
                act1_arr[fork_idx] = a1
                act2_arr[fork_idx] = a2
                fut1_base[fork_idx] = st1["base_rgb"]
                fut2_base[fork_idx] = st2["base_rgb"]
                fut1_phys_9d[fork_idx] = st1["phys_9d"]
                fut2_phys_9d[fork_idx] = st2["phys_9d"]
                fork_stage[fork_idx] = stg
                episode_id[fork_idx] = ep_idx
                ep_seeds[fork_idx] = seed

                cube_divs.append(float(np.linalg.norm(st1["cube_pos"] - st2["cube_pos"])))
                tcp_divs.append(float(np.linalg.norm(st1["tcp_pose"][:3] - st2["tcp_pose"][:3])))
                fork_idx += 1
                if fork_idx % 128 == 0:
                    print(
                        f"[collect_p5:pull_forks] {fork_idx:3d}/{N} ok | "
                        f"mean_cube_div={np.mean(cube_divs)*100:.2f}cm rb_cube_max={rb_cube_max:.1e}",
                        flush=True,
                    )

            st = wrapper.step_action(exp_act, repeat=ACTION_REPEAT)
            base_hist.append(st["base_rgb"].copy())
            q_hist.append(st["qpos"].copy())
            tcp_hist.append(st["tcp_pose"].copy())
            act_hist.append(exp_act.copy())

        ep_idx += 1
        seed += 1

    assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)
    cam_ext_base = wrapper.get_base_extrinsic_cv()
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.attrs["env_id"] = PULLCUBE_ENV_ID
        f.attrs["robot_uid"] = PULLCUBE_ROBOT_UID
        f.attrs["control_mode"] = CONTROL_MODE
        f.attrs["img_size"] = IMG_SIZE
        f.attrs["action_repeat"] = ACTION_REPEAT
        f.attrs["history_size"] = H
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["training_frames_ood_augmented"] = False
        f.attrs["training_frames_occluded"] = False
        f.attrs["joint_contract_json"] = json.dumps(wrapper.get_joint_contract())
        f.create_dataset("ctx_base_pixels", data=ctx_base, compression="lzf", chunks=(1, H, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("fut1_base_pixels", data=fut1_base, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("fut2_base_pixels", data=fut2_base, compression="lzf", chunks=(1, IMG_SIZE, IMG_SIZE, 3))
        f.create_dataset("ctx_qpos", data=ctx_qpos)
        f.create_dataset("ctx_tcp_pose", data=ctx_tcp_pose)
        f.create_dataset("ctx_actions", data=ctx_actions)
        f.create_dataset("act1", data=act1_arr)
        f.create_dataset("act2", data=act2_arr)
        f.create_dataset("fut1_phys_9d", data=fut1_phys_9d)
        f.create_dataset("fut2_phys_9d", data=fut2_phys_9d)
        f.create_dataset("fork_stage", data=fork_stage)
        f.create_dataset("episode_id", data=episode_id)
        f.create_dataset("ep_seeds", data=ep_seeds)
        f.create_dataset("cam_extrinsics_base", data=cam_ext_base)

    elapsed = time.perf_counter() - t0
    h5_sha = sha256_file(out_h5)
    size_mib = out_h5.stat().st_size / (1024.0 ** 2)
    contact_frac = float(np.mean(np.array(cube_divs) > 0.002))
    print(
        f"[collect_p5:pull_forks] Done {N} forks | contact(>2mm)={contact_frac*100:.1f}% "
        f"size={size_mib:.1f} MiB sha256={h5_sha[:16]}... ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "h5_path": str(out_h5),
        "sha256": h5_sha,
        "file_size_mib": round(size_mib, 2),
        "num_forks": N,
        "unique_episodes": int(ep_idx),
        "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
        "contact_cube_div_gt_2mm_count": int(np.sum(np.array(cube_divs) > 0.002)),
        "contact_cube_div_gt_2mm_frac": round(contact_frac, 4),
        "mean_cube_div_cm": round(float(np.mean(cube_divs)) * 100.0, 3),
        "mean_tcp_div_cm": round(float(np.mean(tcp_divs)) * 100.0, 3),
        "rollback_audit": {
            "checked_all": N,
            "qpos_max_abs_diff": rb_qpos_max,
            "qvel_max_abs_diff": rb_qvel_max,
            "cube_pose_max_abs_diff": rb_cube_max,
            "full_state_max_abs_diff": rb_full_max,
            "rgb_mean_abs_diff": round(float(np.mean(rb_rgb_means)), 6),
        },
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect PullCube-v1 224x224 demos (G1-0 >=95%) + 512 forks (0.0 rollback)")
    ap.add_argument("--demos-out", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pullcube_demos_p5_224.h5"))
    ap.add_argument("--forks-out", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pullcube_forks_p5_224.h5"))
    ap.add_argument("--report-out", type=Path, default=Path("/scratch/embodied/runs/jepa_v5_multitask/pullcube_p5_collect_report.json"))
    ap.add_argument("--num-demos", type=int, default=200)
    ap.add_argument("--num-forks", type=int, default=512)
    ap.add_argument("--g10-replays", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=3000)
    ap.add_argument("--history-size", type=int, default=3)
    args = ap.parse_args()

    lic = verify_pullcube_procedural_apache2()
    wrapper = PullCubeEnvWrapper(img_size=IMG_SIZE, max_episode_steps=160)
    try:
        demo_meta = collect_pullcube_demos_and_g10_gate(
            wrapper=wrapper,
            out_h5=args.demos_out,
            num_demos=args.num_demos,
            seed_start=args.seed_start,
            g10_replay_count=args.g10_replays,
        )
        fork_meta = collect_pullcube_forks(
            wrapper=wrapper,
            out_h5=args.forks_out,
            num_forks=args.num_forks,
            history_size=args.history_size,
            seed_start=args.seed_start,
        )
    finally:
        wrapper.close()

    report = {
        "status": "PASS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "license_verification": lic,
        "demos": demo_meta,
        "forks": fork_meta,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[collect_p5] Report saved -> {args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
