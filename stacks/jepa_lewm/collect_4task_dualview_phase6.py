#!/usr/bin/env python3
"""Phase 6A-0: HC-6 Verified Dual-View (base + hand, 224x224) 4-Task Dataset & Fork Collector.

Collects homogeneous Dual-View (`panda_wristcam`, `base_camera + hand_camera`, `224x224`,
`pd_joint_pos`, `ACTION_REPEAT=2`, 100% clean unaugmented frames) demos (`200` eps `3000..3199`,
blocking `G1-0` open-loop replay `>= 95%`) and counterfactual forks (`512` pairs `3000..3127`,
exact `rollback == 0.0`) for:
  1. `StackCube-v1` (Apache-2.0 procedural dual-object pick-and-stack: red `cubeA` onto green `cubeB`,
     BOTH physically visible, ZERO `_hidden_objects`!) ->
       `/scratch/embodied/datasets/jepa_ms3_stackcube_demos_p6_224.h5`
       `/scratch/embodied/datasets/jepa_ms3_stackcube_forks_p6_224.h5`
  2. `PushCube-v1` (Dual-View parity) ->
       `/scratch/embodied/datasets/jepa_ms3_pushcube_demos_p6_dv_224.h5`
       `/scratch/embodied/datasets/jepa_ms3_pushcube_forks_p6_dv_224.h5`
  3. `PullCube-v1` (Dual-View parity) ->
       `/scratch/embodied/datasets/jepa_ms3_pullcube_demos_p6_dv_224.h5`
       `/scratch/embodied/datasets/jepa_ms3_pullcube_forks_p6_dv_224.h5`
  (4. `PickCube-v1` directly reuses immutable verified Phase 4 Dual-View HDF5 `jepa_ms3_pickcube_*_p4_224.h5`!)

Strictly enforces:
  - HC-6 commercial-safe procedural task firewall (runtime source audit verifying zero YCB/NC meshes).
  - Zero blind-test seed leakage (`assert_no_blind_seed_leakage` against `8000..8047`).
  - Zero modification to historical Phase 1–5 datasets.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    THIS_DIR,
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_pickcube_phase4 import compute_topdown_grasp_quat  # noqa: E402
from phase4_eval_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_REPEAT,
    CONTROL_MODE,
    IMG_SIZE,
    PROPRIO_DIM,
    ROBOT_UID,
    assert_no_blind_seed_leakage,
    sha256_file,
)

COMMERCIAL_SAFE_PHASE6_TASKS: Tuple[str, ...] = (
    "PushCube-v1",
    "PullCube-v1",
    "PickCube-v1",
    "StackCube-v1",
)
GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0


def assert_commercial_safe_phase6_task(task_id: str) -> None:
    if task_id not in COMMERCIAL_SAFE_PHASE6_TASKS:
        raise ValueError(
            f"HC-6 LICENSE FIREWALL REJECTED task '{task_id}'. "
            f"Allowed commercial-safe procedural tasks: {COMMERCIAL_SAFE_PHASE6_TASKS}"
        )


def verify_stackcube_procedural_apache2() -> Dict[str, Any]:
    """Runtime HC-6 audit of ManiSkill 3 `stack_cube.py`: 100% procedural Apache-2.0, zero hidden cubes."""
    from mani_skill.envs.tasks.tabletop import stack_cube  # noqa: PLC0415

    src = inspect.getsource(stack_cube)
    low = src.lower()
    forbidden_tokens = (
        "ycb", "cc by-nc", "partnet", "objaverse",
        "add_visual_from_file", "add_collision_from_file", "load_glb", "build_actor_ycb",
    )
    forbidden_hits = [tok for tok in forbidden_tokens if tok in low]
    mesh_ext_hits = re.findall(r"""['"][^'"]+\.(?:glb|gltf|obj|stl|dae)['"]""", low)
    forbidden_hits.extend(mesh_ext_hits)
    assert not forbidden_hits, f"HC-6 violation in StackCube-v1 source: {forbidden_hits}"
    uses_procedural = ("build_cube" in src) and ("TableSceneBuilder" in src) and ("cubeA" in src) and ("cubeB" in src)
    assert uses_procedural, "StackCube-v1 did not match expected procedural primitive builders!"
    hidden_hits = [ln.strip() for ln in src.splitlines() if "_hidden_objects" in ln]
    assert not hidden_hits, f"Unexpected _hidden_objects in StackCube-v1: {hidden_hits}"
    return {
        "env_id": "StackCube-v1",
        "source_file": inspect.getfile(stack_cube),
        "license_tier": "commercial_safe",
        "upstream_license": "Apache-2.0 (haosulab/ManiSkill)",
        "procedural_primitives_only": True,
        "cubeA_and_cubeB_physically_visible": True,
        "hidden_objects_lines": hidden_hits,
        "forbidden_asset_hits": forbidden_hits,
    }


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _clone_state(st: Any) -> Any:
    if isinstance(st, dict):
        return {k: _clone_state(v) for k, v in st.items()}
    if torch.is_tensor(st):
        return st.detach().cpu().clone()
    if isinstance(st, np.ndarray):
        return st.copy()
    return st


def _flatten_state(st: Any) -> np.ndarray:
    vecs: List[np.ndarray] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k in sorted(obj.keys()):
                walk(obj[k])
        elif torch.is_tensor(obj):
            vecs.append(obj.detach().cpu().numpy().astype(np.float64).reshape(-1))
        elif isinstance(obj, np.ndarray):
            vecs.append(obj.astype(np.float64).reshape(-1))

    walk(st)
    return np.concatenate(vecs, axis=0)


class DualViewTabletopEnvWrapper:
    """Unified deterministic Dual-View (`panda_wristcam`, `base_camera + hand_camera`, `224x224`) wrapper.

    Supports all 4 commercial-safe procedural ManiSkill 3 tasks:
      - `PushCube-v1`  (`obj`, `goal_region`)
      - `PullCube-v1`  (`obj`, `goal_region`)
      - `PickCube-v1`  (`cube`, `goal_site`)
      - `StackCube-v1` (`cubeA`, `cubeB`)
    """

    def __init__(
        self,
        task_id: str,
        img_size: int = IMG_SIZE,
        max_episode_steps: int = 220,
        max_joint_step: float = 0.14,
    ):
        assert_commercial_safe_phase6_task(task_id)
        import gymnasium as gym  # noqa: PLC0415
        import mani_skill.envs  # noqa: F401, PLC0415
        import sapien  # noqa: PLC0415

        self._sapien = sapien
        self.task_id = task_id
        self.img_size = int(img_size)
        self.max_joint_step = float(max_joint_step)
        self.env = gym.make(
            task_id,
            num_envs=1,
            obs_mode="rgbd",
            control_mode=CONTROL_MODE,
            robot_uids=ROBOT_UID,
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

        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        self.topdown_q = np.asarray(sapien.Pose(mat4).q, dtype=np.float64)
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
        return np.ascontiguousarray(base_rgb[..., :3]).copy(), np.ascontiguousarray(hand_rgb[..., :3]).copy()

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
        base_rgb, hand_rgb = self._extract_images(self.last_obs)
        qpos = _to_np(self.last_obs["agent"]["qpos"]).astype(np.float32).reshape(9)
        qvel = _to_np(self.last_obs["agent"]["qvel"]).astype(np.float32).reshape(9)
        tcp_pose = _to_np(self.last_obs["extra"]["tcp_pose"]).astype(np.float32).reshape(7)

        if self.task_id == "StackCube-v1":
            cube_pos = _to_np(self.u.cubeA.pose.p).astype(np.float32).reshape(3).copy()
            cube_quat = _to_np(self.u.cubeA.pose.q).astype(np.float32).reshape(4).copy()
            goal_pos = _to_np(self.u.cubeB.pose.p).astype(np.float32).reshape(3).copy()
            goal_pos[2] += 0.04  # exact target stacked center of cubeA on cubeB (for offline metric only!)
            is_grasped = bool(_to_np(self.last_info.get("is_cubeA_grasped", False)))
        elif self.task_id == "PickCube-v1":
            cube_pos = _to_np(self.u.cube.pose.p).astype(np.float32).reshape(3).copy()
            cube_quat = _to_np(self.u.cube.pose.q).astype(np.float32).reshape(4).copy()
            goal_pos = _to_np(self.u.goal_site.pose.p).astype(np.float32).reshape(3).copy()
            is_grasped = bool(_to_np(self.last_info.get("is_grasped", False)))
        else:  # PushCube-v1 / PullCube-v1
            cube_pos = _to_np(self.u.obj.pose.p).astype(np.float32).reshape(3).copy()
            cube_quat = _to_np(self.u.obj.pose.q).astype(np.float32).reshape(4).copy()
            goal_pos = _to_np(self.u.goal_region.pose.p).astype(np.float32).reshape(3).copy()
            is_grasped = False

        proprio_16d = np.concatenate([qpos, tcp_pose], axis=0).astype(np.float32)
        phys_9d = np.concatenate([cube_pos, tcp_pose[:3], goal_pos], axis=0).astype(np.float32)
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
            g_k = "is_cubeA_grasped" if self.task_id == "StackCube-v1" else "is_grasped"
            if bool(_to_np(info.get(g_k, False))):
                any_grasped = True
            if bool(_to_np(info.get("success", False))):
                any_success = True
        st = self.read_state()
        st["is_grasped"] = bool(st["is_grasped"] or any_grasped)
        st["is_success"] = bool(st["is_success"] or any_success)
        return st

    def capture_state(self) -> Dict[str, Any]:
        st = self.read_state()
        raw_st = self.u.get_state()
        state_vec = raw_st.detach().cpu().clone() if isinstance(raw_st, torch.Tensor) else np.array(raw_st, copy=True)
        return {
            "state_vec": state_vec,
            "qpos": st["qpos"].copy(),
            "cube_pos": st["cube_pos"].copy(),
        }

    def restore_state(self, snap: Dict[str, Any]) -> Dict[str, float]:
        self.u.set_state(snap["state_vec"])
        self.u.scene.update_render()
        self.last_obs = self.u.get_obs()
        self.last_info = self.u.get_info()
        st = self.read_state()
        raw_after = self.u.get_state()
        f_before = snap["state_vec"].detach().cpu().numpy() if isinstance(snap["state_vec"], torch.Tensor) else np.asarray(snap["state_vec"])
        f_after = raw_after.detach().cpu().numpy() if isinstance(raw_after, torch.Tensor) else np.asarray(raw_after)
        return {
            "qpos_max_abs_diff": float(np.max(np.abs(st["qpos"] - snap["qpos"]))),
            "cube_max_abs_diff": float(np.max(np.abs(st["cube_pos"] - snap["cube_pos"]))),
            "full_state_max_abs_diff": float(np.max(np.abs(f_after - f_before))),
        }

    def solve_ik(self, target_pos: np.ndarray, target_quat: np.ndarray, init_qpos: np.ndarray) -> np.ndarray:
        base_inv = self.robot.pose.sp.inv()
        target_world = self._sapien.Pose(p=np.asarray(target_pos, dtype=np.float64), q=np.asarray(target_quat, dtype=np.float64))
        target_local = base_inv * target_world
        res_q, _ok, _err = self.pmodel.compute_inverse_kinematics(
            self.tcp_idx,
            target_local,
            initial_qpos=np.asarray(init_qpos, dtype=np.float64),
            active_qmask=self.active_qmask,
            eps=1e-4,
            max_iterations=150,
            dt=0.1,
            damp=1e-4,
        )
        return np.clip(np.asarray(res_q[:7], dtype=np.float32), self.arm_lo, self.arm_hi)

    def _step_toward(
        self,
        st: Dict[str, Any],
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        grip_cmd: float,
        max_step: float,
    ) -> np.ndarray:
        q_cur = st["qpos"]
        q_ik = self.solve_ik(target_pos, target_quat, q_cur)
        delta = q_ik - q_cur[:7]
        m = float(np.max(np.abs(delta)))
        if m > max_step:
            delta = delta * (max_step / m)
        act = np.empty((ACTION_DIM,), dtype=np.float32)
        act[:7] = np.clip(q_cur[:7] + delta, self.arm_lo, self.arm_hi)
        act[7] = float(grip_cmd)
        return act

    def rollout_expert_episode(self, seed: int) -> Tuple[bool, List[Dict[str, Any]]]:
        """Deterministic Pinocchio IK expert for StackCube-v1 / PushCube-v1 / PullCube-v1."""
        st = self.reset(seed=seed)
        records: List[Dict[str, Any]] = []

        def _rec_and_step(act: np.ndarray, stage_id: int) -> Dict[str, Any]:
            rec = {
                "base_rgb": st["base_rgb"],
                "hand_rgb": st["hand_rgb"],
                "qpos": st["qpos"],
                "tcp_pose": st["tcp_pose"],
                "proprio_16d": st["proprio_16d"],
                "phys_9d": st["phys_9d"],
                "action": act.astype(np.float32),
                "is_grasped": int(st["is_grasped"]),
                "stage_id": int(stage_id),
            }
            records.append(rec)
            return self.step_action(act, repeat=ACTION_REPEAT)

        if self.task_id == "StackCube-v1":
            cubeA_p = st["cube_pos"].copy()
            cubeA_q = compute_topdown_grasp_quat(st["cube_quat"])
            cubeB_p = _to_np(self.u.cubeB.pose.p).astype(np.float32).reshape(3).copy()
            cubeB_q = compute_topdown_grasp_quat(_to_np(self.u.cubeB.pose.q).astype(np.float32).reshape(4))

            # Stage 0: Approach above cubeA (open)
            p_pre = cubeA_p + np.array([0.0, 0.0, 0.085], dtype=np.float32)
            for _ in range(18):
                act = self._step_toward(st, p_pre, cubeA_q, GRIPPER_OPEN, self.max_joint_step)
                st = _rec_and_step(act, 0)
                if np.linalg.norm(st["tcp_pose"][:3] - p_pre) < 0.015:
                    break
            # Stage 0b: Descend to grasp cubeA (open)
            p_grasp = st["cube_pos"] + np.array([0.0, 0.0, 0.002], dtype=np.float32)
            for _ in range(14):
                p_grasp = st["cube_pos"] + np.array([0.0, 0.0, 0.002], dtype=np.float32)
                act = self._step_toward(st, p_grasp, cubeA_q, GRIPPER_OPEN, 0.11)
                st = _rec_and_step(act, 0)
                if np.linalg.norm(st["tcp_pose"][:3] - p_grasp) < 0.010:
                    break
            # Stage 1: Close gripper on cubeA
            q_hold = st["qpos"][:7].copy()
            for _ in range(6):
                act = np.concatenate([q_hold, [GRIPPER_CLOSED]]).astype(np.float32)
                st = _rec_and_step(act, 1)
                if st["is_grasped"] and (0.5 * (st["qpos"][7] + st["qpos"][8]) < 0.025):
                    break
            # Stage 2: Lift cubeA vertically clear of cubeB
            p_lift = st["cube_pos"] + np.array([0.0, 0.0, 0.115], dtype=np.float32)
            for _ in range(14):
                act = self._step_toward(st, p_lift, cubeB_q, GRIPPER_CLOSED, self.max_joint_step)
                st = _rec_and_step(act, 2)
                if st["cube_pos"][2] > 0.105:
                    break
            # Stage 3: Move directly above cubeB
            cubeB_p = _to_np(self.u.cubeB.pose.p).astype(np.float32).reshape(3).copy()
            p_aboveB = cubeB_p + np.array([0.0, 0.0, 0.105], dtype=np.float32)
            for _ in range(20):
                act = self._step_toward(st, p_aboveB, cubeB_q, GRIPPER_CLOSED, self.max_joint_step)
                st = _rec_and_step(act, 3)
                if np.linalg.norm(st["tcp_pose"][:2] - p_aboveB[:2]) < 0.010 and abs(st["tcp_pose"][2] - p_aboveB[2]) < 0.015:
                    break
            # Stage 4: Descend gently onto top of cubeB (center of cubeA at z = cubeB_z + 0.0405m)
            p_place = cubeB_p + np.array([0.0, 0.0, 0.043], dtype=np.float32)
            for _ in range(14):
                act = self._step_toward(st, p_place, cubeB_q, GRIPPER_CLOSED, 0.09)
                st = _rec_and_step(act, 4)
                if np.linalg.norm(st["tcp_pose"][:3] - p_place) < 0.008:
                    break
            # Stage 5: Open gripper cleanly & retract up so cubeA rests static and ungrasped
            q_rel = st["qpos"][:7].copy()
            for _ in range(4):
                act = np.concatenate([q_rel, [GRIPPER_OPEN]]).astype(np.float32)
                st = _rec_and_step(act, 5)
                if st["is_success"]:
                    return True, records
            p_ret = cubeB_p + np.array([0.0, 0.0, 0.135], dtype=np.float32)
            for _ in range(12):
                act = self._step_toward(st, p_ret, cubeB_q, GRIPPER_OPEN, 0.12)
                st = _rec_and_step(act, 5)
                if st["is_success"]:
                    return True, records
            return bool(st["is_success"]), records

        if self.task_id == "PushCube-v1":
            # Push from behind cube along (goal - cube) with closed gripper
            cube_p = st["cube_pos"].copy()
            goal_p = st["goal_pos"].copy()
            d_xy = goal_p[:2] - cube_p[:2]
            d_n = d_xy / max(float(np.linalg.norm(d_xy)), 1e-5)
            p_above = np.array([cube_p[0] - 0.065 * d_n[0], cube_p[1] - 0.065 * d_n[1], 0.095], dtype=np.float32)
            p_behind = np.array([cube_p[0] - 0.055 * d_n[0], cube_p[1] - 0.055 * d_n[1], 0.025], dtype=np.float32)
            for _ in range(14):
                act = self._step_toward(st, p_above, self.topdown_q, GRIPPER_CLOSED, self.max_joint_step)
                st = _rec_and_step(act, 0)
                if np.linalg.norm(st["tcp_pose"][:3] - p_above) < 0.018:
                    break
            for _ in range(12):
                act = self._step_toward(st, p_behind, self.topdown_q, GRIPPER_CLOSED, self.max_joint_step)
                st = _rec_and_step(act, 0)
                if np.linalg.norm(st["tcp_pose"][:3] - p_behind) < 0.015:
                    break
            for _ in range(36):
                cur_c = st["cube_pos"]
                v_xy = goal_p[:2] - cur_c[:2]
                vn = v_xy / max(float(np.linalg.norm(v_xy)), 1e-5)
                p_push = np.array([goal_p[0] - 0.018 * vn[0], goal_p[1] - 0.018 * vn[1], 0.025], dtype=np.float32)
                act = self._step_toward(st, p_push, self.topdown_q, GRIPPER_CLOSED, 0.13)
                st = _rec_and_step(act, 1)
                if st["is_success"]:
                    return True, records
            return bool(st["is_success"]), records

        if self.task_id == "PullCube-v1":
            # Pull cube toward goal_region with closed gripper placed on far side of cube
            cube_p = st["cube_pos"].copy()
            goal_p = st["goal_pos"].copy()
            d_xy = goal_p[:2] - cube_p[:2]
            d_n = d_xy / max(float(np.linalg.norm(d_xy)), 1e-5)
            p_above = np.array([cube_p[0] - 0.068 * d_n[0], cube_p[1] - 0.068 * d_n[1], 0.095], dtype=np.float32)
            p_behind = np.array([cube_p[0] - 0.056 * d_n[0], cube_p[1] - 0.056 * d_n[1], 0.024], dtype=np.float32)
            for _ in range(14):
                act = self._step_toward(st, p_above, self.topdown_q, GRIPPER_CLOSED, self.max_joint_step)
                st = _rec_and_step(act, 0)
                if np.linalg.norm(st["tcp_pose"][:3] - p_above) < 0.018:
                    break
            for _ in range(12):
                act = self._step_toward(st, p_behind, self.topdown_q, GRIPPER_CLOSED, self.max_joint_step)
                st = _rec_and_step(act, 0)
                if np.linalg.norm(st["tcp_pose"][:3] - p_behind) < 0.015:
                    break
            for _ in range(34):
                cur_c = st["cube_pos"]
                v_xy = goal_p[:2] - cur_c[:2]
                vn = v_xy / max(float(np.linalg.norm(v_xy)), 1e-5)
                p_pull = np.array([goal_p[0] - 0.015 * vn[0], goal_p[1] - 0.015 * vn[1], 0.024], dtype=np.float32)
                act = self._step_toward(st, p_pull, self.topdown_q, GRIPPER_CLOSED, 0.13)
                st = _rec_and_step(act, 1)
                if st["is_success"]:
                    return True, records
            return bool(st["is_success"]), records

        raise ValueError(f"Expert rollout not configured for {self.task_id}")


def collect_task_demos_and_forks(
    task_id: str,
    demos_h5: Path,
    forks_h5: Path,
    num_demos: int = 200,
    num_forks: int = 512,
    g10_check_n: int = 50,
    seed_start: int = 3000,
    skip_if_exists: bool = False,
) -> Dict[str, Any]:
    assert_commercial_safe_phase6_task(task_id)
    if skip_if_exists and demos_h5.is_file() and forks_h5.is_file():
        with h5py.File(demos_h5, "r") as fd, h5py.File(forks_h5, "r") as ff:
            assert_no_blind_seed_leakage(fd["ep_seeds"][:], enforce_train_range=True)
            assert_no_blind_seed_leakage(ff["ep_seeds"][:], enforce_train_range=True)
            assert "base_pixels" in fd and "hand_pixels" in fd
            assert "ctx_base_pixels" in ff and "ctx_hand_pixels" in ff
            return {
                "task_id": task_id,
                "reused_existing": True,
                "num_demos": int(len(fd["ep_starts"])),
                "total_frames": int(len(fd["actions"])),
                "num_forks": int(len(ff["act1"])),
                "demos_h5": str(demos_h5),
                "demos_sha256": sha256_file(demos_h5),
                "forks_h5": str(forks_h5),
                "forks_sha256": sha256_file(forks_h5),
            }

    t0 = time.perf_counter()
    wrapper = DualViewTabletopEnvWrapper(task_id, img_size=IMG_SIZE, max_episode_steps=260)
    try:
        all_base, all_hand, all_qpos, all_tcp, all_prop, all_phys, all_act, all_grasp, all_stage = (
            [], [], [], [], [], [], [], [], []
        )
        ep_starts, ep_lengths, ep_seeds = [], [], []
        attempts = 0
        seed = seed_start
        while len(ep_starts) < num_demos:
            assert seed <= 3499, f"[{task_id}] Exceeded training seed pool 3000..3499 (got {len(ep_starts)}/{num_demos})!"
            ok, recs = wrapper.rollout_expert_episode(seed=seed)
            attempts += 1
            if ok and len(recs) >= 8:
                ep_starts.append(len(all_act))
                ep_lengths.append(len(recs))
                ep_seeds.append(seed)
                for r in recs:
                    all_base.append(r["base_rgb"])
                    all_hand.append(r["hand_rgb"])
                    all_qpos.append(r["qpos"])
                    all_tcp.append(r["tcp_pose"])
                    all_prop.append(r["proprio_16d"])
                    all_phys.append(r["phys_9d"])
                    all_act.append(r["action"])
                    all_grasp.append(r["is_grasped"])
                    all_stage.append(r["stage_id"])
            seed += 1
        assert_no_blind_seed_leakage(ep_seeds, enforce_train_range=True)

        # Blocking G1-0 Open-Loop Replay Gate on first g10_check_n collected demos
        g10_hits = 0
        for i in range(min(g10_check_n, len(ep_starts))):
            s0, L, es = ep_starts[i], ep_lengths[i], ep_seeds[i]
            st = wrapper.reset(seed=es)
            ok_r = False
            for k in range(L):
                st = wrapper.step_action(all_act[s0 + k], repeat=ACTION_REPEAT)
                if st["is_success"]:
                    ok_r = True
                    break
            g10_hits += int(ok_r)
        g10_sr = float(g10_hits) / float(min(g10_check_n, len(ep_starts)))
        print(
            f"[collect_p6:{task_id}] Demos={len(ep_starts)}/{attempts} ({len(ep_starts)/attempts*100:.1f}%) "
            f"frames={len(all_act)} | G1-0 open-loop replay={g10_hits}/{g10_check_n} ({g10_sr*100:.1f}%)",
            flush=True,
        )
        assert g10_sr >= 0.95, f"BLOCKING G1-0 GATE FAILED on {task_id}: {g10_sr*100:.1f}% < 95.0%!"

        demos_h5.parent.mkdir(parents=True, exist_ok=True)
        cam_ext = wrapper.get_base_extrinsic_cv()
        with h5py.File(demos_h5, "w") as f:
            f.create_dataset("base_pixels", data=np.asarray(all_base, dtype=np.uint8))
            f.create_dataset("hand_pixels", data=np.asarray(all_hand, dtype=np.uint8))
            f.create_dataset("qpos", data=np.asarray(all_qpos, dtype=np.float32))
            f.create_dataset("tcp_pose", data=np.asarray(all_tcp, dtype=np.float32))
            f.create_dataset("proprio_16d", data=np.asarray(all_prop, dtype=np.float32))
            f.create_dataset("phys_9d", data=np.asarray(all_phys, dtype=np.float32))
            f.create_dataset("actions", data=np.asarray(all_act, dtype=np.float32))
            f.create_dataset("is_grasped", data=np.asarray(all_grasp, dtype=np.uint8))
            f.create_dataset("stage_ids", data=np.asarray(all_stage, dtype=np.int32))
            f.create_dataset("ep_starts", data=np.asarray(ep_starts, dtype=np.int32))
            f.create_dataset("ep_lengths", data=np.asarray(ep_lengths, dtype=np.int32))
            f.create_dataset("ep_seeds", data=np.asarray(ep_seeds, dtype=np.int32))
            f.create_dataset("cam_extrinsics_base", data=cam_ext)

        # Collect 512 counterfactual forks across first 128 demos (4 forks/ep) with exact 0.0 rollback!
        rng = np.random.default_rng(60000 + abs(hash(task_id)) % 10000)
        n_fork_eps = min(128, len(ep_starts))
        forks_per_ep = max(1, (num_forks + n_fork_eps - 1) // n_fork_eps)
        ctx_b, ctx_h, ctx_q, ctx_t, ctx_a = [], [], [], [], []
        f1_b, f1_h, f2_b, f2_h, a1_l, a2_l, f1_p, f2_p, f_ep, f_sd, f_st = (
            [], [], [], [], [], [], [], [], [], [], []
        )
        max_rb_full = 0.0
        max_rb_cube = 0.0

        for ep_i in range(n_fork_eps):
            if len(a1_l) >= num_forks:
                break
            s0, L, es = ep_starts[ep_i], ep_lengths[ep_i], ep_seeds[ep_i]
            if L < 6:
                continue
            cand_ts = np.linspace(3, L - 2, num=min(forks_per_ep, L - 4), dtype=int).tolist()
            cand_ts = sorted(set(cand_ts))
            # Replay episode once and branch at each cand_t
            st = wrapper.reset(seed=es)
            hist_b = [st["base_rgb"]]
            hist_h = [st["hand_rgb"]]
            hist_q = [st["qpos"]]
            hist_t = [st["tcp_pose"]]
            hist_a: List[np.ndarray] = []

            for t in range(L - 1):
                if t in cand_ts and len(a1_l) < num_forks and len(hist_b) >= 3:
                    snap = wrapper.capture_state()
                    act1 = all_act[s0 + t].copy()
                    # Counterfactual branch 2: distinct arm perturbation + optional gripper flip near grasp
                    act2 = act1.copy()
                    pert = rng.uniform(-0.18, 0.18, size=7).astype(np.float32)
                    if np.linalg.norm(pert) < 0.14:
                        pert = pert * (0.20 / max(float(np.linalg.norm(pert)), 1e-4))
                    act2[:7] = np.clip(act1[:7] + pert, wrapper.arm_lo, wrapper.arm_hi)
                    if task_id == "StackCube-v1" and all_stage[s0 + t] in (1, 2, 4):
                        act2[7] = -act1[7]

                    st1 = wrapper.step_action(act1, repeat=ACTION_REPEAT)
                    rb = wrapper.restore_state(snap)
                    max_rb_full = max(max_rb_full, rb["full_state_max_abs_diff"])
                    max_rb_cube = max(max_rb_cube, rb["cube_max_abs_diff"])
                    assert rb["qpos_max_abs_diff"] == 0.0 and rb["cube_max_abs_diff"] == 0.0 and rb["full_state_max_abs_diff"] <= 1e-6, f"Rollback drift: {rb}"
                    st2 = wrapper.step_action(act2, repeat=ACTION_REPEAT)
                    rb2 = wrapper.restore_state(snap)
                    assert rb2["qpos_max_abs_diff"] == 0.0 and rb2["cube_max_abs_diff"] == 0.0 and rb2["full_state_max_abs_diff"] <= 1e-6, f"Rollback2 drift: {rb2}"

                    ctx_b.append(np.stack(hist_b[-3:], axis=0))
                    ctx_h.append(np.stack(hist_h[-3:], axis=0))
                    ctx_q.append(np.stack(hist_q[-3:], axis=0))
                    ctx_t.append(np.stack(hist_t[-3:], axis=0))
                    ctx_a.append(np.stack(hist_a[-2:], axis=0))
                    f1_b.append(st1["base_rgb"])
                    f1_h.append(st1["hand_rgb"])
                    f2_b.append(st2["base_rgb"])
                    f2_h.append(st2["hand_rgb"])
                    a1_l.append(act1)
                    a2_l.append(act2)
                    f1_p.append(st1["phys_9d"])
                    f2_p.append(st2["phys_9d"])
                    f_ep.append(ep_i)
                    f_sd.append(es)
                    f_st.append(all_stage[s0 + t])

                a_step = all_act[s0 + t]
                st = wrapper.step_action(a_step, repeat=ACTION_REPEAT)
                hist_a.append(a_step)
                hist_b.append(st["base_rgb"])
                hist_h.append(st["hand_rgb"])
                hist_q.append(st["qpos"])
                hist_t.append(st["tcp_pose"])

        assert len(a1_l) == num_forks, f"[{task_id}] Collected {len(a1_l)} forks != {num_forks}"
        assert_no_blind_seed_leakage(f_sd, enforce_train_range=True)
        with h5py.File(forks_h5, "w") as f:
            f.create_dataset("ctx_base_pixels", data=np.asarray(ctx_b, dtype=np.uint8))
            f.create_dataset("ctx_hand_pixels", data=np.asarray(ctx_h, dtype=np.uint8))
            f.create_dataset("ctx_qpos", data=np.asarray(ctx_q, dtype=np.float32))
            f.create_dataset("ctx_tcp_pose", data=np.asarray(ctx_t, dtype=np.float32))
            f.create_dataset("ctx_actions", data=np.asarray(ctx_a, dtype=np.float32))
            f.create_dataset("fut1_base_pixels", data=np.asarray(f1_b, dtype=np.uint8))
            f.create_dataset("fut1_hand_pixels", data=np.asarray(f1_h, dtype=np.uint8))
            f.create_dataset("fut2_base_pixels", data=np.asarray(f2_b, dtype=np.uint8))
            f.create_dataset("fut2_hand_pixels", data=np.asarray(f2_h, dtype=np.uint8))
            f.create_dataset("act1", data=np.asarray(a1_l, dtype=np.float32))
            f.create_dataset("act2", data=np.asarray(a2_l, dtype=np.float32))
            f.create_dataset("fut1_phys_9d", data=np.asarray(f1_p, dtype=np.float32))
            f.create_dataset("fut2_phys_9d", data=np.asarray(f2_p, dtype=np.float32))
            f.create_dataset("episode_id", data=np.asarray(f_ep, dtype=np.int32))
            f.create_dataset("ep_seeds", data=np.asarray(f_sd, dtype=np.int32))
            f.create_dataset("fork_stage", data=np.asarray(f_st, dtype=np.int32))
            f.create_dataset("cam_extrinsics_base", data=cam_ext)

        elapsed = time.perf_counter() - t0
        print(
            f"[collect_p6:{task_id}] Forks={len(a1_l)} max_rb_full={max_rb_full:.1f} max_rb_cube={max_rb_cube:.1f} ({elapsed:.1f}s)",
            flush=True,
        )
        return {
            "task_id": task_id,
            "reused_existing": False,
            "num_demos": int(len(ep_starts)),
            "expert_attempts": int(attempts),
            "expert_success_rate": round(len(ep_starts) / float(attempts), 4),
            "total_frames": int(len(all_act)),
            "mean_ep_len": round(float(np.mean(ep_lengths)), 2),
            "g10_replay_hits": int(g10_hits),
            "g10_replay_total": int(g10_check_n),
            "g10_replay_sr": round(g10_sr, 4),
            "num_forks": int(len(a1_l)),
            "rollback_full_max_abs_diff": float(max_rb_full),
            "rollback_cube_max_abs_diff": float(max_rb_cube),
            "seed_range": [int(min(ep_seeds)), int(max(ep_seeds))],
            "zero_blind_leakage": True,
            "elapsed_s": round(elapsed, 2),
            "demos_h5": str(demos_h5),
            "demos_sha256": sha256_file(demos_h5),
            "forks_h5": str(forks_h5),
            "forks_sha256": sha256_file(forks_h5),
        }
    finally:
        wrapper.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 6A-0: Collect Dual-View 4-Task Demos & Forks")
    ap.add_argument("--ds-dir", type=Path, default=Path("/scratch/embodied/datasets"))
    ap.add_argument("--out-report", type=Path, default=Path("/scratch/embodied/runs/jepa_v6_4task/collect_4task_report.json"))
    ap.add_argument("--num-demos", type=int, default=200)
    ap.add_argument("--num-forks", type=int, default=512)
    ap.add_argument("--skip-if-exists", action="store_true")
    args = ap.parse_args()

    hc6_stack = verify_stackcube_procedural_apache2()
    print(f"[collect_p6] HC-6 StackCube-v1 verified: {json.dumps(hc6_stack)}", flush=True)

    specs = [
        ("StackCube-v1", args.ds_dir / "jepa_ms3_stackcube_demos_p6_224.h5", args.ds_dir / "jepa_ms3_stackcube_forks_p6_224.h5"),
        ("PushCube-v1", args.ds_dir / "jepa_ms3_pushcube_demos_p6_dv_224.h5", args.ds_dir / "jepa_ms3_pushcube_forks_p6_dv_224.h5"),
        ("PullCube-v1", args.ds_dir / "jepa_ms3_pullcube_demos_p6_dv_224.h5", args.ds_dir / "jepa_ms3_pullcube_forks_p6_dv_224.h5"),
    ]
    tasks_rep: Dict[str, Any] = {}
    for tid, dh5, fh5 in specs:
        tasks_rep[tid] = collect_task_demos_and_forks(
            tid, dh5, fh5,
            num_demos=args.num_demos,
            num_forks=args.num_forks,
            skip_if_exists=args.skip_if_exists,
        )

    # Also verify immutable Phase 4 PickCube Dual-View HDF5s
    pick_d = args.ds_dir / "jepa_ms3_pickcube_demos_p4_224.h5"
    pick_f = args.ds_dir / "jepa_ms3_pickcube_forks_p4_224.h5"
    with h5py.File(pick_d, "r") as fd, h5py.File(pick_f, "r") as ff:
        assert_no_blind_seed_leakage(fd["ep_seeds"][:], enforce_train_range=True)
        assert_no_blind_seed_leakage(ff["ep_seeds"][:], enforce_train_range=True)
        assert "base_pixels" in fd and "hand_pixels" in fd
        tasks_rep["PickCube-v1"] = {
            "task_id": "PickCube-v1",
            "reused_existing": True,
            "num_demos": int(len(fd["ep_starts"])),
            "total_frames": int(len(fd["actions"])),
            "num_forks": int(len(ff["act1"])),
            "demos_h5": str(pick_d),
            "demos_sha256": sha256_file(pick_d),
            "forks_h5": str(pick_f),
            "forks_sha256": sha256_file(pick_f),
        }

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "hc6_stackcube_audit": hc6_stack,
        "robot_uid": ROBOT_UID,
        "control_mode": CONTROL_MODE,
        "img_size": IMG_SIZE,
        "action_repeat": ACTION_REPEAT,
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "tasks": tasks_rep,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[collect_p6] ALL 4 DUAL-VIEW TASKS READY -> {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
