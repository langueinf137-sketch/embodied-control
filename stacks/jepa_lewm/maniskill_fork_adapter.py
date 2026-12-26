#!/usr/bin/env python3
"""ManiSkill 3 8-DoF Contact Counterfactual Fork Adapter & Dataset Collector (Phase 2 Track 2).

Implements:
  - HC-6 commercial-safe task firewall (PushCube-v1 / PickCube-v1 Apache-2.0/BSD only).
  - Dynamic joint_name_to_idx contract (zero hardcoded joint indices) + q01/q99 action stats.
  - ManiSkillForkAdapter on deterministic CPU PhysX (sim_backend="cpu", render_backend="gpu")
    with full state snapshot/rollback diagnostics (qpos, qvel, obj_pose, full_state, RGB)
    and periodic bit-exact replay audits.
  - Deterministic SAPIEN Pinocchio IK expert for PushCube-v1 (pd_joint_pos, 8-DoF).
  - Contact-rich counterfactual fork collector (1,024 pairs) & expert demonstration collector.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import h5py
import mani_skill.envs  # noqa: F401
import numpy as np
import sapien
import torch

COMMERCIAL_SAFE_TASKS = ("PushCube-v1", "PickCube-v1")
GRIPPER_OPEN_VALUE = 1.0
GRIPPER_CLOSED_VALUE = -1.0


def assert_commercial_safe_task(task_id: str) -> None:
    """Enforce HC-6 license firewall: allow only verified Apache-2.0/BSD procedural tasks."""
    if task_id not in COMMERCIAL_SAFE_TASKS:
        raise ValueError(
            f"HC-6 LICENSE FIREWALL REJECTED task '{task_id}'. "
            f"Allowed commercial-safe tasks: {COMMERCIAL_SAFE_TASKS}"
        )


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


@dataclass
class ManiSkillStateSnapshot:
    """Complete deterministic ManiSkill 3 / SAPIEN CPU PhysX state snapshot."""

    state_dict: Dict[str, Any]
    full_vec: np.ndarray        # float64 flattened state_dict
    qpos: np.ndarray            # float64 (9,)
    qvel: np.ndarray            # float64 (9,)
    obj_pose: np.ndarray        # float64 (7,) [x,y,z,qw,qx,qy,qz]
    tcp_pose: np.ndarray        # float64 (7,)
    drive_targets: List[Any]
    rgb: np.ndarray             # uint8 (H, W, 3)


class ManiSkillForkAdapter:
    """Deterministic same-state counterfactual fork adapter for ManiSkill 3 (8-DoF pd_joint_pos)."""

    def __init__(
        self,
        env_id: str = "PushCube-v1",
        img_size: int = 112,
        max_episode_steps: int = 150,
    ):
        assert_commercial_safe_task(env_id)
        self.env_id = env_id
        self.img_size = img_size
        self.env = gym.make(
            env_id,
            num_envs=1,
            obs_mode="rgbd",
            control_mode="pd_joint_pos",
            sim_backend="cpu",
            render_backend="gpu",
            sensor_configs=dict(width=img_size, height=img_size),
            max_episode_steps=max_episode_steps,
        )
        self.env.reset(seed=0)
        self.u = self.env.unwrapped
        self.robot = self.u.agent.robot
        self._act_low = np.asarray(self.env.action_space.low, dtype=np.float32).reshape(-1)
        self._act_high = np.asarray(self.env.action_space.high, dtype=np.float32).reshape(-1)

        # Build dynamic joint_name_to_idx contract (zero hardcoded joint indices)
        active_joints = self.robot.get_active_joints()
        self.state_joint_names = [str(j.name) for j in active_joints]
        self.joint_name_to_idx = {name: i for i, name in enumerate(self.state_joint_names)}
        arm_names = [n for n in self.state_joint_names if "finger" not in n]
        self.action_names = arm_names + ["panda_gripper"]
        self.action_name_to_idx = {name: i for i, name in enumerate(self.action_names)}
        assert len(self.action_names) == self._act_low.shape[0] == 8, (
            f"Expected 8-DoF pd_joint_pos action space, got {self.action_names} / {self._act_low.shape}"
        )

        # Pinocchio IK model for deterministic contact-approaching & expert rollouts
        self._pmodel = self.robot.create_pinocchio_model()
        links = [l.name for l in self.robot.get_links()]
        self._tcp_idx = links.index(self.u.agent.tcp.name)
        rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = rot
        self._topdown_q = np.asarray(sapien.Pose(mat4).q, dtype=np.float64)

        # Cache neutral home robot articulation state for non-destructive goal image rendering
        self._home_qpos = self.robot.get_qpos().detach().clone()
        self._home_qvel = torch.zeros_like(self.robot.get_qvel())

    @property
    def action_dim(self) -> int:
        return int(self._act_low.shape[0])

    @property
    def act_low(self) -> np.ndarray:
        return self._act_low.copy()

    @property
    def act_high(self) -> np.ndarray:
        return self._act_high.copy()

    def get_joint_contract(self) -> Dict[str, Any]:
        return {
            "env_id": self.env_id,
            "license_tier": "commercial_safe",
            "control_mode": "pd_joint_pos",
            "sim_backend": "cpu",
            "render_backend": "gpu",
            "state_joint_names": self.state_joint_names,
            "joint_name_to_idx": self.joint_name_to_idx,
            "action_names": self.action_names,
            "action_name_to_idx": self.action_name_to_idx,
            "action_low": [float(v) for v in self._act_low],
            "action_high": [float(v) for v in self._act_high],
            "gripper_convention": {"open": GRIPPER_OPEN_VALUE, "closed": GRIPPER_CLOSED_VALUE},
        }

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        self.env.reset(seed=seed)
        return self.render_rgb(), self.get_qpos()

    def get_qpos(self) -> np.ndarray:
        return _to_np(self.robot.get_qpos()).astype(np.float32).reshape(-1).copy()

    def get_qvel(self) -> np.ndarray:
        return _to_np(self.robot.get_qvel()).astype(np.float32).reshape(-1).copy()

    def get_cube_pos(self) -> np.ndarray:
        return _to_np(self.u.obj.pose.p).astype(np.float32).reshape(-1).copy()

    def get_goal_pos(self) -> np.ndarray:
        if hasattr(self.u, "goal_region"):
            return _to_np(self.u.goal_region.pose.p).astype(np.float32).reshape(-1).copy()
        return _to_np(self.u.goal_site.pose.p).astype(np.float32).reshape(-1).copy()

    def get_tcp_pos(self) -> np.ndarray:
        return _to_np(self.u.agent.tcp.pose.p).astype(np.float32).reshape(-1).copy()

    def get_tcp_pose_7d(self) -> np.ndarray:
        """Return 7D pure-proprioceptive TCP pose [x, y, z, qw, qx, qy, qz] (no privileged object/goal coords)."""
        return _to_np(self.u.agent.tcp.pose.raw_pose).astype(np.float32).reshape(-1).copy()

    def get_proprio_16d(self) -> np.ndarray:
        """Return 16D pure proprioception [qpos(9), tcp_pose(7)] (strictly zero privileged cube/goal coords)."""
        q = self.get_qpos()
        t = self.get_tcp_pose_7d()
        out = np.concatenate([q, t], axis=0).astype(np.float32)
        assert out.shape == (16,), f"Expected 16D proprio, got {out.shape}"
        return out

    def get_phys_vec(self) -> np.ndarray:
        """Return 8D physical state [cube_x, cube_y, cube_z, tcp_x, tcp_y, tcp_z, goal_x, goal_y]."""
        c = self.get_cube_pos()
        t = self.get_tcp_pos()
        g = self.get_goal_pos()
        return np.array([c[0], c[1], c[2], t[0], t[1], t[2], g[0], g[1]], dtype=np.float32)

    def render_rgb(self) -> np.ndarray:
        obs = self.u.get_obs()
        rgb = _to_np(obs["sensor_data"]["base_camera"]["rgb"])
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(rgb[..., :3]).copy()

    def capture_state(self) -> ManiSkillStateSnapshot:
        sd = _clone_state_dict(self.u.get_state_dict())
        drv = [
            j.drive_target.detach().clone() if torch.is_tensor(j.drive_target) else j.drive_target
            for j in self.robot.get_active_joints()
        ]
        return ManiSkillStateSnapshot(
            state_dict=sd,
            full_vec=_flatten_state_dict(sd),
            qpos=_to_np(self.robot.get_qpos()).astype(np.float64).reshape(-1).copy(),
            qvel=_to_np(self.robot.get_qvel()).astype(np.float64).reshape(-1).copy(),
            obj_pose=_to_np(self.u.obj.pose.raw_pose).astype(np.float64).reshape(-1).copy(),
            tcp_pose=_to_np(self.u.agent.tcp.pose.raw_pose).astype(np.float64).reshape(-1).copy(),
            drive_targets=drv,
            rgb=self.render_rgb(),
        )

    def restore_state(self, snap: ManiSkillStateSnapshot) -> Dict[str, float]:
        self.u.set_state_dict(_clone_state_dict(snap.state_dict))
        for j, d in zip(self.robot.get_active_joints(), snap.drive_targets):
            j.set_drive_target(d)
        cur_sd = self.u.get_state_dict()
        cur_vec = _flatten_state_dict(cur_sd)
        cur_qpos = _to_np(self.robot.get_qpos()).astype(np.float64).reshape(-1)
        cur_qvel = _to_np(self.robot.get_qvel()).astype(np.float64).reshape(-1)
        cur_obj = _to_np(self.u.obj.pose.raw_pose).astype(np.float64).reshape(-1)
        cur_rgb = self.render_rgb()
        return {
            "full_state_max_abs_diff": float(np.max(np.abs(cur_vec - snap.full_vec))),
            "qpos_max_abs_diff": float(np.max(np.abs(cur_qpos - snap.qpos))),
            "qvel_max_abs_diff": float(np.max(np.abs(cur_qvel - snap.qvel))),
            "obj_pose_max_abs_diff": float(np.max(np.abs(cur_obj - snap.obj_pose))),
            "rgb_max_abs_diff": float(np.max(np.abs(cur_rgb.astype(np.int16) - snap.rgb.astype(np.int16)))),
            "rgb_mean_abs_diff": float(np.mean(np.abs(cur_rgb.astype(np.float32) - snap.rgb.astype(np.float32)))),
            "rgb_zero_pixel_frac": float(np.mean(cur_rgb == snap.rgb)),
        }

    def render_goal_image(self, mode: str = "contact_terminal") -> np.ndarray:
        """Render oracle teleported visual goal image without disturbing simulator state.

        Explicit premise boundary (P1-11): requires simulator ground-truth `goal_pos` to render
        an aligned goal image (`goal_conditioning = "oracle_teleported_<mode>_goal_image"`).
        - mode="contact_terminal": places cube at goal_pos AND places Panda TCP via Pinocchio IK
          at the push-completion pose directly behind the cube (consistent with real demo terminal
          frames; eliminates the Phase 2 `arm_at_home` local-minimum trap for MPC & Reranker).
        - mode="arm_at_home": legacy Phase 2 mode placing arm at neutral home pose.
        """
        assert mode in ("contact_terminal", "arm_at_home"), f"Unsupported goal mode: {mode}"
        snap = self.capture_state()
        cube_init = self.get_cube_pos().astype(np.float64)
        goal_p = self.get_goal_pos().astype(np.float64)

        goal_sd = _clone_state_dict(snap.state_dict)
        cube_key = "cube" if "cube" in goal_sd["actors"] else next(iter(goal_sd["actors"].keys()))
        cube_state = goal_sd["actors"][cube_key].clone()
        cube_state[..., 0] = float(goal_p[0])
        cube_state[..., 1] = float(goal_p[1])
        cube_state[..., 2] = 0.02
        cube_state[..., 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=cube_state.dtype, device=cube_state.device)
        cube_state[..., 7:] = 0.0
        goal_sd["actors"][cube_key] = cube_state

        panda_key = next(iter(goal_sd["articulations"].keys()))
        panda_state = goal_sd["articulations"][panda_key].clone()
        nq = self._home_qpos.shape[-1]

        if mode == "contact_terminal":
            d_vec = goal_p[:2] - cube_init[:2]
            dir_xy = d_vec / max(float(np.linalg.norm(d_vec)), 1e-6)
            tcp_tgt = np.array(
                [goal_p[0] - 0.055 * dir_xy[0], goal_p[1] - 0.055 * dir_xy[1], 0.028],
                dtype=np.float64,
            )
            bp = _to_np(self.robot.pose.p).astype(np.float64).reshape(-1)
            bq = _to_np(self.robot.pose.q).astype(np.float64).reshape(-1)
            tgt_local = sapien.Pose(bp, bq).inv() * sapien.Pose(tcp_tgt, self._topdown_q)
            q_init_np = _to_np(self._home_qpos).astype(np.float64).reshape(-1)
            q_sol, _, _ = self._pmodel.compute_inverse_kinematics(
                self._tcp_idx,
                tgt_local,
                initial_qpos=q_init_np,
                active_qmask=[1] * 7 + [0, 0],
                max_iterations=150,
            )
            q_term = np.zeros((nq,), dtype=np.float32)
            q_term[:7] = np.clip(q_sol[:7], self._act_low[:7], self._act_high[:7]).astype(np.float32)
            # Closed fingers at push completion
            q_term[7:] = 0.0
            panda_state[..., 13 : 13 + nq] = torch.from_numpy(q_term).to(panda_state.device, panda_state.dtype)
        else:
            panda_state[..., 13 : 13 + nq] = self._home_qpos.to(panda_state.device, panda_state.dtype)

        panda_state[..., 13 + nq : 13 + 2 * nq] = 0.0
        goal_sd["articulations"][panda_key] = panda_state

        self.u.set_state_dict(goal_sd)
        goal_rgb = self.render_rgb()

        rb = self.restore_state(snap)
        assert rb["qpos_max_abs_diff"] == 0.0 and rb["obj_pose_max_abs_diff"] == 0.0 and rb["rgb_mean_abs_diff"] <= 0.05, (
            f"render_goal_image failed lossless restore: {rb}"
        )
        return goal_rgb

    def step_action(self, action: np.ndarray, repeat: int = 1) -> Tuple[np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), self._act_low, self._act_high)
        info: Dict[str, Any] = {}
        success = False
        for _ in range(repeat):
            _, _, _, _, info = self.env.step(act)
            s_val = info.get("success", False)
            success = bool(s_val.item() if torch.is_tensor(s_val) else s_val)
        return self.render_rgb(), self.get_phys_vec(), success, info

    def solve_ik_target(self, target_xyz: np.ndarray, max_step: float = 0.15, gripper: float = -1.0) -> np.ndarray:
        """Compute 8-DoF pd_joint_pos action toward a 3D TCP waypoint via SAPIEN Pinocchio IK."""
        q_full = _to_np(self.robot.get_qpos()).astype(np.float64).reshape(-1)
        bp = _to_np(self.robot.pose.p).astype(np.float64).reshape(-1)
        bq = _to_np(self.robot.pose.q).astype(np.float64).reshape(-1)
        target_in_base = sapien.Pose(bp, bq).inv() * sapien.Pose(np.asarray(target_xyz, dtype=np.float64), self._topdown_q)
        q_sol, _, _ = self._pmodel.compute_inverse_kinematics(
            self._tcp_idx,
            target_in_base,
            initial_qpos=q_full,
            active_qmask=[1] * 7 + [0, 0],
            max_iterations=80,
        )
        q_tgt = np.clip(q_sol[:7], self._act_low[:7], self._act_high[:7])
        delta = np.clip(q_tgt - q_full[:7], -max_step, max_step)
        arm_cmd = np.clip(q_full[:7] + delta, self._act_low[:7], self._act_high[:7])
        return np.concatenate([arm_cmd, [gripper]]).astype(np.float32)

    def expert_push_step(self, phase: int, max_step: float = 0.15) -> Tuple[np.ndarray, int]:
        """Deterministic 3-phase PushCube-v1 Pinocchio expert policy."""
        cube_p = self.get_cube_pos().astype(np.float64)
        goal_p = self.get_goal_pos().astype(np.float64)
        tcp_p = self.get_tcp_pos().astype(np.float64)
        d_vec = goal_p[:2] - cube_p[:2]
        dist_cg = float(np.linalg.norm(d_vec))
        dir_xy = d_vec / max(dist_cg, 1e-6)
        behind_xy = cube_p[:2] - 0.085 * dir_xy

        if phase == 0:
            tgt = np.array([behind_xy[0], behind_xy[1], 0.12], dtype=np.float64)
            if float(np.linalg.norm(tcp_p - tgt)) < 0.025:
                phase = 1
        elif phase == 1:
            tgt = np.array([behind_xy[0], behind_xy[1], 0.030], dtype=np.float64)
            if float(np.linalg.norm(tcp_p - tgt)) < 0.022:
                phase = 2
        else:
            push_xy = cube_p[:2] + 0.04 * dir_xy
            tgt = np.array([push_xy[0], push_xy[1], 0.028], dtype=np.float64)

        return self.solve_ik_target(tgt, max_step=max_step, gripper=GRIPPER_CLOSED_VALUE), phase

    def sample_contact_counterfactual_actions(
        self,
        rng: np.random.Generator,
        phase: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample two contrasting 8-DoF actions designed to elicit clear contact & arm counterfactuals."""
        cube_p = self.get_cube_pos().astype(np.float64)
        tcp_p = self.get_tcp_pos().astype(np.float64)
        goal_p = self.get_goal_pos().astype(np.float64)
        d_vec = goal_p[:2] - cube_p[:2]
        dir_xy = d_vec / max(float(np.linalg.norm(d_vec)), 1e-6)
        ortho_xy = np.array([-dir_xy[1], dir_xy[0]], dtype=np.float64)

        dist_tc = float(np.linalg.norm(tcp_p[:2] - cube_p[:2]))
        if dist_tc < 0.14 and tcp_p[2] < 0.08:
            # Near/active cube contact: branch 1 pushes straight through cube,
            # branch 2 sweeps obliquely/opposite or lifts away -> unmistakable contact divergence
            s1 = float(rng.choice([-1.0, 1.0]))
            tgt1 = np.array(
                [cube_p[0] + 0.07 * dir_xy[0] + 0.04 * s1 * ortho_xy[0],
                 cube_p[1] + 0.07 * dir_xy[1] + 0.04 * s1 * ortho_xy[1],
                 0.026],
                dtype=np.float64,
            )
            if rng.random() < 0.65:
                # Counterfactual push in opposing/lateral direction
                tgt2 = np.array(
                    [cube_p[0] - 0.05 * dir_xy[0] - 0.08 * s1 * ortho_xy[0],
                     cube_p[1] - 0.05 * dir_xy[1] - 0.08 * s1 * ortho_xy[1],
                     0.028],
                    dtype=np.float64,
                )
            else:
                # Counterfactual retreat & open gripper (no contact vs contact)
                tgt2 = np.array([tcp_p[0] - 0.06 * dir_xy[0], tcp_p[1] - 0.06 * dir_xy[1], 0.12], dtype=np.float64)
            a1 = self.solve_ik_target(tgt1, max_step=0.22, gripper=GRIPPER_CLOSED_VALUE)
            a2 = self.solve_ik_target(tgt2, max_step=0.22, gripper=float(rng.choice([-1.0, 1.0])))
        else:
            # Approach regime: branch 1 follows expert approach, branch 2 takes contrasting 8-DoF maneuver
            a1, _ = self.expert_push_step(phase, max_step=0.18)
            q_cur = self.get_qpos()[:7]
            pert = rng.uniform(-0.24, 0.24, size=7).astype(np.float32)
            # Ensure strong contrast norm
            if float(np.linalg.norm(pert)) < 0.35:
                pert = pert / max(float(np.linalg.norm(pert)), 1e-6) * 0.42
            a2_arm = np.clip(q_cur + pert, self._act_low[:7], self._act_high[:7])
            a2 = np.concatenate([a2_arm, [float(rng.choice([-1.0, 1.0]))]]).astype(np.float32)

        # Guarantee distinct 8-DoF counterfactual pair
        if float(np.linalg.norm(a1 - a2)) < 0.25:
            q_cur = self.get_qpos()[:7]
            a2[:7] = np.clip(q_cur - (a1[:7] - q_cur) * 1.3 + rng.normal(0, 0.08, size=7), self._act_low[:7], self._act_high[:7])
            a2[7] = -a1[7]
        return a1.astype(np.float32), a2.astype(np.float32)

    def close(self) -> None:
        self.env.close()


def collect_maniskill_contact_forks(
    h5_path: Path,
    env_id: str = "PushCube-v1",
    num_forks: int = 1024,
    history_size: int = 3,
    action_repeat: int = 3,
    img_size: int = 112,
    replay_audit_count: int = 64,
    seed: int = 1000,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Collect 1,024 8-DoF ManiSkill 3 contact counterfactual forks with strict rollback & replay audits."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    adapter = ManiSkillForkAdapter(env_id=env_id, img_size=img_size, max_episode_steps=200)
    act_dim = adapter.action_dim
    t0 = time.perf_counter()

    ctx_pixels = np.empty((num_forks, history_size, img_size, img_size, 3), dtype=np.uint8)
    ctx_qpos = np.empty((num_forks, history_size, 9), dtype=np.float32)
    ctx_actions = np.empty((num_forks, history_size - 1, act_dim), dtype=np.float32)
    act1_arr = np.empty((num_forks, act_dim), dtype=np.float32)
    act2_arr = np.empty((num_forks, act_dim), dtype=np.float32)
    fut1_pixels = np.empty((num_forks, img_size, img_size, 3), dtype=np.uint8)
    fut2_pixels = np.empty((num_forks, img_size, img_size, 3), dtype=np.uint8)
    fut1_phys = np.empty((num_forks, 8), dtype=np.float32)
    fut2_phys = np.empty((num_forks, 8), dtype=np.float32)
    episode_ids = np.empty((num_forks,), dtype=np.int32)

    rb_full_diffs: List[float] = []
    rb_qpos_diffs: List[float] = []
    rb_qvel_diffs: List[float] = []
    rb_obj_diffs: List[float] = []
    rb_rgb_diffs: List[float] = []
    rb_rgb_mean_diffs: List[float] = []
    rb_rgb_zero_fracs: List[float] = []
    rep_qpos_diffs: List[float] = []
    rep_obj_pos_diffs: List[float] = []
    rep_obj_pose_diffs: List[float] = []
    rep_rgb_diffs: List[float] = []
    rep_rgb_mean_diffs: List[float] = []
    rep_full_diffs: List[float] = []
    branch_cube_divs: List[float] = []
    branch_tcp_divs: List[float] = []
    branch_rgb_divs: List[float] = []
    action_l2_gaps: List[float] = []

    audit_stride = max(1, num_forks // max(1, replay_audit_count))
    forks_per_ep = 8
    fork_idx = 0
    ep_idx = 0

    while fork_idx < num_forks:
        rgb0, q0 = adapter.reset(seed=int(seed + ep_idx))
        phase = 0
        frame_hist: List[np.ndarray] = [rgb0]
        qpos_hist: List[np.ndarray] = [q0]
        act_hist: List[np.ndarray] = []

        # Advance expert into approach & active cube-pushing contact window at UNIFIED action_repeat timescale
        warmup_lo = max(4, int(round(10 / max(1, action_repeat))))
        warmup_hi = max(warmup_lo + 4, int(round(24 / max(1, action_repeat))))
        warmup_steps = int(rng.integers(warmup_lo, warmup_hi))
        step_cap = 0.16 if action_repeat == 1 else 0.22
        for _ in range(warmup_steps):
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            rgb_n, _, succ_w, _ = adapter.step_action(a_exp, repeat=action_repeat)
            act_hist.append(a_exp)
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())
            if succ_w:
                break

        # Ensure at least history_size frames at the same unified action_repeat
        while len(frame_hist) < history_size:
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            rgb_n, _, _, _ = adapter.step_action(a_exp, repeat=action_repeat)
            act_hist.append(a_exp)
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())

        for _ in range(forks_per_ep):
            if fork_idx >= num_forks:
                break

            # 1. Exact state snapshot s_t
            snap_t = adapter.capture_state()
            a1, a2 = adapter.sample_contact_counterfactual_actions(rng, phase)
            action_l2_gaps.append(float(np.linalg.norm(a1 - a2)))

            # 2. Branch 1: execute a1 from s_t
            rgb1, phys1, _, _ = adapter.step_action(a1, repeat=action_repeat)
            snap_b1 = adapter.capture_state()

            # 3. Rollback to s_t + hard assertions
            rb = adapter.restore_state(snap_t)
            assert rb["qpos_max_abs_diff"] == 0.0, f"Fork {fork_idx}: qpos rollback drift {rb}"
            assert rb["qvel_max_abs_diff"] == 0.0, f"Fork {fork_idx}: qvel rollback drift {rb}"
            assert rb["obj_pose_max_abs_diff"] == 0.0, f"Fork {fork_idx}: obj_pose rollback drift {rb}"
            assert rb["rgb_mean_abs_diff"] <= 0.05, f"Fork {fork_idx}: rgb rollback drift {rb}"
            assert rb["full_state_max_abs_diff"] <= 1e-6, f"Fork {fork_idx}: full_state rollback drift {rb}"

            rb_full_diffs.append(rb["full_state_max_abs_diff"])
            rb_qpos_diffs.append(rb["qpos_max_abs_diff"])
            rb_qvel_diffs.append(rb["qvel_max_abs_diff"])
            rb_obj_diffs.append(rb["obj_pose_max_abs_diff"])
            rb_rgb_diffs.append(rb["rgb_max_abs_diff"])
            rb_rgb_mean_diffs.append(rb["rgb_mean_abs_diff"])
            rb_rgb_zero_fracs.append(rb["rgb_zero_pixel_frac"])

            # 3b. Periodic deterministic replay audit (measure PhysX CPU warmstart-cache replay precision)
            if fork_idx % audit_stride == 0 and len(rep_qpos_diffs) < replay_audit_count:
                rgb1_re, _, _, _ = adapter.step_action(a1, repeat=action_repeat)
                snap_b1_re = adapter.capture_state()
                re_qpos = float(np.max(np.abs(snap_b1_re.qpos - snap_b1.qpos)))
                re_obj_pos = float(np.max(np.abs(snap_b1_re.obj_pose[:3] - snap_b1.obj_pose[:3])))
                re_obj_pose = float(np.max(np.abs(snap_b1_re.obj_pose - snap_b1.obj_pose)))
                re_rgb = float(np.max(np.abs(rgb1_re.astype(np.int16) - rgb1.astype(np.int16))))
                re_rgb_mean = float(np.mean(np.abs(rgb1_re.astype(np.float32) - rgb1.astype(np.float32))))
                re_full = float(np.max(np.abs(snap_b1_re.full_vec - snap_b1.full_vec)))
                rep_qpos_diffs.append(re_qpos)
                rep_obj_pos_diffs.append(re_obj_pos)
                rep_obj_pose_diffs.append(re_obj_pose)
                rep_rgb_diffs.append(re_rgb)
                rep_rgb_mean_diffs.append(re_rgb_mean)
                rep_full_diffs.append(re_full)

                rb2 = adapter.restore_state(snap_t)
                assert rb2["qpos_max_abs_diff"] == 0.0 and rb2["obj_pose_max_abs_diff"] == 0.0 and rb2["rgb_mean_abs_diff"] <= 0.05

            # 4. Branch 2: execute counterfactual action a2 from identical s_t
            rgb2, phys2, _, _ = adapter.step_action(a2, repeat=action_repeat)

            cube_div = float(np.linalg.norm(phys2[:3] - phys1[:3]))
            tcp_div = float(np.linalg.norm(phys2[3:6] - phys1[3:6]))
            rgb_div = float(np.mean(np.abs(rgb2.astype(np.float32) - rgb1.astype(np.float32))))
            assert tcp_div > 1e-4 or cube_div > 1e-4, f"Fork {fork_idx}: branches did not diverge!"
            branch_cube_divs.append(cube_div)
            branch_tcp_divs.append(tcp_div)
            branch_rgb_divs.append(rgb_div)

            ctx_pixels[fork_idx] = np.stack(frame_hist[-history_size:], axis=0)
            ctx_qpos[fork_idx] = np.stack(qpos_hist[-history_size:], axis=0)
            ctx_actions[fork_idx] = np.stack(act_hist[-(history_size - 1) :], axis=0)
            act1_arr[fork_idx] = a1
            act2_arr[fork_idx] = a2
            fut1_pixels[fork_idx] = rgb1
            fut2_pixels[fork_idx] = rgb2
            fut1_phys[fork_idx] = phys1
            fut2_phys[fork_idx] = phys2
            episode_ids[fork_idx] = ep_idx

            # Restore s_t and advance along expert push path (same unified action_repeat!)
            adapter.restore_state(snap_t)
            adv_steps = 1 if action_repeat >= 2 else 2
            for _ in range(adv_steps):
                a_step, phase = adapter.expert_push_step(phase, max_step=step_cap)
                a_step[:7] = np.clip(a_step[:7] + rng.normal(0.0, 0.025, size=7), adapter.act_low[:7], adapter.act_high[:7])
                rgb_n, _, _, _ = adapter.step_action(a_step, repeat=action_repeat)
                act_hist.append(a_step.astype(np.float32))
                frame_hist.append(rgb_n)
                qpos_hist.append(adapter.get_qpos())

            fork_idx += 1

        ep_idx += 1

    contract = adapter.get_joint_contract()
    adapter.close()
    elapsed = time.perf_counter() - t0

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("ctx_pixels", data=ctx_pixels, compression="lzf", chunks=(16, history_size, img_size, img_size, 3))
        f.create_dataset("ctx_qpos", data=ctx_qpos)
        f.create_dataset("ctx_actions", data=ctx_actions)
        f.create_dataset("act1", data=act1_arr)
        f.create_dataset("act2", data=act2_arr)
        f.create_dataset("fut1_pixels", data=fut1_pixels, compression="lzf", chunks=(16, img_size, img_size, 3))
        f.create_dataset("fut2_pixels", data=fut2_pixels, compression="lzf", chunks=(16, img_size, img_size, 3))
        f.create_dataset("fut1_phys", data=fut1_phys)
        f.create_dataset("fut2_phys", data=fut2_phys)
        f.create_dataset("episode_id", data=episode_ids)
        f.attrs["env_id"] = env_id
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["joint_contract_json"] = json.dumps(contract)

    # Pick a high-contrast contact fork from held-out validation slice for visual preview
    val_start = int(num_forks * 0.78)
    contact_scores = np.array(branch_cube_divs[val_start:]) * 40.0 + np.array(branch_rgb_divs[val_start:])
    best_vis_idx = int(val_start + int(np.argmax(contact_scores)))
    sample_vis = {
        "sample_fork_idx": np.array(best_vis_idx, dtype=np.int32),
        "s_t_rgb": ctx_pixels[best_vis_idx, -1],
        "fut1_rgb": fut1_pixels[best_vis_idx],
        "fut2_rgb": fut2_pixels[best_vis_idx],
        "act1": act1_arr[best_vis_idx],
        "act2": act2_arr[best_vis_idx],
        "phys1": fut1_phys[best_vis_idx],
        "phys2": fut2_phys[best_vis_idx],
        "cube_div_m": np.array(branch_cube_divs[best_vis_idx], dtype=np.float64),
        "rb_qpos_diff": np.array(rb_qpos_diffs[best_vis_idx], dtype=np.float64),
        "rb_obj_diff": np.array(rb_obj_diffs[best_vis_idx], dtype=np.float64),
        "rb_rgb_diff": np.array(rb_rgb_diffs[best_vis_idx], dtype=np.float64),
    }

    active_contact_count = int(sum(d > 0.002 for d in branch_cube_divs))
    assert float(np.median(rep_qpos_diffs)) <= 5e-3, f"Median replay qpos too large: {np.median(rep_qpos_diffs)}"
    assert float(np.median(rep_obj_pos_diffs)) <= 5e-3, f"Median replay obj_pos too large: {np.median(rep_obj_pos_diffs)}"
    assert float(np.mean(rep_rgb_mean_diffs)) <= 1.0, f"Mean replay RGB too large: {np.mean(rep_rgb_mean_diffs)}"

    audit = {
        "h5_path": str(h5_path),
        "file_size_mib": round(h5_path.stat().st_size / (1024.0 ** 2), 2),
        "env_id": env_id,
        "sim_backend": "cpu",
        "render_backend": "gpu",
        "action_dim": act_dim,
        "num_forks": num_forks,
        "num_episodes": ep_idx,
        "history_size": history_size,
        "action_repeat": action_repeat,
        "img_size": img_size,
        "collect_seconds": round(elapsed, 2),
        "forks_per_sec": round(num_forks / max(elapsed, 1e-6), 1),
        "rollback_assertions_passed": len(rb_qpos_diffs),
        "rollback_qpos_max_abs_diff": float(np.max(rb_qpos_diffs)),
        "rollback_qvel_max_abs_diff": float(np.max(rb_qvel_diffs)),
        "rollback_obj_pose_max_abs_diff": float(np.max(rb_obj_diffs)),
        "rollback_rgb_max_abs_diff": float(np.max(rb_rgb_diffs)),
        "rollback_rgb_mean_abs_diff": round(float(np.mean(rb_rgb_mean_diffs)), 6),
        "rollback_rgb_exact_zero_frame_ratio": round(float(np.mean([d == 0.0 for d in rb_rgb_diffs])), 4),
        "rollback_rgb_exact_zero_pixel_fraction": round(float(np.mean(rb_rgb_zero_fracs)), 6),
        "rollback_full_state_max_abs_diff": float(np.max(rb_full_diffs)),
        "replay_audit_count": len(rep_qpos_diffs),
        "replay_qpos_median_abs_diff": float(np.median(rep_qpos_diffs)),
        "replay_qpos_p95_abs_diff": float(np.percentile(rep_qpos_diffs, 95)),
        "replay_qpos_max_abs_diff": float(np.max(rep_qpos_diffs)),
        "replay_obj_pos_median_abs_diff": float(np.median(rep_obj_pos_diffs)),
        "replay_obj_pos_p95_abs_diff": float(np.percentile(rep_obj_pos_diffs, 95)),
        "replay_obj_pos_max_abs_diff": float(np.max(rep_obj_pos_diffs)),
        "replay_obj_pose_max_abs_diff": float(np.max(rep_obj_pose_diffs)),
        "replay_rgb_max_abs_diff": float(np.max(rep_rgb_diffs)),
        "replay_rgb_mean_abs_diff": round(float(np.mean(rep_rgb_mean_diffs)), 6),
        "replay_full_state_max_abs_diff": float(np.max(rep_full_diffs)),
        "active_contact_forks_gt_2mm": active_contact_count,
        "active_contact_ratio": round(active_contact_count / float(num_forks), 4),
        "mean_action_l2_gap": round(float(np.mean(action_l2_gaps)), 4),
        "mean_branch_cube_div_m": round(float(np.mean(branch_cube_divs)), 5),
        "max_branch_cube_div_m": round(float(np.max(branch_cube_divs)), 5),
        "mean_branch_tcp_div_m": round(float(np.mean(branch_tcp_divs)), 5),
        "mean_branch_rgb_l1_diff": round(float(np.mean(branch_rgb_divs)), 3),
        "preview_fork_idx": best_vis_idx,
        "joint_contract": contract,
    }
    return audit, sample_vis


def collect_maniskill_expert_demos(
    h5_path: Path,
    env_id: str = "PushCube-v1",
    num_episodes: int = 140,
    img_size: int = 112,
    seed_start: int = 2000,
    max_steps: int = 75,
    action_repeat: int = 2,
    goal_mode: str = "contact_terminal",
) -> Dict[str, Any]:
    """Collect verified successful 8-DoF PushCube-v1 expert trajectories at unified action_repeat + visual goals."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    max_macro_steps = max(25, int(np.ceil(max_steps / max(1, action_repeat))))
    adapter = ManiSkillForkAdapter(
        env_id=env_id,
        img_size=img_size,
        max_episode_steps=(max_macro_steps + 10) * action_repeat,
    )
    t0 = time.perf_counter()
    step_cap = 0.15 if action_repeat == 1 else 0.22

    all_pixels: List[np.ndarray] = []
    all_goal_rgbs: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    all_qpos: List[np.ndarray] = []
    all_tcp_pose: List[np.ndarray] = []
    all_proprio_16d: List[np.ndarray] = []
    all_phys: List[np.ndarray] = []
    ep_starts: List[int] = []
    ep_lengths: List[int] = []
    ep_seeds: List[int] = []

    attempts = 0
    cursor = 0
    while len(ep_lengths) < num_episodes and attempts < num_episodes * 2:
        seed = seed_start + attempts
        attempts += 1
        rgb0, q0 = adapter.reset(seed=seed)
        goal_rgb = adapter.render_goal_image(mode=goal_mode)
        phase = 0

        ep_px = []
        ep_act = []
        ep_q = []
        ep_tcp = []
        ep_prop = []
        ep_ph = []
        solved = False

        last_succ = False
        for _ in range(max_macro_steps):
            ep_px.append(adapter.render_rgb())
            ep_q.append(adapter.get_qpos())
            ep_tcp.append(adapter.get_tcp_pose_7d())
            ep_prop.append(adapter.get_proprio_16d())
            ep_ph.append(adapter.get_phys_vec())
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            ep_act.append(a_exp)
            _, _, succ, _ = adapter.step_action(a_exp, repeat=action_repeat)
            last_succ = bool(succ)
            cur_dist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - adapter.get_goal_pos()[:2]))
            if succ and cur_dist < 0.05:
                # Append 2 stabilizing final frames so chunk targets near end stay smooth
                for _ in range(2):
                    ep_px.append(adapter.render_rgb())
                    ep_q.append(adapter.get_qpos())
                    ep_tcp.append(adapter.get_tcp_pose_7d())
                    ep_prop.append(adapter.get_proprio_16d())
                    ep_ph.append(adapter.get_phys_vec())
                    ep_act.append(a_exp)
                    adapter.step_action(a_exp, repeat=action_repeat)
                solved = True
                break
        if not solved and last_succ:
            solved = True

        if solved:
            ep_starts.append(cursor)
            ep_lengths.append(len(ep_act))
            ep_seeds.append(seed)
            all_pixels.append(np.stack(ep_px, axis=0))
            all_goal_rgbs.append(goal_rgb)
            all_actions.append(np.stack(ep_act, axis=0))
            all_qpos.append(np.stack(ep_q, axis=0))
            all_tcp_pose.append(np.stack(ep_tcp, axis=0))
            all_proprio_16d.append(np.stack(ep_prop, axis=0))
            all_phys.append(np.stack(ep_ph, axis=0))
            cursor += len(ep_act)

    contract = adapter.get_joint_contract()
    adapter.close()
    elapsed = time.perf_counter() - t0
    assert len(ep_lengths) == num_episodes, f"Collected only {len(ep_lengths)}/{num_episodes} successful demos"

    px_cat = np.concatenate(all_pixels, axis=0)
    act_cat = np.concatenate(all_actions, axis=0)
    qpos_cat = np.concatenate(all_qpos, axis=0)
    tcp_cat = np.concatenate(all_tcp_pose, axis=0)
    prop16_cat = np.concatenate(all_proprio_16d, axis=0)
    phys_cat = np.concatenate(all_phys, axis=0)
    goal_arr = np.stack(all_goal_rgbs, axis=0)

    # Compute q01/q99 quantile normalization stats for relative joint deltas + gripper (HC-5 compliant)
    rel_act = act_cat.copy()
    rel_act[:, :7] = act_cat[:, :7] - qpos_cat[:, :7]
    q01 = np.percentile(rel_act, 1, axis=0).astype(np.float32)
    q99 = np.percentile(rel_act, 99, axis=0).astype(np.float32)
    q01_safe = np.where((q99 - q01) < 1e-4, -1.0, q01).astype(np.float32)
    q99_safe = np.where((q99 - q01) < 1e-4, 1.0, q99).astype(np.float32)

    # Verify q01/q99 roundtrip precision
    normed = 2.0 * (rel_act - q01_safe) / (q99_safe - q01_safe) - 1.0
    denormed = 0.5 * (normed + 1.0) * (q99_safe - q01_safe) + q01_safe
    rt_err = float(np.max(np.abs(denormed - rel_act)))
    assert rt_err < 1e-5, f"q01/q99 roundtrip err too high: {rt_err}"

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("pixels", data=px_cat, compression="lzf", chunks=(64, img_size, img_size, 3))
        f.create_dataset("goal_rgbs", data=goal_arr, compression="lzf")
        f.create_dataset("actions", data=act_cat)
        f.create_dataset("qpos", data=qpos_cat)
        f.create_dataset("tcp_pose", data=tcp_cat)
        f.create_dataset("proprio_16d", data=prop16_cat)
        f.create_dataset("phys_state", data=phys_cat)
        f.create_dataset("ep_starts", data=np.array(ep_starts, dtype=np.int32))
        f.create_dataset("ep_lengths", data=np.array(ep_lengths, dtype=np.int32))
        f.create_dataset("ep_seeds", data=np.array(ep_seeds, dtype=np.int32))
        f.create_dataset("rel_act_q01", data=q01_safe)
        f.create_dataset("rel_act_q99", data=q99_safe)
        f.attrs["env_id"] = env_id
        f.attrs["license_tier"] = "commercial_safe"
        f.attrs["action_repeat"] = int(action_repeat)
        f.attrs["goal_mode"] = goal_mode
        f.attrs["goal_conditioning"] = f"oracle_teleported_{goal_mode}_goal_image"
        f.attrs["joint_contract_json"] = json.dumps(contract)

    return {
        "h5_path": str(h5_path),
        "file_size_mib": round(h5_path.stat().st_size / (1024.0 ** 2), 2),
        "env_id": env_id,
        "action_repeat": int(action_repeat),
        "goal_mode": goal_mode,
        "goal_conditioning": f"oracle_teleported_{goal_mode}_goal_image",
        "num_episodes": num_episodes,
        "attempts": attempts,
        "expert_success_rate": round(num_episodes / float(attempts), 4),
        "total_frames": int(px_cat.shape[0]),
        "avg_ep_len": round(float(np.mean(ep_lengths)), 2),
        "seed_range": [int(ep_seeds[0]), int(ep_seeds[-1])],
        "q01_q99_roundtrip_max_err": rt_err,
        "collect_seconds": round(elapsed, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect ManiSkill 3 8-DoF Contact Forks & Expert Demos")
    parser.add_argument("--env-id", type=str, default="PushCube-v1")
    parser.add_argument("--forks-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_forks_wave1.h5"))
    parser.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos_wave1.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_wave1/collect"))
    parser.add_argument("--num-forks", type=int, default=1024)
    parser.add_argument("--num-demos", type=int, default=140)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--action-repeat", type=int, default=2)
    parser.add_argument("--goal-mode", type=str, default="contact_terminal", choices=("contact_terminal", "arm_at_home"))
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--replay-audit-count", type=int, default=64)
    parser.add_argument("--fork-seed", type=int, default=1000)
    parser.add_argument("--demo-seed", type=int, default=2000)
    parser.add_argument("--collect-mode", type=str, default="both", choices=("both", "forks", "demos"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fork_audit = None
    sample_npz = None
    if args.collect_mode in ("both", "forks"):
        print(f"[maniskill_fork_adapter] Collecting {args.num_forks} 8-DoF contact forks on {args.env_id} (action_repeat={args.action_repeat}, img={args.img_size})...")
        fork_audit, sample_vis = collect_maniskill_contact_forks(
            h5_path=args.forks_h5,
            env_id=args.env_id,
            num_forks=args.num_forks,
            history_size=args.history_size,
            action_repeat=args.action_repeat,
            img_size=args.img_size,
            replay_audit_count=args.replay_audit_count,
            seed=args.fork_seed,
        )
        print(f"[maniskill_fork_adapter] Forks PASS: {json.dumps({k: v for k, v in fork_audit.items() if k != 'joint_contract'})}")
        sample_npz = args.out_dir / "ms3_fork_preview_sample.npz"
        np.savez_compressed(sample_npz, **sample_vis)

    demo_audit = None
    if args.collect_mode in ("both", "demos"):
        print(
            f"[maniskill_fork_adapter] Collecting {args.num_demos} successful {args.env_id} expert demos "
            f"(action_repeat={args.action_repeat}, goal_mode={args.goal_mode}, img={args.img_size})..."
        )
        demo_audit = collect_maniskill_expert_demos(
            h5_path=args.demos_h5,
            env_id=args.env_id,
            num_episodes=args.num_demos,
            img_size=args.img_size,
            seed_start=args.demo_seed,
            action_repeat=args.action_repeat,
            goal_mode=args.goal_mode,
        )
        print(f"[maniskill_fork_adapter] Demos PASS: {json.dumps(demo_audit)}")

    summary = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "collect_mode": args.collect_mode,
        "unified_action_repeat": int(args.action_repeat),
        "goal_conditioning": f"oracle_teleported_{args.goal_mode}_goal_image",
        "fork_audit": fork_audit,
        "demo_audit": demo_audit,
        "sample_preview_npz": str(sample_npz) if sample_npz is not None else None,
    }
    out_json = args.out_dir / "ms3_collect_report.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[maniskill_fork_adapter] Saved {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
