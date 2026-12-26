#!/usr/bin/env python3
"""Commercial-safe ManiSkill 3 OOD Visual Perturbation Benchmark Wrapper (HC-6 Compliant).

Applies deterministic per-seed camera lighting/exposure/color-tint/sensor-noise shifts to
ManiSkill 3 `PickCube-v1` (`panda_wristcam`, Apache-2.0/BSD procedural assets) so that:
- Pre-RL SFT on clean limited demonstrations is realistically challenged (non-saturated baseline).
- Stage B Online Simulation RL interacts with disjoint training seeds (never seeing eval seeds).
- Pre-RL and Post-RL evaluations run on the EXACT SAME held-out OOD test seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np

from contract import assert_commercial_safe_task
from g10_expert_replay import _to_np, extract_obs_components


@dataclass
class VisualOODParams:
    brightness: float
    contrast: float
    rgb_tint: Tuple[float, float, float]
    noise_std: float


def sample_ood_params(seed: int, enabled: bool = True) -> VisualOODParams:
    """Deterministically generate per-episode visual domain shift parameters from episode seed."""
    if not enabled:
        return VisualOODParams(brightness=1.0, contrast=1.0, rgb_tint=(1.0, 1.0, 1.0), noise_std=0.0)
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    brightness = float(rng.uniform(0.76, 1.24))
    contrast = float(rng.uniform(0.82, 1.18))
    tint = tuple(float(x) for x in rng.uniform(0.90, 1.10, size=3))
    noise_std = float(rng.uniform(2.5, 6.0))
    return VisualOODParams(brightness=brightness, contrast=contrast, rgb_tint=tint, noise_std=noise_std)


def apply_visual_ood(
    img_uint8: np.ndarray,
    params: VisualOODParams,
    step_rng: np.random.Generator,
) -> np.ndarray:
    """Apply deterministic lighting/tint/contrast + sensor noise shift to uint8 HxWx3 RGB frame."""
    if params.noise_std == 0.0 and params.brightness == 1.0 and params.contrast == 1.0:
        return img_uint8
    x = img_uint8.astype(np.float32)
    # Contrast around mid-gray 127.5, then brightness & per-channel white-balance tint
    x = (x - 127.5) * params.contrast + 127.5
    tint = np.asarray(params.rgb_tint, dtype=np.float32).reshape(1, 1, 3)
    x = x * params.brightness * tint
    if params.noise_std > 0.0:
        x = x + step_rng.normal(0.0, params.noise_std, size=x.shape).astype(np.float32)
    return np.clip(x, 0.0, 255.0).astype(np.uint8)


class OODPickCubeEnv:
    """Thin wrapper around ManiSkill 3 PickCube-v1 enforcing HC-6 + deterministic OOD visual shifts."""

    def __init__(
        self,
        task_id: str = "PickCube-v1",
        robot_uid: str = "panda_wristcam",
        control_mode: str = "pd_joint_pos",
        ood_visual: bool = True,
        image_size: int = 128,
        reward_mode: str = "normalized_dense",
    ):
        self.license_info = assert_commercial_safe_task(task_id)
        self.task_id = task_id
        self.robot_uid = robot_uid
        self.control_mode = control_mode
        self.ood_visual = bool(ood_visual)
        self.env = gym.make(
            task_id,
            robot_uids=robot_uid,
            obs_mode="rgbd",
            control_mode=control_mode,
            render_mode="rgb_array",
            reward_mode=reward_mode,
            sim_backend="cpu",
            sensor_configs=dict(width=image_size, height=image_size),
        )
        self.ood_params = sample_ood_params(0, enabled=False)
        self._step_rng = np.random.default_rng(0)

    def reset(self, seed: int) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
        obs, info = self.env.reset(seed=int(seed))
        self.ood_params = sample_ood_params(int(seed), enabled=self.ood_visual)
        self._step_rng = np.random.default_rng(int(seed) * 7919 + 31)
        state, images = extract_obs_components(obs)
        images = {k: apply_visual_ood(v, self.ood_params, self._step_rng) for k, v in images.items()}
        return state, images, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        obs, rew, _term, _trunc, info = self.env.step(np.asarray(action, dtype=np.float32))
        state, images = extract_obs_components(obs)
        images = {k: apply_visual_ood(v, self.ood_params, self._step_rng) for k, v in images.items()}
        r_val = float(_to_np(rew))
        success = bool(_to_np(info.get("success", False)))
        return state, images, r_val, success, info

    def render_rgb(self) -> np.ndarray:
        ren = _to_np(self.env.render())
        if ren.dtype != np.uint8:
            ren = np.clip(ren, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(ren[..., :3])

    def cube_goal_dist(self) -> float:
        u = self.env.unwrapped
        return float(np.linalg.norm(u.goal_site.pose.sp.p - u.cube.pose.sp.p))

    def close(self) -> None:
        self.env.close()
