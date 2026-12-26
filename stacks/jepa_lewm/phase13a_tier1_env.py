#!/usr/bin/env python3
"""Phase 13A Tier-1 Frontier Benchmark Contract: LIBERO-Plus 7-Axis OOD + Noisy Wrist F/T.

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
Aligns desktop evaluation with 2026 Tier-1 standards (`verification_env_frontier_alignment.md`):
  - Full 7 OOD axes:
      1. `bg_3d_texture`      : Real 3D SAPIEN PBR background materials
      2. `lighting_shift`     : Ambient/directional lighting intensity & tint shift
      3. `language_ood`       : Disjoint unseen paraphrased & conflict instructions
      4. `sensor_occlusion`   : Patch occlusion / Gaussian sensor noise
      5. `camera_extrinsic`   : `base_camera` ±3 cm / ±4° pose perturbation (DEADLY axis!)
      6. `init_qpos_shift`    : Robot initial joint perturbation ±0.05 rad (DEADLY axis!)
      7. `distractor_3d`      : Real 3D physical distractor block near/blocking target
  - Guardrail #3: Strict non-privileged observation allowlist (`assert_non_privileged_obs`).
    S2/S1 NEVER receive perturbed ground-truth camera extrinsics or 3D `obj.pose.p`!
  - Physical noisy wrist F/T sensor model: zero-drift bias + Gaussian noise + 1st-order LPF.
  - Explicit metadata noting `panda_wristcam` vs official `panda / 20 Hz` anchor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

OOD_AXES_7_13A: Tuple[str, ...] = (
    "bg_3d_texture",
    "lighting_shift",
    "language_ood",
    "sensor_occlusion",
    "camera_extrinsic",
    "init_qpos_shift",
    "distractor_3d",
)

# Strict allowlist of observation keys allowed inside S2 VLM & S1 policy loops.
NON_PRIVILEGED_OBS_ALLOWLIST: Tuple[str, ...] = (
    "base_rgb",
    "wrist_rgb",
    "proprio",
    "wrench_7d_noisy",
    "instruction",
    "nominal_camera_meta",
)

FORBIDDEN_PRIVILEGED_KEY_SUBSTRINGS: Tuple[str, ...] = (
    "obj_pose",
    "goal_pos",
    "true_extrinsic",
    "perturbed_cam",
    "gt_depth",
    "distractor_pose",
    "peg_pose",
    "box_pose",
)

ENV_CONTRACT_NOTE_13A: Dict[str, Any] = {
    "current_robot": "panda_wristcam",
    "official_ms3_anchor_robot": "panda",
    "current_control_mode": "pd_joint_pos",
    "official_ms3_anchor_mode": "pd_ee_delta_pose",
    "current_macro_hz": 10.0,
    "official_ms3_anchor_hz": 20.0,
    "comparable_directly_to_libero_leaderboard": False,
}

# Disjoint truthful instructions for Axes 1-6 (NO distractor cube present!)
STACK_EVAL_INSTRUCTIONS: Tuple[str, ...] = (
    "Stack the red cube onto the green cube.",
    "Pick up the red block and place it squarely on top of the green block.",
    "Lift the red cube and gently stack it onto the green target cube.",
    "Complete the vertical stack by placing the red cube on the green cube.",
)

# Disjoint paraphrased instruction bank for Axis 7 (`distractor_3d` — real dynamic yellow cube present!)
MULTISTAGE_EVAL_INSTRUCTIONS: Tuple[str, ...] = (
    "Clear the blocking distractor cube aside, then stack the red cube onto the green cube.",
    "Move the obstructing object out of the path before placing the red block on top of the green block.",
    "First push away the yellow distractor, next pick up the red cube and stack it on the green one.",
    "Ensure the workspace is clear by shifting the nuisance block, then complete the cube stack.",
)


@dataclass(frozen=True)
class AxisPerturbationSpec:
    axis: str
    seed: int
    cam_pos_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cam_rot_offset_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    qpos_offset_rad: float = 0.0
    lighting_scale: float = 1.0
    occlusion_frac: float = 0.0
    sensor_noise_std: float = 0.0
    spawn_distractor: bool = False
    distractor_offset_xy: Tuple[float, float] = (0.0, 0.0)
    obj_mass_scale: float = 1.0
    obj_friction: float = 0.70


def sample_axis_perturbation(axis: str, ep_seed: int) -> AxisPerturbationSpec:
    """Deterministic seed-locked perturbation matching LIBERO-Plus severity bands."""
    if axis not in OOD_AXES_7_13A:
        raise ValueError(f"Unknown OOD axis: {axis}. Expected one of {OOD_AXES_7_13A}")
    rng = np.random.default_rng(int(ep_seed) * 31 + OOD_AXES_7_13A.index(axis) * 997)
    mass_s = float(rng.uniform(0.85, 1.15))
    fric = float(rng.uniform(0.40, 1.00))

    if axis == "camera_extrinsic":
        dx, dy, dz = (float(rng.uniform(-0.03, 0.03)) for _ in range(3))
        rx, ry, rz = (float(rng.uniform(-4.0, 4.0)) for _ in range(3))
        return AxisPerturbationSpec(
            axis, ep_seed, cam_pos_offset_m=(round(dx, 5), round(dy, 5), round(dz, 5)),
            cam_rot_offset_deg=(round(rx, 3), round(ry, 3), round(rz, 3)),
            obj_mass_scale=round(mass_s, 4), obj_friction=round(fric, 4),
        )
    if axis == "init_qpos_shift":
        dq = float(rng.uniform(-0.05, 0.05))
        return AxisPerturbationSpec(
            axis, ep_seed, qpos_offset_rad=round(dq, 5),
            obj_mass_scale=round(mass_s, 4), obj_friction=round(fric, 4),
        )
    if axis == "lighting_shift":
        ls = float(rng.choice([0.55, 0.70, 1.35, 1.55]))
        return AxisPerturbationSpec(
            axis, ep_seed, lighting_scale=round(ls, 3),
            obj_mass_scale=round(mass_s, 4), obj_friction=round(fric, 4),
        )
    if axis == "sensor_occlusion":
        return AxisPerturbationSpec(
            axis, ep_seed, occlusion_frac=0.18, sensor_noise_std=6.0,
            obj_mass_scale=round(mass_s, 4), obj_friction=round(fric, 4),
        )
    if axis == "distractor_3d":
        return AxisPerturbationSpec(
            axis, ep_seed, spawn_distractor=True,
            distractor_offset_xy=(round(float(rng.uniform(-0.06, 0.06)), 4), round(float(rng.uniform(-0.06, 0.06)), 4)),
            obj_mass_scale=round(mass_s, 4), obj_friction=round(fric, 4),
        )
    return AxisPerturbationSpec(axis, ep_seed, obj_mass_scale=round(mass_s, 4), obj_friction=round(fric, 4))


def assert_non_privileged_obs(obs: Mapping[str, Any]) -> None:
    """Hard runtime anti-cheat gate: forbids privileged 3D poses & perturbed camera matrices."""
    allow = set(NON_PRIVILEGED_OBS_ALLOWLIST)
    for k in obs.keys():
        kl = str(k).lower()
        for bad in FORBIDDEN_PRIVILEGED_KEY_SUBSTRINGS:
            if bad in kl:
                raise AssertionError(f"PRIVILEGED LEAKAGE FORBIDDEN: key={k!r} matched {bad!r}")
        if k not in allow:
            raise AssertionError(f"Unexpected observation key {k!r} outside NON_PRIVILEGED_OBS_ALLOWLIST")


def apply_visual_occlusion_and_noise(
    rgb_uint8: np.ndarray,
    *,
    occlusion_frac: float = 0.0,
    noise_std: float = 0.0,
    lighting_scale: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Apply lighting shift, sensor Gaussian noise, and rectangular occlusion patch."""
    rng = np.random.default_rng(int(seed))
    img = np.asarray(rgb_uint8, dtype=np.float32) * float(lighting_scale)
    if noise_std > 0.0:
        img = img + rng.normal(0.0, float(noise_std), size=img.shape).astype(np.float32)
    img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    if occlusion_frac > 0.0:
        h, w = img.shape[:2]
        side_h = max(4, int(round(h * math.sqrt(occlusion_frac))))
        side_w = max(4, int(round(w * math.sqrt(occlusion_frac))))
        y0 = int(rng.integers(0, max(1, h - side_h)))
        x0 = int(rng.integers(0, max(1, w - side_w)))
        img[y0 : y0 + side_h, x0 : x0 + side_w, :] = 64
    return img


class NoisyWristFTSensor:
    """Realistic 6-DoF wrist F/T sensor model: zero-drift bias + Gaussian noise + 1st-order LPF."""

    def __init__(
        self,
        *,
        force_bias_std_n: float = 0.35,
        torque_bias_std_nm: float = 0.04,
        force_noise_std_n: float = 0.45,
        torque_noise_std_nm: float = 0.05,
        lpf_alpha: float = 0.45,  # y_t = alpha * x_t + (1 - alpha) * y_{t-1}
        seed: int = 0,
    ) -> None:
        self.force_noise_std_n = float(force_noise_std_n)
        self.torque_noise_std_nm = float(torque_noise_std_nm)
        self.lpf_alpha = float(max(0.05, min(1.0, lpf_alpha)))
        self._rng = np.random.default_rng(int(seed))
        self.bias = np.concatenate(
            [
                self._rng.normal(0.0, force_bias_std_n, size=3),
                self._rng.normal(0.0, torque_bias_std_nm, size=3),
            ]
        ).astype(np.float32)
        self._state = np.zeros(6, dtype=np.float32)
        self._initialized = False

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        self._state = np.zeros(6, dtype=np.float32)
        self._initialized = False

    def measure(self, true_wrench_6d: np.ndarray) -> np.ndarray:
        w = np.asarray(true_wrench_6d, dtype=np.float32).reshape(6)
        noise = np.concatenate(
            [
                self._rng.normal(0.0, self.force_noise_std_n, size=3),
                self._rng.normal(0.0, self.torque_noise_std_nm, size=3),
            ]
        ).astype(np.float32)
        raw = w + self.bias + noise
        if not self._initialized:
            self._state = raw
            self._initialized = True
        else:
            a = self.lpf_alpha
            self._state = (a * raw + (1.0 - a) * self._state).astype(np.float32)
        return self._state.copy()
