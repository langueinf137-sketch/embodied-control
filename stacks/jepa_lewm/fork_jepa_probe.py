#!/usr/bin/env python3
"""Fork-JEPA Counterfactual Same-State Fork Collector & End-to-End Training Probe.

Implements the pure-software counterfactual fork primitive (Fork-JEPA, arXiv:2611.28350)
on top of unmodified upstream lucas-maes/le-wm (MIT) JEPA + SIGReg:
  1. Save exact deterministic simulation state s_t (MuJoCo mjSTATE_FULLPHYSICS).
  2. Execute action a_t^(1) -> observe (s_{t+1}^(1), o_{t+1}^(1)).
  3. Losslessly roll back to exact state s_t and HARD-ASSERT max_abs_diff == 0.0
     (plus bit-exact replay verification on a verification subset).
  4. Execute distinct counterfactual action a_t^(2) -> observe (s_{t+1}^(2), o_{t+1}^(2)).
  5. Train LeWorldModel end-to-end with SIGReg + counterfactual fork differential loss
     ||(pred(z_t, a^(1)) - pred(z_t, a^(2))) - (z_{t+1}^(1) - z_{t+1}^(2))||^2
     and compare against a passive-only LeWM control on held-out counterfactual forks.
"""

from __future__ import annotations

import abc
import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import h5py
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, Dataset

from lewm_model import (
    build_lewm_model,
    calibrate_bn_fork,
    compute_latent_health_metrics,
    get_lewm_git_sha,
    normalize_rgb_batch,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class StateSnapshot:
    """Bit-exact deterministic simulator state snapshot."""

    full_physics: np.ndarray  # float64
    qpos: np.ndarray          # float64
    qvel: np.ndarray          # float64
    obs: np.ndarray           # float64
    rgb: np.ndarray           # uint8 (H, W, 3)


class DeterministicForkAdapter(abc.ABC):
    """Reusable pure-software interface for lossless same-state counterfactual forking."""

    @abc.abstractmethod
    def reset_diverse(self, seed: int, rng: np.random.Generator) -> np.ndarray:
        """Reset env to a diverse valid physical state and return initial obs."""

    @abc.abstractmethod
    def capture_state(self) -> StateSnapshot:
        """Capture complete deterministic simulator state."""

    @abc.abstractmethod
    def restore_state(self, snap: StateSnapshot) -> Dict[str, float]:
        """Losslessly restore simulator to `snap` and return max_abs_diff diagnostics."""

    @abc.abstractmethod
    def step_action(self, action: np.ndarray, repeat: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Execute `action` for `repeat` physics steps; return (obs, phys_vec, rgb)."""

    @abc.abstractmethod
    def action_dim(self) -> int:
        """Return continuous action dimension."""

    @abc.abstractmethod
    def sample_counterfactual_pair(
        self, rng: np.random.Generator, min_l2_gap: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample two distinct valid actions (a1, a2) with ||a1 - a2||_2 >= min_l2_gap."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release simulator resources."""


class MuJoCoForkAdapter(DeterministicForkAdapter):
    """Bit-exact MuJoCo counterfactual fork adapter using mj_getState / mj_setState (mjSTATE_INTEGRATION)."""

    # mjSTATE_INTEGRATION = FULLPHYSICS + qacc_warmstart + ctrl + applied forces -> bit-exact 0.0 replay
    STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)

    def __init__(self, env_id: str = "Reacher-v5", img_size: int = 112):
        self.env_id = env_id
        self.img_size = img_size
        cam_cfg = (
            {
                "elevation": -90.0,
                "azimuth": 90.0,
                "distance": 0.45,
                "lookat": [0.0, 0.0, 0.0],
            }
            if env_id.startswith("Reacher")
            else None
        )
        make_kwargs = dict(
            render_mode="rgb_array",
            width=img_size,
            height=img_size,
            max_episode_steps=1000,
        )
        if cam_cfg is not None:
            make_kwargs["default_camera_config"] = cam_cfg
        self.env = gym.make(env_id, **make_kwargs)
        self.env.reset(seed=0)
        self._model = self.env.unwrapped.model
        if env_id.startswith("Reacher"):
            for gid in range(self._model.ngeom):
                if self._model.geom(gid).name == "target":
                    self._model.geom_rgba[gid, 3] = 0.0
        self._data = self.env.unwrapped.data
        self._state_size = int(mujoco.mj_stateSize(self._model, self.STATE_SPEC))
        self._act_low = np.asarray(self.env.action_space.low, dtype=np.float32)
        self._act_high = np.asarray(self.env.action_space.high, dtype=np.float32)

    def action_dim(self) -> int:
        return int(self._act_low.shape[0])

    def _get_full_physics(self) -> np.ndarray:
        buf = np.empty(self._state_size, dtype=np.float64)
        mujoco.mj_getState(self._model, self._data, buf, self.STATE_SPEC)
        return buf

    def _get_obs_vec(self) -> np.ndarray:
        return np.asarray(self.env.unwrapped._get_obs(), dtype=np.float64).copy()

    def _get_phys_vec(self) -> np.ndarray:
        qpos = self._data.qpos.copy()
        tip = self.env.unwrapped.get_body_com("fingertip")[:2].copy() if self.env_id.startswith("Reacher") else qpos[:2]
        return np.array(
            [np.cos(qpos[0]), np.sin(qpos[0]), np.cos(qpos[1]), np.sin(qpos[1]), tip[0], tip[1]],
            dtype=np.float32,
        )

    def reset_diverse(self, seed: int, rng: np.random.Generator) -> np.ndarray:
        self.env.reset(seed=seed)
        if self.env_id.startswith("Reacher"):
            qpos = self._data.qpos.copy()
            qvel = self._data.qvel.copy()
            qpos[0] = rng.uniform(-np.pi, np.pi)
            qpos[1] = rng.uniform(-np.pi, np.pi)
            qpos[2:4] = 0.0
            qvel[:2] = rng.uniform(-1.5, 1.5, size=2)
            qvel[2:4] = 0.0
            self.env.unwrapped.set_state(qpos, qvel)
        return self._get_obs_vec()

    def capture_state(self) -> StateSnapshot:
        mujoco.mj_forward(self._model, self._data)
        return StateSnapshot(
            full_physics=self._get_full_physics(),
            qpos=self._data.qpos.astype(np.float64).copy(),
            qvel=self._data.qvel.astype(np.float64).copy(),
            obs=self._get_obs_vec(),
            rgb=np.asarray(self.env.render(), dtype=np.uint8).copy(),
        )

    def restore_state(self, snap: StateSnapshot) -> Dict[str, float]:
        mujoco.mj_setState(self._model, self._data, snap.full_physics.copy(), self.STATE_SPEC)
        mujoco.mj_forward(self._model, self._data)
        # Re-apply warmstart/integration vector after mj_forward in case forward refreshed derived fields
        mujoco.mj_setState(self._model, self._data, snap.full_physics.copy(), self.STATE_SPEC)
        cur_full = self._get_full_physics()
        cur_qpos = self._data.qpos.astype(np.float64)
        cur_qvel = self._data.qvel.astype(np.float64)
        cur_obs = self._get_obs_vec()
        return {
            "full_physics_max_abs_diff": float(np.max(np.abs(cur_full - snap.full_physics))),
            "qpos_max_abs_diff": float(np.max(np.abs(cur_qpos - snap.qpos))),
            "qvel_max_abs_diff": float(np.max(np.abs(cur_qvel - snap.qvel))),
            "obs_max_abs_diff": float(np.max(np.abs(cur_obs - snap.obs))),
        }

    def step_action(self, action: np.ndarray, repeat: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        act = np.clip(np.asarray(action, dtype=np.float32), self._act_low, self._act_high)
        for _ in range(repeat):
            self.env.step(act)
        return self._get_obs_vec(), self._get_phys_vec(), np.asarray(self.env.render(), dtype=np.uint8).copy()

    def sample_counterfactual_pair(
        self, rng: np.random.Generator, min_l2_gap: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        for _ in range(64):
            a1 = rng.uniform(self._act_low, self._act_high).astype(np.float32)
            a2 = rng.uniform(self._act_low, self._act_high).astype(np.float32)
            if float(np.linalg.norm(a1 - a2)) >= min_l2_gap:
                return a1, a2
        # Deterministic fallback: opposite corner actions
        a1 = rng.uniform(self._act_low, self._act_high).astype(np.float32)
        a2 = np.clip(-a1, self._act_low, self._act_high).astype(np.float32)
        return a1, a2

    def close(self) -> None:
        self.env.close()


def collect_counterfactual_forks(
    h5_path: Path,
    env_id: str,
    num_forks: int,
    history_size: int,
    action_repeat: int,
    img_size: int,
    replay_audit_count: int,
    seed: int,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Collect `num_forks` lossless same-state counterfactual fork pairs with hard == 0.0 rollback assertions."""
    assert history_size >= 2, "history_size must be >= 2"
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    adapter = MuJoCoForkAdapter(env_id=env_id, img_size=img_size)
    act_dim = adapter.action_dim()

    t0 = time.perf_counter()

    # Stored per fork:
    #   ctx_pixels: (N, history_size, H, W, 3) uint8 -> [o_{t-H+1}, ..., o_t]
    #   ctx_actions: (N, history_size - 1, A) float32 -> [a_{t-H+1}, ..., a_{t-1}]
    #   act1, act2: (N, A) float32 -> counterfactual actions at state s_t
    #   fut1_pixels, fut2_pixels: (N, H, W, 3) uint8 -> o_{t+1}^(1), o_{t+1}^(2)
    #   fut1_phys, fut2_phys: (N, 6) float32 -> physical states after a1 vs a2
    #   episode_id: (N,) int32 -> tracks source trajectory for strict episode-level train/val split
    ctx_pixels = np.empty((num_forks, history_size, img_size, img_size, 3), dtype=np.uint8)
    ctx_actions = np.empty((num_forks, history_size - 1, act_dim), dtype=np.float32)
    act1_arr = np.empty((num_forks, act_dim), dtype=np.float32)
    act2_arr = np.empty((num_forks, act_dim), dtype=np.float32)
    fut1_pixels = np.empty((num_forks, img_size, img_size, 3), dtype=np.uint8)
    fut2_pixels = np.empty((num_forks, img_size, img_size, 3), dtype=np.uint8)
    fut1_phys = np.empty((num_forks, 6), dtype=np.float32)
    fut2_phys = np.empty((num_forks, 6), dtype=np.float32)
    episode_ids = np.empty((num_forks,), dtype=np.int32)

    rollback_full_diffs: List[float] = []
    rollback_qpos_diffs: List[float] = []
    rollback_qvel_diffs: List[float] = []
    rollback_obs_diffs: List[float] = []
    replay_phys_diffs: List[float] = []
    replay_obs_diffs: List[float] = []
    replay_rgb_diffs: List[float] = []
    branch_phys_divs: List[float] = []
    branch_rgb_divs: List[float] = []
    action_l2_gaps: List[float] = []

    audit_stride = max(1, num_forks // max(1, replay_audit_count))
    forks_per_episode = 8
    fork_idx = 0
    ep_idx = 0

    while fork_idx < num_forks:
        adapter.reset_diverse(seed=int(seed + ep_idx * 17), rng=rng)
        # Warmup to build initial context history of length `history_size`
        frame_hist: List[np.ndarray] = [adapter.capture_state().rgb]
        act_hist: List[np.ndarray] = []
        for _ in range(history_size - 1):
            a_init = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
            _, _, rgb_next = adapter.step_action(a_init, repeat=action_repeat)
            act_hist.append(a_init)
            frame_hist.append(rgb_next)

        for _ in range(forks_per_episode):
            if fork_idx >= num_forks:
                break

            # 1. Exact state snapshot at s_t
            snap_t = adapter.capture_state()
            a1, a2 = adapter.sample_counterfactual_pair(rng, min_l2_gap=1.0)
            action_l2_gaps.append(float(np.linalg.norm(a1 - a2)))

            # 2. Branch 1: execute a1 from s_t -> (s_{t+1}^(1), o_{t+1}^(1))
            obs1, phys1, rgb1 = adapter.step_action(a1, repeat=action_repeat)
            snap_after_b1 = adapter.capture_state()

            # 3. Lossless rollback to exact state s_t + HARD ASSERT max_abs_diff == 0.0
            rb1 = adapter.restore_state(snap_t)
            assert rb1["full_physics_max_abs_diff"] == 0.0, f"Fork {fork_idx}: full_physics rollback drift {rb1}"
            assert rb1["qpos_max_abs_diff"] == 0.0, f"Fork {fork_idx}: qpos rollback drift {rb1}"
            assert rb1["qvel_max_abs_diff"] == 0.0, f"Fork {fork_idx}: qvel rollback drift {rb1}"
            assert rb1["obs_max_abs_diff"] == 0.0, f"Fork {fork_idx}: obs rollback drift {rb1}"

            rollback_full_diffs.append(rb1["full_physics_max_abs_diff"])
            rollback_qpos_diffs.append(rb1["qpos_max_abs_diff"])
            rollback_qvel_diffs.append(rb1["qvel_max_abs_diff"])
            rollback_obs_diffs.append(rb1["obs_max_abs_diff"])

            # 3b. Periodic bit-exact deterministic replay audit: re-run a1 after rollback and assert == 0.0
            if fork_idx % audit_stride == 0 and len(replay_phys_diffs) < replay_audit_count:
                obs1_re, _, rgb1_re = adapter.step_action(a1, repeat=action_repeat)
                snap_after_b1_re = adapter.capture_state()
                re_phys_diff = float(np.max(np.abs(snap_after_b1_re.full_physics - snap_after_b1.full_physics)))
                re_obs_diff = float(np.max(np.abs(obs1_re - obs1)))
                re_rgb_diff = float(np.max(np.abs(rgb1_re.astype(np.int16) - rgb1.astype(np.int16))))
                assert re_phys_diff == 0.0, f"Fork {fork_idx}: replay physics non-deterministic: {re_phys_diff}"
                assert re_obs_diff == 0.0, f"Fork {fork_idx}: replay obs non-deterministic: {re_obs_diff}"
                assert re_rgb_diff == 0.0, f"Fork {fork_idx}: replay RGB non-deterministic: {re_rgb_diff}"
                replay_phys_diffs.append(re_phys_diff)
                replay_obs_diffs.append(re_obs_diff)
                replay_rgb_diffs.append(re_rgb_diff)

                # Roll back again to s_t and assert == 0.0 before branch 2
                rb_re = adapter.restore_state(snap_t)
                assert rb_re["full_physics_max_abs_diff"] == 0.0, f"Fork {fork_idx}: 2nd rollback drift {rb_re}"

            # 4. Branch 2: execute counterfactual action a2 from bit-identical s_t
            _, phys2, rgb2 = adapter.step_action(a2, repeat=action_repeat)

            phys_div = float(np.max(np.abs(phys2 - phys1)))
            rgb_div = float(np.mean(np.abs(rgb2.astype(np.float32) - rgb1.astype(np.float32))))
            assert phys_div > 0.0, f"Fork {fork_idx}: counterfactual actions produced identical physical state!"
            assert rgb_div > 0.0, f"Fork {fork_idx}: counterfactual actions produced identical RGB frames!"
            branch_phys_divs.append(phys_div)
            branch_rgb_divs.append(rgb_div)

            # Store fork record
            ctx_pixels[fork_idx] = np.stack(frame_hist[-history_size:], axis=0)
            ctx_actions[fork_idx] = np.stack(act_hist[-(history_size - 1) :], axis=0)
            act1_arr[fork_idx] = a1
            act2_arr[fork_idx] = a2
            fut1_pixels[fork_idx] = rgb1
            fut2_pixels[fork_idx] = rgb2
            fut1_phys[fork_idx] = phys1
            fut2_phys[fork_idx] = phys2
            episode_ids[fork_idx] = ep_idx

            # Continue trajectory along branch 2 to visit a new diverse state s_{t+1}
            act_hist.append(a2)
            frame_hist.append(rgb2)
            fork_idx += 1

        ep_idx += 1

    adapter.close()
    elapsed = time.perf_counter() - t0

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("ctx_pixels", data=ctx_pixels, compression="lzf", chunks=(16, history_size, img_size, img_size, 3))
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
        f.attrs["num_forks"] = num_forks
        f.attrs["action_repeat"] = action_repeat
        f.attrs["img_size"] = img_size
        f.attrs["max_rollback_full_physics_diff"] = float(np.max(rollback_full_diffs))

    # Pick a high-contrast visual sample fork (from held-out val region) for preview figure
    val_start = int(num_forks * 0.78)
    best_vis_idx = int(val_start + np.argmax(branch_rgb_divs[val_start:]))
    sample_vis = {
        "sample_fork_idx": np.array(best_vis_idx, dtype=np.int32),
        "s_t_rgb": ctx_pixels[best_vis_idx, -1],
        "fut1_rgb": fut1_pixels[best_vis_idx],
        "fut2_rgb": fut2_pixels[best_vis_idx],
        "act1": act1_arr[best_vis_idx],
        "act2": act2_arr[best_vis_idx],
        "phys1": fut1_phys[best_vis_idx],
        "phys2": fut2_phys[best_vis_idx],
        "rollback_diff": np.array(rollback_full_diffs[best_vis_idx], dtype=np.float64),
    }

    audit = {
        "h5_path": str(h5_path),
        "file_size_mib": round(h5_path.stat().st_size / (1024.0 ** 2), 2),
        "env_id": env_id,
        "num_forks": num_forks,
        "num_episodes": ep_idx,
        "history_size": history_size,
        "action_repeat": action_repeat,
        "img_size": img_size,
        "collect_seconds": round(elapsed, 2),
        "forks_per_sec": round(num_forks / max(elapsed, 1e-6), 1),
        "rollback_assertions_passed": len(rollback_full_diffs),
        "rollback_full_physics_max_abs_diff": float(np.max(rollback_full_diffs)),
        "rollback_qpos_max_abs_diff": float(np.max(rollback_qpos_diffs)),
        "rollback_qvel_max_abs_diff": float(np.max(rollback_qvel_diffs)),
        "rollback_obs_max_abs_diff": float(np.max(rollback_obs_diffs)),
        "replay_audit_count": len(replay_phys_diffs),
        "replay_physics_max_abs_diff": float(np.max(replay_phys_diffs)),
        "replay_obs_max_abs_diff": float(np.max(replay_obs_diffs)),
        "replay_rgb_max_abs_diff": float(np.max(replay_rgb_diffs)),
        "all_rollback_diffs_exact_zero": (
            float(np.max(rollback_full_diffs)) == 0.0
            and float(np.max(rollback_qpos_diffs)) == 0.0
            and float(np.max(rollback_qvel_diffs)) == 0.0
            and float(np.max(rollback_obs_diffs)) == 0.0
            and float(np.max(replay_phys_diffs)) == 0.0
            and float(np.max(replay_obs_diffs)) == 0.0
            and float(np.max(replay_rgb_diffs)) == 0.0
        ),
        "mean_action_l2_gap": round(float(np.mean(action_l2_gaps)), 4),
        "mean_branch_phys_max_diff": round(float(np.mean(branch_phys_divs)), 5),
        "mean_branch_rgb_l1_diff": round(float(np.mean(branch_rgb_divs)), 3),
        "preview_fork_idx": best_vis_idx,
    }
    return audit, sample_vis


class CounterfactualForkDataset(Dataset):
    """Dataset of counterfactual same-state fork pairs."""

    def __init__(
        self,
        ctx_pixels: np.ndarray,
        ctx_actions: np.ndarray,
        act1: np.ndarray,
        act2: np.ndarray,
        fut1_pixels: np.ndarray,
        fut2_pixels: np.ndarray,
    ):
        self.ctx_pixels = ctx_pixels
        self.ctx_actions = ctx_actions
        self.act1 = act1
        self.act2 = act2
        self.fut1_pixels = fut1_pixels
        self.fut2_pixels = fut2_pixels

    def __len__(self) -> int:
        return int(self.ctx_pixels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "ctx_pixels": torch.from_numpy(self.ctx_pixels[idx]),
            "ctx_actions": torch.from_numpy(self.ctx_actions[idx]),
            "act1": torch.from_numpy(self.act1[idx]),
            "act2": torch.from_numpy(self.act2[idx]),
            "fut1_pixels": torch.from_numpy(self.fut1_pixels[idx]),
            "fut2_pixels": torch.from_numpy(self.fut2_pixels[idx]),
        }


def _forward_fork_batch(
    model: torch.nn.Module,
    sigreg: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    use_fork_branch2: bool,
    alpha_fork: float,
    sigreg_weight: float,
) -> Dict[str, torch.Tensor]:
    ctx_px = normalize_rgb_batch(batch["ctx_pixels"].to(device, non_blocking=True))       # (B, H, 3, H_i, W_i)
    fut1_px = normalize_rgb_batch(batch["fut1_pixels"].to(device, non_blocking=True))     # (B, 3, H_i, W_i)
    fut2_px = normalize_rgb_batch(batch["fut2_pixels"].to(device, non_blocking=True))     # (B, 3, H_i, W_i)
    ctx_act = batch["ctx_actions"].to(device, non_blocking=True)                          # (B, H-1, A)
    act1 = batch["act1"].to(device, non_blocking=True)                                    # (B, A)
    act2 = batch["act2"].to(device, non_blocking=True)                                    # (B, A)

    H = ctx_px.shape[1]
    act_seq1 = torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)  # (B, H, A)
    act_seq2 = torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)  # (B, H, A)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if use_fork_branch2:
            all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)  # (B, H+2, 3, H_i, W_i)
            enc_out = model.encode({"pixels": all_px})
            emb_all = enc_out["emb"]  # (B, H+2, D)
            ctx_emb = emb_all[:, :H]
            z_fut1 = emb_all[:, H]
            z_fut2 = emb_all[:, H + 1]

            a_emb1 = model.action_encoder(act_seq1)
            a_emb2 = model.action_encoder(act_seq2)
            pred1 = model.predict(ctx_emb, a_emb1)  # (B, H, D)
            pred2 = model.predict(ctx_emb, a_emb2)  # (B, H, D)

            tgt1 = torch.cat([ctx_emb[:, 1:], z_fut1.unsqueeze(1)], dim=1)
            tgt2 = torch.cat([ctx_emb[:, 1:], z_fut2.unsqueeze(1)], dim=1)
            pred_loss = 0.5 * (
                (pred1.float() - tgt1.float()).pow(2).mean()
                + (pred2.float() - tgt2.float()).pow(2).mean()
            )
            pred_delta = pred1[:, -1].float() - pred2[:, -1].float()
            # End-to-end differentiable Fork-JEPA state-cancellation differential loss:
            # backpropagating through both predictor and encoder aligns latent coordinates
            # with causal action-controllable physics while SIGReg enforces full-rank isotropy.
            true_delta = z_fut1.float() - z_fut2.float()
            fork_diff_loss = (pred_delta - true_delta).pow(2).mean()
            emb_for_sigreg = emb_all
        else:
            # Passive-only control: sees ONLY branch 1 (no counterfactual fork supervision)
            all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1)], dim=1)  # (B, H+1, 3, H_i, W_i)
            enc_out = model.encode({"pixels": all_px})
            emb_all = enc_out["emb"]
            ctx_emb = emb_all[:, :H]
            z_fut1 = emb_all[:, H]
            a_emb1 = model.action_encoder(act_seq1)
            pred1 = model.predict(ctx_emb, a_emb1)
            tgt1 = torch.cat([ctx_emb[:, 1:], z_fut1.unsqueeze(1)], dim=1)
            pred_loss = (pred1.float() - tgt1.float()).pow(2).mean()
            fork_diff_loss = torch.zeros((), device=device, dtype=torch.float32)
            emb_for_sigreg = emb_all

    sigreg_loss = sigreg(emb_for_sigreg.float().transpose(0, 1))
    total_loss = pred_loss + alpha_fork * fork_diff_loss + sigreg_weight * sigreg_loss
    return {
        "loss": total_loss,
        "pred_loss": pred_loss,
        "fork_diff_loss": fork_diff_loss,
        "sigreg_loss": sigreg_loss,
    }


@torch.no_grad()
def evaluate_counterfactual_val(
    model: torch.nn.Module,
    sigreg: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate counterfactual branch discrimination, delta alignment, and latent anti-collapse."""
    model.eval()
    pred_mses, diff_mses, diff_coss, sens_ratios, match_hits = [], [], [], [], []
    all_emb = []

    for batch in val_loader:
        ctx_px = normalize_rgb_batch(batch["ctx_pixels"].to(device, non_blocking=True))
        fut1_px = normalize_rgb_batch(batch["fut1_pixels"].to(device, non_blocking=True))
        fut2_px = normalize_rgb_batch(batch["fut2_pixels"].to(device, non_blocking=True))
        ctx_act = batch["ctx_actions"].to(device, non_blocking=True)
        act1 = batch["act1"].to(device, non_blocking=True)
        act2 = batch["act2"].to(device, non_blocking=True)
        H = ctx_px.shape[1]

        act_seq1 = torch.cat([ctx_act, act1.unsqueeze(1)], dim=1)
        act_seq2 = torch.cat([ctx_act, act2.unsqueeze(1)], dim=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            all_px = torch.cat([ctx_px, fut1_px.unsqueeze(1), fut2_px.unsqueeze(1)], dim=1)
            emb_all = model.encode({"pixels": all_px})["emb"]
            ctx_emb = emb_all[:, :H]
            z1 = emb_all[:, H].float()
            z2 = emb_all[:, H + 1].float()

            p1 = model.predict(ctx_emb, model.action_encoder(act_seq1))[:, -1].float()
            p2 = model.predict(ctx_emb, model.action_encoder(act_seq2))[:, -1].float()

        pred_mse = 0.5 * ((p1 - z1).pow(2).mean() + (p2 - z2).pow(2).mean())
        p_delta = p1 - p2
        t_delta = z1 - z2
        diff_mse = (p_delta - t_delta).pow(2).mean()
        diff_cos = F.cosine_similarity(p_delta, t_delta, dim=-1).mean()
        sens = (p_delta.norm(dim=-1) / t_delta.norm(dim=-1).clamp(min=1e-6)).mean()

        # Counterfactual branch matching: does correct assignment beat swapped assignment?
        d_correct = (p1 - z1).pow(2).sum(dim=-1) + (p2 - z2).pow(2).sum(dim=-1)
        d_swapped = (p1 - z2).pow(2).sum(dim=-1) + (p2 - z1).pow(2).sum(dim=-1)
        match_hits.append((d_correct < d_swapped).float().cpu().numpy())

        pred_mses.append(float(pred_mse.item()))
        diff_mses.append(float(diff_mse.item()))
        diff_coss.append(float(diff_cos.item()))
        sens_ratios.append(float(sens.item()))
        all_emb.append(torch.cat([z1, z2], dim=0).cpu())

    z_all = torch.cat(all_emb, dim=0)
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(z_all.shape[0], generator=gen)
    health = compute_latent_health_metrics(z_all[perm], sigreg_module=sigreg)
    match_acc = float(np.mean(np.concatenate(match_hits, axis=0)))
    return {
        "val_pred_mse": round(float(np.mean(pred_mses)), 6),
        "val_fork_diff_mse": round(float(np.mean(diff_mses)), 6),
        "val_fork_diff_cos": round(float(np.mean(diff_coss)), 4),
        "val_action_sensitivity_ratio": round(float(np.mean(sens_ratios)), 4),
        "val_branch_match_acc": round(match_acc, 4),
        **health,
    }


def train_fork_experiment(
    mode: str,
    train_ds: CounterfactualForkDataset,
    val_ds: CounterfactualForkDataset,
    action_dim: int,
    img_size: int,
    history_size: int,
    epochs: int,
    batch_size: int,
    lr: float,
    alpha_fork: float,
    sigreg_weight: float,
    seed: int,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> Dict[str, object]:
    """Train either 'fork_jepa' or 'passive_only' LeWorldModel from the exact same initialization seed."""
    assert mode in ("fork_jepa", "passive_only")
    set_all_seeds(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=2, pin_memory=True)

    model, sigreg, model_meta = build_lewm_model(
        action_dim=action_dim,
        img_size=img_size,
        patch_size=14,
        embed_dim=192,
        history_size=history_size,
    )
    model = model.to(device)
    sigreg = sigreg.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    total_steps = epochs * len(train_loader)
    warmup_steps = max(8, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_fork = mode == "fork_jepa"
    eff_alpha = alpha_fork if use_fork else 0.0

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    history: List[Dict[str, object]] = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        l_tot, l_pred, l_diff, l_sig = [], [], [], []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = _forward_fork_batch(
                model=model,
                sigreg=sigreg,
                batch=batch,
                device=device,
                use_fork_branch2=use_fork,
                alpha_fork=eff_alpha,
                sigreg_weight=sigreg_weight,
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            l_tot.append(float(out["loss"].item()))
            l_pred.append(float(out["pred_loss"].item()))
            l_diff.append(float(out["fork_diff_loss"].item()))
            l_sig.append(float(out["sigreg_loss"].item()))
            global_step += 1

        row: Dict[str, object] = {
            "epoch": epoch,
            "step": global_step,
            "train_total_loss": round(float(np.mean(l_tot)), 6),
            "train_pred_loss": round(float(np.mean(l_pred)), 6),
            "train_fork_diff_loss": round(float(np.mean(l_diff)), 6),
            "train_sigreg_loss": round(float(np.mean(l_sig)), 6),
        }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            calibrate_bn_fork(model, train_loader, use_fork, device)
            val_m = evaluate_counterfactual_val(model, sigreg, val_loader, device)
            row.update(val_m)
            print(
                f"[fork_jepa:{mode}] ep={epoch:02d}/{epochs} "
                f"tot={row['train_total_loss']:.4f} pred={row['train_pred_loss']:.4f} "
                f"fdiff={row['train_fork_diff_loss']:.4f} sig={row['train_sigreg_loss']:.4f} | "
                f"val_diff_mse={row['val_fork_diff_mse']:.4f} cos={row['val_fork_diff_cos']:.3f} "
                f"match={row['val_branch_match_acc']*100:.1f}% eff_rank={row['effective_rank']:.1f}"
            )
        history.append(row)

    elapsed = time.perf_counter() - t0
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
    assert peak_reserved_mib < 12288.0, f"{mode}: peak VRAM {peak_reserved_mib:.1f} MiB >= 12288 MiB!"

    calibrate_bn_fork(model, train_loader, use_fork, device)
    final_val = evaluate_counterfactual_val(model, sigreg, val_loader, device)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_path))

    return {
        "mode": mode,
        "alpha_fork": eff_alpha,
        "sigreg_weight": sigreg_weight,
        "epochs": epochs,
        "total_steps": global_step,
        "train_elapsed_s": round(elapsed, 2),
        "peak_alloc_mib": round(peak_alloc_mib, 2),
        "peak_reserved_mib": round(peak_reserved_mib, 2),
        "model_params": model_meta["total_params"],
        "epoch1_train_total_loss": history[0]["train_total_loss"],
        "final_train_total_loss": history[-1]["train_total_loss"],
        "epoch1_train_fork_diff_loss": history[0]["train_fork_diff_loss"],
        "final_train_fork_diff_loss": history[-1]["train_fork_diff_loss"],
        "final_val": final_val,
        "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fork-JEPA Pure-Software Counterfactual Fork Probe")
    parser.add_argument("--env-id", type=str, default="Reacher-v5")
    parser.add_argument("--dataset-h5", type=Path, default=Path("/scratch/embodied/datasets/fork_jepa_reacher_1024.h5"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_lewm/fork_jepa"))
    parser.add_argument("--num-forks", type=int, default=1024)
    parser.add_argument("--history-size", type=int, default=3)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--replay-audit-count", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha-fork", type=float, default=2.0)
    parser.add_argument("--sigreg-weight", type=float, default=0.09)
    parser.add_argument("--seed", type=int, default=4096)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[fork_jepa_probe] Collecting {args.num_forks} counterfactual forks on {args.env_id} "
        f"(img={args.img_size}, replay_audits={args.replay_audit_count})..."
    )
    collect_audit, sample_vis = collect_counterfactual_forks(
        h5_path=args.dataset_h5,
        env_id=args.env_id,
        num_forks=args.num_forks,
        history_size=args.history_size,
        action_repeat=args.action_repeat,
        img_size=args.img_size,
        replay_audit_count=args.replay_audit_count,
        seed=args.seed,
    )
    assert collect_audit["all_rollback_diffs_exact_zero"], "Rollback max_abs_diff != 0.0!"
    print(f"[fork_jepa_probe] Collection & Rollback Audit PASS: {json.dumps(collect_audit)}")

    sample_npz_path = args.out_dir / "fork_preview_sample.npz"
    np.savez_compressed(sample_npz_path, **sample_vis)

    # Load HDF5 and split strictly by episode_id (zero trajectory leakage between train & val)
    with h5py.File(args.dataset_h5, "r") as f:
        ctx_px = f["ctx_pixels"][:]
        ctx_act = f["ctx_actions"][:]
        act1 = f["act1"][:]
        act2 = f["act2"][:]
        fut1_px = f["fut1_pixels"][:]
        fut2_px = f["fut2_pixels"][:]
        ep_ids = f["episode_id"][:]

    unique_eps = np.unique(ep_ids)
    n_train_eps = int(len(unique_eps) * 0.78)
    train_ep_set = set(unique_eps[:n_train_eps].tolist())
    train_mask = np.array([e in train_ep_set for e in ep_ids], dtype=bool)
    val_mask = ~train_mask

    train_ds = CounterfactualForkDataset(
        ctx_px[train_mask], ctx_act[train_mask], act1[train_mask], act2[train_mask], fut1_px[train_mask], fut2_px[train_mask]
    )
    val_ds = CounterfactualForkDataset(
        ctx_px[val_mask], ctx_act[val_mask], act1[val_mask], act2[val_mask], fut1_px[val_mask], fut2_px[val_mask]
    )
    print(f"[fork_jepa_probe] Strict episode-disjoint split: train_forks={len(train_ds)}, val_forks={len(val_ds)}")

    # 1. Train Fork-JEPA (SIGReg + counterfactual fork differential loss)
    fork_res = train_fork_experiment(
        mode="fork_jepa",
        train_ds=train_ds,
        val_ds=val_ds,
        action_dim=act1.shape[-1],
        img_size=args.img_size,
        history_size=args.history_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        alpha_fork=args.alpha_fork,
        sigreg_weight=args.sigreg_weight,
        seed=args.seed,
        device=device,
        ckpt_path=args.out_dir / "fork_jepa_reacher.safetensors",
    )

    # 2. Controlled ablation: Passive-only LeWM (same seed, same states, single branch only)
    passive_res = train_fork_experiment(
        mode="passive_only",
        train_ds=train_ds,
        val_ds=val_ds,
        action_dim=act1.shape[-1],
        img_size=args.img_size,
        history_size=args.history_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        alpha_fork=0.0,
        sigreg_weight=args.sigreg_weight,
        seed=args.seed,
        device=device,
        ckpt_path=args.out_dir / "passive_control_reacher.safetensors",
    )

    # Hard assertions verifying Fork-JEPA convergence, zero collapse, VRAM < 12 GB, and ablation gain
    assert fork_res["final_train_total_loss"] < fork_res["epoch1_train_total_loss"], "Fork-JEPA total loss failed to drop!"
    assert fork_res["final_train_fork_diff_loss"] < fork_res["epoch1_train_fork_diff_loss"], "Fork diff loss failed to drop!"
    assert fork_res["final_val"]["effective_rank"] >= 8.0, f"Fork-JEPA collapsed: {fork_res['final_val']}"
    assert fork_res["final_val"]["min_dim_std"] > 0.30, f"Fork-JEPA dead dim: {fork_res['final_val']}"
    assert abs(fork_res["final_val"]["mean_pairwise_cos"]) < 0.15, f"Fork-JEPA anisotropic: {fork_res['final_val']}"
    assert (
        fork_res["final_val"]["val_branch_match_acc"] > passive_res["final_val"]["val_branch_match_acc"]
    ), "Fork-JEPA did not outperform passive-only control on branch matching!"
    assert (
        fork_res["final_val"]["val_fork_diff_cos"] > passive_res["final_val"]["val_fork_diff_cos"]
    ), "Fork-JEPA did not outperform passive-only control on counterfactual delta cosine!"

    comparison = {
        "fork_jepa_val_branch_match_acc": fork_res["final_val"]["val_branch_match_acc"],
        "passive_only_val_branch_match_acc": passive_res["final_val"]["val_branch_match_acc"],
        "branch_match_acc_gain_pct_pts": round(
            (fork_res["final_val"]["val_branch_match_acc"] - passive_res["final_val"]["val_branch_match_acc"]) * 100.0, 2
        ),
        "fork_jepa_val_fork_diff_cos": fork_res["final_val"]["val_fork_diff_cos"],
        "passive_only_val_fork_diff_cos": passive_res["final_val"]["val_fork_diff_cos"],
        "fork_diff_cos_gain": round(
            fork_res["final_val"]["val_fork_diff_cos"] - passive_res["final_val"]["val_fork_diff_cos"], 4
        ),
        "fork_jepa_val_fork_diff_mse": fork_res["final_val"]["val_fork_diff_mse"],
        "passive_only_val_fork_diff_mse": passive_res["final_val"]["val_fork_diff_mse"],
    }
    print(f"[fork_jepa_probe] Controlled Comparison (Fork-JEPA vs Passive-Only): {json.dumps(comparison)}")

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "fork_collection_audit": collect_audit,
        "split": {
            "train_forks": len(train_ds),
            "val_forks": len(val_ds),
            "episode_disjoint": True,
        },
        "fork_jepa": fork_res,
        "passive_only_control": passive_res,
        "ablation_comparison": comparison,
        "sample_preview_npz": str(sample_npz_path),
    }

    report_path = args.out_dir / "fork_jepa_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[fork_jepa_probe] PASS: saved {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
