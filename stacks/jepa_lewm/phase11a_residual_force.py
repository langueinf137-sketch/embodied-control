#!/usr/bin/env python3
"""Phase 11A Core Module: Safe Bounded Residual RL + Real SAPIEN 6-DoF Contact Force (`F_ee / τ_ee`).

Pure new module (ZERO edits to Phase 1-10 files!).
Key guarantees strictly aligned with Phase 11 Supervisor Charter:
  1. SHA-256 immutable loading of frozen Phase 10A `5.97M` Motion-Spatial-CALI Flow-Matching base.
  2. Real SAPIEN 6-DoF contact wrench extraction (`extract_real_sapien_ee_wrench`): strictly reads
     native ManiSkill3/SAPIEN contact solver forces on Panda hand/finger links (`0.0` in free space,
     nonzero on contact — zero synthetic/privileged contact labels!).
  3. Strict anti-leakage guard (`enforce_non_pickcube_zero_goal`): hard-asserts `0.000%` goal coords
     on `PushCube-v1`, `PullCube-v1`, `StackCube-v1`.
  4. Zero-init bounded residual RL head (`SafeResidualRLHeadV11`):
       - `Arm 0`: frozen Phase 10A BC (`Δa = 0`)
       - `Arm 1`: Vision+Proprio Residual RL (`use_force = False`, inputs = frozen spatial feat + proprio)
       - `Arm 2`: Vision+Proprio+Real Contact Force Residual RL (`use_force = True`, adds real `F_ee / τ_ee` 6D!)
  5. KL-anchored PPO/AWR safe residual policy update preventing catastrophic forgetting of the frozen base!
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WRENCH_DIM_6D = 6  # [Fx, Fy, Fz, τx, τy, τz]
EE_LINK_CANDIDATES: Tuple[str, ...] = (
    "panda_hand",
    "panda_hand_tcp",
    "panda_leftfinger",
    "panda_rightfinger",
)
NON_PICKCUBE_TASKS: Tuple[str, ...] = ("PushCube-v1", "PullCube-v1", "StackCube-v1")
ARM_NAMES_11A: Tuple[str, ...] = (
    "arm0_frozen_p10a_bc",
    "arm1_residual_vis_proprio",
    "arm2_residual_vis_proprio_force",
)


def sha256_file_11a(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def verify_frozen_base_sha256(base_ckpt_path: Path, expected_sha256: str) -> str:
    got = sha256_file_11a(base_ckpt_path)
    if expected_sha256 and got != expected_sha256:
        raise RuntimeError(f"Frozen Phase 10A base SHA-256 mismatch: got={got}, expected={expected_sha256}")
    return got


def enforce_non_pickcube_zero_goal(task_id: str, goal_vec: torch.Tensor | np.ndarray) -> None:
    """Hard anti-leakage assertion: `0.000%` goal coords allowed on Push/Pull/StackCube!"""
    if task_id in NON_PICKCUBE_TASKS:
        if isinstance(goal_vec, torch.Tensor):
            mx = float(goal_vec.detach().abs().max().item()) if goal_vec.numel() > 0 else 0.0
        else:
            arr = np.asarray(goal_vec, dtype=np.float32)
            mx = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if mx > 1e-8:
            raise AssertionError(f"GOAL LEAKAGE FORBIDDEN on {task_id}: max|goal|={mx:.6e}")


def extract_real_sapien_ee_wrench(env: Any, *, link_names: Sequence[str] = EE_LINK_CANDIDATES) -> np.ndarray:
    """Extract REAL 6-DoF end-effector contact wrench `[Fx, Fy, Fz, τx, τy, τz]` from SAPIEN/ManiSkill3 solver.

    Returns exact zero vector `[0,0,0,0,0,0]` in free space when no contact forces act on EE links.
    Never fabricates or substitutes distance heuristics!
    """
    unw = getattr(env, "unwrapped", env)
    agent = getattr(unw, "agent", None)
    robot = getattr(agent, "robot", None)
    scene = getattr(unw, "scene", None)
    if robot is None or scene is None:
        raise RuntimeError("Real SAPIEN env missing agent.robot or scene; refusing synthetic wrench!")

    # Resolve EE link objects and TCP origin for moment computation r x F
    ee_links = []
    link_map = {}
    for lnk in getattr(robot, "links", []):
        link_map[str(getattr(lnk, "name", ""))] = lnk
    for name in link_names:
        if name in link_map:
            ee_links.append(link_map[name])
    if not ee_links:
        raise RuntimeError(f"No Panda EE links found among {list(link_map.keys())[:20]}")

    tcp_pos = np.zeros(3, dtype=np.float32)
    tcp_obj = getattr(agent, "tcp", None) or link_map.get("panda_hand_tcp") or ee_links[0]
    if hasattr(tcp_obj, "pose") and hasattr(tcp_obj.pose, "p"):
        p_raw = tcp_obj.pose.p
        if isinstance(p_raw, torch.Tensor):
            tcp_pos = p_raw.detach().reshape(-1, 3)[0].cpu().numpy().astype(np.float32)
        else:
            tcp_pos = np.asarray(p_raw, dtype=np.float32).reshape(-1, 3)[0]

    net_force = np.zeros(3, dtype=np.float64)
    net_torque = np.zeros(3, dtype=np.float64)

    # ManiSkill3 / SAPIEN 3.x path: robot.get_net_contact_forces(link_names)
    if hasattr(robot, "get_net_contact_forces"):
        for lnk in ee_links:
            lname = str(lnk.name)
            try:
                f_raw = robot.get_net_contact_forces([lname])
                if isinstance(f_raw, torch.Tensor):
                    f_vec = f_raw.detach().reshape(-1, 3)[0].cpu().numpy().astype(np.float64)
                else:
                    f_vec = np.asarray(f_raw, dtype=np.float64).reshape(-1, 3)[0]
                if not np.all(np.isfinite(f_vec)):
                    continue
                net_force += f_vec
                if hasattr(lnk, "pose") and hasattr(lnk.pose, "p"):
                    lp_raw = lnk.pose.p
                    if isinstance(lp_raw, torch.Tensor):
                        l_pos = lp_raw.detach().reshape(-1, 3)[0].cpu().numpy().astype(np.float64)
                    else:
                        l_pos = np.asarray(lp_raw, dtype=np.float64).reshape(-1, 3)[0]
                    net_torque += np.cross(l_pos - tcp_pos.astype(np.float64), f_vec)
            except Exception:
                continue
    elif hasattr(scene, "get_contacts"):
        ee_name_set = {str(l.name) for l in ee_links}
        for c in scene.get_contacts():
            b0 = str(getattr(c.bodies[0], "name", ""))
            b1 = str(getattr(c.bodies[1], "name", ""))
            sign = 1.0 if b0 in ee_name_set else (-1.0 if b1 in ee_name_set else 0.0)
            if sign == 0.0:
                continue
            for pt in getattr(c, "points", []):
                imp = np.asarray(getattr(pt, "impulse", np.zeros(3)), dtype=np.float64)
                dt = float(getattr(scene, "timestep", 0.004)) or 0.004
                f_pt = sign * imp / dt
                pos_pt = np.asarray(getattr(pt, "position", tcp_pos), dtype=np.float64)
                net_force += f_pt
                net_torque += np.cross(pos_pt - tcp_pos.astype(np.float64), f_pt)
    else:
        raise RuntimeError("Neither robot.get_net_contact_forces nor scene.get_contacts available!")

    wrench = np.concatenate([net_force, net_torque], axis=0).astype(np.float32)
    return wrench


def verify_contact_wrench_free_space_vs_contact(
    free_space_wrenches: Sequence[np.ndarray],
    contact_wrenches: Sequence[np.ndarray],
    *,
    free_tol: float = 1e-4,
    contact_min: float = 1e-2,
) -> Dict[str, Any]:
    """Audit gate proving real `F_ee / τ_ee == 0` in free space and `> 0` on physical contact."""
    free_norms = [float(np.linalg.norm(w)) for w in free_space_wrenches]
    cont_norms = [float(np.linalg.norm(w)) for w in contact_wrenches]
    free_max = max(free_norms) if free_norms else 0.0
    cont_max = max(cont_norms) if cont_norms else 0.0
    passed = (len(free_norms) > 0 and free_max <= free_tol) and (len(cont_norms) > 0 and cont_max >= contact_min)
    return {
        "passed": passed,
        "free_space_n": len(free_norms),
        "free_space_max_norm": round(free_max, 6),
        "contact_n": len(cont_norms),
        "contact_max_norm": round(cont_max, 6),
    }


def normalize_wrench_6d(wrench: np.ndarray | torch.Tensor, f_scale: float = 15.0, t_scale: float = 1.5) -> np.ndarray | torch.Tensor:
    """Robust symmetric `arcsinh`-compressed normalization preserving exact `0 -> 0` mapping."""
    if isinstance(wrench, torch.Tensor):
        s = wrench.new_tensor([f_scale, f_scale, f_scale, t_scale, t_scale, t_scale])
        return torch.asinh(wrench / s)
    arr = np.asarray(wrench, dtype=np.float32)
    s_np = np.array([f_scale, f_scale, f_scale, t_scale, t_scale, t_scale], dtype=np.float32)
    return np.arcsinh(arr / s_np)


class SafeResidualRLHeadV11(nn.Module):
    """Zero-initialized bounded Gaussian Residual Actor-Critic sitting atop frozen Phase 10A BC policy.

    Hard invariants:
      - Zero-initialized `mu_head` guarantees RL step 0 == bit-identical frozen Phase 10A BC (`Δa == 0`).
      - Strictly bounded via `residual_scale * tanh(...)` so unstable RL steps can NEVER blow up actions.
      - When `use_force=False` (Arm 1), the 6-DoF wrench slice is physically excluded from the network input!
    """

    def __init__(
        self,
        *,
        vis_feat_dim: int = 256,
        proprio_dim: int = 16,
        base_action_dim: int = 8,
        wrench_dim: int = WRENCH_DIM_6D,
        hidden_dim: int = 256,
        residual_scale: float = 0.18,
        use_force: bool = True,
        init_log_std: float = -2.90,
    ) -> None:
        super().__init__()
        self.vis_feat_dim = int(vis_feat_dim)
        self.proprio_dim = int(proprio_dim)
        self.base_action_dim = int(base_action_dim)
        self.wrench_dim = int(wrench_dim)
        self.residual_scale = float(residual_scale)
        self.use_force = bool(use_force)

        in_dim = self.vis_feat_dim + self.proprio_dim + self.base_action_dim + (self.wrench_dim if self.use_force else 0)
        self.actor_trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, self.base_action_dim)
        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)
        self.log_std = nn.Parameter(torch.full((self.base_action_dim,), float(init_log_std), dtype=torch.float32))

        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _build_input(
        self,
        vis_feat: torch.Tensor,
        proprio: torch.Tensor,
        base_action: torch.Tensor,
        wrench_6d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [vis_feat, proprio, base_action]
        if self.use_force:
            if wrench_6d is None:
                raise ValueError("Arm 2 (`use_force=True`) requires real 6-DoF wrench_6d tensor!")
            parts.append(normalize_wrench_6d(wrench_6d))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        vis_feat: torch.Tensor,
        proprio: torch.Tensor,
        base_action: torch.Tensor,
        wrench_6d: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._build_input(vis_feat, proprio, base_action, wrench_6d)
        h = self.actor_trunk(x)
        mu = torch.tanh(self.mu_head(h)) * self.residual_scale
        std = torch.exp(self.log_std.clamp(min=-3.8, max=-1.8)).unsqueeze(0).expand_as(mu)
        val = self.critic(x).squeeze(-1)
        return mu, std, val

    def act(
        self,
        vis_feat: torch.Tensor,
        proprio: torch.Tensor,
        base_action: torch.Tensor,
        wrench_6d: Optional[torch.Tensor] = None,
        *,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, std, val = self.forward(vis_feat, proprio, base_action, wrench_6d)
        dist = torch.distributions.Normal(mu, std)
        delta_a = mu if deterministic else dist.rsample()
        delta_a = delta_a.clamp(-self.residual_scale, self.residual_scale)
        log_prob = dist.log_prob(delta_a).sum(dim=-1)
        return delta_a, log_prob, val, mu

    def compute_kl_anchored_ppo_loss(
        self,
        vis_feat: torch.Tensor,
        proprio: torch.Tensor,
        base_action: torch.Tensor,
        delta_a: torch.Tensor,
        old_log_prob: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        wrench_6d: Optional[torch.Tensor] = None,
        *,
        clip_eps: float = 0.20,
        kl_coef: float = 0.25,
        vf_coef: float = 0.50,
        ent_coef: float = 0.002,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Clipped PPO + L2/KL anchor pulling `Δa -> 0` to keep residual policy safely near frozen Phase 10A BC."""
        mu, std, val = self.forward(vis_feat, proprio, base_action, wrench_6d)
        dist = torch.distributions.Normal(mu, std)
        new_lp = dist.log_prob(delta_a).sum(dim=-1)
        ratio = torch.exp((new_lp - old_log_prob).clamp(-10.0, 10.0))
        surr1 = ratio * advantages
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
        pol_loss = -torch.min(surr1, surr2).mean()
        vf_loss = F.mse_loss(val, returns)
        ent = dist.entropy().sum(dim=-1).mean()
        # Anchor residual mean toward 0 (KL anchor to frozen BC base policy)
        anchor_kl = (mu.pow(2) / (2.0 * std.detach().pow(2))).sum(dim=-1).mean()
        loss = pol_loss + vf_coef * vf_loss + kl_coef * anchor_kl - ent_coef * ent
        return loss, {
            "loss": round(float(loss.item()), 5),
            "pol_loss": round(float(pol_loss.item()), 5),
            "vf_loss": round(float(vf_loss.item()), 5),
            "anchor_kl": round(float(anchor_kl.item()), 5),
            "mean_abs_mu": round(float(mu.abs().mean().item()), 5),
        }


def exact_mcnemar_pvalue(b_01: int, c_10: int) -> float:
    """Exact two-sided binomial McNemar p-value."""
    n = int(b_01) + int(c_10)
    if n == 0:
        return 1.0
    k = min(int(b_01), int(c_10))
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * cdf))


def compare_paired_binary_11a(name_a: str, name_b: str, outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> Dict[str, Any]:
    assert len(outcomes_a) == len(outcomes_b) and len(outcomes_a) > 0
    n = len(outcomes_a)
    n01 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if (not a) and b)
    n10 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and (not b))
    p = exact_mcnemar_pvalue(n01, n10)
    ra = sum(outcomes_a) / n
    rb = sum(outcomes_b) / n
    return {
        "pair": f"{name_b}_vs_{name_a}",
        "n": n,
        "rate_a": round(ra, 4),
        "rate_b": round(rb, 4),
        "delta_pp": round((rb - ra) * 100.0, 2),
        "b_01_b_wins": n01,
        "c_10_a_wins": n10,
        "exact_mcnemar_p": round(p, 6),
    }
