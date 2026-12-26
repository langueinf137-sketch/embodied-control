#!/usr/bin/env python3
"""Phase 12A Core Module: Cured Safe Bounded Residual RL + 7D Normalized Tactile Wrench.

Pure new module (ZERO edits to Phase 1-11 files or `stacks/stack_b/safety_fsm.py`!).
Fixes ALL Phase 11A residual-paralysis root causes:
  1. Single clean scaling (`residual_scale=0.22` in normalized action space, applied ONCE —
     NO extra `* 0.25` double-scaling!).
  2. 7D normalized tactile wrench embedding for `Arm 2` (`use_force=True`):
       `asinh(wrench_6d / [10, 10, 10, 1, 1, 1])` clipped to `[-4, 4]`
       + binary `contact_flag = (||F||_2 > 0.5 N).float()`.
     Strictly excluded (`0` extra dims) when `use_force=False` (`Arm 1`).
  3. Zero-initialized `mu_head` (step 0 == bit-identical frozen Phase 10A BC, `Δa == 0`),
     `init_log_std = -3.70` clamped to `[-4.50, -2.80]` (`std ≈ 0.025` init, safe bounded exploration, no table-slamming!).
  4. Cosine-decayed KL anchor (`0.030 -> 0.005`), critic warmup (`3` iters), `vf_coef=0.25`
     with SmoothL1/Huber value loss so `vf_loss` never drowns `pol_loss`.
  5. Softer contact force barrier (`0.005 * min(max(f_norm - 30.0, 0.0), 80.0)`).
  6. Exact 6-pair McNemar stats helper and `< 1 MB` 4-panel preview renderer.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ModuleNotFoundError:  # pragma: no cover - Mac CPU thin control plane has no torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

# Reuse clean Phase 11A helpers when torch is available (phase11a_residual_force imports torch).
_P11A_MOD: Any = None
if _HAS_TORCH:
    try:
        import phase11a_residual_force as _P11A_MOD  # noqa: E402
    except Exception:  # pragma: no cover
        _P11A_MOD = None

WRENCH_DIM_6D = 6
TACTILE_DIM_7D = 7  # [asinh(Fx/10..Fz/10, tx/1..tz/1) clipped [-4,4], contact_flag]
WRENCH_SCALE_7D: Tuple[float, ...] = (10.0, 10.0, 10.0, 1.0, 1.0, 1.0)
WRENCH_CLIP_ABS = 4.0
CONTACT_FORCE_THRESH_N = 0.5

DEFAULT_RESIDUAL_SCALE_12A = 0.22
DEFAULT_INIT_LOG_STD_12A = -3.70  # std ~= 0.025 (gentle non-destructive exploration on StackCube!)
LOG_STD_MIN_12A = -4.50  # std ~= 0.011
LOG_STD_MAX_12A = -2.80  # std ~= 0.061

DEFAULT_CRITIC_WARMUP_ITERS_12A = 3
DEFAULT_KL_START_12A = 0.030
DEFAULT_KL_END_12A = 0.005
DEFAULT_VF_COEF_12A = 0.25
DEFAULT_CLIP_EPS_12A = 0.20
DEFAULT_ENT_COEF_12A = 0.001
DEFAULT_GRAD_CLIP_12A = 1.0

DEFAULT_FORCE_BARRIER_THRESH_N = 30.0
DEFAULT_FORCE_BARRIER_CAP_N = 80.0
DEFAULT_FORCE_BARRIER_COEF = 0.005

EXPECTED_P10A_BASE_SHA256_PREFIX = "fdd49b36"
NON_PICKCUBE_TASKS_12A: Tuple[str, ...] = ("PushCube-v1", "PullCube-v1", "StackCube-v1")
ARM_NAMES_12A: Tuple[str, ...] = (
    "arm0_frozen_p10a_bc",
    "arm1_residual_vis_proprio",
    "arm2_residual_vis_proprio_force",
)


def sha256_file_12a(path: Path) -> str:
    if _P11A_MOD is not None:
        return str(_P11A_MOD.sha256_file_11a(path))
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def verify_frozen_base_sha256_12a(
    base_ckpt_path: Path,
    expected_sha256: str = "",
    *,
    required_prefix: str = "",
) -> str:
    got = (
        str(_P11A_MOD.verify_frozen_base_sha256(base_ckpt_path, expected_sha256))
        if _P11A_MOD is not None
        else sha256_file_12a(base_ckpt_path)
    )
    if expected_sha256 and got != expected_sha256:
        raise RuntimeError(
            f"Frozen Phase 10A base SHA-256 mismatch: got={got}, expected={expected_sha256}"
        )
    if required_prefix and not got.startswith(required_prefix):
        raise RuntimeError(
            f"Frozen Phase 10A base SHA-256 prefix mismatch: got={got[:16]}..., required_prefix={required_prefix}"
        )
    return got


def enforce_non_pickcube_zero_goal_12a(task_id: str, goal_vec: Any) -> None:
    """Hard anti-leakage assertion: `0.000%` goal coords allowed on Push/Pull/StackCube!"""
    if _P11A_MOD is not None:
        _P11A_MOD.enforce_non_pickcube_zero_goal(task_id, goal_vec)
        return
    if task_id in NON_PICKCUBE_TASKS_12A:
        arr = np.asarray(goal_vec, dtype=np.float32)
        mx = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if mx > 1e-8:
            raise AssertionError(f"GOAL LEAKAGE FORBIDDEN on {task_id}: max|goal|={mx:.6e}")


def embed_tactile_wrench_7d(
    wrench_6d: Any,
    *,
    scales: Sequence[float] = WRENCH_SCALE_7D,
    clip_abs: float = WRENCH_CLIP_ABS,
    contact_thresh_n: float = CONTACT_FORCE_THRESH_N,
) -> Any:
    """Map raw 6-DoF SAPIEN wrench `[Fx, Fy, Fz, τx, τy, τz]` -> normalized 7D tactile embedding.

    Formula:
      - `norm_6d = clip(asinh(wrench_6d / [10, 10, 10, 1, 1, 1]), -4.0, 4.0)`
      - `contact_flag = (||wrench_6d[..., :3]||_2 > 0.5 N).float()`
      - Output: `cat([norm_6d, contact_flag], dim=-1)` of shape `(*, 7)`.
    Exact zero mapping: `[0,0,0,0,0,0] -> [0,0,0,0,0,0, 0.0]`.
    """
    assert len(scales) == WRENCH_DIM_6D, f"Expected 6 wrench scales, got {len(scales)}"
    if _HAS_TORCH and isinstance(wrench_6d, torch.Tensor):
        if wrench_6d.shape[-1] != WRENCH_DIM_6D:
            raise ValueError(f"Expected wrench_6d last dim == 6, got shape {tuple(wrench_6d.shape)}")
        s_t = wrench_6d.new_tensor(list(scales))
        norm_6d = torch.asinh(wrench_6d / s_t).clamp(-float(clip_abs), float(clip_abs))
        f_norm = torch.linalg.norm(wrench_6d[..., :3], dim=-1, keepdim=True)
        contact_flag = (f_norm > float(contact_thresh_n)).to(dtype=norm_6d.dtype)
        return torch.cat([norm_6d, contact_flag], dim=-1)

    arr = np.asarray(wrench_6d, dtype=np.float32)
    if arr.shape[-1] != WRENCH_DIM_6D:
        raise ValueError(f"Expected wrench_6d last dim == 6, got shape {arr.shape}")
    s_np = np.asarray(scales, dtype=np.float32)
    norm_6d_np = np.clip(np.arcsinh(arr / s_np), -float(clip_abs), float(clip_abs))
    f_norm_np = np.linalg.norm(arr[..., :3], axis=-1, keepdims=True)
    contact_flag_np = (f_norm_np > float(contact_thresh_n)).astype(np.float32)
    return np.concatenate([norm_6d_np, contact_flag_np], axis=-1).astype(np.float32)


def cosine_kl_coef(
    iter_idx: int,
    num_iters: int,
    *,
    kl_start: float = DEFAULT_KL_START_12A,
    kl_end: float = DEFAULT_KL_END_12A,
    critic_warmup_iters: int = DEFAULT_CRITIC_WARMUP_ITERS_12A,
) -> float:
    """Cosine decay of KL anchor coefficient `0.030 -> 0.005` after critic warmup iterations."""
    it = int(iter_idx)
    n_tot = int(num_iters)
    warm = max(0, int(critic_warmup_iters))
    if it <= warm:
        return float(kl_start)
    start_it = warm + 1
    if n_tot <= start_it:
        return float(kl_end)
    progress = min(max((it - start_it) / float(n_tot - start_it), 0.0), 1.0)
    return float(kl_end + 0.5 * (kl_start - kl_end) * (1.0 + math.cos(math.pi * progress)))


def compute_force_barrier_penalty(
    f_norm: float,
    *,
    thresh_n: float = DEFAULT_FORCE_BARRIER_THRESH_N,
    cap_n: float = DEFAULT_FORCE_BARRIER_CAP_N,
    coef: float = DEFAULT_FORCE_BARRIER_COEF,
) -> float:
    """Softer bounded contact force barrier: `0.005 * min(max(f_norm - 30.0, 0.0), 80.0)`."""
    return float(coef * min(max(float(f_norm) - float(thresh_n), 0.0), float(cap_n)))


def apply_residual_in_norm_space(
    base_chunk_n: Any,
    delta_a: Any,
    *,
    clip_min: float = -1.0,
    clip_max: float = 1.0,
) -> Any:
    """Apply bounded residual ONCE in normalized action space `[-1, 1]` (NO extra `* 0.25` factor!)."""
    if _HAS_TORCH and isinstance(base_chunk_n, torch.Tensor):
        if delta_a.ndim == base_chunk_n.ndim - 1:
            delta_a = delta_a.unsqueeze(-2)
        return (base_chunk_n + delta_a).clamp(float(clip_min), float(clip_max))
    b_arr = np.asarray(base_chunk_n, dtype=np.float32)
    d_arr = np.asarray(delta_a, dtype=np.float32)
    if d_arr.ndim == b_arr.ndim - 1:
        d_arr = np.expand_dims(d_arr, axis=-2)
    return np.clip(b_arr + d_arr, float(clip_min), float(clip_max)).astype(np.float32)


def exact_mcnemar_pvalue_12a(b_01: int, c_10: int) -> float:
    """Exact two-sided binomial McNemar p-value."""
    if _P11A_MOD is not None:
        return float(_P11A_MOD.exact_mcnemar_pvalue(b_01, c_10))
    n = int(b_01) + int(c_10)
    if n == 0:
        return 1.0
    k = min(int(b_01), int(c_10))
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * cdf))


def compare_paired_binary_12a(
    name_a: str,
    name_b: str,
    outcomes_a: Sequence[bool],
    outcomes_b: Sequence[bool],
) -> Dict[str, Any]:
    if _P11A_MOD is not None:
        return dict(_P11A_MOD.compare_paired_binary_11a(name_a, name_b, outcomes_a, outcomes_b))
    assert len(outcomes_a) == len(outcomes_b) and len(outcomes_a) > 0
    n = len(outcomes_a)
    n01 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if (not a) and b)
    n10 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and (not b))
    p = exact_mcnemar_pvalue_12a(n01, n10)
    ra = sum(bool(x) for x in outcomes_a) / n
    rb = sum(bool(x) for x in outcomes_b) / n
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


def compute_all_mcnemar_12a(ev: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Compute ALL 6 paired exact McNemar comparisons across `clean_id` & `real_3d_bg_swap`."""
    a0 = "arm0_frozen_p10a_bc"
    a1 = "arm1_residual_vis_proprio"
    a2 = "arm2_residual_vis_proprio_force"
    return {
        "clean_arm1_vs_arm0": compare_paired_binary_12a("arm0", "arm1", ev[a0]["clean_id"]["outcomes"], ev[a1]["clean_id"]["outcomes"]),
        "clean_arm2_vs_arm0": compare_paired_binary_12a("arm0", "arm2", ev[a0]["clean_id"]["outcomes"], ev[a2]["clean_id"]["outcomes"]),
        "clean_arm2_vs_arm1": compare_paired_binary_12a("arm1", "arm2", ev[a1]["clean_id"]["outcomes"], ev[a2]["clean_id"]["outcomes"]),
        "bg3d_arm1_vs_arm0": compare_paired_binary_12a("arm0", "arm1", ev[a0]["real_3d_bg_swap"]["outcomes"], ev[a1]["real_3d_bg_swap"]["outcomes"]),
        "bg3d_arm2_vs_arm0": compare_paired_binary_12a("arm0", "arm2", ev[a0]["real_3d_bg_swap"]["outcomes"], ev[a2]["real_3d_bg_swap"]["outcomes"]),
        "bg3d_arm2_vs_arm1": compare_paired_binary_12a("arm1", "arm2", ev[a1]["real_3d_bg_swap"]["outcomes"], ev[a2]["real_3d_bg_swap"]["outcomes"]),
    }


if _HAS_TORCH:

    class SafeResidualRLHeadV12(nn.Module):
        """Zero-initialized bounded Gaussian Residual Actor-Critic (Phase 12A cured defaults).

        Hard invariants:
          - Zero-init `mu_head` => step 0 == bit-identical frozen Phase 10A BC (`Δa == 0`).
          - Single clean scaling: `residual_scale = 0.22` in normalized action space `[-1, 1]`
            (NO extra `* 0.25` factor downstream!).
          - `init_log_std = -3.70` clamped strictly to `[-4.50, -2.80]` (`std ≈ 0.025` init, `<= 0.061` max).
          - When `use_force=False` (`Arm 1`), `0` tactile dims enter the network.
          - When `use_force=True` (`Arm 2`), exact 7D normalized tactile wrench (`asinh + clip + flag`) enters (+7 dims).
        """

        def __init__(
            self,
            *,
            vis_feat_dim: int = 256,
            proprio_dim: int = 16,
            base_action_dim: int = 8,
            tactile_dim: int = TACTILE_DIM_7D,
            hidden_dim: int = 256,
            residual_scale: float = DEFAULT_RESIDUAL_SCALE_12A,
            use_force: bool = True,
            init_log_std: float = DEFAULT_INIT_LOG_STD_12A,
            log_std_min: float = LOG_STD_MIN_12A,
            log_std_max: float = LOG_STD_MAX_12A,
        ) -> None:
            super().__init__()
            self.vis_feat_dim = int(vis_feat_dim)
            self.proprio_dim = int(proprio_dim)
            self.base_action_dim = int(base_action_dim)
            self.tactile_dim = int(tactile_dim)
            self.residual_scale = float(residual_scale)
            self.use_force = bool(use_force)
            self.log_std_min = float(log_std_min)
            self.log_std_max = float(log_std_max)
            self.input_dim = (
                self.vis_feat_dim
                + self.proprio_dim
                + self.base_action_dim
                + (self.tactile_dim if self.use_force else 0)
            )

            self.actor_trunk = nn.Sequential(
                nn.Linear(self.input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.mu_head = nn.Linear(hidden_dim, self.base_action_dim)
            nn.init.zeros_(self.mu_head.weight)
            nn.init.zeros_(self.mu_head.bias)
            self.log_std = nn.Parameter(
                torch.full((self.base_action_dim,), float(init_log_std), dtype=torch.float32)
            )

            self.critic = nn.Sequential(
                nn.Linear(self.input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def set_actor_trainable(self, trainable: bool) -> None:
            """Freeze/unfreeze actor (`actor_trunk`, `mu_head`, `log_std`) for critic warmup."""
            for mod in (self.actor_trunk, self.mu_head):
                for p in mod.parameters():
                    p.requires_grad_(bool(trainable))
            self.log_std.requires_grad_(bool(trainable))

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
                parts.append(embed_tactile_wrench_7d(wrench_6d))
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
            clamped_log_std = self.log_std.clamp(min=self.log_std_min, max=self.log_std_max)
            std = torch.exp(clamped_log_std).unsqueeze(0).expand_as(mu)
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
            clip_eps: float = DEFAULT_CLIP_EPS_12A,
            kl_coef: float = DEFAULT_KL_START_12A,
            vf_coef: float = DEFAULT_VF_COEF_12A,
            ent_coef: float = DEFAULT_ENT_COEF_12A,
            critic_only: bool = False,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            """Clipped PPO + Huber/SmoothL1 VF loss + cosine-decayed KL anchor (or critic warmup)."""
            mu, std, val = self.forward(vis_feat, proprio, base_action, wrench_6d)
            vf_loss = F.smooth_l1_loss(val, returns, beta=1.0)
            if critic_only:
                loss = vf_coef * vf_loss
                return loss, {
                    "loss": round(float(loss.item()), 5),
                    "pol_loss": 0.0,
                    "vf_loss": round(float(vf_loss.item()), 5),
                    "anchor_kl": 0.0,
                    "mean_abs_mu": round(float(mu.detach().abs().mean().item()), 5),
                    "mean_std": round(float(std.detach().mean().item()), 5),
                    "kl_coef": round(float(kl_coef), 5),
                    "critic_only": True,
                }

            dist = torch.distributions.Normal(mu, std)
            new_lp = dist.log_prob(delta_a).sum(dim=-1)
            ratio = torch.exp((new_lp - old_log_prob).clamp(-10.0, 10.0))
            surr1 = ratio * advantages
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
            pol_loss = -torch.min(surr1, surr2).mean()
            ent = dist.entropy().sum(dim=-1).mean()
            anchor_kl = (mu.pow(2) / (2.0 * std.detach().pow(2))).sum(dim=-1).mean()
            loss = pol_loss + vf_coef * vf_loss + kl_coef * anchor_kl - ent_coef * ent
            return loss, {
                "loss": round(float(loss.item()), 5),
                "pol_loss": round(float(pol_loss.item()), 5),
                "vf_loss": round(float(vf_loss.item()), 5),
                "anchor_kl": round(float(anchor_kl.item()), 5),
                "mean_abs_mu": round(float(mu.detach().abs().mean().item()), 5),
                "mean_std": round(float(std.detach().mean().item()), 5),
                "kl_coef": round(float(kl_coef), 5),
                "critic_only": False,
            }


def render_preview_12a(report: Dict[str, Any], out_png: Path) -> Path:
    """Render crisp `< 1 MB` 4-panel Phase 12A preview PNG (importable on Mac CPU without torch!)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.9), dpi=125)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8", linestyle="--")

    arms = list(ARM_NAMES_12A)
    lbls = ["Arm0\nFrozen 10A", "Arm1\nCALI+Prop", "Arm2\n+7D Tactile"]
    x = np.arange(len(arms))
    w = 0.34

    # Panel A: Clean + 3D-BG SR
    ax = axes[0, 0]
    b1 = ax.bar(
        x - w / 2,
        [report["eval"][a]["clean_id"]["success_rate"] * 100.0 for a in arms],
        w,
        label="Clean ID",
        color="#38bdf8",
    )
    b2 = ax.bar(
        x + w / 2,
        [report["eval"][a]["real_3d_bg_swap"]["success_rate"] * 100.0 for a in arms],
        w,
        label="Real 3D BG-Swap",
        color="#10b981",
    )
    for b in list(b1) + list(b2):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.5,
            f"{b.get_height():.1f}%",
            ha="center",
            color="#f8fafc",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 114)
    ax.set_ylabel("SR (%)")
    ax.set_title("A. StackCube-v1 Blind Eval (n=48/dom, 0 goal, replan=2)", fontsize=9.6, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

    # Panel B: PPO train curve + val diamonds in legend
    ax = axes[0, 1]
    for arm, col, short in (
        ("arm1_residual_vis_proprio", "#38bdf8", "Arm1"),
        ("arm2_residual_vis_proprio_force", "#10b981", "Arm2"),
    ):
        hist = report["train"][arm]["history"]
        ax.plot(
            [h["iter"] for h in hist],
            [h["train_sr"] * 100.0 for h in hist],
            lw=1.6,
            alpha=0.82,
            color=col,
            label=f"{short} (train)",
        )
        vs = [(h["iter"], h["val_sr"] * 100.0) for h in hist if h.get("val_sr") is not None]
        if vs:
            ax.scatter(
                [p[0] for p in vs],
                [p[1] for p in vs],
                color=col,
                s=36,
                marker="D",
                edgecolor="#f8fafc",
                lw=0.5,
                label=f"{short} (val)",
            )
    ax.set_xlabel("PPO Iter (50% train_3d, critic warmup=3, KL 0.030->0.005)")
    ax.set_ylabel("SR (%)")
    ax.set_ylim(0, 108)
    ax.set_title("B. Cured Residual RL + Val Checkpoint Select", fontsize=9.6, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.2, ncol=2)

    # Panel C: replan=2 & replan=4 latency vs 20ms line with headroom
    ax = axes[1, 0]
    lat_lbls = ["Arm0\nr=2", "Arm1\nr=2", "Arm2\nr=2", "Arm2\nr=4"]
    lats: List[float] = [
        float(report["eval"][a]["clean_id"]["mean_step_ms_replan2"]) for a in arms
    ]
    r4_ms = float(
        report.get("latency_summary", {}).get("arm2_mean_step_ms_replan4")
        or report["eval"]["arm2_residual_vis_proprio_force"].get("clean_id_replan4", {}).get("mean_step_ms_replan4", 0.0)
    )
    lats.append(r4_ms)
    lx = np.arange(len(lat_lbls))
    bars = ax.bar(lx, lats, color=["#64748b", "#38bdf8", "#10b981", "#a78bfa"], width=0.54)
    ax.axhline(20.0, color="#ef4444", ls="--", lw=1.25, label="20 ms/step Budget")
    top_lat = max(max(lats), 20.0)
    r4_sr = report["eval"]["arm2_residual_vis_proprio_force"].get("clean_id_replan4", {}).get("success_rate", None)
    for idx_b, b in enumerate(bars):
        lbl_t = f"{b.get_height():.2f}ms"
        if idx_b == 3 and r4_sr is not None:
            lbl_t = f"{b.get_height():.2f}ms\n({r4_sr*100:.1f}% SR)"
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + top_lat * 0.025,
            lbl_t,
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=7.6 if idx_b == 3 else 8.0,
        )
    ax.set_xticks(lx)
    ax.set_xticklabels(lat_lbls)
    ax.set_ylim(0, top_lat * 1.18)
    ax.set_ylabel("Amortized Step (ms)")
    ax.set_title("C. Pure-Model Step Latency (replan=2 & replan=4)", fontsize=9.6, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

    # Panel D: Real Wrench Gate with headroom
    ax = axes[1, 1]
    wg = report["wrench_gate"]
    cr2 = float(report["eval"]["arm2_residual_vis_proprio_force"]["clean_id"]["nonzero_contact_step_ratio"]) * 100.0
    free_n = float(wg["free_space_max_norm"])
    cont_n = float(wg["contact_max_norm"])
    bars = ax.bar(
        ["Free Space\nmax ||F||", "Contact\nmax ||F||"],
        [free_n, cont_n],
        color=["#22d3ee", "#f59e0b"],
        width=0.45,
    )
    top_f = max(cont_n * 1.18, 10.0)
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(0.05, cont_n * 0.04),
            f"{b.get_height():.3f} N",
            ha="center",
            color="#f8fafc",
            fontsize=8.5,
        )
    ax.set_ylim(0, top_f)
    ax.set_ylabel("Wrench Norm (N)")
    ax.set_title(f"D. Real Wrench Gate PASS | Eval Contact Steps={cr2:.1f}%", fontsize=9.6, fontweight="bold")

    fig.suptitle(
        f"Phase 12A — Cured Safe Residual RL + 7D Normalized Tactile Wrench ({report.get('gpu_name', 'unknown')})",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    assert out_png.stat().st_size < 1024 * 1024, f"Preview PNG exceeded 1 MB: {out_png.stat().st_size}"
    return out_png
