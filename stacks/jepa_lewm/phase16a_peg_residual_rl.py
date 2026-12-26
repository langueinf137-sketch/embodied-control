#!/usr/bin/env python3
"""Phase 16A (PEG-16): Online Non-Privileged Residual PPO on Frozen DexPrism+CoWM+Admittance Base for PegInsertionSide-v1.

Pure additive Phase 16A module (ZERO edits to Phase 0-15 files or `stacks/stack_b/safety_fsm.py`).
Breaks the Phase 15A `PegInsertionSide-v1` `0/24` blind SR barrier while preserving the proven
`-36..-50 N` closed-loop Cartesian admittance contact-force reduction:
  1. Stage A (Train-Only `< 8000` 160-Demo BC Base):
       - Reuses read-only `JacobianImpedancePegExpert` (`uses_mplib=False`, `uses_toppra=False`,
         `local=True + R_tcp`, `-hx` box entrance) from `phase14a_peg_expert.py` and
         `DualViewSpatialFeatureExtractor15A`, `build_dexprism_cowm_policy_15a`,
         `CartesianAdmittanceFilter15A`, `LeWMOnlineResidualCalibrator15A`, and
         `TemporalChunkEnsemble15A` from `phase15a_peg_policy.py`.
       - Trains the two paired DexPrism+CoWM bases (`dexprism_cowm_vision` and
         `dexprism_cowm_ft_admittance`) strictly on `seed 4000..4219 < 8000`, and calls
         `strip_privileged_modules_for_deploy()` on BOTH BEFORE any online RL or blind eval.
  2. Stage B (Online Closed-Loop Non-Privileged Residual PPO on Frozen Admittance Base, STRICTLY `seed < 8000`):
       - Freezes `pol_dp_ft` (`deploy_stripped == True`) and attaches zero-initialized lightweight
         Gaussian Residual PPO policy `PegAdmittanceResidualPPO16A`:
           * Obs (97D, 100% non-privileged): `[vis_proj_64d, proprio_18d, w7_noisy, base_act_8d]`
             with `assert_non_privileged_obs` enforced on every step (ZERO 3D peg/hole GT!).
           * Output: `delta_a_rl = 0.14 * tanh(u)` (arm 7D + gripper residual) added onto frozen
             DexPrism+CoWM base action, THEN filtered through `CartesianAdmittanceFilter15A`
             before `env.step(act_final)`.
           * Reward (training-only simulator dense reward): ManiSkill 3 native `PegInsertionSide-v1`
             `reward_mode="dense"` `rew` minus force-safety penalty `0.005 * max(0.0, f_norm - 20.0)`
             minus action-smoothness penalty `0.02 * mean(delta_a_rl^2)`.
           * Stability guards: log-ratio clamp `[-15.0, 15.0]` before `exp`, `init_log_std = -2.3`
             (`std ~ 0.10`), bounded rollout budget (`default --peg-rl-steps 16000` on train seeds
             `5000..5999 < 8000`).
  3. Stage C (3-Arm Strictly Paired Blind Evaluation on `seed 8000..8023`, `n = 24`):
       - Arm A: `dexprism_cowm_vision`
       - Arm B: `dexprism_cowm_ft_admittance`
       - Arm C: `dexprism_ft_admittance_res_rl`
       - Full-precision exact McNemar `p` (`exact_mcnemar_16a` / `format_exact_p_16a`, NEVER rounded
         to `0.0`!) and full-precision exact `scipy.stats.wilcoxon(..., method="exact")`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    NoisyWristFTSensor,
    assert_non_privileged_obs,
)
from phase14a_peg_expert import (  # noqa: E402
    JacobianImpedancePegExpert,
    _apply_peg_physics_dr,
    _extract_bool_flag,
    assert_peg_seed_isolation,
    extract_sapien_peg_snapshot,
    fmt_wilson_14a,
    verify_sapien_tcp_jacobian_fd,
)
from phase15a_peg_policy import (  # noqa: E402
    DEFAULT_CHUNK_SIZE_15A,
    DEFAULT_COWM_SELECTION_K_15A,
    DEFAULT_FLOW_EULER_STEPS_15A,
    DEFAULT_LATENT_DIM_15A,
    DEFAULT_PRIV_STATE_DIM_15A,
    DEFAULT_REPLAN_EVERY_15A,
    DEFAULT_SPATIAL_GRID_15A,
    DEFAULT_SPATIAL_PROJ_DIM_15A,
    DEXPRISM_LAMBDA_ALIGN_15A,
    DEXPRISM_LAMBDA_PRIV_15A,
    DEXPRISM_LAMBDA_RES_15A,
    PEG_VAL_SEEDS_15A,
    AdmittanceConfig15A,
    CartesianAdmittanceFilter15A,
    DualViewSpatialFeatureExtractor15A,
    LeWMOnlineResidualCalibrator15A,
    PureCPUMockDualViewPegEnv,
    PureNumPyDexPrismCoWMModel15A,
    TemporalChunkEnsemble15A,
    _compute_world_tcp_jacobian_non_privileged,
    _extract_proprio_18d,
    _extract_train_only_priv_rel_state,
    build_dexprism_chunk_dataset_15a,
    build_dexprism_cowm_policy_15a,
    clip_relative_chunk_to_action_bounds_15a,
    cowm_infer_action_chunk_15a,
    exact_wilcoxon_15a,
    extract_dual_view_rgb_15a,
)

# Strictly isolated train (< 8000), online RL (< 8000), val (< 8000), and blind (>= 8000) seed pools
PEG_DEMO_SEEDS_16A: List[int] = list(range(4000, 4220))       # strictly < 8000!
PEG_RL_TRAIN_SEEDS_16A: List[int] = list(range(5000, 6000))   # 5000..5999 strictly < 8000!
PEG_VAL_SEEDS_16A: List[int] = list(PEG_VAL_SEEDS_15A)        # 7800..7815 strictly < 8000!
PEG_BLIND_SEEDS_16A: List[int] = list(range(8000, 8048))      # 8000..8023 for n=24 (>= 8000!)

RESIDUAL_VIS_PROJ_DIM_16A: int = 64
RESIDUAL_PROPRIO_DIM_16A: int = 18
RESIDUAL_WRENCH_DIM_16A: int = 7
RESIDUAL_BASE_ACT_DIM_16A: int = 8
RESIDUAL_OBS_DIM_16A: int = (
    RESIDUAL_VIS_PROJ_DIM_16A
    + RESIDUAL_PROPRIO_DIM_16A
    + RESIDUAL_WRENCH_DIM_16A
    + RESIDUAL_BASE_ACT_DIM_16A
)  # 97D strictly non-privileged!
RESIDUAL_ACT_DIM_16A: int = 8
RESIDUAL_ACTION_SCALE_16A: float = 0.14
RESIDUAL_INIT_LOG_STD_16A: float = -2.3
RESIDUAL_LOG_STD_MIN_16A: float = -4.0
RESIDUAL_LOG_STD_MAX_16A: float = -0.5
PPO_LOG_RATIO_CLAMP_16A: float = 15.0
FORCE_PENALTY_THRESH_N_16A: float = 20.0
FORCE_PENALTY_COEFF_16A: float = 0.005
ACTION_SMOOTH_COEFF_16A: float = 0.02
DEFAULT_PEG_RL_STEPS_16A: int = 16000


# ---------------------------------------------------------------------------
# Phase 15A P2-1 Fix: Full-Precision Exact McNemar & Wilcoxon Formatters
# ---------------------------------------------------------------------------

def format_exact_p_16a(p: float) -> str:
    """Format exact p-value cleanly in scientific notation when < 1e-3 (NEVER rounded to 0.0!)."""
    pv = float(p)
    if not math.isfinite(pv):
        return "nan"
    pv = max(0.0, min(1.0, pv))
    if pv == 0.0:
        return "0"
    if pv < 1e-3:
        s = f"{pv:.2e}"
        mant, exp = s.split("e")
        return f"{mant}e{int(exp)}"
    if pv >= 0.99995:
        return "1.0"
    return f"{pv:.4f}"


def exact_mcnemar_16a(a: Sequence[int], b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test preserving FULL float precision (NEVER `round(..., 6) -> 0.0`!)."""
    a_list = [int(bool(x)) for x in a]
    b_list = [int(bool(y)) for y in b]
    if len(a_list) != len(b_list):
        raise ValueError(f"Paired outcome lengths mismatch: {len(a_list)} vs {len(b_list)}")
    b01 = sum(1 for x, y in zip(a_list, b_list) if (not x) and y)
    c10 = sum(1 for x, y in zip(a_list, b_list) if x and (not y))
    tot = b01 + c10
    p = 1.0 if tot == 0 else float(stats.binomtest(min(b01, c10), n=tot, p=0.5, alternative="two-sided").pvalue)
    return {
        "a_only": int(c10),
        "b_only": int(b01),
        "p_value": float(p),
        "p_value_str": format_exact_p_16a(p),
    }


def exact_wilcoxon_16a(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Exact paired Wilcoxon signed-rank test (`method='exact'`) preserving full float precision."""
    arr_a = np.asarray(a, dtype=np.float64).reshape(-1)
    arr_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must match in length: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.size == 0:
        return {
            "mean_diff_n": 0.0,
            "median_diff_n": 0.0,
            "n_pairs": 0,
            "n_nonzero": 0,
            "method": "exact",
            "p_value": 1.0,
            "p_value_str": "1.0",
        }

    diffs = arr_a - arr_b
    nz = diffs[np.abs(diffs) > 1e-12]
    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    if nz.size == 0:
        return {
            "mean_diff_n": round(mean_d, 4),
            "median_diff_n": round(med_d, 4),
            "n_pairs": int(arr_a.size),
            "n_nonzero": 0,
            "method": "exact",
            "p_value": 1.0,
            "p_value_str": "1.0",
        }

    method_used = "exact"
    try:
        res = stats.wilcoxon(
            arr_a,
            arr_b,
            zero_method="wilcox",
            alternative="two-sided",
            method="exact",
        )
        p_val = float(res.pvalue)
        if not math.isfinite(p_val):
            raise ValueError("Non-finite exact wilcoxon p-value")
    except Exception:
        method_used = "approx_ties_fallback"
        try:
            res = stats.wilcoxon(
                arr_a,
                arr_b,
                zero_method="wilcox",
                alternative="two-sided",
                method="approx",
            )
            p_val = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
        except Exception:
            p_val = 1.0

    p_clamped = float(np.clip(p_val, 0.0, 1.0))
    return {
        "mean_diff_n": round(mean_d, 4),
        "median_diff_n": round(med_d, 4),
        "n_pairs": int(arr_a.size),
        "n_nonzero": int(nz.size),
        "method": method_used,
        "p_value": p_clamped,
        "p_value_str": format_exact_p_16a(p_clamped),
    }


# ---------------------------------------------------------------------------
# Strict Seed Firewall & Non-Privileged Residual Obs / Reward Helpers
# ---------------------------------------------------------------------------

def assert_peg_16a_seed_isolation(
    demo_seeds: Sequence[int],
    rl_train_seeds: Sequence[int],
    blind_seeds: Sequence[int],
    *,
    val_seeds: Sequence[int] = PEG_VAL_SEEDS_16A,
) -> None:
    """Hard seed-firewall: demo/rl_train/val MUST be strictly < 8000, blind MUST be >= 8000, zero overlap."""
    d_s = [int(s) for s in demo_seeds]
    r_s = [int(s) for s in rl_train_seeds]
    b_s = [int(s) for s in blind_seeds]
    v_s = [int(s) for s in val_seeds]
    if not d_s or not r_s or not b_s:
        raise AssertionError("demo_seeds, rl_train_seeds, and blind_seeds must all be non-empty")
    if max(d_s) >= 8000:
        raise AssertionError(f"Demo seed leakage: max(demo_seeds)={max(d_s)} >= 8000")
    if max(r_s) >= 8000:
        raise AssertionError(f"RL train seed leakage: max(rl_train_seeds)={max(r_s)} >= 8000")
    if v_s and max(v_s) >= 8000:
        raise AssertionError(f"Val seed leakage: max(val_seeds)={max(v_s)} >= 8000")
    if min(b_s) < 8000:
        raise AssertionError(f"Blind seed invalid: min(blind_seeds)={min(b_s)} < 8000")
    assert_peg_seed_isolation(d_s + r_s, b_s, val_seeds=v_s)


class FixedVisualProjector64D:
    """Deterministic orthonormal projection from L2-normalized visual latent `z_vis` -> `vis_proj_64d`."""

    def __init__(self, in_dim: int = DEFAULT_LATENT_DIM_15A, out_dim: int = RESIDUAL_VIS_PROJ_DIM_16A, seed: int = 16001) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        rng = np.random.default_rng(int(seed))
        raw = rng.standard_normal((self.in_dim, self.out_dim)).astype(np.float64)
        q_mat, _ = np.linalg.qr(raw, mode="reduced")
        self._w = q_mat.astype(np.float32)

    def project(self, z_vis: np.ndarray) -> np.ndarray:
        z = np.asarray(z_vis, dtype=np.float32).reshape(-1)
        if z.shape[0] < self.in_dim:
            z = np.pad(z, (0, self.in_dim - z.shape[0]))
        elif z.shape[0] > self.in_dim:
            z = z[: self.in_dim]
        proj = z @ self._w
        norm = float(np.linalg.norm(proj))
        return (proj / max(norm, 1e-8)).astype(np.float32)


def build_residual_rl_obs_16a(
    vis_proj_64d: np.ndarray,
    proprio_18d: np.ndarray,
    w7_noisy: np.ndarray,
    base_act_8d: np.ndarray,
    *,
    base_rgb: Optional[np.ndarray] = None,
    wrist_rgb: Optional[np.ndarray] = None,
    instruction: str = "Insert the peg into the side hole.",
) -> np.ndarray:
    """Build 100% strictly non-privileged 97D residual PPO observation vector and enforce `assert_non_privileged_obs`."""
    vp64 = np.asarray(vis_proj_64d, dtype=np.float32).reshape(RESIDUAL_VIS_PROJ_DIM_16A)
    prop = np.asarray(proprio_18d, dtype=np.float32).reshape(RESIDUAL_PROPRIO_DIM_16A)
    w7 = np.asarray(w7_noisy, dtype=np.float32).reshape(RESIDUAL_WRENCH_DIM_16A)
    ba8 = np.asarray(base_act_8d, dtype=np.float32).reshape(RESIDUAL_BASE_ACT_DIM_16A)

    obs_pkg: Dict[str, Any] = {
        "proprio": prop,
        "wrench_7d_noisy": w7,
        "instruction": str(instruction),
        "nominal_camera_meta": {"fovy_deg": 60.0},
    }
    if base_rgb is not None:
        obs_pkg["base_rgb"] = base_rgb
    if wrist_rgb is not None:
        obs_pkg["wrist_rgb"] = wrist_rgb
    assert_non_privileged_obs(obs_pkg)

    vec = np.concatenate([vp64, prop, w7, ba8], axis=0).astype(np.float32)
    if not np.all(np.isfinite(vec)):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return vec


def compute_peg_rl_reward_16a(
    env_dense_rew: float,
    f_norm_n: float,
    delta_a_rl: np.ndarray,
) -> Tuple[float, float, float]:
    """Training-only reward: ManiSkill 3 native dense reward minus force-safety & action-smoothness penalties."""
    d_arr = np.asarray(delta_a_rl, dtype=np.float64).reshape(-1)
    force_pen = float(FORCE_PENALTY_COEFF_16A) * max(0.0, float(f_norm_n) - float(FORCE_PENALTY_THRESH_N_16A))
    smooth_pen = float(ACTION_SMOOTH_COEFF_16A) * float(np.mean(d_arr * d_arr))
    r_tot = float(env_dense_rew) - force_pen - smooth_pen
    if not math.isfinite(r_tot):
        r_tot = 0.0
    return r_tot, force_pen, smooth_pen


def compute_gae_returns_16a(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation `(advantages, returns)` cleanly in float32."""
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    d = np.asarray(dones, dtype=np.float64).reshape(-1)
    n = int(r.shape[0])
    adv = np.zeros(n, dtype=np.float64)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_non_term = 1.0 - d[t]
        next_val = float(last_value) if t == n - 1 else v[t + 1]
        delta = r[t] + float(gamma) * next_val * next_non_term - v[t]
        last_gae = delta + float(gamma) * float(gae_lambda) * next_non_term * last_gae
        adv[t] = last_gae
    rets = adv + v
    return adv.astype(np.float32), rets.astype(np.float32)


# ---------------------------------------------------------------------------
# Zero-Initialized Lightweight Gaussian Residual PPO (`PegAdmittanceResidualPPO16A`)
# ---------------------------------------------------------------------------

@dataclass
class ResidualPPOConfig16A:
    obs_dim: int = RESIDUAL_OBS_DIM_16A
    act_dim: int = RESIDUAL_ACT_DIM_16A
    hidden_dim: int = 128
    action_scale: float = RESIDUAL_ACTION_SCALE_16A
    init_log_std: float = RESIDUAL_INIT_LOG_STD_16A
    log_std_min: float = RESIDUAL_LOG_STD_MIN_16A
    log_std_max: float = RESIDUAL_LOG_STD_MAX_16A
    log_ratio_clamp: float = PPO_LOG_RATIO_CLAMP_16A
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.005
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 128
    rollout_steps: int = 512
    target_kl: float = 0.05


def build_peg_residual_ppo_16a(cfg: Optional[ResidualPPOConfig16A] = None) -> Any:
    """Build PyTorch `PegAdmittanceResidualPPO16A` (strict zero-init `mu_head`, `init_log_std=-2.3`, ZERO `nn.Tanh()`)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    c = cfg or ResidualPPOConfig16A()

    class PegAdmittanceResidualPPO16A(nn.Module):
        """Zero-initialized lightweight Gaussian Residual PPO over frozen DexPrism+CoWM+Admittance base."""

        def __init__(self) -> None:
            super().__init__()
            self.cfg = c
            self.obs_dim = int(c.obs_dim)
            self.act_dim = int(c.act_dim)
            self.action_scale = float(c.action_scale)
            self.log_std_min = float(c.log_std_min)
            self.log_std_max = float(c.log_std_max)
            self.log_ratio_clamp = float(c.log_ratio_clamp)

            # Running non-privileged observation normalization buffers
            self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
            self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

            self.actor_net = nn.Sequential(
                nn.Linear(self.obs_dim, int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(c.hidden_dim), int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
            )
            self.mu_head = nn.Linear(int(c.hidden_dim), self.act_dim)
            # STRICT ZERO-INIT: guarantees delta_a_rl == 0.0 identically at initialization (Arm C == Arm B)!
            nn.init.zeros_(self.mu_head.weight)
            nn.init.zeros_(self.mu_head.bias)

            self.log_std = nn.Parameter(
                torch.full((self.act_dim,), float(c.init_log_std), dtype=torch.float32)
            )

            self.critic_net = nn.Sequential(
                nn.Linear(self.obs_dim, int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(c.hidden_dim), int(c.hidden_dim)),
                nn.LayerNorm(int(c.hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(c.hidden_dim), 1),
            )

        def set_obs_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
            m = torch.from_numpy(np.asarray(mean, dtype=np.float32).reshape(self.obs_dim)).to(self.obs_mean.device)
            s = torch.from_numpy(
                np.maximum(np.asarray(std, dtype=np.float32).reshape(self.obs_dim), 1e-3)
            ).to(self.obs_std.device)
            self.obs_mean.copy_(m)
            self.obs_std.copy_(s)

        def _norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.clamp((obs.float() - self.obs_mean) / torch.clamp(self.obs_std, min=1e-3), -10.0, 10.0)

        def forward_actor_critic(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = self._norm_obs(obs)
            h_a = self.actor_net(x)
            mu = self.mu_head(h_a)
            log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max).expand_as(mu)
            val = self.critic_net(x).squeeze(-1)
            return mu, log_std, val

        def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
            """Deterministic deployment residual: `delta_a_rl = 0.14 * torch.tanh(mu_rl)`."""
            mu, _, _ = self.forward_actor_critic(obs)
            return self.action_scale * torch.tanh(mu)

        @torch.no_grad()
        def sample_action(
            self,
            obs_1: torch.Tensor,
            *,
            deterministic: bool = False,
            generator: Optional[torch.Generator] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return `(delta_a_rl, u_raw, log_prob, value)` for PPO rollout collection."""
            mu, log_std, val = self.forward_actor_critic(obs_1)
            std = torch.exp(log_std)
            if deterministic:
                u = mu
            else:
                noise = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                u = mu + std * noise
            log_prob = -0.5 * (
                ((u - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)
            ).sum(dim=-1)
            delta_a = self.action_scale * torch.tanh(u)
            return delta_a, u, log_prob, val

        def evaluate_actions(
            self,
            obs: torch.Tensor,
            u_raw: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Evaluate `(log_prob, entropy, value)` for PPO minibatch update."""
            mu, log_std, val = self.forward_actor_critic(obs)
            std = torch.exp(log_std)
            log_prob = -0.5 * (
                ((u_raw - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi)
            ).sum(dim=-1)
            entropy = (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=-1)
            return log_prob, entropy, val

    return PegAdmittanceResidualPPO16A()


def ppo_update_torch_16a(
    model: Any,
    optimizer: Any,
    *,
    obs_buf: np.ndarray,
    u_buf: np.ndarray,
    old_logp_buf: np.ndarray,
    adv_buf: np.ndarray,
    ret_buf: np.ndarray,
    cfg: ResidualPPOConfig16A,
    device: Any,
) -> Dict[str, float]:
    """Execute clipped PPO update with strict `[-15.0, 15.0]` log-ratio clamp before `torch.exp`."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    obs_t = torch.from_numpy(np.asarray(obs_buf, dtype=np.float32)).to(device)
    u_t = torch.from_numpy(np.asarray(u_buf, dtype=np.float32)).to(device)
    old_lp_t = torch.from_numpy(np.asarray(old_logp_buf, dtype=np.float32)).to(device)
    adv_np = np.asarray(adv_buf, dtype=np.float32)
    adv_np = (adv_np - float(np.mean(adv_np))) / max(float(np.std(adv_np)), 1e-6)
    adv_t = torch.from_numpy(adv_np).to(device)
    ret_t = torch.from_numpy(np.asarray(ret_buf, dtype=np.float32)).to(device)

    n = int(obs_t.shape[0])
    mb = max(16, min(int(cfg.minibatch_size), n))
    clamp_lim = float(cfg.log_ratio_clamp)

    tot_pi = 0.0
    tot_vf = 0.0
    tot_ent = 0.0
    tot_kl = 0.0
    tot_clip = 0.0
    n_upd = 0

    model.train()
    for _ep in range(int(cfg.ppo_epochs)):
        perm = torch.randperm(n, device=device)
        ep_kl = 0.0
        ep_mb = 0
        for i0 in range(0, n, mb):
            idx = perm[i0 : i0 + mb]
            new_lp, ent, val = model.evaluate_actions(obs_t[idx], u_t[idx])
            log_ratio = torch.clamp(new_lp - old_lp_t[idx], -clamp_lim, clamp_lim)
            ratio = torch.exp(log_ratio)

            a_mb = adv_t[idx]
            surr1 = ratio * a_mb
            surr2 = torch.clamp(ratio, 1.0 - float(cfg.clip_eps), 1.0 + float(cfg.clip_eps)) * a_mb
            pi_loss = -torch.mean(torch.minimum(surr1, surr2))
            vf_loss = F.mse_loss(val, ret_t[idx])
            ent_loss = torch.mean(ent)
            loss = pi_loss + float(cfg.vf_coef) * vf_loss - float(cfg.ent_coef) * ent_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm))
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(torch.mean((ratio - 1.0) - log_ratio).item())
                clip_frac = float(torch.mean((torch.abs(ratio - 1.0) > float(cfg.clip_eps)).float()).item())
            tot_pi += float(pi_loss.item())
            tot_vf += float(vf_loss.item())
            tot_ent += float(ent_loss.item())
            tot_kl += approx_kl
            tot_clip += clip_frac
            ep_kl += approx_kl
            ep_mb += 1
            n_upd += 1
        if ep_mb > 0 and (ep_kl / float(ep_mb)) > float(cfg.target_kl):
            break

    model.eval()
    denom = float(max(1, n_upd))
    return {
        "policy_loss": round(tot_pi / denom, 6),
        "value_loss": round(tot_vf / denom, 6),
        "entropy": round(tot_ent / denom, 6),
        "approx_kl": round(tot_kl / denom, 6),
        "clip_frac": round(tot_clip / denom, 4),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy CPU Mirror of `PegAdmittanceResidualPPO16A` (Zero-Torch Mac Tests!)
# ---------------------------------------------------------------------------

class PureNumPyPegResidualPPO16A:
    """Deterministic Pure-NumPy mirror of `PegAdmittanceResidualPPO16A` for Mac CPU testing (`0.00 CU`)."""

    def __init__(self, cfg: Optional[ResidualPPOConfig16A] = None, *, seed: int = 1601) -> None:
        self.cfg = cfg or ResidualPPOConfig16A()
        rng = np.random.default_rng(int(seed))
        d_in = int(self.cfg.obs_dim)
        d_h = int(self.cfg.hidden_dim)
        d_a = int(self.cfg.act_dim)

        self.W_a1 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, d_h)).astype(np.float32)
        self.b_a1 = np.zeros(d_h, dtype=np.float32)
        # STRICT ZERO-INIT mu head -> delta_a_rl == 0.0 identically at initialization!
        self.W_mu = np.zeros((d_h, d_a), dtype=np.float32)
        self.b_mu = np.zeros(d_a, dtype=np.float32)
        self.log_std = np.full(d_a, float(self.cfg.init_log_std), dtype=np.float32)

        self.W_v1 = rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_in, d_h)).astype(np.float32)
        self.b_v1 = np.zeros(d_h, dtype=np.float32)
        self.W_v2 = np.zeros((d_h, 1), dtype=np.float32)
        self.b_v2 = np.zeros(1, dtype=np.float32)

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, -20.0, 20.0)
        return (xc / (1.0 + np.exp(-xc))).astype(np.float32)

    def _actor_hidden(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        return self._silu(x @ self.W_a1 + self.b_a1[None, :])

    def _critic_hidden(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        return self._silu(x @ self.W_v1 + self.b_v1[None, :])

    def forward_mu_val(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ha = self._actor_hidden(obs)
        mu = (ha @ self.W_mu + self.b_mu[None, :]).astype(np.float32)
        ls = np.clip(self.log_std, self.cfg.log_std_min, self.cfg.log_std_max).astype(np.float32)
        hv = self._critic_hidden(obs)
        val = (hv @ self.W_v2 + self.b_v2[None, :]).reshape(-1).astype(np.float32)
        return mu, ls, val

    def act_deterministic(self, obs: np.ndarray) -> np.ndarray:
        mu, _, _ = self.forward_mu_val(obs)
        out = float(self.cfg.action_scale) * np.tanh(mu)
        return out[0].astype(np.float32) if np.asarray(obs).ndim == 1 else out.astype(np.float32)

    def sample_action(
        self,
        obs_1: np.ndarray,
        *,
        deterministic: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        mu_b, ls, val_b = self.forward_mu_val(obs_1)
        mu = mu_b[0]
        std = np.exp(ls)
        if deterministic:
            u = mu.copy()
        else:
            gen = rng if rng is not None else np.random.default_rng(0)
            u = (mu + std * gen.standard_normal(mu.shape)).astype(np.float32)
        lp = float(-0.5 * np.sum(((u - mu) / (std + 1e-8)) ** 2 + 2.0 * ls + math.log(2.0 * math.pi)))
        delta_a = (float(self.cfg.action_scale) * np.tanh(u)).astype(np.float32)
        return delta_a, u, lp, float(val_b[0])

    def compute_clamped_ratio(self, new_logp: np.ndarray, old_logp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply strict `[-15.0, 15.0]` log-ratio clamp BEFORE `np.exp`."""
        lim = float(self.cfg.log_ratio_clamp)
        log_r = np.clip(np.asarray(new_logp, dtype=np.float64) - np.asarray(old_logp, dtype=np.float64), -lim, lim)
        return np.exp(log_r), log_r

    def ppo_update(
        self,
        obs_buf: np.ndarray,
        u_buf: np.ndarray,
        old_logp_buf: np.ndarray,
        adv_buf: np.ndarray,
        ret_buf: np.ndarray,
        *,
        lr: Optional[float] = None,
    ) -> Dict[str, float]:
        """Execute finite clipped PPO gradient update on actor head (`W_mu, b_mu, log_std`) & critic head."""
        step_lr = float(self.cfg.lr if lr is None else lr)
        obs = np.asarray(obs_buf, dtype=np.float32)
        u = np.asarray(u_buf, dtype=np.float32)
        old_lp = np.asarray(old_logp_buf, dtype=np.float64).reshape(-1)
        adv = np.asarray(adv_buf, dtype=np.float64).reshape(-1)
        adv = (adv - float(np.mean(adv))) / max(float(np.std(adv)), 1e-6)
        ret = np.asarray(ret_buf, dtype=np.float64).reshape(-1)
        n = int(obs.shape[0])

        last_stats = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        for _ in range(int(self.cfg.ppo_epochs)):
            ha = self._actor_hidden(obs)
            mu = (ha @ self.W_mu + self.b_mu[None, :]).astype(np.float64)
            ls = np.clip(self.log_std, self.cfg.log_std_min, self.cfg.log_std_max).astype(np.float64)
            std = np.exp(ls)
            var = std * std + 1e-12

            new_lp = -0.5 * np.sum(((u - mu) / (std[None, :] + 1e-8)) ** 2 + 2.0 * ls[None, :] + math.log(2.0 * math.pi), axis=-1)
            ratio, log_r = self.compute_clamped_ratio(new_lp, old_lp)

            eps = float(self.cfg.clip_eps)
            s1 = ratio * adv
            s2 = np.clip(ratio, 1.0 - eps, 1.0 + eps) * adv
            pi_loss = float(-np.mean(np.minimum(s1, s2)))

            # Active unclipped mask for exact clipped PPO surrogate gradient
            active = (((adv >= 0.0) & (ratio <= 1.0 + eps)) | ((adv < 0.0) & (ratio >= 1.0 - eps))).astype(np.float64)
            d_logp = -(ratio * adv * active) / float(max(1, n))  # d(pi_loss)/d(new_lp)
            d_mu = d_logp[:, None] * ((u - mu) / var[None, :])
            g_W_mu = np.clip(ha.T @ d_mu, -1.0, 1.0).astype(np.float32)
            g_b_mu = np.clip(np.sum(d_mu, axis=0), -1.0, 1.0).astype(np.float32)
            d_ls = np.sum(d_logp[:, None] * (((u - mu) ** 2) / var[None, :] - 1.0), axis=0) - float(self.cfg.ent_coef)
            g_ls = np.clip(d_ls, -0.5, 0.5).astype(np.float32)

            self.W_mu -= step_lr * g_W_mu
            self.b_mu -= step_lr * g_b_mu
            self.log_std = np.clip(
                self.log_std - 0.25 * step_lr * g_ls, self.cfg.log_std_min, self.cfg.log_std_max
            ).astype(np.float32)

            # Critic MSE update
            hv = self._critic_hidden(obs)
            val = (hv @ self.W_v2 + self.b_v2[None, :]).reshape(-1).astype(np.float64)
            diff_v = val - ret
            vf_loss = float(np.mean(diff_v * diff_v))
            d_v = (2.0 / float(max(1, n))) * diff_v[:, None]
            self.W_v2 -= step_lr * np.clip(hv.T @ d_v, -1.0, 1.0).astype(np.float32)
            self.b_v2 -= step_lr * np.clip(np.sum(d_v, axis=0), -1.0, 1.0).astype(np.float32)

            approx_kl = float(np.mean((ratio - 1.0) - log_r))
            clip_frac = float(np.mean(np.abs(ratio - 1.0) > eps))
            last_stats = {
                "policy_loss": round(pi_loss, 6),
                "value_loss": round(vf_loss, 6),
                "approx_kl": round(approx_kl, 6),
                "clip_frac": round(clip_frac, 4),
            }
            if approx_kl > float(self.cfg.target_kl):
                break
        return last_stats


# ---------------------------------------------------------------------------
# Deterministic CPU Mock Verification Harness (Zero-Torch Mac Testing!)
# ---------------------------------------------------------------------------

def run_cpu_mock_peg_residual_rl_verification(
    *,
    rl_steps: int = 128,
    seed_rl_start: int = 5000,
) -> Dict[str, Any]:
    """Deterministic Mac CPU mock harness verifying:
      1. Zero-init Arm C (`dexprism_ft_admittance_res_rl`) is bit-identical to Arm B (`dexprism_cowm_ft_admittance`).
      2. Online PPO updates stay strictly finite (zero NaN/Inf) with zero privileged inputs (`< 8000` seeds).
      3. `CartesianAdmittanceFilter15A` stays active and reduces wall-push force spikes with residual RL active.
    """
    env = PureCPUMockDualViewPegEnv()
    proj64 = FixedVisualProjector64D(in_dim=DEFAULT_LATENT_DIM_15A, out_dim=RESIDUAL_VIS_PROJ_DIM_16A, seed=16001)
    cfg = ResidualPPOConfig16A(rollout_steps=64, ppo_epochs=3, minibatch_size=32, lr=5e-3)
    ppo = PureNumPyPegResidualPPO16A(cfg, seed=1601)

    # 1) Zero-init equivalence check: Arm C action == Arm B action identically!
    obs0, _ = env.reset(seed=int(seed_rl_start))
    b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs0)
    prop0 = _extract_proprio_18d(obs0)
    ft = NoisyWristFTSensor(seed=int(seed_rl_start))
    ft.reset(seed=int(seed_rl_start))
    sn0 = env.get_snapshot()
    noisy_w6_0 = ft.measure(sn0.wrench_6d)
    w7_0 = np.asarray(embed_tactile_wrench_7d(noisy_w6_0), dtype=np.float32)
    z_vis_0 = np.ones(DEFAULT_LATENT_DIM_15A, dtype=np.float32) / math.sqrt(DEFAULT_LATENT_DIM_15A)
    base_act_0 = np.concatenate([sn0.qpos_7.astype(np.float32) + 0.02, np.array([-1.0], dtype=np.float32)])
    rl_obs_0 = build_residual_rl_obs_16a(
        proj64.project(z_vis_0), prop0, w7_0, base_act_0, base_rgb=b_rgb, wrist_rgb=w_rgb
    )
    delta_init = ppo.act_deterministic(rl_obs_0)
    adm_b = CartesianAdmittanceFilter15A()
    adm_c = CartesianAdmittanceFilter15A()
    act_b, _ = adm_b.filter_action(
        base_act_0,
        qpos_7=sn0.qpos_7,
        jacobian_world_6x7=sn0.jacobian_6x7,
        noisy_w6=noisy_w6_0,
        act_low=env.act_low,
        act_high=env.act_high,
        step_idx=0,
    )
    act_c_pre = np.clip(base_act_0 + delta_init, env.act_low, env.act_high).astype(np.float32)
    act_c, _ = adm_c.filter_action(
        act_c_pre,
        qpos_7=sn0.qpos_7,
        jacobian_world_6x7=sn0.jacobian_6x7,
        noisy_w6=noisy_w6_0,
        act_low=env.act_low,
        act_high=env.act_high,
        step_idx=0,
    )
    zero_init_max_diff = float(np.max(np.abs(act_c - act_b)))

    # 2) Online PPO rollouts strictly on < 8000 seeds with non-privileged obs & admittance in loop
    rng = np.random.default_rng(1602)
    ep_seed = int(seed_rl_start)
    assert ep_seed < 8000
    obs, _ = env.reset(seed=ep_seed)
    ft.reset(seed=ep_seed)
    adm = CartesianAdmittanceFilter15A()

    obs_list: List[np.ndarray] = []
    u_list: List[np.ndarray] = []
    lp_list: List[float] = []
    val_list: List[float] = []
    rew_list: List[float] = []
    done_list: List[float] = []
    upd_stats: List[Dict[str, float]] = []
    adm_active_steps = 0

    for t in range(int(rl_steps)):
        b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
        prop = _extract_proprio_18d(obs)
        sn = env.get_snapshot()
        noisy_w6 = ft.measure(sn.wrench_6d)
        w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
        base_act = np.concatenate([sn.qpos_7.astype(np.float32) + 0.01, np.array([-1.0], dtype=np.float32)])
        rl_obs = build_residual_rl_obs_16a(
            proj64.project(z_vis_0), prop, w7, base_act, base_rgb=b_rgb, wrist_rgb=w_rgb
        )
        delta_rl, u_raw, lp, val = ppo.sample_action(rl_obs, deterministic=False, rng=rng)
        act_pre = np.clip(base_act + delta_rl, env.act_low, env.act_high).astype(np.float32)
        act_final, adm_meta = adm.filter_action(
            act_pre,
            qpos_7=sn.qpos_7,
            jacobian_world_6x7=sn.jacobian_6x7,
            noisy_w6=noisy_w6,
            act_low=env.act_low,
            act_high=env.act_high,
            step_idx=t,
        )
        if adm_meta["adm_active"] > 0.5:
            adm_active_steps += 1
        obs, env_rew, term, trunc, _ = env.step(act_final)
        f_norm = float(max(np.linalg.norm(env.wrench_6d[:3]), np.linalg.norm(noisy_w6[:3])))
        r_tot, _, _ = compute_peg_rl_reward_16a(float(env_rew), f_norm, delta_rl)
        done = bool(term or trunc or ((t + 1) % 32 == 0))

        obs_list.append(rl_obs)
        u_list.append(u_raw)
        lp_list.append(lp)
        val_list.append(val)
        rew_list.append(r_tot)
        done_list.append(1.0 if done else 0.0)

        if done:
            ep_seed += 1
            assert ep_seed < 8000
            obs, _ = env.reset(seed=ep_seed)
            ft.reset(seed=ep_seed)
            adm.reset()

        if len(obs_list) >= int(cfg.rollout_steps):
            adv, rets = compute_gae_returns_16a(
                np.asarray(rew_list, dtype=np.float32),
                np.asarray(val_list, dtype=np.float32),
                np.asarray(done_list, dtype=np.float32),
                last_value=0.0,
            )
            st = ppo.ppo_update(
                np.stack(obs_list, axis=0),
                np.stack(u_list, axis=0),
                np.asarray(lp_list, dtype=np.float32),
                adv,
                rets,
            )
            upd_stats.append(st)
            obs_list.clear()
            u_list.clear()
            lp_list.clear()
            val_list.clear()
            rew_list.clear()
            done_list.clear()

    # 3) Verify admittance remains active & cuts contact force during wall-push WITH trained residual RL!
    def _wall_push_with_rl(use_adm: bool) -> Tuple[float, int]:
        e = PureCPUMockDualViewPegEnv()
        e.reset(seed=5010)
        e.is_grasped = True
        e.peg_pos = np.array(
            [e.hole_pos[0] - 2.0 * e.peg_half_sizes[0] - 0.002, e.hole_pos[1] + 0.022, e.hole_pos[2]],
            dtype=np.float64,
        )
        e.tcp_pos = e.peg_pos.copy()
        e._grasp_offset = np.zeros(3, dtype=np.float64)
        ft_l = NoisyWristFTSensor(seed=5010)
        ft_l.reset(seed=5010)
        filt = CartesianAdmittanceFilter15A()
        pf = 0.0
        for st_i in range(18):
            sn = e.get_snapshot()
            o_now = e._make_obs()
            b_r, w_r, _, _, _ = extract_dual_view_rgb_15a(o_now)
            p_now = _extract_proprio_18d(o_now)
            dq_push = np.linalg.lstsq(sn.jacobian_6x7[:3, :], np.array([0.008, 0.0, 0.0]), rcond=None)[0]
            base_a = np.concatenate([sn.qpos_7 + dq_push, np.array([-1.0])]).astype(np.float32)
            nw6 = ft_l.measure(sn.wrench_6d)
            w7 = np.asarray(embed_tactile_wrench_7d(nw6), dtype=np.float32)
            rl_o = build_residual_rl_obs_16a(proj64.project(z_vis_0), p_now, w7, base_a, base_rgb=b_r, wrist_rgb=w_r)
            d_rl = ppo.act_deterministic(rl_o)
            act = np.clip(base_a + d_rl, e.act_low, e.act_high).astype(np.float32)
            if use_adm:
                act, _ = filt.filter_action(
                    act,
                    qpos_7=sn.qpos_7,
                    jacobian_world_6x7=sn.jacobian_6x7,
                    noisy_w6=nw6,
                    act_low=e.act_low,
                    act_high=e.act_high,
                    step_idx=st_i,
                )
            e.step(act)
            pf = max(pf, float(np.linalg.norm(e.wrench_6d[:3])))
        return pf, int(filt.active_steps)

    peak_no_adm, _ = _wall_push_with_rl(use_adm=False)
    peak_with_adm, adm_steps_wall = _wall_push_with_rl(use_adm=True)
    all_finite = bool(
        np.all(np.isfinite(ppo.W_mu))
        and np.all(np.isfinite(ppo.b_mu))
        and np.all(np.isfinite(ppo.log_std))
        and all(all(math.isfinite(v) for v in st.values()) for st in upd_stats)
    )
    return {
        "zero_init_max_diff": zero_init_max_diff,
        "updates_completed": len(upd_stats),
        "all_finite": all_finite,
        "last_update_stats": upd_stats[-1] if upd_stats else {},
        "wall_peak_force_no_adm_n": round(peak_no_adm, 3),
        "wall_peak_force_with_adm_n": round(peak_with_adm, 3),
        "wall_adm_active_steps": adm_steps_wall,
        "max_rl_seed_used": ep_seed,
    }


# ---------------------------------------------------------------------------
# Full Phase 16A PegInsertionSide-v1 Cloud Pipeline (Stage A + Stage B + Stage C)
# ---------------------------------------------------------------------------

def train_and_eval_peg_residual_rl_16a(
    *,
    backbone: Any,
    device: Any,
    n_train_demos: int = 160,
    max_demo_attempts: int = 220,
    n_epochs: int = 85,
    peg_rl_steps: int = DEFAULT_PEG_RL_STEPS_16A,
    n_blind: int = 24,
    chunk_size: int = DEFAULT_CHUNK_SIZE_15A,
    replan_every: int = DEFAULT_REPLAN_EVERY_15A,
    cowm_k: int = DEFAULT_COWM_SELECTION_K_15A,
    max_expert_steps: int = 220,
    max_eval_steps: int = 180,
    render_backend: str = "gpu",
) -> Dict[str, Any]:
    """Phase 16A (PEG-16) 3-Arm Paired Blind Evaluation on `PegInsertionSide-v1` (`seed 8000..8023`).

    Stage A: Collect 160 dual-view demos (`seed 4000..4219 < 8000`) & train paired DexPrism+CoWM bases
             (`dexprism_cowm_vision` and `dexprism_cowm_ft_admittance`), stripping privileged modules BEFORE RL/eval.
    Stage B: Freeze `pol_dp_ft` (`deploy_stripped == True`) and run closed-loop online non-privileged
             Residual PPO (`PegAdmittanceResidualPPO16A`) strictly on `seed 5000..5999 < 8000` with
             `CartesianAdmittanceFilter15A` active inside every `env.step()`.
    Stage C: 3-Arm strictly paired blind evaluation (`seed 8000..8023`, `n = 24`):
               - `dexprism_cowm_vision`
               - `dexprism_cowm_ft_admittance`
               - `dexprism_ft_admittance_res_rl`
    """
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    n_attempts = max(int(max_demo_attempts), int(n_train_demos))
    demo_pool = list(range(4000, 4000 + n_attempts))
    rl_train_pool = list(PEG_RL_TRAIN_SEEDS_16A)
    blind_seeds = PEG_BLIND_SEEDS_16A[: int(n_blind)]
    assert_peg_16a_seed_isolation(demo_pool, rl_train_pool, blind_seeds, val_seeds=PEG_VAL_SEEDS_16A)

    base_env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        reward_mode="dense",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend=render_backend,
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 20,
    )

    class PegDualViewRecorderWrapper16A(gym.Wrapper):
        """Records dual-view RGB, proprio, actions, wrench, AND `< 8000` train-only future states."""

        def __init__(self, inner: Any) -> None:
            super().__init__(inner)
            self.recording: bool = True
            self.rec_base: List[np.ndarray] = []
            self.rec_wrist: List[np.ndarray] = []
            self.rec_prop: List[np.ndarray] = []
            self.rec_q7: List[np.ndarray] = []
            self.rec_act: List[np.ndarray] = []
            self.rec_w6: List[np.ndarray] = []
            self.rec_priv: List[np.ndarray] = []
            self._last_obs: Any = None
            self._last_w6: np.ndarray = np.zeros(6, dtype=np.float32)
            self._last_priv: np.ndarray = np.zeros(DEFAULT_PRIV_STATE_DIM_15A, dtype=np.float32)
            self.last_success: bool = False
            self.has_distinct_wrist_cam: bool = False
            self.wrist_cam_key: str = ""
            self.base_cam_key: str = ""

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            obs, info = self.env.reset(*args, **kwargs)
            self.rec_base = []
            self.rec_wrist = []
            self.rec_prop = []
            self.rec_q7 = []
            self.rec_act = []
            self.rec_w6 = []
            self.rec_priv = []
            self._last_obs = obs
            self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self._last_priv = np.zeros(DEFAULT_PRIV_STATE_DIM_15A, dtype=np.float32)
            self.last_success = False
            _, _, has_dw, bk, wk = extract_dual_view_rgb_15a(obs)
            self.has_distinct_wrist_cam = bool(has_dw)
            self.base_cam_key = bk
            self.wrist_cam_key = wk
            return obs, info

        def record_train_only_priv(self, priv_8d: np.ndarray) -> None:
            self._last_priv = np.asarray(priv_8d, dtype=np.float32).reshape(DEFAULT_PRIV_STATE_DIM_15A).copy()

        def step(self, action: Any) -> Any:
            a_np = np.asarray(action, dtype=np.float32).reshape(-1)
            obs, rew, term, trunc, info = self.env.step(action)
            if self.recording and self._last_obs is not None:
                b_rgb, w_rgb, has_dw, _, _ = extract_dual_view_rgb_15a(self._last_obs)
                if has_dw:
                    self.has_distinct_wrist_cam = True
                prop = _extract_proprio_18d(self._last_obs)
                self.rec_base.append(b_rgb)
                self.rec_wrist.append(w_rgb)
                self.rec_prop.append(prop)
                self.rec_q7.append(prop[:7].copy())
                self.rec_act.append(a_np)
                self.rec_w6.append(self._last_w6.copy())
                self.rec_priv.append(self._last_priv.copy())
            self._last_obs = obs
            if self.recording:
                self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self.last_success = bool(self.last_success or _extract_bool_flag(info, "success"))
            return obs, rew, term, trunc, info

    env = PegDualViewRecorderWrapper16A(base_env)
    obs0, _ = env.reset(seed=int(demo_pool[0]))
    b0, w0, has_distinct_wrist, base_cam_key, wrist_cam_key = extract_dual_view_rgb_15a(obs0)
    print(
        f"[p16a_peg] Dual-view camera check: base={base_cam_key!r} wrist={wrist_cam_key!r} "
        f"has_distinct_wrist_cam={has_distinct_wrist}",
        flush=True,
    )
    if wrist_cam_key != base_cam_key:
        assert not np.array_equal(b0, w0), "panda_wristcam hand_camera MUST differ from base_camera!"

    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    link_names = [str(l.name) for l in robot.get_links()]
    tcp_idx = link_names.index(str(uw.agent.tcp.name))
    jacobian_fd_check = verify_sapien_tcp_jacobian_fd(env.env, pmodel, tcp_idx)
    print(f"[p16a_peg] Jacobian FD sanity check: {jacobian_fd_check}", flush=True)
    dr_probe = _apply_peg_physics_dr(env.env, int(demo_pool[0]))

    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    feat_extractor = DualViewSpatialFeatureExtractor15A(
        backbone,
        grid_hw=DEFAULT_SPATIAL_GRID_15A,
        spatial_proj_dim=DEFAULT_SPATIAL_PROJ_DIM_15A,
        latent_dim=DEFAULT_LATENT_DIM_15A,
        seed=15001,
    )
    vis_proj_64 = FixedVisualProjector64D(
        in_dim=DEFAULT_LATENT_DIM_15A, out_dim=RESIDUAL_VIS_PROJ_DIM_16A, seed=16001
    )

    # ------------------------------------------------------------------
    # Stage A: Collect 160 train-only demos (`seed 4000..4219 < 8000`) & train paired BC bases
    # ------------------------------------------------------------------
    expert = JacobianImpedancePegExpert()
    trajectories: List[Dict[str, np.ndarray]] = []
    demo_attempts = 0
    demo_succ = 0
    demo_peak_forces: List[float] = []
    ft = NoisyWristFTSensor(seed=4000)

    for s in demo_pool:
        if demo_succ >= int(n_train_demos):
            break
        demo_attempts += 1
        obs, info = env.reset(seed=int(s))
        _apply_peg_physics_dr(env.env, int(s))
        expert.reset()
        ep_pf = 0.0
        for _ in range(int(max_expert_steps)):
            w6_cur = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
            ep_pf = max(ep_pf, float(np.linalg.norm(w6_cur[:3])))
            grasped_flag = _extract_bool_flag(info, "is_grasped") or _extract_bool_flag(info, "is_peg_grasped")
            if (not grasped_flag) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
                try:
                    g_val = uw.agent.is_grasping(uw.peg)
                    grasped_flag = bool(g_val.any()) if hasattr(g_val, "any") else bool(np.any(g_val))
                except Exception:
                    pass
            snap = extract_sapien_peg_snapshot(
                env.env,
                pmodel,
                tcp_idx,
                wrench_6d=w6_cur,
                is_grasped=grasped_flag,
                is_success=_extract_bool_flag(info, "success"),
            )
            env.record_train_only_priv(_extract_train_only_priv_rel_state(snap))
            act = expert.compute_action(snap)
            obs, _, term, trunc, info = env.step(act)
            if _extract_bool_flag(info, "success"):
                break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
            ):
                break

        demo_peak_forces.append(ep_pf)
        if env.last_success and env.rec_act:
            demo_succ += 1
            vis_feats = feat_extractor.extract_batch(env.rec_base, env.rec_wrist, device, batch_size=64)
            z_vis_seq = feat_extractor.project_to_normalized_latent(vis_feats)
            props = np.asarray(env.rec_prop, dtype=np.float32)
            ft.reset(seed=int(s))
            w7_list: List[np.ndarray] = []
            for idx_st, w6_step in enumerate(env.rec_w6):
                noisy_w6 = ft.measure(w6_step)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                if idx_st == 0:
                    obs_pkg = {
                        "base_rgb": env.rec_base[idx_st],
                        "wrist_rgb": env.rec_wrist[idx_st],
                        "proprio": props[idx_st],
                        "wrench_7d_noisy": w7,
                        "instruction": "Insert the peg into the side hole.",
                        "nominal_camera_meta": {"fovy_deg": 60.0},
                    }
                    assert_non_privileged_obs(obs_pkg)
                w7_list.append(w7)

            trajectories.append(
                {
                    "vis_prop": np.concatenate([vis_feats, props], axis=-1).astype(np.float32),
                    "z_vis": z_vis_seq,
                    "w7": np.asarray(w7_list, dtype=np.float32),
                    "qpos7": np.asarray(env.rec_q7, dtype=np.float32),
                    "actions": np.asarray(env.rec_act, dtype=np.float32),
                    "priv_state": np.asarray(env.rec_priv, dtype=np.float32),
                }
            )
        if demo_attempts % 10 == 0 or demo_succ >= int(n_train_demos):
            print(
                f"[p16a_peg_demo] att={demo_attempts}/{n_attempts} seed={s} succ={int(env.last_success)} "
                f"pf={ep_pf:.2f}N collected={demo_succ}/{n_train_demos}",
                flush=True,
            )

    demo_sr = float(demo_succ) / float(max(1, demo_attempts))
    if demo_succ < max(16, int(0.25 * n_train_demos)) or not trajectories:
        env.close()
        return {
            "task": "PegInsertionSide-v1",
            "status": "HOLD_LOW_DEMO_SR",
            "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
            "uses_mplib": False,
            "uses_toppra": False,
            "has_distinct_wrist_cam": has_distinct_wrist,
            "demo_sr_train_only": round(demo_sr, 4),
            "demo_successes": demo_succ,
            "demo_attempts": demo_attempts,
            "train_seed_max": max(demo_pool),
            "rl_train_seed_max": max(rl_train_pool),
            "blind_seed_min": min(blind_seeds),
        }

    # Disable demo recording during RL & blind eval to save RAM/CPU
    env.recording = False

    ds = build_dexprism_chunk_dataset_15a(trajectories, chunk_size=int(chunk_size))
    X_vp_np = ds["X_vp"]
    X_w_np = ds["X_w"]
    Y_rel_np = ds["Y_rel"]
    Z_fut_np = ds["Z_fut"]
    Priv_fut_np = ds["Priv_fut"]
    delta_scale = ds["delta_scale"]
    n_transitions = int(X_vp_np.shape[0])

    vp_mean = X_vp_np.mean(axis=0, keepdims=True)
    vp_std = np.maximum(X_vp_np.std(axis=0, keepdims=True), 1e-4)
    w_mean = X_w_np.mean(axis=0, keepdims=True)
    w_std = np.maximum(X_w_np.std(axis=0, keepdims=True), 1e-4)
    priv_mean = Priv_fut_np.mean(axis=0, keepdims=True)
    priv_std = np.maximum(Priv_fut_np.std(axis=0, keepdims=True), 1e-4)

    X_vp_n = torch.from_numpy(((X_vp_np - vp_mean) / vp_std).astype(np.float32)).to(device)
    X_w_n = torch.from_numpy(((X_w_np - w_mean) / w_std).astype(np.float32)).to(device)
    Z_fut_t = torch.from_numpy(Z_fut_np.astype(np.float32)).to(device)
    Priv_fut_t = torch.from_numpy(((Priv_fut_np - priv_mean) / priv_std).astype(np.float32)).to(device)

    Y_norm_np = Y_rel_np.copy()
    Y_norm_np[:, :, :7] = np.clip(Y_rel_np[:, :, :7] / delta_scale[None, None, :], -1.5, 1.5)
    Y_norm_np[:, :, 7] = np.clip(Y_rel_np[:, :, 7], -1.0, 1.0)
    Y_t = torch.from_numpy(Y_norm_np.astype(np.float32)).to(device)

    def _fit_dexprism_base(*, use_force: bool, seed_init: int, label: str) -> Any:
        torch.manual_seed(int(seed_init))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed_init))
        X_in = torch.cat([X_vp_n, X_w_n], dim=-1) if use_force else X_vp_n
        pol = build_dexprism_cowm_policy_15a(
            int(X_in.shape[1]),
            chunk_size=int(chunk_size),
            act_dim=8,
            latent_dim=DEFAULT_LATENT_DIM_15A,
            priv_state_dim=DEFAULT_PRIV_STATE_DIM_15A,
            hidden_dim=384,
            time_dim=64,
            dropout=0.08,
        ).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_epochs)), eta_min=1e-5)
        bs = min(256, n_transitions)
        pol.train()
        for ep in range(int(n_epochs)):
            perm = torch.randperm(n_transitions, device=device)
            ep_tot = 0.0
            ep_res = 0.0
            n_b = 0
            for i0 in range(0, n_transitions, bs):
                idx = perm[i0 : i0 + bs]
                xb = X_in[idx] + 0.01 * torch.randn_like(X_in[idx])
                losses = pol.compute_training_losses(
                    xb,
                    Y_t[idx],
                    Z_fut_t[idx],
                    Priv_fut_t[idx],
                    enable_dexprism=True,
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
                opt.step()
                ep_tot += float(losses["total"].item())
                ep_res += float(losses["loss_res"].item())
                n_b += 1
            sched.step()
            if (ep + 1) in (1, int(n_epochs) // 2, int(n_epochs)):
                print(
                    f"[p16a_peg_bc:{label}] ep={ep+1}/{n_epochs} "
                    f"tot={ep_tot/max(1,n_b):.5f} res={ep_res/max(1,n_b):.5f}",
                    flush=True,
                )
        # HARD DEPLOYMENT INVARIANT: strip ALL privileged modules BEFORE online RL or blind eval!
        pol.strip_privileged_modules_for_deploy()
        assert pol.deploy_stripped and pol.future_align_head is None and pol.priv_encoder is None
        pol.eval()
        for p in pol.parameters():
            p.requires_grad_(False)
        return pol

    pol_dp_vis = _fit_dexprism_base(use_force=False, seed_init=1601, label="dexprism_cowm_vision")
    pol_dp_ft = _fit_dexprism_base(use_force=True, seed_init=1601, label="dexprism_cowm_ft_admittance")
    assert pol_dp_vis.deploy_stripped and pol_dp_ft.deploy_stripped

    # Compute initial non-privileged RL obs stats strictly from `< 8000` demo trajectories
    demo_rl_obs_samples: List[np.ndarray] = []
    for tr in trajectories:
        z_seq = tr["z_vis"]
        p_seq = tr["vis_prop"][:, feat_extractor.out_dim :]
        w_seq = tr["w7"]
        a_seq = tr["actions"]
        step_stride = max(1, int(a_seq.shape[0]) // 8)
        for ti in range(0, int(a_seq.shape[0]), step_stride):
            demo_rl_obs_samples.append(
                np.concatenate([vis_proj_64.project(z_seq[ti]), p_seq[ti], w_seq[ti], a_seq[ti]], axis=0).astype(
                    np.float32
                )
            )
    demo_rl_arr = np.stack(demo_rl_obs_samples, axis=0)
    rl_obs_mean = demo_rl_arr.mean(axis=0).astype(np.float32)
    rl_obs_std = np.maximum(demo_rl_arr.std(axis=0), 1e-2).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage B: Online Closed-Loop Non-Privileged Residual PPO (`seed 5000..5999 < 8000` ONLY!)
    # ------------------------------------------------------------------
    ppo_cfg = ResidualPPOConfig16A(rollout_steps=512, ppo_epochs=4, minibatch_size=128, lr=3e-4)
    torch.manual_seed(1606)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1606)
    res_ppo = build_peg_residual_ppo_16a(ppo_cfg).to(device)
    res_ppo.set_obs_stats(rl_obs_mean, rl_obs_std)
    ppo_opt = torch.optim.AdamW(res_ppo.parameters(), lr=float(ppo_cfg.lr), weight_decay=1e-4)

    rl_total_steps = max(0, int(peg_rl_steps))
    rl_ensemble = TemporalChunkEnsemble15A(
        chunk_size=int(chunk_size), act_low=act_low, act_high=act_high, k_ema=0.25
    )
    rl_adm = CartesianAdmittanceFilter15A()
    rl_cal = LeWMOnlineResidualCalibrator15A(alpha=0.5)

    obs_buf: List[np.ndarray] = []
    u_buf: List[np.ndarray] = []
    lp_buf: List[float] = []
    val_buf: List[float] = []
    rew_buf: List[float] = []
    done_buf: List[float] = []

    rl_ep_returns: List[float] = []
    rl_ep_succs: List[int] = []
    rl_ep_peak_forces: List[float] = []
    rl_curve: List[Dict[str, Any]] = []
    rl_seeds_used: List[int] = []

    rl_seed_idx = 0
    step_global = 0
    ep_step = 0
    ep_ret = 0.0
    ep_pf = 0.0
    ep_succ = 0
    cur_rl_seed = int(rl_train_pool[0])
    assert cur_rl_seed < 8000
    rl_seeds_used.append(cur_rl_seed)
    obs, _ = env.reset(seed=cur_rl_seed)
    _apply_peg_physics_dr(env.env, cur_rl_seed)
    ft.reset(seed=cur_rl_seed)
    rl_ensemble.reset()
    rl_adm.reset()
    rl_cal.reset()
    rl_gen = torch.Generator(device=device).manual_seed(166000 + cur_rl_seed)
    cached_vis_proj = np.zeros(RESIDUAL_VIS_PROJ_DIM_16A, dtype=np.float32)

    while step_global < rl_total_steps:
        b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
        prop = _extract_proprio_18d(obs)
        true_w6 = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
        noisy_w6 = ft.measure(true_w6)
        w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)

        if ep_step % int(replan_every) == 0:
            vis_feat = feat_extractor.extract_pair(b_rgb, w_rgb, device)
            z_cur_vis = feat_extractor.project_to_normalized_latent(vis_feat)
            cached_vis_proj = vis_proj_64.project(z_cur_vis)
            rl_cal.observe_realized_latent(z_cur_vis, step_idx=ep_step)

            vp_raw = np.concatenate([vis_feat, prop], axis=0).astype(np.float32)
            vp_norm = ((vp_raw[None, :] - vp_mean) / vp_std).astype(np.float32)
            w_norm = ((w7[None, :] - w_mean) / w_std).astype(np.float32)
            inp_np = np.concatenate([vp_norm, w_norm], axis=-1)

            rel_chunk, _ = cowm_infer_action_chunk_15a(
                pol_dp_ft,
                torch.from_numpy(inp_np).to(device),
                z_cur_vis=z_cur_vis,
                qpos_7=prop[:7],
                delta_scale_7=delta_scale,
                act_low=act_low,
                act_high=act_high,
                mode="selection",
                use_dexprism_res=True,
                num_candidates=int(cowm_k),
                euler_steps=DEFAULT_FLOW_EULER_STEPS_15A,
                calibrator=rl_cal,
                target_step=ep_step + int(chunk_size),
                generator=rl_gen,
            )
            rl_ensemble.push_relative_chunk(ep_step, prop[:7], rel_chunk)

        base_act = rl_ensemble.get_action(ep_step)
        rl_obs_np = build_residual_rl_obs_16a(
            cached_vis_proj, prop, w7, base_act, base_rgb=b_rgb, wrist_rgb=w_rgb
        )
        obs_t1 = torch.from_numpy(rl_obs_np[None, :]).to(device)
        delta_t, u_t, lp_t, val_t = res_ppo.sample_action(obs_t1, deterministic=False, generator=rl_gen)
        delta_np = delta_t.squeeze(0).cpu().numpy().astype(np.float32)
        u_np = u_t.squeeze(0).cpu().numpy().astype(np.float32)

        act_pre_adm = np.clip(base_act + delta_np, act_low, act_high).astype(np.float32)
        q7_cur, J_world = _compute_world_tcp_jacobian_non_privileged(env.env, pmodel, tcp_idx)
        act_final, _ = rl_adm.filter_action(
            act_pre_adm,
            qpos_7=q7_cur,
            jacobian_world_6x7=J_world,
            noisy_w6=noisy_w6,
            act_low=act_low,
            act_high=act_high,
            step_idx=ep_step,
        )

        obs, raw_rew, term, trunc, info = env.step(act_final)
        env_rew_f = float(raw_rew.item() if isinstance(raw_rew, torch.Tensor) else np.asarray(raw_rew).reshape(-1)[0])
        true_w6_next = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
        f_norm_cur = float(max(np.linalg.norm(true_w6[:3]), np.linalg.norm(true_w6_next[:3]), np.linalg.norm(noisy_w6[:3])))
        ep_pf = max(ep_pf, f_norm_cur)
        r_tot, _, _ = compute_peg_rl_reward_16a(env_rew_f, f_norm_cur, delta_np)

        step_global += 1
        ep_step += 1
        ep_ret += r_tot

        is_succ_step = _extract_bool_flag(info, "success")
        is_term = bool(term.any() if isinstance(term, torch.Tensor) else np.any(term))
        is_trunc = bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)) or (ep_step >= int(max_eval_steps))
        done_ep = bool(is_succ_step or is_term or is_trunc)
        if is_succ_step:
            ep_succ = 1

        obs_buf.append(rl_obs_np)
        u_buf.append(u_np)
        lp_buf.append(float(lp_t.item()))
        val_buf.append(float(val_t.item()))
        rew_buf.append(float(r_tot))
        done_buf.append(1.0 if done_ep else 0.0)

        if done_ep:
            rl_ep_returns.append(ep_ret)
            rl_ep_succs.append(ep_succ)
            rl_ep_peak_forces.append(ep_pf)
            rl_seed_idx += 1
            cur_rl_seed = int(rl_train_pool[rl_seed_idx % len(rl_train_pool)])
            assert cur_rl_seed < 8000, f"RL train seed violation: {cur_rl_seed} >= 8000"
            rl_seeds_used.append(cur_rl_seed)
            obs, _ = env.reset(seed=cur_rl_seed)
            _apply_peg_physics_dr(env.env, cur_rl_seed)
            ft.reset(seed=cur_rl_seed)
            rl_ensemble.reset()
            rl_adm.reset()
            rl_cal.reset()
            rl_gen = torch.Generator(device=device).manual_seed(166000 + rl_seed_idx * 17 + cur_rl_seed)
            ep_step = 0
            ep_ret = 0.0
            ep_pf = 0.0
            ep_succ = 0

        if len(obs_buf) >= int(ppo_cfg.rollout_steps) or step_global >= rl_total_steps:
            last_v = 0.0
            if not done_ep:
                with torch.no_grad():
                    _, _, lv_t = res_ppo.forward_actor_critic(torch.from_numpy(obs_buf[-1][None, :]).to(device))
                    last_v = float(lv_t.item())
            adv_np, ret_np = compute_gae_returns_16a(
                np.asarray(rew_buf, dtype=np.float32),
                np.asarray(val_buf, dtype=np.float32),
                np.asarray(done_buf, dtype=np.float32),
                last_value=last_v,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
            )
            upd = ppo_update_torch_16a(
                res_ppo,
                ppo_opt,
                obs_buf=np.stack(obs_buf, axis=0),
                u_buf=np.stack(u_buf, axis=0),
                old_logp_buf=np.asarray(lp_buf, dtype=np.float32),
                adv_buf=adv_np,
                ret_buf=ret_np,
                cfg=ppo_cfg,
                device=device,
            )
            recent_r = float(np.mean(rl_ep_returns[-10:])) if rl_ep_returns else round(ep_ret, 3)
            recent_sr = float(np.mean(rl_ep_succs[-10:])) if rl_ep_succs else 0.0
            recent_pf = float(np.mean(rl_ep_peak_forces[-10:])) if rl_ep_peak_forces else round(ep_pf, 3)
            rec_pt = {
                "step": int(step_global),
                "episodes": int(len(rl_ep_returns)),
                "rl_mean_return": round(recent_r, 4),
                "rl_train_sr": round(recent_sr, 4),
                "rl_mean_peak_force_n": round(recent_pf, 3),
                **upd,
            }
            rl_curve.append(rec_pt)
            if len(rl_curve) == 1 or len(rl_curve) % 4 == 0 or step_global >= rl_total_steps:
                print(
                    f"[p16a_peg_rl] step={step_global}/{rl_total_steps} eps={len(rl_ep_returns)} "
                    f"ret={recent_r:.2f} sr={recent_sr*100:.1f}% pf={recent_pf:.1f}N "
                    f"kl={upd['approx_kl']:.4f} ent={upd['entropy']:.2f}",
                    flush=True,
                )
            obs_buf.clear()
            u_buf.clear()
            lp_buf.clear()
            val_buf.clear()
            rew_buf.clear()
            done_buf.clear()

    res_ppo.eval()

    # ------------------------------------------------------------------
    # Stage C: 3-Arm Strictly Paired Blind Evaluation (`seed 8000..8023`, `n = 24`)
    # ------------------------------------------------------------------
    results: Dict[str, Dict[str, Any]] = {}
    arm_specs = (
        ("dexprism_cowm_vision", pol_dp_vis, False, False, False),
        ("dexprism_cowm_ft_admittance", pol_dp_ft, True, True, False),
        ("dexprism_ft_admittance_res_rl", pol_dp_ft, True, True, True),
    )

    for arm_name, pol, use_force, use_admittance, use_res_rl in arm_specs:
        assert pol.deploy_stripped, f"Policy {arm_name} MUST strip privileged branches before blind eval!"
        outcomes: List[int] = []
        peak_forces: List[float] = []
        adm_active_ratios: List[float] = []
        mean_abs_rl_deltas: List[float] = []
        lewm_cal_steps = 0

        ensemble = TemporalChunkEnsemble15A(
            chunk_size=int(chunk_size), act_low=act_low, act_high=act_high, k_ema=0.25
        )
        adm_filter = CartesianAdmittanceFilter15A()
        calibrator = LeWMOnlineResidualCalibrator15A(alpha=0.5)

        for s in blind_seeds:
            assert int(s) >= 8000
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env.env, int(s))
            ft.reset(seed=int(s))
            ensemble.reset()
            adm_filter.reset()
            calibrator.reset()
            gen = torch.Generator(device=device).manual_seed(165000 + int(s))
            succ = 0
            pf = 0.0
            cached_vp64 = np.zeros(RESIDUAL_VIS_PROJ_DIM_16A, dtype=np.float32)
            ep_rl_deltas: List[float] = []

            for step_i in range(int(max_eval_steps)):
                b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
                prop = _extract_proprio_18d(obs)
                true_w6 = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
                noisy_w6 = ft.measure(true_w6)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                f_norm_cur = float(max(np.linalg.norm(true_w6[:3]), np.linalg.norm(noisy_w6[:3])))
                pf = max(pf, f_norm_cur)

                obs_pkg = {
                    "base_rgb": b_rgb,
                    "wrist_rgb": w_rgb,
                    "proprio": prop,
                    "wrench_7d_noisy": w7,
                    "instruction": "Insert the peg into the side hole.",
                    "nominal_camera_meta": {"fovy_deg": 60.0},
                }
                assert_non_privileged_obs(obs_pkg)

                if step_i % int(replan_every) == 0:
                    vis_feat = feat_extractor.extract_pair(b_rgb, w_rgb, device)
                    z_cur_vis = feat_extractor.project_to_normalized_latent(vis_feat)
                    cached_vp64 = vis_proj_64.project(z_cur_vis)
                    calibrator.observe_realized_latent(z_cur_vis, step_idx=step_i)

                    vp_raw = np.concatenate([vis_feat, prop], axis=0).astype(np.float32)
                    vp_norm = ((vp_raw[None, :] - vp_mean) / vp_std).astype(np.float32)
                    if use_force:
                        w_norm = ((w7[None, :] - w_mean) / w_std).astype(np.float32)
                        inp_np = np.concatenate([vp_norm, w_norm], axis=-1)
                    else:
                        inp_np = vp_norm

                    rel_chunk, _ = cowm_infer_action_chunk_15a(
                        pol,
                        torch.from_numpy(inp_np).to(device),
                        z_cur_vis=z_cur_vis,
                        qpos_7=prop[:7],
                        delta_scale_7=delta_scale,
                        act_low=act_low,
                        act_high=act_high,
                        mode="selection",
                        use_dexprism_res=True,
                        num_candidates=int(cowm_k),
                        euler_steps=DEFAULT_FLOW_EULER_STEPS_15A,
                        calibrator=calibrator,
                        target_step=step_i + int(chunk_size),
                        generator=gen,
                    )
                    ensemble.push_relative_chunk(step_i, prop[:7], rel_chunk)

                act_cmd = ensemble.get_action(step_i)

                if use_res_rl:
                    rl_obs = build_residual_rl_obs_16a(
                        cached_vp64, prop, w7, act_cmd, base_rgb=b_rgb, wrist_rgb=w_rgb
                    )
                    with torch.no_grad():
                        d_rl = res_ppo.act_deterministic(torch.from_numpy(rl_obs[None, :]).to(device))
                        d_rl_np = d_rl.squeeze(0).cpu().numpy().astype(np.float32)
                    ep_rl_deltas.append(float(np.mean(np.abs(d_rl_np))))
                    act_cmd = np.clip(act_cmd + d_rl_np, act_low, act_high).astype(np.float32)

                if use_admittance:
                    q7_cur, J_world = _compute_world_tcp_jacobian_non_privileged(env.env, pmodel, tcp_idx)
                    act_cmd, _ = adm_filter.filter_action(
                        act_cmd,
                        qpos_7=q7_cur,
                        jacobian_world_6x7=J_world,
                        noisy_w6=noisy_w6,
                        act_low=act_low,
                        act_high=act_high,
                        step_idx=step_i,
                    )

                obs, _, term, trunc, info = env.step(act_cmd)
                if _extract_bool_flag(info, "success"):
                    succ = 1
                    break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break

            outcomes.append(succ)
            peak_forces.append(round(pf, 3))
            lewm_cal_steps += int(calibrator.applied_steps)
            if use_admittance:
                adm_active_ratios.append(
                    round(float(adm_filter.active_steps) / float(max(1, adm_filter.total_steps)), 4)
                )
            if use_res_rl and ep_rl_deltas:
                mean_abs_rl_deltas.append(round(float(np.mean(ep_rl_deltas)), 5))
            print(f"[p16a_peg_eval] arm={arm_name} seed={s} succ={succ} peak_f={pf:.2f}N", flush=True)

        arm_entry: Dict[str, Any] = {
            "sr_wilson95": fmt_wilson_14a(outcomes),
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3) if peak_forces else 0.0,
            "median_peak_force_n": round(float(np.median(peak_forces)), 3) if peak_forces else 0.0,
            "peak_forces_n": peak_forces,
            "cowm_mode": "selection",
            "uses_dexprism_res": True,
            "uses_residual_rl": bool(use_res_rl),
            "deploy_privileged_stripped": bool(pol.deploy_stripped),
            "lewm_online_cal_applied_steps": int(lewm_cal_steps),
        }
        if use_admittance:
            arm_entry["admittance_active_step_ratio_mean"] = (
                round(float(np.mean(adm_active_ratios)), 4) if adm_active_ratios else 0.0
            )
        if use_res_rl:
            arm_entry["mean_abs_delta_rl"] = (
                round(float(np.mean(mean_abs_rl_deltas)), 5) if mean_abs_rl_deltas else 0.0
            )
        results[arm_name] = arm_entry

    env.close()

    # Exact full-precision paired McNemar & Wilcoxon across all 3 arms
    out_vis = results["dexprism_cowm_vision"]["sr_wilson95"]["outcomes"]
    out_adm = results["dexprism_cowm_ft_admittance"]["sr_wilson95"]["outcomes"]
    out_rl = results["dexprism_ft_admittance_res_rl"]["sr_wilson95"]["outcomes"]

    pf_vis = results["dexprism_cowm_vision"]["peak_forces_n"]
    pf_adm = results["dexprism_cowm_ft_admittance"]["peak_forces_n"]
    pf_rl = results["dexprism_ft_admittance_res_rl"]["peak_forces_n"]

    return {
        "task": "PegInsertionSide-v1",
        "phase": "phase16a_peg_residual_rl",
        "status": "OK",
        "rc": 0,
        "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
        "uses_mplib": False,
        "uses_toppra": False,
        "has_distinct_wrist_cam": has_distinct_wrist,
        "base_cam_key": base_cam_key,
        "wrist_cam_key": wrist_cam_key,
        "dual_view_spatial_dim": feat_extractor.out_dim,
        "spatial_grid_hw": list(DEFAULT_SPATIAL_GRID_15A),
        "chunk_size": int(chunk_size),
        "replan_every": int(replan_every),
        "flow_euler_steps": DEFAULT_FLOW_EULER_STEPS_15A,
        "cowm_selection_k": int(cowm_k),
        "n_epochs": int(n_epochs),
        "dexprism_config": {
            "lambda_align": DEXPRISM_LAMBDA_ALIGN_15A,
            "lambda_priv": DEXPRISM_LAMBDA_PRIV_15A,
            "lambda_res": DEXPRISM_LAMBDA_RES_15A,
            "deploy_privileged_removed": True,
        },
        "residual_rl_config": {
            "obs_dim": RESIDUAL_OBS_DIM_16A,
            "act_dim": RESIDUAL_ACT_DIM_16A,
            "action_scale": RESIDUAL_ACTION_SCALE_16A,
            "init_log_std": RESIDUAL_INIT_LOG_STD_16A,
            "log_ratio_clamp": PPO_LOG_RATIO_CLAMP_16A,
            "force_penalty_thresh_n": FORCE_PENALTY_THRESH_N_16A,
            "force_penalty_coeff": FORCE_PENALTY_COEFF_16A,
            "action_smooth_coeff": ACTION_SMOOTH_COEFF_16A,
            "peg_rl_steps": int(rl_total_steps),
            "strictly_non_privileged": True,
        },
        "residual_rl_training": {
            "rl_total_steps": int(step_global),
            "rl_episodes": int(len(rl_ep_returns)),
            "rl_mean_return": round(float(np.mean(rl_ep_returns)), 4) if rl_ep_returns else 0.0,
            "rl_train_sr": round(float(np.mean(rl_ep_succs)), 4) if rl_ep_succs else 0.0,
            "rl_mean_peak_force_n": round(float(np.mean(rl_ep_peak_forces)), 3) if rl_ep_peak_forces else 0.0,
            "rl_train_seed_min": min(rl_seeds_used) if rl_seeds_used else -1,
            "rl_train_seed_max": max(rl_seeds_used) if rl_seeds_used else -1,
            "rl_curve": rl_curve,
        },
        "jacobian_fd_check": jacobian_fd_check,
        "physics_dr_applied": {
            "mass_applied": bool(dr_probe.get("mass_applied", False)),
            "friction_applied": bool(dr_probe.get("friction_applied", False)),
        },
        "control_mode": "pd_joint_pos",
        "demo_sr_train_only": round(demo_sr, 4),
        "demo_successes": demo_succ,
        "demo_attempts": demo_attempts,
        "demo_mean_peak_force_n": round(float(np.mean(demo_peak_forces)), 3) if demo_peak_forces else 0.0,
        "n_train_transitions": n_transitions,
        "train_seed_max": max(demo_pool),
        "rl_train_seed_max": max(rl_seeds_used) if rl_seeds_used else max(rl_train_pool),
        "blind_seed_min": min(blind_seeds),
        "arms": results,
        "mcnemar_rl_vs_adm": exact_mcnemar_16a(out_rl, out_adm),
        "mcnemar_rl_vs_vis": exact_mcnemar_16a(out_rl, out_vis),
        "mcnemar_adm_vs_vis": exact_mcnemar_16a(out_adm, out_vis),
        "wilcoxon_peak_force_rl_vs_vis": exact_wilcoxon_16a(pf_rl, pf_vis),
        "wilcoxon_peak_force_rl_vs_adm": exact_wilcoxon_16a(pf_rl, pf_adm),
        "wilcoxon_peak_force_adm_vs_vis": exact_wilcoxon_16a(pf_adm, pf_vis),
    }
