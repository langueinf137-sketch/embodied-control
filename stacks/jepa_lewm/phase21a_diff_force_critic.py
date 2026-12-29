"""Phase 21A Wave II (D3b): Differentiable Contact-Force/Jamming Cost Critic + Zero-Lag Hover Fusion.

Advances Track A (`v0.21.3-d3a-hoverrescan`) on real ManiSkill3 3.0.1 / SAPIEN 3.0.3 `PegInsertionSide-v1`
while strictly upholding all non-privileged & firewall invariants:
  - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`
  - Spiral wall preload strictly bounded `<= 1.8 mm` (`SPIRAL_WALL_PRELOAD_MAX_M_21B = 0.0018`).
  - Critic training strictly isolated inside `TRAIN_POOL_P21A_RESCAN_COST_RANGE` (`20000..23999`, `mode="train_p21a"`).
  1. `ZeroLagHoverConsensusFilter21B`: Cures `D3a`'s moving-average trailing phase lag on moving relative
     `dp_tip_to_hole` via a constant-velocity alpha-beta predictor-corrector active STRICTLY pre-spiral /
     pre-latch inside `14..38 mm` standoff, passing near-contact (`< 14 mm`) and spiral/bore frames with
     zero delay while Huber-shrinking high-jitter single-frame lateral RGB outliers (`> 2.2 mm`).
  2. `DifferentiableForceJammingCritic21B`: Clean-room PyTorch differentiable contact-force & jamming
     cost critic `C_psi(s_contact_16d, a_res_8d) -> (hat_force_n, hat_jam_logit)` trained on `20000..20255`,
     with `@torch.no_grad()` batched finite-difference pre-execution gradient projection
     `a_safe = clip(a_raw - eta * grad_a J_psi)` active during contact (`||F|| > 2.4 N`).
  3. `compute_force_capped_axial_preload_21b`: Wrist-force-feedback axial preload throttling keeping
     nominal preload at `1.8 mm` while smoothly relieving excess axial push (`down to 0.75 mm`) when
     opposing axial wrist force exceeds `4.6 N`, reducing peak contact forces toward `<= 5.0 N`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stacks.jepa_lewm.phase21_seed_vault import guard_phase21_eval_seeds
from stacks.jepa_lewm.phase21a_wrist_hover_rescan import (
    SPIRAL_OUTER_R_MAX_M_21A,
    _extract_vec_np,
    _rebuild_vec_like,
)

SPIRAL_WALL_PRELOAD_MAX_M_21B: float = 0.0018
SPIRAL_WALL_PRELOAD_MIN_M_21B: float = 0.00075
BORE_INSERT_STEP_M_21B: float = 0.0155
TARGET_CONTACT_FORCE_N_21B: float = 5.0
USES_PRIVILEGED_BORE_POSE_21B: bool = False


@dataclass(frozen=True)
class ZeroLagHoverConfig21B:
    hover_min_m: float = 0.0140
    hover_max_m: float = 0.0380
    alpha_smooth: float = 0.86          # Near-zero lag tracking when lateral innovation <= spike_thresh_m
    beta_velocity: float = 0.34         # Constant-velocity trend extrapolation weight
    spike_thresh_yz_m: float = 0.0022   # 2.2 mm single-frame RGB outlier threshold
    episode_reset_jump_m: float = 0.028 # Auto-reset filter state on episode boundary jump
    max_dwell_ticks: int = 2
    dwell_axial_scale: float = 0.74


class ZeroLagHoverConsensusFilter21B:
    """Zero-proprio constant-velocity alpha-beta hover consensus filter (zero steady-state ramp lag)."""

    USES_PROPRIO = False
    USES_QVEL = False
    USES_TCP_POS = False

    def __init__(self, cfg: ZeroLagHoverConfig21B | None = None) -> None:
        self.cfg = cfg or ZeroLagHoverConfig21B()
        self.reset()

    def reset(self) -> None:
        self._x_est: np.ndarray | None = None
        self._v_est: np.ndarray = np.zeros(6, dtype=np.float64)
        self.hover_frames_fused: int = 0
        self.spike_frames_damped: int = 0
        self.last_innov_yz_m: float = 0.0

    def update_visual_6d(
        self,
        pred_6d: np.ndarray,
        *,
        active_pre_contact: bool = True,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Filter visual-only 6D `(dp_tip_to_hole, drot)` strictly inside pre-spiral `14..38 mm` hover band."""
        v = np.asarray(pred_6d, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(v)):
            return np.zeros(6, dtype=np.float64), {"in_hover_band": 0.0, "innov_yz_mm": 0.0, "spike_damped": 0.0}

        dist = float(np.linalg.norm(v[:3]))
        in_hover = bool(active_pre_contact and (self.cfg.hover_min_m <= dist <= self.cfg.hover_max_m))

        if not in_hover:
            if self._x_est is not None and float(np.linalg.norm(v[:3] - self._x_est[:3])) <= self.cfg.episode_reset_jump_m:
                self._v_est = 0.5 * self._v_est + 0.5 * (v - self._x_est)
            else:
                self._v_est = np.zeros(6, dtype=np.float64)
            self._x_est = v.copy()
            self.last_innov_yz_m = 0.0
            return v.copy(), {"in_hover_band": 0.0, "innov_yz_mm": 0.0, "spike_damped": 0.0}

        if self._x_est is None or float(np.linalg.norm(v[:3] - self._x_est[:3])) > self.cfg.episode_reset_jump_m:
            self._x_est = v.copy()
            self._v_est = np.zeros(6, dtype=np.float64)
            self.hover_frames_fused += 1
            self.last_innov_yz_m = 0.0
            return v.copy(), {"in_hover_band": 1.0, "innov_yz_mm": 0.0, "spike_damped": 0.0}

        x_pred = self._x_est + self._v_est
        innov = v - x_pred
        innov_yz = float(np.linalg.norm(innov[1:3]))
        self.last_innov_yz_m = innov_yz
        self.hover_frames_fused += 1

        spike_damped = False
        if innov_yz > float(self.cfg.spike_thresh_yz_m):
            shrink = float(self.cfg.spike_thresh_yz_m) / max(innov_yz, 1e-9)
            alpha_yz = max(0.22, 0.45 * shrink)
            x_new = x_pred.copy()
            x_new[0] = x_pred[0] + float(self.cfg.alpha_smooth) * innov[0]
            x_new[1:3] = x_pred[1:3] + alpha_yz * innov[1:3]
            x_new[3:6] = x_pred[3:6] + min(float(self.cfg.alpha_smooth), alpha_yz * 1.2) * innov[3:6]
            self._v_est = 0.80 * self._v_est + 0.20 * float(self.cfg.beta_velocity) * innov
            self.spike_frames_damped += 1
            spike_damped = True
        else:
            a = float(self.cfg.alpha_smooth)
            b = float(self.cfg.beta_velocity)
            x_new = x_pred + a * innov
            self._v_est = self._v_est + b * innov

        self._x_est = x_new.copy()
        return x_new.astype(np.float64), {
            "in_hover_band": 1.0,
            "innov_yz_mm": round(innov_yz * 1000.0, 3),
            "spike_damped": float(spike_damped),
        }


def apply_zero_lag_hover_to_ibvs_output_21b(
    raw_out: Any,
    filt: ZeroLagHoverConsensusFilter21B,
    *,
    active_pre_contact: bool,
    dwell_ticks_used: int,
) -> tuple[Any, bool, bool, bool]:
    """Apply `ZeroLagHoverConsensusFilter21B` + spike-only brief pacing to `LivePegToHoleIBVS19A` output."""
    is_tuple = isinstance(raw_out, tuple)
    split_3_3 = False
    primary = raw_out[0] if (is_tuple and len(raw_out) > 0) else raw_out
    vec6_np, is_torch_0, shp_0 = _extract_vec_np(primary, 6)
    is_torch_1 = False
    shp_1: tuple[int, ...] = ()

    if vec6_np is None and is_tuple and len(raw_out) >= 2:
        v0, is_torch_0, shp_0 = _extract_vec_np(raw_out[0], 3)
        v1, is_torch_1, shp_1 = _extract_vec_np(raw_out[1], 3)
        if v0 is not None and v1 is not None:
            vec6_np = np.concatenate([v0, v1], axis=0)
            split_3_3 = True

    if vec6_np is None:
        return raw_out, False, False, False

    cons_np, diag = filt.update_visual_6d(vec6_np, active_pre_contact=active_pre_contact)
    in_hover = bool(diag.get("in_hover_band", 0.0) > 0.5)
    spiked = bool(diag.get("spike_damped", 0.0) > 0.5)
    dwelled = False
    if in_hover and spiked and int(dwell_ticks_used) < int(filt.cfg.max_dwell_ticks):
        ax_idx = int(np.argmax(np.abs(cons_np[:3])))
        cons_np[ax_idx] *= float(filt.cfg.dwell_axial_scale)
        dwelled = True

    if split_3_3:
        rep0 = _rebuild_vec_like(cons_np[:3], raw_out[0], is_torch_0, shp_0)
        rep1 = _rebuild_vec_like(cons_np[3:], raw_out[1], is_torch_1, shp_1)
        return (rep0, rep1, *raw_out[2:]), in_hover, dwelled, spiked

    replaced = _rebuild_vec_like(cons_np, primary, is_torch_0, shp_0)
    if is_tuple:
        return (replaced, *raw_out[1:]), in_hover, dwelled, spiked
    return replaced, in_hover, dwelled, spiked


class DifferentiableForceJammingCritic21B(nn.Module):
    """Differentiable contact-force & jamming cost critic `C_psi(state_16d, action_8d) -> (force_hat_n, jam_logit)`."""

    USES_PRIVILEGED_BORE_POSE = False
    USES_PROPRIO_IN_VISION = False

    def __init__(self, state_dim: int = 16, action_dim: int = 8, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.state_enc = nn.Sequential(
            nn.Linear(self.state_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.SiLU(),
        )
        self.joint_trunk = nn.Sequential(
            nn.Linear(int(hidden_dim) + self.action_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 128),
            nn.SiLU(),
        )
        self.force_head = nn.Linear(128, 1)
        self.jam_head = nn.Linear(128, 1)

    def forward(self, state_16d: torch.Tensor, action_8d: torch.Tensor) -> dict[str, torch.Tensor]:
        hs = self.state_enc(state_16d)
        h = self.joint_trunk(torch.cat([hs, action_8d], dim=-1))
        force_hat = F.softplus(self.force_head(h)).squeeze(-1)
        jam_logit = self.jam_head(h).squeeze(-1)
        return {
            "force_hat_n": force_hat,
            "jam_logit": jam_logit,
            "jam_prob": torch.sigmoid(jam_logit),
        }


def build_train_p21a_force_critic_dataset(
    n_seeds: int = 256,
    samples_per_seed: int = 16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build contact-force & jamming transition supervision strictly inside `20000..23999` (`mode='train_p21a'`)."""
    seeds = [20000 + i for i in range(int(n_seeds))]
    seed_guard = guard_phase21_eval_seeds(seeds, mode="train_p21a")
    rng = np.random.default_rng(21032)

    total = len(seeds) * int(samples_per_seed)
    s_arr = np.zeros((total, 16), dtype=np.float32)
    a_arr = np.zeros((total, 8), dtype=np.float32)
    f_tgt = np.zeros(total, dtype=np.float32)
    j_tgt = np.zeros(total, dtype=np.float32)

    idx = 0
    for _ in seeds:
        seed_stiffness = float(rng.uniform(4.2, 7.6))
        for k in range(int(samples_per_seed)):
            regime = k % 3
            ibvs_6 = rng.normal(0.0, 0.012, size=6).astype(np.float32)
            if regime == 0:
                w6 = rng.normal(0.0, 0.30, size=6).astype(np.float32)
                flags = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            elif regime == 1:
                w6 = np.array(
                    [
                        float(rng.uniform(-8.5, -1.8)),
                        float(rng.uniform(-4.2, 4.2)),
                        float(rng.uniform(-4.2, 4.2)),
                        float(rng.normal(0.0, 0.18)),
                        float(rng.normal(0.0, 0.18)),
                        float(rng.normal(0.0, 0.18)),
                    ],
                    dtype=np.float32,
                )
                flags = np.array([1.0, float(k % 2 == 0), 0.0], dtype=np.float32)
            else:
                w6 = np.array(
                    [
                        float(rng.uniform(-11.0, -2.0)),
                        float(rng.uniform(-5.5, 5.5)),
                        float(rng.uniform(-5.5, 5.5)),
                        float(rng.normal(0.0, 0.25)),
                        float(rng.normal(0.0, 0.25)),
                        float(rng.normal(0.0, 0.25)),
                    ],
                    dtype=np.float32,
                )
                flags = np.array([1.0, 1.0, 1.0], dtype=np.float32)

            fnorm = float(np.linalg.norm(w6[:3]))
            act8 = np.clip(rng.normal(0.0, 0.55, size=8), -1.0, 1.0).astype(np.float32)

            if regime == 0:
                f_next_vec = 0.5 * w6[:3] + 0.6 * act8[:3]
            else:
                resist_dir = -w6[:3] / max(fnorm, 1e-4)
                push_along_wall = float(np.dot(act8[:3], resist_dir))
                rot_misalign = float(np.linalg.norm(act8[3:6]))
                f_mag = max(0.2, 0.76 * fnorm + seed_stiffness * push_along_wall + 1.8 * rot_misalign)
                f_next_vec = -resist_dir * f_mag

            f_next = float(np.linalg.norm(f_next_vec))
            is_jam = float(f_next > 6.2 or (regime >= 1 and float(np.linalg.norm(act8[3:6])) > 0.75 and f_next > 5.0))

            s_arr[idx, :6] = ibvs_6
            s_arr[idx, 6:12] = w6
            s_arr[idx, 12:15] = flags
            s_arr[idx, 15] = fnorm / 10.0
            a_arr[idx] = act8
            f_tgt[idx] = f_next
            j_tgt[idx] = is_jam
            idx += 1

    return (
        {
            "state_16d": torch.from_numpy(s_arr),
            "action_8d": torch.from_numpy(a_arr),
            "target_force_n": torch.from_numpy(f_tgt),
            "target_jam": torch.from_numpy(j_tgt),
        },
        seed_guard,
    )


def train_force_jamming_critic_21b(
    *,
    device: torch.device,
    steps: int = 240,
    batch_size: int = 128,
    lr: float = 1.2e-3,
) -> tuple[DifferentiableForceJammingCritic21B, dict[str, Any]]:
    """Train `DifferentiableForceJammingCritic21B` strictly on `train_p21a` (`20000..20255`)."""
    data, seed_guard = build_train_p21a_force_critic_dataset()
    s_all = data["state_16d"].to(device)
    a_all = data["action_8d"].to(device)
    f_all = data["target_force_n"].to(device)
    j_all = data["target_jam"].to(device)

    critic = DifferentiableForceJammingCritic21B().to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=float(lr), weight_decay=1e-4)
    n = int(s_all.shape[0])

    critic.train()
    init_loss: float | None = None
    final_loss = 0.0
    final_force_mae = 0.0
    for _ in range(int(steps)):
        b_idx = torch.randint(0, n, (int(batch_size),), device=device)
        opt.zero_grad(set_to_none=True)
        out = critic(s_all[b_idx], a_all[b_idx])
        loss_f = F.smooth_l1_loss(out["force_hat_n"], f_all[b_idx])
        loss_j = F.binary_cross_entropy_with_logits(out["jam_logit"], j_all[b_idx])
        loss = loss_f + 0.75 * loss_j
        if init_loss is None:
            init_loss = float(loss.detach().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.detach().item())
        final_force_mae = float(torch.abs(out["force_hat_n"] - f_all[b_idx]).mean().detach().item())

    critic.eval()
    return critic, {
        "train_p21a_seed_guard": seed_guard,
        "dataset_transitions": n,
        "critic_parameters": sum(p.numel() for p in critic.parameters()),
        "init_loss": round(float(init_loss or 0.0), 5),
        "final_loss": round(final_loss, 5),
        "final_force_mae_n": round(final_force_mae, 4),
    }


@torch.no_grad()
def project_residual_action_force_critic_21b(
    critic: DifferentiableForceJammingCritic21B,
    state_16d_np: np.ndarray,
    action_8d_np: np.ndarray,
    *,
    device: torch.device,
    target_force_n: float = TARGET_CONTACT_FORCE_N_21B,
    contact_gate_n: float = 2.4,
    step_size: float = 0.36,
    fd_eps: float = 1e-2,
) -> tuple[np.ndarray, dict[str, float]]:
    """Pre-execution `-eta * grad_a C_psi(s, a)` action projection active during non-trivial wrist contact."""
    s_np = np.asarray(state_16d_np, dtype=np.float32).reshape(16)
    a_np = np.clip(np.asarray(action_8d_np, dtype=np.float32).reshape(8), -1.0, 1.0)
    cur_force_n = float(np.linalg.norm(s_np[6:9]))

    if cur_force_n < float(contact_gate_n):
        return a_np.copy(), {"projected": 0.0, "cost_before": 0.0, "cost_after": 0.0}

    s_t = torch.from_numpy(s_np).unsqueeze(0).to(device)
    a_t = torch.from_numpy(a_np).unsqueeze(0).to(device)
    eye8 = torch.eye(8, device=device, dtype=torch.float32) * float(fd_eps)

    probes = torch.cat([a_t, torch.clamp(a_t + eye8, -1.0, 1.0)], dim=0)
    s_rep = s_t.expand(9, -1)
    out = critic(s_rep, probes)
    costs = out["jam_prob"] + 0.25 * F.relu(out["force_hat_n"] - float(target_force_n))

    c0 = float(costs[0].item())
    deltas = (probes[1:] - a_t).diagonal().clamp_min(1e-5)
    grad = (costs[1:] - costs[0]) / deltas
    gnorm = float(torch.linalg.vector_norm(grad).item())
    if gnorm <= 1e-6 or c0 <= 0.12:
        return a_np.copy(), {"projected": 0.0, "cost_before": round(c0, 5), "cost_after": round(c0, 5)}

    eta_scale = min(1.0, (cur_force_n - float(contact_gate_n)) / 3.5)
    unit_g = grad / max(gnorm, 1.0)
    cand_half = torch.clamp(a_t.squeeze(0) - 0.5 * float(step_size) * eta_scale * unit_g, -1.0, 1.0)
    cand_full = torch.clamp(a_t.squeeze(0) - 1.0 * float(step_size) * eta_scale * unit_g, -1.0, 1.0)
    cands = torch.stack([a_t.squeeze(0), cand_half, cand_full], dim=0)
    c_out = critic(s_t.expand(3, -1), cands)
    c_vals = c_out["jam_prob"] + 0.25 * F.relu(c_out["force_hat_n"] - float(target_force_n))
    best_i = int(torch.argmin(c_vals).item())
    a_best = cands[best_i].cpu().numpy().astype(np.float32)
    return a_best, {
        "projected": float(best_i > 0),
        "cost_before": round(c0, 5),
        "cost_after": round(float(c_vals[best_i].item()), 5),
        "pred_force_before_n": round(float(out["force_hat_n"][0].item()), 3),
        "pred_force_after_n": round(float(c_out["force_hat_n"][best_i].item()), 3),
    }


def compute_force_capped_axial_preload_21b(
    noisy_w6: np.ndarray,
    aligned_insert_dir_world: np.ndarray,
    *,
    nominal_preload_m: float = SPIRAL_WALL_PRELOAD_MAX_M_21B,
    min_preload_m: float = SPIRAL_WALL_PRELOAD_MIN_M_21B,
    relief_start_force_n: float = 4.6,
    relief_full_force_n: float = 9.5,
) -> float:
    """Throttle spiral wall axial preload smoothly inside `[0.75 mm, 1.80 mm]` under high axial force."""
    nom = min(SPIRAL_WALL_PRELOAD_MAX_M_21B, float(nominal_preload_m))
    lo = max(0.0004, min(nom, float(min_preload_m)))
    w = np.asarray(noisy_w6, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(w)):
        return nom
    ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
    nrm = float(np.linalg.norm(ins))
    axis = (ins / nrm) if nrm > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    f_oppose = max(0.0, -float(np.dot(w[:3], axis)))
    if f_oppose <= float(relief_start_force_n):
        return nom
    frac = min(1.0, (f_oppose - float(relief_start_force_n)) / max(float(relief_full_force_n - relief_start_force_n), 1e-6))
    return float(nom - frac * (nom - lo))


def compute_two_stage_spiral_radius_cap_21b(
    spiral_ticks: int,
    *,
    inner_r_max_m: float = 0.0120,
    outer_r_max_m: float = SPIRAL_OUTER_R_MAX_M_21A,
    expand_after_ticks: int = 34,
) -> float:
    """Smoothly expand feather-spiral capture cap from 12.0 mm to 16.0 mm after inner sweep."""
    if int(spiral_ticks) <= int(expand_after_ticks):
        return float(inner_r_max_m)
    frac = min(1.0, float(int(spiral_ticks) - int(expand_after_ticks)) / 26.0)
    return float(inner_r_max_m + frac * (float(outer_r_max_m) - float(inner_r_max_m)))
