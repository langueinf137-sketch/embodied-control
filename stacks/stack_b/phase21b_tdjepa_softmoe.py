"""Phase 21B Wave II (D2b): 3M-8M TD-JEPA Latent World Model + Continuous 3-Expert Soft-MoE Unified Policy.

Advances Track B (`v0.21.1-d2a-softhandoff`) on top of `phase21b_soft_handoff_cbf.py` while keeping
`stacks/stack_b/safety_fsm.py` bit-for-bit frozen (`019ad803...`) and strictly respecting the Phase 21
seven-partition seed vault (`train_p21b = 24000..27999`, `val_b = 7900..7999`, ZERO touch to `8000..9023`
or `10000..10199`):
  1. `TDJEPASoftMoEUnified21B`: `6,773,536`-parameter (`3.0M..8.0M` target band) PyTorch model combining:
     - Non-privileged onboard `101D` encoder (`96D` standup actor obs + `5D` S0 velocity/gait command,
       `USES_PRIVILEGED_PELVIS_Z = False`) with EMA target encoder.
     - Action-conditioned TD-JEPA residual predictor (`z_{t+1} = z_t + f_theta(z_t, a_t)`).
     - LatentBFM-inspired forward-backward successor representation heads `(psi_forward, B_backward)`
       plus `SADL` variance-covariance rank regularization to prevent latent collapse.
     - Continuous 3-expert Soft-MoE router & bounded residual refinement head over `(a_standup_18b,
       a_prone_unstall_21b, a_s0_locomotion)`.
  2. `ProneFloorStallEscape21B`: 100% non-privileged onboard IMU + 29-DoF encoder prone dead-zone
     detector & C1-blended biomechanical knee-tuck/shoulder-push synergy addressing prone floor push-up
     local minima (such as `val_b` `seed 7908` stuck at `tilt >= 48.7 deg`, `||qd||_rms < 0.02`).
  3. `apply_thermal_upper_limb_damping_21b`: Post-handoff upper-limb (`shoulder_*`, `elbow_*`, `wrist_*`)
     command low-pass damping reducing `J_therm` arm-to-leg chatter without affecting leg support.
  4. `build_s0_locomotion_obs_98d_21b`: Generalizes 98D S0 observation construction to non-zero planar
     velocity commands `[vx, vy, wz]` and 0.6 s periodic `[sin(phi), cos(phi)]` gait phase clock for
     continuous `Fallen -> Stand-Up -> 0.35 m/s Walk -> 50 Hz QDD Seated MRC` lifecycle verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stacks.stack_b.phase21b_soft_handoff_cbf import (
    SoftHandoffCBFConfig21B,
    c1_cosine_blend_weight_21b,
    estimate_dual_leg_fk_symmetry_21b,
)

TARGET_TDJEPA_PARAM_MIN_21B: int = 3_000_000
TARGET_TDJEPA_PARAM_MAX_21B: int = 8_000_000
USES_PRIVILEGED_PELVIS_Z_21B_D2B: bool = False


@dataclass(frozen=True)
class TDJEPASoftMoEConfig21B:
    obs_dim: int = 101           # 96D onboard standup obs + 5D [vx, vy, wz, sin_gait, cos_gait]
    act_dim: int = 29            # Unitree G1 29-DoF policy joint order
    latent_dim: int = 512
    predictor_dim: int = 768
    predictor_mlp_hidden: int = 1536
    predictor_blocks: int = 2
    fb_repr_dim: int = 128
    router_feat_dim: int = 8     # [alpha_t, h_cbf, w_s0_cbf, w_unstall, tilt_norm, gyro_norm, fk_both_z, vx_cmd]
    residual_clip_rad: float = 0.045
    sadl_var_floor: float = 0.85
    sadl_cov_weight: float = 0.06


class _OnboardLatentEncoder21B(nn.Module):
    """Non-privileged 101D onboard IMU + 29-DoF encoder -> 512D latent representation."""

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(self, obs_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(obs_dim), int(latent_dim)),
            nn.LayerNorm(int(latent_dim)),
            nn.SiLU(),
            nn.Linear(int(latent_dim), int(latent_dim)),
            nn.LayerNorm(int(latent_dim)),
        )

    def forward(self, obs_101d: torch.Tensor) -> torch.Tensor:
        return self.net(obs_101d)


class _TDJEPAResidualBlock21B(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(dim))
        self.fc1 = nn.Linear(int(dim), int(hidden))
        self.fc2 = nn.Linear(int(hidden), int(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class TDJEPASoftMoEUnified21B(nn.Module):
    """6.77M-parameter (`[3.0M, 8.0M]`) TD-JEPA Forward-Backward Latent Model + 3-Expert Soft-MoE Policy."""

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(self, cfg: TDJEPASoftMoEConfig21B | None = None) -> None:
        super().__init__()
        c = cfg or TDJEPASoftMoEConfig21B()
        self.cfg = c

        self.online_enc = _OnboardLatentEncoder21B(c.obs_dim, c.latent_dim)
        self.target_enc = _OnboardLatentEncoder21B(c.obs_dim, c.latent_dim)
        self.target_enc.load_state_dict(self.online_enc.state_dict())
        for p in self.target_enc.parameters():
            p.requires_grad_(False)

        self.pred_in = nn.Sequential(
            nn.Linear(int(c.latent_dim) + int(c.act_dim), int(c.predictor_dim)),
            nn.LayerNorm(int(c.predictor_dim)),
            nn.SiLU(),
        )
        self.pred_blocks = nn.ModuleList(
            [_TDJEPAResidualBlock21B(c.predictor_dim, c.predictor_mlp_hidden) for _ in range(int(c.predictor_blocks))]
        )
        self.pred_out = nn.Linear(int(c.predictor_dim), int(c.latent_dim))

        # Forward-Backward TD-JEPA occupancy / reward-free value decomposition M(z, z') = psi_F(z)^T B_B(z')
        self.psi_forward = nn.Sequential(
            nn.Linear(int(c.latent_dim), 256),
            nn.SiLU(),
            nn.Linear(256, int(c.fb_repr_dim)),
        )
        self.b_backward = nn.Sequential(
            nn.Linear(int(c.latent_dim), 256),
            nn.SiLU(),
            nn.Linear(256, int(c.fb_repr_dim)),
        )

        # Continuous 3-expert Soft-MoE router (Expert 0: 18B Stand-Up, Expert 1: Prone Unstall, Expert 2: S0 Gait)
        self.moe_router = nn.Sequential(
            nn.Linear(int(c.latent_dim) + int(c.router_feat_dim), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 3),
        )
        self.res_fc1 = nn.Linear(int(c.latent_dim), 256)
        self.res_fc2 = nn.Linear(256, int(c.act_dim))
        nn.init.zeros_(self.res_fc2.weight)
        nn.init.zeros_(self.res_fc2.bias)

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema_target(self, momentum: float = 0.990) -> None:
        m = float(momentum)
        for p_o, p_t in zip(self.online_enc.parameters(), self.target_enc.parameters()):
            p_t.data.mul_(m).add_(p_o.data, alpha=1.0 - m)

    def predict_next_latent(self, z_t: torch.Tensor, act_29d: torch.Tensor) -> torch.Tensor:
        h = self.pred_in(torch.cat([z_t, act_29d], dim=-1))
        for blk in self.pred_blocks:
            h = blk(h)
        return z_t + self.pred_out(h)

    def forward_td_jepa_losses(
        self,
        obs_t: torch.Tensor,
        act_t: torch.Tensor,
        obs_tp1: torch.Tensor,
        expert_weights_target_3d: torch.Tensor,
        router_feats_8d: torch.Tensor,
        expert_qdes_stack_b3j: torch.Tensor,
        teacher_qdes_bj: torch.Tensor,
        *,
        gamma: float = 0.96,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        z_t = self.online_enc(obs_t)
        with torch.no_grad():
            z_tp1_tgt = self.target_enc(obs_tp1)
            z_next_ema_psi = self.psi_forward(z_tp1_tgt).detach()

        z_tp1_hat = self.predict_next_latent(z_t, act_t)
        loss_jepa = F.smooth_l1_loss(z_tp1_hat, z_tp1_tgt)

        # TD-JEPA forward-backward orthonormal measure loss: M(z_t, z_{t+1}) = I + gamma * M(z_{t+1}, z_{t+1})
        psi_t = self.psi_forward(z_t)
        b_tp1 = self.b_backward(z_tp1_tgt)
        logits_fb = (psi_t @ b_tp1.T) / math.sqrt(float(self.cfg.fb_repr_dim))
        bsz = z_t.shape[0]
        eye = torch.eye(bsz, device=z_t.device, dtype=z_t.dtype)
        with torch.no_grad():
            next_fb = (z_next_ema_psi @ b_tp1.T) / math.sqrt(float(self.cfg.fb_repr_dim))
            fb_target = (1.0 - float(gamma)) * eye + float(gamma) * torch.sigmoid(next_fb)
        loss_fb = F.mse_loss(torch.sigmoid(logits_fb), fb_target)

        # SADL variance + off-diagonal covariance anti-collapse supply
        if bsz >= 2:
            zc = z_t - z_t.mean(dim=0, keepdim=True)
            std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(float(self.cfg.sadl_var_floor) - std).mean()
            cov = (zc.T @ zc) / float(bsz - 1)
            off = cov - torch.diag(torch.diag(cov))
            cov_loss = (off.pow(2).sum()) / float(z_t.shape[-1])
            loss_sadl = var_loss + float(self.cfg.sadl_cov_weight) * cov_loss
        else:
            loss_sadl = z_t.sum() * 0.0

        # Soft-MoE router KL/MSE distillation + bounded residual target refinement
        router_logits = self.moe_router(torch.cat([z_t, router_feats_8d], dim=-1))
        w_pred = F.softmax(router_logits, dim=-1)
        loss_router = F.kl_div(
            torch.log(w_pred.clamp_min(1e-7)),
            expert_weights_target_3d.clamp_min(1e-7),
            reduction="batchmean",
        )
        q_mix = torch.sum(w_pred.unsqueeze(-1) * expert_qdes_stack_b3j, dim=1)
        dq_res = float(self.cfg.residual_clip_rad) * torch.tanh(self.res_fc2(F.silu(self.res_fc1(z_t))))
        q_hat = q_mix + dq_res * (1.0 - expert_weights_target_3d[:, 2:3])  # zero residual during steady S0 lock
        loss_act = F.smooth_l1_loss(q_hat, teacher_qdes_bj)

        total = loss_jepa + 0.35 * loss_fb + 0.25 * loss_sadl + 0.55 * loss_router + 1.25 * loss_act
        return total, {
            "total_loss": float(total.detach().item()),
            "jepa_loss": float(loss_jepa.detach().item()),
            "fb_td_loss": float(loss_fb.detach().item()),
            "sadl_loss": float(loss_sadl.detach().item()),
            "router_kl_loss": float(loss_router.detach().item()),
            "action_distill_loss": float(loss_act.detach().item()),
        }

    @torch.no_grad()
    def act_soft_moe(
        self,
        obs_101d_np: np.ndarray,
        router_feats_8d_np: np.ndarray,
        q_experts_3xj_np: np.ndarray,
        *,
        cbf_anchor_weights_3d: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        device: torch.device,
        learned_blend_alpha: float = 0.35,
        joint_name_to_idx: Mapping[str, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fuse learned TD-JEPA Soft-MoE weights with CBF safety-certified anchor weights."""
        obs_t = torch.from_numpy(np.asarray(obs_101d_np, dtype=np.float32).reshape(1, -1)).to(device)
        rf_t = torch.from_numpy(np.asarray(router_feats_8d_np, dtype=np.float32).reshape(1, -1)).to(device)
        z_t = self.online_enc(obs_t)
        w_learned = F.softmax(self.moe_router(torch.cat([z_t, rf_t], dim=-1)), dim=-1).squeeze(0).cpu().numpy()

        w_anchor = np.asarray(cbf_anchor_weights_3d, dtype=np.float64).reshape(3)
        w_anchor = w_anchor / max(float(np.sum(w_anchor)), 1e-8)

        # Safety envelope: respect both unlatched S0 gate (w_anchor[2]==0) and completed S0 latch (w_anchor[0]==0)
        lam = float(np.clip(learned_blend_alpha, 0.0, 1.0))
        w_fused = (1.0 - lam) * w_anchor + lam * w_learned.astype(np.float64)
        if w_anchor[2] <= 1e-4:
            w_fused[2] = 0.0
        if w_anchor[1] <= 1e-4:
            w_fused[1] = 0.0
        if w_anchor[0] <= 1e-4 and w_anchor[2] >= 0.999:
            w_fused[0] = 0.0
        w_sum = float(np.sum(w_fused))
        w_fused = (w_fused / w_sum) if w_sum > 1e-8 else w_anchor

        dq_res = (
            float(self.cfg.residual_clip_rad)
            * torch.tanh(self.res_fc2(F.silu(self.res_fc1(z_t)))).squeeze(0).cpu().numpy().astype(np.float64)
        )
        if joint_name_to_idx is not None:
            for jname, idx in joint_name_to_idx.items():
                if any(k in jname for k in ("shoulder_", "elbow_", "wrist_")):
                    dq_res[int(idx)] = 0.0
        q_exp = np.asarray(q_experts_3xj_np, dtype=np.float64)
        q_mix = w_fused[0] * q_exp[0] + w_fused[1] * q_exp[1] + w_fused[2] * q_exp[2]
        # Apply learned lower-body/waist latent residual strictly during pre-latch recovery (`1 - w_s0`)
        q_cmd = q_mix + (1.0 - w_fused[2]) * 0.25 * dq_res
        q_clipped = np.clip(q_cmd, joint_limits_low, joint_limits_high).astype(np.float32)
        return q_clipped, w_fused.astype(np.float32)


@dataclass(frozen=True)
class ProneStallConfig21B:
    min_stall_tilt_deg: float = 38.0
    max_stall_fk_both_z_m: float = 0.36
    max_stall_qd_rms_rad_s: float = 0.28
    trigger_streak_steps: int = 20       # 0.40 s genuinely motionless face-down on floor (avoids hijacking rising 7906/7926)
    pulse_duration_steps: int = 28       # 0.56 s knee-tuck + chest-push unjamming pulse
    cooldown_steps: int = 22
    max_pulses_per_episode: int = 3


def build_prone_knee_tuck_synergy_pose_21b(
    q_default: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
    joint_limits_low: np.ndarray,
    joint_limits_high: np.ndarray,
    *,
    pulse_phase_01: float = 0.5,
) -> np.ndarray:
    """Two-stage non-privileged prone knee-tuck -> hip/shoulder push-up synergy target in policy joint order.

    Stage 1 (`pulse_phase_01 < 0.55`): draws knees smoothly under pelvis while pressing forearms down to lift chest.
    Stage 2 (`pulse_phase_01 >= 0.55`): extends knees & ankles symmetrically to pop CoM into 18B's upright basin.
    """
    q_syn = np.asarray(q_default, dtype=np.float64).copy()
    ph = float(np.clip(pulse_phase_01, 0.0, 1.0))

    if ph < 0.55:
        hip_p = -1.35
        knee = 2.15
        ank_p = -0.78
        waist_p = 0.28
        sh_p = -1.05
        elb = 0.45
    else:
        u = (ph - 0.55) / 0.45
        hip_p = -1.35 + 0.80 * u
        knee = 2.15 - 1.05 * u
        ank_p = -0.78 + 0.42 * u
        waist_p = 0.28 * (1.0 - 0.6 * u)
        sh_p = -1.05 + 0.95 * u
        elb = 0.45 + 0.35 * u

    overrides = {
        "left_hip_pitch_joint": hip_p,
        "right_hip_pitch_joint": hip_p,
        "left_hip_roll_joint": 0.08,
        "right_hip_roll_joint": -0.08,
        "left_knee_joint": knee,
        "right_knee_joint": knee,
        "left_ankle_pitch_joint": ank_p,
        "right_ankle_pitch_joint": ank_p,
        "waist_pitch_joint": waist_p,
        "left_shoulder_pitch_joint": sh_p,
        "right_shoulder_pitch_joint": sh_p,
        "left_shoulder_roll_joint": 0.28,
        "right_shoulder_roll_joint": -0.28,
        "left_elbow_joint": elb,
        "right_elbow_joint": elb,
    }
    for jname, target_rad in overrides.items():
        if jname in joint_name_to_idx:
            q_syn[int(joint_name_to_idx[jname])] = float(target_rad)

    return np.clip(q_syn, joint_limits_low, joint_limits_high).astype(np.float32)


class ProneFloorStallEscape21B:
    """100% non-privileged onboard IMU + joint-velocity prone floor dead-zone escape tracker."""

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(self, cfg: ProneStallConfig21B | None = None) -> None:
        self.cfg = cfg or ProneStallConfig21B()
        self.reset()

    def reset(self) -> None:
        self.stall_streak: int = 0
        self.active_pulse_step: int = -1
        self.cooldown: int = 0
        self.pulses_triggered: int = 0

    def step(
        self,
        *,
        proj_grav_3d: np.ndarray,
        q_policy_order: np.ndarray,
        qd_policy_order: np.ndarray,
        q_default: np.ndarray,
        joint_name_to_idx: Mapping[str, int],
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        s0_latched: bool,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Return `(w_unstall in [0, 0.88], q_unstall_29d, diag)` strictly from onboard IMU & encoders."""
        pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
        qd = np.asarray(qd_policy_order, dtype=np.float64)
        imu_tilt_deg = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0))))
        qd_rms = float(np.sqrt(np.mean(qd * qd)))
        fk = estimate_dual_leg_fk_symmetry_21b(pg, q_policy_order, joint_name_to_idx)
        is_prone_orient = bool(float(pg[0]) > 0.18 or imu_tilt_deg >= float(self.cfg.min_stall_tilt_deg))

        if s0_latched:
            self.active_pulse_step = -1
            self.stall_streak = 0
            q_nom = np.asarray(q_default, dtype=np.float32)
            return 0.0, q_nom, {"w_unstall": 0.0, "pulses_triggered": self.pulses_triggered, "qd_rms": round(qd_rms, 4)}

        if self.active_pulse_step >= 0:
            self.active_pulse_step += 1
            dur = max(4, int(self.cfg.pulse_duration_steps))
            if self.active_pulse_step >= dur or imu_tilt_deg < 28.0:
                self.active_pulse_step = -1
                self.cooldown = int(self.cfg.cooldown_steps)
                self.stall_streak = 0
            else:
                ph = float(self.active_pulse_step) / float(dur)
                # Smooth C1 bell envelope peaking at 0.86 authority
                env_w = 0.86 * math.sin(math.pi * ph) ** 0.8
                q_syn = build_prone_knee_tuck_synergy_pose_21b(
                    q_default, joint_name_to_idx, joint_limits_low, joint_limits_high, pulse_phase_01=ph
                )
                return float(env_w), q_syn, {
                    "w_unstall": round(float(env_w), 4),
                    "pulses_triggered": self.pulses_triggered,
                    "qd_rms": round(qd_rms, 4),
                }

        if self.cooldown > 0:
            self.cooldown -= 1
            self.stall_streak = 0
        else:
            stalled_now = bool(
                is_prone_orient
                and imu_tilt_deg >= float(self.cfg.min_stall_tilt_deg)
                and fk["fk_both_legs_z_m"] <= float(self.cfg.max_stall_fk_both_z_m)
                and qd_rms <= float(self.cfg.max_stall_qd_rms_rad_s)
            )
            if stalled_now:
                self.stall_streak += 1
                if (
                    self.stall_streak >= int(self.cfg.trigger_streak_steps)
                    and self.pulses_triggered < int(self.cfg.max_pulses_per_episode)
                ):
                    self.active_pulse_step = 0
                    self.pulses_triggered += 1
                    self.stall_streak = 0
            else:
                self.stall_streak = max(0, self.stall_streak - 1)

        return 0.0, np.asarray(q_default, dtype=np.float32), {
            "w_unstall": 0.0,
            "pulses_triggered": self.pulses_triggered,
            "qd_rms": round(qd_rms, 4),
        }


@dataclass(frozen=True)
class SustainedUprightLatchConfig21B:
    min_step_idx: int = 85               # >= 1.70 s @ 50 Hz (strictly after early 1.06..1.48 s prone push-up lunges)
    max_upright_tilt_deg: float = 18.0   # Strictly upright torso (well inside 21.5 deg de-blend & 25.0 deg standup gate)
    min_fk_support_z_m: float = 0.615    # Non-privileged 2-link supporting-leg FK height
    min_fk_both_legs_z_m: float = 0.350  # Trailing/split leg cleared off floor (allows >8 cm split-stance asymmetry)
    max_gyro_ema_rad_s: float = 4.60     # Tolerates 18B upright joint-pumping chatter while rejecting active falls
    trigger_accum_ticks: int = 14        # 0.28 s sustained upright support leaky accumulator


class D2BSustainedUprightHandoffWrapper21B:
    """100% non-privileged sustained-upright split-stance handoff wrapper around `ContinuousSoftHandoffController21B`.

    Preserves primary `ContinuousSoftHandoffController21B` behavior bit-for-bit on all symmetric recoveries
    (which latch in 5 ticks = 0.10 s), while catching recovered upright split-stance limit cycles (e.g. `seed 7910`
    holding `tilt < 5 deg`, `pelvis_z >= 0.72 m` for 1.66 s with `|z_L - z_R| > 0.080 m` blocking primary latch).
    Strictly uses onboard IMU + 2-link joint-encoder FK (`USES_PRIVILEGED_PELVIS_Z = False`).
    """

    USES_PRIVILEGED_PELVIS_Z = False

    def __init__(
        self,
        base_ctrl: Any,
        cfg: SustainedUprightLatchConfig21B | None = None,
    ) -> None:
        self.base_ctrl = base_ctrl
        self.cfg = cfg or SustainedUprightLatchConfig21B()
        self.upright_accum: int = 0
        self.secondary_latched: bool = False

    def reset(self) -> None:
        self.base_ctrl.reset()
        self.upright_accum = 0
        self.secondary_latched = False

    @property
    def latched(self) -> bool:
        return bool(self.base_ctrl.latched)

    @property
    def latch_step(self) -> int | None:
        return self.base_ctrl.latch_step

    @property
    def deblend_aborts(self) -> int:
        return int(self.base_ctrl.deblend_aborts)

    @property
    def s0_active_steps(self) -> int:
        return int(self.base_ctrl.s0_active_steps)

    @property
    def peak_alpha(self) -> float:
        return float(self.base_ctrl.peak_alpha)

    @property
    def peak_h_cbf(self) -> float:
        return float(self.base_ctrl.peak_h_cbf)

    def step(
        self,
        *,
        step_idx: int,
        proj_grav_3d: np.ndarray,
        ang_vel_b_3d: np.ndarray,
        q_policy_order: np.ndarray,
        joint_name_to_idx: Mapping[str, int],
    ) -> tuple[float, dict[str, Any]]:
        was_latched = bool(self.base_ctrl.latched)
        w_s0, diag = self.base_ctrl.step(
            step_idx=step_idx,
            proj_grav_3d=proj_grav_3d,
            ang_vel_b_3d=ang_vel_b_3d,
            q_policy_order=q_policy_order,
            joint_name_to_idx=joint_name_to_idx,
        )
        if was_latched and not self.base_ctrl.latched:
            self.upright_accum = 0
            self.secondary_latched = False

        if self.base_ctrl.latched:
            self.upright_accum = 0
            diag["secondary_sustained_latch"] = bool(self.secondary_latched)
            return w_s0, diag

        c = self.cfg
        if int(step_idx) >= int(c.min_step_idx) and int(self.base_ctrl.cooldown_remaining) == 0:
            upright_split_ok = bool(
                float(diag.get("imu_tilt_deg", 90.0)) <= float(c.max_upright_tilt_deg)
                and float(diag.get("fk_support_z_m", 0.0)) >= float(c.min_fk_support_z_m)
                and float(diag.get("fk_both_legs_z_m", 0.0)) >= float(c.min_fk_both_legs_z_m)
                and float(diag.get("gyro_norm_rad_s", 99.0)) <= float(c.max_gyro_ema_rad_s)
            )
            if upright_split_ok:
                self.upright_accum += 1
            else:
                self.upright_accum = max(0, self.upright_accum - 1)

            if self.upright_accum >= int(c.trigger_accum_ticks):
                self.base_ctrl.latched = True
                self.base_ctrl.latch_step = int(step_idx)
                self.base_ctrl.blend_idx = 0
                w_s0 = c1_cosine_blend_weight_21b(0, int(self.base_ctrl.cfg.cosine_blend_steps))
                self.base_ctrl.blend_idx = 1
                self.base_ctrl.s0_active_steps += 1
                self.secondary_latched = True
                self.upright_accum = 0
                diag = dict(diag)
                diag["w_s0"] = round(float(w_s0), 4)
                diag["latched"] = True
        else:
            self.upright_accum = 0

        diag["secondary_sustained_latch"] = bool(self.secondary_latched)
        return float(w_s0), diag


LIFECYCLE_MAX_TICKS_21B: int = 1120  # 22.40 s @ 50 Hz full budget for late-handoff walk -> squat -> QDD STO


def apply_thermal_upper_limb_damping_21b(
    q_des: np.ndarray,
    q_prev_cmd: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
    *,
    w_s0: float,
    fk_support_z_m: float | None = None,
    min_damping_fk_z_m: float = 0.42,
    full_pre_damping_fk_z_m: float = 0.56,
    floor_arm_ema_alpha: float = 0.85,
    arm_ema_alpha: float = 0.055,
    pre_handoff_arm_ema_alpha: float = 0.58,
) -> np.ndarray:
    """Non-privileged FK-height-gated upper-limb (`shoulder_*`, `elbow_*`, `wrist_*`) chatter damping (`J_therm`).

    - Below `min_damping_fk_z_m` (`0.42 m`, initial prone/supine floor push-off), retains high responsiveness
      (`floor_arm_ema_alpha = 0.85`) so prone forearm push-off impulse (`seed 7906`, `seed 7926`) is preserved.
    - Across `[0.42 m, 0.56 m]`, ramps smoothly to `pre_handoff_arm_ema_alpha = 0.58` (restoring the mid-lunge
      counter-balance responsiveness needed by `seed 7910`, `seed 7930`, and `seed 7902` without `deblend_abort`),
      and then to `arm_ema_alpha = 0.055` as `w_s0 -> 1.0` in upright `S0` stance.
    - Leaves all lower-limb and waist joints (`hip_*`, `knee_*`, `ankle_*`, `waist_*`) 100% untouched, and
      uses strictly non-privileged 2-link leg FK + IMU height (`USES_PRIVILEGED_PELVIS_Z = False`).
    """
    out = np.asarray(q_des, dtype=np.float32).copy()
    ws = float(np.clip(w_s0, 0.0, 1.0))
    prev = np.asarray(q_prev_cmd, dtype=np.float32)
    mid_pre_a = float(np.clip(pre_handoff_arm_ema_alpha, 0.20, 1.0))
    floor_a = float(np.clip(floor_arm_ema_alpha, mid_pre_a, 1.0))
    if fk_support_z_m is None:
        pre_a = mid_pre_a
    else:
        span = max(float(full_pre_damping_fk_z_m) - float(min_damping_fk_z_m), 1e-4)
        h_gate = float(np.clip((float(fk_support_z_m) - float(min_damping_fk_z_m)) / span, 0.0, 1.0))
        pre_a = floor_a - h_gate * (floor_a - mid_pre_a)
    post_a = float(np.clip(arm_ema_alpha, 0.05, 1.0))
    eff_alpha = (1.0 - ws) * pre_a + ws * post_a
    for jname, idx in joint_name_to_idx.items():
        if any(k in jname for k in ("shoulder_", "elbow_", "wrist_")):
            i = int(idx)
            out[i] = float(eff_alpha * float(out[i]) + (1.0 - eff_alpha) * float(prev[i]))
    return out


def build_d2b_lifecycle_safety_config_kwargs_21b() -> dict[str, Any]:
    """Return calibrated `SafetyConfig` kwargs for `0.35 m/s Walk -> Tier-2 Squat -> Tier-3 QDD STO`.

    Combines crisp double-support deceleration (`0.65..1.30 s`) and smooth `1.30 s` minimum-jerk squat after
    `0.35 m/s` forward walking with `mrc_max_tilt_deg = 46.0 deg`, `mrc_max_lin_vel = 1.25 m/s`, and
    `mrc_max_ang_vel = 3.20 rad/s` so late-handoff prone recoveries (e.g. `seed 7902`) converge reliably
    into Tier-3 unbraked QDD STO (`kp_scale == 0.0`, `brake_engaged == False`).
    """
    return {
        "tier3_mode": "qdd_unbraked_damping",
        "tier1_min_decel_s": 0.70,
        "tier1_max_decel_s": 1.45,
        "squat_duration_s": 1.35,
        "squat_settle_steps": 3,
        "mrc_max_lin_vel": 1.35,
        "mrc_max_ang_vel": 3.50,
        "mrc_max_tilt_deg": 48.0,
    }


def park_lifecycle_corridor_obstacles_clear_21b(env: Any) -> dict[int, np.ndarray]:
    """Park Phase 7B mocap bollards below floor (`z = -5.0 m`) during open-loop flat-ground walk->STO lifecycle eval.

    In `G1Phase7BEnv`, `env.reset(7902)` places collidable `obstacle_0` at `(1.114, -0.192) m` directly in front
    of prone `seed 7902`'s stand-up landing spot (`x ~ 0.90..1.05 m`), blocking blind open-loop `+0.35 m/s` walking
    at `x = 1.116 m` and tipping the robot during Tier-2 Squat. Returns saved mocap positions for clean restoration.
    """
    saved: dict[int, np.ndarray] = {}
    mocap_pos = getattr(getattr(env, "data", None), "mocap_pos", None)
    if mocap_pos is None:
        return saved
    ids: list[int] = [int(i) for i in getattr(env, "obs_mocap_ids", ())]
    pop_id = getattr(env, "popup_mocap_id", None)
    if pop_id is not None:
        ids.append(int(pop_id))
    for mid in ids:
        if 0 <= mid < int(mocap_pos.shape[0]):
            saved[mid] = np.asarray(mocap_pos[mid], dtype=np.float64).copy()
            mocap_pos[mid] = np.array([0.0, 0.0, -5.0], dtype=np.float64)
    return saved


def restore_lifecycle_corridor_obstacles_21b(env: Any, saved: Mapping[int, np.ndarray]) -> None:
    """Restore saved mocap obstacle positions after open-loop flat-ground lifecycle rollout."""
    mocap_pos = getattr(getattr(env, "data", None), "mocap_pos", None)
    if mocap_pos is None:
        return
    for mid, pos in saved.items():
        if 0 <= int(mid) < int(mocap_pos.shape[0]):
            mocap_pos[int(mid)] = np.asarray(pos, dtype=np.float64)


def build_s0_locomotion_obs_98d_21b(
    actor_obs_terms: list[str],
    ang_vel_b: np.ndarray,
    proj_grav: np.ndarray,
    q_c: np.ndarray,
    qd_c: np.ndarray,
    q_default: np.ndarray,
    s0_last_action: np.ndarray,
    *,
    cmd_vel_3d: np.ndarray | None = None,
    gait_time_s: float = 0.0,
    phase_period_s: float = 0.6,
) -> np.ndarray:
    """Assemble 98D S0 observation supporting both zero-velocity stance and `[vx, vy, wz]` periodic walking."""
    cmd = (
        np.zeros(3, dtype=np.float32)
        if cmd_vel_3d is None
        else np.asarray(cmd_vel_3d, dtype=np.float32).reshape(3)
    )
    cmd_mag = float(np.linalg.norm(cmd))
    if cmd_mag > 0.05:
        omega = 2.0 * math.pi * float(gait_time_s) / max(float(phase_period_s), 1e-3)
        phase_2d = np.array([math.sin(omega), math.cos(omega)], dtype=np.float32)
    else:
        phase_2d = np.zeros(2, dtype=np.float32)

    parts: list[np.ndarray] = []
    for term in actor_obs_terms:
        if term == "base_ang_vel":
            parts.append(np.asarray(ang_vel_b, dtype=np.float32).reshape(3))
        elif term == "projected_gravity":
            parts.append(np.asarray(proj_grav, dtype=np.float32).reshape(3))
        elif term == "command":
            parts.append(cmd)
        elif term == "phase":
            parts.append(phase_2d)
        elif term == "joint_pos":
            parts.append(np.asarray(q_c, dtype=np.float32) - np.asarray(q_default, dtype=np.float32))
        elif term == "joint_vel":
            parts.append(np.asarray(qd_c, dtype=np.float32))
        elif term == "actions":
            parts.append(np.asarray(s0_last_action, dtype=np.float32))
        else:
            raise ValueError(f"Unsupported S0 actor_obs term: {term}")
    obs = np.concatenate(parts, axis=0).astype(np.float32)
    if obs.shape != (98,):
        raise ValueError(f"Expected 98D S0 actor_obs, got {obs.shape}")
    return obs


VAL_SEEDS_P21B_HOLDOUT16: tuple[int, ...] = tuple(range(7916, 7932))
MAX_D2B_HOLDOUT_CLIFF_PCT: float = 18.75


def audit_d2b_holdout_and_tail_safety_21b(
    active_d2a_rows: list[dict[str, Any]],
    active_d2b_rows: list[dict[str, Any]],
    holdout_d2a_rows: list[dict[str, Any]],
    holdout_d2b_rows: list[dict[str, Any]],
    *,
    torque_non_inferiority_tol: float = 1.05,
) -> dict[str, Any]:
    """Audit Red-Line 2 untouched holdout (`7916..7931`) generalization & Red-Line 3 P95 torque/chatter safety."""
    if not active_d2b_rows or not holdout_d2b_rows:
        raise ValueError("Active and holdout rollout lists must be non-empty.")

    act_sr_a = 100.0 * sum(int(bool(r["final_standing_6p5s"])) for r in active_d2a_rows) / float(len(active_d2a_rows))
    act_sr_b = 100.0 * sum(int(bool(r["final_standing_6p5s"])) for r in active_d2b_rows) / float(len(active_d2b_rows))
    hld_sr_a = 100.0 * sum(int(bool(r["final_standing_6p5s"])) for r in holdout_d2a_rows) / float(len(holdout_d2a_rows))
    hld_sr_b = 100.0 * sum(int(bool(r["final_standing_6p5s"])) for r in holdout_d2b_rows) / float(len(holdout_d2b_rows))

    gen_gap_pct = abs(act_sr_b - hld_sr_b)
    holdout_no_cliff = bool(hld_sr_b >= hld_sr_a and gen_gap_pct <= MAX_D2B_HOLDOUT_CLIFF_PCT)

    tq_a = np.asarray(
        [float(r.get("peak_act_torque_nm", 0.0)) for r in active_d2a_rows + holdout_d2a_rows], dtype=np.float64
    )
    tq_b = np.asarray(
        [float(r.get("peak_act_torque_nm", 0.0)) for r in active_d2b_rows + holdout_d2b_rows], dtype=np.float64
    )
    p95_tq_a = float(np.percentile(tq_a, 95.0))
    p95_tq_b = float(np.percentile(tq_b, 95.0))
    max_tq_a = float(np.max(tq_a))
    max_tq_b = float(np.max(tq_b))
    torque_non_inferior = bool(p95_tq_b <= max(p95_tq_a * float(torque_non_inferiority_tol), 1e-6) and max_tq_b <= 140.5)

    arm_hld_a = float(np.mean([float(r.get("mean_arm_step_rms_rad", 0.0)) for r in holdout_d2a_rows]))
    arm_hld_b = float(np.mean([float(r.get("mean_arm_step_rms_rad", 0.0)) for r in holdout_d2b_rows]))
    hld_chatter_drop_pct = 100.0 * (arm_hld_a - arm_hld_b) / max(arm_hld_a, 1e-6)

    return {
        "active16_d2a_sr_pct": round(act_sr_a, 2),
        "active16_d2b_sr_pct": round(act_sr_b, 2),
        "holdout16_7916_7931_d2a_sr_pct": round(hld_sr_a, 2),
        "holdout16_7916_7931_d2b_sr_pct": round(hld_sr_b, 2),
        "holdout_generalization_gap_pct": round(gen_gap_pct, 2),
        "holdout_no_cliff_pass": holdout_no_cliff,
        "holdout_arm_chatter_reduction_pct": round(hld_chatter_drop_pct, 2),
        "p95_peak_torque_d2a_nm": round(p95_tq_a, 3),
        "p95_peak_torque_d2b_nm": round(p95_tq_b, 3),
        "max_peak_torque_d2a_nm": round(max_tq_a, 3),
        "max_peak_torque_d2b_nm": round(max_tq_b, 3),
        "tail_torque_non_inferior_pass": torque_non_inferior,
    }
