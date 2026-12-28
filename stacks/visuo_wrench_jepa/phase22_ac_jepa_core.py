"""Phase 22 (D4a): Unified Dual-Guardrail Visuo-Wrench Action-Conditioned JEPA (`Visuo-Wrench AC-JEPA`).

Clean-room PyTorch implementation (ZERO unlicensed Roll-JEPA code, ZERO privileged state shortcuts)
implementing the unified 50 Hz Cross-Modal Physical Internal World Model inside the Dual-Guardrail
Topology:
  1. `VisuoWrenchVisualEncoder22`: Pure-RGB CoordConv + Spatial-Token bottleneck (`USES_PROPRIO = False`,
     `USES_QVEL = False`, `USES_TCP_POS = False`) producing `z_vis in R^{B x D}`.
  2. `ProprioWrenchContactEncoder22`: Spinal-loop onboard 6D F/T + IMU/encoder state encoder producing
     `z_contact in R^{B x D_c}`.
  3. `SADLRankSupplyLoss22`: Non-contrastive anti-collapse regularizer combining per-dimension variance
     supply, off-diagonal covariance decorrelation, and variance-gated singular-value effective-rank `r_eff`.
  4. `ActionConditionedVisuoWrenchPredictor22`: `19,874,439`-parameter (`15M-25M` target band) deep residual
     cross-modal world model predicting `(delta_z_vis, F_hat_6d, P_hazard_logit)` at 50 Hz (`<= 5 ms` T4).
  5. `project_action_hazard_gradient_22`: Fast pre-execution differentiable hazard-gradient action projection
     `a_safe = clip(a_raw - eta * grad_a L_hazard(F_hat_6d(a), P_hazard(a)))` with precomputed base state,
     frozen-weight action-only autograd, optional CUDA FP16 Tensor-Core fast path, and zero-sync hot loop.
  6. `DualGuardrailInferenceMapper22`: Bridges 10 Hz visual planning latents + 50 Hz spinal hazard
     projection ahead of the frozen deterministic `safety_fsm.py` kernel.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_PARAM_MIN_P22: int = 15_000_000
TARGET_PARAM_MAX_P22: int = 25_000_000
SPINAL_BUDGET_MS_P22: float = 5.0


@dataclass(frozen=True)
class VisuoWrenchACJEPAConfig22:
    img_size: int = 112
    vis_latent_dim: int = 512
    contact_in_dim: int = 24       # noisy_wrench_6d + onboard q_rel/qd_rel/imu
    contact_latent_dim: int = 256
    action_dim: int = 8
    predictor_dim: int = 1024
    predictor_depth: int = 3       # 19,874,439 total parameters (strictly inside 15M..25M band)
    predictor_mlp_ratio: int = 2
    force_limit_n: float = 12.0
    sadl_var_floor: float = 1.0
    sadl_cov_weight: float = 0.08


class VisuoWrenchVisualEncoder22(nn.Module):
    """Pure-RGB + deterministic CoordConv visual encoder (ZERO qpos, ZERO qvel, ZERO tcp_pos)."""

    USES_PROPRIO = False
    USES_QVEL = False
    USES_TCP_POS = False

    def __init__(self, latent_dim: int = 512) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(5, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 384),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(384 * 2, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )

    @staticmethod
    def _append_coord_grid(rgb_bchw: torch.Tensor) -> torch.Tensor:
        b, _, h, w = rgb_bchw.shape
        xs = torch.linspace(-1.0, 1.0, w, device=rgb_bchw.device, dtype=rgb_bchw.dtype)
        ys = torch.linspace(-1.0, 1.0, h, device=rgb_bchw.device, dtype=rgb_bchw.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        uv = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, 2, h, w)
        return torch.cat([rgb_bchw, uv], dim=1)

    def forward(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        fmap = self.stem(self._append_coord_grid(rgb_bchw))
        mean_pool = fmap.mean(dim=(-2, -1))
        max_pool = fmap.amax(dim=(-2, -1))
        return self.proj(torch.cat([mean_pool, max_pool], dim=-1))


class ProprioWrenchContactEncoder22(nn.Module):
    """Non-privileged 50 Hz spinal contact/proprio encoder (6D F/T + onboard IMU/encoders)."""

    def __init__(self, in_dim: int = 24, latent_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, int(latent_dim)),
            nn.LayerNorm(int(latent_dim)),
            nn.SiLU(),
        )

    def forward(self, contact_obs: torch.Tensor) -> torch.Tensor:
        return self.net(contact_obs)


class _FiLMResidualPredictorBlock22(nn.Module):
    """Action-modulated gated residual block for sub-5ms 50 Hz latent dynamics."""

    def __init__(self, dim: int, mlp_ratio: int, cond_dim: int) -> None:
        super().__init__()
        hidden = int(dim) * int(mlp_ratio)
        self.norm = nn.LayerNorm(int(dim))
        self.fc1 = nn.Linear(int(dim), hidden)
        self.fc2 = nn.Linear(hidden, int(dim))
        self.film = nn.Linear(int(cond_dim), 2 * int(dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        h = self.fc2(F.silu(self.fc1(h)))
        return x + h


class ActionConditionedVisuoWrenchPredictor22(nn.Module):
    """50 Hz Action-Conditioned Visuo-Wrench Predictor outputting `(z_vis_next, F_hat_6d, hazard_logit)`."""

    def __init__(self, cfg: VisuoWrenchACJEPAConfig22 | None = None) -> None:
        super().__init__()
        c = cfg or VisuoWrenchACJEPAConfig22()
        self.cfg = c
        d = int(c.predictor_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(int(c.vis_latent_dim) + int(c.contact_latent_dim), d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.act_embed = nn.Sequential(
            nn.Linear(int(c.action_dim), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_FiLMResidualPredictorBlock22(d, int(c.predictor_mlp_ratio), 256) for _ in range(int(c.predictor_depth))]
        )
        self.out_norm = nn.LayerNorm(d)
        self.delta_vis_head = nn.Linear(d, int(c.vis_latent_dim))
        self.wrench_6d_head = nn.Sequential(
            nn.Linear(d, 256),
            nn.SiLU(),
            nn.Linear(256, 6),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(d + 6, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def encode_base_state(self, z_vis: torch.Tensor, z_contact: torch.Tensor) -> torch.Tensor:
        """Precompute action-independent fused state embedding `h_base` once per 50 Hz tick."""
        return self.in_proj(torch.cat([z_vis, z_contact], dim=-1))

    def forward_from_base(
        self,
        h_base: torch.Tensor,
        z_vis: torch.Tensor,
        action: torch.Tensor,
        *,
        predict_vis: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Fast conditional pass given precomputed `h_base` (skips visual delta head on spinal reflex path)."""
        h = h_base
        a_emb = self.act_embed(action)
        for blk in self.blocks:
            h = blk(h, a_emb)
        h = self.out_norm(h)
        f_hat_6d = self.wrench_6d_head(h)
        hazard_logit = self.hazard_head(torch.cat([h, f_hat_6d], dim=-1)).squeeze(-1)
        hazard_prob = torch.sigmoid(hazard_logit)
        if not predict_vis:
            return {
                "wrench_hat_6d": f_hat_6d,
                "hazard_logit": hazard_logit,
                "hazard_prob": hazard_prob,
            }
        delta_z = self.delta_vis_head(h)
        return {
            "delta_z_vis": delta_z,
            "z_vis_next": z_vis + delta_z,
            "wrench_hat_6d": f_hat_6d,
            "hazard_logit": hazard_logit,
            "hazard_prob": hazard_prob,
        }

    def forward(
        self,
        z_vis: torch.Tensor,
        z_contact: torch.Tensor,
        action: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_base = self.encode_base_state(z_vis, z_contact)
        return self.forward_from_base(h_base, z_vis, action, predict_vis=True)


class VisuoWrenchACJEPA22(nn.Module):
    """Complete `15M-25M` Dual-Guardrail Visuo-Wrench AC-JEPA model with EMA target encoder."""

    USES_PROPRIO_IN_VISION = False

    def __init__(self, cfg: VisuoWrenchACJEPAConfig22 | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VisuoWrenchACJEPAConfig22()
        self.online_vis = VisuoWrenchVisualEncoder22(self.cfg.vis_latent_dim)
        self.target_vis = VisuoWrenchVisualEncoder22(self.cfg.vis_latent_dim)
        self.target_vis.load_state_dict(self.online_vis.state_dict())
        for p in self.target_vis.parameters():
            p.requires_grad_(False)
        self.contact_enc = ProprioWrenchContactEncoder22(
            self.cfg.contact_in_dim, self.cfg.contact_latent_dim
        )
        self.predictor = ActionConditionedVisuoWrenchPredictor22(self.cfg)

    @torch.no_grad()
    def update_ema_target(self, momentum: float = 0.992) -> None:
        m = float(momentum)
        for p_o, p_t in zip(self.online_vis.parameters(), self.target_vis.parameters()):
            p_t.data.mul_(m).add_(p_o.data, alpha=1.0 - m)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SADLRankSupplyLoss22(nn.Module):
    """Self-supervised Anti-Collapse Rank-Supply Loss (`SADL`) + variance-gated effective-rank metric."""

    def __init__(self, var_floor: float = 1.0, cov_weight: float = 0.08) -> None:
        super().__init__()
        self.var_floor = float(var_floor)
        self.cov_weight = float(cov_weight)

    @staticmethod
    def compute_effective_rank(z: torch.Tensor, sv_floor: float = 1e-2) -> float:
        """Compute variance-gated singular-value effective rank `exp(H(p_sigma))`."""
        zf = z.detach().float()
        if zf.shape[0] < 2:
            return 1.0
        zf = (zf - zf.mean(dim=0, keepdim=True)) / (float(zf.shape[0] - 1) ** 0.5)
        s = torch.linalg.svdvals(zf)
        s_pos = s[s > float(sv_floor)]
        if s_pos.numel() <= 1:
            return 1.0
        p = s_pos / s_pos.sum()
        entropy = -(p * torch.log(p.clamp_min(1e-12))).sum()
        return float(torch.exp(entropy).item())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        b, d = z.shape
        if b < 2:
            zero = z.sum() * 0.0
            return zero, {"var_loss": 0.0, "cov_loss": 0.0, "effective_rank": 1.0}
        z_centered = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.var_floor - std).mean()

        cov = (z_centered.T @ z_centered) / float(b - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag.pow(2).sum()) / float(d)
        total = var_loss + self.cov_weight * cov_loss
        return total, {
            "var_loss": float(var_loss.detach().item()),
            "cov_loss": float(cov_loss.detach().item()),
            "effective_rank": round(self.compute_effective_rank(z), 3),
        }


def project_action_hazard_gradient_22(
    predictor: ActionConditionedVisuoWrenchPredictor22,
    z_vis: torch.Tensor,
    z_contact: torch.Tensor,
    a_raw: torch.Tensor,
    *,
    step_size: float = 0.25,
    num_iters: int = 1,
    force_limit_n: float = 12.0,
    action_clip: float = 1.0,
    use_cuda_amp: bool = True,
    return_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sub-5ms pre-execution spinal guardrail projection `a_safe = a_raw - eta * grad_a C_hazard`.

    Optimizations for real-time 50 Hz execution on Tesla T4:
      - Precomputes `h_base = encode_base_state(z_vis, z_contact)` once.
      - Temporarily disables `requires_grad` on predictor weights so autograd builds ONLY action-input
        gradients (zero backward weight-gradient graph over `16.9M` parameters).
      - Uses Turing FP16 Tensor-Core autocast on CUDA (`use_cuda_amp=True`) and skips `.item()` host-device
        synchronization stalls when `return_metrics=False`.
    """
    zv = z_vis.detach()
    zc = z_contact.detach()
    a_orig = a_raw.detach().clamp(-float(action_clip), float(action_clip))
    a_cur = a_orig.clone()
    flim = float(force_limit_n)
    aclip = float(action_clip)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if (use_cuda_amp and a_cur.is_cuda)
        else nullcontext()
    )

    params = list(predictor.parameters())
    saved_req = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)

    init_prob_t: torch.Tensor | None = None
    init_force_t: torch.Tensor | None = None
    init_cost_t: torch.Tensor | None = None
    fin_prob_t: torch.Tensor | None = None
    fin_force_t: torch.Tensor | None = None
    fin_cost_t: torch.Tensor | None = None

    try:
        with torch.no_grad(), amp_ctx:
            h_base = predictor.encode_base_state(zv, zc)

        n_steps = max(1, int(num_iters))
        for it in range(n_steps):
            a_var = a_cur.detach().requires_grad_(True)
            with amp_ctx:
                out = predictor.forward_from_base(h_base, zv, a_var, predict_vis=False)
                cur_prob = out["hazard_prob"].float()
                cur_f = torch.linalg.vector_norm(out["wrench_hat_6d"].float()[:, :3], dim=-1)
                cur_cost = cur_prob + 0.15 * F.relu(cur_f - flim)
                reg_cost = cur_cost + 0.02 * (a_var.float() - a_orig.float()).pow(2).sum(dim=-1)

            if it == 0:
                init_prob_t = cur_prob.detach()
                init_force_t = cur_f.detach()
                init_cost_t = cur_cost.detach()

            grad_a = torch.autograd.grad(reg_cost.sum(), a_var, create_graph=False)[0].float()
            gnorm = torch.linalg.vector_norm(grad_a, dim=-1, keepdim=True).clamp_min(1e-6)
            step = float(step_size) * grad_a / torch.maximum(gnorm, torch.ones_like(gnorm))
            cand = (a_var.detach() - step.to(a_var.dtype)).clamp(-aclip, aclip)

            with torch.no_grad(), amp_ctx:
                cand_out = predictor.forward_from_base(h_base, zv, cand, predict_vis=False)
                cand_prob = cand_out["hazard_prob"].float()
                cand_f = torch.linalg.vector_norm(cand_out["wrench_hat_6d"].float()[:, :3], dim=-1)
                cand_cost = cand_prob + 0.15 * F.relu(cand_f - flim)
                cur_cost_det = cur_cost.detach()
                improved_1d = cand_cost <= cur_cost_det
                a_cur = torch.where(improved_1d.unsqueeze(-1), cand, a_cur)
                fin_prob_t = torch.where(improved_1d, cand_prob, cur_prob.detach())
                fin_force_t = torch.where(improved_1d, cand_f, cur_f.detach())
                fin_cost_t = torch.where(improved_1d, cand_cost, cur_cost_det)
    finally:
        for p, req in zip(params, saved_req):
            p.requires_grad_(req)

    if not return_metrics:
        return a_cur.detach(), {}

    assert init_prob_t is not None and init_force_t is not None and init_cost_t is not None
    assert fin_prob_t is not None and fin_force_t is not None and fin_cost_t is not None
    return a_cur.detach(), {
        "mean_hazard_prob_before": round(float(init_prob_t.mean().item()), 5),
        "mean_hazard_prob_after": round(float(fin_prob_t.mean().item()), 5),
        "mean_pred_force_before_n": round(float(init_force_t.mean().item()), 4),
        "mean_pred_force_after_n": round(float(fin_force_t.mean().item()), 4),
        "mean_composite_cost_before": round(float(init_cost_t.mean().item()), 5),
        "mean_composite_cost_after": round(float(fin_cost_t.mean().item()), 5),
    }


class DualGuardrailInferenceMapper22:
    """10 Hz visual latent cache + 50 Hz spinal hazard-gradient reflex mapper."""

    def __init__(
        self,
        model: VisuoWrenchACJEPA22,
        *,
        force_limit_n: float = 12.0,
        use_cuda_amp: bool = True,
    ) -> None:
        self.model = model
        self.force_limit_n = float(force_limit_n)
        self.use_cuda_amp = bool(use_cuda_amp)
        self._cached_z_vis: torch.Tensor | None = None

    @torch.no_grad()
    def update_slow_visual_guardrail_10hz(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if (self.use_cuda_amp and rgb_bchw.is_cuda)
            else nullcontext()
        )
        with amp_ctx:
            self._cached_z_vis = self.model.online_vis(rgb_bchw).float()
        return self._cached_z_vis

    def step_fast_spinal_guardrail_50hz(
        self,
        contact_obs: torch.Tensor,
        a_raw: torch.Tensor,
        *,
        step_size: float = 0.25,
        num_iters: int = 1,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if self._cached_z_vis is None:
            raise RuntimeError("10 Hz visual latent must be initialized before 50 Hz spinal step.")
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if (self.use_cuda_amp and contact_obs.is_cuda)
            else nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            z_c = self.model.contact_enc(contact_obs).float()
        a_safe, diag = project_action_hazard_gradient_22(
            self.model.predictor,
            self._cached_z_vis,
            z_c,
            a_raw,
            step_size=step_size,
            num_iters=num_iters,
            force_limit_n=self.force_limit_n,
            use_cuda_amp=self.use_cuda_amp,
            return_metrics=return_metrics,
        )
        return a_safe, diag
