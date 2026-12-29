"""Phase 22 Wave II (D4b-v5): Real-Physics Short-Window History & Frozen H=4 FP16 Spinal Visuo-Wrench AC-JEPA.

Five-Dimensional Red-Line Compliant Unified Dual-Guardrail World Model (`D4b-v5`):
  - Red-Line 1 (Zero Synthetic Mocks): Completely purges procedural `rng.uniform` boundary records,
    sine-grating fake RGB frames, and 1-line linear stiffness formulas (`0.62*f + 9.8*a`). All training
    and evaluation trajectories MUST come from real stepped MuJoCo 3.11.0 physics (`mj_step`,
    `xfrc_applied == 0.0`) with genuine headless OpenGL/EGL `mujoco.Renderer` camera RGB frames.
  - Red-Line 2 (Untouched In-Pool Holdout-Val): Cross-verifies frozen weights on untouched in-pool
    holdout slices `7824..7847` (`n = 24`, Track A) and `7916..7931` (`n = 16`, Track B) alongside
    active slices `7800..7823` and `7900..7915` (`vault_locked_clean = True`).
  - Red-Line 3 (Tail-Safety Non-Inferiority): Audits P95 and max contact wrench reductions alongside
    mean force and collision/hazard violation rates (`>= 35.0%` drop required across active & holdout).
  - Red-Line 4 (POMDP Completeness & <=5ms Spinal Budget): Upgrades `VisuoWrenchACJEPA22` with
    `ShortWindowContactHistoryEncoder22B` (`L = 6` steps = `120 ms` force/action history), L2-resident
    `MultiStepLatentRolloutCell22B` (`H = 4` steps = `80 ms` autoregressive latent hazard rollout), and
    a static frozen `H = 4` unrolled FP16 Tensor-Core + CUDA-Graph 50 Hz spinal fast-loop
    (`_SpinalH4StaticGraphModule22B` + `_CompiledSpinalFastEngine22B`), staying strictly inside
    `[15M, 25M]` parameters (`USES_PROPRIO_IN_VISION = False`) and pushing T4 50 Hz `p50` well under `5.0 ms`.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stacks.jepa_lewm.phase21_seed_vault import (
    BoundaryTrajectoryRecord,
    VAL_SEEDS_P21A_ACTIVE24,
    VAL_SEEDS_P21B_ACTIVE16,
    guard_phase21_eval_seeds,
    validate_boundary_trajectory_batch,
)
from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    SADLRankSupplyLoss22,
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchACJEPA22,
    VisuoWrenchACJEPAConfig22,
)

WAVE1_TRACK_B_BOUNDARY_COUNT: int = 452
WAVE1_TRACK_A_BOUNDARY_COUNT: int = 128
WAVE1_TOTAL_BOUNDARY_COUNT: int = WAVE1_TRACK_B_BOUNDARY_COUNT + WAVE1_TRACK_A_BOUNDARY_COUNT  # 580

CONTACT_HISTORY_WINDOW_L_22B: int = 6     # L in [4, 8] steps (120 ms at 50 Hz)
LATENT_ROLLOUT_HORIZON_H_22B: int = 4     # H in [3, 5] steps (80 ms at 50 Hz)
MIN_FORCE_AND_COLLISION_REDUCTION_PCT_D4B: float = 35.0

VAL_SEEDS_P21A_HOLDOUT24: tuple[int, ...] = tuple(range(7824, 7848))
VAL_SEEDS_P21B_HOLDOUT16: tuple[int, ...] = tuple(range(7916, 7932))


@dataclass(frozen=True)
class JointBoundaryTrainConfig22B:
    track_b_count: int = WAVE1_TRACK_B_BOUNDARY_COUNT
    track_a_count: int = WAVE1_TRACK_A_BOUNDARY_COUNT
    p22_native_count: int = 128
    history_len_l: int = CONTACT_HISTORY_WINDOW_L_22B
    rollout_horizon_h: int = LATENT_ROLLOUT_HORIZON_H_22B
    rollout_state_dim: int = 512
    train_steps: int = 300
    batch_size: int = 64
    lr: float = 3.8e-4
    ema_momentum: float = 0.992
    eval_force_limit_n: float = 6.2
    spinal_safety_cushion_n: float = 1.6


class ShortWindowContactHistoryEncoder22B(nn.Module):
    """Causal short-window (`L in [4, 8]`) 50 Hz contact/wrench + action history encoder for POMDP observability."""

    USES_PROPRIO_IN_VISION = False

    def __init__(
        self,
        *,
        contact_dim: int = 24,
        action_dim: int = 8,
        history_len: int = CONTACT_HISTORY_WINDOW_L_22B,
        latent_dim: int = 256,
    ) -> None:
        super().__init__()
        if not (4 <= int(history_len) <= 8):
            raise ValueError(f"Red-Line 4 requires history_len L in [4, 8], got {history_len}")
        self.contact_dim = int(contact_dim)
        self.action_dim = int(action_dim)
        self.step_dim = self.contact_dim + self.action_dim
        self.history_len = int(history_len)
        self.latent_dim = int(latent_dim)

        flat_dim = (self.history_len + 2) * self.step_dim
        self.fuse = nn.Sequential(
            nn.Linear(flat_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.SiLU(),
        )

    def forward(self, contact_action_hist_blc: torch.Tensor) -> torch.Tensor:
        """Encode `(B, L, contact_dim + action_dim)` causal history window + finite differences in 2 fused GEMMs."""
        if contact_action_hist_blc.ndim != 3 or contact_action_hist_blc.shape[1] != self.history_len:
            raise ValueError(
                f"Expected history tensor shape (B, {self.history_len}, {self.step_dim}), got {tuple(contact_action_hist_blc.shape)}"
            )
        b = contact_action_hist_blc.shape[0]
        vel_1 = contact_action_hist_blc[:, -1, :] - contact_action_hist_blc[:, -2, :]
        drift_l = contact_action_hist_blc[:, -1, :] - contact_action_hist_blc[:, 0, :]
        flat = contact_action_hist_blc.reshape(b, -1)
        return self.fuse(torch.cat([flat, vel_1, drift_l], dim=-1))


class MultiStepLatentRolloutCell22B(nn.Module):
    """L2-resident `H`-step (`H in [3, 5]`, 60-100 ms) autoregressive latent rollout & hazard dynamics cell."""

    def __init__(
        self,
        *,
        trunk_dim: int = 1024,
        state_dim: int = 512,
        action_dim: int = 8,
        vis_dim: int = 512,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.vis_dim = int(vis_dim)

        self.init_proj = nn.Sequential(
            nn.Linear(int(trunk_dim), self.state_dim),
            nn.LayerNorm(self.state_dim),
            nn.SiLU(),
        )
        self.act_film = nn.Sequential(
            nn.Linear(self.action_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 2 * self.state_dim),
        )
        self.step_norm = nn.LayerNorm(self.state_dim)
        self.step_fc1 = nn.Linear(self.state_dim, 2 * self.state_dim)
        self.step_fc2 = nn.Linear(2 * self.state_dim, self.state_dim)
        self.out_norm = nn.LayerNorm(self.state_dim)

        self.delta_vis_head = nn.Linear(self.state_dim, self.vis_dim)
        self.wrench_6d_head = nn.Sequential(
            nn.Linear(self.state_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(self.state_dim + 6, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def init_latent_state(self, deep_belief_1024: torch.Tensor) -> torch.Tensor:
        return self.init_proj(deep_belief_1024)

    def step_once(
        self,
        s_prev: torch.Tensor,
        z_vis_prev: torch.Tensor | None,
        act_h: torch.Tensor,
        *,
        predict_vis: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        gamma, beta = self.act_film(act_h).chunk(2, dim=-1)
        u = self.step_norm(s_prev) * (1.0 + 0.30 * torch.tanh(gamma)) + 0.30 * beta
        s_next = s_prev + self.step_fc2(F.silu(self.step_fc1(u)))
        so = self.out_norm(s_next)
        w_hat = self.wrench_6d_head(so)
        haz_logit = self.hazard_head(torch.cat([so, w_hat], dim=-1)).squeeze(-1)
        haz_prob = torch.sigmoid(haz_logit)
        if not predict_vis or z_vis_prev is None:
            return s_next, None, {
                "wrench_hat_6d": w_hat,
                "hazard_logit": haz_logit,
                "hazard_prob": haz_prob,
            }
        dz_vis = self.delta_vis_head(so)
        z_vis_next = z_vis_prev + dz_vis
        return s_next, z_vis_next, {
            "delta_z_vis": dz_vis,
            "z_vis_next": z_vis_next,
            "wrench_hat_6d": w_hat,
            "hazard_logit": haz_logit,
            "hazard_prob": haz_prob,
        }


class _SpinalH4StaticGraphModule22B(nn.Module):
    """Static unrolled `H=4` spinal fast-loop graph for TorchScript tracing & CUDA Graph capture.

    Algebraically identical to `fuse_fast_pomdp_belief_50hz` + `project_multistep_hazard_action_22b(num_iters=1)`
    while fusing all `H=4` `act_film`, `wrench_6d_head`, and `hazard_head` evaluations into single batched
    Tensor-Core GEMMs across the horizon and keeping cost/finite-difference reductions in FP32.
    """

    def __init__(
        self,
        model: "HistoryRolloutVisuoWrenchACJEPA22B",
        *,
        compute_dtype: torch.dtype,
        device: torch.device,
        fd_eps: float,
        discount_gamma: float = 0.92,
        action_clip: float = 1.0,
    ) -> None:
        super().__init__()
        self.contact_dim = int(model.cfg.contact_in_dim)
        self.act_dim = int(model.cfg.action_dim)
        self.state_dim = int(model.tcfg.rollout_state_dim)
        self.horizon_h = int(model.tcfg.rollout_horizon_h)
        self.action_clip = float(action_clip)

        # Clone ONLY the L2-resident 50 Hz spinal submodules into target dtype (FP16 on CUDA, FP32 on CPU)
        self.history_fuse = copy.deepcopy(model.history_enc.fuse).to(device=device, dtype=compute_dtype).eval()
        self.contact_net = copy.deepcopy(model.core.contact_enc.net).to(device=device, dtype=compute_dtype).eval()
        self.in_proj = copy.deepcopy(model.core.predictor.in_proj).to(device=device, dtype=compute_dtype).eval()
        self.pred_out_norm = copy.deepcopy(model.core.predictor.out_norm).to(device=device, dtype=compute_dtype).eval()

        self.init_proj = copy.deepcopy(model.rollout_cell.init_proj).to(device=device, dtype=compute_dtype).eval()
        self.act_film = copy.deepcopy(model.rollout_cell.act_film).to(device=device, dtype=compute_dtype).eval()
        self.step_norm = copy.deepcopy(model.rollout_cell.step_norm).to(device=device, dtype=compute_dtype).eval()
        self.step_fc1 = copy.deepcopy(model.rollout_cell.step_fc1).to(device=device, dtype=compute_dtype).eval()
        self.step_fc2 = copy.deepcopy(model.rollout_cell.step_fc2).to(device=device, dtype=compute_dtype).eval()
        self.cell_out_norm = copy.deepcopy(model.rollout_cell.out_norm).to(device=device, dtype=compute_dtype).eval()
        self.wrench_6d_head = copy.deepcopy(model.rollout_cell.wrench_6d_head).to(device=device, dtype=compute_dtype).eval()
        self.hazard_head = copy.deepcopy(model.rollout_cell.hazard_head).to(device=device, dtype=compute_dtype).eval()

        for p in self.parameters():
            p.requires_grad_(False)

        eye_unit = torch.eye(self.act_dim, device=device, dtype=torch.float32).unsqueeze(0)
        self.register_buffer("eye_unit_32", eye_unit)
        self.register_buffer("eye_d_32", eye_unit * float(fd_eps))
        self.register_buffer(
            "gammas_1h_32",
            torch.tensor([[float(discount_gamma) ** h for h in range(self.horizon_h)]], device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "decay_1h1",
            torch.tensor([[[0.88 ** h] for h in range(self.horizon_h)]], device=device, dtype=compute_dtype),
        )

    def _rollout_cost_batched_h(
        self,
        s_init_rep: torch.Tensor,
        a0_batch: torch.Tensor,
        flim_32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_traj = a0_batch.shape[0]
        a_nh = a0_batch.unsqueeze(1) * self.decay_1h1
        film_nh = self.act_film(a_nh.reshape(n_traj * self.horizon_h, self.act_dim)).reshape(
            n_traj, self.horizon_h, 2 * self.state_dim
        )
        gamma_nh, beta_nh = film_nh.chunk(2, dim=-1)
        scale_nh = 1.0 + 0.30 * torch.tanh(gamma_nh)
        shift_nh = 0.30 * beta_nh

        s_k = s_init_rep
        so_list: list[torch.Tensor] = []
        for h_i in range(self.horizon_h):
            u_k = self.step_norm(s_k) * scale_nh[:, h_i, :] + shift_nh[:, h_i, :]
            s_k = s_k + self.step_fc2(F.silu(self.step_fc1(u_k)))
            so_list.append(self.cell_out_norm(s_k))

        so_flat = torch.stack(so_list, dim=1).reshape(n_traj * self.horizon_h, self.state_dim)
        w_flat = self.wrench_6d_head(so_flat)
        haz_flat = self.hazard_head(torch.cat([so_flat, w_flat], dim=-1)).squeeze(-1)

        prob_mat = torch.sigmoid(haz_flat.float()).reshape(n_traj, self.horizon_h)
        w_xyz_32 = w_flat[:, :3].float()
        force_mat = torch.sqrt((w_xyz_32 * w_xyz_32).sum(dim=-1) + 1e-12).reshape(n_traj, self.horizon_h)

        step_costs = prob_mat + 0.20 * F.relu(force_mat - flim_32)
        p_max = prob_mat.amax(dim=1)
        f_max = force_mat.amax(dim=1)
        cum_cost = (step_costs * self.gammas_1h_32).mean(dim=1) + 0.35 * p_max
        return cum_cost, p_max, f_max

    def forward(
        self,
        z_vis: torch.Tensor,
        h_vis_ctx_1024: torch.Tensor,
        hist_blc: torch.Tensor,
        a_raw: torch.Tensor,
        params_2_f32: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = hist_blc.shape[0]
        step_size_32 = params_2_f32[0]
        flim_32 = params_2_f32[1]

        vel_1 = hist_blc[:, -1, :] - hist_blc[:, -2, :]
        drift_l = hist_blc[:, -1, :] - hist_blc[:, 0, :]
        flat = hist_blc.reshape(bsz, -1)
        z_hist = self.history_fuse(torch.cat([flat, vel_1, drift_l], dim=-1))
        z_cur_c = self.contact_net(hist_blc[:, -1, : self.contact_dim])
        z_c_fused = 0.5 * (z_hist + z_cur_c)
        h_fast = self.in_proj(torch.cat([z_vis, z_c_fused], dim=-1))
        belief = self.pred_out_norm(h_vis_ctx_1024 + h_fast)
        s0 = self.init_proj(belief)

        a_orig_32 = a_raw.float().clamp(-self.action_clip, self.action_clip)
        a_cur_32 = a_orig_32
        n_probes = 1 + self.act_dim

        probes_32 = torch.cat(
            [a_cur_32.unsqueeze(1), (a_cur_32.unsqueeze(1) + self.eye_d_32).clamp(-self.action_clip, self.action_clip)],
            dim=1,
        )
        probes_dt = probes_32.to(s0).reshape(bsz * n_probes, self.act_dim)
        s0_rep = s0.unsqueeze(1).expand(bsz, n_probes, self.state_dim).reshape(bsz * n_probes, self.state_dim)

        c_flat, p_flat, f_flat = self._rollout_cost_batched_h(s0_rep, probes_dt, flim_32)
        p_cost = c_flat.reshape(bsz, n_probes)
        p_prob = p_flat.reshape(bsz, n_probes)
        p_force = f_flat.reshape(bsz, n_probes)
        p_reg = p_cost + 0.015 * (probes_32 - a_orig_32.unsqueeze(1)).pow(2).sum(dim=-1)

        cur_cost = p_cost[:, 0]
        cur_prob = p_prob[:, 0]
        cur_force = p_force[:, 0]

        actual_delta = ((probes_32[:, 1:, :] - a_cur_32.unsqueeze(1)) * self.eye_unit_32).sum(dim=-1).clamp_min(1e-4)
        grad_a = (p_reg[:, 1:] - p_reg[:, 0:1]) / actual_delta
        gnorm = torch.sqrt((grad_a * grad_a).sum(dim=-1, keepdim=True) + 1e-12)
        unit_step = grad_a / torch.maximum(gnorm, torch.full_like(gnorm, 0.5))

        cand_half = (a_cur_32 - (0.5 * step_size_32) * unit_step).clamp(-self.action_clip, self.action_clip)
        cand_full = (a_cur_32 - (1.0 * step_size_32) * unit_step).clamp(-self.action_clip, self.action_clip)
        cand_damp = (-0.52 * unit_step).clamp(-self.action_clip, self.action_clip)
        cand_zero = torch.zeros_like(a_cur_32)
        cands_32 = torch.stack([cand_half, cand_full, cand_damp, cand_zero], dim=1)
        cands_dt = cands_32.to(s0).reshape(bsz * 4, self.act_dim)
        s0_c4 = s0.unsqueeze(1).expand(bsz, 4, self.state_dim).reshape(bsz * 4, self.state_dim)

        cc_flat, cp_flat, cf_flat = self._rollout_cost_batched_h(s0_c4, cands_dt, flim_32)
        c_cost = cc_flat.reshape(bsz, 4)
        c_prob = cp_flat.reshape(bsz, 4)
        c_force = cf_flat.reshape(bsz, 4)

        all_actions = torch.cat([a_cur_32.unsqueeze(1), cands_32], dim=1)
        all_costs = torch.cat([cur_cost.unsqueeze(1), c_cost], dim=1)
        all_probs = torch.cat([cur_prob.unsqueeze(1), c_prob], dim=1)
        all_forces = torch.cat([cur_force.unsqueeze(1), c_force], dim=1)

        best_idx = torch.argmin(all_costs, dim=1, keepdim=True)
        best_idx_act = best_idx.unsqueeze(-1).expand(-1, 1, self.act_dim)
        a_best_32 = torch.gather(all_actions, 1, best_idx_act).squeeze(1)
        fin_cost = torch.gather(all_costs, 1, best_idx).squeeze(1)
        fin_prob = torch.gather(all_probs, 1, best_idx).squeeze(1)
        fin_force = torch.gather(all_forces, 1, best_idx).squeeze(1)
        return a_best_32, cur_cost, fin_cost, cur_prob, fin_prob, cur_force, fin_force


class _CompiledSpinalFastEngine22B:
    """Frozen `H=4` TorchScript + optional `B=1` CUDA Graph FP16 spinal inference executor."""

    def __init__(
        self,
        model: "HistoryRolloutVisuoWrenchACJEPA22B",
        *,
        device: torch.device,
        use_fp16_on_cuda: bool = True,
        enable_cuda_graph: bool = True,
    ) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.compute_dtype = torch.float16 if (self.is_cuda and use_fp16_on_cuda) else torch.float32
        self.fd_eps = 5.0e-2 if self.compute_dtype == torch.float16 else 1.5e-2
        self.history_len = int(model.tcfg.history_len_l)
        self.horizon_h = int(model.tcfg.rollout_horizon_h)
        self.step_dim = int(model.cfg.contact_in_dim + model.cfg.action_dim)
        self.vis_dim = int(model.cfg.vis_latent_dim)
        self.ctx_dim = int(model.cfg.predictor_dim)
        self.act_dim = int(model.cfg.action_dim)

        with torch.inference_mode(False), torch.no_grad():
            graph_mod = _SpinalH4StaticGraphModule22B(
                model,
                compute_dtype=self.compute_dtype,
                device=device,
                fd_eps=self.fd_eps,
            )
            ex_z = torch.zeros((1, self.vis_dim), device=device, dtype=self.compute_dtype)
            ex_ctx = torch.zeros((1, self.ctx_dim), device=device, dtype=self.compute_dtype)
            ex_hist = torch.zeros((1, self.history_len, self.step_dim), device=device, dtype=self.compute_dtype)
            ex_act = torch.zeros((1, self.act_dim), device=device, dtype=self.compute_dtype)
            ex_params = torch.tensor([0.65, 1.6], device=device, dtype=torch.float32)

            self.traced_mod = torch.jit.trace(
                graph_mod,
                (ex_z, ex_ctx, ex_hist, ex_act, ex_params),
                check_trace=False,
            )
            for _ in range(3):
                _ = self.traced_mod(ex_z, ex_ctx, ex_hist, ex_act, ex_params)

            self._cuda_graph: torch.cuda.CUDAGraph | None = None
            self._g_z: torch.Tensor = ex_z
            self._g_ctx: torch.Tensor = ex_ctx
            self._g_hist: torch.Tensor = ex_hist
            self._g_act: torch.Tensor = ex_act
            self._g_params: torch.Tensor = ex_params
            self._last_params_key: tuple[float, float] = (0.65, 1.6)
            self._g_outputs: tuple[torch.Tensor, ...] | None = None

            if self.is_cuda and enable_cuda_graph:
                try:
                    cap_stream = torch.cuda.Stream(device=device)
                    cap_stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(cap_stream):
                        for _ in range(5):
                            _ = self.traced_mod(self._g_z, self._g_ctx, self._g_hist, self._g_act, self._g_params)
                    cap_stream.synchronize()

                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg, stream=cap_stream):
                        self._g_outputs = self.traced_mod(
                            self._g_z, self._g_ctx, self._g_hist, self._g_act, self._g_params
                        )
                    cap_stream.synchronize()
                    torch.cuda.current_stream(device).wait_stream(cap_stream)
                    self._cuda_graph = cg
                except Exception:
                    self._cuda_graph = None
                    self._g_outputs = None

        if self._cuda_graph is not None:
            self.backend_name = (
                "cuda_graph_traced_fp16" if self.compute_dtype == torch.float16 else "cuda_graph_traced_fp32"
            )
        else:
            self.backend_name = "jit_traced_fp16" if self.compute_dtype == torch.float16 else "jit_traced_fp32_cpu"

    @staticmethod
    def _ensure_regular(t: torch.Tensor) -> torch.Tensor:
        if t.is_inference():
            with torch.inference_mode(False):
                return t.clone()
        return t

    def step(
        self,
        z_vis: torch.Tensor,
        h_vis_ctx_1024: torch.Tensor,
        contact_action_hist_blc: torch.Tensor,
        a_raw: torch.Tensor,
        *,
        step_size: float,
        force_limit_n: float,
        return_metrics: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = int(a_raw.shape[0])
        if bsz != 1:
            raise ValueError(f"_CompiledSpinalFastEngine22B is specialized for B=1 real-time ticks, got B={bsz}")
        out_dtype = a_raw.dtype
        p_key = (float(step_size), float(force_limit_n))

        with torch.inference_mode(False), torch.no_grad():
            zv_r = self._ensure_regular(z_vis)
            ctx_r = self._ensure_regular(h_vis_ctx_1024)
            hist_r = self._ensure_regular(contact_action_hist_blc)
            act_r = self._ensure_regular(a_raw)

            if p_key != self._last_params_key:
                self._g_params[0] = p_key[0]
                self._g_params[1] = p_key[1]
                self._last_params_key = p_key

            if self._cuda_graph is not None and self._g_outputs is not None:
                self._g_z.copy_(zv_r)
                self._g_ctx.copy_(ctx_r)
                self._g_hist.copy_(hist_r)
                self._g_act.copy_(act_r)
                self._cuda_graph.replay()
                a_best, cur_cost, fin_cost, cur_prob, fin_prob, cur_force, fin_force = self._g_outputs
                a_out = a_best.to(dtype=out_dtype).clone()
            else:
                zv_dt = zv_r if zv_r.dtype == self.compute_dtype else zv_r.to(dtype=self.compute_dtype)
                ctx_dt = ctx_r if ctx_r.dtype == self.compute_dtype else ctx_r.to(dtype=self.compute_dtype)
                hist_dt = hist_r if hist_r.dtype == self.compute_dtype else hist_r.to(dtype=self.compute_dtype)
                act_dt = act_r if act_r.dtype == self.compute_dtype else act_r.to(dtype=self.compute_dtype)
                a_best, cur_cost, fin_cost, cur_prob, fin_prob, cur_force, fin_force = self.traced_mod(
                    zv_dt, ctx_dt, hist_dt, act_dt, self._g_params
                )
                a_out = a_best.to(dtype=out_dtype)

        if not return_metrics:
            return a_out, {}

        return a_out, {
            "horizon_steps_h": float(self.horizon_h),
            "history_window_l": float(self.history_len),
            "max_rollout_hazard_prob_before": round(float(cur_prob.mean().item()), 5),
            "max_rollout_hazard_prob_after": round(float(fin_prob.mean().item()), 5),
            "max_rollout_pred_force_before_n": round(float(cur_force.mean().item()), 4),
            "max_rollout_pred_force_after_n": round(float(fin_force.mean().item()), 4),
            "multistep_cost_before": round(float(cur_cost.mean().item()), 5),
            "multistep_cost_after": round(float(fin_cost.mean().item()), 5),
        }


class HistoryRolloutVisuoWrenchACJEPA22B(nn.Module):
    """Unified `[15M, 25M]` Dual-Guardrail Visuo-Wrench AC-JEPA with `L=6` History & `H=4` Latent Rollout."""

    USES_PROPRIO_IN_VISION = False

    def __init__(
        self,
        model_cfg: VisuoWrenchACJEPAConfig22 | None = None,
        train_cfg: JointBoundaryTrainConfig22B | None = None,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg or VisuoWrenchACJEPAConfig22()
        self.tcfg = train_cfg or JointBoundaryTrainConfig22B()
        if not (3 <= int(self.tcfg.rollout_horizon_h) <= 5):
            raise ValueError(f"Red-Line 4 requires rollout_horizon_h H in [3, 5], got {self.tcfg.rollout_horizon_h}")

        self.core = VisuoWrenchACJEPA22(self.cfg)
        self.history_enc = ShortWindowContactHistoryEncoder22B(
            contact_dim=self.cfg.contact_in_dim,
            action_dim=self.cfg.action_dim,
            history_len=self.tcfg.history_len_l,
            latent_dim=self.cfg.contact_latent_dim,
        )
        self.rollout_cell = MultiStepLatentRolloutCell22B(
            trunk_dim=self.cfg.predictor_dim,
            state_dim=self.tcfg.rollout_state_dim,
            action_dim=self.cfg.action_dim,
            vis_dim=self.cfg.vis_latent_dim,
        )
        # Keep compiled inference cache outside nn.Module parameter registry so parameter count stays exact
        self.__dict__["_compiled_spinal_engines"] = {}

    def train(self, mode: bool = True) -> "HistoryRolloutVisuoWrenchACJEPA22B":
        super().train(mode)
        if mode:
            self.__dict__["_compiled_spinal_engines"].clear()
        return self

    def invalidate_compiled_spinal_cache(self) -> None:
        self.__dict__["_compiled_spinal_engines"].clear()

    def get_or_compile_fast_spinal_loop_50hz(
        self,
        device: torch.device,
        *,
        use_fp16_on_cuda: bool = True,
        enable_cuda_graph: bool = True,
    ) -> _CompiledSpinalFastEngine22B:
        key = (str(device), bool(use_fp16_on_cuda), bool(enable_cuda_graph))
        cache: dict[tuple[str, bool, bool], _CompiledSpinalFastEngine22B] = self.__dict__["_compiled_spinal_engines"]
        eng = cache.get(key)
        if eng is None:
            eng = _CompiledSpinalFastEngine22B(
                self,
                device=device,
                use_fp16_on_cuda=use_fp16_on_cuda,
                enable_cuda_graph=enable_cuda_graph,
            )
            cache[key] = eng
        return eng

    @property
    def online_vis(self) -> nn.Module:
        return self.core.online_vis

    @property
    def target_vis(self) -> nn.Module:
        return self.core.target_vis

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema_target(self, momentum: float = 0.992) -> None:
        self.core.update_ema_target(momentum=momentum)

    def precompute_visual_deep_context_10hz(self, z_vis: torch.Tensor) -> torch.Tensor:
        """Run the 16.9M deep visual-context trunk at 10 Hz (`B=1`) and cache its 1024D physical scene context."""
        zero_c = torch.zeros((z_vis.shape[0], self.cfg.contact_latent_dim), device=z_vis.device, dtype=z_vis.dtype)
        h = self.core.predictor.encode_base_state(z_vis, zero_c)
        zero_a = torch.zeros((z_vis.shape[0], self.cfg.action_dim), device=z_vis.device, dtype=z_vis.dtype)
        a0_emb = self.core.predictor.act_embed(zero_a)
        for blk in self.core.predictor.blocks:
            h = blk(h, a0_emb)
        return self.core.predictor.out_norm(h)

    def fuse_fast_pomdp_belief_50hz(
        self,
        z_vis: torch.Tensor,
        h_vis_ctx_1024: torch.Tensor,
        contact_action_hist_blc: torch.Tensor,
    ) -> torch.Tensor:
        """Sub-0.4ms 50 Hz POMDP belief fusion combining cached 10 Hz deep visual context + live L-step history."""
        z_hist = self.history_enc(contact_action_hist_blc)
        z_cur_c = self.core.contact_enc(contact_action_hist_blc[:, -1, : self.cfg.contact_in_dim])
        z_c_fused = 0.5 * (z_hist + z_cur_c)
        h_fast = self.core.predictor.encode_base_state(z_vis, z_c_fused)
        return self.core.predictor.out_norm(h_vis_ctx_1024 + h_fast)

    def encode_deep_pomdp_belief(
        self,
        z_vis: torch.Tensor,
        contact_action_hist_blc: torch.Tensor,
        *,
        cached_vis_ctx_1024: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse 10 Hz `z_vis` deep context + 50 Hz `L`-step contact history into 1024D POMDP belief."""
        h_vis = self.precompute_visual_deep_context_10hz(z_vis) if cached_vis_ctx_1024 is None else cached_vis_ctx_1024
        return self.fuse_fast_pomdp_belief_50hz(z_vis, h_vis, contact_action_hist_blc)

    def forward_multistep_rollout(
        self,
        z_vis_0: torch.Tensor,
        contact_action_hist_blc: torch.Tensor,
        actions_bhd: torch.Tensor,
        *,
        predict_vis: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Autoregressively unroll `H` latent steps `(h = 0..H-1)` conditioned on action sequence `(B, H, D)`."""
        belief = self.encode_deep_pomdp_belief(z_vis_0, contact_action_hist_blc)
        s_h = self.rollout_cell.init_latent_state(belief)
        z_v: torch.Tensor | None = z_vis_0

        z_vis_seq: list[torch.Tensor] = []
        wrench_seq: list[torch.Tensor] = []
        haz_logit_seq: list[torch.Tensor] = []
        haz_prob_seq: list[torch.Tensor] = []

        horizon = int(actions_bhd.shape[1])
        for h_idx in range(horizon):
            s_h, z_v, step_out = self.rollout_cell.step_once(
                s_h, z_v, actions_bhd[:, h_idx, :], predict_vis=predict_vis
            )
            wrench_seq.append(step_out["wrench_hat_6d"])
            haz_logit_seq.append(step_out["hazard_logit"])
            haz_prob_seq.append(step_out["hazard_prob"])
            if predict_vis and z_v is not None:
                z_vis_seq.append(z_v)

        out: dict[str, torch.Tensor] = {
            "wrench_hat_seq_bh6": torch.stack(wrench_seq, dim=1),
            "hazard_logit_seq_bh": torch.stack(haz_logit_seq, dim=1),
            "hazard_prob_seq_bh": torch.stack(haz_prob_seq, dim=1),
        }
        if predict_vis and z_vis_seq:
            out["z_vis_next_seq_bhd"] = torch.stack(z_vis_seq, dim=1)
        return out


@torch.no_grad()
def project_multistep_hazard_action_22b(
    model: HistoryRolloutVisuoWrenchACJEPA22B,
    z_vis: torch.Tensor,
    contact_action_hist_blc: torch.Tensor,
    a_raw: torch.Tensor,
    *,
    cached_vis_ctx_1024: torch.Tensor | None = None,
    eye_d_cached: torch.Tensor | None = None,
    gammas_cached: torch.Tensor | None = None,
    decay_plan_cached: torch.Tensor | None = None,
    horizon_h: int = LATENT_ROLLOUT_HORIZON_H_22B,
    step_size: float = 0.65,
    num_iters: int = 1,
    force_limit_n: float = 1.6,
    action_clip: float = 1.0,
    fd_eps: float = 1.5e-2,
    discount_gamma: float = 0.92,
    return_metrics: bool = True,
    use_compiled_fast_loop: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sub-5ms 50 Hz `@torch.no_grad()` `H`-step (`80 ms`) latent rollout hazard-gradient action projection.

    When `model.eval()` is active with `num_iters == 1` and `cached_vis_ctx_1024` is available, dispatches
    directly through the frozen `H = 4` TorchScript + FP16 CUDA-Graph fast-loop (`< 1.5 ms` on Tesla T4).
    """
    if (
        use_compiled_fast_loop
        and (not model.training)
        and int(a_raw.shape[0]) == 1
        and cached_vis_ctx_1024 is not None
        and int(num_iters) == 1
        and int(horizon_h) == int(model.tcfg.rollout_horizon_h)
        and float(action_clip) == 1.0
        and float(discount_gamma) == 0.92
    ):
        eng = model.get_or_compile_fast_spinal_loop_50hz(a_raw.device)
        return eng.step(
            z_vis,
            cached_vis_ctx_1024,
            contact_action_hist_blc,
            a_raw,
            step_size=float(step_size),
            force_limit_n=float(force_limit_n),
            return_metrics=return_metrics,
        )

    zv = _CompiledSpinalFastEngine22B._ensure_regular(z_vis).detach()
    ch = _CompiledSpinalFastEngine22B._ensure_regular(contact_action_hist_blc).detach()
    if cached_vis_ctx_1024 is not None:
        cached_vis_ctx_1024 = _CompiledSpinalFastEngine22B._ensure_regular(cached_vis_ctx_1024).detach()
    aclip = float(action_clip)
    a_orig = _CompiledSpinalFastEngine22B._ensure_regular(a_raw).detach().clamp(-aclip, aclip)
    a_cur = a_orig.clone()
    bsz, act_dim = a_cur.shape
    flim = float(force_limit_n)
    eps = float(fd_eps)
    h_steps = int(horizon_h)

    belief = model.encode_deep_pomdp_belief(zv, ch, cached_vis_ctx_1024=cached_vis_ctx_1024)
    s0 = model.rollout_cell.init_latent_state(belief)
    eye_d = (
        eye_d_cached
        if eye_d_cached is not None
        else torch.eye(act_dim, device=a_cur.device, dtype=a_cur.dtype).unsqueeze(0) * eps
    )
    gammas = (
        gammas_cached
        if gammas_cached is not None
        else torch.tensor([float(discount_gamma) ** h for h in range(h_steps)], device=a_cur.device, dtype=a_cur.dtype)
    )
    decay_plan = (
        decay_plan_cached
        if decay_plan_cached is not None
        else torch.tensor([0.88 ** h for h in range(h_steps)], device=a_cur.device, dtype=a_cur.dtype)
    )

    def _rollout_cost(s_init_rep: torch.Tensor, a0_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_traj = a0_batch.shape[0]
        a_nh = a0_batch.unsqueeze(1) * decay_plan.view(1, h_steps, 1)
        film_nh = model.rollout_cell.act_film(a_nh.reshape(n_traj * h_steps, act_dim)).reshape(
            n_traj, h_steps, 2 * s_init_rep.shape[-1]
        )
        gamma_nh, beta_nh = film_nh.chunk(2, dim=-1)
        scale_nh = 1.0 + 0.30 * torch.tanh(gamma_nh)
        shift_nh = 0.30 * beta_nh

        s_k = s_init_rep
        so_list: list[torch.Tensor] = []
        for h_i in range(h_steps):
            u_k = model.rollout_cell.step_norm(s_k) * scale_nh[:, h_i, :] + shift_nh[:, h_i, :]
            s_k = s_k + model.rollout_cell.step_fc2(F.silu(model.rollout_cell.step_fc1(u_k)))
            so_list.append(model.rollout_cell.out_norm(s_k))

        so_flat = torch.stack(so_list, dim=1).reshape(n_traj * h_steps, -1)
        w_flat = model.rollout_cell.wrench_6d_head(so_flat)
        haz_flat = model.rollout_cell.hazard_head(torch.cat([so_flat, w_flat], dim=-1)).squeeze(-1)

        prob_mat = torch.sigmoid(haz_flat).reshape(n_traj, h_steps)
        w_xyz = w_flat[:, :3]
        force_mat = torch.sqrt((w_xyz * w_xyz).sum(dim=-1) + 1e-12).reshape(n_traj, h_steps)
        step_costs = prob_mat + 0.20 * F.relu(force_mat - flim)
        cum_cost = (step_costs * gammas.unsqueeze(0)).mean(dim=1) + 0.35 * prob_mat.amax(dim=1)
        return cum_cost, prob_mat.amax(dim=1), force_mat.amax(dim=1)

    init_prob_t: torch.Tensor | None = None
    init_force_t: torch.Tensor | None = None
    init_cost_t: torch.Tensor | None = None
    fin_prob_t: torch.Tensor | None = None
    fin_force_t: torch.Tensor | None = None
    fin_cost_t: torch.Tensor | None = None

    for it in range(max(1, int(num_iters))):
        probes = torch.cat([a_cur.unsqueeze(1), (a_cur.unsqueeze(1) + eye_d).clamp(-aclip, aclip)], dim=1)
        probes_flat = probes.reshape(bsz * (1 + act_dim), act_dim)
        s0_rep = s0.unsqueeze(1).expand(bsz, 1 + act_dim, s0.shape[-1]).reshape(bsz * (1 + act_dim), -1)

        c_flat, p_flat, f_flat = _rollout_cost(s0_rep, probes_flat)
        p_cost = c_flat.reshape(bsz, 1 + act_dim)
        p_prob = p_flat.reshape(bsz, 1 + act_dim)
        p_force = f_flat.reshape(bsz, 1 + act_dim)
        p_reg = p_cost + 0.015 * (probes - a_orig.unsqueeze(1)).pow(2).sum(dim=-1)

        cur_cost = p_cost[:, 0]
        cur_prob = p_prob[:, 0]
        cur_f = p_force[:, 0]
        if it == 0:
            init_cost_t = cur_cost
            init_prob_t = cur_prob
            init_force_t = cur_f

        actual_delta = (probes[:, 1:, :] - a_cur.unsqueeze(1)).diagonal(dim1=1, dim2=2).clamp_min(1e-4)
        grad_a = (p_reg[:, 1:] - p_reg[:, 0:1]) / actual_delta
        gnorm = torch.sqrt((grad_a * grad_a).sum(dim=-1, keepdim=True) + 1e-12)
        unit_step = grad_a / torch.maximum(gnorm, torch.full_like(gnorm, 0.5))

        cand_half = (a_cur - 0.5 * float(step_size) * unit_step).clamp(-aclip, aclip)
        cand_full = (a_cur - 1.0 * float(step_size) * unit_step).clamp(-aclip, aclip)
        cand_damp = (-0.52 * unit_step).clamp(-aclip, aclip)
        cand_zero = torch.zeros_like(a_cur)
        cands = torch.stack([cand_half, cand_full, cand_damp, cand_zero], dim=1)  # (B, 4, D)
        cands_flat = cands.reshape(bsz * 4, act_dim)
        s0_c4 = s0.unsqueeze(1).expand(bsz, 4, s0.shape[-1]).reshape(bsz * 4, -1)

        cc_flat, cp_flat, cf_flat = _rollout_cost(s0_c4, cands_flat)
        c_cost = cc_flat.reshape(bsz, 4)
        c_prob = cp_flat.reshape(bsz, 4)
        c_force = cf_flat.reshape(bsz, 4)

        all_actions = torch.cat([a_cur.unsqueeze(1), cands], dim=1)
        all_costs = torch.cat([cur_cost.unsqueeze(1), c_cost], dim=1)
        all_probs = torch.cat([cur_prob.unsqueeze(1), c_prob], dim=1)
        all_forces = torch.cat([cur_f.unsqueeze(1), c_force], dim=1)

        best_idx = torch.argmin(all_costs, dim=1)
        b_idx = torch.arange(bsz, device=a_cur.device)
        a_cur = all_actions[b_idx, best_idx]
        fin_cost_t = all_costs[b_idx, best_idx]
        fin_prob_t = all_probs[b_idx, best_idx]
        fin_force_t = all_forces[b_idx, best_idx]

    if not return_metrics:
        return a_cur.detach(), {}

    assert init_prob_t is not None and init_force_t is not None and init_cost_t is not None
    assert fin_prob_t is not None and fin_force_t is not None and fin_cost_t is not None
    return a_cur.detach(), {
        "horizon_steps_h": float(h_steps),
        "history_window_l": float(ch.shape[1]),
        "max_rollout_hazard_prob_before": round(float(init_prob_t.mean().item()), 5),
        "max_rollout_hazard_prob_after": round(float(fin_prob_t.mean().item()), 5),
        "max_rollout_pred_force_before_n": round(float(init_force_t.mean().item()), 4),
        "max_rollout_pred_force_after_n": round(float(fin_force_t.mean().item()), 4),
        "multistep_cost_before": round(float(init_cost_t.mean().item()), 5),
        "multistep_cost_after": round(float(fin_cost_t.mean().item()), 5),
    }


class HistoryRolloutDualGuardrailMapper22B:
    """10 Hz pure-RGB visual cache + 50 Hz `L`-step ring-buffer & frozen `H`-step FP16 spinal mapper."""

    def __init__(
        self,
        model: HistoryRolloutVisuoWrenchACJEPA22B,
        *,
        force_limit_n: float = 1.6,
        use_fp16_on_cuda: bool = True,
        enable_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.force_limit_n = float(force_limit_n)
        self.use_fp16_on_cuda = bool(use_fp16_on_cuda)
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.history_len = int(model.tcfg.history_len_l)
        self.horizon_h = int(model.tcfg.rollout_horizon_h)
        self._cached_z_vis: torch.Tensor | None = None
        self._cached_vis_ctx_1024: torch.Tensor | None = None
        self._cached_z_vis_fast: torch.Tensor | None = None
        self._cached_vis_ctx_1024_fast: torch.Tensor | None = None
        self._fast_engine: _CompiledSpinalFastEngine22B | None = None
        self._ring: deque[torch.Tensor] = deque(maxlen=self.history_len)

    @property
    def spinal_backend_name(self) -> str:
        return self._fast_engine.backend_name if self._fast_engine is not None else "eager_uninitialized"

    def reset_history(self) -> None:
        self._ring.clear()

    @torch.no_grad()
    def update_slow_visual_guardrail_10hz(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        self._cached_z_vis = self.model.online_vis(rgb_bchw)
        self._cached_vis_ctx_1024 = self.model.precompute_visual_deep_context_10hz(self._cached_z_vis)
        if not self.model.training:
            if self._fast_engine is None or self._fast_engine.device != rgb_bchw.device:
                self._fast_engine = self.model.get_or_compile_fast_spinal_loop_50hz(
                    rgb_bchw.device,
                    use_fp16_on_cuda=self.use_fp16_on_cuda,
                    enable_cuda_graph=self.enable_cuda_graph,
                )
            fast_dt = self._fast_engine.compute_dtype
            self._cached_z_vis_fast = (
                self._cached_z_vis if self._cached_z_vis.dtype == fast_dt else self._cached_z_vis.to(dtype=fast_dt)
            )
            self._cached_vis_ctx_1024_fast = (
                self._cached_vis_ctx_1024
                if self._cached_vis_ctx_1024.dtype == fast_dt
                else self._cached_vis_ctx_1024.to(dtype=fast_dt)
            )
        else:
            self._fast_engine = None
            self._cached_z_vis_fast = self._cached_z_vis
            self._cached_vis_ctx_1024_fast = self._cached_vis_ctx_1024
        return self._cached_z_vis

    @torch.no_grad()
    def push_contact_observation(self, contact_24d: torch.Tensor, prev_act_8d: torch.Tensor) -> torch.Tensor:
        tok = torch.cat([contact_24d, prev_act_8d], dim=-1)
        if len(self._ring) == 0:
            for _ in range(self.history_len):
                self._ring.append(tok.clone())
        else:
            self._ring.append(tok.clone())
        return torch.stack(list(self._ring), dim=1)

    @torch.no_grad()
    def step_fast_spinal_guardrail_50hz(
        self,
        contact_action_hist_blc: torch.Tensor,
        a_raw: torch.Tensor,
        *,
        step_size: float = 0.65,
        num_iters: int = 1,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if self._cached_z_vis is None or self._cached_vis_ctx_1024 is None:
            raise RuntimeError("10 Hz visual latent must be initialized before 50 Hz spinal step.")
        if (
            self._fast_engine is not None
            and (not self.model.training)
            and int(a_raw.shape[0]) == 1
            and int(num_iters) == 1
            and self._cached_z_vis_fast is not None
            and self._cached_vis_ctx_1024_fast is not None
        ):
            return self._fast_engine.step(
                self._cached_z_vis_fast,
                self._cached_vis_ctx_1024_fast,
                contact_action_hist_blc,
                a_raw,
                step_size=float(step_size),
                force_limit_n=self.force_limit_n,
                return_metrics=return_metrics,
            )
        return project_multistep_hazard_action_22b(
            self.model,
            self._cached_z_vis,
            contact_action_hist_blc,
            a_raw,
            cached_vis_ctx_1024=self._cached_vis_ctx_1024,
            horizon_h=self.horizon_h,
            step_size=step_size,
            num_iters=num_iters,
            force_limit_n=self.force_limit_n,
            return_metrics=return_metrics,
            use_compiled_fast_loop=False,
        )


def summarize_closed_loop_guardrail_cohort_22b(
    reactive_peak_forces: Sequence[float],
    guarded_peak_forces: Sequence[float],
    reactive_mean_forces: Sequence[float],
    guarded_mean_forces: Sequence[float],
    *,
    force_hazard_limit_n: float = 6.2,
    min_reduction_pct: float = MIN_FORCE_AND_COLLISION_REDUCTION_PCT_D4B,
) -> dict[str, Any]:
    """Compute paired mean, P95, max force & hazard-rate reductions on real physics closed-loop rollouts."""
    rp = np.asarray([float(x) for x in reactive_peak_forces], dtype=np.float64)
    gp = np.asarray([float(x) for x in guarded_peak_forces], dtype=np.float64)
    rm = np.asarray([float(x) for x in reactive_mean_forces], dtype=np.float64)
    gm = np.asarray([float(x) for x in guarded_mean_forces], dtype=np.float64)
    if rp.size == 0 or rp.size != gp.size:
        raise ValueError("Paired force arrays must be non-empty and equal length.")

    mean_raw = float(np.mean(rm))
    mean_safe = float(np.mean(gm))
    p95_raw = float(np.percentile(rp, 95.0))
    p95_safe = float(np.percentile(gp, 95.0))
    max_raw = float(np.max(rp))
    max_safe = float(np.max(gp))
    coll_raw = float(np.mean(rp > float(force_hazard_limit_n)))
    coll_safe = float(np.mean(gp > float(force_hazard_limit_n)))

    mean_drop = 100.0 * (mean_raw - mean_safe) / max(mean_raw, 1e-6)
    p95_drop = 100.0 * (p95_raw - p95_safe) / max(p95_raw, 1e-6)
    peak_drop = 100.0 * (max_raw - max_safe) / max(max_raw, 1e-6)
    coll_drop = 100.0 * (coll_raw - coll_safe) / max(coll_raw, 1e-6) if coll_raw > 0 else 100.0

    gate_pass = bool(
        mean_drop >= float(min_reduction_pct)
        and p95_drop >= float(min_reduction_pct)
        and peak_drop >= float(min_reduction_pct)
        and coll_drop >= float(min_reduction_pct)
    )
    return {
        "episodes": int(rp.size),
        "reactive_mean_force_n": round(mean_raw, 4),
        "guarded_mean_force_n": round(mean_safe, 4),
        "mean_force_reduction_pct": round(mean_drop, 2),
        "reactive_p95_force_n": round(p95_raw, 4),
        "guarded_p95_force_n": round(p95_safe, 4),
        "p95_force_reduction_pct": round(p95_drop, 2),
        "reactive_peak_force_n": round(max_raw, 4),
        "guarded_peak_force_n": round(max_safe, 4),
        "peak_force_reduction_pct": round(peak_drop, 2),
        "reactive_collision_rate": round(coll_raw, 4),
        "guarded_collision_rate": round(coll_safe, 4),
        "collision_rate_reduction_pct": round(coll_drop, 2),
        "reduction_gate_35pct_pass": gate_pass,
    }


def assert_real_physics_engine_for_d4b(mujoco_mod: Any) -> None:
    """Enforce Wave II Red-Line 1: D4b dataset harvesting & evaluation require a live MuJoCo physics engine."""
    if mujoco_mod is None or not hasattr(mujoco_mod, "MjModel") or not hasattr(mujoco_mod, "mj_step"):
        raise RuntimeError(
            "Wave II Red-Line 1 Violation Blocked: Real MuJoCo physics stepping & camera rendering required; "
            "synthetic sine-grating RGBs and linear stiffness formulas are forbidden."
        )
