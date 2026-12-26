#!/usr/bin/env python3
"""Exp B Comprehensive Evaluation: Equal-SNR Frozen Flow (ID + Visual OOD) + Horizon-Matched World-Model Niche (B1 & B2).

Implements Bugs #5, #8, #9 + Audit Amendments A2 & A3 on brand-new untouched blind test pool `8000..8047` (n=48):
  - B1 (Equal-SNR Frozen Flow Ablation, Bug #9 / A2):
      Standardizes every frozen encoder (`Fork-JEPA-v2`, `Passive-JEPA-v2`, `Random-ViT`) to exact unit
      variance (`std == 1.000`) BEFORE injecting `latent_noise_std = 0.08`, eliminating the 2.3x relative
      SNR regularization bias. Evaluates all 3 encoders on BOTH ID (`8000..8047`) AND Visual OOD
      (`8000..8047` via shared deterministic `visual_ood.py`), with exact paired McNemar / Fisher / t / Wilcoxon.
  - B2 (Horizon-Matched Subgoal World-Model Planning & Symmetric Reranking, Bugs #5 & #8 / A3):
      Matches upstream `le-wm/config/eval/cube.yaml` (`goal_offset == horizon * action_repeat`):
      on every unseen seed `8000..8047` (n=48), places the robot cleanly into an active push/contact state
      (full H=3 context), rolls the expert exactly `H_plan = 4` macro-steps (= 8 sim steps) to capture an
      exact reachable subgoal image + ground-truth subgoal physical state, restores `snap_0` bit-identically,
      and SYMMETRICALLY evaluates ALL THREE encoders (`Fork-JEPA-v2`, `Passive-JEPA-v2`, `Random-ViT`):
        1. Horizon-Matched 8-DoF CEM-MPC (`H=4, S=256, iters=12, topk=32`, normalized relative action deltas,
           unmodified upstream `JEPA.get_cost()`, receding-horizon `replan_every=2`)
        2. Horizon-Matched Flow `N=1` vs `Flow + Best-of-16 Reranker` (using normalized relative actions
           and each encoder's own frozen JEPA predictor over exact `H=4` horizon!)
      Explicitly discloses goal conditioning premises and prints zero-spin paired statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from scipy.stats import binomtest, fisher_exact, ttest_rel, wilcoxon
from torch import nn

from flow_in_jepa_latent import (
    FlowInLatentPolicy,
    denorm_q01_q99_torch,
    encode_demo_dataset_with_frozen_jepa,
    sha256_file,
    state_dict_checksum,
    train_flow_in_latent,
)
from lewm_model import build_lewm_model, get_lewm_git_sha, normalize_rgb_batch
from maniskill_fork_adapter import ManiSkillForkAdapter
from maniskill_fork_jepa import ActionStandardScaler
from visual_ood import apply_visual_ood


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_frozen_encoder(
    ckpt_path: Path,
    img_size: int,
    patch_size: int,
    device: torch.device,
) -> Tuple[nn.Module, str, str]:
    model, _, _ = build_lewm_model(
        action_dim=8,
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=192,
        history_size=3,
    )
    sd = safetensors_load(str(ckpt_path))
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model, state_dict_checksum(model), sha256_file(ckpt_path)


def abs_chunk_to_step_rel_norm(
    cand_abs: torch.Tensor,         # (N, H, 8)
    q_cur_arm: torch.Tensor,        # (1, 7) or (N, 7)
    scaler: ActionStandardScaler,
) -> torch.Tensor:
    """Convert absolute joint target chunks (N, H, 8) into normalized step-relative deltas matching Stage 1."""
    N, H, _ = cand_abs.shape
    if q_cur_arm.shape[0] == 1 and N > 1:
        q0 = q_cur_arm.expand(N, -1)
    else:
        q0 = q_cur_arm
    prev_arm = torch.cat([q0.unsqueeze(1), cand_abs[:, :-1, :7]], dim=1)  # (N, H, 7)
    rel = cand_abs.clone()
    rel[:, :, :7] = cand_abs[:, :, :7] - prev_arm
    return scaler.transform_torch(rel)


@torch.no_grad()
def rerank_candidates_horizon_matched(
    jepa: nn.Module,
    z_hist: torch.Tensor,           # (1, H_ctx, 192)
    act_hist_norm: torch.Tensor,    # (1, H_ctx - 1, 8)
    cand_abs: torch.Tensor,         # (N, H_plan, 8)
    q_cur_arm: torch.Tensor,        # (1, 7)
    z_goal: torch.Tensor,           # (1, 192)
    scaler: ActionStandardScaler,
    history_size: int = 3,
) -> Tuple[int, torch.Tensor]:
    """Exact horizon-matched 1-to-1 rollout of all H_plan steps using Stage 1 normalized relative actions."""
    N, H_plan, _ = cand_abs.shape
    cand_rel_norm = abs_chunk_to_step_rel_norm(cand_abs, q_cur_arm, scaler)
    emb = z_hist.expand(N, -1, -1).clone()
    if act_hist_norm.shape[1] > 0:
        acts = torch.cat([act_hist_norm.expand(N, -1, -1), cand_rel_norm[:, :1, :]], dim=1)
    else:
        acts = cand_rel_norm[:, :1, :]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for k in range(H_plan):
            if k > 0:
                acts = torch.cat([acts, cand_rel_norm[:, k : k + 1, :]], dim=1)
            emb_trunc = emb[:, -history_size:]
            act_trunc = jepa.action_encoder(acts[:, -emb_trunc.shape[1] :])
            pred_next = jepa.predict(emb_trunc, act_trunc)[:, -1:]
            emb = torch.cat([emb, pred_next], dim=1)

    z_term = emb[:, -1, :].float()
    costs = (z_term - z_goal.float()).pow(2).sum(dim=-1)
    best_idx = int(torch.argmin(costs).item())
    return best_idx, costs


@torch.no_grad()
def plan_horizon_matched_cem_8dof(
    jepa: nn.Module,
    px_hist: torch.Tensor,          # (H_ctx, 3, H, W)
    act_hist_norm: torch.Tensor,    # (H_ctx - 1, 8)
    px_goal: torch.Tensor,          # (3, H, W)
    qpos_cur: np.ndarray,           # (9,)
    act_low: np.ndarray,            # (8,)
    act_high: np.ndarray,           # (8,)
    scaler: ActionStandardScaler,
    device: torch.device,
    prev_delta_mean: Optional[torch.Tensor] = None,
    horizon: int = 4,
    cem_samples: int = 256,
    cem_iters: int = 12,
    cem_topk: int = 32,
    max_step_delta: float = 0.24,
    ar_rho: float = 0.50,
    generator: Optional[torch.Generator] = None,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Horizon-Matched 8-DoF CEM-MPC calling unmodified upstream `le-wm` `JEPA.get_cost()` with normalized rel actions."""
    H_ctx = int(px_hist.shape[0])
    img_size = int(px_hist.shape[-1])
    q_arm0 = torch.from_numpy(qpos_cur[:7].astype(np.float32)).to(device).view(1, 1, 1, 7)
    arm_low = torch.from_numpy(act_low[:7].astype(np.float32)).to(device).view(1, 1, 1, 7)
    arm_high = torch.from_numpy(act_high[:7].astype(np.float32)).to(device).view(1, 1, 1, 7)

    if prev_delta_mean is not None and prev_delta_mean.shape == (horizon, 7):
        mean = prev_delta_mean.to(device).view(1, 1, horizon, 7).clone()
    else:
        mean = torch.zeros((1, 1, horizon, 7), device=device, dtype=torch.float32)
    std = torch.full((1, 1, horizon, 7), 0.16, device=device, dtype=torch.float32)

    px_ctx_exp = px_hist[None, None].expand(1, cem_samples, H_ctx, 3, img_size, img_size)
    px_goal_exp = px_goal[None, None, None].expand(1, cem_samples, 1, 3, img_size, img_size)
    if H_ctx > 1:
        act_ctx_exp = act_hist_norm[None, None].expand(1, cem_samples, H_ctx - 1, 8)
    else:
        act_ctx_exp = None

    grip_closed = torch.full((1, cem_samples, horizon, 1), -1.0, device=device, dtype=torch.float32)
    best_abs_plan = np.repeat(np.concatenate([qpos_cur[:7], [-1.0]]).astype(np.float32)[None, :], horizon, axis=0)
    best_delta = torch.zeros((horizon, 7), device=device, dtype=torch.float32)
    best_cost = float("inf")

    for _ in range(cem_iters):
        raw = torch.randn((1, cem_samples, horizon, 7), device=device, generator=generator)
        eps = torch.empty_like(raw)
        eps[:, :, 0] = raw[:, :, 0]
        scale = float(np.sqrt(max(1e-6, 1.0 - ar_rho * ar_rho)))
        for t in range(1, horizon):
            eps[:, :, t] = ar_rho * eps[:, :, t - 1] + scale * raw[:, :, t]

        deltas = torch.clamp(mean + std * eps, -max_step_delta, max_step_delta)
        arm_traj = torch.clamp(q_arm0 + torch.cumsum(deltas, dim=2), arm_low, arm_high)
        cand_abs = torch.cat([arm_traj, grip_closed], dim=-1)  # (1, S, horizon, 8)

        # Compute exact clipped step-relative deltas and normalize with Stage 1 ActionStandardScaler
        prev_arm = torch.cat([q_arm0.expand(1, cem_samples, 1, 7), arm_traj[:, :, :-1, :]], dim=2)
        actual_rel_arm = arm_traj - prev_arm
        cand_rel = torch.cat([actual_rel_arm, grip_closed], dim=-1)
        cand_rel_norm = scaler.transform_torch(cand_rel)

        if act_ctx_exp is not None:
            full_actions_norm = torch.cat([act_ctx_exp, cand_rel_norm], dim=2)
        else:
            full_actions_norm = cand_rel_norm

        info_dict = {
            "pixels": px_ctx_exp,
            "goal": px_goal_exp,
            "action": full_actions_norm[:, :, :H_ctx, :],
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            costs = jepa.get_cost(info_dict, full_actions_norm).float()

        topk_vals, topk_idx = torch.topk(costs[0], k=cem_topk, largest=False)
        elites_delta = deltas[0, topk_idx]
        mean = elites_delta.mean(dim=0, keepdim=True).unsqueeze(0)
        std = elites_delta.std(dim=0, keepdim=True).unsqueeze(0).clamp(min=0.02, max=0.22)

        if float(topk_vals[0].item()) < best_cost:
            best_cost = float(topk_vals[0].item())
            best_delta = elites_delta[0].detach().clone()
            best_abs_plan = cand_abs[0, topk_idx[0]].detach().cpu().numpy()

    return best_abs_plan, best_delta


def paired_binary_and_continuous_stats(
    name_a: str,
    name_b: str,
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    err_a: np.ndarray,
    err_b: np.ndarray,
    seeds: List[int],
) -> Dict[str, Any]:
    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    da = np.asarray(err_a, dtype=np.float64)
    db = np.asarray(err_b, dtype=np.float64)
    n = int(len(a))
    tt = int(np.sum(a & b))
    tf = int(np.sum((~a) & b))
    ft = int(np.sum(a & (~b)))
    ff = int(np.sum((~a) & (~b)))
    disc = tf + ft
    mcnemar_2s = float(binomtest(ft, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    mcnemar_1s = float(binomtest(ft, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0
    a_ok, b_ok = int(np.sum(a)), int(np.sum(b))
    _, fisher_2s = fisher_exact([[a_ok, n - a_ok], [b_ok, n - b_ok]], alternative="two-sided")

    diff_d = da - db
    t_p = float(ttest_rel(da, db).pvalue) if np.std(diff_d) > 1e-12 else 1.0
    try:
        w_p = float(wilcoxon(da, db, zero_method="wilcox").pvalue) if np.any(np.abs(diff_d) > 1e-12) else 1.0
    except ValueError:
        w_p = 1.0

    return {
        "pair": f"{name_a} vs {name_b}",
        "n": n,
        "a_sr": round(a_ok / float(n), 4),
        "b_sr": round(b_ok / float(n), 4),
        "a_hits": a_ok,
        "b_hits": b_ok,
        "sr_diff_pct_pts": round((a_ok - b_ok) / float(n) * 100.0, 2),
        "paired_counts": {"TT": tt, "TF_regression": tf, "FT_gain": ft, "FF": ff},
        "gain_seeds": [int(seeds[i]) for i in range(n) if a[i] and not b[i]],
        "regression_seeds": [int(seeds[i]) for i in range(n) if (not a[i]) and b[i]],
        "mcnemar_exact_p_2sided": float(mcnemar_2s),
        "mcnemar_exact_p_1sided_a_gt_b": float(mcnemar_1s),
        "fisher_exact_p_2sided": float(fisher_2s),
        "sr_statistically_significant_p005": bool(mcnemar_2s < 0.05),
        "a_mean_err_m": round(float(np.mean(da)), 5),
        "b_mean_err_m": round(float(np.mean(db)), 5),
        "err_diff_m_a_minus_b": round(float(np.mean(diff_d)), 5),
        "err_paired_t_p": float(t_p),
        "err_wilcoxon_p": float(w_p),
        "err_statistically_significant_p005": bool(t_p < 0.05),
    }


@torch.no_grad()
def evaluate_b1_flow_closed_loop(
    method_name: str,
    adapter: ManiSkillForkAdapter,
    jepa: nn.Module,
    flow_policy: FlowInLatentPolicy,
    norm_tensors: Dict[str, torch.Tensor],
    test_seeds: List[int],
    action_repeat: int,
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    visual_ood: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """B1: Equal-SNR Frozen Flow closed-loop evaluation (ID or Visual OOD) on blind seeds 8000..8047."""
    jepa.eval()
    flow_policy.eval()
    low_t = torch.from_numpy(adapter.act_low).to(device).view(1, 1, 8)
    high_t = torch.from_numpy(adapter.act_high).to(device).view(1, 1, 8)
    latencies_ms: List[float] = []
    ep_results: List[Dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)

    for seed in test_seeds:
        adapter.reset(seed=seed)
        goal_rgb = adapter.render_goal_image(mode="contact_terminal")
        init_cube = adapter.get_cube_pos()
        goal_pos = adapter.get_goal_pos()
        init_dist = float(np.linalg.norm(init_cube[:2] - goal_pos[:2]))

        px_goal = normalize_rgb_batch(torch.from_numpy(goal_rgb).to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_goal_raw = jepa.encode({"pixels": px_goal[None, None]})["emb"][:, 0].float()
        z_goal_std = (z_goal_raw - norm_tensors["zg_mean"]) / norm_tensors["zg_std"]

        gen = torch.Generator(device=device).manual_seed(91000 + seed)
        cur_chunk: Optional[np.ndarray] = None
        chunk_cursor = 0
        solved = False
        steps_taken = 0
        max_cube_moved = 0.0

        for step in range(max_macro_steps):
            if cur_chunk is None or chunk_cursor >= replan_every:
                rgb_cur = adapter.render_rgb()
                if visual_ood:
                    rgb_cur = apply_visual_ood(rgb_cur, ep_seed=seed, step_idx=step)
                q_cur = adapter.get_qpos()

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                px_cur = normalize_rgb_batch(torch.from_numpy(rgb_cur).to(device))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_cur_raw = jepa.encode({"pixels": px_cur[None, None]})["emb"][:, 0].float()
                z_cur_std = (z_cur_raw - norm_tensors["zt_mean"]) / norm_tensors["zt_std"]

                q_t = torch.from_numpy(q_cur).to(device).unsqueeze(0)
                qn_t = (q_t - norm_tensors["q_mean"]) / norm_tensors["q_std"]
                cand_norm = flow_policy.sample_chunks(
                    zt=z_cur_std,
                    zg=z_goal_std,
                    qn=qn_t,
                    num_samples=1,
                    ode_steps=ode_steps,
                    noise_scale=1.0,
                    generator=gen,
                )
                cand_rel = denorm_q01_q99_torch(cand_norm, norm_tensors["q01"], norm_tensors["q99"])
                cand_abs = cand_rel.clone()
                cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_t[:, :7].unsqueeze(1)
                cand_abs = torch.clamp(cand_abs, low_t, high_t)
                cur_chunk = cand_abs[0].detach().cpu().numpy()
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                chunk_cursor = 0

            act_exec = cur_chunk[min(chunk_cursor, len(cur_chunk) - 1)]
            chunk_cursor += 1
            _, _, succ, _ = adapter.step_action(act_exec, repeat=action_repeat)
            steps_taken += 1
            cube_now = adapter.get_cube_pos()
            max_cube_moved = max(max_cube_moved, float(np.linalg.norm(cube_now[:2] - init_cube[:2])))
            if succ:
                solved = True
                break

        final_dist = float(np.linalg.norm(adapter.get_cube_pos()[:2] - goal_pos[:2]))
        ep_results.append(
            {
                "seed": int(seed),
                "success": bool(solved),
                "macro_steps": int(steps_taken),
                "init_dist_m": round(init_dist, 4),
                "final_dist_m": round(final_dist, 4),
                "max_cube_moved_m": round(max_cube_moved, 4),
                "touched_cube_gt_5mm": bool(max_cube_moved > 0.005),
            }
        )

    succ_vec = np.array([e["success"] for e in ep_results], dtype=bool)
    fdist_vec = np.array([e["final_dist_m"] for e in ep_results], dtype=np.float64)
    idist_vec = np.array([e["init_dist_m"] for e in ep_results], dtype=np.float64)
    touch_vec = np.array([e["touched_cube_gt_5mm"] for e in ep_results], dtype=bool)
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    return {
        "method": method_name,
        "visual_ood": bool(visual_ood),
        "num_episodes": len(ep_results),
        "success_count": int(np.sum(succ_vec)),
        "success_rate": round(float(np.mean(succ_vec)), 4),
        "cube_contact_count": int(np.sum(touch_vec)),
        "cube_contact_rate": round(float(np.mean(touch_vec)), 4),
        "mean_init_dist_m": round(float(np.mean(idist_vec)), 4),
        "mean_final_dist_m": round(float(np.mean(fdist_vec)), 4),
        "median_final_dist_m": round(float(np.median(fdist_vec)), 4),
        "mean_dist_reduction_pct": round((1.0 - float(np.mean(fdist_vec)) / max(float(np.mean(idist_vec)), 1e-6)) * 100.0, 2),
        "avg_plan_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_plan_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "peak_vram_mib": round(peak_mib, 1),
        "episodes": ep_results,
    }


@torch.no_grad()
def build_horizon_matched_subgoal_scenarios(
    adapter: ManiSkillForkAdapter,
    test_seeds: List[int],
    action_repeat: int,
    horizon: int,
    history_size: int = 3,
) -> List[Dict[str, Any]]:
    """Build exact reachable horizon-matched subgoal tasks (`goal_offset == horizon * action_repeat`) on blind seeds."""
    scenarios: List[Dict[str, Any]] = []
    step_cap = 0.22
    for seed in test_seeds:
        rgb0, q0 = adapter.reset(seed=seed)
        phase = 0
        frame_hist = [rgb0]
        qpos_hist = [q0]
        act_hist: List[np.ndarray] = []

        # Advance expert until active pushing phase (phase >= 1 or 8 macro-steps) so cube moves cleanly in next H steps
        for step_i in range(16):
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            rgb_n, _, succ, _ = adapter.step_action(a_exp, repeat=action_repeat)
            act_hist.append(a_exp.astype(np.float32))
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())
            if len(frame_hist) >= history_size and phase >= 2 and step_i >= 7:
                break
            if succ:
                break

        while len(frame_hist) < history_size:
            a_exp, phase = adapter.expert_push_step(phase, max_step=step_cap)
            rgb_n, _, _, _ = adapter.step_action(a_exp, repeat=action_repeat)
            act_hist.append(a_exp.astype(np.float32))
            frame_hist.append(rgb_n)
            qpos_hist.append(adapter.get_qpos())

        snap_0 = adapter.capture_state()
        cube_0 = adapter.get_cube_pos()
        tcp_0 = adapter.get_tcp_pos()
        q_0 = adapter.get_qpos()

        # Roll expert EXACTLY `horizon` macro-steps to produce 100% physically reachable subgoal image
        phase_g = phase
        for _ in range(horizon):
            a_g, phase_g = adapter.expert_push_step(phase_g, max_step=step_cap)
            adapter.step_action(a_g, repeat=action_repeat)
        subgoal_rgb = adapter.render_rgb()
        subgoal_cube = adapter.get_cube_pos()
        subgoal_tcp = adapter.get_tcp_pos()
        init_cube_err = float(np.linalg.norm(cube_0[:2] - subgoal_cube[:2]))
        init_tcp_err = float(np.linalg.norm(tcp_0[:3] - subgoal_tcp[:3]))

        # Compute exact relative context actions for H_ctx - 1 steps
        ctx_acts = np.stack(act_hist[-(history_size - 1) :], axis=0)
        ctx_qs = np.stack(qpos_hist[-history_size:-1], axis=0)
        ctx_rel = ctx_acts.copy()
        ctx_rel[:, :7] = ctx_acts[:, :7] - ctx_qs[:, :7]

        scenarios.append(
            {
                "seed": int(seed),
                "snap_0": snap_0,
                "ctx_frames": np.stack(frame_hist[-history_size:], axis=0),
                "ctx_rel_acts": ctx_rel,
                "q_0": q_0,
                "cube_0": cube_0,
                "tcp_0": tcp_0,
                "subgoal_rgb": subgoal_rgb,
                "subgoal_cube": subgoal_cube,
                "subgoal_tcp": subgoal_tcp,
                "init_cube_err_m": init_cube_err,
                "init_tcp_err_m": init_tcp_err,
            }
        )
    return scenarios


@torch.no_grad()
def evaluate_b2_horizon_matched(
    method_name: str,
    mode: str,
    adapter: ManiSkillForkAdapter,
    jepa: nn.Module,
    flow_policy: Optional[FlowInLatentPolicy],
    norm_tensors: Optional[Dict[str, torch.Tensor]],
    scaler: ActionStandardScaler,
    scenarios: List[Dict[str, Any]],
    action_repeat: int,
    horizon: int,
    replan_every: int,
    ode_steps: int,
    rerank_n: int,
    cem_samples: int,
    cem_iters: int,
    cem_topk: int,
    device: torch.device,
) -> Dict[str, Any]:
    """B2: Symmetric horizon-matched (`goal_offset == H * repeat`) planning/reranking across all 3 encoders."""
    assert mode in ("hm_cem", "hm_flow_n1", "hm_flow_rerank16")
    jepa.eval()
    if flow_policy is not None:
        flow_policy.eval()

    act_low = adapter.act_low
    act_high = adapter.act_high
    low_t = torch.from_numpy(act_low).to(device).view(1, 1, 8)
    high_t = torch.from_numpy(act_high).to(device).view(1, 1, 8)

    latencies_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)

    for sc in scenarios:
        seed = sc["seed"]
        rb = adapter.restore_state(sc["snap_0"])
        assert rb["qpos_max_abs_diff"] == 0.0 and rb["obj_pose_max_abs_diff"] == 0.0

        px_goal = normalize_rgb_batch(torch.from_numpy(sc["subgoal_rgb"]).to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_goal_raw = jepa.encode({"pixels": px_goal[None, None]})["emb"][:, 0].float()

        # Initialize context history from exact snapshot state
        px_hist_list = [normalize_rgb_batch(torch.from_numpy(sc["ctx_frames"][i]).to(device)) for i in range(len(sc["ctx_frames"]))]
        act_hist_norm_list = [
            torch.from_numpy(scaler.transform(sc["ctx_rel_acts"][i])).to(device)
            for i in range(len(sc["ctx_rel_acts"]))
        ]
        z_hist_list: List[torch.Tensor] = []
        if mode == "hm_flow_rerank16":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                px_ctx_stack = torch.stack(px_hist_list, dim=0).unsqueeze(0)
                z_ctx_emb = jepa.encode({"pixels": px_ctx_stack})["emb"][0].float()
            z_hist_list = [z_ctx_emb[i : i + 1] for i in range(z_ctx_emb.shape[0])]

        gen = torch.Generator(device=device).manual_seed(95000 + seed)
        prev_cem_delta: Optional[torch.Tensor] = None
        cur_chunk: Optional[np.ndarray] = None
        chunk_cursor = 0

        for step in range(horizon):
            rem = horizon - step
            if cur_chunk is None or chunk_cursor >= replan_every:
                q_cur = adapter.get_qpos()
                torch.cuda.synchronize()
                t0 = time.perf_counter()

                if mode == "hm_cem":
                    px_ctx_t = torch.stack(px_hist_list[-3:], dim=0)
                    h_ctx = px_ctx_t.shape[0]
                    act_ctx_t = torch.stack(act_hist_norm_list[-(h_ctx - 1) :], dim=0) if h_ctx > 1 else torch.empty((0, 8), device=device)
                    warm = None
                    if prev_cem_delta is not None and prev_cem_delta.shape[0] >= rem:
                        shift = min(replan_every, prev_cem_delta.shape[0])
                        if prev_cem_delta.shape[0] - shift >= rem:
                            warm = prev_cem_delta[shift : shift + rem]
                    cur_chunk, prev_cem_delta = plan_horizon_matched_cem_8dof(
                        jepa=jepa,
                        px_hist=px_ctx_t,
                        act_hist_norm=act_ctx_t,
                        px_goal=px_goal,
                        qpos_cur=q_cur,
                        act_low=act_low,
                        act_high=act_high,
                        scaler=scaler,
                        device=device,
                        prev_delta_mean=warm,
                        horizon=rem,
                        cem_samples=cem_samples,
                        cem_iters=cem_iters,
                        cem_topk=cem_topk,
                        generator=gen,
                    )
                else:
                    assert flow_policy is not None and norm_tensors is not None
                    px_cur = px_hist_list[-1]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z_cur_raw = jepa.encode({"pixels": px_cur[None, None]})["emb"][:, 0].float()
                    z_cur_std = (z_cur_raw - norm_tensors["zt_mean"]) / norm_tensors["zt_std"]
                    z_goal_std = (z_goal_raw - norm_tensors["zg_mean"]) / norm_tensors["zg_std"]
                    q_t = torch.from_numpy(q_cur).to(device).unsqueeze(0)
                    qn_t = (q_t - norm_tensors["q_mean"]) / norm_tensors["q_std"]

                    n_cand = 1 if mode == "hm_flow_n1" else rerank_n
                    cand_norm = flow_policy.sample_chunks(
                        zt=z_cur_std,
                        zg=z_goal_std,
                        qn=qn_t,
                        num_samples=n_cand,
                        ode_steps=ode_steps,
                        noise_scale=1.0,
                        generator=gen,
                    )
                    cand_rel = denorm_q01_q99_torch(cand_norm, norm_tensors["q01"], norm_tensors["q99"])
                    cand_abs = cand_rel.clone()
                    cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_t[:, :7].unsqueeze(1)
                    cand_abs = torch.clamp(cand_abs, low_t, high_t)[:, :rem, :]  # exact remaining horizon `rem`!

                    if n_cand == 1:
                        best_idx = 0
                    else:
                        z_hist_t = torch.stack(z_hist_list[-3:], dim=1)
                        h_ctx = z_hist_t.shape[1]
                        a_hist_t = (
                            torch.stack(act_hist_norm_list[-(h_ctx - 1) :], dim=0).unsqueeze(0)
                            if h_ctx > 1
                            else torch.empty((1, 0, 8), device=device)
                        )
                        best_idx, _ = rerank_candidates_horizon_matched(
                            jepa=jepa,
                            z_hist=z_hist_t,
                            act_hist_norm=a_hist_t,
                            cand_abs=cand_abs,
                            q_cur_arm=q_t[:, :7],
                            z_goal=z_goal_raw,
                            scaler=scaler,
                            history_size=3,
                        )
                    cur_chunk = cand_abs[best_idx].detach().cpu().numpy()

                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                chunk_cursor = 0

            q_before = adapter.get_qpos()
            act_exec = cur_chunk[min(chunk_cursor, len(cur_chunk) - 1)]
            chunk_cursor += 1
            rgb_next, _, _, _ = adapter.step_action(act_exec, repeat=action_repeat)

            # Update visual & normalized-relative-action history
            rel_exec = act_exec.copy()
            rel_exec[:7] = act_exec[:7] - q_before[:7]
            act_hist_norm_list.append(torch.from_numpy(scaler.transform(rel_exec)).to(device))
            px_next = normalize_rgb_batch(torch.from_numpy(rgb_next).to(device))
            px_hist_list.append(px_next)
            if mode == "hm_flow_rerank16":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_next = jepa.encode({"pixels": px_next[None, None]})["emb"][:, 0].float()
                z_hist_list.append(z_next)

        final_cube = adapter.get_cube_pos()
        final_tcp = adapter.get_tcp_pos()
        cube_err = float(np.linalg.norm(final_cube[:2] - sc["subgoal_cube"][:2]))
        tcp_err = float(np.linalg.norm(final_tcp[:3] - sc["subgoal_tcp"][:3]))
        combined_err = cube_err + 0.5 * tcp_err
        # Subgoal success: both cube within 2.5cm of H=4 subgoal AND TCP within 6.0cm
        subgoal_hit = bool(cube_err <= 0.025 and tcp_err <= 0.060)
        ep_rows.append(
            {
                "seed": int(seed),
                "subgoal_success": subgoal_hit,
                "init_cube_err_m": round(sc["init_cube_err_m"], 5),
                "final_cube_err_m": round(cube_err, 5),
                "init_tcp_err_m": round(sc["init_tcp_err_m"], 5),
                "final_tcp_err_m": round(tcp_err, 5),
                "combined_err_m": round(combined_err, 5),
            }
        )

    hits = np.array([r["subgoal_success"] for r in ep_rows], dtype=bool)
    c_err = np.array([r["final_cube_err_m"] for r in ep_rows], dtype=np.float64)
    c_init = np.array([r["init_cube_err_m"] for r in ep_rows], dtype=np.float64)
    t_err = np.array([r["final_tcp_err_m"] for r in ep_rows], dtype=np.float64)
    t_init = np.array([r["init_tcp_err_m"] for r in ep_rows], dtype=np.float64)
    comb = np.array([r["combined_err_m"] for r in ep_rows], dtype=np.float64)
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    return {
        "method": method_name,
        "mode": mode,
        "num_episodes": len(ep_rows),
        "horizon_macro_steps": horizon,
        "horizon_sim_steps": horizon * action_repeat,
        "subgoal_success_count": int(np.sum(hits)),
        "subgoal_success_rate": round(float(np.mean(hits)), 4),
        "mean_init_cube_err_m": round(float(np.mean(c_init)), 5),
        "mean_final_cube_err_m": round(float(np.mean(c_err)), 5),
        "cube_err_reduction_pct": round((1.0 - float(np.mean(c_err)) / max(float(np.mean(c_init)), 1e-6)) * 100.0, 2),
        "mean_init_tcp_err_m": round(float(np.mean(t_init)), 5),
        "mean_final_tcp_err_m": round(float(np.mean(t_err)), 5),
        "tcp_err_reduction_pct": round((1.0 - float(np.mean(t_err)) / max(float(np.mean(t_init)), 1e-6)) * 100.0, 2),
        "mean_combined_err_m": round(float(np.mean(comb)), 5),
        "avg_plan_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_plan_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "peak_vram_mib": round(peak_mib, 1),
        "episodes": ep_rows,
    }


# REM-5: Complete symmetric 12-pair B2 comparison suite (original 9 pairs + 3 flow_n1 cross-encoder pairs)
B2_STAT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("cem__fork_jepa_v2", "cem__passive_jepa_v2"),
    ("cem__fork_jepa_v2", "cem__random_vit"),
    ("cem__passive_jepa_v2", "cem__random_vit"),
    ("flow_n1__fork_jepa_v2", "flow_n1__passive_jepa_v2"),
    ("flow_n1__fork_jepa_v2", "flow_n1__random_vit"),
    ("flow_n1__passive_jepa_v2", "flow_n1__random_vit"),
    ("flow_rerank16__fork_jepa_v2", "flow_n1__fork_jepa_v2"),
    ("flow_rerank16__passive_jepa_v2", "flow_n1__passive_jepa_v2"),
    ("flow_rerank16__random_vit", "flow_n1__random_vit"),
    ("flow_rerank16__fork_jepa_v2", "flow_rerank16__passive_jepa_v2"),
    ("flow_rerank16__fork_jepa_v2", "flow_rerank16__random_vit"),
    ("flow_rerank16__passive_jepa_v2", "flow_rerank16__random_vit"),
)


def compute_b2_paired_stats(
    b2_results: Dict[str, Any],
    test_seeds: List[int],
) -> Dict[str, Any]:
    """Pure CPU computation of all 12 symmetric B2 paired statistics (CEM, Flow N=1, Rerank-16)."""
    return {
        f"{a}__vs__{b}": paired_binary_and_continuous_stats(
            a, b,
            np.array([e["subgoal_success"] for e in b2_results[a]["episodes"]]),
            np.array([e["subgoal_success"] for e in b2_results[b]["episodes"]]),
            np.array([e["combined_err_m"] for e in b2_results[a]["episodes"]]),
            np.array([e["combined_err_m"] for e in b2_results[b]["episodes"]]),
            test_seeds,
        )
        for a, b in B2_STAT_PAIRS
    }


def recompute_b2_stats_offline(source_report_json: Path, out_stats_json: Path) -> Dict[str, Any]:
    """REM-5 pure-CPU offline recomputation reading an immutable exp_b_eval_report.json into a companion JSON."""
    src_sha = sha256_file(source_report_json)
    payload = json.loads(source_report_json.read_text(encoding="utf-8"))
    b2_results = payload["b2_horizon_matched_results"]
    first_key = B2_STAT_PAIRS[0][0]
    test_seeds = [int(e["seed"]) for e in b2_results[first_key]["episodes"]]
    stats_12 = compute_b2_paired_stats(b2_results, test_seeds)
    out_obj = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "mode": "offline_recompute_b2_stats_only",
        "source_report_path": str(source_report_json),
        "source_report_sha256": src_sha,
        "num_pairs": len(stats_12),
        "pair_names": list(stats_12.keys()),
        "n_episodes": len(test_seeds),
        "seed_range": [test_seeds[0], test_seeds[-1]],
        "b2_paired_stats": stats_12,
    }
    out_stats_json.parent.mkdir(parents=True, exist_ok=True)
    out_stats_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    return out_obj


def main() -> int:
    parser = argparse.ArgumentParser(description="Exp B: Equal-SNR Frozen Flow (ID+OOD) + Horizon-Matched World-Model Niche")
    parser.add_argument("--recompute-b2-stats-only", type=Path, default=None, help="Pure-CPU offline mode: recompute all 12 B2 paired stats from an existing exp_b_eval_report.json")
    parser.add_argument("--out-stats-json", type=Path, default=None, help="Companion output path for --recompute-b2-stats-only")
    parser.add_argument("--env-id", type=str, default="PushCube-v1")
    parser.add_argument("--demos-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_pushcube_demos_v2.h5"))
    parser.add_argument("--wm-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v2/exp_b_wm"))
    parser.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v2/exp_b_eval"))
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--action-repeat", type=int, default=2)
    parser.add_argument("--replan-every", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=6)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--rerank-n", type=int, default=16)
    parser.add_argument("--flow-epochs", type=int, default=180)
    parser.add_argument("--flow-batch-size", type=int, default=256)
    parser.add_argument("--flow-lr", type=float, default=6e-4)
    parser.add_argument("--latent-noise-std", type=float, default=0.08)
    parser.add_argument("--num-eval", type=int, default=48)
    parser.add_argument("--eval-seed-start", type=int, default=8000)
    parser.add_argument("--max-macro-steps", type=int, default=45)
    parser.add_argument("--hm-horizon", type=int, default=4)
    parser.add_argument("--cem-samples", type=int, default=256)
    parser.add_argument("--cem-iters", type=int, default=12)
    parser.add_argument("--cem-topk", type=int, default=32)
    parser.add_argument("--seed", type=int, default=8096)
    args = parser.parse_args()

    if args.recompute_b2_stats_only is not None:
        src = args.recompute_b2_stats_only
        dst = args.out_stats_json or (src.parent / "b2_paired_stats_complete.json")
        assert dst.resolve() != src.resolve(), "Refusing to overwrite immutable source report JSON!"
        out_obj = recompute_b2_stats_offline(src, dst)
        p_pr = out_obj["b2_paired_stats"]["flow_n1__passive_jepa_v2__vs__flow_n1__random_vit"]
        print(
            f"[exp_b:REM-5] Recomputed {out_obj['num_pairs']} B2 pairs -> {dst} "
            f"(source_sha={out_obj['source_report_sha256'][:12]}, "
            f"flow_n1 passive vs rand McNemar 2s p={p_pr['mcnemar_exact_p_2sided']:.6f})",
            flush=True,
        )
        return 0

    set_all_seeds(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scaler = ActionStandardScaler.from_dict(json.loads((args.wm_dir / "action_scaler.json").read_text(encoding="utf-8")))
    encoder_specs = [
        ("fork_jepa_v2", args.wm_dir / "fork_jepa_v2_pushcube.safetensors"),
        ("passive_jepa_v2", args.wm_dir / "passive_jepa_v2_pushcube.safetensors"),
        ("random_vit", args.wm_dir / "random_vit_v2_pushcube.safetensors"),
    ]

    loaded_encoders: Dict[str, nn.Module] = {}
    flow_policies: Dict[str, FlowInLatentPolicy] = {}
    flow_norms: Dict[str, Dict[str, torch.Tensor]] = {}
    flow_reports: Dict[str, Dict[str, Any]] = {}
    encoder_audit: Dict[str, Dict[str, Any]] = {}

    for enc_name, ckpt_path in encoder_specs:
        jepa, sha_before, file_sha = load_frozen_encoder(ckpt_path, args.img_size, args.patch_size, device)
        enc_data = encode_demo_dataset_with_frozen_jepa(jepa, args.demos_h5, args.chunk_size, device)
        flow_ckpt = args.out_dir / f"flow_eqsnr_{enc_name}.safetensors"
        pol, tr_info = train_flow_in_latent(
            data=enc_data,
            chunk_size=args.chunk_size,
            epochs=args.flow_epochs,
            batch_size=args.flow_batch_size,
            lr=args.flow_lr,
            latent_noise_std=args.latent_noise_std,
            seed=args.seed,
            device=device,
            ckpt_path=flow_ckpt,
        )
        sha_after = state_dict_checksum(jepa)
        assert sha_before == sha_after, f"CRITICAL: frozen encoder {enc_name} modified!"
        loaded_encoders[enc_name] = jepa
        flow_policies[enc_name] = pol
        flow_norms[enc_name] = {
            "q01": torch.from_numpy(enc_data["q01"]).to(device).view(1, args.chunk_size, 8),
            "q99": torch.from_numpy(enc_data["q99"]).to(device).view(1, args.chunk_size, 8),
            "q_mean": torch.from_numpy(enc_data["q_mean"]).to(device).unsqueeze(0),
            "q_std": torch.from_numpy(enc_data["q_std"]).to(device).unsqueeze(0),
            "zt_mean": torch.from_numpy(enc_data["zt_mean"]).to(device).unsqueeze(0),
            "zt_std": torch.from_numpy(enc_data["zt_std"]).to(device).unsqueeze(0),
            "zg_mean": torch.from_numpy(enc_data["zg_mean"]).to(device).unsqueeze(0),
            "zg_std": torch.from_numpy(enc_data["zg_std"]).to(device).unsqueeze(0),
        }
        flow_reports[enc_name] = tr_info
        encoder_audit[enc_name] = {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": file_sha,
            "state_dict_checksum_before": sha_before,
            "state_dict_checksum_after": sha_after,
            "frozen_weights_unchanged": True,
        }
        print(
            f"[exp_b] Equal-SNR Flow ({enc_name}): raw_zt_std={tr_info['raw_zt_mean_dim_std']:.4f} -> "
            f"post_std={tr_info['post_norm_zt_mean_dim_std']:.4f} (SNR={tr_info['effective_relative_noise_snr_zt']:.4f}) | "
            f"best_val_mse={tr_info['best_val_flow_mse']:.5f} best_val_ode_l1={tr_info['best_val_ode_l1']:.5f}",
            flush=True,
        )

    test_seeds = [args.eval_seed_start + i for i in range(args.num_eval)]
    adapter = ManiSkillForkAdapter(
        env_id=args.env_id,
        img_size=args.img_size,
        max_episode_steps=(args.max_macro_steps + 10) * args.action_repeat,
    )

    b1_id: Dict[str, Dict[str, Any]] = {}
    b1_ood: Dict[str, Dict[str, Any]] = {}
    b2_results: Dict[str, Dict[str, Any]] = {}

    try:
        # ---- B1: Equal-SNR Frozen Flow (ID & Visual OOD, n=48, seeds 8000..8047) ----
        for enc_name, _ in encoder_specs:
            res_id = evaluate_b1_flow_closed_loop(
                method_name=f"flow_eqsnr_{enc_name}_id",
                adapter=adapter,
                jepa=loaded_encoders[enc_name],
                flow_policy=flow_policies[enc_name],
                norm_tensors=flow_norms[enc_name],
                test_seeds=test_seeds,
                action_repeat=args.action_repeat,
                max_macro_steps=args.max_macro_steps,
                replan_every=args.replan_every,
                ode_steps=args.ode_steps,
                visual_ood=False,
                device=device,
            )
            b1_id[enc_name] = res_id
            print(
                f"[exp_b:B1-ID] {enc_name}: SR={res_id['success_count']}/{res_id['num_episodes']} "
                f"({res_id['success_rate']*100:.2f}%) dist={res_id['mean_final_dist_m']:.4f}m lat={res_id['avg_plan_latency_ms']:.2f}ms",
                flush=True,
            )

            res_ood = evaluate_b1_flow_closed_loop(
                method_name=f"flow_eqsnr_{enc_name}_ood",
                adapter=adapter,
                jepa=loaded_encoders[enc_name],
                flow_policy=flow_policies[enc_name],
                norm_tensors=flow_norms[enc_name],
                test_seeds=test_seeds,
                action_repeat=args.action_repeat,
                max_macro_steps=args.max_macro_steps,
                replan_every=args.replan_every,
                ode_steps=args.ode_steps,
                visual_ood=True,
                device=device,
            )
            b1_ood[enc_name] = res_ood
            print(
                f"[exp_b:B1-OOD] {enc_name}: SR={res_ood['success_count']}/{res_ood['num_episodes']} "
                f"({res_ood['success_rate']*100:.2f}%) dist={res_ood['mean_final_dist_m']:.4f}m",
                flush=True,
            )

        # ---- B2: Horizon-Matched Subgoal Planning & Symmetric Reranking (A3) ----
        print(
            f"[exp_b:B2] Building {len(test_seeds)} horizon-matched subgoal scenarios "
            f"(H={args.hm_horizon} macro = {args.hm_horizon * args.action_repeat} sim steps)...",
            flush=True,
        )
        scenarios = build_horizon_matched_subgoal_scenarios(
            adapter=adapter,
            test_seeds=test_seeds,
            action_repeat=args.action_repeat,
            horizon=args.hm_horizon,
            history_size=3,
        )
        mean_init_c = float(np.mean([s["init_cube_err_m"] for s in scenarios]))
        mean_init_t = float(np.mean([s["init_tcp_err_m"] for s in scenarios]))
        print(f"[exp_b:B2] Scenarios ready: mean_init_cube_err={mean_init_c:.4f}m mean_init_tcp_err={mean_init_t:.4f}m", flush=True)

        # Symmetric across ALL 3 encoders: CEM, Flow N=1, Flow + Best-of-16 Reranker
        for enc_name, _ in encoder_specs:
            for mode_tag, mode_key in [("cem", "hm_cem"), ("flow_n1", "hm_flow_n1"), ("flow_rerank16", "hm_flow_rerank16")]:
                m_key = f"{mode_tag}__{enc_name}"
                res = evaluate_b2_horizon_matched(
                    method_name=m_key,
                    mode=mode_key,
                    adapter=adapter,
                    jepa=loaded_encoders[enc_name],
                    flow_policy=None if mode_key == "hm_cem" else flow_policies[enc_name],
                    norm_tensors=None if mode_key == "hm_cem" else flow_norms[enc_name],
                    scaler=scaler,
                    scenarios=scenarios,
                    action_repeat=args.action_repeat,
                    horizon=args.hm_horizon,
                    replan_every=args.replan_every,
                    ode_steps=args.ode_steps,
                    rerank_n=args.rerank_n,
                    cem_samples=args.cem_samples,
                    cem_iters=args.cem_iters,
                    cem_topk=args.cem_topk,
                    device=device,
                )
                b2_results[m_key] = res
                print(
                    f"[exp_b:B2] {m_key:28s}: subgoal_SR={res['subgoal_success_count']:2d}/{res['num_episodes']} "
                    f"({res['subgoal_success_rate']*100:5.1f}%) | cube_err={res['mean_final_cube_err_m']:.4f}m "
                    f"({res['cube_err_reduction_pct']:+5.1f}%) | tcp_err={res['mean_final_tcp_err_m']:.4f}m "
                    f"({res['tcp_err_reduction_pct']:+5.1f}%) | lat={res['avg_plan_latency_ms']:.1f}ms",
                    flush=True,
                )
    finally:
        adapter.close()

    # Exact paired statistics for B1 (ID & OOD)
    b1_pairs = [
        ("fork_jepa_v2", "passive_jepa_v2"),
        ("fork_jepa_v2", "random_vit"),
        ("passive_jepa_v2", "random_vit"),
    ]
    b1_stats_id = {
        f"{a}__vs__{b}": paired_binary_and_continuous_stats(
            a, b,
            np.array([e["success"] for e in b1_id[a]["episodes"]]),
            np.array([e["success"] for e in b1_id[b]["episodes"]]),
            np.array([e["final_dist_m"] for e in b1_id[a]["episodes"]]),
            np.array([e["final_dist_m"] for e in b1_id[b]["episodes"]]),
            test_seeds,
        )
        for a, b in b1_pairs
    }
    b1_stats_ood = {
        f"{a}__vs__{b}": paired_binary_and_continuous_stats(
            a, b,
            np.array([e["success"] for e in b1_ood[a]["episodes"]]),
            np.array([e["success"] for e in b1_ood[b]["episodes"]]),
            np.array([e["final_dist_m"] for e in b1_ood[a]["episodes"]]),
            np.array([e["final_dist_m"] for e in b1_ood[b]["episodes"]]),
            test_seeds,
        )
        for a, b in b1_pairs
    }

    # Exact paired statistics for B2 (all 12 symmetric pairs: CEM, Flow N=1, Rerank-16 across all 3 encoders)
    b2_stats = compute_b2_paired_stats(b2_results, test_seeds)

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "env_id": args.env_id,
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": gpu_name,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "blind_eval_pool": {"seed_start": args.eval_seed_start, "num_eval": args.num_eval, "seeds": [test_seeds[0], test_seeds[-1]]},
        "goal_conditioning_disclosure": {
            "b1_closed_loop_flow": "oracle_teleported_contact_terminal_goal_image (clean reference goal image; live camera perturbed under Visual OOD)",
            "b2_horizon_matched_subgoal": f"reachable_expert_subgoal_image_at_offset_H={args.hm_horizon}_macro_steps (={args.hm_horizon*args.action_repeat} sim steps, aligned with upstream le-wm cube.yaml)",
        },
        "bugs_fixed": ["Bug5_horizon_matched_subgoal", "Bug8_symmetric_fork_passive_random_eval", "Bug9_equal_snr_latent_zscore_before_noise"],
        "frozen_encoders": encoder_audit,
        "equal_snr_flow_training": flow_reports,
        "b1_equal_snr_flow_id": b1_id,
        "b1_equal_snr_flow_ood": b1_ood,
        "b1_paired_stats_id": b1_stats_id,
        "b1_paired_stats_ood": b1_stats_ood,
        "b2_horizon_matched_results": b2_results,
        "b2_paired_stats": b2_stats,
    }
    out_json = args.out_dir / "exp_b_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[exp_b] Saved {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
