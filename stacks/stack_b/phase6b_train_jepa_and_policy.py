#!/usr/bin/env python3
"""Phase 6B Step 6B-1: Train Frozen DINOv2-Small + 9-Bug K=4 JEPA-v6 World Model + REM-P4-3 Same-Init Equal-SNR Policies.

Strictly enforces every Phase 6B scientific contract:
  1. Frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`): hard-asserted bit-identical before & after training.
  2. 100% clean unaugmented training frames (`training_frames_ood_augmented=False`, `training_frames_occluded=False`).
  3. Zero blind-seed overlap (`3000..3119` strictly disjoint from `8000..8023`).
  4. Full 9-Bug `K=4` multi-step action-conditioned JEPA-v6 (`SpatialAttentionProjector`, stop-grad `fork_diff_loss`
     + cosine, equal-batch `SIGReg`, train-only `ActionStandardScaler`, teacher-forcing-free `K=4` BPTT, `idm_aux_loss`).
  5. Stage 1 zero-shot evaluation across `clean_id`, `visual_ood`, `partial_occlusion` (fork branch match,
     `K=1..4` rollout MSE, latent health, Clean-trained / 3-domain-tested 3D relative target Ridge probe `R^2`).
  6. Strict `REM-P4-3` identical initial weights (`assert init_sha_raw == init_sha_jepa`) & Equal-SNR (`std=1.0`,
     `SNR=0.08`) Rectified Flow navigation+reach policies for Arm 1 (`g1_dinov2_raw`) & Arm 2 (`g1_dinov2_jepa_v6`).
  7. Arm 3 `LatentSurpriseMonitor` calibrated strictly on clean training trajectory 1-step residuals (zero blind leakage).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, TensorDataset

from phase6b_dinov2_jepa_v6 import (
    ACTION_DIM,
    DEFAULT_DINOV2_DIR,
    EMBED_DIM,
    EVAL_DOMAINS,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ROLLOUT_K,
    ActionStandardScaler,
    G1Dinov2JEPAv6,
    G1NavReachFlowPolicy,
    LatentSurpriseMonitor,
    SIGReg,
    apply_domain_perturbation,
    assert_no_blind_seed_leakage,
    compute_fork_diff_loss,
    compute_latent_health,
    module_state_checksum,
    norm_q01_q99,
    ridge_probe_r2,
    set_all_seeds,
    sha256_file,
)
from phase6b_g1_env import DEFAULT_PHASE6B_DIR

POLICY_INIT_SEED = 6062026
EQUAL_SNR_SIGMA = 0.08
CHUNK_SIZE = 4


@torch.no_grad()
def extract_tokens_batched(backbone: Any, rgb_arr: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    """Extract frozen DINOv2-Small `(N, 257, 384)` tokens in fp16 on GPU 1."""
    orig_shape = rgb_arr.shape[:-3]
    flat = rgb_arr.reshape(-1, *rgb_arr.shape[-3:])
    out_chunks = []
    for i in range(0, len(flat), batch_size):
        bt = torch.from_numpy(flat[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks = backbone.extract_tokens(bt)
        out_chunks.append(toks.to(torch.float16).cpu().numpy())
    stacked = np.concatenate(out_chunks, axis=0)
    return stacked.reshape(*orig_shape, stacked.shape[-2], stacked.shape[-1])


def apply_domain_batch(rgb_arr: np.ndarray, domain: str, ep_seeds: np.ndarray) -> np.ndarray:
    if domain == "clean_id":
        return rgb_arr
    out = np.empty_like(rgb_arr)
    if rgb_arr.ndim == 4:
        for i in range(len(rgb_arr)):
            out[i] = apply_domain_perturbation(rgb_arr[i], domain=domain, ep_seed=int(ep_seeds[i]), step_idx=i)
    elif rgb_arr.ndim == 5:
        for i in range(len(rgb_arr)):
            for t in range(rgb_arr.shape[1]):
                out[i, t] = apply_domain_perturbation(rgb_arr[i, t], domain=domain, ep_seed=int(ep_seeds[i]), step_idx=t)
    else:
        raise ValueError(f"Unsupported rgb_arr shape {rgb_arr.shape}")
    return out


def build_demo_windows(
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_indices: Sequence[int],
    h_len: int = HISTORY_SIZE,
    k_len: int = ROLLOUT_K,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(frame_idx_windows (M, H+K), act_idx_windows (M, H+K-1))` strictly inside each episode."""
    win_len = h_len + k_len
    f_wins, a_wins = [], []
    for ep in ep_indices:
        s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
        if L < win_len:
            continue
        for t in range(0, L - win_len + 1, 2):
            f_wins.append(np.arange(s0 + t, s0 + t + win_len, dtype=np.int32))
            a_wins.append(np.arange(s0 + t, s0 + t + win_len - 1, dtype=np.int32))
    return np.asarray(f_wins, dtype=np.int32), np.asarray(a_wins, dtype=np.int32)


def train_jepa_v6_stage1(
    model: G1Dinov2JEPAv6,
    demo_tokens_fp16: np.ndarray,
    demo_actions_norm: np.ndarray,
    tr_f_wins: np.ndarray,
    tr_a_wins: np.ndarray,
    fork_ctx_tok: np.ndarray,
    fork_a_tok: np.ndarray,
    fork_b_tok: np.ndarray,
    fork_ctx_act_norm: np.ndarray,
    fork_a_act_norm: np.ndarray,
    fork_b_act_norm: np.ndarray,
    tr_fork_idx: np.ndarray,
    device: torch.device,
    epochs: int = 55,
    batch_size: int = 64,
    fork_batch_size: int = 32,
) -> Dict[str, Any]:
    """Train 9-Bug K=4 Multi-Step Action-Conditioned JEPA-v6 World Model on pre-extracted frozen DINOv2 tokens."""
    bb_sha_before = module_state_checksum(model.backbone)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    params = model.trainable_wm_parameters()
    opt = torch.optim.AdamW(params, lr=3.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    n_demo_w = len(tr_f_wins)
    n_fork_tr = len(tr_fork_idx)
    rng = np.random.default_rng(6061)
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        model.backbone.eval()
        perm_d = rng.permutation(n_demo_w)
        perm_f = tr_fork_idx[rng.permutation(n_fork_tr)]

        loss_tot_l, loss_k4_l, loss_fdiff_l, loss_sig_l, loss_idm_l = [], [], [], [], []
        n_steps = max(1, n_demo_w // batch_size)
        for step in range(n_steps):
            d_ids = perm_d[step * batch_size : (step + 1) * batch_size]
            f_start = (step * fork_batch_size) % max(1, n_fork_tr - fork_batch_size)
            f_ids = perm_f[f_start : f_start + fork_batch_size]

            # 1. Demo K=4 teacher-forcing-free multi-step BPTT rollout (Bug #4)
            fw = tr_f_wins[d_ids]  # (B, H+K)
            aw = tr_a_wins[d_ids]  # (B, H+K-1)
            tok_win = torch.from_numpy(demo_tokens_fp16[fw]).to(device, dtype=torch.float32)  # (B, H+K, 257, 384)
            act_win = torch.from_numpy(demo_actions_norm[aw]).to(device, dtype=torch.float32)  # (B, H+K-1, 4)

            z_win = model.encode_from_tokens(tok_win)  # (B, H+K, 192)
            z_ctx = z_win[:, :HISTORY_SIZE, :]
            z_tgt = z_win[:, HISTORY_SIZE:, :]  # (B, K, 192)
            z_pred_k = model.rollout_k_steps(z_ctx, act_win)  # (B, K, 192)
            loss_k4 = F.mse_loss(z_pred_k, z_tgt.detach())

            # Demo SIGReg isotropic regularization (Bug #2)
            loss_sig_demo = sigreg(z_win.transpose(0, 1))

            # Demo IDM aux loss on step H-1 -> H (Bug #6)
            idm_pred_d = model.idm_head(torch.cat([z_win[:, HISTORY_SIZE - 1], z_win[:, HISTORY_SIZE]], dim=-1))
            loss_idm_d = F.mse_loss(idm_pred_d, act_win[:, HISTORY_SIZE - 1])

            # 2. Counterfactual fork branches A vs B (Bugs #1, #2, #6, #7)
            ft_ctx = torch.from_numpy(fork_ctx_tok[f_ids]).to(device, dtype=torch.float32)
            ft_a = torch.from_numpy(fork_a_tok[f_ids]).to(device, dtype=torch.float32)
            ft_b = torch.from_numpy(fork_b_tok[f_ids]).to(device, dtype=torch.float32)
            fa_ctx = torch.from_numpy(fork_ctx_act_norm[f_ids]).to(device, dtype=torch.float32)
            fa_a = torch.from_numpy(fork_a_act_norm[f_ids]).to(device, dtype=torch.float32)
            fa_b = torch.from_numpy(fork_b_act_norm[f_ids]).to(device, dtype=torch.float32)

            zf_ctx = model.encode_from_tokens(ft_ctx)  # (Bf, H, 192)
            zf_a = model.encode_from_tokens(ft_a)      # (Bf, K, 192)
            zf_b = model.encode_from_tokens(ft_b)      # (Bf, K, 192)

            act_seq_a = torch.cat([fa_ctx, fa_a], dim=1)  # (Bf, H-1+K, 4)
            act_seq_b = torch.cat([fa_ctx, fa_b], dim=1)

            pred_a = model.rollout_k_steps(zf_ctx, act_seq_a)  # (Bf, K, 192)
            pred_b = model.rollout_k_steps(zf_ctx, act_seq_b)

            # Bug #1: Stop-grad counterfactual difference + directional cosine alignment
            loss_fdiff = compute_fork_diff_loss(pred_a, pred_b, zf_a, zf_b)
            # Bug #7: Focused fork rollout accuracy
            loss_f_aux = 0.5 * (F.mse_loss(pred_a, zf_a.detach()) + F.mse_loss(pred_b, zf_b.detach()))
            # Bug #2: Equal-batch SIGReg over [1, 2*Bf, 192] fork endpoints
            zf_cat = torch.cat([zf_a[:, -1], zf_b[:, -1]], dim=0).unsqueeze(0)
            loss_sig_fork = sigreg(zf_cat)
            # Bug #6: Fork IDM aux loss on first diverged step
            idm_a = model.idm_head(torch.cat([zf_ctx[:, -1], zf_a[:, 0]], dim=-1))
            idm_b = model.idm_head(torch.cat([zf_ctx[:, -1], zf_b[:, 0]], dim=-1))
            loss_idm_f = 0.5 * (F.mse_loss(idm_a, fa_a[:, 0]) + F.mse_loss(idm_b, fa_b[:, 0]))

            loss = (
                1.0 * loss_k4
                + 0.65 * loss_f_aux
                + 0.90 * loss_fdiff
                + 0.02 * (loss_sig_demo + loss_sig_fork)
                + 0.25 * (loss_idm_d + loss_idm_f)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()

            loss_tot_l.append(float(loss.item()))
            loss_k4_l.append(float(loss_k4.item()))
            loss_fdiff_l.append(float(loss_fdiff.item()))
            loss_sig_l.append(float((loss_sig_demo + loss_sig_fork).item()))
            loss_idm_l.append(float((loss_idm_d + loss_idm_f).item()))

        sched.step()
        rec = {
            "epoch": ep,
            "loss_total": round(float(np.mean(loss_tot_l)), 5),
            "loss_k4": round(float(np.mean(loss_k4_l)), 5),
            "loss_fork_diff": round(float(np.mean(loss_fdiff_l)), 5),
            "loss_sigreg": round(float(np.mean(loss_sig_l)), 5),
            "loss_idm": round(float(np.mean(loss_idm_l)), 5),
        }
        history.append(rec)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[stage1_jepa_v6] ep {ep:2d}/{epochs} | tot={rec['loss_total']:.4f} | k4={rec['loss_k4']:.4f} "
                f"| fdiff={rec['loss_fork_diff']:.4f} | sig={rec['loss_sigreg']:.4f} | idm={rec['loss_idm']:.4f}",
                flush=True,
            )

    bb_sha_after = module_state_checksum(model.backbone)
    assert bb_sha_before == bb_sha_after, "CRITICAL: Frozen DINOv2-Small backbone weights mutated during Stage 1!"
    return {
        "epochs": epochs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "backbone_checksum_verified": bb_sha_after,
        "history": history,
    }


@torch.no_grad()
def evaluate_stage1_domains(
    jepa_model: G1Dinov2JEPAv6,
    raw_model: G1Dinov2JEPAv6,
    demo_rgb: np.ndarray,
    demo_rel_goal: np.ndarray,
    demo_ep_starts: np.ndarray,
    demo_ep_lengths: np.ndarray,
    demo_ep_seeds: np.ndarray,
    tr_ep_ids: Sequence[int],
    va_ep_ids: Sequence[int],
    forks_npz: Dict[str, np.ndarray],
    va_fork_idx: np.ndarray,
    act_scaler: ActionStandardScaler,
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-shot Stage 1 evaluation across Clean ID, Visual OOD, Partial Occlusion (fork match, K=1..4 MSE, 3D probe R^2)."""
    jepa_model.eval()
    raw_model.eval()

    # Collect clean train indices for fitting Ridge 3D relative target probe strictly on Clean training demos
    tr_frame_ids = np.concatenate([np.arange(demo_ep_starts[e], demo_ep_starts[e] + demo_ep_lengths[e]) for e in tr_ep_ids])
    va_frame_ids = np.concatenate([np.arange(demo_ep_starts[e], demo_ep_starts[e] + demo_ep_lengths[e]) for e in va_ep_ids])
    va_frame_seeds = np.concatenate([np.full(demo_ep_lengths[e], demo_ep_seeds[e], dtype=np.int32) for e in va_ep_ids])

    def encode_arr(model: G1Dinov2JEPAv6, rgb_arr: np.ndarray) -> np.ndarray:
        zs = []
        for i in range(0, len(rgb_arr), 64):
            bt = torch.from_numpy(rgb_arr[i : i + 64]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zs.append(model.encode_pixels(bt).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    z_tr_jepa = encode_arr(jepa_model, demo_rgb[tr_frame_ids])
    z_tr_raw = encode_arr(raw_model, demo_rgb[tr_frame_ids])
    y_tr = demo_rel_goal[tr_frame_ids]
    y_va = demo_rel_goal[va_frame_ids]

    z_va_clean_jepa = None
    z_va_clean_raw = None
    out: Dict[str, Any] = {"by_domain": {}}

    vf_ctx_raw = forks_npz["ctx_rgb"][va_fork_idx]
    vf_a_raw = forks_npz["a_rgb"][va_fork_idx]
    vf_b_raw = forks_npz["b_rgb"][va_fork_idx]
    vf_seeds = forks_npz["ep_seeds"][va_fork_idx]
    fa_ctx_n = act_scaler.transform(forks_npz["ctx_act"][va_fork_idx])
    fa_a_n = act_scaler.transform(forks_npz["a_act"][va_fork_idx])
    fa_b_n = act_scaler.transform(forks_npz["b_act"][va_fork_idx])
    act_seq_a = torch.from_numpy(np.concatenate([fa_ctx_n, fa_a_n], axis=1)).to(device)
    act_seq_b = torch.from_numpy(np.concatenate([fa_ctx_n, fa_b_n], axis=1)).to(device)

    for dom in EVAL_DOMAINS:
        va_rgb_dom = apply_domain_batch(demo_rgb[va_frame_ids], dom, va_frame_seeds)
        z_va_jepa = encode_arr(jepa_model, va_rgb_dom)
        z_va_raw = encode_arr(raw_model, va_rgb_dom)

        if dom == "clean_id":
            z_va_clean_jepa = z_va_jepa.copy()
            z_va_clean_raw = z_va_raw.copy()

        # 3D Relative Target Ridge Probe R^2 ([dx_b, dy_b, dist_xy])
        probe_jepa = ridge_probe_r2(z_tr_jepa, y_tr, z_va_jepa, y_va, alpha=10.0)
        probe_raw = ridge_probe_r2(z_tr_raw, y_tr, z_va_raw, y_va, alpha=10.0)

        # Latent stability cosine vs Clean ID
        cos_jepa = float(
            np.mean(
                np.sum(z_va_clean_jepa * z_va_jepa, axis=-1)
                / np.maximum(np.linalg.norm(z_va_clean_jepa, axis=-1) * np.linalg.norm(z_va_jepa, axis=-1), 1e-8)
            )
        )
        cos_raw = float(
            np.mean(
                np.sum(z_va_clean_raw * z_va_raw, axis=-1)
                / np.maximum(np.linalg.norm(z_va_clean_raw, axis=-1) * np.linalg.norm(z_va_raw, axis=-1), 1e-8)
            )
        )

        # Counterfactual fork branch match + K=1..4 rollout MSE for JEPA-v6
        ctx_dom = apply_domain_batch(vf_ctx_raw, dom, vf_seeds)
        a_dom = apply_domain_batch(vf_a_raw, dom, vf_seeds)
        b_dom = apply_domain_batch(vf_b_raw, dom, vf_seeds)

        zf_ctx = torch.from_numpy(encode_arr(jepa_model, ctx_dom.reshape(-1, 224, 224, 3))).to(device).view(len(va_fork_idx), HISTORY_SIZE, EMBED_DIM)
        zf_a = torch.from_numpy(encode_arr(jepa_model, a_dom.reshape(-1, 224, 224, 3))).to(device).view(len(va_fork_idx), ROLLOUT_K, EMBED_DIM)
        zf_b = torch.from_numpy(encode_arr(jepa_model, b_dom.reshape(-1, 224, 224, 3))).to(device).view(len(va_fork_idx), ROLLOUT_K, EMBED_DIM)

        pa = jepa_model.rollout_k_steps(zf_ctx, act_seq_a)
        pb = jepa_model.rollout_k_steps(zf_ctx, act_seq_b)
        d_aa = ((pa - zf_a) ** 2).mean(dim=(1, 2))
        d_ab = ((pa - zf_b) ** 2).mean(dim=(1, 2))
        d_bb = ((pb - zf_b) ** 2).mean(dim=(1, 2))
        d_ba = ((pb - zf_a) ** 2).mean(dim=(1, 2))
        match_both = ((d_aa < d_ab) & (d_bb < d_ba)).float().mean().item()
        match_pair = ((d_aa + d_bb) < (d_ab + d_ba)).float().mean().item()
        k_mses = [round(float(0.5 * (F.mse_loss(pa[:, k], zf_a[:, k]) + F.mse_loss(pb[:, k], zf_b[:, k])).item()), 5) for k in range(ROLLOUT_K)]

        out["by_domain"][dom] = {
            "jepa_v6": {
                "fork_branch_match_pair_acc": round(float(match_pair), 4),
                "fork_branch_match_strict_both_acc": round(float(match_both), 4),
                "rollout_k1_to_k4_mse": k_mses,
                "probe_rel_goal_3d": probe_jepa,
                "latent_health": compute_latent_health(z_va_jepa),
                "cosine_vs_clean": round(cos_jepa, 4),
            },
            "dinov2_raw": {
                "probe_rel_goal_3d": probe_raw,
                "latent_health": compute_latent_health(z_va_raw),
                "cosine_vs_clean": round(cos_raw, 4),
            },
        }
        print(
            f"[stage1_eval] {dom:17s} | JEPA-v6 fork_pair={match_pair*100:5.1f}% strict={match_both*100:5.1f}% "
            f"| 3D_probe_R2: JEPA={probe_jepa['mean_r2']:.4f} vs Raw={probe_raw['mean_r2']:.4f} "
            f"| cos_clean: JEPA={cos_jepa:.4f} vs Raw={cos_raw:.4f}",
            flush=True,
        )
    return out


@torch.no_grad()
def calibrate_latent_surprise_on_train(
    jepa_model: G1Dinov2JEPAv6,
    demo_tokens_fp16: np.ndarray,
    demo_actions_norm: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    tr_ep_ids: Sequence[int],
    va_ep_ids: Sequence[int],
    device: torch.device,
) -> Tuple[LatentSurpriseMonitor, Dict[str, Any]]:
    """Calibrate Arm 3 JEPA 1-step prediction residual strictly on clean training trajectories (ZERO blind leakage!)."""
    jepa_model.eval()
    zs_all = []
    for i in range(0, len(demo_tokens_fp16), 128):
        tok = torch.from_numpy(demo_tokens_fp16[i : i + 128]).to(device, dtype=torch.float32)
        zs_all.append(jepa_model.encode_from_tokens(tok).cpu().numpy())
    z_all = np.concatenate(zs_all, axis=0)

    def collect_ep_residuals(ep_ids: Sequence[int]) -> List[np.ndarray]:
        per_ep = []
        for ep in ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            if L <= HISTORY_SIZE:
                continue
            z_ctx_l, a_ctx_l, z_nxt_l = [], [], []
            for t in range(HISTORY_SIZE - 1, L - 1):
                z_ctx_l.append(z_all[s0 + t - HISTORY_SIZE + 1 : s0 + t + 1])
                a_ctx_l.append(demo_actions_norm[s0 + t - HISTORY_SIZE + 1 : s0 + t + 1])
                z_nxt_l.append(z_all[s0 + t + 1])
            zt = torch.from_numpy(np.stack(z_ctx_l)).to(device, dtype=torch.float32)
            at = torch.from_numpy(np.stack(a_ctx_l)).to(device, dtype=torch.float32)
            zn = torch.from_numpy(np.stack(z_nxt_l)).to(device, dtype=torch.float32)
            pred = jepa_model.predict_next(zt, at)[:, -1, :]
            res = torch.linalg.norm(pred - zn, dim=-1).cpu().numpy()
            per_ep.append(res)
        return per_ep

    tr_res_eps = collect_ep_residuals(tr_ep_ids)
    va_res_eps = collect_ep_residuals(va_ep_ids)
    tr_flat = np.concatenate(tr_res_eps, axis=0)
    monitor = LatentSurpriseMonitor.calibrate_from_train_residuals(tr_flat)

    # Check false alarm rate on clean held-out val episodes
    va_alarms = 0
    for ep_res in va_res_eps:
        monitor.reset()
        hit = False
        for r in ep_res:
            trig, _ = monitor.update(float(r))
            if trig:
                hit = True
                break
        va_alarms += int(hit)
    monitor.reset()

    cal_info = {
        **monitor.to_dict(),
        "train_num_transitions": int(tr_flat.size),
        "val_clean_episodes": len(va_res_eps),
        "val_clean_false_alarms": va_alarms,
        "val_clean_fpr": round(va_alarms / max(len(va_res_eps), 1), 4),
    }
    print(
        f"[surprise_cal] Train-only calibrated | mean={cal_info['train_mean']:.3f}, q995={cal_info['train_q995']:.3f} "
        f"| thr_soft={cal_info['threshold_soft']:.3f} (x2), thr_hard={cal_info['threshold_hard']:.3f} "
        f"| Clean val FPR={va_alarms}/{len(va_res_eps)} ({cal_info['val_clean_fpr']*100:.1f}%)",
        flush=True,
    )
    return monitor, cal_info


def train_equal_snr_flow_policy(
    arm_name: str,
    enc_model: G1Dinov2JEPAv6,
    demo_tokens_fp16: np.ndarray,
    demo_prop: np.ndarray,
    demo_act: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    tr_ep_ids: Sequence[int],
    va_ep_ids: Sequence[int],
    out_dir: Path,
    device: torch.device,
    epochs: int = 85,
    batch_size: int = 128,
) -> Tuple[Dict[str, Any], str]:
    """Train Equal-SNR Rectified Flow policy with strict REM-P4-3 identical initial weights & frozen encoder."""
    enc_sha_before = module_state_checksum(enc_model)
    enc_model.eval()
    with torch.no_grad():
        zs = []
        for i in range(0, len(demo_tokens_fp16), 128):
            tok = torch.from_numpy(demo_tokens_fp16[i : i + 128]).to(device, dtype=torch.float32)
            zs.append(enc_model.encode_from_tokens(tok).cpu().numpy())
        z_frames = np.concatenate(zs, axis=0)

    def build_split(ep_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zps, zcs, props, chs = [], [], [], []
        for ep in ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(L):
                idx = s0 + t
                prev = s0 + max(0, t - 1)
                ch = np.empty((CHUNK_SIZE, ACTION_DIM), dtype=np.float32)
                for k in range(CHUNK_SIZE):
                    ch[k] = demo_act[s0 + min(L - 1, t + k)]
                zps.append(z_frames[prev])
                zcs.append(z_frames[idx])
                props.append(demo_prop[idx])
                chs.append(ch)
        return (
            np.asarray(zps, dtype=np.float32),
            np.asarray(zcs, dtype=np.float32),
            np.asarray(props, dtype=np.float32),
            np.asarray(chs, dtype=np.float32),
        )

    tr_zp, tr_zc, tr_pr, tr_ch = build_split(tr_ep_ids)
    va_zp, va_zc, va_pr, va_ch = build_split(va_ep_ids)

    # Equal-SNR standardization (train split only!)
    z_mean = tr_zc.mean(axis=0).astype(np.float32)
    z_std_raw = tr_zc.std(axis=0).astype(np.float32)
    z_std = np.where(z_std_raw < 1e-4, 1.0, z_std_raw).astype(np.float32)
    post_std = float(np.mean(((tr_zc - z_mean) / z_std).std(axis=0)))
    assert abs(post_std - 1.0) < 1e-3, f"Equal-SNR post_norm_std={post_std} != 1.0"

    p_mean = tr_pr.mean(axis=0).astype(np.float32)
    p_std_raw = tr_pr.std(axis=0).astype(np.float32)
    p_std = np.where(p_std_raw < 1e-4, 1.0, p_std_raw).astype(np.float32)

    flat_tr = tr_ch.reshape(len(tr_ch), -1)
    q01 = np.percentile(flat_tr, 1, axis=0).astype(np.float32)
    q99 = np.percentile(flat_tr, 99, axis=0).astype(np.float32)
    span = q99 - q01
    q01 = np.where(span < 1e-4, -1.0, q01).astype(np.float32)
    q99 = np.where(span < 1e-4, 1.0, q99).astype(np.float32)

    tr_zp_s = (tr_zp - z_mean) / z_std
    tr_zc_s = (tr_zc - z_mean) / z_std
    tr_pr_s = (tr_pr - p_mean) / p_std
    tr_ch_n = norm_q01_q99(flat_tr, q01, q99)

    va_zp_s = (va_zp - z_mean) / z_std
    va_zc_s = (va_zc - z_mean) / z_std
    va_pr_s = (va_pr - p_mean) / p_std
    va_ch_n = norm_q01_q99(va_ch.reshape(len(va_ch), -1), q01, q99)

    # STRICT REM-P4-3 SAME-INIT ALIGNMENT RIGHT BEFORE INSTANTIATION!
    set_all_seeds(POLICY_INIT_SEED)
    policy = G1NavReachFlowPolicy(
        embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=CHUNK_SIZE, action_dim=ACTION_DIM
    ).to(device)
    init_sha = module_state_checksum(policy)

    opt = torch.optim.AdamW(policy.parameters(), lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    ds_tr = TensorDataset(
        torch.from_numpy(tr_zp_s), torch.from_numpy(tr_zc_s), torch.from_numpy(tr_pr_s), torch.from_numpy(tr_ch_n)
    )
    gen = torch.Generator().manual_seed(POLICY_INIT_SEED + 1)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

    t_va_zp = torch.from_numpy(va_zp_s).to(device)
    t_va_zc = torch.from_numpy(va_zc_s).to(device)
    t_va_pr = torch.from_numpy(va_pr_s).to(device)
    t_va_x1 = torch.from_numpy(va_ch_n).to(device)

    best_val = 1e9
    best_sd = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        policy.train()
        tr_losses = []
        for zp, zc, pr, x1 in dl_tr:
            zp, zc, pr, x1 = zp.to(device), zc.to(device), pr.to(device), x1.to(device)
            # Matched Equal-SNR latent noise (SNR = 0.0800)
            zp_n = zp + torch.randn_like(zp) * EQUAL_SNR_SIGMA
            zc_n = zc + torch.randn_like(zc) * EQUAL_SNR_SIGMA
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.size(0), device=device)
            xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
            v_tgt = x1 - x0
            v_pred = policy(xt, t, zp_n, zc_n, pr)
            loss = F.mse_loss(v_pred, v_tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.5)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        policy.eval()
        with torch.no_grad():
            torch.manual_seed(999)
            x0_v = torch.randn_like(t_va_x1)
            t_v = torch.full((t_va_x1.size(0),), 0.5, device=device)
            xt_v = 0.5 * x0_v + 0.5 * t_va_x1
            val_loss = float(F.mse_loss(policy(xt_v, t_v, t_va_zp, t_va_zc, t_va_pr), t_va_x1 - x0_v).item())
        if val_loss < best_val:
            best_val = val_loss
            best_sd = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f"[flow_{arm_name}] ep {ep:2d}/{epochs} | tr_loss={np.mean(tr_losses):.5f} | val_loss={val_loss:.5f} (best={best_val:.5f})", flush=True)

    assert best_sd is not None
    enc_sha_after = module_state_checksum(enc_model)
    assert enc_sha_before == enc_sha_after, f"CRITICAL: Encoder mutated during {arm_name} policy training!"

    ckpt_path = out_dir / f"flow_policy_{arm_name}.safetensors"
    safetensors_save(best_sd, str(ckpt_path))
    stats_path = out_dir / f"flow_stats_{arm_name}.json"
    stats_payload = {
        "arm_name": arm_name,
        "chunk_size": CHUNK_SIZE,
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "embed_dim": EMBED_DIM,
        "equal_snr_sigma": EQUAL_SNR_SIGMA,
        "post_norm_std": round(post_std, 6),
        "raw_z_mean_dim_std": round(float(np.mean(z_std_raw)), 6),
        "init_checksum": init_sha,
        "z_mean": z_mean.tolist(),
        "z_std": z_std.tolist(),
        "p_mean": p_mean.tolist(),
        "p_std": p_std.tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "best_val_flow_mse": round(best_val, 6),
        "ckpt_sha256": sha256_file(ckpt_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    return stats_payload, init_sha


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Phase 6B JEPA-v6 + Equal-SNR Policies on GPU 1")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE6B_DIR))
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=85)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    demos_npz = dict(np.load(run_dir / "g1_phase6b_demos_p6_224.npz"))
    forks_npz = dict(np.load(run_dir / "g1_phase6b_forks_p6_224.npz"))

    assert_no_blind_seed_leakage(demos_npz["ep_seeds"], enforce_train_range=True)
    assert_no_blind_seed_leakage(forks_npz["ep_seeds"], enforce_train_range=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[phase6b_train] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    set_all_seeds(6060)
    jepa_model = G1Dinov2JEPAv6(raw_control=False, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    raw_model = G1Dinov2JEPAv6(raw_control=True, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    assert jepa_model.backbone.weights_sha256 == raw_model.backbone.weights_sha256

    # Strided 88% train / 12% val episode split evenly across 3000..3119 (ensures ~60+ held-out validation forks!)
    num_eps = len(demos_npz["ep_starts"])
    va_ep_ids = [e for e in range(num_eps) if (e % 8) == 7]
    tr_ep_ids = [e for e in range(num_eps) if (e % 8) != 7]

    tr_ep_seed_set = set(int(demos_npz["ep_seeds"][e]) for e in tr_ep_ids)
    fork_seeds = forks_npz["ep_seeds"]
    tr_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if int(s) in tr_ep_seed_set], dtype=np.int32)
    va_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if int(s) not in tr_ep_seed_set], dtype=np.int32)
    print(
        f"[phase6b_train] Split: demos tr={len(tr_ep_ids)} va={len(va_ep_ids)} | forks tr={len(tr_fork_idx)} va={len(va_fork_idx)}",
        flush=True,
    )

    # Fit ActionStandardScaler strictly on clean training demos (Bug #3)
    tr_act_slices = np.concatenate(
        [demos_npz["actions"][demos_npz["ep_starts"][e] : demos_npz["ep_starts"][e] + demos_npz["ep_lengths"][e]] for e in tr_ep_ids],
        axis=0,
    )
    act_scaler = ActionStandardScaler().fit(tr_act_slices)
    demo_act_norm = act_scaler.transform(demos_npz["actions"])
    fork_ctx_act_norm = act_scaler.transform(forks_npz["ctx_act"])
    fork_a_act_norm = act_scaler.transform(forks_npz["a_act"])
    fork_b_act_norm = act_scaler.transform(forks_npz["b_act"])

    # Pre-extract frozen DINOv2-Small spatial tokens once (100% clean unaugmented frames!)
    t_tok0 = time.perf_counter()
    demo_tokens_fp16 = extract_tokens_batched(jepa_model.backbone, demos_npz["rgb"], device=device)
    fork_ctx_tok = extract_tokens_batched(jepa_model.backbone, forks_npz["ctx_rgb"], device=device)
    fork_a_tok = extract_tokens_batched(jepa_model.backbone, forks_npz["a_rgb"], device=device)
    fork_b_tok = extract_tokens_batched(jepa_model.backbone, forks_npz["b_rgb"], device=device)
    print(f"[phase6b_train] Pre-extracted frozen DINOv2-Small tokens in {time.perf_counter()-t_tok0:.1f}s", flush=True)

    tr_f_wins, tr_a_wins = build_demo_windows(demos_npz["ep_starts"], demos_npz["ep_lengths"], tr_ep_ids)
    print(f"[phase6b_train] Demo K=4 training windows: {len(tr_f_wins)}", flush=True)

    # 1. Train Stage 1 9-Bug K=4 JEPA-v6 World Model
    s1_train = train_jepa_v6_stage1(
        jepa_model,
        demo_tokens_fp16,
        demo_act_norm,
        tr_f_wins,
        tr_a_wins,
        fork_ctx_tok,
        fork_a_tok,
        fork_b_tok,
        fork_ctx_act_norm,
        fork_a_act_norm,
        fork_b_act_norm,
        tr_fork_idx,
        device=device,
        epochs=args.wm_epochs,
    )

    # Save JEPA-v6 trainable weights (excluding frozen DINOv2 backbone to keep artifact crisp & lean)
    wm_sd = {k: v.detach().cpu().contiguous() for k, v in jepa_model.state_dict().items() if not k.startswith("backbone.")}
    wm_path = run_dir / "g1_dinov2_jepa_v6_wm.safetensors"
    safetensors_save(wm_sd, str(wm_path))
    wm_sha = sha256_file(wm_path)

    # 2. Stage 1 Zero-Shot 3-Domain Evaluation
    s1_eval = evaluate_stage1_domains(
        jepa_model,
        raw_model,
        demos_npz["rgb"],
        demos_npz["rel_goal_body_3d"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        demos_npz["ep_seeds"],
        tr_ep_ids,
        va_ep_ids,
        forks_npz,
        va_fork_idx,
        act_scaler,
        device=device,
    )

    # 3. Calibrate Arm 3 Latent-Surprise strictly on clean training trajectories
    _, surprise_cal = calibrate_latent_surprise_on_train(
        jepa_model,
        demo_tokens_fp16,
        demo_act_norm,
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        device=device,
    )

    # 4. Train Strictly Same-Init (`REM-P4-3`) Equal-SNR Flow Policies for Arm 1 (Raw) & Arm 2 (JEPA-v6)
    p_raw, init_sha_raw = train_equal_snr_flow_policy(
        "g1_dinov2_raw",
        raw_model,
        demo_tokens_fp16,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        run_dir,
        device=device,
        epochs=args.policy_epochs,
    )
    p_jepa, init_sha_jepa = train_equal_snr_flow_policy(
        "g1_dinov2_jepa_v6",
        jepa_model,
        demo_tokens_fp16,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        run_dir,
        device=device,
        epochs=args.policy_epochs,
    )
    assert init_sha_raw == init_sha_jepa, f"REM-P4-3 FAILED: {init_sha_raw} != {init_sha_jepa}"
    print(f"[phase6b_train] REM-P4-3 VERIFIED: identical policy init_sha={init_sha_jepa[:16]}...", flush=True)

    meta = {
        "status": "PASS",
        "dinov2_weights_sha256": jepa_model.backbone.weights_sha256,
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "zero_blind_seed_overlap": True,
        "rem_p4_3_same_init_verified": True,
        "policy_init_checksum": init_sha_jepa,
        "action_scaler": act_scaler.to_dict(),
        "wm_artifact": {"path": str(wm_path), "bytes": wm_path.stat().st_size, "sha256": wm_sha},
        "stage1_train": {k: v for k, v in s1_train.items() if k != "history"},
        "stage1_history": s1_train["history"],
        "stage1_eval": s1_eval,
        "latent_surprise_calibration": surprise_cal,
        "policies": {
            "g1_dinov2_raw": {k: v for k, v in p_raw.items() if k not in ("z_mean", "z_std", "p_mean", "p_std", "q01", "q99")},
            "g1_dinov2_jepa_v6": {k: v for k, v in p_jepa.items() if k not in ("z_mean", "z_std", "p_mean", "p_std", "q01", "q99")},
        },
        "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0,
    }
    (run_dir / "phase6b_stage1_and_policy_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[phase6b_train] ALL DONE! wm_sha={wm_sha[:16]}... | peak_vram={meta['peak_torch_vram_mib']} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
