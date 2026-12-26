#!/usr/bin/env python3
"""Phase 7B Step 7B-1: Train Dual-Camera JEPA-v7 (ZeroAug & Mild-PhotoJitter) + 3 Isomorphic REM-P4-3 Policies.

Strictly enforces every Phase 7B scientific & zero-leakage contract:
  1. Frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`): hard-asserted bit-identical before & after training.
  2. Strict zero-leakage split:
       - `3000..3099` (n=100): WM + Flow Policy training + ActionStandardScaler + Equal-SNR normalization ONLY!
       - `3100..3119` (n=20):  Strictly held-out for Stage 1 val & closed-loop safety calibration!
       - `8000..8023` & `8100..8111`: ZERO overlap hard-asserted!
  3. Three Isomorphic Comparison Arms (`REM-P4-3` bit-identical Flow policy init verified by checksum,
     `Equal-SNR = 0.0800`, `post_norm_std == 1.0000`, `2x` sample parity):
       - Arm 1 (`g1_dual_raw_zeroaug`):         Dual-cam Frozen DINOv2 Raw spatial anchor (0 WM, Zero-Aug).
       - Arm 2 (`g1_dual_jepa_v7_zeroaug`):     Dual-cam JEPA-v7 + 20% View-Dropout (Zero-Aug).
       - Arm 3 (`g1_dual_jepa_v7_photojitter`): Dual-cam JEPA-v7 + 20% View-Dropout + explicitly declared
                                                Mild-PhotoJitter (±15% global brightness/contrast/saturation ONLY;
                                                ZERO visual_ood waves/clutter/tint/gamma/noise, ZERO occlusion masks!).
  4. Stage 1 Zero-Shot 3-Domain Evaluation on held-out `3100..3119` across `clean_id`, `visual_ood` (BOTH cams),
     and `partial_occlusion` (`head` ~18% occluded, `chest` clean backup).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, TensorDataset

from phase7b_dinov2_jepa_v7 import (
    ACTION_DIM,
    CAL_VAL_SEED_MAX,
    CAL_VAL_SEED_MIN,
    DEFAULT_DINOV2_DIR,
    EMBED_DIM,
    EVAL_DOMAINS,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ROLLOUT_K,
    WM_TRAIN_SEED_MAX,
    WM_TRAIN_SEED_MIN,
    ActionStandardScaler,
    DualViewG1Dinov2JEPAv7,
    G1NavReachFlowPolicy,
    SIGReg,
    apply_dual_domain_perturbation,
    apply_mild_photojitter_frame,
    assert_no_blind_seed_leakage_7b,
    compute_fork_diff_loss,
    compute_latent_health,
    module_state_checksum,
    norm_q01_q99,
    ridge_probe_r2,
    set_all_seeds,
    sha256_file,
)
from phase7b_g1_env import DEFAULT_PHASE7B_DIR

POLICY_INIT_SEED = 7072026
EQUAL_SNR_SIGMA = 0.08
CHUNK_SIZE = 4
VIEW_DROPOUT_P = 0.20
MILD_JITTER_DELTA = 0.15
MILD_JITTER_COPIES = 3
SIGREG_WEIGHT = 0.010


@torch.no_grad()
def extract_single_cam_tokens_batched(
    backbone: Any, rgb_arr: np.ndarray, device: torch.device, batch_size: int = 96
) -> np.ndarray:
    """Extract frozen DINOv2-Small `(..., 257, 384)` tokens in fp16 on GPU 1."""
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


@torch.no_grad()
def extract_mild_photojitter_tokens_for_indices(
    backbone: Any,
    head_rgb: np.ndarray,
    chest_rgb: np.ndarray,
    frame_indices: np.ndarray,
    device: torch.device,
    *,
    copy_seed: int,
    max_delta: float = MILD_JITTER_DELTA,
    batch_size: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Mild-PhotoJitter (±15% global brightness/contrast/saturation ONLY) tokens for train frames."""
    rng = np.random.default_rng(copy_seed)
    n = len(frame_indices)
    h_out, c_out = [], []
    for start in range(0, n, batch_size):
        ids = frame_indices[start : start + batch_size]
        hb = np.stack([apply_mild_photojitter_frame(head_rgb[i], rng, max_delta=max_delta) for i in ids], axis=0)
        cb = np.stack([apply_mild_photojitter_frame(chest_rgb[i], rng, max_delta=max_delta) for i in ids], axis=0)
        both = torch.from_numpy(np.concatenate([hb, cb], axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            toks = backbone.extract_tokens(both)
        toks_np = toks.to(torch.float16).cpu().numpy()
        m = len(ids)
        h_out.append(toks_np[:m])
        c_out.append(toks_np[m:])
    return np.concatenate(h_out, axis=0), np.concatenate(c_out, axis=0)


def apply_dual_domain_batch(
    head_arr: np.ndarray, chest_arr: np.ndarray, domain: str, ep_seeds: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    if domain == "clean_id":
        return head_arr, chest_arr
    h_out = np.empty_like(head_arr)
    c_out = np.empty_like(chest_arr)
    if head_arr.ndim == 4:
        for i in range(len(head_arr)):
            h_out[i], c_out[i] = apply_dual_domain_perturbation(
                head_arr[i], chest_arr[i], domain=domain, ep_seed=int(ep_seeds[i]), step_idx=i
            )
    elif head_arr.ndim == 5:
        for i in range(len(head_arr)):
            for t in range(head_arr.shape[1]):
                h_out[i, t], c_out[i, t] = apply_dual_domain_perturbation(
                    head_arr[i, t], chest_arr[i, t], domain=domain, ep_seed=int(ep_seeds[i]), step_idx=t
                )
    else:
        raise ValueError(f"Unsupported shape {head_arr.shape}")
    return h_out, c_out


def build_demo_windows(
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_indices: Sequence[int],
    h_len: int = HISTORY_SIZE,
    k_len: int = ROLLOUT_K,
) -> Tuple[np.ndarray, np.ndarray]:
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


def train_jepa_v7_stage1(
    arm_label: str,
    model: DualViewG1Dinov2JEPAv7,
    demo_h_tok: np.ndarray,
    demo_c_tok: np.ndarray,
    demo_actions_norm: np.ndarray,
    tr_f_wins: np.ndarray,
    tr_a_wins: np.ndarray,
    fork_ctx_h: np.ndarray,
    fork_ctx_c: np.ndarray,
    fork_a_h: np.ndarray,
    fork_a_c: np.ndarray,
    fork_b_h: np.ndarray,
    fork_b_c: np.ndarray,
    fork_ctx_act_norm: np.ndarray,
    fork_a_act_norm: np.ndarray,
    fork_b_act_norm: np.ndarray,
    tr_fork_idx: np.ndarray,
    device: torch.device,
    *,
    epochs: int = 55,
    batch_size: int = 64,
    fork_batch_size: int = 32,
    view_dropout_p: float = VIEW_DROPOUT_P,
    sigreg_weight: float = SIGREG_WEIGHT,
    jit_h_copies: Optional[List[np.ndarray]] = None,
    jit_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Train Dual-Camera 9-Bug K=4 JEPA-v7 World Model (with View-Dropout + optional Mild-PhotoJitter invariance)."""
    use_photojitter = jit_h_copies is not None and jit_c_copies is not None and frame_to_tr_idx is not None
    bb_sha_before = module_state_checksum(model.backbone)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    params = model.trainable_wm_parameters()
    opt = torch.optim.AdamW(params, lr=3.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    n_demo_w = len(tr_f_wins)
    n_fork_tr = len(tr_fork_idx)
    rng = np.random.default_rng(7071)
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        model.backbone.eval()
        perm_d = rng.permutation(n_demo_w)
        perm_f = tr_fork_idx[rng.permutation(n_fork_tr)]

        l_tot, l_k4, l_fdiff, l_sig, l_idm, l_vc, l_anc, l_pj = [], [], [], [], [], [], [], []
        n_steps = max(1, n_demo_w // batch_size)
        for step in range(n_steps):
            d_ids = perm_d[step * batch_size : (step + 1) * batch_size]
            f_start = (step * fork_batch_size) % max(1, n_fork_tr - fork_batch_size)
            f_ids = perm_f[f_start : f_start + fork_batch_size]

            # 1. Demo K=4 teacher-forcing-free multi-step BPTT rollout with 20% View-Dropout
            fw = tr_f_wins[d_ids]  # (B, H+K)
            aw = tr_a_wins[d_ids]  # (B, H+K-1)
            bh, bt = fw.shape
            h_tok = torch.from_numpy(demo_h_tok[fw]).to(device, dtype=torch.float32)
            c_tok = torch.from_numpy(demo_c_tok[fw]).to(device, dtype=torch.float32)
            act_win = torch.from_numpy(demo_actions_norm[aw]).to(device, dtype=torch.float32)

            zh, zc, zh_anc, zc_anc = model.encode_views_from_tokens(h_tok, c_tok)
            z_both = model.fuse_view_latents(zh, zc)

            # Sequence-consistent View-Dropout: 20% drop head, 20% drop chest, 60% both views
            u_vd = torch.rand((bh,), device=device)
            drop_h = (u_vd < view_dropout_p).unsqueeze(1).expand(bh, bt)
            drop_c = ((u_vd >= view_dropout_p) & (u_vd < 2.0 * view_dropout_p)).unsqueeze(1).expand(bh, bt)
            z_in = model.fuse_view_latents(zh, zc, drop_head_mask=drop_h, drop_chest_mask=drop_c)

            # Cross-view consistency: single-view latents match full dual-view latent!
            all_true = torch.ones((bh, bt), device=device, dtype=torch.bool)
            z_only_c = model.fuse_view_latents(zh, zc, drop_head_mask=all_true)
            z_only_h = model.fuse_view_latents(zh, zc, drop_chest_mask=all_true)
            loss_vc = 0.5 * (F.mse_loss(z_only_c, z_both.detach()) + F.mse_loss(z_only_h, z_both.detach()))

            # Anchor preservation regularizer (prevents OOD cos_clean drift!)
            loss_anc = 0.5 * (
                (1.0 - F.cosine_similarity(zh, zh_anc.detach(), dim=-1)).mean()
                + (1.0 - F.cosine_similarity(zc, zc_anc.detach(), dim=-1)).mean()
            )

            # Optional Arm 3 Mild-PhotoJitter (±15%*) invariance regularization
            loss_pj = torch.tensor(0.0, device=device)
            z_roll_ctx_src = z_in
            if use_photojitter:
                c_copy = int(rng.integers(0, len(jit_h_copies)))
                fw_tr = frame_to_tr_idx[fw]
                hj_tok = torch.from_numpy(jit_h_copies[c_copy][fw_tr]).to(device, dtype=torch.float32)
                cj_tok = torch.from_numpy(jit_c_copies[c_copy][fw_tr]).to(device, dtype=torch.float32)
                zh_j, zc_j, _, _ = model.encode_views_from_tokens(hj_tok, cj_tok)
                z_jit_both = model.fuse_view_latents(zh_j, zc_j)
                z_jit_drop = model.fuse_view_latents(zh_j, zc_j, drop_head_mask=drop_h, drop_chest_mask=drop_c)
                loss_pj = F.mse_loss(z_jit_both, z_both.detach()) + 0.5 * (
                    F.mse_loss(zh_j, zh.detach()) + F.mse_loss(zc_j, zc.detach())
                )
                # 50% of batch items roll out from Mild-PhotoJittered context predicting clean target!
                use_j_mask = (torch.rand((bh, 1, 1), device=device) < 0.5)
                z_roll_ctx_src = torch.where(use_j_mask, z_jit_drop, z_in)

            z_ctx = z_roll_ctx_src[:, :HISTORY_SIZE, :]
            z_tgt = z_both[:, HISTORY_SIZE:, :]
            z_pred_k = model.rollout_k_steps(z_ctx, act_win)
            loss_k4 = F.mse_loss(z_pred_k, z_tgt.detach())

            loss_sig_demo = sigreg(z_both.transpose(0, 1))
            idm_pred_d = model.idm_head(torch.cat([z_roll_ctx_src[:, HISTORY_SIZE - 1], z_both[:, HISTORY_SIZE]], dim=-1))
            loss_idm_d = F.mse_loss(idm_pred_d, act_win[:, HISTORY_SIZE - 1])

            # 2. Counterfactual Dual-Cam Fork Branches A vs B
            fh_ctx = torch.from_numpy(fork_ctx_h[f_ids]).to(device, dtype=torch.float32)
            fc_ctx = torch.from_numpy(fork_ctx_c[f_ids]).to(device, dtype=torch.float32)
            fh_a = torch.from_numpy(fork_a_h[f_ids]).to(device, dtype=torch.float32)
            fc_a = torch.from_numpy(fork_a_c[f_ids]).to(device, dtype=torch.float32)
            fh_b = torch.from_numpy(fork_b_h[f_ids]).to(device, dtype=torch.float32)
            fc_b = torch.from_numpy(fork_b_c[f_ids]).to(device, dtype=torch.float32)

            fa_ctx = torch.from_numpy(fork_ctx_act_norm[f_ids]).to(device, dtype=torch.float32)
            fa_a = torch.from_numpy(fork_a_act_norm[f_ids]).to(device, dtype=torch.float32)
            fa_b = torch.from_numpy(fork_b_act_norm[f_ids]).to(device, dtype=torch.float32)

            zf_ctx = model.encode_dual_tokens(fh_ctx, fc_ctx)
            zf_a = model.encode_dual_tokens(fh_a, fc_a)
            zf_b = model.encode_dual_tokens(fh_b, fc_b)

            act_seq_a = torch.cat([fa_ctx, fa_a], dim=1)
            act_seq_b = torch.cat([fa_ctx, fa_b], dim=1)
            pred_a = model.rollout_k_steps(zf_ctx, act_seq_a)
            pred_b = model.rollout_k_steps(zf_ctx, act_seq_b)

            loss_fdiff = compute_fork_diff_loss(pred_a, pred_b, zf_a, zf_b)
            loss_f_aux = 0.5 * (F.mse_loss(pred_a, zf_a.detach()) + F.mse_loss(pred_b, zf_b.detach()))
            zf_cat = torch.cat([zf_a[:, -1], zf_b[:, -1]], dim=0).unsqueeze(0)
            loss_sig_fork = sigreg(zf_cat)
            idm_a = model.idm_head(torch.cat([zf_ctx[:, -1], zf_a[:, 0]], dim=-1))
            idm_b = model.idm_head(torch.cat([zf_ctx[:, -1], zf_b[:, 0]], dim=-1))
            loss_idm_f = 0.5 * (F.mse_loss(idm_a, fa_a[:, 0]) + F.mse_loss(idm_b, fa_b[:, 0]))

            loss = (
                1.00 * loss_k4
                + 0.65 * loss_f_aux
                + 0.90 * loss_fdiff
                + sigreg_weight * (loss_sig_demo + loss_sig_fork)
                + 0.25 * (loss_idm_d + loss_idm_f)
                + 0.30 * loss_vc
                + 0.15 * loss_anc
                + (0.65 * loss_pj if use_photojitter else 0.0)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()

            l_tot.append(float(loss.item()))
            l_k4.append(float(loss_k4.item()))
            l_fdiff.append(float(loss_fdiff.item()))
            l_sig.append(float((loss_sig_demo + loss_sig_fork).item()))
            l_idm.append(float((loss_idm_d + loss_idm_f).item()))
            l_vc.append(float(loss_vc.item()))
            l_anc.append(float(loss_anc.item()))
            l_pj.append(float(loss_pj.item()))

        sched.step()
        rec = {
            "epoch": ep,
            "loss_total": round(float(np.mean(l_tot)), 5),
            "loss_k4": round(float(np.mean(l_k4)), 5),
            "loss_fork_diff": round(float(np.mean(l_fdiff)), 5),
            "loss_sigreg": round(float(np.mean(l_sig)), 5),
            "loss_idm": round(float(np.mean(l_idm)), 5),
            "loss_view_consist": round(float(np.mean(l_vc)), 5),
            "loss_anchor": round(float(np.mean(l_anc)), 5),
            "loss_photo_inv": round(float(np.mean(l_pj)), 5),
        }
        history.append(rec)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[stage1_{arm_label}] ep {ep:2d}/{epochs} | tot={rec['loss_total']:.4f} | k4={rec['loss_k4']:.4f} "
                f"| fdiff={rec['loss_fork_diff']:.4f} | vc={rec['loss_view_consist']:.4f} | anc={rec['loss_anchor']:.4f} "
                f"| pj={rec['loss_photo_inv']:.4f}",
                flush=True,
            )

    bb_sha_after = module_state_checksum(model.backbone)
    assert bb_sha_before == bb_sha_after, f"CRITICAL: Frozen DINOv2-Small mutated during {arm_label}!"
    return {
        "arm_label": arm_label,
        "epochs": epochs,
        "sigreg_weight": sigreg_weight,
        "view_dropout_p": view_dropout_p,
        "mild_photojitter_used": use_photojitter,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "backbone_checksum_verified": bb_sha_after,
        "history": history,
    }


@torch.no_grad()
def evaluate_stage1_domains_7b(
    models: Dict[str, DualViewG1Dinov2JEPAv7],
    demo_head_rgb: np.ndarray,
    demo_chest_rgb: np.ndarray,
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
    """Zero-shot Stage 1 evaluation of all 3 dual-cam arms across Clean ID, Visual OOD (both cams), Partial Occ (head occ, chest clean)."""
    for m in models.values():
        m.eval()

    tr_frame_ids = np.concatenate([np.arange(demo_ep_starts[e], demo_ep_starts[e] + demo_ep_lengths[e]) for e in tr_ep_ids])
    va_frame_ids = np.concatenate([np.arange(demo_ep_starts[e], demo_ep_starts[e] + demo_ep_lengths[e]) for e in va_ep_ids])
    va_frame_seeds = np.concatenate([np.full(demo_ep_lengths[e], demo_ep_seeds[e], dtype=np.int32) for e in va_ep_ids])
    y_tr = demo_rel_goal[tr_frame_ids]
    y_va = demo_rel_goal[va_frame_ids]

    # Pre-extract tokens once per domain (shared frozen backbone!)
    backbone = next(iter(models.values())).backbone
    tr_h_tok = extract_single_cam_tokens_batched(backbone, demo_head_rgb[tr_frame_ids], device=device)
    tr_c_tok = extract_single_cam_tokens_batched(backbone, demo_chest_rgb[tr_frame_ids], device=device)

    def encode_tok_pairs(m: DualViewG1Dinov2JEPAv7, ht: np.ndarray, ct: np.ndarray) -> np.ndarray:
        zs = []
        for i in range(0, len(ht), 128):
            h_b = torch.from_numpy(ht[i : i + 128]).to(device, dtype=torch.float32)
            c_b = torch.from_numpy(ct[i : i + 128]).to(device, dtype=torch.float32)
            zs.append(m.encode_dual_tokens(h_b, c_b).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    z_tr_by_arm = {k: encode_tok_pairs(m, tr_h_tok, tr_c_tok) for k, m in models.items()}
    z_va_clean_by_arm: Dict[str, np.ndarray] = {}

    vf_ctx_h = forks_npz["ctx_head_rgb"][va_fork_idx]
    vf_ctx_c = forks_npz["ctx_chest_rgb"][va_fork_idx]
    vf_a_h = forks_npz["a_head_rgb"][va_fork_idx]
    vf_a_c = forks_npz["a_chest_rgb"][va_fork_idx]
    vf_b_h = forks_npz["b_head_rgb"][va_fork_idx]
    vf_b_c = forks_npz["b_chest_rgb"][va_fork_idx]
    vf_seeds = forks_npz["ep_seeds"][va_fork_idx]

    fa_ctx_n = act_scaler.transform(forks_npz["ctx_act"][va_fork_idx])
    fa_a_n = act_scaler.transform(forks_npz["a_act"][va_fork_idx])
    fa_b_n = act_scaler.transform(forks_npz["b_act"][va_fork_idx])
    act_seq_a = torch.from_numpy(np.concatenate([fa_ctx_n, fa_a_n], axis=1)).to(device)
    act_seq_b = torch.from_numpy(np.concatenate([fa_ctx_n, fa_b_n], axis=1)).to(device)

    out: Dict[str, Any] = {"by_domain": {}}
    for dom in EVAL_DOMAINS:
        va_h_dom, va_c_dom = apply_dual_domain_batch(
            demo_head_rgb[va_frame_ids], demo_chest_rgb[va_frame_ids], dom, va_frame_seeds
        )
        va_h_tok = extract_single_cam_tokens_batched(backbone, va_h_dom, device=device)
        va_c_tok = extract_single_cam_tokens_batched(backbone, va_c_dom, device=device)

        # Fork domain tokens (shared across arms!)
        ctx_h_d, ctx_c_d = apply_dual_domain_batch(vf_ctx_h, vf_ctx_c, dom, vf_seeds)
        a_h_d, a_c_d = apply_dual_domain_batch(vf_a_h, vf_a_c, dom, vf_seeds)
        b_h_d, b_c_d = apply_dual_domain_batch(vf_b_h, vf_b_c, dom, vf_seeds)

        ctx_h_t = extract_single_cam_tokens_batched(backbone, ctx_h_d, device=device)
        ctx_c_t = extract_single_cam_tokens_batched(backbone, ctx_c_d, device=device)
        a_h_t = extract_single_cam_tokens_batched(backbone, a_h_d, device=device)
        a_c_t = extract_single_cam_tokens_batched(backbone, a_c_d, device=device)
        b_h_t = extract_single_cam_tokens_batched(backbone, b_h_d, device=device)
        b_c_t = extract_single_cam_tokens_batched(backbone, b_c_d, device=device)

        dom_res: Dict[str, Any] = {}
        for arm_name, m in models.items():
            z_va = encode_tok_pairs(m, va_h_tok, va_c_tok)
            if dom == "clean_id":
                z_va_clean_by_arm[arm_name] = z_va.copy()
            probe = ridge_probe_r2(z_tr_by_arm[arm_name], y_tr, z_va, y_va, alpha=10.0)
            zc0 = z_va_clean_by_arm[arm_name]
            cos_clean = float(
                np.mean(
                    np.sum(zc0 * z_va, axis=-1)
                    / np.maximum(np.linalg.norm(zc0, axis=-1) * np.linalg.norm(z_va, axis=-1), 1e-8)
                )
            )
            entry: Dict[str, Any] = {
                "probe_rel_goal_3d": probe,
                "latent_health": compute_latent_health(z_va),
                "cosine_vs_clean": round(cos_clean, 4),
            }
            if not m.raw_control:
                nf = len(va_fork_idx)
                zf_ctx = torch.from_numpy(
                    encode_tok_pairs(m, ctx_h_t.reshape(-1, 257, 384), ctx_c_t.reshape(-1, 257, 384))
                ).to(device).view(nf, HISTORY_SIZE, EMBED_DIM)
                zf_a = torch.from_numpy(
                    encode_tok_pairs(m, a_h_t.reshape(-1, 257, 384), a_c_t.reshape(-1, 257, 384))
                ).to(device).view(nf, ROLLOUT_K, EMBED_DIM)
                zf_b = torch.from_numpy(
                    encode_tok_pairs(m, b_h_t.reshape(-1, 257, 384), b_c_t.reshape(-1, 257, 384))
                ).to(device).view(nf, ROLLOUT_K, EMBED_DIM)

                pa = m.rollout_k_steps(zf_ctx, act_seq_a)
                pb = m.rollout_k_steps(zf_ctx, act_seq_b)
                d_aa = ((pa - zf_a) ** 2).mean(dim=(1, 2))
                d_ab = ((pa - zf_b) ** 2).mean(dim=(1, 2))
                d_bb = ((pb - zf_b) ** 2).mean(dim=(1, 2))
                d_ba = ((pb - zf_a) ** 2).mean(dim=(1, 2))
                match_both = ((d_aa < d_ab) & (d_bb < d_ba)).float().mean().item()
                match_pair = ((d_aa + d_bb) < (d_ab + d_ba)).float().mean().item()
                k_mses = [
                    round(float(0.5 * (F.mse_loss(pa[:, k], zf_a[:, k]) + F.mse_loss(pb[:, k], zf_b[:, k])).item()), 5)
                    for k in range(ROLLOUT_K)
                ]
                entry["fork_branch_match_pair_acc"] = round(float(match_pair), 4)
                entry["fork_branch_match_strict_both_acc"] = round(float(match_both), 4)
                entry["rollout_k1_to_k4_mse"] = k_mses
            dom_res[arm_name] = entry

        out["by_domain"][dom] = dom_res
        print(
            f"[stage1_eval_7b] {dom:17s} | "
            f"Raw R2={dom_res['g1_dual_raw_zeroaug']['probe_rel_goal_3d']['mean_r2']:.4f} cos={dom_res['g1_dual_raw_zeroaug']['cosine_vs_clean']:.4f} | "
            f"JEPA-ZA R2={dom_res['g1_dual_jepa_v7_zeroaug']['probe_rel_goal_3d']['mean_r2']:.4f} cos={dom_res['g1_dual_jepa_v7_zeroaug']['cosine_vs_clean']:.4f} fork={dom_res['g1_dual_jepa_v7_zeroaug']['fork_branch_match_pair_acc']*100:.1f}% | "
            f"JEPA-PJ R2={dom_res['g1_dual_jepa_v7_photojitter']['probe_rel_goal_3d']['mean_r2']:.4f} cos={dom_res['g1_dual_jepa_v7_photojitter']['cosine_vs_clean']:.4f} fork={dom_res['g1_dual_jepa_v7_photojitter']['fork_branch_match_pair_acc']*100:.1f}%",
            flush=True,
        )
    return out


def train_equal_snr_flow_policy_7b(
    arm_name: str,
    enc_model: DualViewG1Dinov2JEPAv7,
    demo_h_tok: np.ndarray,
    demo_c_tok: np.ndarray,
    demo_prop: np.ndarray,
    demo_act: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    tr_ep_ids: Sequence[int],
    va_ep_ids: Sequence[int],
    out_dir: Path,
    device: torch.device,
    *,
    epochs: int = 85,
    batch_size: int = 128,
    use_view_dropout_parity_half: bool = False,
    jit_h_copies: Optional[List[np.ndarray]] = None,
    jit_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], str]:
    """Train Equal-SNR Rectified Flow Policy with strict REM-P4-3 same-init + 2x sample parity + frozen encoder."""
    enc_sha_before = module_state_checksum(enc_model)
    enc_model.eval()

    @torch.no_grad()
    def encode_pairs(ht: np.ndarray, ct: np.ndarray, drop_mode: Optional[np.ndarray] = None) -> np.ndarray:
        zs = []
        for i in range(0, len(ht), 128):
            hb = torch.from_numpy(ht[i : i + 128]).to(device, dtype=torch.float32)
            cb = torch.from_numpy(ct[i : i + 128]).to(device, dtype=torch.float32)
            dh = dc = None
            if drop_mode is not None and not enc_model.raw_control:
                dm = drop_mode[i : i + 128]
                dh = torch.from_numpy(dm == 1).to(device)
                dc = torch.from_numpy(dm == 2).to(device)
            zs.append(enc_model.encode_dual_tokens(hb, cb, drop_head_mask=dh, drop_chest_mask=dc).float().cpu().numpy())
        return np.concatenate(zs, axis=0)

    z_frames_clean = encode_pairs(demo_h_tok, demo_c_tok)

    def build_split_from_z(z_arr: np.ndarray, ep_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zps, zcs, props, chs = [], [], [], []
        for ep in ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(L):
                idx = s0 + t
                prev = s0 + max(0, t - 1)
                ch = np.empty((CHUNK_SIZE, ACTION_DIM), dtype=np.float32)
                for k in range(CHUNK_SIZE):
                    ch[k] = demo_act[s0 + min(L - 1, t + k)]
                zps.append(z_arr[prev])
                zcs.append(z_arr[idx])
                props.append(demo_prop[idx])
                chs.append(ch)
        return (
            np.asarray(zps, dtype=np.float32),
            np.asarray(zcs, dtype=np.float32),
            np.asarray(props, dtype=np.float32),
            np.asarray(chs, dtype=np.float32),
        )

    tr_zp_c, tr_zc_c, tr_pr, tr_ch = build_split_from_z(z_frames_clean, tr_ep_ids)
    va_zp, va_zc, va_pr, va_ch = build_split_from_z(z_frames_clean, va_ep_ids)

    # Equal-SNR standardization fit STRICTLY on clean train split (3000..3099)!
    z_mean = tr_zc_c.mean(axis=0).astype(np.float32)
    z_std_raw = tr_zc_c.std(axis=0).astype(np.float32)
    z_std = np.where(z_std_raw < 1e-4, 1.0, z_std_raw).astype(np.float32)
    post_std = float(np.mean(((tr_zc_c - z_mean) / z_std).std(axis=0)))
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

    tr_zp_c_s = (tr_zp_c - z_mean) / z_std
    tr_zc_c_s = (tr_zc_c - z_mean) / z_std
    tr_pr_s = (tr_pr - p_mean) / p_std
    tr_ch_n = norm_q01_q99(flat_tr, q01, q99)

    va_zp_s = (va_zp - z_mean) / z_std
    va_zc_s = (va_zc - z_mean) / z_std
    va_pr_s = (va_pr - p_mean) / p_std
    va_ch_n = norm_q01_q99(va_ch.reshape(len(va_ch), -1), q01, q99)

    # Build exact 2x Sample Parity second-half representations (per epoch!)
    #   - Arm 1 (Raw ZeroAug):     2nd half = clean copy (2x exact sample parity)
    #   - Arm 2 (JEPA ZeroAug):    2nd half = 20% view-dropped clean latents (0% photojitter, 2x exact parity)
    #   - Arm 3 (JEPA PhotoJitter):2nd half = Mild-PhotoJitter (±15%*) + 20% view-drop rotating across 3 copies (2x exact parity)
    parity_zp_pool: List[np.ndarray] = []
    parity_zc_pool: List[np.ndarray] = []
    rng_vd = np.random.default_rng(7079)

    def _sample_ep_drop_modes(n_frames: int) -> np.ndarray:
        modes = np.zeros(n_frames, dtype=np.int32)
        for ep in tr_ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            u = float(rng_vd.random())
            if u < VIEW_DROPOUT_P:
                modes[s0 : s0 + L] = 1  # drop head
            elif u < 2.0 * VIEW_DROPOUT_P:
                modes[s0 : s0 + L] = 2  # drop chest
        return modes

    if jit_h_copies is not None and jit_c_copies is not None and frame_to_tr_idx is not None:
        # Encode each Mild-PhotoJitter copy (for tr_ep_ids only!)
        for k_c in range(len(jit_h_copies)):
            z_tr_j = encode_pairs(jit_h_copies[k_c], jit_c_copies[k_c])
            # Scatter back into full frame-index table for build_split_from_z
            z_full_j = np.zeros_like(z_frames_clean)
            tr_global_ids = np.where(frame_to_tr_idx >= 0)[0]
            z_full_j[tr_global_ids] = z_tr_j[frame_to_tr_idx[tr_global_ids]]
            # Also apply 20% view-dropout on half the jitter episodes
            if use_view_dropout_parity_half and not enc_model.raw_control:
                dm = _sample_ep_drop_modes(len(demo_h_tok))
                dm_tr = dm[tr_global_ids]
                z_tr_j_vd = encode_pairs(jit_h_copies[k_c], jit_c_copies[k_c], drop_mode=dm_tr)
                z_full_j[tr_global_ids] = z_tr_j_vd[frame_to_tr_idx[tr_global_ids]]
            zp_j, zc_j, _, _ = build_split_from_z(z_full_j, tr_ep_ids)
            parity_zp_pool.append(((zp_j - z_mean) / z_std).astype(np.float32))
            parity_zc_pool.append(((zc_j - z_mean) / z_std).astype(np.float32))
    elif use_view_dropout_parity_half and not enc_model.raw_control:
        for _ in range(MILD_JITTER_COPIES):
            dm = _sample_ep_drop_modes(len(demo_h_tok))
            z_vd = encode_pairs(demo_h_tok, demo_c_tok, drop_mode=dm)
            zp_v, zc_v, _, _ = build_split_from_z(z_vd, tr_ep_ids)
            parity_zp_pool.append(((zp_v - z_mean) / z_std).astype(np.float32))
            parity_zc_pool.append(((zc_v - z_mean) / z_std).astype(np.float32))
    else:
        parity_zp_pool.append(tr_zp_c_s)
        parity_zc_pool.append(tr_zc_c_s)

    # STRICT REM-P4-3 SAME-INIT ALIGNMENT RIGHT BEFORE INSTANTIATION!
    set_all_seeds(POLICY_INIT_SEED)
    policy = G1NavReachFlowPolicy(
        embed_dim=EMBED_DIM, proprio_dim=PROPRIO_DIM, chunk_size=CHUNK_SIZE, action_dim=ACTION_DIM
    ).to(device)
    init_sha = module_state_checksum(policy)

    opt = torch.optim.AdamW(policy.parameters(), lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    t_va_zp = torch.from_numpy(va_zp_s).to(device)
    t_va_zc = torch.from_numpy(va_zc_s).to(device)
    t_va_pr = torch.from_numpy(va_pr_s).to(device)
    t_va_x1 = torch.from_numpy(va_ch_n).to(device)

    tr_pr_2x = np.concatenate([tr_pr_s, tr_pr_s], axis=0)
    tr_ch_2x = np.concatenate([tr_ch_n, tr_ch_n], axis=0)
    total_samples_per_epoch = len(tr_pr_2x)
    assert total_samples_per_epoch == 2 * len(tr_pr_s), "2x sample parity violated!"

    best_val = 1e9
    best_sd = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        pool_i = (ep - 1) % len(parity_zp_pool)
        zp_2x = np.concatenate([tr_zp_c_s, parity_zp_pool[pool_i]], axis=0)
        zc_2x = np.concatenate([tr_zc_c_s, parity_zc_pool[pool_i]], axis=0)
        ds_tr = TensorDataset(
            torch.from_numpy(zp_2x), torch.from_numpy(zc_2x), torch.from_numpy(tr_pr_2x), torch.from_numpy(tr_ch_2x)
        )
        gen = torch.Generator().manual_seed(POLICY_INIT_SEED + ep * 37)
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

        policy.train()
        tr_losses = []
        for zp, zc, pr, x1 in dl_tr:
            zp, zc, pr, x1 = zp.to(device), zc.to(device), pr.to(device), x1.to(device)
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
            print(
                f"[flow_{arm_name}] ep {ep:2d}/{epochs} | samples/ep={total_samples_per_epoch} | "
                f"tr_loss={np.mean(tr_losses):.5f} | val_loss={val_loss:.5f} (best={best_val:.5f})",
                flush=True,
            )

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
        "samples_per_epoch_2x_parity": total_samples_per_epoch,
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
    parser = argparse.ArgumentParser(description="Train Phase 7B Dual-Cam JEPA-v7 (3 Arms) + REM-P4-3 Flow Policies on GPU 1")
    parser.add_argument("--run-dir", default=str(DEFAULT_PHASE7B_DIR))
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=85)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    demos_npz = dict(np.load(run_dir / "g1_phase7b_dual_demos_224.npz"))
    forks_npz = dict(np.load(run_dir / "g1_phase7b_dual_forks_224.npz"))

    assert_no_blind_seed_leakage_7b(demos_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)
    assert_no_blind_seed_leakage_7b(forks_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[phase7b_train] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    # STRICT Zero-Leakage Split: 3000..3099 (train ONLY) vs 3100..3119 (held-out val + closed-loop calibration ONLY!)
    ep_seeds = demos_npz["ep_seeds"]
    tr_ep_ids = [e for e in range(len(ep_seeds)) if WM_TRAIN_SEED_MIN <= int(ep_seeds[e]) <= WM_TRAIN_SEED_MAX]
    va_ep_ids = [e for e in range(len(ep_seeds)) if CAL_VAL_SEED_MIN <= int(ep_seeds[e]) <= CAL_VAL_SEED_MAX]
    assert len(tr_ep_ids) >= 90 and len(va_ep_ids) >= 18, f"Unexpected split sizes: tr={len(tr_ep_ids)}, va={len(va_ep_ids)}"
    assert_no_blind_seed_leakage_7b([int(ep_seeds[e]) for e in tr_ep_ids], enforce_train_pool=True, forbid_cal_val=True)

    fork_seeds = forks_npz["ep_seeds"]
    tr_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if WM_TRAIN_SEED_MIN <= int(s) <= WM_TRAIN_SEED_MAX], dtype=np.int32)
    va_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if CAL_VAL_SEED_MIN <= int(s) <= CAL_VAL_SEED_MAX], dtype=np.int32)
    assert len(tr_fork_idx) >= 350 and len(va_fork_idx) >= 50
    assert_no_blind_seed_leakage_7b(fork_seeds[tr_fork_idx], enforce_train_pool=True, forbid_cal_val=True)
    print(
        f"[phase7b_train] Zero-Leakage Split | demos tr={len(tr_ep_ids)} (3000..3099), cal/val={len(va_ep_ids)} (3100..3119) "
        f"| forks tr={len(tr_fork_idx)}, val={len(va_fork_idx)}",
        flush=True,
    )

    # Fit ActionStandardScaler STRICTLY on train demos (3000..3099)
    tr_act_slices = np.concatenate(
        [demos_npz["actions"][demos_npz["ep_starts"][e] : demos_npz["ep_starts"][e] + demos_npz["ep_lengths"][e]] for e in tr_ep_ids],
        axis=0,
    )
    act_scaler = ActionStandardScaler().fit(tr_act_slices)
    demo_act_norm = act_scaler.transform(demos_npz["actions"])
    fork_ctx_act_norm = act_scaler.transform(forks_npz["ctx_act"])
    fork_a_act_norm = act_scaler.transform(forks_npz["a_act"])
    fork_b_act_norm = act_scaler.transform(forks_npz["b_act"])

    # Instantiate 3 isomorphic dual-camera models sharing exact frozen Apache-2.0 DINOv2-Small
    set_all_seeds(7070)
    raw_model = DualViewG1Dinov2JEPAv7(raw_control=True, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    set_all_seeds(7070)
    jepa_za_model = DualViewG1Dinov2JEPAv7(raw_control=False, view_dropout_p=VIEW_DROPOUT_P, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    set_all_seeds(7070)
    jepa_pj_model = DualViewG1Dinov2JEPAv7(raw_control=False, view_dropout_p=VIEW_DROPOUT_P, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    assert module_state_checksum(jepa_za_model) == module_state_checksum(jepa_pj_model), "Arm 2 & Arm 3 WM init must match!"
    assert raw_model.backbone.weights_sha256 == jepa_za_model.backbone.weights_sha256 == jepa_pj_model.backbone.weights_sha256

    # Pre-extract frozen DINOv2-Small tokens once for clean demos + forks + 3 Mild-PhotoJitter train copies
    t_tok0 = time.perf_counter()
    bb = jepa_za_model.backbone
    demo_h_tok = extract_single_cam_tokens_batched(bb, demos_npz["head_rgb"], device=device)
    demo_c_tok = extract_single_cam_tokens_batched(bb, demos_npz["chest_rgb"], device=device)
    fork_ctx_h = extract_single_cam_tokens_batched(bb, forks_npz["ctx_head_rgb"], device=device)
    fork_ctx_c = extract_single_cam_tokens_batched(bb, forks_npz["ctx_chest_rgb"], device=device)
    fork_a_h = extract_single_cam_tokens_batched(bb, forks_npz["a_head_rgb"], device=device)
    fork_a_c = extract_single_cam_tokens_batched(bb, forks_npz["a_chest_rgb"], device=device)
    fork_b_h = extract_single_cam_tokens_batched(bb, forks_npz["b_head_rgb"], device=device)
    fork_b_c = extract_single_cam_tokens_batched(bb, forks_npz["b_chest_rgb"], device=device)

    # Extract 3 Mild-PhotoJitter (±15%*) copies STRICTLY on train frames (3000..3099) for Arm 3 ONLY!
    tr_frame_ids = np.concatenate([np.arange(demos_npz["ep_starts"][e], demos_npz["ep_starts"][e] + demos_npz["ep_lengths"][e]) for e in tr_ep_ids])
    frame_to_tr_idx = np.full(len(demo_h_tok), -1, dtype=np.int32)
    frame_to_tr_idx[tr_frame_ids] = np.arange(len(tr_frame_ids), dtype=np.int32)
    jit_h_copies, jit_c_copies = [], []
    for k_c in range(MILD_JITTER_COPIES):
        jh, jc = extract_mild_photojitter_tokens_for_indices(
            bb, demos_npz["head_rgb"], demos_npz["chest_rgb"], tr_frame_ids, device=device, copy_seed=77000 + k_c * 97
        )
        jit_h_copies.append(jh)
        jit_c_copies.append(jc)
    print(
        f"[phase7b_train] Pre-extracted frozen DINOv2-Small dual-cam clean + {MILD_JITTER_COPIES}x Mild-PhotoJitter train tokens in "
        f"{time.perf_counter()-t_tok0:.1f}s",
        flush=True,
    )

    tr_f_wins, tr_a_wins = build_demo_windows(demos_npz["ep_starts"], demos_npz["ep_lengths"], tr_ep_ids)
    print(f"[phase7b_train] Demo K=4 train windows (strictly 3000..3099): {len(tr_f_wins)}", flush=True)

    # 1A. Train Arm 2: Dual-Cam JEPA-v7 + 20% View-Dropout (ZERO photometric augmentation!)
    s1_za = train_jepa_v7_stage1(
        "g1_dual_jepa_v7_zeroaug",
        jepa_za_model,
        demo_h_tok,
        demo_c_tok,
        demo_act_norm,
        tr_f_wins,
        tr_a_wins,
        fork_ctx_h,
        fork_ctx_c,
        fork_a_h,
        fork_a_c,
        fork_b_h,
        fork_b_c,
        fork_ctx_act_norm,
        fork_a_act_norm,
        fork_b_act_norm,
        tr_fork_idx,
        device=device,
        epochs=args.wm_epochs,
        jit_h_copies=None,
        jit_c_copies=None,
        frame_to_tr_idx=None,
    )
    wm_za_path = run_dir / "g1_dual_jepa_v7_zeroaug_wm.safetensors"
    safetensors_save(
        {k: v.detach().cpu().contiguous() for k, v in jepa_za_model.state_dict().items() if not k.startswith("backbone.")},
        str(wm_za_path),
    )
    wm_za_sha = sha256_file(wm_za_path)

    # 1B. Train Arm 3: Dual-Cam JEPA-v7 + 20% View-Dropout + Explicitly Declared Mild-PhotoJitter (±15%*)
    s1_pj = train_jepa_v7_stage1(
        "g1_dual_jepa_v7_photojitter",
        jepa_pj_model,
        demo_h_tok,
        demo_c_tok,
        demo_act_norm,
        tr_f_wins,
        tr_a_wins,
        fork_ctx_h,
        fork_ctx_c,
        fork_a_h,
        fork_a_c,
        fork_b_h,
        fork_b_c,
        fork_ctx_act_norm,
        fork_a_act_norm,
        fork_b_act_norm,
        tr_fork_idx,
        device=device,
        epochs=args.wm_epochs,
        jit_h_copies=jit_h_copies,
        jit_c_copies=jit_c_copies,
        frame_to_tr_idx=frame_to_tr_idx,
    )
    wm_pj_path = run_dir / "g1_dual_jepa_v7_photojitter_wm.safetensors"
    safetensors_save(
        {k: v.detach().cpu().contiguous() for k, v in jepa_pj_model.state_dict().items() if not k.startswith("backbone.")},
        str(wm_pj_path),
    )
    wm_pj_sha = sha256_file(wm_pj_path)

    # 2. Stage 1 Zero-Shot 3-Domain Evaluation on held-out `3100..3119` across all 3 arms!
    s1_eval = evaluate_stage1_domains_7b(
        {
            "g1_dual_raw_zeroaug": raw_model,
            "g1_dual_jepa_v7_zeroaug": jepa_za_model,
            "g1_dual_jepa_v7_photojitter": jepa_pj_model,
        },
        demos_npz["head_rgb"],
        demos_npz["chest_rgb"],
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

    # 3. Train 3 Strictly Same-Init (`REM-P4-3`) Equal-SNR Flow Policies with Exact 2x Sample Parity
    p_raw, sha_raw = train_equal_snr_flow_policy_7b(
        "g1_dual_raw_zeroaug",
        raw_model,
        demo_h_tok,
        demo_c_tok,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        run_dir,
        device=device,
        epochs=args.policy_epochs,
        use_view_dropout_parity_half=False,
    )
    p_za, sha_za = train_equal_snr_flow_policy_7b(
        "g1_dual_jepa_v7_zeroaug",
        jepa_za_model,
        demo_h_tok,
        demo_c_tok,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        run_dir,
        device=device,
        epochs=args.policy_epochs,
        use_view_dropout_parity_half=True,
    )
    p_pj, sha_pj = train_equal_snr_flow_policy_7b(
        "g1_dual_jepa_v7_photojitter",
        jepa_pj_model,
        demo_h_tok,
        demo_c_tok,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        run_dir,
        device=device,
        epochs=args.policy_epochs,
        use_view_dropout_parity_half=True,
        jit_h_copies=jit_h_copies,
        jit_c_copies=jit_c_copies,
        frame_to_tr_idx=frame_to_tr_idx,
    )

    assert sha_raw == sha_za == sha_pj, f"REM-P4-3 FAILED: {sha_raw} vs {sha_za} vs {sha_pj}"
    assert (
        p_raw["samples_per_epoch_2x_parity"]
        == p_za["samples_per_epoch_2x_parity"]
        == p_pj["samples_per_epoch_2x_parity"]
    ), "2x sample parity mismatch across arms!"
    print(
        f"[phase7b_train] REM-P4-3 + 2x PARITY VERIFIED across all 3 arms! "
        f"init_sha={sha_raw[:16]}... | samples/ep={p_raw['samples_per_epoch_2x_parity']}",
        flush=True,
    )

    def _strip_vecs(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("z_mean", "z_std", "p_mean", "p_std", "q01", "q99")}

    meta = {
        "status": "PASS",
        "dinov2_weights_sha256": jepa_za_model.backbone.weights_sha256,
        "train_seed_range": [WM_TRAIN_SEED_MIN, WM_TRAIN_SEED_MAX],
        "held_out_cal_val_seed_range": [CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX],
        "zero_blind_seed_overlap": True,
        "rem_p4_3_same_init_verified": True,
        "policy_init_checksum": sha_raw,
        "equal_snr_sigma": EQUAL_SNR_SIGMA,
        "samples_per_epoch_2x_parity": p_raw["samples_per_epoch_2x_parity"],
        "augmentation_declaration": {
            "g1_dual_raw_zeroaug": "Zero-Aug (0% photometric jitter, 0% occlusion, 0% visual_ood)",
            "g1_dual_jepa_v7_zeroaug": "Zero-Aug (20% View-Dropout only; 0% photometric jitter, 0% occlusion, 0% visual_ood)",
            "g1_dual_jepa_v7_photojitter": "20% View-Dropout + Mild-PhotoJitter (±15%* global uniform brightness/contrast/saturation ONLY; ZERO visual_ood waves/gradients/tint/gamma/clutter/noise, ZERO occlusion masks!)",
        },
        "action_scaler": act_scaler.to_dict(),
        "wm_artifacts": {
            "g1_dual_jepa_v7_zeroaug": {"path": str(wm_za_path), "bytes": wm_za_path.stat().st_size, "sha256": wm_za_sha},
            "g1_dual_jepa_v7_photojitter": {"path": str(wm_pj_path), "bytes": wm_pj_path.stat().st_size, "sha256": wm_pj_sha},
        },
        "stage1_train": {
            "g1_dual_jepa_v7_zeroaug": {k: v for k, v in s1_za.items() if k != "history"},
            "g1_dual_jepa_v7_photojitter": {k: v for k, v in s1_pj.items() if k != "history"},
        },
        "stage1_eval": s1_eval,
        "policies": {
            "g1_dual_raw_zeroaug": _strip_vecs(p_raw),
            "g1_dual_jepa_v7_zeroaug": _strip_vecs(p_za),
            "g1_dual_jepa_v7_photojitter": _strip_vecs(p_pj),
        },
        "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0,
    }
    (run_dir / "phase7b_stage1_and_policy_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[phase7b_train] ALL DONE! peak_vram={meta['peak_torch_vram_mib']} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
