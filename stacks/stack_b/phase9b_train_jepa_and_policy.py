#!/usr/bin/env python3
"""Phase 9B Step 9B-1: Train CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo + Style Jitter) + Fair 3-Arm Flow.

Strictly reuses immutable Phase 7B demos/forks READ-ONLY + paired MuJoCo 3D BG-Rand renders (`3000..3099` train,
`3100..3119` held-out val forks), writing ONLY under `/scratch/embodied/runs/stack_b_phase9b/`:
  1. Frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`): hard-asserted bit-identical before & after training.
  2. Strict zero-leakage split:
       - `3000..3099`: WM + MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo + Flow Policy + ActionStandardScaler + Equal-SNR ONLY
         (`forbid_cal_val=True` hard-asserted!).
       - `3100..3119`: Held-out val, Act-to-BG SNR, Fork-Rank BG-Swap, & dual-channel closed-loop safety calibration ONLY!
       - `8000..8023` & `8100..8111`: ZERO overlap hard-asserted!
  3. Zero-Leakage Orthogonal Global-Photo (`apply_orthogonal_global_photo_9b`):
       - Strictly global per-channel scalar brightness `[0.76, 1.26]`, contrast `[0.78, 1.26]`, saturation `[0.72, 1.28]`,
         and mild warmth/tint `[0.90, 1.10]` ONLY — ZERO sinusoidal waves, ZERO directional gradients, ZERO Gaussian noise,
         ZERO margin shapes/clutter, ZERO occlusion cutouts!
  4. Fair 3-Arm Scientific Comparison (`ARM_NAMES_9B`, `REM-P4-3` bit-identical Flow init, `Equal-SNR = 0.0800`, `2x` parity):
       - Arm 1 (`g1_dual_raw_bg_photo_v9`): Frozen `DINOv2-Small` Raw (`0` WM) trained on the EXACT SAME MuJoCo 3D BG-Rand +
         Zero-Leakage Global-Photo Flow dataset!
       - Arm 2 (`g1_dual_jepa_v9_zeroaug`): Zero-Aug Dual-Cam JEPA-v9 (pure-delta `Δz` IDM, clean static BG — direct ablation!).
       - Arm 3 (`g1_dual_jepa_v9_cali_bg_photo`): Dual-Cam CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo +
         Cross-BG & Cross-Photo CALI Equivalence + mild token-space style jitter `[0.90, 1.10]` + `Δz` IDM + `20%` View-Dropout).
  5. Mandatory Anti-Background-Override Verification Probes persisted to JSON on held-out `3100..3119` (`n=80` val forks):
       - `Act-to-BG SNR` across all 3 arms!
       - `Fork-Rank Geometry Preservation under BG-Swap` across all 3 arms!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase8b_mujoco_bg import MUJOCO_BG_RAND_SPEC  # noqa: E402
from phase8b_train_jepa_and_policy import (  # noqa: E402
    apply_dual_domain_batch,
    build_demo_windows,
    extract_single_cam_tokens_batched,
)
from phase9b_dinov2_jepa_v9 import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_9B,
    CAL_VAL_SEED_MAX,
    CAL_VAL_SEED_MIN,
    DEFAULT_DINOV2_DIR,
    DEFAULT_PHASE9B_DIR,
    EMBED_DIM,
    EVAL_DOMAINS,
    HISTORY_SIZE,
    IMMUTABLE_PHASE7B_DIR,
    IMMUTABLE_PHASE8B_DIR,
    ORTHOGONAL_GLOBAL_PHOTO_SPEC_9B,
    PROPRIO_DIM,
    ROLLOUT_K,
    WM_TRAIN_SEED_MAX,
    WM_TRAIN_SEED_MIN,
    ActionStandardScaler,
    DualViewG1Dinov2JEPAv9,
    G1NavReachFlowPolicy,
    SIGReg,
    apply_orthogonal_global_photo_with_params_9b,
    assert_no_blind_seed_leakage_9b,
    compute_act_to_bg_snr,
    compute_fork_diff_loss,
    compute_fork_rank_bg_swap_preservation,
    compute_latent_health,
    module_state_checksum,
    norm_q01_q99,
    ridge_probe_r2,
    sample_orthogonal_global_photo_params_9b,
    set_all_seeds,
    sha256_file,
)

POLICY_INIT_SEED_9B = 9092026
WM_INIT_SEED_9B = 9090
EQUAL_SNR_SIGMA = 0.08
CHUNK_SIZE = 4
VIEW_DROPOUT_P = 0.20
LAMBDA_CALI_BG = 0.45
LAMBDA_CALI_PRED = 0.70
LAMBDA_CALI_PHOTO = 0.40
LAMBDA_CALI_PHOTO_PRED = 0.55
SIGREG_WEIGHT = 0.010


@torch.no_grad()
def extract_orthogonal_photo_train_tokens(
    backbone: Any,
    base_head_tr: np.ndarray,
    base_chest_tr: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    ep_seeds: np.ndarray,
    tr_ep_ids: Sequence[int],
    frame_to_tr_idx: np.ndarray,
    *,
    rng_seed_offset: int,
    device: torch.device,
    batch_size: int = 96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply deterministic episode-consistent zero-leakage global-photo transform on train split (`3000..3099`) & extract frozen DINOv2 tokens."""
    assert_no_blind_seed_leakage_9b([int(ep_seeds[e]) for e in tr_ep_ids], enforce_train_pool=True, forbid_cal_val=True)
    n_tr = len(base_head_tr)
    h_photo = np.empty_like(base_head_tr)
    c_photo = np.empty_like(base_chest_tr)

    for ep in tr_ep_ids:
        seed = int(ep_seeds[ep])
        s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
        # Episode-consistent strictly global scalar photometric parameters (temporally coherent across episode!)
        rng_h = np.random.default_rng(rng_seed_offset + seed * 37)
        rng_c = np.random.default_rng(rng_seed_offset + 50000 + seed * 37)
        params_h = sample_orthogonal_global_photo_params_9b(rng_h)
        # Mild correlated chest params (shared ambient warmth/brightness with small camera exposure offset)
        params_c = sample_orthogonal_global_photo_params_9b(rng_c)
        params_c["brightness"] = float(np.clip(0.70 * params_h["brightness"] + 0.30 * params_c["brightness"], 0.76, 1.26))
        params_c["tint_rgb"] = tuple(
            float(np.clip(0.70 * params_h["tint_rgb"][ch] + 0.30 * params_c["tint_rgb"][ch], 0.90, 1.10))
            for ch in range(3)
        )
        for t in range(L):
            tr_i = int(frame_to_tr_idx[s0 + t])
            assert tr_i >= 0, "Photo augmentation hit non-train frame!"
            h_photo[tr_i] = apply_orthogonal_global_photo_with_params_9b(base_head_tr[tr_i], params_h)
            c_photo[tr_i] = apply_orthogonal_global_photo_with_params_9b(base_chest_tr[tr_i], params_c)

    h_tok = extract_single_cam_tokens_batched(backbone, h_photo, device=device, batch_size=batch_size)
    c_tok = extract_single_cam_tokens_batched(backbone, c_photo, device=device, batch_size=batch_size)
    del h_photo, c_photo
    return h_tok, c_tok


def train_jepa_v9_stage1(
    arm_label: str,
    model: DualViewG1Dinov2JEPAv9,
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
    lambda_cali_bg: float = LAMBDA_CALI_BG,
    lambda_cali_pred: float = LAMBDA_CALI_PRED,
    lambda_cali_photo: float = LAMBDA_CALI_PHOTO,
    lambda_cali_photo_pred: float = LAMBDA_CALI_PHOTO_PRED,
    bg_h_copies: Optional[List[np.ndarray]] = None,
    bg_c_copies: Optional[List[np.ndarray]] = None,
    photo_h_copies: Optional[List[np.ndarray]] = None,
    photo_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Train Dual-Camera CALI-JEPA-v9 (Pure-Delta IDM + Cross-BG + Cross-Photo CALI Equivalence + Style Jitter)."""
    use_cali_bg = (
        bg_h_copies is not None
        and bg_c_copies is not None
        and len(bg_h_copies) >= 2
        and frame_to_tr_idx is not None
    )
    use_cali_photo = (
        photo_h_copies is not None
        and photo_c_copies is not None
        and len(photo_h_copies) >= 1
        and frame_to_tr_idx is not None
    )
    bb_sha_before = module_state_checksum(model.backbone)
    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    params = model.trainable_wm_parameters()
    opt = torch.optim.AdamW(params, lr=3.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    n_demo_w = len(tr_f_wins)
    n_fork_tr = len(tr_fork_idx)
    rng = np.random.default_rng(9091)
    history = []
    use_bf16 = device.type == "cuda"
    tok_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Clean demo + fork tokens resident on GPU; BG & photo token pools on contiguous CPU bf16 for L4 VRAM headroom!
    demo_h_t = torch.from_numpy(demo_h_tok).to(device=device, dtype=tok_dtype)
    demo_c_t = torch.from_numpy(demo_c_tok).to(device=device, dtype=tok_dtype)
    demo_a_t = torch.from_numpy(demo_actions_norm).to(device=device, dtype=torch.float32)
    f_ctx_h_t = torch.from_numpy(fork_ctx_h).to(device=device, dtype=tok_dtype)
    f_ctx_c_t = torch.from_numpy(fork_ctx_c).to(device=device, dtype=tok_dtype)
    f_a_h_t = torch.from_numpy(fork_a_h).to(device=device, dtype=tok_dtype)
    f_a_c_t = torch.from_numpy(fork_a_c).to(device=device, dtype=tok_dtype)
    f_b_h_t = torch.from_numpy(fork_b_h).to(device=device, dtype=tok_dtype)
    f_b_c_t = torch.from_numpy(fork_b_c).to(device=device, dtype=tok_dtype)
    f_ctx_a_t = torch.from_numpy(fork_ctx_act_norm).to(device=device, dtype=torch.float32)
    f_a_a_t = torch.from_numpy(fork_a_act_norm).to(device=device, dtype=torch.float32)
    f_b_a_t = torch.from_numpy(fork_b_act_norm).to(device=device, dtype=torch.float32)

    bg_h_t_list: Optional[List[torch.Tensor]] = None
    bg_c_t_list: Optional[List[torch.Tensor]] = None
    if use_cali_bg:
        assert bg_h_copies is not None and bg_c_copies is not None
        bg_h_t_list = [torch.from_numpy(arr).to(dtype=tok_dtype).contiguous() for arr in bg_h_copies]
        bg_c_t_list = [torch.from_numpy(arr).to(dtype=tok_dtype).contiguous() for arr in bg_c_copies]

    photo_h_t_list: Optional[List[torch.Tensor]] = None
    photo_c_t_list: Optional[List[torch.Tensor]] = None
    if use_cali_photo:
        assert photo_h_copies is not None and photo_c_copies is not None
        photo_h_t_list = [torch.from_numpy(arr).to(dtype=tok_dtype).contiguous() for arr in photo_h_copies]
        photo_c_t_list = [torch.from_numpy(arr).to(dtype=tok_dtype).contiguous() for arr in photo_c_copies]

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        model.backbone.eval()
        perm_d = rng.permutation(n_demo_w)
        perm_f = tr_fork_idx[rng.permutation(n_fork_tr)]

        l_tot, l_k4, l_fdiff, l_sig, l_idm, l_vc, l_anc = [], [], [], [], [], [], []
        l_cbg, l_cpred, l_cph, l_cphp, cos_b12, cos_ph = [], [], [], [], [], []
        n_steps = max(1, n_demo_w // batch_size)
        for step in range(n_steps):
            d_ids = perm_d[step * batch_size : (step + 1) * batch_size]
            f_start = (step * fork_batch_size) % max(1, n_fork_tr - fork_batch_size)
            f_ids = perm_f[f_start : f_start + fork_batch_size]

            fw = tr_f_wins[d_ids]
            aw = tr_a_wins[d_ids]
            bh, bt = fw.shape
            fw_g = torch.from_numpy(fw).to(device=device, dtype=torch.long)
            aw_g = torch.from_numpy(aw).to(device=device, dtype=torch.long)
            f_ids_g = torch.from_numpy(f_ids).to(device=device, dtype=torch.long)

            h_tok = demo_h_t[fw_g]
            c_tok = demo_c_t[fw_g]
            act_win = demo_a_t[aw_g]

            fh_ctx = f_ctx_h_t[f_ids_g]
            fc_ctx = f_ctx_c_t[f_ids_g]
            fh_a = f_a_h_t[f_ids_g]
            fc_a = f_a_c_t[f_ids_g]
            fh_b = f_b_h_t[f_ids_g]
            fc_b = f_b_c_t[f_ids_g]

            fa_ctx = f_ctx_a_t[f_ids_g]
            fa_a = f_a_a_t[f_ids_g]
            fa_b = f_b_a_t[f_ids_g]

            h_bg1 = c_bg1 = h_bg2 = c_bg2 = None
            h_ph = c_ph = None
            fw_tr_t = None
            if use_cali_bg or use_cali_photo:
                assert frame_to_tr_idx is not None
                fw_tr = frame_to_tr_idx[fw]
                assert int(fw_tr.min()) >= 0, "CALI-v9 lookup hit non-train frame index!"
                fw_tr_t = torch.from_numpy(fw_tr.reshape(-1)).long()

            if use_cali_bg:
                assert bg_h_t_list is not None and bg_c_t_list is not None and fw_tr_t is not None
                pair_idx = rng.choice(len(bg_h_t_list), size=2, replace=False)
                b1, b2 = int(pair_idx[0]), int(pair_idx[1])
                h_bg1 = bg_h_t_list[b1].index_select(0, fw_tr_t).view(bh, bt, *bg_h_t_list[b1].shape[1:]).to(device, non_blocking=True)
                c_bg1 = bg_c_t_list[b1].index_select(0, fw_tr_t).view(bh, bt, *bg_c_t_list[b1].shape[1:]).to(device, non_blocking=True)
                h_bg2 = bg_h_t_list[b2].index_select(0, fw_tr_t).view(bh, bt, *bg_h_t_list[b2].shape[1:]).to(device, non_blocking=True)
                c_bg2 = bg_c_t_list[b2].index_select(0, fw_tr_t).view(bh, bt, *bg_c_t_list[b2].shape[1:]).to(device, non_blocking=True)

            if use_cali_photo:
                assert photo_h_t_list is not None and photo_c_t_list is not None and fw_tr_t is not None
                p_idx = int(rng.integers(0, len(photo_h_t_list)))
                h_ph = photo_h_t_list[p_idx].index_select(0, fw_tr_t).view(bh, bt, *photo_h_t_list[p_idx].shape[1:]).to(device, non_blocking=True)
                c_ph = photo_c_t_list[p_idx].index_select(0, fw_tr_t).view(bh, bt, *photo_c_t_list[p_idx].shape[1:]).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                zh, zc, zh_anc, zc_anc = model.encode_views_from_tokens(h_tok, c_tok)
                z_both = model.fuse_view_latents(zh, zc)

                u_vd = torch.rand((bh,), device=device)
                drop_h = (u_vd < view_dropout_p).unsqueeze(1).expand(bh, bt)
                drop_c = ((u_vd >= view_dropout_p) & (u_vd < 2.0 * view_dropout_p)).unsqueeze(1).expand(bh, bt)
                z_in = model.fuse_view_latents(zh, zc, drop_head_mask=drop_h, drop_chest_mask=drop_c)

                all_true = torch.ones((bh, bt), device=device, dtype=torch.bool)
                z_only_c = model.fuse_view_latents(zh, zc, drop_head_mask=all_true)
                z_only_h = model.fuse_view_latents(zh, zc, drop_chest_mask=all_true)
                loss_vc = 0.5 * (F.mse_loss(z_only_c, z_both.detach()) + F.mse_loss(z_only_h, z_both.detach()))

                loss_anc = 0.5 * (
                    (1.0 - F.cosine_similarity(zh, zh_anc.detach(), dim=-1)).mean()
                    + (1.0 - F.cosine_similarity(zc, zc_anc.detach(), dim=-1)).mean()
                )

                z_ctx_clean = z_in[:, :HISTORY_SIZE, :]
                z_tgt_clean = z_both[:, HISTORY_SIZE:, :]
                z_pred_k = model.rollout_k_steps(z_ctx_clean, act_win)
                loss_k4 = F.mse_loss(z_pred_k, z_tgt_clean.detach())

                idm_pred_d = model.predict_idm_delta(z_in[:, HISTORY_SIZE - 1], z_both[:, HISTORY_SIZE])
                loss_idm_d = F.mse_loss(idm_pred_d, act_win[:, HISTORY_SIZE - 1])

                # Arm 3 ONLY: Cross-BG + Cross-Photo CALI Equivalence + mild token-space style jitter [0.90, 1.10]!
                loss_cali_bg = torch.tensor(0.0, device=device)
                loss_cali_pred = torch.tensor(0.0, device=device)
                loss_idm_cross = torch.tensor(0.0, device=device)
                cos_12_val = 1.0
                if use_cali_bg:
                    assert h_bg1 is not None and c_bg1 is not None and h_bg2 is not None and c_bg2 is not None
                    loss_cali_bg, loss_cali_pred, loss_idm_cross, _, c_met = model.compute_cali_cross_bg_step(
                        zh,
                        zc,
                        z_both,
                        h_bg1,
                        c_bg1,
                        h_bg2,
                        c_bg2,
                        act_win,
                        drop_head_mask=drop_h,
                        drop_chest_mask=drop_c,
                    )
                    cos_12_val = c_met["cos_bg1_vs_bg2"]

                loss_cali_photo = torch.tensor(0.0, device=device)
                loss_cali_photo_pred = torch.tensor(0.0, device=device)
                loss_idm_photo = torch.tensor(0.0, device=device)
                cos_ph_val = 1.0
                if use_cali_photo:
                    assert h_ph is not None and c_ph is not None
                    loss_cali_photo, loss_cali_photo_pred, loss_idm_photo, _, p_met = model.compute_cali_cross_photo_step(
                        zh,
                        zc,
                        z_both,
                        h_ph,
                        c_ph,
                        act_win,
                        h_tok_bg_ref=h_bg2,
                        c_tok_bg_ref=c_bg2,
                        drop_head_mask=drop_h,
                        drop_chest_mask=drop_c,
                    )
                    cos_ph_val = p_met["cos_photo_vs_clean"]

                # Counterfactual Dual-Cam Fork Branches A vs B (with CALI Pure-Delta IDM!)
                zf_ctx = model.encode_dual_tokens(fh_ctx, fc_ctx)
                zf_a = model.encode_dual_tokens(fh_a, fc_a)
                zf_b = model.encode_dual_tokens(fh_b, fc_b)

                act_seq_a = torch.cat([fa_ctx, fa_a], dim=1)
                act_seq_b = torch.cat([fa_ctx, fa_b], dim=1)
                pred_a = model.rollout_k_steps(zf_ctx, act_seq_a)
                pred_b = model.rollout_k_steps(zf_ctx, act_seq_b)

                loss_fdiff = compute_fork_diff_loss(pred_a, pred_b, zf_a, zf_b)
                loss_f_aux = 0.5 * (F.mse_loss(pred_a, zf_a.detach()) + F.mse_loss(pred_b, zf_b.detach()))
                idm_a = model.predict_idm_delta(zf_ctx[:, -1], zf_a[:, 0])
                idm_b = model.predict_idm_delta(zf_ctx[:, -1], zf_b[:, 0])
                loss_idm_f = 0.5 * (F.mse_loss(idm_a, fa_a[:, 0]) + F.mse_loss(idm_b, fa_b[:, 0]))

            # Keep SIGReg strictly in FP32 for Epps-Pulley numerical stability
            loss_sig_demo = sigreg(z_both.float().transpose(0, 1))
            zf_cat = torch.cat([zf_a[:, -1].float(), zf_b[:, -1].float()], dim=0).unsqueeze(0)
            loss_sig_fork = sigreg(zf_cat)

            loss = (
                1.00 * loss_k4.float()
                + 0.65 * loss_f_aux.float()
                + 0.90 * loss_fdiff.float()
                + sigreg_weight * (loss_sig_demo + loss_sig_fork)
                + 0.25 * (loss_idm_d.float() + loss_idm_f.float())
                + 0.30 * loss_vc.float()
                + 0.16 * loss_anc.float()
                + (
                    lambda_cali_bg * loss_cali_bg.float()
                    + lambda_cali_pred * loss_cali_pred.float()
                    + 0.20 * loss_idm_cross.float()
                    if use_cali_bg
                    else 0.0
                )
                + (
                    lambda_cali_photo * loss_cali_photo.float()
                    + lambda_cali_photo_pred * loss_cali_photo_pred.float()
                    + 0.18 * loss_idm_photo.float()
                    if use_cali_photo
                    else 0.0
                )
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()

            l_tot.append(float(loss.item()))
            l_k4.append(float(loss_k4.item()))
            l_fdiff.append(float(loss_fdiff.item()))
            l_sig.append(float((loss_sig_demo + loss_sig_fork).item()))
            l_idm.append(float((loss_idm_d + loss_idm_f + loss_idm_cross + loss_idm_photo).item()))
            l_vc.append(float(loss_vc.item()))
            l_anc.append(float(loss_anc.item()))
            l_cbg.append(float(loss_cali_bg.item()))
            l_cpred.append(float(loss_cali_pred.item()))
            l_cph.append(float(loss_cali_photo.item()))
            l_cphp.append(float(loss_cali_photo_pred.item()))
            cos_b12.append(float(cos_12_val))
            cos_ph.append(float(cos_ph_val))

        sched.step()
        rec = {
            "epoch": ep,
            "loss_total": round(float(np.mean(l_tot)), 5),
            "loss_k4": round(float(np.mean(l_k4)), 5),
            "loss_fork_diff": round(float(np.mean(l_fdiff)), 5),
            "loss_sigreg": round(float(np.mean(l_sig)), 5),
            "loss_idm_delta": round(float(np.mean(l_idm)), 5),
            "loss_view_consist": round(float(np.mean(l_vc)), 5),
            "loss_anchor": round(float(np.mean(l_anc)), 5),
            "loss_cali_bg": round(float(np.mean(l_cbg)), 5),
            "loss_cali_pred": round(float(np.mean(l_cpred)), 5),
            "loss_cali_photo": round(float(np.mean(l_cph)), 5),
            "loss_cali_photo_pred": round(float(np.mean(l_cphp)), 5),
            "cos_bg1_vs_bg2": round(float(np.mean(cos_b12)), 4),
            "cos_photo_vs_clean": round(float(np.mean(cos_ph)), 4),
        }
        history.append(rec)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"[stage1_{arm_label}] ep {ep:2d}/{epochs} | tot={rec['loss_total']:.4f} | k4={rec['loss_k4']:.4f} "
                f"| fdiff={rec['loss_fork_diff']:.4f} | idm_dz={rec['loss_idm_delta']:.4f} "
                f"| cali_bg={rec['loss_cali_bg']:.4f} cali_ph={rec['loss_cali_photo']:.4f} "
                f"(cos12={rec['cos_bg1_vs_bg2']:.3f}, cos_ph={rec['cos_photo_vs_clean']:.3f})",
                flush=True,
            )

    del demo_h_t, demo_c_t, demo_a_t, f_ctx_h_t, f_ctx_c_t, f_a_h_t, f_a_c_t, f_b_h_t, f_b_c_t, f_ctx_a_t, f_a_a_t, f_b_a_t
    if bg_h_t_list is not None:
        del bg_h_t_list, bg_c_t_list
    if photo_h_t_list is not None:
        del photo_h_t_list, photo_c_t_list
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bb_sha_after = module_state_checksum(model.backbone)
    assert bb_sha_before == bb_sha_after, f"CRITICAL: Frozen DINOv2-Small mutated during {arm_label}!"
    return {
        "arm_label": arm_label,
        "epochs": epochs,
        "sigreg_weight": sigreg_weight,
        "view_dropout_p": view_dropout_p,
        "pure_delta_idm_used": True,
        "cali_cross_bg_used": use_cali_bg,
        "cali_cross_photo_used": use_cali_photo,
        "token_style_jitter_range": list(model.token_style_jitter_range) if use_cali_photo else [1.0, 1.0],
        "lambda_cali_bg": lambda_cali_bg if use_cali_bg else 0.0,
        "lambda_cali_pred": lambda_cali_pred if use_cali_bg else 0.0,
        "lambda_cali_photo": lambda_cali_photo if use_cali_photo else 0.0,
        "lambda_cali_photo_pred": lambda_cali_photo_pred if use_cali_photo else 0.0,
        "final_loss_cali_bg": history[-1]["loss_cali_bg"] if history else 0.0,
        "final_loss_cali_pred": history[-1]["loss_cali_pred"] if history else 0.0,
        "final_loss_cali_photo": history[-1]["loss_cali_photo"] if history else 0.0,
        "final_loss_cali_photo_pred": history[-1]["loss_cali_photo_pred"] if history else 0.0,
        "final_cos_bg1_vs_bg2": history[-1]["cos_bg1_vs_bg2"] if history else 1.0,
        "final_cos_photo_vs_clean": history[-1]["cos_photo_vs_clean"] if history else 1.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "backbone_checksum_verified": bb_sha_after,
        "history": history,
    }


@torch.no_grad()
def evaluate_stage1_domains_and_anti_bg_probes_9b(
    models: Dict[str, DualViewG1Dinov2JEPAv9],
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
    val_forks_bg_npz: Dict[str, np.ndarray],
    act_scaler: ActionStandardScaler,
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-shot Stage 1 evaluation on held-out `3100..3119` + Mandatory Anti-BG-Override Probes (`Act-to-BG SNR` & `Fork-Rank`)."""
    for m in models.values():
        m.eval()

    tr_frame_ids = np.concatenate(
        [np.arange(demo_ep_starts[e], demo_ep_starts[e] + demo_ep_lengths[e]) for e in tr_ep_ids]
    )
    va_frame_ids = np.concatenate(
        [np.arange(demo_ep_starts[e], demo_ep_starts[e] + demo_ep_lengths[e]) for e in va_ep_ids]
    )
    va_frame_seeds = np.concatenate(
        [np.full(demo_ep_lengths[e], demo_ep_seeds[e], dtype=np.int32) for e in va_ep_ids]
    )
    y_tr = demo_rel_goal[tr_frame_ids]
    y_va = demo_rel_goal[va_frame_ids]

    backbone = next(iter(models.values())).backbone
    tr_h_tok = extract_single_cam_tokens_batched(backbone, demo_head_rgb[tr_frame_ids], device=device)
    tr_c_tok = extract_single_cam_tokens_batched(backbone, demo_chest_rgb[tr_frame_ids], device=device)

    def encode_tok_pairs(m: DualViewG1Dinov2JEPAv9, ht: np.ndarray, ct: np.ndarray) -> np.ndarray:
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

    by_domain: Dict[str, Any] = {}
    for dom in EVAL_DOMAINS:
        va_h_dom, va_c_dom = apply_dual_domain_batch(
            demo_head_rgb[va_frame_ids], demo_chest_rgb[va_frame_ids], dom, va_frame_seeds
        )
        va_h_tok = extract_single_cam_tokens_batched(backbone, va_h_dom, device=device)
        va_c_tok = extract_single_cam_tokens_batched(backbone, va_c_dom, device=device)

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

        by_domain[dom] = dom_res
        r1 = dom_res["g1_dual_raw_bg_photo_v9"]
        r2 = dom_res["g1_dual_jepa_v9_zeroaug"]
        r3 = dom_res["g1_dual_jepa_v9_cali_bg_photo"]
        print(
            f"[stage1_eval_9b] {dom:17s} | "
            f"Raw+BG+Ph R2={r1['probe_rel_goal_3d']['mean_r2']:.4f} cos={r1['cosine_vs_clean']:.4f} | "
            f"JEPA-ZA R2={r2['probe_rel_goal_3d']['mean_r2']:.4f} cos={r2['cosine_vs_clean']:.4f} fork={r2['fork_branch_match_pair_acc']*100:.1f}% | "
            f"CALI-v9 R2={r3['probe_rel_goal_3d']['mean_r2']:.4f} cos={r3['cosine_vs_clean']:.4f} fork={r3['fork_branch_match_pair_acc']*100:.1f}%",
            flush=True,
        )

    assert_no_blind_seed_leakage_9b(val_forks_bg_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)
    nf_bg = len(val_forks_bg_npz["ep_seeds"])

    bg_toks: Dict[str, np.ndarray] = {}
    for key in (
        "ctx_h0", "ctx_c0", "ctx_h1", "ctx_c1",
        "a_h0", "a_c0", "a_h1", "a_c1", "a_h2", "a_c2",
        "b_h0", "b_c0", "b_h1", "b_c1", "b_h2", "b_c2",
    ):
        bg_toks[key] = extract_single_cam_tokens_batched(backbone, val_forks_bg_npz[key], device=device)

    bg_ctx_a = act_scaler.transform(val_forks_bg_npz["ctx_act"])
    bg_a_a = act_scaler.transform(val_forks_bg_npz["a_act"])
    bg_b_a = act_scaler.transform(val_forks_bg_npz["b_act"])
    bg_act_seq_a = torch.from_numpy(np.concatenate([bg_ctx_a, bg_a_a], axis=1)).to(device)
    bg_act_seq_b = torch.from_numpy(np.concatenate([bg_ctx_a, bg_b_a], axis=1)).to(device)

    anti_bg_probes: Dict[str, Any] = {}
    for arm_name, m in models.items():
        def _enc_seq(hk: str, ck: str, seq_len: int) -> np.ndarray:
            ht = bg_toks[hk].reshape(-1, 257, 384)
            ct = bg_toks[ck].reshape(-1, 257, 384)
            return encode_tok_pairs(m, ht, ct).reshape(nf_bg, seq_len, EMBED_DIM)

        z_ctx0 = _enc_seq("ctx_h0", "ctx_c0", HISTORY_SIZE)
        z_ctx1 = _enc_seq("ctx_h1", "ctx_c1", HISTORY_SIZE)
        z_a0 = _enc_seq("a_h0", "a_c0", ROLLOUT_K)
        z_a1 = _enc_seq("a_h1", "a_c1", ROLLOUT_K)
        z_a2 = _enc_seq("a_h2", "a_c2", ROLLOUT_K)
        z_b0 = _enc_seq("b_h0", "b_c0", ROLLOUT_K)
        z_b1 = _enc_seq("b_h1", "b_c1", ROLLOUT_K)
        z_b2 = _enc_seq("b_h2", "b_c2", ROLLOUT_K)

        snr_res = compute_act_to_bg_snr(z_a0, z_b0, z_a1, z_a2, z_b1, z_b2)

        pa0 = pb0 = pa1 = pb1 = None
        if not m.raw_control:
            pa0 = m.rollout_k_steps(torch.from_numpy(z_ctx0).to(device), bg_act_seq_a).cpu().numpy()
            pb0 = m.rollout_k_steps(torch.from_numpy(z_ctx0).to(device), bg_act_seq_b).cpu().numpy()
            pa1 = m.rollout_k_steps(torch.from_numpy(z_ctx1).to(device), bg_act_seq_a).cpu().numpy()
            pb1 = m.rollout_k_steps(torch.from_numpy(z_ctx1).to(device), bg_act_seq_b).cpu().numpy()

        rank_res = compute_fork_rank_bg_swap_preservation(
            z_ctx0, z_a0, z_b0, z_ctx1, z_a1, z_b1, z_a2, z_b2,
            pred_a_clean=pa0, pred_b_clean=pb0, pred_a_bg1=pa1, pred_b_bg1=pb1,
        )
        anti_bg_probes[arm_name] = {"act_to_bg_snr": snr_res, "fork_rank_bg_swap": rank_res}
        wm_str = ""
        if "wm_rollout_fork_ranking" in rank_res:
            wr = rank_res["wm_rollout_fork_ranking"]
            wm_str = (
                f" | crossBG_fork_acc={wr['cross_bg1_to_unseen_bg2_fork_pair_acc']*100:.1f}% "
                f"asym_acc={wr['asymmetric_action_beats_same_bg_acc']*100:.1f}% "
                f"margin_rho={wr['margin_rank_spearman_clean_vs_cross_bg2']:.3f}"
            )
        print(
            f"[anti_bg_probe_9b] {arm_name:28s} | Act-to-BG SNR={snr_res['ratio_of_means_act_to_bg_snr']:.3f} "
            f"(cos_bg={snr_res['mean_same_state_bg_cos_clean_vs_unseen']:.3f}) | "
            f"repr_rho={rank_res['repr_pairwise_dist_spearman_clean_vs_unseen_bg1']:.3f} "
            f"top1_ret={rank_res['cross_bg_2n_top1_retrieval_acc']*100:.1f}%{wm_str}",
            flush=True,
        )

    return {"by_domain": by_domain, "anti_background_override_probes_3100_3119": anti_bg_probes}


def train_equal_snr_flow_policy_9b(
    arm_name: str,
    enc_model: DualViewG1Dinov2JEPAv9,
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
    aug_h_copies: Optional[List[np.ndarray]] = None,
    aug_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], str]:
    """Train Equal-SNR Rectified Flow Policy with strict REM-P4-3 bit-identical init + 2x sample parity + frozen encoder."""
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
            zs.append(
                enc_model.encode_dual_tokens(hb, cb, drop_head_mask=dh, drop_chest_mask=dc).float().cpu().numpy()
            )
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

    # Exact 2x Sample Parity second-half pool:
    #   - Arm 1 (`g1_dual_raw_bg_photo_v9`): 2nd half = EXACT SAME MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo pool!
    #   - Arm 2 (`g1_dual_jepa_v9_zeroaug`): 2nd half = 20% view-dropped clean static-BG latents
    #   - Arm 3 (`g1_dual_jepa_v9_cali_bg_photo`): 2nd half = EXACT SAME MuJoCo 3D BG-Rand + Global-Photo pool + 20% view-drop
    parity_zp_pool: List[np.ndarray] = []
    parity_zc_pool: List[np.ndarray] = []
    rng_vd = np.random.default_rng(9099)

    def _sample_ep_drop_modes(n_frames: int) -> np.ndarray:
        modes = np.zeros(n_frames, dtype=np.int32)
        for ep in tr_ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            u = float(rng_vd.random())
            if u < VIEW_DROPOUT_P:
                modes[s0 : s0 + L] = 1
            elif u < 2.0 * VIEW_DROPOUT_P:
                modes[s0 : s0 + L] = 2
        return modes

    if aug_h_copies is not None and aug_c_copies is not None and frame_to_tr_idx is not None:
        tr_global_ids = np.where(frame_to_tr_idx >= 0)[0]
        for k_c in range(len(aug_h_copies)):
            z_full_b = np.zeros_like(z_frames_clean)
            if use_view_dropout_parity_half and not enc_model.raw_control:
                dm = _sample_ep_drop_modes(len(demo_h_tok))
                dm_tr = dm[tr_global_ids]
                z_tr_b = encode_pairs(aug_h_copies[k_c], aug_c_copies[k_c], drop_mode=dm_tr)
            else:
                z_tr_b = encode_pairs(aug_h_copies[k_c], aug_c_copies[k_c], drop_mode=None)
            z_full_b[tr_global_ids] = z_tr_b[frame_to_tr_idx[tr_global_ids]]
            zp_b, zc_b, _, _ = build_split_from_z(z_full_b, tr_ep_ids)
            parity_zp_pool.append(((zp_b - z_mean) / z_std).astype(np.float32))
            parity_zc_pool.append(((zc_b - z_mean) / z_std).astype(np.float32))
    elif use_view_dropout_parity_half and not enc_model.raw_control:
        for _ in range(3):
            dm = _sample_ep_drop_modes(len(demo_h_tok))
            z_vd = encode_pairs(demo_h_tok, demo_c_tok, drop_mode=dm)
            zp_v, zc_v, _, _ = build_split_from_z(z_vd, tr_ep_ids)
            parity_zp_pool.append(((zp_v - z_mean) / z_std).astype(np.float32))
            parity_zc_pool.append(((zc_v - z_mean) / z_std).astype(np.float32))
    else:
        parity_zp_pool.append(tr_zp_c_s)
        parity_zc_pool.append(tr_zc_c_s)

    # STRICT REM-P4-3 BIT-IDENTICAL FLOW POLICY INITIALIZATION!
    set_all_seeds(POLICY_INIT_SEED_9B)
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
        gen = torch.Generator().manual_seed(POLICY_INIT_SEED_9B + ep * 37)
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

    out_dir.mkdir(parents=True, exist_ok=True)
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
        "mujoco_bg_and_photo_flow_used": bool(aug_h_copies is not None),
        "num_aug_parity_copies": len(aug_h_copies) if aug_h_copies is not None else 0,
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
    parser = argparse.ArgumentParser(description="Train Phase 9B Dual-Cam CALI-JEPA-v9 (3 Fair Arms) + REM-P4-3 Flow Policies")
    parser.add_argument("--data-dir", default=str(IMMUTABLE_PHASE7B_DIR))
    parser.add_argument("--bg-dir", default="", help="Directory containing phase8b_train_bg_pairs_224.npz & phase8b_val_forks_bg_swap_224.npz (defaults to --out-dir, fallback immutable Phase 8B dir).")
    parser.add_argument("--out-dir", default=str(DEFAULT_PHASE9B_DIR))
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=85)
    parser.add_argument("--lambda-cali-bg", type=float, default=LAMBDA_CALI_BG)
    parser.add_argument("--lambda-cali-pred", type=float, default=LAMBDA_CALI_PRED)
    parser.add_argument("--lambda-cali-photo", type=float, default=LAMBDA_CALI_PHOTO)
    parser.add_argument("--lambda-cali-photo-pred", type=float, default=LAMBDA_CALI_PHOTO_PRED)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bg_dir = Path(args.bg_dir) if args.bg_dir else out_dir
    if not (bg_dir / "phase8b_train_bg_pairs_224.npz").is_file() and (IMMUTABLE_PHASE8B_DIR / "phase8b_train_bg_pairs_224.npz").is_file():
        bg_dir = IMMUTABLE_PHASE8B_DIR

    demos_path = data_dir / "g1_phase7b_dual_demos_224.npz"
    forks_path = data_dir / "g1_phase7b_dual_forks_224.npz"
    train_bg_path = bg_dir / "phase8b_train_bg_pairs_224.npz"
    val_forks_bg_path = bg_dir / "phase8b_val_forks_bg_swap_224.npz"
    for p in (demos_path, forks_path, train_bg_path, val_forks_bg_path):
        assert p.is_file(), f"Missing required dataset: {p}"

    demos_npz = dict(np.load(demos_path))
    forks_npz = dict(np.load(forks_path))
    train_bg_npz = dict(np.load(train_bg_path))
    val_forks_bg_npz = dict(np.load(val_forks_bg_path))

    assert_no_blind_seed_leakage_9b(demos_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)
    assert_no_blind_seed_leakage_9b(forks_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)
    assert_no_blind_seed_leakage_9b(train_bg_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=True)
    assert_no_blind_seed_leakage_9b(val_forks_bg_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(
        f"[phase9b_train] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | "
        f"data_dir={data_dir} bg_dir={bg_dir} -> out_dir={out_dir}",
        flush=True,
    )

    ep_seeds = demos_npz["ep_seeds"]
    tr_ep_ids = [e for e in range(len(ep_seeds)) if WM_TRAIN_SEED_MIN <= int(ep_seeds[e]) <= WM_TRAIN_SEED_MAX]
    va_ep_ids = [e for e in range(len(ep_seeds)) if CAL_VAL_SEED_MIN <= int(ep_seeds[e]) <= CAL_VAL_SEED_MAX]
    assert len(tr_ep_ids) >= 90 and len(va_ep_ids) >= 18
    assert_no_blind_seed_leakage_9b([int(ep_seeds[e]) for e in tr_ep_ids], enforce_train_pool=True, forbid_cal_val=True)

    fork_seeds = forks_npz["ep_seeds"]
    tr_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if WM_TRAIN_SEED_MIN <= int(s) <= WM_TRAIN_SEED_MAX], dtype=np.int32)
    va_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if CAL_VAL_SEED_MIN <= int(s) <= CAL_VAL_SEED_MAX], dtype=np.int32)
    assert len(tr_fork_idx) >= 350 and len(va_fork_idx) >= 50
    assert_no_blind_seed_leakage_9b(fork_seeds[tr_fork_idx], enforce_train_pool=True, forbid_cal_val=True)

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

    # Instantiate 3 isomorphic Phase 9B models sharing exact frozen Apache-2.0 DINOv2-Small (`ae1e99fc...`)
    set_all_seeds(WM_INIT_SEED_9B)
    raw_model = DualViewG1Dinov2JEPAv9(raw_control=True, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    set_all_seeds(WM_INIT_SEED_9B)
    jepa_za_model = DualViewG1Dinov2JEPAv9(raw_control=False, view_dropout_p=VIEW_DROPOUT_P, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    set_all_seeds(WM_INIT_SEED_9B)
    jepa_cali_model = DualViewG1Dinov2JEPAv9(raw_control=False, view_dropout_p=VIEW_DROPOUT_P, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)
    wm_init_sha = module_state_checksum(jepa_za_model)
    assert wm_init_sha == module_state_checksum(jepa_cali_model), "Arm 2 & Arm 3 WM init must be bit-identical!"
    assert raw_model.backbone.weights_sha256 == jepa_za_model.backbone.weights_sha256 == jepa_cali_model.backbone.weights_sha256

    # Pre-extract frozen DINOv2-Small tokens once for clean demos + forks + K MuJoCo BG-Rand + 2x Zero-Leakage Global-Photo views!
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

    tr_frame_ids = train_bg_npz["tr_frame_ids"].astype(np.int32)
    expected_tr_ids = np.concatenate(
        [np.arange(demos_npz["ep_starts"][e], demos_npz["ep_starts"][e] + demos_npz["ep_lengths"][e]) for e in tr_ep_ids]
    ).astype(np.int32)
    assert np.array_equal(tr_frame_ids, expected_tr_ids), "Train BG pair frame alignment mismatch!"
    frame_to_tr_idx = np.full(len(demo_h_tok), -1, dtype=np.int32)
    frame_to_tr_idx[tr_frame_ids] = np.arange(len(tr_frame_ids), dtype=np.int32)

    k_bg_copies = int(train_bg_npz["head_rgb_bg"].shape[0])
    bg_h_copies, bg_c_copies = [], []
    for k_c in range(k_bg_copies):
        bg_h_copies.append(extract_single_cam_tokens_batched(bb, train_bg_npz["head_rgb_bg"][k_c], device=device))
        bg_c_copies.append(extract_single_cam_tokens_batched(bb, train_bg_npz["chest_rgb_bg"][k_c], device=device))

    # Deterministic Zero-Leakage Orthogonal Global-Photo views strictly on `3000..3099`:
    #   - Photo Copy 0: clean frames + global-photo
    #   - Photo Copy 1: MuJoCo 3D BG-Rand copy 0 + global-photo
    ph0_h, ph0_c = extract_orthogonal_photo_train_tokens(
        bb,
        demos_npz["head_rgb"][tr_frame_ids],
        demos_npz["chest_rgb"][tr_frame_ids],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        ep_seeds,
        tr_ep_ids,
        frame_to_tr_idx,
        rng_seed_offset=920000,
        device=device,
    )
    ph1_h, ph1_c = extract_orthogonal_photo_train_tokens(
        bb,
        train_bg_npz["head_rgb_bg"][0],
        train_bg_npz["chest_rgb_bg"][0],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        ep_seeds,
        tr_ep_ids,
        frame_to_tr_idx,
        rng_seed_offset=925000,
        device=device,
    )
    photo_h_copies = [ph0_h, ph1_h]
    photo_c_copies = [ph0_c, ph1_c]

    print(
        f"[phase9b_train] Pre-extracted frozen DINOv2-Small clean + {k_bg_copies}x MuJoCo BG-Rand + "
        f"{len(photo_h_copies)}x Zero-Leakage Global-Photo train tokens (strictly 3000..3099) in {time.perf_counter()-t_tok0:.1f}s",
        flush=True,
    )

    tr_f_wins, tr_a_wins = build_demo_windows(demos_npz["ep_starts"], demos_npz["ep_lengths"], tr_ep_ids)
    print(f"[phase9b_train] Demo K=4 train windows (strictly 3000..3099): {len(tr_f_wins)}", flush=True)

    # 1A. Train Arm 2: Zero-Aug Dual-Cam JEPA-v9 (Pure-Delta Δz IDM, clean static BG — direct ablation!)
    s1_za = train_jepa_v9_stage1(
        "g1_dual_jepa_v9_zeroaug",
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
        lambda_cali_bg=0.0,
        lambda_cali_pred=0.0,
        lambda_cali_photo=0.0,
        lambda_cali_photo_pred=0.0,
        bg_h_copies=None,
        bg_c_copies=None,
        photo_h_copies=None,
        photo_c_copies=None,
        frame_to_tr_idx=None,
    )
    wm_za_path = out_dir / "g1_dual_jepa_v9_zeroaug_wm.safetensors"
    safetensors_save(
        {k: v.detach().cpu().contiguous() for k, v in jepa_za_model.state_dict().items() if not k.startswith("backbone.")},
        str(wm_za_path),
    )
    wm_za_sha = sha256_file(wm_za_path)

    # 1B. Train Arm 3: Dual-Cam CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo + Cross-BG & Cross-Photo CALI + Style Jitter!)
    s1_cali = train_jepa_v9_stage1(
        "g1_dual_jepa_v9_cali_bg_photo",
        jepa_cali_model,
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
        lambda_cali_bg=args.lambda_cali_bg,
        lambda_cali_pred=args.lambda_cali_pred,
        lambda_cali_photo=args.lambda_cali_photo,
        lambda_cali_photo_pred=args.lambda_cali_photo_pred,
        bg_h_copies=bg_h_copies,
        bg_c_copies=bg_c_copies,
        photo_h_copies=photo_h_copies,
        photo_c_copies=photo_c_copies,
        frame_to_tr_idx=frame_to_tr_idx,
    )
    wm_cali_path = out_dir / "g1_dual_jepa_v9_cali_bg_photo_wm.safetensors"
    safetensors_save(
        {k: v.detach().cpu().contiguous() for k, v in jepa_cali_model.state_dict().items() if not k.startswith("backbone.")},
        str(wm_cali_path),
    )
    wm_cali_sha = sha256_file(wm_cali_path)

    # 2. Stage 1 Zero-Shot 3-Domain Eval + Mandatory Anti-BG-Override Probes (`Act-to-BG SNR` + `Fork-Rank BG-Swap`) on `3100..3119`!
    s1_eval = evaluate_stage1_domains_and_anti_bg_probes_9b(
        {
            "g1_dual_raw_bg_photo_v9": raw_model,
            "g1_dual_jepa_v9_zeroaug": jepa_za_model,
            "g1_dual_jepa_v9_cali_bg_photo": jepa_cali_model,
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
        val_forks_bg_npz,
        act_scaler,
        device=device,
    )

    # 3. Train 3 Fair REM-P4-3 Bit-Identical Init Equal-SNR Flow Policies with Exact 2x Sample Parity!
    #    Arm 1 (`g1_dual_raw_bg_photo_v9`) & Arm 3 (`g1_dual_jepa_v9_cali_bg_photo`) share the EXACT SAME BG-Rand + Global-Photo pool!
    shared_aug_h = bg_h_copies + photo_h_copies
    shared_aug_c = bg_c_copies + photo_c_copies

    p_raw, sha_raw = train_equal_snr_flow_policy_9b(
        "g1_dual_raw_bg_photo_v9",
        raw_model,
        demo_h_tok,
        demo_c_tok,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        out_dir,
        device=device,
        epochs=args.policy_epochs,
        use_view_dropout_parity_half=False,
        aug_h_copies=shared_aug_h,
        aug_c_copies=shared_aug_c,
        frame_to_tr_idx=frame_to_tr_idx,
    )
    p_za, sha_za = train_equal_snr_flow_policy_9b(
        "g1_dual_jepa_v9_zeroaug",
        jepa_za_model,
        demo_h_tok,
        demo_c_tok,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        out_dir,
        device=device,
        epochs=args.policy_epochs,
        use_view_dropout_parity_half=True,
        aug_h_copies=None,
        aug_c_copies=None,
        frame_to_tr_idx=None,
    )
    p_cali, sha_cali = train_equal_snr_flow_policy_9b(
        "g1_dual_jepa_v9_cali_bg_photo",
        jepa_cali_model,
        demo_h_tok,
        demo_c_tok,
        demos_npz["proprio_14d"],
        demos_npz["actions"],
        demos_npz["ep_starts"],
        demos_npz["ep_lengths"],
        tr_ep_ids,
        va_ep_ids,
        out_dir,
        device=device,
        epochs=args.policy_epochs,
        use_view_dropout_parity_half=True,
        aug_h_copies=shared_aug_h,
        aug_c_copies=shared_aug_c,
        frame_to_tr_idx=frame_to_tr_idx,
    )

    assert sha_raw == sha_za == sha_cali, f"REM-P4-3 FAILED: {sha_raw} vs {sha_za} vs {sha_cali}"
    assert (
        p_raw["samples_per_epoch_2x_parity"]
        == p_za["samples_per_epoch_2x_parity"]
        == p_cali["samples_per_epoch_2x_parity"]
    ), "2x sample parity mismatch across arms!"
    print(
        f"[phase9b_train] REM-P4-3 + 2x PARITY VERIFIED across all 3 arms! "
        f"init_sha={sha_raw[:16]}... | samples/ep={p_raw['samples_per_epoch_2x_parity']}",
        flush=True,
    )

    def _strip_vecs(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("z_mean", "z_std", "p_mean", "p_std", "q01", "q99")}

    meta = {
        "status": "PASS",
        "phase": "9B",
        "arm_names": list(ARM_NAMES_9B),
        "reused_immutable_phase7b_assets": {
            "demos_npz": str(demos_path),
            "demos_sha256": sha256_file(demos_path),
            "forks_npz": str(forks_path),
            "forks_sha256": sha256_file(forks_path),
        },
        "mujoco_bg_pair_assets": {
            "train_bg_pairs_npz": str(train_bg_path),
            "train_bg_pairs_sha256": sha256_file(train_bg_path),
            "val_forks_bg_swap_npz": str(val_forks_bg_path),
            "val_forks_bg_swap_sha256": sha256_file(val_forks_bg_path),
        },
        "dinov2_weights_sha256": jepa_za_model.backbone.weights_sha256,
        "train_seed_range": [WM_TRAIN_SEED_MIN, WM_TRAIN_SEED_MAX],
        "held_out_cal_val_seed_range": [CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX],
        "zero_blind_seed_overlap": True,
        "rem_p4_3_same_init_verified": True,
        "wm_init_checksum_arm2_arm3": wm_init_sha,
        "policy_init_checksum": sha_raw,
        "equal_snr_sigma": EQUAL_SNR_SIGMA,
        "samples_per_epoch_2x_parity": p_raw["samples_per_epoch_2x_parity"],
        "mujoco_bg_rand_spec": MUJOCO_BG_RAND_SPEC,
        "orthogonal_global_photo_spec": ORTHOGONAL_GLOBAL_PHOTO_SPEC_9B,
        "k_bg_train_copies": k_bg_copies,
        "k_photo_train_copies": len(photo_h_copies),
        "lambda_cali_bg": args.lambda_cali_bg,
        "lambda_cali_pred": args.lambda_cali_pred,
        "lambda_cali_photo": args.lambda_cali_photo,
        "lambda_cali_photo_pred": args.lambda_cali_photo_pred,
        "sigreg_weight": SIGREG_WEIGHT,
        "augmentation_declaration": {
            "g1_dual_raw_bg_photo_v9": "Dual-Cam Frozen DINOv2-Small Raw (0 WM) trained on the EXACT SAME MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo Flow dataset (fair control isolating CALI-JEPA-v9; ZERO 2D visual_ood waves/gradients/noise/clutter/occlusion!).",
            "g1_dual_jepa_v9_zeroaug": "Zero-Aug Dual-Cam JEPA-v9 (pure-delta Δz IDM + 20% View-Dropout ONLY; clean static MuJoCo background — direct ablation!).",
            "g1_dual_jepa_v9_cali_bg_photo": "Dual-Cam CALI-JEPA-v9 (MuJoCo 3D BG-Rand + Zero-Leakage Global-Photo + Cross-BG & Cross-Photo CALI Equivalence + mild token-space style jitter [0.90, 1.10] + pure-delta Δz IDM + 20% View-Dropout; ZERO visual_ood.py waves/clutter/occlusion!).",
        },
        "action_scaler": act_scaler.to_dict(),
        "wm_artifacts": {
            "g1_dual_jepa_v9_zeroaug": {"path": str(wm_za_path), "bytes": wm_za_path.stat().st_size, "sha256": wm_za_sha},
            "g1_dual_jepa_v9_cali_bg_photo": {"path": str(wm_cali_path), "bytes": wm_cali_path.stat().st_size, "sha256": wm_cali_sha},
        },
        "stage1_train": {
            "g1_dual_jepa_v9_zeroaug": {k: v for k, v in s1_za.items() if k != "history"},
            "g1_dual_jepa_v9_cali_bg_photo": {k: v for k, v in s1_cali.items() if k != "history"},
        },
        "stage1_eval": s1_eval,
        "policies": {
            "g1_dual_raw_bg_photo_v9": _strip_vecs(p_raw),
            "g1_dual_jepa_v9_zeroaug": _strip_vecs(p_za),
            "g1_dual_jepa_v9_cali_bg_photo": _strip_vecs(p_cali),
        },
        "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0,
    }
    (out_dir / "phase9b_stage1_and_policy_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[phase9b_train] ALL DONE! peak_vram={meta['peak_torch_vram_mib']} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
