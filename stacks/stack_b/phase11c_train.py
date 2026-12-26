#!/usr/bin/env python3
"""Phase 11C Step 11C-1: Train Subspace-Decoupled CALI-JEPA-v11 (`z_ctrl=128D`, `z_nuis=64D`) + 3-Arm Equal-SNR Flow.

Strictly reuses immutable Phase 7B demos/forks & Phase 10B `train_v10` paired MuJoCo 3D BG renders READ-ONLY,
writing ALL outputs ONLY under `/scratch/embodied/runs/phase11_c/`:
  1. Frozen Apache-2.0 `DINOv2-Small` (`ae1e99fc...`): hard-asserted bit-identical before & after training.
  2. Strict zero-leakage split (`3000..3099` train, `3100..3119` held-out val/cal, ZERO `8000..8023`/`8100..8111`).
  3. Fair 3-Arm Comparison (`ARM_NAMES_11C`, `z_ctrl=128D` strictly exposed to Flow & Monitor, Equal-SNR `0.08`):
       - `g1_raw_bg_photo_v11`
       - `g1_jepa_v11_zeroaug`
       - `g1_subspace_cali_v11`
  4. **Phase 10 Red-Team P2-3 Fix**: Exports WM weights via `export_inference_state_dict_stripped()`, hard-asserting
     ZERO `backbone.*`, `idm_head.*`, `nuis_head.*`, or `nuis_recon.*` keys on disk!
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

from phase6b_dinov2_jepa_v6 import SIGReg  # noqa: E402
from phase7b_dinov2_jepa_v7 import compute_fork_diff_loss  # noqa: E402
from phase8b_train_jepa_and_policy import (  # noqa: E402
    build_demo_windows,
    extract_single_cam_tokens_batched,
)
import phase9b_train_jepa_and_policy as _p9b_train_mod  # noqa: E402
from phase9b_train_jepa_and_policy import extract_orthogonal_photo_train_tokens  # noqa: E402
from phase10b_mujoco_bg import verify_v10_palette_disjointness  # noqa: E402
from phase11c_subspace_cali_jepa import (  # noqa: E402
    ACTION_DIM,
    ARM_NAMES_11C,
    CAL_VAL_SEED_MAX,
    CAL_VAL_SEED_MIN,
    DEFAULT_DINOV2_DIR,
    DEFAULT_PHASE11C_DIR,
    HISTORY_SIZE,
    IMMUTABLE_PHASE7B_DIR,
    PROPRIO_DIM,
    ROLLOUT_K,
    WM_TRAIN_SEED_MAX,
    WM_TRAIN_SEED_MIN,
    Z_CTRL_DIM,
    Z_NUIS_DIM,
    ActionStandardScaler,
    G1NavReachFlowPolicy,
    SubspaceCALIJEPAV11,
    assert_no_blind_seed_leakage_11c,
    compute_act_to_bg_snr,
    compute_cross_subspace_orthogonality_loss,
    compute_fork_rank_bg_swap_preservation,
    compute_latent_health,
    compute_subspace_effective_rank,
    is_training_only_wm_key_11c,
    module_state_checksum,
    norm_q01_q99,
    ridge_probe_r2,
    set_all_seeds,
    sha256_file,
)

POLICY_INIT_SEED_11C = 11102026
WM_INIT_SEED_11C = 11100
EQUAL_SNR_SIGMA = 0.08
CHUNK_SIZE = 4
VIEW_DROPOUT_P = 0.20
LAMBDA_CALI_BG_11C = 0.50
LAMBDA_CALI_PRED_11C = 0.70
LAMBDA_CALI_PHOTO_11C = 0.42
LAMBDA_CALI_PHOTO_PRED_11C = 0.55
LAMBDA_NUIS_RECON_11C = 0.20
LAMBDA_ORTHO_11C = 0.35
SIGREG_WEIGHT_11C = 0.025


def _device_supports_hw_bf16(device: torch.device) -> bool:
    """Return True only for native hardware bf16 GPUs (sm_80+: A100/L4/H100), NOT T4 emulation."""
    return bool(device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)


@torch.no_grad()
def _extract_single_cam_tokens_hw_amp(
    backbone: Any, rgb_arr: np.ndarray, device: torch.device, batch_size: int = 96
) -> np.ndarray:
    """Extract frozen DINOv2-Small `(..., 257, 384)` tokens using native bf16 (sm_80+) or native fp16 (T4)."""
    orig_shape = rgb_arr.shape[:-3]
    flat = rgb_arr.reshape(-1, *rgb_arr.shape[-3:])
    out_chunks = []
    amp_dtype = torch.bfloat16 if _device_supports_hw_bf16(device) else torch.float16
    for i in range(0, len(flat), batch_size):
        bt = torch.from_numpy(flat[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            toks = backbone.extract_tokens(bt)
        out_chunks.append(toks.to(torch.float16).cpu().numpy())
    stacked = np.concatenate(out_chunks, axis=0)
    return stacked.reshape(*orig_shape, stacked.shape[-2], stacked.shape[-1])


@torch.no_grad()
def _encode_tok_pairs(
    m: SubspaceCALIJEPAV11,
    ht: np.ndarray,
    ct: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    zs = []
    for i in range(0, len(ht), batch_size):
        hb = torch.from_numpy(ht[i : i + batch_size]).to(device, dtype=torch.float32)
        cb = torch.from_numpy(ct[i : i + batch_size]).to(device, dtype=torch.float32)
        zh, zc, _, _ = m.encode_views_from_tokens(hb, cb)
        zs.append(m.fuse_view_latents(zh, zc).detach().float().cpu().numpy())
    return np.concatenate(zs, axis=0)


def train_subspace_jepa_stage1(
    arm_label: str,
    model: SubspaceCALIJEPAV11,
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
    batch_size: int = 32,
    fork_batch_size: int = 16,
    view_dropout_p: float = VIEW_DROPOUT_P,
    sigreg_weight: float = SIGREG_WEIGHT_11C,
    bg_h_copies: Optional[List[np.ndarray]] = None,
    bg_c_copies: Optional[List[np.ndarray]] = None,
    photo_h_copies: Optional[List[np.ndarray]] = None,
    photo_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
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
    rng = np.random.default_rng(11101)
    history: List[Dict[str, float]] = []
    use_bf16 = _device_supports_hw_bf16(device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok_dtype = amp_dtype if device.type == "cuda" else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    vram_gib = (
        torch.cuda.get_device_properties(device).total_memory / float(1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    high_vram = vram_gib >= 20.0
    if high_vram:
        batch_size = max(batch_size, 64)
        fork_batch_size = max(fork_batch_size, 32)
    cali_cap = 24 if high_vram else 16
    base_tok_dev = device if high_vram else torch.device("cpu")
    print(
        f"[p11c:{arm_label}] vram={vram_gib:.1f} GiB high_vram={high_vram} "
        f"bs={batch_size} fork_bs={fork_batch_size} cali_cap={cali_cap} amp={amp_dtype}",
        flush=True,
    )

    # On L4/A100/H100 (>=20 GiB), keep compact demo+fork token banks (~3.2 GiB in bf16) directly on GPU
    # to eliminate per-step CPU gathers; keep large multi-copy bg/photo banks on CPU host RAM.
    demo_h_t = torch.from_numpy(demo_h_tok).to(device=base_tok_dev, dtype=tok_dtype)
    demo_c_t = torch.from_numpy(demo_c_tok).to(device=base_tok_dev, dtype=tok_dtype)
    demo_a_t = torch.from_numpy(demo_actions_norm).to(device=device, dtype=torch.float32)
    f_ctx_h_t = torch.from_numpy(fork_ctx_h).to(device=base_tok_dev, dtype=tok_dtype)
    f_ctx_c_t = torch.from_numpy(fork_ctx_c).to(device=base_tok_dev, dtype=tok_dtype)
    f_a_h_t = torch.from_numpy(fork_a_h).to(device=base_tok_dev, dtype=tok_dtype)
    f_a_c_t = torch.from_numpy(fork_a_c).to(device=base_tok_dev, dtype=tok_dtype)
    f_b_h_t = torch.from_numpy(fork_b_h).to(device=base_tok_dev, dtype=tok_dtype)
    f_b_c_t = torch.from_numpy(fork_b_c).to(device=base_tok_dev, dtype=tok_dtype)
    f_ctx_a_t = torch.from_numpy(fork_ctx_act_norm).to(device=device, dtype=torch.float32)
    f_a_a_t = torch.from_numpy(fork_a_act_norm).to(device=device, dtype=torch.float32)
    f_b_a_t = torch.from_numpy(fork_b_act_norm).to(device=device, dtype=torch.float32)

    bg_h_ts: List[torch.Tensor] = []
    bg_c_ts: List[torch.Tensor] = []
    ph_h_ts: List[torch.Tensor] = []
    ph_c_ts: List[torch.Tensor] = []
    f2tr_t: Optional[torch.Tensor] = None
    if (use_cali_bg or use_cali_photo) and frame_to_tr_idx is not None:
        f2tr_t = torch.from_numpy(frame_to_tr_idx.astype(np.int64))
    if use_cali_bg and bg_h_copies is not None and bg_c_copies is not None:
        bg_h_ts = [torch.from_numpy(arr).to(dtype=tok_dtype) for arr in bg_h_copies]
        bg_c_ts = [torch.from_numpy(arr).to(dtype=tok_dtype) for arr in bg_c_copies]
    if use_cali_photo and photo_h_copies is not None and photo_c_copies is not None:
        ph_h_ts = [torch.from_numpy(arr).to(dtype=tok_dtype) for arr in photo_h_copies]
        ph_c_ts = [torch.from_numpy(arr).to(dtype=tok_dtype) for arr in photo_c_copies]

    t0 = time.perf_counter()
    model.train()
    for ep in range(1, epochs + 1):
        perm_d = rng.permutation(n_demo_w)
        perm_f = rng.permutation(n_fork_tr)
        f_ptr = 0
        ep_tot = ep_pred = ep_idm = ep_fork = ep_sig = ep_bg = ep_ph = ep_nuis = ep_ortho = 0.0
        n_steps = 0

        for start in range(0, n_demo_w, batch_size):
            b_idx = perm_d[start : start + batch_size]
            if len(b_idx) < 8:
                continue
            fi_cpu = torch.from_numpy(tr_f_wins[b_idx]).to(dtype=torch.long)
            fi_tok = fi_cpu.to(device=device) if high_vram else fi_cpu
            ai_t = torch.from_numpy(tr_a_wins[b_idx]).to(device=device, dtype=torch.long)
            bs = len(b_idx)

            f_sel = perm_f[f_ptr : f_ptr + fork_batch_size]
            f_ptr += fork_batch_size
            if len(f_sel) < 4:
                perm_f = rng.permutation(n_fork_tr)
                f_sel = perm_f[:fork_batch_size]
                f_ptr = fork_batch_size
            fk_cpu = torch.from_numpy(tr_fork_idx[f_sel]).to(dtype=torch.long)
            fk_idx = fk_cpu.to(device=device)
            fk_tok = fk_idx if high_vram else fk_cpu

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                h_tok = demo_h_t[fi_tok] if high_vram else demo_h_t[fi_tok].to(device=device, non_blocking=True)
                c_tok = demo_c_t[fi_tok] if high_vram else demo_c_t[fi_tok].to(device=device, non_blocking=True)
                a_seq = demo_a_t[ai_t]
                zh, zc, zh_anc, zc_anc = model.encode_views_from_tokens(h_tok, c_tok)
                z_all = model.fuse_view_latents(zh, zc)

                z_nuis_clean, app_clean = model.encode_nuisance_from_tokens(h_tok, c_tok)
                l_nuis_clean = F.mse_loss(model.nuis_recon(z_nuis_clean), app_clean.detach())
                l_ortho_clean = (
                    compute_cross_subspace_orthogonality_loss(z_all.detach(), z_nuis_clean)
                    + 0.5 * compute_cross_subspace_orthogonality_loss(z_all, z_nuis_clean.detach())
                )

                u_drop = torch.rand((bs,), device=device)
                drop_h = u_drop < (0.5 * view_dropout_p)
                drop_c = (u_drop >= (0.5 * view_dropout_p)) & (u_drop < view_dropout_p)
                drop_h_seq = drop_h.unsqueeze(1).expand(bs, fi_cpu.shape[1])
                drop_c_seq = drop_c.unsqueeze(1).expand(bs, fi_cpu.shape[1])

                z_drop = model.fuse_view_latents(zh, zc, drop_head_mask=drop_h_seq, drop_chest_mask=drop_c_seq)
                z_ctx = z_drop[:, :HISTORY_SIZE, :]
                z_fut = z_all[:, HISTORY_SIZE:, :]
                z_pred = model.rollout_k_steps(z_ctx, a_seq)[:, : z_fut.shape[1], :]
                l_pred = F.mse_loss(z_pred, z_fut.detach()) + 0.35 * (
                    1.0 - F.cosine_similarity(z_pred, z_fut.detach(), dim=-1)
                ).mean()

                l_idm = F.mse_loss(
                    model.predict_idm_delta(z_drop[:, HISTORY_SIZE - 1], z_all[:, HISTORY_SIZE]),
                    a_seq[:, HISTORY_SIZE - 1],
                )
                l_anc = 0.03 * (F.mse_loss(zh, zh_anc.detach()) + F.mse_loss(zc, zc_anc.detach()))
                l_sig = sigreg(z_all.reshape(-1, Z_CTRL_DIM))

                # Counterfactual Fork Loss strictly on `z_ctrl`
                fh_c, fc_c, _, _ = model.encode_views_from_tokens(
                    f_ctx_h_t[fk_tok] if high_vram else f_ctx_h_t[fk_tok].to(device=device, non_blocking=True),
                    f_ctx_c_t[fk_tok] if high_vram else f_ctx_c_t[fk_tok].to(device=device, non_blocking=True),
                )
                fz_c = model.fuse_view_latents(fh_c, fc_c)
                fh_a, fc_a, _, _ = model.encode_views_from_tokens(
                    f_a_h_t[fk_tok] if high_vram else f_a_h_t[fk_tok].to(device=device, non_blocking=True),
                    f_a_c_t[fk_tok] if high_vram else f_a_c_t[fk_tok].to(device=device, non_blocking=True),
                )
                fz_a = model.fuse_view_latents(fh_a, fc_a)
                fh_b, fc_b, _, _ = model.encode_views_from_tokens(
                    f_b_h_t[fk_tok] if high_vram else f_b_h_t[fk_tok].to(device=device, non_blocking=True),
                    f_b_c_t[fk_tok] if high_vram else f_b_c_t[fk_tok].to(device=device, non_blocking=True),
                )
                fz_b = model.fuse_view_latents(fh_b, fc_b)
                f_seq_a = torch.cat([f_ctx_a_t[fk_idx], f_a_a_t[fk_idx]], dim=1)
                f_seq_b = torch.cat([f_ctx_a_t[fk_idx], f_b_a_t[fk_idx]], dim=1)
                pa = model.rollout_k_steps(fz_c, f_seq_a)[:, : fz_a.shape[1], :]
                pb = model.rollout_k_steps(fz_c, f_seq_b)[:, : fz_b.shape[1], :]
                l_fork = 0.5 * (F.mse_loss(pa, fz_a.detach()) + F.mse_loss(pb, fz_b.detach())) + 0.8 * compute_fork_diff_loss(
                    pa, pb, fz_a.detach(), fz_b.detach()
                )

                l_bg_cali = z_all.new_zeros(())
                l_ph_cali = z_all.new_zeros(())
                l_nuis_tot = l_nuis_clean
                l_ortho_tot = l_ortho_clean

                if use_cali_bg and f2tr_t is not None:
                    tr_sub = f2tr_t[fi_cpu]
                    valid_m_cpu = (tr_sub >= 0).all(dim=1)
                    if valid_m_cpu.sum().item() >= 6:
                        v_idx = torch.where(valid_m_cpu)[0][:cali_cap]  # Cap CALI sub-batch for peak VRAM headroom!
                        v_dev = v_idx.to(device=device)
                        tr_v = tr_sub[v_idx]
                        k_bg = len(bg_h_ts)
                        c1 = int(rng.integers(0, k_bg))
                        c2 = int(rng.integers(0, k_bg - 1))
                        if c2 >= c1:
                            c2 += 1
                        l_in_b, l_pr_b, l_id_b, l_nr_b, l_or_b, _ = model.compute_subspace_cali_step(
                            zh[v_dev], zc[v_dev], z_all[v_dev],
                            bg_h_ts[c1][tr_v].to(device=device, non_blocking=True),
                            bg_c_ts[c1][tr_v].to(device=device, non_blocking=True),
                            a_seq[v_dev],
                            h_tok_bg_ref=bg_h_ts[c2][tr_v].to(device=device, non_blocking=True),
                            c_tok_bg_ref=bg_c_ts[c2][tr_v].to(device=device, non_blocking=True),
                            drop_head_mask=drop_h_seq[v_dev], drop_chest_mask=drop_c_seq[v_dev],
                            apply_style_jitter=True,
                        )
                        l_bg_cali = LAMBDA_CALI_BG_11C * l_in_b + LAMBDA_CALI_PRED_11C * l_pr_b + 0.25 * l_id_b
                        l_nuis_tot = l_nuis_tot + l_nr_b
                        l_ortho_tot = l_ortho_tot + l_or_b

                if use_cali_photo and f2tr_t is not None:
                    tr_sub = f2tr_t[fi_cpu]
                    valid_m_cpu = (tr_sub >= 0).all(dim=1)
                    if valid_m_cpu.sum().item() >= 6:
                        v_idx = torch.where(valid_m_cpu)[0][:cali_cap]
                        v_dev = v_idx.to(device=device)
                        tr_v = tr_sub[v_idx]
                        cp = int(rng.integers(0, len(ph_h_ts)))
                        l_in_p, l_pr_p, l_id_p, l_nr_p, l_or_p, _ = model.compute_subspace_cali_step(
                            zh[v_dev], zc[v_dev], z_all[v_dev],
                            ph_h_ts[cp][tr_v].to(device=device, non_blocking=True),
                            ph_c_ts[cp][tr_v].to(device=device, non_blocking=True),
                            a_seq[v_dev],
                            drop_head_mask=drop_h_seq[v_dev], drop_chest_mask=drop_c_seq[v_dev],
                            apply_style_jitter=False,
                        )
                        l_ph_cali = LAMBDA_CALI_PHOTO_11C * l_in_p + LAMBDA_CALI_PHOTO_PRED_11C * l_pr_p + 0.20 * l_id_p
                        l_nuis_tot = l_nuis_tot + l_nr_p
                        l_ortho_tot = l_ortho_tot + l_or_p

                loss = (
                    l_pred + 0.35 * l_idm + 0.55 * l_fork + l_anc + sigreg_weight * l_sig
                    + LAMBDA_NUIS_RECON_11C * l_nuis_tot + LAMBDA_ORTHO_11C * l_ortho_tot
                    + l_bg_cali + l_ph_cali
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            scaler.step(opt)
            scaler.update()

            ep_tot += float(loss.item())
            ep_pred += float(l_pred.item())
            ep_idm += float(l_idm.item())
            ep_fork += float(l_fork.item())
            ep_sig += float(l_sig.item())
            ep_bg += float(l_bg_cali.item())
            ep_ph += float(l_ph_cali.item())
            ep_nuis += float(l_nuis_tot.item())
            ep_ortho += float(l_ortho_tot.item())
            n_steps += 1

        sched.step()
        if n_steps > 0 and (ep == 1 or ep % 10 == 0 or ep == epochs):
            rec = {
                "epoch": ep,
                "loss": round(ep_tot / n_steps, 5),
                "pred": round(ep_pred / n_steps, 5),
                "idm": round(ep_idm / n_steps, 5),
                "fork": round(ep_fork / n_steps, 5),
                "sigreg": round(ep_sig / n_steps, 5),
                "bg_cali": round(ep_bg / n_steps, 5),
                "ph_cali": round(ep_ph / n_steps, 5),
                "nuis_recon": round(ep_nuis / n_steps, 5),
                "ortho": round(ep_ortho / n_steps, 5),
            }
            history.append(rec)
            print(f"[p11c:{arm_label}] ep={ep:02d}/{epochs} {rec}", flush=True)

    del opt, sched, sigreg
    del bg_h_ts, bg_c_ts, ph_h_ts, ph_c_ts, demo_h_t, demo_c_t
    del f_ctx_h_t, f_ctx_c_t, f_a_h_t, f_a_c_t, f_b_h_t, f_b_c_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    bb_sha_after = module_state_checksum(model.backbone)
    assert bb_sha_before == bb_sha_after, "Frozen DINOv2-Small mutated!"
    return {
        "arm_label": arm_label,
        "epochs": epochs,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "backbone_sha_before": bb_sha_before,
        "backbone_sha_after": bb_sha_after,
        "backbone_frozen_verified": True,
        "z_ctrl_dim": Z_CTRL_DIM,
        "z_nuis_dim": Z_NUIS_DIM,
        "use_cali_bg": use_cali_bg,
        "use_cali_photo": use_cali_photo,
        "history": history,
    }


@torch.no_grad()
def evaluate_subspace_health_and_anti_bg_11c(
    model: SubspaceCALIJEPAV11,
    demo_h_tok: np.ndarray,
    demo_c_tok: np.ndarray,
    demo_rel_goal: np.ndarray,
    tr_frame_ids: np.ndarray,
    va_frame_ids: np.ndarray,
    bg_toks: Dict[str, np.ndarray],
    val_forks_bg_npz: Dict[str, np.ndarray],
    act_scaler: ActionStandardScaler,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    z_tr = _encode_tok_pairs(model, demo_h_tok[tr_frame_ids], demo_c_tok[tr_frame_ids], device)
    z_va = _encode_tok_pairs(model, demo_h_tok[va_frame_ids], demo_c_tok[va_frame_ids], device)
    health = compute_latent_health(z_va)
    erank_ctrl = compute_subspace_effective_rank(z_va)
    probe = ridge_probe_r2(z_tr, demo_rel_goal[tr_frame_ids], z_va, demo_rel_goal[va_frame_ids], alpha=10.0)

    erank_nuis = 0.0
    ortho_frob = 0.0
    if not model.raw_control and hasattr(model, "nuis_head"):
        zn_list = []
        for s in range(0, len(va_frame_ids), 128):
            hb = torch.from_numpy(demo_h_tok[va_frame_ids[s : s + 128]]).to(device, dtype=torch.float32)
            cb = torch.from_numpy(demo_c_tok[va_frame_ids[s : s + 128]]).to(device, dtype=torch.float32)
            zn, _ = model.encode_nuisance_from_tokens(hb, cb)
            zn_list.append(zn.cpu())
        zn_all = torch.cat(zn_list, dim=0)
        erank_nuis = compute_subspace_effective_rank(zn_all.numpy())
        ortho_frob = float(compute_cross_subspace_orthogonality_loss(torch.from_numpy(z_va), zn_all).item())

    nf_bg = len(val_forks_bg_npz["ep_seeds"])

    def _enc_seq(hk: str, ck: str, seq_len: int) -> np.ndarray:
        ht = bg_toks[hk].reshape(-1, 257, 384)
        ct = bg_toks[ck].reshape(-1, 257, 384)
        return _encode_tok_pairs(model, ht, ct, device).reshape(nf_bg, seq_len, Z_CTRL_DIM)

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
    if not model.raw_control:
        bg_ctx_a = act_scaler.transform(val_forks_bg_npz["ctx_act"])
        bg_a_a = act_scaler.transform(val_forks_bg_npz["a_act"])
        bg_b_a = act_scaler.transform(val_forks_bg_npz["b_act"])
        seq_a = torch.from_numpy(np.concatenate([bg_ctx_a, bg_a_a], axis=1)).to(device)
        seq_b = torch.from_numpy(np.concatenate([bg_ctx_a, bg_b_a], axis=1)).to(device)
        pa0 = model.rollout_k_steps(torch.from_numpy(z_ctx0).to(device), seq_a).cpu().numpy()
        pb0 = model.rollout_k_steps(torch.from_numpy(z_ctx0).to(device), seq_b).cpu().numpy()
        pa1 = model.rollout_k_steps(torch.from_numpy(z_ctx1).to(device), seq_a).cpu().numpy()
        pb1 = model.rollout_k_steps(torch.from_numpy(z_ctx1).to(device), seq_b).cpu().numpy()

    rank_res = compute_fork_rank_bg_swap_preservation(
        z_ctx0, z_a0, z_b0, z_ctx1, z_a1, z_b1, z_a2, z_b2,
        pred_a_clean=pa0, pred_b_clean=pb0, pred_a_bg1=pa1, pred_b_bg1=pb1,
    )
    return {
        "latent_health": health,
        "z_ctrl_effective_rank": round(erank_ctrl, 4),
        "z_nuis_effective_rank": round(erank_nuis, 4),
        "cross_subspace_ortho_cov2": round(ortho_frob, 6),
        "probe_rel_goal_3d": probe,
        "act_to_bg_snr": snr_res,
        "fork_rank_bg_swap": rank_res,
    }


def train_equal_snr_flow_policy_11c(
    arm_name: str,
    enc_model: SubspaceCALIJEPAV11,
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
    aug_h_copies: Optional[List[np.ndarray]] = None,
    aug_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
    epochs: int = 120,
    batch_size: int = 128,
) -> Dict[str, Any]:
    enc_model.eval()
    z_clean = _encode_tok_pairs(enc_model, demo_h_tok, demo_c_tok, device)

    def _build_split(z_arr: np.ndarray, ep_ids: Sequence[int], is_local_tr: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zps, zcs, props, chs = [], [], [], []
        for ep in ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(L):
                idx = s0 + t
                prev = s0 + max(0, t - 1)
                zi = int(frame_to_tr_idx[idx]) if (is_local_tr and frame_to_tr_idx is not None) else idx
                zp = int(frame_to_tr_idx[prev]) if (is_local_tr and frame_to_tr_idx is not None) else prev
                if zi < 0 or zp < 0:
                    continue
                ch = np.empty((CHUNK_SIZE, ACTION_DIM), dtype=np.float32)
                for k in range(CHUNK_SIZE):
                    ch[k] = demo_act[s0 + min(L - 1, t + k)]
                zps.append(z_arr[zp])
                zcs.append(z_arr[zi])
                props.append(demo_prop[idx])
                chs.append(ch)
        return (
            np.asarray(zps, dtype=np.float32),
            np.asarray(zcs, dtype=np.float32),
            np.asarray(props, dtype=np.float32),
            np.asarray(chs, dtype=np.float32),
        )

    zp_tr, zc_tr, pr_tr, ac_tr = _build_split(z_clean, tr_ep_ids, is_local_tr=False)
    zp_va, zc_va, pr_va, ac_va = _build_split(z_clean, va_ep_ids, is_local_tr=False)

    if aug_h_copies and aug_c_copies and frame_to_tr_idx is not None:
        zp_parts, zc_parts, pr_parts, ac_parts = [zp_tr], [zc_tr], [pr_tr], [ac_tr]
        for ah, ac in zip(aug_h_copies, aug_c_copies):
            za = _encode_tok_pairs(enc_model, ah, ac, device)
            p1, c1, r1, a1 = _build_split(za, tr_ep_ids, is_local_tr=True)
            zp_parts.append(p1)
            zc_parts.append(c1)
            pr_parts.append(r1)
            ac_parts.append(a1)
        zp_tr = np.concatenate(zp_parts, axis=0)
        zc_tr = np.concatenate(zc_parts, axis=0)
        pr_tr = np.concatenate(pr_parts, axis=0)
        ac_tr = np.concatenate(ac_parts, axis=0)

    z_mean = zc_tr.mean(axis=0).astype(np.float32)
    z_std = (zc_tr.std(axis=0) + 1e-4).astype(np.float32)
    p_mean = pr_tr.mean(axis=0).astype(np.float32)
    p_std = (pr_tr.std(axis=0) + 1e-4).astype(np.float32)
    flat_ac = ac_tr.reshape(-1, ACTION_DIM)
    q01 = np.percentile(flat_ac, 1.0, axis=0).astype(np.float32)
    q99 = np.percentile(flat_ac, 99.0, axis=0).astype(np.float32)

    zp_n = np.clip((zp_tr - z_mean) / z_std, -3.5, 3.5)
    zc_n = np.clip((zc_tr - z_mean) / z_std, -3.5, 3.5)
    pr_n = np.clip((pr_tr - p_mean) / p_std, -4.0, 4.0)
    ac_n = norm_q01_q99(flat_ac, q01, q99).reshape(ac_tr.shape)

    vzp_n = np.clip((zp_va - z_mean) / z_std, -3.5, 3.5)
    vzc_n = np.clip((zc_va - z_mean) / z_std, -3.5, 3.5)
    vpr_n = np.clip((pr_va - p_mean) / p_std, -4.0, 4.0)
    vac_n = norm_q01_q99(ac_va.reshape(-1, ACTION_DIM), q01, q99).reshape(ac_va.shape)

    set_all_seeds(POLICY_INIT_SEED_11C)
    policy = G1NavReachFlowPolicy(
        embed_dim=Z_CTRL_DIM, proprio_dim=PROPRIO_DIM, chunk_size=CHUNK_SIZE, action_dim=ACTION_DIM
    ).to(device)
    init_sha = module_state_checksum(policy)
    opt = torch.optim.AdamW(policy.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    ds = TensorDataset(
        torch.from_numpy(zp_n), torch.from_numpy(zc_n),
        torch.from_numpy(pr_n), torch.from_numpy(ac_n.reshape(len(ac_n), -1)),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    t0 = time.perf_counter()
    policy.train()
    for ep in range(1, epochs + 1):
        for bzp, bzc, bpr, bac in dl:
            bzp = bzp.to(device) + torch.randn_like(bzp.to(device)) * EQUAL_SNR_SIGMA
            bzc = bzc.to(device) + torch.randn_like(bzc.to(device)) * EQUAL_SNR_SIGMA
            bpr = bpr.to(device)
            bac = bac.to(device)
            t_u = torch.rand((len(bzc),), device=device)
            noise = torch.randn_like(bac)
            t_u_col = t_u.unsqueeze(-1)
            xt = (1.0 - t_u_col) * noise + t_u_col * bac
            v_tgt = bac - noise
            loss = F.mse_loss(policy(xt, t_u, bzp, bzc, bpr), v_tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
            opt.step()
        sched.step()

    policy.eval()
    with torch.no_grad():
        n_ev = min(len(vzp_n), 128)
        v_preds = []
        vzp_t = torch.from_numpy(vzp_n[:n_ev]).to(device)
        vzc_t = torch.from_numpy(vzc_n[:n_ev]).to(device)
        vpr_t = torch.from_numpy(vpr_n[:n_ev]).to(device)
        for i_ev in range(n_ev):
            v_preds.append(policy.sample_chunk(vzp_t[i_ev : i_ev + 1], vzc_t[i_ev : i_ev + 1], vpr_t[i_ev : i_ev + 1], ode_steps=6).reshape(-1))
        val_pred = torch.stack(v_preds, dim=0)
        val_mse = float(F.mse_loss(val_pred, torch.from_numpy(vac_n[:n_ev].reshape(n_ev, -1)).to(device)).item())

    safetensors_save({k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}, str(out_dir / f"flow_policy_{arm_name}.safetensors"))
    stats_doc = {
        "arm_name": arm_name, "embed_dim": Z_CTRL_DIM, "chunk_size": CHUNK_SIZE,
        "action_dim": ACTION_DIM, "equal_snr_sigma": EQUAL_SNR_SIGMA,
        "policy_init_seed": POLICY_INIT_SEED_11C, "policy_init_sha256": init_sha,
        "n_train_samples": int(len(zp_n)), "n_val_samples": int(len(vzp_n)),
        "val_ode_mse": round(val_mse, 6), "train_seconds": round(time.perf_counter() - t0, 2),
        "z_mean": z_mean.tolist(), "z_std": z_std.tolist(),
        "p_mean": p_mean.tolist(), "p_std": p_std.tolist(),
        "q01": q01.tolist(), "q99": q99.tolist(),
    }
    (out_dir / f"flow_stats_{arm_name}.json").write_text(json.dumps(stats_doc), encoding="utf-8")
    return {k: v for k, v in stats_doc.items() if k not in ("z_mean", "z_std", "p_mean", "p_std", "q01", "q99")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 11C Step 11C-1: Subspace CALI-JEPA-v11 + 3-Arm Flow")
    parser.add_argument("--data-dir", default=str(IMMUTABLE_PHASE7B_DIR))
    parser.add_argument("--bg-dir", required=True)
    parser.add_argument("--out-dir", default=str(DEFAULT_PHASE11C_DIR))
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=120)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    bg_dir = Path(args.bg_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    pal_check = verify_v10_palette_disjointness()
    assert bool(pal_check), f"Palette not disjoint: {pal_check}"

    demos_npz = dict(np.load(data_dir / "g1_phase7b_dual_demos_224.npz"))
    forks_npz = dict(np.load(data_dir / "g1_phase7b_dual_forks_224.npz"))
    train_bg_npz = dict(np.load(bg_dir / "phase10b_train_bg_pairs_224.npz"))
    val_forks_bg_npz = dict(np.load(bg_dir / "phase10b_val_forks_bg_swap_224.npz"))

    assert_no_blind_seed_leakage_11c(demos_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)
    assert_no_blind_seed_leakage_11c(forks_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)
    assert_no_blind_seed_leakage_11c(train_bg_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=True)
    assert_no_blind_seed_leakage_11c(val_forks_bg_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)

    ep_seeds = demos_npz["ep_seeds"]
    ep_starts = demos_npz["ep_starts"]
    ep_lengths = demos_npz["ep_lengths"]
    tr_ep_ids = [e for e in range(len(ep_seeds)) if WM_TRAIN_SEED_MIN <= int(ep_seeds[e]) <= WM_TRAIN_SEED_MAX]
    va_ep_ids = [e for e in range(len(ep_seeds)) if CAL_VAL_SEED_MIN <= int(ep_seeds[e]) <= CAL_VAL_SEED_MAX]
    assert len(tr_ep_ids) >= 90 and len(va_ep_ids) >= 18
    assert_no_blind_seed_leakage_11c([int(ep_seeds[e]) for e in tr_ep_ids], enforce_train_pool=True, forbid_cal_val=True)

    tr_frame_ids = np.concatenate([np.arange(ep_starts[e], ep_starts[e] + ep_lengths[e]) for e in tr_ep_ids]).astype(np.int32)
    va_frame_ids = np.concatenate([np.arange(ep_starts[e], ep_starts[e] + ep_lengths[e]) for e in va_ep_ids]).astype(np.int32)
    frame_to_tr_idx = np.full(len(demos_npz["actions"]), -1, dtype=np.int32)
    frame_to_tr_idx[tr_frame_ids] = np.arange(len(tr_frame_ids), dtype=np.int32)

    fork_seeds = forks_npz["ep_seeds"]
    tr_fork_idx = np.array([i for i, s in enumerate(fork_seeds) if WM_TRAIN_SEED_MIN <= int(s) <= WM_TRAIN_SEED_MAX], dtype=np.int32)

    act_scaler = ActionStandardScaler().fit(demos_npz["actions"][tr_frame_ids])
    demo_act_norm = act_scaler.transform(demos_npz["actions"])
    fork_ctx_act_norm = act_scaler.transform(forks_npz["ctx_act"])
    fork_a_act_norm = act_scaler.transform(forks_npz["a_act"])
    fork_b_act_norm = act_scaler.transform(forks_npz["b_act"])

    tmp_model = SubspaceCALIJEPAV11(raw_control=True, dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
    bb = tmp_model.backbone
    amp_tok_name = "bfloat16" if _device_supports_hw_bf16(device) else "float16"
    print(f"[p11c_train] Frozen DINOv2-Small loaded ({bb.weights_sha256[:16]}...), extracting tokens on {device} (amp={amp_tok_name})...", flush=True)

    demo_h_tok = _extract_single_cam_tokens_hw_amp(bb, demos_npz["head_rgb"], device=device)
    demo_c_tok = _extract_single_cam_tokens_hw_amp(bb, demos_npz["chest_rgb"], device=device)
    fork_ctx_h = _extract_single_cam_tokens_hw_amp(bb, forks_npz["ctx_head_rgb"], device=device)
    fork_ctx_c = _extract_single_cam_tokens_hw_amp(bb, forks_npz["ctx_chest_rgb"], device=device)
    fork_a_h = _extract_single_cam_tokens_hw_amp(bb, forks_npz["a_head_rgb"], device=device)
    fork_a_c = _extract_single_cam_tokens_hw_amp(bb, forks_npz["a_chest_rgb"], device=device)
    fork_b_h = _extract_single_cam_tokens_hw_amp(bb, forks_npz["b_head_rgb"], device=device)
    fork_b_c = _extract_single_cam_tokens_hw_amp(bb, forks_npz["b_chest_rgb"], device=device)

    k_bg = int(train_bg_npz["head_rgb_bg"].shape[0])
    bg_h_copies = [_extract_single_cam_tokens_hw_amp(bb, train_bg_npz["head_rgb_bg"][k], device=device) for k in range(k_bg)]
    bg_c_copies = [_extract_single_cam_tokens_hw_amp(bb, train_bg_npz["chest_rgb_bg"][k], device=device) for k in range(k_bg)]

    _orig_p9b_ext = _p9b_train_mod.extract_single_cam_tokens_batched
    _p9b_train_mod.extract_single_cam_tokens_batched = _extract_single_cam_tokens_hw_amp
    try:
        ph0_h, ph0_c = extract_orthogonal_photo_train_tokens(
            bb, demos_npz["head_rgb"][tr_frame_ids], demos_npz["chest_rgb"][tr_frame_ids],
            ep_starts, ep_lengths, ep_seeds, tr_ep_ids, frame_to_tr_idx, rng_seed_offset=1120000, device=device,
        )
        ph1_h, ph1_c = extract_orthogonal_photo_train_tokens(
            bb, train_bg_npz["head_rgb_bg"][0], train_bg_npz["chest_rgb_bg"][0],
            ep_starts, ep_lengths, ep_seeds, tr_ep_ids, frame_to_tr_idx, rng_seed_offset=1125000, device=device,
        )
    finally:
        _p9b_train_mod.extract_single_cam_tokens_batched = _orig_p9b_ext
    photo_h_copies = [ph0_h, ph1_h]
    photo_c_copies = [ph0_c, ph1_c]

    bg_toks: Dict[str, np.ndarray] = {}
    for key in (
        "ctx_h0", "ctx_c0", "ctx_h1", "ctx_c1",
        "a_h0", "a_c0", "a_h1", "a_c1", "a_h2", "a_c2",
        "b_h0", "b_c0", "b_h1", "b_c1", "b_h2", "b_c2",
    ):
        bg_toks[key] = _extract_single_cam_tokens_hw_amp(bb, val_forks_bg_npz[key], device=device)

    tr_f_wins, tr_a_wins = build_demo_windows(ep_starts, ep_lengths, tr_ep_ids)
    # Free large raw uint8 RGB arrays immediately after token extraction to cut host RAM >60%!
    for _k in ("head_rgb", "chest_rgb"):
        demos_npz.pop(_k, None)
    del forks_npz, train_bg_npz, tmp_model
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    wm_reports: Dict[str, Any] = {}
    health_reports: Dict[str, Any] = {}
    policy_reports: Dict[str, Any] = {}
    stripped_wm_audit: Dict[str, Any] = {}

    for arm_name in ARM_NAMES_11C:
        is_raw = arm_name == "g1_raw_bg_photo_v11"
        is_zero = arm_name == "g1_jepa_v11_zeroaug"
        set_all_seeds(WM_INIT_SEED_11C)
        model = SubspaceCALIJEPAV11(raw_control=is_raw, dinov2_dir=DEFAULT_DINOV2_DIR).to(device)

        if not is_raw:
            wm_reports[arm_name] = train_subspace_jepa_stage1(
                arm_name, model, demo_h_tok, demo_c_tok, demo_act_norm,
                tr_f_wins, tr_a_wins,
                fork_ctx_h, fork_ctx_c, fork_a_h, fork_a_c, fork_b_h, fork_b_c,
                fork_ctx_act_norm, fork_a_act_norm, fork_b_act_norm,
                tr_fork_idx, device, epochs=args.wm_epochs,
                bg_h_copies=None if is_zero else bg_h_copies,
                bg_c_copies=None if is_zero else bg_c_copies,
                photo_h_copies=None if is_zero else photo_h_copies,
                photo_c_copies=None if is_zero else photo_c_copies,
                frame_to_tr_idx=None if is_zero else frame_to_tr_idx,
            )
            sd_stripped = model.export_inference_state_dict_stripped()
            leaked_keys = [k for k in sd_stripped.keys() if is_training_only_wm_key_11c(k)]
            assert not leaked_keys, f"Training-only keys leaked on export: {leaked_keys}"
            wm_out = out_dir / f"{arm_name}_wm.safetensors"
            safetensors_save(sd_stripped, str(wm_out))
            stripped_wm_audit[arm_name] = {
                "path": str(wm_out), "sha256": sha256_file(wm_out), "n_keys": len(sd_stripped),
                "leaked_training_keys": leaked_keys,
                "idm_head_stripped": not any(k.startswith("idm_head.") for k in sd_stripped),
                "nuis_head_stripped": not any(k.startswith("nuis_head.") for k in sd_stripped),
                "nuis_recon_stripped": not any(k.startswith("nuis_recon.") for k in sd_stripped),
            }

        health_reports[arm_name] = evaluate_subspace_health_and_anti_bg_11c(
            model, demo_h_tok, demo_c_tok, demos_npz["rel_goal_body_3d"],
            tr_frame_ids, va_frame_ids, bg_toks, val_forks_bg_npz, act_scaler, device,
        )
        aug_h = None if is_zero else (bg_h_copies[:2] + photo_h_copies[:1])
        aug_c = None if is_zero else (bg_c_copies[:2] + photo_c_copies[:1])
        policy_reports[arm_name] = train_equal_snr_flow_policy_11c(
            arm_name, model, demo_h_tok, demo_c_tok, demos_npz["proprio_14d"], demos_npz["actions"],
            ep_starts, ep_lengths, tr_ep_ids, va_ep_ids, out_dir, device,
            aug_h_copies=aug_h, aug_c_copies=aug_c,
            frame_to_tr_idx=None if is_zero else frame_to_tr_idx,
            epochs=args.policy_epochs,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "phase": "11C", "stage": "stage1_subspace_cali_and_flow",
        "arms": list(ARM_NAMES_11C), "z_ctrl_dim": Z_CTRL_DIM, "z_nuis_dim": Z_NUIS_DIM,
        "equal_snr_sigma": EQUAL_SNR_SIGMA, "action_scaler": act_scaler.to_dict(),
        "palette_disjointness": pal_check, "wm_reports": wm_reports,
        "stripped_wm_audit": stripped_wm_audit, "health_and_anti_bg": health_reports,
        "policy_reports": policy_reports,
    }
    rep_path = out_dir / "phase11c_stage1_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p11c_train] DONE -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
