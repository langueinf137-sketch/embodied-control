#!/usr/bin/env python3
"""Phase 12C Step 12C-1: Subspace-CALI-JEPA-v12 (`z_ctrl=128D`, `z_nuis=64D`) + Exact 10B Flow Recipe.

Pure new module (ZERO edits to Phase 1-11 files or `safety_fsm.py`).
Fixes ALL Phase 11C Suite A regression root causes:
  1. Per-chunk-step `q01`/`q99` of shape `(CHUNK_SIZE * ACTION_DIM,) == (16,)` (NOT `(4,)`!).
  2. Clean-only `z_mean`/`z_std` & `p_mean`/`p_std` with `std < 1e-4 -> 1.0` safeguard.
  3. ZERO `z` clipping and ZERO `pr` clipping during train, val, and serving!
  4. **Exact 2x sample parity per epoch for ALL 3 arms** (`ZeroAug` gets 3 episode-consistent
     view-dropout copies at `VIEW_DROPOUT_P=0.20`, matching `10B`!).
  5. **Best-val checkpoint selection** using fixed `val_loss` seed `999`, `t=0.5`,
     `lr=6e-4`, `grad_clip=1.5`, configurable `--equal-snr-sigma` (default `0.08`).
  6. Mild **non-OOD-leaking** photometric jitter (brightness/contrast/gamma/subtle gaussian noise;
     ZERO sinusoidal waves, ZERO directional gradients, ZERO margin shapes, ZERO occlusion cutouts!)
     inside `Subspace-CALI-v12` invariance training so `z_ctrl` handles visual shifts without
     collapsing `z_ctrl_erank`.
  7. Stripped WM export asserting `0` leaked `backbone.*`, `idm_head.*`, `nuis_head.*`, `nuis_recon.*` keys.
  8. `sm_80+` native `bf16` vs `T4` `fp16 + GradScaler` detection.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

DEFAULT_PHASE12C_DIR = Path("/scratch/embodied/runs/phase12_c")
ARM_NAMES_12C: Tuple[str, ...] = (
    "g1_raw_bg_photo_v12",
    "g1_jepa_v12_zeroaug",
    "g1_subspace_cali_v12",
)
POLICY_INIT_SEED_12C = 12102026
WM_INIT_SEED_12C = 12100
DEFAULT_EQUAL_SNR_SIGMA_12C = 0.08
CHUNK_SIZE_12C = 4
ACTION_DIM_12C = 4
FLAT_CHUNK_DIM_12C = CHUNK_SIZE_12C * ACTION_DIM_12C  # 16
VIEW_DROPOUT_P_12C = 0.20

MILD_PHOTO_SPEC_12C: Dict[str, Any] = {
    "name": "Mild_Non_OOD_Photo_Jitter_12C",
    "brightness_range": [0.85, 1.15],
    "contrast_range": [0.85, 1.15],
    "gamma_range": [0.90, 1.10],
    "gaussian_noise_sigma_max": 1.8,
    "zero_sinusoidal_waves": True,
    "zero_directional_gradients": True,
    "zero_margin_geometric_distractors": True,
    "zero_occlusion_cutouts": True,
    "strictly_disjoint_from_visual_ood": True,
}


def compute_per_chunk_q01_q99_np(chunks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 10B per-chunk-step `(CHUNK_SIZE * ACTION_DIM,)` == `(16,)` quantiles."""
    arr = np.asarray(chunks, dtype=np.float32)
    flat = arr.reshape(len(arr), -1)
    q01 = np.percentile(flat, 1.0, axis=0).astype(np.float32)
    q99 = np.percentile(flat, 99.0, axis=0).astype(np.float32)
    span = q99 - q01
    q01 = np.where(span < 1e-4, -1.0, q01).astype(np.float32)
    q99 = np.where(span < 1e-4, 1.0, q99).astype(np.float32)
    assert q01.shape == (flat.shape[1],) and q99.shape == (flat.shape[1],)
    return q01, q99


def apply_mild_non_ood_photo_jitter_v12(
    rgb_uint8: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply mild photometric jitter strictly disjoint from `visual_ood`.

    Only uniform brightness [0.85, 1.15], contrast [0.85, 1.15], gamma [0.90, 1.10],
    and subtle i.i.d. Gaussian noise (sigma <= 1.8). ZERO sinusoidal waves, ZERO
    directional lighting gradients, ZERO margin shapes, and ZERO occlusion cutouts.
    """
    b_gain = float(rng.uniform(0.85, 1.15))
    c_gain = float(rng.uniform(0.85, 1.15))
    gamma = float(rng.uniform(0.90, 1.10))
    noise_sigma = float(rng.uniform(0.0, 1.8))

    img = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    img = np.power(np.clip(img, 1e-5, 1.0), gamma)
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * c_gain + mean_rgb
    img = img * b_gain * 255.0
    if noise_sigma > 0.0:
        img = img + rng.normal(0.0, noise_sigma, size=img.shape).astype(np.float32)
    return np.ascontiguousarray(np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8))


def _device_supports_hw_bf16(device: Any) -> bool:
    import torch
    return bool(device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)


def extract_mild_photo_train_tokens_12c(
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
    device: Any,
    extract_fn: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply episode-consistent mild non-OOD photometric jitter on train split (`3000..3099`)."""
    h_out = np.empty_like(base_head_tr)
    c_out = np.empty_like(base_chest_tr)
    for ep in tr_ep_ids:
        seed = int(ep_seeds[ep])
        s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
        rng_h = np.random.default_rng(rng_seed_offset + seed * 41)
        rng_c = np.random.default_rng(rng_seed_offset + 60000 + seed * 41)
        b_h = float(rng_h.uniform(0.85, 1.15))
        c_h = float(rng_h.uniform(0.85, 1.15))
        g_h = float(rng_h.uniform(0.90, 1.10))
        sig_h = float(rng_h.uniform(0.0, 1.8))
        b_c = float(np.clip(0.75 * b_h + 0.25 * float(rng_c.uniform(0.85, 1.15)), 0.85, 1.15))
        c_c = float(np.clip(0.75 * c_h + 0.25 * float(rng_c.uniform(0.85, 1.15)), 0.85, 1.15))
        g_c = float(np.clip(0.75 * g_h + 0.25 * float(rng_c.uniform(0.90, 1.10)), 0.90, 1.10))
        sig_c = float(rng_c.uniform(0.0, 1.8))

        def _apply_fixed(rgb: np.ndarray, bg: float, cg: float, gm: float, ns: float, n_rng: np.random.Generator) -> np.ndarray:
            img = np.asarray(rgb, dtype=np.float32) / 255.0
            img = np.power(np.clip(img, 1e-5, 1.0), gm)
            m = img.mean(axis=(0, 1), keepdims=True)
            img = ((img - m) * cg + m) * bg * 255.0
            if ns > 0.0:
                img = img + n_rng.normal(0.0, ns, size=img.shape).astype(np.float32)
            return np.ascontiguousarray(np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8))

        for t in range(L):
            tr_i = int(frame_to_tr_idx[s0 + t])
            assert tr_i >= 0, "Mild photo augmentation hit non-train frame!"
            h_out[tr_i] = _apply_fixed(base_head_tr[tr_i], b_h, c_h, g_h, sig_h, rng_h)
            c_out[tr_i] = _apply_fixed(base_chest_tr[tr_i], b_c, c_c, g_c, sig_c, rng_c)

    h_tok = extract_fn(backbone, h_out, device=device)
    c_tok = extract_fn(backbone, c_out, device=device)
    del h_out, c_out
    return h_tok, c_tok


def train_equal_snr_flow_policy_12c(
    arm_name: str,
    enc_model: Any,
    demo_h_tok: np.ndarray,
    demo_c_tok: np.ndarray,
    demo_prop: np.ndarray,
    demo_act: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    tr_ep_ids: Sequence[int],
    va_ep_ids: Sequence[int],
    out_dir: Path,
    device: Any,
    *,
    epochs: int = 120,
    batch_size: int = 128,
    equal_snr_sigma: float = DEFAULT_EQUAL_SNR_SIGMA_12C,
    use_view_dropout_parity_half: bool = False,
    aug_h_copies: Optional[List[np.ndarray]] = None,
    aug_c_copies: Optional[List[np.ndarray]] = None,
    frame_to_tr_idx: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], str]:
    """Exact Phase 10B proven Equal-SNR Rectified Flow recipe adapted cleanly for `z_ctrl=128D`."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file as safetensors_save
    from torch.utils.data import DataLoader, TensorDataset

    from phase11c_subspace_cali_jepa import (
        ACTION_DIM,
        PROPRIO_DIM,
        Z_CTRL_DIM,
        G1NavReachFlowPolicy,
        module_state_checksum,
        norm_q01_q99,
        set_all_seeds,
        sha256_file,
    )

    enc_sha_before = module_state_checksum(enc_model)
    enc_model.eval()

    @torch.no_grad()
    def _encode_pairs(ht: np.ndarray, ct: np.ndarray, drop_mode: Optional[np.ndarray] = None) -> np.ndarray:
        zs = []
        for i in range(0, len(ht), 128):
            hb = torch.from_numpy(ht[i : i + 128]).to(device, dtype=torch.float32)
            cb = torch.from_numpy(ct[i : i + 128]).to(device, dtype=torch.float32)
            dh = dc = None
            if drop_mode is not None and not enc_model.raw_control:
                dm = drop_mode[i : i + 128]
                dh = torch.from_numpy(dm == 1).to(device)
                dc = torch.from_numpy(dm == 2).to(device)
            zh, zc, _, _ = enc_model.encode_views_from_tokens(hb, cb)
            zs.append(
                enc_model.fuse_view_latents(zh, zc, drop_head_mask=dh, drop_chest_mask=dc).detach().float().cpu().numpy()
            )
        return np.concatenate(zs, axis=0)

    z_clean = _encode_pairs(demo_h_tok, demo_c_tok)

    def _build_split(z_arr: np.ndarray, ep_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        zps, zcs, props, chs = [], [], [], []
        for ep in ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(L):
                idx = s0 + t
                prev = s0 + max(0, t - 1)
                ch = np.empty((CHUNK_SIZE_12C, ACTION_DIM), dtype=np.float32)
                for k in range(CHUNK_SIZE_12C):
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

    tr_zp_c, tr_zc_c, tr_pr, tr_ch = _build_split(z_clean, tr_ep_ids)
    va_zp, va_zc, va_pr, va_ch = _build_split(z_clean, va_ep_ids)

    # Clean-only normalization stats (NO z/pr clipping, exact 10B recipe!)
    z_mean = tr_zc_c.mean(axis=0).astype(np.float32)
    z_std_raw = tr_zc_c.std(axis=0).astype(np.float32)
    z_std = np.where(z_std_raw < 1e-4, 1.0, z_std_raw).astype(np.float32)
    post_std = float(np.mean(((tr_zc_c - z_mean) / z_std).std(axis=0)))
    assert abs(post_std - 1.0) < 1e-3, f"Equal-SNR post_norm_std={post_std} != 1.0"

    p_mean = pr_mean = tr_pr.mean(axis=0).astype(np.float32)
    p_std_raw = tr_pr.std(axis=0).astype(np.float32)
    p_std = np.where(p_std_raw < 1e-4, 1.0, p_std_raw).astype(np.float32)

    # Per-chunk-step (16,) q01/q99 (exact 10B fix for Phase 11C's collapsed (4,) bug!)
    flat_tr = tr_ch.reshape(len(tr_ch), -1)
    q01, q99 = compute_per_chunk_q01_q99_np(tr_ch)
    assert q01.shape == (CHUNK_SIZE_12C * ACTION_DIM,) == (FLAT_CHUNK_DIM_12C,)
    assert q99.shape == (CHUNK_SIZE_12C * ACTION_DIM,) == (FLAT_CHUNK_DIM_12C,)

    tr_zp_c_s = ((tr_zp_c - z_mean) / z_std).astype(np.float32)
    tr_zc_c_s = ((tr_zc_c - z_mean) / z_std).astype(np.float32)
    tr_pr_s = ((tr_pr - pr_mean) / p_std).astype(np.float32)
    tr_ch_n = norm_q01_q99(flat_tr, q01, q99)

    va_zp_s = ((va_zp - z_mean) / z_std).astype(np.float32)
    va_zc_s = ((va_zc - z_mean) / z_std).astype(np.float32)
    va_pr_s = ((va_pr - pr_mean) / p_std).astype(np.float32)
    va_ch_n = norm_q01_q99(va_ch.reshape(len(va_ch), -1), q01, q99)

    # Exact 2x sample parity pool across ALL 3 arms (matching 10B lines 736-775!)
    parity_zp_pool: List[np.ndarray] = []
    parity_zc_pool: List[np.ndarray] = []
    rng_vd = np.random.default_rng(12109)

    def _sample_ep_drop_modes(n_frames: int) -> np.ndarray:
        modes = np.zeros(n_frames, dtype=np.int32)
        for ep in tr_ep_ids:
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            u = float(rng_vd.random())
            if u < VIEW_DROPOUT_P_12C:
                modes[s0 : s0 + L] = 1
            elif u < 2.0 * VIEW_DROPOUT_P_12C:
                modes[s0 : s0 + L] = 2
        return modes

    if aug_h_copies is not None and aug_c_copies is not None and frame_to_tr_idx is not None:
        tr_global_ids = np.where(frame_to_tr_idx >= 0)[0]
        for k_c in range(len(aug_h_copies)):
            z_full_b = np.zeros_like(z_clean)
            if use_view_dropout_parity_half and not enc_model.raw_control:
                dm = _sample_ep_drop_modes(len(demo_h_tok))
                dm_tr = dm[tr_global_ids]
                z_tr_b = _encode_pairs(aug_h_copies[k_c], aug_c_copies[k_c], drop_mode=dm_tr)
            else:
                z_tr_b = _encode_pairs(aug_h_copies[k_c], aug_c_copies[k_c], drop_mode=None)
            z_full_b[tr_global_ids] = z_tr_b[frame_to_tr_idx[tr_global_ids]]
            zp_b, zc_b, _, _ = _build_split(z_full_b, tr_ep_ids)
            parity_zp_pool.append(((zp_b - z_mean) / z_std).astype(np.float32))
            parity_zc_pool.append(((zc_b - z_mean) / z_std).astype(np.float32))
    elif use_view_dropout_parity_half and not enc_model.raw_control:
        for _ in range(3):
            dm = _sample_ep_drop_modes(len(demo_h_tok))
            z_vd = _encode_pairs(demo_h_tok, demo_c_tok, drop_mode=dm)
            zp_v, zc_v, _, _ = _build_split(z_vd, tr_ep_ids)
            parity_zp_pool.append(((zp_v - z_mean) / z_std).astype(np.float32))
            parity_zc_pool.append(((zc_v - z_mean) / z_std).astype(np.float32))
    else:
        parity_zp_pool.append(tr_zp_c_s)
        parity_zc_pool.append(tr_zc_c_s)

    set_all_seeds(POLICY_INIT_SEED_12C)
    policy = G1NavReachFlowPolicy(
        embed_dim=Z_CTRL_DIM, proprio_dim=PROPRIO_DIM, chunk_size=CHUNK_SIZE_12C, action_dim=ACTION_DIM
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
    total_samples_per_epoch = int(len(tr_pr_2x))
    assert total_samples_per_epoch == 2 * len(tr_pr_s), "2x sample parity violated!"

    best_val = 1e9
    best_ep = 0
    best_sd: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        pool_i = (ep - 1) % len(parity_zp_pool)
        zp_2x = np.concatenate([tr_zp_c_s, parity_zp_pool[pool_i]], axis=0)
        zc_2x = np.concatenate([tr_zc_c_s, parity_zc_pool[pool_i]], axis=0)

        ds_tr = TensorDataset(
            torch.from_numpy(zp_2x), torch.from_numpy(zc_2x),
            torch.from_numpy(tr_pr_2x), torch.from_numpy(tr_ch_2x),
        )
        gen = torch.Generator().manual_seed(POLICY_INIT_SEED_12C + ep * 37)
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

        policy.train()
        tr_losses = []
        for zp, zc, pr, x1 in dl_tr:
            zp, zc, pr, x1 = zp.to(device), zc.to(device), pr.to(device), x1.to(device)
            zp_n = zp + torch.randn_like(zp) * float(equal_snr_sigma)
            zc_n = zc + torch.randn_like(zc) * float(equal_snr_sigma)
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

        # Best-val checkpoint selection using exact 10B fixed val_loss seed 999!
        policy.eval()
        with torch.no_grad():
            torch.manual_seed(999)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(999)
            x0_v = torch.randn_like(t_va_x1)
            t_v = torch.full((t_va_x1.size(0),), 0.5, device=device)
            xt_v = 0.5 * x0_v + 0.5 * t_va_x1
            val_loss = float(F.mse_loss(policy(xt_v, t_v, t_va_zp, t_va_zc, t_va_pr), t_va_x1 - x0_v).item())
        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_sd = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(
                f"[p12c:flow_{arm_name}] ep {ep:3d}/{epochs} | samples/ep={total_samples_per_epoch} | "
                f"tr_loss={np.mean(tr_losses):.5f} | val_loss={val_loss:.5f} (best={best_val:.5f} @ ep{best_ep})",
                flush=True,
            )

    assert best_sd is not None
    enc_sha_after = module_state_checksum(enc_model)
    assert enc_sha_before == enc_sha_after, f"CRITICAL: Encoder mutated during {arm_name} policy training!"

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"flow_policy_{arm_name}.safetensors"
    safetensors_save(best_sd, str(ckpt_path))
    stats_payload = {
        "arm_name": arm_name,
        "chunk_size": CHUNK_SIZE_12C,
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "embed_dim": Z_CTRL_DIM,
        "equal_snr_sigma": float(equal_snr_sigma),
        "post_norm_std": round(post_std, 6),
        "raw_z_mean_dim_std": round(float(np.mean(z_std_raw)), 6),
        "samples_per_epoch_2x_parity": total_samples_per_epoch,
        "n_train_clean": int(len(tr_pr_s)),
        "n_val_samples": int(len(va_pr_s)),
        "z_pr_clipped": False,
        "q01_shape": list(q01.shape),
        "q99_shape": list(q99.shape),
        "best_val_epoch": int(best_ep),
        "best_val_flow_mse": round(best_val, 6),
        "policy_init_seed": POLICY_INIT_SEED_12C,
        "init_checksum": init_sha,
        "num_aug_parity_copies": len(aug_h_copies) if aug_h_copies is not None else 0,
        "z_mean": z_mean.tolist(),
        "z_std": z_std.tolist(),
        "p_mean": p_mean.tolist(),
        "p_std": p_std.tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "ckpt_sha256": sha256_file(ckpt_path),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    stats_path = out_dir / f"flow_stats_{arm_name}.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    return stats_payload, init_sha


def main() -> int:
    import torch
    from safetensors.torch import save_file as safetensors_save

    import phase9b_train_jepa_and_policy as _p9b_train_mod
    from phase8b_train_jepa_and_policy import build_demo_windows
    from phase9b_train_jepa_and_policy import extract_orthogonal_photo_train_tokens
    from phase10b_mujoco_bg import verify_v10_palette_disjointness
    from phase11c_subspace_cali_jepa import (
        CAL_VAL_SEED_MAX,
        CAL_VAL_SEED_MIN,
        DEFAULT_DINOV2_DIR,
        IMMUTABLE_PHASE7B_DIR,
        WM_TRAIN_SEED_MAX,
        WM_TRAIN_SEED_MIN,
        Z_CTRL_DIM,
        Z_NUIS_DIM,
        ActionStandardScaler,
        SubspaceCALIJEPAV11,
        assert_no_blind_seed_leakage_11c,
        is_training_only_wm_key_11c,
        set_all_seeds,
        sha256_file,
    )
    from phase11c_train import (
        _extract_single_cam_tokens_hw_amp,
        evaluate_subspace_health_and_anti_bg_11c,
        train_subspace_jepa_stage1,
    )

    parser = argparse.ArgumentParser(description="Phase 12C Step 12C-1: Subspace-CALI-JEPA-v12 + Exact 10B Flow Recipe")
    parser.add_argument("--data-dir", default=str(IMMUTABLE_PHASE7B_DIR))
    parser.add_argument("--bg-dir", required=True)
    parser.add_argument("--out-dir", default=str(DEFAULT_PHASE12C_DIR))
    parser.add_argument("--wm-epochs", type=int, default=55)
    parser.add_argument("--policy-epochs", type=int, default=120)
    parser.add_argument("--equal-snr-sigma", type=float, default=DEFAULT_EQUAL_SNR_SIGMA_12C)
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
    print(f"[p12c_train] Frozen DINOv2-Small ({bb.weights_sha256[:16]}...) on {device} (amp={amp_tok_name})", flush=True)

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
            ep_starts, ep_lengths, ep_seeds, tr_ep_ids, frame_to_tr_idx, rng_seed_offset=1220000, device=device,
        )
        ph1_h, ph1_c = extract_orthogonal_photo_train_tokens(
            bb, train_bg_npz["head_rgb_bg"][0], train_bg_npz["chest_rgb_bg"][0],
            ep_starts, ep_lengths, ep_seeds, tr_ep_ids, frame_to_tr_idx, rng_seed_offset=1225000, device=device,
        )
    finally:
        _p9b_train_mod.extract_single_cam_tokens_batched = _orig_p9b_ext

    # Mild non-OOD-leaking photometric jitter (strictly disjoint from visual_ood!) for invariance training
    mild_h, mild_c = extract_mild_photo_train_tokens_12c(
        bb, demos_npz["head_rgb"][tr_frame_ids], demos_npz["chest_rgb"][tr_frame_ids],
        ep_starts, ep_lengths, ep_seeds, tr_ep_ids, frame_to_tr_idx,
        rng_seed_offset=1230000, device=device, extract_fn=_extract_single_cam_tokens_hw_amp,
    )
    photo_h_copies = [ph0_h, ph1_h, mild_h]
    photo_c_copies = [ph0_c, ph1_c, mild_c]

    bg_toks: Dict[str, np.ndarray] = {}
    for key in (
        "ctx_h0", "ctx_c0", "ctx_h1", "ctx_c1",
        "a_h0", "a_c0", "a_h1", "a_c1", "a_h2", "a_c2",
        "b_h0", "b_c0", "b_h1", "b_c1", "b_h2", "b_c2",
    ):
        bg_toks[key] = _extract_single_cam_tokens_hw_amp(bb, val_forks_bg_npz[key], device=device)

    tr_f_wins, tr_a_wins = build_demo_windows(ep_starts, ep_lengths, tr_ep_ids)
    for _k in ("head_rgb", "chest_rgb"):
        demos_npz.pop(_k, None)
    del forks_npz, train_bg_npz, tmp_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    wm_reports: Dict[str, Any] = {}
    health_reports: Dict[str, Any] = {}
    policy_reports: Dict[str, Any] = {}
    policy_init_shas: Dict[str, str] = {}
    stripped_wm_audit: Dict[str, Any] = {}

    shared_aug_h = bg_h_copies + photo_h_copies[:2]
    shared_aug_c = bg_c_copies + photo_c_copies[:2]

    for arm_name in ARM_NAMES_12C:
        is_raw = arm_name == "g1_raw_bg_photo_v12"
        is_zero = arm_name == "g1_jepa_v12_zeroaug"
        set_all_seeds(WM_INIT_SEED_12C)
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
                "backbone_stripped": not any(k.startswith("backbone.") for k in sd_stripped),
            }

        health_reports[arm_name] = evaluate_subspace_health_and_anti_bg_11c(
            model, demo_h_tok, demo_c_tok, demos_npz["rel_goal_body_3d"],
            tr_frame_ids, va_frame_ids, bg_toks, val_forks_bg_npz, act_scaler, device,
        )

        # Exact 10B 2x parity across ALL 3 arms!
        p_stats, init_sha = train_equal_snr_flow_policy_12c(
            arm_name, model, demo_h_tok, demo_c_tok, demos_npz["proprio_14d"], demos_npz["actions"],
            ep_starts, ep_lengths, tr_ep_ids, va_ep_ids, out_dir, device,
            epochs=args.policy_epochs,
            equal_snr_sigma=args.equal_snr_sigma,
            use_view_dropout_parity_half=(not is_raw),
            aug_h_copies=None if is_zero else shared_aug_h,
            aug_c_copies=None if is_zero else shared_aug_c,
            frame_to_tr_idx=None if is_zero else frame_to_tr_idx,
        )
        policy_init_shas[arm_name] = init_sha
        policy_reports[arm_name] = {
            k: v for k, v in p_stats.items() if k not in ("z_mean", "z_std", "p_mean", "p_std", "q01", "q99")
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    init_vals = list(policy_init_shas.values())
    assert all(s == init_vals[0] for s in init_vals), f"REM-P4-3 init mismatch: {policy_init_shas}"
    spe_vals = [policy_reports[a]["samples_per_epoch_2x_parity"] for a in ARM_NAMES_12C]
    assert all(v == spe_vals[0] for v in spe_vals), f"2x sample parity mismatch: {spe_vals}"

    report = {
        "phase": "12C",
        "stage": "stage1_subspace_cali_v12_and_exact_10b_flow",
        "arms": list(ARM_NAMES_12C),
        "z_ctrl_dim": Z_CTRL_DIM,
        "z_nuis_dim": Z_NUIS_DIM,
        "equal_snr_sigma": float(args.equal_snr_sigma),
        "policy_init_seed": POLICY_INIT_SEED_12C,
        "policy_init_checksum": init_vals[0],
        "rem_p4_3_same_init_verified": True,
        "samples_per_epoch_2x_parity": spe_vals[0],
        "q01_q99_shape": [FLAT_CHUNK_DIM_12C],
        "z_pr_clipped": False,
        "best_val_checkpoint_selection": True,
        "mild_photo_spec": MILD_PHOTO_SPEC_12C,
        "action_scaler": act_scaler.to_dict(),
        "palette_disjointness": pal_check,
        "wm_reports": wm_reports,
        "stripped_wm_audit": stripped_wm_audit,
        "health_and_anti_bg": health_reports,
        "policy_reports": policy_reports,
    }
    rep_path = out_dir / "phase12c_stage1_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p12c_train] DONE -> {rep_path} (2x parity={spe_vals[0]}, q01/q99 shape=(16,), no clipping)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
