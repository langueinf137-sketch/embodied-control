#!/usr/bin/env python3
"""Phase 7A-2: StackCube-v1 Pure-Vision Sub-Centimeter Precision Breakthrough (100% Pure Vision, ZERO Goal Coords!).

Using the 3 frozen 22M Dual-View encoders from Part 7A-1:
  - Arm 1 (`stackcube_p7_standalone_v7`):                Zero-Aug Standalone encoder
  - Arm 2 (`stackcube_p7_split_distill_v7`):             Zero-Aug Split-View Dual-Teacher Distilled encoder
  - Arm 3 (`stackcube_p7_split_distill_v7_photojitter`): Split-View Dual-Teacher + Mild-PhotoJitter (±15%*) encoder

Trains REM-P4-3 bit-identical initialized `StackCube-v1` precision Equal-SNR (`0.0800`) Flow heads on
400 procedural Apache-2.0 Dual-View demos (`3000..3699`, `G1-0 >= 95%`, zero blind leakage!) using:
  1. STRICTLY ZERO goal coordinates (`causal_goal_4d == [0, 0, 0, 0]` hard-asserted train & test —
     100% pure Dual-View 224x224 pixels + 16D proprio!).
  2. Purely causal observable contact/placement-phase oversampling (`compute_causal_stackcube_sample_weights`
     accepting ONLY `(proprio_16d, actions, ep_starts, ep_lengths)` — ZERO privileged cube coordinates!):
       - Holding `cubeA` (`0.012 < fw < 0.032`)
       - Grasp / release transitions (`|delta_gripper_action| > 0.25`)
       - Terminal alignment / placement phase (`frame_ratio >= 0.55`)
  3. High-precision Equal-SNR Flow (`flow_epochs=200`, `chunk_size=8`, `ode_steps=12`, `2x` view parity).
  4. Closed-loop visual servoing (`replan_every=1`) across ALL 3 blind domains (`Clean ID / Visual OOD /
     Partial Occlusion`, `8000..8047`, `n=48 x 3 = 144` eps/arm) + Clean ID `replan_every=2` vs
     `replan_every=1` servoing-frequency ablation on the top arm!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
    Path("/scratch/embodied/runs/jepa_v3_vjepa2/pydeps"),
    Path("/scratch/embodied/repos/le-wm"),
    Path("/scratch/embodied/repos/vjepa2"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_4task_dualview_phase6 import (  # noqa: E402
    DualViewTabletopEnvWrapper,
    verify_stackcube_procedural_apache2,
)
from collect_stackcube_p7_400 import assert_no_blind_seed_leakage_p7  # noqa: E402
from flow_in_jepa_latent import denorm_q01_q99_torch  # noqa: E402
from lewm_model import get_lewm_git_sha  # noqa: E402
from phase4_eval_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
    EVAL_DOMAINS,
    IMG_SIZE,
    PROPRIO_DIM,
    PickCubeFunnelTracker,
    aggregate_pickcube_episodes,
    apply_domain_perturbation,
    compute_all_pairwise_stats,
    paired_stats_pickcube,
    sha256_file,
)
from phase5b_dualview_multitask import (  # noqa: E402
    GoalConditionedFlowPolicy,
    make_goal_flow_norm_tensors,
    make_photojitter_copy_array,
    sample_view_dropout_mask,
)
from phase6a_4task_dualview import (  # noqa: E402
    FINGER_HOLD_MAX_M_P6,
    FINGER_HOLD_MIN_M_P6,
    GOAL_DIM,
)
from phase7a_splitview_distill import (  # noqa: E402
    ARM_ORDER_P7A1,
    EXPECTED_INFERENCE_PARAM_COUNT,
    DualViewSplitDistillS1WorldModel,
)
from pretrained_jepa_v3 import (  # noqa: E402
    DEFAULT_DINOV2_DIR,
    FrozenPretrainedBackbone,
    module_state_checksum,
)
from vjepa2_ac_phase3b import assert_cuda_le_128, set_all_seeds  # noqa: E402
from vjepa2_s2_s1_phase4b import encode_images_dinov2_tokens, norm_q01_q99_torch  # noqa: E402

ARM_ORDER_P7A2: Tuple[str, ...] = (
    "stackcube_p7_standalone_v7",
    "stackcube_p7_split_distill_v7",
    "stackcube_p7_split_distill_v7_photojitter",
)

ARM_P7A2_TO_WM_NAME: Dict[str, str] = {
    ARM_ORDER_P7A2[0]: ARM_ORDER_P7A1[0],
    ARM_ORDER_P7A2[1]: ARM_ORDER_P7A1[1],
    ARM_ORDER_P7A2[2]: ARM_ORDER_P7A1[2],
}

GRIP_TRANS_DELTA_THRESH = 0.25
TERMINAL_FRAME_RATIO_THRESH = 0.55


# ---------------------------------------------------------------------------
# Purely Causal Observable Contact / Placement-Phase Sample Weighting (ZERO Privileged Coords!)
# ---------------------------------------------------------------------------

def compute_causal_stackcube_sample_weights(
    proprio_16d: np.ndarray,
    actions: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    hold_bonus: float = 1.0,
    terminal_bonus: float = 1.0,
    grip_trans_bonus: float = 1.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute per-frame causal oversampling weights using ONLY observable proprio, actions, & frame index.

    STRICTLY ZERO privileged cubeA/cubeB coordinates, ZERO `phys_9d`, ZERO `is_grasped` simulator flags!
      - Holding `cubeA`: `0.012 < fw < 0.032` from `proprio_16d[:, 7:9]`
      - Grasp / release transitions: `|delta_gripper_action| > 0.25` from `actions[:, 7]`
      - Terminal alignment / placement phase: `t / max(L - 1, 1) >= 0.55`
    """
    prop = np.asarray(proprio_16d, dtype=np.float32)
    act = np.asarray(actions, dtype=np.float32)
    N = len(prop)
    assert len(act) == N and prop.shape[1] == PROPRIO_DIM and act.shape[1] == ACTION_DIM

    weights = np.ones((N,), dtype=np.float64)
    holding_mask = np.zeros((N,), dtype=bool)
    grip_trans_mask = np.zeros((N,), dtype=bool)
    terminal_mask = np.zeros((N,), dtype=bool)

    for s0, L in zip(ep_starts, ep_lengths):
        s0_i, L_i = int(s0), int(L)
        denom = float(max(L_i - 1, 1))
        for t in range(L_i):
            idx = s0_i + t
            fw = 0.5 * float(prop[idx, 7] + prop[idx, 8])
            is_hold = (fw > FINGER_HOLD_MIN_M_P6) and (fw < FINGER_HOLD_MAX_M_P6)
            d_prev = abs(float(act[idx, 7] - act[idx - 1, 7])) if t > 0 else 0.0
            d_next = abs(float(act[idx + 1, 7] - act[idx, 7])) if (t + 1) < L_i else 0.0
            is_gtrans = max(d_prev, d_next) > GRIP_TRANS_DELTA_THRESH
            f_ratio = float(t) / denom
            is_term = f_ratio >= TERMINAL_FRAME_RATIO_THRESH

            w = 1.0
            if is_hold:
                w += float(hold_bonus)
                holding_mask[idx] = True
            if is_term:
                w += float(terminal_bonus)
                terminal_mask[idx] = True
            if is_gtrans:
                w += float(grip_trans_bonus)
                grip_trans_mask[idx] = True
            weights[idx] = w

    any_up = holding_mask | grip_trans_mask | terminal_mask
    stats = {
        "zero_privileged_inputs": True,
        "frac_holding_fw_0012_0032": round(float(holding_mask.mean()), 4),
        "frac_grip_transition_gt_025": round(float(grip_trans_mask.mean()), 4),
        "frac_terminal_ratio_ge_055": round(float(terminal_mask.mean()), 4),
        "frac_any_upweighted": round(float(any_up.mean()), 4),
        "min_weight": round(float(weights.min()), 4),
        "mean_weight": round(float(weights.mean()), 4),
        "max_weight": round(float(weights.max()), 4),
    }
    return weights, stats


def build_stackcube_precision_flow_dataset(
    z_frames_list: Sequence[np.ndarray],
    proprio_16d: np.ndarray,
    actions: np.ndarray,
    qpos: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    train_ep_mask: np.ndarray,
    chunk_size: int = 8,
) -> Dict[str, Any]:
    """Build Equal-SNR (post_norm_std == 1.0000) pure-vision StackCube Flow dataset with STRICT ZERO goal_4d!"""
    assert len(z_frames_list) >= 1
    N = len(actions)
    # Hard-enforce strictly zero 4D goal feature (100% pure Dual-View pixels + 16D proprio!)
    zero_goal_4d = np.zeros((N, GOAL_DIM), dtype=np.float32)
    frame_weights, weight_stats = compute_causal_stackcube_sample_weights(
        proprio_16d, actions, ep_starts, ep_lengths,
    )
    num_ep = len(ep_starts)

    def _collect(z_arr: np.ndarray, is_train: bool):
        zs, ps, gs, chs, ws = [], [], [], [], []
        for ep in range(num_ep):
            if bool(train_ep_mask[ep]) != bool(is_train):
                continue
            s0, L = int(ep_starts[ep]), int(ep_lengths[ep])
            for t in range(L):
                idx = s0 + t
                q_cur = qpos[idx, :7]
                chunk = np.zeros((chunk_size, ACTION_DIM), dtype=np.float32)
                for k in range(chunk_size):
                    a_k = actions[s0 + min(t + k, L - 1)]
                    chunk[k, :7] = a_k[:7] - q_cur
                    chunk[k, 7] = a_k[7]
                zs.append(z_arr[idx])
                ps.append(proprio_16d[idx])
                gs.append(zero_goal_4d[idx])
                chs.append(chunk)
                ws.append(frame_weights[idx])
        return (
            np.asarray(zs, dtype=np.float32),
            np.asarray(ps, dtype=np.float32),
            np.asarray(gs, dtype=np.float32),
            np.asarray(chs, dtype=np.float32),
            np.asarray(ws, dtype=np.float64),
        )

    tr_parts = [_collect(zv, True) for zv in z_frames_list]
    tr_z = np.concatenate([x[0] for x in tr_parts], axis=0)
    tr_p = np.concatenate([x[1] for x in tr_parts], axis=0)
    tr_g = np.concatenate([x[2] for x in tr_parts], axis=0)
    tr_c = np.concatenate([x[3] for x in tr_parts], axis=0)
    tr_w = np.concatenate([x[4] for x in tr_parts], axis=0)
    va_z, va_p, va_g, va_c, _ = _collect(z_frames_list[0], False)

    assert np.all(tr_g == 0.0) and np.all(va_g == 0.0), "CRITICAL: Non-zero goal coordinate leaked into StackCube!"

    z_mean = tr_z.mean(axis=0).astype(np.float32)
    z_std = np.maximum(tr_z.std(axis=0), 1e-4).astype(np.float32)
    p_mean = tr_p.mean(axis=0).astype(np.float32)
    p_std = np.maximum(tr_p.std(axis=0), 1e-4).astype(np.float32)
    g_mean = np.zeros(GOAL_DIM, dtype=np.float32)
    g_std = np.ones(GOAL_DIM, dtype=np.float32)

    flat_c = tr_c.reshape(-1, ACTION_DIM)
    a_q01 = np.percentile(flat_c, 1.0, axis=0).astype(np.float32)
    a_q99 = np.percentile(flat_c, 99.0, axis=0).astype(np.float32)
    a_q01[7], a_q99[7] = -1.0, 1.0
    a_q99 = a_q01 + np.maximum(a_q99 - a_q01, 1e-3)

    tr_z_std = (tr_z - z_mean) / z_std
    post_std = float(tr_z_std.std(axis=0).mean())
    assert abs(post_std - 1.0) < 0.02, f"Equal-SNR drift: {post_std}"

    return {
        "tr_z_std": tr_z_std.astype(np.float32),
        "va_z_std": ((va_z - z_mean) / z_std).astype(np.float32),
        "tr_p_norm": ((tr_p - p_mean) / p_std).astype(np.float32),
        "va_p_norm": ((va_p - p_mean) / p_std).astype(np.float32),
        "tr_g_norm": tr_g.astype(np.float32),
        "va_g_norm": va_g.astype(np.float32),
        "tr_chunk": tr_c.astype(np.float32),
        "va_chunk": va_c.astype(np.float32),
        "tr_weights": tr_w,
        "weight_audit": weight_stats,
        "z_mean": z_mean, "z_std": z_std,
        "p_mean": p_mean, "p_std": p_std,
        "g_mean": g_mean, "g_std": g_std,
        "a_q01": a_q01, "a_q99": a_q99,
        "task_dim": 0,
        "chunk_size": chunk_size,
        "num_train_views_concatenated": len(z_frames_list),
        "num_train_samples_per_epoch": int(len(tr_z)),
        "raw_z_mean_dim_std": round(float(tr_z.std(axis=0).mean()), 5),
        "post_norm_z_mean_dim_std": round(post_std, 5),
        "zero_goal_coords_hard_asserted": True,
    }


def train_stackcube_precision_flow(
    data: Dict[str, Any],
    pol: GoalConditionedFlowPolicy,
    epochs: int,
    batch_size: int,
    lr: float,
    latent_noise_std: float,
    ode_steps: int,
    seed: int,
    device: torch.device,
    ckpt_path: Path,
    tag: str,
) -> Tuple[GoalConditionedFlowPolicy, Dict[str, Any]]:
    """Train pre-initialized (REM-P4-3 verified!) StackCube precision Equal-SNR Flow policy."""
    set_all_seeds(seed)
    cs = int(data["chunk_size"])
    q01_f = np.tile(data["a_q01"], cs).astype(np.float32)
    q99_f = np.tile(data["a_q99"], cs).astype(np.float32)
    q01_t = torch.from_numpy(q01_f).to(device).unsqueeze(0)
    q99_t = torch.from_numpy(q99_f).to(device).unsqueeze(0)

    tr_y_flat = torch.from_numpy(data["tr_chunk"].reshape(len(data["tr_chunk"]), -1))
    va_y_flat = torch.from_numpy(data["va_chunk"].reshape(len(data["va_chunk"]), -1))
    tr_y_n = norm_q01_q99_torch(tr_y_flat.to(device), q01_t, q99_t).cpu()
    va_y_n = norm_q01_q99_torch(va_y_flat.to(device), q01_t, q99_t).cpu()

    assert float(np.abs(data["tr_g_norm"]).max()) == 0.0
    assert float(np.abs(data["va_g_norm"]).max()) == 0.0

    tr_ds = TensorDataset(
        torch.from_numpy(data["tr_z_std"]),
        torch.from_numpy(data["tr_p_norm"]),
        torch.from_numpy(data["tr_g_norm"]),
        tr_y_n,
    )
    va_ds = TensorDataset(
        torch.from_numpy(data["va_z_std"]),
        torch.from_numpy(data["va_p_norm"]),
        torch.from_numpy(data["va_g_norm"]),
        va_y_n,
    )
    samp_gen = torch.Generator().manual_seed(seed + 41)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(data["tr_weights"]),
        num_samples=len(tr_ds),
        replacement=True,
        generator=samp_gen,
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_l1 = float("inf")
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    last_mse = 0.0

    for ep in range(1, epochs + 1):
        pol.train()
        ls = []
        for zb, pb, gb, y1 in tr_loader:
            zb, pb, gb, y1 = zb.to(device), pb.to(device), gb.to(device), y1.to(device)
            if latent_noise_std > 0.0:
                zb = zb + torch.randn_like(zb) * latent_noise_std
            y0 = torch.randn_like(y1)
            t = torch.rand((y1.shape[0],), device=device)
            xt = (1.0 - t.unsqueeze(-1)) * y0 + t.unsqueeze(-1) * y1
            opt.zero_grad(set_to_none=True)
            vp = pol(xt, t, zb, pb, gb, None)
            loss = (vp - (y1 - y0)).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            ls.append(float(loss.item()))
        sched.step()
        last_mse = float(np.mean(ls))

        if ep in (1, epochs // 2, epochs) or (ep % 20 == 0) or (ep >= epochs - 30 and ep % 5 == 0):
            pol.eval()
            errs = []
            with torch.no_grad():
                gv = torch.Generator(device=device).manual_seed(seed + 777)
                dt = 1.0 / float(ode_steps)
                for zb, pb, gb, y1 in va_loader:
                    zb, pb, gb, y1 = zb.to(device), pb.to(device), gb.to(device), y1.to(device)
                    x = torch.randn(y1.shape, device=device, generator=gv)
                    for k in range(ode_steps):
                        tv = torch.full((y1.shape[0],), (k + 0.5) * dt, device=device)
                        x = x + dt * pol(x, tv, zb, pb, gb, None)
                    errs.append(float((x - y1).abs().mean().item()))
            vl1 = float(np.mean(errs))
            if vl1 < best_l1:
                best_l1 = vl1
                best_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}

    assert best_sd is not None
    pol.load_state_dict(best_sd)
    pol.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    safetensors_save({k: v.contiguous() for k, v in best_sd.items()}, str(tmp))
    tmp.replace(ckpt_path)
    print(
        f"[{tag}] Precision Flow trained {epochs}ep | val_ode_l1={best_l1:.4f} | "
        f"samples/ep={data['num_train_samples_per_epoch']} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return pol, {
        "policy_params": int(sum(p.numel() for p in pol.parameters())),
        "epochs": int(epochs),
        "chunk_size": cs,
        "ode_steps": int(ode_steps),
        "num_train_views_concatenated": int(data["num_train_views_concatenated"]),
        "num_train_samples_per_epoch": int(data["num_train_samples_per_epoch"]),
        "latent_noise_std": float(latent_noise_std),
        "post_norm_z_mean_dim_std": float(data["post_norm_z_mean_dim_std"]),
        "effective_relative_noise_snr": round(float(latent_noise_std) / max(float(data["post_norm_z_mean_dim_std"]), 1e-6), 6),
        "causal_contact_weight_audit": data["weight_audit"],
        "zero_goal_coords_hard_asserted": True,
        "final_train_flow_mse": round(last_mse, 6),
        "best_val_ode_l1": round(best_l1, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


@torch.no_grad()
def evaluate_stackcube_precision_domain(
    arm_name: str,
    domain: str,
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    wm: DualViewSplitDistillS1WorldModel,
    pol: GoalConditionedFlowPolicy,
    norm_t: Dict[str, torch.Tensor],
    test_seeds: List[int],
    max_macro_steps: int,
    replan_every: int,
    ode_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Closed-loop blind StackCube-v1 evaluator (STRICT ZERO goal coords, pure-model CUDA timing!)."""
    wm.eval()
    pol.eval()
    low_t = torch.from_numpy(wrapper.act_low).to(device).view(1, 1, ACTION_DIM)
    high_t = torch.from_numpy(wrapper.act_high).to(device).view(1, 1, ACTION_DIM)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)

    all_step_lats_ms: List[float] = []
    replan_lats_ms: List[float] = []
    ep_rows: List[Dict[str, Any]] = []
    nonzero_goal_count = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep_seed in test_seeds:
        st = wrapper.reset(seed=ep_seed)
        funnel = PickCubeFunnelTracker(st["cube_pos"], st["goal_pos"], st["tcp_pose"][:3])
        gen = torch.Generator(device=device).manual_seed(770000 + ep_seed)
        cur_chunk: Optional[np.ndarray] = None
        cursor = 0
        steps_taken = 0

        for step in range(max_macro_steps):
            if cur_chunk is None or cursor >= replan_every:
                # Strictly apply CPU domain perturbation BEFORE pure-model GPU timer t0!
                b_rgb = apply_domain_perturbation(st["base_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="base_camera")
                h_rgb = apply_domain_perturbation(st["hand_rgb"], domain, ep_seed=ep_seed, step_idx=step, camera="hand_camera")

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                bt = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
                ht = torch.from_numpy(h_rgb).to(device).unsqueeze(0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    both_toks = dino_bb.extract_tokens(torch.cat([bt, ht], dim=0))
                    z_raw = wm.encode_dual_tokens(both_toks[0:1], both_toks[1:2], view_mask=None).float()

                z_std = (z_raw - norm_t["z_mean"]) / norm_t["z_std"]
                p_raw = torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0)
                p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]

                # STRICT ZERO goal_pos on StackCube-v1 (100% pure pixels + 16D proprio!)
                cg_t = zero_cg_t
                if float(cg_t.abs().max().item()) > 0.0:
                    nonzero_goal_count += 1

                cand_n = pol.sample_chunks(z_std, p_std, cg_t, task_oh=None, num_samples=1, ode_steps=ode_steps, generator=gen)
                cand_rel = denorm_q01_q99_torch(
                    cand_n.reshape(1, -1), norm_t["q01_f"].unsqueeze(0), norm_t["q99_f"].unsqueeze(0)
                ).reshape(1, pol.chunk_size, ACTION_DIM)
                q_arm = torch.from_numpy(st["qpos"][:7]).to(device).view(1, 1, 7)
                cand_abs = cand_rel.clone()
                cand_abs[:, :, :7] = cand_abs[:, :, :7] + q_arm
                cur_chunk = torch.clamp(cand_abs, low_t, high_t)[0].detach().cpu().numpy()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                replan_lats_ms.append(dt_ms)
                all_step_lats_ms.append(dt_ms)
                cursor = 0
            else:
                all_step_lats_ms.append(0.0)

            act = cur_chunk[min(cursor, len(cur_chunk) - 1)]
            cursor += 1
            st = wrapper.step_action(act, repeat=ACTION_REPEAT)
            steps_taken += 1
            funnel.update(st["cube_pos"], st["tcp_pose"][:3], st["is_grasped"], st["is_success"])
            if st["is_success"]:
                break

        row = funnel.summarize(seed=ep_seed, final_cube_pos=st["cube_pos"], macro_steps=steps_taken)
        row["task_id"] = "StackCube-v1"
        row["near_stack_under_3cm"] = bool(row["min_cube_to_goal_dist_m"] <= 0.03)
        ep_rows.append(row)

    assert nonzero_goal_count == 0, "CRITICAL: StackCube-v1 leaked non-zero goal coordinate!"
    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    agg = aggregate_pickcube_episodes(f"{arm_name}__StackCube-v1__{domain}", domain, ep_rows, all_step_lats_ms, peak_mib)
    rp_arr = np.asarray(replan_lats_ms, dtype=np.float64) if replan_lats_ms else np.zeros(1)
    agg["mean_replan_latency_ms"] = round(float(np.mean(rp_arr)), 3)
    agg["p95_replan_latency_ms"] = round(float(np.percentile(rp_arr, 95)), 3)
    agg["near_stack_under_3cm_rate"] = round(float(np.mean([e["near_stack_under_3cm"] for e in ep_rows])), 4)
    agg["replan_every"] = int(replan_every)
    agg["ode_steps"] = int(ode_steps)
    agg["arm"] = arm_name
    agg["task_id"] = "StackCube-v1"
    agg["zero_goal_pos_enforced"] = True
    return agg


def compute_stackcube_pooled_n144(
    eval_by_domain: Dict[str, Dict[str, Any]],
    arm_order: Sequence[str] = ARM_ORDER_P7A2,
) -> Dict[str, Any]:
    """Pool StackCube-v1 blind episodes across all 3 domains (`n = 48 x 3 = 144`/arm) with exhaustive `C(3,2)` stats."""
    pooled_arms: Dict[str, Any] = {}
    for arm in arm_order:
        eps_all, step_ls, rep_ls = [], [], []
        per_dom_sr = {}
        for d_idx, dom in enumerate(EVAL_DOMAINS):
            rec = eval_by_domain[dom][arm]
            per_dom_sr[dom] = round(float(rec["success_rate"]) * 100.0, 2)
            step_ls.append(float(rec["mean_step_latency_ms"]))
            rep_ls.append(float(rec["mean_replan_latency_ms"]))
            for e in rec["episodes"]:
                e2 = dict(e)
                e2["seed"] = d_idx * 100000 + int(e["seed"])
                eps_all.append(e2)
        agg = aggregate_pickcube_episodes(f"{arm}__pooled3dom_n144", "all_3_domains", eps_all, step_ls, 0.0)
        agg["mean_step_latency_ms"] = round(float(np.mean(step_ls)), 3)
        agg["mean_replan_latency_ms"] = round(float(np.mean(rep_ls)), 3)
        agg["per_domain_sr_pct"] = per_dom_sr
        pooled_arms[arm] = agg
    return {
        "arms": pooled_arms,
        "paired_stats_n144": compute_all_pairwise_stats(pooled_arms, arm_order),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7A-2: StackCube-v1 Pure-Vision Sub-Centimeter Precision Evaluation")
    ap.add_argument("--stackcube-h5", type=Path, default=Path("/scratch/embodied/datasets/jepa_ms3_stackcube_demos_p7_400_224.h5"))
    ap.add_argument("--wm-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v7_4task/wm_models"))
    ap.add_argument("--dinov2-dir", type=Path, default=DEFAULT_DINOV2_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/embodied/runs/jepa_v7_4task"))
    ap.add_argument("--flow-epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--ode-steps", type=int, default=12)
    ap.add_argument("--replan-every", type=int, default=1)
    ap.add_argument("--max-macro-steps", type=int, default=100)
    ap.add_argument("--latent-noise-std", type=float, default=0.08)
    ap.add_argument("--view-dropout-p", type=float, default=0.20)
    ap.add_argument("--jitter-strength", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7200)
    ap.add_argument("--reuse-trained-ckpts", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
    t_start_all = time.perf_counter()
    assert_cuda_le_128()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hc6_stack = verify_stackcube_procedural_apache2()

    # 1. Load 400 Procedural Apache-2.0 StackCube-v1 Dual-View Demos (zero blind leakage!)
    assert args.stackcube_h5.is_file(), f"Missing 400-demo StackCube HDF5: {args.stackcube_h5}"
    ds_sha = sha256_file(args.stackcube_h5)
    with h5py.File(args.stackcube_h5, "r") as fd:
        ep_seeds = fd["ep_seeds"][:].astype(np.int64)
        assert_no_blind_seed_leakage_p7(ep_seeds)
        assert "base_pixels" in fd and "hand_pixels" in fd
        base_rgb = fd["base_pixels"][:]
        hand_rgb = fd["hand_pixels"][:]
        actions = fd["actions"][:].astype(np.float32)
        qpos = fd["qpos"][:].astype(np.float32)
        proprio_16d = fd["proprio_16d"][:].astype(np.float32)
        ep_starts = fd["ep_starts"][:].astype(np.int64)
        ep_lengths = fd["ep_lengths"][:].astype(np.int64)

    n_ep = len(ep_starts)
    n_tr = int(n_ep * 0.90)
    train_ep_mask = np.zeros(n_ep, dtype=bool)
    train_ep_mask[:n_tr] = True
    print(
        f"[p7a2] Loaded {n_ep} StackCube-v1 Dual-View demos ({len(actions)} frames, train={n_tr}/val={n_ep-n_tr}, "
        f"seeds={int(ep_seeds.min())}..{int(ep_seeds.max())}, sha={ds_sha[:12]})",
        flush=True,
    )

    # 2. Extract Frozen 22M DINOv2-Small Dual-View tokens (clean + Mild-PhotoJitter for Arm 3)
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device)
    dino_sha_before = module_state_checksum(dino_bb)
    t_d = time.perf_counter()
    dino_base = encode_images_dinov2_tokens(dino_bb, base_rgb, device, batch_size=64)
    dino_hand = encode_images_dinov2_tokens(dino_bb, hand_rgb, device, batch_size=64)
    pj_base_px = make_photojitter_copy_array(base_rgb, seed=args.seed + 501, strength=args.jitter_strength)
    pj_hand_px = make_photojitter_copy_array(hand_rgb, seed=args.seed + 502, strength=args.jitter_strength)
    dino_pj_base = encode_images_dinov2_tokens(dino_bb, pj_base_px, device, batch_size=64)
    dino_pj_hand = encode_images_dinov2_tokens(dino_bb, pj_hand_px, device, batch_size=64)
    del base_rgb, hand_rgb, pj_base_px, pj_hand_px
    gc.collect()
    print(f"[p7a2:dino] Encoded 400-demo clean + PhotoJitter DINOv2 Dual-View tokens in {time.perf_counter()-t_d:.1f}s", flush=True)

    # 3. Load & Freeze ALL 3 Part 7A-1 Dual-View Encoders (`strict=True`, exact 9,768,290 inference params!)
    wms: Dict[str, DualViewSplitDistillS1WorldModel] = {}
    wm_shas_before: Dict[str, str] = {}
    wm_ckpt_audit: Dict[str, Dict[str, Any]] = {}
    for arm_name in ARM_ORDER_P7A2:
        wm_file = args.wm_dir / f"{ARM_P7A2_TO_WM_NAME[arm_name]}.safetensors"
        assert wm_file.is_file(), f"Missing frozen Part 7A-1 WM checkpoint: {wm_file}"
        wmo = DualViewSplitDistillS1WorldModel(
            token_dim=dino_bb.token_dim, embed_dim=192, action_dim=8, history_size=3, use_s2_distill_heads=False,
        ).to(device)
        wmo.load_state_dict(safetensors_load(str(wm_file)), strict=True)
        assert wmo.inference_param_count() == EXPECTED_INFERENCE_PARAM_COUNT
        wmo.eval()
        for p in wmo.parameters():
            p.requires_grad_(False)
        wms[arm_name] = wmo
        wm_shas_before[arm_name] = module_state_checksum(wmo)
        wm_ckpt_audit[arm_name] = {
            "wm_source_arm": ARM_P7A2_TO_WM_NAME[arm_name],
            "wm_checkpoint_path": str(wm_file),
            "wm_checkpoint_sha256": sha256_file(wm_file),
            "inference_param_count": wmo.inference_param_count(),
        }

    @torch.no_grad()
    def _encode_dual_bank(wmo: DualViewSplitDistillS1WorldModel, bt_np: np.ndarray, ht_np: np.ndarray, drop_p: float, rng_seed: int) -> np.ndarray:
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        outs = []
        for i in range(0, len(bt_np), 256):
            bb = torch.from_numpy(bt_np[i : i + 256]).to(device)
            hh = torch.from_numpy(ht_np[i : i + 256]).to(device)
            vm = sample_view_dropout_mask(len(bb), p_drop=drop_p, device=device, generator=gen) if drop_p > 0 else None
            outs.append(wmo.encode_dual_tokens(bb, hh, view_mask=vm).cpu().numpy())
        return np.concatenate(outs, axis=0)

    # Equal 2x view parity across all 3 arms!
    z_views_by_arm = {
        ARM_ORDER_P7A2[0]: [
            _encode_dual_bank(wms[ARM_ORDER_P7A2[0]], dino_base, dino_hand, 0.0, args.seed + 101),
            _encode_dual_bank(wms[ARM_ORDER_P7A2[0]], dino_base, dino_hand, args.view_dropout_p, args.seed + 102),
        ],
        ARM_ORDER_P7A2[1]: [
            _encode_dual_bank(wms[ARM_ORDER_P7A2[1]], dino_base, dino_hand, 0.0, args.seed + 101),
            _encode_dual_bank(wms[ARM_ORDER_P7A2[1]], dino_base, dino_hand, args.view_dropout_p, args.seed + 102),
        ],
        ARM_ORDER_P7A2[2]: [
            _encode_dual_bank(wms[ARM_ORDER_P7A2[2]], dino_base, dino_hand, 0.0, args.seed + 101),
            _encode_dual_bank(wms[ARM_ORDER_P7A2[2]], dino_pj_base, dino_pj_hand, args.view_dropout_p, args.seed + 102),
        ],
    }
    del dino_base, dino_hand, dino_pj_base, dino_pj_hand
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Train 3 REM-P4-3 Bit-Identical Initialized StackCube-v1 Precision Flow Heads!
    fl_dir = args.out_dir / "stackcube_precision_flow"
    flow_meta: Dict[str, Any] = {}
    arm_objs: Dict[str, Tuple[DualViewSplitDistillS1WorldModel, GoalConditionedFlowPolicy, Dict[str, torch.Tensor]]] = {}
    flow_init_ref: Optional[Dict[str, torch.Tensor]] = None
    flow_init_tensors_equal = 0

    for arm_name in ARM_ORDER_P7A2:
        fdata = build_stackcube_precision_flow_dataset(
            z_views_by_arm[arm_name], proprio_16d, actions, qpos, ep_starts, ep_lengths, train_ep_mask, chunk_size=args.chunk_size,
        )
        set_all_seeds(args.seed + 700)
        pol = GoalConditionedFlowPolicy(
            embed_dim=int(fdata["tr_z_std"].shape[1]),
            proprio_dim=PROPRIO_DIM,
            goal_dim=GOAL_DIM,
            task_dim=0,
            chunk_size=args.chunk_size,
            action_dim=ACTION_DIM,
            hidden_dim=512,
            num_blocks=4,
        ).to(device)
        if flow_init_ref is None:
            flow_init_ref = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
            flow_init_tensors_equal = len(flow_init_ref)
        else:
            assert all(torch.equal(flow_init_ref[k], pol.state_dict()[k].detach().cpu()) for k in flow_init_ref), (
                f"REM-P4-3 Flow init mismatch on {arm_name}!"
            )

        fp = fl_dir / f"flow_{arm_name}.safetensors"
        if args.reuse_trained_ckpts and fp.is_file():
            pol.load_state_dict(safetensors_load(str(fp)), strict=True)
            pol.eval()
            fm = {
                "reused_from_disk": True,
                "policy_params": int(sum(p.numel() for p in pol.parameters())),
                "epochs": int(args.flow_epochs),
                "chunk_size": int(args.chunk_size),
                "ode_steps": int(args.ode_steps),
                "num_train_views_concatenated": int(fdata["num_train_views_concatenated"]),
                "num_train_samples_per_epoch": int(fdata["num_train_samples_per_epoch"]),
                "latent_noise_std": float(args.latent_noise_std),
                "post_norm_z_mean_dim_std": float(fdata["post_norm_z_mean_dim_std"]),
                "effective_relative_noise_snr": round(float(args.latent_noise_std) / max(float(fdata["post_norm_z_mean_dim_std"]), 1e-6), 6),
                "causal_contact_weight_audit": fdata["weight_audit"],
                "zero_goal_coords_hard_asserted": True,
                "checkpoint_path": str(fp),
                "checkpoint_sha256": sha256_file(fp),
            }
            print(f"[p7a2:flow] Loaded trained {fp.name} ({fm['checkpoint_sha256'][:12]})", flush=True)
        else:
            pol, fm = train_stackcube_precision_flow(
                fdata, pol, epochs=args.flow_epochs, batch_size=args.batch_size, lr=args.lr,
                latent_noise_std=args.latent_noise_std, ode_steps=args.ode_steps,
                seed=args.seed + 700, device=device, ckpt_path=fp, tag=f"flow_{arm_name}",
            )
        flow_meta[arm_name] = fm
        arm_objs[arm_name] = (wms[arm_name], pol, make_goal_flow_norm_tensors(fdata, device))

    print(f"[p7a2:init] REM-P4-3 Flow init VERIFIED: {flow_init_tensors_equal}/{flow_init_tensors_equal} bit-identical tensors across ALL 3 arms", flush=True)

    # 5. Blind Closed-Loop Evaluation (`8000..8047`, n=48 x 3 domains = 144/arm, replan_every=1)
    test_seeds = list(BLIND_EVAL_SEEDS)
    eval_by_domain: Dict[str, Dict[str, Any]] = {dom: {} for dom in EVAL_DOMAINS}
    pairwise_by_domain: Dict[str, Dict[str, Any]] = {}

    wrapper = DualViewTabletopEnvWrapper("StackCube-v1", img_size=IMG_SIZE, max_episode_steps=(args.max_macro_steps + 15) * ACTION_REPEAT)
    try:
        for dom in EVAL_DOMAINS:
            for arm_name in ARM_ORDER_P7A2:
                wmo, pol, nt = arm_objs[arm_name]
                res = evaluate_stackcube_precision_domain(
                    arm_name, dom, wrapper, dino_bb, wmo, pol, nt,
                    test_seeds, args.max_macro_steps, args.replan_every, args.ode_steps, device,
                )
                eval_by_domain[dom][arm_name] = res
                fn = res["funnel"]
                print(
                    f"[p7a2:eval] StackCube-v1 | {dom:17s} | {arm_name:41s} | "
                    f"SR={res['success_count']:2d}/48 ({res['success_rate']*100:5.2f}%) "
                    f"R={fn['reached_cube_rate']*100:4.0f}% G={fn['grasped_cube_rate']*100:4.0f}% "
                    f"L={fn['lifted_cube_rate']*100:4.0f}% <3cm={res['near_stack_under_3cm_rate']*100:4.0f}% "
                    f"d={res['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step={res['mean_step_latency_ms']:4.1f}ms",
                    flush=True,
                )
            pairwise_by_domain[dom] = compute_all_pairwise_stats(eval_by_domain[dom], ARM_ORDER_P7A2)

        # 6. Clean ID Servoing-Frequency Ablation on Top Arm (`replan_every=1` vs `replan_every=2`)
        top_arm = max(
            ARM_ORDER_P7A2,
            key=lambda a: (
                int(eval_by_domain["clean_id"][a]["success_count"]),
                -float(eval_by_domain["clean_id"][a]["mean_final_cube_to_goal_dist_m"]),
            ),
        )
        wmo_top, pol_top, nt_top = arm_objs[top_arm]
        res_rep2 = evaluate_stackcube_precision_domain(
            f"{top_arm}__replan2", "clean_id", wrapper, dino_bb, wmo_top, pol_top, nt_top,
            test_seeds, args.max_macro_steps, 2, args.ode_steps, device,
        )
        res_rep1 = eval_by_domain["clean_id"][top_arm]
        ablation_stats = paired_stats_pickcube(
            f"{top_arm}_replan1",
            f"{top_arm}_replan2",
            res_rep1["episodes"],
            res_rep2["episodes"],
        )
        print(
            f"[p7a2:ablation] Top arm={top_arm} Clean ID | replan=1: {res_rep1['success_count']}/48 ({res_rep1['success_rate']*100:.2f}%, {res_rep1['mean_step_latency_ms']:.1f}ms) "
            f"vs replan=2: {res_rep2['success_count']}/48 ({res_rep2['success_rate']*100:.2f}%, {res_rep2['mean_step_latency_ms']:.1f}ms) | "
            f"dSR={ablation_stats['sr_diff_pct_pts']:+.2f}pp mc_p={ablation_stats['mcnemar_exact_p_2sided']:.5g} dist_t={ablation_stats['dist_paired_t_p']:.5g}",
            flush=True,
        )
    finally:
        wrapper.close()

    # Verify frozen encoders remained 100% immutable!
    assert module_state_checksum(dino_bb) == dino_sha_before, "CRITICAL: Frozen DINOv2-Small mutated!"
    for arm_name in ARM_ORDER_P7A2:
        assert module_state_checksum(wms[arm_name]) == wm_shas_before[arm_name], f"CRITICAL: Frozen WM {arm_name} mutated!"

    pooled_n144 = compute_stackcube_pooled_n144(eval_by_domain, ARM_ORDER_P7A2)

    print("\n================ PHASE 7A-2 STACKCUBE-V1 PRECISION SUMMARY (PURE VISION, 0-GOAL) ================", flush=True)
    for dom in EVAL_DOMAINS:
        print(f"--- {dom} (n=48) ---", flush=True)
        for arm in ARM_ORDER_P7A2:
            r = eval_by_domain[dom][arm]
            fn = r["funnel"]
            print(
                f"  {arm:41s} | SR={r['success_count']:2d}/48 ({r['success_rate']*100:5.2f}%) "
                f"R={fn['reached_cube_rate']*100:5.1f}% G={fn['grasped_cube_rate']*100:5.1f}% L={fn['lifted_cube_rate']*100:5.1f}% "
                f"d={r['mean_final_cube_to_goal_dist_m']*100:5.2f}cm step={r['mean_step_latency_ms']:4.2f}ms",
                flush=True,
            )
    print("--- POOLED ALL 3 DOMAINS (n=144/arm) ---", flush=True)
    for arm in ARM_ORDER_P7A2:
        a = pooled_n144["arms"][arm]
        print(
            f"  {arm:41s} | SR={a['success_count']:3d}/144 ({a['success_rate']*100:5.2f}%) "
            f"by_dom={a['per_domain_sr_pct']} step={a['mean_step_latency_ms']:4.2f}ms",
            flush=True,
        )
    for pk, pv in pooled_n144["paired_stats_n144"].items():
        print(f"  PAIR {pk:78s} | dSR={pv['sr_diff_pct_pts']:+6.2f}pp mc_p={pv['mcnemar_exact_p_2sided']:.5g} dist_t={pv['dist_paired_t_p']:.5g}", flush=True)

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "7A-2",
        "task_id": "StackCube-v1",
        "license_tier": "commercial_safe",
        "arms": list(ARM_ORDER_P7A2),
        "upstream_lewm_sha": get_lewm_git_sha(),
        "gpu_name": torch.cuda.get_device_name(device),
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "hc6_stackcube_audit": hc6_stack,
        "dataset_audit": {
            "demos_path": str(args.stackcube_h5),
            "demos_sha256": ds_sha,
            "num_demos": int(n_ep),
            "num_train_demos": int(n_tr),
            "num_val_demos": int(n_ep - n_tr),
            "num_frames": int(len(actions)),
            "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
            "zero_blind_leakage": True,
        },
        "blind_eval_pool": {
            "seed_start": test_seeds[0],
            "seed_end": test_seeds[-1],
            "n_per_domain": len(test_seeds),
            "n_pooled_3domains": len(test_seeds) * len(EVAL_DOMAINS),
        },
        "pure_vision_contract": {
            "causal_goal_4d_strict_zero_train_and_test": True,
            "zero_privileged_coords_in_sampling_weights": True,
            "replan_every_main": int(args.replan_every),
            "ode_steps": int(args.ode_steps),
            "chunk_size": int(args.chunk_size),
        },
        "rem_p4_3_identical_init": {
            "flow_tensors_equal_across_all_3_arms": int(flow_init_tensors_equal),
        },
        "frozen_dinov2_weights_sha256": dino_bb.weights_sha256,
        "frozen_dinov2_checksum_unchanged": True,
        "frozen_wm_encoders": wm_ckpt_audit,
        "frozen_wm_checksums_unchanged": True,
        "flow_training": flow_meta,
        "eval_by_domain_n48": eval_by_domain,
        "pairwise_by_domain_n48": pairwise_by_domain,
        "pooled_3domains_n144": pooled_n144,
        "servoing_ablation_clean_id_n48": {
            "top_arm": top_arm,
            "replan_every_1": res_rep1,
            "replan_every_2": res_rep2,
            "paired_stats_replan1_vs_replan2": ablation_stats,
        },
        "total_elapsed_s": round(time.perf_counter() - t_start_all, 2),
    }
    out_json = args.out_dir / "phase7a2_stackcube_precision_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[p7a2] Saved {out_json} (total={report['total_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
