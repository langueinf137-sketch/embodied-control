#!/usr/bin/env python3
"""Phase 11A End-to-End Pipeline (Remediated P1-1/P1-2/P1-3): Safe Residual RL + Real SAPIEN 6-DoF Wrench.

Fixes ALL 3 Supervisor Pre-Flight P1s:
  - P1-1: Identical `replan=2` chunk execution protocol in BOTH training AND eval; residual head consumes
          REAL frozen Phase 10A `pol.encode_spatial_features(...)["h_spatial"]` (256D Motion-Spatial-CALI!).
          ZERO `.view(256, 3).mean()` channel collapsing!
  - P1-2: Expanded to `360` online residual RL episodes (`30 iters x 12 eps/iter`) mixing `30%` Real 3D BG-Rand
          (`train_3d`, strictly `seeds < 8000`) + held-out validation checkpoint selection (`seeds 7800..7823`,
          strictly `< 8000`) before single blind eval on `8000..8047`!
  - P1-3: Hard `assert wrench_gate["passed"]` aborting immediately on fake/zero contact; records exact
          `nonzero_contact_step_ratio` during BOTH training AND blind eval rollouts!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from collect_4task_dualview_phase6 import DualViewTabletopEnvWrapper  # noqa: E402
from flow_in_jepa_latent import denorm_q01_q99_torch  # noqa: E402
from phase4_eval_contract import ACTION_DIM, ACTION_REPEAT, IMG_SIZE, PROPRIO_DIM  # noqa: E402
from phase6a_4task_dualview import GOAL_DIM, TASK_TO_IDX  # noqa: E402
from phase8a_spatial_stackcube import AbsoluteChunkEnsembleBuffer  # noqa: E402
from phase9a_vjepa2_spatial_4task import (  # noqa: E402
    NUM_TASK_TOKENS,
    SpatialCrossAttnFlowPolicyV9,
    is_p9a_training_only_key,
)
from phase10a_ms3_bg_rand import (  # noqa: E402
    capture_ms3_bg_snapshot,
    randomize_ms3_bg_materials,
    refresh_wrapper_obs_after_bg_change,
    restore_ms3_bg_materials,
)
from phase11a_residual_force import (  # noqa: E402
    ARM_NAMES_11A,
    SafeResidualRLHeadV11,
    compare_paired_binary_11a,
    enforce_non_pickcube_zero_goal,
    extract_real_sapien_ee_wrench,
    sha256_file_11a,
    verify_contact_wrench_free_space_vs_contact,
    verify_frozen_base_sha256,
)
from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone, set_all_seeds  # noqa: E402

BLIND_SEEDS_11A: List[int] = list(range(8000, 8048))  # n=48 strictly held-out!
VAL_SELECT_SEEDS_11A: List[int] = list(range(7800, 7824))  # n=24 held-out val (<8000) for checkpoint selection!
TRAIN_RL_SEED_BASE = 3000
CHUNK_SIZE_11A = 8
MAX_MACRO_STEPS_11A = 75
REPLAN_EVERY_11A = 2
ODE_STEPS_11A = 4


def _load_p10a_4task_norm_stats(device: torch.device, stats_json: Optional[Path] = None) -> Dict[str, torch.Tensor]:
    """Load exact 4-task Phase 10A relative-chunk norm stats (`a_{t+k}[:7] - qpos_t[:7]`, `a_q01[7]=-1, a_q99[7]=1`)."""
    cand = stats_json if stats_json is not None else (Path(__file__).resolve().parent / "p10a_4task_norm_stats.json")
    assert cand.is_file(), f"Missing exact 4-task Phase 10A norm stats JSON: {cand}"
    doc = json.loads(cand.read_text(encoding="utf-8"))
    p_mean = np.asarray(doc["p_mean"], dtype=np.float32)
    p_std = np.maximum(np.asarray(doc["p_std"], dtype=np.float32), 1e-4)
    g_mean = np.asarray(doc["g_mean"], dtype=np.float32)
    g_std = np.maximum(np.asarray(doc["g_std"], dtype=np.float32), 1e-4)
    a_q01 = np.asarray(doc["a_q01"], dtype=np.float32)
    a_q99 = np.asarray(doc["a_q99"], dtype=np.float32)
    assert a_q01.shape == (ACTION_DIM,) and a_q99.shape == (ACTION_DIM,)
    assert float(np.max(np.abs(a_q01[:7]))) < 1.5 and float(np.max(np.abs(a_q99[:7]))) < 1.5, (
        f"Refusing non-relative action quantiles: q01={a_q01}, q99={a_q99}"
    )
    print(f"[p11a] Loaded exact 4-task Phase 10A relative-chunk norm stats ({doc.get('n_frames_train')} frames) from {cand.name}", flush=True)
    return {
        "p_mean": torch.from_numpy(p_mean).to(device).unsqueeze(0),
        "p_std": torch.from_numpy(p_std).to(device).unsqueeze(0),
        "g_mean": torch.from_numpy(g_mean).to(device).unsqueeze(0),
        "g_std": torch.from_numpy(g_std).to(device).unsqueeze(0),
        "q01_f": torch.from_numpy(np.tile(a_q01, CHUNK_SIZE_11A)).to(device),
        "q99_f": torch.from_numpy(np.tile(a_q99, CHUNK_SIZE_11A)).to(device),
    }


def _load_frozen_p10a_base(base_ckpt: Path, device: torch.device) -> Tuple[SpatialCrossAttnFlowPolicyV9, str]:
    base_sha = sha256_file_11a(base_ckpt)
    pol = SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=32, num_motion_keypoints=16,
        d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=GOAL_DIM,
        num_tasks=NUM_TASK_TOKENS, task_emb_dim=32,
        chunk_size=CHUNK_SIZE_11A, action_dim=ACTION_DIM,
        use_cali_idm=False, use_vjepa2_distill=False,
    ).to(device).eval()
    sd = safetensors_load(str(base_ckpt), device="cpu")
    sd_clean = {k: v for k, v in sd.items() if not is_p9a_training_only_key(k)}
    pol.load_state_dict(sd_clean, strict=True)
    for p in pol.parameters():
        p.requires_grad_(False)
    return pol, base_sha


@torch.no_grad()
def _extract_cali_h_spatial_and_chunk(
    dino_bb: FrozenPretrainedBackbone,
    pol: SpatialCrossAttnFlowPolicyV9,
    norm_t: Dict[str, torch.Tensor],
    st: Dict[str, Any],
    prev_step_base_rgb: Optional[np.ndarray],
    prev_step_hand_rgb: Optional[np.ndarray],
    task_id_t: torch.Tensor,
    zero_cg_t: torch.Tensor,
    gen: torch.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Extract REAL frozen Phase 10A `h_spatial` (256D) with EXACT stride-1 `tok(t)-tok(t-1)` + base chunk (8x8)."""
    bt = torch.from_numpy(st["base_rgb"]).to(device).unsqueeze(0)
    ht = torch.from_numpy(st["hand_rgb"]).to(device).unsqueeze(0)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        if prev_step_base_rgb is not None and prev_step_hand_rgb is not None:
            pb = torch.from_numpy(prev_step_base_rgb).to(device).unsqueeze(0)
            ph = torch.from_numpy(prev_step_hand_rgb).to(device).unsqueeze(0)
            toks = dino_bb.extract_tokens(torch.cat([bt, ht, pb, ph], dim=0))
            base_tok = toks[0:1]
            hand_tok = toks[1:2]
            base_p = base_tok[:, 1:, :].float()
            hand_p = hand_tok[:, 1:, :].float()
            delta_b = base_p - toks[2:3, 1:, :].float()
            delta_h = hand_p - toks[3:4, 1:, :].float()
        else:
            toks = dino_bb.extract_tokens(torch.cat([bt, ht], dim=0))
            base_tok = toks[0:1]
            hand_tok = toks[1:2]
            base_p = base_tok[:, 1:, :].float()
            hand_p = hand_tok[:, 1:, :].float()
            delta_b = torch.zeros_like(base_p)
            delta_h = torch.zeros_like(hand_p)

        # REAL trained Phase 10A Motion-Spatial-CALI `h_spatial` (256D)!
        sp = pol.encode_spatial_features(
            base_tok, hand_tok, delta_base_tokens=delta_b, delta_hand_tokens=delta_h
        )
        h_spatial = sp["h_spatial"].float()  # (1, 256)

        p_raw = torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0)
        p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]
        enforce_non_pickcube_zero_goal("StackCube-v1", zero_cg_t)
        g_std = (zero_cg_t - norm_t["g_mean"]) / norm_t["g_std"]
        cand_n = pol.sample_chunks(
            base_tok, hand_tok, p_std, g_std,
            delta_base_tokens=delta_b, delta_hand_tokens=delta_h,
            task_ids=task_id_t, view_mask=None,
            ode_steps=ODE_STEPS_11A, ode_solver="rk2", generator=gen,
        )
    cand_rel = denorm_q01_q99_torch(
        cand_n.float().reshape(1, -1), norm_t["q01_f"].unsqueeze(0), norm_t["q99_f"].unsqueeze(0)
    ).reshape(CHUNK_SIZE_11A, ACTION_DIM).detach().cpu().numpy()
    base_act_n = cand_n.float()[0, 0:1, :]
    return h_spatial, base_act_n, cand_rel


def _run_wrench_verification_gate(wrapper: DualViewTabletopEnvWrapper) -> Dict[str, Any]:
    """Verify real SAPIEN 6-DoF contact wrench using absolute `pd_joint_pos` targets (NOT deltas!)."""
    free_ws, cont_ws = [], []
    st0 = wrapper.reset(seed=3001)
    q_home = np.asarray(st0["proprio_16d"][:7], dtype=np.float32).copy()
    # 1) Hold current home pose in free space (gripper open=1.0 -> zero table/cube contact!)
    a_hold = np.concatenate([q_home, np.array([1.0], dtype=np.float32)])
    for _ in range(5):
        wrapper.step_action(a_hold)
    for _ in range(4):
        wrapper.step_action(a_hold)
        free_ws.append(extract_real_sapien_ee_wrench(wrapper.env))
    # 2) Sweep smoothly forward/down onto tabletop in pd_joint_pos (open gripper -> pure external table/cube contact)
    q_table = np.array([0.0, 0.85, 0.0, -1.55, 0.0, 2.40, 0.785], dtype=np.float32)
    for k in range(1, 36):
        alpha = min(1.0, k / 20.0)
        q_cmd = (1.0 - alpha) * q_home + alpha * q_table
        a_dn = np.concatenate([q_cmd, np.array([1.0], dtype=np.float32)])
        wrapper.step_action(a_dn)
        w = extract_real_sapien_ee_wrench(wrapper.env)
        if float(np.linalg.norm(w)) > 1e-2:
            cont_ws.append(w)
    if not cont_ws:
        # Secondary sweep deeper down along shoulder/elbow extension
        q_deep = np.array([0.0, 1.05, 0.0, -1.35, 0.0, 2.40, 0.785], dtype=np.float32)
        for k in range(1, 26):
            alpha = min(1.0, k / 15.0)
            q_cmd = (1.0 - alpha) * q_table + alpha * q_deep
            wrapper.step_action(np.concatenate([q_cmd, np.array([1.0], dtype=np.float32)]))
            w = extract_real_sapien_ee_wrench(wrapper.env)
            if float(np.linalg.norm(w)) > 1e-2:
                cont_ws.append(w)
    res = verify_contact_wrench_free_space_vs_contact(free_ws, cont_ws)
    print(f"[p11a] REAL SAPIEN WRENCH GATE (pd_joint_pos, q_home={np.round(q_home, 3).tolist()}): {res}", flush=True)
    if not res["passed"]:
        # Dump raw SAPIEN contacts for unambiguous root-cause logging before hard abort
        try:
            unw = getattr(wrapper.env, "unwrapped", wrapper.env)
            cs = unw.scene.get_contacts() if hasattr(unw, "scene") else []
            print(f"[p11a] DIAG n_contacts={len(cs)} sample={[(str(c.bodies[0].name), str(c.bodies[1].name)) for c in cs[:10]]}", flush=True)
        except Exception as exc:
            print(f"[p11a] DIAG failed: {exc}", flush=True)
    # P1-3 hard abort!
    assert res["passed"], f"REAL SAPIEN WRENCH GATE FAILED — ABORTING: {res}"
    return res


def _compute_stackcube_reward(st: Dict[str, Any], wrench_6d: np.ndarray, prev_dist: float) -> Tuple[float, float]:
    rew = 10.0 if bool(st.get("is_success", False)) else 0.0
    if bool(st.get("is_grasped", False)):
        rew += 0.08
    dist = float(np.linalg.norm(np.asarray(st["cube_pos"], np.float32) - np.asarray(st["goal_pos"], np.float32)))
    if np.isfinite(dist) and np.isfinite(prev_dist):
        rew += float(np.clip((prev_dist - dist) * 5.0, -0.5, 0.5))
    f_norm = float(np.linalg.norm(wrench_6d[:3]))
    if f_norm > 25.0:
        rew -= 0.01 * min(f_norm - 25.0, 100.0)
    return float(rew), dist


@torch.no_grad()
def _eval_arm_seeds(
    arm_name: str,
    head: Optional[SafeResidualRLHeadV11],
    use_force: bool,
    domain: str,
    seeds: List[int],
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    pol: SpatialCrossAttnFlowPolicyV9,
    norm_t: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    """Exact `replan=2` closed-loop evaluator logging SR, latency, and real nonzero contact-step ratio!"""
    if head is not None:
        head.eval()
    tid_t = torch.full((1,), TASK_TO_IDX["StackCube-v1"], device=device, dtype=torch.long)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
    is_3d_bg = domain == "real_3d_bg_swap"
    bg_snap = capture_ms3_bg_snapshot(wrapper.env) if is_3d_bg else None

    outcomes, lats_ms, max_fs = [], [], []
    total_steps = 0
    contact_steps = 0
    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=CHUNK_SIZE_11A, action_dim=ACTION_DIM,
        act_low=wrapper.act_low, act_high=wrapper.act_high,
        k_ema=0.0, k_grip=0.0, grip_window=1, use_ema=False,
    )
    try:
        for ep_seed in seeds:
            st = wrapper.reset(seed=ep_seed)
            if is_3d_bg:
                randomize_ms3_bg_materials(wrapper.env, np.random.default_rng(1000000 + ep_seed), palette_split="eval_unseen_3d", enable_textures=True, base_snapshot=bg_snap)
                st = refresh_wrapper_obs_after_bg_change(wrapper)
            gen = torch.Generator(device=device).manual_seed(1110000 + ep_seed)
            buf.reset()
            prev_step_b_rgb: Optional[np.ndarray] = None
            prev_step_h_rgb: Optional[np.ndarray] = None
            ok = False
            ep_mf = 0.0
            for step in range(MAX_MACRO_STEPS_11A):
                if step % REPLAN_EVERY_11A == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    h_sp, ba_n, chunk_rel = _extract_cali_h_spatial_and_chunk(
                        dino_bb, pol, norm_t, st, prev_step_b_rgb, prev_step_h_rgb, tid_t, zero_cg_t, gen, device
                    )
                    if head is not None:
                        pr_t = (torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                        w_np = extract_real_sapien_ee_wrench(wrapper.env)
                        w_t = torch.from_numpy(w_np).to(device).unsqueeze(0)
                        da_t, _, _, _ = head.act(h_sp, pr_t, ba_n, w_t if use_force else None, deterministic=True)
                        chunk_rel = chunk_rel + da_t[0].cpu().numpy()[None, :] * 0.25
                    buf.push_relative_chunk(step, st["qpos"][:7], chunk_rel)
                    act = buf.get_action(step)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    lats_ms.append((time.perf_counter() - t0) * 1000.0)
                else:
                    act = buf.get_action(step)
                prev_step_b_rgb = st["base_rgb"]
                prev_step_h_rgb = st["hand_rgb"]
                st = wrapper.step_action(act)
                w_chk = extract_real_sapien_ee_wrench(wrapper.env)
                fn = float(np.linalg.norm(w_chk[:3]))
                ep_mf = max(ep_mf, fn)
                total_steps += 1
                if fn > 1e-3:
                    contact_steps += 1
                if bool(st.get("is_success", False)):
                    ok = True
                    break
            outcomes.append(ok)
            max_fs.append(ep_mf)
    finally:
        if bg_snap is not None:
            restore_ms3_bg_materials(wrapper.env, bg_snap)

    return {
        "arm_name": arm_name, "domain": domain, "n": len(outcomes),
        "success_count": int(sum(outcomes)), "success_rate": round(sum(outcomes) / len(outcomes), 4),
        "mean_replan_ms": round(float(np.mean(lats_ms)), 3) if lats_ms else 0.0,
        "mean_step_ms_replan2": round(float(np.mean(lats_ms)) / 2.0, 3) if lats_ms else 0.0,
        "mean_max_force_n": round(float(np.mean(max_fs)), 3),
        "nonzero_contact_step_ratio": round(contact_steps / max(1, total_steps), 4),
        "outcomes": [bool(x) for x in outcomes],
    }


def _train_residual_arm(
    arm_name: str,
    use_force: bool,
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    pol: SpatialCrossAttnFlowPolicyV9,
    norm_t: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    num_iters: int = 30,
    eps_per_iter: int = 12,
    out_dir: Path,
) -> Tuple[SafeResidualRLHeadV11, Dict[str, Any]]:
    """Train with 1:1 `replan=2` execution alignment, 30% `train_3d` BG-Rand, & held-out val selection!"""
    set_all_seeds(11110 + (1 if use_force else 0))
    head = SafeResidualRLHeadV11(
        vis_feat_dim=256, proprio_dim=PROPRIO_DIM, base_action_dim=ACTION_DIM,
        residual_scale=0.18, use_force=use_force,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=2.5e-4, weight_decay=1e-4)
    tid_t = torch.full((1,), TASK_TO_IDX["StackCube-v1"], device=device, dtype=torch.long)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=CHUNK_SIZE_11A, action_dim=ACTION_DIM,
        act_low=wrapper.act_low, act_high=wrapper.act_high,
        k_ema=0.0, k_grip=0.0, grip_window=1, use_ema=False,
    )
    bg_snap = capture_ms3_bg_snapshot(wrapper.env)
    rng = np.random.default_rng(11150 + (1 if use_force else 0))

    history = []
    best_val_sr = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_iter = 0
    total_tr_steps = 0
    contact_tr_steps = 0
    t0 = time.perf_counter()

    try:
        for it in range(1, num_iters + 1):
            vf_b, pr_b, ba_b, da_b, lp_b, wr_b, ret_b, adv_b = [], [], [], [], [], [], [], []
            it_sr = 0
            it_max_f = 0.0
            for e in range(eps_per_iter):
                ep_seed = TRAIN_RL_SEED_BASE + (it - 1) * eps_per_iter + e
                assert ep_seed < 7800, f"Seed overlap with val/blind: {ep_seed}"
                st = wrapper.reset(seed=ep_seed)
                # Mix 30% real 3D BG-Rand (`train_3d` disjoint palette) to prevent 3D BG regression!
                use_bg = bool(rng.random() < 0.30)
                if use_bg:
                    randomize_ms3_bg_materials(wrapper.env, np.random.default_rng(700000 + ep_seed), palette_split="train_3d", enable_textures=True, base_snapshot=bg_snap)
                    st = refresh_wrapper_obs_after_bg_change(wrapper)
                gen = torch.Generator(device=device).manual_seed(110000 + ep_seed)
                buf.reset()
                prev_step_b_rgb: Optional[np.ndarray] = None
                prev_step_h_rgb: Optional[np.ndarray] = None
                ep_vfs, ep_prs, ep_bas, ep_das, ep_lps, ep_wrs, ep_rews, ep_vals = [], [], [], [], [], [], [], []
                prev_d = float(np.linalg.norm(np.asarray(st["cube_pos"], np.float32) - np.asarray(st["goal_pos"], np.float32)))
                ep_ok = False
                for step in range(0, MAX_MACRO_STEPS_11A, REPLAN_EVERY_11A):
                    h_sp, ba_n, chunk_rel = _extract_cali_h_spatial_and_chunk(
                        dino_bb, pol, norm_t, st, prev_step_b_rgb, prev_step_h_rgb, tid_t, zero_cg_t, gen, device
                    )
                    pr_t = (torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                    w_np = extract_real_sapien_ee_wrench(wrapper.env)
                    w_t = torch.from_numpy(w_np).to(device).unsqueeze(0)
                    with torch.no_grad():
                        da_t, lp_t, val_t, _ = head.act(h_sp, pr_t, ba_n, w_t if use_force else None, deterministic=False)
                    chunk_eff = chunk_rel + da_t[0].cpu().numpy()[None, :] * 0.25
                    buf.push_relative_chunk(step, st["qpos"][:7], chunk_eff)

                    # Execute EXACTLY `REPLAN_EVERY_11A` steps (1:1 parity with eval & stride-1 RGB cache!)
                    win_rew = 0.0
                    for sub in range(REPLAN_EVERY_11A):
                        act = buf.get_action(step + sub)
                        prev_step_b_rgb = st["base_rgb"]
                        prev_step_h_rgb = st["hand_rgb"]
                        st = wrapper.step_action(act)
                        w_sub = extract_real_sapien_ee_wrench(wrapper.env)
                        fn = float(np.linalg.norm(w_sub[:3]))
                        it_max_f = max(it_max_f, fn)
                        total_tr_steps += 1
                        if fn > 1e-3:
                            contact_tr_steps += 1
                        r_sub, prev_d = _compute_stackcube_reward(st, w_sub, prev_d)
                        win_rew += r_sub
                        if bool(st.get("is_success", False)):
                            ep_ok = True
                            break
                    ep_vfs.append(h_sp.cpu()); ep_prs.append(pr_t.cpu()); ep_bas.append(ba_n.cpu())
                    ep_das.append(da_t.cpu()); ep_lps.append(lp_t.cpu()); ep_wrs.append(w_t.cpu())
                    ep_rews.append(win_rew); ep_vals.append(float(val_t.item()))
                    if ep_ok:
                        break
                if use_bg:
                    restore_ms3_bg_materials(wrapper.env, bg_snap)
                it_sr += int(ep_ok)
                gamma, lam = 0.98, 0.95
                T = len(ep_rews)
                rets = np.zeros(T, np.float32); advs = np.zeros(T, np.float32); gae = 0.0
                for t in reversed(range(T)):
                    nv = ep_vals[t + 1] if t + 1 < T else 0.0
                    delta = ep_rews[t] + gamma * nv - ep_vals[t]
                    gae = delta + gamma * lam * gae
                    advs[t] = gae; rets[t] = gae + ep_vals[t]
                vf_b.extend(ep_vfs); pr_b.extend(ep_prs); ba_b.extend(ep_bas)
                da_b.extend(ep_das); lp_b.extend(ep_lps); wr_b.extend(ep_wrs)
                ret_b.append(torch.from_numpy(rets)); adv_b.append(torch.from_numpy(advs))

            Vf = torch.cat(vf_b, 0).to(device); Pr = torch.cat(pr_b, 0).to(device)
            Ba = torch.cat(ba_b, 0).to(device); Da = torch.cat(da_b, 0).to(device)
            Lp = torch.cat(lp_b, 0).to(device); Wr = torch.cat(wr_b, 0).to(device)
            Ret = torch.cat(ret_b, 0).to(device); Adv = torch.cat(adv_b, 0).to(device)
            Adv = (Adv - Adv.mean()) / (Adv.std() + 1e-6)
            last_st = {}
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss, last_st = head.compute_kl_anchored_ppo_loss(Vf, Pr, Ba, Da, Lp, Adv, Ret, Wr if use_force else None, kl_coef=0.25)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()

            val_sr = None
            if it % 6 == 0 or it == num_iters:
                vr = _eval_arm_seeds(arm_name, head, use_force, "clean_id", VAL_SELECT_SEEDS_11A, wrapper, dino_bb, pol, norm_t, device)
                val_sr = vr["success_rate"]
                if val_sr >= best_val_sr:
                    best_val_sr = val_sr
                    best_iter = it
                    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                head.train()

            row = {"iter": it, "train_sr": round(it_sr / eps_per_iter, 4), "val_sr": val_sr, "max_force_n": round(it_max_f, 3), **last_st}
            history.append(row)
            print(f"[p11a:{arm_name}] iter={it:02d}/{num_iters} {row}", flush=True)
    finally:
        restore_ms3_bg_materials(wrapper.env, bg_snap)

    head.load_state_dict(best_sd, strict=True)
    ckpt_out = out_dir / f"{arm_name}.safetensors"
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(ckpt_out))
    return head, {
        "arm_name": arm_name, "use_force": use_force,
        "total_train_episodes": num_iters * eps_per_iter,
        "best_val_iter": best_iter, "best_val_sr": round(best_val_sr, 4),
        "train_nonzero_contact_step_ratio": round(contact_tr_steps / max(1, total_tr_steps), 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "ckpt_sha256": sha256_file_11a(ckpt_out),
        "history": history,
    }


def _render_preview_11a(report: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), dpi=125)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b"); ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc"); ax.xaxis.label.set_color("#cbd5e1"); ax.yaxis.label.set_color("#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8", linestyle="--")

    arms = list(ARM_NAMES_11A); lbls = ["Arm0\nFrozen 10A", "Arm1\nCALI+Prop", "Arm2\n+Real F_ee/τ_ee"]
    x = np.arange(len(arms)); w = 0.34
    ax = axes[0, 0]
    b1 = ax.bar(x - w / 2, [report["eval"][a]["clean_id"]["success_rate"] * 100.0 for a in arms], w, label="Clean ID", color="#38bdf8")
    b2 = ax.bar(x + w / 2, [report["eval"][a]["real_3d_bg_swap"]["success_rate"] * 100.0 for a in arms], w, label="Real 3D BG-Swap", color="#10b981")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", color="#f8fafc", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(0, 112); ax.set_ylabel("SR (%)")
    ax.set_title("A. StackCube-v1 Blind Eval (n=48/dom, 0 goal, replan=2)", fontsize=9.6, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

    ax = axes[0, 1]
    for arm, col in (("arm1_residual_vis_proprio", "#38bdf8"), ("arm2_residual_vis_proprio_force", "#10b981")):
        hist = report["train"][arm]["history"]
        ax.plot([h["iter"] for h in hist], [h["train_sr"] * 100.0 for h in hist], lw=1.6, alpha=0.8, color=col, label=f"{arm} (train)")
        vs = [(h["iter"], h["val_sr"] * 100.0) for h in hist if h["val_sr"] is not None]
        if vs:
            ax.scatter([p[0] for p in vs], [p[1] for p in vs], color=col, s=36, marker="D", edgecolor="#f8fafc", lw=0.5, label=f"{arm} (val)")
    ax.set_xlabel("PPO Iter (12 eps/iter, 30% train_3d)"); ax.set_ylabel("SR (%)"); ax.set_ylim(0, 108)
    ax.set_title("B. 360-ep Safe Residual RL + Val Checkpoint Select", fontsize=9.6, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.0)

    ax = axes[1, 0]
    lats = [report["eval"][a]["clean_id"]["mean_step_ms_replan2"] for a in arms]
    bars = ax.bar(x, lats, color=["#64748b", "#38bdf8", "#10b981"], width=0.52)
    ax.axhline(20.0, color="#ef4444", ls="--", lw=1.2, label="20 ms/step Budget")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}ms", ha="center", color="#f8fafc", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lbls); ax.set_ylim(0, max(lats) * 1.18); ax.set_ylabel("Amortized Step (ms)")
    ax.set_title("C. Pure-Model Step Latency (replan=2)", fontsize=9.6, fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

    ax = axes[1, 1]
    wg = report["wrench_gate"]
    cr2 = report["eval"]["arm2_residual_vis_proprio_force"]["clean_id"]["nonzero_contact_step_ratio"] * 100.0
    bars = ax.bar(["Free Space\nmax ||F||", "Contact\nmax ||F||"], [wg["free_space_max_norm"], wg["contact_max_norm"]], color=["#22d3ee", "#f59e0b"], width=0.45)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(0.05, wg["contact_max_norm"] * 0.04), f"{b.get_height():.3f} N", ha="center", color="#f8fafc", fontsize=8.5)
    ax.set_ylim(0, max(wg["contact_max_norm"] * 1.18, 10.0))
    ax.set_title(f"D. Real Wrench Gate PASS | Eval Contact Steps={cr2:.1f}%", fontsize=9.6, fontweight="bold")

    fig.suptitle(f"Phase 11A — CALI h_spatial + Safe Residual RL + Real 6-DoF Wrench ({report['gpu_name']})", color="#f8fafc", fontsize=11.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_png, dpi=120); plt.close(fig)
    assert out_png.stat().st_size < 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--stackcube-h5", default="")
    parser.add_argument("--dinov2-dir", default=str(DEFAULT_DINOV2_DIR))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--eps-per-iter", type=int, default=12)
    args = parser.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    base_ckpt = Path(args.base_ckpt)
    pol, base_sha_before = _load_frozen_p10a_base(base_ckpt, device)
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device).eval()

    wrapper = DualViewTabletopEnvWrapper("StackCube-v1", img_size=IMG_SIZE, max_episode_steps=(MAX_MACRO_STEPS_11A + 15) * ACTION_REPEAT)
    norm_t = _load_p10a_4task_norm_stats(device)

    wrench_gate = _run_wrench_verification_gate(wrapper)  # Hard assert inside!
    # Hard Pre-RL Base Sanity Gate on held-out val (`7800..7811`, strictly <8000) — catches norm/stride mismatches in ~20s!
    arm0_val12 = _eval_arm_seeds(
        "arm0_frozen_p10a_bc", None, False, "clean_id", VAL_SELECT_SEEDS_11A[:12], wrapper, dino_bb, pol, norm_t, device
    )
    print(f"[p11a] PRE-RL BASE SANITY GATE (val 7800..7811): SR={arm0_val12['success_count']}/12 ({arm0_val12['success_rate']*100:.1f}%), mean_max_force={arm0_val12['mean_max_force_n']:.1f} N, contact_ratio={arm0_val12['nonzero_contact_step_ratio']:.3f}", flush=True)
    assert arm0_val12["success_rate"] >= 0.50, f"PRE-RL BASE SANITY GATE FAILED (expected >=50% SR): {arm0_val12}"
    head1, tr1 = _train_residual_arm("arm1_residual_vis_proprio", False, wrapper, dino_bb, pol, norm_t, device, num_iters=args.iters, eps_per_iter=args.eps_per_iter, out_dir=out_dir)
    head2, tr2 = _train_residual_arm("arm2_residual_vis_proprio_force", True, wrapper, dino_bb, pol, norm_t, device, num_iters=args.iters, eps_per_iter=args.eps_per_iter, out_dir=out_dir)

    ev: Dict[str, Any] = {}
    for arm, h_obj, uf in (("arm0_frozen_p10a_bc", None, False), ("arm1_residual_vis_proprio", head1, False), ("arm2_residual_vis_proprio_force", head2, True)):
        ev[arm] = {
            "clean_id": _eval_arm_seeds(arm, h_obj, uf, "clean_id", BLIND_SEEDS_11A, wrapper, dino_bb, pol, norm_t, device),
            "real_3d_bg_swap": _eval_arm_seeds(arm, h_obj, uf, "real_3d_bg_swap", BLIND_SEEDS_11A, wrapper, dino_bb, pol, norm_t, device),
        }

    base_sha_after = verify_frozen_base_sha256(base_ckpt, base_sha_before)
    stats = {
        "clean_id_arm2_vs_arm0": compare_paired_binary_11a("arm0", "arm2", ev["arm0_frozen_p10a_bc"]["clean_id"]["outcomes"], ev["arm2_residual_vis_proprio_force"]["clean_id"]["outcomes"]),
        "clean_id_arm2_vs_arm1": compare_paired_binary_11a("arm1", "arm2", ev["arm1_residual_vis_proprio"]["clean_id"]["outcomes"], ev["arm2_residual_vis_proprio_force"]["clean_id"]["outcomes"]),
        "bg3d_arm2_vs_arm0": compare_paired_binary_11a("arm0", "arm2", ev["arm0_frozen_p10a_bc"]["real_3d_bg_swap"]["outcomes"], ev["arm2_residual_vis_proprio_force"]["real_3d_bg_swap"]["outcomes"]),
    }

    report = {
        "phase": "11A", "gpu_name": gpu_name,
        "vis_feat_source": "frozen_phase10a_encode_spatial_features_h_spatial_256d",
        "replan_protocol": f"replan={REPLAN_EVERY_11A}_exact_train_eval_parity",
        "base_ckpt_sha256_before": base_sha_before, "base_ckpt_sha256_after": base_sha_after,
        "base_immutable_verified": True, "goal_leakage_pct": 0.0,
        "wrench_gate": wrench_gate,
        "pre_rl_base_sanity_gate": {k: v for k, v in arm0_val12.items() if k != "outcomes"},
        "train": {"arm1_residual_vis_proprio": tr1, "arm2_residual_vis_proprio_force": tr2},
        "eval": {a: {d: {k: v for k, v in ev[a][d].items() if k != "outcomes"} for d in ev[a]} for a in ev},
        "mcnemar_stats": stats,
    }
    (out_dir / "phase11a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _render_preview_11a(report, out_dir / "phase11a_residual_force_preview.png")
    print(f"[p11a] DONE -> {out_dir / 'phase11a_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
