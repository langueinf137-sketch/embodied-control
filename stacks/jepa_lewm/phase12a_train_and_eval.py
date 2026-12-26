#!/usr/bin/env python3
"""Phase 12A End-to-End Pipeline: Cured Safe Residual RL + 7D Tactile Wrench + replan=2/4 Latency.

Fixes ALL Phase 11A paralysis & Red-Team P2 issues:
  - Single clean scaling (`residual_scale = 0.22` in normalized action space `[-1, 1]`,
    applied ONCE before `denorm_q01_q99_torch` — NO extra `* 0.25` factor!).
  - 7D normalized tactile wrench (`asinh(w / [10,10,10,1,1,1])` clipped `[-4,4]` + `||F||>0.5N` flag)
    strictly on `Arm 2`; `0` extra dims on `Arm 1`.
  - Critic warmup (`3` iters), cosine-decayed `kl_coef` (`0.030 -> 0.005`), `vf_coef=0.25` (SmoothL1),
    safe `log_std` (`init=-1.90`, clamped `[-3.2, -1.50]`), softer force barrier (`0.005 * min(max(F-30,0), 80)`).
  - Default budget: `40 iters x 16 eps/iter` (`640 eps/arm`), `50%` `train_3d` BG-Rand,
    `val` pool `n=24` (`7800..7823`), selected by best `val_sr` (tie-break: lower `val_max_force_n`).
  - Full blind eval (`8000..8047`, `n=48/domain`: `clean_id` & `real_3d_bg_swap`) at `replan=2`,
    plus `arm2` latency benchmark at `replan=4`!
  - Saves raw per-seed `outcomes` arrays in `phase12a_report.json` AND ALL 6 exact McNemar pairs!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    extract_real_sapien_ee_wrench,
    verify_contact_wrench_free_space_vs_contact,
)
from phase12a_residual_force import (  # noqa: E402
    ARM_NAMES_12A,
    DEFAULT_CLIP_EPS_12A,
    DEFAULT_CRITIC_WARMUP_ITERS_12A,
    DEFAULT_ENT_COEF_12A,
    DEFAULT_GRAD_CLIP_12A,
    DEFAULT_INIT_LOG_STD_12A,
    DEFAULT_KL_END_12A,
    DEFAULT_KL_START_12A,
    DEFAULT_RESIDUAL_SCALE_12A,
    DEFAULT_VF_COEF_12A,
    EXPECTED_P10A_BASE_SHA256_PREFIX,
    SafeResidualRLHeadV12,
    apply_residual_in_norm_space,
    compute_all_mcnemar_12a,
    compute_force_barrier_penalty,
    cosine_kl_coef,
    enforce_non_pickcube_zero_goal_12a,
    render_preview_12a,
    sha256_file_12a,
    verify_frozen_base_sha256_12a,
)
from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone, set_all_seeds  # noqa: E402

BLIND_SEEDS_12A: List[int] = list(range(8000, 8048))  # n=48 strictly held-out!
VAL_SELECT_SEEDS_12A: List[int] = list(range(7800, 7824))  # n=24 held-out val (<8000)!
TRAIN_RL_SEED_BASE_12A = 3000
CHUNK_SIZE_12A = 8
MAX_MACRO_STEPS_12A = 75
REPLAN_EVERY_12A = 2
REPLAN_BENCH_4_12A = 4
ODE_STEPS_12A = 4


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    """Clean sm_80+ native bf16 vs T4/older fp16 detection."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _load_p10a_4task_norm_stats_12a(
    device: torch.device,
    stats_json: Optional[Path] = None,
) -> Dict[str, torch.Tensor]:
    """Load exact 4-task Phase 10A relative-chunk norm stats with anti-leakage sanity asserts."""
    cand = stats_json if stats_json is not None else (THIS_DIR / "p10a_4task_norm_stats.json")
    assert cand.is_file(), f"Missing exact 4-task Phase 10A norm stats JSON: {cand}"
    doc = json.loads(cand.read_text(encoding="utf-8"))
    if "max_ep_seed" in doc:
        assert int(doc["max_ep_seed"]) < 8000, f"NORM STATS LEAKAGE: max_ep_seed={doc['max_ep_seed']}"
    assert max(VAL_SELECT_SEEDS_12A) < 8000, "VAL_SELECT_SEEDS_12A must stay strictly < 8000"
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
    print(
        f"[p12a] Loaded exact 4-task Phase 10A relative-chunk norm stats "
        f"({doc.get('n_frames_train')} frames) from {cand.name}",
        flush=True,
    )
    return {
        "p_mean": torch.from_numpy(p_mean).to(device).unsqueeze(0),
        "p_std": torch.from_numpy(p_std).to(device).unsqueeze(0),
        "g_mean": torch.from_numpy(g_mean).to(device).unsqueeze(0),
        "g_std": torch.from_numpy(g_std).to(device).unsqueeze(0),
        "q01_f": torch.from_numpy(np.tile(a_q01, CHUNK_SIZE_12A)).to(device),
        "q99_f": torch.from_numpy(np.tile(a_q99, CHUNK_SIZE_12A)).to(device),
    }


def _load_frozen_p10a_base_12a(
    base_ckpt: Path,
    device: torch.device,
    *,
    required_prefix: str = EXPECTED_P10A_BASE_SHA256_PREFIX,
) -> Tuple[SpatialCrossAttnFlowPolicyV9, str]:
    base_sha = verify_frozen_base_sha256_12a(base_ckpt, required_prefix=required_prefix)
    pol = SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=32, num_motion_keypoints=16,
        d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=GOAL_DIM,
        num_tasks=NUM_TASK_TOKENS, task_emb_dim=32,
        chunk_size=CHUNK_SIZE_12A, action_dim=ACTION_DIM,
        use_cali_idm=False, use_vjepa2_distill=False,
    ).to(device).eval()
    sd = safetensors_load(str(base_ckpt), device="cpu")
    sd_clean = {k: v for k, v in sd.items() if not is_p9a_training_only_key(k)}
    pol.load_state_dict(sd_clean, strict=True)
    for p in pol.parameters():
        p.requires_grad_(False)
    return pol, base_sha


@torch.no_grad()
def _extract_cali_h_spatial_and_norm_chunk(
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
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen Phase 10A `h_spatial` (256D) with exact stride-1 `tok(t)-tok(t-1)` + normalized chunk `(1, 8, 8)`."""
    bt = torch.from_numpy(st["base_rgb"]).to(device).unsqueeze(0)
    ht = torch.from_numpy(st["hand_rgb"]).to(device).unsqueeze(0)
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

        sp = pol.encode_spatial_features(
            base_tok, hand_tok, delta_base_tokens=delta_b, delta_hand_tokens=delta_h
        )
        h_spatial = sp["h_spatial"].float()  # (1, 256)

        p_raw = torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0)
        p_std = (p_raw - norm_t["p_mean"]) / norm_t["p_std"]
        enforce_non_pickcube_zero_goal_12a("StackCube-v1", zero_cg_t)
        g_std = (zero_cg_t - norm_t["g_mean"]) / norm_t["g_std"]
        cand_n = pol.sample_chunks(
            base_tok, hand_tok, p_std, g_std,
            delta_base_tokens=delta_b, delta_hand_tokens=delta_h,
            task_ids=task_id_t, view_mask=None,
            ode_steps=ODE_STEPS_12A, ode_solver="rk2", generator=gen,
        )
    cand_n_f = cand_n.float()  # (1, 8, 8) in normalized action space
    base_act_n = cand_n_f[0, 0:1, :]  # (1, 8)
    return h_spatial, base_act_n, cand_n_f


def _denorm_chunk_to_np(cand_n_eff: torch.Tensor, norm_t: Dict[str, torch.Tensor]) -> np.ndarray:
    return (
        denorm_q01_q99_torch(
            cand_n_eff.reshape(1, -1),
            norm_t["q01_f"].unsqueeze(0),
            norm_t["q99_f"].unsqueeze(0),
        )
        .reshape(CHUNK_SIZE_12A, ACTION_DIM)
        .detach()
        .cpu()
        .numpy()
    )


def _run_wrench_verification_gate_12a(wrapper: DualViewTabletopEnvWrapper) -> Dict[str, Any]:
    """Verify real SAPIEN 6-DoF contact wrench using absolute `pd_joint_pos` targets (`0 N` free vs `> 0.01 N` contact)."""
    free_ws, cont_ws = [], []
    st0 = wrapper.reset(seed=3001)
    q_home = np.asarray(st0["proprio_16d"][:7], dtype=np.float32).copy()
    a_hold = np.concatenate([q_home, np.array([1.0], dtype=np.float32)])
    for _ in range(5):
        wrapper.step_action(a_hold)
    for _ in range(4):
        wrapper.step_action(a_hold)
        free_ws.append(extract_real_sapien_ee_wrench(wrapper.env))
    q_table = np.array([0.0, 0.85, 0.0, -1.55, 0.0, 2.40, 0.785], dtype=np.float32)
    for k in range(1, 36):
        alpha = min(1.0, k / 20.0)
        q_cmd = (1.0 - alpha) * q_home + alpha * q_table
        wrapper.step_action(np.concatenate([q_cmd, np.array([1.0], dtype=np.float32)]))
        w = extract_real_sapien_ee_wrench(wrapper.env)
        if float(np.linalg.norm(w)) > 1e-2:
            cont_ws.append(w)
    if not cont_ws:
        q_deep = np.array([0.0, 1.05, 0.0, -1.35, 0.0, 2.40, 0.785], dtype=np.float32)
        for k in range(1, 26):
            alpha = min(1.0, k / 15.0)
            q_cmd = (1.0 - alpha) * q_table + alpha * q_deep
            wrapper.step_action(np.concatenate([q_cmd, np.array([1.0], dtype=np.float32)]))
            w = extract_real_sapien_ee_wrench(wrapper.env)
            if float(np.linalg.norm(w)) > 1e-2:
                cont_ws.append(w)
    res = verify_contact_wrench_free_space_vs_contact(free_ws, cont_ws)
    print(f"[p12a] REAL SAPIEN WRENCH GATE: {res}", flush=True)
    assert res["passed"], f"REAL SAPIEN WRENCH GATE FAILED — ABORTING: {res}"
    return res


def _compute_stackcube_reward_12a(st: Dict[str, Any], wrench_6d: np.ndarray, prev_dist: float) -> Tuple[float, float]:
    rew = 10.0 if bool(st.get("is_success", False)) else 0.0
    if bool(st.get("is_grasped", False)):
        rew += 0.08
    dist = float(np.linalg.norm(np.asarray(st["cube_pos"], np.float32) - np.asarray(st["goal_pos"], np.float32)))
    if np.isfinite(dist) and np.isfinite(prev_dist):
        rew += float(np.clip((prev_dist - dist) * 5.0, -0.5, 0.5))
    f_norm = float(np.linalg.norm(wrench_6d[:3]))
    rew -= compute_force_barrier_penalty(f_norm)
    return float(rew), dist


@torch.no_grad()
def _eval_arm_seeds_12a(
    arm_name: str,
    head: Optional[SafeResidualRLHeadV12],
    use_force: bool,
    domain: str,
    seeds: List[int],
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    pol: SpatialCrossAttnFlowPolicyV9,
    norm_t: Dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    replan_every: int = REPLAN_EVERY_12A,
) -> Dict[str, Any]:
    """Closed-loop evaluator with single normalized residual scaling & exact latency logging."""
    if head is not None:
        head.eval()
    tid_t = torch.full((1,), TASK_TO_IDX["StackCube-v1"], device=device, dtype=torch.long)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
    is_3d_bg = domain == "real_3d_bg_swap"
    bg_snap = capture_ms3_bg_snapshot(wrapper.env) if is_3d_bg else None

    outcomes: List[bool] = []
    lats_ms: List[float] = []
    max_fs: List[float] = []
    total_steps = 0
    contact_steps = 0
    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=CHUNK_SIZE_12A, action_dim=ACTION_DIM,
        act_low=wrapper.act_low, act_high=wrapper.act_high,
        k_ema=0.0, k_grip=0.0, grip_window=1, use_ema=False,
    )
    try:
        for ep_seed in seeds:
            st = wrapper.reset(seed=ep_seed)
            if is_3d_bg:
                randomize_ms3_bg_materials(
                    wrapper.env,
                    np.random.default_rng(1000000 + ep_seed),
                    palette_split="eval_unseen_3d",
                    enable_textures=True,
                    base_snapshot=bg_snap,
                )
                st = refresh_wrapper_obs_after_bg_change(wrapper)
            gen = torch.Generator(device=device).manual_seed(1210000 + ep_seed)
            buf.reset()
            prev_step_b_rgb: Optional[np.ndarray] = None
            prev_step_h_rgb: Optional[np.ndarray] = None
            ok = False
            ep_mf = 0.0
            for step in range(MAX_MACRO_STEPS_12A):
                if step % replan_every == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    h_sp, ba_n, cand_n = _extract_cali_h_spatial_and_norm_chunk(
                        dino_bb, pol, norm_t, st, prev_step_b_rgb, prev_step_h_rgb,
                        tid_t, zero_cg_t, gen, device, amp_dtype,
                    )
                    if head is not None:
                        pr_t = (torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                        w_np = extract_real_sapien_ee_wrench(wrapper.env)
                        w_t = torch.from_numpy(w_np).to(device).unsqueeze(0)
                        da_t, _, _, _ = head.act(h_sp, pr_t, ba_n, w_t if use_force else None, deterministic=True)
                        # Single clean scaling in normalized action space (NO extra * 0.25!)
                        cand_n_eff = apply_residual_in_norm_space(cand_n, da_t)
                    else:
                        cand_n_eff = cand_n
                    chunk_rel = _denorm_chunk_to_np(cand_n_eff, norm_t)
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

    mean_replan_ms = float(np.mean(lats_ms)) if lats_ms else 0.0
    return {
        "arm_name": arm_name,
        "domain": domain,
        "replan_every": int(replan_every),
        "n": len(outcomes),
        "seeds": [int(s) for s in seeds],
        "success_count": int(sum(outcomes)),
        "success_rate": round(sum(outcomes) / len(outcomes), 4),
        "mean_replan_ms": round(mean_replan_ms, 3),
        f"mean_step_ms_replan{replan_every}": round(mean_replan_ms / float(replan_every), 3),
        "mean_max_force_n": round(float(np.mean(max_fs)), 3),
        "nonzero_contact_step_ratio": round(contact_steps / max(1, total_steps), 4),
        "outcomes": [bool(x) for x in outcomes],
    }


def _train_residual_arm_12a(
    arm_name: str,
    use_force: bool,
    wrapper: DualViewTabletopEnvWrapper,
    dino_bb: FrozenPretrainedBackbone,
    pol: SpatialCrossAttnFlowPolicyV9,
    norm_t: Dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    *,
    num_iters: int = 40,
    eps_per_iter: int = 16,
    critic_warmup_iters: int = DEFAULT_CRITIC_WARMUP_ITERS_12A,
    kl_start: float = DEFAULT_KL_START_12A,
    kl_end: float = DEFAULT_KL_END_12A,
    vf_coef: float = DEFAULT_VF_COEF_12A,
    residual_scale: float = DEFAULT_RESIDUAL_SCALE_12A,
    bg_prob: float = 0.50,
    out_dir: Path,
) -> Tuple[SafeResidualRLHeadV12, Dict[str, Any]]:
    """Train with critic warmup, cosine KL decay, single scaling, 50% `train_3d`, & val tie-break selection."""
    set_all_seeds(12110 + (1 if use_force else 0))
    head = SafeResidualRLHeadV12(
        vis_feat_dim=256,
        proprio_dim=PROPRIO_DIM,
        base_action_dim=ACTION_DIM,
        residual_scale=residual_scale,
        use_force=use_force,
        init_log_std=DEFAULT_INIT_LOG_STD_12A,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=2.5e-4, weight_decay=1e-4)
    tid_t = torch.full((1,), TASK_TO_IDX["StackCube-v1"], device=device, dtype=torch.long)
    zero_cg_t = torch.zeros((1, GOAL_DIM), device=device, dtype=torch.float32)
    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=CHUNK_SIZE_12A, action_dim=ACTION_DIM,
        act_low=wrapper.act_low, act_high=wrapper.act_high,
        k_ema=0.0, k_grip=0.0, grip_window=1, use_ema=False,
    )
    bg_snap = capture_ms3_bg_snapshot(wrapper.env)
    rng = np.random.default_rng(12150 + (1 if use_force else 0))

    history: List[Dict[str, Any]] = []
    best_key: Tuple[float, float] = (-1.0, -float("inf"))  # maximize (val_sr, -val_max_force_n)
    best_val_sr = -1.0
    best_val_force = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_iter = 0
    total_tr_steps = 0
    contact_tr_steps = 0
    t0 = time.perf_counter()

    try:
        for it in range(1, num_iters + 1):
            critic_only = it <= int(critic_warmup_iters)
            kl_now = cosine_kl_coef(
                it,
                num_iters,
                kl_start=kl_start,
                kl_end=kl_end,
                critic_warmup_iters=critic_warmup_iters,
            )
            head.set_actor_trainable(not critic_only)

            vf_b, pr_b, ba_b, da_b, lp_b, wr_b, ret_b, adv_b = [], [], [], [], [], [], [], []
            it_sr = 0
            it_max_f = 0.0
            for e in range(eps_per_iter):
                ep_seed = TRAIN_RL_SEED_BASE_12A + (it - 1) * eps_per_iter + e
                assert ep_seed < 7800, f"Seed overlap with val/blind: {ep_seed}"
                st = wrapper.reset(seed=ep_seed)
                use_bg = bool(rng.random() < bg_prob)
                if use_bg:
                    randomize_ms3_bg_materials(
                        wrapper.env,
                        np.random.default_rng(700000 + ep_seed),
                        palette_split="train_3d",
                        enable_textures=True,
                        base_snapshot=bg_snap,
                    )
                    st = refresh_wrapper_obs_after_bg_change(wrapper)
                gen = torch.Generator(device=device).manual_seed(120000 + ep_seed)
                buf.reset()
                prev_step_b_rgb: Optional[np.ndarray] = None
                prev_step_h_rgb: Optional[np.ndarray] = None
                ep_vfs, ep_prs, ep_bas, ep_das, ep_lps, ep_wrs, ep_rews, ep_vals = [], [], [], [], [], [], [], []
                prev_d = float(np.linalg.norm(np.asarray(st["cube_pos"], np.float32) - np.asarray(st["goal_pos"], np.float32)))
                ep_ok = False
                for step in range(0, MAX_MACRO_STEPS_12A, REPLAN_EVERY_12A):
                    h_sp, ba_n, cand_n = _extract_cali_h_spatial_and_norm_chunk(
                        dino_bb, pol, norm_t, st, prev_step_b_rgb, prev_step_h_rgb,
                        tid_t, zero_cg_t, gen, device, amp_dtype,
                    )
                    pr_t = (torch.from_numpy(st["proprio_16d"]).to(device).unsqueeze(0) - norm_t["p_mean"]) / norm_t["p_std"]
                    w_np = extract_real_sapien_ee_wrench(wrapper.env)
                    w_t = torch.from_numpy(w_np).to(device).unsqueeze(0)
                    with torch.no_grad():
                        da_t, lp_t, val_t, _ = head.act(h_sp, pr_t, ba_n, w_t if use_force else None, deterministic=False)
                    # Single clean scaling in normalized action space (NO extra * 0.25!)
                    cand_n_eff = apply_residual_in_norm_space(cand_n, da_t)
                    chunk_eff = _denorm_chunk_to_np(cand_n_eff, norm_t)
                    buf.push_relative_chunk(step, st["qpos"][:7], chunk_eff)

                    win_rew = 0.0
                    for sub in range(REPLAN_EVERY_12A):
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
                        r_sub, prev_d = _compute_stackcube_reward_12a(st, w_sub, prev_d)
                        win_rew += r_sub
                        if bool(st.get("is_success", False)):
                            ep_ok = True
                            break
                    ep_vfs.append(h_sp.cpu())
                    ep_prs.append(pr_t.cpu())
                    ep_bas.append(ba_n.cpu())
                    ep_das.append(da_t.cpu())
                    ep_lps.append(lp_t.cpu())
                    ep_wrs.append(w_t.cpu())
                    ep_rews.append(win_rew)
                    ep_vals.append(float(val_t.item()))
                    if ep_ok:
                        break
                if use_bg:
                    restore_ms3_bg_materials(wrapper.env, bg_snap)
                it_sr += int(ep_ok)
                gamma, lam = 0.98, 0.95
                T = len(ep_rews)
                rets = np.zeros(T, np.float32)
                advs = np.zeros(T, np.float32)
                gae = 0.0
                for t in reversed(range(T)):
                    nv = ep_vals[t + 1] if t + 1 < T else 0.0
                    delta = ep_rews[t] + gamma * nv - ep_vals[t]
                    gae = delta + gamma * lam * gae
                    advs[t] = gae
                    rets[t] = gae + ep_vals[t]
                vf_b.extend(ep_vfs)
                pr_b.extend(ep_prs)
                ba_b.extend(ep_bas)
                da_b.extend(ep_das)
                lp_b.extend(ep_lps)
                wr_b.extend(ep_wrs)
                ret_b.append(torch.from_numpy(rets))
                adv_b.append(torch.from_numpy(advs))

            Vf = torch.cat(vf_b, 0).to(device)
            Pr = torch.cat(pr_b, 0).to(device)
            Ba = torch.cat(ba_b, 0).to(device)
            Da = torch.cat(da_b, 0).to(device)
            Lp = torch.cat(lp_b, 0).to(device)
            Wr = torch.cat(wr_b, 0).to(device)
            Ret = torch.cat(ret_b, 0).to(device)
            Adv = torch.cat(adv_b, 0).to(device)
            Adv = (Adv - Adv.mean()) / (Adv.std() + 1e-6)

            last_st: Dict[str, Any] = {}
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss, last_st = head.compute_kl_anchored_ppo_loss(
                    Vf, Pr, Ba, Da, Lp, Adv, Ret, Wr if use_force else None,
                    clip_eps=DEFAULT_CLIP_EPS_12A,
                    kl_coef=kl_now,
                    vf_coef=vf_coef,
                    ent_coef=DEFAULT_ENT_COEF_12A,
                    critic_only=critic_only,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in head.parameters() if p.requires_grad],
                    DEFAULT_GRAD_CLIP_12A,
                )
                opt.step()

            val_sr: Optional[float] = None
            val_max_f: Optional[float] = None
            if (it > int(critic_warmup_iters) and it % 8 == 0) or it == num_iters:
                vr = _eval_arm_seeds_12a(
                    arm_name, head, use_force, "clean_id", VAL_SELECT_SEEDS_12A,
                    wrapper, dino_bb, pol, norm_t, device, amp_dtype,
                    replan_every=REPLAN_EVERY_12A,
                )
                val_sr = float(vr["success_rate"])
                val_max_f = float(vr["mean_max_force_n"])
                cand_key = (val_sr, -val_max_f)
                if cand_key > best_key:
                    best_key = cand_key
                    best_val_sr = val_sr
                    best_val_force = val_max_f
                    best_iter = it
                    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                head.train()

            row: Dict[str, Any] = {
                "iter": it,
                "train_sr": round(it_sr / eps_per_iter, 4),
                "val_sr": val_sr,
                "val_max_force_n": val_max_f,
                "max_force_n": round(it_max_f, 3),
                **last_st,
            }
            history.append(row)
            print(f"[p12a:{arm_name}] iter={it:02d}/{num_iters} {row}", flush=True)
            if it == 1 and critic_only:
                if row["train_sr"] < 0.0625:
                    (out_dir / f"fail_fast_{arm_name}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    raise AssertionError(
                        f"Fail-fast exploration noise guard tripped on {arm_name} iter=1: "
                        f"train_sr={row['train_sr']} < 0.0625 (0/{eps_per_iter}, max_force_n={row['max_force_n']}). "
                        f"Check DEFAULT_INIT_LOG_STD_12A={DEFAULT_INIT_LOG_STD_12A}!"
                    )
    finally:
        head.set_actor_trainable(True)
        restore_ms3_bg_materials(wrapper.env, bg_snap)

    head.load_state_dict(best_sd, strict=True)
    ckpt_out = out_dir / f"{arm_name}.safetensors"
    safetensors_save({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(ckpt_out))
    return head, {
        "arm_name": arm_name,
        "use_force": use_force,
        "input_dim": head.input_dim,
        "residual_scale": residual_scale,
        "bg_prob": bg_prob,
        "critic_warmup_iters": int(critic_warmup_iters),
        "kl_start": kl_start,
        "kl_end": kl_end,
        "vf_coef": vf_coef,
        "total_train_episodes": num_iters * eps_per_iter,
        "best_val_iter": best_iter,
        "best_val_sr": round(best_val_sr, 4),
        "best_val_max_force_n": round(best_val_force, 3) if np.isfinite(best_val_force) else None,
        "train_nonzero_contact_step_ratio": round(contact_tr_steps / max(1, total_tr_steps), 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "ckpt_sha256": sha256_file_12a(ckpt_out),
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--dinov2-dir", default=str(DEFAULT_DINOV2_DIR))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--eps-per-iter", type=int, default=16)
    parser.add_argument("--critic-warmup", type=int, default=DEFAULT_CRITIC_WARMUP_ITERS_12A)
    parser.add_argument("--kl-start", type=float, default=DEFAULT_KL_START_12A)
    parser.add_argument("--kl-end", type=float, default=DEFAULT_KL_END_12A)
    parser.add_argument("--vf-coef", type=float, default=DEFAULT_VF_COEF_12A)
    parser.add_argument("--residual-scale", type=float, default=DEFAULT_RESIDUAL_SCALE_12A)
    parser.add_argument("--bg-prob", type=float, default=0.50)
    parser.add_argument("--required-sha-prefix", default=EXPECTED_P10A_BASE_SHA256_PREFIX)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    amp_dtype = _select_amp_dtype(device)
    print(f"[p12a] device={device} gpu={gpu_name} amp_dtype={amp_dtype}", flush=True)

    base_ckpt = Path(args.base_ckpt)
    pol, base_sha_before = _load_frozen_p10a_base_12a(
        base_ckpt, device, required_prefix=args.required_sha_prefix
    )
    dino_bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=args.dinov2_dir).to(device).eval()
    wrapper = DualViewTabletopEnvWrapper(
        "StackCube-v1", img_size=IMG_SIZE, max_episode_steps=(MAX_MACRO_STEPS_12A + 15) * ACTION_REPEAT
    )
    norm_t = _load_p10a_4task_norm_stats_12a(device)

    wrench_gate = _run_wrench_verification_gate_12a(wrapper)
    arm0_val12 = _eval_arm_seeds_12a(
        "arm0_frozen_p10a_bc", None, False, "clean_id", VAL_SELECT_SEEDS_12A[:12],
        wrapper, dino_bb, pol, norm_t, device, amp_dtype, replan_every=REPLAN_EVERY_12A,
    )
    print(
        f"[p12a] PRE-RL BASE SANITY GATE (val 7800..7811): "
        f"SR={arm0_val12['success_count']}/12 ({arm0_val12['success_rate']*100:.1f}%), "
        f"mean_max_force={arm0_val12['mean_max_force_n']:.1f} N, "
        f"contact_ratio={arm0_val12['nonzero_contact_step_ratio']:.3f}",
        flush=True,
    )
    assert arm0_val12["success_rate"] >= 0.50, f"PRE-RL BASE SANITY GATE FAILED (expected >=50%): {arm0_val12}"

    head1, tr1 = _train_residual_arm_12a(
        "arm1_residual_vis_proprio", False, wrapper, dino_bb, pol, norm_t, device, amp_dtype,
        num_iters=args.iters, eps_per_iter=args.eps_per_iter,
        critic_warmup_iters=args.critic_warmup, kl_start=args.kl_start, kl_end=args.kl_end,
        vf_coef=args.vf_coef, residual_scale=args.residual_scale, bg_prob=args.bg_prob,
        out_dir=out_dir,
    )
    head2, tr2 = _train_residual_arm_12a(
        "arm2_residual_vis_proprio_force", True, wrapper, dino_bb, pol, norm_t, device, amp_dtype,
        num_iters=args.iters, eps_per_iter=args.eps_per_iter,
        critic_warmup_iters=args.critic_warmup, kl_start=args.kl_start, kl_end=args.kl_end,
        vf_coef=args.vf_coef, residual_scale=args.residual_scale, bg_prob=args.bg_prob,
        out_dir=out_dir,
    )

    ev: Dict[str, Any] = {}
    for arm, h_obj, uf in (
        ("arm0_frozen_p10a_bc", None, False),
        ("arm1_residual_vis_proprio", head1, False),
        ("arm2_residual_vis_proprio_force", head2, True),
    ):
        ev[arm] = {
            "clean_id": _eval_arm_seeds_12a(
                arm, h_obj, uf, "clean_id", BLIND_SEEDS_12A,
                wrapper, dino_bb, pol, norm_t, device, amp_dtype, replan_every=REPLAN_EVERY_12A,
            ),
            "real_3d_bg_swap": _eval_arm_seeds_12a(
                arm, h_obj, uf, "real_3d_bg_swap", BLIND_SEEDS_12A,
                wrapper, dino_bb, pol, norm_t, device, amp_dtype, replan_every=REPLAN_EVERY_12A,
            ),
        }

    # Also benchmark Arm 2 latency at replan=4 on held-out blind seeds!
    arm2_r4 = _eval_arm_seeds_12a(
        "arm2_residual_vis_proprio_force", head2, True, "clean_id", BLIND_SEEDS_12A,
        wrapper, dino_bb, pol, norm_t, device, amp_dtype, replan_every=REPLAN_BENCH_4_12A,
    )
    ev["arm2_residual_vis_proprio_force"]["clean_id_replan4"] = arm2_r4

    base_sha_after = verify_frozen_base_sha256_12a(
        base_ckpt, expected_sha256=base_sha_before, required_prefix=args.required_sha_prefix
    )
    stats = compute_all_mcnemar_12a(ev)
    latency_summary = {
        "arm0_mean_step_ms_replan2": ev["arm0_frozen_p10a_bc"]["clean_id"]["mean_step_ms_replan2"],
        "arm1_mean_step_ms_replan2": ev["arm1_residual_vis_proprio"]["clean_id"]["mean_step_ms_replan2"],
        "arm2_mean_step_ms_replan2": ev["arm2_residual_vis_proprio_force"]["clean_id"]["mean_step_ms_replan2"],
        "arm2_mean_step_ms_replan4": arm2_r4["mean_step_ms_replan4"],
        "arm2_replan4_clean_sr": arm2_r4["success_rate"],
        "budget_ms_per_step": 20.0,
    }

    report: Dict[str, Any] = {
        "phase": "12A",
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype),
        "vis_feat_source": "frozen_phase10a_encode_spatial_features_h_spatial_256d",
        "tactile_embedding": "7d_asinh_div_10_10_10_1_1_1_clip4_plus_contact_flag_0p5N",
        "residual_scaling": f"single_norm_space_scale_{args.residual_scale}_no_0p25_factor",
        "replan_protocol": f"replan={REPLAN_EVERY_12A}_exact_train_eval_parity_plus_replan4_latency_bench",
        "base_ckpt_sha256_before": base_sha_before,
        "base_ckpt_sha256_after": base_sha_after,
        "base_immutable_verified": True,
        "goal_leakage_pct": 0.0,
        "wrench_gate": wrench_gate,
        "pre_rl_base_sanity_gate": arm0_val12,
        "latency_summary": latency_summary,
        "train": {
            "arm1_residual_vis_proprio": tr1,
            "arm2_residual_vis_proprio_force": tr2,
        },
        # Keep raw per-seed `outcomes` arrays inside report (fixes 11A Red-Team P2!)
        "eval": ev,
        "mcnemar_stats": stats,
    }
    report_path = out_dir / "phase12a_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_preview_12a(report, out_dir / "phase12a_residual_force_preview.png")
    print(f"[p12a] DONE -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
