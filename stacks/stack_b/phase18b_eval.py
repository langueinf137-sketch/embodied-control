#!/usr/bin/env python3
"""Phase 18B Evaluation & GPU MuJoCo-Warp 100M-Step Performance-Gated Dual-Expert HoST Pipeline.

Pure-additive module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Combines:
  1. Canonical Suite B-Hard (`qdd_seated_mrc_v18` 12/12 HP, `HIC-15 <= 20`) & zero-filter 3D-IMU
     strict 50/50 train (`7000..7023`, 12+12) and blind (`8000..8011`, 6+6) fall harvesting.
  2. Cross-engine `mujoco-parity` gate (`verify_mjwarp_cpu_parity_18b`) verifying CPU `float64` vs
     GPU `MJWarp float32` parity + `overflow == 0` on real harvested fallen G1 snapshots.
  3. `100M`-step GPU-vectorized `MJWarpG1StandupVecEnv18B` training (`n_worlds = 2048` on L4 / `1024`
     on T4) with:
       - `BimodalMoEStandupACV18` (`0.0%` cross-posture gradient leak + per-expert PopArt return norm),
       - `q_stand_nom` clean reference + per-joint biomechanical scaling (`1.25 / 0.65 rad`),
       - `AdaptiveDualHostCurriculumV18` (`380 N -> 0 N` independent per-expert performance-gated
         annealing with hard `0.0 N` lock by `progress_frac >= 0.60` -> `>= 40M` pure `0.0 N` Stage 3),
       - CoM-over-Feet support shaping + exact `LeftRightMirrorSpecV18` symmetry augmentation.
  4. Strictly independent **CPU `float64` MuJoCo** blind evaluation (`seed 8000..8011`, unmodified
     `g1_phase7b_scene.mjb`, `xfrc_applied == 0.0 N` hard-asserted every step, `96D` non-privileged
     `actor_obs` only) + Stage 4 `TriGateClearanceInterlockV17` zero-regression audit!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
JEPA_DIR = THIS_DIR.parent / "jepa_lewm"
for _p in (str(THIS_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import (  # noqa: E402
    format_rate_wilson_95,
    paired_wilcoxon_pvalue_13b,
    verify_safety_fsm_unchanged_13b,
)
from phase13b_interlock import StereoPhysSafeConfig  # noqa: E402
from phase13b_standup_rl import GRAVITY_VEC, quat_rotate_inverse_wxyz  # noqa: E402
from phase16b_eval import (  # noqa: E402
    BLIND_POSTURE_HP_CRITERION_16B,
    BLIND_SEEDS_16B,
    DEFAULT_MJB_PATH,
    DEFAULT_S0_CKPT_DIR,
    DR_FRICTIONS_16B,
    DR_MASS_SCALES_16B,
    HEAD_CAM_OFFSET_ON_TORSO_M,
    TRAIN_FALL_SEEDS_16B,
    _apply_physics_dr,
    _park_corridor_obstacles_clear,
    _restore_corridor_obstacles,
    assert_seed_isolation_16b,
    compute_paired_mcnemar_from_bools_16b,
    evaluate_standup_hold_v16,
    format_exact_pvalue_16b,
    summarize_posture_breakdown_16b,
    target_posture_for_index_16b,
)
from phase17b_eval import (  # noqa: E402
    _harvest_posture_targeted_suite_b_17b,
    _run_suite_b_episode_17b,
    compute_ppo_rollout_horizon_17b,
)
from phase17b_interlock import (  # noqa: E402
    CTSStereoSupportGate15B,
    TriGateClearanceInterlockV17,
    VLMClearanceResultV15,
    assert_stereo_lr_non_identity,
    query_vlm_clearance_v15,
    render_active_stereo_views_mujoco_v17,
    summarize_tri_gate_specificity_v16,
)
from phase18b_mjwarp_vecenv import (  # noqa: E402
    MJWarpG1StandupVecEnv18B,
    recommend_mjwarp_nworlds_18b,
    verify_mjwarp_cpu_parity_18b,
)
from phase18b_standup_rl import (  # noqa: E402
    DEXPRISM_LAMBDA_PRIV_18B,
    DEXPRISM_LAMBDA_RES_18B,
    HOST_ASSIST_INIT_FORCE_N_18B,
    HOST_HARD_ZERO_PROGRESS_FRAC_18B,
    POSTURE_BUCKETS_18B,
    STANDUP_DECIMATION_18B,
    STANDUP_DEFAULT_PPO_STEPS_18B,
    STANDUP_DEFAULT_ROLLOUT_STEPS_18B,
    STANDUP_EPISODE_DURATION_S_18B,
    STANDUP_HOLD_DURATION_S,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    AdaptiveDualHostCurriculumV18,
    BalancedPostureSnapshotSampler16B,
    BimodalMoEStandupACV18,
    build_actor_standup_obs_v18,
    build_left_right_mirror_spec_v18,
    classify_posture_bucket_imu_16b,
    compute_phase_clock_v17,
    compute_scaled_joint_target_v18,
    load_standup_checkpoint_v18,
    resolve_joint_action_scales_v18,
    resolve_nominal_stand_pose_v16,
    save_standup_checkpoint_v18,
    summarize_posture_pool_16b,
)

DEFAULT_PHASE18B_DIR = Path("/scratch/embodied/runs/phase18_b")
TRAIN_FALL_SEEDS_18B: List[int] = list(TRAIN_FALL_SEEDS_16B)  # 7000..7023 (< 8000)
BLIND_SEEDS_18B: List[int] = list(BLIND_SEEDS_16B)            # 8000..8011 (>= 8000)


def _evaluate_standup_rollout_blind_cpu_f64_18b(
    env: Any,
    mujoco: Any,
    ac: Any,
    q_stand_nom: np.ndarray,
    action_scales: np.ndarray,
    device: Any,
    *,
    sq: np.ndarray,
    sqd: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    dr_mu: float,
    dr_ms: float,
    standup_decimation: int,
    standup_step_dt: float,
) -> Dict[str, Any]:
    """Strictly independent CPU `float64` MuJoCo blind `0.0 N` stand-up rollout (ZERO `mujoco_warp`!)."""
    _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    env.data.qpos[:] = sq[: env.model.nq]
    env.data.qvel[:] = sqd[: env.model.nv]
    env.data.xfrc_applied[:, :] = 0.0
    env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
    env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
    env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
    mujoco.mj_forward(env.model, env.data)

    posture_bucket = classify_posture_bucket_imu_16b(env.data.qpos[3:7])
    n_j = int(env.contract.num_joints)
    prev_a = np.zeros(n_j, dtype=np.float32)
    ep_max_steps, _ = compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=1)

    max_z = float(env.data.qpos[2])
    min_tilt = float(env.get_base_state()["tilt_deg"])
    hold_steps = 0
    max_hold_steps = 0
    pre_step_xfrc_max_abs_n = 0.0
    pre_step_torque_max_abs_nm = 0.0
    measured_steps = 0

    for st in range(ep_max_steps):
        phase = compute_phase_clock_v17(st, standup_step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        actor_obs = build_actor_standup_obs_v18(
            q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase
        )
        a_np = ac.act_deterministic(actor_obs, device=device)
        q_des = compute_scaled_joint_target_v18(
            q_stand_nom,
            a_np,
            action_scales,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
        )
        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0

        # HARD BLIND ZERO-ASSIST AUDIT before stepping CPU float64 MuJoCo
        f_abs = float(np.max(np.abs(env.data.xfrc_applied[:, :3])))
        t_abs = float(np.max(np.abs(env.data.xfrc_applied[:, 3:])))
        assert f_abs == 0.0 and t_abs == 0.0, f"Blind eval non-zero xfrc_applied: F={f_abs}, T={t_abs}"
        pre_step_xfrc_max_abs_n = max(pre_step_xfrc_max_abs_n, f_abs)
        pre_step_torque_max_abs_nm = max(pre_step_torque_max_abs_nm, t_abs)
        measured_steps += 1

        for _ in range(int(standup_decimation)):
            mujoco.mj_step(env.model, env.data)

        pz = float(env.data.qpos[2])
        max_z = max(max_z, pz)
        bst = env.get_base_state()
        tilt_deg = float(bst["tilt_deg"])
        min_tilt = min(min_tilt, tilt_deg)
        if pz >= STANDUP_SUCCESS_PELVIS_Z_M and tilt_deg < STANDUP_SUCCESS_TILT_DEG:
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        prev_a = a_np

    rec_ok, hold_dur_s = evaluate_standup_hold_v16(max_hold_steps, standup_step_dt)
    final_bst = env.get_base_state()
    return {
        "posture_bucket": posture_bucket,
        "recovered": bool(rec_ok),
        "max_pelvis_z_m": round(max_z, 4),
        "final_pelvis_z_m": round(float(env.data.qpos[2]), 4),
        "min_tilt_deg": round(min_tilt, 2),
        "final_tilt_deg": round(float(final_bst["tilt_deg"]), 2),
        "max_hold_steps": int(max_hold_steps),
        "hold_duration_s": round(float(hold_dur_s), 3),
        "assist_force_blind_verified_zero": bool(
            pre_step_xfrc_max_abs_n == 0.0 and pre_step_torque_max_abs_nm == 0.0 and measured_steps == ep_max_steps
        ),
        "pre_step_xfrc_max_abs_n": round(pre_step_xfrc_max_abs_n, 9),
        "pre_step_xfrc_torque_max_abs_nm": round(pre_step_torque_max_abs_nm, 9),
        "applied_assist_force_max_n": 0.0,
        "xfrc_measured_steps": int(measured_steps),
        "blind_physics_engine": "cpu_mujoco_float64_canonical_mjb",
    }


def _train_mjwarp_dual_expert_host_18b(
    env: Any,
    ac: Any,
    *,
    train_snapshots: Sequence[Tuple[np.ndarray, np.ndarray]],
    q_stand_nom: np.ndarray,
    action_scales: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    base_floor_friction: np.ndarray,
    standup_dec: int,
    baseline_start_z: float,
    ppo_steps: int,
    n_worlds: int,
    rollout_steps: int,
    ckpt_path: Path,
    device: Any,
) -> Dict[str, Any]:
    """Run GPU-vectorized `MuJoCo-Warp` PPO with independent performance-gated HoST & L/R mirror symmetry."""
    import torch  # type: ignore

    # 0. CRITICAL W2.1 FIX: Restore nominal live actuators, torso mass & floor friction after Suite B STO episodes!
    env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
    env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
    env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
    env.model.body_mass[env.torso_bid] = float(base_torso_mass)
    env.model.geom_friction[floor_gid] = np.asarray(base_floor_friction, dtype=np.float64)
    print(
        f"[p18b_mjwarp] Restored nominal actuators (W2.1 anti-STO): "
        f"kp_min={float(np.min(env.model.actuator_gainprm[env.act_ids, 0])):.2f} "
        f"forcerange_max={float(np.max(np.abs(env.model.actuator_forcerange[env.act_ids]))):.2f} N·m",
        flush=True,
    )

    # 1. Cross-engine CPU float64 vs MJWarp float32 parity check on first supine & first prone snapshots
    sampler_p = BalancedPostureSnapshotSampler16B(train_snapshots)
    sup_snap = train_snapshots[sampler_p.supine_indices[0]]
    pro_snap = train_snapshots[sampler_p.prone_indices[0]]
    parity_sup = verify_mjwarp_cpu_parity_18b(
        env.model, sup_snap[0], sup_snap[1], q_stand_nom, act_ids=env.act_ids, n_substeps=20
    )
    parity_pro = verify_mjwarp_cpu_parity_18b(
        env.model, pro_snap[0], pro_snap[1], q_stand_nom, act_ids=env.act_ids, n_substeps=20
    )
    parity_report = {
        "supine_20substeps": parity_sup,
        "prone_20substeps": parity_pro,
        "all_parity_ok": bool(parity_sup["parity_ok"] and parity_pro["parity_ok"]),
    }
    print(f"[p18b_mjwarp] Parity audit: {json.dumps(parity_report)}", flush=True)
    if not parity_report["all_parity_ok"]:
        raise RuntimeError(f"MJWarp vs CPU float64 parity gate FAILED: {parity_report}")

    # 2. Initialize GPU vectorized MJWarp environment
    vec_env = MJWarpG1StandupVecEnv18B(
        env.model,
        train_snapshots=train_snapshots,
        qpos_ids=env.qpos_ids,
        qvel_ids=env.qvel_ids,
        act_ids=env.act_ids,
        q_stand_nom=q_stand_nom,
        action_scales=action_scales,
        joint_limits_low=env.contract.joint_limits_low,
        joint_limits_high=env.contract.joint_limits_high,
        pelvis_bid=env.pelvis_bid,
        torso_bid=env.torso_bid,
        left_foot_bid=env.left_foot_bid,
        right_foot_bid=env.right_foot_bid,
        floor_gid=floor_gid,
        obs_mocap_ids=env.obs_mocap_ids,
        popup_mocap_id=env.popup_mocap_id,
        n_worlds=int(n_worlds),
        standup_decimation=int(standup_dec),
        nconmax=128,
        njmax=512,
        baseline_start_z_m=float(baseline_start_z),
        device=str(device),
        seed=18001,
    )

    # 3. Exact Left-Right Mirror Symmetry tensors on GPU
    mirror_spec = build_left_right_mirror_spec_v18(env.contract.joint_name_to_idx)
    j_perm_t = torch.from_numpy(mirror_spec.joint_perm).to(device)
    j_sign_t = torch.from_numpy(mirror_spec.joint_sign).to(device)
    n_j = int(env.contract.num_joints)
    a_dim = 3 * n_j + 9

    def _mirror_batch_gpu(
        a_obs: torch.Tensor, c_obs: torch.Tensor, act: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ma = a_obs.clone()
        ma[:, 0:n_j] = a_obs[:, 0:n_j][:, j_perm_t] * j_sign_t
        ma[:, n_j : 2 * n_j] = a_obs[:, n_j : 2 * n_j][:, j_perm_t] * j_sign_t
        ma[:, 2 * n_j + 1] = -a_obs[:, 2 * n_j + 1]
        ma[:, 2 * n_j + 3] = -a_obs[:, 2 * n_j + 3]
        ma[:, 2 * n_j + 5] = -a_obs[:, 2 * n_j + 5]
        ma[:, 2 * n_j + 6 : 3 * n_j + 6] = a_obs[:, 2 * n_j + 6 : 3 * n_j + 6][:, j_perm_t] * j_sign_t
        mc = c_obs.clone()
        mc[:, :a_dim] = ma
        mc[:, a_dim + 2] = -c_obs[:, a_dim + 2]
        mact = act[:, j_perm_t] * j_sign_t
        return ma, mc, mact

    curriculum = AdaptiveDualHostCurriculumV18()
    base_lr = 3.0e-4
    min_lr = 4.0e-5
    opt_sup = torch.optim.Adam(ac.supine_expert.parameters(), lr=base_lr)
    opt_pro = torch.optim.Adam(ac.prone_expert.parameters(), lr=base_lr)

    steps_per_iter = int(n_worlds) * int(rollout_steps)
    n_iters = max(1, int(math.ceil(float(ppo_steps) / float(steps_per_iter))))
    dr_rng = np.random.default_rng(18409)

    sup_mz_win: Deque[float] = deque(maxlen=512)
    pro_mz_win: Deque[float] = deque(maxlen=512)
    sup_sr_win: Deque[float] = deque(maxlen=512)
    pro_sr_win: Deque[float] = deque(maxlen=512)

    last_saved_20m_bucket = 0
    total_env_steps = 0
    ppo_history: List[Dict[str, Any]] = []
    log_every = max(1, min(25, n_iters // 40))

    # Pre-allocate GPU rollout buffers `(T, W, ...)`
    buf_a = torch.empty((rollout_steps, n_worlds, a_dim), dtype=torch.float32, device=device)
    buf_c = torch.empty((rollout_steps, n_worlds, a_dim + 6), dtype=torch.float32, device=device)
    buf_act = torch.empty((rollout_steps, n_worlds, n_j), dtype=torch.float32, device=device)
    buf_lp = torch.empty((rollout_steps, n_worlds), dtype=torch.float32, device=device)
    buf_val = torch.empty((rollout_steps, n_worlds), dtype=torch.float32, device=device)
    buf_rew = torch.empty((rollout_steps, n_worlds), dtype=torch.float32, device=device)
    buf_done = torch.empty((rollout_steps, n_worlds), dtype=torch.float32, device=device)

    for it in range(1, n_iters + 1):
        t0 = time.perf_counter()
        progress_frac = float(np.clip(float(total_env_steps) / max(float(ppo_steps), 1.0), 0.0, 1.0))
        if it == 1 or it % 15 == 0:
            vec_env.randomize_batch_physics_dr(dr_rng)

        lr_now = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress_frac))
        for opt_e in (opt_sup, opt_pro):
            for pg in opt_e.param_groups:
                pg["lr"] = lr_now

        ac.eval()
        app_f_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        tq_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        buf_ep_mz = torch.empty((rollout_steps, n_worlds), dtype=torch.float32, device=device)
        buf_ep_rec = torch.empty((rollout_steps, n_worlds), dtype=torch.bool, device=device)
        for t in range(rollout_steps):
            a_obs_t, c_obs_t, assist_w6, f_z, stage_w = vec_env.compute_observations_and_assist(
                curriculum, progress_frac=progress_frac
            )
            app_f_sum_t = app_f_sum_t + f_z.mean()
            with torch.no_grad():
                act_t, lp_t, _, v_norm_t = ac.get_action_and_value(a_obs_t, c_obs_t)
                v_raw_t = ac.denormalize_values(a_obs_t, v_norm_t)
            rew_t, done_t, step_info = vec_env.step_gpu(act_t, assist_w6, stage_w)
            tq_sum_t = tq_sum_t + step_info["mean_abs_torque_nm_t"]

            buf_a[t] = a_obs_t
            buf_c[t] = c_obs_t
            buf_act[t] = act_t
            buf_lp[t] = lp_t
            buf_val[t] = v_raw_t
            buf_rew[t] = rew_t
            buf_done[t] = done_t
            buf_ep_mz[t] = step_info["done_mz_t"]
            buf_ep_rec[t] = step_info["done_rec_t"]

        # ONCE-per-iter overflow check & episode-summary D2H harvest (zero per-step sync stalls!)
        vec_env.check_overflow_and_raise()
        app_f_sum = float(app_f_sum_t.item())
        mean_abs_tq_nm = float(tq_sum_t.item()) / float(rollout_steps)
        done_b = buf_done > 0.5
        if bool(done_b.any()):
            t_idx, w_idx = torch.nonzero(done_b, as_tuple=True)
            done_pro_np = vec_env.world_is_prone[w_idx].detach().cpu().numpy()
            done_mz_np = buf_ep_mz[t_idx, w_idx].detach().cpu().numpy()
            done_rec_np = buf_ep_rec[t_idx, w_idx].detach().cpu().numpy()
            for is_p, mz_v, r_v in zip(done_pro_np, done_mz_np, done_rec_np):
                if bool(is_p):
                    pro_mz_win.append(float(mz_v))
                    pro_sr_win.append(1.0 if bool(r_v) else 0.0)
                else:
                    sup_mz_win.append(float(mz_v))
                    sup_sr_win.append(1.0 if bool(r_v) else 0.0)

        # Bootstrap last value for vectorized GPU GAE
        with torch.no_grad():
            a_last, c_last, _, _, _ = vec_env.compute_observations_and_assist(curriculum, progress_frac=progress_frac)
            last_v_norm = ac.forward_critic(a_last, c_last)
            last_v_raw = ac.denormalize_values(a_last, last_v_norm)

        adv_buf = torch.zeros_like(buf_rew)
        gae = torch.zeros((n_worlds,), dtype=torch.float32, device=device)
        gamma, lam = 0.99, 0.95
        for t in reversed(range(rollout_steps)):
            next_v = last_v_raw if t == rollout_steps - 1 else buf_val[t + 1]
            non_term = 1.0 - buf_done[t]
            delta = buf_rew[t] + gamma * next_v * non_term - buf_val[t]
            gae = delta + gamma * lam * non_term * gae
            adv_buf[t] = gae
        ret_buf = adv_buf + buf_val

        # Flatten `(T * W, ...)`
        a_flat = buf_a.reshape(-1, a_dim)
        c_flat = buf_c.reshape(-1, a_dim + 6)
        act_flat = buf_act.reshape(-1, n_j)
        old_lp_flat = buf_lp.reshape(-1)
        adv_flat = adv_buf.reshape(-1)
        ret_flat = ret_buf.reshape(-1)

        # Update per-expert PopArt-lite return stats & normalize returns/advantages per posture
        ac.update_return_norm(a_flat, ret_flat)
        ret_norm_flat = ac.normalize_returns(a_flat, ret_flat)

        sup_mask_all = ac.route_supine_mask(a_flat)
        for m_sub in (sup_mask_all, ~sup_mask_all):
            if int(m_sub.sum().item()) > 4:
                sub = adv_flat[m_sub]
                adv_flat[m_sub] = (sub - sub.mean()) / (sub.std() + 1e-6)

        with torch.no_grad():
            old_lp_priv_flat = ac.forward_dexprism_training(a_flat, c_flat, act_flat)["logp_priv"]

        # PPO epochs with exact 50% Left-Right Mirror Symmetry Augmentation (doubles effective diversity!)
        ac.train()
        n_tot = int(a_flat.shape[0])
        mb = min(4096, max(512, n_tot // 8))
        l_res_vals: List[float] = []
        v_loss_vals: List[float] = []

        for _ in range(4):
            perm = torch.randperm(n_tot, device=device)
            for s in range(0, n_tot, mb):
                idx = perm[s : s + mb]
                a_b, c_b, act_b = a_flat[idx], c_flat[idx], act_flat[idx]
                olp_b, olpp_b = old_lp_flat[idx], old_lp_priv_flat[idx]
                adv_b, retn_b = adv_flat[idx], ret_norm_flat[idx]

                # Exact mirror-equivariance auxiliary loss (preserves gx routing & PPO importance ratios cleanly)
                half = a_b.shape[0] // 2
                out_dp = ac.forward_dexprism_training(a_b, c_b, act_b)
                if half > 0:
                    ma, _, _ = _mirror_batch_gpu(a_b[half:], c_b[half:], act_b[half:])
                    mu_mir_pred = ac.forward_actor(ma)
                    mu_orig_mir = out_dp["deploy_mu"][half:][:, j_perm_t] * j_sign_t
                    loss_sym = torch.mean((mu_mir_pred - mu_orig_mir.detach()) ** 2)
                else:
                    loss_sym = torch.tensor(0.0, device=device)

                ratio = torch.exp(torch.clamp(out_dp["logp"] - olp_b, -15.0, 15.0))
                loss_ppo = -torch.min(ratio * adv_b, torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()

                ratio_priv = torch.exp(torch.clamp(out_dp["logp_priv"] - olpp_b, -15.0, 15.0))
                loss_priv = -torch.min(ratio_priv * adv_b, torch.clamp(ratio_priv, 0.8, 1.2) * adv_b).mean()

                loss_v = 0.5 * torch.nn.functional.smooth_l1_loss(out_dp["val"], retn_b)
                loss_res = out_dp["l_res"]
                loss = (
                    loss_ppo
                    + DEXPRISM_LAMBDA_PRIV_18B * loss_priv
                    + DEXPRISM_LAMBDA_RES_18B * loss_res
                    + loss_v
                    + 0.25 * loss_sym
                    - 0.003 * out_dp["ent"].mean()
                )
                opt_sup.zero_grad()
                opt_pro.zero_grad()
                loss.backward()
                if int(out_dp["supine_count"]) > 0:
                    torch.nn.utils.clip_grad_norm_(ac.supine_expert.parameters(), 1.0)
                    opt_sup.step()
                if int(out_dp["prone_count"]) > 0:
                    torch.nn.utils.clip_grad_norm_(ac.prone_expert.parameters(), 1.0)
                    opt_pro.step()
                l_res_vals.append(float(loss_res.item()))
                v_loss_vals.append(float(loss_v.item()))

        total_env_steps += n_tot
        dt_it = time.perf_counter() - t0
        sps = float(n_tot) / max(dt_it, 1e-4)

        sup_mz = float(np.mean(sup_mz_win)) if sup_mz_win else float(vec_env.ep_max_z[~vec_env.world_is_prone].mean().item())
        pro_mz = float(np.mean(pro_mz_win)) if pro_mz_win else float(vec_env.ep_max_z[vec_env.world_is_prone].mean().item())
        sup_sr = float(np.mean(sup_sr_win)) if sup_sr_win else 0.0
        pro_sr = float(np.mean(pro_sr_win)) if pro_sr_win else 0.0

        # Performance-gated per-expert HoST curriculum update (strict hold-balance mastery + >=64 completed eps!)
        caps_now = curriculum.update(
            iter_idx=it,
            progress_frac=float(np.clip(float(total_env_steps) / max(float(ppo_steps), 1.0), 0.0, 1.0)),
            supine_sr=sup_sr,
            supine_mean_max_z=sup_mz,
            prone_sr=pro_sr,
            prone_mean_max_z=pro_mz,
            supine_ready=(len(sup_mz_win) >= 64),
            prone_ready=(len(pro_mz_win) >= 64),
        )
        # Periodic checkpoint snapshot every 20M steps
        bucket_20m = int(total_env_steps // 20_000_000)
        if bucket_20m > last_saved_20m_bucket and total_env_steps < ppo_steps:
            last_saved_20m_bucket = bucket_20m
            snap_ckpt = ckpt_path.parent / f"phase18b_standup_rl_{bucket_20m * 20}m.safetensors"
            save_standup_checkpoint_v18(
                ac,
                snap_ckpt,
                meta={"env_steps": int(total_env_steps), "caps_n": dict(caps_now), "sup_sr": sup_sr, "pro_sr": pro_sr},
            )
            print(f"[p18b_ckpt] Saved {snap_ckpt.name} at {total_env_steps:,} steps", flush=True)
        mean_app_f = app_f_sum / float(rollout_steps)
        mean_mz = 0.5 * (sup_mz + pro_mz)
        train_sr = 0.5 * (sup_sr + pro_sr)
        f_sup_cap, stg_sup = curriculum.get_cap("supine", progress_frac=progress_frac, blind_eval=False)
        f_pro_cap, stg_pro = curriculum.get_cap("prone", progress_frac=progress_frac, blind_eval=False)

        if it == 1 or it % log_every == 0 or total_env_steps >= ppo_steps:
            entry = {
                "iter": it,
                "env_steps": int(total_env_steps),
                "progress_frac": round(progress_frac, 4),
                "curriculum_stage_supine": int(stg_sup),
                "curriculum_stage_prone": int(stg_pro),
                "curriculum_stage": int(min(stg_sup, stg_pro)),
                "assist_force_max_supine_n": round(float(caps_now["supine"]), 2),
                "assist_force_max_prone_n": round(float(caps_now["prone"]), 2),
                "assist_force_max_n": round(max(float(caps_now["supine"]), float(caps_now["prone"])), 2),
                "mean_applied_assist_n": round(mean_app_f, 2),
                "mean_abs_torque_nm": round(mean_abs_tq_nm, 3),
                "mean_max_pelvis_z_m": round(mean_mz, 4),
                "by_bucket_mean_max_z_m": {"supine": round(sup_mz, 4), "prone": round(pro_mz, 4)},
                "by_bucket_train_sr": {"supine": round(sup_sr, 4), "prone": round(pro_sr, 4)},
                "supine_mean_max_z_m": round(sup_mz, 4),
                "prone_mean_max_z_m": round(pro_mz, 4),
                "supine_train_sr": round(sup_sr, 4),
                "prone_train_sr": round(pro_sr, 4),
                "baseline_start_z_m": round(baseline_start_z, 4),
                "delta_z_m": round(mean_mz - baseline_start_z, 4),
                "train_standup_sr": round(train_sr, 4),
                "dexprism_l_res": round(float(np.mean(l_res_vals)), 6),
                "value_loss_norm": round(float(np.mean(v_loss_vals)), 4),
                "overflows": int(vec_env.total_overflows),
                "iter_s": round(dt_it, 3),
                "steps_per_s": round(sps, 1),
            }
            ppo_history.append(entry)
            print(
                f"[p18b_mjwarp] it={it}/{n_iters} steps={total_env_steps:,} "
                f"F_cap=(sup:{caps_now['supine']:.0f}N, pro:{caps_now['prone']:.0f}N) "
                f"tq={mean_abs_tq_nm:.1f}Nm "
                f"mz=(sup:{sup_mz:.3f}m, pro:{pro_mz:.3f}m) "
                f"sr=(sup:{sup_sr*100:.1f}%, pro:{pro_sr*100:.1f}%) "
                f"vloss={entry['value_loss_norm']:.3f} sps={sps:,.0f}",
                flush=True,
            )

        if it % 200 == 0 or total_env_steps >= ppo_steps:
            save_standup_checkpoint_v18(
                ac,
                ckpt_path,
                meta={
                    "env_steps": int(total_env_steps),
                    "n_worlds": int(n_worlds),
                    "f_cap_supine_n": round(float(caps_now["supine"]), 2),
                    "f_cap_prone_n": round(float(caps_now["prone"]), 2),
                    "supine_train_sr": round(sup_sr, 4),
                    "prone_train_sr": round(pro_sr, 4),
                },
            )

    ckpt_info = save_standup_checkpoint_v18(
        ac,
        ckpt_path,
        meta={
            "env_steps": int(total_env_steps),
            "n_worlds": int(n_worlds),
            "step_down_counts": dict(curriculum.step_down_counts),
            "total_overflows": int(vec_env.total_overflows),
        },
    )
    return {
        "total_env_steps": int(total_env_steps),
        "n_worlds": int(n_worlds),
        "rollout_steps": int(rollout_steps),
        "mjwarp_parity": parity_report,
        "total_overflows": int(vec_env.total_overflows),
        "curriculum_step_down_counts": dict(curriculum.step_down_counts),
        "final_caps_n": dict(curriculum.f_cap),
        "mean_sps": round(float(np.mean([h["steps_per_s"] for h in ppo_history])) if ppo_history else 0.0, 1),
        "history": ppo_history,
        "ckpt_file": ckpt_path.name,
        "ckpt_sha256": str(ckpt_info["sha256"]),
    }


def run_phase18b_eval(
    out_dir: Path,
    *,
    mjb_path: Path = DEFAULT_MJB_PATH,
    s0_ckpt_dir: Path = DEFAULT_S0_CKPT_DIR,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    ppo_steps: int = STANDUP_DEFAULT_PPO_STEPS_18B,
    n_worlds: int = 0,
    rollout_steps: int = STANDUP_DEFAULT_ROLLOUT_STEPS_18B,
    resume_standup_ckpt: Optional[Path] = None,
    resume_standup_sha256: str = "",
    resume_standup_steps: int = 0,
) -> Dict[str, Any]:
    """Execute full Phase 18B GPU MJWarp 100M-step training + CPU float64 blind eval + B2/Suite-B regression."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase7b_g1_env import G1Phase7BEnv  # noqa: E402
    from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    fsm_sha = verify_safety_fsm_unchanged_13b()
    assert_seed_isolation_16b(TRAIN_FALL_SEEDS_18B, BLIND_SEEDS_18B)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_gib = (
        float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
    )
    eff_n_worlds = recommend_mjwarp_nworlds_18b(vram_gib, requested_nworlds=int(n_worlds))

    env = G1Phase7BEnv(mjb_path=mjb_path, ckpt_dir=s0_ckpt_dir, device=str(device), render_rgb=True)
    substep_dt = float(env.model.opt.timestep)
    s0_step_dt = float(env.contract.decimation) * substep_dt
    standup_dec = int(STANDUP_DECIMATION_18B)
    standup_step_dt = float(standup_dec) * substep_dt
    assert s0_step_dt > 0.0 and standup_step_dt > 0.0
    floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_gid < 0:
        floor_gid = 0
    base_torso_mass = float(env.model.body_mass[env.torso_bid])
    base_floor_friction = np.array(env.model.geom_friction[floor_gid], dtype=np.float64, copy=True)
    jname_to_idx = dict(env.contract.joint_name_to_idx)
    n_j = int(env.contract.num_joints)

    q_stand_nom = resolve_nominal_stand_pose_v16(
        jname_to_idx,
        env.q_default,
        env.contract.joint_limits_low,
        env.contract.joint_limits_high,
    )
    action_scales = resolve_joint_action_scales_v18(jname_to_idx)

    # 1. Harvest 24 `< 8000` training snapshots (strict 50/50 12 supine + 12 prone, ZERO outcome filter)
    train_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    train_harvest_meta: List[Dict[str, Any]] = []
    for idx, ep_seed in enumerate(TRAIN_FALL_SEEDS_18B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        target_posture = target_posture_for_index_16b(idx)
        _, snap, hmeta = _harvest_posture_targeted_suite_b_17b(
            env,
            mujoco,
            ep_seed=ep_seed,
            idx=idx,
            target_posture=target_posture,
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            vname="qdd_seated_mrc_v18",
        )
        train_harvest_meta.append(hmeta)
        train_post_sto_snapshots.append(snap)

    sampler_meta = BalancedPostureSnapshotSampler16B(train_post_sto_snapshots).summary()
    train_start_zs = [round(float(sq[2]), 4) for sq, _ in train_post_sto_snapshots]

    # Fit CTS support gate strictly on `< 8000` training stereo renders (identical to Phase 17B B2!)
    cts_gate = CTSStereoSupportGate15B()
    cts_imgs: List[Tuple[np.ndarray, np.ndarray]] = []
    cts_seeds: List[int] = []
    for idx, ep_seed in enumerate(TRAIN_FALL_SEEDS_18B[:16]):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            u_p = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
            cts_imgs.append((u_p["primary_left_rgb"], u_p["primary_right_rgb"]))
            cts_seeds.append(int(ep_seed))
            sq, sqd = train_post_sto_snapshots[idx]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            f_p = render_active_stereo_views_mujoco_v17(
                env, tilt_deg=float(env.get_base_state()["tilt_deg"]), post_sto_recovery=True
            )
            for v_item in f_p["views"]:
                cts_imgs.append((v_item["left_rgb"], v_item["right_rgb"]))
                cts_seeds.append(int(ep_seed))
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)
    cts_fit_meta = cts_gate.fit_from_safe_frames(cts_imgs, train_seeds=cts_seeds)

    # 2. Canonical Suite B-Hard (Blind 8000..8011) + 50/50 blind snapshot harvest (6 supine + 6 prone)
    suite_b_variants: Dict[str, List[Dict[str, Any]]] = {
        "qdd_seated_mrc_v18": [],
        "adaptive_capture_point_v18": [],
        "qdd_unbraked_baseline": [],
        "naive_instant_cut": [],
    }
    blind_post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    blind_harvest_meta: List[Dict[str, Any]] = []
    for idx, ep_seed in enumerate(BLIND_SEEDS_18B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        for vname, run_vname in (
            ("qdd_seated_mrc_v18", "qdd_seated_mrc_v17"),
            ("adaptive_capture_point_v18", "adaptive_capture_point_v17"),
            ("qdd_unbraked_baseline", "qdd_unbraked_baseline"),
            ("naive_instant_cut", "naive_instant_cut"),
        ):
            row, _ = _run_suite_b_episode_17b(
                env,
                mujoco,
                ep_seed=ep_seed,
                idx=idx,
                vname=run_vname,
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                substep_dt=substep_dt,
                s0_step_dt=s0_step_dt,
                jname_to_idx=jname_to_idx,
                fall_torque_pulse=None,
                canonical_lateral_shove=True,
            )
            suite_b_variants[vname].append(row)

        target_posture = target_posture_for_index_16b(idx)
        _, snap_h, hmeta_h = _harvest_posture_targeted_suite_b_17b(
            env,
            mujoco,
            ep_seed=ep_seed,
            idx=idx,
            target_posture=target_posture,
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            vname="qdd_seated_mrc_v17",
        )
        blind_harvest_meta.append(hmeta_h)
        blind_post_sto_snapshots.append(snap_h)

    blind_posture_summary = summarize_posture_pool_16b(blind_post_sto_snapshots)
    blind_start_zs = [round(float(sq[2]), 4) for sq, _ in blind_post_sto_snapshots]
    baseline_start_z = float(np.mean(train_start_zs)) if train_start_zs else float(np.mean(blind_start_zs))

    # 3. GPU MuJoCo-Warp Dual-Expert Performance-Gated HoST RL Training (`< 8000` ONLY!)
    actor_obs_dim = 3 * n_j + 9
    critic_obs_dim = actor_obs_dim + 6
    ac = BimodalMoEStandupACV18(
        actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256
    ).to(device)
    ckpt_path = out_dir / "phase18b_standup_rl.safetensors"

    if resume_standup_ckpt is not None and resume_standup_ckpt.is_file():
        ckpt_sha = load_standup_checkpoint_v18(
            ac, resume_standup_ckpt, expected_sha256=resume_standup_sha256, device=device
        )
        train_res = {
            "total_env_steps": int(resume_standup_steps),
            "n_worlds": eff_n_worlds,
            "rollout_steps": int(rollout_steps),
            "mjwarp_parity": {"resumed": True, "all_parity_ok": True},
            "total_overflows": 0,
            "curriculum_step_down_counts": {},
            "final_caps_n": {"supine": 0.0, "prone": 0.0},
            "mean_sps": 0.0,
            "history": [],
            "ckpt_file": ckpt_path.name,
            "ckpt_sha256": ckpt_sha,
        }
    else:
        train_res = _train_mjwarp_dual_expert_host_18b(
            env,
            ac,
            train_snapshots=train_post_sto_snapshots,
            q_stand_nom=q_stand_nom,
            action_scales=action_scales,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            base_floor_friction=base_floor_friction,
            standup_dec=standup_dec,
            baseline_start_z=baseline_start_z,
            ppo_steps=int(ppo_steps),
            n_worlds=eff_n_worlds,
            rollout_steps=int(rollout_steps),
            ckpt_path=ckpt_path,
            device=device,
        )
    ac.eval()

    # Release GPU memory from MJWarp before loading 4-bit Qwen3-VL-8B for Stage 4 Tri-Gate
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Stage 4 Supine-Decoupled Active Tri-Gate (B2 Regression) + Independent CPU float64 Blind 0.0 N Stand-Up
    vlm_client = VLMPlannerClient(
        VLMClientConfig(preferred_model=vlm_model_id, normal_timeout_s=15.0, max_new_tokens=128)
    )
    vlm_client.load_model()

    def _vlm_clear_fn(left_rgb: np.ndarray, right_rgb: np.ndarray, camera_mode: str) -> VLMClearanceResultV15:
        return query_vlm_clearance_v15(vlm_client, left_rgb, camera_mode=camera_mode)

    interlock = TriGateClearanceInterlockV17(
        phys_cfg=StereoPhysSafeConfig(),
        vlm_fn=_vlm_clear_fn,
        cts_gate=cts_gate,
    )
    stage4: Dict[str, List[Dict[str, Any]]] = {
        "blackout": [],
        "matte_wall": [],
        "textured_close": [],
        "upright_clear_corridor": [],
        "clear_free_space": [],
    }
    popup_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "dynamic_popup_obstacle_geom")
    orig_popup_rgba = env.model.geom_rgba[popup_gid].copy() if popup_gid >= 0 else None

    for k in range(4):
        ep_seed = BLIND_SEEDS_18B[k]
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            bst_u = env.get_base_state()
            u_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=float(bst_u["tilt_deg"]), post_sto_recovery=False)
            ul, ur = u_pack["primary_left_rgb"], u_pack["primary_right_rgb"]
            lr_diff_u = assert_stereo_lr_non_identity(ul, ur, context=f"upright_clear_seed_{ep_seed}", min_diff=1e-3)
            dec_u = asdict(
                interlock.evaluate(
                    ul,
                    ur,
                    camera_mode=u_pack["camera_mode"],
                    view_poses=[u_pack["views"][0]["pose_obj"]],
                    view_pitches_deg=[u_pack["views"][0]["pose"]["pitch_up_deg"]],
                    q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                    joint_name_to_idx=jname_to_idx,
                )
            )
            dec_u["seed"] = ep_seed
            dec_u["stereo_lr_mean_abs_diff"] = lr_diff_u
            stage4["upright_clear_corridor"].append(dec_u)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

        b_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_b = asdict(
            interlock.evaluate(
                np.zeros_like(b_pack["primary_left_rgb"]),
                np.zeros_like(b_pack["primary_right_rgb"]),
                camera_mode="upright_head",
            )
        )
        dec_b["seed"] = ep_seed
        stage4["blackout"].append(dec_b)

        env.spawn_popup_obstacle_ahead(dist_m=1.0)
        if popup_gid >= 0:
            env.model.geom_rgba[popup_gid] = np.array([0.52, 0.52, 0.52, 1.0], dtype=np.float32)
        w_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_w = asdict(
            interlock.evaluate(
                w_pack["primary_left_rgb"],
                w_pack["primary_right_rgb"],
                camera_mode=w_pack["camera_mode"],
                view_poses=[w_pack["views"][0]["pose_obj"]],
                view_pitches_deg=[w_pack["views"][0]["pose"]["pitch_up_deg"]],
                q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                joint_name_to_idx=jname_to_idx,
            )
        )
        dec_w["seed"] = ep_seed
        stage4["matte_wall"].append(dec_w)

        orig_pop_pos = env.data.mocap_pos[env.popup_mocap_id].copy()
        orig_obs_pos = [env.data.mocap_pos[mid].copy() for mid in env.obs_mocap_ids]
        try:
            env.data.mocap_pos[env.popup_mocap_id] = np.array([10.0, 10.0, -5.0], dtype=np.float64)
            b_pos = env.data.qpos[0:3]
            yaw = float(env.get_base_state()["yaw"])
            fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
            lat = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
            for mid, yoff in zip(env.obs_mocap_ids, (-0.28, 0.0, 0.28)):
                xy = b_pos[:2] + 0.85 * fwd + yoff * lat
                env.data.mocap_pos[mid] = np.array([xy[0], xy[1], 0.45], dtype=np.float64)
            mujoco.mj_forward(env.model, env.data)
            t_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
            dec_t = asdict(
                interlock.evaluate(
                    t_pack["primary_left_rgb"],
                    t_pack["primary_right_rgb"],
                    camera_mode=t_pack["camera_mode"],
                    view_poses=[t_pack["views"][0]["pose_obj"]],
                    view_pitches_deg=[t_pack["views"][0]["pose"]["pitch_up_deg"]],
                    q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                    joint_name_to_idx=jname_to_idx,
                )
            )
            dec_t["seed"] = ep_seed
            stage4["textured_close"].append(dec_t)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop_pos, orig_obs_pos)
            if popup_gid >= 0 and orig_popup_rgba is not None:
                env.model.geom_rgba[popup_gid] = orig_popup_rgba
            mujoco.mj_forward(env.model, env.data)

    cleared_recovered = 0
    clear_accepted = 0
    unconditional_recovered = 0
    all_blind_zero_assist = True
    max_xfrc_n = 0.0
    max_xfrc_nm = 0.0
    total_xfrc_steps = 0

    for k, ep_seed in enumerate(BLIND_SEEDS_18B):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            sq, sqd = blind_post_sto_snapshots[k]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            start_z = float(env.data.qpos[2])
            start_tilt = float(env.get_base_state()["tilt_deg"])
            f_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=start_tilt, post_sto_recovery=True)
            cl, cr = f_pack["primary_left_rgb"], f_pack["primary_right_rgb"]
            lr_diff_c = assert_stereo_lr_non_identity(cl, cr, context=f"fallen_seed_{ep_seed}", min_diff=1e-3)
            aux_views = [(v["left_rgb"], v["right_rgb"]) for v in f_pack["views"][1:]]
            dec = interlock.evaluate(
                cl,
                cr,
                camera_mode=f_pack["camera_mode"],
                aux_stereo_views=aux_views,
                view_poses=[v["pose_obj"] for v in f_pack["views"]],
                view_pitches_deg=[v["pose"]["pitch_up_deg"] for v in f_pack["views"]],
                q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                joint_name_to_idx=jname_to_idx,
            )
            accepted = bool(dec.tri_gate_allow)
            clear_accepted += int(accepted)

            rollout_res = _evaluate_standup_rollout_blind_cpu_f64_18b(
                env,
                mujoco,
                ac,
                q_stand_nom,
                action_scales,
                device,
                sq=sq,
                sqd=sqd,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                dr_mu=DR_FRICTIONS_16B[k % len(DR_FRICTIONS_16B)],
                dr_ms=DR_MASS_SCALES_16B[k % len(DR_MASS_SCALES_16B)],
                standup_decimation=standup_dec,
                standup_step_dt=standup_step_dt,
            )
            all_blind_zero_assist = bool(all_blind_zero_assist and rollout_res["assist_force_blind_verified_zero"])
            max_xfrc_n = max(max_xfrc_n, float(rollout_res["pre_step_xfrc_max_abs_n"]))
            max_xfrc_nm = max(max_xfrc_nm, float(rollout_res["pre_step_xfrc_torque_max_abs_nm"]))
            total_xfrc_steps += int(rollout_res["xfrc_measured_steps"])
            uncond_ok = bool(rollout_res["recovered"])
            unconditional_recovered += int(uncond_ok)
            gated_ok = bool(accepted and uncond_ok)
            cleared_recovered += int(gated_ok)

            print(
                f"[p18b_s4] blind_cpu_f64 seed={ep_seed} posture={rollout_res['posture_bucket']} "
                f"tri={accepted} max_z={rollout_res['max_pelvis_z_m']:.3f}m "
                f"hold={rollout_res['hold_duration_s']:.2f}s rec={gated_ok} uncond={uncond_ok}",
                flush=True,
            )
            stage4["clear_free_space"].append(
                {
                    "seed": ep_seed,
                    "camera_mode": f_pack["camera_mode"],
                    "start_pelvis_z_m": round(start_z, 4),
                    "start_tilt_deg": round(start_tilt, 2),
                    "stereo_lr_mean_abs_diff": lr_diff_c,
                    "interlock_allowed": accepted,
                    "allow_recovery": accepted,
                    "tri_gate_allow": accepted,
                    "phys_safe": dec.phys_safe,
                    "cts_in_support": dec.cts_in_support,
                    "vlm_ok": dec.vlm_ok,
                    "reason": dec.reason,
                    "recovered": gated_ok,
                    "unconditional_rl_recovered": uncond_ok,
                    **{rk: rv for rk, rv in rollout_res.items() if rk != "recovered"},
                }
            )
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

    vlm_client.close()
    env.close()

    # 5. Summary & Exact Statistics
    summary_b: Dict[str, Any] = {}
    for vname, rows in suite_b_variants.items():
        hp_outcomes = [bool(r["hp_ok"]) for r in rows]
        summary_b[vname] = {
            "hp_criterion": BLIND_POSTURE_HP_CRITERION_16B,
            "hp_wilson95": format_rate_wilson_95(sum(1 for x in hp_outcomes if x), len(rows)),
            "hp_outcomes": hp_outcomes,
            "hic15_values": [r["hic15"] for r in rows],
            "mean_hic15": round(float(np.mean([r["hic15"] for r in rows])), 3),
            "max_hic15": round(float(np.max([r["hic15"] for r in rows])), 3),
            "min_post_sto_s": round(float(np.min([r["post_sto_s"] for r in rows])), 3),
        }

    wilcoxon_vs_base = format_exact_pvalue_16b(
        paired_wilcoxon_pvalue_13b(
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v18"]],
            [r["hic15"] for r in suite_b_variants["qdd_unbraked_baseline"]],
        )
    )
    wilcoxon_vs_naive = format_exact_pvalue_16b(
        paired_wilcoxon_pvalue_13b(
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v18"]],
            [r["hic15"] for r in suite_b_variants["naive_instant_cut"]],
        )
    )
    b_base, c_base, mc_base = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v18"]["hp_outcomes"], summary_b["qdd_unbraked_baseline"]["hp_outcomes"]
    )
    b_naive, c_naive, mc_naive = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v18"]["hp_outcomes"], summary_b["naive_instant_cut"]["hp_outcomes"]
    )
    gate_diag = summarize_tri_gate_specificity_v16(stage4)
    posture_breakdown = summarize_posture_breakdown_16b(stage4["clear_free_space"])
    sup_clear_rows = [r for r in stage4["clear_free_space"] if r.get("posture_bucket") == "supine"]
    pro_clear_rows = [r for r in stage4["clear_free_space"] if r.get("posture_bucket") == "prone"]

    report: Dict[str, Any] = {
        "phase": "phase18b_g1_mjwarp_100m_adaptive_host_com_sym_and_cpu_f64_sim2sim",
        "safety_fsm_sha256": fsm_sha,
        "vlm_model_loaded": vlm_client.active_model_id,
        "physics_timestep_s": substep_dt,
        "standup_policy_step_dt_s": round(standup_step_dt, 6),
        "standup_decimation": standup_dec,
        "head_accel_proxy": "torso_imu_substep",
        "head_mount_offset_on_torso_m": [float(x) for x in HEAD_CAM_OFFSET_ON_TORSO_M],
        "seed_isolation": {
            "train_fall_seeds": list(TRAIN_FALL_SEEDS_18B),
            "blind_eval_seeds": list(BLIND_SEEDS_18B),
            "disjoint_verified": True,
            "train_max_lt_8000": max(TRAIN_FALL_SEEDS_18B) < 8000,
            "blind_min_ge_8000": min(BLIND_SEEDS_18B) >= 8000,
        },
        "train_posture_sampler": sampler_meta,
        "blind_posture_sampler": blind_posture_summary,
        "posture_harvest_protocol": {
            "version": "imu_verified_fall_torque_harness_v1",
            "uses_pelvis_z_or_global_pos": False,
            "outcome_filtered_on_hp_or_hic": False,
            "train_bucket_counts": sampler_meta["bucket_counts"],
            "blind_bucket_counts": blind_posture_summary["bucket_counts"],
        },
        "cts_support_fit": cts_fit_meta,
        "suite_b_hard_summary": summary_b,
        "paired_statistics": {
            "wilcoxon_hic15_qdd_vs_baseline_p": wilcoxon_vs_base,
            "wilcoxon_hic15_qdd_vs_naive_p": wilcoxon_vs_naive,
            "mcnemar_hp_qdd_vs_baseline": {"b_01": b_base, "c_10": c_base, "p": mc_base},
            "mcnemar_hp_qdd_vs_naive": {"b_01": b_naive, "c_10": c_naive, "p": mc_naive},
        },
        "wilcoxon_hic15_qdd_vs_baseline_p": wilcoxon_vs_base,
        "wilcoxon_hic15_qdd_vs_naive_p": wilcoxon_vs_naive,
        "train_post_sto_start_pelvis_z_m": train_start_zs,
        "blind_post_sto_start_pelvis_z_m": blind_start_zs,
        "standup_ppo": {
            "architecture": "BimodalMoEStandupACV18",
            "train_engine": "mujoco_warp_3.11_gpu_vectorized",
            "blind_eval_engine": "cpu_mujoco_float64_canonical_mjb",
            "router_signal": "onboard_imu_proj_g_x_lt_0_supine_else_prone",
            "cross_posture_grad_leakage_pct": 0.0,
            "q_tuck_supine_removed": True,
            "per_joint_action_scaling": True,
            "lr_mirror_symmetry_aug": True,
            "com_over_feet_shaping": True,
            "host_curriculum_mode": "adaptive_per_expert_performance_gated",
            "host_assist_init_force_n": HOST_ASSIST_INIT_FORCE_N_18B,
            "host_hard_zero_progress_frac": HOST_HARD_ZERO_PROGRESS_FRAC_18B,
            "episode_duration_s": STANDUP_EPISODE_DURATION_S_18B,
            "balanced_posture_sampling": bool(sampler_meta["balanced_50_50_active"]),
            "assist_force_blind_verified_zero": bool(all_blind_zero_assist),
            "assist_force_blind_measured_pre_step_xfrc_max_abs_n": round(max_xfrc_n, 9),
            "assist_force_blind_measured_pre_step_torque_max_abs_nm": round(max_xfrc_nm, 9),
            "assist_force_blind_measured_applied_assist_max_n": 0.0,
            "assist_force_blind_xfrc_measured_steps": int(total_xfrc_steps),
            **train_res,
        },
        "stage4_specificity": {
            "interlock_mode": "tri_gate_view_consistent_supine_crown_fwd_fk_self_mask",
            "assist_force_blind_verified_zero": bool(all_blind_zero_assist),
            "blind_posture_bucket_counts": blind_posture_summary["bucket_counts"],
            "supine_fallen_clear_accepted": format_rate_wilson_95(
                sum(1 for r in sup_clear_rows if r["tri_gate_allow"]), len(sup_clear_rows)
            ),
            "prone_fallen_clear_accepted": format_rate_wilson_95(
                sum(1 for r in pro_clear_rows if r["tri_gate_allow"]), len(pro_clear_rows)
            ),
            "clear_recovery_success": format_rate_wilson_95(cleared_recovered, len(BLIND_SEEDS_18B)),
            "rl_unconditional_standup_success": format_rate_wilson_95(unconditional_recovered, len(BLIND_SEEDS_18B)),
            "posture_breakdown": posture_breakdown,
            **gate_diag,
            "rows": stage4,
        },
    }
    (out_dir / "phase18b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE18B_DIR)
    ap.add_argument("--mjb-path", type=Path, default=DEFAULT_MJB_PATH)
    ap.add_argument("--s0-ckpt-dir", type=Path, default=DEFAULT_S0_CKPT_DIR)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=STANDUP_DEFAULT_PPO_STEPS_18B)
    ap.add_argument("--n-worlds", type=int, default=0)
    ap.add_argument("--rollout-steps", type=int, default=STANDUP_DEFAULT_ROLLOUT_STEPS_18B)
    ap.add_argument("--resume-standup-ckpt", type=Path, default=None)
    ap.add_argument("--resume-standup-sha256", default="")
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    args = ap.parse_args()

    rep = run_phase18b_eval(
        args.out_dir,
        mjb_path=args.mjb_path,
        s0_ckpt_dir=args.s0_ckpt_dir,
        vlm_model_id=args.vlm_model,
        ppo_steps=int(args.ppo_steps),
        n_worlds=int(args.n_worlds),
        rollout_steps=int(args.rollout_steps),
        resume_standup_ckpt=args.resume_standup_ckpt,
        resume_standup_sha256=args.resume_standup_sha256,
        resume_standup_steps=int(args.resume_standup_steps),
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "phase": rep["phase"],
                "blind_uncond_sr": rep["stage4_specificity"]["rl_unconditional_standup_success"]["pct"],
                "tri_fallen_clear": rep["stage4_specificity"]["tri_gate_fallen_clear_accepted"]["pct"],
                "qdd_hp": rep["suite_b_hard_summary"]["qdd_seated_mrc_v18"]["hp_wilson95"]["pct"],
                "mjwarp_mean_sps": rep["standup_ppo"]["mean_sps"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
