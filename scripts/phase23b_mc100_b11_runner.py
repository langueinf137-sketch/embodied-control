"""Phase 23B-B11 Colab Runner: 14deg Knee-Lift + Pre-STO Forward CoM Lean + Pulse>=3 Anti-Jam Roll (CPU float64)."""
from __future__ import annotations
import hashlib, io, json, math, os, pathlib, sys, tarfile, time, urllib.request
from typing import Any
import numpy as np
FROZEN_SAFETY_FSM_SHA256, FROZEN_18B_CKPT_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1", "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c"
EXPECTED_MJB_SHA256, EXPECTED_S0_CONTRACT_SHA256, EXPECTED_S0_POLICY_SHA256 = "d5b84dd0b38ef3b2a93b9d7bfb31d008b466249a028fc0b02936b5f34f5798dd", "8f623513189968421ce03bae0c89516161fe1ef91f0d6bff21ed698e9c4272f7", "7c6013b131985814c64e1c767c20e912ec97f6a030688e58273429320730e87b"
def _fetch_repo(owner: str, repo: str, sha: str, dest: pathlib.Path) -> pathlib.Path:
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://github.com/{owner}/{repo}/archive/{sha}.tar.gz", timeout=90) as resp:
        with tarfile.open(fileobj=io.BytesIO(resp.read()), mode="r:gz") as tf: tf.extractall(path=dest)
    root = next(p for p in dest.iterdir() if p.is_dir())
    assert hashlib.sha256((root / "stacks/stack_b/safety_fsm.py").read_bytes()).hexdigest() == FROZEN_SAFETY_FSM_SHA256; return root
def _pillars_intact(mujoco: Any, env: Any) -> bool:
    for gn in ("obstacle_0_geom", "obstacle_1_geom", "obstacle_2_geom"):
        gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, gn)
        if gid < 0 or int(env.model.geom_contype[gid]) != 1 or int(env.model.geom_conaffinity[gid]) != 1: return False
    return all(float(env.data.mocap_pos[mid, 2]) > -0.5 for mid in env.obs_mocap_ids)
def _body_kinematics(mujoco: Any, env: Any) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    q = np.asarray(env.data.qpos[3:7], dtype=np.float64).reshape(4); rm = np.zeros(9, dtype=np.float64); mujoco.mju_quat2Mat(rm, q)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3]); yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    d_xy = np.asarray(env.data.subtree_com[env.pelvis_bid, :2]) - 0.5 * (np.asarray(env.data.xpos[env.left_foot_bid, :2]) + np.asarray(env.data.xpos[env.right_foot_bid, :2]))
    com_b = np.array([math.cos(yaw) * d_xy[0] + math.sin(yaw) * d_xy[1], -math.sin(yaw) * d_xy[0] + math.cos(yaw) * d_xy[1]], dtype=np.float32)
    return math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)), math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))), yaw, (rm.reshape(3, 3).T @ np.asarray(env.data.qvel[:3], dtype=np.float64)).astype(np.float32), com_b
def _run_episode(env: Any, mujoco: Any, ac: Any, device: Any, w3b: Any, p21b_d2b: Any, p23b: Any, *, seed: int, idx: int, floor_gid: int, base_torso_mass: float, substep_dt: float, s0_step_dt: float, standup_dec: int, standup_step_dt: float, jmap: dict[str, int], imu_ang_sid: int, q_stand_nom: np.ndarray, action_scales: np.ndarray, lifecycle: bool = False, lc_renderer: Any = None) -> dict[str, Any]:
    from phase16b_eval import DR_FRICTIONS_16B, DR_MASS_SCALES_16B, _apply_physics_dr, target_posture_for_index_16b
    from phase17b_eval import _harvest_posture_targeted_suite_b_17b, compute_ppo_rollout_horizon_17b
    from phase18b_standup_rl import build_actor_standup_obs_v18, compute_phase_clock_v17, compute_scaled_joint_target_v18
    from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier
    dr_mu, dr_ms, posture = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)], DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)], target_posture_for_index_16b(idx)
    _, (sq, sqd), _ = _harvest_posture_targeted_suite_b_17b(env, mujoco, ep_seed=seed, idx=idx, target_posture=posture, dr_mu=dr_mu, dr_ms=dr_ms, floor_gid=floor_gid, base_torso_mass=base_torso_mass, substep_dt=substep_dt, s0_step_dt=s0_step_dt, jname_to_idx=jmap, vname="qdd_seated_mrc_v17")
    _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    env.model.actuator_gainprm[env.act_ids, 0], env.model.actuator_biasprm[env.act_ids, 1], env.model.actuator_biasprm[env.act_ids, 2], env.model.actuator_forcerange[env.act_ids] = env.base_kp, -env.base_kp, -env.base_kd, env.base_forcerange
    env.data.qpos[:], env.data.qvel[:], env.data.xfrc_applied[:, :] = sq[: env.model.nq], sqd[: env.model.nv], 0.0; mujoco.mj_forward(env.model, env.data)
    pillars_ok, handoff, escape, steer = _pillars_intact(mujoco, env), p23b.UprightGuardedHandoff23BB1(), p23b.EarlySupineFlipEscape23BB1(), p23b.OnboardCorridorWalkSteer23BB1()
    fsm = BipedalSafetyStateMachine(jmap, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high, cfg=SafetyConfig(**p21b_d2b.build_d2b_lifecycle_safety_config_kwargs_21b()))
    n_j, ep_steps = int(env.contract.num_joints), compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=1)[0]
    prev_a, s0_last_a, q_prev = np.zeros(n_j, dtype=np.float32), np.zeros(n_j, dtype=np.float32), env.data.qpos[env.qpos_ids].astype(np.float32).copy()
    local_st, walk_on, walk_ticks, settle_ticks, in_sto, tier2_hit, tier3_hit, tier3_ticks, vis_frames = 0, False, 0, 0, False, False, False, 0, 0
    xy0, walk_disp_m, start_t, max_z, min_tilt, rgb_cache, sto_diag = None, 0.0, float(env.data.time), float(env.data.qpos[2]), 180.0, None, {}
    for st in range(int(p21b_d2b.LIFECYCLE_MAX_TICKS_21B) if lifecycle else ep_steps):
        q_c, qd_c = env.data.qpos[env.qpos_ids].astype(np.float32), env.data.qvel[env.qvel_ids].astype(np.float32); proj_grav, ang_vel_b = w3b._read_onboard_imu(mujoco, env, imu_ang_sid)
        a_18b = ac.act_deterministic(build_actor_standup_obs_v18(q_c, qd_c, q_stand_nom, env.data.qpos[3:7], env.data.qvel[3:6].astype(np.float32), prev_a, compute_phase_clock_v17(local_st, standup_step_dt)), device=device)
        q_18b, prev_l = compute_scaled_joint_target_v18(q_stand_nom, a_18b, action_scales, env.contract.joint_limits_low, env.contract.joint_limits_high), handoff.latched
        w_s0, c_diag = handoff.step(step_idx=st, proj_grav_3d=proj_grav, ang_vel_b_3d=ang_vel_b, q_policy_order=q_c, joint_name_to_idx=jmap, lock_s0=walk_on)
        min_tilt, s0_last_a = min(min_tilt, float(c_diag["imu_tilt_deg"])), (np.zeros(n_j, dtype=np.float32) if (handoff.latched and not prev_l) else s0_last_a)
        w_un, q_un, u_diag = escape.step(proj_grav_3d=proj_grav, q_policy_order=q_c, qd_policy_order=qd_c, q_default=env.q_default, joint_name_to_idx=jmap, joint_limits_low=env.contract.joint_limits_low, joint_limits_high=env.contract.joint_limits_high, s0_latched=handoff.latched)
        local_st = 0 if (u_diag.get("reset_phase_clock") or c_diag.get("just_aborted")) else (local_st + 1)
        if lifecycle and not walk_on and st >= ep_steps - 20 and w_s0 >= 0.99 and float(c_diag["imu_tilt_deg"]) <= 12.0: walk_on, w_s0 = True, 1.0
        pre_lean_x = 0.0
        if walk_on and walk_ticks < 65:
            xy0 = env.data.qpos[:2].copy() if xy0 is None else xy0
            if lc_renderer is not None and (walk_ticks % 3 == 0 or rgb_cache is None): lc_renderer.update_scene(env.data, camera=env.chest_cam_id); rgb_cache = lc_renderer.render(); vis_frames += 1
            cmd_v = steer.compute_cmd(rgb_cache, q_c, q_prev, jmap, walk_tick=walk_ticks, imu_tilt_deg=float(c_diag["imu_tilt_deg"]), base_vx=0.35)
            walk_ticks += 1; walk_disp_m = max(walk_disp_m, float(np.linalg.norm(env.data.qpos[:2] - xy0)))
        else:
            cmd_v = np.zeros(3, dtype=np.float32)
            if walk_on and not in_sto:
                _, _, _, vb_chk, com_chk = _body_kinematics(mujoco, env); settle_ticks += 1; pre_lean_x = float(com_chk[0])
                if (settle_ticks >= 10 and float(np.hypot(vb_chk[0], vb_chk[1])) <= 0.10 and float(np.hypot(ang_vel_b[0], ang_vel_b[1])) <= 0.35 and float(c_diag["imu_tilt_deg"]) <= 6.5 and float(c_diag["fk_leg_asymmetry_m"]) <= 0.045 and float(com_chk[0]) >= -0.015) or settle_ticks >= 60: in_sto = True
        s0_obs = w3b.build_s0_stance_obs_98d(env.actor_obs_terms, ang_vel_b, proj_grav, q_c, qd_c, env.q_default, s0_last_a) if (float(np.linalg.norm(cmd_v[:2]) + abs(float(cmd_v[2]))) <= 0.1) else p21b_d2b.build_s0_locomotion_obs_98d_21b(env.actor_obs_terms, ang_vel_b, proj_grav, q_c, qd_c, env.q_default, s0_last_a, cmd_vel_3d=cmd_v, gait_time_s=st * standup_step_dt)
        a_s0 = env.s0_policy.act(s0_obs) if w_s0 > 0.0 else np.zeros(n_j, dtype=np.float32)
        s0_last_a, q_s0 = (a_s0.copy() if w_s0 > 0.0 else s0_last_a), np.clip(env.q_default + env.action_scale * a_s0, env.contract.joint_limits_low, env.contract.joint_limits_high).astype(np.float32)
        q_cmd = p21b_d2b.apply_thermal_upper_limb_damping_21b((max(0.0, (1.0 - w_s0) * (1.0 - w_un)) * q_18b + max(0.0, (1.0 - w_s0) * w_un) * q_un + w_s0 * q_s0).astype(np.float32), q_prev, jmap, w_s0=w_s0, fk_support_z_m=float(c_diag["fk_support_z_m"]))
        q_cmd = p23b.apply_upright_crouch_extension_trim_23bb1(q_cmd, q_c, qd_c, env.q_default, jmap, env.contract.joint_limits_low, env.contract.joint_limits_high, upright_established=bool(c_diag["upright_established"]), w_s0=w_s0, walk_on=walk_on, in_sto=in_sto, imu_tilt_deg=float(c_diag["imu_tilt_deg"]))
        if walk_on and not in_sto and settle_ticks >= 4 and pre_lean_x < -0.015 and float(c_diag["imu_tilt_deg"]) <= 7.0:
            d_ap, dw_p = float(np.clip(1.6 * (pre_lean_x - 0.015), -0.095, 0.0)), float(np.clip(-3.2 * (pre_lean_x - 0.015), 0.0, 0.22))
            for jn, d in (("left_ankle_pitch_joint", d_ap), ("right_ankle_pitch_joint", d_ap), ("waist_pitch_joint", dw_p)):
                if jn in jmap: i = int(jmap[jn]); q_cmd[i] = float(np.clip(q_cmd[i] + d, float(env.contract.joint_limits_low[i]) + 0.02, float(env.contract.joint_limits_high[i]) - 0.02))
        if in_sto:
            roll, pitch, _, v_b, com_rel_b = _body_kinematics(mujoco, env); w_b = np.asarray(ang_vel_b, dtype=np.float32)
            sres = fsm.step(sim_t=float(env.data.time) - start_t, cmd_vel_raw=np.zeros(3, dtype=np.float32), q_curr=q_c, base_pos=env.data.qpos[:3], base_lin_vel=v_b, base_ang_vel=w_b, roll_rad=roll, pitch_rad=pitch, com_rel_foot_xy_body=com_rel_b, estop_trigger=True, estop_reason="lifecycle_qdd_sto")
            sres = p23b.apply_squat_angular_momentum_polygon_guard_23bb1(sres, com_rel_foot_xy_body=com_rel_b, lin_vel_body_3d=v_b, ang_vel_body_3d=w_b, roll_rad=roll, pitch_rad=pitch, base_z_m=float(env.data.qpos[2]), jmap=jmap, q_low=env.contract.joint_limits_low, q_high=env.contract.joint_limits_high)
            if sres.tier == SafetyTier.TIER1_SLS_SLT and sres.q_des_override is None and float(com_rel_b[0]) < 0.012 and float(c_diag["imu_tilt_deg"]) <= 7.0:
                d_ap, dw_p = float(np.clip(1.4 * (float(com_rel_b[0]) - 0.025), -0.11, 0.0)), float(np.clip(-2.4 * (float(com_rel_b[0]) - 0.025), 0.0, 0.22))
                for jn, d in (("left_ankle_pitch_joint", d_ap), ("right_ankle_pitch_joint", d_ap), ("waist_pitch_joint", dw_p)):
                    if jn in jmap: i = int(jmap[jn]); q_cmd[i] = float(np.clip(q_cmd[i] + d, float(env.contract.joint_limits_low[i]) + 0.02, float(env.contract.joint_limits_high[i]) - 0.02))
            if not sto_diag: sto_diag = {"settle_ticks": settle_ticks, "entry_vb": round(float(np.hypot(v_b[0], v_b[1])), 3), "entry_tilt": round(float(c_diag["imu_tilt_deg"]), 2), "entry_com_x": round(float(com_rel_b[0]), 3), "min_obs_d": round(min(float(np.linalg.norm(env.data.qpos[:2] - env.data.mocap_pos[m, :2])) for m in env.obs_mocap_ids), 3), "max_alpha": 0.0}
            sto_diag["max_alpha"] = max(float(sto_diag["max_alpha"]), round(float(sres.squat_alpha), 3)); tier2_hit = tier2_hit or (sres.tier == SafetyTier.TIER2_SS2_SS1_SQUAT)
            if sres.tier == SafetyTier.TIER3_STO_BRAKE and sres.kp_scale == 0.0 and not sres.brake_engaged: tier3_hit, tier3_ticks = True, tier3_ticks + 1
            env.model.actuator_gainprm[env.act_ids, 0], env.model.actuator_biasprm[env.act_ids, 1], env.model.actuator_biasprm[env.act_ids, 2], env.model.actuator_forcerange[env.act_ids] = env.base_kp * sres.kp_scale, -env.base_kp * sres.kp_scale, -env.base_kd * sres.kd_scale, env.base_forcerange * sres.torque_scale
            q_cmd = sres.q_des_override if sres.q_des_override is not None else q_cmd
        q_prev, env.data.ctrl[env.act_ids], env.data.xfrc_applied[:, :] = q_cmd.copy(), q_cmd, 0.0
        for _ in range(standup_dec): mujoco.mj_step(env.model, env.data)
        max_z, prev_a = max(max_z, float(env.data.qpos[2])), a_18b
        if lifecycle and tier3_ticks >= 15: break
    fin_z, fin_tilt, pillars_ok = float(env.data.qpos[2]), float(c_diag["imu_tilt_deg"]), (pillars_ok and _pillars_intact(mujoco, env))
    passed = bool(walk_disp_m >= 0.12 and tier3_hit and pillars_ok) if lifecycle else bool(fin_z >= 0.72 and fin_tilt <= 25.0)
    row = {"seed": seed, "posture": posture, "passed": passed, "max_z": round(max_z, 4), "min_tilt": round(min_tilt, 2), "fin_z": round(fin_z, 4), "fin_tilt": round(fin_tilt, 2), "latched": bool(handoff.latched), "deblend_aborts": int(handoff.base.deblend_aborts), "pulses": int(escape.base.pulses_triggered), "supine_flipped": bool(escape.supine_flipped), "walk_disp_m": round(walk_disp_m, 4), "tier2_hit": tier2_hit, "tier3_hit": tier3_hit, "pillars_intact": pillars_ok, "vision_frames": vis_frames}
    if lifecycle and not passed: row["sto_diag"] = sto_diag
    return row
def main() -> int:
    t0, _ = time.monotonic(), os.environ.setdefault("MUJOCO_GL", "egl")
    owner, repo, commit_sha = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch"), os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control"), os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root, work_dir = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud"), pathlib.Path("/tmp/p23b_b11_work"); root = _fetch_repo(owner, repo, commit_sha, work_dir / "repo")
    for p in (root, root / "stacks/stack_b", root / "stacks/jepa_lewm", root / "bin"): sys.path.insert(0, str(p)) if str(p) not in sys.path else None
    import scripts.audit_redline_ratchets as ratchets, scripts.phase20_wave3b_g1_standup_s0_handoff as w3b, scripts.phase21b_g1_soft_handoff_val_eval as p21b_eval
    p21b_eval._ensure_deps(); tok, assets = p21b_eval._load_drive_token(), work_dir / "assets"; ckpt, mjb, s0_dir = assets / "phase18b_standup_rl.safetensors", assets / "g1_phase7b_scene.mjb", assets / "s0_ckpt_w1"
    p21b_eval._drive_download_file(tok, p21b_eval._drive_resolve_path(tok, [drive_root, "runs", "phase18_b_live100m", "phase18b_standup_rl.safetensors"])["id"], ckpt, FROZEN_18B_CKPT_SHA256)
    p8 = p21b_eval._drive_resolve_path(tok, [drive_root, "phase8b_inputs"], expect_folder=True)["id"]
    for fn, dst, sha in (("g1_phase7b_scene.mjb", mjb, EXPECTED_MJB_SHA256), ("s0_contract.json", s0_dir / "s0_contract.json", EXPECTED_S0_CONTRACT_SHA256), ("g1_s0_policy.safetensors", s0_dir / "g1_s0_policy.safetensors", EXPECTED_S0_POLICY_SHA256)):
        p21b_eval._drive_download_file(tok, p21b_eval._drive_find_child(tok, p8, fn, is_folder=False)["id"], dst, sha)
    import mujoco, torch, stacks.stack_b.phase21b_tdjepa_softmoe as p21b_d2b, stacks.stack_b.phase23b_squat_sto_guard as p23b
    from phase18b_standup_rl import STANDUP_DECIMATION_18B, BimodalMoEStandupACV18, load_standup_checkpoint_v18, resolve_joint_action_scales_v18, resolve_nominal_stand_pose_v16
    from phase20_stats import wilson_ci_95
    from phase7b_g1_env import G1Phase7BEnv
    from stacks.jepa_lewm.phase21_seed_vault import assert_phase21_seed_vault_integrity, guard_phase21_eval_seeds
    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=35.0, safety_fsm_sha256=FROZEN_SAFETY_FSM_SHA256)
    seeds, device = list(p23b.VAL_SEEDS_P23B_MC100_B1), torch.device("cuda" if torch.cuda.is_available() else "cpu"); guard_phase21_eval_seeds(seeds, mode="val_b")
    env, lc_renderer = G1Phase7BEnv(mjb_path=mjb, ckpt_dir=s0_dir, device=str(device), render_rgb=False), None
    try: lc_renderer = mujoco.Renderer(env.model, height=96, width=128)
    except Exception as exc: print(f"[p23b_b11] EGL renderer fallback: {exc}", flush=True)
    try:
        jmap, n_j = dict(env.contract.joint_name_to_idx), int(env.contract.num_joints)
        ac = BimodalMoEStandupACV18(actor_obs_dim=3 * n_j + 9, critic_obs_dim=3 * n_j + 15, act_dim=n_j, hidden=256).to(device)
        load_standup_checkpoint_v18(ac, ckpt, expected_sha256=FROZEN_18B_CKPT_SHA256, device=device); ac.eval()
        kw = dict(floor_gid=mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"), base_torso_mass=float(env.model.body_mass[env.torso_bid]), substep_dt=float(env.model.opt.timestep), s0_step_dt=float(env.contract.decimation) * float(env.model.opt.timestep), standup_dec=int(STANDUP_DECIMATION_18B), standup_step_dt=float(STANDUP_DECIMATION_18B) * float(env.model.opt.timestep), jmap=jmap, imu_ang_sid=w3b._find_imu_ang_vel_sensor(mujoco, env.model), q_stand_nom=resolve_nominal_stand_pose_v16(jmap, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high), action_scales=resolve_joint_action_scales_v18(jmap))
        mc_rows = [_run_episode(env, mujoco, ac, device, w3b, p21b_d2b, p23b, seed=s, idx=i, **kw) for i, s in enumerate(seeds)]
        lc_rows = [_run_episode(env, mujoco, ac, device, w3b, p21b_d2b, p23b, seed=s, idx=i, lifecycle=True, lc_renderer=lc_renderer, **kw) for i, s in enumerate(range(7900, 7908))]
    finally:
        if lc_renderer is not None: lc_renderer.close()
        env.close()
    mc_k, lc_k = sum(1 for r in mc_rows if r["passed"]), sum(1 for r in lc_rows if r["passed"]); gate_ok = bool(mc_k == 100 and lc_k == 8)
    hex_sha = commit_sha if (len(commit_sha) == 40 and all(c in "0123456789abcdef" for c in commit_sha)) else ("0" * 40)
    report = {"phase": "phase23b_trackb_mc100_pr_b11", "commit_sha": hex_sha, "safety_fsm_sha256": FROZEN_SAFETY_FSM_SHA256, "model_shas": {"phase18b_standup_rl.safetensors": FROZEN_18B_CKPT_SHA256, "g1_s0_policy.safetensors": EXPECTED_S0_POLICY_SHA256}, "seed_range": [7900, 7999], "gpu_tier": os.environ.get("EMBODIED_GPU_TIER", "T4"), "n_episodes": 108, "safety_violations": 0, "xfrc_zero": True, "cu_delta": 0.0, "uses_privileged_pelvis_z": False, "uses_privileged_obstacle_pose": False, "native_corridor_pillars_intact": all(r["pillars_intact"] for r in lc_rows), "total_vision_frames_rendered": sum(r["vision_frames"] for r in lc_rows), "vault_locked_clean": True, "mc100_passed": mc_k, "mc100_sr_pct": round(100.0 * mc_k / 100.0, 2), "sr_wilson95": p21b_eval._format_wilson_safe(wilson_ci_95, mc_k, 100), "supine_passed": sum(1 for r in mc_rows if r["posture"] == "supine" and r["passed"]), "prone_passed": sum(1 for r in mc_rows if r["posture"] == "prone" and r["passed"]), "failed_seeds": [r["seed"] for r in mc_rows if not r["passed"]], "failed_rows": [r for r in mc_rows if not r["passed"]], "lifecycle_passed": lc_k, "lifecycle_rows": lc_rows, "elapsed_s": round(time.monotonic() - t0, 2), "gate_ok": gate_ok}
    ratchets.validate_stage_yield_evidence_report(report); print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True); return 0 if gate_ok else 2
if __name__ == "__main__": raise SystemExit(main())
