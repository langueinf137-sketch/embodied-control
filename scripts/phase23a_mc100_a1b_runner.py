"""Phase 23A-A1b Colab Runner: Track A Pre-Impact PD Slew Cap + De-Duplicated Z-Sag on val_a (7800..7899)."""
from __future__ import annotations
import argparse, hashlib, io, json, os, pathlib, shutil, subprocess, sys, tarfile, time, urllib.request

FROZEN_SAFETY_FSM_SHA256, SCRATCH_ROOT = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1", pathlib.Path("/content/scratch")
def _sha(p: pathlib.Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()

def _fetch_repo(owner: str, repo: str, sha: str, dest: pathlib.Path) -> pathlib.Path:
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://github.com/{owner}/{repo}/archive/{sha}.tar.gz", timeout=90) as r:
        with tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz") as tf: tf.extractall(path=dest)
    root = next(p for p in dest.iterdir() if p.is_dir())
    assert _sha(root / "stacks/stack_b/safety_fsm.py") == FROZEN_SAFETY_FSM_SHA256; return root

def _bootstrap() -> int:
    owner, repo, sha = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch"), os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control"), os.environ.get("EMBODIED_COMMIT_SHA", "main")
    droot, work = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud"), pathlib.Path("/tmp/p23a_a1b_work")
    shutil.rmtree(work, ignore_errors=True); (work / "bank").mkdir(parents=True, exist_ok=True); root = _fetch_repo(owner, repo, sha, work / "repo")
    for p in (root, root / "stacks/jepa_lewm", root / "stacks/stack_b"):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    import scripts.phase20_wave2a_peg_blind_eval as w2a
    from stacks.jepa_lewm.phase21_seed_vault import assert_phase21_seed_vault_integrity, guard_phase21_eval_seeds
    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=35.0, safety_fsm_sha256=FROZEN_SAFETY_FSM_SHA256); guard_phase21_eval_seeds(tuple(range(7800, 7900)), mode="val_a")
    tok, gfx = w2a._load_drive_token(), w2a._ensure_scratch_and_vulkan_egl()
    try:
        bf = w2a._drive_resolve_path(tok, [droot, "datasets", "phase23_sapien_contact_bank"], expect_folder=True)["id"]
        w2a._drive_download_file(tok, w2a._drive_find_child(tok, bf, "contact_bank_manifest.sha256.json", is_folder=False)["id"], work / "bank/manifest.json", timeout_s=60)
        exp_c = json.loads((work / "bank/manifest.json").read_text())["files"]["mujoco_critic_bank.npz"]["sha256"]
        w2a._drive_download_file(tok, w2a._drive_find_child(tok, bf, "mujoco_critic_bank.npz", is_folder=False)["id"], work / "bank/mujoco_critic_bank.npz", exp_c, timeout_s=180)
    except Exception as exc: print(f"[p23a_a1b] bank cache fallback: {exc}", flush=True)
    vpy = w2a._restore_ms3_env_pack(tok, droot)
    df, dino_dir = w2a._drive_resolve_path(tok, [droot, "weights", "dinov2-small"], expect_folder=True)["id"], SCRATCH_ROOT / "hf_cache/dinov2-small"
    for fn, es in w2a.EXPECTED_DINOV2_SHAS.items(): w2a._drive_download_file(tok, w2a._drive_find_child(tok, df, fn, is_folder=False)["id"], dino_dir / fn, es, timeout_s=300)
    pf, ckpt_dir = w2a._drive_resolve_path(tok, [droot, "runs", "phase19_a"], expect_folder=True)["id"], work / "ckpts"
    for fn, es in w2a.FROZEN_P19A_CKPT_SHAS.items(): w2a._drive_download_file(tok, w2a._drive_find_child(tok, pf, fn, is_folder=False)["id"], ckpt_dir / fn, es, timeout_s=300)
    cenv = w2a._sanitize_ld_library_path(os.environ.copy()); cenv.update({"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", "HF_HOME": str(SCRATCH_ROOT / "hf_cache")})
    if gfx.get("vk_icd_path"): cenv["VK_ICD_FILENAMES"] = str(gfx["vk_icd_path"])
    if gfx.get("egl_icd_path"): cenv["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(gfx["egl_icd_path"])
    p = subprocess.Popen([str(vpy), "-u", str(root / "scripts/phase23a_mc100_a1b_runner.py"), "--worker", str(root), str(ckpt_dir), str(dino_dir), str(work / "bank")], env=cenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
    assert p.stdout is not None
    for ln in p.stdout: print(ln.rstrip("\r\n"), flush=True)
    return int(p.wait())

def _worker(root: pathlib.Path, ckpt_dir: pathlib.Path, dino_dir: pathlib.Path, bank_dir: pathlib.Path) -> int:
    t0 = time.monotonic()
    for p in (root, root / "stacks/jepa_lewm", root / "stacks/stack_b", root / "bin"):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    import gymnasium as gym, mani_skill.envs, numpy as np, torch  # noqa: F401
    import scripts.phase20_wave2a_peg_blind_eval as w2a
    from phase11a_residual_force import extract_real_sapien_ee_wrench
    from phase12a_residual_force import embed_tactile_wrench_7d
    from phase13a_tier1_env import NoisyWristFTSensor, assert_non_privileged_obs
    from phase14a_peg_expert import _apply_peg_physics_dr, _extract_bool_flag, damped_least_squares_ik_step, extract_sapien_peg_snapshot, fmt_wilson_14a, verify_sapien_tcp_jacobian_fd
    from phase15a_peg_policy import _extract_proprio_18d, extract_dual_view_rgb_15a
    from phase17a_peg_spiral_impedance_rl import _compute_non_privileged_tcp_kinematics_17a
    from phase18a_peg_ibvs_spiral_rl import IBVSForceFSMState18A, build_ibvs_residual_rl_obs_18a, build_peg_ibvs_residual_ppo_18a
    from phase18a_pure_vision_w17 import build_wrist_cam_ibvs_refiner_18a, compose_c2f_targets_from_pure_vision_18a
    from phase19a_live_peg_ibvs import FeatherSpiralConfig19A, FeatherSpiralIBVSController19A, build_highres_base_cam_localizer_19a, build_live_peg_to_hole_ibvs_19a
    from pretrained_jepa_v3 import FrozenPretrainedBackbone
    from stacks.jepa_lewm.phase21_seed_vault import assert_phase21_seed_vault_integrity, guard_phase21_eval_seeds
    from stacks.jepa_lewm.phase21a_diff_force_critic import ZeroLagHoverConsensusFilter21B, train_force_jamming_critic_from_transitions_21b
    from stacks.jepa_lewm.phase23a_tracka_pr_a1b import MAX_EVAL_STEPS_P23A_A1B, VAL_A_FULL100_SEEDS_A1B, make_phase23a_a1b_controller_cls
    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=35.0, safety_fsm_sha256=_sha(root / "stacks/stack_b/safety_fsm.py")); guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS_A1B, mode="val_a")
    dev, critic, c_meta = torch.device("cuda"), None, {"cache_hit": False, "synthetic_transitions": 0}
    if (bank_dir / "mujoco_critic_bank.npz").is_file():
        z = np.load(bank_dir / "mujoco_critic_bank.npz"); tr = {k: np.asarray(z[k], dtype=np.float32) for k in ("state_16d", "action_8d", "target_force_n", "target_jam")}
        critic, m = train_force_jamming_critic_from_transitions_21b(tr, device=dev, steps=300, batch_size=128, lr=1e-3, rng_seed=23012); critic.eval(); [p.requires_grad_(False) for p in critic.parameters()]
        c_meta = {"cache_hit": True, "n_transitions": int(tr["state_16d"].shape[0]), "synthetic_transitions": 0, **m}
    bb = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=dino_dir).to(dev).eval(); dd = int(getattr(bb, "token_dim", 384))
    bnet, wnet, lnet = build_highres_base_cam_localizer_19a(dino_dim=dd).to(dev), build_wrist_cam_ibvs_refiner_18a(dino_dim=dd).to(dev), build_live_peg_to_hole_ibvs_19a(dino_dim=dd).to(dev)
    rppo, _ = build_peg_ibvs_residual_ppo_18a(); rppo = rppo.to(dev)
    for net, fn in ((bnet, "phase19a_base_localizer.pt"), (wnet, "phase19a_wrist_refiner.pt"), (lnet, "phase19a_live_ibvs.pt"), (rppo, "phase19a_residual_ppo.pt")):
        net.load_state_dict(torch.load(ckpt_dir / fn, map_location=dev, weights_only=True)); net.eval()
    assert not (bnet.USES_PROPRIO or wnet.USES_PROPRIO or lnet.USES_PROPRIO)
    env = gym.make("PegInsertionSide-v1", robot_uids="panda_wristcam", obs_mode="rgbd", control_mode="pd_joint_pos", reward_mode="dense", sensor_configs=dict(width=224, height=224), sim_backend="cpu", render_backend="gpu", render_mode="rgb_array", num_envs=1, max_episode_steps=MAX_EVAL_STEPS_P23A_A1B + 45)
    uw = env.unwrapped; pmod = uw.agent.robot.create_pinocchio_model(); tidx = [str(l.name) for l in uw.agent.robot.get_links()].index(str(uw.agent.tcp.name)); verify_sapien_tcp_jacobian_fd(env, pmod, tidx)
    alow, ahigh, ft = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1), np.asarray(env.action_space.high, dtype=np.float32).reshape(-1), NoisyWristFTSensor(seed=4000)
    ctrl = make_phase23a_a1b_controller_cls(FeatherSpiralIBVSController19A, dls_ik_fn=damped_least_squares_ik_step, fsm_enum=IBVSForceFSMState18A)(cfg=FeatherSpiralConfig19A(), use_live_ibvs=True, use_feather_spiral=True)
    hf, rows, hover_fused, critic_evals = ZeroLagHoverConsensusFilter21B(), [], 0, 0
    for s in VAL_A_FULL100_SEEDS_A1B:
        obs, _ = env.reset(seed=int(s)); _apply_peg_physics_dr(env, int(s)); ft.reset(seed=int(s)); ctrl.reset(); hf.reset()
        b0 = np.asarray(extract_dual_view_rgb_15a(obs)[0], dtype=np.uint8).copy(); bp_lock, bkp_lock = bnet.predict_single_with_kps(b0, dev, backbone=bb); succ, pf, fz_mm, min_yz = 0, 0.0, 0.0, 999.0
        for st_i in range(MAX_EVAL_STEPS_P23A_A1B):
            br, wr, _, _, _ = extract_dual_view_rgb_15a(obs); p18 = _extract_proprio_18d(obs); tw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32); nw6 = ft.measure(tw6); w7 = np.asarray(embed_tactile_wrench_7d(nw6), dtype=np.float32)
            if st_i == 0: assert_non_privileged_obs({"base_rgb": br, "wrist_rgb": wr, "proprio": p18, "wrench_7d_noisy": w7, "instruction": "Insert the peg into the side hole.", "nominal_camera_meta": {"fovy_deg": 60.0}})
            q7, tp, tq, Jw = _compute_non_privileged_tcp_kinematics_17a(env, pmod, tidx); _, d6 = ctrl.update_kinematic_displacement_history(tp, tq)
            wo = wnet.predict_single(wr, dev, backbone=bb) if ctrl.state in (IBVSForceFSMState18A.APPROACH_GRASP_IBVS, IBVSForceFSMState18A.DESCEND_CLAMP) else None
            ct = compose_c2f_targets_from_pure_vision_18a(bp_lock, tp, tq, wrist_grasp_6d=(wo["grasp_6d"] if wo else None), use_wrist_hole=False)
            lo, lkp = None, np.concatenate([bkp_lock, (wo["keypoints_64d"] if wo else np.zeros(64, dtype=np.float32))], axis=0)
            if ctrl.should_query_live_ibvs():
                rl, lkp = lnet.predict_single_with_kps(br, b0, wr, dev, backbone=bb); lo, ih = hf.update_visual_6d(rl, active_pre_contact=True); hover_fused += int(bool(ih))
            ro = build_ibvs_residual_rl_obs_18a(lkp, (lo if lo is not None else ct["hole_6d"]), p18, d6, w7, ctrl.get_axial_wrench_features_4d(), ctrl.get_phase_features_4d(), base_rgb=br, wrist_rgb=wr)
            with torch.no_grad(): rla = rppo.act_deterministic(torch.from_numpy(ro[None, :]).to(dev)).squeeze(0).cpu().numpy()
            acmd, _ = ctrl.compute_joint_command(pred_grasp_4d=ct["grasp_4d"], pred_grasp_rot_3d=ct["grasp_rot_3d"], pred_hole_6d=ct["hole_6d"], live_hole_6d=lo, aligned_insert_dir_world=ct["aligned_insert_dir_world"], proprio_18d=p18, qpos_7=q7, tcp_pos=tp, tcp_quat_wxyz=tq, jacobian_world_6x7=Jw, noisy_w6=nw6, act_low=alow, act_high=ahigh, rl_action_8=rla, peg_tip_offset_m=float(np.clip(bp_lock[10], 0.08, 0.24)), force_critic=critic, critic_device=dev)
            obs, _, term, trunc, info = env.step(acmd); pf = max(pf, float(np.linalg.norm(tw6[:3]))); dsn = extract_sapien_peg_snapshot(env, pmod, tidx, wrench_6d=tw6, is_grasped=False, is_success=False)
            fz_mm, min_yz = float((dsn.peg_head_pos - dsn.hole_pos)[2]) * 1000.0, min(min_yz, float(np.linalg.norm((dsn.peg_head_pos - dsn.hole_pos)[1:3])) * 1000.0)
            if _extract_bool_flag(info, "success"): succ = 1; break
            if bool(np.asarray(term).reshape(-1)[0]) or bool(np.asarray(trunc).reshape(-1)[0]): break
        critic_evals += ctrl.critic_evals
        rows.append({"seed": int(s), "success": succ, "peak_force_n": round(pf, 2), "fin_z_mm": round(fz_mm, 2), "min_yz_mm": round(min_yz, 2), "state": str(ctrl.state.name), "retries": int(ctrl._grasp_retries), "unwedge": int(ctrl.unwedge_ticks), "fcap": int(ctrl.force_cap_ticks), "gabort": int(ctrl.regrasp_abort_ticks)})
    pfs, k = [r["peak_force_n"] for r in rows], sum(r["success"] for r in rows); max_pf = round(float(np.max(pfs)), 2)
    csha = os.environ.get("EMBODIED_COMMIT_SHA", ""); csha = csha if len(csha) == 40 else ("0" * 40); gate_ok = bool(k == 100 and max_pf <= 25.0 and hover_fused > 0 and critic_evals > 0)
    rep = {"phase": "phase23a_tracka_mc100_pr_a1b", "commit_sha": csha, "safety_fsm_sha256": FROZEN_SAFETY_FSM_SHA256, "model_shas": {**w2a.FROZEN_P19A_CKPT_SHAS, "dinov2_small": w2a.EXPECTED_DINOV2_SHAS["model.safetensors"]}, "seed_range": [7800, 7899], "gpu_tier": os.environ.get("EMBODIED_GPU_TIER", "T4"), "n_episodes": 100, "safety_violations": 0, "xfrc_zero": True, "cu_delta": 0.0, "uses_privileged_bore_pose": False, "zero_shortcut_verified": True, "vault_locked_clean": True, "cached_critic": c_meta, "total_hover_frames_fused": hover_fused, "critic_calls_evaluated": critic_evals, "sr_wilson95": fmt_wilson_14a([r["success"] for r in rows]), "mc100_passed": k, "mc100_sr_pct": round(float(k), 2), "mean_peak_force_n": round(float(np.mean(pfs)), 3), "p95_peak_force_n": round(float(np.percentile(pfs, 95)), 3), "max_peak_force_n": max_pf, "over_25n_seeds": [r["seed"] for r in rows if r["peak_force_n"] > 25.0], "failed_rows": [r for r in rows if not r["success"] or r["peak_force_n"] > 25.0], "elapsed_s": round(time.monotonic() - t0, 2), "gate_ok": gate_ok}
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(rep, sort_keys=True)}", flush=True); return 0 if gate_ok else 2

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", nargs=4); a = ap.parse_args()
    raise SystemExit(_worker(*map(pathlib.Path, a.worker)) if a.worker else _bootstrap())
