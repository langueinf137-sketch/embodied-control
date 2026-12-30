#!/usr/bin/env python3
"""Phase 23A-v2 Track A 100% Monte Carlo Convergence Evaluation (`val_a 7800..7899`).

Reuses the SHA-256-verified Dual-Engine Contact Bank persisted in Google Drive
(`Embodied_AI_Cloud/datasets/phase23_sapien_contact_bank`, zero re-harvesting!) to train a
lightweight `DifferentiableForceJammingCritic21B`, then runs strictly zero-privileged SAPIEN
`PegInsertionSide-v1` evaluation across:
  1. `Active24 (7800..7823)` paired Arm C vs Arm D
  2. `Holdout24 (7824..7847)` paired Arm C vs Arm D
  3. `ValA_Tail52 (7848..7899)` Arm D -> completing full `N=100` (`7800..7899`) Monte Carlo check.

Zero edits to frozen `stacks/stack_b/safety_fsm.py`. Zero privileged bore pose. Zero touch on
`8000..9023` (sealed calibration) or `10000..10199` (single-shot blind vault).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
PRE_UNASSIGN_DRAIN_S: float = 35.0
SCRATCH_ROOT = pathlib.Path("/content/scratch")
CONTACT_BANK_SUBDIR_PARTS: tuple[str, ...] = ("datasets", "phase23_sapien_contact_bank")
DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_repo_commit(owner: str, repo: str, sha: str, dest: pathlib.Path) -> pathlib.Path:
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{owner}/{repo}/archive/{sha}.tar.gz"
    with urllib.request.urlopen(url, timeout=90) as resp:
        raw = resp.read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(path=dest)
    roots = [p for p in dest.iterdir() if p.is_dir()]
    if not roots:
        raise RuntimeError(f"Empty archive from {url}")
    repo_root = roots[0]
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    if fsm_sha != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(f"safety_fsm.py SHA mismatch: {fsm_sha} != {FROZEN_SAFETY_FSM_SHA256}")
    return repo_root


def _drive_find_optional(
    w2a_mod: Any, token: str, parent_id: str, name: str, *, is_folder: bool | None = None
) -> dict[str, Any] | None:
    esc = name.replace("\\", "\\\\").replace("'", "\\'")
    clauses = [f"name = '{esc}'", f"'{parent_id}' in parents", "trashed = false"]
    if is_folder is True:
        clauses.append(f"mimeType = '{FOLDER_MIME}'")
    elif is_folder is False:
        clauses.append(f"mimeType != '{FOLDER_MIME}'")
    qs = urllib.parse.urlencode({"q": " and ".join(clauses), "fields": "files(id,name,mimeType,size)", "pageSize": 5})
    data = w2a_mod._drive_get_json(token, f"{DRIVE_API_V3}/files?{qs}")
    files = data.get("files", [])
    return files[0] if files else None


def _try_download_cached_critic_bank(
    w2a_mod: Any,
    token: str,
    drive_root: str,
    bank_dir: pathlib.Path,
) -> dict[str, Any] | None:
    try:
        folder = w2a_mod._drive_resolve_path(token, [drive_root, *CONTACT_BANK_SUBDIR_PARTS], expect_folder=True)
        man_item = _drive_find_optional(w2a_mod, token, str(folder["id"]), "contact_bank_manifest.sha256.json", is_folder=False)
        if man_item is None:
            return None
        man_local = bank_dir / "contact_bank_manifest.sha256.json"
        w2a_mod._drive_download_file(token, str(man_item["id"]), man_local, timeout_s=60)
        manifest = json.loads(man_local.read_text(encoding="utf-8"))
        finfo = manifest.get("files", {}).get("mujoco_critic_bank.npz")
        if not isinstance(finfo, dict) or not finfo.get("sha256"):
            return None
        c_item = _drive_find_optional(w2a_mod, token, str(folder["id"]), "mujoco_critic_bank.npz", is_folder=False)
        if c_item is None:
            return None
        w2a_mod._drive_download_file(
            token, str(c_item["id"]), bank_dir / "mujoco_critic_bank.npz", str(finfo["sha256"]), timeout_s=180
        )
        manifest["drive_cache_hit"] = True
        return manifest
    except Exception as exc:
        print(f"[p23a_v2:cache] Contact bank cache miss: {exc}", flush=True)
        return None


def _bootstrap_parent() -> int:
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase23a_v2_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    bank_dir = work_dir / "contact_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)

    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    for p_extra in (repo_root, repo_root / "stacks" / "jepa_lewm", repo_root / "stacks" / "stack_b"):
        if str(p_extra) not in sys.path:
            sys.path.insert(0, str(p_extra))

    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402
    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )
    from stacks.jepa_lewm.phase23a_tracka_100pct_controller import VAL_A_FULL100_SEEDS  # noqa: E402

    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS, mode="val_a")

    token = w2a._load_drive_token()
    gfx = w2a._ensure_scratch_and_vulkan_egl()
    cached_man = _try_download_cached_critic_bank(w2a, token, drive_root, bank_dir)
    if cached_man is not None:
        (work_dir / "cached_bank_manifest.json").write_text(json.dumps(cached_man, indent=2), encoding="utf-8")
        print("[p23a_v2:cache] Loaded cached Drive mujoco_critic_bank.npz (0s re-harvesting!)", flush=True)

    venv_py = w2a._restore_ms3_env_pack(token, drive_root)

    dino_folder = w2a._drive_resolve_path(token, [drive_root, "weights", "dinov2-small"], expect_folder=True)
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    dino_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in w2a.EXPECTED_DINOV2_SHAS.items():
        item = w2a._drive_find_child(token, dino_folder["id"], fname, is_folder=False)
        w2a._drive_download_file(token, item["id"], dino_dir / fname, exp_sha, timeout_s=300)

    p19a_folder = w2a._drive_resolve_path(token, [drive_root, "runs", "phase19_a"], expect_folder=True)
    ckpt_dir = work_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in w2a.FROZEN_P19A_CKPT_SHAS.items():
        item = w2a._drive_find_child(token, p19a_folder["id"], fname, is_folder=False)
        w2a._drive_download_file(token, item["id"], ckpt_dir / fname, exp_sha, timeout_s=300)

    child_env = w2a._sanitize_ld_library_path(os.environ.copy())
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
    if gfx.get("vk_icd_path"):
        child_env["VK_ICD_FILENAMES"] = str(gfx["vk_icd_path"])
    if gfx.get("egl_icd_path"):
        child_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(gfx["egl_icd_path"])

    worker_script = repo_root / "scripts" / "phase23a_tracka_100pct_mc_eval.py"
    proc = subprocess.Popen(
        [
            str(venv_py),
            "-u",
            str(worker_script),
            "--in-ms3-venv",
            "--repo-root",
            str(repo_root),
            "--ckpt-dir",
            str(ckpt_dir),
            "--dinov2-dir",
            str(dino_dir),
            "--bank-dir",
            str(bank_dir),
            "--work-dir",
            str(work_dir),
        ],
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip("\r\n"), flush=True)
    return int(proc.wait())


def _run_in_ms3_venv(
    repo_root: pathlib.Path,
    ckpt_dir: pathlib.Path,
    dinov2_dir: pathlib.Path,
    bank_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> int:
    t0 = time.monotonic()
    for p in (repo_root, repo_root / "stacks" / "jepa_lewm", repo_root / "stacks" / "stack_b", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import gymnasium as gym  # type: ignore[import-not-found]
    import mani_skill.envs  # type: ignore[import-not-found]  # noqa: F401
    import torch

    from phase11a_residual_force import extract_real_sapien_ee_wrench
    from phase12a_residual_force import embed_tactile_wrench_7d
    from phase13a_tier1_env import NoisyWristFTSensor, assert_non_privileged_obs
    from phase14a_peg_expert import (
        _apply_peg_physics_dr,
        _extract_bool_flag,
        damped_least_squares_ik_step,
        extract_sapien_peg_snapshot,
        quat_wxyz_to_rotmat,
        verify_sapien_tcp_jacobian_fd,
    )
    from phase15a_peg_policy import _extract_proprio_18d, extract_dual_view_rgb_15a
    from phase16a_peg_residual_rl import exact_mcnemar_16a, exact_wilcoxon_16a
    from phase17a_peg_spiral_impedance_rl import _compute_non_privileged_tcp_kinematics_17a
    from phase18a_peg_ibvs_spiral_rl import (
        IBVSForceFSMState18A,
        build_ibvs_residual_rl_obs_18a,
        build_peg_ibvs_residual_ppo_18a,
    )
    from phase18a_pure_vision_w17 import (
        build_wrist_cam_ibvs_refiner_18a,
        compose_c2f_targets_from_pure_vision_18a,
    )
    from phase19a_live_peg_ibvs import (
        FeatherSpiralConfig19A,
        FeatherSpiralIBVSController19A,
        build_highres_base_cam_localizer_19a,
        build_live_peg_to_hole_ibvs_19a,
        compute_train_only_live_peg_to_hole_target_19a,
    )
    from pretrained_jepa_v3 import FrozenPretrainedBackbone
    from stacks.jepa_lewm.phase21_seed_vault import (
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )
    from stacks.jepa_lewm.phase21a_diff_force_critic import (
        ZeroLagHoverConsensusFilter21B,
        train_force_jamming_critic_from_transitions_21b,
    )
    from stacks.jepa_lewm.phase23a_tracka_100pct_controller import (
        MAX_EVAL_STEPS_P23A_V2,
        VAL_A_ACTIVE24_SEEDS,
        VAL_A_FULL100_SEEDS,
        VAL_A_HOLDOUT24_SEEDS,
        VAL_A_TAIL52_SEEDS,
        Phase23A100PctConfig,
        make_phase23a_100pct_controller_cls,
        summarize_tracka_cohort_23a,
    )

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha
    )
    val100_guard = guard_phase21_eval_seeds(VAL_A_FULL100_SEEDS, mode="val_a")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable in emb-ms3-cu124 runtime.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    max_wall_s = int(float(os.environ.get("EMBODIED_MAX_WALL_S", "5400") or "5400"))

    force_critic = None
    critic_train_meta: dict[str, Any] = {"cache_hit": False}
    bank_npz = bank_dir / "mujoco_critic_bank.npz"
    if bank_npz.is_file():
        z = np.load(bank_npz)
        transitions = {
            "state_16d": np.asarray(z["state_16d"], dtype=np.float32),
            "action_8d": np.asarray(z["action_8d"], dtype=np.float32),
            "target_force_n": np.asarray(z["target_force_n"], dtype=np.float32),
            "target_jam": np.asarray(z["target_jam"], dtype=np.float32),
        }
        force_critic, c_meta = train_force_jamming_critic_from_transitions_21b(
            transitions, device=device, steps=300, batch_size=128, lr=1.0e-3, rng_seed=23001
        )
        force_critic.eval()
        for p in force_critic.parameters():
            p.requires_grad_(False)
        critic_train_meta = {"cache_hit": True, "n_transitions": int(transitions["state_16d"].shape[0]), **c_meta}
        print(f"[p23a_v2:critic] Trained cached-bank critic in {time.monotonic() - t0:.1f}s: {json.dumps(critic_train_meta)}", flush=True)

    backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=dinov2_dir).to(device).eval()
    dino_dim = int(getattr(backbone, "token_dim", 384))

    base_net = build_highres_base_cam_localizer_19a(dino_dim=dino_dim).to(device)
    base_net.load_state_dict(torch.load(ckpt_dir / "phase19a_base_localizer.pt", map_location=device, weights_only=True))
    base_net.eval()

    wrist_net = build_wrist_cam_ibvs_refiner_18a(dino_dim=dino_dim).to(device)
    wrist_net.load_state_dict(torch.load(ckpt_dir / "phase19a_wrist_refiner.pt", map_location=device, weights_only=True))
    wrist_net.eval()

    live_net = build_live_peg_to_hole_ibvs_19a(dino_dim=dino_dim).to(device)
    live_net.load_state_dict(torch.load(ckpt_dir / "phase19a_live_ibvs.pt", map_location=device, weights_only=True))
    live_net.eval()

    res_ppo, _ = build_peg_ibvs_residual_ppo_18a()
    res_ppo = res_ppo.to(device)
    res_ppo.load_state_dict(torch.load(ckpt_dir / "phase19a_residual_ppo.pt", map_location=device, weights_only=True))
    res_ppo.eval()

    zero_shortcut_ok = bool(
        getattr(base_net, "USES_PROPRIO", True) is False
        and getattr(wrist_net, "USES_PROPRIO", True) is False
        and getattr(live_net, "USES_PROPRIO", True) is False
    )
    if not zero_shortcut_ok:
        raise RuntimeError("Zero-shortcut USES_PROPRIO=False audit failed!")

    env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        reward_mode="dense",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend="gpu",
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=MAX_EVAL_STEPS_P23A_V2 + 45,
    )
    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    tcp_idx = [str(l.name) for l in robot.get_links()].index(str(uw.agent.tcp.name))
    jac_fd = verify_sapien_tcp_jacobian_fd(env, pmodel, tcp_idx)
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    ft = NoisyWristFTSensor(seed=4000)

    cfg23 = Phase23A100PctConfig()
    CtrlCls = make_phase23a_100pct_controller_cls(
        FeatherSpiralIBVSController19A,
        dls_ik_fn=damped_least_squares_ik_step,
        fsm_enum=IBVSForceFSMState18A,
        cfg_23a=cfg23,
    )

    def _eval_arm(arm_name: str, seeds: tuple[int, ...], *, use_rl_and_critic: bool) -> dict[str, Any]:
        ctrl = CtrlCls(
            cfg=FeatherSpiralConfig19A(),
            use_live_ibvs=True,
            use_feather_spiral=True,
            enable_force_critic=use_rl_and_critic,
        )
        hover_filt = ZeroLagHoverConsensusFilter21B()
        per_seed: list[dict[str, Any]] = []
        for idx_s, s in enumerate(seeds):
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env, int(s))
            ft.reset(seed=int(s))
            ctrl.reset()
            hover_filt.reset()
            b0, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            b0_lock = np.asarray(b0, dtype=np.uint8).copy()
            bp_lock, bkp_lock = base_net.predict_single_with_kps(b0_lock, device, backbone=backbone)

            succ, pf, fin_z_mm, fin_ax_mm, min_yz_mm, steps_used = 0, 0.0, 0.0, 0.0, 9999.0, 0
            fin_pitch_deg, fin_roll_deg = 0.0, 0.0
            for st_i in range(int(MAX_EVAL_STEPS_P23A_V2)):
                steps_used = st_i + 1
                br, wr, _, _, _ = extract_dual_view_rgb_15a(obs)
                p18 = _extract_proprio_18d(obs)
                tw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                nw6 = ft.measure(tw6)
                w7 = np.asarray(embed_tactile_wrench_7d(nw6), dtype=np.float32)
                if st_i == 0:
                    assert_non_privileged_obs(
                        {
                            "base_rgb": br,
                            "wrist_rgb": wr,
                            "proprio": p18,
                            "wrench_7d_noisy": w7,
                            "instruction": "Insert the peg into the side hole.",
                            "nominal_camera_meta": {"fovy_deg": 60.0},
                        }
                    )
                q7_c, tp, tq, Jw = _compute_non_privileged_tcp_kinematics_17a(env, pmodel, tcp_idx)
                _, disp6 = ctrl.update_kinematic_displacement_history(tp, tq)
                wg_o, wk_64 = None, np.zeros(64, dtype=np.float32)
                if ctrl.state in (IBVSForceFSMState18A.APPROACH_GRASP_IBVS, IBVSForceFSMState18A.DESCEND_CLAMP):
                    wo = wrist_net.predict_single(wr, device, backbone=backbone)
                    wg_o, wk_64 = wo["grasp_6d"], wo["keypoints_64d"]
                ct = compose_c2f_targets_from_pure_vision_18a(bp_lock, tp, tq, wrist_grasp_6d=wg_o, use_wrist_hole=False)
                live_o, live_kp = None, np.concatenate([bkp_lock, wk_64], axis=0)
                if ctrl.should_query_live_ibvs():
                    raw_live, live_kp = live_net.predict_single_with_kps(br, b0_lock, wr, device, backbone=backbone)
                    live_o, _ = hover_filt.update_visual_6d(raw_live, active_pre_contact=True)
                rl_a = None
                if use_rl_and_critic:
                    ro = build_ibvs_residual_rl_obs_18a(
                        live_kp,
                        (live_o if live_o is not None else ct["hole_6d"]),
                        p18,
                        disp6,
                        w7,
                        ctrl.get_axial_wrench_features_4d(),
                        ctrl.get_phase_features_4d(),
                        base_rgb=br,
                        wrist_rgb=wr,
                    )
                    with torch.no_grad():
                        rl_a = res_ppo.act_deterministic(torch.from_numpy(ro[None, :]).to(device)).squeeze(0).cpu().numpy()

                act_cmd, _ = ctrl.compute_joint_command(
                    pred_grasp_4d=ct["grasp_4d"],
                    pred_grasp_rot_3d=ct["grasp_rot_3d"],
                    pred_hole_6d=ct["hole_6d"],
                    live_hole_6d=live_o,
                    aligned_insert_dir_world=ct["aligned_insert_dir_world"],
                    proprio_18d=p18,
                    qpos_7=q7_c,
                    tcp_pos=tp,
                    tcp_quat_wxyz=tq,
                    jacobian_world_6x7=Jw,
                    noisy_w6=nw6,
                    act_low=act_low,
                    act_high=act_high,
                    rl_action_8=rl_a,
                    peg_tip_offset_m=float(np.clip(bp_lock[10], 0.08, 0.24)),
                    force_critic=force_critic if use_rl_and_critic else None,
                    critic_device=device,
                )

                dsn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=tw6, is_grasped=False, is_success=False)
                d_hh = dsn.peg_head_pos - dsn.hole_pos
                fin_z_mm = float(d_hh[2]) * 1000.0
                Rh_d = quat_wxyz_to_rotmat(dsn.hole_quat_wxyz)
                ix_d = Rh_d[:, 0] / max(float(np.linalg.norm(Rh_d[:, 0])), 1e-9)
                if float(np.dot(ix_d, dsn.hole_pos - dsn.peg_pos)) < 0.0:
                    ix_d = -ix_d
                fin_ax_mm = float(np.dot(d_hh, ix_d)) * 1000.0
                min_yz_mm = min(min_yz_mm, float(np.linalg.norm(d_hh - float(np.dot(d_hh, ix_d)) * ix_d)) * 1000.0)

                obs, _, term, trunc, info = env.step(act_cmd)
                pf = max(pf, float(np.linalg.norm(tw6[:3])))
                if _extract_bool_flag(info, "success"):
                    drot_b = compute_train_only_live_peg_to_hole_target_19a(dsn, locked_insert_dir=ix_d)[3:6]
                    fin_roll_deg = math.degrees(float(np.dot(drot_b, ix_d)))
                    fin_pitch_deg = math.degrees(float(drot_b[1]))
                    succ = 1
                    break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break

            per_seed.append(
                {
                    "seed": int(s),
                    "success": int(succ),
                    "steps_used": int(steps_used),
                    "final_state": ctrl.state.value,
                    "peak_force_n": round(pf, 2),
                    "fin_ax_mm": round(fin_ax_mm, 2),
                    "fin_z_mm": round(fin_z_mm, 2),
                    "min_hole_yz_mm": round(min_yz_mm, 2),
                    "fin_pitch_deg": round(fin_pitch_deg, 2),
                    "fin_roll_deg": round(fin_roll_deg, 2),
                    "spiral": int(ctrl.fk_spiral_triggers_total),
                    "latch": int(ctrl.fk_drop_in_latches_total),
                    "grip_lock_steps": int(ctrl.grasp_latch.locked_steps),
                    "grasp_retries": int(ctrl.grasp_retries_total),
                    "false_latch_rec": int(ctrl.false_latch_recoveries),
                    "vis_recenter": int(ctrl.visual_recenters_total),
                    "unwedge_ticks": int(ctrl.bore_unwedge_ticks_total),
                    "unlatch_rec": int(ctrl.bore_unlatch_recoveries),
                }
            )
            if (idx_s + 1) % 8 == 0 or (idx_s + 1) == len(seeds):
                k_so_far = sum(r["success"] for r in per_seed)
                print(
                    f"[p23a_v2:{arm_name}] {idx_s + 1}/{len(seeds)} SR={k_so_far}/{idx_s + 1} "
                    f"({100.0 * k_so_far / (idx_s + 1):.1f}%) elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        return summarize_tracka_cohort_23a(per_seed)

    active24_c = _eval_arm("active24_arm_c", VAL_A_ACTIVE24_SEEDS, use_rl_and_critic=False)
    active24_d = _eval_arm("active24_arm_d", VAL_A_ACTIVE24_SEEDS, use_rl_and_critic=True)
    holdout24_c = _eval_arm("holdout24_arm_c", VAL_A_HOLDOUT24_SEEDS, use_rl_and_critic=False)
    holdout24_d = _eval_arm("holdout24_arm_d", VAL_A_HOLDOUT24_SEEDS, use_rl_and_critic=True)

    tail52_d: dict[str, Any] | None = None
    if (time.monotonic() - t0) < (max_wall_s - 420):
        tail52_d = _eval_arm("tail52_arm_d", VAL_A_TAIL52_SEEDS, use_rl_and_critic=True)

    env.close()

    all_d_rows = (
        list(active24_d["per_seed_diagnostics"])
        + list(holdout24_d["per_seed_diagnostics"])
        + (list(tail52_d["per_seed_diagnostics"]) if tail52_d is not None else [])
    )
    full_val_a_d = summarize_tracka_cohort_23a(all_d_rows)

    all_c_48 = list(active24_c["per_seed_diagnostics"]) + list(holdout24_c["per_seed_diagnostics"])
    all_d_48 = list(active24_d["per_seed_diagnostics"]) + list(holdout24_d["per_seed_diagnostics"])
    paired_mcnemar_48 = exact_mcnemar_16a(
        [int(r["success"]) for r in all_d_48],
        [int(r["success"]) for r in all_c_48],
    )
    paired_wilcoxon_pf_48 = exact_wilcoxon_16a(
        [float(r["peak_force_n"]) for r in all_d_48],
        [float(r["peak_force_n"]) for r in all_c_48],
    )

    mc100_complete = bool(len(all_d_rows) == 100)
    mc100_sr_pct = float(full_val_a_d["sr_wilson95"]["pct"])
    gate_ok = bool(
        mc100_complete
        and mc100_sr_pct >= 100.0
        and float(full_val_a_d["max_peak_force_n"]) <= 25.0
        and zero_shortcut_ok
        and vault_integrity["all_invariants_verified"]
    )

    report = {
        "phase": "phase23a_tracka_100pct_mc_eval_v2",
        "task": "PegInsertionSide-v1",
        "gpu_name": gpu_name,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "safety_fsm_sha256": fsm_sha,
        "zero_shortcut_verified": zero_shortcut_ok,
        "uses_privileged_bore_pose": False,
        "vault_integrity": vault_integrity,
        "val_a_seed_guard": val100_guard,
        "jacobian_fd_check": jac_fd,
        "cached_critic_training": critic_train_meta,
        "active24_arm_c": active24_c,
        "active24_arm_d": active24_d,
        "holdout24_arm_c": holdout24_c,
        "holdout24_arm_d": holdout24_d,
        "tail52_arm_d": tail52_d,
        "full_val_a_mc100_arm_d": full_val_a_d,
        "paired_48_mcnemar_d_vs_c": paired_mcnemar_48,
        "paired_48_wilcoxon_pf_d_vs_c": paired_wilcoxon_pf_48,
        "mc100_complete": mc100_complete,
        "mc100_sr_pct": mc100_sr_pct,
        "gate_ok": gate_ok,
        "status": "PASS_TRACKA_100PCT_MC100" if gate_ok else "ITERATE_TRACKA_FAILED_SEEDS",
        "rc": 0 if gate_ok else 2,
    }
    print("__SMOKE_REPORT_JSON__:" + json.dumps(report, sort_keys=True), flush=True)
    return 0 if gate_ok else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ms3-venv", action="store_true")
    ap.add_argument("--repo-root", type=str, default="")
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--dinov2-dir", type=str, default="")
    ap.add_argument("--bank-dir", type=str, default="")
    ap.add_argument("--work-dir", type=str, default="")
    args = ap.parse_args()
    try:
        if args.in_ms3_venv:
            return _run_in_ms3_venv(
                pathlib.Path(args.repo_root),
                pathlib.Path(args.ckpt_dir),
                pathlib.Path(args.dinov2_dir),
                pathlib.Path(args.bank_dir),
                pathlib.Path(args.work_dir),
            )
        return _bootstrap_parent()
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
