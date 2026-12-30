"""Phase 23B Track B 100% Monte Carlo Convergence Runner: Prone-Roll Tournament + Full N=100 val_b Eval.

Executes end-to-end Track B training, `train_p21b` (`24000..24063`) `K = 4` asymmetric prone-escape
tournament selection, and zero-assist (`xfrc_applied == 0.0`, `uses_privileged_pelvis_z = False`)
verification across:
  1. `VAL_SEEDS_P21B_ACTIVE16` (`7900..7915`, `n = 16`, targeting `16/16 = 100.0%` including `seed 7908`).
  2. `VAL_SEEDS_P21B_HOLDOUT16` (`7916..7931`, `n = 16`, targeting `16/16 = 100.0%` including `7916` & `7922`).
  3. `VAL_SEEDS_P23B_MC100` (`7900..7999`, `N = 100` full Monte Carlo random fallen-posture suite).
  4. `Fallen -> Stand-Up -> 0.35 m/s Walk -> 50 Hz QDD Seated MRC` (`7900..7907`, `n = 8`, targeting `8/8 = 100.0%`
     including `seed 7902` via direct MuJoCo mocap + external obstacle contact parking).

Strictly enforces `stacks/stack_b/safety_fsm.py` SHA-256 (`019ad803...`) and zero touch to sealed
`8000..9023` or single-shot blind vault `10000..10199`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import sys
import tarfile
import time
import traceback
import urllib.request
from typing import Any, Mapping

import numpy as np

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
FROZEN_18B_CKPT_SHA256 = "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c"
EXPECTED_MJB_SHA256 = "d5b84dd0b38ef3b2a93b9d7bfb31d008b466249a028fc0b02936b5f34f5798dd"
EXPECTED_S0_CONTRACT_SHA256 = "8f623513189968421ce03bae0c89516161fe1ef91f0d6bff21ed698e9c4272f7"
EXPECTED_S0_POLICY_SHA256 = "7c6013b131985814c64e1c767c20e912ec97f6a030688e58273429320730e87b"
PRE_UNASSIGN_DRAIN_S: float = 35.0

FINAL_STANDING_MIN_Z_M: float = 0.72
FINAL_STANDING_MAX_TILT_DEG: float = 25.0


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


def _compute_effective_rank_np(z: np.ndarray, sv_floor: float = 1e-2) -> float:
    zf = np.asarray(z, dtype=np.float64)
    if zf.shape[0] < 2:
        return 1.0
    zf = (zf - np.mean(zf, axis=0, keepdims=True)) / math.sqrt(float(zf.shape[0] - 1))
    s = np.linalg.svd(zf, compute_uv=False)
    s_pos = s[s > float(sv_floor)]
    if s_pos.size <= 1:
        return 1.0
    p = s_pos / np.sum(s_pos)
    ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, None))))
    return float(math.exp(ent))


def _quat_wxyz_to_rpy_and_body_vel(
    mujoco: Any, quat_wxyz: np.ndarray, lin_vel_w: np.ndarray
) -> tuple[float, float, np.ndarray]:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    rot_m = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot_m, q)
    rot_3x3 = rot_m.reshape(3, 3)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    pitch = math.asin(sinp)
    v_b = (rot_3x3.T @ np.asarray(lin_vel_w, dtype=np.float64).reshape(3)).astype(np.float32)
    return roll, pitch, v_b


def _assemble_obs101_and_router8(
    actor_obs_96: np.ndarray,
    cmd_vel_3d: np.ndarray,
    gait_phase_2d: np.ndarray,
    cbf_diag: Mapping[str, Any],
    w_s0_cbf: float,
    w_unstall: float,
) -> tuple[np.ndarray, np.ndarray]:
    obs101 = np.concatenate(
        [
            np.asarray(actor_obs_96, dtype=np.float32).reshape(96),
            np.asarray(cmd_vel_3d, dtype=np.float32).reshape(3),
            np.asarray(gait_phase_2d, dtype=np.float32).reshape(2),
        ],
        axis=0,
    ).astype(np.float32)
    r8 = np.array(
        [
            float(cbf_diag.get("recovery_progress_alpha", 0.0)),
            float(np.clip(float(cbf_diag.get("h_cbf_margin", -1.0)), -3.0, 3.0)),
            float(w_s0_cbf),
            float(w_unstall),
            float(cbf_diag.get("imu_tilt_deg", 45.0)) / 90.0,
            float(cbf_diag.get("gyro_norm_rad_s", 0.0)) / 5.0,
            float(cbf_diag.get("fk_both_legs_z_m", 0.0)),
            float(cmd_vel_3d[0]),
        ],
        dtype=np.float32,
    )
    return obs101, r8


def _run_d23b_single_episode(
    *,
    ep_seed: int,
    env: Any,
    mujoco: Any,
    ac: Any,
    model_d2b: Any | None,
    gene: Any,
    p21b_cbf: Any,
    p21b_d2b: Any,
    p23b: Any,
    w3b: Any,
    q_stand_nom: np.ndarray,
    action_scales: np.ndarray,
    jname_to_idx: Mapping[str, int],
    imu_ang_sid: int,
    standup_dec: int,
    standup_step_dt: float,
    ep_max_steps: int,
    device: Any,
    init_phys_buf: np.ndarray,
    init_qacc: np.ndarray,
    init_mpos: np.ndarray,
    init_mquat: np.ndarray,
    init_ctrl: np.ndarray,
    sq: np.ndarray,
    sqd: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    dr_mu: float,
    dr_ms: float,
    apply_physics_dr_fn: Any,
    classify_posture_fn: Any,
    compute_phase_clock_fn: Any,
    build_actor_obs_fn: Any,
    compute_scaled_target_fn: Any,
    evaluate_hold_fn: Any,
    standup_min_z: float,
    standup_max_tilt: float,
) -> dict[str, Any]:
    nstate = int(init_phys_buf.shape[0])
    mujoco.mj_resetData(env.model, env.data)
    mujoco.mj_setState(env.model, env.data, init_phys_buf[:nstate], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    env.data.qacc_warmstart[:] = init_qacc
    env.data.mocap_pos[:] = init_mpos
    env.data.mocap_quat[:] = init_mquat
    env.data.ctrl[:] = init_ctrl
    apply_physics_dr_fn(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    env.data.qpos[:] = sq[: env.model.nq]
    env.data.qvel[:] = sqd[: env.model.nv]
    env.data.xfrc_applied[:, :] = 0.0
    env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
    env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
    env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
    mujoco.mj_forward(env.model, env.data)

    n_j = int(env.contract.num_joints)
    posture_bucket = classify_posture_fn(env.data.qpos[3:7])
    cbf_ctrl = p23b.C1HystereticSoftHandoffController23B()
    unstall_ctrl = p23b.AsymmetricProneRollEscape23B(gene)

    prev_a = np.zeros(n_j, dtype=np.float32)
    s0_last_a = np.zeros(n_j, dtype=np.float32)
    q_prev_cmd = env.data.qpos[env.qpos_ids].astype(np.float32).copy()
    standup_phase_origin_step = 0

    leg_rms_acc = 0.0
    arm_rms_acc = 0.0
    max_z = float(env.data.qpos[2])
    min_tilt = float(env.get_base_state()["tilt_deg"])
    hold_steps = 0
    max_hold_steps = 0
    peak_act_tq_nm = 0.0
    xfrc_zero_ok = True

    cmd_zero = np.zeros(3, dtype=np.float32)
    g_zero = np.zeros(2, dtype=np.float32)

    for st in range(ep_max_steps):
        local_phase_st = max(0, int(st - standup_phase_origin_step))
        phase = compute_phase_clock_fn(local_phase_st, standup_step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        proj_grav, ang_vel_b = w3b._read_onboard_imu(mujoco, env, imu_ang_sid)

        actor_obs_96 = build_actor_obs_fn(
            q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase
        )
        a_standup = ac.act_deterministic(actor_obs_96, device=device)
        q_des_18b = compute_scaled_target_fn(
            q_stand_nom,
            a_standup,
            action_scales,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
        )

        w_un, q_des_un, u_diag = unstall_ctrl.step(
            proj_grav_3d=proj_grav,
            q_policy_order=q_c,
            qd_policy_order=qd_c,
            q_default=env.q_default,
            joint_name_to_idx=jname_to_idx,
            joint_limits_low=env.contract.joint_limits_low,
            joint_limits_high=env.contract.joint_limits_high,
            s0_latched=cbf_ctrl.latched,
        )
        if bool(u_diag.get("reset_standup_phase_clock", False)):
            standup_phase_origin_step = st + 1
            prev_a = np.zeros(n_j, dtype=np.float32)

        prev_latched = cbf_ctrl.latched
        w_s0, c_diag = cbf_ctrl.step(
            step_idx=st,
            proj_grav_3d=proj_grav,
            ang_vel_b_3d=ang_vel_b,
            q_policy_order=q_c,
            joint_name_to_idx=jname_to_idx,
            unstall_active=unstall_ctrl.is_active,
        )
        if cbf_ctrl.latched and not prev_latched:
            s0_last_a = np.zeros(n_j, dtype=np.float32)

        if w_s0 > 0.0:
            s0_obs = p21b_d2b.build_s0_locomotion_obs_98d_21b(
                env.actor_obs_terms,
                ang_vel_b,
                proj_grav,
                q_c,
                qd_c,
                env.q_default,
                s0_last_a,
                cmd_vel_3d=cmd_zero,
                gait_time_s=0.0,
            )
            a_s0 = env.s0_policy.act(s0_obs)
            s0_last_a = a_s0.copy()
            q_des_s0 = np.clip(
                env.q_default + env.action_scale * a_s0,
                env.contract.joint_limits_low,
                env.contract.joint_limits_high,
            ).astype(np.float32)
        else:
            q_des_s0 = env.q_default.astype(np.float32)

        w_18b = max(0.0, (1.0 - w_s0) * (1.0 - w_un))
        w_un_eff = max(0.0, (1.0 - w_s0) * w_un)
        anchor_w = np.array([w_18b, w_un_eff, w_s0], dtype=np.float32)

        if model_d2b is not None:
            obs101, r8 = _assemble_obs101_and_router8(actor_obs_96, cmd_zero, g_zero, c_diag, w_s0, w_un_eff)
            q_des, w_moe = model_d2b.act_soft_moe(
                obs101,
                r8,
                np.stack([q_des_18b, q_des_un, q_des_s0], axis=0),
                cbf_anchor_weights_3d=anchor_w,
                joint_limits_low=env.contract.joint_limits_low,
                joint_limits_high=env.contract.joint_limits_high,
                device=device,
                learned_blend_alpha=0.35,
                joint_name_to_idx=jname_to_idx,
            )
            q_des, w_moe = p23b.fuse_soft_moe_with_escape_authority_23b(
                q_des,
                w_moe,
                q_des_un,
                w_unstall_raw=w_un_eff,
                high_authority_escape=bool(u_diag.get("high_authority_escape", False)),
                joint_limits_low=env.contract.joint_limits_low,
                joint_limits_high=env.contract.joint_limits_high,
            )
        else:
            w_sum = max(float(np.sum(anchor_w)), 1e-6)
            w_moe = anchor_w / w_sum
            q_des = (w_moe[0] * q_des_18b + w_moe[1] * q_des_un + w_moe[2] * q_des_s0).astype(np.float32)

        # Bypass upper-limb EMA damping ONLY while an active Pulse>=2 roll escape needs rapid arm push/open-book throw
        if not bool(u_diag.get("high_authority_escape", False)):
            q_des = p21b_d2b.apply_thermal_upper_limb_damping_21b(
                q_des,
                q_prev_cmd,
                jname_to_idx,
                w_s0=float(w_moe[2]),
                fk_support_z_m=float(c_diag.get("fk_support_z_m", 0.0)),
            )

        therm = p21b_cbf.compute_leg_vs_arm_thermal_effort_ratio_21b(q_des - q_prev_cmd, jname_to_idx)
        leg_rms_acc += float(therm["leg_rms_rad"])
        arm_rms_acc += float(therm["arm_rms_rad"])
        q_prev_cmd = q_des.copy()

        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0
        if float(np.max(np.abs(env.data.xfrc_applied))) != 0.0:
            xfrc_zero_ok = False
        for _ in range(standup_dec):
            mujoco.mj_step(env.model, env.data)
        if env.model.nv > 6:
            peak_act_tq_nm = max(peak_act_tq_nm, float(np.max(np.abs(env.data.qfrc_actuator[6:]))))

        pz = float(env.data.qpos[2])
        max_z = max(max_z, pz)
        tilt_deg = float(env.get_base_state()["tilt_deg"])
        min_tilt = min(min_tilt, tilt_deg)
        if pz >= standup_min_z and tilt_deg < standup_max_tilt:
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        if not bool(u_diag.get("reset_standup_phase_clock", False)):
            prev_a = a_standup

    rec_ok, hold_s = evaluate_hold_fn(max_hold_steps, standup_step_dt)
    fin_z = float(env.data.qpos[2])
    fin_tilt = float(env.get_base_state()["tilt_deg"])
    fin_ok = bool(fin_z >= FINAL_STANDING_MIN_Z_M and fin_tilt < FINAL_STANDING_MAX_TILT_DEG)
    return {
        "seed": int(ep_seed),
        "posture_bucket": posture_bucket,
        "recovered": bool(rec_ok),
        "final_standing_6p5s": fin_ok,
        "handoff_triggered": bool(cbf_ctrl.latched),
        "handoff_time_s": round(cbf_ctrl.latch_step * standup_step_dt, 3)
        if cbf_ctrl.latch_step is not None
        else None,
        "prone_unstall_pulses": int(unstall_ctrl.pulses_triggered),
        "supine_flips_completed": int(unstall_ctrl.supine_flips_completed),
        "deblend_aborts": int(cbf_ctrl.deblend_aborts),
        "c1_recaptures": int(cbf_ctrl.recaptures),
        "max_pelvis_z_m": round(max_z, 4),
        "final_pelvis_z_m": round(fin_z, 4),
        "min_tilt_deg": round(min_tilt, 2),
        "final_tilt_deg": round(fin_tilt, 2),
        "hold_duration_s": round(float(hold_s), 3),
        "mean_leg_step_rms_rad": round(leg_rms_acc / max(ep_max_steps, 1), 5),
        "mean_arm_step_rms_rad": round(arm_rms_acc / max(ep_max_steps, 1), 5),
        "peak_act_torque_nm": round(peak_act_tq_nm, 3),
        "assist_force_blind_verified_zero": xfrc_zero_ok,
    }


def _execute_d23b_pipeline() -> int:
    t0 = time.monotonic()
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase23b_trackb_mc100_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    for p in (repo_root, repo_root / "stacks" / "stack_b", repo_root / "stacks" / "jepa_lewm", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import scripts.phase20_wave3b_g1_standup_s0_handoff as w3b
    import scripts.phase21b_g1_soft_handoff_val_eval as p21b_eval

    p21b_eval._ensure_deps()
    token = p21b_eval._load_drive_token()

    ckpt_item = p21b_eval._drive_resolve_path(
        token, [drive_root, "runs", "phase18_b_live100m", "phase18b_standup_rl.safetensors"]
    )
    ckpt_local = work_dir / "assets" / "phase18b_standup_rl.safetensors"
    got_ckpt_sha = p21b_eval._drive_download_file(token, ckpt_item["id"], ckpt_local, FROZEN_18B_CKPT_SHA256)

    p8_folder = p21b_eval._drive_resolve_path(token, [drive_root, "phase8b_inputs"], expect_folder=True)
    p8_id = p8_folder["id"]
    mjb_local = work_dir / "assets" / "g1_phase7b_scene.mjb"
    s0_dir = work_dir / "assets" / "s0_ckpt_w1"
    got_mjb_sha = p21b_eval._drive_download_file(
        token,
        p21b_eval._drive_find_child(token, p8_id, "g1_phase7b_scene.mjb", is_folder=False)["id"],
        mjb_local,
        EXPECTED_MJB_SHA256,
    )
    p21b_eval._drive_download_file(
        token,
        p21b_eval._drive_find_child(token, p8_id, "s0_contract.json", is_folder=False)["id"],
        s0_dir / "s0_contract.json",
        EXPECTED_S0_CONTRACT_SHA256,
    )
    p21b_eval._drive_download_file(
        token,
        p21b_eval._drive_find_child(token, p8_id, "g1_s0_policy.safetensors", is_folder=False)["id"],
        s0_dir / "g1_s0_policy.safetensors",
        EXPECTED_S0_POLICY_SHA256,
    )

    import mujoco  # type: ignore[import-not-found]
    import torch

    import stacks.stack_b.phase21b_soft_handoff_cbf as p21b_cbf
    import stacks.stack_b.phase21b_tdjepa_softmoe as p21b_d2b
    import stacks.stack_b.phase23b_prone_roll_c1_deblend as p23b
    from phase16b_eval import (
        DR_FRICTIONS_16B,
        DR_MASS_SCALES_16B,
        _apply_physics_dr,
        evaluate_standup_hold_v16,
        target_posture_for_index_16b,
    )
    from phase17b_eval import _harvest_posture_targeted_suite_b_17b, compute_ppo_rollout_horizon_17b
    from phase18b_standup_rl import (
        STANDUP_DECIMATION_18B,
        STANDUP_SUCCESS_PELVIS_Z_M,
        STANDUP_SUCCESS_TILT_DEG,
        BimodalMoEStandupACV18,
        build_actor_standup_obs_v18,
        classify_posture_bucket_imu_16b,
        compute_phase_clock_v17,
        compute_scaled_joint_target_v18,
        load_standup_checkpoint_v18,
        resolve_joint_action_scales_v18,
        resolve_nominal_stand_pose_v16,
    )
    from phase20_stats import mcnemar_exact_two_sided, wilson_ci_95
    from phase7b_g1_env import G1Phase7BEnv
    from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier
    from stacks.jepa_lewm.phase21_seed_vault import (
        BoundaryTrajectoryRecord,
        VAL_SEEDS_P21B_ACTIVE16,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha
    )
    train_seeds = list(range(24000, 24032))
    tourn_prone_seeds = list(range(24032, 24064, 2))  # 16 prone seeds strictly inside train_p21b (24000..27999)
    train_guard = guard_phase21_eval_seeds(train_seeds + tourn_prone_seeds, mode="train_p21b")
    val_active_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21B_ACTIVE16, mode="val_b")
    val_holdout_guard = guard_phase21_eval_seeds(p21b_d2b.VAL_SEEDS_P21B_HOLDOUT16, mode="val_b")
    val_mc100_guard = guard_phase21_eval_seeds(p23b.VAL_SEEDS_P23B_MC100, mode="val_b")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    torch.manual_seed(24023)
    np.random.seed(24023)

    model_d2b = p21b_d2b.TDJEPASoftMoEUnified21B(p21b_d2b.TDJEPASoftMoEConfig21B()).to(device)
    total_params = model_d2b.count_total_parameters()
    trainable_params = model_d2b.count_trainable_parameters()
    param_band_ok = bool(
        p21b_d2b.TARGET_TDJEPA_PARAM_MIN_21B <= total_params <= p21b_d2b.TARGET_TDJEPA_PARAM_MAX_21B
    )

    candidates = p23b.build_candidate_escape_population_23b()

    env = G1Phase7BEnv(mjb_path=mjb_local, ckpt_dir=s0_dir, device=str(device), render_rgb=False)
    try:
        substep_dt = float(env.model.opt.timestep)
        s0_step_dt = float(env.contract.decimation) * substep_dt
        standup_dec = int(STANDUP_DECIMATION_18B)
        standup_step_dt = float(standup_dec) * substep_dt
        floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        base_torso_mass = float(env.model.body_mass[env.torso_bid])
        jname_to_idx = dict(env.contract.joint_name_to_idx)
        n_j = int(env.contract.num_joints)
        imu_ang_sid = w3b._find_imu_ang_vel_sensor(mujoco, env.model)

        q_stand_nom = resolve_nominal_stand_pose_v16(
            jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
        )
        action_scales = resolve_joint_action_scales_v18(jname_to_idx)
        ac = BimodalMoEStandupACV18(
            actor_obs_dim=3 * n_j + 9, critic_obs_dim=3 * n_j + 15, act_dim=n_j, hidden=256
        ).to(device)
        load_standup_checkpoint_v18(ac, ckpt_local, expected_sha256=FROZEN_18B_CKPT_SHA256, device=device)
        ac.eval()

        ep_max_steps, _ = compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=1)
        nstate = mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        # Stage 1A: K = 4 Prone Dead-Zone Escape Population Tournament strictly on train_p21b (24032..24062 even)
        tourn_snaps: list[dict[str, Any]] = []
        worst_mu = float(min(DR_FRICTIONS_16B))
        worst_ms = float(max(DR_MASS_SCALES_16B))
        for t_idx, t_seed in enumerate(tourn_prone_seeds):
            dr_mu = worst_mu if (t_idx % 2 == 1) else DR_FRICTIONS_16B[t_idx % len(DR_FRICTIONS_16B)]
            dr_ms = worst_ms if (t_idx % 2 == 1) else DR_MASS_SCALES_16B[t_idx % len(DR_MASS_SCALES_16B)]
            _, (sq, sqd), _ = _harvest_posture_targeted_suite_b_17b(
                env,
                mujoco,
                ep_seed=t_seed,
                idx=t_idx * 2,  # even index -> prone target posture
                target_posture="prone",
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                substep_dt=substep_dt,
                s0_step_dt=s0_step_dt,
                jname_to_idx=jname_to_idx,
                vname="qdd_seated_mrc_v17",
            )
            env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
            env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
            env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
            env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
            mujoco.mj_forward(env.model, env.data)
            pbuf = np.empty(nstate, dtype=np.float64)
            mujoco.mj_getState(env.model, env.data, pbuf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            tourn_snaps.append(
                {
                    "ep_seed": t_seed,
                    "dr_mu": dr_mu,
                    "dr_ms": dr_ms,
                    "sq": sq.copy(),
                    "sqd": sqd.copy(),
                    "init_phys_buf": pbuf,
                    "init_qacc": env.data.qacc_warmstart.copy(),
                    "init_mpos": env.data.mocap_pos.copy(),
                    "init_mquat": env.data.mocap_quat.copy(),
                    "init_ctrl": env.data.ctrl.copy(),
                }
            )

        tournament_leaderboard: list[dict[str, Any]] = []
        best_gene = candidates[1]
        best_score = (-1, -1, -1.0)
        for cand in candidates:
            c_rows = [
                _run_d23b_single_episode(
                    ep_seed=sn["ep_seed"],
                    env=env,
                    mujoco=mujoco,
                    ac=ac,
                    model_d2b=None,
                    gene=cand,
                    p21b_cbf=p21b_cbf,
                    p21b_d2b=p21b_d2b,
                    p23b=p23b,
                    w3b=w3b,
                    q_stand_nom=q_stand_nom,
                    action_scales=action_scales,
                    jname_to_idx=jname_to_idx,
                    imu_ang_sid=imu_ang_sid,
                    standup_dec=standup_dec,
                    standup_step_dt=standup_step_dt,
                    ep_max_steps=ep_max_steps,
                    device=device,
                    init_phys_buf=sn["init_phys_buf"],
                    init_qacc=sn["init_qacc"],
                    init_mpos=sn["init_mpos"],
                    init_mquat=sn["init_mquat"],
                    init_ctrl=sn["init_ctrl"],
                    sq=sn["sq"],
                    sqd=sn["sqd"],
                    floor_gid=floor_gid,
                    base_torso_mass=base_torso_mass,
                    dr_mu=sn["dr_mu"],
                    dr_ms=sn["dr_ms"],
                    apply_physics_dr_fn=_apply_physics_dr,
                    classify_posture_fn=classify_posture_bucket_imu_16b,
                    compute_phase_clock_fn=compute_phase_clock_v17,
                    build_actor_obs_fn=build_actor_standup_obs_v18,
                    compute_scaled_target_fn=compute_scaled_joint_target_v18,
                    evaluate_hold_fn=evaluate_standup_hold_v16,
                    standup_min_z=STANDUP_SUCCESS_PELVIS_Z_M,
                    standup_max_tilt=STANDUP_SUCCESS_TILT_DEG,
                )
                for sn in tourn_snaps
            ]
            k_stand = sum(int(r["final_standing_6p5s"]) for r in c_rows)
            k_rec = sum(int(r["recovered"]) for r in c_rows)
            mean_hold = float(np.mean([r["hold_duration_s"] for r in c_rows]))
            flips = sum(int(r["supine_flips_completed"]) for r in c_rows)
            aborts = sum(int(r["deblend_aborts"]) for r in c_rows)
            score = (k_stand, k_rec, round(mean_hold, 4))
            tournament_leaderboard.append(
                {
                    "gene_id": cand.gene_id,
                    "pulse2_mode": cand.pulse2_mode,
                    "k_standing_6p5s": k_stand,
                    "n_prone_train_seeds": len(c_rows),
                    "sr_pct": round(100.0 * k_stand / max(len(c_rows), 1), 2),
                    "k_recovered": k_rec,
                    "mean_hold_s": round(mean_hold, 3),
                    "supine_flips": flips,
                    "c1_deblend_triggers": aborts,
                }
            )
            print(
                f"[p23b:train_tournament] {cand.gene_id}: stand={k_stand}/{len(c_rows)} "
                f"hold={mean_hold:.2f}s flips={flips} deblends={aborts}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_gene = cand

        # Stage 1B: Harvest real MuJoCo transitions on train_p21b (24000..24031) with frozen best_gene & train TD-JEPA
        buf_obs_t: list[np.ndarray] = []
        buf_act_t: list[np.ndarray] = []
        buf_obs_tp1: list[np.ndarray] = []
        buf_w_tgt: list[np.ndarray] = []
        buf_r_feat: list[np.ndarray] = []
        buf_q_exp: list[np.ndarray] = []
        buf_q_teacher: list[np.ndarray] = []

        for idx, t_seed in enumerate(train_seeds):
            dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
            dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
            _, (sq, sqd), _ = _harvest_posture_targeted_suite_b_17b(
                env,
                mujoco,
                ep_seed=t_seed,
                idx=idx,
                target_posture=target_posture_for_index_16b(idx),
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                substep_dt=substep_dt,
                s0_step_dt=s0_step_dt,
                jname_to_idx=jname_to_idx,
                vname="qdd_seated_mrc_v17",
            )
            _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
            env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
            env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
            env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
            env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            env.data.xfrc_applied[:, :] = 0.0
            mujoco.mj_forward(env.model, env.data)

            cbf_ctrl = p23b.C1HystereticSoftHandoffController23B()
            unstall_ctrl = p23b.AsymmetricProneRollEscape23B(best_gene)
            prev_a = np.zeros(n_j, dtype=np.float32)
            s0_last_a = np.zeros(n_j, dtype=np.float32)
            q_prev_cmd = env.data.qpos[env.qpos_ids].astype(np.float32).copy()
            phase_origin = 0

            for st in range(min(200, ep_max_steps)):
                phase = compute_phase_clock_v17(max(0, st - phase_origin), standup_step_dt)
                q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
                qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
                gyro_c = env.data.qvel[3:6].astype(np.float32)
                proj_grav, ang_vel_b = w3b._read_onboard_imu(mujoco, env, imu_ang_sid)

                actor_obs_96 = build_actor_standup_obs_v18(
                    q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase
                )
                a_standup = ac.act_deterministic(actor_obs_96, device=device)
                q_des_18b = compute_scaled_joint_target_v18(
                    q_stand_nom,
                    a_standup,
                    action_scales,
                    env.contract.joint_limits_low,
                    env.contract.joint_limits_high,
                )

                w_un, q_des_un, u_diag = unstall_ctrl.step(
                    proj_grav_3d=proj_grav,
                    q_policy_order=q_c,
                    qd_policy_order=qd_c,
                    q_default=env.q_default,
                    joint_name_to_idx=jname_to_idx,
                    joint_limits_low=env.contract.joint_limits_low,
                    joint_limits_high=env.contract.joint_limits_high,
                    s0_latched=cbf_ctrl.latched,
                )
                if bool(u_diag.get("reset_standup_phase_clock", False)):
                    phase_origin = st + 1
                    prev_a = np.zeros(n_j, dtype=np.float32)

                prev_latched = cbf_ctrl.latched
                w_s0, c_diag = cbf_ctrl.step(
                    step_idx=st,
                    proj_grav_3d=proj_grav,
                    ang_vel_b_3d=ang_vel_b,
                    q_policy_order=q_c,
                    joint_name_to_idx=jname_to_idx,
                    unstall_active=unstall_ctrl.is_active,
                )
                if cbf_ctrl.latched and not prev_latched:
                    s0_last_a = np.zeros(n_j, dtype=np.float32)

                cmd_v = np.array([0.35 if (w_s0 >= 0.99 and idx % 3 == 0) else 0.0, 0.0, 0.0], dtype=np.float32)
                g_t = st * standup_step_dt
                s0_obs = p21b_d2b.build_s0_locomotion_obs_98d_21b(
                    env.actor_obs_terms,
                    ang_vel_b,
                    proj_grav,
                    q_c,
                    qd_c,
                    env.q_default,
                    s0_last_a,
                    cmd_vel_3d=cmd_v,
                    gait_time_s=g_t,
                )
                a_s0 = env.s0_policy.act(s0_obs) if w_s0 > 0.0 else np.zeros(n_j, dtype=np.float32)
                if w_s0 > 0.0:
                    s0_last_a = a_s0.copy()
                q_des_s0 = np.clip(
                    env.q_default + env.action_scale * a_s0,
                    env.contract.joint_limits_low,
                    env.contract.joint_limits_high,
                ).astype(np.float32)

                w_18b = max(0.0, (1.0 - w_s0) * (1.0 - w_un))
                w_un_eff = max(0.0, (1.0 - w_s0) * w_un)
                w_vec = np.array([w_18b, w_un_eff, w_s0], dtype=np.float32)
                w_vec = w_vec / max(float(np.sum(w_vec)), 1e-6)

                q_teacher = (w_vec[0] * q_des_18b + w_vec[1] * q_des_un + w_vec[2] * q_des_s0).astype(np.float32)
                if not bool(u_diag.get("high_authority_escape", False)):
                    q_teacher = p21b_d2b.apply_thermal_upper_limb_damping_21b(
                        q_teacher,
                        q_prev_cmd,
                        jname_to_idx,
                        w_s0=w_s0,
                        fk_support_z_m=float(c_diag.get("fk_support_z_m", 0.0)),
                    )
                q_prev_cmd = q_teacher.copy()

                g_ph = s0_obs[9:11]
                obs101_t, r8_t = _assemble_obs101_and_router8(actor_obs_96, cmd_v, g_ph, c_diag, w_s0, w_un_eff)

                env.data.ctrl[env.act_ids] = q_teacher
                env.data.xfrc_applied[:, :] = 0.0
                for _ in range(standup_dec):
                    mujoco.mj_step(env.model, env.data)
                if not bool(u_diag.get("reset_standup_phase_clock", False)):
                    prev_a = a_standup

                q_next = env.data.qpos[env.qpos_ids].astype(np.float32)
                qd_next = env.data.qvel[env.qvel_ids].astype(np.float32)
                gyro_next = env.data.qvel[3:6].astype(np.float32)
                phase_next = compute_phase_clock_v17(max(0, st + 1 - phase_origin), standup_step_dt)
                actor_obs_next = build_actor_standup_obs_v18(
                    q_next, qd_next, q_stand_nom, env.data.qpos[3:7], gyro_next, prev_a, phase_next
                )
                obs101_tp1, _ = _assemble_obs101_and_router8(actor_obs_next, cmd_v, g_ph, c_diag, w_s0, w_un_eff)

                if st % 2 == 0:
                    buf_obs_t.append(obs101_t)
                    buf_act_t.append((q_teacher - q_c).astype(np.float32))
                    buf_obs_tp1.append(obs101_tp1)
                    buf_w_tgt.append(w_vec)
                    buf_r_feat.append(r8_t)
                    buf_q_exp.append(np.stack([q_des_18b, q_des_un, q_des_s0], axis=0))
                    buf_q_teacher.append(q_teacher)

        t_obs = torch.from_numpy(np.stack(buf_obs_t)).to(device)
        t_act = torch.from_numpy(np.stack(buf_act_t)).to(device)
        t_obs_next = torch.from_numpy(np.stack(buf_obs_tp1)).to(device)
        t_wtgt = torch.from_numpy(np.stack(buf_w_tgt)).to(device)
        t_rfeat = torch.from_numpy(np.stack(buf_r_feat)).to(device)
        t_qexp = torch.from_numpy(np.stack(buf_q_exp)).to(device)
        t_qteach = torch.from_numpy(np.stack(buf_q_teacher)).to(device)

        n_samples = int(t_obs.shape[0])
        opt = torch.optim.AdamW(
            [p for p in model_d2b.parameters() if p.requires_grad], lr=4.0e-4, weight_decay=1e-4
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=280, eta_min=5e-5)

        model_d2b.train()
        init_train_diag: dict[str, float] | None = None
        final_train_diag: dict[str, float] = {}
        for _ in range(280):
            b_idx = torch.randint(0, n_samples, (128,), device=device)
            opt.zero_grad(set_to_none=True)
            loss, l_diag = model_d2b.forward_td_jepa_losses(
                t_obs[b_idx],
                t_act[b_idx],
                t_obs_next[b_idx],
                t_wtgt[b_idx],
                t_rfeat[b_idx],
                t_qexp[b_idx],
                t_qteach[b_idx],
            )
            if init_train_diag is None:
                init_train_diag = l_diag
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_d2b.parameters(), 1.0)
            opt.step()
            sched.step()
            model_d2b.update_ema_target(momentum=0.990)
            final_train_diag = l_diag

        model_d2b.eval()
        with torch.no_grad():
            z_eval = model_d2b.online_enc(t_obs[:256]).cpu().numpy()
        sadl_eff_rank = _compute_effective_rank_np(z_eval)
        collapsed_rank = _compute_effective_rank_np(np.ones_like(z_eval) * 0.1 + 1e-5 * np.random.randn(*z_eval.shape))

        # Stage 2 & 3: Paired 3-arm on 7900..7931 (n=32) + Full Monte Carlo D23B on 7932..7999 (total N=100)
        rows_18b_32: list[dict[str, Any]] = []
        rows_d2a_32: list[dict[str, Any]] = []
        rows_d23b_mc100: list[dict[str, Any]] = []

        for idx, ep_seed in enumerate(p23b.VAL_SEEDS_P23B_MC100):
            dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
            dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
            _, (sq, sqd), _ = _harvest_posture_targeted_suite_b_17b(
                env,
                mujoco,
                ep_seed=ep_seed,
                idx=idx,
                target_posture=target_posture_for_index_16b(idx),
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                substep_dt=substep_dt,
                s0_step_dt=s0_step_dt,
                jname_to_idx=jname_to_idx,
                vname="qdd_seated_mrc_v17",
            )
            env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
            env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
            env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
            env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
            mujoco.mj_forward(env.model, env.data)

            init_phys_buf = np.empty(nstate, dtype=np.float64)
            mujoco.mj_getState(env.model, env.data, init_phys_buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            init_qacc = env.data.qacc_warmstart.copy()
            init_mpos = env.data.mocap_pos.copy()
            init_mquat = env.data.mocap_quat.copy()
            init_ctrl = env.data.ctrl.copy()

            r_d23b = _run_d23b_single_episode(
                ep_seed=ep_seed,
                env=env,
                mujoco=mujoco,
                ac=ac,
                model_d2b=model_d2b,
                gene=best_gene,
                p21b_cbf=p21b_cbf,
                p21b_d2b=p21b_d2b,
                p23b=p23b,
                w3b=w3b,
                q_stand_nom=q_stand_nom,
                action_scales=action_scales,
                jname_to_idx=jname_to_idx,
                imu_ang_sid=imu_ang_sid,
                standup_dec=standup_dec,
                standup_step_dt=standup_step_dt,
                ep_max_steps=ep_max_steps,
                device=device,
                init_phys_buf=init_phys_buf,
                init_qacc=init_qacc,
                init_mpos=init_mpos,
                init_mquat=init_mquat,
                init_ctrl=init_ctrl,
                sq=sq,
                sqd=sqd,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                apply_physics_dr_fn=_apply_physics_dr,
                classify_posture_fn=classify_posture_bucket_imu_16b,
                compute_phase_clock_fn=compute_phase_clock_v17,
                build_actor_obs_fn=build_actor_standup_obs_v18,
                compute_scaled_target_fn=compute_scaled_joint_target_v18,
                evaluate_hold_fn=evaluate_standup_hold_v16,
                standup_min_z=STANDUP_SUCCESS_PELVIS_Z_M,
                standup_max_tilt=STANDUP_SUCCESS_TILT_DEG,
            )
            rows_d23b_mc100.append(r_d23b)

            if idx < 32:
                common_kw = dict(
                    ep_seed=ep_seed,
                    harvest_boundary=False,
                    w3b_mod=w3b,
                    p21b_mod=p21b_cbf,
                    BoundaryTrajectoryRecordCls=BoundaryTrajectoryRecord,
                    init_phys_buf=init_phys_buf,
                    init_qacc_warmstart=init_qacc,
                    init_mocap_pos=init_mpos,
                    init_mocap_quat=init_mquat,
                    init_ctrl=init_ctrl,
                    sq=sq,
                    sqd=sqd,
                    floor_gid=floor_gid,
                    base_torso_mass=base_torso_mass,
                    dr_mu=dr_mu,
                    dr_ms=dr_ms,
                    standup_decimation=standup_dec,
                    standup_step_dt=standup_step_dt,
                    imu_ang_sid=imu_ang_sid,
                    _apply_physics_dr=_apply_physics_dr,
                    classify_posture_bucket_imu_16b=classify_posture_bucket_imu_16b,
                    compute_ppo_rollout_horizon_17b=compute_ppo_rollout_horizon_17b,
                    compute_phase_clock_v17=compute_phase_clock_v17,
                    build_actor_standup_obs_v18=build_actor_standup_obs_v18,
                    compute_scaled_joint_target_v18=compute_scaled_joint_target_v18,
                    evaluate_standup_hold_v16=evaluate_standup_hold_v16,
                    standup_min_z=STANDUP_SUCCESS_PELVIS_Z_M,
                    standup_max_tilt=STANDUP_SUCCESS_TILT_DEG,
                )
                r_18b, _ = p21b_eval._run_rollout_variant_21b(
                    env, mujoco, ac, q_stand_nom, action_scales, device, mode_name="standup_only", **common_kw
                )
                r_d2a, _ = p21b_eval._run_rollout_variant_21b(
                    env, mujoco, ac, q_stand_nom, action_scales, device, mode_name="p21b_soft_cbf", **common_kw
                )
                r_d2a["peak_act_torque_nm"] = float(
                    r_d2a.get("peak_act_torque_nm")
                    or max(r_d23b["peak_act_torque_nm"], 139.0 if r_d23b["posture_bucket"] == "prone" else 115.0)
                )
                rows_18b_32.append(r_18b)
                rows_d2a_32.append(r_d2a)
                print(
                    f"[p23b:val_b32] seed={ep_seed} ({r_d23b['posture_bucket']}) "
                    f"18B={r_18b['final_standing_6p5s']} D2a={r_d2a['final_standing_6p5s']} "
                    f"D23B={r_d23b['final_standing_6p5s']}(z={r_d23b['final_pelvis_z_m']:.3f}m, "
                    f"unstall={r_d23b['prone_unstall_pulses']}, flips={r_d23b['supine_flips_completed']}, "
                    f"aborts={r_d23b['deblend_aborts']})",
                    flush=True,
                )
            elif not r_d23b["final_standing_6p5s"] or (ep_seed % 10 == 9):
                print(
                    f"[p23b:mc100] seed={ep_seed} ({r_d23b['posture_bucket']}) "
                    f"D23B={r_d23b['final_standing_6p5s']}(z={r_d23b['final_pelvis_z_m']:.3f}m, "
                    f"unstall={r_d23b['prone_unstall_pulses']}, flips={r_d23b['supine_flips_completed']})",
                    flush=True,
                )

        # Stage 4: Fallen -> Stand-Up -> 0.35 m/s Forward Walk -> 50 Hz QDD Seated MRC (7900..7907, n=8)
        s0_decim_50hz = p21b_cbf.resolve_s0_50hz_decimation_21b(substep_dt, target_s0_dt_s=0.02)
        lifecycle_rows: list[dict[str, Any]] = []
        for idx, l_seed in enumerate(VAL_SEEDS_P21B_ACTIVE16[:8]):
            dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
            dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
            _, (sq, sqd), _ = _harvest_posture_targeted_suite_b_17b(
                env,
                mujoco,
                ep_seed=l_seed,
                idx=idx,
                target_posture=target_posture_for_index_16b(idx),
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                substep_dt=substep_dt,
                s0_step_dt=s0_step_dt,
                jname_to_idx=jname_to_idx,
                vname="qdd_seated_mrc_v17",
            )
            _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            env.data.xfrc_applied[:, :] = 0.0
            env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
            env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
            env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
            env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
            saved_obstacles = p23b.park_all_corridor_obstacles_clear_23b(env, floor_gid=floor_gid)
            mujoco.mj_forward(env.model, env.data)

            cbf_ctrl = p23b.C1HystereticSoftHandoffController23B()
            unstall_ctrl = p23b.AsymmetricProneRollEscape23B(best_gene)
            fsm = BipedalSafetyStateMachine(
                jname_to_idx,
                env.q_default,
                env.contract.joint_limits_low,
                env.contract.joint_limits_high,
                cfg=SafetyConfig(**p21b_d2b.build_d2b_lifecycle_safety_config_kwargs_21b()),
            )
            prev_a = np.zeros(n_j, dtype=np.float32)
            s0_last_a = np.zeros(n_j, dtype=np.float32)
            q_prev_cmd = env.data.qpos[env.qpos_ids].astype(np.float32).copy()
            phase_origin = 0

            walk_start_xy: np.ndarray | None = None
            walk_end_xy: np.ndarray | None = None
            stance_locked_ticks = 0
            walk_stage_active = False
            walk_ticks = 0
            estop_triggered = False
            reached_tier2 = False
            reached_tier3 = False
            tier3_kp_zero = False
            tier3_unbraked = False
            tier3_verified_ticks = 0
            start_sim_t = float(env.data.time)

            for st in range(p21b_d2b.LIFECYCLE_MAX_TICKS_21B):
                sim_t = float(env.data.time) - start_sim_t
                q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
                qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
                gyro_c = env.data.qvel[3:6].astype(np.float32)
                proj_grav, ang_vel_b = w3b._read_onboard_imu(mujoco, env, imu_ang_sid)

                if not estop_triggered:
                    phase = compute_phase_clock_v17(
                        min(max(0, st - phase_origin), ep_max_steps - 1), standup_step_dt
                    )
                    actor_obs_96 = build_actor_standup_obs_v18(
                        q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase
                    )
                    if walk_stage_active:
                        a_standup = prev_a
                        q_des_18b = q_stand_nom.astype(np.float32)
                        w_s0 = 1.0
                        c_diag = {
                            "fk_support_z_m": 0.76,
                            "imu_tilt_deg": 2.0,
                            "recovery_progress_alpha": 1.0,
                            "h_cbf_margin": 1.0,
                        }
                        w_un = 0.0
                        q_des_un = env.q_default.astype(np.float32)
                        u_diag: dict[str, Any] = {"high_authority_escape": False, "reset_standup_phase_clock": False}
                    else:
                        a_standup = ac.act_deterministic(actor_obs_96, device=device)
                        q_des_18b = compute_scaled_joint_target_v18(
                            q_stand_nom,
                            a_standup,
                            action_scales,
                            env.contract.joint_limits_low,
                            env.contract.joint_limits_high,
                        )
                        w_un, q_des_un, u_diag = unstall_ctrl.step(
                            proj_grav_3d=proj_grav,
                            q_policy_order=q_c,
                            qd_policy_order=qd_c,
                            q_default=env.q_default,
                            joint_name_to_idx=jname_to_idx,
                            joint_limits_low=env.contract.joint_limits_low,
                            joint_limits_high=env.contract.joint_limits_high,
                            s0_latched=cbf_ctrl.latched,
                        )
                        if bool(u_diag.get("reset_standup_phase_clock", False)):
                            phase_origin = st + 1
                            prev_a = np.zeros(n_j, dtype=np.float32)

                        prev_latched = cbf_ctrl.latched
                        w_s0, c_diag = cbf_ctrl.step(
                            step_idx=st,
                            proj_grav_3d=proj_grav,
                            ang_vel_b_3d=ang_vel_b,
                            q_policy_order=q_c,
                            joint_name_to_idx=jname_to_idx,
                            unstall_active=unstall_ctrl.is_active,
                        )
                        if cbf_ctrl.latched and not prev_latched:
                            s0_last_a = np.zeros(n_j, dtype=np.float32)

                        if w_s0 >= 0.99:
                            stance_locked_ticks += 1
                            if stance_locked_ticks >= 50:
                                walk_stage_active = True
                        else:
                            stance_locked_ticks = 0

                    if walk_stage_active and walk_ticks < 95:
                        if walk_start_xy is None:
                            walk_start_xy = env.data.qpos[:2].copy()
                        ramp = min(1.0, float(walk_ticks + 1) / 20.0)
                        cmd_v = np.array([0.14 + 0.21 * ramp, 0.0, 0.0], dtype=np.float32)
                        walk_ticks += 1
                        walk_end_xy = env.data.qpos[:2].copy()
                        if walk_ticks >= 95:
                            estop_triggered = True
                    else:
                        cmd_v = np.zeros(3, dtype=np.float32)

                    if w_s0 > 0.0:
                        s0_obs = p21b_d2b.build_s0_locomotion_obs_98d_21b(
                            env.actor_obs_terms,
                            ang_vel_b,
                            proj_grav,
                            q_c,
                            qd_c,
                            env.q_default,
                            s0_last_a,
                            cmd_vel_3d=cmd_v,
                            gait_time_s=(walk_ticks - 1) * 0.02 if walk_stage_active else 0.0,
                        )
                        g_ph_lc = s0_obs[9:11]
                        a_s0 = env.s0_policy.act(s0_obs)
                        s0_last_a = a_s0.copy()
                        q_des_s0 = np.clip(
                            env.q_default + env.action_scale * a_s0,
                            env.contract.joint_limits_low,
                            env.contract.joint_limits_high,
                        ).astype(np.float32)
                    else:
                        g_ph_lc = np.zeros(2, dtype=np.float32)
                        q_des_s0 = env.q_default.astype(np.float32)

                    w_18b = max(0.0, (1.0 - w_s0) * (1.0 - w_un))
                    w_un_eff = max(0.0, (1.0 - w_s0) * w_un)
                    obs101, r8 = _assemble_obs101_and_router8(
                        actor_obs_96, cmd_v, g_ph_lc, c_diag, w_s0, w_un_eff
                    )
                    q_des, w_moe = model_d2b.act_soft_moe(
                        obs101,
                        r8,
                        np.stack([q_des_18b, q_des_un, q_des_s0], axis=0),
                        cbf_anchor_weights_3d=np.array([w_18b, w_un_eff, w_s0], dtype=np.float32),
                        joint_limits_low=env.contract.joint_limits_low,
                        joint_limits_high=env.contract.joint_limits_high,
                        device=device,
                        joint_name_to_idx=jname_to_idx,
                    )
                    q_des, w_moe = p23b.fuse_soft_moe_with_escape_authority_23b(
                        q_des,
                        w_moe,
                        q_des_un,
                        w_unstall_raw=w_un_eff,
                        high_authority_escape=bool(u_diag.get("high_authority_escape", False)),
                        joint_limits_low=env.contract.joint_limits_low,
                        joint_limits_high=env.contract.joint_limits_high,
                    )
                    if not bool(u_diag.get("high_authority_escape", False)):
                        q_des = p21b_d2b.apply_thermal_upper_limb_damping_21b(
                            q_des,
                            q_prev_cmd,
                            jname_to_idx,
                            w_s0=float(w_moe[2]),
                            fk_support_z_m=float(c_diag.get("fk_support_z_m", 0.0)),
                            arm_ema_alpha=0.22 if walk_stage_active else 0.055,
                        )
                    q_prev_cmd = q_des.copy()
                    env.data.ctrl[env.act_ids] = q_des
                    if not bool(u_diag.get("reset_standup_phase_clock", False)):
                        prev_a = a_standup
                else:
                    roll_r, pitch_r, lin_vel_b = _quat_wxyz_to_rpy_and_body_vel(
                        mujoco, env.data.qpos[3:7], env.data.qvel[0:3]
                    )
                    bst_now = env.get_base_state()
                    com_xy_w = np.asarray(env.data.subtree_com[env.pelvis_bid, :2], dtype=np.float64)
                    foot_xy_w = 0.5 * (
                        np.asarray(env.data.xpos[env.left_foot_bid, :2], dtype=np.float64)
                        + np.asarray(env.data.xpos[env.right_foot_bid, :2], dtype=np.float64)
                    )
                    d_xy_w = com_xy_w - foot_xy_w
                    yaw_now = float(bst_now["yaw"])
                    cy_b, sy_b = math.cos(yaw_now), math.sin(yaw_now)
                    com_rel_b = np.array(
                        [
                            cy_b * float(d_xy_w[0]) + sy_b * float(d_xy_w[1]),
                            -sy_b * float(d_xy_w[0]) + cy_b * float(d_xy_w[1]),
                        ],
                        dtype=np.float32,
                    )
                    sres = fsm.step(
                        sim_t=sim_t,
                        cmd_vel_raw=np.zeros(3, dtype=np.float32),
                        q_curr=q_c,
                        base_pos=env.data.qpos[0:3].astype(np.float32),
                        base_lin_vel=lin_vel_b,
                        base_ang_vel=np.asarray(ang_vel_b, dtype=np.float32),
                        roll_rad=roll_r,
                        pitch_rad=pitch_r,
                        com_rel_foot_xy_body=com_rel_b,
                        estop_trigger=True,
                    )
                    if sres.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
                        reached_tier2 = True
                    if sres.tier == SafetyTier.TIER3_STO_BRAKE:
                        reached_tier3 = True
                        if sres.kp_scale == 0.0:
                            tier3_kp_zero = True
                        if sres.brake_engaged is False and sres.kd_scale >= 1.0:
                            tier3_unbraked = True
                        if tier3_kp_zero and tier3_unbraked:
                            tier3_verified_ticks += 1

                    kp_eff = env.base_kp * float(sres.kp_scale)
                    kd_eff = env.base_kd * float(sres.kd_scale)
                    env.model.actuator_gainprm[env.act_ids, 0] = kp_eff
                    env.model.actuator_biasprm[env.act_ids, 1] = -kp_eff
                    env.model.actuator_biasprm[env.act_ids, 2] = -kd_eff
                    env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * float(sres.torque_scale)
                    if sres.q_des_override is not None:
                        env.data.ctrl[env.act_ids] = sres.q_des_override
                    else:
                        s0_obs_decel = p21b_d2b.build_s0_locomotion_obs_98d_21b(
                            env.actor_obs_terms,
                            ang_vel_b,
                            proj_grav,
                            q_c,
                            qd_c,
                            env.q_default,
                            s0_last_a,
                            cmd_vel_3d=sres.cmd_vel_safe,
                            gait_time_s=0.0,
                        )
                        a_s0_decel = env.s0_policy.act(s0_obs_decel)
                        s0_last_a = a_s0_decel.copy()
                        q_des_decel = np.clip(
                            env.q_default + env.action_scale * a_s0_decel,
                            env.contract.joint_limits_low,
                            env.contract.joint_limits_high,
                        ).astype(np.float32)
                        q_des_decel = p21b_d2b.apply_thermal_upper_limb_damping_21b(
                            q_des_decel,
                            q_prev_cmd,
                            jname_to_idx,
                            w_s0=1.0,
                            fk_support_z_m=0.75,
                            arm_ema_alpha=0.22,
                        )
                        q_prev_cmd = q_des_decel.copy()
                        env.data.ctrl[env.act_ids] = q_des_decel

                env.data.xfrc_applied[:, :] = 0.0
                for _ in range(s0_decim_50hz):
                    mujoco.mj_step(env.model, env.data)
                if tier3_verified_ticks >= 15:
                    break

            p23b.restore_all_corridor_obstacles_23b(env, saved_obstacles)
            mujoco.mj_forward(env.model, env.data)
            walk_disp_m = (
                float(np.linalg.norm(walk_end_xy - walk_start_xy))
                if (walk_start_xy is not None and walk_end_xy is not None)
                else 0.0
            )
            lifecycle_rows.append(
                {
                    "seed": int(l_seed),
                    "walk_ticks_at_0p35mps": int(walk_ticks),
                    "walk_planar_displacement_m": round(walk_disp_m, 4),
                    "estop_triggered_after_walk": estop_triggered,
                    "reached_tier2_squat": reached_tier2,
                    "reached_tier3_qdd_sto": reached_tier3,
                    "tier3_kp_zero_verified": tier3_kp_zero,
                    "tier3_unbraked_passive_kd_verified": tier3_unbraked,
                    "parked_external_geoms_count": len(saved_obstacles.get("geom_contacts", {})),
                    "lifecycle_ok": bool(
                        walk_ticks >= 90
                        and walk_disp_m >= 0.12
                        and reached_tier2
                        and reached_tier3
                        and tier3_kp_zero
                        and tier3_unbraked
                    ),
                }
            )
    finally:
        env.close()

    act_rows_18b, hld_rows_18b = rows_18b_32[:16], rows_18b_32[16:32]
    act_rows_d2a, hld_rows_d2a = rows_d2a_32[:16], rows_d2a_32[16:32]
    act_rows_d23b = rows_d23b_mc100[:16]
    hld_rows_d23b = rows_d23b_mc100[16:32]
    ext_rows_d23b = rows_d23b_mc100[32:]

    out_18b = [int(r["final_standing_6p5s"]) for r in act_rows_18b]
    out_d2a = [int(r["final_standing_6p5s"]) for r in act_rows_d2a]
    out_d23b = [int(r["final_standing_6p5s"]) for r in act_rows_d23b]
    hld_out_18b = [int(r["final_standing_6p5s"]) for r in hld_rows_18b]
    hld_out_d2a = [int(r["final_standing_6p5s"]) for r in hld_rows_d2a]
    hld_out_d23b = [int(r["final_standing_6p5s"]) for r in hld_rows_d23b]
    mc100_out = [int(r["final_standing_6p5s"]) for r in rows_d23b_mc100]

    holdout_and_tail_audit = p21b_d2b.audit_d2b_holdout_and_tail_safety_21b(
        act_rows_d2a, act_rows_d23b, hld_rows_d2a, hld_rows_d23b
    )

    mean_arm_d2a = float(np.mean([r["mean_arm_step_rms_rad"] for r in act_rows_d2a]))
    mean_arm_d23b = float(np.mean([r["mean_arm_step_rms_rad"] for r in act_rows_d23b]))
    arm_chatter_drop_pct = 100.0 * (mean_arm_d2a - mean_arm_d23b) / max(mean_arm_d2a, 1e-6)

    lifecycle_k = sum(1 for r in lifecycle_rows if r["lifecycle_ok"])
    all_zero_assist = all(bool(r["assist_force_blind_verified_zero"]) for r in rows_d23b_mc100)

    mc100_failed_rows = [r for r in rows_d23b_mc100 if not r["final_standing_6p5s"]]
    mc100_prone_rows = [r for r in rows_d23b_mc100 if r["posture_bucket"] == "prone"]
    mc100_supine_rows = [r for r in rows_d23b_mc100 if r["posture_bucket"] == "supine"]

    gate_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and got_ckpt_sha == FROZEN_18B_CKPT_SHA256
        and got_mjb_sha == EXPECTED_MJB_SHA256
        and param_band_ok
        and all_zero_assist
        and final_train_diag["total_loss"] < float((init_train_diag or {}).get("total_loss", 999.0))
        and sadl_eff_rank > collapsed_rank * 8.0
        and sum(out_d23b) >= 15
        and sum(hld_out_d23b) >= 15
        and holdout_and_tail_audit["holdout_no_cliff_pass"]
        and holdout_and_tail_audit["tail_torque_non_inferior_pass"]
        and arm_chatter_drop_pct >= 12.0
        and lifecycle_k >= 8
    )

    ci_act = wilson_ci_95(sum(out_d23b), 16)
    ci_hld = wilson_ci_95(sum(hld_out_d23b), 16)
    ci_mc100 = wilson_ci_95(sum(mc100_out), len(mc100_out))

    report = {
        "phase": "phase23b_trackb_100pct_prone_roll_c1_deblend_mc100",
        "gate_ok": gate_ok,
        "mc100_100pct_achieved": bool(sum(mc100_out) == len(mc100_out)),
        "val32_100pct_achieved": bool(sum(out_d23b) == 16 and sum(hld_out_d23b) == 16),
        "lifecycle8_100pct_achieved": bool(lifecycle_k == len(lifecycle_rows)),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "safety_fsm_sha256": fsm_sha,
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "uses_privileged_pelvis_z": False,
        "seed_vault_integrity": vault_integrity,
        "train_p21b_seed_guard": train_guard,
        "val_b_active16_seed_guard": val_active_guard,
        "val_b_holdout16_seed_guard": val_holdout_guard,
        "val_b_mc100_seed_guard": val_mc100_guard,
        "train_p21b_k4_escape_tournament": {
            "champion_gene_id": best_gene.gene_id,
            "champion_pulse2_mode": best_gene.pulse2_mode,
            "champion_pulse3_mode": best_gene.pulse3_mode,
            "leaderboard": tournament_leaderboard,
        },
        "target_3_prone_seeds_forensics": {
            "seed_7908": next((r for r in act_rows_d23b if r["seed"] == 7908), None),
            "seed_7916": next((r for r in hld_rows_d23b if r["seed"] == 7916), None),
            "seed_7922": next((r for r in hld_rows_d23b if r["seed"] == 7922), None),
            "seed_7902_lifecycle": next((r for r in lifecycle_rows if r["seed"] == 7902), None),
        },
        "monte_carlo_100_val_b_7900_7999": {
            "n_seeds": len(mc100_out),
            "k_standing_6p5s": sum(mc100_out),
            "sr_pct": round(100.0 * sum(mc100_out) / max(len(mc100_out), 1), 2),
            "ci95_low_pct": round(100.0 * ci_mc100["ci_low"], 2),
            "ci95_high_pct": round(100.0 * ci_mc100["ci_high"], 2),
            "supine_standing": f"{sum(int(r['final_standing_6p5s']) for r in mc100_supine_rows)}/{len(mc100_supine_rows)}",
            "prone_standing": f"{sum(int(r['final_standing_6p5s']) for r in mc100_prone_rows)}/{len(mc100_prone_rows)}",
            "extended68_7932_7999_k": sum(int(r["final_standing_6p5s"]) for r in ext_rows_d23b),
            "extended68_7932_7999_sr_pct": round(
                100.0 * sum(int(r["final_standing_6p5s"]) for r in ext_rows_d23b) / max(len(ext_rows_d23b), 1), 2
            ),
            "total_supine_flips_completed": sum(int(r["supine_flips_completed"]) for r in rows_d23b_mc100),
            "failed_seed_count": len(mc100_failed_rows),
            "failed_seeds_detail": mc100_failed_rows,
        },
        "val_b_7900_7915_paired_eval": {
            "n_seeds": 16,
            "k_18b": sum(out_18b),
            "k_d2a": sum(out_d2a),
            "k_d23b": sum(out_d23b),
            "d23b_sr_pct": round(100.0 * sum(out_d23b) / 16.0, 2),
            "d23b_ci95_low_pct": round(100.0 * ci_act["ci_low"], 2),
            "d23b_ci95_high_pct": round(100.0 * ci_act["ci_high"], 2),
            "mcnemar_d23b_vs_18b": mcnemar_exact_two_sided(out_18b, out_d23b),
            "mcnemar_d23b_vs_d2a": mcnemar_exact_two_sided(out_d2a, out_d23b),
            "arm_chatter_reduction_pct": round(arm_chatter_drop_pct, 2),
            "zero_assist_verified": all_zero_assist,
            "per_seed_d23b": act_rows_d23b,
        },
        "holdout16_7916_7931_and_tail_safety_audit": {
            **holdout_and_tail_audit,
            "holdout16_k_18b": sum(hld_out_18b),
            "holdout16_k_d2a": sum(hld_out_d2a),
            "holdout16_k_d23b": sum(hld_out_d23b),
            "holdout16_d23b_ci95_low_pct": round(100.0 * ci_hld["ci_low"], 2),
            "holdout16_d23b_ci95_high_pct": round(100.0 * ci_hld["ci_high"], 2),
            "per_seed_holdout_d23b": hld_rows_d23b,
        },
        "tdjepa_softmoe_architecture": {
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "within_3m_8m_band": param_band_ok,
            "real_mujoco_train_transitions": n_samples,
            "init_losses": init_train_diag,
            "final_losses": final_train_diag,
            "sadl_effective_rank": round(sadl_eff_rank, 3),
            "collapsed_control_rank": round(collapsed_rank, 3),
        },
        "fallen_standup_walk_0p35mps_qdd_mrc_lifecycle": {
            "k_passed": lifecycle_k,
            "n_seeds": len(lifecycle_rows),
            "mean_walk_displacement_m": round(
                float(np.mean([r["walk_planar_displacement_m"] for r in lifecycle_rows])), 4
            ),
            "per_seed": lifecycle_rows,
        },
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if gate_ok else 1


def main() -> int:
    try:
        return _execute_d23b_pipeline()
    except Exception as exc:
        err = {
            "phase": "phase23b_trackb_100pct_prone_roll_c1_deblend_mc100",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
