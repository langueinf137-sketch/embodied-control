"""Phase 21B (D2a) Track B Real Unitree G1 Continuous Soft Handoff + Pitch/Symmetry CBF + QDD MRC Eval.

Executes paired CPU float64 MuJoCo 3.11.0 zero-assist evaluation (`xfrc_applied == 0.0` at every step,
`uses_privileged_pelvis_z_in_handoff = False`, `safety_fsm.py` frozen `019ad803...`):
  1. Primary Phase 21 Validation Cohort (`VAL_SEEDS_P21B_ACTIVE16 = 7900..7915`, `n=16`: 8 Supine + 8 Prone),
     strictly enforced by `guard_phase21_eval_seeds(..., mode="val_b")` (ZERO touch to `10000..10099` vault):
       - Arm A (`standup_only_18b`): Frozen 100M `BimodalMoEStandupACV18`.
       - Arm B (`w3b_baseline_handoff`): Phase 20 Wave 3B early-latch baseline gate.
       - Arm C (`p21b_soft_handoff_cbf`): Continuous recovery progress `alpha_t` + bilateral leg FK symmetry
         (`|z_L - z_R| <= 80 mm`, `fk_both_z >= 0.585 m`, `fk_support_z >= 0.645 m`) + pitch angular-momentum decay CBF + C1 cosine transfer
         with reversible tilt de-blend.
  2. Calibration Regression Diagnostic (`9000..9011`, `n=12`, strictly tagged `mode="calibration_regression_only"`
     with `headline_blind_claim_permitted = False`): verifies resolution of Wave 3B's `3/6` prone `1.06..1.08s`
     early-handoff topples (`9004, 9006, 9010`).
  3. Runtime Frozen `SafetyConfig(tier3_mode="qdd_unbraked_damping")` Verification (`7900..7903`): confirms
     `NORMAL -> TIER1 -> TIER2_SQUAT -> TIER3_STO_BRAKE` with `kp_scale == 0.0` (`brake_engaged = False`).
  4. D4 Boundary Trajectory Harvest: exports & validates non-privileged `BoundaryTrajectoryRecord` batch from
     `7900..7915` (`for_world_model_training=True`, zero vault/calibration leakage).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.parse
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

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_drive_token() -> str:
    tok_path = os.environ.get("EMBODIED_DRIVE_TOKEN_PATH", "").strip()
    if not tok_path or not pathlib.Path(tok_path).is_file():
        raise RuntimeError("Missing ephemeral /dev/shm Drive access token.")
    data = json.loads(pathlib.Path(tok_path).read_text(encoding="utf-8"))
    tok = str(data.get("access_token") or "").strip()
    if not tok:
        raise RuntimeError("Empty access_token in EMBODIED_DRIVE_TOKEN_PATH.")
    return tok


def _drive_get_json(token: str, url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _drive_find_child(token: str, parent_id: str, name: str, *, is_folder: bool | None = None) -> dict[str, Any]:
    esc = name.replace("\\", "\\\\").replace("'", "\\'")
    clauses = [f"name = '{esc}'", f"'{parent_id}' in parents", "trashed = false"]
    if is_folder is True:
        clauses.append(f"mimeType = '{FOLDER_MIME}'")
    elif is_folder is False:
        clauses.append(f"mimeType != '{FOLDER_MIME}'")
    qs = urllib.parse.urlencode({"q": " and ".join(clauses), "fields": "files(id,name,mimeType,size)", "pageSize": 5})
    data = _drive_get_json(token, f"{DRIVE_API_V3}/files?{qs}")
    files = data.get("files", [])
    if not files:
        raise FileNotFoundError(f"Drive item not found: {name} under parent {parent_id}")
    return files[0]


def _drive_resolve_path(token: str, rel_parts: list[str], *, expect_folder: bool = False) -> dict[str, Any]:
    cur_id = "root"
    last_item: dict[str, Any] = {"id": "root", "name": "root"}
    for idx, part in enumerate(rel_parts):
        is_last = idx == len(rel_parts) - 1
        want_folder = True if not is_last else expect_folder
        last_item = _drive_find_child(token, cur_id, part, is_folder=want_folder)
        cur_id = last_item["id"]
    return last_item


def _drive_download_file(token: str, file_id: str, dest: pathlib.Path, expected_sha256: str = "") -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DRIVE_API_V3}/files/{file_id}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    got_sha = _sha256_file(dest)
    if expected_sha256 and got_sha != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: got={got_sha} expected={expected_sha256}")
    return got_sha


def _fetch_repo_commit(owner: str, repo: str, sha: str, dest: pathlib.Path) -> pathlib.Path:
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


def _ensure_deps() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MPLBACKEND"] = "Agg"
    egl_path = pathlib.Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if not egl_path.exists():
        try:
            egl_path.parent.mkdir(parents=True, exist_ok=True)
            egl_path.write_text(
                json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}, indent=2)
                + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    pkgs: list[str] = []
    try:
        import mujoco as _mj  # type: ignore[import-not-found]
        if getattr(_mj, "__version__", "") != "3.11.0":
            pkgs.append("mujoco==3.11.0")
    except ImportError:
        pkgs.append("mujoco==3.11.0")

    for mod, pkg in [
        ("safetensors", "safetensors"),
        ("onnxruntime", "onnxruntime"),
        ("msgpack", "msgpack"),
        ("zmq", "pyzmq"),
        ("websockets", "websockets"),
        ("mujoco_warp", "mujoco-warp==3.11.0"),
        ("warp", "warp-lang==1.17.0"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)

    if pkgs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _format_wilson_safe(fn: Any, k: int, n: int) -> dict[str, Any]:
    res = fn(int(k), int(n))
    if isinstance(res, dict):
        return res
    p = k / max(n, 1)
    return {"k": int(k), "n": int(n), "rate": round(p, 6), "pct": round(100.0 * p, 2), "summary": str(res)}


def _run_rollout_variant_21b(
    env: Any,
    mujoco: Any,
    ac: Any,
    q_stand_nom: np.ndarray,
    action_scales: np.ndarray,
    device: Any,
    *,
    mode_name: str,
    ep_seed: int,
    harvest_boundary: bool,
    w3b_mod: Any,
    p21b_mod: Any,
    BoundaryTrajectoryRecordCls: Any,
    init_phys_buf: np.ndarray,
    init_qacc_warmstart: np.ndarray,
    init_mocap_pos: np.ndarray,
    init_mocap_quat: np.ndarray,
    init_ctrl: np.ndarray,
    sq: np.ndarray,
    sqd: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    dr_mu: float,
    dr_ms: float,
    standup_decimation: int,
    standup_step_dt: float,
    imu_ang_sid: int | None,
    _apply_physics_dr: Any,
    classify_posture_bucket_imu_16b: Any,
    compute_ppo_rollout_horizon_17b: Any,
    compute_phase_clock_v17: Any,
    build_actor_standup_obs_v18: Any,
    compute_scaled_joint_target_v18: Any,
    evaluate_standup_hold_v16: Any,
    standup_min_z: float,
    standup_max_tilt: float,
) -> tuple[dict[str, Any], list[Any]]:
    mujoco.mj_resetData(env.model, env.data)
    mujoco.mj_setState(env.model, env.data, init_phys_buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    env.data.qacc_warmstart[:] = init_qacc_warmstart
    env.data.mocap_pos[:] = init_mocap_pos
    env.data.mocap_quat[:] = init_mocap_quat
    env.data.ctrl[:] = init_ctrl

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
    jname_to_idx: Mapping[str, int] = dict(env.contract.joint_name_to_idx)
    prev_a = np.zeros(n_j, dtype=np.float32)
    s0_last_action = np.zeros(n_j, dtype=np.float32)
    ep_max_steps, _ = compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=1)

    cbf_ctrl = p21b_mod.ContinuousSoftHandoffController21B()
    w3b_gyro_ema: np.ndarray | None = None
    w3b_streak = 0
    w3b_latched = False
    w3b_latch_step: int | None = None
    w3b_blend_idx = 0
    s0_active_steps = 0

    max_z = float(env.data.qpos[2])
    min_tilt = float(env.get_base_state()["tilt_deg"])
    hold_steps = 0
    max_hold_steps = 0
    pre_step_xfrc_max_abs_n = 0.0
    pre_step_torque_max_abs_nm = 0.0
    measured_steps = 0
    q_prev_cmd = env.data.qpos[env.qpos_ids].astype(np.float32).copy()
    leg_rms_acc = 0.0
    arm_rms_acc = 0.0
    boundary_recs: list[Any] = []

    for st in range(ep_max_steps):
        phase = compute_phase_clock_v17(st, standup_step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        proj_grav, ang_vel_b = w3b_mod._read_onboard_imu(mujoco, env, imu_ang_sid)

        actor_obs_96 = build_actor_standup_obs_v18(
            q_c, qd_c, q_stand_nom, env.data.qpos[3:7], gyro_c, prev_a, phase
        )
        a_standup = ac.act_deterministic(actor_obs_96, device=device)
        q_des_standup = compute_scaled_joint_target_v18(
            q_stand_nom,
            a_standup,
            action_scales,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
        )

        w_s0 = 0.0
        cur_diag: dict[str, Any] = {}
        if mode_name == "w3b_baseline":
            if w3b_gyro_ema is None:
                w3b_gyro_ema = ang_vel_b.astype(np.float64).copy()
            else:
                a_e = w3b_mod.HANDOFF_IMU_GYRO_EMA_ALPHA
                w3b_gyro_ema = a_e * ang_vel_b.astype(np.float64) + (1.0 - a_e) * w3b_gyro_ema
            is_rdy, cur_diag = w3b_mod.is_non_privileged_upright_ready(
                proj_grav, w3b_gyro_ema, q_c, jname_to_idx
            )
            if not w3b_latched:
                if is_rdy:
                    w3b_streak += 1
                    if w3b_streak >= w3b_mod.HANDOFF_READY_CONSECUTIVE_STEPS:
                        w3b_latched = True
                        w3b_latch_step = st
                        w3b_blend_idx = 0
                        s0_last_action = np.zeros(n_j, dtype=np.float32)
                else:
                    w3b_streak = 0
            if w3b_latched:
                w_s0 = w3b_mod.cosine_blend_weight(w3b_blend_idx, w3b_mod.HANDOFF_COSINE_BLEND_STEPS)
                w3b_blend_idx += 1
                s0_active_steps += 1
        elif mode_name == "p21b_soft_cbf":
            prev_latched = cbf_ctrl.latched
            w_s0, cur_diag = cbf_ctrl.step(
                step_idx=st,
                proj_grav_3d=proj_grav,
                ang_vel_b_3d=ang_vel_b,
                q_policy_order=q_c,
                joint_name_to_idx=jname_to_idx,
            )
            if cbf_ctrl.latched and not prev_latched:
                s0_last_action = np.zeros(n_j, dtype=np.float32)
            s0_active_steps = cbf_ctrl.s0_active_steps

        if w_s0 > 0.0:
            s0_obs = w3b_mod.build_s0_stance_obs_98d(
                env.actor_obs_terms,
                ang_vel_b,
                proj_grav,
                q_c,
                qd_c,
                env.q_default,
                s0_last_action,
            )
            a_s0 = env.s0_policy.act(s0_obs)
            s0_last_action = a_s0.copy()
            q_des_s0 = np.clip(
                env.q_default + env.action_scale * a_s0,
                env.contract.joint_limits_low,
                env.contract.joint_limits_high,
            ).astype(np.float32)
            q_des = ((1.0 - w_s0) * q_des_standup + w_s0 * q_des_s0).astype(np.float32)
        else:
            q_des = q_des_standup

        therm = p21b_mod.compute_leg_vs_arm_thermal_effort_ratio_21b(q_des - q_prev_cmd, jname_to_idx)
        leg_rms_acc += float(therm["leg_rms_rad"])
        arm_rms_acc += float(therm["arm_rms_rad"])
        q_prev_cmd = q_des.copy()

        if harvest_boundary and mode_name == "p21b_soft_cbf" and (st % 25 == 0 or (0.0 < w_s0 < 1.0)):
            imu_6 = (
                float(proj_grav[0]),
                float(proj_grav[1]),
                float(proj_grav[2]),
                float(ang_vel_b[0]),
                float(ang_vel_b[1]),
                float(ang_vel_b[2]),
            )
            haz = bool(float(cur_diag.get("imu_tilt_deg", 0.0)) > 22.0 or float(cur_diag.get("pitch_rate_abs_rad_s", 0.0)) > 1.2)
            boundary_recs.append(
                BoundaryTrajectoryRecordCls(
                    track="track_b_g1",
                    seed=int(ep_seed),
                    step_idx=int(st),
                    wrench_6d=imu_6,
                    action_norm=round(float(np.linalg.norm(q_des - q_c)), 4),
                    hazard_flag=haz,
                    regime_tag="prone_soft_handoff" if posture_bucket == "prone" else "supine_soft_handoff",
                    uses_privileged_state=False,
                )
            )

        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0
        f_abs = float(np.max(np.abs(env.data.xfrc_applied[:, :3])))
        t_abs = float(np.max(np.abs(env.data.xfrc_applied[:, 3:])))
        assert f_abs == 0.0 and t_abs == 0.0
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
        if pz >= standup_min_z and tilt_deg < standup_max_tilt:
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        prev_a = a_standup

    rec_ok, hold_dur_s = evaluate_standup_hold_v16(max_hold_steps, standup_step_dt)
    final_z = float(env.data.qpos[2])
    final_tilt = float(env.get_base_state()["tilt_deg"])
    final_standing_ok = bool(final_z >= FINAL_STANDING_MIN_Z_M and final_tilt < FINAL_STANDING_MAX_TILT_DEG)

    if mode_name == "p21b_soft_cbf":
        h_trig = bool(cbf_ctrl.latched)
        h_time = round(cbf_ctrl.latch_step * standup_step_dt, 3) if cbf_ctrl.latch_step is not None else None
        aborts = int(cbf_ctrl.deblend_aborts)
        peak_alpha = round(cbf_ctrl.peak_alpha, 4)
    elif mode_name == "w3b_baseline":
        h_trig = bool(w3b_latched)
        h_time = round(w3b_latch_step * standup_step_dt, 3) if w3b_latch_step is not None else None
        aborts = 0
        peak_alpha = None
    else:
        h_trig = False
        h_time = None
        aborts = 0
        peak_alpha = None

    return {
        "seed": int(ep_seed),
        "posture_bucket": posture_bucket,
        "recovered": bool(rec_ok),
        "final_standing_6p5s": final_standing_ok,
        "handoff_triggered": h_trig,
        "handoff_time_s": h_time,
        "deblend_aborts": aborts,
        "peak_recovery_alpha": peak_alpha,
        "s0_active_steps": int(s0_active_steps),
        "max_pelvis_z_m": round(max_z, 4),
        "final_pelvis_z_m": round(final_z, 4),
        "min_tilt_deg": round(min_tilt, 2),
        "final_tilt_deg": round(final_tilt, 2),
        "hold_duration_s": round(float(hold_dur_s), 3),
        "mean_leg_step_rms_rad": round(leg_rms_acc / max(ep_max_steps, 1), 5),
        "mean_arm_step_rms_rad": round(arm_rms_acc / max(ep_max_steps, 1), 5),
        "assist_force_blind_verified_zero": bool(
            pre_step_xfrc_max_abs_n == 0.0 and pre_step_torque_max_abs_nm == 0.0 and measured_steps == ep_max_steps
        ),
        "xfrc_measured_steps": int(measured_steps),
    }, boundary_recs


def _verify_runtime_qdd_tier3_mrc(
    env: Any,
    mujoco: Any,
    jname_to_idx: Mapping[str, int],
    s0_decim_50hz: int,
    seed: int,
) -> dict[str, Any]:
    """Run runtime `SafetyConfig(tier3_mode='qdd_unbraked_damping')` E-Stop -> Crouch -> QDD passive STO check."""
    from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier

    env.reset(int(seed))
    env.data.xfrc_applied[:, :] = 0.0
    fsm = BipedalSafetyStateMachine(
        jname_to_idx,
        env.q_default,
        env.contract.joint_limits_low,
        env.contract.joint_limits_high,
        cfg=SafetyConfig(
            tier3_mode="qdd_unbraked_damping",
            squat_settle_steps=4,
            mrc_max_lin_vel=0.60,
            mrc_max_ang_vel=1.80,
            mrc_max_tilt_deg=32.0,
        ),
    )
    reached_tier2 = False
    reached_tier3 = False
    tier3_kp_zero = False
    tier3_unbraked = False
    tier3_hold_steps = 0
    start_t = float(env.data.time)

    # 300 ticks @ 50 Hz (s0_decim_50hz * model.opt.timestep = 0.020 s) = 6.00 s full physical horizon
    for step_i in range(300):
        sim_t = float(env.data.time) - start_t
        q_raw, _ = env.get_joint_state_policy_order()
        bst = env.get_base_state()
        com_xy_w = np.asarray(env.data.subtree_com[env.pelvis_bid, :2], dtype=np.float64)
        foot_xy_w = 0.5 * (
            np.asarray(env.data.xpos[env.left_foot_bid, :2], dtype=np.float64)
            + np.asarray(env.data.xpos[env.right_foot_bid, :2], dtype=np.float64)
        )
        d_xy_w = com_xy_w - foot_xy_w
        yaw = float(bst["yaw"])
        cy_b, sy_b = math.cos(yaw), math.sin(yaw)
        com_rel_b = np.array(
            [cy_b * float(d_xy_w[0]) + sy_b * float(d_xy_w[1]), -sy_b * float(d_xy_w[0]) + cy_b * float(d_xy_w[1])],
            dtype=np.float32,
        )

        sres = fsm.step(
            sim_t=sim_t,
            cmd_vel_raw=np.zeros(3, dtype=np.float32),
            q_curr=q_raw,
            base_pos=bst["pos"],
            base_lin_vel=bst["lin_vel_b"],
            base_ang_vel=bst["ang_vel_b"],
            roll_rad=float(bst["roll"]),
            pitch_rad=float(bst["pitch"]),
            com_rel_foot_xy_body=com_rel_b,
            estop_trigger=(step_i >= 10),
            estop_reason="p21b_qdd_unbraked_damping_audit",
        )
        if sres.tier == SafetyTier.TIER2_SS2_SS1_SQUAT:
            reached_tier2 = True
        if sres.tier == SafetyTier.TIER3_STO_BRAKE:
            reached_tier3 = True
            tier3_hold_steps += 1
            tier3_kp_zero = bool(float(sres.kp_scale) == 0.0 and sres.sto_active_drive_off is True)
            tier3_unbraked = bool(sres.brake_engaged is False and float(sres.kd_scale) > 0.0)

        obs_s0 = env._build_s0_actor_obs(sres.cmd_vel_safe)
        raw_a = env.s0_policy.act(obs_s0)
        env.last_action = raw_a.copy()
        q_des = sres.q_des_override if sres.q_des_override is not None else (env.q_default + env.action_scale * raw_a)
        env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp * float(sres.kp_scale)
        env.model.actuator_biasprm[env.act_ids, 1] = -(env.base_kp * float(sres.kp_scale))
        env.model.actuator_biasprm[env.act_ids, 2] = -(env.base_kd * float(sres.kd_scale))
        env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * float(sres.torque_scale)
        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0
        for _ in range(int(s0_decim_50hz)):
            mujoco.mj_step(env.model, env.data)
        env.policy_step += 1
        if reached_tier3 and tier3_hold_steps >= 25:
            break

    return {
        "seed": int(seed),
        "tier3_mode": "qdd_unbraked_damping",
        "s0_decim_50hz": int(s0_decim_50hz),
        "sim_elapsed_s": round(float(env.data.time) - start_t, 3),
        "reached_tier2_squat": reached_tier2,
        "reached_tier3_sto": reached_tier3,
        "tier3_kp_zero_verified": tier3_kp_zero,
        "tier3_unbraked_passive_kd_verified": tier3_unbraked,
        "final_pelvis_z_m": round(float(env.data.qpos[2]), 4),
        "final_tilt_deg": round(float(env.get_base_state()["tilt_deg"]), 2),
        "transitions_count": len(fsm.transitions),
    }


def _execute_eval() -> int:
    t0 = time.monotonic()
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    _ensure_deps()
    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase21b_d2a_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")

    for p in (repo_root, repo_root / "stacks" / "stack_b", repo_root / "stacks" / "jepa_lewm", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import scripts.phase20_wave3b_g1_standup_s0_handoff as w3b_mod  # noqa: E402
    import stacks.stack_b.phase21b_soft_handoff_cbf as p21b_mod  # noqa: E402
    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        RETIRED_P20_SEEDS_9000_9023,
        VAL_SEEDS_P21B_ACTIVE16,
        BoundaryTrajectoryRecord,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
        validate_boundary_trajectory_batch,
    )

    vault_integrity = assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    val_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21B_ACTIVE16, mode="val_b")
    cal_seeds = RETIRED_P20_SEEDS_9000_9023[:12]
    cal_guard = guard_phase21_eval_seeds(cal_seeds, mode="calibration_regression_only")
    assert p21b_mod.USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF_21B is False

    ckpt_item = _drive_resolve_path(
        token, [drive_root, "runs", "phase18_b_live100m", "phase18b_standup_rl.safetensors"]
    )
    ckpt_local = work_dir / "assets" / "phase18b_standup_rl.safetensors"
    got_ckpt_sha = _drive_download_file(token, ckpt_item["id"], ckpt_local, FROZEN_18B_CKPT_SHA256)

    p8_folder = _drive_resolve_path(token, [drive_root, "phase8b_inputs"], expect_folder=True)
    p8_id = p8_folder["id"]
    mjb_item = _drive_find_child(token, p8_id, "g1_phase7b_scene.mjb", is_folder=False)
    s0_contract_item = _drive_find_child(token, p8_id, "s0_contract.json", is_folder=False)
    s0_policy_item = _drive_find_child(token, p8_id, "g1_s0_policy.safetensors", is_folder=False)

    mjb_local = work_dir / "assets" / "g1_phase7b_scene.mjb"
    s0_dir = work_dir / "assets" / "s0_ckpt_w1"
    got_mjb_sha = _drive_download_file(token, mjb_item["id"], mjb_local, EXPECTED_MJB_SHA256)
    got_s0_contract_sha = _drive_download_file(
        token, s0_contract_item["id"], s0_dir / "s0_contract.json", EXPECTED_S0_CONTRACT_SHA256
    )
    got_s0_policy_sha = _drive_download_file(
        token, s0_policy_item["id"], s0_dir / "g1_s0_policy.safetensors", EXPECTED_S0_POLICY_SHA256
    )

    import mujoco  # type: ignore[import-not-found]
    import torch

    from phase13b_biomech_metrics import format_rate_wilson_95  # noqa: E402
    from phase13b_standup_rl import STANDUP_SUCCESS_PELVIS_Z_M, STANDUP_SUCCESS_TILT_DEG  # noqa: E402
    from phase16b_eval import (  # noqa: E402
        DR_FRICTIONS_16B,
        DR_MASS_SCALES_16B,
        _apply_physics_dr,
        evaluate_standup_hold_v16,
        summarize_posture_breakdown_16b,
        target_posture_for_index_16b,
    )
    from phase17b_eval import (  # noqa: E402
        _harvest_posture_targeted_suite_b_17b,
        compute_ppo_rollout_horizon_17b,
    )
    from phase18b_standup_rl import (  # noqa: E402
        STANDUP_DECIMATION_18B,
        BimodalMoEStandupACV18,
        build_actor_standup_obs_v18,
        classify_posture_bucket_imu_16b,
        compute_phase_clock_v17,
        compute_scaled_joint_target_v18,
        load_standup_checkpoint_v18,
        resolve_joint_action_scales_v18,
        resolve_nominal_stand_pose_v16,
    )
    from phase20_stats import mcnemar_exact_two_sided, wilcoxon_signed_rank  # noqa: E402
    from phase7b_g1_env import G1Phase7BEnv  # noqa: E402

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    assert fsm_sha == FROZEN_SAFETY_FSM_SHA256

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    env = G1Phase7BEnv(mjb_path=mjb_local, ckpt_dir=s0_dir, device=str(device), render_rgb=False)
    try:
        substep_dt = float(env.model.opt.timestep)
        # Preserve exact Phase 17B/18B/20 fall-harvester s0_step_dt while isolating 50 Hz decimation for QDD Tier-3 MRC
        s0_step_dt = float(env.contract.decimation) * substep_dt
        s0_decim_50hz = p21b_mod.resolve_s0_50hz_decimation_21b(substep_dt)
        standup_dec = int(STANDUP_DECIMATION_18B)
        standup_step_dt = float(standup_dec) * substep_dt
        floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        base_torso_mass = float(env.model.body_mass[env.torso_bid])
        jname_to_idx = dict(env.contract.joint_name_to_idx)
        n_j = int(env.contract.num_joints)
        imu_ang_sid = w3b_mod._find_imu_ang_vel_sensor(mujoco, env.model)
        nstate = mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

        q_stand_nom = resolve_nominal_stand_pose_v16(
            jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
        )
        action_scales = resolve_joint_action_scales_v18(jname_to_idx)

        actor_obs_dim = 3 * n_j + 9
        critic_obs_dim = actor_obs_dim + 6
        ac = BimodalMoEStandupACV18(
            actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256
        ).to(device)
        load_standup_checkpoint_v18(ac, ckpt_local, expected_sha256=FROZEN_18B_CKPT_SHA256, device=device)
        ac.eval()

        def _eval_cohort(seeds: tuple[int, ...], *, harvest_b: bool, tag: str) -> tuple[dict[str, Any], list[Any]]:
            rows_a: list[dict[str, Any]] = []
            rows_b: list[dict[str, Any]] = []
            rows_c: list[dict[str, Any]] = []
            b_pool: list[Any] = []
            zero_assist_ok = True
            tot_steps = 0

            for idx, ep_seed in enumerate(seeds):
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
                init_phys_buf = np.empty(nstate, dtype=np.float64)
                mujoco.mj_getState(env.model, env.data, init_phys_buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                common_kw = dict(
                    ep_seed=ep_seed,
                    harvest_boundary=harvest_b,
                    w3b_mod=w3b_mod,
                    p21b_mod=p21b_mod,
                    BoundaryTrajectoryRecordCls=BoundaryTrajectoryRecord,
                    init_phys_buf=init_phys_buf,
                    init_qacc_warmstart=env.data.qacc_warmstart.copy(),
                    init_mocap_pos=env.data.mocap_pos.copy(),
                    init_mocap_quat=env.data.mocap_quat.copy(),
                    init_ctrl=env.data.ctrl.copy(),
                    sq=np.asarray(sq, dtype=np.float64).copy(),
                    sqd=np.asarray(sqd, dtype=np.float64).copy(),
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
                    standup_min_z=float(STANDUP_SUCCESS_PELVIS_Z_M),
                    standup_max_tilt=float(STANDUP_SUCCESS_TILT_DEG),
                )
                ra, _ = _run_rollout_variant_21b(
                    env, mujoco, ac, q_stand_nom, action_scales, device, mode_name="standup_only", **common_kw
                )
                rb, _ = _run_rollout_variant_21b(
                    env, mujoco, ac, q_stand_nom, action_scales, device, mode_name="w3b_baseline", **common_kw
                )
                rc, recs = _run_rollout_variant_21b(
                    env, mujoco, ac, q_stand_nom, action_scales, device, mode_name="p21b_soft_cbf", **common_kw
                )
                b_pool.extend(recs)
                for rr in (ra, rb, rc):
                    zero_assist_ok = bool(zero_assist_ok and rr["assist_force_blind_verified_zero"])
                    tot_steps += int(rr["xfrc_measured_steps"])
                rows_a.append(ra)
                rows_b.append(rb)
                rows_c.append(rc)
                print(
                    f"[p21b:{tag}] seed={ep_seed} ({rc['posture_bucket']:6s}) "
                    f"| ArmA={ra['final_standing_6p5s']} ({ra['final_pelvis_z_m']:.3f}m) "
                    f"| W3B={rb['final_standing_6p5s']}@{rb['handoff_time_s']}s ({rb['final_pelvis_z_m']:.3f}m) "
                    f"| P21B_CBF={rc['final_standing_6p5s']}@{rc['handoff_time_s']}s ({rc['final_pelvis_z_m']:.3f}m, tilt={rc['final_tilt_deg']:.2f}deg)",
                    flush=True,
                )

            n_s = len(seeds)
            ba = [int(r["final_standing_6p5s"]) for r in rows_a]
            bb = [int(r["final_standing_6p5s"]) for r in rows_b]
            bc = [int(r["final_standing_6p5s"]) for r in rows_c]
            err_b = [max(0.0, 0.78 - float(r["final_pelvis_z_m"])) for r in rows_b]
            err_c = [max(0.0, 0.78 - float(r["final_pelvis_z_m"])) for r in rows_c]

            supine_c = [r for r in rows_c if r["posture_bucket"] == "supine"]
            prone_c = [r for r in rows_c if r["posture_bucket"] == "prone"]
            return {
                "seed_range": [min(seeds), max(seeds)],
                "n_seeds": n_s,
                "zero_assist_verified": zero_assist_ok,
                "xfrc_measured_steps": tot_steps,
                "arm_a_standup_only_sr": _format_wilson_safe(format_rate_wilson_95, sum(ba), n_s),
                "arm_b_w3b_baseline_sr": _format_wilson_safe(format_rate_wilson_95, sum(bb), n_s),
                "arm_c_p21b_soft_cbf_sr": _format_wilson_safe(format_rate_wilson_95, sum(bc), n_s),
                "p21b_supine_standing": f"{sum(int(r['final_standing_6p5s']) for r in supine_c)}/{len(supine_c)}",
                "p21b_prone_standing": f"{sum(int(r['final_standing_6p5s']) for r in prone_c)}/{len(prone_c)}",
                "mcnemar_p21b_vs_standup_only": mcnemar_exact_two_sided(ba, bc),
                "mcnemar_p21b_vs_w3b_baseline": mcnemar_exact_two_sided(bb, bc),
                "wilcoxon_z_deficit_p21b_vs_w3b": wilcoxon_signed_rank(err_b, err_c),
                "posture_breakdown_p21b": summarize_posture_breakdown_16b(
                    [{"posture_bucket": r["posture_bucket"], "recovered": r["final_standing_6p5s"]} for r in rows_c]
                ),
                "per_seed_p21b": rows_c,
                "per_seed_w3b": rows_b,
            }, b_pool

        val_summary, boundary_pool = _eval_cohort(VAL_SEEDS_P21B_ACTIVE16, harvest_b=True, tag="val_7900_7915")
        cal_summary, _ = _eval_cohort(cal_seeds, harvest_b=False, tag="cal_9000_9011")
        qdd_checks = [
            _verify_runtime_qdd_tier3_mrc(env, mujoco, jname_to_idx, s0_decim_50hz, s)
            for s in VAL_SEEDS_P21B_ACTIVE16[:4]
        ]
    finally:
        env.close()

    boundary_audit = validate_boundary_trajectory_batch(boundary_pool, for_world_model_training=True)
    qdd_all_ok = all(
        c["reached_tier2_squat"]
        and c["reached_tier3_sto"]
        and c["tier3_kp_zero_verified"]
        and c["tier3_unbraked_passive_kd_verified"]
        for c in qdd_checks
    )
    gate_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and got_ckpt_sha == FROZEN_18B_CKPT_SHA256
        and got_mjb_sha == EXPECTED_MJB_SHA256
        and got_s0_contract_sha == EXPECTED_S0_CONTRACT_SHA256
        and got_s0_policy_sha == EXPECTED_S0_POLICY_SHA256
        and val_summary["zero_assist_verified"]
        and cal_summary["zero_assist_verified"]
        and qdd_all_ok
        and boundary_audit["zero_vault_leak_verified"]
        and val_guard["vault_locked_clean"] is True
        and cal_guard["headline_blind_claim_permitted"] is False
        and int(val_summary["arm_c_p21b_soft_cbf_sr"]["k"]) >= int(val_summary["arm_b_w3b_baseline_sr"]["k"])
    )

    report = {
        "phase": "phase21b_d2a_g1_continuous_soft_handoff_cbf_and_qdd_mrc_val",
        "gate_ok": gate_ok,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "safety_fsm_sha256": fsm_sha,
        "frozen_standup_ckpt_sha256": got_ckpt_sha,
        "frozen_s0_policy_sha256": got_s0_policy_sha,
        "s0_contract_sha256": got_s0_contract_sha,
        "mjb_sha256": got_mjb_sha,
        "uses_privileged_pelvis_z_in_handoff": False,
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "seed_vault_integrity": vault_integrity,
        "val_seed_guard": val_guard,
        "calibration_seed_guard": cal_guard,
        "validation_7900_7915": val_summary,
        "calibration_regression_9000_9011": cal_summary,
        "qdd_unbraked_tier3_mrc_audit": {
            "all_passed": qdd_all_ok,
            "per_seed": qdd_checks,
        },
        "d4_boundary_trajectory_harvest": boundary_audit,
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if gate_ok else 1


def main() -> int:
    try:
        return _execute_eval()
    except Exception as exc:
        err = {
            "phase": "phase21b_d2a_g1_continuous_soft_handoff_cbf_and_qdd_mrc_val",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
