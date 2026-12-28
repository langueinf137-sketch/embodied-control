"""Phase 20 Wave 3B Track B Real Unitree G1 Stand-Up -> S0 Steady-Balance Handoff Blind Eval (seeds >= 9000).

Resolves the Phase 20 Wave 2B red-team finding (12/12 blind stand-up recovery >= 1.40 s, but 11/12
drifted below 0.72 m / 9/12 below 0.50 m by the 6.5 s episode end) WITHOUT retraining any weights:
  - Runs paired A/B evaluation across the exact 12 disjoint Phase 20 blind seeds (9000..9011, 6 supine + 6 prone)
    on standard CPU float64 MuJoCo (`g1_phase7b_scene.mjb`) with `xfrc_applied == 0.0` asserted every step
    and exact `mjSTATE_FULLPHYSICS` + `qacc_warmstart` snapshot isolation so Arm A reproduces Wave 2B bit-for-bit
    and Arm B starts from bit-identical physics state.
  - Arm A (`wave2b_standup_only`): Frozen 100M `BimodalMoEStandupACV18` (`phase18b_standup_rl.safetensors`).
  - Arm B (`wave3b_standup_to_s0_handoff`): Non-privileged 2-link analytical leg forward kinematics + causal EMA
    onboard IMU upright detector (`USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF = False`) triggering a C1 cosine bumpless
    transfer (0.32 s / 16 steps) from `BimodalMoEStandupACV18` into the frozen 98D `g1_s0_policy.safetensors`
    zero-velocity stance controller.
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

BLIND_SEEDS_P20_WAVE3B: tuple[int, ...] = tuple(range(9000, 9012))
USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF: bool = False

# Calibrated 100% non-privileged 2-link leg FK + causal-EMA onboard IMU upright handoff gate
G1_THIGH_LEN_M: float = 0.30
G1_SHANK_LEN_M: float = 0.30
G1_PELVIS_ANKLE_VERT_OFFSET_M: float = 0.18

HANDOFF_IMU_MAX_TILT_DEG: float = 24.0
HANDOFF_IMU_GYRO_EMA_ALPHA: float = 0.35
HANDOFF_IMU_MAX_GYRO_NORM_RAD_S: float = 4.50
HANDOFF_MIN_FK_SUPPORT_Z_M: float = 0.64
HANDOFF_MIN_FK_BOTH_LEGS_Z_M: float = 0.54
HANDOFF_READY_CONSECUTIVE_STEPS: int = 4   # 0.08 s @ 50 Hz once FK>=0.64m & tilt<=24deg
HANDOFF_COSINE_BLEND_STEPS: int = 16       # 0.32 s C1 cosine bumpless blend

FINAL_STANDING_MIN_Z_M: float = 0.72
FINAL_STANDING_MAX_TILT_DEG: float = 25.0

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"


def estimate_non_privileged_leg_fk_heights_m(
    proj_grav_3d: np.ndarray,
    q_policy_order: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
) -> tuple[float, float]:
    """Estimate (left_leg_z_m, right_leg_z_m) strictly from onboard joint encoders + IMU gravity projection."""
    pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
    q = np.asarray(q_policy_order, dtype=np.float64)
    cos_tilt = max(0.0, float(np.clip(-pg[2], -1.0, 1.0)))

    lhp = float(q[int(joint_name_to_idx["left_hip_pitch_joint"])])
    lhr = float(q[int(joint_name_to_idx["left_hip_roll_joint"])]) if "left_hip_roll_joint" in joint_name_to_idx else 0.0
    lkn = float(q[int(joint_name_to_idx["left_knee_joint"])])

    rhp = float(q[int(joint_name_to_idx["right_hip_pitch_joint"])])
    rhr = float(q[int(joint_name_to_idx["right_hip_roll_joint"])]) if "right_hip_roll_joint" in joint_name_to_idx else 0.0
    rkn = float(q[int(joint_name_to_idx["right_knee_joint"])])

    z_left = (
        G1_THIGH_LEN_M * math.cos(lhp)
        + G1_SHANK_LEN_M * math.cos(lhp + lkn)
        + G1_PELVIS_ANKLE_VERT_OFFSET_M
    ) * max(0.0, math.cos(lhr)) * cos_tilt
    z_right = (
        G1_THIGH_LEN_M * math.cos(rhp)
        + G1_SHANK_LEN_M * math.cos(rhp + rkn)
        + G1_PELVIS_ANKLE_VERT_OFFSET_M
    ) * max(0.0, math.cos(rhr)) * cos_tilt
    return float(max(0.0, z_left)), float(max(0.0, z_right))


def is_non_privileged_upright_ready(
    proj_grav_3d: np.ndarray,
    ang_vel_b_3d: np.ndarray,
    q_policy_order: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
    *,
    max_tilt_deg: float = HANDOFF_IMU_MAX_TILT_DEG,
    max_gyro_rad_s: float = HANDOFF_IMU_MAX_GYRO_NORM_RAD_S,
    min_fk_support_z_m: float = HANDOFF_MIN_FK_SUPPORT_Z_M,
    min_fk_both_legs_z_m: float = HANDOFF_MIN_FK_BOTH_LEGS_Z_M,
) -> tuple[bool, dict[str, float]]:
    """Pure onboard IMU + 29-DoF encoder 2-link FK stance readiness check (ZERO privileged pelvis_z / world pos)."""
    pg = np.asarray(proj_grav_3d, dtype=np.float64).reshape(3)
    wb = np.asarray(ang_vel_b_3d, dtype=np.float64).reshape(3)

    imu_tilt_deg = math.degrees(math.acos(float(np.clip(-pg[2], -1.0, 1.0))))
    gyro_norm = float(np.linalg.norm(wb))
    z_left, z_right = estimate_non_privileged_leg_fk_heights_m(pg, q_policy_order, joint_name_to_idx)
    fk_support_z = max(z_left, z_right)
    fk_both_z = min(z_left, z_right)

    ready = bool(
        imu_tilt_deg <= float(max_tilt_deg)
        and gyro_norm <= float(max_gyro_rad_s)
        and fk_support_z >= float(min_fk_support_z_m)
        and fk_both_z >= float(min_fk_both_legs_z_m)
    )
    return ready, {
        "imu_tilt_deg": round(imu_tilt_deg, 3),
        "gyro_norm_rad_s": round(gyro_norm, 3),
        "fk_support_z_m": round(fk_support_z, 4),
        "fk_both_legs_z_m": round(fk_both_z, 4),
    }


def cosine_blend_weight(step_since_latch: int, blend_steps: int = HANDOFF_COSINE_BLEND_STEPS) -> float:
    """Smooth C1 cosine ramp in [0.0, 1.0] across `blend_steps` control ticks."""
    if blend_steps <= 0 or step_since_latch >= blend_steps:
        return 1.0
    if step_since_latch < 0:
        return 0.0
    u = float(step_since_latch + 1) / float(blend_steps)
    return float(0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u)))))


def build_s0_stance_obs_98d(
    actor_obs_terms: list[str],
    ang_vel_b: np.ndarray,
    proj_grav: np.ndarray,
    q_c: np.ndarray,
    qd_c: np.ndarray,
    q_default: np.ndarray,
    s0_last_action: np.ndarray,
) -> np.ndarray:
    """Assemble 98D S0 observation vector using strictly onboard IMU + joint encoders + zero-vel command."""
    parts: list[np.ndarray] = []
    cmd_zero = np.zeros(3, dtype=np.float32)
    phase_zero = np.zeros(2, dtype=np.float32)
    for term in actor_obs_terms:
        if term == "base_ang_vel":
            parts.append(np.asarray(ang_vel_b, dtype=np.float32).reshape(3))
        elif term == "projected_gravity":
            parts.append(np.asarray(proj_grav, dtype=np.float32).reshape(3))
        elif term == "command":
            parts.append(cmd_zero)
        elif term == "phase":
            parts.append(phase_zero)
        elif term == "joint_pos":
            parts.append((np.asarray(q_c, dtype=np.float32) - np.asarray(q_default, dtype=np.float32)))
        elif term == "joint_vel":
            parts.append(np.asarray(qd_c, dtype=np.float32))
        elif term == "actions":
            parts.append(np.asarray(s0_last_action, dtype=np.float32))
        else:
            raise ValueError(f"Unsupported S0 actor_obs term: {term}")
    obs = np.concatenate(parts, axis=0).astype(np.float32)
    if obs.shape != (98,):
        raise ValueError(f"Expected 98D S0 actor_obs, got {obs.shape}")
    return obs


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


def _find_imu_ang_vel_sensor(mujoco: Any, model: Any) -> int | None:
    for sid in range(int(model.nsensor)):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
        if nm and nm.split("/")[-1] == "imu_ang_vel":
            return int(sid)
    return None


def _read_onboard_imu(mujoco: Any, env: Any, imu_ang_sid: int | None) -> tuple[np.ndarray, np.ndarray]:
    quat = np.asarray(env.data.qpos[3:7], dtype=np.float64)
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    rot = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
    if imu_ang_sid is not None:
        adr = int(env.model.sensor_adr[imu_ang_sid])
        dim = int(env.model.sensor_dim[imu_ang_sid])
        ang_vel_b = np.asarray(env.data.sensordata[adr : adr + dim], dtype=np.float32).copy()
    else:
        ang_vel_b = np.asarray(env.data.qvel[3:6], dtype=np.float32).copy()
    return proj_grav, ang_vel_b


def _run_rollout_cpu_f64(
    env: Any,
    mujoco: Any,
    ac: Any,
    q_stand_nom: np.ndarray,
    action_scales: np.ndarray,
    device: Any,
    *,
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
    enable_s0_handoff: bool,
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
) -> dict[str, Any]:
    # Restore exact full-physics + warmstart snapshot so Arm A matches Wave 2B bit-for-bit and Arm B starts identical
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
    jname_to_idx = dict(env.contract.joint_name_to_idx)
    prev_a = np.zeros(n_j, dtype=np.float32)
    s0_last_action = np.zeros(n_j, dtype=np.float32)
    ep_max_steps, _ = compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=1)

    max_z = float(env.data.qpos[2])
    min_tilt = float(env.get_base_state()["tilt_deg"])
    hold_steps = 0
    max_hold_steps = 0
    pre_step_xfrc_max_abs_n = 0.0
    pre_step_torque_max_abs_nm = 0.0
    measured_steps = 0

    gyro_ema_3d: np.ndarray | None = None
    ready_streak = 0
    max_ready_streak = 0
    peak_fk_support_z = 0.0
    peak_fk_both_z = 0.0
    min_upright_gyro = 999.0
    handoff_latched = False
    handoff_step: int | None = None
    blend_idx = 0
    s0_active_steps = 0

    for st in range(ep_max_steps):
        phase = compute_phase_clock_v17(st, standup_step_dt)
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = env.data.qvel[3:6].astype(np.float32)
        proj_grav, ang_vel_b = _read_onboard_imu(mujoco, env, imu_ang_sid)

        if gyro_ema_3d is None:
            gyro_ema_3d = ang_vel_b.astype(np.float64).copy()
        else:
            a_ema = HANDOFF_IMU_GYRO_EMA_ALPHA
            gyro_ema_3d = a_ema * ang_vel_b.astype(np.float64) + (1.0 - a_ema) * gyro_ema_3d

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

        is_rdy, rdy_diag = is_non_privileged_upright_ready(
            proj_grav, gyro_ema_3d, q_c, jname_to_idx
        )
        peak_fk_support_z = max(peak_fk_support_z, float(rdy_diag["fk_support_z_m"]))
        peak_fk_both_z = max(peak_fk_both_z, float(rdy_diag["fk_both_legs_z_m"]))
        if float(rdy_diag["imu_tilt_deg"]) <= HANDOFF_IMU_MAX_TILT_DEG:
            min_upright_gyro = min(min_upright_gyro, float(rdy_diag["gyro_norm_rad_s"]))

        if enable_s0_handoff and not handoff_latched:
            if is_rdy:
                ready_streak += 1
                max_ready_streak = max(max_ready_streak, ready_streak)
                if ready_streak >= HANDOFF_READY_CONSECUTIVE_STEPS:
                    handoff_latched = True
                    handoff_step = st
                    blend_idx = 0
                    s0_last_action = np.zeros(n_j, dtype=np.float32)
            else:
                ready_streak = 0
        else:
            if is_rdy:
                ready_streak += 1
                max_ready_streak = max(max_ready_streak, ready_streak)
            else:
                ready_streak = 0

        if enable_s0_handoff and handoff_latched:
            s0_obs = build_s0_stance_obs_98d(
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
            w_s0 = cosine_blend_weight(blend_idx, HANDOFF_COSINE_BLEND_STEPS)
            q_des = ((1.0 - w_s0) * q_des_standup + w_s0 * q_des_s0).astype(np.float32)
            blend_idx += 1
            s0_active_steps += 1
        else:
            q_des = q_des_standup

        env.data.ctrl[env.act_ids] = q_des
        env.data.xfrc_applied[:, :] = 0.0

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
        if pz >= standup_min_z and tilt_deg < standup_max_tilt:
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        prev_a = a_standup

    rec_ok, hold_dur_s = evaluate_standup_hold_v16(max_hold_steps, standup_step_dt)
    final_z = float(env.data.qpos[2])
    final_tilt = float(env.get_base_state()["tilt_deg"])
    final_standing_ok = bool(
        final_z >= FINAL_STANDING_MIN_Z_M and final_tilt < FINAL_STANDING_MAX_TILT_DEG
    )
    return {
        "posture_bucket": posture_bucket,
        "recovered": bool(rec_ok),
        "final_standing_6p5s": final_standing_ok,
        "handoff_triggered": bool(handoff_latched),
        "handoff_time_s": round(handoff_step * standup_step_dt, 3) if handoff_step is not None else None,
        "s0_active_steps": int(s0_active_steps),
        "max_ready_streak": int(max_ready_streak),
        "peak_fk_support_z_m": round(peak_fk_support_z, 4),
        "peak_fk_both_legs_z_m": round(peak_fk_both_z, 4),
        "min_upright_gyro_rad_s": round(min_upright_gyro, 3) if min_upright_gyro < 900.0 else None,
        "max_pelvis_z_m": round(max_z, 4),
        "final_pelvis_z_m": round(final_z, 4),
        "min_tilt_deg": round(min_tilt, 2),
        "final_tilt_deg": round(final_tilt, 2),
        "max_hold_steps": int(max_hold_steps),
        "hold_duration_s": round(float(hold_dur_s), 3),
        "assist_force_blind_verified_zero": bool(
            pre_step_xfrc_max_abs_n == 0.0 and pre_step_torque_max_abs_nm == 0.0 and measured_steps == ep_max_steps
        ),
        "pre_step_xfrc_max_abs_n": round(pre_step_xfrc_max_abs_n, 9),
        "pre_step_xfrc_torque_max_abs_nm": round(pre_step_torque_max_abs_nm, 9),
        "applied_assist_force_max_n": 0.0,
        "xfrc_measured_steps": int(measured_steps),
    }


def _execute_eval() -> int:
    t0 = time.monotonic()
    assert min(BLIND_SEEDS_P20_WAVE3B) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    assert USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF is False

    _ensure_deps()
    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase20_wave3b_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")

    for p in (repo_root / "stacks" / "stack_b", repo_root / "stacks" / "jepa_lewm", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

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
    from phase13b_standup_rl import (  # noqa: E402
        STANDUP_SUCCESS_PELVIS_Z_M,
        STANDUP_SUCCESS_TILT_DEG,
    )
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
    from phase20_stats import (  # noqa: E402
        assert_phase20_blind_seeds,
        mcnemar_exact_two_sided,
        wilcoxon_signed_rank,
    )
    from phase7b_g1_env import G1Phase7BEnv  # noqa: E402

    assert_phase20_blind_seeds(BLIND_SEEDS_P20_WAVE3B)
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    if fsm_sha != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(f"safety_fsm.py SHA mismatch: {fsm_sha} != {FROZEN_SAFETY_FSM_SHA256}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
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
        imu_ang_sid = _find_imu_ang_vel_sensor(mujoco, env.model)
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

        arm_a_rows: list[dict[str, Any]] = []
        arm_b_rows: list[dict[str, Any]] = []
        all_zero_assist = True
        max_xfrc_n = 0.0
        max_xfrc_nm = 0.0
        tot_xfrc_steps = 0

        for idx, ep_seed in enumerate(BLIND_SEEDS_P20_WAVE3B):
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
            init_qacc_warmstart = env.data.qacc_warmstart.copy()
            init_mocap_pos = env.data.mocap_pos.copy()
            init_mocap_quat = env.data.mocap_quat.copy()
            init_ctrl = env.data.ctrl.copy()

            common_kw = dict(
                init_phys_buf=init_phys_buf,
                init_qacc_warmstart=init_qacc_warmstart,
                init_mocap_pos=init_mocap_pos,
                init_mocap_quat=init_mocap_quat,
                init_ctrl=init_ctrl,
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

            ra = _run_rollout_cpu_f64(
                env, mujoco, ac, q_stand_nom, action_scales, device, enable_s0_handoff=False, **common_kw
            )
            rb = _run_rollout_cpu_f64(
                env, mujoco, ac, q_stand_nom, action_scales, device, enable_s0_handoff=True, **common_kw
            )

            for rr in (ra, rb):
                all_zero_assist = bool(all_zero_assist and rr["assist_force_blind_verified_zero"])
                max_xfrc_n = max(max_xfrc_n, float(rr["pre_step_xfrc_max_abs_n"]))
                max_xfrc_nm = max(max_xfrc_nm, float(rr["pre_step_xfrc_torque_max_abs_nm"]))
                tot_xfrc_steps += int(rr["xfrc_measured_steps"])

            arm_a_rows.append({"seed": ep_seed, **ra})
            arm_b_rows.append({"seed": ep_seed, **rb})
            print(
                f"[p20_w3b] seed={ep_seed} ({rb['posture_bucket']}) "
                f"| ArmA fin_z={ra['final_pelvis_z_m']:.3f}m hold={ra['hold_duration_s']:.2f}s stand6p5={ra['final_standing_6p5s']} "
                f"streak={ra['max_ready_streak']} fk=({ra['peak_fk_support_z_m']:.2f},{ra['peak_fk_both_legs_z_m']:.2f}) "
                f"| ArmB(S0@{rb['handoff_time_s']}s) fin_z={rb['final_pelvis_z_m']:.3f}m tilt={rb['final_tilt_deg']:.2f}deg hold={rb['hold_duration_s']:.2f}s stand6p5={rb['final_standing_6p5s']}",
                flush=True,
            )
    finally:
        env.close()

    n_tot = len(BLIND_SEEDS_P20_WAVE3B)
    rec_a = sum(1 for r in arm_a_rows if r["recovered"])
    rec_b = sum(1 for r in arm_b_rows if r["recovered"])
    fin_a_bools = [int(r["final_standing_6p5s"]) for r in arm_a_rows]
    fin_b_bools = [int(r["final_standing_6p5s"]) for r in arm_b_rows]
    fin_a_k = sum(fin_a_bools)
    fin_b_k = sum(fin_b_bools)
    handoff_k = sum(1 for r in arm_b_rows if r["handoff_triggered"])

    # Height deficit below 0.78m nominal pelvis height: (0.78 - final_z) error reduction
    err_a = [max(0.0, 0.78 - float(r["final_pelvis_z_m"])) for r in arm_a_rows]
    err_b = [max(0.0, 0.78 - float(r["final_pelvis_z_m"])) for r in arm_b_rows]

    mcnemar_fin = mcnemar_exact_two_sided(fin_a_bools, fin_b_bools)
    wilcoxon_fin_z = wilcoxon_signed_rank(err_a, err_b)

    zero_trust_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and got_ckpt_sha == FROZEN_18B_CKPT_SHA256
        and got_mjb_sha == EXPECTED_MJB_SHA256
        and got_s0_contract_sha == EXPECTED_S0_CONTRACT_SHA256
        and got_s0_policy_sha == EXPECTED_S0_POLICY_SHA256
        and all_zero_assist
        and max_xfrc_n == 0.0
        and max_xfrc_nm == 0.0
        and tot_xfrc_steps > 0
        and actor_obs_dim == 96
        and USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF is False
    )

    report = {
        "phase": "phase20_wave3b_g1_standup_to_s0_handoff_blind_9000plus",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "safety_fsm_sha256": fsm_sha,
        "frozen_standup_ckpt_sha256": got_ckpt_sha,
        "frozen_s0_policy_sha256": got_s0_policy_sha,
        "s0_contract_sha256": got_s0_contract_sha,
        "mjb_sha256": got_mjb_sha,
        "standup_actor_obs_dim": actor_obs_dim,
        "s0_actor_obs_dim": 98,
        "uses_privileged_pelvis_z_in_handoff": USES_PRIVILEGED_PELVIS_Z_IN_HANDOFF,
        "handoff_gate_config": {
            "max_tilt_deg": HANDOFF_IMU_MAX_TILT_DEG,
            "gyro_ema_alpha": HANDOFF_IMU_GYRO_EMA_ALPHA,
            "max_gyro_rad_s": HANDOFF_IMU_MAX_GYRO_NORM_RAD_S,
            "min_fk_support_z_m": HANDOFF_MIN_FK_SUPPORT_Z_M,
            "min_fk_both_legs_z_m": HANDOFF_MIN_FK_BOTH_LEGS_Z_M,
            "ready_consecutive_steps": HANDOFF_READY_CONSECUTIVE_STEPS,
            "cosine_blend_steps": HANDOFF_COSINE_BLEND_STEPS,
        },
        "blind_seed_range": [min(BLIND_SEEDS_P20_WAVE3B), max(BLIND_SEEDS_P20_WAVE3B)],
        "blind_seed_count": n_tot,
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "assist_force_blind_verified_zero": all_zero_assist,
        "pre_step_xfrc_max_abs_n": max_xfrc_n,
        "pre_step_xfrc_torque_max_abs_nm": max_xfrc_nm,
        "xfrc_measured_steps": tot_xfrc_steps,
        "arm_a_standup_only": {
            "recovered_count": rec_a,
            "recovery_wilson95": format_rate_wilson95_safe(format_rate_wilson_95, rec_a, n_tot),
            "final_standing_6p5s_count": fin_a_k,
            "final_standing_6p5s_wilson95": format_rate_wilson95_safe(format_rate_wilson_95, fin_a_k, n_tot),
            "mean_final_pelvis_z_m": round(float(np.mean([r["final_pelvis_z_m"] for r in arm_a_rows])), 4),
            "mean_hold_duration_s": round(float(np.mean([r["hold_duration_s"] for r in arm_a_rows])), 3),
            "posture_breakdown": summarize_posture_breakdown_16b(arm_a_rows),
            "per_seed_rows": arm_a_rows,
        },
        "arm_b_standup_to_s0_handoff": {
            "handoff_triggered_count": handoff_k,
            "recovered_count": rec_b,
            "recovery_wilson95": format_rate_wilson95_safe(format_rate_wilson_95, rec_b, n_tot),
            "final_standing_6p5s_count": fin_b_k,
            "final_standing_6p5s_wilson95": format_rate_wilson95_safe(format_rate_wilson_95, fin_b_k, n_tot),
            "mean_final_pelvis_z_m": round(float(np.mean([r["final_pelvis_z_m"] for r in arm_b_rows])), 4),
            "mean_hold_duration_s": round(float(np.mean([r["hold_duration_s"] for r in arm_b_rows])), 3),
            "posture_breakdown": summarize_posture_breakdown_16b(arm_b_rows),
            "per_seed_rows": arm_b_rows,
        },
        "paired_mcnemar_final_standing_6p5s": mcnemar_fin,
        "paired_wilcoxon_final_z_deficit": wilcoxon_fin_z,
        "zero_trust_ok": zero_trust_ok,
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if zero_trust_ok else 1


def format_rate_wilson95_safe(fn: Any, k: int, n: int) -> Any:
    return fn(int(k), int(n))


def main() -> int:
    try:
        return _execute_eval()
    except Exception as exc:
        err_report = {
            "phase": "phase20_wave3b_g1_standup_to_s0_handoff_blind_9000plus",
            "zero_trust_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err_report, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
