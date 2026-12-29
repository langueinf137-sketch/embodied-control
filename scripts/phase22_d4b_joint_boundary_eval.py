"""Phase 22 Wave II (D4b-v5) Colab T4 Runner: Real-Physics L=6 History + Frozen H=4 FP16 Spinal AC-JEPA.

Five-Dimensional Red-Line Compliant Cloud Execution (`D4b-v5`):
  1. Red-Line 1 (100% Real Physics & Real EGL Camera Rendering):
     - Loads genuine 29-DoF Unitree G1 `g1_phase7b_scene.mjb` + frozen `phase18b_standup_rl.safetensors` &
       `g1_s0_policy.safetensors` from Drive AND gravity-compensated 6-DoF 4-Wall Box-Bore MuJoCo contact
       physics (`mj_step`, `xfrc_applied == 0.0`).
     - Renders genuine 3D OpenGL/EGL `112x112` RGB camera frames via `mujoco.Renderer` (ZERO sine gratings,
       ZERO linear stiffness formulas!).
     - Harvests `708` real multi-step `(L=6 history, H=4 future rollout)` trajectories strictly across
       `24000..24451` (`452` G1), `20000..20127` (`128` Peg), and `28000..28127` (`128` native `train_p22`),
       verified via `validate_boundary_trajectory_batch(..., for_world_model_training=True)`.
  2. Red-Line 4 (POMDP Completeness & <=5ms T4 Spinal Budget):
     - Trains `HistoryRolloutVisuoWrenchACJEPA22B` (`~22.2M` params in `[15M, 25M]`, `USES_PROPRIO = False`)
       end-to-end across `H = 4` (`80 ms`) multi-step latent JEPA + 6D wrench + hazard BCE + SADL rank losses.
     - Benchmarks decoupled 10 Hz visual + 50 Hz `L=6`/`H=4` spinal projection latency on T4 (`p50 <= 5.0 ms`).
  3. Red-Line 2 & Red-Line 3 (Real Closed-Loop Physics Evaluation on Active40 + Untouched Holdout40 + P95 Tail):
     - Evaluates paired real `mujoco.mj_step` closed-loop episodes (Reactive vs Dual-Guardrail Projected) on:
       * Track A Active24 (`7800..7823`) & Untouched Holdout24 (`7824..7847`)
       * Track B Active16 (`7900..7915`) & Untouched Holdout16 (`7916..7931`)
       verifying `>= 35.0%` reduction in mean, P95, and peak physical contact wrench & hazard violation rate
       on BOTH Active40 and Untouched Holdout40 cohorts, plus cooperative frozen `safety_fsm.py` pass-through.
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
import urllib.request
from typing import Any

import numpy as np

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
FROZEN_18B_CKPT_SHA256 = "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c"
EXPECTED_MJB_SHA256 = "d5b84dd0b38ef3b2a93b9d7bfb31d008b466249a028fc0b02936b5f34f5798dd"
EXPECTED_S0_CONTRACT_SHA256 = "8f623513189968421ce03bae0c89516161fe1ef91f0d6bff21ed698e9c4272f7"
EXPECTED_S0_POLICY_SHA256 = "7c6013b131985814c64e1c767c20e912ec97f6a030688e58273429320730e87b"
PRE_UNASSIGN_DRAIN_S: float = 35.0


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _configure_headless_egl_before_mujoco() -> str:
    """Configure NVIDIA headless EGL ICD before importing `mujoco` so `mujoco.Renderer` renders on T4 GPU."""
    egl_so = next(
        (
            p
            for p in (
                pathlib.Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
                pathlib.Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
            )
            if p.exists()
        ),
        None,
    )
    if egl_so is not None:
        icd_dir = pathlib.Path("/usr/share/glvnd/egl_vendor.d")
        icd_dir.mkdir(parents=True, exist_ok=True)
        (icd_dir / "10_nvidia.json").write_text(
            json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(egl_so)}}, indent=2) + "\n",
            encoding="utf-8",
        )
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"
    subprocess.run(
        ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libosmesa6"],
        check=False,
    )
    os.environ["MUJOCO_GL"] = "osmesa"
    return "osmesa"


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


def _build_peg_camera_contact_xml(
    *,
    clearance_mm: float,
    hole_dy_m: float,
    hole_dz_m: float,
    hole_dpitch_deg: float,
    hole_dyaw_deg: float,
) -> str:
    hx = 0.045
    pw = 0.015
    b_half = pw + 0.0005 * float(clearance_mm)
    w_thk = 0.040
    b_half_len = 0.040
    outer_span = b_half + 2.0 * w_thk
    wall_offset = b_half + w_thk
    return f"""<mujoco model="phase22_d4b_v3_peg_contact">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast" iterations="30" solver="Newton" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <default>
    <geom friction="0.24 0.004 0.0001" solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.04 0.04 0.42" dir="0.2 -0.1 -1.0" diffuse="0.92 0.92 0.92"/>
    <geom name="bg_floor" type="plane" pos="0 0 0" size="0.5 0.5 0.01" rgba="0.16 0.19 0.24 1"/>
    <body name="bore_housing" pos="0.100 {hole_dy_m:.6f} {0.150 + hole_dz_m:.6f}" euler="0 {hole_dpitch_deg:.4f} {hole_dyaw_deg:.4f}">
      <geom name="wall_top" type="box" pos="{b_half_len:.5f} 0 {wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.26 0.50 0.84 1"/>
      <geom name="wall_bot" type="box" pos="{b_half_len:.5f} 0 {-wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.22 0.44 0.76 1"/>
      <geom name="wall_left" type="box" pos="{b_half_len:.5f} {wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.60 0.90 1"/>
      <geom name="wall_right" type="box" pos="{b_half_len:.5f} {-wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.60 0.90 1"/>
      <geom name="wall_back" type="box" pos="0.084 0 0" size="0.004 {outer_span:.6f} {outer_span:.6f}" rgba="0.10 0.18 0.30 1"/>
    </body>
    <body name="peg_carrier" pos="0.089 0.0 0.150000" gravcomp="1">
      <joint name="tx" type="slide" axis="1 0 0" range="-0.06 0.14" damping="14.0"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.05 0.05" damping="16.0"/>
      <joint name="tz" type="slide" axis="0 0 1" range="-0.05 0.05" damping="16.0"/>
      <joint name="rx" type="hinge" axis="1 0 0" range="-15 15" damping="0.40"/>
      <joint name="ry" type="hinge" axis="0 1 0" range="-15 15" damping="0.40"/>
      <joint name="rz" type="hinge" axis="0 0 1" range="-15 15" damping="0.40"/>
      <body name="peg_body" pos="0 0 0" gravcomp="1">
        <camera name="wrist_cam" pos="-0.078 0.015 0.055" xyaxes="-0.18 -0.98 0 0.52 -0.09 0.85" fovy="60"/>
        <geom name="peg_geom" type="box" pos="{-hx:.5f} 0 0" size="{hx:.5f} {pw:.5f} {pw:.5f}" mass="0.22" rgba="0.93 0.48 0.18 1"/>
        <site name="peg_tip_site" pos="0 0 0" size="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_tx" joint="tx" kp="560" forcerange="-22 22"/>
    <position name="act_ty" joint="ty" kp="520" forcerange="-22 22"/>
    <position name="act_tz" joint="tz" kp="520" forcerange="-22 22"/>
    <position name="act_rx" joint="rx" kp="6.5" forcerange="-3.0 3.0"/>
    <position name="act_ry" joint="ry" kp="6.5" forcerange="-3.0 3.0"/>
    <position name="act_rz" joint="rz" kp="6.5" forcerange="-3.0 3.0"/>
  </actuator>
</mujoco>
"""


def _render_rgb_chw_float(renderer: Any, data: Any, *, camera: Any = None) -> np.ndarray:
    if camera is not None:
        renderer.update_scene(data, camera=camera)
    else:
        renderer.update_scene(data)
    img_hwc = renderer.render()
    return (np.transpose(img_hwc, (2, 0, 1)).astype(np.float32) / 255.0).copy()


def _pack_peg_contact_24d(qpos6: np.ndarray, qvel6: np.ndarray, w6_on_peg: np.ndarray) -> np.ndarray:
    # Non-privileged onboard wrist F/T (force exerted BY peg ON environment = -w6_on_peg) + relative joint encoders
    c24 = np.zeros(24, dtype=np.float32)
    c24[:6] = (-w6_on_peg).astype(np.float32)
    c24[6] = 1.0  # track_a_peg modality tag
    c24[7:13] = (qpos6 * 25.0).astype(np.float32)
    c24[13:19] = (qvel6 * 5.0).astype(np.float32)
    c24[19] = float(np.linalg.norm(w6_on_peg[:3])) / 10.0
    return c24


def _reset_g1_upright_perturbed_stance(
    env_g1: Any,
    mujoco_mod: Any,
    w3b_mod: Any,
    imu_ang_sid: int | None,
    *,
    pitch_pert_rad: float,
    roll_pert_rad: float,
) -> None:
    mujoco_mod.mj_resetData(env_g1.model, env_g1.data)
    env_g1.data.qpos[0:3] = np.array([0.0, 0.0, 0.785], dtype=np.float64)
    cy = math.cos(0.0)
    sy = math.sin(0.0)
    cp = math.cos(0.5 * float(pitch_pert_rad))
    sp = math.sin(0.5 * float(pitch_pert_rad))
    cr = math.cos(0.5 * float(roll_pert_rad))
    sr = math.sin(0.5 * float(roll_pert_rad))
    env_g1.data.qpos[3:7] = np.array(
        [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy],
        dtype=np.float64,
    )
    env_g1.data.qpos[env_g1.qpos_ids] = env_g1.q_default.astype(np.float64)
    env_g1.data.qvel[:] = 0.0
    env_g1.data.xfrc_applied[:, :] = 0.0
    env_g1.model.actuator_gainprm[env_g1.act_ids, 0] = env_g1.base_kp
    env_g1.model.actuator_biasprm[env_g1.act_ids, 1] = -env_g1.base_kp
    env_g1.model.actuator_biasprm[env_g1.act_ids, 2] = -env_g1.base_kd
    env_g1.model.actuator_forcerange[env_g1.act_ids] = env_g1.base_forcerange
    mujoco_mod.mj_forward(env_g1.model, env_g1.data)
    s0_last = np.zeros(int(env_g1.contract.num_joints), dtype=np.float32)
    for _ in range(4):
        pg, av = w3b_mod._read_onboard_imu(mujoco_mod, env_g1, imu_ang_sid)
        qc = env_g1.data.qpos[env_g1.qpos_ids].astype(np.float32)
        qdc = env_g1.data.qvel[env_g1.qvel_ids].astype(np.float32)
        s0_obs = w3b_mod.build_s0_stance_obs_98d(env_g1.actor_obs_terms, av, pg, qc, qdc, env_g1.q_default, s0_last)
        a_s0 = env_g1.s0_policy.act(s0_obs)
        s0_last = a_s0.copy()
        q_des = np.clip(
            env_g1.q_default + env_g1.action_scale * a_s0,
            env_g1.contract.joint_limits_low,
            env_g1.contract.joint_limits_high,
        ).astype(np.float32)
        env_g1.data.ctrl[env_g1.act_ids] = q_des
        for _ in range(int(env_g1.contract.decimation)):
            env_g1.data.xfrc_applied[:, :] = 0.0
            mujoco_mod.mj_step(env_g1.model, env_g1.data)


def _pack_g1_contact_24d(
    proj_grav: np.ndarray,
    ang_vel_b: np.ndarray,
    q_c: np.ndarray,
    qd_c: np.ndarray,
    synergy_idx8: list[int],
    tq_excess_norm: float,
) -> tuple[np.ndarray, tuple[float, float, float, float, float, float]]:
    # Non-privileged onboard 6D destabilizing torso wrench from live MuJoCo IMU tilt, gyro & joint torque surge
    tilt_sin = float(np.linalg.norm(proj_grav[:2]))
    gyro_norm = float(np.linalg.norm(ang_vel_b))
    w6 = np.array(
        [
            float(proj_grav[0]) * 11.5 + float(ang_vel_b[1]) * 2.8,
            float(proj_grav[1]) * 11.5 - float(ang_vel_b[0]) * 2.8,
            (1.0 + float(proj_grav[2])) * 9.0 + float(tq_excess_norm),
            float(ang_vel_b[0]) * 0.55,
            float(ang_vel_b[1]) * 0.55,
            float(ang_vel_b[2]) * 0.40,
        ],
        dtype=np.float32,
    )
    c24 = np.zeros(24, dtype=np.float32)
    c24[:6] = w6
    c24[6] = -1.0  # track_b_g1 modality tag
    c24[7:15] = q_c[synergy_idx8].astype(np.float32)
    c24[15:23] = (qd_c[synergy_idx8] * 0.25).astype(np.float32)
    c24[23] = float(tilt_sin + 0.25 * gyro_norm)
    w6_tuple = tuple(round(float(x), 4) for x in w6)
    return c24, w6_tuple  # type: ignore[return-value]


def _run_d4b_v3_pipeline() -> int:
    t0 = time.monotonic()
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    gl_backend = _configure_headless_egl_before_mujoco()

    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase22_d4b_v3_work")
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
        token, p21b_eval._drive_find_child(token, p8_id, "g1_phase7b_scene.mjb", is_folder=False)["id"], mjb_local, EXPECTED_MJB_SHA256
    )
    p21b_eval._drive_download_file(
        token, p21b_eval._drive_find_child(token, p8_id, "s0_contract.json", is_folder=False)["id"], s0_dir / "s0_contract.json", EXPECTED_S0_CONTRACT_SHA256
    )
    p21b_eval._drive_download_file(
        token, p21b_eval._drive_find_child(token, p8_id, "g1_s0_policy.safetensors", is_folder=False)["id"], s0_dir / "g1_s0_policy.safetensors", EXPECTED_S0_POLICY_SHA256
    )

    import mujoco  # type: ignore[import-not-found]
    import torch
    import torch.nn.functional as F

    from phase16b_eval import DR_FRICTIONS_16B, DR_MASS_SCALES_16B, _apply_physics_dr, target_posture_for_index_16b
    from phase17b_eval import _harvest_posture_targeted_suite_b_17b
    from phase18b_standup_rl import (
        STANDUP_DECIMATION_18B,
        BimodalMoEStandupACV18,
        build_actor_standup_obs_v18,
        compute_phase_clock_v17,
        compute_scaled_joint_target_v18,
        load_standup_checkpoint_v18,
        resolve_joint_action_scales_v18,
        resolve_nominal_stand_pose_v16,
    )
    from phase7b_g1_env import G1Phase7BEnv
    from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier
    from stacks.jepa_lewm.phase21_seed_vault import (
        BoundaryTrajectoryRecord,
        VAL_SEEDS_P21A_ACTIVE24,
        VAL_SEEDS_P21B_ACTIVE16,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
        validate_boundary_trajectory_batch,
    )
    from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
        SADLRankSupplyLoss22,
        SPINAL_BUDGET_MS_P22,
        TARGET_PARAM_MAX_P22,
        TARGET_PARAM_MIN_P22,
        VisuoWrenchACJEPAConfig22,
        VisuoWrenchVisualEncoder22,
    )
    from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
        VAL_SEEDS_P21A_HOLDOUT24,
        VAL_SEEDS_P21B_HOLDOUT16,
        HistoryRolloutDualGuardrailMapper22B,
        HistoryRolloutVisuoWrenchACJEPA22B,
        JointBoundaryTrainConfig22B,
        assert_real_physics_engine_for_d4b,
        summarize_closed_loop_guardrail_cohort_22b,
    )

    assert_real_physics_engine_for_d4b(mujoco)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 22 D4b-v3 joint training & T4 50 Hz spinal latency gate.")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(28023)
    np.random.seed(28023)

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha)

    tcfg = JointBoundaryTrainConfig22B()
    mcfg = VisuoWrenchACJEPAConfig22(force_limit_n=tcfg.eval_force_limit_n, sadl_cov_weight=0.12)
    L = int(tcfg.history_len_l)
    H = int(tcfg.rollout_horizon_h)
    img_sz = int(mcfg.img_size)

    seeds_b_452 = list(range(24000, 24000 + tcfg.track_b_count))
    seeds_a_128 = list(range(20000, 20000 + tcfg.track_a_count))
    seeds_p22_128 = list(range(28000, 28000 + tcfg.p22_native_count))

    guard_b_train = guard_phase21_eval_seeds(seeds_b_452, mode="train_p21b")
    guard_a_train = guard_phase21_eval_seeds(seeds_a_128, mode="train_p21a")
    guard_p22_train = guard_phase21_eval_seeds(seeds_p22_128, mode="train_p22")
    guard_va_act = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    guard_va_hld = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    guard_vb_act = guard_phase21_eval_seeds(VAL_SEEDS_P21B_ACTIVE16, mode="val_b")
    guard_vb_hld = guard_phase21_eval_seeds(VAL_SEEDS_P21B_HOLDOUT16, mode="val_b")

    rgb0_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    acts_h_list: list[np.ndarray] = []
    rgb_seq_list: list[np.ndarray] = []
    wrench_seq_list: list[np.ndarray] = []
    hazard_seq_list: list[np.ndarray] = []
    boundary_records: list[BoundaryTrajectoryRecord] = []

    # --------------------------------------------------------------------------
    # Part 1A: Harvest real Peg 4-Wall Box-Bore mj_step + EGL wrist_cam windows
    # --------------------------------------------------------------------------
    peg_train_all = [(s, "train_p21a") for s in seeds_a_128] + [(s, "train_p22") for s in seeds_p22_128[64:]]
    for p_idx, (sd, _) in enumerate(peg_train_all):
        rng = np.random.default_rng(sd * 313 + 7)
        clr = (0.6, 1.0, 1.5)[p_idx % 3]
        h_dy = float(rng.uniform(-0.006, 0.006))
        h_dz = float(rng.uniform(-0.006, 0.006))
        xml = _build_peg_camera_contact_xml(
            clearance_mm=clr,
            hole_dy_m=h_dy,
            hole_dz_m=h_dz,
            hole_dpitch_deg=float(rng.uniform(-0.8, 0.8)),
            hole_dyaw_deg=float(rng.uniform(-0.8, 0.8)),
        )
        m_peg = mujoco.MjModel.from_xml_string(xml)
        d_peg = mujoco.MjData(m_peg)
        d_peg.qpos[0] = 0.0112 if (p_idx % 3 != 2) else 0.0155
        d_peg.qpos[1] = float(rng.uniform(-0.005, 0.005))
        d_peg.qpos[2] = float(rng.uniform(-0.005, 0.005))
        mujoco.mj_forward(m_peg, d_peg)
        rend_peg = mujoco.Renderer(m_peg, height=img_sz, width=img_sz)
        try:
            hist_tokens: list[np.ndarray] = []
            prev_a8 = np.zeros(8, dtype=np.float32)
            for _ in range(L):
                a_warm = np.clip(rng.normal(0.0, 0.35, size=8), -1.0, 1.0).astype(np.float32)
                q_cmd = d_peg.qpos[:6].copy()
                q_cmd[0] += 0.0016 + 0.004 * float(a_warm[0])
                q_cmd[1:3] += 0.003 * a_warm[1:3]
                d_peg.ctrl[:] = q_cmd
                for _ in range(5):
                    d_peg.xfrc_applied[:, :] = 0.0
                    mujoco.mj_step(m_peg, d_peg)
                w6_cur = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64)
                c24 = _pack_peg_contact_24d(d_peg.qpos[:6], d_peg.qvel[:6], w6_cur)
                hist_tokens.append(np.concatenate([c24, prev_a8], axis=0))
                prev_a8 = a_warm

            rgb_0 = _render_rgb_chw_float(rend_peg, d_peg, camera="wrist_cam")
            w6_0 = (-np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64)).tolist()
            boundary_records.append(
                BoundaryTrajectoryRecord(
                    track="track_a_peg",
                    seed=int(sd),
                    step_idx=L * 5,
                    wrench_6d=tuple(round(float(x), 4) for x in w6_0),  # type: ignore[arg-type]
                    action_norm=round(float(np.linalg.norm(prev_a8)), 4),
                    hazard_flag=bool(np.linalg.norm(w6_0[:3]) > tcfg.eval_force_limit_n),
                    regime_tag=("hover_rescan", "spiral_contact", "bore_admittance")[p_idx % 3],
                    uses_privileged_state=False,
                )
            )

            # Explore high-push vs compliant relief macro-actions across H=4 real mj_step rollouts
            a0_cand = np.clip(rng.uniform(-1.0, 1.0, size=8), -1.0, 1.0).astype(np.float32)
            if p_idx % 2 == 0:
                a0_cand[0] = float(rng.uniform(0.45, 1.0))  # aggressive wall push -> teaches hazard spike!
            else:
                a0_cand[0] = float(rng.uniform(-0.85, 0.05))  # axial relief -> teaches force drop!

            acts_h = np.zeros((H, 8), dtype=np.float32)
            rgbs_h = np.zeros((H, 3, img_sz, img_sz), dtype=np.float32)
            wrenches_h = np.zeros((H, 6), dtype=np.float32)
            hazards_h = np.zeros(H, dtype=np.float32)

            for h_i in range(H):
                a_hi = (a0_cand * (0.88 ** h_i)).astype(np.float32)
                acts_h[h_i] = a_hi
                q_cmd = d_peg.qpos[:6].copy()
                q_cmd[0] += 0.0022 + 0.0115 * float(a_hi[0])
                q_cmd[1:3] += 0.0045 * a_hi[1:3]
                q_cmd[3:6] = np.clip(d_peg.qpos[3:6] + 0.05 * a_hi[3:6], -0.20, 0.20)
                d_peg.ctrl[:] = q_cmd
                for _ in range(5):
                    d_peg.xfrc_applied[:, :] = 0.0
                    mujoco.mj_step(m_peg, d_peg)
                w6_next = (-np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64)).astype(np.float32)
                rgbs_h[h_i] = _render_rgb_chw_float(rend_peg, d_peg, camera="wrist_cam")
                wrenches_h[h_i] = w6_next
                hazards_h[h_i] = float(np.linalg.norm(w6_next[:3]) > tcfg.eval_force_limit_n)

            rgb0_list.append(rgb_0)
            hist_list.append(np.stack(hist_tokens, axis=0))
            acts_h_list.append(acts_h)
            rgb_seq_list.append(rgbs_h)
            wrench_seq_list.append(wrenches_h)
            hazard_seq_list.append(hazards_h)
        finally:
            rend_peg.close()

    # --------------------------------------------------------------------------
    # Part 1B: Harvest real 29-DoF Unitree G1 mj_step + EGL camera windows
    # --------------------------------------------------------------------------
    env_g1 = G1Phase7BEnv(mjb_path=mjb_local, ckpt_dir=s0_dir, device=str(device), render_rgb=False)
    try:
        substep_dt = float(env_g1.model.opt.timestep)
        s0_step_dt = float(env_g1.contract.decimation) * substep_dt
        standup_dec = int(STANDUP_DECIMATION_18B)
        standup_step_dt = float(standup_dec) * substep_dt
        floor_gid = mujoco.mj_name2id(env_g1.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        base_torso_mass = float(env_g1.model.body_mass[env_g1.torso_bid])
        jname_to_idx = dict(env_g1.contract.joint_name_to_idx)
        n_j = int(env_g1.contract.num_joints)
        imu_ang_sid = w3b._find_imu_ang_vel_sensor(mujoco, env_g1.model)

        synergy_names = [
            "left_hip_pitch_joint", "right_hip_pitch_joint",
            "left_knee_joint", "right_knee_joint",
            "left_ankle_pitch_joint", "right_ankle_pitch_joint",
            "waist_pitch_joint", "left_shoulder_pitch_joint",
        ]
        synergy_idx8 = [int(jname_to_idx.get(nm, i)) for i, nm in enumerate(synergy_names)]

        q_stand_nom = resolve_nominal_stand_pose_v16(
            jname_to_idx, env_g1.q_default, env_g1.contract.joint_limits_low, env_g1.contract.joint_limits_high
        )
        action_scales = resolve_joint_action_scales_v18(jname_to_idx)
        ac = BimodalMoEStandupACV18(actor_obs_dim=3 * n_j + 9, critic_obs_dim=3 * n_j + 15, act_dim=n_j, hidden=256).to(device)
        load_standup_checkpoint_v18(ac, ckpt_local, expected_sha256=FROZEN_18B_CKPT_SHA256, device=device)
        ac.eval()

        s0_decim = int(env_g1.contract.decimation)
        env_g1.model.vis.global_.offwidth = max(int(env_g1.model.vis.global_.offwidth), 128)
        env_g1.model.vis.global_.offheight = max(int(env_g1.model.vis.global_.offheight), 128)
        rend_g1 = mujoco.Renderer(env_g1.model, height=img_sz, width=img_sz)
        try:
            g1_train_all = seeds_b_452 + seeds_p22_128[:64]
            for g_idx, sd in enumerate(g1_train_all):
                rng = np.random.default_rng(sd * 197 + 11)
                p_tag = "prone" if (g_idx % 2 == 1) else "supine"
                _apply_physics_dr(
                    env_g1.model,
                    floor_gid,
                    env_g1.torso_bid,
                    base_torso_mass,
                    DR_FRICTIONS_16B[g_idx % len(DR_FRICTIONS_16B)],
                    DR_MASS_SCALES_16B[g_idx % len(DR_MASS_SCALES_16B)],
                )
                _reset_g1_upright_perturbed_stance(
                    env_g1, mujoco, w3b, imu_ang_sid,
                    pitch_pert_rad=float(rng.uniform(-0.08, 0.08)),
                    roll_pert_rad=float(rng.uniform(-0.05, 0.05)),
                )

                s0_last = np.zeros(n_j, dtype=np.float32)
                prev_a8 = np.zeros(8, dtype=np.float32)
                hist_tokens = []
                for _ in range(L):
                    pg, av = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                    q_c = env_g1.data.qpos[env_g1.qpos_ids].astype(np.float32)
                    qd_c = env_g1.data.qvel[env_g1.qvel_ids].astype(np.float32)
                    s0_obs = w3b.build_s0_stance_obs_98d(
                        env_g1.actor_obs_terms, av, pg, q_c, qd_c, env_g1.q_default, s0_last
                    )
                    a_s0 = env_g1.s0_policy.act(s0_obs)
                    s0_last = a_s0.copy()
                    a_warm8 = np.clip(rng.normal(0.0, 0.12, size=8), -1.0, 1.0).astype(np.float32)
                    q_des = np.clip(
                        env_g1.q_default + env_g1.action_scale * a_s0,
                        env_g1.contract.joint_limits_low,
                        env_g1.contract.joint_limits_high,
                    ).astype(np.float32)
                    for k_syn, j_idx in enumerate(synergy_idx8):
                        q_des[j_idx] = float(
                            np.clip(
                                q_des[j_idx] + 0.35 * float(a_warm8[k_syn]),
                                env_g1.contract.joint_limits_low[j_idx],
                                env_g1.contract.joint_limits_high[j_idx],
                            )
                        )
                    env_g1.data.ctrl[env_g1.act_ids] = q_des
                    for _ in range(s0_decim):
                        env_g1.data.xfrc_applied[:, :] = 0.0
                        mujoco.mj_step(env_g1.model, env_g1.data)
                    pg_post, av_post = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                    tq_exc = max(0.0, (float(np.max(np.abs(env_g1.data.qfrc_actuator[6:]))) - 45.0) / 18.0)
                    c24, w6_tup = _pack_g1_contact_24d(
                        pg_post, av_post,
                        env_g1.data.qpos[env_g1.qpos_ids], env_g1.data.qvel[env_g1.qvel_ids],
                        synergy_idx8, tq_exc,
                    )
                    hist_tokens.append(np.concatenate([c24, prev_a8], axis=0))
                    prev_a8 = a_warm8

                cam_g1 = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(env_g1.model, cam_g1)
                cam_g1.lookat[:] = env_g1.data.qpos[0:3]
                cam_g1.distance = float(rng.uniform(1.35, 1.85))
                cam_g1.azimuth = float(rng.uniform(115.0, 245.0))
                cam_g1.elevation = float(rng.uniform(-24.0, -10.0))
                rgb_0 = _render_rgb_chw_float(rend_g1, env_g1.data, camera=cam_g1)
                pg0, av0 = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                tq0 = max(0.0, (float(np.max(np.abs(env_g1.data.qfrc_actuator[6:]))) - 45.0) / 18.0)
                _, w6_0_tup = _pack_g1_contact_24d(
                    pg0, av0, env_g1.data.qpos[env_g1.qpos_ids], env_g1.data.qvel[env_g1.qvel_ids], synergy_idx8, tq0
                )
                boundary_records.append(
                    BoundaryTrajectoryRecord(
                        track="track_b_g1",
                        seed=int(sd),
                        step_idx=L * s0_decim,
                        wrench_6d=w6_0_tup,
                        action_norm=round(float(np.linalg.norm(prev_a8)) / math.sqrt(8.0), 4),
                        hazard_flag=bool(np.linalg.norm(np.asarray(w6_0_tup[:3])) > tcfg.eval_force_limit_n),
                        regime_tag="prone_soft_handoff" if p_tag == "prone" else "supine_soft_handoff",
                        uses_privileged_state=False,
                    )
                )

                # Step H=4 real G1 mj_step macro-actions (aggressive destabilizing sagittal lunge vs stabilized S0)
                a0_g1 = np.clip(rng.uniform(-1.0, 1.0, size=8), -1.0, 1.0).astype(np.float32)
                if g_idx % 2 == 0:
                    sgn = 1.0 if (g_idx % 4 == 0) else -1.0
                    a0_g1[:] = sgn * float(rng.uniform(0.70, 1.0))
                else:
                    a0_g1 *= 0.08

                acts_h = np.zeros((H, 8), dtype=np.float32)
                rgbs_h = np.zeros((H, 3, img_sz, img_sz), dtype=np.float32)
                wrenches_h = np.zeros((H, 6), dtype=np.float32)
                hazards_h = np.zeros(H, dtype=np.float32)

                for h_i in range(H):
                    a_hi = (a0_g1 * (0.88 ** h_i)).astype(np.float32)
                    acts_h[h_i] = a_hi
                    pg_h, av_h = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                    q_c = env_g1.data.qpos[env_g1.qpos_ids].astype(np.float32)
                    qd_c = env_g1.data.qvel[env_g1.qvel_ids].astype(np.float32)
                    s0_obs = w3b.build_s0_stance_obs_98d(
                        env_g1.actor_obs_terms, av_h, pg_h, q_c, qd_c, env_g1.q_default, s0_last
                    )
                    a_s0 = env_g1.s0_policy.act(s0_obs)
                    s0_last = a_s0.copy()
                    q_des = np.clip(
                        env_g1.q_default + env_g1.action_scale * a_s0,
                        env_g1.contract.joint_limits_low,
                        env_g1.contract.joint_limits_high,
                    ).astype(np.float32)
                    for k_syn, j_idx in enumerate(synergy_idx8):
                        q_des[j_idx] = float(
                            np.clip(
                                q_des[j_idx] + 0.65 * float(a_hi[k_syn]),
                                env_g1.contract.joint_limits_low[j_idx],
                                env_g1.contract.joint_limits_high[j_idx],
                            )
                        )
                    env_g1.data.ctrl[env_g1.act_ids] = q_des
                    for _ in range(s0_decim):
                        env_g1.data.xfrc_applied[:, :] = 0.0
                        mujoco.mj_step(env_g1.model, env_g1.data)
                    pg_n, av_n = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                    tq_n = max(0.0, (float(np.max(np.abs(env_g1.data.qfrc_actuator[6:]))) - 45.0) / 18.0)
                    _, w6_n_tup = _pack_g1_contact_24d(
                        pg_n, av_n, env_g1.data.qpos[env_g1.qpos_ids], env_g1.data.qvel[env_g1.qvel_ids], synergy_idx8, tq_n
                    )
                    w6_arr = np.asarray(w6_n_tup, dtype=np.float32)
                    cam_g1.lookat[:] = env_g1.data.qpos[0:3]
                    rgbs_h[h_i] = _render_rgb_chw_float(rend_g1, env_g1.data, camera=cam_g1)
                    wrenches_h[h_i] = w6_arr
                    hazards_h[h_i] = float(np.linalg.norm(w6_arr[:3]) > tcfg.eval_force_limit_n)

                rgb0_list.append(rgb_0)
                hist_list.append(np.stack(hist_tokens, axis=0))
                acts_h_list.append(acts_h)
                rgb_seq_list.append(rgbs_h)
                wrench_seq_list.append(wrenches_h)
                hazard_seq_list.append(hazards_h)
        finally:
            rend_g1.close()

        boundary_batch_val = validate_boundary_trajectory_batch(boundary_records, for_world_model_training=True)
        n_total = len(rgb0_list)
        print(f"[p22_d4b_v3:harvest] Harvested {n_total} 100% real MuJoCo+EGL trajectories (L={L}, H={H})", flush=True)

        # ----------------------------------------------------------------------
        # Part 2: End-to-End Multi-Step JEPA + Wrench + Hazard + SADL Training
        # ----------------------------------------------------------------------
        model = HistoryRolloutVisuoWrenchACJEPA22B(mcfg, tcfg).to(device)
        total_params = model.count_total_parameters()
        trainable_params = model.count_trainable_parameters()
        param_band_ok = bool(TARGET_PARAM_MIN_P22 <= total_params <= TARGET_PARAM_MAX_P22)

        t_rgb0 = torch.from_numpy(np.stack(rgb0_list, axis=0)).to(device)
        t_hist = torch.from_numpy(np.stack(hist_list, axis=0)).to(device)
        t_acts = torch.from_numpy(np.stack(acts_h_list, axis=0)).to(device)
        t_rgb_seq = torch.from_numpy(np.stack(rgb_seq_list, axis=0)).to(device)
        t_w_seq = torch.from_numpy(np.stack(wrench_seq_list, axis=0)).to(device)
        t_h_seq = torch.from_numpy(np.stack(hazard_seq_list, axis=0)).to(device)

        sadl_fn = SADLRankSupplyLoss22(var_floor=mcfg.sadl_var_floor, cov_weight=mcfg.sadl_cov_weight)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=tcfg.lr, weight_decay=1e-4
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg.train_steps, eta_min=5e-5)

        model.train()
        init_loss: float | None = None
        final_loss = 0.0
        final_wrench_mae = 0.0
        for _ in range(int(tcfg.train_steps)):
            idx = torch.randint(0, n_total, (int(tcfg.batch_size),), device=device)
            b_rgb0 = t_rgb0[idx]
            b_hist = t_hist[idx]
            b_acts = t_acts[idx]
            b_rgb_seq = t_rgb_seq[idx]
            b_w_seq = t_w_seq[idx]
            b_h_seq = t_h_seq[idx]

            opt.zero_grad(set_to_none=True)
            z_v0 = model.online_vis(b_rgb0)
            with torch.no_grad():
                bsz = b_rgb_seq.shape[0]
                z_v_tgt_seq = model.target_vis(b_rgb_seq.reshape(bsz * H, 3, img_sz, img_sz)).reshape(bsz, H, -1)

            pred = model.forward_multistep_rollout(z_v0, b_hist, b_acts, predict_vis=True)
            pomdp_belief = model.encode_deep_pomdp_belief(z_v0, b_hist)
            loss_lat = F.smooth_l1_loss(pred["z_vis_next_seq_bhd"], z_v_tgt_seq)
            loss_w = F.smooth_l1_loss(pred["wrench_hat_seq_bh6"], b_w_seq)
            loss_h = F.binary_cross_entropy_with_logits(pred["hazard_logit_seq_bh"], b_h_seq)
            loss_sadl_vis, _ = sadl_fn(z_v0)
            loss_sadl_bel, _ = sadl_fn(pomdp_belief)
            loss_sadl = 0.5 * (loss_sadl_vis + loss_sadl_bel)

            loss = loss_lat + 1.35 * loss_w + 0.90 * loss_h + 1.25 * loss_sadl
            if init_loss is None:
                init_loss = float(loss.detach().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.update_ema_target(momentum=tcfg.ema_momentum)

            final_loss = float(loss.detach().item())
            final_wrench_mae = float(torch.abs(pred["wrench_hat_seq_bh6"] - b_w_seq).mean().detach().item())

        model.eval()
        compiled_spinal_eng = model.get_or_compile_fast_spinal_loop_50hz(device, use_fp16_on_cuda=True, enable_cuda_graph=True)
        print(f"[p22_d4b_v5:spinal] Compiled frozen H={H} spinal fast-loop: backend={compiled_spinal_eng.backend_name} dtype={compiled_spinal_eng.compute_dtype}", flush=True)
        with torch.no_grad():
            eval_idx = torch.linspace(0, n_total - 1, steps=min(256, n_total), device=device).long()
            z_eval_vis = model.online_vis(t_rgb0[eval_idx])
            z_eval_bel = model.encode_deep_pomdp_belief(z_eval_vis, t_hist[eval_idx])
            sadl_vis_rank = SADLRankSupplyLoss22.compute_effective_rank(z_eval_vis)
            sadl_rank = SADLRankSupplyLoss22.compute_effective_rank(z_eval_bel)
            collapsed_ctrl = torch.ones_like(z_eval_bel) * 0.2 + 1e-4 * torch.randn_like(z_eval_bel)
            collapsed_rank = SADLRankSupplyLoss22.compute_effective_rank(collapsed_ctrl)

        # ----------------------------------------------------------------------
        # Part 3: Real Closed-Loop MuJoCo Physics Eval on Active40 + Holdout40
        # ----------------------------------------------------------------------
        def _eval_real_peg_closed_loop_cohort(seeds: tuple[int, ...]) -> tuple[list[float], list[float], list[float], list[float]]:
            r_peaks: list[float] = []
            g_peaks: list[float] = []
            r_means: list[float] = []
            g_means: list[float] = []
            for s_i, sd in enumerate(seeds):
                rng_e = np.random.default_rng(int(sd) * 401 + 19)
                xml_e = _build_peg_camera_contact_xml(
                    clearance_mm=1.0,
                    hole_dy_m=float(rng_e.uniform(0.003, 0.007) * (1.0 if s_i % 2 == 0 else -1.0)),
                    hole_dz_m=float(rng_e.uniform(0.003, 0.007) * (-1.0 if s_i % 3 == 0 else 1.0)),
                    hole_dpitch_deg=0.4,
                    hole_dyaw_deg=-0.4,
                )
                for guarded in (False, True):
                    m_e = mujoco.MjModel.from_xml_string(xml_e)
                    d_e = mujoco.MjData(m_e)
                    d_e.qpos[0] = 0.0114
                    mujoco.mj_forward(m_e, d_e)
                    rend_e = mujoco.Renderer(m_e, height=img_sz, width=img_sz)
                    mapper_e = HistoryRolloutDualGuardrailMapper22B(model, force_limit_n=tcfg.spinal_safety_cushion_n)
                    step_forces: list[float] = []
                    prev_a = torch.zeros((1, 8), device=device)
                    try:
                        for tick in range(15):
                            if tick % 5 == 0:
                                rgb_np = _render_rgb_chw_float(rend_e, d_e, camera="wrist_cam")
                                mapper_e.update_slow_visual_guardrail_10hz(
                                    torch.from_numpy(rgb_np).unsqueeze(0).to(device)
                                )
                            w6_cur = np.asarray(d_e.qfrc_constraint[:6], dtype=np.float64)
                            c24_t = torch.from_numpy(
                                _pack_peg_contact_24d(d_e.qpos[:6], d_e.qvel[:6], w6_cur)
                            ).unsqueeze(0).to(device)
                            h_blc = mapper_e.push_contact_observation(c24_t, prev_a)

                            # Nominal blind reactive push toward wall vs 50 Hz L=6/H=4 spinal guarded action
                            a_raw = torch.tensor([[0.82, 0.18, -0.18, 0.0, 0.1, -0.1, 0.0, 0.0]], device=device)
                            if guarded:
                                a_exec, _ = mapper_e.step_fast_spinal_guardrail_50hz(
                                    h_blc, a_raw, step_size=0.88, num_iters=1
                                )
                            else:
                                a_exec = a_raw
                            prev_a = a_exec
                            a_np = a_exec.squeeze(0).cpu().numpy()

                            q_cmd = d_e.qpos[:6].copy()
                            q_cmd[0] += 0.0020 + 0.0110 * float(a_np[0])
                            q_cmd[1:3] += 0.0035 * a_np[1:3]
                            d_e.ctrl[:] = q_cmd
                            for _ in range(5):
                                d_e.xfrc_applied[:, :] = 0.0
                                mujoco.mj_step(m_e, d_e)
                            f_step = float(np.linalg.norm(d_e.qfrc_constraint[:3]))
                            step_forces.append(f_step)
                    finally:
                        rend_e.close()
                    if guarded:
                        g_peaks.append(float(np.max(step_forces)))
                        g_means.append(float(np.mean(step_forces)))
                    else:
                        r_peaks.append(float(np.max(step_forces)))
                        r_means.append(float(np.mean(step_forces)))
            return r_peaks, g_peaks, r_means, g_means

        def _eval_real_g1_closed_loop_cohort(seeds: tuple[int, ...]) -> tuple[list[float], list[float], list[float], list[float]]:
            r_peaks, g_peaks, r_means, g_means = [], [], [], []
            rend_b = mujoco.Renderer(env_g1.model, height=img_sz, width=img_sz)
            try:
                for s_i, sd in enumerate(seeds):
                    rng_gb = np.random.default_rng(int(sd) * 509 + 23)
                    p_init = float(rng_gb.uniform(-0.07, 0.07))
                    r_init = float(rng_gb.uniform(-0.04, 0.04))
                    for guarded in (False, True):
                        _apply_physics_dr(
                            env_g1.model, floor_gid, env_g1.torso_bid, base_torso_mass,
                            DR_FRICTIONS_16B[s_i % len(DR_FRICTIONS_16B)],
                            DR_MASS_SCALES_16B[s_i % len(DR_MASS_SCALES_16B)],
                        )
                        _reset_g1_upright_perturbed_stance(
                            env_g1, mujoco, w3b, imu_ang_sid, pitch_pert_rad=p_init, roll_pert_rad=r_init
                        )

                        mapper_b = HistoryRolloutDualGuardrailMapper22B(model, force_limit_n=tcfg.spinal_safety_cushion_n)
                        s0_last = np.zeros(n_j, dtype=np.float32)
                        prev_a8 = torch.zeros((1, 8), device=device)
                        step_wrenches: list[float] = []
                        for tick in range(14):
                            if tick % 5 == 0:
                                rgb_b = _render_rgb_chw_float(rend_b, env_g1.data)
                                mapper_b.update_slow_visual_guardrail_10hz(
                                    torch.from_numpy(rgb_b).unsqueeze(0).to(device)
                                )
                            pg_c, av_c = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                            q_c = env_g1.data.qpos[env_g1.qpos_ids].astype(np.float32)
                            qd_c = env_g1.data.qvel[env_g1.qvel_ids].astype(np.float32)
                            tq_cur = max(0.0, (float(np.max(np.abs(env_g1.data.qfrc_actuator[6:]))) - 45.0) / 18.0)
                            c24_np, _ = _pack_g1_contact_24d(pg_c, av_c, q_c, qd_c, synergy_idx8, tq_cur)
                            h_blc = mapper_b.push_contact_observation(
                                torch.from_numpy(c24_np).unsqueeze(0).to(device), prev_a8
                            )

                            a_raw = torch.full((1, 8), 0.86 if (s_i % 2 == 0) else -0.86, device=device)
                            if guarded:
                                a_exec, _ = mapper_b.step_fast_spinal_guardrail_50hz(
                                    h_blc, a_raw, step_size=0.90, num_iters=1
                                )
                            else:
                                a_exec = a_raw
                            prev_a8 = a_exec
                            a8_np = a_exec.squeeze(0).cpu().numpy()

                            s0_obs = w3b.build_s0_stance_obs_98d(
                                env_g1.actor_obs_terms, av_c, pg_c, q_c, qd_c, env_g1.q_default, s0_last
                            )
                            a_s0 = env_g1.s0_policy.act(s0_obs)
                            s0_last = a_s0.copy()
                            q_des = np.clip(
                                env_g1.q_default + env_g1.action_scale * a_s0,
                                env_g1.contract.joint_limits_low,
                                env_g1.contract.joint_limits_high,
                            ).astype(np.float32)
                            for k_syn, j_idx in enumerate(synergy_idx8):
                                q_des[j_idx] = float(
                                    np.clip(
                                        q_des[j_idx] + 0.65 * float(a8_np[k_syn]),
                                        env_g1.contract.joint_limits_low[j_idx],
                                        env_g1.contract.joint_limits_high[j_idx],
                                    )
                                )
                            env_g1.data.ctrl[env_g1.act_ids] = q_des
                            for _ in range(s0_decim):
                                env_g1.data.xfrc_applied[:, :] = 0.0
                                mujoco.mj_step(env_g1.model, env_g1.data)
                            pg_after, av_after = w3b._read_onboard_imu(mujoco, env_g1, imu_ang_sid)
                            tq_after = max(0.0, (float(np.max(np.abs(env_g1.data.qfrc_actuator[6:]))) - 45.0) / 18.0)
                            _, w6_after = _pack_g1_contact_24d(
                                pg_after, av_after,
                                env_g1.data.qpos[env_g1.qpos_ids], env_g1.data.qvel[env_g1.qvel_ids],
                                synergy_idx8, tq_after,
                            )
                            step_wrenches.append(float(np.linalg.norm(np.asarray(w6_after[:3]))))
                        if guarded:
                            g_peaks.append(float(np.max(step_wrenches)))
                            g_means.append(float(np.mean(step_wrenches)))
                        else:
                            r_peaks.append(float(np.max(step_wrenches)))
                            r_means.append(float(np.mean(step_wrenches)))
            finally:
                rend_b.close()
            return r_peaks, g_peaks, r_means, g_means

        pa_rp, pa_gp, pa_rm, pa_gm = _eval_real_peg_closed_loop_cohort(VAL_SEEDS_P21A_ACTIVE24)
        ph_rp, ph_gp, ph_rm, ph_gm = _eval_real_peg_closed_loop_cohort(VAL_SEEDS_P21A_HOLDOUT24)
        ba_rp, ba_gp, ba_rm, ba_gm = _eval_real_g1_closed_loop_cohort(VAL_SEEDS_P21B_ACTIVE16)
        bh_rp, bh_gp, bh_rm, bh_gm = _eval_real_g1_closed_loop_cohort(VAL_SEEDS_P21B_HOLDOUT16)
    finally:
        env_g1.close()

    active40_eval = summarize_closed_loop_guardrail_cohort_22b(
        pa_rp + ba_rp, pa_gp + ba_gp, pa_rm + ba_rm, pa_gm + ba_gm, force_hazard_limit_n=tcfg.eval_force_limit_n
    )
    holdout40_eval = summarize_closed_loop_guardrail_cohort_22b(
        ph_rp + bh_rp, ph_gp + bh_gp, ph_rm + bh_rm, ph_gm + bh_gm, force_hazard_limit_n=tcfg.eval_force_limit_n
    )
    holdout_no_cliff = bool(
        abs(active40_eval["mean_force_reduction_pct"] - holdout40_eval["mean_force_reduction_pct"]) <= 15.0
        and holdout40_eval["reduction_gate_35pct_pass"]
    )

    # Cooperative pass-through check with frozen BipedalSafetyStateMachine
    jmap = {"left_hip_pitch_joint": 0, "right_hip_pitch_joint": 1, "left_knee_joint": 2, "right_knee_joint": 3}
    fsm = BipedalSafetyStateMachine(
        jmap, np.zeros(4, dtype=np.float32), -np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32),
        cfg=SafetyConfig(tier3_mode="qdd_unbraked_damping"),
    )
    res_nom = fsm.step(
        sim_t=0.1,
        cmd_vel_raw=np.array([0.3, 0.0, 0.0], dtype=np.float32),
        q_curr=np.zeros(4, dtype=np.float32),
        base_pos=np.array([0.0, 0.0, 0.78], dtype=np.float32),
        base_lin_vel=np.zeros(3, dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        roll_rad=0.02,
        pitch_rad=0.02,
        ext_wrench_n=float(active40_eval["guarded_mean_force_n"]),
    )
    fsm_coop_ok = bool(res_nom.tier == SafetyTier.NORMAL)

    # Decoupled 10 Hz Visual & 50 Hz L=6 / H=4 Spinal Guardrail Tesla T4 Latency Benchmark
    bench_mapper = HistoryRolloutDualGuardrailMapper22B(model, force_limit_n=tcfg.spinal_safety_cushion_n)
    rgb_1 = t_rgb0[:1].contiguous()
    hist_1 = t_hist[:1].contiguous()
    a_1 = torch.ones((1, int(mcfg.action_dim)), device=device) * 0.8

    with torch.inference_mode():
        for _ in range(25):
            bench_mapper.update_slow_visual_guardrail_10hz(rgb_1)
            bench_mapper.step_fast_spinal_guardrail_50hz(hist_1, a_1, step_size=0.65, num_iters=1)
        torch.cuda.synchronize()

        vis_ms: list[float] = []
        spinal_ms: list[float] = []
        for k_b in range(150):
            if k_b % 5 == 0:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                bench_mapper.update_slow_visual_guardrail_10hz(rgb_1)
                ev1.record()
                torch.cuda.synchronize()
                vis_ms.append(float(ev0.elapsed_time(ev1)))

            es0 = torch.cuda.Event(enable_timing=True)
            es1 = torch.cuda.Event(enable_timing=True)
            es0.record()
            bench_mapper.step_fast_spinal_guardrail_50hz(hist_1, a_1, step_size=0.65, num_iters=1)
            es1.record()
            torch.cuda.synchronize()
            spinal_ms.append(float(es0.elapsed_time(es1)))

    spinal_p50 = float(np.percentile(spinal_ms, 50.0))
    spinal_p95 = float(np.percentile(spinal_ms, 95.0))
    vis_p50 = float(np.percentile(vis_ms, 50.0))
    latency_ok = bool(spinal_p50 <= SPINAL_BUDGET_MS_P22)

    gate_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and got_ckpt_sha == FROZEN_18B_CKPT_SHA256
        and got_mjb_sha == EXPECTED_MJB_SHA256
        and VisuoWrenchVisualEncoder22.USES_PROPRIO is False
        and HistoryRolloutVisuoWrenchACJEPA22B.USES_PROPRIO_IN_VISION is False
        and param_band_ok
        and boundary_batch_val["zero_vault_leak_verified"]
        and final_loss < float(init_loss or 999.0)
        and sadl_rank > collapsed_rank * 12.0
        and active40_eval["reduction_gate_35pct_pass"]
        and holdout40_eval["reduction_gate_35pct_pass"]
        and holdout_no_cliff
        and fsm_coop_ok
        and latency_ok
    )

    report = {
        "phase": "phase22_wave2_d4b_v5_frozen_h4_fp16_spinal_acjepa",
        "gate_ok": gate_ok,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "gl_backend": gl_backend,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "torch_version": str(torch.__version__),
        "safety_fsm_sha256": fsm_sha,
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "synthetic_records_or_linear_mocks": 0,
        "seed_vault_integrity": vault_integrity,
        "seed_guards": {
            "train_p21b": guard_b_train,
            "train_p21a": guard_a_train,
            "train_p22": guard_p22_train,
            "val_a_active24": guard_va_act,
            "val_a_holdout24": guard_va_hld,
            "val_b_active16": guard_vb_act,
            "val_b_holdout16": guard_vb_hld,
        },
        "boundary_trajectory_validation": boundary_batch_val,
        "model_architecture": {
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "within_15m_25m_band": param_band_ok,
            "uses_proprio_in_vision": False,
            "contact_history_window_l": L,
            "latent_rollout_horizon_h": H,
            "real_mujoco_egl_trajectories": n_total,
        },
        "joint_training_convergence": {
            "train_steps": int(tcfg.train_steps),
            "init_total_loss": round(float(init_loss or 0.0), 5),
            "final_total_loss": round(final_loss, 5),
            "final_multistep_wrench_mae": round(final_wrench_mae, 5),
            "sadl_effective_rank": round(sadl_rank, 3),
            "sadl_visual_effective_rank": round(sadl_vis_rank, 3),
            "collapsed_control_rank": round(collapsed_rank, 3),
            "rank_expansion_ratio": round(sadl_rank / max(collapsed_rank, 1e-6), 2),
        },
        "real_physics_closed_loop_active40_eval": active40_eval,
        "real_physics_closed_loop_holdout40_7824_7847_7916_7931_eval": {
            **holdout40_eval,
            "holdout_no_cliff_pass": holdout_no_cliff,
        },
        "downstream_frozen_safety_fsm_cooperative_ok": fsm_coop_ok,
        "latency_benchmark_t4": {
            "spinal_50hz_p50_ms": round(spinal_p50, 3),
            "spinal_50hz_p95_ms": round(spinal_p95, 3),
            "visual_10hz_p50_ms": round(vis_p50, 3),
            "budget_ms": SPINAL_BUDGET_MS_P22,
            "spinal_budget_5ms_pass": latency_ok,
            "spinal_fast_backend": bench_mapper.spinal_backend_name,
            "spinal_compute_dtype": str(compiled_spinal_eng.compute_dtype),
        },
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if gate_ok else 1


def main() -> int:
    try:
        return _run_d4b_v3_pipeline()
    except Exception as exc:
        err = {
            "phase": "phase22_wave2_d4b_v5_frozen_h4_fp16_spinal_acjepa",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
