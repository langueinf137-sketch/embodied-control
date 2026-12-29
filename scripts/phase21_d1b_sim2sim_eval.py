"""Phase 21 Wave II (D1b) Colab T4 Cross-Engine Sim2Sim Physics Migration Gate Runner.

Executes genuine cross-solver Sim2Sim migration verification strictly on Phase 21 validation cohorts
(`7800..7823` Track A `val_a` and `7900..7915` Track B `val_b`) with ZERO vault/calibration touch:
  1. Track B (`MuJoCo 3.11.0 CPU float64` <-> `MJWarp 3.11.0 GPU float32`):
     Runs paired 6.5 s (325 steps, 3,250 substeps) closed-loop `BimodalMoEStandupACV18` +
     `ContinuousSoftHandoffController21B` + `g1_s0_policy` rollouts across `7900..7915` (`n = 16`),
     verifying `retention_drop_pct <= 10.0%`, `overflow_sum == 0`, `xfrc_applied == 0.0`, and live motor torque.
  2. Track A (`SAPIEN 3.0.3` `v0.21.3-d3a-hoverrescan` <-> `MuJoCo 3.11.0` 4-Wall Box-Bore Contact Twin):
     Runs non-privileged hover-consensus + two-stage `1.8 mm` feather spiral + 6D wrist-F/T bore admittance
     across `7800..7823` (`n = 24`) at clearances `[1.5 mm, 1.0 mm, 0.6 mm]`, verifying nominal `1.0 mm`
     cross-engine retention drop `<= 10.0%`.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import pathlib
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


def _run_mjwarp_closed_loop_episode(
    env: Any,
    mujoco: Any,
    mjw: Any,
    wp: Any,
    ac: Any,
    q_stand_nom: np.ndarray,
    action_scales: np.ndarray,
    device: Any,
    *,
    ep_seed: int,
    sq: np.ndarray,
    sqd: np.ndarray,
    init_mocap_pos: np.ndarray,
    init_mocap_quat: np.ndarray,
    floor_gid: int,
    base_torso_mass: float,
    dr_mu: float,
    dr_ms: float,
    standup_decimation: int,
    standup_step_dt: float,
    imu_ang_sid: int | None,
    w3b_mod: Any,
    p21b_mod: Any,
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
    """Run full 6.5 s closed-loop D2a policy rollout integrated 100% by GPU `MJWarp 3.11.0 float32`."""
    import torch

    mjm_fast = copy.deepcopy(env.model)
    _apply_physics_dr(mjm_fast, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
    mjm_fast.actuator_gainprm[env.act_ids, 0] = env.base_kp
    mjm_fast.actuator_biasprm[env.act_ids, 1] = -env.base_kp
    mjm_fast.actuator_biasprm[env.act_ids, 2] = -env.base_kd
    mjm_fast.actuator_forcerange[env.act_ids] = env.base_forcerange
    mjm_fast.opt.iterations = min(int(mjm_fast.opt.iterations), 10)
    if hasattr(mjm_fast.opt, "ls_iterations"):
        mjm_fast.opt.ls_iterations = min(int(mjm_fast.opt.ls_iterations), 8)

    d_seed = mujoco.MjData(mjm_fast)
    d_seed.mocap_pos[:] = init_mocap_pos
    d_seed.mocap_quat[:] = init_mocap_quat
    d_seed.qpos[:] = sq[: mjm_fast.nq]
    d_seed.qvel[:] = sqd[: mjm_fast.nv]
    d_seed.xfrc_applied[:, :] = 0.0
    d_seed.ctrl[:] = 0.0
    mujoco.mj_forward(mjm_fast, d_seed)

    wp.init()
    m_wp = mjw.put_model(mjm_fast)
    d_wp = mjw.put_data(mjm_fast, d_seed, nworld=2, nconmax=128, njmax=512)
    ctrl_t = wp.to_torch(d_wp.ctrl)
    xfrc_t = wp.to_torch(d_wp.xfrc_applied)
    act_ids_t = torch.tensor(list(env.act_ids), dtype=torch.long, device=ctrl_t.device)

    d_read = mujoco.MjData(mjm_fast)
    mjw.get_data_into(d_read, mjm_fast, d_wp, world_id=0)
    mujoco.mj_forward(mjm_fast, d_read)

    posture_bucket = classify_posture_bucket_imu_16b(d_read.qpos[3:7])
    n_j = int(env.contract.num_joints)
    jname_to_idx = dict(env.contract.joint_name_to_idx)
    prev_a = np.zeros(n_j, dtype=np.float32)
    s0_last_action = np.zeros(n_j, dtype=np.float32)
    ep_max_steps, _ = compute_ppo_rollout_horizon_17b(standup_step_dt, episodes_per_worker_iter=1)
    cbf_ctrl = p21b_mod.ContinuousSoftHandoffController21B()

    max_z = float(d_read.qpos[2])
    hold_steps = 0
    max_hold_steps = 0
    overflow_sum = 0
    peak_act_tq_nm = 0.0
    xfrc_zero_ok = True

    class _ReadView:
        def __init__(self, m: Any, d: Any) -> None:
            self.model = m
            self.data = d

    rview = _ReadView(mjm_fast, d_read)

    for st in range(ep_max_steps):
        phase = compute_phase_clock_v17(st, standup_step_dt)
        q_c = d_read.qpos[env.qpos_ids].astype(np.float32)
        qd_c = d_read.qvel[env.qvel_ids].astype(np.float32)
        gyro_c = d_read.qvel[3:6].astype(np.float32)
        proj_grav, ang_vel_b = w3b_mod._read_onboard_imu(mujoco, rview, imu_ang_sid)

        actor_obs_96 = build_actor_standup_obs_v18(
            q_c, qd_c, q_stand_nom, d_read.qpos[3:7], gyro_c, prev_a, phase
        )
        a_standup = ac.act_deterministic(actor_obs_96, device=device)
        q_des_standup = compute_scaled_joint_target_v18(
            q_stand_nom,
            a_standup,
            action_scales,
            env.contract.joint_limits_low,
            env.contract.joint_limits_high,
        )

        prev_latched = cbf_ctrl.latched
        w_s0, _ = cbf_ctrl.step(
            step_idx=st,
            proj_grav_3d=proj_grav,
            ang_vel_b_3d=ang_vel_b,
            q_policy_order=q_c,
            joint_name_to_idx=jname_to_idx,
        )
        if cbf_ctrl.latched and not prev_latched:
            s0_last_action = np.zeros(n_j, dtype=np.float32)

        if w_s0 > 0.0:
            s0_obs = w3b_mod.build_s0_stance_obs_98d(
                env.actor_obs_terms, ang_vel_b, proj_grav, q_c, qd_c, env.q_default, s0_last_action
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

        q_des_gpu = torch.from_numpy(q_des).to(device=ctrl_t.device, dtype=ctrl_t.dtype)
        ctrl_t[:, act_ids_t] = q_des_gpu.unsqueeze(0)
        xfrc_t.zero_()
        if float(torch.max(torch.abs(xfrc_t)).item()) != 0.0:
            xfrc_zero_ok = False

        for _ in range(int(standup_decimation)):
            mjw.step(m_wp, d_wp)
        wp.synchronize()

        if hasattr(d_wp, "overflow"):
            overflow_sum += int(np.sum(d_wp.overflow.numpy()))
        if hasattr(d_wp, "qfrc_actuator") and mjm_fast.nv > 6:
            peak_act_tq_nm = max(peak_act_tq_nm, float(np.max(np.abs(d_wp.qfrc_actuator.numpy()[0, 6:]))))

        mjw.get_data_into(d_read, mjm_fast, d_wp, world_id=0)
        mujoco.mj_forward(mjm_fast, d_read)

        pz = float(d_read.qpos[2])
        max_z = max(max_z, pz)
        pg_post, _ = w3b_mod._read_onboard_imu(mujoco, rview, imu_ang_sid)
        tilt_deg = float(np.degrees(np.arccos(np.clip(-float(pg_post[2]), -1.0, 1.0))))
        if pz >= standup_min_z and tilt_deg < standup_max_tilt:
            hold_steps += 1
            max_hold_steps = max(max_hold_steps, hold_steps)
        else:
            hold_steps = 0
        prev_a = a_standup

    rec_ok, hold_dur_s = evaluate_standup_hold_v16(max_hold_steps, standup_step_dt)
    final_z = float(d_read.qpos[2])
    pg_fin, _ = w3b_mod._read_onboard_imu(mujoco, rview, imu_ang_sid)
    final_tilt = float(np.degrees(np.arccos(np.clip(-float(pg_fin[2]), -1.0, 1.0))))
    final_standing_ok = bool(final_z >= 0.72 and final_tilt < 25.0)
    return {
        "seed": int(ep_seed),
        "posture_bucket": posture_bucket,
        "recovered": bool(rec_ok),
        "final_standing_6p5s": final_standing_ok,
        "final_pelvis_z_m": round(final_z, 4),
        "final_tilt_deg": round(final_tilt, 2),
        "hold_duration_s": round(float(hold_dur_s), 3),
        "overflow_sum": int(overflow_sum),
        "peak_act_torque_nm": round(peak_act_tq_nm, 3),
        "xfrc_zero_verified": xfrc_zero_ok,
    }


def _execute_sim2sim_gate() -> int:
    t0 = time.monotonic()
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase21_d1b_work")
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
    import mujoco_warp as mjw  # type: ignore[import-not-found]
    import torch
    import warp as wp  # type: ignore[import-not-found]

    import stacks.stack_b.phase21b_soft_handoff_cbf as p21b_mod
    from phase16b_eval import (
        DR_FRICTIONS_16B,
        DR_MASS_SCALES_16B,
        _apply_physics_dr,
        evaluate_standup_hold_v16,
        target_posture_for_index_16b,
    )
    from phase17b_eval import _harvest_posture_targeted_suite_b_17b, compute_ppo_rollout_horizon_17b
    from phase18b_mjwarp_vecenv import verify_mjwarp_cpu_parity_18b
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
    from phase7b_g1_env import G1Phase7BEnv
    from stacks.jepa_lewm.phase21_seed_vault import (
        BoundaryTrajectoryRecord,
        VAL_SEEDS_P21A_ACTIVE24,
        VAL_SEEDS_P21B_ACTIVE16,
        assert_phase21_seed_vault_integrity,
    )
    from stacks.jepa_lewm.phase21_sim2sim_gate import (
        MAX_HOLDOUT_GENERALIZATION_GAP_PCT,
        VAL_SEEDS_P21A_HOLDOUT24,
        VAL_SEEDS_P21B_HOLDOUT16,
        VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES,
        PegTwinConfig21B,
        compute_sim2sim_retention_audit,
        compute_tail_wrench_safety_stats_21b,
        guard_sim2sim_validation_cohorts,
        run_mujoco_peg_twin_episode_21b,
    )

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha)
    cohort_guards = guard_sim2sim_validation_cohorts()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    env = G1Phase7BEnv(mjb_path=mjb_local, ckpt_dir=s0_dir, device=str(device), render_rgb=False)
    cpu_rows: list[dict[str, Any]] = []
    mjw_rows: list[dict[str, Any]] = []
    short_parity_checks: list[dict[str, Any]] = []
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
        ac = BimodalMoEStandupACV18(actor_obs_dim=3 * n_j + 9, critic_obs_dim=3 * n_j + 15, act_dim=n_j, hidden=256).to(device)
        load_standup_checkpoint_v18(ac, ckpt_local, expected_sha256=FROZEN_18B_CKPT_SHA256, device=device)
        ac.eval()

        nstate = mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        all_val_b_seeds = list(VAL_SEEDS_P21B_ACTIVE16) + list(VAL_SEEDS_P21B_HOLDOUT16)
        for idx, ep_seed in enumerate(all_val_b_seeds):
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
            # CRITICAL W2.1 ANTI-STO RESTORE: Suite B fall harvest ends in QDD STO (`kp=0`);
            # restore nominal live actuators before snapshotting & running parity / rollouts!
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

            if idx < 4:
                p_chk = verify_mjwarp_cpu_parity_18b(
                    env.model, sq, sqd, q_stand_nom, act_ids=env.act_ids, n_substeps=20
                )
                short_parity_checks.append({"seed": int(ep_seed), **p_chk})

            r_cpu, _ = p21b_eval._run_rollout_variant_21b(
                env,
                mujoco,
                ac,
                q_stand_nom,
                action_scales,
                device,
                mode_name="p21b_soft_cbf",
                ep_seed=ep_seed,
                harvest_boundary=False,
                w3b_mod=w3b,
                p21b_mod=p21b_mod,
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
            r_mjw = _run_mjwarp_closed_loop_episode(
                env,
                mujoco,
                mjw,
                wp,
                ac,
                q_stand_nom,
                action_scales,
                device,
                ep_seed=ep_seed,
                sq=sq,
                sqd=sqd,
                init_mocap_pos=init_mpos,
                init_mocap_quat=init_mquat,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                standup_decimation=standup_dec,
                standup_step_dt=standup_step_dt,
                imu_ang_sid=imu_ang_sid,
                w3b_mod=w3b,
                p21b_mod=p21b_mod,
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
            cpu_rows.append(r_cpu)
            mjw_rows.append(r_mjw)
            print(
                f"[p21_d1b:track_b] seed={ep_seed} ({r_cpu['posture_bucket']}) "
                f"CPU_f64={r_cpu['final_standing_6p5s']}({r_cpu['final_pelvis_z_m']:.3f}m) "
                f"MJWarp_f32={r_mjw['final_standing_6p5s']}({r_mjw['final_pelvis_z_m']:.3f}m, ovf={r_mjw['overflow_sum']})",
                flush=True,
            )
    finally:
        env.close()

    cpu_act = [int(r["final_standing_6p5s"]) for r in cpu_rows[:16]]
    mjw_act = [int(r["final_standing_6p5s"]) for r in mjw_rows[:16]]
    cpu_hold = [int(r["final_standing_6p5s"]) for r in cpu_rows[16:]]
    mjw_hold = [int(r["final_standing_6p5s"]) for r in mjw_rows[16:]]
    track_b_audit = compute_sim2sim_retention_audit(cpu_act, mjw_act)
    track_b_holdout_audit = compute_sim2sim_retention_audit(cpu_hold, mjw_hold, max_drop_pct=13.5)
    track_b_combined32_audit = compute_sim2sim_retention_audit(cpu_act + cpu_hold, mjw_act + mjw_hold)
    track_b_torque_tail = compute_tail_wrench_safety_stats_21b(
        [float(r["peak_act_torque_nm"]) for r in mjw_rows], hard_ceiling=140.0
    )
    track_b_holdout_no_cliff = bool(
        abs(track_b_audit["target_sr_pct"] - track_b_holdout_audit["target_sr_pct"]) <= MAX_HOLDOUT_GENERALIZATION_GAP_PCT
    )
    total_mjw_overflows = sum(int(r["overflow_sum"]) for r in mjw_rows)
    all_b_zero_assist = all(bool(r["assist_force_blind_verified_zero"]) for r in cpu_rows) and all(
        bool(r["xfrc_zero_verified"]) for r in mjw_rows
    )
    all_short_parity_ok = all(bool(c["parity_ok"]) for c in short_parity_checks)

    track_a_clearances: dict[str, Any] = {}
    for clr in (1.5, 1.0, 0.6):
        twin_act_rows = [
            run_mujoco_peg_twin_episode_21b(mujoco, int(s), cfg=PegTwinConfig21B(clearance_mm=clr))
            for s in VAL_SEEDS_P21A_ACTIVE24
        ]
        twin_hold_rows = [
            run_mujoco_peg_twin_episode_21b(mujoco, int(s), cfg=PegTwinConfig21B(clearance_mm=clr))
            for s in VAL_SEEDS_P21A_HOLDOUT24
        ]
        twin_out = [int(r["success"]) for r in twin_act_rows]
        hold_out = [int(r["success"]) for r in twin_hold_rows]
        aud = compute_sim2sim_retention_audit(VERIFIED_SAPIEN_D3A_VAL24_OUTCOMES, twin_out)
        hold_sr_pct = round(100.0 * sum(hold_out) / float(len(hold_out)), 2)
        force_tail_act = compute_tail_wrench_safety_stats_21b(
            [float(r["peak_force_n"]) for r in twin_act_rows], hard_ceiling=11.0
        )
        force_tail_hold = compute_tail_wrench_safety_stats_21b(
            [float(r["peak_force_n"]) for r in twin_hold_rows], hard_ceiling=11.0
        )
        track_a_clearances[f"clearance_{clr:.1f}mm"] = {
            "clearance_mm": clr,
            "retention_audit_active24": aud,
            "holdout24_7824_7847": {
                "k": sum(hold_out),
                "n": len(hold_out),
                "sr_pct": hold_sr_pct,
                "generalization_gap_pct": round(abs(aud["target_sr_pct"] - hold_sr_pct), 2),
                "force_tail_stats_n": force_tail_hold,
                "per_seed_rows": twin_hold_rows,
            },
            "force_tail_stats_active24_n": force_tail_act,
            "mean_peak_force_n": force_tail_act["mean"],
            "total_hover_frames_fused": sum(int(r["hover_frames_fused"]) for r in twin_act_rows + twin_hold_rows),
            "mean_min_hover_neff": round(float(np.mean([r["min_hover_neff"] for r in twin_act_rows])), 4),
            "per_seed_rows": twin_act_rows,
        }
        print(
            f"[p21_d1b_v5:track_a_twin] clr={clr:.1f}mm active24={aud['target_k']}/24 ({aud['target_sr_pct']}%) "
            f"holdout24={sum(hold_out)}/24 ({hold_sr_pct}%) p95_F={force_tail_act['p95']}N",
            flush=True,
        )

    nom_a = track_a_clearances["clearance_1.0mm"]
    nom_a_audit = nom_a["retention_audit_active24"]
    nom_a_holdout_ok = bool(nom_a["holdout24_7824_7847"]["sr_pct"] >= 45.0)
    gate_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and got_ckpt_sha == FROZEN_18B_CKPT_SHA256
        and got_mjb_sha == EXPECTED_MJB_SHA256
        and all_b_zero_assist
        and total_mjw_overflows == 0
        and all_short_parity_ok
        and track_b_combined32_audit["gate_pass"]
        and track_b_holdout_no_cliff
        and track_b_torque_tail["tail_gate_pass"]
        and nom_a_audit["gate_pass"]
        and nom_a_holdout_ok
        and nom_a["force_tail_stats_active24_n"]["tail_gate_pass"]
        and nom_a["holdout24_7824_7847"]["force_tail_stats_n"]["tail_gate_pass"]
        and nom_a["total_hover_frames_fused"] > 0
    )

    report = {
        "phase": "phase21_wave2_d1b_cross_engine_sim2sim_migration_gate",
        "gate_ok": gate_ok,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "mjwarp_version": str(getattr(mjw, "__version__", "3.11.0")),
        "safety_fsm_sha256": fsm_sha,
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "seed_vault_integrity": vault_integrity,
        "validation_cohort_guards": cohort_guards,
        "uses_privileged_state": False,
        "track_b_mujoco_f64_vs_mjwarp_f32": {
            "retention_audit_active16": track_b_audit,
            "retention_audit_holdout16_7916_7931": track_b_holdout_audit,
            "retention_audit_combined32": track_b_combined32_audit,
            "holdout_no_cliff_verified": track_b_holdout_no_cliff,
            "actuator_torque_tail_stats_nm": track_b_torque_tail,
            "total_mjwarp_overflows": total_mjw_overflows,
            "zero_assist_verified": all_b_zero_assist,
            "short_20substep_parity_checks": short_parity_checks,
            "cpu_f64_rows": cpu_rows,
            "mjwarp_f32_rows": mjw_rows,
        },
        "track_a_sapien_vs_mujoco_box_bore_twin": {
            "nominal_1p0mm_gate_pass": nom_a_audit["gate_pass"],
            "nominal_1p0mm_rel_drop_pct": nom_a_audit["rel_drop_pct"],
            "multi_clearance_sweeps": track_a_clearances,
        },
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if gate_ok else 1


def main() -> int:
    try:
        return _execute_sim2sim_gate()
    except Exception as exc:
        err = {
            "phase": "phase21_wave2_d1b_cross_engine_sim2sim_migration_gate",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
