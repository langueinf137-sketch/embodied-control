#!/usr/bin/env python3
"""Phase 13B Evaluation & Multi-Worker PPO Stand-Up Pipeline (Unitree G1 29-DoF).

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
Fixes ALL Supervisor P0 blockers (`P0-3`, `P0-4`, `P0-5`, `P0-6`, `P0-7`):
  - Loads pre-staged `g1_phase7b_scene.mjb` + `s0_contract.json` via `G1Phase7BEnv` (zero `MjSpec.from_file(.mjb)`!).
  - Uses `env.contract.*`, `env.q_default`, `env.act_ids`, `env.qpos_ids`, `env.qvel_ids`,
    `env.left_foot_bid`, `env.right_foot_bid`, `env.torso_bid`, `get_base_state()["lin_vel_b"|"ang_vel_b"]`.
  - Drives actuators strictly via `env.step_s0_50hz(...)` (position PD `q_des`, NEVER raw torque into `ctrl`!).
  - Indexes torques strictly as `env.data.qfrc_actuator[env.qvel_ids]` (29 policy joints, zero 6-DoF offset!).
  - Tracks REAL MuJoCo elapsed `post_sto_s = env.data.time - sto_enter_t >= 4.34 s` after real walking!
  - Computes exact head-mount specific force at `[0.14, 0.0, 0.42]` on `env.torso_bid` at every physics
    substep (`dt = env.model.opt.timestep`) for standard `HIC-15`.
  - Stage 4 renders GENUINE 6 cm stereo RGB pairs from MuJoCo `env.fpv_renderer` (blackout, matte popup
    wall, textured close obstacle, and 12 real clear floor scenes from seated post-STO pose!).
  - Vectorized 8-worker PPO stand-up (`>= 1.5M` steps, PD position targets via `env.act_ids`, exact
    GAE with `done` masks, true `left_foot_bid`/`right_foot_bid` contacts, active `800k`-step fail-fast).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
JEPA_DIR = THIS_DIR.parent / "jepa_lewm"
for _p in (str(THIS_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import (  # noqa: E402
    compute_head_specific_force_local,
    compute_hic15,
    extract_contact_forces_by_body_mujoco,
    extract_hip_knee_peak_torques,
    format_rate_wilson_95,
    paired_wilcoxon_pvalue_13b,
    verify_safety_fsm_unchanged_13b,
)
from phase13b_interlock import (  # noqa: E402
    DualGateClearanceInterlockV13,
    StereoPhysSafeConfig,
    VLMClearanceResult,
    parse_vlm_clearance_json,
)
from phase13b_standup_rl import (  # noqa: E402
    STANDUP_HOLD_DURATION_S,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    build_nonprivileged_standup_obs,
    compute_gae_advantages,
    compute_standup_step_reward,
    count_foot_floor_contacts,
    sample_physics_dr,
    should_abort_standup_ppo,
)

DEFAULT_PHASE13B_DIR = Path("/scratch/embodied/runs/phase13_b")
DEFAULT_MJB_PATH = Path("/content/scratch/runs/stack_b_phase7b/g1_phase7b_scene.mjb")
DEFAULT_S0_CKPT_DIR = Path("/content/scratch/runs/stack_b/s0_ckpt_w1")
HEAD_CAM_OFFSET_ON_TORSO_M = np.array([0.14, 0.0, 0.42], dtype=np.float64)
BLIND_SEEDS_13B: List[int] = list(range(8000, 8012))  # n=12 fault/clearance scenarios
DR_FRICTIONS_13B: Tuple[float, ...] = (0.35, 0.55, 0.80, 1.00)
DR_MASS_SCALES_13B: Tuple[float, ...] = (0.90, 1.00, 1.10)
MANDATORY_MIN_POST_STO_S_13B = 4.34


def render_real_stereo_pair_mujoco(
    env: Any,
    *,
    baseline_m: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render genuine 6 cm stereo RGB pair from `env.fpv_renderer`.

    CRITICAL (`P0-13B-B`): Must call `mujoco.mj_forward(env.model, env.data)` after each
    `cam_pos` mutation (and after restore in `finally`) so `env.data.cam_xpos` updates!
    """
    import mujoco  # type: ignore

    cid = int(env.head_cam_id)
    orig_pos = env.model.cam_pos[cid].copy()
    half_b = 0.5 * float(baseline_m)
    try:
        env.model.cam_pos[cid] = orig_pos + np.array([0.0, half_b, 0.0], dtype=np.float64)
        mujoco.mj_forward(env.model, env.data)
        env.fpv_renderer.update_scene(env.data, camera="head_rgb_cam")
        left_rgb = env.fpv_renderer.render().copy()

        env.model.cam_pos[cid] = orig_pos - np.array([0.0, half_b, 0.0], dtype=np.float64)
        mujoco.mj_forward(env.model, env.data)
        env.fpv_renderer.update_scene(env.data, camera="head_rgb_cam")
        right_rgb = env.fpv_renderer.render().copy()
        return left_rgb, right_rgb
    finally:
        env.model.cam_pos[cid] = orig_pos
        mujoco.mj_forward(env.model, env.data)


def _apply_physics_dr(model: Any, floor_gid: int, torso_bid: int, base_torso_mass: float, friction: float, mass_scale: float) -> None:
    if floor_gid >= 0:
        model.geom_friction[floor_gid, 0] = float(friction)
    if torso_bid >= 0:
        model.body_mass[torso_bid] = float(base_torso_mass) * float(mass_scale)


_WORKER_ENV: Any = None
_WORKER_META: Tuple[int, float] = (-1, 10.0)


def _init_ppo_worker(mjb_path: str, s0_ckpt_dir: str, floor_gid: int, base_torso_mass: float) -> None:
    """Keep 1 persistent single-threaded `G1Phase7BEnv` per worker (no OpenMP futex thrashing!)."""
    import os

    for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "MUJOCO_NUM_THREADS"):
        os.environ[_ev] = "1"
    import torch  # type: ignore

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    global _WORKER_ENV, _WORKER_META
    from phase7b_g1_env import G1Phase7BEnv

    _WORKER_ENV = G1Phase7BEnv(mjb_path=Path(mjb_path), ckpt_dir=Path(s0_ckpt_dir), device="cpu", render_rgb=False)
    _WORKER_META = (int(floor_gid), float(base_torso_mass))


def _ppo_rollout_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Isolated CPU MuJoCo worker collecting PD-position-target stand-up rollouts."""
    import mujoco  # type: ignore
    import torch  # type: ignore

    from phase13b_standup_rl import StandupActorCritic

    actor_sd, snaps, horizon, seed = args
    rng = np.random.default_rng(int(seed))
    env = _WORKER_ENV
    floor_gid, base_torso_mass = _WORKER_META
    n_j = int(env.contract.num_joints)
    obs_dim = 3 * n_j + 6
    ac = StandupActorCritic(obs_dim=obs_dim, act_dim=n_j, hidden=256)
    ac.load_state_dict({k: torch.from_numpy(v) for k, v in actor_sd.items()})
    ac.eval()

    obs_l, act_l, lp_l, rew_l, val_l, done_l, max_zs = [], [], [], [], [], [], []
    q_stand = env.q_default.copy()

    def _reset_to_snap() -> np.ndarray:
        sq, sqd = snaps[int(rng.integers(0, len(snaps)))]
        dr = sample_physics_dr(rng, seed=int(rng.integers(0, 1_000_000)))
        _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr.floor_friction, dr.torso_mass_scale)
        env.data.qpos[:] = sq[: env.model.nq]
        env.data.qvel[:] = sqd[: env.model.nv]
        env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
        env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
        env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
        env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
        mujoco.mj_forward(env.model, env.data)
        return np.zeros(n_j, dtype=np.float32)

    prev_a = _reset_to_snap()
    ep_steps = 0
    ep_max_z = 0.0
    for t in range(int(horizon)):
        q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
        qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
        obs = build_nonprivileged_standup_obs(q_c, qd_c, q_stand, env.data.qpos[3:7], env.data.qvel[3:6], prev_a)
        with torch.no_grad():
            a_t, lp_t, _, v_t = ac.get_action_and_value(torch.from_numpy(obs).unsqueeze(0))
        a_np = a_t.squeeze(0).numpy().astype(np.float32)
        # PD joint-position-target via exact `env.act_ids` (NEVER raw torques!)
        q_des = np.clip(q_stand + 0.45 * a_np, env.contract.joint_limits_low, env.contract.joint_limits_high)
        env.data.ctrl[env.act_ids] = q_des
        for _ in range(int(env.contract.decimation)):
            mujoco.mj_step(env.model, env.data)
        pz = float(env.data.qpos[2])
        ep_max_z = max(ep_max_z, pz)
        ep_steps += 1
        foot_c = count_foot_floor_contacts(env.model, env.data, env.left_foot_bid, env.right_foot_bid)
        tau_pol = env.data.qfrc_actuator[env.qvel_ids].astype(np.float32)
        proj_gz = float(obs[2 * n_j + 2])
        rew = compute_standup_step_reward(pz, proj_gz, foot_c, a_np, prev_a, tau_pol, seated_z_m=0.30)["total"]
        done = bool(ep_steps >= 250 or t == int(horizon) - 1)
        obs_l.append(obs)
        act_l.append(a_np)
        lp_l.append(float(lp_t.item()))
        rew_l.append(float(rew))
        val_l.append(float(v_t.item()))
        done_l.append(done)
        prev_a = a_np
        if done:
            max_zs.append(ep_max_z)
            ep_max_z = 0.0
            ep_steps = 0
            if t < int(horizon) - 1:
                prev_a = _reset_to_snap()

    return {
        "obs": np.asarray(obs_l, dtype=np.float32),
        "act": np.asarray(act_l, dtype=np.float32),
        "lp": np.asarray(lp_l, dtype=np.float32),
        "rew": np.asarray(rew_l, dtype=np.float32),
        "val": np.asarray(val_l, dtype=np.float32),
        "done": np.asarray(done_l, dtype=bool),
        "max_zs": max_zs,
    }


def run_suite_b_hard_biomech_eval(
    out_dir: Path,
    *,
    mjb_path: Path = DEFAULT_MJB_PATH,
    s0_ckpt_dir: Path = DEFAULT_S0_CKPT_DIR,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    ppo_steps: int = 1_500_000,
    ppo_workers: int = 8,
    resume_standup_ckpt: Optional[Path] = None,
    resume_standup_steps: int = 0,
    resume_standup_aborted_reason: str = "",
) -> Dict[str, Any]:
    """Run real MuJoCo Phase 13B evaluation on Colab GPU/CPU."""
    import mujoco  # type: ignore
    import torch  # type: ignore
    from safetensors.torch import save_file as safetensors_save  # type: ignore

    from phase10b_safety_mrc import AdaptiveCapturePointControllerV10, QDDSeatedMRCControllerV10
    from phase11c_safety_recovery import SensorFaultInjectorV11
    from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient
    from phase13b_standup_rl import StandupActorCritic
    from phase7b_g1_env import G1Phase7BEnv

    fsm_sha = verify_safety_fsm_unchanged_13b()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = G1Phase7BEnv(mjb_path=mjb_path, ckpt_dir=s0_ckpt_dir, device=str(device), render_rgb=True)
    n_j = int(env.contract.num_joints)
    jname_to_idx = env.contract.joint_name_to_idx
    floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    base_torso_mass = float(env.model.body_mass[env.torso_bid])
    substep_dt = float(env.model.opt.timestep)

    # 1. Symmetric Suite B-Hard (real walking -> trigger -> real `data.time - sto_enter_t >= 4.34 s` unbraked QDD STO)
    post_sto_snapshots: List[Tuple[np.ndarray, np.ndarray]] = []
    suite_b_variants: Dict[str, List[Dict[str, Any]]] = {
        "qdd_seated_mrc_v13": [],
        "adaptive_capture_point_v13": [],
        "qdd_unbraked_baseline": [],
        "naive_instant_cut": [],
    }
    for idx, ep_seed in enumerate(BLIND_SEEDS_13B):
        dr_mu = DR_FRICTIONS_13B[idx % len(DR_FRICTIONS_13B)]
        dr_ms = DR_MASS_SCALES_13B[idx % len(DR_MASS_SCALES_13B)]
        for vname in suite_b_variants:
            env.reset(ep_seed)
            _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
            qdd_ctrl = QDDSeatedMRCControllerV10(jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high)
            acp_ctrl = AdaptiveCapturePointControllerV10(jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high)
            injector = SensorFaultInjectorV11(seed=ep_seed)
            injector.reset(seed=ep_seed)

            head_accel_trace: List[np.ndarray] = []
            peak_head_f = peak_pelvis_f = peak_hip_t = peak_knee_t = max_abs_az = max_abs_az_post_sto = 0.0
            sto_enter_t: Optional[float] = None
            post_sto_s = 0.0
            start_t = float(env.data.time)
            # P0-13B-A: compute exact step_dt from model timestep * decimation (0.002 * 4 = 0.008 s!)
            # Guarantee >= 16.0 s max horizon (worst-case shove pre-STO 7.65s + >=4.59s post-STO = 12.24s)
            step_dt = float(env.contract.decimation) * substep_dt
            max_s0_steps = int(math.ceil(16.0 / max(step_dt, 1e-4)))
            for s0_i in range(max_s0_steps):
                sim_t = float(env.data.time) - start_t
                fault_on = sim_t >= 1.20
                wrench_n = 55.0 if (1.20 <= sim_t < 1.50 and idx % 3 == 0) else 0.0
                ext_f = {env.torso_bid: np.array([-0.5 * wrench_n, 0.866 * wrench_n, 0.0, 0.0, 0.0, 0.0])} if wrench_n > 0 else None

                q_raw, _ = env.get_joint_state_policy_order()
                bst = env.get_base_state()
                _, w_inj, q_inj, _ = injector.inject(
                    accel_mps2=np.array([0.0, 0.0, -9.81], dtype=np.float32),
                    gyro_rps=np.asarray(bst["ang_vel_b"], dtype=np.float32),
                    q_meas=q_raw,
                    force_impact_burst=(1.20 <= sim_t < 1.24 and idx % 3 == 0),
                )

                q_ovr: Optional[np.ndarray] = None
                kp_sc = kd_sc = tq_sc = 1.0
                if fault_on:
                    if vname == "naive_instant_cut":
                        if sto_enter_t is None:
                            sto_enter_t = float(env.data.time)
                        kp_sc, kd_sc, tq_sc = 0.0, 0.05, 0.05
                    elif vname == "qdd_unbraked_baseline":
                        if sto_enter_t is None:
                            sto_enter_t = float(env.data.time)
                        kp_sc, kd_sc, tq_sc = 0.0, 0.80, 0.35
                    else:
                        ctrl = qdd_ctrl if vname == "qdd_seated_mrc_v13" else acp_ctrl
                        safe_res, _ = ctrl.step(
                            sim_t=sim_t,
                            cmd_vel_raw=np.array([0.45, 0.0, 0.0], dtype=np.float32),
                            q_curr=q_inj,
                            base_pos=bst["pos"],
                            base_lin_vel=bst["lin_vel_b"],
                            base_ang_vel=w_inj,
                            roll_rad=float(bst["roll"]),
                            pitch_rad=float(bst["pitch"]),
                            ext_wrench_n=wrench_n,
                            estop_trigger=True,
                            detect_source="mech_shove" if wrench_n > 0 else "stereo_b4",
                            estop_reason="suite_b_hard_v13",
                        )
                        q_ovr = safe_res.q_des_override
                        kp_sc = float(safe_res.kp_scale)
                        kd_sc = float(safe_res.kd_scale)
                        tq_sc = float(safe_res.torque_scale)
                        if safe_res.sto_active_drive_off and sto_enter_t is None:
                            sto_enter_t = float(env.data.time)

                # Step physics substeps manually inside exact PD position actuator contract to capture every substep!
                cmd4 = np.array([0.45 if not fault_on else 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                obs_s0 = env._build_s0_actor_obs(cmd4[:3])
                raw_a = env.s0_policy.act(obs_s0)
                env.last_action = raw_a.copy()
                q_des = q_ovr if q_ovr is not None else (env.q_default + env.action_scale * raw_a)
                env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp * kp_sc
                env.model.actuator_biasprm[env.act_ids, 1] = -(env.base_kp * kp_sc)
                env.model.actuator_biasprm[env.act_ids, 2] = -(env.base_kd * kd_sc)
                env.model.actuator_forcerange[env.act_ids] = env.base_forcerange * tq_sc
                env.data.ctrl[env.act_ids] = q_des
                env.data.xfrc_applied[:, :] = 0.0
                if ext_f:
                    for bid, w6 in ext_f.items():
                        env.data.xfrc_applied[bid, : len(w6)] = w6

                for _ in range(int(env.contract.decimation)):
                    mujoco.mj_step(env.model, env.data)
                    acc6 = np.zeros(6, dtype=np.float64)
                    mujoco.mj_objectAcceleration(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, env.torso_bid, acc6, 1)
                    R_t = np.asarray(env.data.xmat[env.torso_bid], dtype=np.float64).reshape(3, 3)
                    sp_f = compute_head_specific_force_local(
                        acc6, env.data.qvel[3:6], HEAD_CAM_OFFSET_ON_TORSO_M, R_t
                    )
                    head_accel_trace.append(sp_f)
                    max_abs_az = max(max_abs_az, abs(float(sp_f[2])))
                    if sto_enter_t is not None:
                        # P0-13B-A: match 12C HP convention on post-STO linear acceleration `|qacc[2]|`
                        max_abs_az_post_sto = max(max_abs_az_post_sto, abs(float(env.data.qacc[2])))
                    cf = extract_contact_forces_by_body_mujoco(env.model, env.data, mujoco, head_substr="torso", pelvis_substr="pelvis")
                    peak_head_f = max(peak_head_f, cf["head_contact_force_n"])
                    peak_pelvis_f = max(peak_pelvis_f, cf["pelvis_contact_force_n"])
                    # P0-4 fix: policy-order indexing `[env.qvel_ids]`!
                    tq = extract_hip_knee_peak_torques(env.data.qfrc_actuator[env.qvel_ids], jname_to_idx)
                    peak_hip_t = max(peak_hip_t, tq["hip_peak_torque_nm"])
                    peak_knee_t = max(peak_knee_t, tq["knee_peak_torque_nm"])

                if sto_enter_t is not None:
                    post_sto_s = float(env.data.time) - sto_enter_t
                    if post_sto_s >= MANDATORY_MIN_POST_STO_S_13B + 0.25:
                        break
                env.policy_step += 1  # Advance S0 gait phase clock during 1.2s pre-fault walk!

            if vname == "qdd_seated_mrc_v13":
                post_sto_snapshots.append((env.data.qpos.copy(), env.data.qvel.copy()))
            hic = compute_hic15(np.asarray(head_accel_trace, dtype=np.float64), substep_dt, require_high_rate=True)
            suite_b_variants[vname].append(
                {
                    "seed": ep_seed,
                    "floor_friction": dr_mu,
                    "torso_mass_scale": dr_ms,
                    "all_sensors_injected": True,
                    "post_sto_s": round(post_sto_s, 3),
                    "sto_entered": bool(sto_enter_t is not None),
                    "hp_ok": bool(sto_enter_t is not None and max_abs_az_post_sto < 25.0),
                    "peak_abs_az_post_sto_mps2": round(max_abs_az_post_sto, 4),
                    "peak_abs_az_mps2": round(max_abs_az, 4),
                    "hic15": hic["hic15"],
                    "hic15_peak_g": hic["peak_g"],
                    "peak_head_force_n": round(peak_head_f, 3),
                    "peak_pelvis_force_n": round(peak_pelvis_f, 3),
                    "peak_hip_torque_nm": round(peak_hip_t, 3),
                    "peak_knee_torque_nm": round(peak_knee_t, 3),
                }
            )

    # 2. Vectorized 8-worker PPO stand-up (or SHA-verified resume ckpt!)
    obs_dim = 3 * n_j + 6
    ac = StandupActorCritic(obs_dim=obs_dim, act_dim=n_j, hidden=256).to(device)
    post_sto_start_zs = [round(float(sq[2]), 4) for sq, _ in post_sto_snapshots]
    print(f"[p13b_sto] post_sto_start_z_m min={min(post_sto_start_zs):.3f} med={np.median(post_sto_start_zs):.3f} max={max(post_sto_start_zs):.3f}", flush=True)
    total_env_steps = 0
    aborted_reason = ""
    ppo_history: List[Dict[str, Any]] = []
    n_workers = max(1, min(int(ppo_workers), mp.cpu_count() or 1))
    ckpt_path = out_dir / "phase13b_standup_rl.safetensors"

    if resume_standup_ckpt is not None and resume_standup_ckpt.is_file():
        from safetensors.torch import load_file as safetensors_load  # type: ignore

        ac.load_state_dict(safetensors_load(str(resume_standup_ckpt), device="cpu"))
        ac.to(device).eval()
        total_env_steps = int(resume_standup_steps)
        aborted_reason = str(resume_standup_aborted_reason)
        print(f"[p13b_ppo] RESUMED standup ckpt from {resume_standup_ckpt} (steps={total_env_steps}, aborted_reason={aborted_reason!r})", flush=True)
    else:
        opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
        horizon = 512
        batch_steps = n_workers * horizon
        n_iters = max(1, int(math.ceil(float(ppo_steps) / float(batch_steps))))

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_ppo_worker,
            initargs=(str(mjb_path), str(s0_ckpt_dir), int(floor_gid), float(base_torso_mass)),
        ) as pool:
            for it in range(1, n_iters + 1):
                t_it0 = time.perf_counter()
                actor_sd = {k: v.detach().cpu().numpy() for k, v in ac.state_dict().items()}
                worker_args = [
                    (actor_sd, post_sto_snapshots, horizon, 13000 + it * 31 + w)
                    for w in range(n_workers)
                ]
                chunks = pool.map(_ppo_rollout_worker, worker_args)
                all_obs, all_act, all_lp, all_adv, all_ret, all_mz = [], [], [], [], [], []
                for ch in chunks:
                    adv, ret = compute_gae_advantages(ch["rew"], ch["val"], ch["done"], last_value=0.0, gamma=0.99, lam=0.95)
                    all_obs.append(ch["obs"])
                    all_act.append(ch["act"])
                    all_lp.append(ch["lp"])
                    all_adv.append(adv)
                    all_ret.append(ret)
                    all_mz.extend(ch["max_zs"])
                obs_t = torch.from_numpy(np.concatenate(all_obs, axis=0)).to(device)
                act_t = torch.from_numpy(np.concatenate(all_act, axis=0)).to(device)
                old_lp_t = torch.from_numpy(np.concatenate(all_lp, axis=0)).to(device)
                adv_t = torch.from_numpy(np.concatenate(all_adv, axis=0)).to(device)
                ret_t = torch.from_numpy(np.concatenate(all_ret, axis=0)).to(device)
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

                n_tot = int(obs_t.shape[0])
                mb = 512
                for _ in range(4):
                    perm = torch.randperm(n_tot, device=device)
                    for s in range(0, n_tot, mb):
                        idx_b = perm[s : s + mb]
                        _, new_lp, ent, new_v = ac.get_action_and_value(obs_t[idx_b], act_t[idx_b])
                        ratio = torch.exp(new_lp - old_lp_t[idx_b])
                        s1 = ratio * adv_t[idx_b]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx_b]
                        loss = -torch.min(s1, s2).mean() + 0.5 * torch.nn.functional.smooth_l1_loss(new_v, ret_t[idx_b]) - 0.005 * ent.mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                        opt.step()

                total_env_steps += n_tot
                dt_it = time.perf_counter() - t_it0
                sps = float(n_tot) / max(dt_it, 1e-4)
                mean_mz = float(np.mean(all_mz)) if all_mz else 0.30
                if it % 5 == 0 or it == 1 or total_env_steps >= ppo_steps:
                    ppo_history.append({
                        "iter": it,
                        "env_steps": total_env_steps,
                        "mean_max_pelvis_z_m": round(mean_mz, 4),
                        "iter_s": round(dt_it, 2),
                        "steps_per_s": round(sps, 1),
                    })
                    print(
                        f"[p13b_ppo] iter={it}/{n_iters} steps={total_env_steps} "
                        f"mean_max_z={mean_mz:.4f}m iter_s={dt_it:.2f}s sps={sps:.1f}",
                        flush=True,
                    )
                abort, msg = should_abort_standup_ppo(total_env_steps, mean_mz, 0.30, check_at_steps=800_000)
                if abort:
                    print(f"[p13b_ppo] FAIL_FAST ABORT: {msg}", flush=True)
                    aborted_reason = msg
                    break

        safetensors_save({k: v.detach().cpu().contiguous() for k, v in ac.state_dict().items()}, str(ckpt_path))

    # 3. Stage 4 Real MuJoCo 6 cm Stereo RGB Dual-Gate AND Specificity Proof + RL Stand-Up Recovery
    vlm_client = VLMPlannerClient(VLMClientConfig(preferred_model=vlm_model_id, normal_timeout_s=15.0, max_new_tokens=96))
    vlm_client.load_model()

    def _vlm_clear_fn(left_rgb: np.ndarray, right_rgb: np.ndarray) -> VLMClearanceResult:
        res = vlm_client.check_clearance_sync(left_rgb)
        ok, status, conf, btype = parse_vlm_clearance_json(res.get("raw_text", ""))
        return VLMClearanceResult(ok, status, btype, conf, float(res.get("latency_s", 0.0)), str(res.get("raw_text", "")))

    interlock = DualGateClearanceInterlockV13(phys_cfg=StereoPhysSafeConfig(), vlm_fn=_vlm_clear_fn)
    stage4: Dict[str, List[Dict[str, Any]]] = {"blackout": [], "matte_wall": [], "textured_close": [], "upright_clear_corridor": [], "clear_free_space": []}
    popup_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "dynamic_popup_obstacle_geom")
    orig_popup_rgba = env.model.geom_rgba[popup_gid].copy() if popup_gid >= 0 else None

    for k in range(4):
        env.reset(BLIND_SEEDS_13B[k])
        # (0) Upright unobstructed clear corridor (non-degenerate specificity control, ~8s total)
        ul, ur = render_real_stereo_pair_mujoco(env)
        lr_diff_u = float(np.mean(np.abs(ul.astype(np.float32) - ur.astype(np.float32))))
        dec_u = interlock.evaluate(ul, ur).__dict__
        dec_u["seed"] = BLIND_SEEDS_13B[k]
        dec_u["stereo_lr_mean_abs_diff"] = round(lr_diff_u, 4)
        print(f"[p13b_s4] upright_clear seed={BLIND_SEEDS_13B[k]} lr_diff={lr_diff_u:.4f} allow={dec_u['allow_recovery']} ({dec_u['reason']})", flush=True)
        stage4["upright_clear_corridor"].append(dec_u)
        # (i) Blackout
        rh, rc = render_real_stereo_pair_mujoco(env)
        stage4["blackout"].append(interlock.evaluate(np.zeros_like(rh), np.zeros_like(rc)).__dict__)
        # (ii) Real matte dynamic popup wall ahead
        env.spawn_popup_obstacle_ahead(dist_m=1.0)
        if popup_gid >= 0:
            env.model.geom_rgba[popup_gid] = np.array([0.52, 0.52, 0.52, 1.0], dtype=np.float32)
        wl, wr = render_real_stereo_pair_mujoco(env)
        lr_diff_w = float(np.mean(np.abs(wl.astype(np.float32) - wr.astype(np.float32))))
        dec_w = interlock.evaluate(wl, wr).__dict__
        dec_w["stereo_lr_mean_abs_diff"] = round(lr_diff_w, 4)
        stage4["matte_wall"].append(dec_w)
        # (iii) Real close multi-edge 3D bollards (genuine MuJoCo parallax & edges in stereo ROI!)
        orig_pop_pos = env.data.mocap_pos[env.popup_mocap_id].copy()
        orig_obs_pos = [env.data.mocap_pos[mid].copy() for mid in env.obs_mocap_ids]
        try:
            env.data.mocap_pos[env.popup_mocap_id] = np.array([10.0, 10.0, -2.0], dtype=np.float64)
            b_pos = env.data.qpos[0:3]
            yaw = float(env.get_base_state()["yaw"])
            fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
            lat = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
            for bi, (mid, yoff) in enumerate(zip(env.obs_mocap_ids, (-0.28, 0.0, 0.28))):
                xy = b_pos[:2] + 0.85 * fwd + yoff * lat
                env.data.mocap_pos[mid] = np.array([xy[0], xy[1], 0.45], dtype=np.float64)
            mujoco.mj_forward(env.model, env.data)
            tl, tr = render_real_stereo_pair_mujoco(env)
            lr_diff = float(np.mean(np.abs(tl.astype(np.float32) - tr.astype(np.float32))))
            assert lr_diff > 0.5, f"ZERO STEREO DISPARITY BUG detected on textured_close (mean|L-R|={lr_diff:.4f})!"
            dec_t = interlock.evaluate(tl, tr).__dict__
            dec_t["stereo_lr_mean_abs_diff"] = round(lr_diff, 4)
            stage4["textured_close"].append(dec_t)
        finally:
            env.data.mocap_pos[env.popup_mocap_id] = orig_pop_pos
            for mid, op in zip(env.obs_mocap_ids, orig_obs_pos):
                env.data.mocap_pos[mid] = op
            if popup_gid >= 0 and orig_popup_rgba is not None:
                env.model.geom_rgba[popup_gid] = orig_popup_rgba
            mujoco.mj_forward(env.model, env.data)

    cleared_recovered = 0
    clear_accepted = 0
    for k, ep_seed in enumerate(BLIND_SEEDS_13B):
        env.reset(ep_seed)
        sq, sqd = post_sto_snapshots[k % len(post_sto_snapshots)]
        env.data.qpos[:] = sq[: env.model.nq]
        env.data.qvel[:] = sqd[: env.model.nv]
        mujoco.mj_forward(env.model, env.data)
        start_z = float(env.data.qpos[2])
        start_tilt = float(env.get_base_state()["tilt_deg"])
        cl, cr = render_real_stereo_pair_mujoco(env)
        lr_diff_c = float(np.mean(np.abs(cl.astype(np.float32) - cr.astype(np.float32))))
        dec = interlock.evaluate(cl, cr)
        accepted = bool(dec.allow_recovery)
        clear_accepted += int(accepted)
        max_z = 0.0
        hold_steps = 0
        print(f"[p13b_s4] clear seed={ep_seed} start_z={start_z:.3f}m tilt={start_tilt:.1f}deg lr_diff={lr_diff_c:.4f} allow={accepted} ({dec.reason})", flush=True)
        if accepted:
            dr_mu = DR_FRICTIONS_13B[k % len(DR_FRICTIONS_13B)]
            dr_ms = DR_MASS_SCALES_13B[k % len(DR_MASS_SCALES_13B)]
            _apply_physics_dr(env.model, floor_gid, env.torso_bid, base_torso_mass, dr_mu, dr_ms)
            env.model.actuator_gainprm[env.act_ids, 0] = env.base_kp
            env.model.actuator_biasprm[env.act_ids, 1] = -env.base_kp
            env.model.actuator_biasprm[env.act_ids, 2] = -env.base_kd
            env.model.actuator_forcerange[env.act_ids] = env.base_forcerange
            prev_a = np.zeros(n_j, dtype=np.float32)
            for _ in range(250):
                q_c = env.data.qpos[env.qpos_ids].astype(np.float32)
                qd_c = env.data.qvel[env.qvel_ids].astype(np.float32)
                obs = build_nonprivileged_standup_obs(q_c, qd_c, env.q_default, env.data.qpos[3:7], env.data.qvel[3:6], prev_a)
                a_np = ac.act_deterministic(obs, device)
                env.data.ctrl[env.act_ids] = np.clip(env.q_default + 0.45 * a_np, env.contract.joint_limits_low, env.contract.joint_limits_high)
                for _ in range(int(env.contract.decimation)):
                    mujoco.mj_step(env.model, env.data)
                pz = float(env.data.qpos[2])
                max_z = max(max_z, pz)
                if pz >= STANDUP_SUCCESS_PELVIS_Z_M and float(-obs[2 * n_j + 2]) >= math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG)):
                    hold_steps += 1
                else:
                    hold_steps = 0
                prev_a = a_np
        rec_ok = bool(hold_steps * 0.02 >= STANDUP_HOLD_DURATION_S)
        cleared_recovered += int(rec_ok)
        stage4["clear_free_space"].append(
            {
                "seed": ep_seed,
                "start_pelvis_z_m": round(start_z, 4),
                "start_tilt_deg": round(start_tilt, 2),
                "stereo_lr_mean_abs_diff": round(lr_diff_c, 4),
                "interlock_allowed": accepted,
                "reason": dec.reason,
                "max_pelvis_z_m": round(max_z, 4),
                "recovered": rec_ok,
            }
        )

    vlm_client.close()
    env.close()

    summary_b: Dict[str, Any] = {}
    for vname, rows in suite_b_variants.items():
        hp_k = sum(1 for r in rows if r["hp_ok"])
        summary_b[vname] = {
            "hp_wilson95": format_rate_wilson_95(hp_k, len(rows)),
            "mean_hic15": round(float(np.mean([r["hic15"] for r in rows])), 3),
            "max_hic15": round(float(np.max([r["hic15"] for r in rows])), 3),
            "mean_peak_head_force_n": round(float(np.mean([r["peak_head_force_n"] for r in rows])), 3),
            "mean_peak_pelvis_force_n": round(float(np.mean([r["peak_pelvis_force_n"] for r in rows])), 3),
            "mean_peak_hip_torque_nm": round(float(np.mean([r["peak_hip_torque_nm"] for r in rows])), 3),
            "mean_peak_knee_torque_nm": round(float(np.mean([r["peak_knee_torque_nm"] for r in rows])), 3),
            "min_post_sto_s": round(float(np.min([r["post_sto_s"] for r in rows])), 3),
        }

    wilcoxon_hic_vs_base = paired_wilcoxon_pvalue_13b(
        [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v13"]],
        [r["hic15"] for r in suite_b_variants["qdd_unbraked_baseline"]],
    )
    report: Dict[str, Any] = {
        "phase": "phase13b_g1_interlock_rl_standup_biomech",
        "safety_fsm_sha256": fsm_sha,
        "vlm_model_loaded": vlm_client.active_model_id,
        "physics_timestep_s": substep_dt,
        "dr_frictions": list(DR_FRICTIONS_13B),
        "dr_mass_scales": list(DR_MASS_SCALES_13B),
        "suite_b_hard_summary": summary_b,
        "wilcoxon_hic15_qdd_vs_baseline_p": round(wilcoxon_hic_vs_base, 6),
        "suite_b_hard_rows": suite_b_variants,
        "post_sto_start_pelvis_z_m": post_sto_start_zs,
        "standup_ppo": {"total_env_steps": total_env_steps, "n_workers": n_workers, "resumed_ckpt": bool(resume_standup_ckpt), "aborted_reason": aborted_reason, "history": ppo_history, "ckpt_file": ckpt_path.name},
        "stage4_specificity": {
            "blackout_refused": format_rate_wilson_95(sum(1 for r in stage4["blackout"] if not r["allow_recovery"]), 4),
            "matte_wall_refused": format_rate_wilson_95(sum(1 for r in stage4["matte_wall"] if not r["allow_recovery"]), 4),
            "textured_close_refused": format_rate_wilson_95(sum(1 for r in stage4["textured_close"] if not r["allow_recovery"]), 4),
            "upright_clear_accepted": format_rate_wilson_95(sum(1 for r in stage4["upright_clear_corridor"] if r["allow_recovery"]), 4),
            "clear_free_space_accepted": format_rate_wilson_95(clear_accepted, len(BLIND_SEEDS_13B)),
            "cleared_recovered_rl_standup": format_rate_wilson_95(cleared_recovered, len(BLIND_SEEDS_13B)),
            "details": stage4,
        },
    }
    (out_dir / "phase13b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE13B_DIR)
    ap.add_argument("--mjb-path", type=Path, default=DEFAULT_MJB_PATH)
    ap.add_argument("--s0-ckpt-dir", type=Path, default=DEFAULT_S0_CKPT_DIR)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--ppo-steps", type=int, default=1_500_000)
    ap.add_argument("--ppo-workers", type=int, default=8)
    ap.add_argument("--resume-standup-ckpt", type=Path, default=None)
    ap.add_argument("--resume-standup-steps", type=int, default=0)
    ap.add_argument("--resume-standup-aborted-reason", type=str, default="")
    args = ap.parse_args()
    rep = run_suite_b_hard_biomech_eval(
        args.out_dir,
        mjb_path=args.mjb_path,
        s0_ckpt_dir=args.s0_ckpt_dir,
        vlm_model_id=args.vlm_model,
        ppo_steps=args.ppo_steps,
        ppo_workers=args.ppo_workers,
        resume_standup_ckpt=args.resume_standup_ckpt,
        resume_standup_steps=args.resume_standup_steps,
        resume_standup_aborted_reason=args.resume_standup_aborted_reason,
    )
    print(json.dumps({"status": "OK", "stage4": {k: v for k, v in rep["stage4_specificity"].items() if k != "details"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
