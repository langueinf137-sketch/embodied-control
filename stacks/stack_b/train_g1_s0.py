#!/usr/bin/env python3
"""Train Real Unitree G1 (29-DoF) S0 Whole-Body RL Policy on RTX 4090 via mjlab + RSL-RL.

Features:
  - Uses official Apache-2.0 Unitree G1 29-DoF MJCF & velocity tracking task
    (`Unitree-G1-Flat` from unitree_rl_mjlab if available, or `Mjlab-Velocity-Flat-Unitree-G1` from mjlab).
  - Trains real PPO policy on GPU MuJoCo-Warp (`mujoco_warp`) with velocity & push disturbance domain randomization.
  - Dynamically extracts `HumanoidJointContract` (`joint_name_to_idx`, zero hardcoded indices) and runs
    mandatory permutation invariance + illegal-joint/limit/NaN rejection self-tests.
  - Exports standalone `g1_s0_policy.onnx` (verified against PyTorch via onnxruntime) + `g1_s0_policy.safetensors`
    + compiled CPU MuJoCo binary model `g1_sim2sim.mjb` + SHA-256 manifest + per-iteration training curves.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import save_file as save_safetensors

from joint_contract import (
    LICENSE_TIER_COMMERCIAL_SAFE,
    HumanoidJointContract,
    assert_commercial_safe_paths,
    build_name_to_idx,
    save_json,
    sha256_file,
    verify_joint_permutation_invariance,
)


def _try_import_unitree_tasks() -> bool:
    repo = Path("/scratch/embodied/repos/unitree_rl_mjlab")
    if repo.exists() and (repo / "src").exists():
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            import src.tasks  # noqa: F401
            return True
        except Exception as exc:
            print(f"[train_g1_s0] Note: unitree_rl_mjlab task import fallback ({exc})", flush=True)
    return False


def extract_contract_from_env(env: Any, task_id: str) -> Tuple[HumanoidJointContract, Dict[str, Any]]:
    """Dynamically extract joint_name_to_idx, actuator gains, limits, and actor obs schema."""
    robot = env.scene["robot"]
    mj_model = env.sim.mj_model

    # Natural joint order used by mjlab observations & actions
    policy_joint_names = [str(n).split("/")[-1] for n in robot.joint_names]
    joint_name_to_idx = build_name_to_idx(policy_joint_names)
    num_joints = len(policy_joint_names)

    # Map joint_name -> actuator ID in compiled MjModel (zero hardcoded indices)
    jname_to_act_id: Dict[str, int] = {}
    for aid in range(mj_model.nu):
        trnid = int(mj_model.actuator_trnid[aid, 0])
        jname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, trnid)
        if jname:
            short = jname.split("/")[-1]
            jname_to_act_id[short] = aid

    # Map joint_name -> joint ID in compiled MjModel
    jname_to_jid: Dict[str, int] = {}
    for jid in range(mj_model.njnt):
        jname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jname:
            short = jname.split("/")[-1]
            jname_to_jid[short] = jid

    default_pos_t = robot.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float64)
    joint_action = env.action_manager.get_term("joint_pos")
    raw_scale = joint_action._scale
    if isinstance(raw_scale, torch.Tensor):
        if raw_scale.ndim == 2:
            action_scale_arr = raw_scale[0].detach().cpu().numpy().astype(np.float64)
        else:
            action_scale_arr = raw_scale.detach().cpu().numpy().astype(np.float64)
    else:
        action_scale_arr = np.full(num_joints, float(raw_scale), dtype=np.float64)

    kp_list: List[float] = []
    kd_list: List[float] = []
    effort_list: List[float] = []
    low_list: List[float] = []
    high_list: List[float] = []

    for name in policy_joint_names:
        aid = jname_to_act_id[name]
        jid = jname_to_jid[name]
        kp = float(mj_model.actuator_gainprm[aid, 0])
        kd = float(-mj_model.actuator_biasprm[aid, 2])
        if mj_model.actuator_forcelimited[aid]:
            eff = float(max(abs(mj_model.actuator_forcerange[aid, 0]), abs(mj_model.actuator_forcerange[aid, 1])))
        else:
            eff = 88.0
        lo, hi = float(mj_model.jnt_range[jid, 0]), float(mj_model.jnt_range[jid, 1])
        kp_list.append(kp)
        kd_list.append(kd)
        effort_list.append(eff)
        low_list.append(lo)
        high_list.append(hi)

    sim_dt = float(env.cfg.sim.mujoco.timestep)
    decimation = int(env.cfg.decimation)
    policy_hz = 1.0 / (sim_dt * decimation)

    contract = HumanoidJointContract(
        robot_name="unitree_g1_29dof" if num_joints == 29 else f"unitree_g1_{num_joints}dof",
        task_id=task_id,
        license_tier=LICENSE_TIER_COMMERCIAL_SAFE,
        num_joints=num_joints,
        policy_joint_names=policy_joint_names,
        joint_name_to_idx=joint_name_to_idx,
        default_joint_pos=[float(x) for x in default_pos_t],
        action_scale=[float(x) for x in action_scale_arr],
        kp=kp_list,
        kd=kd_list,
        effort_limit=effort_list,
        joint_limits_low=low_list,
        joint_limits_high=high_list,
        sim_dt=sim_dt,
        decimation=decimation,
        policy_hz=policy_hz,
        phase_period_s=0.6,
    )

    actor_terms = list(env.observation_manager.active_terms["actor"])
    term_dims: Dict[str, int] = {}
    obs_shapes = env.observation_manager.group_obs_term_dim["actor"]
    for tname, shape in zip(actor_terms, obs_shapes):
        term_dims[tname] = int(np.prod(shape))

    extra_meta = {
        "actor_obs_terms": actor_terms,
        "actor_obs_term_dims": term_dims,
        "actor_obs_total_dim": int(sum(term_dims.values())),
        "init_base_pos": [float(x) for x in robot.data.default_root_state[0, :3].detach().cpu().numpy()],
        "init_base_quat_wxyz": [float(x) for x in robot.data.default_root_state[0, 3:7].detach().cpu().numpy()],
    }
    return contract, extra_meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Unitree G1 S0 Whole-Body RL Policy on RTX 4090")
    parser.add_argument("--task-id", default="auto", help="Task ID ('auto', 'Unitree-G1-Flat', or 'Mjlab-Velocity-Flat-Unitree-G1')")
    parser.add_argument("--num-envs", type=int, default=2048, help="Parallel MuJoCo-Warp environments")
    parser.add_argument("--max-iterations", type=int, default=750, help="PPO learning iterations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-ckpt", default="", help="Optional path to prior model_final.pt to resume PPO training")
    parser.add_argument("--prev-summary-json", default="", help="Optional prior s0_training_summary.json to merge full curve")
    parser.add_argument("--out-dir", default="/scratch/embodied/runs/stack_b/s0_ckpt")
    parser.add_argument("--log-dir", default="/scratch/embodied/runs/stack_b/rsl_rl_logs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    assert_commercial_safe_paths([out_dir, log_dir])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Import mjlab + optional unitree_rl_mjlab task registry
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends

    has_unitree = _try_import_unitree_tasks()
    available = list_tasks()

    if args.task_id == "auto":
        if has_unitree and "Unitree-G1-Flat" in available:
            task_id = "Unitree-G1-Flat"
        else:
            task_id = "Mjlab-Velocity-Flat-Unitree-G1"
    else:
        task_id = args.task_id

    if task_id not in available:
        raise RuntimeError(f"Requested task '{task_id}' not registered. Available: {available}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    configure_torch_backends(allow_tf32=True, deterministic=False)
    print(
        f"[train_g1_s0] Task={task_id} | num_envs={args.num_envs} | max_iters={args.max_iterations} "
        f"| device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) "
        f"| host_gpu={os.environ.get('GPU_EXEC_HOST_INDICES', 'unknown')} | torch={torch.__version__} (cuda={torch.version.cuda})",
        flush=True,
    )

    env_cfg = load_env_cfg(task_id)
    rl_cfg = load_rl_cfg(task_id)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner

    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)

    # Enhance push disturbance during training (FALCON-style disturbance robustness)
    if "push_robot" in env_cfg.events:
        env_cfg.events["push_robot"].interval_range_s = (3.5, 5.5)

    # Set training iterations & tensorboard logger (never wandb)
    rl_cfg = dataclasses.replace(
        rl_cfg,
        seed=int(args.seed),
        max_iterations=int(args.max_iterations),
        save_interval=max(100, int(args.max_iterations) // 3),
        logger="tensorboard",
        upload_model=False,
    )

    t_build0 = time.perf_counter()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    contract, extra_meta = extract_contract_from_env(env, task_id)
    perm_check = verify_joint_permutation_invariance(contract, num_trials=16, seed=2026)
    print(
        f"[train_g1_s0] Env compiled in {time.perf_counter() - t_build0:.2f}s | DoF={contract.num_joints} "
        f"| actor_obs={extra_meta['actor_obs_total_dim']} ({extra_meta['actor_obs_terms']}) "
        f"| permutation_test PASS (max_err={perm_check['max_abs_err']})",
        flush=True,
    )

    # Save exact compiled CPU MuJoCo binary model for 100% independent cross-solver Sim2Sim
    mjb_path = out_dir / "g1_sim2sim.mjb"
    mujoco.mj_saveModel(env.sim.mj_model, str(mjb_path), None)
    mjb_sha = sha256_file(mjb_path)

    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner_cfg_dict = dataclasses.asdict(rl_cfg)
    runner = runner_cls(vec_env, runner_cfg_dict, log_dir=str(log_dir), device=device)
    runner.export_onnx_on_save = False  # We export & verify ONNX + safetensors cleanly after training

    # Optional clean resume from prior checkpoint (e.g. 650 -> 2,650 iters)
    resumed_from_sha = None
    start_iter = 0
    history: List[Dict[str, Any]] = []
    if args.resume_ckpt:
        resume_p = Path(args.resume_ckpt)
        if not resume_p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_p}")
        resumed_from_sha = sha256_file(resume_p)
        runner.load(str(resume_p), load_cfg=None, strict=True, map_location=device)
        start_iter = int(runner.current_learning_iteration)
        print(
            f"[train_g1_s0] Resumed from {resume_p} (sha256={resumed_from_sha[:16]}..., start_iter={start_iter}) "
            f"for +{args.max_iterations} iterations -> target total {start_iter + args.max_iterations}",
            flush=True,
        )
        if args.prev_summary_json and Path(args.prev_summary_json).is_file():
            prev_doc = json.loads(Path(args.prev_summary_json).read_text(encoding="utf-8"))
            history = list(prev_doc.get("history", []))

    # Record per-iteration training history via wrapper on runner.logger.log (rsl-rl 5.x kwargs API)
    orig_log = runner.logger.log
    target_end_iter = start_iter + int(args.max_iterations) - 1

    def _capture_log(*log_args: Any, **log_kwargs: Any) -> None:
        orig_log(*log_args, **log_kwargs)
        locs = log_args[0] if (log_args and isinstance(log_args[0], dict)) else log_kwargs
        it = int(locs.get("it", len(history)))
        rewbuffer = getattr(runner.logger, "rewbuffer", locs.get("rewbuffer", []))
        lenbuffer = getattr(runner.logger, "lenbuffer", locs.get("lenbuffer", []))
        mean_rew = float(np.mean(rewbuffer)) if len(rewbuffer) > 0 else float("nan")
        mean_len = float(np.mean(lenbuffer)) if len(lenbuffer) > 0 else float("nan")
        c_time = float(locs.get("collect_time", locs.get("collection_time", 0.0)))
        l_time = float(locs.get("learn_time", 0.0))
        tot_time = c_time + l_time
        fps = (
            int(args.num_envs * rl_cfg.num_steps_per_env / max(tot_time, 1e-6))
            if tot_time > 0
            else 0
        )
        loss_dict = locs.get("loss_dict", {})
        rec = {
            "iter": it,
            "mean_reward": None if np.isnan(mean_rew) else round(mean_rew, 4),
            "mean_ep_len": None if np.isnan(mean_len) else round(mean_len, 2),
            "fps": fps,
            "value_loss": round(float(loss_dict.get("value", 0.0)), 6) if isinstance(loss_dict, dict) else 0.0,
            "surrogate_loss": round(float(loss_dict.get("surrogate", 0.0)), 6) if isinstance(loss_dict, dict) else 0.0,
        }
        history.append(rec)
        if it % 100 == 0 or it == target_end_iter:
            print(
                f"[train_g1_s0] iter {it:4d}/{target_end_iter + 1} | rew={rec['mean_reward']} "
                f"| ep_len={rec['mean_ep_len']} | fps={fps:,}",
                flush=True,
            )

    runner.logger.log = _capture_log

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train0 = time.perf_counter()
    runner.learn(num_learning_iterations=int(args.max_iterations), init_at_random_ep_len=True)
    train_elapsed_s = time.perf_counter() - t_train0
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Save final checkpoint
    pt_path = out_dir / "model_final.pt"
    runner.save(str(pt_path))

    # Export ONNX (deterministic actor + obs_normalizer baked in)
    onnx_filename = "g1_s0_policy.onnx"
    onnx_path = out_dir / onnx_filename
    runner.export_policy_to_onnx(str(out_dir), filename=onnx_filename)

    # Export clean safetensors of actor module (incl. obs_normalizer + MLP weights)
    actor_mod = runner.alg.get_policy()
    actor_sd = {
        k: v.detach().cpu().contiguous()
        for k, v in actor_mod.state_dict().items()
        if isinstance(v, torch.Tensor)
    }
    st_path = out_dir / "g1_s0_policy.safetensors"
    save_safetensors(actor_sd, str(st_path))
    os.chmod(st_path, 0o644)
    num_actor_params = int(sum(t.numel() for t in actor_sd.values()))

    # Verify ONNX numerical equivalence against PyTorch on CPU onnxruntime
    onnx_mod = actor_mod.as_onnx(verbose=False).to("cpu").eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    rng = np.random.default_rng(123)
    obs_dim = int(extra_meta["actor_obs_total_dim"])
    test_obs = rng.normal(0.0, 0.5, size=(1, obs_dim)).astype(np.float32)
    with torch.no_grad():
        pt_out = onnx_mod(torch.from_numpy(test_obs)).cpu().numpy()
    ort_out = sess.run([out_name], {in_name: test_obs})[0]
    onnx_max_err = float(np.max(np.abs(pt_out - ort_out)))
    if onnx_max_err > 1e-4:
        raise AssertionError(f"ONNX export numerical mismatch: max_abs_err={onnx_max_err}")

    onnx_sha = sha256_file(onnx_path)
    st_sha = sha256_file(st_path)
    pt_sha = sha256_file(pt_path)

    # Compute convergence summary
    valid_rews = [h["mean_reward"] for h in history if h["mean_reward"] is not None]
    valid_lens = [h["mean_ep_len"] for h in history if h["mean_ep_len"] is not None]
    valid_fps = [h["fps"] for h in history if h["fps"] > 0]

    contract_payload = contract.to_dict()
    contract_payload.update(extra_meta)
    contract_payload["onnx_input_name"] = in_name
    contract_payload["onnx_output_name"] = out_name
    contract_payload["joint_permutation_selftest"] = perm_check
    contract_payload["artifacts"] = {
        "g1_s0_policy.onnx": {"bytes": onnx_path.stat().st_size, "sha256": onnx_sha},
        "g1_s0_policy.safetensors": {"bytes": st_path.stat().st_size, "sha256": st_sha},
        "model_final.pt": {"bytes": pt_path.stat().st_size, "sha256": pt_sha},
        "g1_sim2sim.mjb": {"bytes": mjb_path.stat().st_size, "sha256": mjb_sha},
    }
    save_json(out_dir / "s0_contract.json", contract_payload)

    total_iters_done = int(start_iter + args.max_iterations)
    summary = {
        "status": "PASS",
        "task_id": task_id,
        "license_tier": LICENSE_TIER_COMMERCIAL_SAFE,
        "robot_name": contract.robot_name,
        "num_joints": contract.num_joints,
        "actor_obs_dim": obs_dim,
        "actor_obs_terms": extra_meta["actor_obs_terms"],
        "num_actor_parameters": num_actor_params,
        "num_envs": int(args.num_envs),
        "start_iteration": int(start_iter),
        "added_iterations": int(args.max_iterations),
        "max_iterations": total_iters_done,
        "resumed_from_ckpt_sha256": resumed_from_sha,
        "total_env_steps": int(args.num_envs * rl_cfg.num_steps_per_env * total_iters_done),
        "train_elapsed_s": round(train_elapsed_s, 2),
        "mean_fps": int(np.mean(valid_fps)) if valid_fps else 0,
        "peak_torch_vram_mib": peak_vram_mib,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "mujoco_version": mujoco.__version__,
        "reward_start": valid_rews[0] if valid_rews else None,
        "reward_final": valid_rews[-1] if valid_rews else None,
        "reward_max": max(valid_rews) if valid_rews else None,
        "ep_len_start": valid_lens[0] if valid_lens else None,
        "ep_len_final": valid_lens[-1] if valid_lens else None,
        "onnx_vs_torch_max_abs_err": onnx_max_err,
        "joint_permutation_selftest": perm_check,
        "artifacts": contract_payload["artifacts"],
        "history": history,
    }
    summary_name = "s0_training_summary_w1.json" if args.resume_ckpt else "s0_training_summary.json"
    save_json(out_dir.parent / summary_name, summary)
    print(
        f"[train_g1_s0] DONE in {train_elapsed_s:.1f}s | rew {summary['reward_start']} -> {summary['reward_final']} "
        f"| ep_len {summary['ep_len_start']} -> {summary['ep_len_final']} | peak_vram={peak_vram_mib} MiB "
        f"| onnx_err={onnx_max_err:.2e} | onnx_sha={onnx_sha[:16]}... | st_sha={st_sha[:16]}...",
        flush=True,
    )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
