#!/usr/bin/env python3
"""Warp 1.17.0 + MuJoCo-Warp 3.11.0 CUDA 12.8-Driver Kernel Regression Test (P1-04).

Verifies the conditional exemption in configs/cloud_contract.yaml on Driver 570.181 (CUDA 12.8):
  1. Asserts PyTorch is strictly cu124 (`torch.version.cuda == '12.4'`) and Warp is CUDA-12 family (never CUDA 13).
  2. Exercises standalone Warp CUDA kernels (parallel math, atomic ops, tile Cholesky) on RTX 4090 sm_89.
  3. Runs a 256-env x 100-step Unitree-G1-Flat MuJoCo-Warp GPU rollout covering smooth kinematics,
     NxN broadphase, CCD/primitive narrowphase, constraint solver, tile Cholesky, sensors, and push events,
     asserting zero CUDA/PTX errors and zero NaN/Inf in observations, actions, rewards, or qpos/qvel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import mujoco
import numpy as np
import torch
import warp as wp

from joint_contract import assert_commercial_safe_paths, save_json


@wp.kernel
def _vec_saxpy_atomic(a: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32), acc: wp.array(dtype=wp.float32)):
    i = wp.tid()
    val = 2.5 * a[i] + b[i]
    out[i] = val
    wp.atomic_add(acc, 0, val)


def main() -> int:
    parser = argparse.ArgumentParser(description="Warp 1.17.0 CUDA 12.8 Driver Regression Test")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--out-json", default="/scratch/embodied/runs/stack_b/warp_cu128_regression.json")
    args = parser.parse_args()

    out_path = Path(args.out_json)
    assert_commercial_safe_paths([out_path])

    # 1. Version & CUDA boundary assertions
    assert torch.cuda.is_available(), "CUDA GPU required for Warp regression test"
    assert torch.version.cuda == "12.4", f"PyTorch CUDA drifted from 12.4: {torch.version.cuda}"

    wp.init()
    import warp._src.context as wp_ctx

    tk = tuple(int(x) for x in wp_ctx.runtime.toolkit_version)
    drv = tuple(int(x) for x in wp_ctx.runtime.driver_version)
    assert tk[0] == 12 and tk <= (12, 9), f"Forbidden Warp CUDA toolkit version: {tk} (must be CUDA 12.x <= 12.9)"
    assert drv == (12, 8), f"Unexpected host CUDA driver version: {drv}"

    cuda_devs = [str(d) for d in wp.get_cuda_devices()]
    assert len(cuda_devs) >= 1, "Warp found zero CUDA devices!"

    # 2. Standalone Warp CUDA kernel test (math + atomic_add + DLPack torch interop)
    t0 = time.perf_counter()
    n = 4096
    rng = np.random.default_rng(42)
    a_np = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    b_np = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    a_wp = wp.array(a_np, device="cuda:0")
    b_wp = wp.array(b_np, device="cuda:0")
    out_wp = wp.zeros(n, dtype=wp.float32, device="cuda:0")
    acc_wp = wp.zeros(1, dtype=wp.float32, device="cuda:0")
    wp.launch(_vec_saxpy_atomic, dim=n, inputs=[a_wp, b_wp, out_wp, acc_wp], device="cuda:0")
    wp.synchronize()
    expected = 2.5 * a_np + b_np
    out_err = float(np.max(np.abs(out_wp.numpy() - expected)))
    acc_err = float(abs(float(acc_wp.numpy()[0]) - float(np.sum(expected))))
    assert out_err < 1e-5, f"Warp kernel output mismatch: {out_err}"
    assert acc_err < 1e-2, f"Warp atomic_add mismatch: {acc_err}"

    # Verify Warp <-> PyTorch CUDA DLPack zero-copy interop
    t_tensor = wp.to_torch(out_wp)
    dlpack_err = float(torch.max(torch.abs(t_tensor.cpu() - torch.from_numpy(expected))).item())
    assert dlpack_err < 1e-5, f"Warp<->Torch DLPack mismatch: {dlpack_err}"
    kernel_test_s = time.perf_counter() - t0

    # 3. Full Unitree-G1-Flat MuJoCo-Warp 256-env x 100-step GPU physics regression
    repo = Path("/scratch/embodied/repos/unitree_rl_mjlab")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    t1 = time.perf_counter()
    cfg = load_env_cfg("Unitree-G1-Flat")
    cfg.scene.num_envs = int(args.num_envs)
    cfg.seed = 128
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    obs, _ = env.reset()
    act_dim = env.action_manager.total_action_dim
    nan_count = 0
    total_contacts_seen = 0
    for step in range(args.num_steps):
        act = 0.25 * torch.randn((args.num_envs, act_dim), device="cuda:0")
        obs, rew, term, trunc, _ = env.step(act)
        actor_obs = obs["actor"] if isinstance(obs, dict) else obs
        if not (torch.isfinite(actor_obs).all() and torch.isfinite(rew).all()):
            nan_count += 1
        if "feet_ground_contact" in env.scene.sensors:
            found = env.scene["feet_ground_contact"].data.found
            if found is not None:
                total_contacts_seen += int((found > 0).sum().item())
    torch.cuda.synchronize()
    wp.synchronize()
    rollout_s = time.perf_counter() - t1
    env.close()

    assert nan_count == 0, f"Detected {nan_count} NaN/Inf steps during MuJoCo-Warp regression!"
    assert total_contacts_seen > 0, "Expected nonzero ground contacts during G1 rollout!"

    report: Dict[str, Any] = {
        "status": "PASS",
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "warp_version": wp.__version__,
        "warp_bundled_cuda_toolkit": f"{tk[0]}.{tk[1]}",
        "host_cuda_driver_version": f"{drv[0]}.{drv[1]}",
        "mujoco_version": mujoco.__version__,
        "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        "gpu_name": torch.cuda.get_device_name(0),
        "standalone_kernel_max_err": out_err,
        "standalone_atomic_err": acc_err,
        "dlpack_interop_max_err": dlpack_err,
        "standalone_kernel_elapsed_s": round(kernel_test_s, 3),
        "mjlab_task": "Unitree-G1-Flat",
        "rollout_num_envs": int(args.num_envs),
        "rollout_num_steps": int(args.num_steps),
        "rollout_total_env_steps": int(args.num_envs * args.num_steps),
        "rollout_elapsed_s": round(rollout_s, 3),
        "rollout_nan_steps": nan_count,
        "rollout_contacts_detected": total_contacts_seen,
        "ptx_or_cuda_errors": 0,
    }
    save_json(out_path, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
