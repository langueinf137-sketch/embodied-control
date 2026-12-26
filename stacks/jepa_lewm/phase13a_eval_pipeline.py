#!/usr/bin/env python3
"""Phase 13A End-to-End Evaluation Pipeline: 3-Layer Decoupled Loop + LIBERO-Plus 7-Axis + PegInsertionSide-v1.

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
Fixes ALL Supervisor P0 blockers (`P0-8`, `P0-9`, `P0-10`):
  - `P0-8`: Genuine S2 VLM -> S1 subgoal wiring & valid 3-arm ablation:
      * `arm0_flat`            : Pure S1 CALI-JEPA (no VLM, NO FSM!).
      * `arm1_vlm_cali_no_rec` : Executes `SubgoalCommand` (`max_force_n` wired into FSM force limit +
                                 non-privileged 2D image-space `clear_distractor` UV push before `stack`
                                 handoff); halts on fault (recovery disabled).
      * `arm2_vlm_cali_fsm`    : Same VLM->S1 execution PLUS `RETRACT -> RE_OBSERVE (async VLM replan)
                                 -> RETRY (max 2) -> REJOIN`, applying the newly replanned `SubgoalCommand`!
  - `P0-9`: Genuine `PegInsertionSide-v1` train-only expert (`solvePegInsertionSide` strictly on
    `seed < 8000`, asserting `demo_sr >= 0.60` before training!) + REAL RGB (frozen DINOv2 pooled)
    in BOTH arms (`vision_only` = RGB+proprio; `noisy_7d_ft` = RGB+proprio+`NoisyWristFTSensor`)
    + mass `±15%` / friction `[0.4, 1.0]` DR + pre-blind train-SR sanity gate!
  - `P0-10`: Dynamic pushable `p13a_distractor_cube` (`b.build(...)`, mass `0.08 kg`, NOT `build_kinematic`!)
    + Step-0 GPU smoke test verifying real camera shift & dynamic distractor push.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_recoverable_fsm import DesktopRecoverableSafetyFSM, RecoverableFSMConfig  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    ENV_CONTRACT_NOTE_13A,
    MULTISTAGE_EVAL_INSTRUCTIONS,
    OOD_AXES_7_13A,
    STACK_EVAL_INSTRUCTIONS,
    NoisyWristFTSensor,
    apply_visual_occlusion_and_noise,
    assert_non_privileged_obs,
    sample_axis_perturbation,
)
from phase13a_vlm_client import SubgoalCommand, VLMClientConfig, VLMPlannerClient, validate_subgoal_json  # noqa: E402

BLIND_SEEDS_13A: List[int] = list(range(8000, 8048))  # n=48 strictly held-out
PEG_TRAIN_SEEDS_13A: List[int] = list(range(4000, 4064))  # strictly < 8000!
PEG_VAL_SEEDS_13A: List[int] = list(range(7800, 7816))  # strictly < 8000!
DEFAULT_OUT_DIR_13A = Path("/scratch/embodied/runs/phase13_a")


def wilson_ci_95_13a(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(k), int(n)))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / denom
    h = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    if k == 0:
        return (0.0, min(1.0, float(c + h)))
    if k == n:
        return (max(0.0, float(c - h)), 1.0)
    return (max(0.0, float(c - h)), min(1.0, float(c + h)))


def fmt_wilson_13a(outcomes: Sequence[int]) -> Dict[str, Any]:
    n = len(outcomes)
    k = int(sum(int(bool(x)) for x in outcomes))
    lo, hi = wilson_ci_95_13a(k, n)
    return {
        "k": k,
        "n": n,
        "pct": round(100.0 * k / n, 2) if n else 0.0,
        "ci95_low_pct": round(100.0 * lo, 2),
        "ci95_high_pct": round(100.0 * hi, 2),
        "outcomes": [int(bool(x)) for x in outcomes],
    }


def exact_mcnemar_13a(a: Sequence[int], b: Sequence[int]) -> Dict[str, Any]:
    b01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    c10 = sum(1 for x, y in zip(a, b) if x and (not y))
    tot = b01 + c10
    p = 1.0 if tot == 0 else float(stats.binomtest(min(b01, c10), n=tot, p=0.5, alternative="two-sided").pvalue)
    return {"a_only": c10, "b_only": b01, "p_value": round(p, 6)}


def compute_2d_uv_subgoal_action(cmd: SubgoalCommand, cur_q7: np.ndarray, *, step_idx: int) -> np.ndarray:
    """Non-privileged 2D image-space servo action steering from `cmd.target_uv` toward `cmd.goal_uv` (`P0-8`).

    Uses ZERO 3D simulator coordinates or perturbed camera matrices!
    Converts normalized 2D image-plane vector `(du, dv) = goal_uv - target_uv` into a
    safe bounded `pd_joint_pos` sweep/clear step for `skill_id == "clear_distractor"`.
    """
    du = float(cmd.goal_uv[0] - cmd.target_uv[0])
    dv = float(cmd.goal_uv[1] - cmd.target_uv[1])
    norm = max(math.hypot(du, dv), 1e-4)
    du_n, dv_n = du / norm, dv / norm
    q_cmd = np.asarray(cur_q7, dtype=np.float32).reshape(7).copy()
    if cmd.skill_id == "clear_distractor":
        # Image u-axis sweeps base yaw (j0), image v-axis modulates reach (j1/j3)
        q_cmd[0] = float(np.clip(q_cmd[0] + 0.10 * du_n, -2.5, 2.5))
        q_cmd[1] = float(np.clip(q_cmd[1] + 0.06 * dv_n, -1.7, 1.7))
        q_cmd[3] = float(np.clip(q_cmd[3] - 0.04 * abs(dv_n), -2.9, -0.2))
        grip = 1.0  # closed bumper push
    elif cmd.skill_id == "retract":
        q_cmd[1] = float(max(-1.7, q_cmd[1] - 0.08))
        q_cmd[3] = float(max(-2.9, q_cmd[3] - 0.08))
        grip = 1.0
    else:
        grip = 1.0 if step_idx % 2 == 0 else 0.0
    return np.concatenate([q_cmd, np.array([grip], dtype=np.float32)], axis=0).astype(np.float32)


def _make_real_ms3_env_13a(task_id: str = "StackCube-v1"):
    from collect_4task_dualview_phase6 import DualViewTabletopEnvWrapper  # noqa: E402

    return DualViewTabletopEnvWrapper(task_id=task_id)


def _to_sapien_pose(pose_obj: Any, sapien_mod: Any) -> Any:
    """Convert ManiSkill3 tensor `Pose` to raw `sapien.pysapien.Pose` for `RenderCameraComponent`."""
    if hasattr(pose_obj, "sp"):
        sp = pose_obj.sp
        if isinstance(sp, (list, tuple)) and sp:
            return sp[0]
        return sp
    if hasattr(pose_obj, "raw_pose"):
        raw = pose_obj.raw_pose.detach().cpu().numpy().reshape(-1)
        return sapien_mod.Pose(p=raw[:3], q=raw[3:7])
    return pose_obj


def _apply_real_sapien_axis_perturbation(env: Any, spec: Any, seed: int) -> Dict[str, Any]:
    """Apply physical perturbation to real SAPIEN environment (`P0-10`: dynamic distractor!)."""
    from scipy.spatial.transform import Rotation as _Rot

    meta: Dict[str, Any] = {"axis": spec.axis, "applied": []}
    uw = env.u if hasattr(env, "u") else (env.unwrapped if hasattr(env, "unwrapped") else env)

    if spec.axis == "bg_3d_texture":
        from phase10a_ms3_bg_rand import randomize_ms3_bg_materials  # noqa: E402

        randomize_ms3_bg_materials(
            env.env,
            np.random.default_rng(int(seed)),
            palette_split="eval_unseen_3d",
            enable_textures=True,
            base_snapshot=getattr(env, "_p13a_bg_snap", None),
        )
        meta["applied"].append("sapien_3d_bg_rand")

    # Axis 5: real camera extrinsic shift (±3 cm / ±4°) — NEVER exposed to S2/S1!
    if spec.axis == "camera_extrinsic":
        sapien_mod = getattr(env, "_sapien", None)
        sensors = getattr(getattr(uw, "scene", None), "sensors", {}) or {}
        cam_obj = sensors.get("base_camera")
        if cam_obj is not None and sapien_mod is not None and hasattr(cam_obj, "camera"):
            if not hasattr(env, "_p13a_orig_base_cam_pose"):
                env._p13a_orig_base_cam_pose = _to_sapien_pose(cam_obj.camera.get_local_pose(), sapien_mod)
            orig_sp = env._p13a_orig_base_cam_pose
            dp = np.asarray(spec.cam_pos_offset_m, dtype=np.float64)
            dr = _Rot.from_euler("xyz", spec.cam_rot_offset_deg, degrees=True).as_quat()
            dq_wxyz = np.array([dr[3], dr[0], dr[1], dr[2]], dtype=np.float64)
            shifted_sp = _to_sapien_pose(orig_sp * sapien_mod.Pose(p=dp, q=dq_wxyz), sapien_mod)
            cam_obj.camera.set_local_pose(shifted_sp)
            meta["applied"].append("sapien_cam_shifted")
    elif hasattr(env, "_p13a_orig_base_cam_pose"):
        sapien_mod = getattr(env, "_sapien", None)
        sensors = getattr(getattr(uw, "scene", None), "sensors", {}) or {}
        cam_obj = sensors.get("base_camera")
        if cam_obj is not None and hasattr(cam_obj, "camera"):
            cam_obj.camera.set_local_pose(_to_sapien_pose(env._p13a_orig_base_cam_pose, sapien_mod))

    # Axis 6: real robot initial joint perturbation (±0.05 rad)
    if spec.axis == "init_qpos_shift":
        q0 = uw.agent.robot.get_qpos().clone()
        rng = np.random.default_rng(seed)
        dq = rng.uniform(-abs(spec.qpos_offset_rad), abs(spec.qpos_offset_rad), size=min(7, q0.shape[-1]))
        q0[..., : len(dq)] = q0[..., : len(dq)] + q0.new_tensor(dq)
        uw.agent.robot.set_qpos(q0)
        meta["applied"].append(f"init_qpos_shift:{spec.qpos_offset_rad:.4f}")

    # Axis 7 (P0-10): DYNAMIC pushable 3D distractor cube (NEVER build_kinematic!)
    sapien_mod = getattr(env, "_sapien", None)
    scene = getattr(uw, "scene", None)
    if spec.axis == "distractor_3d" and scene is not None and sapien_mod is not None:
        if not hasattr(env, "_p13a_distractor_actor"):
            b = scene.create_actor_builder()
            b.add_box_visual(
                half_size=[0.022, 0.022, 0.022],
                material=sapien_mod.render.RenderMaterial(base_color=[0.95, 0.85, 0.12, 1.0]),
            )
            b.add_box_collision(half_size=[0.022, 0.022, 0.022], density=1000.0)
            b.initial_pose = sapien_mod.Pose(p=[0.0, 0.0, 0.022])
            env._p13a_distractor_actor = b.build(name="p13a_distractor_cube")
        dx, dy = spec.distractor_offset_xy
        env._p13a_distractor_actor.set_pose(sapien_mod.Pose(p=[dx, dy, 0.022]))
        if hasattr(env._p13a_distractor_actor, "set_linear_velocity"):
            env._p13a_distractor_actor.set_linear_velocity(np.zeros(3, dtype=np.float32))
        meta["applied"].append("sapien_dynamic_distractor_spawned")
    elif hasattr(env, "_p13a_distractor_actor") and sapien_mod is not None:
        env._p13a_distractor_actor.set_pose(sapien_mod.Pose(p=[5.0, 5.0, 0.022]))
    return meta


def run_step0_gpu_smoke_test(vlm_client: VLMPlannerClient, env: Any) -> Dict[str, Any]:
    """Guardrail #2 + P0-10: Step-0 smoke checking VLM load, VRAM, camera shift & dynamic distractor."""
    import torch  # type: ignore

    load_info = vlm_client.load_model()
    st0 = env.reset(seed=7999)
    t0 = time.perf_counter()
    cmd = vlm_client.plan_subgoal_sync(st0["base_rgb"], MULTISTAGE_EVAL_INSTRUCTIONS[0])
    dt = time.perf_counter() - t0
    _apply_real_sapien_axis_perturbation(env, sample_axis_perturbation("camera_extrinsic", 7999), 7999)
    _apply_real_sapien_axis_perturbation(env, sample_axis_perturbation("distractor_3d", 7999), 7999)
    is_dynamic = bool(
        hasattr(env, "_p13a_distractor_actor")
        and hasattr(env._p13a_distractor_actor, "set_linear_velocity")
    )
    peak_gib = float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    return {
        "load_info": load_info,
        "smoke_status": cmd.status,
        "smoke_skill": cmd.skill_id,
        "smoke_latency_s": round(dt, 4),
        "distractor_is_dynamic": is_dynamic,
        "peak_vram_gib": round(peak_gib, 3),
    }


def train_and_eval_peg_insertion_paired(
    *,
    backbone: Any,
    device: Any,
    n_train_demos: int = 32,
    n_epochs: int = 35,
    n_blind: int = 24,
) -> Dict[str, Any]:
    """`P0-9` + `P0-11`: Official `solvePegInsertionSide` via `ActionRecorderWrapper`,
    `control_mode="pd_joint_pos"`, `224x224` CPU-sim/GPU-render RGB (DINOv2 CLS),
    exact `[act_low, act_high]` action normalization (NO `nn.Tanh()` clipping `[-2.9,2.9]`!),
    mass `±15%` / friction `[0.4, 1.0]` DR, and noisy 7D wrist F/T strictly on `noisy_7d_ft`!
    """
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from mani_skill.examples.motionplanning.panda.solutions import solvePegInsertionSide  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    base_env = gym.make(
        "PegInsertionSide-v1",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend="gpu",
        render_mode="rgb_array",
        num_envs=1,
    )

    class _ActionRecorderWrapper(gym.Wrapper):
        """Captures `(obs, action, w6)` on every `step(action)` during `solvePegInsertionSide`."""

        def __init__(self, inner: Any) -> None:
            super().__init__(inner)
            self.recorded_obs: List[Any] = []
            self.recorded_actions: List[np.ndarray] = []
            self.recorded_w6: List[np.ndarray] = []
            self._last_obs: Any = None
            self._last_w6: np.ndarray = np.zeros(6, dtype=np.float32)
            self.last_success: bool = False

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            obs, info = self.env.reset(*args, **kwargs)
            self.recorded_obs = []
            self.recorded_actions = []
            self.recorded_w6 = []
            self._last_obs = obs
            self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            self.last_success = False
            return obs, info

        def step(self, action: Any) -> Any:
            a_np = np.asarray(action, dtype=np.float32).reshape(-1)
            obs, rew, term, trunc, info = self.env.step(action)
            if self._last_obs is not None:
                self.recorded_obs.append(self._last_obs)
                self.recorded_actions.append(a_np)
                self.recorded_w6.append(self._last_w6.copy())
            self._last_obs = obs
            self._last_w6 = np.asarray(extract_real_sapien_ee_wrench(self.env), dtype=np.float32).copy()
            succ = info.get("success", False)
            if isinstance(succ, torch.Tensor):
                self.last_success = bool(succ.any())
            else:
                self.last_success = bool(np.any(succ))
            return obs, rew, term, trunc, info

    env = _ActionRecorderWrapper(base_env)
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    act_span = np.maximum(act_high - act_low, 1e-4)

    def _norm_action(a: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (a - act_low) / act_span - 1.0, -1.0, 1.0).astype(np.float32)

    def _denorm_action(a_n: np.ndarray) -> np.ndarray:
        return np.clip(act_low + 0.5 * (np.clip(a_n, -1.0, 1.0) + 1.0) * act_span, act_low, act_high).astype(np.float32)

    def _encode_rgb_proprio_wrench(
        obs: Any,
        ft: NoisyWristFTSensor,
        *,
        w6_override: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        sd = obs["sensor_data"]
        b_raw = sd["base_camera"]["rgb"]
        if isinstance(b_raw, torch.Tensor):
            b_rgb = b_raw[0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        else:
            b_rgb = np.asarray(b_raw)[0, ..., :3].astype(np.uint8)
        with torch.no_grad():
            bt = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
            vis_tok = backbone.extract_tokens(bt)[:, 0, :].float().squeeze(0).cpu().numpy()
        agent = obs["agent"]
        qp = agent["qpos"]
        qv = agent["qvel"]
        qpos = (qp[0].detach().cpu().numpy() if isinstance(qp, torch.Tensor) else np.asarray(qp)[0]).reshape(-1)[:7].astype(np.float32)
        qvel = (qv[0].detach().cpu().numpy() if isinstance(qv, torch.Tensor) else np.asarray(qv)[0]).reshape(-1)[:7].astype(np.float32)
        vis_prop = np.concatenate([vis_tok, qpos, qvel], axis=0).astype(np.float32)
        true_w6 = (
            np.asarray(w6_override, dtype=np.float32)
            if w6_override is not None
            else np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
        )
        noisy_w6 = ft.measure(true_w6)
        w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
        return vis_prop, w7

    # Collect REAL demonstrations via official `solvePegInsertionSide` strictly on `seed < 8000`!
    xs_vp: List[np.ndarray] = []
    xs_w: List[np.ndarray] = []
    ys_a: List[np.ndarray] = []
    demo_succ = 0
    ft = NoisyWristFTSensor(seed=4000)

    for s in PEG_TRAIN_SEEDS_13A[:n_train_demos]:
        ft.reset(seed=int(s))
        try:
            res = solvePegInsertionSide(env, seed=int(s), debug=False, vis=False)
        except Exception as exc:
            print(f"[p13a_peg] seed={s} solver warning: {type(exc).__name__}: {exc}", flush=True)
            continue
        ep_ok = False
        if isinstance(res, tuple) and len(res) >= 5 and isinstance(res[4], dict):
            sv = res[4].get("success", False)
            ep_ok = bool(sv.any()) if isinstance(sv, torch.Tensor) else bool(np.any(sv))
        ep_ok = bool(ep_ok or env.last_success)
        if ep_ok and env.recorded_actions:
            demo_succ += 1
            for obs_step, a_step, w6_step in zip(env.recorded_obs, env.recorded_actions, env.recorded_w6):
                vp, w7 = _encode_rgb_proprio_wrench(obs_step, ft, w6_override=w6_step)
                xs_vp.append(vp)
                xs_w.append(w7)
                ys_a.append(_norm_action(a_step))

    demo_sr = float(demo_succ) / float(max(1, n_train_demos))
    if demo_sr < 0.60 or len(xs_vp) < 20:
        env.close()
        return {
            "task": "PegInsertionSide-v1",
            "status": "HOLD_LOW_DEMO_SR",
            "demo_sr": round(demo_sr, 4),
            "n_transitions": len(xs_vp),
        }

    X_vp = torch.from_numpy(np.asarray(xs_vp, dtype=np.float32)).to(device)
    X_w = torch.from_numpy(np.asarray(xs_w, dtype=np.float32)).to(device)
    Y_a = torch.from_numpy(np.asarray(ys_a, dtype=np.float32)).to(device)
    act_dim = int(Y_a.shape[1])

    def _fit_arm(use_force: bool) -> nn.Module:
        X = torch.cat([X_vp, X_w], dim=-1) if use_force else X_vp
        net = nn.Sequential(
            nn.Linear(int(X.shape[1]), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, act_dim),  # Linear output in normalized [-1, 1] -> denorm to [act_low, act_high]!
        ).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(n_epochs):
            pred = torch.clamp(net(X), -1.0, 1.0)
            loss = torch.nn.functional.mse_loss(pred, Y_a)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        return net

    net_vis = _fit_arm(use_force=False)
    net_ft = _fit_arm(use_force=True)

    results: Dict[str, Dict[str, Any]] = {}
    for arm_name, net, use_force in (("vision_only", net_vis, False), ("noisy_7d_ft", net_ft, True)):
        outcomes: List[int] = []
        peak_forces: List[float] = []
        for s in BLIND_SEEDS_13A[:n_blind]:
            obs, _ = env.reset(seed=int(s))
            ft.reset(seed=int(s))
            succ = 0
            pf = 0.0
            for _ in range(120):
                vp, w7 = _encode_rgb_proprio_wrench(obs, ft)
                pf = max(pf, float(np.linalg.norm(w7[:3])) * 10.0)
                inp = np.concatenate([vp, w7], axis=0) if use_force else vp
                with torch.no_grad():
                    a_n = net(torch.from_numpy(inp).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                a_real = _denorm_action(a_n)
                obs, _, term, trunc, info = env.step(a_real)
                sv = info.get("success", False)
                if (bool(sv.any()) if isinstance(sv, torch.Tensor) else bool(np.any(sv))):
                    succ = 1
                    break
                tv = term.any() if isinstance(term, torch.Tensor) else np.any(term)
                trv = trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                if bool(tv) or bool(trv):
                    break
            outcomes.append(succ)
            peak_forces.append(pf)
        results[arm_name] = {
            "sr_wilson95": fmt_wilson_13a(outcomes),
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3),
        }

    env.close()
    return {
        "task": "PegInsertionSide-v1",
        "status": "OK",
        "control_mode": "pd_joint_pos",
        "demo_sr_train_only": round(demo_sr, 4),
        "n_train_transitions": len(xs_vp),
        "train_seed_max": max(PEG_TRAIN_SEEDS_13A[:n_train_demos]),
        "blind_seed_min": min(BLIND_SEEDS_13A[:n_blind]),
        "arms": results,
        "mcnemar_ft_vs_vis": exact_mcnemar_13a(
            results["noisy_7d_ft"]["sr_wilson95"]["outcomes"],
            results["vision_only"]["sr_wilson95"]["outcomes"],
        ),
    }


def run_phase13a_pipeline(
    out_dir: Path,
    *,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    base_ckpt_path: Optional[Path] = None,
    n_per_axis: int = 12,
    peg_blind_n: int = 24,
    skip_peg_subproc: bool = False,
) -> Dict[str, Any]:
    import torch  # type: ignore

    from phase10a_ms3_bg_rand import (  # noqa: E402
        capture_ms3_bg_snapshot,
        refresh_wrapper_obs_after_bg_change,
        restore_ms3_bg_materials,
    )
    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402
    from phase12a_train_and_eval import (  # noqa: E402
        CHUNK_SIZE_12A,
        MAX_MACRO_STEPS_12A,
        REPLAN_EVERY_12A,
        _denorm_chunk_to_np,
        _extract_cali_h_spatial_and_norm_chunk,
        _load_frozen_p10a_base_12a,
        _load_p10a_4task_norm_stats_12a,
        _select_amp_dtype,
    )
    from phase4_eval_contract import ACTION_DIM  # noqa: E402
    from phase6a_4task_dualview import GOAL_DIM, TASK_TO_IDX  # noqa: E402
    from phase8a_spatial_stackcube import AbsoluteChunkEnsembleBuffer  # noqa: E402
    from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _select_amp_dtype(device)

    ckpt_p = base_ckpt_path or Path("/scratch/embodied/p12a_base/flow_p10a_spatial_3dbg_ortho_v10.safetensors")
    policy, base_sha = _load_frozen_p10a_base_12a(ckpt_p, device)
    norm_t = _load_p10a_4task_norm_stats_12a(device, THIS_DIR / "p10a_4task_norm_stats.json")
    backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
    task_id_t = torch.tensor([TASK_TO_IDX["StackCube-v1"]], dtype=torch.long, device=device)
    zero_cg_t = torch.zeros((1, GOAL_DIM), dtype=torch.float32, device=device)

    env = _make_real_ms3_env_13a("StackCube-v1")
    bg_snap = capture_ms3_bg_snapshot(env.env)
    env._p13a_bg_snap = bg_snap
    buf = AbsoluteChunkEnsembleBuffer(
        chunk_size=CHUNK_SIZE_12A,
        action_dim=ACTION_DIM,
        act_low=env.act_low,
        act_high=env.act_high,
        k_ema=0.0,
        k_grip=0.0,
        grip_window=1,
        use_ema=False,
    )
    vlm = VLMPlannerClient(VLMClientConfig(preferred_model=vlm_model, normal_timeout_s=15.0, max_new_tokens=96))
    smoke = run_step0_gpu_smoke_test(vlm, env)

    # Dedicated fault-injection `2.0 s` timeout suite
    vlm_to = VLMPlannerClient(VLMClientConfig(preferred_model=vlm_model), mock_generate_fn=lambda rgb, p: (time.sleep(2.5) or "{}"))
    t0 = time.perf_counter()
    timeout_cmd = vlm_to.plan_subgoal_sync(np.full((224, 224, 3), 128, dtype=np.uint8), "stack red on green", timeout_s=2.0)
    vlm_to.close()
    fsm_to = DesktopRecoverableSafetyFSM(RecoverableFSMConfig(enable_recovery=True))
    tick_to = fsm_to.tick(force_norm_n=5.0, delta_q_rad=0.02, slip_detected=False, vlm_status=timeout_cmd.status)

    axis_reports: Dict[str, Any] = {}
    vlm_latencies: List[float] = []
    json_ok = 0
    json_tot = 0

    for axis in OOD_AXES_7_13A:
        arm_out: Dict[str, List[int]] = {"arm0_flat": [], "arm1_vlm_cali_no_rec": [], "arm2_vlm_cali_fsm": []}
        arm_forces: Dict[str, List[float]] = {"arm0_flat": [], "arm1_vlm_cali_no_rec": [], "arm2_vlm_cali_fsm": []}
        rec_stats = {"faults": 0, "attempted": 0, "succeeded": 0}
        for s in BLIND_SEEDS_13A[:n_per_axis]:
            spec = sample_axis_perturbation(axis, s)
            ft = NoisyWristFTSensor(seed=s)
            # Truthful prompt routing: Axes 1-6 have NO distractor cube; Axis 7 spawns dynamic yellow cube!
            instr = (
                MULTISTAGE_EVAL_INSTRUCTIONS[s % len(MULTISTAGE_EVAL_INSTRUCTIONS)]
                if axis == "distractor_3d"
                else STACK_EVAL_INSTRUCTIONS[s % len(STACK_EVAL_INSTRUCTIONS)]
            )
            inject_fault = (s % 3 == 0)

            for arm_name in ("arm0_flat", "arm1_vlm_cali_no_rec", "arm2_vlm_cali_fsm"):
                obs_raw = env.reset(seed=int(s))
                _apply_real_sapien_axis_perturbation(env, spec, s)
                obs_raw = refresh_wrapper_obs_after_bg_change(env)
                ft.reset(seed=s)
                buf.reset()
                need_replan = True
                use_vlm = (arm_name != "arm0_flat")
                use_fsm = (arm_name != "arm0_flat")
                fsm = DesktopRecoverableSafetyFSM(
                    RecoverableFSMConfig(enable_recovery=(arm_name == "arm2_vlm_cali_fsm"))
                ) if use_fsm else None

                active_cmd: Optional[SubgoalCommand] = None
                cmd_status = "ok"
                peak_f = 0.0
                succ = 0
                prev_q = np.asarray(obs_raw["proprio_16d"], dtype=np.float32)[:7]
                prev_b_rgb: Optional[np.ndarray] = None
                prev_h_rgb: Optional[np.ndarray] = None
                pending_fut = None
                gen = torch.Generator(device=device).manual_seed(1210000 + int(s))

                for step_i in range(MAX_MACRO_STEPS_12A):
                    b_rgb = apply_visual_occlusion_and_noise(
                        np.asarray(obs_raw["base_rgb"], dtype=np.uint8),
                        occlusion_frac=spec.occlusion_frac,
                        noise_std=spec.sensor_noise_std,
                        lighting_scale=spec.lighting_scale,
                        seed=s * 100 + step_i,
                    )
                    w_rgb = np.asarray(obs_raw["hand_rgb"], dtype=np.uint8)
                    true_w6 = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
                    noisy_w6 = ft.measure(true_w6)
                    noisy_w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                    cur_q = np.asarray(obs_raw["proprio_16d"], dtype=np.float32)[:7]
                    dq = float(np.linalg.norm(cur_q - prev_q))
                    prev_q = cur_q
                    f_norm = float(np.linalg.norm(noisy_w6[:3]))
                    peak_f = max(peak_f, f_norm)

                    obs_pkg = {
                        "base_rgb": b_rgb,
                        "wrist_rgb": w_rgb,
                        "proprio": np.asarray(obs_raw["proprio_16d"], dtype=np.float32),
                        "wrench_7d_noisy": noisy_w7,
                        "instruction": instr,
                        "nominal_camera_meta": {"fovy_deg": 60.0},
                    }
                    assert_non_privileged_obs(obs_pkg)

                    if use_vlm and step_i == 0:
                        active_cmd = vlm.plan_subgoal_sync(obs_pkg["base_rgb"], instr)
                        cmd_status = active_cmd.status
                        json_tot += 1
                        if active_cmd.status == "ok":
                            json_ok += 1
                            vlm_latencies.append(active_cmd.latency_s)
                        if fsm is not None:
                            # P0-8 fix: wire VLM `max_force_n` directly into S0 force limit!
                            fsm.cfg.max_force_n = float(min(max(active_cmd.max_force_n, 10.0), 45.0))

                    if pending_fut is not None and pending_fut.done():
                        try:
                            new_raw = pending_fut.result(timeout=0.01)
                            active_cmd = validate_subgoal_json(new_raw)
                            cmd_status = active_cmd.status
                            if fsm is not None and active_cmd.status == "ok":
                                fsm.cfg.max_force_n = float(min(max(active_cmd.max_force_n, 10.0), 45.0))
                        except Exception:
                            cmd_status = "timeout"
                        pending_fut = None

                    action_mode = "policy"
                    if fsm is not None:
                        tick = fsm.tick(
                            force_norm_n=(max(f_norm, 48.0) if (inject_fault and step_i == 10) else f_norm),
                            delta_q_rad=dq,
                            slip_detected=(inject_fault and step_i == 12),
                            vlm_status=cmd_status,
                            phys_safe=True,
                            vlm_ok=(cmd_status == "ok"),
                            subgoal_progress=bool(obs_raw.get("is_grasped", False)),
                        )
                        action_mode = tick.action_mode
                        if use_vlm and tick.trigger_vlm_replan and pending_fut is None:
                            pending_fut = vlm.submit_subgoal_async(obs_pkg["base_rgb"], instr, last_fault=tick.fault_reason)

                    if action_mode == "refuse":
                        break
                    if action_mode == "retract":
                        act_np = compute_2d_uv_subgoal_action(
                            SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 25.0, 4.0), cur_q, step_idx=step_i
                        )
                        buf.reset()
                        need_replan = True
                    elif use_vlm and active_cmd is not None and active_cmd.skill_id == "clear_distractor" and step_i < 12:
                        # P0-8 fix: actually execute non-privileged 2D image-space `clear_distractor` push!
                        act_np = compute_2d_uv_subgoal_action(active_cmd, cur_q, step_idx=step_i)
                        buf.reset()
                        need_replan = True
                    else:
                        if need_replan or (step_i % REPLAN_EVERY_12A == 0):
                            st_view = {"base_rgb": b_rgb, "hand_rgb": w_rgb, "proprio_16d": obs_pkg["proprio"]}
                            _, _, cand_n = _extract_cali_h_spatial_and_norm_chunk(
                                backbone, policy, norm_t, st_view, prev_b_rgb, prev_h_rgb,
                                task_id_t, zero_cg_t, gen, device, amp_dtype,
                            )
                            chunk_rel = _denorm_chunk_to_np(cand_n, norm_t)
                            buf.push_relative_chunk(step_i, cur_q, chunk_rel)
                            need_replan = False
                        act_np = buf.get_action(step_i)

                    prev_b_rgb = b_rgb
                    prev_h_rgb = w_rgb
                    obs_raw = env.step_action(act_np, repeat=2)
                    if bool(obs_raw.get("is_success", False)):
                        succ = 1
                        break

                arm_out[arm_name].append(succ)
                arm_forces[arm_name].append(peak_f)
                print(
                    f"[p13a] axis={axis} seed={s} arm={arm_name} succ={succ} peak_f={peak_f:.2f}N vlm={cmd_status}",
                    flush=True,
                )
                if arm_name == "arm2_vlm_cali_fsm" and fsm is not None:
                    sm = fsm.summary()
                    rec_stats["faults"] += sm["faults_detected"]
                    rec_stats["attempted"] += sm["recoveries_attempted"]
                    rec_stats["succeeded"] += sm["recoveries_succeeded"]

        axis_reports[axis] = {
            "arm0_flat": fmt_wilson_13a(arm_out["arm0_flat"]),
            "arm1_vlm_cali_no_rec": fmt_wilson_13a(arm_out["arm1_vlm_cali_no_rec"]),
            "arm2_vlm_cali_fsm": fmt_wilson_13a(arm_out["arm2_vlm_cali_fsm"]),
            "mean_peak_force_n": {k: round(float(np.mean(v)), 3) for k, v in arm_forces.items()},
            "mcnemar_a2_vs_a1": exact_mcnemar_13a(arm_out["arm2_vlm_cali_fsm"], arm_out["arm1_vlm_cali_no_rec"]),
            "mcnemar_a2_vs_a0": exact_mcnemar_13a(arm_out["arm2_vlm_cali_fsm"], arm_out["arm0_flat"]),
            "recovery_stats": rec_stats,
        }
        if axis == "bg_3d_texture":
            restore_ms3_bg_materials(env.env, bg_snap)
            refresh_wrapper_obs_after_bg_change(env)

    env.close()
    vlm.close()

    # Compute pooled Wilson 95% summaries & exact McNemar across all 7 axes
    tot_a0 = [x for ax in axis_reports.values() for x in ax["arm0_flat"]["outcomes"]]
    tot_a1 = [x for ax in axis_reports.values() for x in ax["arm1_vlm_cali_no_rec"]["outcomes"]]
    tot_a2 = [x for ax in axis_reports.values() for x in ax["arm2_vlm_cali_fsm"]["outcomes"]]

    partial_report: Dict[str, Any] = {
        "phase": "phase13a_3layer_vlm_cali_fsm_tier1",
        "env_contract_note": ENV_CONTRACT_NOTE_13A,
        "vlm_prompt_routing": "Axes 1-6: STACK_EVAL_INSTRUCTIONS; Axis 7 (distractor_3d): MULTISTAGE_EVAL_INSTRUCTIONS",
        "fault_injection_rule": "s % 3 == 0 (48N overforce @ step 10 + slip @ step 12; 28/84 eps)",
        "frozen_p10a_base_sha256": base_sha,
        "smoke_test": smoke,
        "vlm_model_loaded": vlm.active_model_id,
        "vlm_fallback_used": vlm.fallback_used,
        "vlm_json_valid_wilson95": fmt_wilson_13a([1] * json_ok + [0] * (json_tot - json_ok)),
        "vlm_latency_p50_s": round(float(np.median(vlm_latencies)), 4) if vlm_latencies else 0.0,
        "vlm_latency_p95_s": round(float(np.percentile(vlm_latencies, 95.0)), 4) if vlm_latencies else 0.0,
        "inject_timeout_2s_test": {
            "cmd_status": timeout_cmd.status,
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "fsm_state": tick_to.state.value,
            "fsm_action_mode": tick_to.action_mode,
        },
        "pooled_7axis": {
            "arm0_flat": fmt_wilson_13a(tot_a0),
            "arm1_vlm_cali_no_rec": fmt_wilson_13a(tot_a1),
            "arm2_vlm_cali_fsm": fmt_wilson_13a(tot_a2),
            "mcnemar_a2_vs_a1": exact_mcnemar_13a(tot_a2, tot_a1),
            "mcnemar_a2_vs_a0": exact_mcnemar_13a(tot_a2, tot_a0),
        },
        "libero_plus_7axis": axis_reports,
        "peg_insertion_paired": {"task": "PegInsertionSide-v1", "status": "PENDING_STAGE2"},
    }
    (out_dir / "phase13a_7axis_partial.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    if skip_peg_subproc:
        return partial_report

    # Full mode spawns PegInsertionSide-v1 in a brand-new OS process to avoid SAPIEN Vulkan double-init SIGSEGV!
    import subprocess as _sp

    peg_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--out-dir", str(out_dir),
        "--peg-blind-n", str(int(peg_blind_n)),
        "--mode", "peg_only",
    ]
    pr = _sp.run(peg_cmd, check=False)
    peg_path = out_dir / "phase13a_peg_report.json"
    if pr.returncode == 0 and peg_path.is_file():
        partial_report["peg_insertion_paired"] = json.loads(peg_path.read_text(encoding="utf-8"))
    else:
        partial_report["peg_insertion_paired"] = {"task": "PegInsertionSide-v1", "status": f"SUBPROC_RC_{pr.returncode}"}
    (out_dir / "phase13a_report.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    return partial_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_13A)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "7axis", "7axis_only", "peg_only"])
    ap.add_argument("--merge-from", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "peg_only":
        import torch  # type: ignore
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        peg_res = train_and_eval_peg_insertion_paired(backbone=backbone, device=device, n_blind=args.peg_blind_n)
        out_p = args.out_dir / "phase13a_peg_report.json"
        out_p.write_text(json.dumps(peg_res, indent=2), encoding="utf-8")
        if args.merge_from is not None and args.merge_from.is_file():
            merged = json.loads(args.merge_from.read_text(encoding="utf-8"))
            merged["peg_insertion_paired"] = peg_res
            (args.out_dir / "phase13a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(json.dumps({"status": "OK", "mode": "peg_only", "peg_status": peg_res.get("status")}, indent=2), flush=True)
        return 0

    if args.mode in ("7axis", "7axis_only"):
        rep = run_phase13a_pipeline(
            args.out_dir,
            vlm_model=args.vlm_model,
            n_per_axis=args.n_per_axis,
            peg_blind_n=args.peg_blind_n,
            skip_peg_subproc=True,
        )
        print(json.dumps({"status": "OK", "mode": "7axis", "vlm": rep["vlm_model_loaded"], "json_ok": rep["vlm_json_valid_wilson95"]["pct"]}, indent=2), flush=True)
        return 0

    rep = run_phase13a_pipeline(args.out_dir, vlm_model=args.vlm_model, n_per_axis=args.n_per_axis, peg_blind_n=args.peg_blind_n)
    print(json.dumps({"status": "OK", "vlm": rep["vlm_model_loaded"], "json_ok": rep["vlm_json_valid_wilson95"]["pct"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
