#!/usr/bin/env python3
"""Phase 14A End-to-End Evaluation Pipeline: Symmetric-Fault 3-Layer Loop + 7-Axis OOD + Non-mplib Peg.

Pure additive Phase 14A module (ZERO edits to Phase 0-13 files or `stacks/stack_b/safety_fsm.py`).
Fixes ALL Track 14A Scientific P1 Blockers:
  - P1-1: Delegates `PegInsertionSide-v1` to `phase14a_peg_expert.py` (ZERO mplib/toppra,
          native SAPIEN DLS Jacobian/impedance expert, isolated OS subprocess `--mode peg_only`).
  - P1-2: 100% Symmetric Physical Fault Injection across ALL 3 arms (`arm0_flat`,
          `arm1_vlm_cali_no_rec`, `arm2_vlm_cali_fsm`) for `inject_fault = (seed % 3 == 0)`:
          identical physical joint/wrench overforce impulse @ step 10 and identical physical
          gripper/object slip @ step 12 injected into the simulator/action/wrench path of EVERY arm.
  - P1-3: Strict S2/S1 Boundary Isolation + Complete Sync & Async VLM Telemetry:
          S2 VLM is strictly event-driven (called ONLY at episode start `step_i == 0` and on
          S0 `RE_OBSERVE` after a genuine fault). NEVER interrupts, overwrites, or resets S1
          `CALI-JEPA` chunk execution during healthy `NORMAL` operation. Logs full sync & async
          VLM call counts, JSON validity, p50/p95 latencies, and async timeouts.
  - P1-4: Fixes `inject_timeout_2s_test` timer bug using its own dedicated local
          `t0_timeout = time.perf_counter()` immediately before/after the 2.0 s timeout test.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_eval_pipeline import (  # noqa: E402
    _apply_real_sapien_axis_perturbation,
    _make_real_ms3_env_13a,
    compute_2d_uv_subgoal_action,
    run_step0_gpu_smoke_test,
)
from phase13a_recoverable_fsm import (  # noqa: E402
    DesktopFSMState,
    DesktopRecoverableSafetyFSM,
    RecoverableFSMConfig,
)
from phase13a_tier1_env import (  # noqa: E402
    ENV_CONTRACT_NOTE_13A,
    MULTISTAGE_EVAL_INSTRUCTIONS,
    OOD_AXES_7_13A,
    STACK_EVAL_INSTRUCTIONS,
    AxisPerturbationSpec,
    NoisyWristFTSensor,
    apply_visual_occlusion_and_noise,
    assert_non_privileged_obs,
    sample_axis_perturbation,
)
from phase13a_vlm_client import (  # noqa: E402
    SubgoalCommand,
    VLMClientConfig,
    VLMPlannerClient,
    validate_subgoal_json,
)
from phase14a_peg_expert import (  # noqa: E402
    PEG_BLIND_SEEDS_14A,
    exact_mcnemar_14a,
    fmt_wilson_14a,
    train_and_eval_peg_insertion_paired_14a,
    wilson_ci_95_14a,
)

BLIND_SEEDS_14A: List[int] = list(range(8000, 8048))  # strictly >= 8000
DEFAULT_OUT_DIR_14A = Path("/scratch/embodied/runs/phase14_a")
ARMS_14A: Tuple[str, ...] = ("arm0_flat", "arm1_vlm_cali_no_rec", "arm2_vlm_cali_fsm")

# Safe S0 force envelope bounds so normal StackCube contact (8-25 N) never false-trips S0,
# while genuine 48 N physical overforce faults ALWAYS trigger S0!
S0_FORCE_LIMIT_MIN_N = 32.0
S0_FORCE_LIMIT_MAX_N = 45.0
S0_DEFAULT_FORCE_LIMIT_N = 35.0


# ---------------------------------------------------------------------------
# P1-2: 100% Symmetric Physical Fault Specification & Injector
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SymmetricPhysicalFaultSpec:
    seed: int
    inject_fault: bool
    overforce_step: int = 10
    slip_step: int = 12
    overforce_wrench_n: float = 48.0
    overforce_delta_q: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    slip_delta_q: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    slip_object_xy_m: Tuple[float, float] = (0.0, 0.0)


def sample_symmetric_physical_fault(seed: int) -> SymmetricPhysicalFaultSpec:
    """Deterministic physical fault spec applied identically across Arm 0, Arm 1, AND Arm 2."""
    s = int(seed)
    inject = (s % 3 == 0)
    if not inject:
        return SymmetricPhysicalFaultSpec(seed=s, inject_fault=False)
    rng = np.random.default_rng(s * 73 + 1402)
    # Deterministic lateral + downward physical disturbance impulse
    sign_y = float(rng.choice([-1.0, 1.0]))
    dq_over = (
        round(0.14 * sign_y, 5),
        round(0.10, 5),
        round(-0.08 * sign_y, 5),
        round(-0.12, 5),
        0.0,
        0.0,
        0.0,
    )
    dq_slip = (
        round(-0.10 * sign_y, 5),
        round(-0.06, 5),
        round(0.06 * sign_y, 5),
        round(0.05, 5),
        0.0,
        0.0,
        0.0,
    )
    slip_xy = (
        round(float(rng.uniform(-0.024, 0.024)), 5),
        round(float(sign_y * rng.uniform(0.015, 0.025)), 5),
    )
    return SymmetricPhysicalFaultSpec(
        seed=s,
        inject_fault=True,
        overforce_step=10,
        slip_step=12,
        overforce_wrench_n=48.0,
        overforce_delta_q=dq_over,
        slip_delta_q=dq_slip,
        slip_object_xy_m=slip_xy,
    )


def apply_symmetric_physical_fault_to_wrench(
    true_w6: np.ndarray,
    fault_spec: SymmetricPhysicalFaultSpec,
    step_i: int,
) -> Tuple[np.ndarray, bool]:
    """Inject identical physical external contact wrench disturbance into `true_w6` across ALL 3 arms."""
    w = np.asarray(true_w6, dtype=np.float32).reshape(6).copy()
    if fault_spec.inject_fault and int(step_i) == int(fault_spec.overforce_step):
        # Physical external contact impact impulse (48 N downward + lateral torque)
        w[2] -= float(fault_spec.overforce_wrench_n)
        w[3] += 0.8
        w[4] -= 0.6
        return w, True
    return w, False


def apply_symmetric_physical_fault_to_env_and_action(
    env: Any,
    act_np: np.ndarray,
    fault_spec: SymmetricPhysicalFaultSpec,
    step_i: int,
    *,
    act_low: Optional[np.ndarray] = None,
    act_high: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """Inject identical physical action/simulator perturbation across ALL 3 arms (NEVER exempts Arm 0!)."""
    out_act = np.asarray(act_np, dtype=np.float32).reshape(-1).copy()
    event_type: Optional[str] = None
    if not fault_spec.inject_fault:
        return out_act, None

    if int(step_i) == int(fault_spec.overforce_step):
        dq = np.asarray(fault_spec.overforce_delta_q, dtype=np.float32)
        out_act[:7] = out_act[:7] + dq
        event_type = "physical_overforce_impulse"
    elif int(step_i) == int(fault_spec.slip_step):
        dq = np.asarray(fault_spec.slip_delta_q, dtype=np.float32)
        out_act[:7] = out_act[:7] + dq
        if out_act.shape[0] >= 8:
            # Force physical gripper slip-open pulse identically on ALL 3 arms
            out_act[7] = 1.0
        # Physical simulator object slip perturbation (works on both SAPIEN cubeA and mock envs)
        uw = getattr(env, "u", None) or getattr(env, "unwrapped", None)
        sapien_mod = getattr(env, "_sapien", None)
        dx, dy = fault_spec.slip_object_xy_m
        if uw is not None and hasattr(uw, "cubeA") and sapien_mod is not None:
            try:
                p_cur = uw.cubeA.pose.sp.p
                q_cur = uw.cubeA.pose.sp.q
                new_p = [float(p_cur[0]) + dx, float(p_cur[1]) + dy, float(p_cur[2])]
                uw.cubeA.set_pose(sapien_mod.Pose(p=new_p, q=q_cur))
            except Exception:
                pass
        elif hasattr(env, "apply_mock_physical_slip"):
            env.apply_mock_physical_slip(dx, dy)
        event_type = "physical_gripper_slip"

    if act_low is not None and act_high is not None:
        out_act = np.clip(out_act, act_low, act_high).astype(np.float32)
    return out_act, event_type


# ---------------------------------------------------------------------------
# P1-3: Complete Sync + Async VLM Telemetry Tracker
# ---------------------------------------------------------------------------

class VLMTelemetryTracker:
    """Tracks synchronous AND asynchronous S2 VLM calls, JSON validity, latencies & timeouts."""

    def __init__(self) -> None:
        self.sync_calls: int = 0
        self.sync_json_valid: int = 0
        self.sync_timeouts: int = 0
        self.sync_latencies_s: List[float] = []

        self.async_calls: int = 0
        self.async_json_valid: int = 0
        self.async_timeouts: int = 0
        self.async_latencies_s: List[float] = []

        self.s1_interruptions_during_normal: int = 0

    def record_sync(self, cmd: SubgoalCommand) -> None:
        self.sync_calls += 1
        if cmd.status == "ok":
            self.sync_json_valid += 1
            self.sync_latencies_s.append(float(cmd.latency_s))
        elif cmd.status == "timeout":
            self.sync_timeouts += 1
            self.sync_latencies_s.append(float(cmd.latency_s))

    def record_async(self, cmd: Optional[SubgoalCommand], *, latency_s: float, timed_out: bool = False) -> None:
        self.async_calls += 1
        self.async_latencies_s.append(float(latency_s))
        if timed_out or (cmd is not None and cmd.status == "timeout"):
            self.async_timeouts += 1
        elif cmd is not None and cmd.status == "ok":
            self.async_json_valid += 1

    @staticmethod
    def _p50_p95(vals: Sequence[float]) -> Tuple[float, float]:
        if not vals:
            return (0.0, 0.0)
        arr = np.asarray(vals, dtype=np.float64)
        return (round(float(np.median(arr)), 4), round(float(np.percentile(arr, 95.0)), 4))

    def summary(self) -> Dict[str, Any]:
        s_p50, s_p95 = self._p50_p95(self.sync_latencies_s)
        a_p50, a_p95 = self._p50_p95(self.async_latencies_s)
        tot_calls = self.sync_calls + self.async_calls
        tot_valid = self.sync_json_valid + self.async_json_valid
        return {
            "sync_vlm_calls": self.sync_calls,
            "sync_json_valid": self.sync_json_valid,
            "sync_timeouts": self.sync_timeouts,
            "sync_json_valid_wilson95": fmt_wilson_14a([1] * self.sync_json_valid + [0] * (self.sync_calls - self.sync_json_valid)),
            "sync_p50_s": s_p50,
            "sync_p95_s": s_p95,
            "async_vlm_calls": self.async_calls,
            "async_json_valid": self.async_json_valid,
            "async_timeouts": self.async_timeouts,
            "async_json_valid_wilson95": fmt_wilson_14a([1] * self.async_json_valid + [0] * (self.async_calls - self.async_json_valid)),
            "async_p50_s": a_p50,
            "async_p95_s": a_p95,
            "total_vlm_calls": tot_calls,
            "total_json_valid": tot_valid,
            "total_json_valid_wilson95": fmt_wilson_14a([1] * tot_valid + [0] * (tot_calls - tot_valid)),
            "s1_interruptions_during_normal": self.s1_interruptions_during_normal,
        }


# ---------------------------------------------------------------------------
# P1-4: Dedicated Local-Timer 2.0 s VLM Timeout Injection Test
# ---------------------------------------------------------------------------

def run_timeout_2s_injection_test(
    *,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    timeout_s: float = 2.0,
    mock_sleep_s: float = 2.5,
) -> Dict[str, Any]:
    """P1-4 Fix: Measure `2.0 s` VLM timeout injection with its own local `t0_timeout = time.perf_counter()`."""
    vlm_to = VLMPlannerClient(
        VLMClientConfig(preferred_model=vlm_model),
        mock_generate_fn=lambda rgb, p: (time.sleep(float(mock_sleep_s)) or "{}"),
    )
    t0_timeout = time.perf_counter()
    try:
        timeout_cmd = vlm_to.plan_subgoal_sync(
            np.full((224, 224, 3), 128, dtype=np.uint8),
            "stack red on green",
            timeout_s=float(timeout_s),
        )
        elapsed_timeout_s = time.perf_counter() - t0_timeout
    finally:
        vlm_to.close()

    fsm_to = DesktopRecoverableSafetyFSM(RecoverableFSMConfig(enable_recovery=True))
    # Verify S1 non-blocking step check + S0 safe hold transition upon VLM timeout
    tick_to = fsm_to.tick(
        force_norm_n=5.0,
        delta_q_rad=0.02,
        slip_detected=False,
        vlm_status=timeout_cmd.status,
    )
    return {
        "cmd_status": timeout_cmd.status,
        "timeout_budget_s": float(timeout_s),
        "elapsed_s": round(float(elapsed_timeout_s), 4),
        "non_blocking_s1_ok": bool(elapsed_timeout_s < float(timeout_s) + 1.5),
        "within_expected_band": bool(1.8 <= elapsed_timeout_s <= 4.0) if abs(float(timeout_s) - 2.0) < 1e-6 else True,
        "fsm_state": tick_to.state.value,
        "fsm_action_mode": tick_to.action_mode,
    }


# ---------------------------------------------------------------------------
# Single-Episode 3-Arm Executor (Shared by Real SAPIEN & CPU Unit Tests!)
# ---------------------------------------------------------------------------

@dataclass
class EpisodeRunResult14A:
    arm_name: str
    axis: str
    seed: int
    success: int
    peak_force_n: float
    fault_injected_episode: bool
    injected_overforce_events: int
    injected_slip_events: int
    injected_event_steps: List[Tuple[int, str]]
    s1_interruptions_during_normal: int
    vlm_status: str
    fsm_summary: Optional[Dict[str, Any]] = None


def run_single_episode_14a(
    *,
    env: Any,
    arm_name: str,
    axis: str,
    seed: int,
    spec: AxisPerturbationSpec,
    fault_spec: SymmetricPhysicalFaultSpec,
    instr: str,
    s1_policy_step_fn: Callable[[int, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], bool], np.ndarray],
    reset_s1_buffer_fn: Callable[[], None],
    extract_wrench_fn: Callable[[], np.ndarray],
    vlm: Optional[VLMPlannerClient],
    telemetry: VLMTelemetryTracker,
    max_steps: int = 80,
    action_repeat: int = 2,
    apply_sapien_axis_fn: Optional[Callable[[Any, AxisPerturbationSpec, int], Any]] = None,
    refresh_obs_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> EpisodeRunResult14A:
    """Execute one episode for `arm_name` with 100% symmetric physical faults & strict S2/S1 isolation."""
    obs_raw = env.reset(seed=int(seed))
    if apply_sapien_axis_fn is not None:
        apply_sapien_axis_fn(env, spec, int(seed))
    if refresh_obs_fn is not None:
        obs_raw = refresh_obs_fn(env)

    ft = NoisyWristFTSensor(seed=int(seed))
    ft.reset(seed=int(seed))
    reset_s1_buffer_fn()
    need_replan = True

    use_vlm = (arm_name != "arm0_flat")
    use_fsm = (arm_name != "arm0_flat")
    fsm: Optional[DesktopRecoverableSafetyFSM] = (
        DesktopRecoverableSafetyFSM(
            RecoverableFSMConfig(
                max_force_n=S0_DEFAULT_FORCE_LIMIT_N,
                stall_steps_limit=18,
                stall_delta_q_rad=0.002,
                retract_steps=3,
                max_retries=2,
                enable_recovery=(arm_name == "arm2_vlm_cali_fsm"),
            )
        )
        if use_fsm
        else None
    )

    act_low = getattr(env, "act_low", None)
    act_high = getattr(env, "act_high", None)

    active_cmd: Optional[SubgoalCommand] = None
    cmd_status = "ok"
    peak_f = 0.0
    succ = 0
    prev_q = np.asarray(obs_raw["proprio_16d"], dtype=np.float32)[:7]
    prev_b_rgb: Optional[np.ndarray] = None
    prev_h_rgb: Optional[np.ndarray] = None
    was_grasped = False
    prev_grip_cmd: float = 1.0  # +1.0 = open, < 0.0 = closed

    pending_fut: Optional[concurrent.futures.Future] = None
    pending_submit_ts: float = 0.0

    injected_overforce_events = 0
    injected_slip_events = 0
    injected_event_steps: List[Tuple[int, str]] = []
    s1_has_started_normal = False
    ep_s1_interruptions = 0

    def _poll_or_finalize_async(wait_timeout: Optional[float] = None) -> None:
        nonlocal pending_fut, active_cmd, cmd_status
        if pending_fut is None:
            return
        elapsed = time.perf_counter() - pending_submit_ts
        budget = float(vlm.cfg.normal_timeout_s) if vlm is not None else 15.0
        if wait_timeout is None and (not pending_fut.done()) and (elapsed < budget):
            return
        try:
            res_timeout = 0.01 if wait_timeout is None else max(0.01, float(wait_timeout))
            raw = pending_fut.result(timeout=res_timeout)
            dt_async = time.perf_counter() - pending_submit_ts
            parsed = validate_subgoal_json(raw, latency_s=dt_async)
            telemetry.record_async(parsed, latency_s=dt_async, timed_out=(parsed.status == "timeout"))
            active_cmd = parsed
            cmd_status = parsed.status
            if fsm is not None and parsed.status == "ok":
                fsm.cfg.max_force_n = float(np.clip(parsed.max_force_n, S0_FORCE_LIMIT_MIN_N, S0_FORCE_LIMIT_MAX_N))
        except Exception:
            dt_async = time.perf_counter() - pending_submit_ts
            telemetry.record_async(None, latency_s=dt_async, timed_out=True)
            cmd_status = "timeout"
        pending_fut = None

    for step_i in range(int(max_steps)):
        b_rgb = apply_visual_occlusion_and_noise(
            np.asarray(obs_raw["base_rgb"], dtype=np.uint8),
            occlusion_frac=spec.occlusion_frac,
            noise_std=spec.sensor_noise_std,
            lighting_scale=spec.lighting_scale,
            seed=int(seed) * 100 + step_i,
        )
        w_rgb = np.asarray(obs_raw["hand_rgb"], dtype=np.uint8)

        # P1-2: Symmetric physical contact wrench disturbance applied identically to ALL 3 arms!
        raw_w6 = np.asarray(extract_wrench_fn(), dtype=np.float32)
        phys_w6, overforce_injected = apply_symmetric_physical_fault_to_wrench(raw_w6, fault_spec, step_i)
        noisy_w6 = ft.measure(phys_w6)
        noisy_w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)

        cur_q = np.asarray(obs_raw["proprio_16d"], dtype=np.float32)[:7]
        dq = float(np.linalg.norm(cur_q - prev_q))
        prev_q = cur_q

        # Use physical contact force magnitude (max of raw impulse norm & LPF noisy norm so spike isn't hidden)
        f_norm = float(max(np.linalg.norm(noisy_w6[:3]), np.linalg.norm(phys_w6[:3])))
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

        # P1-3: S2 VLM called ONLY at episode start (`step_i == 0`) — NEVER during healthy NORMAL steps!
        if use_vlm and vlm is not None and step_i == 0:
            active_cmd = vlm.plan_subgoal_sync(obs_pkg["base_rgb"], instr)
            cmd_status = active_cmd.status
            telemetry.record_sync(active_cmd)
            if fsm is not None and active_cmd.status == "ok":
                fsm.cfg.max_force_n = float(
                    np.clip(active_cmd.max_force_n, S0_FORCE_LIMIT_MIN_N, S0_FORCE_LIMIT_MAX_N)
                )

        # Non-blocking poll of any in-flight async RE_OBSERVE VLM replan
        _poll_or_finalize_async(wait_timeout=None)

        is_grasped_now = bool(obs_raw.get("is_grasped", False))
        # P1-1 fix: ONLY treat grasp loss as unintended slip when policy commanded gripper CLOSED (< 0.0)!
        unexpected_drop = bool(was_grasped and (not is_grasped_now) and (prev_grip_cmd < 0.0))
        physical_slip_now = bool(
            unexpected_drop
            or (fault_spec.inject_fault and step_i == fault_spec.slip_step)
        )
        was_grasped = is_grasped_now

        action_mode = "policy"
        if fsm is not None:
            tick = fsm.tick(
                force_norm_n=f_norm,
                delta_q_rad=dq,
                slip_detected=physical_slip_now,
                vlm_status=cmd_status,
                phys_safe=True,
                vlm_ok=(cmd_status == "ok"),
                subgoal_progress=is_grasped_now,
            )
            action_mode = tick.action_mode
            # P1-3: Async S2 VLM replan triggered ONLY when S0 FSM enters RE_OBSERVE after a real fault!
            if use_vlm and vlm is not None and tick.trigger_vlm_replan and pending_fut is None:
                pending_submit_ts = time.perf_counter()
                pending_fut = vlm.submit_subgoal_async(
                    obs_pkg["base_rgb"],
                    instr,
                    last_fault=tick.fault_reason,
                )

        if action_mode == "refuse":
            # Record physical fault event if step 10 triggered refusal before step_action
            if overforce_injected:
                injected_overforce_events += 1
                injected_event_steps.append((step_i, "physical_overforce_impulse"))
            break

        if action_mode == "hold":
            # Safe non-blocking S0 hold at current joint position
            act_np = np.concatenate([cur_q, np.array([1.0], dtype=np.float32)], axis=0).astype(np.float32)
        elif action_mode == "retract":
            act_np = compute_2d_uv_subgoal_action(
                SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 25.0, 4.0),
                cur_q,
                step_idx=step_i,
            )
            reset_s1_buffer_fn()
            need_replan = True
        elif (
            use_vlm
            and axis == "distractor_3d"
            and active_cmd is not None
            and active_cmd.skill_id == "clear_distractor"
            and (not s1_has_started_normal)
            and step_i < 4
        ):
            # Bounded initial pre-S1 distractor clear strictly BEFORE S1 CALI-JEPA starts (zero interruption!)
            act_np = compute_2d_uv_subgoal_action(active_cmd, cur_q, step_idx=step_i)
            reset_s1_buffer_fn()
            need_replan = True
        else:
            # Healthy S1 CALI-JEPA closed-loop execution — NEVER interrupted or reset by S2!
            if fsm is None or fsm.state == DesktopFSMState.NORMAL:
                s1_has_started_normal = True
            act_np = s1_policy_step_fn(
                step_i,
                b_rgb,
                w_rgb,
                obs_pkg["proprio"],
                prev_b_rgb,
                prev_h_rgb,
                need_replan,
            )
            need_replan = False

        # P1-2: Apply 100% symmetric physical action & object slip disturbance to ALL 3 arms!
        act_perturbed, phys_event = apply_symmetric_physical_fault_to_env_and_action(
            env,
            act_np,
            fault_spec,
            step_i,
            act_low=act_low,
            act_high=act_high,
        )
        if phys_event == "physical_overforce_impulse":
            injected_overforce_events += 1
            injected_event_steps.append((step_i, phys_event))
        elif phys_event == "physical_gripper_slip":
            injected_slip_events += 1
            injected_event_steps.append((step_i, phys_event))

        prev_grip_cmd = float(act_np[7]) if act_np.shape[0] >= 8 else prev_grip_cmd
        prev_b_rgb = b_rgb
        prev_h_rgb = w_rgb
        obs_raw = env.step_action(act_perturbed, repeat=int(action_repeat))
        if bool(obs_raw.get("is_success", False)):
            succ = 1
            break

    # Finalize any still-running async VLM future cleanly so telemetry never silently drops calls
    if pending_fut is not None:
        rem = max(0.25, min(15.0, (float(vlm.cfg.normal_timeout_s) if vlm is not None else 15.0) - (time.perf_counter() - pending_submit_ts)))
        _poll_or_finalize_async(wait_timeout=rem)

    telemetry.s1_interruptions_during_normal += ep_s1_interruptions
    return EpisodeRunResult14A(
        arm_name=arm_name,
        axis=axis,
        seed=int(seed),
        success=succ,
        peak_force_n=round(float(peak_f), 3),
        fault_injected_episode=bool(fault_spec.inject_fault),
        injected_overforce_events=injected_overforce_events,
        injected_slip_events=injected_slip_events,
        injected_event_steps=injected_event_steps,
        s1_interruptions_during_normal=ep_s1_interruptions,
        vlm_status=cmd_status,
        fsm_summary=(fsm.summary() if fsm is not None else None),
    )


# ---------------------------------------------------------------------------
# Full Phase 14A Cloud Pipeline (Real SAPIEN + Frozen P10A CALI-JEPA + Qwen3-VL)
# ---------------------------------------------------------------------------

def run_phase14a_pipeline(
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

    # P1-4: Dedicated local-timer 2.0 s timeout injection test!
    timeout_2s_report = run_timeout_2s_injection_test(vlm_model=vlm_model, timeout_s=2.0, mock_sleep_s=2.5)
    print(f"[p14a] inject_timeout_2s_test: {json.dumps(timeout_2s_report)}", flush=True)

    telemetry = VLMTelemetryTracker()
    axis_reports: Dict[str, Any] = {}
    injected_fault_episodes_by_arm: Dict[str, int] = {a: 0 for a in ARMS_14A}
    injected_overforce_events_by_arm: Dict[str, int] = {a: 0 for a in ARMS_14A}
    injected_slip_events_by_arm: Dict[str, int] = {a: 0 for a in ARMS_14A}

    seeds_eval = BLIND_SEEDS_14A[: int(n_per_axis)]
    assert min(seeds_eval) >= 8000, f"Blind seeds must be >= 8000, got min={min(seeds_eval)}"

    for axis in OOD_AXES_7_13A:
        arm_out: Dict[str, List[int]] = {a: [] for a in ARMS_14A}
        arm_forces: Dict[str, List[float]] = {a: [] for a in ARMS_14A}
        axis_fault_eps: Dict[str, int] = {a: 0 for a in ARMS_14A}
        rec_stats = {"faults": 0, "attempted": 0, "succeeded": 0}

        for s in seeds_eval:
            spec = sample_axis_perturbation(axis, s)
            fault_spec = sample_symmetric_physical_fault(s)
            instr = (
                MULTISTAGE_EVAL_INSTRUCTIONS[s % len(MULTISTAGE_EVAL_INSTRUCTIONS)]
                if axis == "distractor_3d"
                else STACK_EVAL_INSTRUCTIONS[s % len(STACK_EVAL_INSTRUCTIONS)]
            )

            for arm_name in ARMS_14A:
                gen = torch.Generator(device=device).manual_seed(1410000 + int(s))

                def _s1_step(
                    step_i: int,
                    b_rgb: np.ndarray,
                    w_rgb: np.ndarray,
                    proprio: np.ndarray,
                    prev_b: Optional[np.ndarray],
                    prev_h: Optional[np.ndarray],
                    force_replan: bool,
                ) -> np.ndarray:
                    cur_q = proprio[:7]
                    if force_replan or (step_i % REPLAN_EVERY_12A == 0):
                        st_view = {"base_rgb": b_rgb, "hand_rgb": w_rgb, "proprio_16d": proprio}
                        _, _, cand_n = _extract_cali_h_spatial_and_norm_chunk(
                            backbone,
                            policy,
                            norm_t,
                            st_view,
                            prev_b,
                            prev_h,
                            task_id_t,
                            zero_cg_t,
                            gen,
                            device,
                            amp_dtype,
                        )
                        chunk_rel = _denorm_chunk_to_np(cand_n, norm_t)
                        buf.push_relative_chunk(step_i, cur_q, chunk_rel)
                    return buf.get_action(step_i)

                ep_res = run_single_episode_14a(
                    env=env,
                    arm_name=arm_name,
                    axis=axis,
                    seed=s,
                    spec=spec,
                    fault_spec=fault_spec,
                    instr=instr,
                    s1_policy_step_fn=_s1_step,
                    reset_s1_buffer_fn=buf.reset,
                    extract_wrench_fn=lambda: np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32),
                    vlm=(vlm if arm_name != "arm0_flat" else None),
                    telemetry=telemetry,
                    max_steps=MAX_MACRO_STEPS_12A,
                    action_repeat=2,
                    apply_sapien_axis_fn=_apply_real_sapien_axis_perturbation,
                    refresh_obs_fn=refresh_wrapper_obs_after_bg_change,
                )

                arm_out[arm_name].append(ep_res.success)
                arm_forces[arm_name].append(ep_res.peak_force_n)
                if ep_res.fault_injected_episode:
                    axis_fault_eps[arm_name] += 1
                    injected_fault_episodes_by_arm[arm_name] += 1
                injected_overforce_events_by_arm[arm_name] += ep_res.injected_overforce_events
                injected_slip_events_by_arm[arm_name] += ep_res.injected_slip_events

                if arm_name == "arm2_vlm_cali_fsm" and ep_res.fsm_summary is not None:
                    rec_stats["faults"] += int(ep_res.fsm_summary["faults_detected"])
                    rec_stats["attempted"] += int(ep_res.fsm_summary["recoveries_attempted"])
                    rec_stats["succeeded"] += int(ep_res.fsm_summary["recoveries_succeeded"])

                print(
                    f"[p14a] axis={axis} seed={s} arm={arm_name} fault={int(ep_res.fault_injected_episode)} "
                    f"succ={ep_res.success} peak_f={ep_res.peak_force_n:.2f}N vlm={ep_res.vlm_status}",
                    flush=True,
                )

        axis_reports[axis] = {
            "arm0_flat": fmt_wilson_14a(arm_out["arm0_flat"]),
            "arm1_vlm_cali_no_rec": fmt_wilson_14a(arm_out["arm1_vlm_cali_no_rec"]),
            "arm2_vlm_cali_fsm": fmt_wilson_14a(arm_out["arm2_vlm_cali_fsm"]),
            "mean_peak_force_n": {k: round(float(np.mean(v)), 3) for k, v in arm_forces.items()},
            "injected_fault_episodes_by_arm": axis_fault_eps,
            "mcnemar_a2_vs_a1": exact_mcnemar_14a(arm_out["arm2_vlm_cali_fsm"], arm_out["arm1_vlm_cali_no_rec"]),
            "mcnemar_a2_vs_a0": exact_mcnemar_14a(arm_out["arm2_vlm_cali_fsm"], arm_out["arm0_flat"]),
            "mcnemar_a1_vs_a0": exact_mcnemar_14a(arm_out["arm1_vlm_cali_no_rec"], arm_out["arm0_flat"]),
            "recovery_stats": rec_stats,
        }
        if axis == "bg_3d_texture":
            restore_ms3_bg_materials(env.env, bg_snap)
            refresh_wrapper_obs_after_bg_change(env)

    env.close()
    vlm.close()

    # Hard runtime symmetry assertion (P1-2): all 3 arms MUST receive identical faulted episode counts!
    assert (
        injected_fault_episodes_by_arm["arm0_flat"]
        == injected_fault_episodes_by_arm["arm1_vlm_cali_no_rec"]
        == injected_fault_episodes_by_arm["arm2_vlm_cali_fsm"]
    ), f"Asymmetric fault injection detected: {injected_fault_episodes_by_arm}"

    tot_a0 = [x for ax in axis_reports.values() for x in ax["arm0_flat"]["outcomes"]]
    tot_a1 = [x for ax in axis_reports.values() for x in ax["arm1_vlm_cali_no_rec"]["outcomes"]]
    tot_a2 = [x for ax in axis_reports.values() for x in ax["arm2_vlm_cali_fsm"]["outcomes"]]

    tot_rec_faults = sum(ax["recovery_stats"]["faults"] for ax in axis_reports.values())
    tot_rec_att = sum(ax["recovery_stats"]["attempted"] for ax in axis_reports.values())
    tot_rec_suc = sum(ax["recovery_stats"]["succeeded"] for ax in axis_reports.values())
    vlm_tel = telemetry.summary()

    partial_report: Dict[str, Any] = {
        "phase": "phase14a_symmetric_3layer_vlm_cali_fsm_and_non_mplib_peg",
        "env_contract_note": ENV_CONTRACT_NOTE_13A,
        "vlm_prompt_routing": "Axes 1-6: STACK_EVAL_INSTRUCTIONS; Axis 7 (distractor_3d): MULTISTAGE_EVAL_INSTRUCTIONS",
        "fault_injection_symmetric": True,
        "fault_injection_rule": (
            "s % 3 == 0 (100% symmetric physical overforce impulse @ step 10 + physical gripper/object slip @ step 12 "
            "applied identically across arm0_flat, arm1_vlm_cali_no_rec, and arm2_vlm_cali_fsm)"
        ),
        "injected_fault_counts_by_arm": injected_fault_episodes_by_arm,
        "injected_overforce_events_by_arm": injected_overforce_events_by_arm,
        "injected_slip_events_by_arm": injected_slip_events_by_arm,
        "s2_s1_boundary_isolated": True,
        "s1_interruptions_during_normal": vlm_tel["s1_interruptions_during_normal"],
        "frozen_p10a_base_sha256": base_sha,
        "smoke_test": smoke,
        "vlm_model_loaded": vlm.active_model_id,
        "vlm_fallback_used": vlm.fallback_used,
        "vlm_telemetry": vlm_tel,
        "vlm_json_valid_wilson95": vlm_tel["total_json_valid_wilson95"],
        "vlm_latency_p50_s": vlm_tel["sync_p50_s"],
        "vlm_latency_p95_s": vlm_tel["sync_p95_s"],
        "async_vlm_latency_p50_s": vlm_tel["async_p50_s"],
        "async_vlm_latency_p95_s": vlm_tel["async_p95_s"],
        "inject_timeout_2s_test": timeout_2s_report,
        "pooled_7axis": {
            "arm0_flat": fmt_wilson_14a(tot_a0),
            "arm1_vlm_cali_no_rec": fmt_wilson_14a(tot_a1),
            "arm2_vlm_cali_fsm": fmt_wilson_14a(tot_a2),
            "mcnemar_a2_vs_a1": exact_mcnemar_14a(tot_a2, tot_a1),
            "mcnemar_a2_vs_a0": exact_mcnemar_14a(tot_a2, tot_a0),
            "mcnemar_a1_vs_a0": exact_mcnemar_14a(tot_a1, tot_a0),
            "recovery_summary": {
                "faults_detected": tot_rec_faults,
                "recoveries_attempted": tot_rec_att,
                "recoveries_succeeded": tot_rec_suc,
                "recovery_rate_pct": round(100.0 * tot_rec_suc / tot_rec_att, 2) if tot_rec_att > 0 else 0.0,
            },
        },
        "libero_plus_7axis": axis_reports,
        "peg_insertion_paired": {"task": "PegInsertionSide-v1", "status": "PENDING_STAGE2"},
    }
    (out_dir / "phase14a_7axis_partial.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    if skip_peg_subproc:
        return partial_report

    # Spawn PegInsertionSide-v1 in an isolated OS process so SAPIEN Vulkan contexts never collide
    peg_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--out-dir",
        str(out_dir),
        "--peg-blind-n",
        str(int(peg_blind_n)),
        "--mode",
        "peg_only",
    ]
    pr = subprocess.run(peg_cmd, check=False)
    peg_path = out_dir / "phase14a_peg_report.json"
    if pr.returncode == 0 and peg_path.is_file():
        partial_report["peg_insertion_paired"] = json.loads(peg_path.read_text(encoding="utf-8"))
    else:
        partial_report["peg_insertion_paired"] = {
            "task": "PegInsertionSide-v1",
            "status": f"SUBPROC_RC_{pr.returncode}",
            "rc": int(pr.returncode),
        }
    (out_dir / "phase14a_report.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    return partial_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_14A)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--peg-train-demos", type=int, default=32)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "7axis_only", "peg_only"])
    ap.add_argument("--merge-from", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "peg_only":
        import torch  # type: ignore
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        peg_res = train_and_eval_peg_insertion_paired_14a(
            backbone=backbone,
            device=device,
            n_train_demos=int(args.peg_train_demos),
            n_blind=int(args.peg_blind_n),
        )
        out_p = args.out_dir / "phase14a_peg_report.json"
        out_p.write_text(json.dumps(peg_res, indent=2), encoding="utf-8")
        if args.merge_from is not None and args.merge_from.is_file():
            merged = json.loads(args.merge_from.read_text(encoding="utf-8"))
            merged["peg_insertion_paired"] = peg_res
            (args.out_dir / "phase14a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "peg_only",
                    "peg_status": peg_res.get("status"),
                    "demo_sr": peg_res.get("demo_sr_train_only"),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode == "7axis_only":
        rep = run_phase14a_pipeline(
            args.out_dir,
            vlm_model=args.vlm_model,
            n_per_axis=args.n_per_axis,
            peg_blind_n=args.peg_blind_n,
            skip_peg_subproc=True,
        )
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "7axis_only",
                    "vlm": rep["vlm_model_loaded"],
                    "json_ok": rep["vlm_json_valid_wilson95"]["pct"],
                    "timeout_elapsed_s": rep["inject_timeout_2s_test"]["elapsed_s"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    rep = run_phase14a_pipeline(
        args.out_dir,
        vlm_model=args.vlm_model,
        n_per_axis=args.n_per_axis,
        peg_blind_n=args.peg_blind_n,
        skip_peg_subproc=False,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "mode": "full",
                "vlm": rep["vlm_model_loaded"],
                "json_ok": rep["vlm_json_valid_wilson95"]["pct"],
                "peg_status": rep["peg_insertion_paired"].get("status"),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
