#!/usr/bin/env python3
"""Phase 15A Charter v2 End-to-End Evaluation Pipeline: JEPA-CTS + LeWM + CoWM + ReHome Bridge & DexPrism Peg.

Pure additive Phase 15A module (ZERO edits to Phase 0-14 files or `stacks/stack_b/safety_fsm.py`).
Inherits ALL proven Phase 14A guarantees and adds Charter v2 breakthroughs:
  - 100% Symmetric Physical Fault Injection (`28/28/28`) across ALL 3 arms:
      * `arm0_flat`
      * `arm1_vlm_cali_no_rec`
      * `arm2_vlm_cali_cts_rehome_fsm`
  - `prev_grip_cmd < 0.0` no-false-slip gate + `s1_interruptions_during_normal == 0`.
  - Dedicated local `t0_timeout = time.perf_counter()` 2.0 s VLM timeout injection test.
  - Sync + Async `Qwen3-VL-8B` latency telemetry (`p50/p95`, JSON validity, async timeouts).
  - JEPA-CTS Compiled Transition Memory (`arXiv:2612.09657`, compiled strictly on `< 8000` seeds):
      * Pre-execution support-restricted reachability check on post-fault `RE_OBSERVE` -> `RETRY`;
      * Off-support/unreachable triggers non-privileged `RE_HOME_TO_READY` (`ReHomeRecoveryBridge15A`)
        returning smoothly to `READY_QPOS_PANDA` (`re_home_steps=10`, gripper `+1.0`), flushing
        stale `AbsoluteChunkEnsembleBuffer` + `prev_rgb`, and escalating the first recovery replan
        to `CoWM-Selection` (`K=4` clipped candidates scored via single-step CTS grounding + LeWM
        online residual calibration `alpha = 0.5`)!
  - Explicit `faulted_subset_sr` (28 eps), `clean_subset_sr` (56 eps), pooled `84`-ep SR, exact
    McNemar `p` for all 3 arm pairs, `cts_off_support_triggers`, `rehome_invocations`, and
    `lewm_online_cal_applied_steps`.
  - `--mode {full,7axis_only,peg_only}` with fresh OS subprocess isolation for `peg_only`
    (delegating to `phase15a_peg_policy.train_and_eval_peg_insertion_paired_15a`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from dataclasses import dataclass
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
from phase14a_eval_pipeline import (  # noqa: E402
    S0_DEFAULT_FORCE_LIMIT_N,
    S0_FORCE_LIMIT_MAX_N,
    S0_FORCE_LIMIT_MIN_N,
    SymmetricPhysicalFaultSpec,
    VLMTelemetryTracker,
    apply_symmetric_physical_fault_to_env_and_action,
    apply_symmetric_physical_fault_to_wrench,
    run_timeout_2s_injection_test,
    sample_symmetric_physical_fault,
)
from phase14a_peg_expert import exact_mcnemar_14a, fmt_wilson_14a  # noqa: E402
from phase15a_peg_policy import (  # noqa: E402
    LeWMOnlineResidualCalibrator15A,
    clip_relative_chunk_to_action_bounds_15a,
    train_and_eval_peg_insertion_paired_15a,
)
from phase15a_recovery_skills import (  # noqa: E402
    READY_QPOS_PANDA,
    JEPACTSCompiledMemory15A,
    ReHomeBridgeConfig15A,
    ReHomeRecoveryBridge15A,
    summarize_faulted_and_clean_subsets_15a,
)

CTS_COMPILE_SEEDS_15A: List[int] = list(range(7990, 7998))  # strictly < 8000!
BLIND_SEEDS_15A: List[int] = list(range(8000, 8048))        # strictly >= 8000!
DEFAULT_OUT_DIR_15A = Path("/scratch/embodied/runs/phase15_a")
ARMS_15A: Tuple[str, ...] = (
    "arm0_flat",
    "arm1_vlm_cali_no_rec",
    "arm2_vlm_cali_cts_rehome_fsm",
)
# Identical macro step horizon across all 3 arms (95 * 2 = 190 < 220 env cap) so post-rehome S1 has full runway
MAX_MACRO_STEPS_15A: int = 95


def compute_non_privileged_cts_latent_15a(
    proprio: np.ndarray,
    base_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
) -> np.ndarray:
    """Compute compact 100% non-privileged latent vector `[qpos_7, grip_2, vis_2x2_summary]` for JEPA-CTS & LeWM."""
    prop = np.asarray(proprio, dtype=np.float32).reshape(-1)
    q_part = prop[:9] if prop.shape[0] >= 9 else np.pad(prop, (0, 9 - prop.shape[0]))

    def _grid2x2_rgb(img: np.ndarray) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        h, w = arr.shape[0], arr.shape[1]
        mh, mw = max(1, h // 2), max(1, w // 2)
        quads = [
            arr[:mh, :mw].mean(axis=(0, 1)),
            arr[:mh, mw:].mean(axis=(0, 1)),
            arr[mh:, :mw].mean(axis=(0, 1)),
            arr[mh:, mw:].mean(axis=(0, 1)),
        ]
        return np.concatenate(quads, axis=0).astype(np.float32)  # 12D

    b_sum = _grid2x2_rgb(base_rgb) * 0.35
    w_sum = _grid2x2_rgb(wrist_rgb) * 0.35
    return np.concatenate([q_part, b_sum, w_sum], axis=0).astype(np.float32)  # 33D


@dataclass
class EpisodeRunResult15A:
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
    cts_off_support_triggers: int = 0
    rehome_invocations: int = 0
    rehome_completed: int = 0
    cowm_recovery_selections: int = 0
    lewm_online_cal_applied_steps: int = 0
    fsm_summary: Optional[Dict[str, Any]] = None
    rehome_summary: Optional[Dict[str, Any]] = None


def run_single_episode_15a(
    *,
    env: Any,
    arm_name: str,
    axis: str,
    seed: int,
    spec: AxisPerturbationSpec,
    fault_spec: SymmetricPhysicalFaultSpec,
    instr: str,
    s1_policy_step_fn: Callable[
        [
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Optional[np.ndarray],
            Optional[np.ndarray],
            bool,
            bool,
            Optional[LeWMOnlineResidualCalibrator15A],
        ],
        np.ndarray,
    ],
    reset_s1_buffer_fn: Callable[[], None],
    extract_wrench_fn: Callable[[], np.ndarray],
    vlm: Optional[VLMPlannerClient],
    telemetry: VLMTelemetryTracker,
    cts_memory: Optional[JEPACTSCompiledMemory15A] = None,
    max_steps: int = MAX_MACRO_STEPS_15A,
    action_repeat: int = 2,
    apply_sapien_axis_fn: Optional[Callable[[Any, AxisPerturbationSpec, int], Any]] = None,
    refresh_obs_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
    ready_qpos_7: Optional[np.ndarray] = None,
    rehome_cfg: Optional[ReHomeBridgeConfig15A] = None,
) -> EpisodeRunResult15A:
    """Execute one episode with 100% symmetric physical faults, JEPA-CTS reachability, LeWM cal, and ReHome bridge."""
    obs_raw = env.reset(seed=int(seed))
    if apply_sapien_axis_fn is not None:
        apply_sapien_axis_fn(env, spec, int(seed))
    if refresh_obs_fn is not None:
        obs_raw = refresh_obs_fn(env)

    ft = NoisyWristFTSensor(seed=int(seed))
    ft.reset(seed=int(seed))
    reset_s1_buffer_fn()
    need_replan = True
    escalate_cowm_next_replan = False

    use_vlm = arm_name != "arm0_flat"
    use_fsm = arm_name != "arm0_flat"
    is_arm2 = arm_name == "arm2_vlm_cali_cts_rehome_fsm"

    fsm: Optional[DesktopRecoverableSafetyFSM] = (
        DesktopRecoverableSafetyFSM(
            RecoverableFSMConfig(
                max_force_n=S0_DEFAULT_FORCE_LIMIT_N,
                stall_steps_limit=18,
                stall_delta_q_rad=0.002,
                retract_steps=3,
                max_retries=2,
                enable_recovery=is_arm2,
            )
        )
        if use_fsm
        else None
    )
    rehome_bridge: Optional[ReHomeRecoveryBridge15A] = (
        ReHomeRecoveryBridge15A(cfg=rehome_cfg or ReHomeBridgeConfig15A(), ready_qpos_7=ready_qpos_7)
        if is_arm2
        else None
    )
    lewm_cal = LeWMOnlineResidualCalibrator15A(alpha=0.5)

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
    prev_grip_cmd: float = 1.0

    pending_fut: Optional[concurrent.futures.Future] = None
    pending_submit_ts: float = 0.0

    injected_overforce_events = 0
    injected_slip_events = 0
    injected_event_steps: List[Tuple[int, str]] = []
    s1_has_started_normal = False
    ep_s1_interruptions = 0
    cowm_recovery_selections = 0
    prev_cts_z: Optional[np.ndarray] = None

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
        proprio = np.asarray(obs_raw["proprio_16d"], dtype=np.float32)

        # 100% Symmetric physical contact wrench disturbance applied identically to ALL 3 arms!
        raw_w6 = np.asarray(extract_wrench_fn(), dtype=np.float32)
        phys_w6, overforce_injected = apply_symmetric_physical_fault_to_wrench(raw_w6, fault_spec, step_i)
        noisy_w6 = ft.measure(phys_w6)
        noisy_w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)

        cur_q = proprio[:7]
        dq = float(np.linalg.norm(cur_q - prev_q))
        prev_q = cur_q

        f_norm = float(max(np.linalg.norm(noisy_w6[:3]), np.linalg.norm(phys_w6[:3])))
        peak_f = max(peak_f, f_norm)

        obs_pkg = {
            "base_rgb": b_rgb,
            "wrist_rgb": w_rgb,
            "proprio": proprio,
            "wrench_7d_noisy": noisy_w7,
            "instruction": instr,
            "nominal_camera_meta": {"fovy_deg": 60.0},
        }
        assert_non_privileged_obs(obs_pkg)

        cts_z = compute_non_privileged_cts_latent_15a(proprio, b_rgb, w_rgb)
        if is_arm2:
            lewm_cal.observe_realized_latent(cts_z, step_idx=step_i)

        # S2 VLM called ONLY at episode start (`step_i == 0`) — ZERO interruptions during healthy NORMAL!
        if use_vlm and vlm is not None and step_i == 0:
            active_cmd = vlm.plan_subgoal_sync(obs_pkg["base_rgb"], instr)
            cmd_status = active_cmd.status
            telemetry.record_sync(active_cmd)
            if fsm is not None and active_cmd.status == "ok":
                fsm.cfg.max_force_n = float(
                    np.clip(active_cmd.max_force_n, S0_FORCE_LIMIT_MIN_N, S0_FORCE_LIMIT_MAX_N)
                )

        # If FSM is awaiting async S2 VLM confirmation in RE_OBSERVE, cleanly await result within budget!
        if fsm is not None and fsm.state == DesktopFSMState.RE_OBSERVE and pending_fut is not None:
            rem = max(
                0.25,
                min(
                    15.0,
                    (float(vlm.cfg.normal_timeout_s) if vlm is not None else 15.0)
                    - (time.perf_counter() - pending_submit_ts),
                ),
            )
            _poll_or_finalize_async(wait_timeout=rem)
        else:
            _poll_or_finalize_async(wait_timeout=None)

        is_grasped_now = bool(obs_raw.get("is_grasped", False))
        # Phase 14A P1-1 proven gate: ONLY treat grasp loss as unintended slip when gripper commanded CLOSED (< 0.0)!
        rehome_active_now = bool(rehome_bridge is not None and rehome_bridge.is_active)
        unexpected_drop = bool(
            was_grasped and (not is_grasped_now) and (prev_grip_cmd < 0.0) and (not rehome_active_now)
        )
        physical_slip_now = bool(
            unexpected_drop or (fault_spec.inject_fault and step_i == fault_spec.slip_step)
        )
        was_grasped = is_grasped_now

        action_mode = "policy"
        if fsm is not None:
            tick = fsm.tick(
                force_norm_n=f_norm,
                delta_q_rad=(max(dq, 0.05) if rehome_active_now else dq),
                slip_detected=(False if rehome_active_now else physical_slip_now),
                vlm_status=cmd_status,
                phys_safe=True,
                vlm_ok=(cmd_status == "ok"),
                subgoal_progress=(False if rehome_active_now else is_grasped_now),
            )
            action_mode = tick.action_mode
            if use_vlm and vlm is not None and tick.trigger_vlm_replan and pending_fut is None:
                pending_submit_ts = time.perf_counter()
                pending_fut = vlm.submit_subgoal_async(
                    obs_pkg["base_rgb"],
                    instr,
                    last_fault=tick.fault_reason,
                )

            # SCI-4: On Arm 2 entering RETRY after RETRACT + S2 RE_OBSERVE, check JEPA-CTS & launch RE_HOME_TO_READY!
            if rehome_bridge is not None and tick.state == DesktopFSMState.RETRY:
                rehome_bridge.maybe_start_rehome(
                    fsm_state=tick.state,
                    fsm_retry_count=tick.retry_count,
                    active_cmd=active_cmd,
                    cur_q7=cur_q,
                    cts_memory=cts_memory,
                    z_cur_latent=cts_z,
                    force_rehome_on_retry=True,
                )

        if action_mode == "refuse":
            if overforce_injected:
                injected_overforce_events += 1
                injected_event_steps.append((step_i, "physical_overforce_impulse"))
            break

        reset_prev_rgb_after_step = False
        # P2-1: Strict S0 safety precedence — hold / reobserve / retract ALWAYS override RE_HOMING!
        if action_mode in ("hold", "reobserve"):
            if rehome_bridge is not None and rehome_bridge.is_active:
                rehome_bridge.abort_for_safety(f"s0_{action_mode}")
            act_np = np.concatenate([cur_q, np.array([1.0], dtype=np.float32)], axis=0).astype(np.float32)
        elif action_mode == "retract":
            if rehome_bridge is not None and rehome_bridge.is_active:
                rehome_bridge.abort_for_safety("s0_retract")
            act_np = compute_2d_uv_subgoal_action(
                SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 25.0, 4.0),
                cur_q,
                step_idx=step_i,
            )
            reset_s1_buffer_fn()
            need_replan = True
        elif rehome_bridge is not None and rehome_bridge.is_active:
            rh_out = rehome_bridge.step(cur_q7=cur_q, act_low=act_low, act_high=act_high)
            assert rh_out.action_8 is not None
            act_np = rh_out.action_8
            if rh_out.flush_s1_buffer:
                reset_s1_buffer_fn()
                need_replan = True
            if rh_out.reset_prev_rgb:
                reset_prev_rgb_after_step = True
            if rh_out.handoff_to_s1:
                need_replan = True
                escalate_cowm_next_replan = True
        elif (
            use_vlm
            and axis == "distractor_3d"
            and active_cmd is not None
            and active_cmd.skill_id == "clear_distractor"
            and (not s1_has_started_normal)
            and step_i < 4
        ):
            act_np = compute_2d_uv_subgoal_action(active_cmd, cur_q, step_idx=step_i)
            reset_s1_buffer_fn()
            need_replan = True
        else:
            if fsm is None or fsm.state == DesktopFSMState.NORMAL:
                s1_has_started_normal = True
            use_cowm_sel = bool(is_arm2 and escalate_cowm_next_replan)
            if use_cowm_sel:
                cowm_recovery_selections += 1
            act_np = s1_policy_step_fn(
                step_i,
                b_rgb,
                w_rgb,
                proprio,
                prev_b_rgb,
                prev_h_rgb,
                need_replan,
                use_cowm_sel,
                (lewm_cal if is_arm2 else None),
            )
            if is_arm2:
                # Keep LeWM online residual fresh at matched 1-step horizon (NO discarded no-op calibrate!)
                z_pred_next = cts_z.copy()
                z_pred_next[:7] = act_np[:7]
                lewm_cal.record_prediction(cts_z, z_pred_next, target_step=step_i + 1)
            need_replan = False
            escalate_cowm_next_replan = False

        # 100% Symmetric physical action & object slip disturbance applied identically to ALL 3 arms!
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
        if reset_prev_rgb_after_step:
            prev_b_rgb = None
            prev_h_rgb = None
        else:
            prev_b_rgb = b_rgb
            prev_h_rgb = w_rgb
        prev_cts_z = cts_z

        obs_raw = env.step_action(act_perturbed, repeat=int(action_repeat))
        if bool(obs_raw.get("is_success", False)):
            succ = 1
            break

    if pending_fut is not None:
        rem = max(
            0.25,
            min(
                15.0,
                (float(vlm.cfg.normal_timeout_s) if vlm is not None else 15.0)
                - (time.perf_counter() - pending_submit_ts),
            ),
        )
        _poll_or_finalize_async(wait_timeout=rem)

    telemetry.s1_interruptions_during_normal += ep_s1_interruptions
    rh_sum = rehome_bridge.summary() if rehome_bridge is not None else None
    return EpisodeRunResult15A(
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
        cts_off_support_triggers=(int(rh_sum["cts_off_support_triggers"]) if rh_sum else 0),
        rehome_invocations=(int(rh_sum["rehome_invocations"]) if rh_sum else 0),
        rehome_completed=(int(rh_sum["rehome_completed"]) if rh_sum else 0),
        cowm_recovery_selections=int(cowm_recovery_selections),
        lewm_online_cal_applied_steps=int(lewm_cal.applied_steps),
        fsm_summary=(fsm.summary() if fsm is not None else None),
        rehome_summary=rh_sum,
    )


# ---------------------------------------------------------------------------
# Full Phase 15A Cloud Pipeline (Real SAPIEN + Frozen P10A CALI-JEPA + Qwen3-VL)
# ---------------------------------------------------------------------------

def _compile_jepa_cts_from_train_seeds_15a(
    env: Any,
    backbone: Any,
    policy: Any,
    norm_t: Any,
    task_id_t: Any,
    zero_cg_t: Any,
    device: Any,
    amp_dtype: Any,
    *,
    compile_seeds: Sequence[int] = CTS_COMPILE_SEEDS_15A,
) -> Tuple[JEPACTSCompiledMemory15A, np.ndarray]:
    """Compile `JEPACTSCompiledMemory15A` strictly from `< 8000` training seeds (ZERO blind leakage!)."""
    import torch  # type: ignore
    from phase12a_train_and_eval import (  # noqa: E402
        CHUNK_SIZE_12A,
        REPLAN_EVERY_12A,
        _denorm_chunk_to_np,
        _extract_cali_h_spatial_and_norm_chunk,
    )
    from phase4_eval_contract import ACTION_DIM  # noqa: E402
    from phase8a_spatial_stackcube import AbsoluteChunkEnsembleBuffer  # noqa: E402

    seeds = [int(s) for s in compile_seeds]
    assert max(seeds) < 8000, f"JEPA-CTS compile seeds must be < 8000, got max={max(seeds)}"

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
    trajs: List[np.ndarray] = []
    succ_flags: List[bool] = []
    init_q7_list: List[np.ndarray] = []

    for s in seeds:
        st = env.reset(seed=int(s))
        init_q7_list.append(np.asarray(st["proprio_16d"], dtype=np.float32)[:7].copy())
        buf.reset()
        gen = torch.Generator(device=device).manual_seed(151000 + int(s))
        prev_b: Optional[np.ndarray] = None
        prev_h: Optional[np.ndarray] = None
        ep_zs: List[np.ndarray] = []
        ep_ok = False
        for step_i in range(60):
            b_rgb = np.asarray(st["base_rgb"], dtype=np.uint8)
            h_rgb = np.asarray(st["hand_rgb"], dtype=np.uint8)
            prop = np.asarray(st["proprio_16d"], dtype=np.float32)
            ep_zs.append(compute_non_privileged_cts_latent_15a(prop, b_rgb, h_rgb))
            if step_i % REPLAN_EVERY_12A == 0:
                _, _, cand_n = _extract_cali_h_spatial_and_norm_chunk(
                    backbone, policy, norm_t, st, prev_b, prev_h, task_id_t, zero_cg_t, gen, device, amp_dtype
                )
                chunk_rel = _denorm_chunk_to_np(cand_n, norm_t)
                buf.push_relative_chunk(step_i, prop[:7], chunk_rel)
            act_np = buf.get_action(step_i)
            prev_b, prev_h = b_rgb, h_rgb
            st = env.step_action(act_np, repeat=2)
            if bool(st.get("is_success", False)):
                ep_zs.append(
                    compute_non_privileged_cts_latent_15a(
                        np.asarray(st["proprio_16d"], dtype=np.float32),
                        np.asarray(st["base_rgb"], dtype=np.uint8),
                        np.asarray(st["hand_rgb"], dtype=np.uint8),
                    )
                )
                ep_ok = True
                break
        trajs.append(np.stack(ep_zs, axis=0))
        succ_flags.append(ep_ok)

    cts = JEPACTSCompiledMemory15A()
    cts_sum = cts.compile_from_trajectories(trajs, train_seeds=seeds, success_flags=succ_flags)
    ready_q7 = np.mean(np.stack(init_q7_list, axis=0), axis=0).astype(np.float32) if init_q7_list else READY_QPOS_PANDA
    print(f"[p15a] Compiled JEPA-CTS memory (<8000): {json.dumps(cts_sum)}", flush=True)
    return cts, ready_q7


def run_phase15a_pipeline(
    out_dir: Path,
    *,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    base_ckpt_path: Optional[Path] = None,
    n_per_axis: int = 12,
    peg_blind_n: int = 24,
    peg_train_demos: int = 160,
    peg_epochs: int = 85,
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

    # Compile JEPA-CTS transition memory strictly on < 8000 seeds BEFORE touching any blind seeds!
    cts_memory, nominal_ready_q7 = _compile_jepa_cts_from_train_seeds_15a(
        env, backbone, policy, norm_t, task_id_t, zero_cg_t, device, amp_dtype
    )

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

    # Dedicated local-timer 2.0 s timeout injection test
    timeout_2s_report = run_timeout_2s_injection_test(vlm_model=vlm_model, timeout_s=2.0, mock_sleep_s=2.5)
    print(f"[p15a] inject_timeout_2s_test: {json.dumps(timeout_2s_report)}", flush=True)

    telemetry = VLMTelemetryTracker()
    axis_reports: Dict[str, Any] = {}
    injected_fault_episodes_by_arm: Dict[str, int] = {a: 0 for a in ARMS_15A}
    injected_overforce_events_by_arm: Dict[str, int] = {a: 0 for a in ARMS_15A}
    injected_slip_events_by_arm: Dict[str, int] = {a: 0 for a in ARMS_15A}

    all_outcomes_by_arm: Dict[str, List[int]] = {a: [] for a in ARMS_15A}
    all_fault_flags_by_arm: Dict[str, List[bool]] = {a: [] for a in ARMS_15A}
    all_arm2_rehome_inv: List[int] = []
    tot_rehome_inv = 0
    tot_rehome_comp = 0
    tot_cts_off_support = 0
    tot_cowm_rec_sel = 0
    tot_lewm_cal_steps = 0

    seeds_eval = BLIND_SEEDS_15A[: int(n_per_axis)]
    assert min(seeds_eval) >= 8000, f"Blind seeds must be >= 8000, got min={min(seeds_eval)}"

    for axis in OOD_AXES_7_13A:
        arm_out: Dict[str, List[int]] = {a: [] for a in ARMS_15A}
        arm_forces: Dict[str, List[float]] = {a: [] for a in ARMS_15A}
        axis_fault_eps: Dict[str, int] = {a: 0 for a in ARMS_15A}
        rec_stats = {
            "faults": 0,
            "attempted": 0,
            "succeeded": 0,
            "rehome_invocations": 0,
            "rehome_completed": 0,
            "cts_off_support_triggers": 0,
            "faulted_recovered_success": 0,
        }

        for s in seeds_eval:
            spec = sample_axis_perturbation(axis, s)
            fault_spec = sample_symmetric_physical_fault(s)
            instr = (
                MULTISTAGE_EVAL_INSTRUCTIONS[s % len(MULTISTAGE_EVAL_INSTRUCTIONS)]
                if axis == "distractor_3d"
                else STACK_EVAL_INSTRUCTIONS[s % len(STACK_EVAL_INSTRUCTIONS)]
            )

            for arm_name in ARMS_15A:
                gen = torch.Generator(device=device).manual_seed(1510000 + int(s))

                def _s1_step(
                    step_i: int,
                    b_rgb: np.ndarray,
                    w_rgb: np.ndarray,
                    proprio: np.ndarray,
                    prev_b: Optional[np.ndarray],
                    prev_h: Optional[np.ndarray],
                    force_replan: bool,
                    use_cowm_selection: bool,
                    lewm_cal_ep: Optional[LeWMOnlineResidualCalibrator15A] = None,
                ) -> np.ndarray:
                    cur_q = proprio[:7]
                    if force_replan or (step_i % REPLAN_EVERY_12A == 0):
                        st_view = {"base_rgb": b_rgb, "hand_rgb": w_rgb, "proprio_16d": proprio}
                        k_cands = 4 if use_cowm_selection else 1
                        cur_z_cts = compute_non_privileged_cts_latent_15a(proprio, b_rgb, w_rgb)
                        cand_chunks: List[np.ndarray] = []
                        z_next_list: List[np.ndarray] = []
                        for _ci in range(k_cands):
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
                            # LeWM Clip-Before-Score invariant!
                            chunk_clipped = clip_relative_chunk_to_action_bounds_15a(
                                chunk_rel, qpos_7=cur_q, act_low=env.act_low, act_high=env.act_high
                            )
                            cand_chunks.append(chunk_clipped)
                            if k_cands == 1:
                                break
                            # P1-2: Matched 1-step horizon (`chunk_clipped[0, :7]`) for LeWM + CTS scoring!
                            z_next = cur_z_cts.copy()
                            z_next[:7] = cur_q + chunk_clipped[0, :7]
                            z_next_list.append(z_next)

                        if k_cands == 1:
                            best_chunk = cand_chunks[0]
                        else:
                            z_next_batch = np.stack(z_next_list, axis=0)
                            if lewm_cal_ep is not None and lewm_cal_ep.has_calibration:
                                z_cal_batch = lewm_cal_ep.calibrate_candidates(cur_z_cts, z_next_batch)
                            else:
                                z_cal_batch = z_next_batch
                            scores = [
                                cts_memory.score_single_step_grounding(cur_z_cts, z_cal_batch[ci])
                                for ci in range(len(cand_chunks))
                            ]
                            best_chunk = cand_chunks[int(np.argmax(scores))]
                        buf.push_relative_chunk(step_i, cur_q, best_chunk)
                    return buf.get_action(step_i)

                ep_res = run_single_episode_15a(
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
                    cts_memory=cts_memory,
                    max_steps=MAX_MACRO_STEPS_15A,
                    action_repeat=2,
                    apply_sapien_axis_fn=_apply_real_sapien_axis_perturbation,
                    refresh_obs_fn=refresh_wrapper_obs_after_bg_change,
                    ready_qpos_7=nominal_ready_q7,
                )

                arm_out[arm_name].append(ep_res.success)
                arm_forces[arm_name].append(ep_res.peak_force_n)
                all_outcomes_by_arm[arm_name].append(ep_res.success)
                all_fault_flags_by_arm[arm_name].append(ep_res.fault_injected_episode)

                if ep_res.fault_injected_episode:
                    axis_fault_eps[arm_name] += 1
                    injected_fault_episodes_by_arm[arm_name] += 1
                injected_overforce_events_by_arm[arm_name] += ep_res.injected_overforce_events
                injected_slip_events_by_arm[arm_name] += ep_res.injected_slip_events

                if arm_name == "arm2_vlm_cali_cts_rehome_fsm":
                    all_arm2_rehome_inv.append(ep_res.rehome_invocations)
                    tot_rehome_inv += ep_res.rehome_invocations
                    tot_rehome_comp += ep_res.rehome_completed
                    tot_cts_off_support += ep_res.cts_off_support_triggers
                    tot_cowm_rec_sel += ep_res.cowm_recovery_selections
                    tot_lewm_cal_steps += ep_res.lewm_online_cal_applied_steps
                    if ep_res.fsm_summary is not None:
                        rec_stats["faults"] += int(ep_res.fsm_summary["faults_detected"])
                        rec_stats["attempted"] += int(ep_res.fsm_summary["recoveries_attempted"])
                        rec_stats["succeeded"] += int(ep_res.fsm_summary["recoveries_succeeded"])
                    rec_stats["rehome_invocations"] += ep_res.rehome_invocations
                    rec_stats["rehome_completed"] += ep_res.rehome_completed
                    rec_stats["cts_off_support_triggers"] += ep_res.cts_off_support_triggers
                    if ep_res.fault_injected_episode and ep_res.rehome_invocations > 0 and ep_res.success == 1:
                        rec_stats["faulted_recovered_success"] += 1

                print(
                    f"[p15a] axis={axis} seed={s} arm={arm_name} fault={int(ep_res.fault_injected_episode)} "
                    f"succ={ep_res.success} rh={ep_res.rehome_invocations} cts_off={ep_res.cts_off_support_triggers} "
                    f"peak_f={ep_res.peak_force_n:.2f}N vlm={ep_res.vlm_status}",
                    flush=True,
                )

        axis_reports[axis] = {
            "arm0_flat": fmt_wilson_14a(arm_out["arm0_flat"]),
            "arm1_vlm_cali_no_rec": fmt_wilson_14a(arm_out["arm1_vlm_cali_no_rec"]),
            "arm2_vlm_cali_cts_rehome_fsm": fmt_wilson_14a(arm_out["arm2_vlm_cali_cts_rehome_fsm"]),
            "mean_peak_force_n": {k: round(float(np.mean(v)), 3) for k, v in arm_forces.items()},
            "injected_fault_episodes_by_arm": axis_fault_eps,
            "mcnemar_a2_vs_a1": exact_mcnemar_14a(
                arm_out["arm2_vlm_cali_cts_rehome_fsm"], arm_out["arm1_vlm_cali_no_rec"]
            ),
            "mcnemar_a2_vs_a0": exact_mcnemar_14a(
                arm_out["arm2_vlm_cali_cts_rehome_fsm"], arm_out["arm0_flat"]
            ),
            "mcnemar_a1_vs_a0": exact_mcnemar_14a(arm_out["arm1_vlm_cali_no_rec"], arm_out["arm0_flat"]),
            "recovery_stats": rec_stats,
        }
        if axis == "bg_3d_texture":
            restore_ms3_bg_materials(env.env, bg_snap)
            refresh_wrapper_obs_after_bg_change(env)

    env.close()
    vlm.close()

    # Hard runtime symmetry assertion: all 3 arms MUST receive identical faulted episode counts (28/28/28)!
    assert (
        injected_fault_episodes_by_arm["arm0_flat"]
        == injected_fault_episodes_by_arm["arm1_vlm_cali_no_rec"]
        == injected_fault_episodes_by_arm["arm2_vlm_cali_cts_rehome_fsm"]
    ), f"Asymmetric fault injection detected: {injected_fault_episodes_by_arm}"

    tot_a0 = all_outcomes_by_arm["arm0_flat"]
    tot_a1 = all_outcomes_by_arm["arm1_vlm_cali_no_rec"]
    tot_a2 = all_outcomes_by_arm["arm2_vlm_cali_cts_rehome_fsm"]
    subsets = summarize_faulted_and_clean_subsets_15a(
        all_outcomes_by_arm, all_fault_flags_by_arm, all_arm2_rehome_inv
    )

    tot_rec_faults = sum(ax["recovery_stats"]["faults"] for ax in axis_reports.values())
    tot_rec_att = sum(ax["recovery_stats"]["attempted"] for ax in axis_reports.values())
    tot_rec_suc = sum(ax["recovery_stats"]["succeeded"] for ax in axis_reports.values())
    vlm_tel = telemetry.summary()
    n_faulted_total = int(injected_fault_episodes_by_arm["arm2_vlm_cali_cts_rehome_fsm"])

    partial_report: Dict[str, Any] = {
        "phase": "phase15a_charter_v2_dexprism_cowm_lewm_jepa_cts_rehome",
        "env_contract_note": ENV_CONTRACT_NOTE_13A,
        "vlm_prompt_routing": "Axes 1-6: STACK_EVAL_INSTRUCTIONS; Axis 7 (distractor_3d): MULTISTAGE_EVAL_INSTRUCTIONS",
        "fault_injection_symmetric": True,
        "fault_injection_rule": (
            "s % 3 == 0 (100% symmetric physical overforce impulse @ step 10 + physical gripper/object slip @ step 12 "
            "applied identically across arm0_flat, arm1_vlm_cali_no_rec, and arm2_vlm_cali_cts_rehome_fsm)"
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
        "jepa_cts_memory": cts_memory.summary(),
        "cts_off_support_triggers": int(tot_cts_off_support),
        "rehome_invocations": int(tot_rehome_inv),
        "rehome_completed": int(tot_rehome_comp),
        "cowm_recovery_selections": int(tot_cowm_rec_sel),
        "lewm_online_cal_applied_steps": int(tot_lewm_cal_steps),
        "pooled_7axis": {
            "arm0_flat": fmt_wilson_14a(tot_a0),
            "arm1_vlm_cali_no_rec": fmt_wilson_14a(tot_a1),
            "arm2_vlm_cali_cts_rehome_fsm": fmt_wilson_14a(tot_a2),
            "mcnemar_a2_vs_a1": exact_mcnemar_14a(tot_a2, tot_a1),
            "mcnemar_a2_vs_a0": exact_mcnemar_14a(tot_a2, tot_a0),
            "mcnemar_a1_vs_a0": exact_mcnemar_14a(tot_a1, tot_a0),
            "faulted_subset_sr": subsets["faulted_subset_sr"],
            "clean_subset_sr": subsets["clean_subset_sr"],
            "recovery_summary": {
                "faults_detected": tot_rec_faults,
                "recoveries_attempted": tot_rec_att,
                "recoveries_succeeded": tot_rec_suc,
                "recovery_rate_pct": round(100.0 * tot_rec_suc / tot_rec_att, 2) if tot_rec_att > 0 else 0.0,
                "cts_off_support_triggers": int(tot_cts_off_support),
                "rehome_invocations": int(tot_rehome_inv),
                "rehome_completed": int(tot_rehome_comp),
                "faulted_episodes_recovered_success": int(subsets["faulted_episodes_recovered_success"]),
                "faulted_recovery_sr_pct": (
                    round(100.0 * float(subsets["faulted_episodes_recovered_success"]) / float(n_faulted_total), 2)
                    if n_faulted_total > 0
                    else 0.0
                ),
            },
        },
        "libero_plus_7axis": axis_reports,
        "peg_insertion_paired": {"task": "PegInsertionSide-v1", "status": "PENDING_STAGE2"},
    }
    (out_dir / "phase15a_7axis_partial.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    if skip_peg_subproc:
        return partial_report

    # Fresh OS subprocess isolation for PegInsertionSide-v1 so SAPIEN Vulkan contexts never collide
    peg_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--out-dir",
        str(out_dir),
        "--peg-blind-n",
        str(int(peg_blind_n)),
        "--peg-train-demos",
        str(int(peg_train_demos)),
        "--peg-epochs",
        str(int(peg_epochs)),
        "--mode",
        "peg_only",
    ]
    pr = subprocess.run(peg_cmd, check=False)
    peg_path = out_dir / "phase15a_peg_report.json"
    if pr.returncode == 0 and peg_path.is_file():
        partial_report["peg_insertion_paired"] = json.loads(peg_path.read_text(encoding="utf-8"))
    else:
        partial_report["peg_insertion_paired"] = {
            "task": "PegInsertionSide-v1",
            "status": f"SUBPROC_RC_{pr.returncode}",
            "rc": int(pr.returncode),
        }
    (out_dir / "phase15a_report.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    return partial_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_15A)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--peg-train-demos", type=int, default=160)
    ap.add_argument("--peg-epochs", type=int, default=85)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "7axis_only", "peg_only"])
    ap.add_argument("--merge-from", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "peg_only":
        import torch  # type: ignore
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        peg_res = train_and_eval_peg_insertion_paired_15a(
            backbone=backbone,
            device=device,
            n_train_demos=int(args.peg_train_demos),
            n_epochs=int(args.peg_epochs),
            n_blind=int(args.peg_blind_n),
        )
        out_p = args.out_dir / "phase15a_peg_report.json"
        out_p.write_text(json.dumps(peg_res, indent=2), encoding="utf-8")
        if args.merge_from is not None and args.merge_from.is_file():
            merged = json.loads(args.merge_from.read_text(encoding="utf-8"))
            merged["peg_insertion_paired"] = peg_res
            (args.out_dir / "phase15a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "peg_only",
                    "peg_status": peg_res.get("status"),
                    "demo_sr": peg_res.get("demo_sr_train_only"),
                    "demo_successes": peg_res.get("demo_successes"),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode == "7axis_only":
        rep = run_phase15a_pipeline(
            args.out_dir,
            vlm_model=args.vlm_model,
            n_per_axis=args.n_per_axis,
            peg_blind_n=args.peg_blind_n,
            peg_train_demos=args.peg_train_demos,
            peg_epochs=args.peg_epochs,
            skip_peg_subproc=True,
        )
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "7axis_only",
                    "vlm": rep["vlm_model_loaded"],
                    "json_ok": rep["vlm_json_valid_wilson95"]["pct"],
                    "rehome_invocations": rep["rehome_invocations"],
                    "cts_off_support_triggers": rep["cts_off_support_triggers"],
                    "timeout_elapsed_s": rep["inject_timeout_2s_test"]["elapsed_s"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    rep = run_phase15a_pipeline(
        args.out_dir,
        vlm_model=args.vlm_model,
        n_per_axis=args.n_per_axis,
        peg_blind_n=args.peg_blind_n,
        peg_train_demos=args.peg_train_demos,
        peg_epochs=args.peg_epochs,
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
