#!/usr/bin/env python3
"""Phase 16A (CTS-16): True JEPA-CTS Adaptive-Gated Recovery + Full-Precision Exact McNemar Pipeline.

Pure additive Phase 16A module (ZERO edits to Phase 0-15 files or `stacks/stack_b/safety_fsm.py`).
Resolves Phase 15A `P2-1` and `P2-2` while preserving EVERY verified Phase 15A invariant:
  1. `P2-1` Fix (`exact_mcnemar_16a` / `format_exact_p_16a`):
       - Preserves FULL float precision for exact two-sided McNemar p-values (e.g. `4.76837158203125e-7`,
         formatted `"4.77e-7"`, NEVER `round(..., 6) -> 0.0`!).
  2. `P2-2` Fix (True JEPA-CTS Adaptive-Gated Recovery `cts_gated_rehome=True` on `arm2_vlm_cali_cts_gated_fsm`):
       - On `RETRY` after `RETRACT` + async S2 `RE_OBSERVE`, queries `< 8000` `JEPACTSCompiledMemory15A.check_reachability(cur_z)`:
           * If `cts_in_support == False` (off-support / goal-unreachable): immediately triggers deterministic
             non-privileged `RE_HOME_TO_READY` to re-enter the supported empirical MDP manifold!
           * If `cts_in_support == True` (in-support & reachable):
               - On retry #1: SKIPS redundant `RE_HOME`, flushes S1 buffer, and executes in-place
                 `CoWM-Selection (K=4) + LeWM online calibration + JEPA-CTS single-step grounding`!
               - On retry #2 (if a second fault occurs): escalates to `RE_HOME_TO_READY` fallback!
       - Logs transparent counters: `cts_off_support_rehomes`, `cts_in_support_direct_cowm_recoveries`,
         `cts_in_support_retry2_fallback_rehomes`, `total_rehomes`, alongside Faulted-28, Clean-56,
         and Pooled-84 SRs + full-precision exact McNemar `p`!
  3. Inherited Phase 15A guarantees:
       - 100% symmetric physical fault injection (`28/28/28`) across all 3 arms;
       - `prev_grip_cmd < 0.0` no-false-slip gate + `s1_interruptions_during_normal == 0`;
       - Strict S0 safety precedence (`hold`/`reobserve`/`retract` abort active `RE_HOMING`);
       - Dedicated local `t0_timeout = time.perf_counter()` 2.0 s VLM timeout injection test;
       - Sync + Async `Qwen3-VL-8B` telemetry;
       - `--mode {full,7axis_only,peg_only}` with fresh OS subprocess isolation for `peg_only`
         (delegating to `phase16a_peg_residual_rl.train_and_eval_peg_residual_rl_16a`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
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
from phase14a_peg_expert import fmt_wilson_14a  # noqa: E402
from phase15a_eval_pipeline import (  # noqa: E402
    BLIND_SEEDS_15A,
    CTS_COMPILE_SEEDS_15A,
    MAX_MACRO_STEPS_15A,
    _compile_jepa_cts_from_train_seeds_15a,
    compute_non_privileged_cts_latent_15a,
)
from phase15a_peg_policy import (  # noqa: E402
    LeWMOnlineResidualCalibrator15A,
    clip_relative_chunk_to_action_bounds_15a,
)
from phase15a_recovery_skills import (  # noqa: E402
    READY_QPOS_PANDA,
    JEPACTSCompiledMemory15A,
    ReHomeBridgeConfig15A,
    ReHomeRecoveryBridge15A,
    ReHomeStepOutput,
)
from phase16a_peg_residual_rl import (  # noqa: E402
    DEFAULT_PEG_RL_STEPS_16A,
    exact_mcnemar_16a,
    format_exact_p_16a,
    train_and_eval_peg_residual_rl_16a,
)

CTS_COMPILE_SEEDS_16A: List[int] = list(CTS_COMPILE_SEEDS_15A)  # 7990..7997 strictly < 8000!
BLIND_SEEDS_16A: List[int] = list(BLIND_SEEDS_15A)              # 8000..8047 strictly >= 8000!
DEFAULT_OUT_DIR_16A = Path("/scratch/embodied/runs/phase16_a")
ARMS_16A: Tuple[str, ...] = (
    "arm0_flat",
    "arm1_vlm_cali_no_rec",
    "arm2_vlm_cali_cts_gated_fsm",
)
MAX_MACRO_STEPS_16A: int = MAX_MACRO_STEPS_15A
PHASE16A_COMPOUND_FAULT_STEP: int = 10


# ---------------------------------------------------------------------------
# Phase 16A P1-1: Symmetric Compound Same-Step Physical Fault Injection
# ---------------------------------------------------------------------------

def make_phase16a_compound_fault_spec(
    fault_spec: SymmetricPhysicalFaultSpec,
) -> SymmetricPhysicalFaultSpec:
    """Co-locate the overforce wrench impulse and physical gripper/object slip in one tick.

    Phase 14A injects overforce @ step 10 and slip @ step 12. Arm 1 (`enable_recovery=False`)
    safely refuses on the step-10 overforce and terminates before step 12, so it previously
    received `28/28/28` overforce but `28/0/28` slip exposure. Phase 16A compounds both
    physical disturbances at the deterministic overforce step so every arm, including the
    refusing Arm 1, genuinely receives both faults in the same tick.
    """
    if not fault_spec.inject_fault:
        return fault_spec
    return replace(fault_spec, slip_step=int(fault_spec.overforce_step))


def apply_phase16a_compound_fault_to_env_and_action(
    env: Any,
    act_np: np.ndarray,
    fault_spec: SymmetricPhysicalFaultSpec,
    step_i: int,
    *,
    act_low: Optional[np.ndarray] = None,
    act_high: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Inject BOTH overforce action perturbation AND physical gripper/object slip at step 10.

    Reuses the frozen Phase 14A helper without editing it: first call applies the overforce
    action delta (unclipped), second call applies the slip delta + gripper open pulse +
    physical object slip with the final bounds clip.
    """
    out = np.asarray(act_np, dtype=np.float32).reshape(-1).copy()
    events: List[str] = []
    if not fault_spec.inject_fault or int(step_i) != int(fault_spec.overforce_step):
        return out, events

    out_over, ev_over = apply_symmetric_physical_fault_to_env_and_action(
        env, out, fault_spec, step_i, act_low=None, act_high=None
    )
    if ev_over is not None:
        events.append(str(ev_over))
        out = out_over

    slip_only_spec = replace(
        fault_spec,
        overforce_step=-1,
        slip_step=int(fault_spec.overforce_step),
    )
    out_slip, ev_slip = apply_symmetric_physical_fault_to_env_and_action(
        env, out, slip_only_spec, step_i, act_low=act_low, act_high=act_high
    )
    if ev_slip is not None:
        events.append(str(ev_slip))
        out = out_slip
    elif act_low is not None and act_high is not None:
        out = np.clip(out, act_low, act_high).astype(np.float32)
    return out, events


def apply_phase16a_environment_slip_only(
    env: Any,
    fault_spec: SymmetricPhysicalFaultSpec,
    step_i: int,
) -> bool:
    """Apply only the physical object slip to the simulator (Arm 1 refuses mid-tick)."""
    if not fault_spec.inject_fault or int(step_i) != int(fault_spec.overforce_step):
        return False
    slip_only_spec = replace(
        fault_spec,
        overforce_step=-1,
        slip_step=int(fault_spec.overforce_step),
    )
    dummy_act = np.zeros(8, dtype=np.float32)
    _, ev_slip = apply_symmetric_physical_fault_to_env_and_action(
        env, dummy_act, slip_only_spec, step_i
    )
    return bool(ev_slip == "physical_gripper_slip")


def compute_fault_injection_symmetry_16a(
    injected_fault_counts_by_arm: Dict[str, int],
    injected_overforce_events_by_arm: Dict[str, int],
    injected_slip_events_by_arm: Dict[str, int],
    *,
    arms: Sequence[str] = ARMS_16A,
) -> Dict[str, Any]:
    """Derive fault-injection symmetry from measured counters (never hardcoded)."""
    metrics = {
        "fault_episodes": {a: int(injected_fault_counts_by_arm.get(a, 0)) for a in arms},
        "overforce_events": {a: int(injected_overforce_events_by_arm.get(a, 0)) for a in arms},
        "slip_events": {a: int(injected_slip_events_by_arm.get(a, 0)) for a in arms},
    }
    metric_audit: Dict[str, Any] = {}
    equal_all = True
    positive_all = True
    for name, counts in metrics.items():
        vals = list(counts.values())
        equal = len(set(vals)) == 1
        positive = bool(vals) and all(v > 0 for v in vals)
        metric_audit[name] = {
            "by_arm": counts,
            "equal_across_arms": bool(equal),
            "all_positive": bool(positive),
        }
        equal_all = equal_all and equal
        positive_all = positive_all and positive

    per_episode_consistent = all(
        metrics["fault_episodes"][a] == metrics["overforce_events"][a] == metrics["slip_events"][a]
        for a in arms
    )
    symmetric = bool(equal_all and positive_all and per_episode_consistent)
    return {
        "fault_injection_symmetric": symmetric,
        "equal_across_arms": bool(equal_all),
        "all_positive": bool(positive_all),
        "per_fault_episode_both_faults_received": bool(per_episode_consistent),
        "metrics": metric_audit,
    }


# ---------------------------------------------------------------------------
# Phase 16A P2-1: Measured S2/S1 Boundary Isolation Telemetry
# ---------------------------------------------------------------------------

def s1_normal_execution_violates_boundary_16a(
    *,
    fsm_is_normal: bool,
    pending_async_replan_in_flight: bool,
    sync_vlm_called_this_step: bool,
    step_i: int,
) -> bool:
    """True iff S1 policy executes in NORMAL while an S2 replan is in flight/synchronous."""
    return bool(
        fsm_is_normal
        and (
            bool(pending_async_replan_in_flight)
            or (bool(sync_vlm_called_this_step) and int(step_i) > 0)
        )
    )


def s2_async_replan_submission_violates_boundary_16a(
    *,
    state_before_tick: DesktopFSMState,
    state_after_tick: DesktopFSMState,
) -> bool:
    """Async S2 replan is authorized ONLY on the RETRACT -> RE_OBSERVE transition."""
    return bool(
        state_before_tick == DesktopFSMState.NORMAL
        or state_after_tick != DesktopFSMState.RE_OBSERVE
    )


def derive_s2_s1_boundary_isolated_16a(
    *,
    s1_normal_policy_steps: int,
    s1_interruptions_during_normal: int,
    s2_async_replans_submitted_outside_reobserve: int,
    s2_sync_vlm_calls_after_step0: int,
) -> bool:
    """Derive S2/S1 boundary isolation from measured telemetry (never hardcoded)."""
    return bool(
        int(s1_normal_policy_steps) > 0
        and int(s1_interruptions_during_normal) == 0
        and int(s2_async_replans_submitted_outside_reobserve) == 0
        and int(s2_sync_vlm_calls_after_step0) == 0
    )


# ---------------------------------------------------------------------------
# Phase 16A CTS-16: True JEPA-CTS Adaptive-Gated Recovery Controller
# ---------------------------------------------------------------------------

@dataclass
class CTSGatedRetryDecision16A:
    action_taken: str  # "noop" | "refuse" | "cts_off_support_rehome" | "cts_in_support_direct_cowm" | "cts_in_support_retry2_fallback_rehome"
    started_rehome: bool
    trigger_direct_cowm: bool
    flush_s1_buffer: bool
    cts_in_support: Optional[bool]
    cts_min_dist: Optional[float]


@dataclass
class CTSGatedRecoveryStats16A:
    cts_reachability_checks: int = 0
    cts_off_support_rehomes: int = 0
    cts_in_support_direct_cowm_recoveries: int = 0
    cts_in_support_retry2_fallback_rehomes: int = 0
    total_rehomes: int = 0
    rehome_completed: int = 0
    rehome_aborted_safety: int = 0
    rehome_aborted_refusal: int = 0
    decisions: List[str] = field(default_factory=list)


class CTSGatedRecoveryController16A:
    """True JEPA-CTS adaptive-gated recovery wrapping `ReHomeRecoveryBridge15A` (read-only reuse).

    Policy (`cts_gated_rehome=True`):
      - On `RETRY` after `RETRACT` + async S2 `RE_OBSERVE`:
          * Query `< 8000` `JEPACTSCompiledMemory15A.check_reachability(cur_z)`:
          * If `cts_in_support == False` (off-support or goal-unreachable):
              -> Immediately trigger deterministic non-privileged `RE_HOME_TO_READY`!
          * If `cts_in_support == True` (in-support and goal-reachable):
              -> On retry #1: SKIP redundant `RE_HOME` and execute in-place
                 `CoWM-Selection (K=4) + LeWM online calibration + JEPA-CTS single-step grounding`!
              -> On retry #2: Escalate to `RE_HOME_TO_READY` fallback!
    """

    def __init__(
        self,
        *,
        rehome_cfg: Optional[ReHomeBridgeConfig15A] = None,
        ready_qpos_7: Optional[np.ndarray] = None,
        cts_gated_rehome: bool = True,
    ) -> None:
        self.cts_gated_rehome = bool(cts_gated_rehome)
        self.bridge = ReHomeRecoveryBridge15A(cfg=rehome_cfg or ReHomeBridgeConfig15A(), ready_qpos_7=ready_qpos_7)
        self._handled_retry_count: int = 0
        self.stats = CTSGatedRecoveryStats16A()

    @property
    def is_active(self) -> bool:
        return self.bridge.is_active

    def abort_for_safety(self, reason: str = "s0_safety_override") -> None:
        if self.bridge.is_active:
            self.bridge.abort_for_safety(reason)
            self.stats.rehome_aborted_safety = int(self.bridge.stats.rehome_aborted_safety)

    def on_retry(
        self,
        *,
        fsm_state: DesktopFSMState,
        fsm_retry_count: int,
        active_cmd: Optional[SubgoalCommand],
        cur_q7: np.ndarray,
        cts_memory: Optional[JEPACTSCompiledMemory15A],
        z_cur_latent: Optional[np.ndarray],
    ) -> CTSGatedRetryDecision16A:
        if self.bridge.is_active or fsm_state != DesktopFSMState.RETRY:
            return CTSGatedRetryDecision16A("noop", False, False, False, None, None)
        if int(fsm_retry_count) <= self._handled_retry_count:
            return CTSGatedRetryDecision16A("noop", False, False, False, None, None)

        if not ReHomeRecoveryBridge15A.is_vlm_retry_authorized(active_cmd):
            self._handled_retry_count = int(fsm_retry_count)
            self.stats.rehome_aborted_refusal += 1
            self.stats.decisions.append(f"retry{fsm_retry_count}:refuse")
            return CTSGatedRetryDecision16A("refuse", False, False, False, None, None)

        cts_in_support: Optional[bool] = None
        cts_min_dist: Optional[float] = None
        if cts_memory is not None and cts_memory.compiled and z_cur_latent is not None:
            res = cts_memory.check_reachability(z_cur_latent, record_trigger=True)
            self.stats.cts_reachability_checks += 1
            cts_in_support = bool(res.in_support and res.goal_reachable)
            cts_min_dist = float(res.min_dist)

        self._handled_retry_count = int(fsm_retry_count)

        # Case 1: Legacy forced re-home OR off-support/unreachable -> immediate RE_HOME_TO_READY
        if (not self.cts_gated_rehome) or (cts_in_support is None) or (not cts_in_support):
            started = self.bridge.maybe_start_rehome(
                fsm_state=fsm_state,
                fsm_retry_count=int(fsm_retry_count),
                active_cmd=active_cmd,
                cur_q7=cur_q7,
                cts_memory=None,
                z_cur_latent=None,
                force_rehome_on_retry=True,
            )
            if started:
                self.stats.cts_off_support_rehomes += 1
                self.stats.total_rehomes += 1
                self.stats.decisions.append(f"retry{fsm_retry_count}:cts_off_support_rehome")
                return CTSGatedRetryDecision16A(
                    "cts_off_support_rehome", True, False, True, cts_in_support, cts_min_dist
                )
            return CTSGatedRetryDecision16A("noop", False, False, False, cts_in_support, cts_min_dist)

        # Case 2: cts_in_support == True on Retry #1 -> SKIP redundant RE_HOME, run in-place CoWM + LeWM + CTS!
        if int(fsm_retry_count) == 1:
            self.stats.cts_in_support_direct_cowm_recoveries += 1
            self.stats.decisions.append("retry1:cts_in_support_direct_cowm")
            return CTSGatedRetryDecision16A(
                "cts_in_support_direct_cowm", False, True, True, True, cts_min_dist
            )

        # Case 3: cts_in_support == True on Retry #2+ -> escalate to RE_HOME_TO_READY fallback!
        started = self.bridge.maybe_start_rehome(
            fsm_state=fsm_state,
            fsm_retry_count=int(fsm_retry_count),
            active_cmd=active_cmd,
            cur_q7=cur_q7,
            cts_memory=None,
            z_cur_latent=None,
            force_rehome_on_retry=True,
        )
        if started:
            self.stats.cts_in_support_retry2_fallback_rehomes += 1
            self.stats.total_rehomes += 1
            self.stats.decisions.append(f"retry{fsm_retry_count}:cts_in_support_retry2_fallback_rehome")
            return CTSGatedRetryDecision16A(
                "cts_in_support_retry2_fallback_rehome", True, False, True, True, cts_min_dist
            )
        return CTSGatedRetryDecision16A("noop", False, False, False, True, cts_min_dist)

    def step(
        self,
        *,
        cur_q7: np.ndarray,
        act_low: Optional[np.ndarray] = None,
        act_high: Optional[np.ndarray] = None,
    ) -> ReHomeStepOutput:
        out = self.bridge.step(cur_q7=cur_q7, act_low=act_low, act_high=act_high)
        self.stats.rehome_completed = int(self.bridge.stats.rehome_completed)
        self.stats.rehome_aborted_safety = int(self.bridge.stats.rehome_aborted_safety)
        return out

    def summary(self) -> Dict[str, Any]:
        b_sum = self.bridge.summary()
        return {
            "cts_gated_rehome": self.cts_gated_rehome,
            "final_phase": b_sum["final_phase"],
            "cts_reachability_checks": int(self.stats.cts_reachability_checks),
            "cts_off_support_rehomes": int(self.stats.cts_off_support_rehomes),
            "cts_in_support_direct_cowm_recoveries": int(self.stats.cts_in_support_direct_cowm_recoveries),
            "cts_in_support_retry2_fallback_rehomes": int(self.stats.cts_in_support_retry2_fallback_rehomes),
            "total_rehomes": int(self.stats.total_rehomes),
            "rehome_completed": int(self.stats.rehome_completed),
            "rehome_steps_total": int(b_sum["rehome_steps_total"]),
            "rehome_aborted_safety": int(self.stats.rehome_aborted_safety),
            "rehome_aborted_refusal": int(self.stats.rehome_aborted_refusal),
            "decisions": list(self.stats.decisions),
        }


def summarize_faulted_and_clean_subsets_16a(
    arm_outcomes: Dict[str, Sequence[int]],
    arm_fault_flags: Dict[str, Sequence[bool]],
    *,
    arm2_rehome_counts: Optional[Sequence[int]] = None,
    arm2_direct_cowm_counts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute Faulted-28 vs Clean-56 Wilson 95% CIs and FULL-PRECISION exact McNemar p-values."""
    faulted_by_arm: Dict[str, List[int]] = {}
    clean_by_arm: Dict[str, List[int]] = {}
    for arm, outs in arm_outcomes.items():
        flags = arm_fault_flags[arm]
        assert len(outs) == len(flags), f"Length mismatch for {arm}: {len(outs)} vs {len(flags)}"
        faulted_by_arm[arm] = [int(bool(o)) for o, f in zip(outs, flags) if bool(f)]
        clean_by_arm[arm] = [int(bool(o)) for o, f in zip(outs, flags) if not bool(f)]

    arms = list(arm_outcomes.keys())
    a0, a1, a2 = arms[0], arms[1], arms[2]

    faulted_recovered_succ = 0
    faulted_recovered_via_rehome = 0
    faulted_recovered_via_direct_cowm = 0
    if arm2_rehome_counts is not None or arm2_direct_cowm_counts is not None:
        rh_seq = list(arm2_rehome_counts) if arm2_rehome_counts is not None else [0] * len(arm_outcomes[a2])
        dc_seq = list(arm2_direct_cowm_counts) if arm2_direct_cowm_counts is not None else [0] * len(arm_outcomes[a2])
        for o, f, rh, dc in zip(arm_outcomes[a2], arm_fault_flags[a2], rh_seq, dc_seq):
            if bool(f) and int(bool(o)) == 1 and (int(rh) > 0 or int(dc) > 0):
                faulted_recovered_succ += 1
                if int(rh) > 0:
                    faulted_recovered_via_rehome += 1
                elif int(dc) > 0:
                    faulted_recovered_via_direct_cowm += 1
    else:
        faulted_recovered_succ = int(sum(faulted_by_arm[a2]))

    return {
        "faulted_subset_sr": {
            a0: fmt_wilson_14a(faulted_by_arm[a0]),
            a1: fmt_wilson_14a(faulted_by_arm[a1]),
            a2: fmt_wilson_14a(faulted_by_arm[a2]),
            "mcnemar_a2_vs_a1": exact_mcnemar_16a(faulted_by_arm[a2], faulted_by_arm[a1]),
            "mcnemar_a2_vs_a0": exact_mcnemar_16a(faulted_by_arm[a2], faulted_by_arm[a0]),
            "mcnemar_a1_vs_a0": exact_mcnemar_16a(faulted_by_arm[a1], faulted_by_arm[a0]),
        },
        "clean_subset_sr": {
            a0: fmt_wilson_14a(clean_by_arm[a0]),
            a1: fmt_wilson_14a(clean_by_arm[a1]),
            a2: fmt_wilson_14a(clean_by_arm[a2]),
            "mcnemar_a2_vs_a1": exact_mcnemar_16a(clean_by_arm[a2], clean_by_arm[a1]),
            "mcnemar_a2_vs_a0": exact_mcnemar_16a(clean_by_arm[a2], clean_by_arm[a0]),
            "mcnemar_a1_vs_a0": exact_mcnemar_16a(clean_by_arm[a1], clean_by_arm[a0]),
        },
        "faulted_episodes_recovered_success": int(faulted_recovered_succ),
        "faulted_recovered_via_rehome": int(faulted_recovered_via_rehome),
        "faulted_recovered_via_direct_cowm": int(faulted_recovered_via_direct_cowm),
    }


@dataclass
class EpisodeRunResult16A:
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
    cts_off_support_rehomes: int = 0
    cts_in_support_direct_cowm_recoveries: int = 0
    cts_in_support_retry2_fallback_rehomes: int = 0
    total_rehomes: int = 0
    rehome_completed: int = 0
    cowm_recovery_selections: int = 0
    lewm_online_cal_applied_steps: int = 0
    fsm_summary: Optional[Dict[str, Any]] = None
    cts_recovery_summary: Optional[Dict[str, Any]] = None
    s1_normal_policy_steps: int = 0
    s1_interruption_events: List[Tuple[int, str]] = field(default_factory=list)
    s2_async_replans_submitted: int = 0
    s2_async_replans_submitted_outside_reobserve: int = 0
    s2_sync_vlm_calls: int = 0
    s2_sync_vlm_calls_after_step0: int = 0


def run_single_episode_16a(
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
    cts_gated_rehome: bool = True,
    max_steps: int = MAX_MACRO_STEPS_16A,
    action_repeat: int = 2,
    apply_sapien_axis_fn: Optional[Callable[[Any, AxisPerturbationSpec, int], Any]] = None,
    refresh_obs_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
    ready_qpos_7: Optional[np.ndarray] = None,
    rehome_cfg: Optional[ReHomeBridgeConfig15A] = None,
) -> EpisodeRunResult16A:
    """Execute one episode with 100% symmetric physical faults & true JEPA-CTS adaptive-gated recovery."""
    # Phase 16A P1-1: compound overforce + physical slip into the same deterministic fault step.
    fault_spec = make_phase16a_compound_fault_spec(fault_spec)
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
    is_arm2 = arm_name == "arm2_vlm_cali_cts_gated_fsm"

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
    cts_ctrl: Optional[CTSGatedRecoveryController16A] = (
        CTSGatedRecoveryController16A(
            rehome_cfg=rehome_cfg or ReHomeBridgeConfig15A(),
            ready_qpos_7=ready_qpos_7,
            cts_gated_rehome=bool(cts_gated_rehome),
        )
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
    ep_s1_normal_policy_steps = 0
    ep_s1_interruption_events: List[Tuple[int, str]] = []
    ep_s2_async_replans_submitted = 0
    ep_s2_async_replans_outside_reobserve = 0
    ep_s2_sync_vlm_calls = 0
    ep_s2_sync_vlm_calls_after_step0 = 0
    cowm_recovery_selections = 0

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
        sync_vlm_called_this_step = False
        b_rgb = apply_visual_occlusion_and_noise(
            np.asarray(obs_raw["base_rgb"], dtype=np.uint8),
            occlusion_frac=spec.occlusion_frac,
            noise_std=spec.sensor_noise_std,
            lighting_scale=spec.lighting_scale,
            seed=int(seed) * 100 + step_i,
        )
        w_rgb = np.asarray(obs_raw["hand_rgb"], dtype=np.uint8)
        proprio = np.asarray(obs_raw["proprio_16d"], dtype=np.float32)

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

        # S2 VLM called ONLY at episode start (`step_i == 0`) -> ZERO interruptions during healthy NORMAL!
        if use_vlm and vlm is not None and step_i == 0:
            ep_s2_sync_vlm_calls += 1
            sync_vlm_called_this_step = True
            if int(step_i) > 0 or s1_has_started_normal:
                ep_s2_sync_vlm_calls_after_step0 += 1
            active_cmd = vlm.plan_subgoal_sync(obs_pkg["base_rgb"], instr)
            cmd_status = active_cmd.status
            telemetry.record_sync(active_cmd)
            if fsm is not None and active_cmd.status == "ok":
                fsm.cfg.max_force_n = float(
                    np.clip(active_cmd.max_force_n, S0_FORCE_LIMIT_MIN_N, S0_FORCE_LIMIT_MAX_N)
                )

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
        # Phase 14A/15A proven gate: ONLY treat grasp loss as unintended slip when gripper commanded CLOSED (< 0.0)!
        rehome_active_now = bool(cts_ctrl is not None and cts_ctrl.is_active)
        unexpected_drop = bool(
            was_grasped and (not is_grasped_now) and (prev_grip_cmd < 0.0) and (not rehome_active_now)
        )
        physical_slip_now = bool(
            unexpected_drop or (fault_spec.inject_fault and step_i == fault_spec.slip_step)
        )
        was_grasped = is_grasped_now

        action_mode = "policy"
        if fsm is not None:
            state_before_tick = fsm.state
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
                ep_s2_async_replans_submitted += 1
                if s2_async_replan_submission_violates_boundary_16a(
                    state_before_tick=state_before_tick,
                    state_after_tick=tick.state,
                ):
                    ep_s2_async_replans_outside_reobserve += 1
                    ep_s1_interruptions += 1
                    ep_s1_interruption_events.append((step_i, "async_replan_outside_reobserve"))
                pending_submit_ts = time.perf_counter()
                pending_fut = vlm.submit_subgoal_async(
                    obs_pkg["base_rgb"],
                    instr,
                    last_fault=tick.fault_reason,
                )

            # CTS-16: True JEPA-CTS Adaptive-Gated Recovery on RETRY!
            if cts_ctrl is not None and tick.state == DesktopFSMState.RETRY:
                dec = cts_ctrl.on_retry(
                    fsm_state=tick.state,
                    fsm_retry_count=tick.retry_count,
                    active_cmd=active_cmd,
                    cur_q7=cur_q,
                    cts_memory=cts_memory,
                    z_cur_latent=cts_z,
                )
                if dec.flush_s1_buffer:
                    reset_s1_buffer_fn()
                    need_replan = True
                if dec.trigger_direct_cowm:
                    need_replan = True
                    escalate_cowm_next_replan = True

        if action_mode == "refuse":
            # Arm 1 safely refuses on the step-10 overforce; Phase 16A compounds slip in the same tick
            # and delivers the physical object slip to the env even though no policy action executes.
            if overforce_injected:
                injected_overforce_events += 1
                injected_event_steps.append((step_i, "physical_overforce_impulse"))
            if fault_spec.inject_fault and int(step_i) == int(fault_spec.slip_step):
                if apply_phase16a_environment_slip_only(env, fault_spec, step_i):
                    injected_slip_events += 1
                    injected_event_steps.append((step_i, "physical_gripper_slip"))
            break

        reset_prev_rgb_after_step = False
        # Strict S0 safety precedence: hold / reobserve / retract ALWAYS abort active RE_HOMING!
        if action_mode in ("hold", "reobserve"):
            if cts_ctrl is not None and cts_ctrl.is_active:
                cts_ctrl.abort_for_safety(f"s0_{action_mode}")
            act_np = np.concatenate([cur_q, np.array([1.0], dtype=np.float32)], axis=0).astype(np.float32)
        elif action_mode == "retract":
            if cts_ctrl is not None and cts_ctrl.is_active:
                cts_ctrl.abort_for_safety("s0_retract")
            act_np = compute_2d_uv_subgoal_action(
                SubgoalCommand("retract", (0.5, 0.5), (0.5, 0.5), 25.0, 4.0),
                cur_q,
                step_idx=step_i,
            )
            reset_s1_buffer_fn()
            need_replan = True
        elif cts_ctrl is not None and cts_ctrl.is_active:
            rh_out = cts_ctrl.step(cur_q7=cur_q, act_low=act_low, act_high=act_high)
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
            fsm_state_before_s1 = fsm.state if fsm is not None else None
            if fsm is None or fsm_state_before_s1 == DesktopFSMState.NORMAL:
                s1_has_started_normal = True
            if fsm_state_before_s1 == DesktopFSMState.NORMAL:
                ep_s1_normal_policy_steps += 1
                if s1_normal_execution_violates_boundary_16a(
                    fsm_is_normal=True,
                    pending_async_replan_in_flight=(pending_fut is not None),
                    sync_vlm_called_this_step=sync_vlm_called_this_step,
                    step_i=step_i,
                ):
                    ep_s1_interruptions += 1
                    ep_s1_interruption_events.append(
                        (
                            step_i,
                            (
                                "pending_async_replan_in_flight"
                                if pending_fut is not None
                                else "sync_vlm_during_normal_step"
                            ),
                        )
                    )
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
                z_pred_next = cts_z.copy()
                z_pred_next[:7] = act_np[:7]
                lewm_cal.record_prediction(cts_z, z_pred_next, target_step=step_i + 1)
            need_replan = False
            escalate_cowm_next_replan = False

        # 100% symmetric compound physical fault (overforce action perturbation + gripper/object slip)!
        act_perturbed, phys_events = apply_phase16a_compound_fault_to_env_and_action(
            env,
            act_np,
            fault_spec,
            step_i,
            act_low=act_low,
            act_high=act_high,
        )
        for phys_event in phys_events:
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
    c_sum = cts_ctrl.summary() if cts_ctrl is not None else None
    return EpisodeRunResult16A(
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
        cts_off_support_rehomes=(int(c_sum["cts_off_support_rehomes"]) if c_sum else 0),
        cts_in_support_direct_cowm_recoveries=(int(c_sum["cts_in_support_direct_cowm_recoveries"]) if c_sum else 0),
        cts_in_support_retry2_fallback_rehomes=(int(c_sum["cts_in_support_retry2_fallback_rehomes"]) if c_sum else 0),
        total_rehomes=(int(c_sum["total_rehomes"]) if c_sum else 0),
        rehome_completed=(int(c_sum["rehome_completed"]) if c_sum else 0),
        cowm_recovery_selections=int(cowm_recovery_selections),
        lewm_online_cal_applied_steps=int(lewm_cal.applied_steps),
        fsm_summary=(fsm.summary() if fsm is not None else None),
        cts_recovery_summary=c_sum,
        s1_normal_policy_steps=int(ep_s1_normal_policy_steps),
        s1_interruption_events=list(ep_s1_interruption_events),
        s2_async_replans_submitted=int(ep_s2_async_replans_submitted),
        s2_async_replans_submitted_outside_reobserve=int(ep_s2_async_replans_outside_reobserve),
        s2_sync_vlm_calls=int(ep_s2_sync_vlm_calls),
        s2_sync_vlm_calls_after_step0=int(ep_s2_sync_vlm_calls_after_step0),
    )


# ---------------------------------------------------------------------------
# Full Phase 16A Cloud Pipeline (Real SAPIEN + Frozen P10A CALI-JEPA + Qwen3-VL)
# ---------------------------------------------------------------------------

def run_phase16a_pipeline(
    out_dir: Path,
    *,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    base_ckpt_path: Optional[Path] = None,
    n_per_axis: int = 12,
    peg_blind_n: int = 24,
    peg_train_demos: int = 160,
    peg_epochs: int = 85,
    peg_rl_steps: int = DEFAULT_PEG_RL_STEPS_16A,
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
        env, backbone, policy, norm_t, task_id_t, zero_cg_t, device, amp_dtype, compile_seeds=CTS_COMPILE_SEEDS_16A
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

    timeout_2s_report = run_timeout_2s_injection_test(vlm_model=vlm_model, timeout_s=2.0, mock_sleep_s=2.5)
    print(f"[p16a] inject_timeout_2s_test: {json.dumps(timeout_2s_report)}", flush=True)

    telemetry = VLMTelemetryTracker()
    axis_reports: Dict[str, Any] = {}
    injected_fault_episodes_by_arm: Dict[str, int] = {a: 0 for a in ARMS_16A}
    injected_overforce_events_by_arm: Dict[str, int] = {a: 0 for a in ARMS_16A}
    injected_slip_events_by_arm: Dict[str, int] = {a: 0 for a in ARMS_16A}
    tot_s1_normal_policy_steps = 0
    tot_s2_async_replans_submitted = 0
    tot_s2_async_replans_outside_reobserve = 0
    tot_s2_sync_vlm_calls = 0
    tot_s2_sync_vlm_calls_after_step0 = 0

    all_outcomes_by_arm: Dict[str, List[int]] = {a: [] for a in ARMS_16A}
    all_fault_flags_by_arm: Dict[str, List[bool]] = {a: [] for a in ARMS_16A}
    all_arm2_total_rehomes: List[int] = []
    all_arm2_direct_cowm: List[int] = []

    tot_cts_off_rehomes = 0
    tot_cts_in_direct_cowm = 0
    tot_cts_in_retry2_rehomes = 0
    tot_rehomes = 0
    tot_rehome_comp = 0
    tot_cowm_rec_sel = 0
    tot_lewm_cal_steps = 0

    seeds_eval = BLIND_SEEDS_16A[: int(n_per_axis)]
    assert min(seeds_eval) >= 8000, f"Blind seeds must be >= 8000, got min={min(seeds_eval)}"

    arm2_key = "arm2_vlm_cali_cts_gated_fsm"
    for axis in OOD_AXES_7_13A:
        arm_out: Dict[str, List[int]] = {a: [] for a in ARMS_16A}
        arm_forces: Dict[str, List[float]] = {a: [] for a in ARMS_16A}
        axis_fault_eps: Dict[str, int] = {a: 0 for a in ARMS_16A}
        rec_stats = {
            "faults": 0,
            "attempted": 0,
            "succeeded": 0,
            "cts_off_support_rehomes": 0,
            "cts_in_support_direct_cowm_recoveries": 0,
            "cts_in_support_retry2_fallback_rehomes": 0,
            "total_rehomes": 0,
            "rehome_completed": 0,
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

            for arm_name in ARMS_16A:
                gen = torch.Generator(device=device).manual_seed(1610000 + int(s))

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
                            chunk_clipped = clip_relative_chunk_to_action_bounds_15a(
                                chunk_rel, qpos_7=cur_q, act_low=env.act_low, act_high=env.act_high
                            )
                            cand_chunks.append(chunk_clipped)
                            if k_cands == 1:
                                break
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

                ep_res = run_single_episode_16a(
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
                    cts_gated_rehome=True,
                    max_steps=MAX_MACRO_STEPS_16A,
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
                tot_s1_normal_policy_steps += ep_res.s1_normal_policy_steps
                tot_s2_async_replans_submitted += ep_res.s2_async_replans_submitted
                tot_s2_async_replans_outside_reobserve += ep_res.s2_async_replans_submitted_outside_reobserve
                tot_s2_sync_vlm_calls += ep_res.s2_sync_vlm_calls
                tot_s2_sync_vlm_calls_after_step0 += ep_res.s2_sync_vlm_calls_after_step0

                if arm_name == arm2_key:
                    all_arm2_total_rehomes.append(ep_res.total_rehomes)
                    all_arm2_direct_cowm.append(ep_res.cts_in_support_direct_cowm_recoveries)
                    tot_cts_off_rehomes += ep_res.cts_off_support_rehomes
                    tot_cts_in_direct_cowm += ep_res.cts_in_support_direct_cowm_recoveries
                    tot_cts_in_retry2_rehomes += ep_res.cts_in_support_retry2_fallback_rehomes
                    tot_rehomes += ep_res.total_rehomes
                    tot_rehome_comp += ep_res.rehome_completed
                    tot_cowm_rec_sel += ep_res.cowm_recovery_selections
                    tot_lewm_cal_steps += ep_res.lewm_online_cal_applied_steps
                    if ep_res.fsm_summary is not None:
                        rec_stats["faults"] += int(ep_res.fsm_summary["faults_detected"])
                        rec_stats["attempted"] += int(ep_res.fsm_summary["recoveries_attempted"])
                        rec_stats["succeeded"] += int(ep_res.fsm_summary["recoveries_succeeded"])
                    rec_stats["cts_off_support_rehomes"] += ep_res.cts_off_support_rehomes
                    rec_stats["cts_in_support_direct_cowm_recoveries"] += ep_res.cts_in_support_direct_cowm_recoveries
                    rec_stats["cts_in_support_retry2_fallback_rehomes"] += ep_res.cts_in_support_retry2_fallback_rehomes
                    rec_stats["total_rehomes"] += ep_res.total_rehomes
                    rec_stats["rehome_completed"] += ep_res.rehome_completed
                    if (
                        ep_res.fault_injected_episode
                        and ep_res.success == 1
                        and (ep_res.total_rehomes > 0 or ep_res.cts_in_support_direct_cowm_recoveries > 0)
                    ):
                        rec_stats["faulted_recovered_success"] += 1

                print(
                    f"[p16a] axis={axis} seed={s} arm={arm_name} fault={int(ep_res.fault_injected_episode)} "
                    f"succ={ep_res.success} off_rh={ep_res.cts_off_support_rehomes} "
                    f"in_cowm={ep_res.cts_in_support_direct_cowm_recoveries} "
                    f"r2_rh={ep_res.cts_in_support_retry2_fallback_rehomes} "
                    f"peak_f={ep_res.peak_force_n:.2f}N vlm={ep_res.vlm_status}",
                    flush=True,
                )

        axis_reports[axis] = {
            "arm0_flat": fmt_wilson_14a(arm_out["arm0_flat"]),
            "arm1_vlm_cali_no_rec": fmt_wilson_14a(arm_out["arm1_vlm_cali_no_rec"]),
            arm2_key: fmt_wilson_14a(arm_out[arm2_key]),
            "mean_peak_force_n": {k: round(float(np.mean(v)), 3) for k, v in arm_forces.items()},
            "injected_fault_episodes_by_arm": axis_fault_eps,
            "mcnemar_a2_vs_a1": exact_mcnemar_16a(arm_out[arm2_key], arm_out["arm1_vlm_cali_no_rec"]),
            "mcnemar_a2_vs_a0": exact_mcnemar_16a(arm_out[arm2_key], arm_out["arm0_flat"]),
            "mcnemar_a1_vs_a0": exact_mcnemar_16a(arm_out["arm1_vlm_cali_no_rec"], arm_out["arm0_flat"]),
            "recovery_stats": rec_stats,
        }
        if axis == "bg_3d_texture":
            restore_ms3_bg_materials(env.env, bg_snap)
            refresh_wrapper_obs_after_bg_change(env)

    env.close()
    vlm.close()

    # Hard runtime symmetry assertions: ALL 3 arms MUST receive identical 28/28/28 compound fault exposure!
    for metric_name, metric_counts in (
        ("fault_episodes", injected_fault_episodes_by_arm),
        ("overforce_events", injected_overforce_events_by_arm),
        ("slip_events", injected_slip_events_by_arm),
    ):
        vals = [int(metric_counts[a]) for a in ARMS_16A]
        assert len(set(vals)) == 1, f"Asymmetric {metric_name} detected: {metric_counts}"
    for arm in ARMS_16A:
        assert injected_overforce_events_by_arm[arm] == injected_fault_episodes_by_arm[arm], (
            f"Arm {arm} missed overforce event: {injected_overforce_events_by_arm[arm]} vs "
            f"{injected_fault_episodes_by_arm[arm]}"
        )
        assert injected_slip_events_by_arm[arm] == injected_fault_episodes_by_arm[arm], (
            f"Arm {arm} missed slip event: {injected_slip_events_by_arm[arm]} vs "
            f"{injected_fault_episodes_by_arm[arm]}"
        )
    fault_symmetry = compute_fault_injection_symmetry_16a(
        injected_fault_episodes_by_arm,
        injected_overforce_events_by_arm,
        injected_slip_events_by_arm,
    )
    assert fault_symmetry["fault_injection_symmetric"], (
        f"Asymmetric fault injection detected: {fault_symmetry}"
    )
    assert tot_rehomes == (tot_cts_off_rehomes + tot_cts_in_retry2_rehomes)

    tot_a0 = all_outcomes_by_arm["arm0_flat"]
    tot_a1 = all_outcomes_by_arm["arm1_vlm_cali_no_rec"]
    tot_a2 = all_outcomes_by_arm[arm2_key]
    subsets = summarize_faulted_and_clean_subsets_16a(
        all_outcomes_by_arm,
        all_fault_flags_by_arm,
        arm2_rehome_counts=all_arm2_total_rehomes,
        arm2_direct_cowm_counts=all_arm2_direct_cowm,
    )

    tot_rec_faults = sum(ax["recovery_stats"]["faults"] for ax in axis_reports.values())
    tot_rec_att = sum(ax["recovery_stats"]["attempted"] for ax in axis_reports.values())
    tot_rec_suc = sum(ax["recovery_stats"]["succeeded"] for ax in axis_reports.values())
    vlm_tel = telemetry.summary()
    n_faulted_total = int(injected_fault_episodes_by_arm[arm2_key])
    s2_s1_boundary_isolated = derive_s2_s1_boundary_isolated_16a(
        s1_normal_policy_steps=int(tot_s1_normal_policy_steps),
        s1_interruptions_during_normal=int(vlm_tel["s1_interruptions_during_normal"]),
        s2_async_replans_submitted_outside_reobserve=int(tot_s2_async_replans_outside_reobserve),
        s2_sync_vlm_calls_after_step0=int(tot_s2_sync_vlm_calls_after_step0),
    )

    partial_report: Dict[str, Any] = {
        "phase": "phase16a_peg_residual_rl_and_cts_adaptive_gated_fsm",
        "env_contract_note": ENV_CONTRACT_NOTE_13A,
        "vlm_prompt_routing": "Axes 1-6: STACK_EVAL_INSTRUCTIONS; Axis 7 (distractor_3d): MULTISTAGE_EVAL_INSTRUCTIONS",
        "fault_injection_symmetric": bool(fault_symmetry["fault_injection_symmetric"]),
        "fault_injection_rule": (
            "s % 3 == 0 (Phase 16A compound same-step physical fault @ step 10: 48N overforce wrench impulse + "
            "overforce action perturbation + physical gripper/object slip applied identically across "
            "arm0_flat, arm1_vlm_cali_no_rec, and arm2_vlm_cali_cts_gated_fsm)"
        ),
        "cts_gated_rehome": True,
        "injected_fault_counts_by_arm": injected_fault_episodes_by_arm,
        "injected_overforce_events_by_arm": injected_overforce_events_by_arm,
        "injected_slip_events_by_arm": injected_slip_events_by_arm,
        "fault_injection_symmetry_audit": fault_symmetry,
        "s2_s1_boundary_isolated": bool(s2_s1_boundary_isolated),
        "s2_s1_boundary_telemetry": {
            "s1_normal_policy_steps": int(tot_s1_normal_policy_steps),
            "s1_interruptions_during_normal": int(vlm_tel["s1_interruptions_during_normal"]),
            "s2_async_replans_submitted": int(tot_s2_async_replans_submitted),
            "s2_async_replans_submitted_outside_reobserve": int(
                tot_s2_async_replans_outside_reobserve
            ),
            "s2_sync_vlm_calls": int(tot_s2_sync_vlm_calls),
            "s2_sync_vlm_calls_after_step0": int(tot_s2_sync_vlm_calls_after_step0),
        },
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
        "cts_off_support_rehomes": int(tot_cts_off_rehomes),
        "cts_in_support_direct_cowm_recoveries": int(tot_cts_in_direct_cowm),
        "cts_in_support_retry2_fallback_rehomes": int(tot_cts_in_retry2_rehomes),
        "total_rehomes": int(tot_rehomes),
        "rehome_completed": int(tot_rehome_comp),
        "cowm_recovery_selections": int(tot_cowm_rec_sel),
        "lewm_online_cal_applied_steps": int(tot_lewm_cal_steps),
        "pooled_7axis": {
            "arm0_flat": fmt_wilson_14a(tot_a0),
            "arm1_vlm_cali_no_rec": fmt_wilson_14a(tot_a1),
            arm2_key: fmt_wilson_14a(tot_a2),
            "mcnemar_a2_vs_a1": exact_mcnemar_16a(tot_a2, tot_a1),
            "mcnemar_a2_vs_a0": exact_mcnemar_16a(tot_a2, tot_a0),
            "mcnemar_a1_vs_a0": exact_mcnemar_16a(tot_a1, tot_a0),
            "faulted_subset_sr": subsets["faulted_subset_sr"],
            "clean_subset_sr": subsets["clean_subset_sr"],
            "recovery_summary": {
                "faults_detected": tot_rec_faults,
                "recoveries_attempted": tot_rec_att,
                "recoveries_succeeded": tot_rec_suc,
                "recovery_rate_pct": round(100.0 * tot_rec_suc / tot_rec_att, 2) if tot_rec_att > 0 else 0.0,
                "cts_off_support_rehomes": int(tot_cts_off_rehomes),
                "cts_in_support_direct_cowm_recoveries": int(tot_cts_in_direct_cowm),
                "cts_in_support_retry2_fallback_rehomes": int(tot_cts_in_retry2_rehomes),
                "total_rehomes": int(tot_rehomes),
                "rehome_completed": int(tot_rehome_comp),
                "faulted_episodes_recovered_success": int(subsets["faulted_episodes_recovered_success"]),
                "faulted_recovered_via_rehome": int(subsets["faulted_recovered_via_rehome"]),
                "faulted_recovered_via_direct_cowm": int(subsets["faulted_recovered_via_direct_cowm"]),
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
    (out_dir / "phase16a_7axis_partial.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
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
        "--peg-rl-steps",
        str(int(peg_rl_steps)),
        "--mode",
        "peg_only",
    ]
    pr = subprocess.run(peg_cmd, check=False)
    peg_path = out_dir / "phase16a_peg_report.json"
    if pr.returncode == 0 and peg_path.is_file():
        partial_report["peg_insertion_paired"] = json.loads(peg_path.read_text(encoding="utf-8"))
    else:
        partial_report["peg_insertion_paired"] = {
            "task": "PegInsertionSide-v1",
            "status": f"SUBPROC_RC_{pr.returncode}",
            "rc": int(pr.returncode),
        }
    (out_dir / "phase16a_report.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    return partial_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_16A)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--peg-train-demos", type=int, default=160)
    ap.add_argument("--peg-epochs", type=int, default=85)
    ap.add_argument("--peg-rl-steps", type=int, default=DEFAULT_PEG_RL_STEPS_16A)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "7axis_only", "peg_only"])
    ap.add_argument("--merge-from", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "peg_only":
        import torch  # type: ignore
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        peg_res = train_and_eval_peg_residual_rl_16a(
            backbone=backbone,
            device=device,
            n_train_demos=int(args.peg_train_demos),
            n_epochs=int(args.peg_epochs),
            peg_rl_steps=int(args.peg_rl_steps),
            n_blind=int(args.peg_blind_n),
        )
        out_p = args.out_dir / "phase16a_peg_report.json"
        out_p.write_text(json.dumps(peg_res, indent=2), encoding="utf-8")
        if args.merge_from is not None and args.merge_from.is_file():
            merged = json.loads(args.merge_from.read_text(encoding="utf-8"))
            merged["peg_insertion_paired"] = peg_res
            (args.out_dir / "phase16a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "peg_only",
                    "peg_status": peg_res.get("status"),
                    "demo_sr": peg_res.get("demo_sr_train_only"),
                    "demo_successes": peg_res.get("demo_successes"),
                    "rl_total_steps": peg_res.get("residual_rl_training", {}).get("rl_total_steps", 0),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode == "7axis_only":
        rep = run_phase16a_pipeline(
            args.out_dir,
            vlm_model=args.vlm_model,
            n_per_axis=args.n_per_axis,
            peg_blind_n=args.peg_blind_n,
            peg_train_demos=args.peg_train_demos,
            peg_epochs=args.peg_epochs,
            peg_rl_steps=args.peg_rl_steps,
            skip_peg_subproc=True,
        )
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "7axis_only",
                    "vlm": rep["vlm_model_loaded"],
                    "json_ok": rep["vlm_json_valid_wilson95"]["pct"],
                    "cts_off_support_rehomes": rep["cts_off_support_rehomes"],
                    "cts_in_support_direct_cowm_recoveries": rep["cts_in_support_direct_cowm_recoveries"],
                    "cts_in_support_retry2_fallback_rehomes": rep["cts_in_support_retry2_fallback_rehomes"],
                    "total_rehomes": rep["total_rehomes"],
                    "timeout_elapsed_s": rep["inject_timeout_2s_test"]["elapsed_s"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    rep = run_phase16a_pipeline(
        args.out_dir,
        vlm_model=args.vlm_model,
        n_per_axis=args.n_per_axis,
        peg_blind_n=args.peg_blind_n,
        peg_train_demos=args.peg_train_demos,
        peg_epochs=args.peg_epochs,
        peg_rl_steps=args.peg_rl_steps,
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
