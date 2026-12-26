#!/usr/bin/env python3
"""Phase 13A Deterministic Recoverable Safety FSM (Desktop S0 Layer).

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`!).
Implements explicit state transitions:
  NORMAL
    -> FAULT_DETECTED (slip | stall | overforce | vlm_timeout | phys_veto)
    -> RETRACT
    -> RE_OBSERVE (triggers async S2 VLM replanning)
    -> RETRY (up to `max_retries=2`) -> NORMAL
    | SAFE_REFUSAL (when retries exhausted OR `Interlock = PhysSafe AND VLM_OK` fails)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class DesktopFSMState(str, Enum):
    NORMAL = "NORMAL"
    FAULT_DETECTED = "FAULT_DETECTED"
    RETRACT = "RETRACT"
    RE_OBSERVE = "RE_OBSERVE"
    RETRY = "RETRY"
    SAFE_REFUSAL = "SAFE_REFUSAL"
    REJOIN = "REJOIN"


@dataclass
class RecoverableFSMConfig:
    max_force_n: float = 35.0
    stall_steps_limit: int = 8
    stall_delta_q_rad: float = 0.004
    retract_steps: int = 4
    max_retries: int = 2
    enable_recovery: bool = True  # False for Arm 1 (No-Recovery ablation)


@dataclass
class FSMTickOutput:
    state: DesktopFSMState
    action_mode: str  # "policy" | "hold" | "retract" | "reobserve" | "refuse"
    fault_reason: str
    trigger_vlm_replan: bool
    interlock_allow: bool
    retry_count: int


@dataclass
class RecoverableFSMStats:
    faults_detected: int = 0
    recoveries_attempted: int = 0
    recoveries_succeeded: int = 0
    safe_refusals: int = 0
    vlm_timeouts_handled: int = 0
    force_vetoes: int = 0
    transitions: List[str] = field(default_factory=list)


class DesktopRecoverableSafetyFSM:
    """Deterministic S0 safety veto & recovery loop with hard `PhysSafe AND VLM_OK` interlock."""

    def __init__(self, cfg: RecoverableFSMConfig | None = None) -> None:
        self.cfg = cfg or RecoverableFSMConfig()
        self.state = DesktopFSMState.NORMAL
        self.retry_count = 0
        self._retract_left = 0
        self._stall_counter = 0
        self._last_fault = ""
        self._awaiting_recovery_confirm = False
        self.stats = RecoverableFSMStats()

    def _go(self, new_state: DesktopFSMState, reason: str = "") -> None:
        if new_state != self.state:
            self.stats.transitions.append(f"{self.state.value}->{new_state.value}:{reason}")
            self.state = new_state

    def tick(
        self,
        *,
        force_norm_n: float,
        delta_q_rad: float,
        slip_detected: bool,
        vlm_status: str = "ok",  # "ok" | "timeout" | "parse_error"
        phys_safe: bool = True,
        vlm_ok: bool = True,
        subgoal_progress: bool = False,
    ) -> FSMTickOutput:
        interlock_allow = bool(phys_safe and vlm_ok)

        # Hard S0 fault checks (highest priority!)
        fault = ""
        if float(force_norm_n) > float(self.cfg.max_force_n):
            fault = f"overforce:{force_norm_n:.1f}N"
            self.stats.force_vetoes += 1
        elif slip_detected:
            fault = "slip_detected"
        elif vlm_status == "timeout":
            fault = "vlm_timeout"
            self.stats.vlm_timeouts_handled += 1
        elif not interlock_allow:
            fault = f"interlock_veto:phys={phys_safe},vlm={vlm_ok}"
        else:
            if float(delta_q_rad) < float(self.cfg.stall_delta_q_rad) and not subgoal_progress:
                self._stall_counter += 1
            else:
                self._stall_counter = 0
            if self._stall_counter >= int(self.cfg.stall_steps_limit):
                fault = f"stall:{self._stall_counter}_steps"
                self._stall_counter = 0

        if self.state == DesktopFSMState.SAFE_REFUSAL:
            return FSMTickOutput(self.state, "refuse", self._last_fault, False, interlock_allow, self.retry_count)

        if self.state == DesktopFSMState.NORMAL:
            if fault:
                self._last_fault = fault
                self.stats.faults_detected += 1
                self._go(DesktopFSMState.FAULT_DETECTED, fault)
                if not self.cfg.enable_recovery:
                    self._go(DesktopFSMState.SAFE_REFUSAL, "recovery_disabled")
                    self.stats.safe_refusals += 1
                    return FSMTickOutput(self.state, "refuse", fault, False, interlock_allow, self.retry_count)
                return FSMTickOutput(self.state, "hold", fault, False, interlock_allow, self.retry_count)
            if self._awaiting_recovery_confirm and subgoal_progress:
                self.stats.recoveries_succeeded += 1
                self._awaiting_recovery_confirm = False
            return FSMTickOutput(self.state, "policy", "", False, interlock_allow, self.retry_count)

        if self.state == DesktopFSMState.FAULT_DETECTED:
            if self.retry_count >= int(self.cfg.max_retries):
                self._go(DesktopFSMState.SAFE_REFUSAL, "max_retries_exhausted")
                self.stats.safe_refusals += 1
                return FSMTickOutput(self.state, "refuse", self._last_fault, False, interlock_allow, self.retry_count)
            self._retract_left = int(self.cfg.retract_steps)
            self._go(DesktopFSMState.RETRACT, self._last_fault)
            return FSMTickOutput(self.state, "retract", self._last_fault, False, interlock_allow, self.retry_count)

        if self.state == DesktopFSMState.RETRACT:
            self._retract_left -= 1
            if self._retract_left <= 0:
                self._go(DesktopFSMState.RE_OBSERVE, "retract_complete")
                return FSMTickOutput(self.state, "reobserve", self._last_fault, True, interlock_allow, self.retry_count)
            return FSMTickOutput(self.state, "retract", self._last_fault, False, interlock_allow, self.retry_count)

        if self.state == DesktopFSMState.RE_OBSERVE:
            if vlm_status == "timeout":
                self._go(DesktopFSMState.SAFE_REFUSAL, "reobserve_vlm_timeout")
                self.stats.safe_refusals += 1
                return FSMTickOutput(self.state, "refuse", "reobserve_vlm_timeout", False, interlock_allow, self.retry_count)
            if not interlock_allow:
                self._go(DesktopFSMState.SAFE_REFUSAL, "reobserve_interlock_veto")
                self.stats.safe_refusals += 1
                return FSMTickOutput(self.state, "refuse", self._last_fault, False, interlock_allow, self.retry_count)
            self.retry_count += 1
            self.stats.recoveries_attempted += 1
            self._awaiting_recovery_confirm = True
            self._go(DesktopFSMState.RETRY, f"attempt_{self.retry_count}")
            return FSMTickOutput(self.state, "policy", "", False, interlock_allow, self.retry_count)

        if self.state == DesktopFSMState.RETRY:
            self._go(DesktopFSMState.REJOIN, "rejoin_nominal")
            self._go(DesktopFSMState.NORMAL, "resumed")
            return FSMTickOutput(self.state, "policy", "", False, interlock_allow, self.retry_count)

        self._go(DesktopFSMState.NORMAL, "reset")
        return FSMTickOutput(self.state, "policy", "", False, interlock_allow, self.retry_count)

    def summary(self) -> Dict[str, Any]:
        att = self.stats.recoveries_attempted
        suc = self.stats.recoveries_succeeded
        return {
            "final_state": self.state.value,
            "faults_detected": self.stats.faults_detected,
            "recoveries_attempted": att,
            "recoveries_succeeded": suc,
            "recovery_success_rate": round(float(suc) / float(att), 4) if att > 0 else 0.0,
            "safe_refusals": self.stats.safe_refusals,
            "vlm_timeouts_handled": self.stats.vlm_timeouts_handled,
            "force_vetoes": self.stats.force_vetoes,
            "retry_count": self.retry_count,
            "n_transitions": len(self.stats.transitions),
        }
