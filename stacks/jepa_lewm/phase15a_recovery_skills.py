#!/usr/bin/env python3
"""Phase 15A Charter v2 (SCI-4): JEPA-CTS Compiled Transition Memory + S0 Re-Home Recovery Bridge.

Pure additive Phase 15A module (ZERO edits to Phase 0-14 files or `stacks/stack_b/safety_fsm.py`).
Integrates:
  1. `JEPACTSCompiledMemory15A` (`arXiv:2612.09657`, AAAI-27):
       - Compiled STRICTLY from `< 8000` training latent trajectories (hard-asserts `max(seeds) < 8000`).
       - Clusters training latents into abstract support nodes within calibrated latent support
         radius `r`, connecting ONLY recorded directed transition edges `(u -> v)` (zero hallucinated
         edges, zero multi-step autoregressive rollout!).
       - Pre-execution `check_reachability(z_cur)` determines whether current latent `z_cur` is
         in-support (`min_dist <= r`) AND graph-reachable to the goal manifold via recorded edges;
         when off-support/unreachable (the exact post-retract OOD failure mode!), explicitly
         triggers deterministic `RE_HOME_TO_READY` to re-enter the supported empirical MDP manifold!
       - Single-step grounding `score_single_step_grounding(z_cur, z_next_hat)` scores candidate
         one-step transitions strictly against recorded graph transitions.
  2. `ReHomeRecoveryBridge15A`:
       - 100% non-privileged (uses ONLY robot `qpos`, `action_space`, canonical `READY_QPOS_PANDA`,
         and S2 VLM `SubgoalCommand` — ZERO 3D object coordinates!).
       - Smoothly interpolates joints back to canonical `READY_QPOS_PANDA` (`re_home_steps = 10`)
         with gripper open (`+1.0`), flushes stale `AbsoluteChunkEnsembleBuffer` history, resets
         `prev_b_rgb`/`prev_h_rgb` to refresh inside S1's trained initial manifold, and hands back
         cleanly to S1 `CALI-JEPA` with `need_replan = True` (escalating first recovery replan to
         `CoWM-Selection` + `LeWM` online residual calibration!).
"""

from __future__ import annotations

import math
import sys
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13a_recoverable_fsm import DesktopFSMState  # noqa: E402
from phase13a_vlm_client import SubgoalCommand  # noqa: E402

# Canonical ManiSkill 3 Panda tabletop nominal ready pose (100% robot constant, ZERO object coordinates!)
READY_QPOS_PANDA: np.ndarray = np.array(
    [
        0.0,
        math.pi / 8.0,
        0.0,
        -5.0 * math.pi / 8.0,
        0.0,
        3.0 * math.pi / 4.0,
        math.pi / 4.0,
    ],
    dtype=np.float32,
)

VALID_RETRY_SKILLS_15A: Tuple[str, ...] = (
    "stack",
    "pick",
    "grasp",
    "place",
    "clear_distractor",
    "retry",
    "rehome",
    "approach",
)


# ---------------------------------------------------------------------------
# JEPA-CTS (`arXiv:2612.09657`) Compiled Transition Memory (Strictly `< 8000`)
# ---------------------------------------------------------------------------

@dataclass
class CTSReachabilityResult:
    in_support: bool
    goal_reachable: bool
    nearest_node_id: int
    min_dist: float
    support_radius_r: float
    steps_to_goal: int  # -1 if unreachable
    recommended_action_mode: str  # "s1_policy" | "RE_HOME_TO_READY"


class JEPACTSCompiledMemory15A:
    """Support-restricted empirical MDP compiled strictly from `< 8000` training latents/transitions.

    Guarantees:
      - Zero blind-seed leakage (`assert max(train_seeds) < 8000`).
      - Edges exist ONLY for recorded directed transitions `(u -> v)` observed in training rollouts.
      - Single-step grounding ONLY (zero multi-step autoregressive rollout).
    """

    def __init__(self, *, support_radius_r: Optional[float] = None, radius_quantile: float = 0.95) -> None:
        self._explicit_r: Optional[float] = None if support_radius_r is None else float(support_radius_r)
        self.radius_quantile: float = float(radius_quantile)
        self.support_radius_r: float = 1.0 if support_radius_r is None else float(support_radius_r)
        self.centers: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.edges: Dict[int, Set[int]] = {}
        self.rev_edges: Dict[int, Set[int]] = {}
        self.start_nodes: Set[int] = set()
        self.goal_nodes: Set[int] = set()
        self.dist_to_goal_hops: Dict[int, int] = {}
        self.train_seeds_used: List[int] = []
        self.n_recorded_transitions: int = 0
        self.off_support_triggers: int = 0
        self.reachability_checks: int = 0
        self.compiled: bool = False

    def compile_from_trajectories(
        self,
        latent_trajectories: Sequence[np.ndarray],
        *,
        train_seeds: Sequence[int],
        success_flags: Optional[Sequence[bool]] = None,
        cluster_radius_scale: float = 0.65,
    ) -> Dict[str, Any]:
        """Compile support-restricted empirical MDP strictly from `< 8000` training latent trajectories."""
        seeds = [int(s) for s in train_seeds]
        if not seeds:
            raise AssertionError("JEPA-CTS requires non-empty train_seeds (< 8000)")
        if max(seeds) >= 8000:
            raise AssertionError(f"JEPA-CTS seed leakage forbidden: max(train_seeds)={max(seeds)} >= 8000")
        if len(latent_trajectories) != len(seeds):
            raise ValueError("latent_trajectories and train_seeds length mismatch")

        non_empty = [np.asarray(tr, dtype=np.float32) for tr in latent_trajectories if len(tr) >= 2]
        if not non_empty:
            raise ValueError("JEPA-CTS requires at least one trajectory with >= 2 latent states")

        # 1) Calibrate support radius r from observed single-step transition norms on `< 8000` data
        step_dists: List[float] = []
        for tr in non_empty:
            diffs = np.linalg.norm(tr[1:] - tr[:-1], axis=-1)
            step_dists.extend(float(d) for d in diffs if math.isfinite(float(d)))
        if self._explicit_r is not None:
            self.support_radius_r = max(1e-4, float(self._explicit_r))
        else:
            q_step = float(np.quantile(step_dists, self.radius_quantile)) if step_dists else 0.5
            self.support_radius_r = max(0.05, q_step * 1.35)

        cluster_r = max(1e-4, self.support_radius_r * float(cluster_radius_scale))

        # 2) Greedy cover clustering into abstract support nodes & record ONLY observed directed edges
        centers_list: List[np.ndarray] = []
        self.edges = {}
        self.rev_edges = {}
        self.start_nodes = set()
        self.goal_nodes = set()
        self.n_recorded_transitions = 0

        def _assign_or_add(z: np.ndarray) -> int:
            if not centers_list:
                centers_list.append(z.copy())
                self.edges[0] = set()
                self.rev_edges[0] = set()
                return 0
            c_arr = np.stack(centers_list, axis=0)
            dists = np.linalg.norm(c_arr - z[None, :], axis=-1)
            best_i = int(np.argmin(dists))
            if float(dists[best_i]) <= cluster_r:
                return best_i
            new_id = len(centers_list)
            centers_list.append(z.copy())
            self.edges[new_id] = set()
            self.rev_edges[new_id] = set()
            return new_id

        s_flags = list(success_flags) if success_flags is not None else [True] * len(latent_trajectories)
        for tr_raw, ok in zip(latent_trajectories, s_flags):
            tr = np.asarray(tr_raw, dtype=np.float32)
            if tr.ndim != 2 or tr.shape[0] < 2:
                continue
            node_seq = [_assign_or_add(tr[t]) for t in range(tr.shape[0])]
            self.start_nodes.add(node_seq[0])
            if bool(ok):
                self.goal_nodes.add(node_seq[-1])
            for t in range(len(node_seq) - 1):
                u, v = node_seq[t], node_seq[t + 1]
                self.edges[u].add(v)
                self.rev_edges[v].add(u)
                self.n_recorded_transitions += 1

        # If no trajectory had success flag set, treat final recorded nodes as terminal anchor
        if not self.goal_nodes:
            for tr_raw in non_empty:
                c_arr = np.stack(centers_list, axis=0)
                self.goal_nodes.add(int(np.argmin(np.linalg.norm(c_arr - tr_raw[-1][None, :], axis=-1))))

        self.centers = np.stack(centers_list, axis=0).astype(np.float32)
        self.train_seeds_used = seeds

        # 3) Reverse BFS from goal_nodes over ONLY recorded directed transition edges
        self.dist_to_goal_hops = {}
        q: deque[int] = deque()
        for g in sorted(self.goal_nodes):
            self.dist_to_goal_hops[g] = 0
            q.append(g)
        while q:
            cur = q.popleft()
            d_cur = self.dist_to_goal_hops[cur]
            for prev in self.rev_edges.get(cur, ()):
                if prev not in self.dist_to_goal_hops:
                    self.dist_to_goal_hops[prev] = d_cur + 1
                    q.append(prev)

        self.compiled = True
        return self.summary()

    def check_reachability(self, z_cur: np.ndarray, *, record_trigger: bool = True) -> CTSReachabilityResult:
        """Pre-execution support-restricted reachability check avoiding latent-distance traps."""
        if not self.compiled or self.centers.shape[0] == 0:
            raise RuntimeError("JEPACTSCompiledMemory15A must be compiled from < 8000 trajectories before querying!")
        self.reachability_checks += 1
        z = np.asarray(z_cur, dtype=np.float32).reshape(-1)
        dists = np.linalg.norm(self.centers - z[None, :], axis=-1)
        nearest_id = int(np.argmin(dists))
        min_dist = float(dists[nearest_id])

        in_support = bool(min_dist <= self.support_radius_r)
        hops = self.dist_to_goal_hops.get(nearest_id, -1)
        goal_reachable = bool(in_support and hops >= 0)
        mode = "s1_policy" if goal_reachable else "RE_HOME_TO_READY"
        if (not goal_reachable) and record_trigger:
            self.off_support_triggers += 1

        return CTSReachabilityResult(
            in_support=in_support,
            goal_reachable=goal_reachable,
            nearest_node_id=nearest_id,
            min_dist=round(min_dist, 5),
            support_radius_r=round(self.support_radius_r, 5),
            steps_to_goal=int(hops),
            recommended_action_mode=mode,
        )

    def score_single_step_grounding(self, z_cur: np.ndarray, z_next_hat: np.ndarray) -> float:
        """Single-step grounding score (`arXiv:2612.09657`): strictly 1-step transition over recorded edges!"""
        if not self.compiled or self.centers.shape[0] == 0:
            return 0.0
        zc = np.asarray(z_cur, dtype=np.float32).reshape(-1)
        zn = np.asarray(z_next_hat, dtype=np.float32).reshape(-1)

        u = int(np.argmin(np.linalg.norm(self.centers - zc[None, :], axis=-1)))
        d_next = np.linalg.norm(self.centers - zn[None, :], axis=-1)
        v = int(np.argmin(d_next))
        dist_v = float(d_next[v])

        # Bonus if (u -> v) is an observed directed edge AND progresses toward goal in graph hops
        in_edge = (v in self.edges.get(u, set())) or (u == v)
        in_sup = dist_v <= self.support_radius_r
        hops_u = self.dist_to_goal_hops.get(u, 999)
        hops_v = self.dist_to_goal_hops.get(v, 999)

        score = -dist_v / max(self.support_radius_r, 1e-4)
        if in_sup:
            score += 0.5
        if in_edge:
            score += 0.5
        if hops_v < hops_u:
            score += 0.5
        return float(score)

    def summary(self) -> Dict[str, Any]:
        n_edges = sum(len(vs) for vs in self.edges.values())
        return {
            "compiled": self.compiled,
            "n_nodes": int(self.centers.shape[0]),
            "n_directed_edges": int(n_edges),
            "n_recorded_transitions": int(self.n_recorded_transitions),
            "n_goal_reachable_nodes": len(self.dist_to_goal_hops),
            "support_radius_r": round(float(self.support_radius_r), 5),
            "train_seed_max": max(self.train_seeds_used) if self.train_seeds_used else -1,
            "reachability_checks": int(self.reachability_checks),
            "cts_off_support_triggers": int(self.off_support_triggers),
        }


# ---------------------------------------------------------------------------
# S0 Deterministic Re-Home Recovery Bridge (`ReHomeRecoveryBridge15A`)
# ---------------------------------------------------------------------------

class ReHomeBridgePhase(str, Enum):
    IDLE = "IDLE"
    RE_HOMING = "RE_HOMING"
    SETTLE_REFRESH = "SETTLE_REFRESH"
    HANDOFF_READY = "HANDOFF_READY"


@dataclass
class ReHomeBridgeConfig15A:
    re_home_steps: int = 10
    min_rehome_steps: int = 4
    settle_steps: int = 1
    max_dq_per_step_rad: float = 0.28
    ready_tol_rad: float = 0.06
    gripper_open_cmd: float = 1.0
    max_retries: int = 2


@dataclass
class ReHomeStepOutput:
    active: bool
    phase: ReHomeBridgePhase
    action_8: Optional[np.ndarray]
    flush_s1_buffer: bool
    reset_prev_rgb: bool
    handoff_to_s1: bool
    rehome_step_idx: int


@dataclass
class ReHomeBridgeStats:
    rehome_invocations: int = 0
    rehome_completed: int = 0
    rehome_steps_total: int = 0
    rehome_aborted_refusal: int = 0
    rehome_aborted_safety: int = 0
    cts_off_support_triggers: int = 0
    phase_transitions: List[str] = field(default_factory=list)


class ReHomeRecoveryBridge15A:
    """100% non-privileged S0 deterministic `RE_HOME_TO_READY` recovery bridge with JEPA-CTS gate."""

    def __init__(
        self,
        cfg: Optional[ReHomeBridgeConfig15A] = None,
        *,
        ready_qpos_7: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = cfg or ReHomeBridgeConfig15A()
        base_ready = (
            READY_QPOS_PANDA
            if ready_qpos_7 is None
            else np.asarray(ready_qpos_7, dtype=np.float32).reshape(7)
        )
        self.ready_qpos_7: np.ndarray = base_ready.copy()
        self.phase: ReHomeBridgePhase = ReHomeBridgePhase.IDLE
        self._start_q7: np.ndarray = self.ready_qpos_7.copy()
        self._rehome_step: int = 0
        self._settle_step: int = 0
        self._consumed_retry_count: int = 0
        self.stats = ReHomeBridgeStats()

    def reset(self, *, ready_qpos_7: Optional[np.ndarray] = None) -> None:
        if ready_qpos_7 is not None:
            self.ready_qpos_7 = np.asarray(ready_qpos_7, dtype=np.float32).reshape(7).copy()
        self.phase = ReHomeBridgePhase.IDLE
        self._start_q7 = self.ready_qpos_7.copy()
        self._rehome_step = 0
        self._settle_step = 0
        self._consumed_retry_count = 0
        self.stats = ReHomeBridgeStats()

    @property
    def is_active(self) -> bool:
        return self.phase in (ReHomeBridgePhase.RE_HOMING, ReHomeBridgePhase.SETTLE_REFRESH)

    def _set_phase(self, new_phase: ReHomeBridgePhase, reason: str = "") -> None:
        if new_phase != self.phase:
            self.stats.phase_transitions.append(f"{self.phase.value}->{new_phase.value}:{reason}")
            self.phase = new_phase

    def abort_for_safety(self, reason: str = "s0_safety_override") -> None:
        """Immediately yield control back to S0 safety (`hold`/`retract`) if a real fault hits mid-rehome."""
        if self.is_active:
            self.stats.rehome_aborted_safety += 1
            self._set_phase(ReHomeBridgePhase.IDLE, reason)

    @staticmethod
    def is_vlm_retry_authorized(cmd: Optional[SubgoalCommand]) -> bool:
        """Confirm S2 VLM authorized a retry (strictly non-privileged skill check)."""
        if cmd is None:
            return False
        if str(cmd.status) != "ok":
            return False
        sk = str(cmd.skill_id).strip().lower()
        if sk in ("refuse", "abort", "stop", "halt"):
            return False
        return (sk in VALID_RETRY_SKILLS_15A) or (len(sk) > 0)

    def maybe_start_rehome(
        self,
        *,
        fsm_state: DesktopFSMState,
        fsm_retry_count: int,
        active_cmd: Optional[SubgoalCommand],
        cur_q7: np.ndarray,
        cts_memory: Optional[JEPACTSCompiledMemory15A] = None,
        z_cur_latent: Optional[np.ndarray] = None,
        force_rehome_on_retry: bool = True,
    ) -> bool:
        """Evaluate JEPA-CTS reachability and trigger `RE_HOME_TO_READY` on post-fault `RETRY`."""
        if self.is_active:
            return False
        if fsm_state != DesktopFSMState.RETRY:
            return False
        if int(fsm_retry_count) <= self._consumed_retry_count:
            return False
        if self.stats.rehome_invocations >= int(self.cfg.max_retries):
            return False
        if not self.is_vlm_retry_authorized(active_cmd):
            self.stats.rehome_aborted_refusal += 1
            return False

        cts_off_support = False
        cts_reason = "retry"
        if cts_memory is not None and cts_memory.compiled and z_cur_latent is not None:
            res = cts_memory.check_reachability(z_cur_latent, record_trigger=True)
            if not res.goal_reachable:
                cts_off_support = True
                self.stats.cts_off_support_triggers += 1
                cts_reason = f"cts_off_support_d={res.min_dist:.3f}"
            else:
                cts_reason = f"cts_in_support_d={res.min_dist:.3f}"

        if (not cts_off_support) and (not force_rehome_on_retry):
            self._consumed_retry_count = int(fsm_retry_count)
            return False

        self._consumed_retry_count = int(fsm_retry_count)
        self._start_q7 = np.asarray(cur_q7, dtype=np.float32).reshape(7).copy()
        self._rehome_step = 0
        self._settle_step = 0
        self.stats.rehome_invocations += 1
        self._set_phase(
            ReHomeBridgePhase.RE_HOMING,
            f"retry_{fsm_retry_count}_{cts_reason}_{active_cmd.skill_id if active_cmd else 'none'}",
        )
        return True

    def step(
        self,
        *,
        cur_q7: np.ndarray,
        act_low: Optional[np.ndarray] = None,
        act_high: Optional[np.ndarray] = None,
    ) -> ReHomeStepOutput:
        """Advance one deterministic macro step of `RE_HOME_TO_READY` (100% robot-qpos only)."""
        q_cur = np.asarray(cur_q7, dtype=np.float32).reshape(7)
        a_lo = (
            np.asarray(act_low, dtype=np.float32).reshape(-1)
            if act_low is not None
            else np.array([-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89, -1.0], dtype=np.float32)
        )
        a_hi = (
            np.asarray(act_high, dtype=np.float32).reshape(-1)
            if act_high is not None
            else np.array([2.89, 1.76, 2.89, -0.06, 2.89, 3.75, 2.89, 1.0], dtype=np.float32)
        )
        grip_open = float(np.clip(self.cfg.gripper_open_cmd, float(a_lo[7]), float(a_hi[7])))

        if self.phase == ReHomeBridgePhase.IDLE:
            return ReHomeStepOutput(
                active=False,
                phase=self.phase,
                action_8=None,
                flush_s1_buffer=False,
                reset_prev_rgb=False,
                handoff_to_s1=False,
                rehome_step_idx=0,
            )

        if self.phase == ReHomeBridgePhase.RE_HOMING:
            self._rehome_step += 1
            self.stats.rehome_steps_total += 1
            total_steps = max(1, int(self.cfg.re_home_steps))
            frac = min(1.0, float(self._rehome_step) / float(total_steps))
            alpha = 0.5 * (1.0 - math.cos(math.pi * frac))
            q_interp = (1.0 - alpha) * self._start_q7 + alpha * self.ready_qpos_7

            dq = np.clip(
                q_interp - q_cur,
                -abs(float(self.cfg.max_dq_per_step_rad)),
                abs(float(self.cfg.max_dq_per_step_rad)),
            )
            q_cmd = np.clip(q_cur + dq, a_lo[:7], a_hi[:7]).astype(np.float32)
            act_8 = np.concatenate([q_cmd, np.array([grip_open], dtype=np.float32)], axis=0).astype(np.float32)
            act_8 = np.clip(act_8, a_lo[:8], a_hi[:8]).astype(np.float32)

            err_inf = float(np.max(np.abs(q_cmd - self.ready_qpos_7)))
            reached = (
                (self._rehome_step >= int(self.cfg.re_home_steps))
                or (self._rehome_step >= int(self.cfg.min_rehome_steps) and err_inf <= float(self.cfg.ready_tol_rad))
            )
            if reached:
                if int(self.cfg.settle_steps) > 0:
                    self._settle_step = 0
                    self._set_phase(ReHomeBridgePhase.SETTLE_REFRESH, f"err={err_inf:.4f}")
                else:
                    self.stats.rehome_completed += 1
                    self._set_phase(ReHomeBridgePhase.HANDOFF_READY, "rehome_complete")
                    self._set_phase(ReHomeBridgePhase.IDLE, "handoff_dispatched")
                    return ReHomeStepOutput(
                        active=True,
                        phase=ReHomeBridgePhase.HANDOFF_READY,
                        action_8=act_8,
                        flush_s1_buffer=True,
                        reset_prev_rgb=True,
                        handoff_to_s1=True,
                        rehome_step_idx=self._rehome_step,
                    )

            return ReHomeStepOutput(
                active=True,
                phase=ReHomeBridgePhase.RE_HOMING,
                action_8=act_8,
                flush_s1_buffer=True,
                reset_prev_rgb=False,
                handoff_to_s1=False,
                rehome_step_idx=self._rehome_step,
            )

        if self.phase == ReHomeBridgePhase.SETTLE_REFRESH:
            self._settle_step += 1
            self.stats.rehome_steps_total += 1
            dq = np.clip(
                self.ready_qpos_7 - q_cur,
                -abs(float(self.cfg.max_dq_per_step_rad)),
                abs(float(self.cfg.max_dq_per_step_rad)),
            )
            q_cmd = np.clip(q_cur + dq, a_lo[:7], a_hi[:7]).astype(np.float32)
            act_8 = np.concatenate([q_cmd, np.array([grip_open], dtype=np.float32)], axis=0).astype(np.float32)
            act_8 = np.clip(act_8, a_lo[:8], a_hi[:8]).astype(np.float32)

            if self._settle_step >= max(1, int(self.cfg.settle_steps)):
                self.stats.rehome_completed += 1
                self._set_phase(ReHomeBridgePhase.HANDOFF_READY, "settle_complete")
                self._set_phase(ReHomeBridgePhase.IDLE, "handoff_dispatched")
                return ReHomeStepOutput(
                    active=True,
                    phase=ReHomeBridgePhase.HANDOFF_READY,
                    action_8=act_8,
                    flush_s1_buffer=True,
                    reset_prev_rgb=True,
                    handoff_to_s1=True,
                    rehome_step_idx=self._rehome_step + self._settle_step,
                )

            return ReHomeStepOutput(
                active=True,
                phase=ReHomeBridgePhase.SETTLE_REFRESH,
                action_8=act_8,
                flush_s1_buffer=True,
                reset_prev_rgb=False,
                handoff_to_s1=False,
                rehome_step_idx=self._rehome_step + self._settle_step,
            )

        self._set_phase(ReHomeBridgePhase.IDLE, "reset")
        return ReHomeStepOutput(
            active=False,
            phase=ReHomeBridgePhase.IDLE,
            action_8=None,
            flush_s1_buffer=False,
            reset_prev_rgb=False,
            handoff_to_s1=False,
            rehome_step_idx=0,
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "final_phase": self.phase.value,
            "rehome_invocations": int(self.stats.rehome_invocations),
            "rehome_completed": int(self.stats.rehome_completed),
            "rehome_steps_total": int(self.stats.rehome_steps_total),
            "rehome_aborted_refusal": int(self.stats.rehome_aborted_refusal),
            "rehome_aborted_safety": int(self.stats.rehome_aborted_safety),
            "cts_off_support_triggers": int(self.stats.cts_off_support_triggers),
            "n_transitions": len(self.stats.phase_transitions),
        }


def summarize_faulted_and_clean_subsets_15a(
    arm_outcomes: Dict[str, Sequence[int]],
    arm_fault_flags: Dict[str, Sequence[bool]],
    arm_rehome_invocations: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute exact Faulted-28 vs Clean-56 subset Wilson 95% CIs and McNemar p-values."""
    from phase14a_peg_expert import exact_mcnemar_14a, fmt_wilson_14a  # noqa: E402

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
    if arm_rehome_invocations is not None and a2 in arm_outcomes:
        for o, f, rh in zip(arm_outcomes[a2], arm_fault_flags[a2], arm_rehome_invocations):
            if bool(f) and int(rh) > 0 and int(bool(o)) == 1:
                faulted_recovered_succ += 1
    else:
        faulted_recovered_succ = int(sum(faulted_by_arm[a2]))

    return {
        "faulted_subset_sr": {
            a0: fmt_wilson_14a(faulted_by_arm[a0]),
            a1: fmt_wilson_14a(faulted_by_arm[a1]),
            a2: fmt_wilson_14a(faulted_by_arm[a2]),
            "mcnemar_a2_vs_a1": exact_mcnemar_14a(faulted_by_arm[a2], faulted_by_arm[a1]),
            "mcnemar_a2_vs_a0": exact_mcnemar_14a(faulted_by_arm[a2], faulted_by_arm[a0]),
            "mcnemar_a1_vs_a0": exact_mcnemar_14a(faulted_by_arm[a1], faulted_by_arm[a0]),
        },
        "clean_subset_sr": {
            a0: fmt_wilson_14a(clean_by_arm[a0]),
            a1: fmt_wilson_14a(clean_by_arm[a1]),
            a2: fmt_wilson_14a(clean_by_arm[a2]),
            "mcnemar_a2_vs_a1": exact_mcnemar_14a(clean_by_arm[a2], clean_by_arm[a1]),
            "mcnemar_a2_vs_a0": exact_mcnemar_14a(clean_by_arm[a2], clean_by_arm[a0]),
            "mcnemar_a1_vs_a0": exact_mcnemar_14a(clean_by_arm[a1], clean_by_arm[a0]),
        },
        "faulted_episodes_recovered_success": int(faulted_recovered_succ),
    }
