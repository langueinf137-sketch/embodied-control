#!/usr/bin/env python3
"""Phase 14A P1-1: Crash-Free Non-Motion-Planner PegInsertionSide-v1 Expert & Paired Evaluation.

Pure additive Phase 14A module (ZERO edits to Phase 0-13 files or `stacks/stack_b/safety_fsm.py`).
Fixes Phase 13A `P1-1` (`PegInsertionSide-v1` SIGSEGV `rc=-11`):
  - Completely eliminates C++ trajectory-planner / collision-planner crashes: uses ZERO external
    motion-planning libraries and instead implements a deterministic, pure-NumPy damped
    least-squares (DLS) Jacobian + multi-stage closed-loop impedance/force expert directly over
    SAPIEN's native `robot.create_pinocchio_model()` kinematic Jacobian (and `pd_joint_pos` control).
  - Multi-stage closed-loop state machine:
      1. APPROACH_PEG        : Open gripper, align top-down above peg tail-grasp offset.
      2. DESCEND_GRASP       : Descend onto peg and close fingers firmly.
      3. LIFT_AND_ALIGN      : Lift peg clear of table and align peg-head pose in front of box hole.
      4. GUARDED_CONTACT     : Advance slowly to hole entrance with lateral wrench compliance.
      5. COMPLIANT_INSERTION : Insert peg along hole axis with lateral impedance & axial force cap.
  - Strictly enforces train (`seed < 8000`) vs blind (`seed >= 8000`) seed isolation.
  - Uses ONLY non-privileged observations (RGB + proprio + realistic noisy/drifted/LPF 7D wrist
    F/T sensor from `phase13a_tier1_env.py` + `phase12a_residual_force.py`) for BOTH learned policy
    arms (`vision_only` vs `noisy_7d_ft`), verified with `assert_non_privileged_obs`.
  - Includes `PureCPUMockPegEnv` for deterministic Mac CPU unit testing (`0.00 CU`).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_tier1_env import (  # noqa: E402
    NoisyWristFTSensor,
    assert_non_privileged_obs,
)

PEG_TRAIN_SEEDS_14A: List[int] = list(range(4000, 4096))  # strictly < 8000!
PEG_VAL_SEEDS_14A: List[int] = list(range(7800, 7816))    # strictly < 8000!
PEG_BLIND_SEEDS_14A: List[int] = list(range(8000, 8048))  # strictly >= 8000!

GRIPPER_OPEN_14A: float = 1.0
GRIPPER_CLOSED_14A: float = -1.0


def assert_peg_seed_isolation(
    train_seeds: Sequence[int],
    blind_seeds: Sequence[int],
    *,
    val_seeds: Sequence[int] = (),
) -> None:
    """Hard seed-firewall gate: train/val MUST be < 8000, blind MUST be >= 8000, zero overlap."""
    tr = [int(s) for s in train_seeds]
    bl = [int(s) for s in blind_seeds]
    va = [int(s) for s in val_seeds]
    if not tr or not bl:
        raise AssertionError("train_seeds and blind_seeds must both be non-empty")
    if max(tr) >= 8000:
        raise AssertionError(f"Train seed leakage: max(train_seeds)={max(tr)} >= 8000")
    if va and max(va) >= 8000:
        raise AssertionError(f"Val seed leakage: max(val_seeds)={max(va)} >= 8000")
    if min(bl) < 8000:
        raise AssertionError(f"Blind seed invalid: min(blind_seeds)={min(bl)} < 8000")
    tr_set = set(tr) | set(va)
    bl_set = set(bl)
    overlap = tr_set & bl_set
    if overlap:
        raise AssertionError(f"Train/Blind seed overlap forbidden: {sorted(overlap)[:10]}")


def wilson_ci_95_14a(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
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


def fmt_wilson_14a(outcomes: Sequence[int]) -> Dict[str, Any]:
    n = len(outcomes)
    k = int(sum(int(bool(x)) for x in outcomes))
    lo, hi = wilson_ci_95_14a(k, n)
    return {
        "k": k,
        "n": n,
        "pct": round(100.0 * k / n, 2) if n else 0.0,
        "ci95_low_pct": round(100.0 * lo, 2),
        "ci95_high_pct": round(100.0 * hi, 2),
        "outcomes": [int(bool(x)) for x in outcomes],
    }


def exact_mcnemar_14a(a: Sequence[int], b: Sequence[int]) -> Dict[str, Any]:
    b01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    c10 = sum(1 for x, y in zip(a, b) if x and (not y))
    tot = b01 + c10
    p = 1.0 if tot == 0 else float(stats.binomtest(min(b01, c10), n=tot, p=0.5, alternative="two-sided").pvalue)
    return {"a_only": c10, "b_only": b01, "p_value": round(p, 6)}


# ---------------------------------------------------------------------------
# Pure-NumPy SO(3) / Quaternion & Damped Least-Squares Jacobian IK Math
# ---------------------------------------------------------------------------

def quat_wxyz_normalize(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return arr / n


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return quat_wxyz_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_wxyz_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = quat_wxyz_normalize(q1)
    w2, x2, y2, z2 = quat_wxyz_normalize(q2)
    return quat_wxyz_normalize(
        np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )
    )


def quat_wxyz_conj(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz_normalize(q)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def orientation_error_rotvec(cur_quat_wxyz: np.ndarray, target_quat_wxyz: np.ndarray) -> np.ndarray:
    """Compute world-frame angular rotation vector rotating `cur_quat` -> `target_quat`."""
    q_err = quat_wxyz_mul(target_quat_wxyz, quat_wxyz_conj(cur_quat_wxyz))
    if q_err[0] < 0.0:
        q_err = -q_err
    v = q_err[1:4]
    vn = float(np.linalg.norm(v))
    if vn < 1e-9:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vn, float(np.clip(q_err[0], -1.0, 1.0)))
    return (angle / vn) * v


def compose_pose(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R1 = quat_wxyz_to_rotmat(q1)
    p = np.asarray(p1, dtype=np.float64).reshape(3) + R1 @ np.asarray(p2, dtype=np.float64).reshape(3)
    q = quat_wxyz_mul(q1, q2)
    return p, q


def invert_pose(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    q_inv = quat_wxyz_conj(q)
    R_inv = quat_wxyz_to_rotmat(q_inv)
    p_inv = -(R_inv @ np.asarray(p, dtype=np.float64).reshape(3))
    return p_inv, q_inv


def damped_least_squares_ik_step(
    jacobian_6xn: np.ndarray,
    pos_err_3: np.ndarray,
    rot_err_3: np.ndarray,
    *,
    damping: float = 0.08,
    max_pos_step_m: float = 0.035,
    max_rot_step_rad: float = 0.22,
    max_dq_rad: float = 0.12,
    pos_gain: float = 1.0,
    rot_gain: float = 0.85,
) -> np.ndarray:
    """Damped least-squares (Levenberg-Marquardt) Jacobian IK step `dq = J^T (J J^T + λ^2 I)^-1 dx`."""
    J = np.asarray(jacobian_6xn, dtype=np.float64)
    if J.ndim != 2 or J.shape[0] != 6:
        raise ValueError(f"Expected 6xN Jacobian, got shape {J.shape}")

    dp = np.asarray(pos_err_3, dtype=np.float64).reshape(3) * float(pos_gain)
    dr = np.asarray(rot_err_3, dtype=np.float64).reshape(3) * float(rot_gain)

    dp_n = float(np.linalg.norm(dp))
    if dp_n > max_pos_step_m and dp_n > 1e-12:
        dp = dp * (max_pos_step_m / dp_n)
    dr_n = float(np.linalg.norm(dr))
    if dr_n > max_rot_step_rad and dr_n > 1e-12:
        dr = dr * (max_rot_step_rad / dr_n)

    dx = np.concatenate([dp, dr], axis=0)
    lam = max(float(damping), 1e-4)
    gram = J @ J.T + (lam * lam) * np.eye(6, dtype=np.float64)
    dq = J.T @ np.linalg.solve(gram, dx)
    dq = np.where(np.isfinite(dq), dq, 0.0)
    return np.clip(dq, -abs(float(max_dq_rad)), abs(float(max_dq_rad))).astype(np.float32)


def compute_impedance_compliance_offset(
    wrench_6d: np.ndarray,
    *,
    insertion_axis_world: Optional[np.ndarray] = None,
    force_deadband_n: float = 2.0,
    lateral_compliance_m_per_n: float = 0.0014,
    axial_backoff_thresh_n: float = 18.0,
    axial_backoff_gain_m_per_n: float = 0.0008,
    max_offset_m: float = 0.015,
) -> np.ndarray:
    """Compute 3D Cartesian compliance offset from 6-DoF wrist wrench for guarded peg insertion.

    - Lateral force perpendicular to insertion axis yields compliantly (reduces wall jamming).
    - Excessive axial contact force above `axial_backoff_thresh_n` applies gentle axial relief.
    """
    f = np.asarray(wrench_6d, dtype=np.float64).reshape(6)[:3]
    if not np.all(np.isfinite(f)):
        return np.zeros(3, dtype=np.float64)

    if insertion_axis_world is None:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        a = np.asarray(insertion_axis_world, dtype=np.float64).reshape(3)
        an = float(np.linalg.norm(a))
        axis = a / an if an > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Contact force resisting motion along +axis typically points along -axis
    f_axial_scalar = float(np.dot(f, axis))
    f_lat = f - f_axial_scalar * axis
    f_lat_norm = float(np.linalg.norm(f_lat))

    offset = np.zeros(3, dtype=np.float64)
    if f_lat_norm > float(force_deadband_n):
        eff = f_lat_norm - float(force_deadband_n)
        # Comply in the direction of contact force to relieve lateral wall wedging
        offset += (f_lat / f_lat_norm) * (eff * float(lateral_compliance_m_per_n))

    axial_oppose = max(0.0, -f_axial_scalar - float(axial_backoff_thresh_n))
    if axial_oppose > 0.0:
        offset -= axis * (axial_oppose * float(axial_backoff_gain_m_per_n))

    off_n = float(np.linalg.norm(offset))
    if off_n > float(max_offset_m) and off_n > 1e-12:
        offset = offset * (float(max_offset_m) / off_n)
    return offset


def build_topdown_aligned_tcp_quat(peg_axis_xy: np.ndarray) -> np.ndarray:
    """Build Panda TCP orientation pointing straight down (-Z) with fingers straddling `peg_axis_xy`.

    In Panda TCP frame: +Z points forward out of gripper (downward = [0, 0, -1]),
    +Y is finger opening/closing axis (perpendicular to peg axis so fingers clamp peg sides!).
    """
    ax = np.asarray(peg_axis_xy, dtype=np.float64).reshape(3).copy()
    ax[2] = 0.0
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        x_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_dir = ax / n
    z_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_dir = np.cross(z_dir, x_dir)
    yn = float(np.linalg.norm(y_dir))
    y_dir = y_dir / yn if yn > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    x_dir = np.cross(y_dir, z_dir)
    R = np.column_stack([x_dir, y_dir, z_dir])
    return rotmat_to_quat_wxyz(R)


# ---------------------------------------------------------------------------
# Multi-Stage Closed-Loop Jacobian/Impedance Expert State Machine
# ---------------------------------------------------------------------------

class PegInsertionStage(str, Enum):
    APPROACH_PEG = "APPROACH_PEG"
    DESCEND_GRASP = "DESCEND_GRASP"
    CLOSE_GRIPPER = "CLOSE_GRIPPER"
    LIFT_AND_ALIGN = "LIFT_AND_ALIGN"
    GUARDED_CONTACT = "GUARDED_CONTACT"
    COMPLIANT_INSERTION = "COMPLIANT_INSERTION"
    HOLD_INSERTED = "HOLD_INSERTED"


@dataclass
class PegExpertConfig:
    approach_height_m: float = 0.095
    lift_height_m: float = 0.075
    pre_insert_standoff_m: float = 0.030     # Strictly in front of box front face (-hx - 0.030)!
    contact_standoff_m: float = 0.004        # Just outside box front face (-hx - 0.004)
    insert_past_center_m: float = 0.045      # Advance smoothly past hole center to +0.045 m
    insert_step_m: float = 0.006             # Smooth insertion advance per tick
    pos_tol_approach_m: float = 0.015
    pos_tol_grasp_m: float = 0.010
    pos_tol_align_m: float = 0.010
    rot_tol_align_rad: float = 0.12
    close_ticks: int = 8
    max_dq_free_rad: float = 0.13
    max_dq_contact_rad: float = 0.065
    damping: float = 0.08
    dither_amp_m: float = 0.0025
    dither_force_thresh_n: float = 5.0


def compute_peg_tail_grasp_offset(hx: float) -> float:
    """Tail grasp offset behind peg center so Panda fingers clear the box face during insertion."""
    hx_f = max(float(hx), 1e-4)
    return float(min(0.78 * hx_f, max(0.05, 0.55 * hx_f)))


def compute_peg_insertion_waypoints(
    hole_pos: np.ndarray,
    insert_dir: np.ndarray,
    hx: float,
    *,
    pre_standoff_m: float = 0.030,
    contact_standoff_m: float = 0.004,
    past_center_m: float = 0.045,
) -> Dict[str, np.ndarray]:
    """Compute collision-free PegInsertionSide-v1 waypoints relative to real box front face `-hx`."""
    hp = np.asarray(hole_pos, dtype=np.float64).reshape(3)
    d = np.asarray(insert_dir, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    d = d / dn if dn > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    hx_f = float(hx)
    hole_entrance = hp - hx_f * d
    pre_head = hole_entrance - float(pre_standoff_m) * d
    contact_head = hole_entrance - float(contact_standoff_m) * d
    insert_end_head = hp + float(past_center_m) * d
    return {
        "hole_entrance": hole_entrance,
        "pre_head": pre_head,
        "contact_head": contact_head,
        "insert_end_head": insert_end_head,
    }


def local_link_jacobian_to_world_tcp(
    J_local_6xn: np.ndarray,
    tcp_quat_wxyz: np.ndarray,
) -> np.ndarray:
    """Convert SAPIEN Pinocchio `local=True` body TCP Jacobian into world-frame geometric TCP Jacobian.

    Rotating both linear (`0:3`) and angular (`3:6`) rows by `R_tcp` yields the exact world-frame
    velocity `[v_tcp_world; w_tcp_world] = J_world @ dq` (avoiding the base-origin offset error of
    `local=False` spatial Jacobians!).
    """
    J_loc = np.asarray(J_local_6xn, dtype=np.float64)
    if J_loc.ndim != 2 or J_loc.shape[0] != 6:
        raise ValueError(f"Expected 6xN local Jacobian, got shape {J_loc.shape}")
    R_tcp = quat_wxyz_to_rotmat(tcp_quat_wxyz)
    J_world = np.zeros_like(J_loc)
    J_world[:3, :] = R_tcp @ J_loc[:3, :]
    J_world[3:6, :] = R_tcp @ J_loc[3:6, :]
    return J_world


@dataclass
class PegSceneSnapshot:
    """Geometric state used strictly by the train-only expert (seed < 8000)."""

    qpos_7: np.ndarray
    tcp_pos: np.ndarray
    tcp_quat_wxyz: np.ndarray
    jacobian_6x7: np.ndarray
    peg_pos: np.ndarray
    peg_quat_wxyz: np.ndarray
    peg_half_sizes: np.ndarray
    peg_head_pos: np.ndarray
    hole_pos: np.ndarray
    hole_quat_wxyz: np.ndarray
    wrench_6d: np.ndarray
    act_low: np.ndarray
    act_high: np.ndarray
    is_grasped: bool = False
    is_success: bool = False


class JacobianImpedancePegExpert:
    """Crash-free multi-stage DLS Jacobian + impedance expert for `PegInsertionSide-v1` (train-only!)."""

    def __init__(self, cfg: Optional[PegExpertConfig] = None) -> None:
        self.cfg = cfg or PegExpertConfig()
        self.stage = PegInsertionStage.APPROACH_PEG
        self._close_counter = 0
        self._stage_ticks = 0
        self._step_counter = 0
        self._grasp_rel_p: Optional[np.ndarray] = None
        self._grasp_rel_q: Optional[np.ndarray] = None
        self._locked_insert_dir: Optional[np.ndarray] = None
        self._grasp_rel_refined_after_lift: bool = False
        self._insert_s_from_hole: float = 0.0
        self.stage_history: List[str] = [self.stage.value]

    def reset(self) -> None:
        self.stage = PegInsertionStage.APPROACH_PEG
        self._close_counter = 0
        self._stage_ticks = 0
        self._step_counter = 0
        self._grasp_rel_p = None
        self._grasp_rel_q = None
        self._locked_insert_dir = None
        self._grasp_rel_refined_after_lift = False
        self._insert_s_from_hole = 0.0
        self.stage_history = [self.stage.value]

    def _set_stage(self, new_stage: PegInsertionStage) -> None:
        if new_stage != self.stage:
            self.stage = new_stage
            self._stage_ticks = 0
            self.stage_history.append(new_stage.value)

    def _update_grasp_rel(self, snap: PegSceneSnapshot) -> None:
        """Capture/refine live rigid `peg_pose^{-1} * tcp_pose` transform."""
        p_peg_inv, q_peg_inv = invert_pose(snap.peg_pos, snap.peg_quat_wxyz)
        self._grasp_rel_p, self._grasp_rel_q = compose_pose(
            p_peg_inv, q_peg_inv, snap.tcp_pos, snap.tcp_quat_wxyz
        )

    def _compute_peg_axes(self, snap: PegSceneSnapshot) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(head_dir, locked_insert_dir, peg_grasp_pos)` with sign-locked insertion axis."""
        R_peg = quat_wxyz_to_rotmat(snap.peg_quat_wxyz)
        head_vec = snap.peg_head_pos - snap.peg_pos
        hn = float(np.linalg.norm(head_vec))
        head_dir = head_vec / hn if hn > 1e-6 else R_peg[:, 0]

        # Lock `insert_dir = R_hole[:, 0]` once at APPROACH_PEG (never flip sign mid-insertion!)
        if self._locked_insert_dir is None:
            R_hole = quat_wxyz_to_rotmat(snap.hole_quat_wxyz)
            hole_x = R_hole[:, 0]
            hole_x = hole_x / max(float(np.linalg.norm(hole_x)), 1e-9)
            if float(np.dot(hole_x, snap.hole_pos - snap.peg_pos)) < 0.0:
                hole_x = -hole_x
            self._locked_insert_dir = hole_x.copy()
        insert_dir = self._locked_insert_dir

        hx = float(snap.peg_half_sizes[0])
        tail_off = compute_peg_tail_grasp_offset(hx)
        grasp_pos = snap.peg_pos - tail_off * head_dir
        return head_dir, insert_dir, grasp_pos

    def _desired_tcp_for_peg_head(
        self,
        desired_head_pos: np.ndarray,
        insert_dir: np.ndarray,
        snap: PegSceneSnapshot,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map desired peg-head world position & insertion axis -> desired TCP pose."""
        hx = float(snap.peg_half_sizes[0])
        # Build target peg frame whose +X aligns with `insert_dir` and +Z is upright
        x_ax = insert_dir / max(float(np.linalg.norm(insert_dir)), 1e-9)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        y_ax = np.cross(up, x_ax)
        yn = float(np.linalg.norm(y_ax))
        if yn < 1e-6:
            y_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            y_ax /= yn
        z_ax = np.cross(x_ax, y_ax)
        R_peg_des = np.column_stack([x_ax, y_ax, z_ax])
        q_peg_des = rotmat_to_quat_wxyz(R_peg_des)
        p_peg_des = desired_head_pos - hx * x_ax

        if self._grasp_rel_p is not None and self._grasp_rel_q is not None:
            return compose_pose(p_peg_des, q_peg_des, self._grasp_rel_p, self._grasp_rel_q)

        # Fallback if grasp offset wasn't captured
        tcp_des_p = p_peg_des - compute_peg_tail_grasp_offset(hx) * x_ax
        tcp_des_q = build_topdown_aligned_tcp_quat(x_ax)
        return tcp_des_p, tcp_des_q

    def compute_action(self, snap: PegSceneSnapshot) -> np.ndarray:
        """Compute 8D `pd_joint_pos` target `[q1..q7, gripper]` for current step."""
        self._step_counter += 1
        self._stage_ticks += 1

        head_dir, insert_dir, grasp_pos = self._compute_peg_axes(snap)
        grasp_quat = build_topdown_aligned_tcp_quat(head_dir)
        hx = float(snap.peg_half_sizes[0])
        wpts = compute_peg_insertion_waypoints(
            snap.hole_pos,
            insert_dir,
            hx,
            pre_standoff_m=self.cfg.pre_insert_standoff_m,
            contact_standoff_m=self.cfg.contact_standoff_m,
            past_center_m=self.cfg.insert_past_center_m,
        )
        pre_head = wpts["pre_head"]
        contact_head = wpts["contact_head"]

        grip_open = float(snap.act_high[7]) if snap.act_high.shape[0] >= 8 else GRIPPER_OPEN_14A
        grip_closed = float(snap.act_low[7]) if snap.act_low.shape[0] >= 8 else GRIPPER_CLOSED_14A
        grip_cmd = grip_open
        max_dq = self.cfg.max_dq_free_rad
        target_p = snap.tcp_pos.copy()
        target_q = snap.tcp_quat_wxyz.copy()

        if snap.is_success:
            self._set_stage(PegInsertionStage.HOLD_INSERTED)

        if self.stage == PegInsertionStage.APPROACH_PEG:
            target_p = grasp_pos + np.array([0.0, 0.0, self.cfg.approach_height_m], dtype=np.float64)
            target_q = grasp_quat
            grip_cmd = grip_open
            pos_err = float(np.linalg.norm(target_p - snap.tcp_pos))
            if pos_err < self.cfg.pos_tol_approach_m or self._stage_ticks >= 32:
                self._set_stage(PegInsertionStage.DESCEND_GRASP)

        elif self.stage == PegInsertionStage.DESCEND_GRASP:
            # Exact peg centerline (z_offset = 0.000) for clean solid grasp
            target_p = grasp_pos.copy()
            target_q = grasp_quat
            grip_cmd = grip_open
            pos_err = float(np.linalg.norm(target_p - snap.tcp_pos))
            if pos_err < self.cfg.pos_tol_grasp_m or self._stage_ticks >= 28:
                self._close_counter = 0
                self._set_stage(PegInsertionStage.CLOSE_GRIPPER)

        elif self.stage == PegInsertionStage.CLOSE_GRIPPER:
            target_p = grasp_pos.copy()
            target_q = grasp_quat
            grip_cmd = grip_closed
            self._close_counter += 1
            if self._close_counter >= self.cfg.close_ticks or (snap.is_grasped and self._close_counter >= 4):
                self._update_grasp_rel(snap)
                self._grasp_rel_refined_after_lift = False
                self._set_stage(PegInsertionStage.LIFT_AND_ALIGN)

        elif self.stage == PegInsertionStage.LIFT_AND_ALIGN:
            grip_cmd = grip_closed
            if self._stage_ticks < 10:
                # First lift clear of table before slewing toward hole front face (-hx - 0.030)
                lift_head = snap.peg_head_pos.copy()
                lift_head[2] = max(float(pre_head[2]), float(snap.peg_pos[2] + self.cfg.lift_height_m))
                target_p, target_q = self._desired_tcp_for_peg_head(lift_head, insert_dir, snap)
            else:
                if not self._grasp_rel_refined_after_lift:
                    # Refine rigid peg->TCP transform once peg is freely suspended after lift
                    self._update_grasp_rel(snap)
                    self._grasp_rel_refined_after_lift = True
                target_p, target_q = self._desired_tcp_for_peg_head(pre_head, insert_dir, snap)
                p_err = float(np.linalg.norm(target_p - snap.tcp_pos))
                r_err = float(np.linalg.norm(orientation_error_rotvec(snap.tcp_quat_wxyz, target_q)))
                if (p_err < self.cfg.pos_tol_align_m and r_err < self.cfg.rot_tol_align_rad) or self._stage_ticks >= 48:
                    # Refine grasp transform cleanly on GUARDED_CONTACT entry
                    self._update_grasp_rel(snap)
                    self._set_stage(PegInsertionStage.GUARDED_CONTACT)

        elif self.stage == PegInsertionStage.GUARDED_CONTACT:
            grip_cmd = grip_closed
            max_dq = self.cfg.max_dq_contact_rad
            compliance = compute_impedance_compliance_offset(
                snap.wrench_6d, insertion_axis_world=insert_dir
            )
            target_p, target_q = self._desired_tcp_for_peg_head(contact_head + compliance, insert_dir, snap)
            head_err = float(np.linalg.norm(contact_head - snap.peg_head_pos))
            if head_err < 0.012 or self._stage_ticks >= 24:
                # Start compliant insertion smoothly from contact_head = hole_pos - (hx + contact_standoff_m) * insert_dir
                self._insert_s_from_hole = -(hx + float(self.cfg.contact_standoff_m))
                self._set_stage(PegInsertionStage.COMPLIANT_INSERTION)

        elif self.stage == PegInsertionStage.COMPLIANT_INSERTION:
            grip_cmd = grip_closed
            max_dq = self.cfg.max_dq_contact_rad
            target_s = float(self.cfg.insert_past_center_m)
            # Ramp insertion smoothly from box front entrance (-hx - 0.004) past hole center to +0.045 m
            f_axial = -float(np.dot(snap.wrench_6d[:3], insert_dir))
            if f_axial < 18.0:
                self._insert_s_from_hole = min(target_s, self._insert_s_from_hole + float(self.cfg.insert_step_m))
            compliance = compute_impedance_compliance_offset(
                snap.wrench_6d, insertion_axis_world=insert_dir
            )
            # Gentle micro-spiral dither if lateral jamming force appears
            dither = np.zeros(3, dtype=np.float64)
            if float(np.linalg.norm(snap.wrench_6d[:3])) > self.cfg.dither_force_thresh_n:
                up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                lat1 = np.cross(up, insert_dir)
                lat1 /= max(float(np.linalg.norm(lat1)), 1e-9)
                lat2 = np.cross(insert_dir, lat1)
                phi = 0.8 * float(self._step_counter)
                dither = self.cfg.dither_amp_m * (math.cos(phi) * lat1 + math.sin(phi) * lat2)

            desired_head = snap.hole_pos + insert_dir * self._insert_s_from_hole + compliance + dither
            target_p, target_q = self._desired_tcp_for_peg_head(desired_head, insert_dir, snap)
            if self._insert_s_from_hole >= target_s - 1e-4 and self._stage_ticks >= 24:
                self._set_stage(PegInsertionStage.HOLD_INSERTED)

        else:  # HOLD_INSERTED
            grip_cmd = grip_closed
            max_dq = 0.02
            target_p = snap.tcp_pos.copy()
            target_q = snap.tcp_quat_wxyz.copy()

        pos_err_vec = target_p - snap.tcp_pos
        rot_err_vec = orientation_error_rotvec(snap.tcp_quat_wxyz, target_q)
        dq = damped_least_squares_ik_step(
            snap.jacobian_6x7,
            pos_err_vec,
            rot_err_vec,
            damping=self.cfg.damping,
            max_dq_rad=max_dq,
        )
        q_target = np.clip(
            snap.qpos_7.astype(np.float32) + dq,
            snap.act_low[:7].astype(np.float32),
            snap.act_high[:7].astype(np.float32),
        )
        act = np.concatenate([q_target, np.array([grip_cmd], dtype=np.float32)], axis=0)
        return np.clip(act, snap.act_low.astype(np.float32), snap.act_high.astype(np.float32)).astype(np.float32)


# ---------------------------------------------------------------------------
# Pure-CPU Kinematic Mock Environment for Deterministic Mac Unit Testing
# ---------------------------------------------------------------------------

class PureCPUMockPegEnv:
    """Pure-NumPy kinematic + spring-contact mock of `PegInsertionSide-v1` (Mac CPU unit tests)."""

    def __init__(self) -> None:
        self.act_low = np.array([-2.89, -1.76, -2.89, -3.07, -2.89, -0.01, -2.89, -1.0], dtype=np.float32)
        self.act_high = np.array([2.89, 1.76, 2.89, -0.06, 2.89, 3.75, 2.89, 1.0], dtype=np.float32)
        self.qpos = np.zeros(9, dtype=np.float64)
        self.qvel = np.zeros(9, dtype=np.float64)
        self.tcp_pos = np.array([-0.15, 0.0, 0.25], dtype=np.float64)
        self.tcp_quat = build_topdown_aligned_tcp_quat(np.array([1.0, 0.0, 0.0]))
        self.peg_pos = np.array([-0.10, 0.02, 0.025], dtype=np.float64)
        self.peg_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.peg_half_sizes = np.array([0.085, 0.020, 0.020], dtype=np.float64)
        self.hole_pos = np.array([0.14, 0.01, 0.09], dtype=np.float64)
        self.hole_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.wrench_6d = np.zeros(6, dtype=np.float32)
        self.is_grasped = False
        self.is_success = False
        self._grasp_offset = np.zeros(3, dtype=np.float64)
        self._step_i = 0

        # Well-conditioned 6x7 full-rank mock Jacobian mapping joint deltas -> Cartesian twist
        self._J = np.array(
            [
                [0.25, 0.05, 0.00, -0.15, 0.00, 0.04, 0.00],
                [0.00, 0.25, 0.08, 0.00, 0.05, 0.00, 0.02],
                [0.00, 0.00, 0.22, 0.18, 0.00, -0.05, 0.00],
                [0.00, 0.00, 0.05, 0.00, 0.70, 0.00, 0.10],
                [0.00, 0.05, 0.00, 0.10, 0.00, 0.75, 0.00],
                [0.45, 0.00, 0.10, 0.00, 0.00, 0.00, 0.70],
            ],
            dtype=np.float64,
        )

    def reset(self, seed: int = 4000) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        self.qpos = np.array([0.0, -0.3, 0.0, -1.8, 0.0, 1.5, 0.0, 0.04, 0.04], dtype=np.float64)
        self.qvel = np.zeros(9, dtype=np.float64)
        self.peg_pos = np.array(
            [-0.12 + rng.uniform(-0.02, 0.02), rng.uniform(-0.04, 0.04), 0.025],
            dtype=np.float64,
        )
        yaw = float(rng.uniform(-0.18, 0.18))
        self.peg_quat = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)
        self.hole_pos = np.array(
            [0.14 + rng.uniform(-0.02, 0.02), rng.uniform(-0.03, 0.03), 0.09 + rng.uniform(-0.01, 0.01)],
            dtype=np.float64,
        )
        self.hole_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.tcp_pos = np.array([-0.14, 0.0, 0.22], dtype=np.float64)
        self.tcp_quat = build_topdown_aligned_tcp_quat(np.array([1.0, 0.0, 0.0]))
        self.wrench_6d = np.zeros(6, dtype=np.float32)
        self.is_grasped = False
        self.is_success = False
        self._step_i = 0
        return self._make_obs(), {"success": False, "is_grasped": False}

    def _peg_head_pos(self) -> np.ndarray:
        R = quat_wxyz_to_rotmat(self.peg_quat)
        return self.peg_pos + R @ np.array([self.peg_half_sizes[0], 0.0, 0.0], dtype=np.float64)

    def _make_obs(self) -> Dict[str, Any]:
        rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
        return {
            "sensor_data": {"base_camera": {"rgb": rgb[None, ...]}},
            "agent": {"qpos": self.qpos[None, :].astype(np.float32), "qvel": self.qvel[None, :].astype(np.float32)},
        }

    def get_snapshot(self) -> PegSceneSnapshot:
        return PegSceneSnapshot(
            qpos_7=self.qpos[:7].copy(),
            tcp_pos=self.tcp_pos.copy(),
            tcp_quat_wxyz=self.tcp_quat.copy(),
            jacobian_6x7=self._J.copy(),
            peg_pos=self.peg_pos.copy(),
            peg_quat_wxyz=self.peg_quat.copy(),
            peg_half_sizes=self.peg_half_sizes.copy(),
            peg_head_pos=self._peg_head_pos(),
            hole_pos=self.hole_pos.copy(),
            hole_quat_wxyz=self.hole_quat.copy(),
            wrench_6d=self.wrench_6d.copy(),
            act_low=self.act_low.copy(),
            act_high=self.act_high.copy(),
            is_grasped=self.is_grasped,
            is_success=self.is_success,
        )

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        self._step_i += 1
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(8), self.act_low, self.act_high)
        dq = act[:7] - self.qpos[:7]
        self.qvel[:7] = dq / 0.05
        self.qpos[:7] = act[:7]
        twist = self._J @ dq
        self.tcp_pos = self.tcp_pos + twist[:3]
        rot_v = twist[3:6]
        ang = float(np.linalg.norm(rot_v))
        if ang > 1e-9:
            ax = rot_v / ang
            dq_rot = np.array([math.cos(ang / 2.0), *(math.sin(ang / 2.0) * ax)], dtype=np.float64)
            self.tcp_quat = quat_wxyz_mul(dq_rot, self.tcp_quat)

        grip = float(act[7])
        R_peg = quat_wxyz_to_rotmat(self.peg_quat)
        tail_off = compute_peg_tail_grasp_offset(float(self.peg_half_sizes[0]))
        grasp_pt = self.peg_pos - tail_off * R_peg[:, 0]
        if not self.is_grasped:
            if grip < -0.2 and float(np.linalg.norm(self.tcp_pos - grasp_pt)) < 0.03:
                self.is_grasped = True
                self._grasp_offset = self.peg_pos - self.tcp_pos
        else:
            if grip > 0.3:
                self.is_grasped = False
            else:
                self.peg_pos = self.tcp_pos + self._grasp_offset
                # Peg follows TCP yaw smoothly
                R_tcp = quat_wxyz_to_rotmat(self.tcp_quat)
                x_dir = R_tcp[:, 0].copy()
                x_dir[2] = 0.0
                xn = float(np.linalg.norm(x_dir))
                if xn > 1e-6:
                    x_dir /= xn
                    yaw = math.atan2(float(x_dir[1]), float(x_dir[0]))
                    self.peg_quat = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)

        # Contact spring wrench modeling REAL box front face at `dx_hole = -hx`!
        head = self._peg_head_pos()
        hx = float(self.peg_half_sizes[0])
        dx_hole = float(head[0] - self.hole_pos[0])
        lat_err = head[1:3] - self.hole_pos[1:3]
        lat_dist = float(np.linalg.norm(lat_err))
        f_vec = np.zeros(3, dtype=np.float64)
        if dx_hole > -hx and lat_dist > 0.004:
            # Lateral wall contact force pushing back toward hole center
            f_vec[1:3] = -600.0 * lat_err
            if lat_dist > 0.015:
                f_vec[0] = -14.0
        self.wrench_6d = np.array([f_vec[0], f_vec[1], f_vec[2], 0.0, 0.0, 0.0], dtype=np.float32)

        if dx_hole >= 0.035 and lat_dist < 0.022 and self.is_grasped:
            self.is_success = True

        trunc = self._step_i >= 220
        return self._make_obs(), float(self.is_success), self.is_success, trunc, {
            "success": self.is_success,
            "is_grasped": self.is_grasped,
        }


# ---------------------------------------------------------------------------
# Real SAPIEN Snapshot Extraction & ActionRecorderWrapper
# ---------------------------------------------------------------------------

def _to_np_1d(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return arr.reshape(-1)


def _extract_sapien_pq(pose_obj: Any) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(pose_obj, "p") and hasattr(pose_obj, "q"):
        p = _to_np_1d(pose_obj.p)[:3]
        q = quat_wxyz_normalize(_to_np_1d(pose_obj.q)[:4])
        return p, q
    if hasattr(pose_obj, "sp"):
        sp = pose_obj.sp[0] if isinstance(pose_obj.sp, (list, tuple)) else pose_obj.sp
        return np.asarray(sp.p, dtype=np.float64).reshape(3), quat_wxyz_normalize(np.asarray(sp.q, dtype=np.float64))
    raw = _to_np_1d(getattr(pose_obj, "raw_pose", np.array([0, 0, 0, 1, 0, 0, 0])))
    return raw[:3], quat_wxyz_normalize(raw[3:7])


def extract_sapien_peg_snapshot(
    env: Any,
    pmodel: Any,
    tcp_idx: int,
    *,
    wrench_6d: np.ndarray,
    is_grasped: bool = False,
    is_success: bool = False,
) -> PegSceneSnapshot:
    """Build `PegSceneSnapshot` directly from SAPIEN `PinocchioModel` Jacobian (ZERO mplib/toppra!)."""
    uw = getattr(env, "unwrapped", env)
    robot = uw.agent.robot
    q_full = _to_np_1d(robot.get_qpos())
    qpos_7 = q_full[:7]

    # P0-1 fix: Native SAPIEN Pinocchio `local=True` body Jacobian rotated by `R_tcp` -> world TCP Jacobian!
    tcp_p, tcp_q = _extract_sapien_pq(uw.agent.tcp.pose)
    if hasattr(pmodel, "compute_forward_kinematics"):
        pmodel.compute_forward_kinematics(q_full.astype(np.float64))
    pmodel.compute_full_jacobian(q_full.astype(np.float64))
    J_local = np.asarray(pmodel.get_link_jacobian(int(tcp_idx), local=True), dtype=np.float64)[:6, :7]
    J_world = local_link_jacobian_to_world_tcp(J_local, tcp_q)

    peg_p, peg_q = _extract_sapien_pq(uw.peg.pose)
    if hasattr(uw, "peg_half_sizes"):
        peg_hs = _to_np_1d(uw.peg_half_sizes)[:3]
    else:
        peg_hs = np.array([0.09, 0.02, 0.02], dtype=np.float64)

    if hasattr(uw, "peg_head_pose"):
        head_p, _ = _extract_sapien_pq(uw.peg_head_pose)
    else:
        head_p = peg_p + quat_wxyz_to_rotmat(peg_q) @ np.array([peg_hs[0], 0.0, 0.0], dtype=np.float64)

    if hasattr(uw, "box_hole_pose"):
        hole_p, hole_q = _extract_sapien_pq(uw.box_hole_pose)
    else:
        hole_p, hole_q = _extract_sapien_pq(uw.box.pose)

    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    return PegSceneSnapshot(
        qpos_7=qpos_7,
        tcp_pos=tcp_p,
        tcp_quat_wxyz=tcp_q,
        jacobian_6x7=J_world,
        peg_pos=peg_p,
        peg_quat_wxyz=peg_q,
        peg_half_sizes=peg_hs,
        peg_head_pos=head_p,
        hole_pos=hole_p,
        hole_quat_wxyz=hole_q,
        wrench_6d=np.asarray(wrench_6d, dtype=np.float32).reshape(6),
        act_low=act_low,
        act_high=act_high,
        is_grasped=bool(is_grasped),
        is_success=bool(is_success),
    )


def verify_sapien_tcp_jacobian_fd(
    env: Any,
    pmodel: Any,
    tcp_idx: int,
    *,
    eps: float = 1e-4,
) -> Dict[str, Any]:
    """One-time finite-difference FK sanity check confirming `local=True` -> `R_tcp` world TCP Jacobian."""
    uw = getattr(env, "unwrapped", env)
    robot = uw.agent.robot
    q_full = _to_np_1d(robot.get_qpos()).astype(np.float64)
    _, q_base = _extract_sapien_pq(robot.pose)
    R_base = quat_wxyz_to_rotmat(q_base)
    tcp_p, tcp_q = _extract_sapien_pq(uw.agent.tcp.pose)

    pmodel.compute_forward_kinematics(q_full)
    pmodel.compute_full_jacobian(q_full)
    J_local = np.asarray(pmodel.get_link_jacobian(int(tcp_idx), local=True), dtype=np.float64)[:6, :7]
    J_world = local_link_jacobian_to_world_tcp(J_local, tcp_q)

    # Compare linear Jacobian columns via central finite differences on Pinocchio link pose
    J_fd = np.zeros((3, 7), dtype=np.float64)
    for j in range(7):
        qp = q_full.copy()
        qm = q_full.copy()
        qp[j] += eps
        qm[j] -= eps
        pmodel.compute_forward_kinematics(qp)
        pp_base = np.asarray(pmodel.get_link_pose(int(tcp_idx)).p, dtype=np.float64).reshape(3)
        pmodel.compute_forward_kinematics(qm)
        pm_base = np.asarray(pmodel.get_link_pose(int(tcp_idx)).p, dtype=np.float64).reshape(3)
        J_fd[:, j] = R_base @ ((pp_base - pm_base) / (2.0 * eps))
    pmodel.compute_forward_kinematics(q_full)
    max_err = float(np.max(np.abs(J_world[:3, :] - J_fd)))
    return {"max_linear_fd_err": round(max_err, 6), "fd_ok": bool(max_err < 1e-2)}


def _apply_peg_physics_dr(env: Any, seed: int) -> Dict[str, Any]:
    """Deterministic mass ±15% & friction [0.4, 1.0] domain randomization on PegInsertionSide-v1."""
    rng = np.random.default_rng(int(seed) * 17 + 141)
    mass_scale = float(rng.uniform(0.85, 1.15))
    friction = float(rng.uniform(0.40, 1.00))
    uw = getattr(env, "unwrapped", env)
    peg = getattr(uw, "peg", None)
    mass_applied = False
    friction_applied = False
    if peg is not None and hasattr(peg, "set_mass") and hasattr(peg, "get_mass"):
        try:
            cur_m = float(_to_np_1d(peg.get_mass())[0])
            if cur_m > 0.0:
                peg.set_mass(cur_m * mass_scale)
                mass_applied = True
        except Exception:
            pass
    if peg is not None:
        # Apply sampled friction to peg collision shapes' physical_material when exposed by SAPIEN
        try:
            shapes = []
            if hasattr(peg, "get_collision_shapes"):
                shapes = list(peg.get_collision_shapes())
            elif hasattr(peg, "_objs"):
                for obj in peg._objs:
                    if hasattr(obj, "get_collision_shapes"):
                        shapes.extend(list(obj.get_collision_shapes()))
                    elif hasattr(obj, "components"):
                        for comp in obj.components:
                            if hasattr(comp, "collision_shapes"):
                                shapes.extend(list(comp.collision_shapes))
            for sh in shapes:
                pm = getattr(sh, "physical_material", None)
                if pm is None and hasattr(sh, "get_physical_material"):
                    pm = sh.get_physical_material()
                if pm is not None and hasattr(pm, "set_static_friction"):
                    pm.set_static_friction(friction)
                    if hasattr(pm, "set_dynamic_friction"):
                        pm.set_dynamic_friction(friction)
                    friction_applied = True
        except Exception:
            pass
    return {
        "mass_scale": round(mass_scale, 4),
        "friction": round(friction, 4),
        "mass_applied": mass_applied,
        "friction_applied": friction_applied,
    }


def _extract_bool_flag(info: Dict[str, Any], key: str) -> bool:
    val = info.get(key, False)
    if hasattr(val, "any"):
        return bool(val.any())
    return bool(np.any(val))


def train_and_eval_peg_insertion_paired_14a(
    *,
    backbone: Any,
    device: Any,
    n_train_demos: int = 32,
    n_epochs: int = 45,
    n_blind: int = 24,
    max_expert_steps: int = 220,
    max_eval_steps: int = 160,
    render_backend: str = "gpu",
) -> Dict[str, Any]:
    """Phase 14A P1-1 paired `Vision-Only` vs `Noisy-7D-F/T` benchmark on `PegInsertionSide-v1`.

    - Collects real `pd_joint_pos` + 6-DoF wrist wrench demonstrations using our crash-free
      `JacobianImpedancePegExpert` strictly on `PEG_TRAIN_SEEDS_14A` (`seed < 8000`).
    - Evaluates paired `vision_only` vs `noisy_7d_ft` policies strictly on `PEG_BLIND_SEEDS_14A`
      (`seed >= 8000`) with `assert_non_privileged_obs` enforced on every step.
    """
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    train_pool = PEG_TRAIN_SEEDS_14A[: max(n_train_demos * 2, 64)]
    blind_seeds = PEG_BLIND_SEEDS_14A[: int(n_blind)]
    assert_peg_seed_isolation(train_pool, blind_seeds, val_seeds=PEG_VAL_SEEDS_14A)

    base_env = gym.make(
        "PegInsertionSide-v1",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend=render_backend,
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 20,
    )

    class PegActionRecorderWrapper(gym.Wrapper):
        """`ActionRecorderWrapper`-compatible recorder capturing `(obs, action, w6)` per step."""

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
            self.last_success = bool(self.last_success or _extract_bool_flag(info, "success"))
            return obs, rew, term, trunc, info

    env = PegActionRecorderWrapper(base_env)
    env.reset(seed=int(train_pool[0]))
    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    link_names = [str(l.name) for l in robot.get_links()]
    tcp_idx = link_names.index(str(uw.agent.tcp.name))
    jacobian_fd_check = verify_sapien_tcp_jacobian_fd(env.env, pmodel, tcp_idx)
    print(f"[p14a_peg] Jacobian FD sanity check: {jacobian_fd_check}", flush=True)
    dr_probe = _apply_peg_physics_dr(env.env, int(train_pool[0]))

    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    act_span = np.maximum(act_high - act_low, 1e-4)

    def _norm_action(a: np.ndarray) -> np.ndarray:
        return np.clip(2.0 * (a - act_low) / act_span - 1.0, -1.0, 1.0).astype(np.float32)

    def _denorm_action(a_n: np.ndarray) -> np.ndarray:
        return np.clip(act_low + 0.5 * (np.clip(a_n, -1.0, 1.0) + 1.0) * act_span, act_low, act_high).astype(np.float32)

    def _encode_non_privileged_obs(
        obs: Any,
        ft: NoisyWristFTSensor,
        *,
        w6_override: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        sd = obs["sensor_data"]
        cam = sd.get("base_camera") or next(iter(sd.values()))
        b_raw = cam["rgb"]
        if isinstance(b_raw, torch.Tensor):
            b_rgb = b_raw[0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        else:
            b_rgb = np.asarray(b_raw)[0, ..., :3].astype(np.uint8)
        agent = obs["agent"]
        qp = agent["qpos"]
        qv = agent["qvel"]
        qpos = (qp[0].detach().cpu().numpy() if isinstance(qp, torch.Tensor) else np.asarray(qp)[0]).reshape(-1)[:9].astype(np.float32)
        qvel = (qv[0].detach().cpu().numpy() if isinstance(qv, torch.Tensor) else np.asarray(qv)[0]).reshape(-1)[:9].astype(np.float32)
        proprio = np.concatenate([qpos, qvel], axis=0).astype(np.float32)

        true_w6 = (
            np.asarray(w6_override, dtype=np.float32)
            if w6_override is not None
            else np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
        )
        noisy_w6 = ft.measure(true_w6)
        w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
        f_norm = float(np.linalg.norm(noisy_w6[:3]))

        obs_pkg = {
            "base_rgb": b_rgb,
            "wrist_rgb": b_rgb,
            "proprio": proprio,
            "wrench_7d_noisy": w7,
            "instruction": "Insert the peg into the side hole.",
            "nominal_camera_meta": {"fovy_deg": 60.0},
        }
        assert_non_privileged_obs(obs_pkg)

        with torch.no_grad():
            bt = torch.from_numpy(b_rgb).to(device).unsqueeze(0)
            vis_tok = backbone.extract_tokens(bt)[:, 0, :].float().squeeze(0).cpu().numpy()
        vis_prop = np.concatenate([vis_tok, proprio], axis=0).astype(np.float32)
        return vis_prop, w7, f_norm

    # Stage 1: Collect crash-free train-only demonstrations (`seed < 8000`)
    expert = JacobianImpedancePegExpert()
    xs_vp: List[np.ndarray] = []
    xs_w: List[np.ndarray] = []
    ys_a: List[np.ndarray] = []
    demo_attempts = 0
    demo_succ = 0
    demo_peak_forces: List[float] = []
    ft = NoisyWristFTSensor(seed=4000)

    for s in train_pool:
        if demo_succ >= int(n_train_demos):
            break
        demo_attempts += 1
        obs, info = env.reset(seed=int(s))
        _apply_peg_physics_dr(env.env, int(s))
        expert.reset()
        ft.reset(seed=int(s))
        ep_pf = 0.0
        for _ in range(int(max_expert_steps)):
            w6_cur = np.asarray(extract_real_sapien_ee_wrench(env.env), dtype=np.float32)
            ep_pf = max(ep_pf, float(np.linalg.norm(w6_cur[:3])))
            grasped_flag = _extract_bool_flag(info, "is_grasped") or _extract_bool_flag(info, "is_peg_grasped")
            if (not grasped_flag) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
                try:
                    g_val = uw.agent.is_grasping(uw.peg)
                    grasped_flag = bool(g_val.any()) if hasattr(g_val, "any") else bool(np.any(g_val))
                except Exception:
                    pass
            snap = extract_sapien_peg_snapshot(
                env.env,
                pmodel,
                tcp_idx,
                wrench_6d=w6_cur,
                is_grasped=grasped_flag,
                is_success=_extract_bool_flag(info, "success"),
            )
            act = expert.compute_action(snap)
            obs, _, term, trunc, info = env.step(act)
            if _extract_bool_flag(info, "success"):
                break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
            ):
                break
        demo_peak_forces.append(ep_pf)
        if env.last_success and env.recorded_actions:
            demo_succ += 1
            ft.reset(seed=int(s))
            for obs_step, a_step, w6_step in zip(env.recorded_obs, env.recorded_actions, env.recorded_w6):
                vp, w7, _ = _encode_non_privileged_obs(obs_step, ft, w6_override=w6_step)
                xs_vp.append(vp)
                xs_w.append(w7)
                ys_a.append(_norm_action(a_step))
        print(
            f"[p14a_peg_demo] seed={s} succ={int(env.last_success)} stages={len(expert.stage_history)} "
            f"last={expert.stage.value} pf={ep_pf:.2f}N ({demo_succ}/{n_train_demos})",
            flush=True,
        )

    demo_sr = float(demo_succ) / float(max(1, demo_attempts))
    if demo_succ < max(4, int(0.25 * n_train_demos)) or len(xs_vp) < 40:
        env.close()
        return {
            "task": "PegInsertionSide-v1",
            "status": "HOLD_LOW_DEMO_SR",
            "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
            "uses_mplib": False,
            "uses_toppra": False,
            "demo_sr_train_only": round(demo_sr, 4),
            "demo_successes": demo_succ,
            "demo_attempts": demo_attempts,
            "n_train_transitions": len(xs_vp),
            "train_seed_max": max(train_pool),
            "blind_seed_min": min(blind_seeds),
        }

    # Stage 2: Fit paired `vision_only` vs `noisy_7d_ft` BC policies (identical seed & capacity)
    X_vp = torch.from_numpy(np.asarray(xs_vp, dtype=np.float32)).to(device)
    X_w = torch.from_numpy(np.asarray(xs_w, dtype=np.float32)).to(device)
    Y_a = torch.from_numpy(np.asarray(ys_a, dtype=np.float32)).to(device)
    act_dim = int(Y_a.shape[1])

    def _fit_arm(use_force: bool, seed_init: int) -> nn.Module:
        torch.manual_seed(seed_init)
        X = torch.cat([X_vp, X_w], dim=-1) if use_force else X_vp
        net = nn.Sequential(
            nn.Linear(int(X.shape[1]), 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, act_dim),  # Linear output in [-1, 1] -> denorm to [act_low, act_high]
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_epochs)))
        n_samp = int(X.shape[0])
        bs = min(256, n_samp)
        for _ in range(int(n_epochs)):
            perm = torch.randperm(n_samp, device=device)
            for i0 in range(0, n_samp, bs):
                idx = perm[i0 : i0 + bs]
                pred = torch.clamp(net(X[idx]), -1.0, 1.0)
                loss = torch.nn.functional.smooth_l1_loss(pred, Y_a[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        return net

    net_vis = _fit_arm(use_force=False, seed_init=1401)
    net_ft = _fit_arm(use_force=True, seed_init=1401)

    # Stage 3: Strict paired blind evaluation (`seed >= 8000`)
    results: Dict[str, Dict[str, Any]] = {}
    for arm_name, net, use_force in (("vision_only", net_vis, False), ("noisy_7d_ft", net_ft, True)):
        outcomes: List[int] = []
        peak_forces: List[float] = []
        for s in blind_seeds:
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env.env, int(s))
            ft.reset(seed=int(s))
            succ = 0
            pf = 0.0
            for _ in range(int(max_eval_steps)):
                vp, w7, f_norm = _encode_non_privileged_obs(obs, ft)
                pf = max(pf, f_norm)
                inp = np.concatenate([vp, w7], axis=0) if use_force else vp
                with torch.no_grad():
                    a_n = net(torch.from_numpy(inp).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                a_real = _denorm_action(a_n)
                obs, _, term, trunc, info = env.step(a_real)
                if _extract_bool_flag(info, "success"):
                    succ = 1
                    break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break
            outcomes.append(succ)
            peak_forces.append(round(pf, 3))
            print(f"[p14a_peg_eval] arm={arm_name} seed={s} succ={succ} peak_f={pf:.2f}N", flush=True)
        results[arm_name] = {
            "sr_wilson95": fmt_wilson_14a(outcomes),
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3) if peak_forces else 0.0,
            "peak_forces_n": peak_forces,
        }

    env.close()

    # Exact paired Wilcoxon on peak contact forces (if non-constant differences exist)
    pf_ft = np.asarray(results["noisy_7d_ft"]["peak_forces_n"], dtype=np.float64)
    pf_vis = np.asarray(results["vision_only"]["peak_forces_n"], dtype=np.float64)
    diffs = pf_ft - pf_vis
    if len(diffs) > 0 and np.any(np.abs(diffs) > 1e-9):
        try:
            w_p = float(stats.wilcoxon(pf_ft, pf_vis, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = 1.0
    else:
        w_p = 1.0

    return {
        "task": "PegInsertionSide-v1",
        "status": "OK",
        "rc": 0,
        "expert_backend": "sapien_dls_jacobian_impedance_no_mplib",
        "uses_mplib": False,
        "uses_toppra": False,
        "jacobian_fd_check": jacobian_fd_check,
        "physics_dr_applied": {
            "mass_applied": bool(dr_probe.get("mass_applied", False)),
            "friction_applied": bool(dr_probe.get("friction_applied", False)),
        },
        "control_mode": "pd_joint_pos",
        "demo_sr_train_only": round(demo_sr, 4),
        "demo_successes": demo_succ,
        "demo_attempts": demo_attempts,
        "demo_mean_peak_force_n": round(float(np.mean(demo_peak_forces)), 3) if demo_peak_forces else 0.0,
        "n_train_transitions": len(xs_vp),
        "train_seed_max": max(train_pool),
        "blind_seed_min": min(blind_seeds),
        "arms": results,
        "mcnemar_ft_vs_vis": exact_mcnemar_14a(
            results["noisy_7d_ft"]["sr_wilson95"]["outcomes"],
            results["vision_only"]["sr_wilson95"]["outcomes"],
        ),
        "wilcoxon_peak_force_ft_vs_vis": {
            "mean_diff_n": round(float(np.mean(diffs)), 3) if len(diffs) else 0.0,
            "p_value": round(w_p, 6),
        },
    }
