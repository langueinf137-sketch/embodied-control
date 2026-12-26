#!/usr/bin/env python3
"""Phase 13B Biomechanical Injury Metrics, Wilson CI & Frozen Safety Verification.

Pure new module (ZERO edits to Phase 1-12 files or `stacks/stack_b/safety_fsm.py`).
All HIC-15 integrals are computed strictly at the MuJoCo physics substep rate
(`dt_s = model.opt.timestep`, NOT downsampled 50 Hz!).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

GRAVITY_MPS2 = 9.80665
HIC15_WINDOW_S = 0.015
HIC15_CONSERVATIVE_REF = 700.0
HIC15_LIMIT_REF = 1000.0

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
FROZEN_SAFETY_FSM_GIT_BLOB = "2f099eb971676eaec2f2d4ba40bec49188194d59"


def sha256_file_13b(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def verify_safety_fsm_unchanged_13b(safety_fsm_path: Optional[Path] = None) -> str:
    """Hard immutability assertion on frozen `stacks/stack_b/safety_fsm.py` (`33cd26b`)."""
    p = safety_fsm_path or (Path(__file__).resolve().parent / "safety_fsm.py")
    if not p.is_file():
        raise FileNotFoundError(f"safety_fsm.py not found at {p}")
    got = sha256_file_13b(p)
    if got != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(
            f"Frozen safety_fsm.py modified! got={got}, expected={FROZEN_SAFETY_FSM_SHA256}"
        )
    return got


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact 95% Wilson score confidence interval returning `(low, high)` in `[0, 1]`."""
    n = int(total)
    k = int(successes)
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(k, n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    if k == 0:
        return (0.0, min(1.0, float(center + half)))
    if k == n:
        return (max(0.0, float(center - half)), 1.0)
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def format_rate_wilson_95(successes: int, total: int) -> Dict[str, Any]:
    lo, hi = wilson_ci_95(successes, total)
    rate = float(successes) / float(total) if total > 0 else 0.0
    return {
        "k": int(successes),
        "n": int(total),
        "rate": round(rate, 6),
        "pct": round(rate * 100.0, 2),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "ci95_low_pct": round(lo * 100.0, 2),
        "ci95_high_pct": round(hi * 100.0, 2),
    }


def exact_mcnemar_pvalue_13b(b_01: int, c_10: int) -> float:
    n = int(b_01) + int(c_10)
    if n <= 0:
        return 1.0
    res = stats.binomtest(min(int(b_01), int(c_10)), n=n, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def paired_wilcoxon_pvalue_13b(a: Sequence[float], b: Sequence[float]) -> float:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size == 0 or xa.size != xb.size:
        raise ValueError(f"Mismatched arrays for Wilcoxon: {xa.shape} vs {xb.shape}")
    diff = xa - xb
    if float(np.max(np.abs(diff))) <= 1e-12:
        return 1.0
    return float(stats.wilcoxon(diff, alternative="two-sided").pvalue)


def compute_hic15(
    accel_samples: np.ndarray,
    dt_s: float,
    *,
    input_in_g: bool = False,
    max_window_s: float = HIC15_WINDOW_S,
    require_high_rate: bool = True,
) -> Dict[str, Any]:
    """Compute exact standard HIC-15 from resultant head acceleration samples.

    Formula:
      HIC_15 = max_{0 < t2 - t1 <= 0.015} [ (t2 - t1) * ( (1/(t2-t1)) * int_{t1}^{t2} a(t) dt )^2.5 ]
    with a(t) in units of g = 9.80665 m/s^2.

    Uses cumulative trapezoidal integration over exact sample indices for O(N * W)
    speed without downsampling. Rejects coarse 50 Hz (`dt_s > 0.005 s`) when
    `require_high_rate=True` to guarantee physics-substep fidelity.
    """
    dt = float(dt_s)
    if dt <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    if require_high_rate and dt > 0.005:
        raise ValueError(
            f"HIC-15 requires physics-substep sampling (dt_s <= 0.005 s), got dt_s={dt:.6f} s! "
            "Do NOT downsample to 50 Hz."
        )
    arr = np.asarray(accel_samples, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        a_mag = np.linalg.norm(arr, axis=1)
    elif arr.ndim == 1:
        a_mag = np.abs(arr)
    else:
        raise ValueError(f"Expected accel_samples shape (N,) or (N,3), got {arr.shape}")
    if a_mag.size < 2:
        return {"hic15": 0.0, "peak_g": 0.0, "t1_s": 0.0, "t2_s": 0.0, "dt_s": dt, "n_samples": int(a_mag.size)}

    a_g = a_mag if input_in_g else (a_mag / GRAVITY_MPS2)
    # Cumulative trapezoidal integral: I[k] = int_{0}^{k*dt} a_g(t) dt
    cum = np.zeros(a_g.size, dtype=np.float64)
    cum[1:] = np.cumsum(0.5 * (a_g[:-1] + a_g[1:]) * dt)

    max_w_steps = max(1, int(math.floor(float(max_window_s) / dt + 1e-9)))
    max_w_steps = min(max_w_steps, a_g.size - 1)

    best_hic = 0.0
    best_i1 = 0
    best_i2 = 1
    for w in range(1, max_w_steps + 1):
        dur = w * dt
        integrals = cum[w:] - cum[:-w]
        avg_a = np.maximum(integrals / dur, 0.0)
        hics = dur * np.power(avg_a, 2.5)
        idx = int(np.argmax(hics))
        val = float(hics[idx])
        if val > best_hic:
            best_hic = val
            best_i1 = idx
            best_i2 = idx + w

    return {
        "hic15": round(best_hic, 4),
        "peak_g": round(float(np.max(a_g)), 4),
        "t1_s": round(best_i1 * dt, 6),
        "t2_s": round(best_i2 * dt, 6),
        "window_ms": round((best_i2 - best_i1) * dt * 1000.0, 3),
        "dt_s": dt,
        "n_samples": int(a_g.size),
        "below_700": bool(best_hic < HIC15_CONSERVATIVE_REF),
        "below_1000": bool(best_hic < HIC15_LIMIT_REF),
    }


def make_half_sine_accel_pulse_g(
    peak_g: float,
    pulse_duration_s: float,
    dt_s: float,
    *,
    pad_s: float = 0.010,
) -> np.ndarray:
    """Analytical half-sine pulse `a(t) = A * sin(pi * t / T)` for HIC-15 unit-test verification."""
    n_pad = max(1, int(round(pad_s / dt_s)))
    n_pulse = max(2, int(round(pulse_duration_s / dt_s)) + 1)
    t = np.linspace(0.0, pulse_duration_s, n_pulse, dtype=np.float64)
    pulse = float(peak_g) * np.sin(math.pi * t / float(pulse_duration_s))
    return np.concatenate([np.zeros(n_pad), pulse, np.zeros(n_pad)])


def analytical_half_sine_hic15(peak_g: float, pulse_duration_s: float, max_window_s: float = HIC15_WINDOW_S) -> float:
    """Exact closed-form HIC-15 for a symmetric half-sine pulse centered at `T/2`.

    For duration `w <= min(T, 0.015)` centered at `T/2`:
      avg_a(w) = (2 * A * T / (pi * w)) * sin(pi * w / (2 * T))
      HIC(w)   = w * (avg_a(w))^2.5
    We maximize `HIC(w)` on a dense grid over `(0, min(T, max_window_s)]`.
    """
    t_dur = float(pulse_duration_s)
    w_max = min(t_dur, float(max_window_s))
    ws = np.linspace(1e-6, w_max, 20000, dtype=np.float64)
    avg_a = (2.0 * float(peak_g) * t_dur / (math.pi * ws)) * np.sin(math.pi * ws / (2.0 * t_dur))
    return float(np.max(ws * np.power(np.maximum(avg_a, 0.0), 2.5)))


def extract_contact_forces_by_body_mujoco(
    model: Any,
    data: Any,
    mujoco_mod: Any,
    *,
    head_substr: str = "head",
    pelvis_substr: str = "pelvis",
) -> Dict[str, float]:
    """Extract peak resultant contact forces (N) on head & pelvis bodies via `mj_contactForce`."""
    head_f = 0.0
    pelvis_f = 0.0
    wrench = np.zeros(6, dtype=np.float64)
    for i in range(int(data.ncon)):
        con = data.contact[i]
        b1 = int(model.geom_bodyid[int(con.geom1)])
        b2 = int(model.geom_bodyid[int(con.geom2)])
        n1 = (mujoco_mod.mj_id2name(model, mujoco_mod.mjtObj.mjOBJ_BODY, b1) or "").lower()
        n2 = (mujoco_mod.mj_id2name(model, mujoco_mod.mjtObj.mjOBJ_BODY, b2) or "").lower()
        is_head = (head_substr in n1) or (head_substr in n2)
        is_pelvis = (pelvis_substr in n1) or (pelvis_substr in n2)
        if not (is_head or is_pelvis):
            continue
        mujoco_mod.mj_contactForce(model, data, i, wrench)
        f_mag = float(np.linalg.norm(wrench[:3]))
        if is_head and f_mag > head_f:
            head_f = f_mag
        if is_pelvis and f_mag > pelvis_f:
            pelvis_f = f_mag
    return {"head_contact_force_n": head_f, "pelvis_contact_force_n": pelvis_f}


def compute_head_specific_force_local(
    acc6_torso_local: np.ndarray,
    omega_torso_local: np.ndarray,
    r_head_local_m: np.ndarray,
    rot_torso_world: np.ndarray,
    *,
    gravity_world: Tuple[float, float, float] = (0.0, 0.0, -GRAVITY_MPS2),
) -> np.ndarray:
    """Exact rigid-body accelerometer specific force transferred from `torso_link` to head mount.

    Matches a physical MuJoCo `<accelerometer>` placed at `r_head_local_m` on `torso_link`:
      a_head = a_torso + alpha x r + omega x (omega x r) - R^T * g_world
    where `acc6_torso_local = [alpha_local(3), a_torso_local(3)]` from
    `mujoco.mj_objectAcceleration(model, data, mjOBJ_BODY, torso_bid, acc6, flg_local=1)`.
    """
    acc6 = np.asarray(acc6_torso_local, dtype=np.float64).reshape(6)
    alpha = acc6[0:3]
    a_origin = acc6[3:6]
    omega = np.asarray(omega_torso_local, dtype=np.float64).reshape(3)
    r = np.asarray(r_head_local_m, dtype=np.float64).reshape(3)
    R = np.asarray(rot_torso_world, dtype=np.float64).reshape(3, 3)
    g_w = np.asarray(gravity_world, dtype=np.float64).reshape(3)
    a_lin_head = a_origin + np.cross(alpha, r) + np.cross(omega, np.cross(omega, r))
    return (a_lin_head - R.T @ g_w).astype(np.float64)


def extract_hip_knee_peak_torques(
    joint_torques_policy_order: np.ndarray,
    joint_name_to_idx: Mapping[str, int],
) -> Dict[str, float]:
    """Extract peak |torque| (Nm) for hip & knee joints strictly in POLICY ORDER (`len == 29`).

    IMPORTANT (P0-4): Callers MUST pass `data.qfrc_actuator[env.qvel_ids]` or
    `data.actuator_force[env.act_ids]`, NEVER unindexed `data.qfrc_actuator` (which starts
    with 6 floating-base DoFs!).
    """
    arr = np.asarray(joint_torques_policy_order, dtype=np.float64).reshape(-1)
    n_expected = len(joint_name_to_idx)
    if arr.size != n_expected:
        raise ValueError(
            f"Expected policy-order joint torque array of length {n_expected}, got {arr.size}! "
            "Pass data.qfrc_actuator[env.qvel_ids] (NOT raw length-nv qfrc_actuator)."
        )
    hip_peak = 0.0
    knee_peak = 0.0
    for name, idx in joint_name_to_idx.items():
        if idx < 0 or idx >= arr.size:
            continue
        nl = name.lower()
        mag = abs(float(arr[idx]))
        if "hip" in nl and mag > hip_peak:
            hip_peak = mag
        if "knee" in nl and mag > knee_peak:
            knee_peak = mag
    return {"hip_peak_torque_nm": hip_peak, "knee_peak_torque_nm": knee_peak}
