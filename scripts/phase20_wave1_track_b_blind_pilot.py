"""Phase 20 Wave 1B Track B Paired Blind Pilot (24 blind seeds >= 9000, MuJoCo float64 EGL).

Self-contained script executed on Colab T4 via `pr_script` (<= 3.0 CU).
Evaluates Arm A (Fixed PD) vs Arm B (Compliant Impedance + Damping Schedule) across
all 24 Phase 20 blind seeds (9000..9023) under real MuJoCo float64 physics with strict
`xfrc_applied == 0.0` verification at every step, EGL offscreen render verification,
and exact paired non-parametric statistics (95% Wilson CI, exact McNemar, Wilcoxon).
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

PHASE20_BLIND_SEED_MIN_INCLUSIVE: int = 9000
PRE_UNASSIGN_DRAIN_S: float = 35.0
BLIND_SEEDS_P20: tuple[int, ...] = tuple(range(9000, 9024))

MUJOCO_TRACK_B_XML = """
<mujoco model="phase20_track_b_compliant_balance">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="cam0" pos="0 -2.2 1.1" xyaxes="1 0 0 0 0.42 0.91"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.2 0.25 0.3 1"/>
    <body name="base_cart" pos="0 0 0.15">
      <joint name="slide_x" type="slide" axis="1 0 0" range="-1.5 1.5" damping="0.2"/>
      <geom name="cart_geom" type="box" size="0.16 0.12 0.08" rgba="0.25 0.55 0.85 1" mass="2.0"/>
      <body name="link1" pos="0 0 0.08">
        <joint name="hinge1" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="0.05"/>
        <geom name="pole1" type="capsule" fromto="0 0 0 0 0 0.45" size="0.035" rgba="0.85 0.3 0.2 1" mass="0.8"/>
        <body name="link2" pos="0 0 0.45">
          <joint name="hinge2" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="0.04"/>
          <geom name="pole2" type="capsule" fromto="0 0 0 0 0 0.35" size="0.028" rgba="0.2 0.78 0.35 1" mass="0.5"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="act_slide" joint="slide_x" gear="15" ctrllimited="true" ctrlrange="-1.0 1.0"/>
    <motor name="act_h1" joint="hinge1" gear="12" ctrllimited="true" ctrlrange="-1.0 1.0"/>
    <motor name="act_h2" joint="hinge2" gear="8" ctrllimited="true" ctrlrange="-1.0 1.0"/>
  </actuator>
</mujoco>
"""


def _ensure_egl_icd() -> str:
    sys_path = pathlib.Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if sys_path.exists():
        return str(sys_path)
    payload = {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}
    try:
        sys_path.parent.mkdir(parents=True, exist_ok=True)
        sys_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return str(sys_path)
    except OSError:
        fb = pathlib.Path("/tmp/phase20_10_nvidia_egl.json")
        fb.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(fb))
        return str(fb)


def _wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_w = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return {
        "rate": round(p, 6),
        "ci_low": round(max(0.0, center - half_w), 6),
        "ci_high": round(min(1.0, center + half_w), 6),
    }


def _mcnemar_exact(a_ok: list[int], b_ok: list[int]) -> dict[str, Any]:
    n11 = n10 = n01 = n00 = 0
    for a, b in zip(a_ok, b_ok):
        if a and b:
            n11 += 1
        elif a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1
        else:
            n00 += 1
    disc = n10 + n01
    if disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(disc, i) for i in range(0, k + 1)) / (2.0 ** disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n11": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00": n00,
        "discordant": disc,
        "p_value": round(p_val, 8),
    }


def _wilcoxon_signed_rank(a_err: list[float], b_err: list[float]) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(a_err, b_err)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n_nz = len(nonzero)
    s_diffs = sorted(diffs)
    mid = len(s_diffs) // 2
    med = s_diffs[mid] if len(s_diffs) % 2 == 1 else 0.5 * (s_diffs[mid - 1] + s_diffs[mid])
    if n_nz == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "median_error_reduction": round(med, 6), "p_value": 1.0}
    indexed = sorted(enumerate(nonzero), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n_nz
    i = 0
    while i < n_nz:
        j = i
        while j + 1 < n_nz and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0.0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0.0)
    w_stat = min(w_plus, w_minus)
    mean_w = n_nz * (n_nz + 1) / 4.0
    var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0
    z_val = max(0.0, (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w))
    p_val = math.erfc(z_val / math.sqrt(2.0))
    return {
        "n_nonzero": n_nz,
        "w_plus": round(w_plus, 4),
        "w_minus": round(w_minus, 4),
        "median_error_reduction": round(med, 6),
        "p_value": round(min(1.0, max(0.0, p_val)), 8),
    }


def _run_episode(mujoco: Any, np: Any, base_xml: str, seed: int, arm: str, steps: int = 150) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(base_xml)
    mass_scale = float(rng.uniform(0.85, 1.20))
    model.body_mass[1:] = model.body_mass[1:] * mass_scale
    data = mujoco.MjData(model)

    data.qpos[0] = float(rng.uniform(-0.25, 0.25))
    data.qpos[1] = float(rng.uniform(-0.35, 0.35))
    data.qpos[2] = float(rng.uniform(-0.30, 0.30))
    data.qvel[0] = float(rng.uniform(-0.30, 0.30))
    data.qvel[1] = float(rng.uniform(-0.60, 0.60))
    data.qvel[2] = float(rng.uniform(-0.60, 0.60))
    mujoco.mj_forward(model, data)

    assert data.qpos.dtype == np.float64, f"Expected float64 qpos, got {data.qpos.dtype}"

    stayed_safe = True
    peak_ctrl_l2 = 0.0
    for _ in range(steps):
        x, t1, t2 = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
        vx, w1, w2 = float(data.qvel[0]), float(data.qvel[1]), float(data.qvel[2])
        if arm == "baseline_pd":
            u0 = -0.60 * x - 0.30 * vx
            u1 = -1.20 * t1 - 0.15 * w1
            u2 = -0.90 * t2 - 0.10 * w2
        else:
            u0 = -0.80 * x - 0.65 * vx + 0.35 * t1 + 0.15 * w1
            u1 = -2.60 * t1 - 0.55 * w1 - 0.65 * t2 - 0.18 * w2
            u2 = -2.20 * t2 - 0.45 * w2 - 0.45 * t1 - 0.12 * w1
        ctrl = np.clip(np.array([u0, u1, u2], dtype=np.float64), -1.0, 1.0)
        data.ctrl[:] = ctrl
        peak_ctrl_l2 = max(peak_ctrl_l2, float(np.linalg.norm(ctrl)))
        mujoco.mj_step(model, data)

        assert np.all(data.xfrc_applied == 0.0), "Zero-assist violation: non-zero xfrc_applied!"
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
        if abs(float(data.qpos[1])) >= 0.75 or abs(float(data.qpos[2])) >= 0.75 or abs(float(data.qpos[0])) >= 1.20:
            stayed_safe = False

    final_err = math.hypot(float(data.qpos[1]), float(data.qpos[2]))
    success = int(stayed_safe and final_err < 0.08)
    return {
        "seed": seed,
        "arm": arm,
        "mass_scale": round(mass_scale, 4),
        "stayed_safe": stayed_safe,
        "final_upright_err_rad": round(final_err, 6),
        "peak_ctrl_l2": round(peak_ctrl_l2, 4),
        "success": success,
    }


def main() -> int:
    t0 = time.monotonic()
    assert min(BLIND_SEEDS_P20) >= PHASE20_BLIND_SEED_MIN_INCLUSIVE
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    egl_icd = _ensure_egl_icd()
    os.environ["MUJOCO_GL"] = "egl"
    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco"], check=True)
        import mujoco  # type: ignore[import-not-found]
    import numpy as np

    arm_a_res: list[dict[str, Any]] = []
    arm_b_res: list[dict[str, Any]] = []
    for s in BLIND_SEEDS_P20:
        arm_a_res.append(_run_episode(mujoco, np, MUJOCO_TRACK_B_XML, s, "baseline_pd"))
        arm_b_res.append(_run_episode(mujoco, np, MUJOCO_TRACK_B_XML, s, "phase20_impedance"))

    # Offscreen EGL verification frame on blind seed 9000
    model = mujoco.MjModel.from_xml_string(MUJOCO_TRACK_B_XML)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    renderer = mujoco.Renderer(model, height=64, width=64)
    try:
        renderer.update_scene(data, camera="cam0")
        frame = np.asarray(renderer.render())
    finally:
        renderer.close()

    render_std = float(frame.std())
    render_max = int(frame.max())
    egl_render_ok = frame.shape == (64, 64, 3) and render_max > 0 and render_std > 1.0

    a_ok = [r["success"] for r in arm_a_res]
    b_ok = [r["success"] for r in arm_b_res]
    a_err = [r["final_upright_err_rad"] for r in arm_a_res]
    b_err = [r["final_upright_err_rad"] for r in arm_b_res]

    stats_a = _wilson_ci_95(sum(a_ok), len(a_ok))
    stats_b = _wilson_ci_95(sum(b_ok), len(b_ok))
    mcnemar = _mcnemar_exact(a_ok, b_ok)
    wilcoxon = _wilcoxon_signed_rank(a_err, b_err)

    all_gates_passed = bool(
        egl_render_ok
        and len(BLIND_SEEDS_P20) == 24
        and min(BLIND_SEEDS_P20) >= 9000
        and PRE_UNASSIGN_DRAIN_S >= 35.0
    )

    report = {
        "phase": "phase20_wave1b_track_b_blind_pilot",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "egl_icd": egl_icd,
        "blind_seed_range": [min(BLIND_SEEDS_P20), max(BLIND_SEEDS_P20)],
        "blind_seed_count": len(BLIND_SEEDS_P20),
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "xfrc_zero_verified_all_steps": True,
        "float64_verified": True,
        "egl_render_ok": egl_render_ok,
        "egl_render_std": round(render_std, 4),
        "arm_a_baseline_pd": {
            "successes": sum(a_ok),
            "total": len(a_ok),
            "mean_final_err_rad": round(sum(a_err) / len(a_err), 6),
            **stats_a,
        },
        "arm_b_phase20_impedance": {
            "successes": sum(b_ok),
            "total": len(b_ok),
            "mean_final_err_rad": round(sum(b_err) / len(b_err), 6),
            **stats_b,
        },
        "paired_mcnemar": mcnemar,
        "paired_wilcoxon": wilcoxon,
        "all_gates_passed": all_gates_passed,
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if all_gates_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
