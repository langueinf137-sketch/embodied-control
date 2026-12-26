#!/usr/bin/env python3
"""Phase 18B 4-Panel Preview Renderer (`< 1 MB` PNG, zero overlap, MJWarp 100M Adaptive HoST + CPU f64 Sim2Sim).

Pure-additive module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase16b_make_preview import (
    HP_CRITERION_LABEL_16B,
    HP_YLABEL_16B,
    posture_bucket_disclosure_16b,
)


def render_preview_18b(report: Dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=130)
    vlm_name = str(report.get("vlm_model_loaded", "VLM"))
    ppo = report.get("standup_ppo", {})
    n_worlds = int(ppo.get("n_worlds", 0))
    mean_sps = float(ppo.get("mean_sps", 0.0))
    fig.suptitle(
        f"Phase 18B: GPU MJWarp ({n_worlds} worlds, {mean_sps:,.0f} sps) Adaptive HoST -> CPU f64 Sim2Sim & Tri-Gate ({vlm_name})",
        fontsize=10.4,
        fontweight="bold",
        y=0.988,
    )

    # Panel A: Suite B-Hard HP Proxy
    ax = axes[0, 0]
    sb = report.get("suite_b_hard_summary", {})
    names = list(sb.keys())
    short = [
        n.replace("_v18", "")
        .replace("_v17", "")
        .replace("qdd_seated_mrc", "qdd_seated\nmrc")
        .replace("adaptive_capture_point", "adapt_cp")
        .replace("qdd_unbraked_baseline", "unbraked\nbaseline")
        .replace("naive_instant_cut", "naive\ninstant_cut")
        for n in names
    ]
    pcts = [float(sb[n]["hp_wilson95"]["pct"]) for n in names]
    ci_lo = [float(sb[n]["hp_wilson95"]["ci95_low_pct"]) for n in names]
    ci_hi = [float(sb[n]["hp_wilson95"]["ci95_high_pct"]) for n in names]
    x = np.arange(len(names))
    colors = ["#2563eb", "#0d9488", "#94a3b8", "#ef4444"][: len(names)]
    bars = ax.bar(
        x,
        pcts,
        yerr=[[max(0.0, p - lo) for p, lo in zip(pcts, ci_lo)], [max(0.0, hi - p) for p, hi in zip(pcts, ci_hi)]],
        capsize=4.5,
        color=colors,
        width=0.56,
        error_kw={"elinewidth": 1.3},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.4)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel(HP_YLABEL_16B, fontsize=8.4)
    ax.set_title(f"A. Suite B-Hard HP Proxy ({HP_CRITERION_LABEL_16B}, Blind 8000..8011)", fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)
    for b, p, hi in zip(bars, pcts, ci_hi):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            min(max(p, hi) + 4.5, 118.0),
            f"{p:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )

    # Panel B: Mean HIC-15 + Paired Wilcoxon
    ax = axes[0, 1]
    hics = [float(sb[n]["mean_hic15"]) for n in names]
    bars = ax.bar(x, hics, color=colors, width=0.56)
    ax.axhline(700.0, color="#d97706", linestyle="--", linewidth=1.1, label="HIC-15 = 700")
    ax.axhline(1000.0, color="#dc2626", linestyle=":", linewidth=1.1, label="HIC-15 = 1000")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.4)
    ymax_b = max(1180.0, (max(hics) if hics else 100.0) * 1.24)
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel("Mean HIC-15 (physics substep)")
    p_base = float(report.get("wilcoxon_hic15_qdd_vs_baseline_p", 1.0))
    p_naive = float(report.get("wilcoxon_hic15_qdd_vs_naive_p", 1.0))
    ax.set_title(f"B. HIC-15 Paired Wilcoxon: vs Base p={p_base:.4g} | vs Naive p={p_naive:.4g}", fontsize=9.2)
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, hics):
        ax.text(b.get_x() + b.get_width() / 2.0, v + ymax_b * 0.022, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel C: Active Tri-Gate Regression Check
    ax = axes[1, 0]
    s4 = report.get("stage4_specificity", {})
    cats = ["Unsafe\nRefused (12)", "Blackout\nRefused (4)", "Matte/Close\nRefused (8)", "Upright\nClear (4)", "Fallen\nClear (12)"]

    def _pct(k: str) -> float:
        return float(s4.get(k, {}).get("pct", 0.0))

    def _pair(k1: str, k2: str) -> float:
        d1, d2 = s4.get(k1, {}), s4.get(k2, {})
        tk = int(d1.get("k", 0)) + int(d2.get("k", 0))
        tn = int(d1.get("n", 0)) + int(d2.get("n", 0))
        return round(100.0 * tk / tn, 1) if tn > 0 else 0.0

    tri = [_pct("tri_gate_unsafe_refused"), _pct("tri_gate_blackout_refused"), _pair("tri_gate_matte_wall_refused", "tri_gate_textured_close_refused"), _pct("tri_gate_upright_clear_accepted"), _pct("tri_gate_fallen_clear_accepted")]
    phys = [_pct("phys_safe_unsafe_refused"), _pct("phys_safe_blackout_refused"), _pair("phys_safe_matte_wall_refused", "phys_safe_textured_close_refused"), _pct("phys_safe_upright_clear_accepted"), _pct("phys_safe_fallen_clear_accepted")]
    vlm = [_pct("vlm_only_unsafe_refused"), _pct("vlm_only_blackout_refused"), _pair("vlm_only_matte_wall_refused", "vlm_only_textured_close_refused"), _pct("vlm_only_upright_clear_accepted"), _pct("vlm_only_fallen_clear_accepted")]
    cx = np.arange(len(cats))
    cw = 0.25
    ax.bar(cx - cw, tri, cw, label="Active Tri-Gate", color="#16a34a")
    ax.bar(cx, phys, cw, label="PhysSafe (Stereo+FK)", color="#2563eb")
    ax.bar(cx + cw, vlm, cw, label="VLM Only", color="#f59e0b")
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Pass / Refusal Rate (%)")
    sup_c = s4.get("supine_fallen_clear_accepted", {})
    pro_c = s4.get("prone_fallen_clear_accepted", {})
    ax.set_title(
        f"C. B2 Regression: Supine Clear {sup_c.get('k',0)}/{sup_c.get('n',6)} | Prone Clear {pro_c.get('k',0)}/{pro_c.get('n',6)}",
        fontsize=9.0,
    )
    ax.legend(loc="upper right", fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: GPU MJWarp Adaptive Per-Expert HoST Curve + CPU float64 Blind Sim2Sim Breakdown
    ax = axes[1, 1]
    hist = ppo.get("history", [])
    if hist:
        steps_m = [float(h["env_steps"]) / 1e6 for h in hist]
        sup_z = [float(h.get("supine_mean_max_z_m", h["mean_max_pelvis_z_m"])) for h in hist]
        pro_z = [float(h.get("prone_mean_max_z_m", h["mean_max_pelvis_z_m"])) for h in hist]
        f_sup = [float(h.get("assist_force_max_supine_n", h.get("assist_force_max_n", 0.0))) for h in hist]
        f_pro = [float(h.get("assist_force_max_prone_n", h.get("assist_force_max_n", 0.0))) for h in hist]

        l1, = ax.plot(steps_m, sup_z, color="#2563eb", lw=2.0, label="Supine max z (m)")
        l2, = ax.plot(steps_m, pro_z, color="#0d9488", lw=2.0, label="Prone max z (m)")
        ax.axhline(0.72, color="#16a34a", linestyle="--", lw=1.2, label="0.72 m target")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("GPU MJWarp Training Env Steps (Millions)")
        ax.set_ylabel("Mean Max Pelvis z (m)")
        ax.grid(alpha=0.25)

        ax2 = ax.twinx()
        l3, = ax2.plot(steps_m, f_sup, color="#dc2626", linestyle=":", lw=1.4, label="Supine F_cap (N)")
        l4, = ax2.plot(steps_m, f_pro, color="#f97316", linestyle="-.", lw=1.4, label="Prone F_cap (N)")
        ax2.set_ylim(-10, 420)
        ax2.set_ylabel("Adaptive HoST Assist Cap (N)", color="#b91c1c")
        ax.legend(handles=[l1, l2, l3, l4], loc="lower left", fontsize=6.9, framealpha=0.9)
    else:
        ax.text(0.5, 0.5, "No training history (resumed ckpt)", ha="center", va="center", transform=ax.transAxes)

    uncond = s4.get("rl_unconditional_standup_success", {})
    pb = s4.get("posture_breakdown", {})
    by_b = pb.get("by_bucket", {}) if isinstance(pb.get("by_bucket"), dict) else {}
    sup_b = by_b.get("supine", pb.get("supine", {}))
    pro_b = by_b.get("prone", pb.get("prone", {}))
    sup_sr_k = (sup_b.get("blind_sr") or sup_b.get("unconditional_sr") or {}).get("k", 0)
    pro_sr_k = (pro_b.get("blind_sr") or pro_b.get("unconditional_sr") or {}).get("k", 0)
    sup_pk = float(sup_b.get("peak_max_z", sup_b.get("peak_max_z_m", 0.0)))
    pro_pk = float(pro_b.get("peak_max_z", pro_b.get("peak_max_z_m", 0.0)))
    init_f_n = int(round(float((report.get("standup_ppo") or {}).get("host_assist_init_force_n", 320.0))))
    ax.set_title(
        f"D. Adaptive HoST ({init_f_n}->0N) & CPU f64 Blind 0N SR: {uncond.get('k',0)}/{uncond.get('n',12)} ({uncond.get('pct',0.0):.1f}%)",
        fontsize=8.6,
    )
    badge = (
        f"Blind CPU f64 (0.0 N): {uncond.get('k',0)}/{uncond.get('n',12)} ({uncond.get('pct',0.0):.1f}%)\n"
        f"Supine: {sup_sr_k}/{sup_b.get('count',6)} (peak {sup_pk:.3f}m)\n"
        f"Prone: {pro_sr_k}/{pro_b.get('count',6)} (peak {pro_pk:.3f}m)\n"
        f"{posture_bucket_disclosure_16b(report)}"
    )
    ax.text(
        0.02,
        0.97,
        badge,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    render_preview_18b(rep, args.out)
    print(json.dumps({"preview_png": str(args.out), "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
