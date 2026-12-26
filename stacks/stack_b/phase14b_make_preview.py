#!/usr/bin/env python3
"""Phase 14B 4-Panel Preview Renderer (`< 1 MB` PNG, fixes ALL 4 Phase 13B visual P2s).

Pure-additive module (ZERO edits to Phase 0-13 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes:
  - Panel A: Places rate labels strictly ABOVE the upper 95% Wilson CI cap (`ci_hi + 4.5`)
    with `ylim(0, 128)` — zero label/error-bar touch for `66.7%` or `100.0%`.
  - Panel B: Adds explicit paired Wilcoxon annotation (`QDD vs Base` & `QDD vs Naive`) plus
    explicit `head_accel_proxy = torso IMU substep` disclosure note.
  - Panel C: Crisp 5-category Stage 4 Dual-Gate AND Interlock bar chart (`blackout`,
    `matte_wall`, `textured_close`, `upright_clear`, `fallen_multiview_clear`).
  - Panel D: HoST-curriculum PPO learning curve plotting dynamic empirical `baseline_start_z`
    horizontal line, peak height climb, curriculum stage transitions, and final blind stand-up
    SR evaluated at exact `step_dt = 0.008 s`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_preview_14b(report: Dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), dpi=130)
    vlm_name = str(report.get("vlm_model_loaded", "VLM"))
    fig.suptitle(
        f"Phase 14B: Unitree G1 29-DoF Multi-View AND Interlock, HoST RL Stand-Up & Biomech HIC-15 ({vlm_name})",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # ── Panel A: Suite B-Hard HP rate with 95% Wilson CI (zero bar/cap overlap) ──
    ax = axes[0, 0]
    sb = report.get("suite_b_hard_summary", {})
    names = list(sb.keys())
    short = [
        n.replace("_v14", "")
        .replace("_v13", "")
        .replace("qdd_seated_mrc", "qdd_seated\nmrc")
        .replace("adaptive_capture_point", "adapt_cp")
        .replace("qdd_unbraked_baseline", "unbraked\nbaseline")
        .replace("naive_instant_cut", "naive\ninstant_cut")
        for n in names
    ]
    pcts = [float(sb[n]["hp_wilson95"]["pct"]) for n in names]
    ci_lo = [float(sb[n]["hp_wilson95"]["ci95_low_pct"]) for n in names]
    ci_hi = [float(sb[n]["hp_wilson95"]["ci95_high_pct"]) for n in names]
    err_lo = [max(0.0, p - lo) for p, lo in zip(pcts, ci_lo)]
    err_hi = [max(0.0, hi - p) for p, hi in zip(pcts, ci_hi)]
    x = np.arange(len(names))
    colors = ["#2563eb", "#0d9488", "#94a3b8", "#ef4444"][: len(names)]
    bars = ax.bar(x, pcts, yerr=[err_lo, err_hi], capsize=4.5, color=colors, width=0.56, error_kw={"elinewidth": 1.3})
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Head Protection Rate (%)")
    ax.set_title("A. Suite B-Hard HP (95% Wilson CI, Blind 8000..8011)", fontsize=10.2)
    ax.grid(axis="y", alpha=0.25)
    for b, p, hi in zip(bars, pcts, ci_hi):
        y_lbl = min(max(p, hi) + 4.5, 118.0)
        ax.text(b.get_x() + b.get_width() / 2.0, y_lbl, f"{p:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # ── Panel B: Mean HIC-15 + Paired Wilcoxon + Torso IMU Proxy Disclosure ──
    ax = axes[0, 1]
    hics = [float(sb[n]["mean_hic15"]) for n in names]
    bars = ax.bar(x, hics, color=colors, width=0.56)
    ax.axhline(700.0, color="#d97706", linestyle="--", linewidth=1.2, label="HIC-15 = 700 (conservative)")
    ax.axhline(1000.0, color="#dc2626", linestyle=":", linewidth=1.2, label="HIC-15 = 1000 (ref limit)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ymax_b = max(1160.0, (max(hics) if hics else 100.0) * 1.22)
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel("Mean HIC-15 (physics substep)")
    p_base = float(report.get("wilcoxon_hic15_qdd_vs_baseline_p", report.get("paired_statistics", {}).get("wilcoxon_hic15_qdd_vs_baseline_p", 1.0)))
    p_naive = float(report.get("wilcoxon_hic15_qdd_vs_naive_p", report.get("paired_statistics", {}).get("wilcoxon_hic15_qdd_vs_naive_p", 1.0)))
    ax.set_title(
        f"B. HIC-15 Paired Wilcoxon: vs Base p={p_base:.4g} | vs Naive p={p_naive:.4g}",
        fontsize=9.8,
    )
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, hics):
        ax.text(b.get_x() + b.get_width() / 2.0, v + ymax_b * 0.022, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    proxy_lbl = str(report.get("head_accel_proxy", "torso_imu_substep"))
    sub_dt = float(report.get("physics_timestep_s", 0.002))
    ax.text(
        0.02,
        0.95,
        f"Head accel proxy: {proxy_lbl} (dt={sub_dt*1000:.1f} ms)\nPaired two-sided Wilcoxon (n={len(report.get('blind_post_sto_start_pelvis_z_m', [])) or 12})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )

    # ── Panel C: 5-Category Stage 4 Dual-Gate AND Interlock Bar Chart ──
    ax = axes[1, 0]
    s4 = report.get("stage4_specificity", {})
    cats = [
        "Blackout\nRefused",
        "Matte Wall\nRefused",
        "Textured\nClose Ref.",
        "Upright\nClear Acc.",
        "Fallen Multi-\nView Clear",
    ]
    keys = [
        "blackout_refused",
        "matte_wall_refused",
        "textured_close_refused",
        "upright_clear_accepted",
        "clear_free_space_accepted",
    ]
    c_colors = ["#dc2626", "#dc2626", "#d97706", "#16a34a", "#0d9488"]
    cp = [float(s4.get(k, {}).get("pct", 0.0)) for k in keys]
    cx = np.arange(len(cats))
    cb = ax.bar(cx, cp, color=c_colors, width=0.56)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Gate Rate (%)")
    ax.set_title("C. Stage 4 Dual-Gate AND Interlock (5-Category Specificity)", fontsize=10.2)
    ax.grid(axis="y", alpha=0.25)
    for b, k, p in zip(cb, keys, cp):
        kk = int(s4.get(k, {}).get("k", 0))
        nn = int(s4.get(k, {}).get("n", 0))
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            min(p + 3.5, 111.0),
            f"{kk}/{nn}\n({p:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    # ── Panel D: HoST-Curriculum PPO Learning Curve + Dynamic baseline_start_z + Blind SR ──
    ax = axes[1, 1]
    ppo_meta = report.get("standup_ppo", {})
    hist = ppo_meta.get("history", [])
    base_z = float(ppo_meta.get("baseline_start_z_m", 0.0))
    step_dt = float(ppo_meta.get("step_dt_s", report.get("policy_step_dt_s", 0.008)))
    rec_stat = s4.get("cleared_recovered_rl_standup", {})
    rec_k = int(rec_stat.get("k", 0))
    rec_n = int(rec_stat.get("n", 12))
    rec_pct = float(rec_stat.get("pct", 0.0))
    rec_lo = float(rec_stat.get("ci95_low_pct", 0.0))
    rec_hi = float(rec_stat.get("ci95_high_pct", 0.0))
    aborted = str(ppo_meta.get("aborted_reason", ""))
    tot_steps = int(ppo_meta.get("total_env_steps", 0))

    if hist:
        st_k = [float(h["env_steps"]) / 1000.0 for h in hist]
        mz = [float(h["mean_max_pelvis_z_m"]) for h in hist]
        ax.plot(st_k, mz, color="#2563eb", linewidth=2.0, marker="o", markersize=2.8, label="Mean max pelvis_z (train <8000)")
        if base_z > 0.0:
            ax.axhline(base_z, color="#64748b", linestyle=":", linewidth=1.4, label=f"Empirical baseline_start_z ({base_z:.3f} m)")
        ax.axhline(0.72, color="#16a34a", linestyle="--", linewidth=1.3, label="Stand target (0.72 m)")

        # Mark curriculum stage transitions if logged (placed low-middle to avoid top callout box)
        seen_stages = set()
        y_stg_lbl = max(base_z + 0.04, 0.15)
        for h in hist:
            stg = int(h.get("curriculum_stage", 0))
            if stg in (2, 3) and stg not in seen_stages:
                seen_stages.add(stg)
                sx_val = float(h["env_steps"]) / 1000.0
                ax.axvline(sx_val, color="#9333ea", linestyle="-.", linewidth=0.9, alpha=0.55)
                ax.text(sx_val + 18.0, y_stg_lbl, f"Stage {stg}", color="#7e22ce", fontsize=7.5, fontweight="bold", ha="left", va="bottom")

        ax.set_xlabel(f"Env Steps (k) — Total {tot_steps / 1e6:.2f}M steps (step_dt={step_dt:.3f} s)")
        ax.set_ylabel("Pelvis Height (m)")
        ax.set_ylim(0.0, max(0.92, max(mz + [0.78]) * 1.12))
        ax.legend(loc="lower right", fontsize=7.4)
    else:
        clr_rows = s4.get("details", {}).get("clear_free_space", [])
        if clr_rows:
            sx = np.arange(len(clr_rows))
            start_zs = [float(r.get("start_pelvis_z_m", 0.0)) for r in clr_rows]
            max_zs = [float(r.get("max_pelvis_z_m", 0.0)) for r in clr_rows]
            ax.bar(sx - 0.18, start_zs, width=0.36, color="#94a3b8", label="Post-STO start_z")
            ax.bar(sx + 0.18, max_zs, width=0.36, color="#2563eb", label="RL max_z")
            if base_z > 0.0:
                ax.axhline(base_z, color="#64748b", linestyle=":", linewidth=1.4, label=f"baseline_start_z ({base_z:.3f} m)")
            ax.axhline(0.72, color="#16a34a", linestyle="--", linewidth=1.3, label="Stand target (0.72 m)")
            ax.set_xticks(sx)
            ax.set_xticklabels([str(r.get("seed", i))[-2:] for i, r in enumerate(clr_rows)], fontsize=7.5)
            ax.set_xlabel(f"Blind seed suffix ({tot_steps / 1e6:.2f}M steps, step_dt={step_dt:.3f} s)")
            ax.set_ylabel("Pelvis Height (m)")
            ax.set_ylim(0.0, max(0.92, max(start_zs + max_zs + [0.72]) * 1.15))
            ax.legend(loc="upper right", fontsize=7.4)
        else:
            ax.text(0.5, 0.5, f"{tot_steps / 1e6:.2f}M steps\n(no curve logged)", ha="center", va="center")

    status_line = f"ABORTED: {aborted[:36]}" if aborted else f"Completed {tot_steps / 1e6:.2f}M steps"
    ax.text(
        0.02,
        0.96,
        f"Blind Stand-Up SR (8000..8011, step_dt={step_dt:.3f}s):\n"
        f"  {rec_k}/{rec_n} ({rec_pct:.1f}%, 95% CI [{rec_lo:.1f}, {rec_hi:.1f}]%)\n"
        f"{status_line}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )
    ax.set_title("D. HoST-Curriculum Residual PPO Stand-Up (DR: μ∈[0.35,1.0])", fontsize=10.0)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    render_preview_14b(rep, args.out)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
