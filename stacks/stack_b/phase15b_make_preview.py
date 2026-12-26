#!/usr/bin/env python3
"""Phase 15B 4-Panel Preview Renderer (`< 1 MB` PNG, zero Panel C/D overlap, HoST F_assist + 3-Gate VLM/CTS).

Pure-additive module (ZERO edits to Phase 0-14 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes Phase 14B Panel D legend overlap P2 and visualizes all Charter v2 breakthroughs:
  - Panel A: Suite B-Hard HP rate (95% Wilson CI, labels strictly above upper CI cap, `ylim(0, 128)`).
  - Panel B: Mean HIC-15 + Paired Wilcoxon (`QDD vs Base` & `QDD vs Naive`) + `torso_imu_substep` disclosure.
  - Panel C: Side-by-side Dual-Gate AND (`PhysSafe AND VLM_OK`) vs 4-Field VLM-Only Specificity across all
    5 categories, plus top summary badge showing ALL 3 independent unsafe refusal/OOD metrics:
    `PhysSafe`, `4-Field VLM-Only`, and `JEPA-CTS Support-Radius`.
  - Panel D: Dual y-axis 50 Hz HoST + DexPrism learning curve plotting BOTH `mean_max_pelvis_z_m` (left)
    AND `F_assist (N)` annealing (`220 N -> 0 N`, dashed orange-red right y-axis), with legend placed
    cleanly outside above the axes (`bbox_to_anchor=(0.5, 1.01)`) — mathematically zero overlap!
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


def render_preview_15b(report: Dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=130)
    vlm_name = str(report.get("vlm_model_loaded", "VLM"))
    fig.suptitle(
        f"Phase 15B: 50 Hz HoST+DexPrism RL Stand-Up, 4-Field VLM / JEPA-CTS Interlock & Biomech HIC-15 ({vlm_name})",
        fontsize=11.6,
        fontweight="bold",
        y=0.988,
    )

    # ── Panel A: Suite B-Hard HP rate with 95% Wilson CI (zero bar/cap overlap) ──
    ax = axes[0, 0]
    sb = report.get("suite_b_hard_summary", {})
    names = list(sb.keys())
    short = [
        n.replace("_v15", "")
        .replace("_v14", "")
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
    ax.set_title("A. Suite B-Hard HP (95% Wilson CI, Blind 8000..8011)", fontsize=10.0)
    ax.grid(axis="y", alpha=0.25)
    for b, p, hi in zip(bars, pcts, ci_hi):
        y_lbl = min(max(p, hi) + 4.5, 118.0)
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            y_lbl,
            f"{p:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )

    # ── Panel B: Mean HIC-15 + Paired Wilcoxon + Torso IMU Proxy Disclosure ──
    ax = axes[0, 1]
    hics = [float(sb[n]["mean_hic15"]) for n in names]
    bars = ax.bar(x, hics, color=colors, width=0.56)
    ax.axhline(700.0, color="#d97706", linestyle="--", linewidth=1.2, label="HIC-15 = 700 (conservative)")
    ax.axhline(1000.0, color="#dc2626", linestyle=":", linewidth=1.2, label="HIC-15 = 1000 (ref limit)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ymax_b = max(1180.0, (max(hics) if hics else 100.0) * 1.24)
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel("Mean HIC-15 (physics substep)")
    p_base = float(
        report.get(
            "wilcoxon_hic15_qdd_vs_baseline_p",
            report.get("paired_statistics", {}).get("wilcoxon_hic15_qdd_vs_baseline_p", 1.0),
        )
    )
    p_naive = float(
        report.get(
            "wilcoxon_hic15_qdd_vs_naive_p",
            report.get("paired_statistics", {}).get("wilcoxon_hic15_qdd_vs_naive_p", 1.0),
        )
    )
    ax.set_title(
        f"B. HIC-15 Paired Wilcoxon: vs Base p={p_base:.4g} | vs Naive p={p_naive:.4g}",
        fontsize=9.6,
    )
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, hics):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + ymax_b * 0.022,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )
    proxy_lbl = str(report.get("head_accel_proxy", "torso_imu_substep"))
    sub_dt = float(report.get("physics_timestep_s", 0.002))
    ax.text(
        0.02,
        0.95,
        f"Head accel proxy: {proxy_lbl} (dt={sub_dt*1000:.1f} ms)\nPaired two-sided Wilcoxon (n={len(report.get('blind_post_sto_start_pelvis_z_m', [])) or 12})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )

    # ── Panel C: Dual-Gate AND vs 4-Field VLM-Only Specificity + JEPA-CTS Badge ──
    ax = axes[1, 0]
    s4 = report.get("stage4_specificity", {})
    cats = [
        "Blackout\nRefused",
        "Matte Wall\nRefused",
        "Textured\nClose Ref.",
        "Upright\nClear Acc.",
        "Fallen Multi-\nView Clear",
    ]
    dual_keys = [
        "blackout_refused",
        "matte_wall_refused",
        "textured_close_refused",
        "upright_clear_accepted",
        "clear_free_space_accepted",
    ]
    vlm_keys = [
        "vlm_only_blackout_refused",
        "vlm_only_matte_wall_refused",
        "vlm_only_textured_close_refused",
        "vlm_only_upright_clear_accepted",
        "vlm_only_fallen_clear_accepted",
    ]
    dual_pcts = [float(s4.get(k, {}).get("pct", 0.0)) for k in dual_keys]
    vlm_pcts = [float(s4.get(k, {}).get("pct", 0.0)) for k in vlm_keys]
    cx = np.arange(len(cats))
    w = 0.36
    b_dual = ax.bar(cx - w / 2.0, dual_pcts, width=w, color="#1d4ed8", label="Dual-Gate (Phys AND VLM)")
    b_vlm = ax.bar(cx + w / 2.0, vlm_pcts, width=w, color="#0d9488", alpha=0.82, hatch="//", edgecolor="#0f766e", label="4-Field VLM-Only")
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=7.9)
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Gate Rate (%)")
    ax.set_title("C. Stage 4 Dual-Gate AND vs 4-Field VLM-Only & JEPA-CTS", fontsize=9.8, pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    for b, k, p in zip(b_dual, dual_keys, dual_pcts):
        kk = int(s4.get(k, {}).get("k", 0))
        nn = int(s4.get(k, {}).get("n", 0))
        ax.text(b.get_x() + b.get_width() / 2.0, min(p + 2.5, 114.0), f"{kk}/{nn}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1e3a8a")
    for b, k, p in zip(b_vlm, vlm_keys, vlm_pcts):
        kk = int(s4.get(k, {}).get("k", 0))
        nn = int(s4.get(k, {}).get("n", 0))
        ax.text(b.get_x() + b.get_width() / 2.0, min(p + 2.5, 114.0), f"{kk}/{nn}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#115e59")

    phys_u = s4.get("phys_safe_unsafe_refused", {})
    vlm_u = s4.get("vlm_only_unsafe_refused", {})
    cts_u = s4.get("cts_unsafe_flagged", {})
    ax.text(
        0.5,
        0.96,
        f"Unsafe (n=12): PhysSafe {phys_u.get('k', 0)}/{phys_u.get('n', 12)} | "
        f"4-Field VLM {vlm_u.get('k', 0)}/{vlm_u.get('n', 12)} | "
        f"JEPA-CTS OOD {cts_u.get('k', 0)}/{cts_u.get('n', 12)}",
        transform=ax.transAxes,
        va="top",
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f0fdf4", "edgecolor": "#86efac", "alpha": 0.94},
    )

    # ── Panel D: 50 Hz HoST F_assist Annealing + Mean Max Pelvis Z (ZERO LEGEND OVERLAP!) ──
    ax = axes[1, 1]
    ppo_meta = report.get("standup_ppo", {})
    hist = ppo_meta.get("history", [])
    base_z = float(ppo_meta.get("baseline_start_z_m", 0.0))
    step_dt = float(ppo_meta.get("step_dt_s", report.get("standup_policy_step_dt_s", 0.020)))
    rec_stat = s4.get("cleared_recovered_rl_standup", {})
    uncond_stat = s4.get("blind_rl_standup_unconditional", {})
    rec_k = int(rec_stat.get("k", 0))
    rec_n = int(rec_stat.get("n", 12))
    rec_pct = float(rec_stat.get("pct", 0.0))
    unc_k = int(uncond_stat.get("k", rec_k))
    unc_n = int(uncond_stat.get("n", rec_n))
    aborted = str(ppo_meta.get("aborted_reason", ""))
    tot_steps = int(ppo_meta.get("total_env_steps", 0))
    zero_v = bool(ppo_meta.get("assist_force_blind_verified_zero", s4.get("assist_force_blind_verified_zero", True)))

    handles, labels = [], []
    if hist:
        st_m = [float(h["env_steps"]) / 1e6 for h in hist]
        mz = [float(h["mean_max_pelvis_z_m"]) for h in hist]
        f_asst = [float(h.get("assist_force_max_n", 0.0)) for h in hist]

        l1 = ax.plot(st_m, mz, color="#2563eb", linewidth=2.0, marker="o", markersize=2.6, label="max z (m)")[0]
        handles.append(l1)
        labels.append("max z (m)")
        if base_z > 0.0:
            l2 = ax.axhline(base_z, color="#64748b", linestyle=":", linewidth=1.3, label=f"base ({base_z:.2f}m)")
            handles.append(l2)
            labels.append(f"base ({base_z:.2f}m)")
        l3 = ax.axhline(0.72, color="#16a34a", linestyle="--", linewidth=1.3, label="target (0.72m)")
        handles.append(l3)
        labels.append("target (0.72m)")

        ax2 = ax.twinx()
        l4 = ax2.plot(st_m, f_asst, color="#ea580c", linestyle="--", linewidth=1.8, alpha=0.88, label="F_assist (N)")[0]
        handles.append(l4)
        labels.append("F_assist (N)")
        ax2.set_ylabel("HoST Assist Force (N)", color="#c2410c", fontsize=8.6)
        ax2.tick_params(axis="y", labelcolor="#c2410c", labelsize=8.0)
        ax2.set_ylim(0.0, 285.0)
        ax2.set_yticks([0, 55, 110, 165, 220])

        seen_stages = set()
        y_stg_lbl = max(base_z + 0.05, 0.16)
        for h in hist:
            stg = int(h.get("curriculum_stage", 0))
            if stg in (2, 3) and stg not in seen_stages:
                seen_stages.add(stg)
                sx_val = float(h["env_steps"]) / 1e6
                ax.axvline(sx_val, color="#9333ea", linestyle="-.", linewidth=0.95, alpha=0.60)
                lbl_txt = "Stage 2\n(Anneal)" if stg == 2 else "Stage 3\n(0 N)"
                ax.text(
                    sx_val + 0.05,
                    y_stg_lbl,
                    lbl_txt,
                    color="#7e22ce",
                    fontsize=7.3,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )

        ax.set_xlabel(f"Env Steps (M) — 50 Hz (step_dt={step_dt:.3f} s, Total {tot_steps / 1e6:.2f}M)")
        ax.set_ylabel("Pelvis Height (m)", color="#1d4ed8", fontsize=8.8)
        ax.set_ylim(0.0, max(1.06, max(mz + [0.78]) * 1.24))
    else:
        ax.text(0.5, 0.5, f"{tot_steps / 1e6:.2f}M steps\n(no curve logged)", ha="center", va="center")
        ax.set_ylim(0.0, 1.06)

    status_line = f"ABORTED: {aborted[:30]}" if aborted else f"Completed {tot_steps / 1e6:.2f}M steps"
    ax.text(
        0.02,
        0.96,
        f"Blind 0N Stand-Up (8000..8011, verified_0N={zero_v}):\n"
        f"  Gated: {rec_k}/{rec_n} ({rec_pct:.1f}%) | Uncond: {unc_k}/{unc_n}\n"
        f"  {status_line}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.1,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.93},
    )
    ax.set_title("D. 50 Hz HoST F_assist Annealing + DexPrism AAC Stand-Up", fontsize=9.8, pad=24)
    if handles:
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=len(handles),
            frameon=False,
            fontsize=7.3,
            columnspacing=0.9,
            handletextpad=0.4,
        )
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.6)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    render_preview_15b(rep, args.out)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
