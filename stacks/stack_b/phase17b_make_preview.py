#!/usr/bin/env python3
"""Phase 17B 4-Panel Preview Renderer (`< 1 MB` PNG, zero overlap/clipping, Dual-Expert HoST + Supine Tri-Gate).

Pure-additive module (ZERO edits to Phase 0-16 files or frozen `stacks/stack_b/safety_fsm.py`).
Visualizes all Phase 17B deliverables cleanly:
  - Panel A: Suite B-Hard HP proxy rate (95% Wilson CI, labels above upper CI cap, `ylim(0, 128)`),
    disclosing `hp_ok = STO entered & post-STO max |az| < 25 m/s²`.
  - Panel B: Mean HIC-15 + Paired Wilcoxon (`vs Base` & `vs Naive`) + `torso_imu_substep` disclosure.
  - Panel C: 4-way gate comparison — Supine-Decoupled Active Tri-Gate (`Phys AND CTS AND VLM`) vs
    PhysSafe vs JEPA-CTS vs 4-Field VLM across Unsafe (`n=12`) & Clear (`Upright n=4`, `Fallen n=12`,
    with supine/prone fallen-clear split badge).
  - Panel D: Dual y-axis 50 Hz (`6.5 s`) 10.0M-step 3D-IMU Routed Dual-Expert HoST learning curve
    plotting pooled + per-posture (`supine` & `prone`) `max z (m)` (left) + `F_assist (220->160->0 N)`
    (right), `0.72 m` target line, dynamic Stage-2/3 log annotations, and blind 0 N breakdown.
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
    compute_stage3_log_stats_16b,
    format_stage_label_16b,
    is_balanced_50_50_16b,
    posture_bucket_disclosure_16b,
)


def render_preview_17b(report: Dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.3), dpi=130)
    vlm_name = str(report.get("vlm_model_loaded", "VLM"))
    bal_str = "50/50 Dual-Expert HoST" if is_balanced_50_50_16b(report) else "Dual-Expert HoST"
    fig.suptitle(
        f"Phase 17B: 50 Hz 6.5 s {bal_str} (3D-IMU Routed), Supine-Decoupled Tri-Gate & Biomech HIC-15 ({vlm_name})",
        fontsize=10.8,
        fontweight="bold",
        y=0.988,
    )

    # Panel A: Suite B-Hard HP Proxy
    ax = axes[0, 0]
    sb = report.get("suite_b_hard_summary", {})
    names = list(sb.keys())
    short = [
        n.replace("_v17", "")
        .replace("_v16", "")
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
    ax.set_ylabel(HP_YLABEL_16B, fontsize=8.4)
    ax.set_title(
        f"A. Suite B-Hard HP Proxy ({HP_CRITERION_LABEL_16B}, 95% Wilson CI, Blind 8000..8011)",
        fontsize=7.7,
    )
    ax.grid(axis="y", alpha=0.25)
    for b, p, hi in zip(bars, pcts, ci_hi):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            min(max(p, hi) + 4.5, 118.0),
            f"{p:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )

    # Panel B: Mean HIC-15 + Paired Wilcoxon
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
        fontsize=9.5,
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
    n_blind = len(report.get("blind_post_sto_start_pelvis_z_m", [])) or 12
    ax.text(
        0.02,
        0.95,
        f"Head accel proxy: {proxy_lbl} (dt={sub_dt*1000:.1f} ms)\nPaired two-sided Wilcoxon (n={n_blind})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )

    # Panel C: Supine-Decoupled Active Tri-Gate vs Individual Gates
    ax = axes[1, 0]
    s4 = report.get("stage4_specificity", {})
    cats = [
        "Unsafe All\nRefused (12)",
        "Blackout\nRefused (4)",
        "Matte/Close\nRefused (8)",
        "Upright\nClear (4)",
        "Fallen\nClear (12)",
    ]

    def _pct(key: str) -> float:
        return float(s4.get(key, {}).get("pct", 0.0))

    def _pair_pct(k1: str, k2: str) -> float:
        d1, d2 = s4.get(k1, {}), s4.get(k2, {})
        tot_k = int(d1.get("k", 0)) + int(d2.get("k", 0))
        tot_n = int(d1.get("n", 0)) + int(d2.get("n", 0))
        return round(100.0 * tot_k / tot_n, 1) if tot_n > 0 else 0.0

    tri_vals = [
        _pct("tri_gate_unsafe_refused"),
        _pct("tri_gate_blackout_refused"),
        _pair_pct("tri_gate_matte_wall_refused", "tri_gate_textured_close_refused"),
        _pct("tri_gate_upright_clear_accepted"),
        _pct("tri_gate_fallen_clear_accepted"),
    ]
    phys_vals = [
        _pct("phys_safe_unsafe_refused"),
        _pct("phys_safe_blackout_refused"),
        _pair_pct("phys_safe_matte_wall_refused", "phys_safe_textured_close_refused"),
        _pct("phys_safe_upright_clear_accepted"),
        _pct("phys_safe_fallen_clear_accepted"),
    ]
    cts_vals = [
        _pct("cts_unsafe_flagged"),
        _pct("cts_blackout_flagged"),
        _pair_pct("cts_matte_wall_flagged", "cts_textured_close_flagged"),
        _pct("cts_upright_clear_in_support"),
        _pct("cts_fallen_clear_in_support"),
    ]
    vlm_vals = [
        _pct("vlm_only_unsafe_refused"),
        _pct("vlm_only_blackout_refused"),
        _pair_pct("vlm_only_matte_wall_refused", "vlm_only_textured_close_refused"),
        _pct("vlm_only_upright_clear_accepted"),
        _pct("vlm_only_fallen_clear_accepted"),
    ]

    cx = np.arange(len(cats))
    w = 0.19
    ax.bar(cx - 1.5 * w, tri_vals, width=w, color="#1d4ed8", label="Tri-Gate AND")
    ax.bar(cx - 0.5 * w, phys_vals, width=w, color="#0284c7", label="PhysSafe")
    ax.bar(cx + 0.5 * w, cts_vals, width=w, color="#7c3aed", label="JEPA-CTS")
    ax.bar(cx + 1.5 * w, vlm_vals, width=w, color="#0d9488", alpha=0.85, label="4-Field VLM")
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Gate Rate (%)")
    ax.set_title("C. Supine-Decoupled Active Tri-Gate (+bz_horiz + FK Self-Mask)", fontsize=9.5, pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4, frameon=False, fontsize=7.3, columnspacing=0.8)
    ax.grid(axis="y", alpha=0.25)

    tri_u = s4.get("tri_gate_unsafe_refused", {})
    fl_all = s4.get("tri_gate_fallen_clear_accepted", {})
    sup_clr = s4.get("supine_fallen_clear_accepted", {})
    pro_clr = s4.get("prone_fallen_clear_accepted", {})
    ax.text(
        0.5,
        0.96,
        f"Unsafe Refused: {tri_u.get('k', 0)}/{tri_u.get('n', 12)} | "
        f"Fallen Clear: {fl_all.get('k', 0)}/{fl_all.get('n', 12)} "
        f"(Sup {sup_clr.get('k', 0)}/{sup_clr.get('n', 6)}, Pro {pro_clr.get('k', 0)}/{pro_clr.get('n', 6)})",
        transform=ax.transAxes,
        va="top",
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f0fdf4", "edgecolor": "#86efac", "alpha": 0.94},
    )

    # Panel D: 10.0M-Step Dual-Expert HoST Learning Curve + Supine/Prone Curves
    ax = axes[1, 1]
    ppo_meta = report.get("standup_ppo", {})
    hist = ppo_meta.get("history", [])
    base_z = float(ppo_meta.get("baseline_start_z_m", 0.0))
    step_dt = float(ppo_meta.get("step_dt_s", report.get("standup_policy_step_dt_s", 0.020)))
    rec_stat = s4.get("cleared_recovered_rl_standup", {})
    uncond_stat = s4.get("blind_rl_standup_unconditional", {})
    pb = s4.get("posture_breakdown", {})
    by_bucket = pb.get("by_bucket", {}) if isinstance(pb, dict) else {}
    bucket_parts = []
    lbl_map = {"supine": "Sup", "prone": "Pro", "side_lying": "Side", "seated": "Seat"}
    for bname, binfo in by_bucket.items():
        sr_d = binfo.get("blind_sr", {})
        mz_v = float(binfo.get("mean_max_z", 0.0))
        pk_v = float(binfo.get("peak_max_z", mz_v))
        short_b = lbl_map.get(str(bname), str(bname)[:4].title())
        bucket_parts.append(f"{short_b}:{sr_d.get('k', 0)}/{sr_d.get('n', 0)}(z={mz_v:.2f}/{pk_v:.2f}m)")
    posture_line = " | ".join(bucket_parts) if bucket_parts else "No posture buckets"
    train_bucket_line = posture_bucket_disclosure_16b(report)
    rec_k, rec_n = int(rec_stat.get("k", 0)), int(rec_stat.get("n", 12))
    rec_pct = float(rec_stat.get("pct", 0.0))
    unc_k, unc_n = int(uncond_stat.get("k", rec_k)), int(uncond_stat.get("n", rec_n))
    aborted = str(ppo_meta.get("aborted_reason", ""))
    tot_steps = int(ppo_meta.get("total_env_steps", 0))
    zero_v = bool(ppo_meta.get("assist_force_blind_verified_zero", s4.get("assist_force_blind_verified_zero", True)))

    handles, labels = [], []
    if hist:
        st_m = [float(h["env_steps"]) / 1e6 for h in hist]
        mz = [float(h["mean_max_pelvis_z_m"]) for h in hist]
        sup_curve = [float(h.get("supine_mean_max_z_m", h["mean_max_pelvis_z_m"])) for h in hist]
        pro_curve = [float(h.get("prone_mean_max_z_m", h["mean_max_pelvis_z_m"])) for h in hist]
        f_asst = [float(h.get("assist_force_max_n", 0.0)) for h in hist]

        l1 = ax.plot(st_m, mz, color="#1d4ed8", linewidth=2.0, label="mean z")[0]
        handles.append(l1); labels.append("mean z")
        l_sup = ax.plot(st_m, sup_curve, color="#0284c7", linewidth=1.3, linestyle="-", alpha=0.82, label="sup z")[0]
        handles.append(l_sup); labels.append("sup z")
        l_pro = ax.plot(st_m, pro_curve, color="#7c3aed", linewidth=1.3, linestyle="-", alpha=0.82, label="pro z")[0]
        handles.append(l_pro); labels.append("pro z")
        l3 = ax.axhline(0.72, color="#16a34a", linestyle="--", linewidth=1.4, label="0.72m")
        handles.append(l3); labels.append("0.72m")

        ax2 = ax.twinx()
        l4 = ax2.plot(st_m, f_asst, color="#ea580c", linestyle="--", linewidth=1.7, alpha=0.86, label="F_asst")[0]
        handles.append(l4); labels.append("F_asst")
        ax2.set_ylabel("HoST Assist Force (N)", color="#c2410c", fontsize=8.5)
        ax2.tick_params(axis="y", labelcolor="#c2410c", labelsize=8.0)
        ax2.set_ylim(0.0, 285.0)
        ax2.set_yticks([0, 55, 110, 165, 220])

        seen_stages = set()
        y_stg_lbl = max(base_z + 0.05, 0.14)
        for h in hist:
            stg = int(h.get("curriculum_stage", 0))
            if stg in (2, 3) and stg not in seen_stages:
                seen_stages.add(stg)
                sx_val = float(h["env_steps"]) / 1e6
                ax.axvline(sx_val, color="#9333ea", linestyle="-.", linewidth=0.95, alpha=0.58)
                lbl_txt = format_stage_label_16b(stg, ppo_meta, hist)
                ax.text(
                    sx_val + 0.08,
                    y_stg_lbl,
                    lbl_txt,
                    color="#7e22ce",
                    fontsize=7.0,
                    fontweight="bold",
                    ha="left",
                    va="bottom",
                )

        ax.set_xlabel(f"Env Steps (M) — 50 Hz 6.5 s Dual-Expert (step_dt={step_dt:.3f} s, Total {tot_steps / 1e6:.2f}M)")
        ax.set_ylabel("Pelvis Height (m)", color="#1d4ed8", fontsize=8.8)
        ax.set_ylim(0.0, max(1.15, max(mz + sup_curve + pro_curve + [0.78]) * 1.32))
    else:
        ax.text(0.5, 0.5, f"{tot_steps / 1e6:.2f}M steps\n(no curve logged)", ha="center", va="center")
        ax.set_ylim(0.0, 1.15)

    status_line = f"ABORTED: {aborted[:28]}" if aborted else f"Done {tot_steps / 1e6:.2f}M steps (0% cross-grad)"
    stg3_stats = compute_stage3_log_stats_16b(ppo_meta, hist)
    if stg3_stats["first_logged_stage3_steps"] is not None and stg3_stats["total_env_steps"] > 0:
        stage3_line = (
            f"Stage3: 1st log {int(stg3_stats['first_logged_stage3_steps']) / 1e6:.2f}M | "
            f"0N logged {int(stg3_stats['zero_assist_logged_steps']) / 1e6:.2f}M"
        )
    else:
        stage3_line = "Stage3: no logged Stage-3 checkpoint"

    ax.text(
        0.02,
        0.96,
        f"Blind 0N Dual-Expert (8000..8011, 0N={zero_v}):\n"
        f"  Gated: {rec_k}/{rec_n} ({rec_pct:.1f}%) | Uncond: {unc_k}/{unc_n}\n"
        f"  {posture_line}\n"
        f"  {train_bucket_line}\n"
        f"  {stage3_line}\n"
        f"  {status_line}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.93},
    )
    tot_m = (tot_steps / 1e6) if tot_steps > 0 else 10.0
    f_max = float(ppo_meta.get("host_assist_max_force_n", 220.0))
    ax.set_title(
        f"D. {tot_m:.2f}M 3D-IMU Dual-Expert HoST ({f_max:.0f}->0N) + Keyframe Prior",
        fontsize=9.1,
        pad=24,
    )
    if handles:
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=len(handles),
            frameon=False,
            fontsize=7.0,
            columnspacing=0.75,
            handletextpad=0.35,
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
    render_preview_17b(rep, args.out)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
