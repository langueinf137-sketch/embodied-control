#!/usr/bin/env python3
"""Generate crisp, non-overlapping publication-grade Phase 8A preview figure (< 1 MB).

Panels:
  A. StackCube-v1 Solved Rate across Clean ID / Visual OOD / Partial Occlusion / Pooled (n=144) + BG-Swap Stress (n=24):
     Phase 7A-2 Global-192D (SplitDistill-v7) vs Phase 8A 3 Motion-Spatial + CALI + ACT-EMA Arms.
  B. Pooled 3-Domain (n=144) 5-Stage Precision Progression (Reach -> Grasp -> Lift -> <3cm -> Stacked Solved)
     + Clean ID Best-Arm 5-Stage Pill.
  C. Dec 2026 Anti-Background-Override Audit on Held-Out Val Forks (seeds < 8000):
     `Act-to-BG SNR` (higher = better) & `Fork-Rank Preservation (Spearman rho)` across P7A Global-192D,
     DINOv2 Appearance `phi` vs Motion `Delta_phi`, and P8A Learned `h_spatial` / `CALI Delta_h`.
  D. Controlled Inference Ablation on Best Arm — Clean ID (n=48) 5-Stage Funnel:
     `replan=2 (no EMA)` vs `replan=1 (no EMA)` vs `replan=1 + ACT-EMA`.
  E. Controlled Inference Ablation on Best Arm — Clean ID / Occlusion / Pooled (n=96) Solved & Final Dist (cm).
  F. Split: F1 Pure-Model Dual Latency (step / replan ms) + F2 Host 1 Hz VRAM Telemetry Trace (GPU0 < 300 MiB, GPU2 Excl.).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


ARMS_P8A: List[Tuple[str, str, str]] = [
    ("p8a_spatial_only_v8", "A0: Spatial-Only (No JEPA)", "#64748b"),
    ("p8a_spatial_standalone_v8", "A1: Spatial + Standalone-v7", "#2563eb"),
    ("p8a_spatial_split_distill_v8", "A2: Spatial + SplitDistill-v7", "#10b981"),
]

ABL_MODES: List[Tuple[str, str, str]] = [
    ("replan2_no_ema", "replan=2 (no EMA)", "#f59e0b"),
    ("replan1_no_ema", "replan=1 (no EMA)", "#ef4444"),
    ("replan1_act_ema", "replan=1 + ACT-EMA", "#10b981"),
]

STAGES_5: List[Tuple[str, str]] = [
    ("reached_cube_rate", "Reach"),
    ("grasped_cube_rate", "Grasp"),
    ("lifted_cube_rate", "Lift"),
    ("near_stack_under_3cm_rate", "<3cm"),
    ("solved_rate", "Solved"),
]


def _fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def _stage_vals_pct(rec: Dict[str, Any]) -> List[float]:
    fn = rec["funnel"]
    out = []
    for k, _ in STAGES_5:
        if k == "near_stack_under_3cm_rate":
            out.append(float(rec.get("near_stack_under_3cm_rate", 0.0)) * 100.0)
        else:
            out.append(float(fn[k]) * 100.0)
    return out


def _annotate_bars(ax, bars, fmt: str = "{:.1f}", fontsize: float = 6.0, dy: float = 1.2, dx: float = 0.0, color: str = "#0f172a") -> None:
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0 + dx,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color=color,
        )


def _load_vram_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not csv_path or not csv_path.is_file():
        return np.zeros(1), np.zeros(1), np.zeros(1)
    g0, g2 = [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                g0.append(float(row["gpu0_mib"]))
                g2.append(float(row["gpu2_mib"]))
            except Exception:
                pass
    if not g0:
        return np.zeros(1), np.zeros(1), np.zeros(1)
    t_min = np.arange(len(g0), dtype=np.float64) / 60.0
    return t_min, np.asarray(g0), np.asarray(g2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 8A Publication-Grade Preview Chart")
    ap.add_argument("--report-8a", type=Path, required=True)
    ap.add_argument("--vram-summary", type=Path, default=None)
    ap.add_argument("--vram-csv", type=Path, default=None)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    r = json.loads(args.report_8a.read_text(encoding="utf-8"))
    vram = json.loads(args.vram_summary.read_text(encoding="utf-8")) if (args.vram_summary and args.vram_summary.is_file()) else None
    t_min, g0_arr, g2_arr = _load_vram_csv(args.vram_csv) if args.vram_csv else (np.zeros(1), np.zeros(1), np.zeros(1))

    ev = r["eval_by_domain_n48"]
    p144 = r["pooled_3domains_n144"]
    abl = r["inference_ablation_best_arm"]
    bg_audit = r.get("anti_bg_override_fork_audit")
    bg_stress = r.get("bg_swap_stress_probe_n24")
    vs7 = r.get("vs_phase7a2_global192d")
    has_p7 = vs7 is not None
    p7_ref = vs7["phase7a2_reference"] if has_p7 else None
    p7_arm = "stackcube_p7_split_distill_v7"
    best_a = abl["best_arm"]
    best_short = best_a.replace("p8a_", "").replace("_v8", "")

    plt.rcParams.update({
        "font.size": 8.1,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.6, 10.9), dpi=135)
    fig.patch.set_facecolor("white")
    outer = gridspec.GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.23, left=0.045, right=0.985, top=0.912, bottom=0.068)

    # ---------------- Panel A: Solved Rate Across Domains + Pooled (n=144) ----------------
    ax = fig.add_subplot(outer[0, 0])
    dom_groups = [
        ("clean_id", "Clean ID\n(n=48)"),
        ("visual_ood", "Visual OOD\n(n=48)"),
        ("partial_occlusion", "Occlusion\n(n=48)"),
        ("pooled", "Pooled\n(n=144)"),
    ]
    x_g = np.arange(len(dom_groups))
    w_a = 0.20 if has_p7 else 0.25
    max_a = 10.0

    if has_p7:
        p7_sr = [
            p7_ref["by_domain_n48"]["clean_id"][p7_arm]["success_rate"] * 100.0,
            p7_ref["by_domain_n48"]["visual_ood"][p7_arm]["success_rate"] * 100.0,
            p7_ref["by_domain_n48"]["partial_occlusion"][p7_arm]["success_rate"] * 100.0,
            p7_ref["pooled_n144"][p7_arm]["success_rate"] * 100.0,
        ]
        b7 = ax.bar(
            x_g - 1.5 * w_a, p7_sr, width=w_a, color="#ef4444", alpha=0.55,
            hatch="//", edgecolor="#991b1b", linewidth=0.7, label="P7A-2 Global-192D (SplitDistill)",
        )
        _annotate_bars(ax, b7, fmt="{:.1f}", fontsize=5.5, dy=1.2, color="#991b1b")
        max_a = max(max_a, max(p7_sr))

    for i, (ak, albl, acol) in enumerate(ARMS_P8A):
        vals = [
            (p144["arms"][ak]["success_rate"] if dk == "pooled" else ev[dk][ak]["success_rate"]) * 100.0
            for dk, _ in dom_groups
        ]
        max_a = max(max_a, max(vals))
        off = (i - 0.5) * w_a if has_p7 else (i - 1) * w_a
        bars = ax.bar(x_g + off, vals, width=w_a, color=acol, alpha=0.92, label=albl)
        for j_dom, b in enumerate(bars):
            h = b.get_height()
            # Stagger low-height Visual OOD labels vertically so adjacent 0.0 / 2.1 / 0.0 / 0.0 never collide
            dy_j = 1.2
            if j_dom == 1 and h < 6.0:
                dy_j = 6.2 if (i % 2 == 0) else 1.2
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h + dy_j,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.5 if j_dom == 1 else 6.0,
                fontweight="bold",
                color="#0f172a",
            )

    ylim_a = max(55.0, min(142.0, max_a * 1.52 + 22.0))
    ax.set_ylim(0, ylim_a)
    if has_p7:
        p_best_p7 = vs7["paired_pooled_n144"][f"{best_a}__vs__{p7_arm}"]["mcnemar_exact_p_2sided"]
        dsr_best_p7 = vs7["paired_pooled_n144"][f"{best_a}__vs__{p7_arm}"]["sr_diff_pct_pts"]
        p_a2_a0 = p144["paired_stats_n144"]["p8a_spatial_only_v8__vs__p8a_spatial_split_distill_v8"]["mcnemar_exact_p_2sided"]
        p_a1_a0 = p144["paired_stats_n144"]["p8a_spatial_only_v8__vs__p8a_spatial_standalone_v8"]["mcnemar_exact_p_2sided"]
        bg_line = ""
        if bg_stress:
            bs_sr = bg_stress["bg_swap_stress_n24"]["success_rate"] * 100.0
            cl_sr = bg_stress["clean_id_n24_sr"] * 100.0
            bg_line = f"\nBG-Swap Stress (n=24): {bs_sr:.1f}% vs Clean {cl_sr:.1f}% (Ret={bg_stress['task_retention_vs_clean_pct']:.0f}%)"
        note_a = (
            f"Pooled n=144 Exact McNemar: {best_short} vs P7A-2 {dsr_best_p7:+.1f}pp (p={_fmt_p(p_best_p7)})\n"
            f"A1 vs A0 p={_fmt_p(p_a1_a0)} | A2 vs A0 p={_fmt_p(p_a2_a0)}{bg_line}"
        )
        ax.text(
            0.50, 0.77, note_a, transform=ax.transAxes, ha="center", va="center", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", alpha=0.95),
        )
    ax.set_xticks(x_g)
    ax.set_xticklabels([dl for _, dl in dom_groups], fontsize=8.0)
    ax.set_ylabel("StackCube-v1 Solved Rate (%)")
    ax.set_title("A. Solved Rate: P7A-2 Global-192D vs P8A Motion-Spatial+ACT-EMA")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), fontsize=5.7, ncol=2, framealpha=0.95, columnspacing=0.7)

    # ---------------- Panel B: Pooled 3-Domain (n=144) 5-Stage Precision Funnel ----------------
    ax = fig.add_subplot(outer[0, 1])
    x_s = np.arange(len(STAGES_5))
    w_s = 0.20 if has_p7 else 0.25
    max_b = 10.0

    if has_p7:
        p7_p_rec = dict(p7_ref["pooled_n144"][p7_arm])
        p7_p_rec["near_stack_under_3cm_rate"] = float(
            np.mean([p7_ref["by_domain_n48"][d][p7_arm]["near_stack_under_3cm_rate"] for d in ("clean_id", "visual_ood", "partial_occlusion")])
        )
        v7_po = _stage_vals_pct(p7_p_rec)
        b7 = ax.bar(
            x_s - 1.5 * w_s, v7_po, width=w_s, color="#ef4444", alpha=0.55,
            hatch="//", edgecolor="#991b1b", linewidth=0.7, label="P7A-2 Global-192D",
        )
        _annotate_bars(ax, b7, fmt="{:.0f}", fontsize=5.6, dy=1.2, color="#991b1b")
        max_b = max(max_b, max(v7_po))

    for i, (ak, albl, acol) in enumerate(ARMS_P8A):
        vals = _stage_vals_pct(p144["arms"][ak])
        max_b = max(max_b, max(vals))
        off = (i - 0.5) * w_s if has_p7 else (i - 1) * w_s
        bars = ax.bar(x_s + off, vals, width=w_s, color=acol, alpha=0.92, label=albl.split(":")[0])
        _annotate_bars(ax, bars, fmt="{:.0f}", fontsize=5.8, dy=1.2)

    cl_best = ev["clean_id"][best_a]
    cl_vals = _stage_vals_pct(cl_best)
    ax.text(
        0.50, 0.80,
        f"Clean ID Best ({best_short}, n=48): R={cl_vals[0]:.0f}% G={cl_vals[1]:.0f}% "
        f"L={cl_vals[2]:.0f}% <3cm={cl_vals[3]:.0f}% Solved={cl_vals[4]:.1f}%",
        transform=ax.transAxes, ha="center", va="center", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#93c5fd", alpha=0.95),
    )
    ax.set_xticks(x_s)
    ax.set_xticklabels([sl for _, sl in STAGES_5], fontsize=8.0)
    ax.set_ylim(0, max(125.0, max_b + 34.0))
    ax.set_ylabel("Rate (% of n=144 Pooled 3-Domain Blind)")
    ax.set_title("B. Pooled n=144 5-Stage Funnel (Reach -> Grasp -> Lift -> <3cm -> Solved)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), fontsize=6.0, ncol=4, framealpha=0.95, columnspacing=0.6)

    # ---------------- Panel C: Dec 2026 Anti-Background-Override Audit (Val Forks < 8000) ----------------
    ax = fig.add_subplot(outer[0, 2])
    if bg_audit and "representations" in bg_audit:
        reps = bg_audit["representations"]
        rep_order = [
            ("dinov2_raw_phi_appearance", "DINOv2\nphi (App)", "#94a3b8"),
            ("dinov2_raw_delta_phi_motion", "MotionJEPA\nDelta-phi", "#0ea5e9"),
            ("p7a_global192d_standalone_v7", "P7A Glob\nStand-v7", "#f87171"),
            ("p7a_global192d_split_distill_v7", "P7A Glob\nSplitD-v7", "#dc2626"),
            (f"{best_a}__h_spatial", "P8A A0\nh_spatial", "#64748b"),
            (f"{best_a}__cali_delta_h", "P8A A0\nCALI Dh", "#10b981"),
            ("p8a_spatial_standalone_v8__cali_delta_h", "P8A A1\nCALI Dh*", "#2563eb"),
        ]
        rep_order = [it for it in rep_order if it[0] in reps]
        x_r = np.arange(len(rep_order))
        snr_vals = [float(reps[k]["act_to_bg_snr_bg12"]) for k, _, _ in rep_order]
        rho_vals = [float(reps[k]["fork_dist_spearman_clean_vs_bg1"]) for k, _, _ in rep_order]
        match_vals = [float(reps[k]["cross_bg_within_fork_match_rate"]) * 100.0 for k, _, _ in rep_order]
        cols = [c for _, _, c in rep_order]

        bars_c = ax.bar(x_r, snr_vals, width=0.58, color=cols, alpha=0.90)
        ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=0.9, zorder=2, label="SNR = 1.0 (BG = Action)")
        max_snr = max(snr_vals) if snr_vals else 2.0
        for b, sv, rv, mv in zip(bars_c, snr_vals, rho_vals, match_vals):
            y_txt = sv + max_snr * 0.03
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                y_txt,
                f"{sv:.2f}x\nρ={rv:.2f}\n{mv:.0f}%",
                ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#0f172a",
            )
        ax.set_xticks(x_r)
        ax.set_xticklabels([lbl for _, lbl, _ in rep_order], fontsize=6.1)
        ax.set_ylim(0, max(2.4, max_snr * 1.54))
        ax.set_ylabel("Act-to-BG SNR (bg1/bg2) ↑")
        ax.set_title(f"C. Anti-BG-Override Audit (n={bg_audit['num_val_forks']} Val Forks; Bar=SNR bg1/bg2, ρ=clean/bg1)")
        ax.legend(loc="upper left", fontsize=5.8, framealpha=0.95)
    else:
        ax.text(0.5, 0.5, "No BG-override fork audit data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("C. Anti-BG-Override Audit")

    # ---------------- Panel D: Ablation — Clean ID (n=48) 5-Stage Funnel ----------------
    ax = fig.add_subplot(outer[1, 0])
    w_d = 0.26
    max_d = 10.0
    for i, (mk, mlbl, mcol) in enumerate(ABL_MODES):
        vals = _stage_vals_pct(abl["by_domain_n48"]["clean_id"][mk])
        max_d = max(max_d, max(vals))
        bars = ax.bar(x_s + (i - 1) * w_d, vals, width=w_d - 0.015, color=mcol, alpha=0.92, label=mlbl)
        _annotate_bars(ax, bars, fmt="{:.0f}", fontsize=6.0, dy=1.2)

    pw_cl = abl["pairwise_by_domain_n48"]["clean_id"]
    p_ema_vs_r1 = pw_cl["replan1_no_ema__vs__replan1_act_ema"]
    p_ema_vs_r2 = pw_cl["replan2_no_ema__vs__replan1_act_ema"]
    box_d = (
        f"Clean ID Ablation ({best_short}, n=48, Exact McNemar):\n"
        f"ACT-EMA vs rep=1(no EMA): {-p_ema_vs_r1['sr_diff_pct_pts']:+.1f}pp (p={_fmt_p(p_ema_vs_r1['mcnemar_exact_p_2sided'])})\n"
        f"ACT-EMA vs rep=2(no EMA): {-p_ema_vs_r2['sr_diff_pct_pts']:+.1f}pp (p={_fmt_p(p_ema_vs_r2['mcnemar_exact_p_2sided'])})"
    )
    ax.set_ylim(0, max(128.0, max_d + 36.0))
    ax.text(
        0.50, 0.79, box_d, transform=ax.transAxes, ha="center", va="center", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#93c5fd", alpha=0.95),
    )
    ax.set_xticks(x_s)
    ax.set_xticklabels([sl for _, sl in STAGES_5], fontsize=8.0)
    ax.set_ylabel("Rate (% of n=48 Clean ID)")
    ax.set_title(f"D. Inference Ablation (Clean ID, {best_short}): EMA vs No-EMA")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), fontsize=5.9, ncol=3, framealpha=0.95, columnspacing=0.6)

    # ---------------- Panel E: Ablation — Clean / Occlusion / Pooled (n=96) + Dedicated twinx Dist (cm) ----------------
    ax = fig.add_subplot(outer[1, 1])
    ax_e2 = ax.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.spines["right"].set_visible(True)
    ax_e2.spines["right"].set_color("#475569")

    e_groups = [
        ("clean_id", "Clean ID\nSolved (%)"),
        ("partial_occlusion", "Occlusion\nSolved (%)"),
        ("pooled96", "Pooled n=96\nSolved (%)"),
        ("dist96", "Pooled n=96\nDist (cm ↓)"),
    ]
    x_e = np.arange(len(e_groups))
    x_sr = x_e[:3]
    x_dist = x_e[3]
    w_e = 0.26
    max_sr_e = 10.0
    max_dist_e = 10.0
    p96 = abl["pooled_clean_plus_occ_n96"]
    for i, (mk, mlbl, mcol) in enumerate(ABL_MODES):
        sr_vals = [
            abl["by_domain_n48"]["clean_id"][mk]["success_rate"] * 100.0,
            abl["by_domain_n48"]["partial_occlusion"][mk]["success_rate"] * 100.0,
            p96["modes"][mk]["success_rate"] * 100.0,
        ]
        dist_cm = p96["modes"][mk]["mean_final_cube_to_goal_dist_m"] * 100.0
        max_sr_e = max(max_sr_e, max(sr_vals))
        max_dist_e = max(max_dist_e, dist_cm)
        bars_sr = ax.bar(x_sr + (i - 1) * w_e, sr_vals, width=w_e - 0.015, color=mcol, alpha=0.92, label=mlbl)
        _annotate_bars(ax, bars_sr, fmt="{:.1f}", fontsize=5.8, dy=1.4)
        bar_d = ax_e2.bar(
            [x_dist + (i - 1) * w_e], [dist_cm], width=w_e - 0.015,
            color=mcol, alpha=0.58, hatch="///", edgecolor="#1e293b", linewidth=0.7,
        )
        _annotate_bars(ax_e2, bar_d, fmt="{:.1f}", fontsize=5.8, dy=0.7, color="#1e293b")

    ax.axvline(2.5, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.8)
    pw_96 = p96["paired_stats_n96"]
    st_r1 = pw_96["replan1_no_ema__vs__replan1_act_ema"]
    st_r2 = pw_96["replan2_no_ema__vs__replan1_act_ema"]
    box_e = (
        f"Pooled n=96 (Clean+Occ) Paired Stats ({best_short}):\n"
        f"ACT-EMA vs rep=1: SR {-st_r1['sr_diff_pct_pts']:+.1f}pp (mc p={_fmt_p(st_r1['mcnemar_exact_p_2sided'])}) | "
        f"dist t p={_fmt_p(st_r1['dist_paired_t_p'])}\n"
        f"ACT-EMA vs rep=2: SR {-st_r2['sr_diff_pct_pts']:+.1f}pp (mc p={_fmt_p(st_r2['mcnemar_exact_p_2sided'])}) | "
        f"dist t p={_fmt_p(st_r2['dist_paired_t_p'])}"
    )
    ax.set_ylim(0, max(78.0, min(140.0, max_sr_e * 1.56 + 18.0)))
    ax_e2.set_ylim(0, max(38.0, max_dist_e * 1.95))
    ax_e2.grid(False)
    ax.text(
        0.50, 0.78, box_e, transform=ax.transAxes, ha="center", va="center", fontsize=5.7,
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", alpha=0.95),
    )
    ax.set_xticks(x_e)
    ax.set_xticklabels([gl for _, gl in e_groups], fontsize=7.6)
    ax.set_ylabel("Solved Rate (% ↑, Left Solid Bars)")
    ax_e2.set_ylabel("Final Dist (cm ↓, Right Hatched Bars)", color="#334155")
    ax.set_title("E. Ablation Summary: Solved % (Left) & Pooled Dist cm (Right)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), fontsize=5.8, ncol=3, framealpha=0.95, columnspacing=0.6)

    # ---------------- Panel F (Split): F1 Dual Latency + F2 1 Hz Host VRAM Trace ----------------
    inner_f = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 2], height_ratios=[1.05, 1.0], hspace=0.46)

    ax_f1 = fig.add_subplot(inner_f[0])
    lat_labels, step_ms, rep_ms = [], [], []
    if has_p7:
        lat_labels.append("P7A-2\nGlob192")
        step_ms.append(float(p7_ref["pooled_n144"][p7_arm]["mean_step_latency_ms"]))
        rep_ms.append(float(p7_ref["pooled_n144"][p7_arm]["mean_replan_latency_ms"]))
    for ak, short in (
        ("p8a_spatial_only_v8", "P8A A0\nSpatOnly"),
        ("p8a_spatial_standalone_v8", "P8A A1\n+Stand"),
        ("p8a_spatial_split_distill_v8", "P8A A2\n+SplitD"),
    ):
        lat_labels.append(short)
        step_ms.append(float(p144["arms"][ak]["mean_step_latency_ms"]))
        rep_ms.append(float(p144["arms"][ak]["mean_replan_latency_ms"]))
    lat_labels.append("Best\nrep=2")
    step_ms.append(float(p96["modes"]["replan2_no_ema"]["mean_step_latency_ms"]))
    rep_ms.append(float(p96["modes"]["replan2_no_ema"]["mean_replan_latency_ms"]))

    x_l = np.arange(len(lat_labels))
    w_l = 0.36
    bl1 = ax_f1.bar(x_l - w_l / 2, step_ms, width=w_l, color="#2563eb", alpha=0.90, label="Amortized Step (ms)")
    bl2 = ax_f1.bar(x_l + w_l / 2, rep_ms, width=w_l, color="#0ea5e9", alpha=0.80, label="Replan Step (ms)")
    _annotate_bars(ax_f1, bl1, fmt="{:.1f}", fontsize=5.7, dy=0.8)
    _annotate_bars(ax_f1, bl2, fmt="{:.1f}", fontsize=5.7, dy=0.8)
    ax_f1.set_xticks(x_l)
    ax_f1.set_xticklabels(lat_labels, fontsize=6.9)
    ax_f1.set_ylim(0, max(rep_ms + step_ms) * 1.44 + 4.0)
    ax_f1.set_ylabel("Latency (ms)")
    ax_f1.set_title("F1. Pure-Model Dual Latency (cuda.synchronize, pert. outside timer)")
    ax_f1.legend(loc="upper right", fontsize=5.9, ncol=2, framealpha=0.95)

    ax_f2 = fig.add_subplot(inner_f[1])
    if len(g0_arr) > 1:
        ax_f2.plot(t_min, g2_arr / 1024.0, color="#2563eb", linewidth=1.2, label=f"GPU 2 (Exclusive, peak={int(np.max(g2_arr))} MiB)")
        ax_f2.plot(t_min, g0_arr / 1024.0, color="#10b981", linewidth=1.2, label=f"GPU 0 (Desktop, peak={int(np.max(g0_arr))} MiB)")
        ax_f2.axhline(300.0 / 1024.0, color="#dc2626", linestyle="--", linewidth=0.9, label="GPU 0 Guardrail (300 MiB)")
        ax_f2.set_xlabel("Elapsed Wall Time (min)", fontsize=7.4)
        ax_f2.set_ylabel("VRAM (GiB)", fontsize=7.4)
        ax_f2.set_ylim(0, max(2.0, float(np.max(g2_arr)) / 1024.0 * 1.42))
    else:
        g0_pk = vram["gpu0_desktop_peak_mib"] if vram else 0
        g2_pk = vram["gpu2_peak_mib"] if vram else 0
        ax_f2.bar([0, 1], [g0_pk, g2_pk], color=["#10b981", "#2563eb"], width=0.5)
        ax_f2.axhline(300.0, color="#dc2626", linestyle="--", linewidth=0.9, label="GPU 0 Guardrail (300 MiB)")
        ax_f2.set_xticks([0, 1])
        ax_f2.set_xticklabels(["GPU 0 Desktop", "GPU 2 Exclusive"])
        ax_f2.set_ylabel("Peak VRAM (MiB)")
    g0_pk_s = f"{vram['gpu0_desktop_peak_mib']}" if vram else f"{int(np.max(g0_arr))}"
    g2_pk_s = f"{vram['gpu2_peak_mib']}" if vram else f"{int(np.max(g2_arr))}"
    ax_f2.set_title(
        f"F2. 1Hz VRAM Trace (GPU0={g0_pk_s}MiB<300 | GPU2={g2_pk_s}MiB | GPU1 Untouched)",
        fontsize=8.3,
    )
    ax_f2.legend(loc="upper right", fontsize=5.7, framealpha=0.95)

    fig.suptitle(
        "Phase 8A: StackCube-v1 Pure-Vision Breakthrough — MotionJEPA Delta-phi + 16x16 Soft-Argmax + 80-Tok Cross-Attn + CALI Pure-Delta IDM + ACT-EMA | "
        "Zero-Aug | Blind 8000..8047 | Zero Goal Coords",
        fontsize=9.7,
        fontweight="bold",
        y=0.972,
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=135)
    plt.close(fig)
    kb = args.out_png.stat().st_size / 1024.0
    print(f"[make_phase8a_preview] Saved {args.out_png} ({kb:.1f} KB)")
    assert kb < 1024.0, f"Preview PNG exceeded 1 MB: {kb:.1f} KB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
