#!/usr/bin/env python3
"""Generate crisp, non-overlapping 2x3 Phase 7A preview figure (<1 MB).

Panels:
  A. Phase 7A-1 vs Phase 6A View-Mismatch Cure: Pooled 4-Task SR across Clean / OOD / Occlusion / Grand (n=192 / n=576).
  B. Phase 7A-1 Per-Task 3-Domain Pooled SR across all 3 arms (n=144/task).
  C. Phase 7A-1 Dual-View S2 Teachers (Base vs Hand Val Fork Match across 4 tasks) + Latency/VRAM Summary.
  D. Phase 7A-2 StackCube-v1 Pure-Vision (0-Goal) Clean ID 4-Stage Funnel (n=48, replan=1) with Exact McNemar p.
  E. Phase 7A-2 StackCube-v1 Pooled 3-Domain 4-Stage Funnel (n=144, replan=1) with Exact McNemar p & Per-Domain Solved.
  F. Phase 7A-2 Clean ID Closed-Loop Servoing Ablation (replan_every=1 vs replan_every=2) on Top Arm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_P7A1 = [
    ("mt4_dv_standalone_v7", "Arm 1: Standalone-v7 (Zero-Aug)", "#64748b"),
    ("mt4_dv_split_distill_v7", "Arm 2: SplitDistill-v7 (Zero-Aug)", "#2563eb"),
    ("mt4_dv_split_distill_v7_photojitter", "Arm 3: SplitDistill-v7 + Jitter (±15%*)", "#10b981"),
]

ARM_P7A2 = [
    ("stackcube_p7_standalone_v7", "Arm 1: Standalone-v7 (Zero-Aug)", "#64748b"),
    ("stackcube_p7_split_distill_v7", "Arm 2: SplitDistill-v7 (Zero-Aug)", "#2563eb"),
    ("stackcube_p7_split_distill_v7_photojitter", "Arm 3: SplitDistill-v7 + Jitter (±15%*)", "#10b981"),
]

TASK_META = [
    ("PushCube-v1", "Push\n(0-goal)"),
    ("PullCube-v1", "Pull\n(0-goal)"),
    ("PickCube-v1", "Pick\n(19D)"),
    ("StackCube-v1", "Stack\n(0-goal)"),
]


def _fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7A 2x3 Publication-Grade Preview Chart")
    ap.add_argument("--report-7a1", type=Path, required=True)
    ap.add_argument("--report-7a2", type=Path, required=True)
    ap.add_argument("--vram-summary", type=Path, default=None)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    r1 = json.loads(args.report_7a1.read_text(encoding="utf-8"))
    r2 = json.loads(args.report_7a2.read_text(encoding="utf-8"))
    vram = json.loads(args.vram_summary.read_text(encoding="utf-8")) if (args.vram_summary and args.vram_summary.is_file()) else None

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.2), dpi=135)
    fig.patch.set_facecolor("white")

    # ---- Panel A: Phase 7A-1 Pooled 4-Task SR vs Phase 6A View-Mismatch Reference ----
    ax = axes[0, 0]
    p_dom = r1["pooled_by_domain_n192"]
    grand = r1["grand_pooled_n576"]
    p6_ref = r1.get("phase6a_reference")
    groups = [
        ("clean_id", "Clean ID\n(n=192)"),
        ("visual_ood", "Visual OOD\n(n=192)"),
        ("partial_occlusion", "Occlusion\n(n=192)"),
        ("grand", "Grand All\n(n=576)"),
    ]
    x_g = np.arange(len(groups))
    has_p6 = p6_ref is not None
    w = 0.20 if has_p6 else 0.25

    if has_p6:
        p6_vals = [
            p6_ref["by_domain_sr"]["clean_id"]["mt4_dualview_distilled_v6"] * 100.0,
            p6_ref["by_domain_sr"]["visual_ood"]["mt4_dualview_distilled_v6"] * 100.0,
            p6_ref["by_domain_sr"]["partial_occlusion"]["mt4_dualview_distilled_v6"] * 100.0,
            p6_ref["grand_n576_sr"]["mt4_dualview_distilled_v6"] * 100.0,
        ]
        bars_p6 = ax.bar(
            x_g - 1.5 * w, p6_vals, width=w, color="#ef4444", alpha=0.55,
            hatch="//", edgecolor="#991b1b", linewidth=0.7,
            label="P6A Distill-v6 (Base-Only Trap)",
        )
        for b in bars_p6:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, color="#991b1b")

    for a_i, (ak, albl, acol) in enumerate(ARM_P7A1):
        vals = [
            (grand["arms"][ak]["success_rate"] if gk == "grand" else p_dom[gk]["arms"][ak]["success_rate"]) * 100.0
            for gk, _ in groups
        ]
        off = (a_i - 0.5) * w if has_p6 else (a_i - 1) * w
        short_lbl = albl.replace("Arm 1: ", "A1 ").replace("Arm 2: ", "A2 ").replace("Arm 3: ", "A3 ")
        bars = ax.bar(x_g + off, vals, width=w, color=acol, alpha=0.92, label=short_lbl)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")

    # Place exact McNemar p-value boxes cleanly BELOW top 2-col legend and ABOVE tallest bar (43.8%)
    for g_i, (gk, _) in enumerate(groups):
        ps = grand["paired_stats_n576"] if gk == "grand" else p_dom[gk]["paired_stats_n192"]
        p21 = ps["mt4_dv_standalone_v7__vs__mt4_dv_split_distill_v7"]["mcnemar_exact_p_2sided"]
        p31 = ps["mt4_dv_standalone_v7__vs__mt4_dv_split_distill_v7_photojitter"]["mcnemar_exact_p_2sided"]
        ax.text(
            x_g[g_i], 68.0, f"A2vA1 p={_fmt_p(p21)}\nA3vA1 p={_fmt_p(p31)}",
            ha="center", va="top", fontsize=6.1,
            bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", alpha=0.94),
        )
    ax.set_xticks(x_g)
    ax.set_xticklabels([gl for _, gl in groups], fontsize=8.0)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Pooled 4-Task Solved Rate (%)")
    ax.set_title("A. 7A-1 Split-View Cure vs Phase 6A View-Mismatch Trap")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), fontsize=6.1, framealpha=0.95, ncol=2, columnspacing=0.8)

    # ---- Panel B: Phase 7A-1 Per-Task 3-Domain Pooled SR (All 3 Arms, n=144/task) ----
    ax = axes[0, 1]
    ev1 = r1["eval_matrix"]
    x_t = np.arange(len(TASK_META))
    w_b = 0.25
    for a_i, (ak, albl, acol) in enumerate(ARM_P7A1):
        task_vals = []
        for tk, _ in TASK_META:
            hits = sum(ev1[tk][dom][ak]["success_count"] for dom in ("clean_id", "visual_ood", "partial_occlusion"))
            tot = sum(ev1[tk][dom][ak]["num_episodes"] for dom in ("clean_id", "visual_ood", "partial_occlusion"))
            task_vals.append(100.0 * hits / max(tot, 1))
        bars = ax.bar(x_t + (a_i - 1) * w_b, task_vals, width=w_b, color=acol, alpha=0.90, label=albl)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x_t)
    ax.set_xticklabels([tl for _, tl in TASK_META], fontsize=8.2)
    ax.set_ylim(0, 74)
    ax.set_ylabel("3-Domain Pooled SR (% of n=144/task)")
    ax.set_title("B. 7A-1 Per-Task 3-Domain Pooled SR (All 3 Arms, n=144/task)")
    ax.legend(loc="upper right", fontsize=6.6, framealpha=0.95)

    # ---- Panel C: Dual-View S2 Teachers (Base vs Hand Val Fork Match) + Latency/VRAM ----
    ax = axes[0, 2]
    b_fk = r1["s2_teachers"]["base_camera_teacher"]["val_fork_match_by_task"]
    h_fk = r1["s2_teachers"]["hand_camera_teacher"]["val_fork_match_by_task"]
    w_c = 0.34
    b_vals = [b_fk[tk]["rate"] * 100.0 for tk, _ in TASK_META]
    h_vals = [h_fk[tk]["rate"] * 100.0 for tk, _ in TASK_META]
    bars_cb = ax.bar(x_t - w_c / 2, b_vals, width=w_c, color="#2563eb", alpha=0.88, label="Base-Cam Teacher (S2-Base)")
    bars_ch = ax.bar(x_t + w_c / 2, h_vals, width=w_c, color="#0ea5e9", alpha=0.88, label="Hand-Cam Teacher (S2-Hand)")
    ax.axhline(50.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Chance (50%)")
    for b in bars_cb:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    for b in bars_ch:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    a1_g = grand["arms"][ARM_P7A1[0][0]]
    a2_g = grand["arms"][ARM_P7A1[1][0]]
    a3_g = grand["arms"][ARM_P7A1[2][0]]
    b_ov = r1["s2_teachers"]["base_camera_teacher"]["val_fork_match_overall"]
    h_ov = r1["s2_teachers"]["hand_camera_teacher"]["val_fork_match_overall"]
    vram_str = (
        f"Host VRAM: GPU0={vram['gpu0_desktop_peak_mib']}MiB (<300 OK), GPU2={vram['gpu2_peak_mib']}MiB"
        if vram else "GPU2 Exclusive | 0.00 CU Colab"
    )
    info_txt = (
        f"Dual-Teacher Val Forks: Base {b_ov['hits']}/{b_ov['total']} ({b_ov['rate']*100:.2f}%) | "
        f"Hand {h_ov['hits']}/{h_ov['total']} ({h_ov['rate']*100:.2f}%)\n"
        f"7A-1 Pure-Model Lat (step/replan, rep=2): A1 {a1_g['mean_step_latency_ms']:.1f}/{a1_g['mean_replan_latency_ms']:.1f}ms | "
        f"A2 {a2_g['mean_step_latency_ms']:.1f}/{a2_g['mean_replan_latency_ms']:.1f}ms | "
        f"A3 {a3_g['mean_step_latency_ms']:.1f}/{a3_g['mean_replan_latency_ms']:.1f}ms\n"
        f"Inference Parity: 9,768,290 params (0 S2 test cost) | {vram_str}"
    )
    ax.text(
        0.5, 0.34, info_txt, transform=ax.transAxes, ha="center", va="center", fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#334155", alpha=0.96),
    )
    ax.set_xticks(x_t)
    ax.set_xticklabels([tl for _, tl in TASK_META], fontsize=8.2)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Teacher Val Fork Match (%)")
    ax.set_title("C. Dual-View S2 Teachers (Base & Hand) + Latency/VRAM")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=6.5, framealpha=0.95)

    # ---- Panel D: Phase 7A-2 StackCube-v1 Clean ID 4-Stage Funnel (n=48, replan=1) ----
    ax = axes[1, 0]
    ev2 = r2["eval_by_domain_n48"]
    pw_cl = r2["pairwise_by_domain_n48"]["clean_id"]["stackcube_p7_standalone_v7__vs__stackcube_p7_split_distill_v7"]["funnel_stage_stats"]
    stages = [
        ("reached_cube_rate", "Reach A"),
        ("grasped_cube_rate", "Grasp A"),
        ("lifted_cube_rate", "Lift A"),
        ("solved_rate", "Stacked\nSolved"),
    ]
    x_s = np.arange(len(stages))
    w_s = 0.25
    ax.axhline(2.08, color="#dc2626", linestyle="--", linewidth=1.0, zorder=2, label="Phase 6A 4-Task Ceiling (2.1%)")
    for a_i, (ak, albl, acol) in enumerate(ARM_P7A2):
        vals = [ev2["clean_id"][ak]["funnel"][fk] * 100.0 for fk, _ in stages]
        bars = ax.bar(x_s + (a_i - 1) * w_s, vals, width=w_s, color=acol, alpha=0.90, zorder=3, label=albl)
        for b in bars:
            h = b.get_height()
            y_txt = max(h + 1.4, 3.6) if h < 2.5 else (h + 1.3)
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                y_txt,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                zorder=5,
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.85) if h < 2.5 else None,
            )
    ax.text(
        0.50, 0.72,
        f"Clean ID A2 vs A1 Exact McNemar (n=48):\n"
        f"Reach +20.8pp (p={_fmt_p(pw_cl['reached_cube']['mcnemar_exact_p_2sided'])}) | "
        f"Grasp +16.7pp (p={_fmt_p(pw_cl['grasped_cube']['mcnemar_exact_p_2sided'])}) | "
        f"Lift +16.7pp (p={_fmt_p(pw_cl['lifted_cube']['mcnemar_exact_p_2sided'])})",
        transform=ax.transAxes, ha="center", va="center", fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd", alpha=0.95),
    )
    ax.set_xticks(x_s)
    ax.set_xticklabels([sl for _, sl in stages], fontsize=8.3)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Rate (% of n=48 Clean ID Blind StackCube-v1)")
    ax.set_title("D. 7A-2 StackCube-v1 Clean ID 4-Stage Funnel (100% Pure Vision, 0-Goal)")
    ax.legend(loc="upper right", fontsize=6.4, framealpha=0.95)

    # ---- Panel E: Phase 7A-2 Pooled 3-Domain 4-Stage Funnel (n=144/arm, replan=1) ----
    ax = axes[1, 1]
    p144 = r2["pooled_3domains_n144"]
    pw_144 = p144["paired_stats_n144"]["stackcube_p7_standalone_v7__vs__stackcube_p7_split_distill_v7"]["funnel_stage_stats"]
    w_e = 0.27
    for a_i, (ak, albl, acol) in enumerate(ARM_P7A2):
        vals = [p144["arms"][ak]["funnel"][fk] * 100.0 for fk, _ in stages]
        bars = ax.bar(x_s + (a_i - 1) * w_e, vals, width=w_e - 0.02, color=acol, alpha=0.90, label=albl.split(":")[0])
        dx_lbl = (-0.015 if a_i == 0 else (0.015 if a_i == 2 else 0.0))
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0 + dx_lbl,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=5.8,
                fontweight="bold",
            )
    sc_box = (
        f"Pooled n=144 A2 vs A1 Exact McNemar (Clean+OOD+Occ):\n"
        f"Reach +10.4pp (p={_fmt_p(pw_144['reached_cube']['mcnemar_exact_p_2sided'])}) | "
        f"Grasp 2.44x (p={_fmt_p(pw_144['grasped_cube']['mcnemar_exact_p_2sided'])}) | "
        f"Lift 4.00x (p={_fmt_p(pw_144['lifted_cube']['mcnemar_exact_p_2sided'])})\n"
        f"Solved by Domain (A1/A2/A3): Clean 0/0/2.1% | OOD 0/0/0% | Occ 0/2.1/0% (p=1.000)"
    )
    ax.text(
        0.50, 0.72, sc_box, transform=ax.transAxes, ha="center", va="center", fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.26", fc="#f8fafc", ec="#cbd5e1", alpha=0.96),
    )
    ax.set_xticks(x_s)
    ax.set_xticklabels([sl for _, sl in stages], fontsize=8.3)
    ax.set_ylim(0, 76)
    ax.set_ylabel("Rate (% of n=144 Pooled 3-Domain Blind StackCube)")
    ax.set_title("E. 7A-2 StackCube-v1 Pooled 3-Domain Funnel (n=144, replan=1, 0-Goal)")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.95)

    # ---- Panel F: Phase 7A-2 Servoing-Frequency Ablation (replan=1 vs replan=2) on Top Arm ----
    ax = axes[1, 2]
    abl = r2["servoing_ablation_clean_id_n48"]
    r_rep1 = abl["replan_every_1"]
    r_rep2 = abl["replan_every_2"]
    st_ab = abl["paired_stats_replan1_vs_replan2"]
    top_lbl = abl["top_arm"].replace("stackcube_p7_", "")

    x_ab = np.arange(len(stages))
    w_ab = 0.34
    v_rep1 = [r_rep1["funnel"][fk] * 100.0 for fk, _ in stages]
    v_rep2 = [r_rep2["funnel"][fk] * 100.0 for fk, _ in stages]
    b1 = ax.bar(x_ab - w_ab / 2, v_rep1, width=w_ab, color="#2563eb", alpha=0.92, label=f"replan_every=1 ({r_rep1['mean_step_latency_ms']:.1f} ms/step)")
    b2 = ax.bar(x_ab + w_ab / 2, v_rep2, width=w_ab, color="#f59e0b", alpha=0.88, label=f"replan_every=2 ({r_rep2['mean_step_latency_ms']:.1f} ms/step)")
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    # Place summary box cleanly in upper-middle empty whitespace (y=0.73), well clear of 60.4% max bar & upper-right legend!
    ab_txt = (
        f"Top Arm: {top_lbl} (Clean ID, n=48, 400 Demos, ode=12)\n"
        f"Solved: rep=1 {r_rep1['success_count']}/48 ({r_rep1['success_rate']*100:.1f}%) vs "
        f"rep=2 {r_rep2['success_count']}/48 ({r_rep2['success_rate']*100:.1f}%) | "
        f"Δ={st_ab['sr_diff_pct_pts']:+.1f}pp (p={_fmt_p(st_ab['mcnemar_exact_p_2sided'])})\n"
        f"Reach: rep=2 +20.8pp (p={_fmt_p(st_ab['funnel_stage_stats']['reached_cube']['mcnemar_exact_p_2sided'])}) | "
        f"Dist: rep=1 {r_rep1['mean_final_cube_to_goal_dist_m']*100:.2f}cm vs rep=2 {r_rep2['mean_final_cube_to_goal_dist_m']*100:.2f}cm (t p={_fmt_p(st_ab['dist_paired_t_p'])})"
    )
    ax.text(
        0.50, 0.74, ab_txt, transform=ax.transAxes, ha="center", va="center", fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#334155", alpha=0.96),
    )
    ax.set_xticks(x_ab)
    ax.set_xticklabels([sl for _, sl in stages], fontsize=8.3)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Rate (% of n=48 Clean ID Blind StackCube)")
    ax.set_title("F. 7A-2 Visual Servoing Ablation: replan=1 vs replan=2")
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.95)

    fig.suptitle(
        "Phase 7A: Split-View Dual-Teacher V-JEPA 2-AC Distillation (1,728 eps) + StackCube-v1 Pure-Vision Precision (480 eps) | "
        "Blind 8000..8047 | Zero Goal Coords on Push/Pull/Stack",
        fontsize=10.3,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=135)
    plt.close(fig)
    kb = args.out_png.stat().st_size / 1024.0
    print(f"[make_phase7a_preview] Saved {args.out_png} ({kb:.1f} KB)")
    assert kb < 1024.0, f"Preview PNG exceeded 1 MB: {kb:.1f} KB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
