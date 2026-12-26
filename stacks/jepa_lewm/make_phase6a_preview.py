#!/usr/bin/env python3
"""Generate clean, non-overlapping 2x3 Phase 6A preview chart (<1 MB) for Single 22M 4-Task Dual-View Generalist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_META = [
    ("mt4_dualview_standalone", "Arm 1: MT4-DV-Standalone (Zero-Aug)", "#64748b"),
    ("mt4_dualview_distilled_v6", "Arm 2: MT4-DV-Distilled-v6 (Zero-Aug)", "#2563eb"),
    ("mt4_dualview_distilled_v6_photojitter", "Arm 3: MT4-DV-Distilled-v6 + Jitter (±15%*)", "#10b981"),
]

TASK_META = [
    ("PushCube-v1", "PushCube\n(0-goal)"),
    ("PullCube-v1", "PullCube\n(0-goal)"),
    ("PickCube-v1", "PickCube\n(19D gate)"),
    ("StackCube-v1", "StackCube\n(0-goal)"),
]

DOM_META = [
    ("clean_id", "Clean ID (n=48/task)"),
    ("visual_ood", "Visual OOD Zero-Shot (n=48/task)"),
    ("partial_occlusion", "Partial Occlusion ~18% Zero-Shot (n=48/task)"),
]


def _fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-json", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    rep = json.loads(args.report_json.read_text(encoding="utf-8"))
    ev = rep["eval_matrix"]
    p_dom = rep["pooled_by_domain_n192"]
    grand = rep["grand_pooled_n576"]

    plt.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=135)
    fig.patch.set_facecolor("white")

    # ---- Top Row (Panels A/B/C): Per-Task Solved SR across Clean ID, Visual OOD, Partial Occlusion (ALL bars labeled!) ----
    x_t = np.arange(len(TASK_META))
    w = 0.26
    for col_i, (dk, dtitle) in enumerate(DOM_META):
        ax = axes[0, col_i]
        for a_i, (ak, albl, acol) in enumerate(ARM_META):
            vals = [ev[tk][dk][ak]["success_rate"] * 100.0 for tk, _ in TASK_META]
            bars = ax.bar(x_t + (a_i - 1) * w, vals, width=w, color=acol, alpha=0.90, label=albl)
            for bar in bars:
                h = bar.get_height()
                # Explicitly label EVERY bar (including small/0% values!) with zero filtering
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(h + 1.5, 108.0),
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold" if h >= 20.0 else "normal",
                )
        ax.set_xticks(x_t)
        ax.set_xticklabels([tl for _, tl in TASK_META], fontsize=8.3)
        ax.set_ylim(0, 118)
        ax.set_ylabel("Solved Rate (%)" if col_i == 0 else "")
        ax.set_title(f"{chr(65 + col_i)}. {dtitle}")
        if col_i == 0:
            ax.legend(loc="upper right", fontsize=6.7, framealpha=0.94)

    # ---- Panel D (Bottom-Left): StackCube-v1 4-Stage Manipulation Funnel (Clean ID + Visual OOD) ----
    ax = axes[1, 0]
    stages = [("reached_cube_rate", "Reach A"), ("grasped_cube_rate", "Grasp A"), ("lifted_cube_rate", "Lift A"), ("solved_rate", "Stack Solved")]
    x_s = np.arange(len(stages))
    for a_i, (ak, albl, acol) in enumerate(ARM_META):
        vals_c = [ev["StackCube-v1"]["clean_id"][ak]["funnel"][fk] * 100.0 for fk, _ in stages]
        bars = ax.bar(x_s + (a_i - 1) * w, vals_c, width=w, color=acol, alpha=0.88, label=albl.split(":")[0])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x_s)
    ax.set_xticklabels([sl for _, sl in stages], fontsize=8.4)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Rate (% of n=48 Blind StackCube-v1)")
    ax.set_title("D. StackCube-v1 Clean ID 4-Stage Funnel (100% Pure Vision, 0-goal)")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.93)

    # ---- Panel E (Bottom-Middle): Pooled n=192 / Domain & Grand Pooled n=576 with Exact McNemar p ----
    ax = axes[1, 1]
    groups = [("clean_id", "Clean ID\n(n=192)"), ("visual_ood", "Visual OOD\n(n=192)"), ("partial_occlusion", "Occlusion\n(n=192)"), ("grand", "Grand All\n(n=576)")]
    x_g = np.arange(len(groups))
    for a_i, (ak, albl, acol) in enumerate(ARM_META):
        vals = []
        for gk, _ in groups:
            if gk == "grand":
                vals.append(grand["arms"][ak]["success_rate"] * 100.0)
            else:
                vals.append(p_dom[gk]["arms"][ak]["success_rate"] * 100.0)
        bars = ax.bar(x_g + (a_i - 1) * w, vals, width=w, color=acol, alpha=0.90, label=albl.split(":")[0])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    # Annotate Arm 2 vs Arm 1 and Arm 3 vs Arm 1 exact McNemar p above each group
    for g_i, (gk, _) in enumerate(groups):
        ps = grand["paired_stats_n576"] if gk == "grand" else p_dom[gk]["paired_stats_n192"]
        p21 = ps["mt4_dualview_standalone__vs__mt4_dualview_distilled_v6"]["mcnemar_exact_p_2sided"]
        p31 = ps["mt4_dualview_standalone__vs__mt4_dualview_distilled_v6_photojitter"]["mcnemar_exact_p_2sided"]
        ax.text(
            x_g[g_i],
            96.0,
            f"A2vA1 p={_fmt_p(p21)}\nA3vA1 p={_fmt_p(p31)}",
            ha="center",
            va="top",
            fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", alpha=0.92),
        )
    ax.set_xticks(x_g)
    ax.set_xticklabels([gl for _, gl in groups], fontsize=8.2)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Pooled 4-Task Solved Rate (%)")
    ax.set_title("E. Pooled 4-Task Solved & Exact McNemar p (n=192 / n=576)")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.82), fontsize=7.0, framealpha=0.94)

    # ---- Panel F (Bottom-Right): V-JEPA2-S2-4Task Fork Match & Dual-Latency Summary ----
    ax = axes[1, 2]
    fk_bt = rep["s2_teacher_4task"]["val_fork_match_by_task"]
    fk_vals = [fk_bt[tk]["rate"] * 100.0 for tk, _ in TASK_META]
    bars_f = ax.bar(x_t, fk_vals, width=0.52, color=["#2563eb", "#0ea5e9", "#f97316", "#10b981"], alpha=0.88)
    ax.axhline(50.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Random Chance (50%)")
    for bar, (tk, _) in zip(bars_f, TASK_META):
        h = bar.get_height()
        hits = fk_bt[tk]["hits"]
        tot = fk_bt[tk]["total"]
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%\n({hits}/{tot})", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    # Latency & param summary box neatly placed in lower center whitespace
    a1_g = grand["arms"]["mt4_dualview_standalone"]
    a2_g = grand["arms"]["mt4_dualview_distilled_v6"]
    a3_g = grand["arms"]["mt4_dualview_distilled_v6_photojitter"]
    lat_txt = (
        f"Single 22M Dual-View Generalist (4 Tasks, 0 S2 Test Cost)\n"
        f"Arm 1 (Standalone): {a1_g['mean_step_latency_ms']:.2f} ms amort / {a1_g['mean_replan_latency_ms']:.2f} ms replan\n"
        f"Arm 2 (Zero-Aug):   {a2_g['mean_step_latency_ms']:.2f} ms amort / {a2_g['mean_replan_latency_ms']:.2f} ms replan\n"
        f"Arm 3 (±15%*):      {a3_g['mean_step_latency_ms']:.2f} ms amort / {a3_g['mean_replan_latency_ms']:.2f} ms replan\n"
        f"S2-4Task RESUME ep 0→20→40 | Overall Forks: {rep['s2_teacher_4task']['val_fork_match_overall']['hits']}/{rep['s2_teacher_4task']['val_fork_match_overall']['total']}"
    )
    ax.text(
        0.5, 0.25, lat_txt, transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#334155", alpha=0.95),
    )
    ax.set_xticks(x_t)
    ax.set_xticklabels([tl for _, tl in TASK_META], fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("V-JEPA2-S2-4Task Val Fork Match (%)")
    ax.set_title("F. Teacher 4-Task Fork Accuracy & Dual-View Latency")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=6.8, framealpha=0.93)

    s2_sha = rep["s2_teacher_4task"]["ep40_sha256"][:10]
    fig.suptitle(
        f"Phase 6A: Single 22M 4-Task Dual-View Generalist (Push+Pull+Pick+Stack) | Blind 8000..8047 (576 eps/arm) | "
        f"Teacher V-JEPA2-S2-4Task {s2_sha} | Tightened 0.012m Gate (0-goal Push/Pull/Stack)",
        fontsize=10.3,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=135)
    plt.close(fig)
    kb = args.out_png.stat().st_size / 1024.0
    print(f"[make_phase6a_preview] Saved {args.out_png} ({kb:.1f} KB)")
    assert kb < 1024.0, f"Preview PNG exceeded 1 MB: {kb:.1f} KB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
