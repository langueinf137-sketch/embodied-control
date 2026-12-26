#!/usr/bin/env python3
"""Generate clean, non-overlapping 2x3 Phase 5A preview chart (<1 MB) for PickCube-v1 Goal-Token 3-Seed Suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_META = [
    ("s1_standalone_19d", "Arm 1: S1-Standalone (19D)", "#2563eb"),
    ("s1_distilled_19d", "Arm 2: S1-Distilled (19D)", "#10b981"),
    ("s1_distilled_visgoal_16d", "Arm 3: S1-Dist+VisGoal (16D, 0-goal)", "#f97316"),
]

DOM_META = [
    ("clean_id", "Clean ID (n=144)"),
    ("visual_ood", "Visual OOD Zero-Shot (n=144)"),
    ("partial_occlusion", "Partial Occlusion ~18% Zero-Shot (n=144)"),
]

FUNNEL_STAGES = [
    ("reached_cube_rate", "Reach"),
    ("grasped_cube_rate", "Grasp"),
    ("lifted_cube_rate", "Lift"),
    ("solved_rate", "Solved"),
]


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-json", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    rep = json.loads(args.report_json.read_text(encoding="utf-8"))
    pooled = rep["pooled_3seed_n144"]
    seeds = rep["train_seeds"]
    per_seed_meta = rep["per_seed_meta"]

    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.26,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.8), dpi=135)
    fig.patch.set_facecolor("white")

    # ---- Top Row (Panels A/B/C): 4-Stage Manipulation Funnels across 3 Shared Domains (n=144) ----
    x_st = np.arange(len(FUNNEL_STAGES))
    w = 0.25
    for col_i, (dk, dtitle) in enumerate(DOM_META):
        ax = axes[0, col_i]
        arms_d = pooled[dk]["arms"]
        for a_i, (ak, albl, acol) in enumerate(ARM_META):
            vals = [arms_d[ak]["funnel"][fk] * 100.0 for fk, _ in FUNNEL_STAGES]
            bars = ax.bar(x_st + (a_i - 1) * w, vals, width=w, color=acol, alpha=0.90, label=albl)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(h + 1.5, 108.0),
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold" if h >= 20.0 else "normal",
                )
        # Reference baselines for Solved stage
        if dk == "clean_id":
            ax.axhline(18.8, color="#7c3aed", linestyle="--", linewidth=1.2, label="Track 1 SmolVLA-450M Solved (18.8%)")
        ax.axhline(2.1, color="#6b7280", linestyle=":", linewidth=1.1, label="Phase 4 Baseline Solved (0–2.1%)")
        ax.set_xticks(x_st)
        ax.set_xticklabels([sl for _, sl in FUNNEL_STAGES], fontsize=8.8)
        ax.set_ylim(0, 118)
        ax.set_ylabel("Rate (% of n=144 Pooled)" if col_i == 0 else "")
        ax.set_title(f"{chr(65 + col_i)}. {dtitle}")
        if col_i == 0:
            ax.legend(loc="upper right", fontsize=6.7, framealpha=0.93)
        elif col_i == 2:
            ax.legend(loc="upper right", fontsize=6.8, framealpha=0.93)

    # ---- Panel D (Bottom-Left): Per-Seed (101/202/303) Solved SR Dots + Pooled n=144 Bars + McNemar p ----
    ax = axes[1, 0]
    x_dom = np.arange(len(DOM_META))
    w_d = 0.25
    max_sr_y = 25.0
    for a_i, (ak, albl, acol) in enumerate(ARM_META):
        pooled_srs = [pooled[dk]["arms"][ak]["success_rate"] * 100.0 for dk, _ in DOM_META]
        bars = ax.bar(x_dom + (a_i - 1) * w_d, pooled_srs, width=w_d, color=acol, alpha=0.78, label=albl)
        for d_i, (dk, _) in enumerate(DOM_META):
            s_vals = pooled[dk]["arms"][ak]["per_seed_sr_pct"]
            max_sr_y = max(max_sr_y, max(s_vals) if s_vals else 0.0, pooled_srs[d_i])
            bx = x_dom[d_i] + (a_i - 1) * w_d
            jitter = np.linspace(-0.06, 0.06, len(s_vals))
            ax.scatter(bx + jitter, s_vals, s=22, color="#111827", edgecolor="white", linewidth=0.5, zorder=5)
            ax.text(bx, max(pooled_srs[d_i], max(s_vals)) + 1.8, f"{pooled_srs[d_i]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    # Annotate key paired McNemar p-values per domain along top strip
    y_top = min(116.0, max(35.0, max_sr_y + 24.0))
    for d_i, (dk, _) in enumerate(DOM_META):
        ps = pooled[dk]["paired_stats_n144"]
        p21 = ps["s1_standalone_19d__vs__s1_distilled_19d"]["mcnemar_exact_p_2sided"]
        p32 = ps["s1_distilled_19d__vs__s1_distilled_visgoal_16d"]["mcnemar_exact_p_2sided"]
        ax.text(
            x_dom[d_i],
            y_top - 4.5,
            f"A1vA2 p={_fmt_p(p21)}\nA2vA3 p={_fmt_p(p32)}",
            ha="center",
            va="top",
            fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", alpha=0.92),
        )
    ax.set_xticks(x_dom)
    ax.set_xticklabels(["Clean ID", "Visual OOD", "Occlusion (18%)"], fontsize=8.5)
    ax.set_ylim(0, y_top)
    ax.set_ylabel("Solved Rate (%) [Bars=Pooled n=144, Dots=3 Seeds]")
    ax.set_title("D. 3-Seed Solved Stability & Exact McNemar p (n=144)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.7, framealpha=0.94)

    # ---- Panel E (Bottom-Middle): Arm 3 Dense Visual Goal Locator g_psi(I_t) 3-Domain MAE & R^2 ----
    ax = axes[1, 1]
    dom_keys = ["clean_id", "visual_ood", "partial_occlusion"]
    dom_short = ["Clean ID", "Visual OOD", "Occlusion (18%)"]
    mae_means, mae_stds, r2_means = [], [], []
    for dk in dom_keys:
        maes = [per_seed_meta[str(s)]["visual_goal_locator"]["val_by_domain"][dk]["mae_3d_cm"] for s in seeds]
        r2s = [per_seed_meta[str(s)]["visual_goal_locator"]["val_by_domain"][dk]["r2_mean"] for s in seeds]
        mae_means.append(float(np.mean(maes)))
        mae_stds.append(float(np.std(maes, ddof=0)))
        r2_means.append(float(np.mean(r2s)))
    x_g = np.arange(len(dom_keys))
    cols_g = ["#2563eb", "#f97316", "#10b981"]
    bars_g = ax.bar(x_g, mae_means, yerr=mae_stds, capsize=4, width=0.52, color=cols_g, alpha=0.88)
    ax.axhline(2.5, color="#dc2626", linestyle="--", linewidth=1.1, label="PickCube Solve Tolerance (2.5 cm)")
    top_mae = max(mae_means) + max(mae_stds)
    for b_i, bar in enumerate(bars_g):
        h = bar.get_height() + mae_stds[b_i]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(0.35, top_mae * 0.04),
            f"{mae_means[b_i]:.2f}±{mae_stds[b_i]:.2f} cm\n(R²={r2_means[b_i]:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_xticks(x_g)
    ax.set_xticklabels(dom_short, fontsize=8.5)
    ax.set_ylim(0, max(5.0, top_mae * 1.38))
    ax.set_ylabel("Held-Out 3D Goal Localization MAE (cm, lower better)")
    ax.set_title("E. Arm 3 g_psi(I_t) (0-goal; PickCube L104 goal_site hidden!)")
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.93)

    # ---- Panel F (Bottom-Right): Latency vs Clean ID Solved SR Pareto (vs SmolVLA-450M & Phase 4) ----
    ax = axes[1, 2]
    pts = []
    for ak, albl, acol in ARM_META:
        a_id = pooled["clean_id"]["arms"][ak]
        a_ood = pooled["visual_ood"]["arms"][ak]
        lat = float(a_id["mean_step_latency_ms"])
        rep_lat = float(a_id["mean_replan_latency_ms"])
        sr_id = float(a_id["success_rate"]) * 100.0
        sr_ood = float(a_ood["success_rate"]) * 100.0
        pts.append((albl.split(":")[0] + f" (22M, {lat:.1f}ms/{rep_lat:.1f}ms)\nID:{sr_id:.1f}% OOD:{sr_ood:.1f}%", lat, sr_id, acol, "o"))
    # External verified references
    pts.append(("Track 1 SmolVLA (450M, 40ms)\nID:18.8% 3-Dom Avg:14.1%", 40.0, 18.8, "#7c3aed", "D"))
    pts.append(("Phase 4 V-JEPA2-S2 (1.32B, 50.0ms)\nID:2.1% OOD:0.0%", 50.0, 2.1, "#6b7280", "s"))

    # Stagger annotation offsets cleanly to guarantee zero overlap across all 5 boxes
    # Order: [Arm 1 (13.2%), Arm 2 (21.5%), Arm 3 (1.4%), SmolVLA (18.8%), Phase 4 S2 (2.1%)]
    offsets = [(18, -4), (-14, 52), (18, 8), (0, 34), (-14, 30)]
    has = ["left", "left", "left", "center", "right"]
    max_lat_x = max(p[1] for p in pts)
    max_sr_p = max(p[2] for p in pts)
    for idx, (txt, lx, sy, col, mk) in enumerate(pts):
        ax.scatter([lx], [sy], s=135, color=col, marker=mk, edgecolor="black", linewidth=0.9, zorder=5)
        ox, oy = offsets[idx]
        ax.annotate(
            txt,
            xy=(lx, sy),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=has[idx],
            va="center",
            fontsize=6.9,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.93),
        )
    ax.set_xlabel("Amortized Control Latency per Macro-Step (ms, lower is faster)")
    ax.set_ylabel("Clean ID Solved Rate (%)")
    ax.set_xlim(0, max_lat_x + 12.0)
    ax.set_ylim(-3.0, min(115.0, max(36.0, max_sr_p + 18.0)))
    ax.set_title("F. Speed vs Solved Pareto (22M Goal-Token vs 450M SmolVLA)")

    t_sha = rep["readonly_s2_teacher_audit"]["s2_adapter_ckpt_sha256"][:10]
    fig.suptitle(
        f"Phase 5A PickCube-v1 Explicit Goal-Token Breakthrough | 3 Seeds {seeds} x 48 Blind (8000..8047) = n=144/Domain | "
        f"Read-Only S2 Teacher {t_sha} | Zero OOD/Occ Aug",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=135)
    plt.close(fig)
    kb = args.out_png.stat().st_size / 1024.0
    print(f"[make_phase5a_preview] Saved {args.out_png} ({kb:.1f} KB)")
    assert kb < 1024.0, f"Preview PNG exceeded 1 MB limit: {kb:.1f} KB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
