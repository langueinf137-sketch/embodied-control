#!/usr/bin/env python3
"""Generate Phase 5B 2x2 Summary Preview Figure (<1 MB, clean layout, zero overlap).

Panels:
  A (Top-Left):     Part 5B-1 DualView OOD Resolution on PickCube-v1 (19D Goal-Token, n=48 x 3 domains):
                    SingleView Zero-Aug vs DualView Drop20 Zero-Aug vs DualView + Mild-PhotoJitter (+-15%)
  B (Top-Right):    Part 5B-2 Three-Task Unified Generalist Pooled Solved SR (n=144/domain, Zero-Aug):
                    MultiTask-S1-Distilled-v5 vs MultiTask-S1-Standalone (with Exact McNemar p-values)
  C (Bottom-Left):  Part 5B-2 Per-Task Breakdown (PushCube / PullCube / PickCube x 3 domains, n=48 each)
  D (Bottom-Right): Control Latency (Amortized vs Single Replan, replan_every=2) vs 1.32B & SmolVLA-450M
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    if p < 0.01:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def generate_phase5b_preview(report_json: Path, out_png: Path) -> Dict[str, Any]:
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    p1 = rep["part_5b1_dualview_ood"]
    p2 = rep["part_5b2_multitask_generalist"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=145)
    fig.patch.set_facecolor("#FFFFFF")
    domains = ["clean_id", "visual_ood", "partial_occlusion"]
    dom_labels = ["Clean ID", "Visual OOD", "Partial Occ (~18%)"]

    # -----------------------------------------------------------------------
    # Panel A: Part 5B-1 DualView OOD Resolution (PickCube-v1, 19D Goal-Token)
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    p1_arms = [
        ("singleview_s1_distilled_19d", "SingleView S1-Distill\n(Zero-Aug)", "#2563EB"),
        ("dualview_s1_distilled_drop20", "DualView + Drop20\n(Zero-Aug)", "#059669"),
        ("dualview_s1_distilled_photojitter", "DualView + Drop20\n+ Mild-Jitter (±15%*)", "#D97706"),
    ]
    x = np.arange(len(domains))
    w = 0.25
    for i, (arm_k, lbl, col) in enumerate(p1_arms):
        sol_vals = [p1["closed_loop_eval_matrix"][d][arm_k]["success_rate"] * 100.0 for d in domains]
        grasp_vals = [p1["closed_loop_eval_matrix"][d][arm_k]["funnel"]["grasped_cube_rate"] * 100.0 for d in domains]
        bars = ax.bar(x + (i - 1) * w, sol_vals, width=w, label=lbl, color=col, edgecolor="#1F2937", linewidth=0.7)
        for b, sv, gv in zip(bars, sol_vals, grasp_vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                sv + 1.8,
                f"{sv:.0f}%\n(G:{gv:.0f}%)",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111827",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("PickCube-v1 Solved SR (%) [G = Grasp%]")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("A. Part 5B-1: DualView OOD & Occlusion (PickCube 19D, n=48)", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1)
    ax.text(0.01, -0.15, "*Mild-PhotoJitter: ±15% global B/C/S ONLY (0 visual_ood waves/clutter, 0 occlusion).",
            transform=ax.transAxes, fontsize=7.4, color="#6B7280")

    # -----------------------------------------------------------------------
    # Panel B: Part 5B-2 3-Task Unified Generalist Pooled Solved SR (n=144/domain)
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    w2 = 0.34
    std_pooled = [p2["paired_stats"]["by_domain_pooled_n144"][d]["b_sr"] * 100.0 for d in domains]
    dis_pooled = [p2["paired_stats"]["by_domain_pooled_n144"][d]["a_sr"] * 100.0 for d in domains]
    pvals_pooled = [p2["paired_stats"]["by_domain_pooled_n144"][d]["mcnemar_exact_p_2sided"] for d in domains]

    b1 = ax.bar(x - w2 / 2, std_pooled, width=w2, label="MultiTask-S1-Standalone (22M, Zero-Aug)", color="#94A3B8", edgecolor="#1F2937", linewidth=0.7)
    b2 = ax.bar(x + w2 / 2, dis_pooled, width=w2, label="MultiTask-S1-Distilled-v5 (22M, S2→S1, Zero-Aug)", color="#7C3AED", edgecolor="#1F2937", linewidth=0.7)

    for idx, (r1, r2, s1, s2, pv) in enumerate(zip(b1, b2, std_pooled, dis_pooled, pvals_pooled)):
        ax.text(r1.get_x() + r1.get_width() / 2, s1 + 1.4, f"{s1:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#334155")
        ax.text(r2.get_x() + r2.get_width() / 2, s2 + 1.4, f"{s2:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#4C1D95")
        top_y = max(s1, s2) + 9.0
        sig_tag = "*" if pv < 0.05 else ""
        diff = s2 - s1
        ax.text(
            x[idx], top_y,
            f"Δ={diff:+.1f}pp ({_fmt_p(pv)}{sig_tag})",
            ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if pv < 0.05 else "normal",
            color="#4C1D95" if pv < 0.05 else "#475569",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F5F3FF" if pv < 0.05 else "#F8FAFC", ec="#C4B5FD" if pv < 0.05 else "#CBD5E1", lw=0.7),
        )

    gp = p2["paired_stats"]["grand_pooled_n432"]
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("3-Task Pooled Solved SR (%, n=144 / domain)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title(
        f"B. Part 5B-2: Single 22M 3-Task Generalist (Grand n=432: {gp['a_sr']*100:.1f}% vs {gp['b_sr']*100:.1f}%, {_fmt_p(gp['mcnemar_exact_p_2sided'])})",
        fontweight="bold", pad=8,
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # -----------------------------------------------------------------------
    # Panel C: Part 5B-2 Per-Task Breakdown (PushCube / PullCube / PickCube)
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    tasks = ["PushCube-v1", "PullCube-v1", "PickCube-v1"]
    short_t = ["PushCube", "PullCube", "PickCube"]
    groups_x = np.arange(len(tasks))
    bar_w = 0.13
    dom_cols_dis = ["#6D28D9", "#8B5CF6", "#A78BFA"]
    dom_cols_std = ["#475569", "#94A3B8", "#CBD5E1"]
    offsets = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]

    for di, (d_key, d_short) in enumerate(zip(domains, ["ID", "OOD", "Occ"])):
        v_std = [p2["closed_loop_eval_matrix"][d_key][t]["multitask_s1_standalone"]["success_rate"] * 100.0 for t in tasks]
        v_dis = [p2["closed_loop_eval_matrix"][d_key][t]["multitask_s1_distilled_v5"]["success_rate"] * 100.0 for t in tasks]
        b_s = ax.bar(groups_x + offsets[di * 2] * bar_w, v_std, width=bar_w, color=dom_cols_std[di], edgecolor="#1F2937", linewidth=0.5, label=f"Std {d_short}")
        b_d = ax.bar(groups_x + offsets[di * 2 + 1] * bar_w, v_dis, width=bar_w, color=dom_cols_dis[di], edgecolor="#1F2937", linewidth=0.5, label=f"Distill-v5 {d_short}")
        for r_s, vs in zip(b_s, v_std):
            ax.text(r_s.get_x() + r_s.get_width() / 2, vs + 1.2, f"{vs:.0f}", ha="center", va="bottom", fontsize=6.6, color="#334155")
        for r_d, vd in zip(b_d, v_dis):
            ax.text(r_d.get_x() + r_d.get_width() / 2, vd + 1.2, f"{vd:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#4C1D95")

    ax.set_xticks(groups_x)
    ax.set_xticklabels([f"{st}\n(n=48/dom)" for st in short_t])
    ax.set_ylabel("Per-Task Solved SR (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("C. Part 5B-2 Per-Task Breakdown (1 Single 22M Policy Across All 3 Tasks)", fontweight="bold", pad=8)
    ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=7.4)

    # -----------------------------------------------------------------------
    # Panel D: Dual Latency Basis (Amortized vs Single Replan, replan_every=2)
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    lat_labels = [
        "5B-1 SingleView\n(22M, 1-Cam)",
        "5B-1 DualView\n(22M, 2-Cam)",
        "5B-2 MultiTask\nDistill-v5 (22M)",
        "5B-2 MultiTask\nStandalone (22M)",
    ]
    sv_c = p1["closed_loop_eval_matrix"]["clean_id"]["singleview_s1_distilled_19d"]
    dv_c = p1["closed_loop_eval_matrix"]["clean_id"]["dualview_s1_distilled_drop20"]
    mt_d_step = float(np.mean([p2["closed_loop_eval_matrix"]["clean_id"][t]["multitask_s1_distilled_v5"]["mean_step_latency_ms"] for t in tasks]))
    mt_d_rep = float(np.mean([p2["closed_loop_eval_matrix"]["clean_id"][t]["multitask_s1_distilled_v5"]["mean_replan_latency_ms"] for t in tasks]))
    mt_s_step = float(np.mean([p2["closed_loop_eval_matrix"]["clean_id"][t]["multitask_s1_standalone"]["mean_step_latency_ms"] for t in tasks]))
    mt_s_rep = float(np.mean([p2["closed_loop_eval_matrix"]["clean_id"][t]["multitask_s1_standalone"]["mean_replan_latency_ms"] for t in tasks]))

    amort_ms = [sv_c["mean_step_latency_ms"], dv_c["mean_step_latency_ms"], mt_d_step, mt_s_step]
    replan_ms = [sv_c["mean_replan_latency_ms"], dv_c["mean_replan_latency_ms"], mt_d_rep, mt_s_rep]
    lx = np.arange(len(lat_labels))
    lw = 0.34
    ba = ax.bar(lx - lw / 2, amort_ms, width=lw, label="Amortized / Macro-Step (ms)", color="#0EA5E9", edgecolor="#1F2937", linewidth=0.7)
    br = ax.bar(lx + lw / 2, replan_ms, width=lw, label="Single Replan Step (ms, replan_every=2)", color="#1D4ED8", edgecolor="#1F2937", linewidth=0.7)
    for r, v in zip(ba, amort_ms):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color="#0369A1", fontweight="bold")
    for r, v in zip(br, replan_ms):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color="#1E3A8A", fontweight="bold")

    ax.axhline(40.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Track 1 SmolVLA-450M (~40 ms ref)")
    ax.axhline(50.0, color="#9333EA", linestyle=":", linewidth=1.3, label="Phase 4B 1.32B S2-Standalone (50 ms amort)")
    ax.set_xticks(lx)
    ax.set_xticklabels(lat_labels)
    ax.set_ylabel("Clean ID Latency (ms)")
    ax.set_ylim(0, max(max(replan_ms) * 1.35, 62.0))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("D. Dual-Basis Inference Latency (REM-P4-1, Zero 1.32B Test Overhead)", fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        "Phase 5B Empirical Results: DualView OOD Resolution (5B-1) & Single 22M 3-Task Generalist S1-Distilled-v5 (5B-2)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=145, bbox_inches="tight")
    plt.close(fig)

    sz_kb = out_png.stat().st_size / 1024.0
    assert sz_kb < 1024.0, f"Preview PNG exceeded 1 MB limit: {sz_kb:.1f} KB"
    info = {"png_path": str(out_png), "size_kb": round(sz_kb, 1), "sha256": sha256_file(out_png)}
    print(f"[make_phase5b_preview] Saved {out_png} ({sz_kb:.1f} KB, sha={info['sha256'][:16]}...)", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    generate_phase5b_preview(args.report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
