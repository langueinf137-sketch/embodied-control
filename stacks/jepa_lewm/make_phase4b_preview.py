#!/usr/bin/env python3
"""Generate clean, non-overlapping 2x2 Phase 4B summary preview chart (<1 MB) for PickCube-v1 S2->S1 hierarchy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-json", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    rep = json.loads(args.report_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.6), dpi=135)
    fig.patch.set_facecolor("white")

    # ---- Panel A: Interactive 6D (cube_xyz+tcp_xyz) & cube_z 3D Probes across 3 Domains ----
    ax = axes[0, 0]
    p_raw = rep["exp_4b1_zeroshot_and_s2"]["raw_vjepa2_3d_probes"]
    p_s2 = rep["exp_4b1_zeroshot_and_s2"]["s2_3d_probes"]
    p_s1 = rep["exp_4b2_training"]["s1_standalone_3d_probes"]
    p_sd = rep["exp_4b2_training"]["s1_distilled_v4_3d_probes"]
    models_a = [
        ("Raw V-JEPA2\n(1408d)", p_raw),
        ("V-JEPA2-S2\n(192d)", p_s2),
        ("S1-Standalone\n(22M)", p_s1),
        ("S1-Distilled\n(22M)", p_sd),
    ]
    doms_a = [
        ("clean_id", "Clean ID", "#2563eb"),
        ("visual_ood", "Visual OOD", "#f97316"),
        ("partial_occlusion", "Occlusion (~18%)", "#10b981"),
    ]
    x = np.arange(len(models_a))
    w = 0.26
    all_vals_a = []
    for d_i, (dk, dlbl, col) in enumerate(doms_a):
        vals = [pm["6d_cube_tcp_3d"][dk]["r2_mean"] for _, pm in models_a]
        all_vals_a.extend(vals)
        bars = ax.bar(x + (d_i - 1) * w, vals, width=w, color=col, label=dlbl)
        for b_i, bar in enumerate(bars):
            h = bar.get_height()
            cz = models_a[b_i][1]["1d_cube_z"][dk]["r2_mean"]
            if h >= 0.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}\n(z:{cz:.2f})", ha="center", va="bottom", fontsize=6.8)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, h - 0.04, f"{h:.2f}", ha="center", va="top", fontsize=6.8)
    ax.axhline(0.0, color="#374151", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models_a], fontsize=8.3)
    ax.set_ylim(min(-0.98, min(all_vals_a) - 0.24), 1.32)
    ax.set_ylabel("Held-out 6D (cube+tcp) Probe R² (top: 6D, z: cube_z)")
    ax.set_title("A. 3D Physical Probes (6D cube+tcp; floating goal_xyz R²=-0.03..-0.10)")
    ax.legend(loc="lower right", ncol=3, fontsize=7.6, framealpha=0.94)

    # ---- Panel B: Zero-Shot DROID (305M) vs Adapted V-JEPA2-S2 on 3D PickCube Forks ----
    ax = axes[0, 1]
    dp = rep["exp_4b1_zeroshot_and_s2"]["zeroshot_droid_forks"]
    s2f = rep["exp_4b1_zeroshot_and_s2"]["s2_fork_diagnostics"]
    labels_b = ["DROID 0-Shot\nCam (ctx=1)", "DROID 0-Shot\nWorld (ctx=1)", "V-JEPA2-S2\nClean ID", "V-JEPA2-S2\nVisual OOD", "V-JEPA2-S2\nOcclusion"]
    all_b = [
        dp["camera_extrinsic_cv__ctx1"]["branch_match_l1_all"] * 100.0,
        dp["world_frame__ctx1"]["branch_match_l1_all"] * 100.0,
        s2f["clean_id"]["match_all"] * 100.0,
        s2f["visual_ood"]["match_all"] * 100.0,
        s2f["partial_occlusion"]["match_all"] * 100.0,
    ]
    con_b = [
        dp["camera_extrinsic_cv__ctx1"]["branch_match_l1_contact"] * 100.0,
        dp["world_frame__ctx1"]["branch_match_l1_contact"] * 100.0,
        s2f["clean_id"]["match_contact"] * 100.0,
        s2f["visual_ood"]["match_contact"] * 100.0,
        s2f["partial_occlusion"]["match_contact"] * 100.0,
    ]
    x = np.arange(len(labels_b))
    w2 = 0.36
    b1 = ax.bar(x - w2 / 2, all_b, width=w2, color="#0ea5e9", label=f"All Forks (n={s2f['clean_id']['n_all']})")
    b2 = ax.bar(x + w2 / 2, con_b, width=w2, color="#10b981", label=f"Grasp/Contact (n={s2f['clean_id']['n_contact']})")
    ax.axhline(50.0, color="#ef4444", linestyle=":", linewidth=1.2, label="Random (50%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("3D Fork Branch Match (%)")
    ax.set_title("B. 4B-1: Zero-Shot DROID (World 89.2% > Cam 75.9%, p=3.4e-7) vs S2")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    # ---- Panel C: 4B-2 Closed-Loop PickCube Funnel (Grasp% across 3 Domains + Lift/Reach/Solved tags) ----
    ax = axes[1, 0]
    ev = rep["exp_4b2_closed_loop_matrix"]
    arms_c = [
        ("s1_standalone", "S1-Standalone\n(22M)"),
        ("s1_distilled_v4", "S1-Distilled\n(22M, Mech 1)"),
        ("s2_guided_s1", "S2-Guided-S1\n(Async, Mech 2)"),
        ("s2_standalone", "S2-Standalone\n(1.32B)"),
    ]
    x = np.arange(len(arms_c))
    for d_i, (dk, dlbl, col) in enumerate(doms_a):
        vals_g = [ev[dk][ak]["funnel"]["grasped_cube_rate"] * 100.0 for ak, _ in arms_c]
        vals_l = [ev[dk][ak]["funnel"]["lifted_cube_rate"] * 100.0 for ak, _ in arms_c]
        vals_r = [ev[dk][ak]["funnel"]["reached_cube_rate"] * 100.0 for ak, _ in arms_c]
        bars = ax.bar(x + (d_i - 1) * w, vals_g, width=w, color=col, alpha=0.88, label=f"{dlbl} Grasp")
        # Overlay Lift% inside the same bar in darker hatched tone
        ax.bar(x + (d_i - 1) * w, vals_l, width=w, color="none", edgecolor="#111827", hatch="///", linewidth=0.7)
        for b_i, bar in enumerate(bars):
            hg = bar.get_height()
            if dk == "partial_occlusion":
                lbl_txt = f"G:{hg:.0f}%\nR:{vals_r[b_i]:.0f}%"
            else:
                lbl_txt = f"G:{hg:.0f}%\nL:{vals_l[b_i]:.0f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, hg + 1.5, lbl_txt, ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms_c], fontsize=8.1)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Closed-Loop Grasp% (bars) & Lift% (hatched) [n=48]")
    ax.set_title("C. 4B-2: 4-Stage Funnel (Solved 0–2.1% all arms due to goal_xyz cliff)")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    # ---- Panel D: Amortized Latency vs Mean 3-Domain Grasp% Pareto Frontier ----
    ax = axes[1, 1]
    arm_colors = {"s1_standalone": "#64748b", "s1_distilled_v4": "#2563eb", "s2_guided_s1": "#7c3aed", "s2_standalone": "#dc2626"}
    arm_names = {"s1_standalone": "S1-Standalone (22M)", "s1_distilled_v4": "S1-Distilled-v4 (22M)", "s2_guided_s1": "S2-Guided-S1 (Async)", "s2_standalone": "S2-Standalone (1.32B)"}
    offsets = {
        "s1_standalone": (14, -8),
        "s1_distilled_v4": (16, 4),
        "s2_guided_s1": (0, 26),
        "s2_standalone": (-10, 24),
    }
    lats, mean_gs = [], []
    for ak in ("s1_standalone", "s1_distilled_v4", "s2_guided_s1", "s2_standalone"):
        lat_mean = float(np.mean([ev[d][ak]["mean_step_latency_ms"] for d in ("clean_id", "visual_ood", "partial_occlusion")]))
        mean_g = float(np.mean([ev[d][ak]["funnel"]["grasped_cube_rate"] for d in ("clean_id", "visual_ood", "partial_occlusion")])) * 100.0
        id_g = ev["clean_id"][ak]["funnel"]["grasped_cube_rate"] * 100.0
        ood_g = ev["visual_ood"][ak]["funnel"]["grasped_cube_rate"] * 100.0
        occ_r = ev["partial_occlusion"][ak]["funnel"]["reached_cube_rate"] * 100.0
        sol_max = max(ev[d][ak]["success_rate"] * 100.0 for d in ("clean_id", "visual_ood", "partial_occlusion"))
        trig = float(np.mean([ev[d][ak]["s2_trigger_rate_pct"] for d in ("clean_id", "visual_ood", "partial_occlusion")]))
        lats.append(lat_mean)
        mean_gs.append(mean_g)
        ax.scatter([lat_mean], [mean_g], s=160, color=arm_colors[ak], edgecolor="black", linewidth=1.0, zorder=5)
        ox, oy = offsets[ak]
        ha = "left" if ox > 0 else ("right" if ox < 0 else "center")
        ax.annotate(
            f"{arm_names[ak]}\nID G:{id_g:.1f}% | OOD G:{ood_g:.1f}% | Occ R:{occ_r:.0f}%\n"
            f"Solved:{sol_max:.1f}% | {lat_mean:.1f}ms (S2:{trig:.0f}%)",
            xy=(lat_mean, mean_g),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.3,
            arrowprops=dict(arrowstyle="-", color=arm_colors[ak], lw=0.8),
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=arm_colors[ak], alpha=0.93),
        )
    ax.set_xlabel("Amortized Control Latency per Macro-Step (ms, lower is faster)")
    ax.set_ylabel("Mean 3-Domain Grasp Rate (%)")
    ax.set_xlim(0, max(lats) * 1.18 + 6.0)
    ax.set_ylim(2.0, max(mean_gs) + 12.5)
    ax.set_title("D. System 1 vs System 2 Latency-Robustness Pareto (S1-Distilled Dominates)")

    v_meta = rep["backbones"]["vjepa2_s2"]
    c_meta = rep["exp_4b2_training"]["s2_progress_critic"]
    fig.suptitle(
        f"Phase 4B PickCube-v1: MIT V-JEPA 2-AC ({v_meta['total_params']/1e9:.2f}B, SHA {v_meta['ckpt_sha256'][:10]}) "
        f"S2->S1 (22M DINOv2) | V_S2 AUROC={c_meta['val_auroc']:.3f} | Blind 8000..8047 (n=48 x 3 Domains)",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=135)
    plt.close(fig)
    print(f"[make_phase4b_preview] Saved {args.out_png} ({args.out_png.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
