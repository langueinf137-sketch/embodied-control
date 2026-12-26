#!/usr/bin/env python3
"""Generate High-Density Zero-Overlap Preview Chart (<1 MB) for Phase 4A PickCube-v1 (3 Domains)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase4_eval_contract import apply_domain_perturbation

MODEL_ORDER = [
    "dinov2_fork_p4",
    "dinov2_passive_p4",
    "resnet18_fork_p4",
    "dinov2_raw_p4",
    "dinov2_dualview_fork_p4",
]
MODEL_LABELS = ["DINOv2\nFork", "DINOv2\nPassive", "ResNet18\nFork", "DINOv2\nRaw", "DINOv2\nDualView*"]
MODEL_SHORT = ["DINO-F", "DINO-P", "RN18-F", "DINO-Raw", "DualView*"]
MODEL_COLORS = ["#1F7A4C", "#3B75AF", "#E6842A", "#8C8C8C", "#8E44AD"]
DOM_COLORS = {"clean_id": "#2E8B57", "visual_ood": "#E6842A", "partial_occlusion": "#C0392B"}
DOM_LABELS = {"clean_id": "Clean ID", "visual_ood": "Visual OOD", "partial_occlusion": "Partial Occ (18%)"}


def _plot_funnel_panel(ax, cl_domain: dict, title: str, show_smolvla: bool = False) -> None:
    stages = ["reached_cube_rate", "grasped_cube_rate", "lifted_cube_rate", "solved_rate"]
    st_lbls = ["Reach", "Grasp", "Lift", "Solved"]
    xs = np.arange(4)
    wm = 0.16
    for idx, (m, sl, col) in enumerate(zip(MODEL_ORDER, MODEL_SHORT, MODEL_COLORS)):
        fn = cl_domain[m]["funnel"]
        vals = [fn[s] * 100.0 for s in stages]
        bars = ax.bar(xs + (idx - 2.0) * wm, vals, wm, label=sl, color=col, edgecolor="#222", lw=0.5)
        for bar in bars:
            h = bar.get_height()
            if h >= 2.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    min(106.0, h + 1.4),
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.8,
                    fontweight="bold",
                )
    if show_smolvla:
        ax.axhline(18.8, color="#444", ls="--", lw=0.9, label="SmolVLA(19D*) 18.8%")
    ax.set_xticks(xs)
    ax.set_xticklabels(st_lbls)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Stage Completion Rate (%)")
    ax.set_title(title)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=3, framealpha=0.93, fontsize=6.1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate jepa_v4_phase4a_preview.png (<1 MB)")
    ap.add_argument("--stage1-json", type=Path, required=True)
    ap.add_argument("--closed-loop-json", type=Path, required=True)
    ap.add_argument("--demos-h5", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    s1 = json.loads(args.stage1_json.read_text(encoding="utf-8"))
    cl = json.loads(args.closed_loop_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.6,
    })

    fig = plt.figure(figsize=(16.0, 9.2), dpi=130, facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.43, wspace=0.25, left=0.05, right=0.985, top=0.885, bottom=0.08)

    # ---- Top Row: 3-Domain 4-Stage Manipulation Funnel Triptych (Clean ID | Visual OOD | Partial Occlusion) ----
    _plot_funnel_panel(
        fig.add_subplot(gs[0, 0]),
        cl["closed_loop_by_domain"]["clean_id"],
        "4-Stage Funnel: Clean ID (Zero Goal Pos, n=48)",
        show_smolvla=True,
    )
    _plot_funnel_panel(
        fig.add_subplot(gs[0, 1]),
        cl["closed_loop_by_domain"]["visual_ood"],
        "4-Stage Funnel: Shared Visual OOD (n=48)",
        show_smolvla=False,
    )
    _plot_funnel_panel(
        fig.add_subplot(gs[0, 2]),
        cl["closed_loop_by_domain"]["partial_occlusion"],
        "4-Stage Funnel: Partial Occ ~18% base_cam (n=48)",
        show_smolvla=False,
    )

    x = np.arange(len(MODEL_ORDER))
    w4 = 0.20

    # ---- Panel 4: Stage 1 Decomposed 3D Physical Probes (6D cube+tcp across 3 domains vs Clean 3D goal_xyz) ----
    ax4 = fig.add_subplot(gs[1, 0])
    p6_id = [s1["models"][m]["physical_3d_probes"]["domains"]["clean_id"]["probe_6d_cube_tcp_3d"]["r2_mean"] * 100.0 for m in MODEL_ORDER]
    p6_oo = [s1["models"][m]["physical_3d_probes"]["domains"]["visual_ood"]["probe_6d_cube_tcp_3d"]["r2_mean"] * 100.0 for m in MODEL_ORDER]
    p6_oc = [s1["models"][m]["physical_3d_probes"]["domains"]["partial_occlusion"]["probe_6d_cube_tcp_3d"]["r2_mean"] * 100.0 for m in MODEL_ORDER]
    pg_id = [s1["models"][m]["physical_3d_probes"]["domains"]["clean_id"]["probe_3d_goal_xyz"]["r2_mean"] * 100.0 for m in MODEL_ORDER]

    for idx, (vals, lbl, col) in enumerate((
        (p6_id, "6D cube+tcp ID", "#2E8B57"),
        (p6_oo, "6D cube+tcp OOD", "#E6842A"),
        (p6_oc, "6D cube+tcp Occ", "#C0392B"),
        (pg_id, "3D goal_xyz ID", "#34495E"),
    )):
        bars = ax4.bar(x + (idx - 1.5) * w4, vals, w4, label=lbl, color=col, edgecolor="#222", lw=0.5)
        for bar in bars:
            h = bar.get_height()
            y_txt = min(104.0, h + 1.5) if h >= 0 else max(-48.0, h - 7.5)
            ax4.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{h:.0f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    ax4.axhline(0.0, color="#222", lw=0.8)
    ax4.set_xticks(x)
    ax4.set_xticklabels(MODEL_LABELS)
    ax4.set_ylim(-55, 130)
    ax4.set_ylabel("Clean-Fit Ridge Probe R² (×100)")
    ax4.set_title("Root Cause: 6D (cube+tcp) Strong vs 3D goal_xyz ≈ 0")
    ax4.grid(axis="y", ls="--", alpha=0.35)
    ax4.legend(loc="upper center", ncol=2, framealpha=0.94, fontsize=6.2)

    # ---- Panel 5: Stage 1 Active Grasp/Contact Fork Match (n=178) Across 3 Domains ----
    ax5 = fig.add_subplot(gs[1, 1])
    w3 = 0.25
    for idx, dom in enumerate(("clean_id", "visual_ood", "partial_occlusion")):
        vals = [s1["models"][m]["fork_eval_by_domain"][dom]["val_contact_branch_match_acc"] * 100.0 for m in MODEL_ORDER]
        bars = ax5.bar(x + (idx - 1) * w3, vals, w3, label=DOM_LABELS[dom], color=DOM_COLORS[dom], edgecolor="#222", lw=0.55)
        for bar in bars:
            h = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width() / 2, min(105.0, max(1.0, h) + 1.5), f"{h:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax5.axhline(50.0, color="#666", ls=":", lw=0.9)
    ax5.set_xticks(x)
    ax5.set_xticklabels(MODEL_LABELS)
    ax5.set_ylim(0, 128)
    ax5.set_ylabel("Active Grasp/Contact Branch Match (%)")
    ax5.set_title("Stage 1: 3D Contact/Grasp Counterfactual Match (n=178)")
    ax5.grid(axis="y", ls="--", alpha=0.35)
    ax5.legend(loc="upper center", ncol=3, framealpha=0.94, fontsize=6.2)

    # ---- Panel 6: Shared 3-Domain Visual Triptych (Clean ID | Visual OOD | Partial Occlusion 18%) ----
    ax6 = fig.add_subplot(gs[1, 2])
    with h5py.File(args.demos_h5, "r") as f:
        s0 = int(f["ep_starts"][0])
        L = int(f["ep_lengths"][0])
        sample_rgb = f["base_pixels"][s0 + L // 2]
    im_clean = sample_rgb
    im_ood = apply_domain_perturbation(sample_rgb, "visual_ood", ep_seed=8003, step_idx=10, camera="base_camera")
    im_occ = apply_domain_perturbation(sample_rgb, "partial_occlusion", ep_seed=8003, step_idx=10, camera="base_camera")
    gap = np.full((224, 6, 3), 255, dtype=np.uint8)
    strip = np.concatenate([im_clean, gap, im_ood, gap, im_occ], axis=1)
    ax6.imshow(strip)
    ax6.set_xticks([112, 224 + 6 + 112, 2 * (224 + 6) + 112])
    ax6.set_xticklabels(["Clean ID", "Visual OOD\n(visual_ood.py)", "Partial Occ\n(~18% base_cam)"])
    ax6.set_yticks([])
    ax6.set_title("Shared 3-Domain Blind Eval Views (PickCube-v1, 224²)")

    fig.suptitle(
        "Phase 4A: PickCube-v1 (3D Grasp/Lift, Zero Oracle Goal, Pure 16D Proprio) × Frozen Pretrained JEPA-v4\n"
        "Zero OOD/Occ Training Aug | Blind Pool 8000..8047 (n=48) | *DualView = base+hand Arm | *SmolVLA used 19D w/ goal_pos | GPU 2 Isolated",
        fontsize=10.0, fontweight="bold", y=0.975,
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=130, facecolor="white")
    plt.close(fig)
    size_kb = args.out_png.stat().st_size / 1024.0
    print(f"[make_phase4a_preview] Saved {args.out_png} ({size_kb:.1f} KB)")
    assert size_kb < 1024.0, f"Preview PNG exceeded 1 MB: {size_kb:.1f} KB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
