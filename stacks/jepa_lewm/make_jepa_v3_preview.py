#!/usr/bin/env python3
"""Generate High-Density Zero-Overlap Preview Chart (<1 MB) for Phase 3A Pretrained Frozen Backbone JEPA-v3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = ["dinov2_fork_v3", "dinov2_passive_v3", "resnet18_fork_v3", "dinov2_raw"]
MODEL_LABELS = ["DINOv2\nFork-v3", "DINOv2\nPassive-v3", "ResNet18\nFork-v3", "DINOv2\nRaw"]
MODEL_SHORT = ["DINO-F", "DINO-P", "RN18-F", "DINO-Raw"]
MODEL_COLORS = ["#1F7A4C", "#3B75AF", "#E6842A", "#8C8C8C"]

METHOD_ORDER = ["cem", "flow_n1", "raw_l2_rerank16", "critic_rerank16"]
METHOD_LABELS = ["Pure CEM", "Flow N=1", "Raw-L2 R16", "Critic R16"]
METHOD_COLORS = ["#9E9E9E", "#4C78A8", "#E45756", "#2E8B57"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate jepa_v3_phase3a_preview.png (<1 MB)")
    parser.add_argument("--stage1-json", type=Path, required=True)
    parser.add_argument("--exp-c-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    s1 = json.loads(args.stage1_json.read_text(encoding="utf-8"))
    ec = json.loads(args.exp_c_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.3,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
    })

    fig = plt.figure(figsize=(15.6, 9.0), dpi=130, facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.27, left=0.052, right=0.985, top=0.885, bottom=0.085)

    # ---- Panel 1: Stage 1 Clean ID vs Visual OOD Branch Match & Clean<->OOD Latent Cosine ----
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(MODEL_ORDER))
    w = 0.26
    id_bm = [s1["models"][m]["clean_id_val"]["val_branch_match_acc"] * 100.0 for m in MODEL_ORDER]
    ood_bm = [s1["models"][m]["visual_ood_val"]["val_branch_match_acc"] * 100.0 for m in MODEL_ORDER]
    cos_st = [s1["models"][m]["physical_probes"]["clean_ood_latent_cos_mean"] * 100.0 for m in MODEL_ORDER]

    b1 = ax1.bar(x - w, id_bm, w, label="ID Branch Match (%)", color="#2E8B57", edgecolor="#222", lw=0.55)
    b2 = ax1.bar(x, ood_bm, w, label="OOD Branch Match (%)", color="#E6842A", edgecolor="#222", lw=0.55)
    b3 = ax1.bar(x + w, cos_st, w, label="Clean↔OOD Cos (×100)", color="#4C78A8", edgecolor="#222", lw=0.55)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, min(107.0, max(1.0, h) + 1.4), f"{h:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax1.axhline(50.0, color="#666", ls=":", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_LABELS)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Score (% / ×100)")
    ax1.set_title("Stage 1: Counterfactual Branch Match & OOD Invariance")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2, framealpha=0.94, fontsize=6.8)

    # ---- Panel 2: Stage 1 Clean-Trained 6D Physical Probes (Tested Clean ID vs Visual OOD) ----
    ax2 = fig.add_subplot(gs[0, 1])
    p6_id = [s1["models"][m]["physical_probes"]["clean_id_probes"]["probe_6d_cube_xyz_tcp_xyz"]["r2_mean"] * 100.0 for m in MODEL_ORDER]
    p6_ood = [s1["models"][m]["physical_probes"]["visual_ood_probes"]["probe_6d_cube_xyz_tcp_xyz"]["r2_mean"] * 100.0 for m in MODEL_ORDER]
    p5_ood = [s1["models"][m]["physical_probes"]["visual_ood_probes"]["probe_5d_nondegenerate"]["r2_mean"] * 100.0 for m in MODEL_ORDER]

    w2 = 0.26
    c1 = ax2.bar(x - w2, p6_id, w2, label="6D Probe ID R²", color="#3B75AF", edgecolor="#222", lw=0.55)
    c2 = ax2.bar(x, p6_ood, w2, label="6D Probe OOD R²", color="#E45756", edgecolor="#222", lw=0.55)
    c3 = ax2.bar(x + w2, p5_ood, w2, label="5D Non-Degen OOD R²", color="#72B7B2", edgecolor="#222", lw=0.55)
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            y_pos = h + 1.5 if h >= 0 else 1.5
            ax2.text(bar.get_x() + bar.get_width() / 2, min(105.0, y_pos), f"{h:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.axhline(0.0, color="#333", lw=0.8)
    y_min = min(0.0, min(p6_id + p6_ood + p5_ood) - 12.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODEL_LABELS)
    ax2.set_ylim(max(-40.0, y_min), 118)
    ax2.set_ylabel("Ridge Probe R² (×100)")
    ax2.set_title("Stage 1: Clean-Fit 6D/5D Probes (Zero-Shot OOD Test)")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", framealpha=0.92)

    # ---- Panel 3: Exp C1 Equal-SNR Frozen Flow Closed-Loop (ID vs Visual OOD, n=48) ----
    ax3 = fig.add_subplot(gs[0, 2])
    x3 = np.arange(2)
    w3 = 0.19
    for idx, (m, sl, col) in enumerate(zip(MODEL_ORDER, MODEL_SHORT, MODEL_COLORS)):
        vals = [ec["c1_flow_id"][m]["success_rate"] * 100.0, ec["c1_flow_ood"][m]["success_rate"] * 100.0]
        bars = ax3.bar(x3 + (idx - 1.5) * w3, vals, w3, label=sl, color=col, edgecolor="#222", lw=0.55)
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, min(104.0, h + 1.5), f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    # JEPA v2 scratch ViT OOD reference line (2.08%)
    ax3.axhline(2.08, color="#B22222", ls="--", lw=1.0, label="v2 Scratch OOD (2.1%)")
    p_id_fp = ec["c1_paired_stats_id"]["dinov2_fork_v3__vs__dinov2_passive_v3"]["mcnemar_exact_p_2sided"]
    p_ood_fr = ec["c1_paired_stats_ood"]["dinov2_fork_v3__vs__dinov2_raw"]["mcnemar_exact_p_2sided"]
    ax3.set_xticks(x3)
    ax3.set_xticklabels([
        f"Clean ID (n=48)\nDF vs DP p={p_id_fp:.3f}",
        f"Visual OOD (n=48)\nDF vs Raw p={p_ood_fr:.3f}",
    ])
    ax3.set_ylim(0, 122)
    ax3.set_ylabel("Closed-Loop Success Rate (%)")
    ax3.set_title("Exp C1: Equal-SNR Flow (Zero OOD Aug, 8000..8047)")
    ax3.grid(axis="y", ls="--", alpha=0.35)
    ax3.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.6)

    # ---- Panel 4: Exp C2 Clean ID H=4 Subgoal SR (4 Models × 4 Methods) ----
    ax4 = fig.add_subplot(gs[1, 0])
    w4 = 0.19
    for idx, (mode, ml, col) in enumerate(zip(METHOD_ORDER, METHOD_LABELS, METHOD_COLORS)):
        vals = [ec["c2_horizon_matched_id"][f"{mode}__{m}"]["subgoal_success_rate"] * 100.0 for m in MODEL_ORDER]
        bars = ax4.bar(x + (idx - 1.5) * w4, vals, w4, label=ml, color=col, edgecolor="#222", lw=0.55)
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, min(104.0, h + 1.4), f"{h:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(MODEL_LABELS)
    ax4.set_ylim(0, 120)
    ax4.set_ylabel("H=4 Subgoal Success Rate (%)")
    ax4.set_title("Exp C2 Clean ID: H=4 Subgoal Planning (4×4 Matrix)")
    ax4.grid(axis="y", ls="--", alpha=0.35)
    ax4.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.8)

    # ---- Panel 5: Exp C2 Visual OOD H=4 Subgoal SR (4 Models × 4 Methods) ----
    ax5 = fig.add_subplot(gs[1, 1])
    for idx, (mode, ml, col) in enumerate(zip(METHOD_ORDER, METHOD_LABELS, METHOD_COLORS)):
        vals = [ec["c2_horizon_matched_ood"][f"{mode}__{m}"]["subgoal_success_rate"] * 100.0 for m in MODEL_ORDER]
        bars = ax5.bar(x + (idx - 1.5) * w4, vals, w4, label=ml, color=col, edgecolor="#222", lw=0.55)
        for bar in bars:
            h = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width() / 2, min(104.0, h + 1.4), f"{h:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax5.set_xticks(x)
    ax5.set_xticklabels(MODEL_LABELS)
    ax5.set_ylim(0, 120)
    ax5.set_ylabel("H=4 Subgoal Success Rate (%)")
    ax5.set_title("Exp C2 Visual OOD: Zero-Shot H=4 Planning (4×4 Matrix)")
    ax5.grid(axis="y", ls="--", alpha=0.35)
    ax5.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.8)

    # ---- Panel 6: Exp C2 Combined Tracking Error (cm, lower is better) — ID & OOD ----
    ax6 = fig.add_subplot(gs[1, 2])
    # Compare Flow N=1 vs Raw-L2 R16 vs Critic R16 on OOD (solid) with ID Critic R16 markers
    w6 = 0.25
    err_f = [ec["c2_horizon_matched_ood"][f"flow_n1__{m}"]["mean_combined_err_m"] * 100.0 for m in MODEL_ORDER]
    err_l2 = [ec["c2_horizon_matched_ood"][f"raw_l2_rerank16__{m}"]["mean_combined_err_m"] * 100.0 for m in MODEL_ORDER]
    err_cr = [ec["c2_horizon_matched_ood"][f"critic_rerank16__{m}"]["mean_combined_err_m"] * 100.0 for m in MODEL_ORDER]
    err_cr_id = [ec["c2_horizon_matched_id"][f"critic_rerank16__{m}"]["mean_combined_err_m"] * 100.0 for m in MODEL_ORDER]

    e1 = ax6.bar(x - w6, err_f, w6, label="OOD Flow N=1", color="#4C78A8", edgecolor="#222", lw=0.55)
    e2 = ax6.bar(x, err_l2, w6, label="OOD Raw-L2 R16", color="#E45756", edgecolor="#222", lw=0.55)
    e3 = ax6.bar(x + w6, err_cr, w6, label="OOD Critic R16", color="#2E8B57", edgecolor="#222", lw=0.55)
    ax6.scatter(x + w6, err_cr_id, color="#111111", marker="D", s=26, zorder=6, label="ID Critic R16 (ref)")
    ymax6 = max(err_f + err_l2 + err_cr + [6.0]) * 1.32
    for bars in (e1, e2, e3):
        for bar in bars:
            h = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width() / 2, h + ymax6 * 0.018, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax6.set_xticks(x)
    ax6.set_xticklabels(MODEL_LABELS)
    ax6.set_ylim(0, ymax6)
    ax6.set_ylabel("Combined Error (cm, ↓ better)")
    ax6.set_title("Exp C2 OOD Tracking Error: Critic vs Raw-L2 vs Flow")
    ax6.grid(axis="y", ls="--", alpha=0.35)
    ax6.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.5)

    fig.suptitle(
        "Phase 3A: Frozen Pretrained Backbones (DINOv2-Small Apache-2.0 / ResNet-18) × JEPA-v3 + Calibrated Latent Value Critic\n"
        "Zero OOD Training Augmentation | Blind Pool 8000..8047 (n=48) | All 88 C2 Paired Stats Persisted | GPU 1 Atomic-Locked (GPU 0 <300 MiB)",
        fontsize=10.5, fontweight="bold", y=0.975,
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=130, facecolor="white")
    plt.close(fig)
    size_kb = args.out_png.stat().st_size / 1024.0
    print(f"[make_jepa_v3_preview] Saved {args.out_png} ({size_kb:.1f} KB)")
    assert size_kb < 1024.0, f"Preview PNG exceeded 1 MB: {size_kb:.1f} KB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
