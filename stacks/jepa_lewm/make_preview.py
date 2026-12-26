#!/usr/bin/env python3
"""Generate concise <1MB Phase 1 JEPA preview figure:
Top row:
  (1) LeWorldModel (lucas-maes/le-wm) training convergence (Total / Pred MSE / SIGReg)
  (2) Latent Anti-Collapse & Isotropy health (Effective Rank & Per-Dim Std)
  (3) Fork-JEPA vs Passive-Only counterfactual discriminability (Branch Match Acc & Delta Cosine)
Bottom row:
  (4) Fork-JEPA counterfactual state visualization:
      Shared s_t -> Branch 1 (a_1) -> Rollback (max_abs_diff == 0.0) -> Branch 2 (a_2) & |B1 - B2| Pixel Diff
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 1 JEPA + Fork-JEPA preview PNG (<1MB)")
    parser.add_argument("--lewm-json", type=Path, required=True)
    parser.add_argument("--fork-json", type=Path, required=True)
    parser.add_argument("--sample-npz", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    lewm = json.loads(args.lewm_json.read_text(encoding="utf-8"))
    fork = json.loads(args.fork_json.read_text(encoding="utf-8"))
    vis = np.load(args.sample_npz)

    fig = plt.figure(figsize=(15.6, 8.6), dpi=125, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.46)

    # Suptitle with key verified metrics
    lewm_conv = lewm["convergence"]
    lewm_h = lewm["final_latent_health"]
    fork_aud = fork["fork_collection_audit"]
    cmp_m = fork["ablation_comparison"]
    fig.suptitle(
        f"Phase 1 Side Track — LeWorldModel (lucas-maes/le-wm MIT @ {lewm['model']['upstream_sha'][:8]}) + Fork-JEPA Probe (Single RTX 4090)\n"
        f"LeWM Loss: {lewm_conv['epoch1_train_total_loss']:.3f}→{lewm_conv['final_train_total_loss']:.3f} | "
        f"EffRank: {lewm_h['effective_rank']:.1f}/192 | Probe R²={lewm['physical_probe']['r2_mean']:.3f} | "
        f"Fork Rollback max_abs_diff={fork_aud['rollback_full_physics_max_abs_diff']:.1f} ({fork_aud['num_forks']} forks) | "
        f"Branch Match: {cmp_m['fork_jepa_val_branch_match_acc']*100:.1f}% vs {cmp_m['passive_only_val_branch_match_acc']*100:.1f}%",
        fontsize=10.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1 (Top-Left, cols 0..1): LeWorldModel Training Curves (dual y-axis for Total/Pred vs SIGReg)
    ax1 = fig.add_subplot(gs[0, 0:2])
    hist = lewm["history"]
    epochs = [h["epoch"] for h in hist]
    tr_tot = [h["train_total_loss"] for h in hist]
    tr_pred = [h["train_pred_loss"] for h in hist]
    tr_sig = [h["train_sigreg_loss"] for h in hist]
    val_ep = [h["epoch"] for h in hist if "val_total_loss" in h]
    val_tot = [h["val_total_loss"] for h in hist if "val_total_loss" in h]
    val_pred = [h["val_pred_loss"] for h in hist if "val_pred_loss" in h]

    p1 = ax1.plot(epochs, tr_tot, label="Train Total (Pred + 0.09·SIGReg)", color="#1f77b4", lw=2.2)
    p2 = ax1.plot(epochs, tr_pred, label="Train Pred MSE", color="#2ca02c", lw=1.9)
    p3 = ax1.plot(val_ep, val_tot, "o-", label="Val Total", color="#1f77b4", ms=4.5, alpha=0.8)
    p4 = ax1.plot(val_ep, val_pred, "s--", label="Val Pred MSE", color="#2ca02c", ms=4.2, alpha=0.8)
    ax1.set_ylim(0, max(tr_tot) * 1.08)
    ax1.set_xlabel("Epoch", fontsize=9)
    ax1.set_ylabel("Total / Pred MSE Loss", fontsize=9, color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(True, alpha=0.25)

    ax1b = ax1.twinx()
    p5 = ax1b.plot(epochs, tr_sig, label="Train SIGReg (Epps-Pulley)", color="#ff7f0e", lw=1.8, ls="--")
    ax1b.set_ylabel("SIGReg Statistic", fontsize=9, color="#ff7f0e")
    ax1b.tick_params(axis="y", labelcolor="#ff7f0e")
    ax1b.set_ylim(0, max(tr_sig) * 1.08)

    ax1.set_title(
        f"LeWorldModel Convergence ({lewm['model']['total_params']/1e6:.2f}M params, Peak VRAM {lewm['performance']['peak_reserved_mib']:.0f} MiB)",
        fontsize=9.6,
        fontweight="bold",
    )
    lns1 = p1 + p2 + p3 + p4 + p5
    ax1.legend(lns1, [l.get_label() for l in lns1], fontsize=7.6, loc="upper right", frameon=True)

    # Panel 2 (Top-Mid-Right, col 2): Latent Anti-Collapse / Isotropy Trajectory
    ax2 = fig.add_subplot(gs[0, 2])
    val_rank = [h["effective_rank"] for h in hist if "effective_rank" in h]
    val_std = [h["mean_dim_std"] for h in hist if "mean_dim_std" in h]
    val_min_std = [h["min_dim_std"] for h in hist if "min_dim_std" in h]

    l1 = ax2.plot(val_ep, val_rank, "o-", color="#9467bd", lw=2.0, label="Effective Rank (of 192)")
    ax2.set_ylabel("Effective Rank", color="#9467bd", fontsize=9)
    ax2.tick_params(axis="y", labelcolor="#9467bd")
    ax2.set_ylim(0, max(30.0, max(val_rank) * 1.25))
    ax2.set_xlabel("Epoch", fontsize=9)
    ax2.set_title("SIGReg Anti-Collapse & Isotropy", fontsize=9.6, fontweight="bold")
    ax2.grid(True, alpha=0.25)

    ax2b = ax2.twinx()
    l2 = ax2b.plot(val_ep, val_std, "s--", color="#d62728", lw=1.7, label="Mean Dim Std (~1.0)")
    l3 = ax2b.plot(val_ep, val_min_std, "^:", color="#8c564b", lw=1.5, label="Min Dim Std (>0.2)")
    ax2b.set_ylabel("Per-Dim Std", color="#d62728", fontsize=9)
    ax2b.tick_params(axis="y", labelcolor="#d62728")
    ax2b.set_ylim(0, 1.35)
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], fontsize=7.2, loc="lower right", frameon=True)

    # Panel 3 (Top-Right, col 3): Fork-JEPA vs Passive-Only Counterfactual Ablation
    ax3 = fig.add_subplot(gs[0, 3])
    fh = fork["fork_jepa"]["history"]
    ph = fork["passive_only_control"]["history"]
    f_ep = [h["epoch"] for h in fh if "val_branch_match_acc" in h]
    f_acc = [h["val_branch_match_acc"] * 100.0 for h in fh if "val_branch_match_acc" in h]
    p_acc = [h["val_branch_match_acc"] * 100.0 for h in ph if "val_branch_match_acc" in h]
    f_cos = [h["val_fork_diff_cos"] * 100.0 for h in fh if "val_fork_diff_cos" in h]
    p_cos = [h["val_fork_diff_cos"] * 100.0 for h in ph if "val_fork_diff_cos" in h]

    ax3.plot(f_ep, f_acc, "o-", color="#1b9e77", lw=2.0, label="Fork-JEPA Match Acc (%)")
    ax3.plot(f_ep, p_acc, "s--", color="#7570b3", lw=1.8, label="Passive-Only Match Acc (%)")
    ax3.plot(f_ep, f_cos, "^:", color="#d95f02", lw=1.6, label="Fork-JEPA Δz Cos (×100)")
    ax3.plot(f_ep, p_cos, "v:", color="#e7298a", lw=1.4, label="Passive Δz Cos (×100)")
    ax3.axhline(50.0, color="gray", ls=":", lw=1.0, alpha=0.7)
    n_val_forks = int(fork["split"]["val_forks"])
    ax3.set_title(f"Fork-JEPA vs Passive-Only ({n_val_forks} Val Forks)", fontsize=9.6, fontweight="bold")
    ax3.set_xlabel("Epoch", fontsize=9)
    ax3.set_ylabel("Accuracy (%) / Cos×100", fontsize=9)
    ax3.set_ylim(0, 105)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=7.2, loc="center right", bbox_to_anchor=(0.99, 0.30), frameon=True)

    # Bottom row (cols 0..3): Counterfactual Same-State Fork Visual Comparison
    s_t = vis["s_t_rgb"]
    f1 = vis["fut1_rgb"]
    f2 = vis["fut2_rgb"]
    a1 = vis["act1"]
    a2 = vis["act2"]
    rb_diff = float(vis["rollback_diff"])
    fork_id = int(vis["sample_fork_idx"])
    diff_img = np.clip(np.abs(f1.astype(np.float32) - f2.astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)

    panels = [
        (s_t, f"Shared State $s_t$ (Val Fork #{fork_id})\nSnapshot mjSTATE_INTEGRATION"),
        (f1, f"Branch 1: $a_1$=[{a1[0]:+.2f}, {a1[1]:+.2f}]\nResulting State $s_{{t+1}}^{{(1)}}$"),
        (f2, f"Rollback (diff={rb_diff:.1f}) → $a_2$=[{a2[0]:+.2f}, {a2[1]:+.2f}]\nCounterfactual State $s_{{t+1}}^{{(2)}}$"),
        (diff_img, f"3× |Branch 1 − Branch 2| RGB Diff\nMean L1={np.mean(np.abs(f1.astype(float)-f2.astype(float))):.2f} (Causal Effect Δz)"),
    ]
    for idx, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(img)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
            spine.set_linewidth(1.0)

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=125, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    size_kb = args.out_png.stat().st_size / 1024.0
    assert size_kb < 1024.0, f"Preview PNG too large: {size_kb:.1f} KB >= 1024 KB"
    print(f"[make_preview] Saved {args.out_png} ({size_kb:.1f} KB < 1024 KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
