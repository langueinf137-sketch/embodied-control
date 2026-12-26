#!/usr/bin/env python3
"""Generate <1MB Phase 2 Track 2 preview figure:
Top row:
  (1) 8-DoF ManiSkill 3 PushCube-v1 Fork-JEPA vs Passive-Only ablation curves
  (2) Head-to-Head Closed-Loop Success Rate & Planning Latency (log ms) — 8-DoF CEM-MPC vs Flow-in-JEPA-Latent (+ Best-of-16)
  (3) Final Cube-to-Goal Distance Distribution across 24 Unseen Seeds (5000..5023)
Bottom row:
  (4) 8-DoF ManiSkill 3 Contact Counterfactual Fork strip:
      Shared State s_t -> Branch 1 (a1) -> Lossless Rollback -> Branch 2 (a2) -> 3x |Branch 1 - Branch 2| RGB Diff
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
    parser = argparse.ArgumentParser(description="Generate Phase 2 Track 2 preview PNG (<1MB)")
    parser.add_argument("--collect-json", type=Path, required=True)
    parser.add_argument("--fork-json", type=Path, required=True)
    parser.add_argument("--flow-json", type=Path, required=True)
    parser.add_argument("--sample-npz", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    coll = json.loads(args.collect_json.read_text(encoding="utf-8"))
    fork = json.loads(args.fork_json.read_text(encoding="utf-8"))
    flow = json.loads(args.flow_json.read_text(encoding="utf-8"))
    vis = np.load(args.sample_npz)

    fig = plt.figure(figsize=(15.8, 8.8), dpi=125, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.44)

    fa = coll["fork_audit"]
    ab = fork["ablation_comparison"]
    cmp_m = flow["head_to_head_comparison"]
    fig.suptitle(
        f"Phase 2 Track 2 — ManiSkill 3 8-DoF Contact Fork-JEPA (le-wm @ {fork['upstream_lewm_sha'][:8]}) + Flow-in-JEPA-Latent vs CEM-MPC\n"
        f"Rollback: qpos/qvel/obj=0.0, {fa['rollback_rgb_exact_zero_pixel_fraction']*100:.4f}% rgb=0 ({fa['num_forks']} forks, {fa['active_contact_forks_gt_2mm']} contact) | "
        f"Fork Match: {ab['fork_jepa_val_branch_match_acc']*100:.1f}% vs {ab['passive_only_val_branch_match_acc']*100:.1f}% | "
        f"24-Seed SR: CEM {cmp_m['cem_success_rate']*100:.1f}% → Flow {cmp_m['flow_n1_success_rate']*100:.1f}% / Rerank16 {cmp_m['flow_rerank_n16_success_rate']*100:.1f}% "
        f"({cmp_m['latency_speedup_flow_n1_vs_cem']:.1f}× / {cmp_m['latency_speedup_flow_rerank_vs_cem']:.1f}× faster)",
        fontsize=10.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1 (Top-Left, cols 0..1): 8-DoF ManiSkill Fork-JEPA vs Passive-Only Ablation
    ax1 = fig.add_subplot(gs[0, 0:2])
    fh = fork["fork_jepa"]["history"]
    ph = fork["passive_only_control"]["history"]
    eps = [h["epoch"] for h in fh if "val_branch_match_acc" in h]
    f_acc = [h["val_branch_match_acc"] * 100.0 for h in fh if "val_branch_match_acc" in h]
    p_acc = [h["val_branch_match_acc"] * 100.0 for h in ph if "val_branch_match_acc" in h]
    f_cacc = [h["val_contact_branch_match_acc"] * 100.0 for h in fh if "val_contact_branch_match_acc" in h]
    f_cos = [h["val_fork_diff_cos"] * 100.0 for h in fh if "val_fork_diff_cos" in h]
    p_cos = [h["val_fork_diff_cos"] * 100.0 for h in ph if "val_fork_diff_cos" in h]

    ax1.plot(eps, f_acc, "o-", color="#1b9e77", lw=2.2, label="Fork-JEPA Match Acc (All Val %)")
    ax1.plot(eps, f_cacc, "d--", color="#006837", lw=1.6, alpha=0.85, label="Fork-JEPA Match Acc (Active Contact %)")
    ax1.plot(eps, p_acc, "s--", color="#7570b3", lw=1.9, label="Passive-Only Match Acc (%)")
    ax1.plot(eps, f_cos, "^:", color="#d95f02", lw=1.7, label="Fork-JEPA Δz Cos (×100)")
    ax1.plot(eps, p_cos, "v:", color="#e7298a", lw=1.5, label="Passive-Only Δz Cos (×100)")
    ax1.axhline(50.0, color="gray", ls=":", lw=1.0, alpha=0.7)
    n_va = int(fork["split"]["val_forks"])
    fv = fork["fork_jepa"]["final_val"]
    ax1.set_title(
        f"8-DoF PushCube Fork-JEPA Ablation ({n_va} Val Forks, EffRank={fv['effective_rank']:.1f}, MinStd={fv['min_dim_std']:.2f})",
        fontsize=9.3,
        fontweight="bold",
    )
    ax1.set_xlabel("Epoch", fontsize=9)
    ax1.set_ylabel("Accuracy (%) / Cos×100", fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.3, loc="center right", bbox_to_anchor=(0.99, 0.34), frameon=True)

    # Panel 2 (Top-Mid-Right, col 2): Success Rate vs Latency (Dual-Axis Bar Chart)
    ax2 = fig.add_subplot(gs[0, 2])
    labels = ["CEM-MPC\n(8-DoF)", "Flow-Latent\n(N=1)", "Flow+JEPA\nRerank-16"]
    srs = [
        cmp_m["cem_success_rate"] * 100.0,
        cmp_m["flow_n1_success_rate"] * 100.0,
        cmp_m["flow_rerank_n16_success_rate"] * 100.0,
    ]
    lats = [
        cmp_m["cem_avg_plan_ms"],
        cmp_m["flow_n1_avg_plan_ms"],
        cmp_m["flow_rerank_n16_avg_plan_ms"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, srs, width=w, color=["#8da0cb", "#1b9e77", "#2b8cbe"], label="Success Rate (%)")
    ax2.set_ylabel("Closed-Loop SR (%)", color="#1b9e77", fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.grid(True, axis="y", alpha=0.25)
    for rect, v in zip(b1, srs):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2b = ax2.twinx()
    b2 = ax2b.bar(x + w / 2, lats, width=w, color="#fc8d62", alpha=0.82, label="Latency (ms, log)")
    ax2b.set_yscale("log")
    ax2b.set_ylabel("Avg Plan Latency (ms, log)", color="#d95f02", fontsize=9)
    ax2b.tick_params(axis="y", labelcolor="#d95f02")
    ax2b.set_ylim(1.0, max(lats) * 4.5)
    for rect, v in zip(b2, lats):
        ax2b.text(rect.get_x() + rect.get_width() / 2.0, v * 1.18, f"{v:.1f}ms", ha="center", va="bottom", fontsize=7.5, color="#b34700", fontweight="bold")
    ax2.set_title("SR & Plan Latency (24 Unseen Seeds)", fontsize=9.3, fontweight="bold")

    # Panel 3 (Top-Right, col 3): Final Cube-to-Goal Distance Box/Scatter Comparison
    ax3 = fig.add_subplot(gs[0, 3])
    d_cem = [e["final_dist_m"] * 100.0 for e in flow["eval_cem_mpc_8dof"]["episodes"]]
    d_f1 = [e["final_dist_m"] * 100.0 for e in flow["eval_flow_in_latent_n1"]["episodes"]]
    d_fr = [e["final_dist_m"] * 100.0 for e in flow["eval_flow_in_latent_rerank_n16"]["episodes"]]
    bp = ax3.boxplot([d_cem, d_f1, d_fr], tick_labels=["CEM", "Flow-1", "Rerank-16"], patch_artist=True, widths=0.52)
    for patch, col in zip(bp["boxes"], ["#8da0cb", "#66c2a5", "#2b8cbe"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for idx_d, vals in enumerate([d_cem, d_f1, d_fr], start=1):
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax3.scatter(np.full(len(vals), idx_d) + jitter, vals, s=14, color="#222222", alpha=0.65, zorder=3)
    ax3.axhline(10.0, color="#d62728", ls="--", lw=1.3, label="Goal Radius (10 cm)")
    ax3.set_ylabel("Final Cube-to-Goal Dist (cm)", fontsize=9)
    ax3.set_title("Final Error Across 24 Unseen Seeds", fontsize=9.3, fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.25)
    ax3.legend(fontsize=7.5, loc="upper right")

    # Bottom row (cols 0..3): ManiSkill 3 8-DoF Contact Counterfactual Fork Visualization
    s_t = vis["s_t_rgb"]
    f1 = vis["fut1_rgb"]
    f2 = vis["fut2_rgb"]
    cube_div_cm = float(vis["cube_div_m"]) * 100.0
    rb_q = float(vis["rb_qpos_diff"])
    rb_o = float(vis["rb_obj_diff"])
    fork_id = int(vis["sample_fork_idx"])
    diff_img = np.clip(np.abs(f1.astype(np.float32) - f2.astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)
    rgb_l1 = float(np.mean(np.abs(f1.astype(np.float32) - f2.astype(np.float32))))

    panels = [
        (s_t, f"Shared Contact State $s_t$ (Val Fork #{fork_id})\nManiSkill 3 PushCube-v1 (8-DoF CPU PhysX)"),
        (f1, f"Branch 1: 8-DoF Action $a_1$\nResulting Contact State $s_{{t+1}}^{{(1)}}$"),
        (f2, f"Rollback (qpos/obj={rb_q:.0f}/{rb_o:.0f}) → $a_2$\nCounterfactual State $s_{{t+1}}^{{(2)}}$"),
        (diff_img, f"3× |Branch 1 − Branch 2| RGB Diff\nCube Δ={cube_div_cm:.2f} cm, Mean RGB L1={rgb_l1:.2f}"),
    ]
    for idx, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(img)
        ax.set_title(title, fontsize=8.6, fontweight="bold")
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
    print(f"[make_track2_preview] Saved {args.out_png} ({size_kb:.1f} KB < 1024 KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
