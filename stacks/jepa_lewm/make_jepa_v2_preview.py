#!/usr/bin/env python3
"""Generate High-Density Zero-Overlap Preview Chart (<1 MB) for JEPA v2 9-Bug Fix + Exp A & Exp B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visual_ood import apply_visual_ood


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate jepa_v2_exp_ab_preview.png (<1 MB)")
    parser.add_argument("--exp-a-json", type=Path, required=True)
    parser.add_argument("--exp-b-wm-json", type=Path, required=True)
    parser.add_argument("--exp-b-eval-json", type=Path, required=True)
    parser.add_argument("--demos-expa-h5", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    exp_a = json.loads(args.exp_a_json.read_text(encoding="utf-8"))
    wm = json.loads(args.exp_b_wm_json.read_text(encoding="utf-8"))
    ev = json.loads(args.exp_b_eval_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
    })

    fig = plt.figure(figsize=(15.2, 8.8), dpi=130, facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.28, left=0.055, right=0.985, top=0.89, bottom=0.075)

    # ---- Panel 1: Exp A (3-Seed Clean-Room Spatial BPTT: ID & Visual OOD) ----
    ax1 = fig.add_subplot(gs[0, 0])
    pid = exp_a["pooled_3seed_id"]
    pood = exp_a["pooled_3seed_ood"]
    x = np.arange(2)
    w = 0.34
    bc_vals = [pid["bc_only_sr"] * 100.0, pood["bc_only_sr"] * 100.0]
    aux_vals = [pid["aux_bptt_sr"] * 100.0, pood["aux_bptt_sr"] * 100.0]
    b1 = ax1.bar(x - w / 2, bc_vals, w, label="BC-Only (λ_fut=0)", color="#4C78A8", edgecolor="#222", lw=0.6)
    b2 = ax1.bar(x + w / 2, aux_vals, w, label="Aux-BPTT (λ_fut=1)", color="#F58518", edgecolor="#222", lw=0.6)

    # Overlay individual seed dots (3 seeds)
    for tseed, rec in exp_a["per_seed"].items():
        ax1.scatter(
            [0 - w / 2, 1 - w / 2],
            [rec["cleanroom_bc_only"]["eval_id"]["success_rate"] * 100, rec["cleanroom_bc_only"]["eval_ood"]["success_rate"] * 100],
            color="#1B3B5F", s=20, zorder=5,
        )
        ax1.scatter(
            [0 + w / 2, 1 + w / 2],
            [rec["cleanroom_aux_bptt"]["eval_id"]["success_rate"] * 100, rec["cleanroom_aux_bptt"]["eval_ood"]["success_rate"] * 100],
            color="#8C3D00", s=20, zorder=5,
        )

    for bars, seed_maxs in [
        (b1, [max(rec["cleanroom_bc_only"]["eval_id"]["success_rate"] * 100 for rec in exp_a["per_seed"].values()),
              max(rec["cleanroom_bc_only"]["eval_ood"]["success_rate"] * 100 for rec in exp_a["per_seed"].values())]),
        (b2, [max(rec["cleanroom_aux_bptt"]["eval_id"]["success_rate"] * 100 for rec in exp_a["per_seed"].values()),
              max(rec["cleanroom_aux_bptt"]["eval_ood"]["success_rate"] * 100 for rec in exp_a["per_seed"].values())]),
    ]:
        for bar, smax in zip(bars, seed_maxs):
            h = bar.get_height()
            y_txt = min(109.0, max(h, smax) + 2.8)
            ax1.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([
        f"ID (n=144)\nΔ={pid['sr_diff_pct_pts']:+.1f}pp, p={pid['mcnemar_exact_p_2sided']:.3f}",
        f"Visual OOD (n=144)\nΔ={pood['sr_diff_pct_pts']:+.1f}pp, p={pood['mcnemar_exact_p_2sided']:.3f}",
    ])
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Closed-Loop Success Rate (%)")
    ax1.set_title("Exp A: Clean-Room ResNet18+BPTT (3-Seed, 16D Proprio)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper right", framealpha=0.9)

    # ---- Panel 2: Exp B1 (Equal-SNR Frozen Flow: ID & Visual OOD) ----
    ax2 = fig.add_subplot(gs[0, 1])
    encs = ["fork_jepa_v2", "passive_jepa_v2", "random_vit"]
    enc_labels = ["Fork-v2", "Passive-v2", "Rand-ViT"]
    colors_e = ["#2E8B57", "#4C78A8", "#9E9E9E"]
    x2 = np.arange(2)
    w2 = 0.25
    for idx, (ek, el, col) in enumerate(zip(encs, enc_labels, colors_e)):
        vals = [ev["b1_equal_snr_flow_id"][ek]["success_rate"] * 100.0, ev["b1_equal_snr_flow_ood"][ek]["success_rate"] * 100.0]
        bars = ax2.bar(x2 + (idx - 1) * w2, vals, w2, label=el, color=col, edgecolor="#222", lw=0.6)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, min(104.5, h + 1.5), f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    st_id_fp = ev["b1_paired_stats_id"]["fork_jepa_v2__vs__passive_jepa_v2"]
    st_ood_fr = ev["b1_paired_stats_ood"]["fork_jepa_v2__vs__random_vit"]
    ax2.set_xticks(x2)
    ax2.set_xticklabels([
        f"ID (n=48, Eq-SNR)\nF vs P p={st_id_fp['mcnemar_exact_p_2sided']:.3f}",
        f"Visual OOD (n=48, Eq-SNR)\nF vs R p={st_ood_fr['mcnemar_exact_p_2sided']:.3f}",
    ])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Closed-Loop Success Rate (%)")
    ax2.set_title("Exp B1: Equal-SNR Frozen Flow (Bug #9 Fixed, 8000..8047)")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", framealpha=0.9)

    # ---- Panel 3: Exp B World-Model Health, Dynamics & 6D Physical Probes ----
    ax3 = fig.add_subplot(gs[0, 2])
    metrics_labels = ["Branch\nMatch", "Contact\nMatch", "Δz Cos\n(×100)", "6D Probe\nR²(×100)", "5D Probe\nR²(×100)"]
    fv = wm["fork_jepa_v2"]["final_val"]
    pv = wm["passive_jepa_v2"]["final_val"]
    rv = wm["random_vit_control"]["final_val"]
    p_comp = wm["ablation_comparison"]["same_basis_probe_comparison"]
    vals_f = [fv["val_branch_match_acc"] * 100, fv["val_contact_branch_match_acc"] * 100, fv["val_fork_diff_cos"] * 100,
              p_comp["probe_6d_cube_xyz_tcp_xyz_r2"]["fork_jepa_v2"] * 100, p_comp["probe_5d_nondegenerate_r2"]["fork_jepa_v2"] * 100]
    vals_p = [pv["val_branch_match_acc"] * 100, pv["val_contact_branch_match_acc"] * 100, pv["val_fork_diff_cos"] * 100,
              p_comp["probe_6d_cube_xyz_tcp_xyz_r2"]["passive_jepa_v2"] * 100, p_comp["probe_5d_nondegenerate_r2"]["passive_jepa_v2"] * 100]
    vals_r = [rv["val_branch_match_acc"] * 100, rv["val_contact_branch_match_acc"] * 100, rv["val_fork_diff_cos"] * 100,
              p_comp["probe_6d_cube_xyz_tcp_xyz_r2"]["random_vit"] * 100, p_comp["probe_5d_nondegenerate_r2"]["random_vit"] * 100]
    x3 = np.arange(len(metrics_labels))
    w3 = 0.25
    ax3.bar(x3 - w3, vals_f, w3, label=f"Fork-v2 (rank={fv['effective_rank']:.1f})", color="#2E8B57", edgecolor="#222", lw=0.5)
    ax3.bar(x3, vals_p, w3, label=f"Passive-v2 (rank={pv['effective_rank']:.1f})", color="#4C78A8", edgecolor="#222", lw=0.5)
    ax3.bar(x3 + w3, vals_r, w3, label=f"Rand-ViT (rank={rv['effective_rank']:.1f})", color="#9E9E9E", edgecolor="#222", lw=0.5)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(metrics_labels)
    ax3.set_ylim(0, 115)
    ax3.set_ylabel("Score / Accuracy (%)")
    ax3.set_title("Exp B Stage 1: Fixed Dynamics & 6D Probes")
    ax3.grid(axis="y", ls="--", alpha=0.35)
    ax3.legend(loc="upper right", framealpha=0.9, fontsize=7.0)

    # ---- Panel 4: Exp B2 Horizon-Matched (H=4) Subgoal Reach SR & Combined Error ----
    ax4 = fig.add_subplot(gs[1, 0])
    b2 = ev["b2_horizon_matched_results"]
    modes_b2 = ["cem", "flow_n1", "flow_rerank16"]
    mode_labels = ["H=4 CEM", "H=4 Flow N=1", "H=4 Rerank-16"]
    x4 = np.arange(len(modes_b2))
    w4 = 0.25
    for idx, (ek, el, col) in enumerate(zip(encs, enc_labels, colors_e)):
        srs = [b2[f"{mk}__{ek}"]["subgoal_success_rate"] * 100.0 for mk in modes_b2]
        bars = ax4.bar(x4 + (idx - 1) * w4, srs, w4, label=el, color=col, edgecolor="#222", lw=0.5)
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2, min(104.5, h + 1.5), f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(mode_labels)
    ax4.set_ylim(0, 114)
    ax4.set_ylabel("H=4 Subgoal Reach SR (%)")
    ax4.set_title("Exp B2: Horizon-Matched Subgoal Planning & Rerank (A3)")
    ax4.grid(axis="y", ls="--", alpha=0.35)
    ax4.legend(loc="upper left", framealpha=0.9, fontsize=7.0)

    # ---- Panel 5: Exp B2 Combined Error (cm) & K=1..4 Rollout MSE ----
    ax5 = fig.add_subplot(gs[1, 1])
    for idx, (ek, el, col) in enumerate(zip(encs, enc_labels, colors_e)):
        errs_cm = [b2[f"{mk}__{ek}"]["mean_combined_err_m"] * 100.0 for mk in modes_b2]
        bars = ax5.bar(x4 + (idx - 1) * w4, errs_cm, w4, label=el, color=col, edgecolor="#222", lw=0.5)
        for bar in bars:
            h = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax5.set_xticks(x4)
    ax5.set_xticklabels(mode_labels)
    ax5.set_ylim(0, 26.5)
    ax5.set_ylabel("Mean Combined Subgoal Error (cm, ↓ better)")
    ax5.set_title("Exp B2: Subgoal Error (Cube + 0.5·TCP, cm) — Lower is Better")
    ax5.grid(axis="y", ls="--", alpha=0.35)
    ax5.legend(loc="upper right", framealpha=0.9, fontsize=7.0)

    # ---- Panel 6: Visual OOD Side-by-Side Sample (Clean vs Shared OOD seed=8000) ----
    ax6 = fig.add_subplot(gs[1, 2])
    with h5py.File(args.demos_expa_h5, "r") as f:
        clean_img = f["pixels"][10]
    ood_img = apply_visual_ood(clean_img, ep_seed=8000, step_idx=0)
    sep = np.full((clean_img.shape[0], 6, 3), 255, dtype=np.uint8)
    pair = np.concatenate([clean_img, sep, ood_img], axis=1)
    ax6.imshow(pair)
    ax6.set_xticks([clean_img.shape[1] * 0.5, clean_img.shape[1] * 1.5 + 6])
    ax6.set_xticklabels(["Nominal ID (224×224)", "Shared Visual OOD (seed=8000)"])
    ax6.set_yticks([])
    mad = float(np.mean(np.abs(ood_img.astype(np.float32) - clean_img.astype(np.float32))))
    ax6.set_title(f"Shared Deterministic Visual OOD Shift (MAD={mad:.1f}/255)")

    sig_share_f = wm["fork_jepa_v2"]["final_train_sigreg_share_pct"]
    k4_f = wm["fork_jepa_v2"]["final_multistep_rollout"]["val_rollout_mse_k4"]
    k4_p = wm["passive_jepa_v2"]["final_multistep_rollout"]["val_rollout_mse_k4"]
    fig.suptitle(
        f"JEPA v2 (9-Bug Fix + A1-A4) & Clean-Room Exp A / World-Model Exp B  |  Blind Pool 8000..8047 (n=48)\n"
        f"SIGReg Share: {sig_share_f:.1f}% (vs 95.6% Wave 1) | Equal-Batch SIGReg: 1.000x | K=4 Rollout MSE: Fork={k4_f:.4f}, Passive={k4_p:.4f}",
        fontsize=10.5,
        fontweight="bold",
        y=0.975,
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=130)
    plt.close(fig)
    sz_kb = args.out_png.stat().st_size / 1024.0
    assert sz_kb < 1024.0, f"Preview PNG exceeded 1MB: {sz_kb:.1f} KB"
    print(f"[make_jepa_v2_preview] Saved {args.out_png} ({sz_kb:.1f} KB < 1024 KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
