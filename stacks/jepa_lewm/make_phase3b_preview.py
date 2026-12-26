#!/usr/bin/env python3
"""Generate clean, non-overlapping 2x2 Phase 3B V-JEPA 2-AC empirical summary chart (<1 MB)."""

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
    ap.add_argument("--colab-json", type=Path, required=True)
    ap.add_argument("--b2-aligned-json", type=Path, default=None)
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()

    rep = json.loads(args.report_json.read_text(encoding="utf-8"))
    colab = json.loads(args.colab_json.read_text(encoding="utf-8"))
    b2_aligned = json.loads(args.b2_aligned_json.read_text(encoding="utf-8")) if args.b2_aligned_json else None

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=135)
    fig.patch.set_facecolor("white")

    # ---- Panel A: Physical Probes (6D Cube+TCP R^2: Clean ID vs Shared Visual OOD) ----
    ax = axes[0, 0]
    p3b1 = rep["exp_3b1_zeroshot"]["physical_probes"]
    pad = rep["exp_3b2_adapted_train"]["stage1_diagnostics"]["physical_probes"]
    labels_a = ["V-JEPA2 Raw\n(1408d Pool)", "V-JEPA2 Raw\n(4x4 Spatial)", "V-JEPA2\nAdapted-v3"]
    clean_6d = [
        p3b1["mean_pooled_1408d"]["6d_cube_tcp_clean"]["r2_mean"],
        p3b1["spatial_4x4_pca384"]["6d_cube_tcp_clean"]["r2_mean"],
        pad["6d_cube_tcp_clean"]["r2_mean"],
    ]
    ood_6d = [
        p3b1["mean_pooled_1408d"]["6d_cube_tcp_ood"]["r2_mean"],
        p3b1["spatial_4x4_pca384"]["6d_cube_tcp_ood"]["r2_mean"],
        pad["6d_cube_tcp_ood"]["r2_mean"],
    ]
    x = np.arange(len(labels_a))
    w = 0.34
    b1 = ax.bar(x - w / 2, clean_6d, width=w, color="#2563eb", label="Clean ID 6D R²")
    b2 = ax.bar(x + w / 2, ood_6d, width=w, color="#f97316", label="Visual OOD 6D R²")
    ax.axhline(0.6960, color="#6b7280", linestyle="--", linewidth=1.2, label="JEPA-v2 Scratch Fork (ID 0.696)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0) + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(min(0.0, min(ood_6d) - 0.1), 1.08)
    ax.set_ylabel("Held-out 6D Ridge R²")
    ax.set_title("A. 3B-1/3B-2: Frozen 1.01B V-JEPA 2 6D Probes (Clean vs OOD)")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # ---- Panel B: Counterfactual Fork Matching (Zero-Shot DROID Predictor vs Adapted-v3) ----
    ax = axes[0, 1]
    dp = rep["exp_3b1_zeroshot"]["zeroshot_droid_predictor_forks"]
    s1d = rep["exp_3b2_adapted_train"]["stage1_diagnostics"]
    labels_b = ["DROID 0-Shot\nCam (ctx=1)", "DROID 0-Shot\nWorld (ctx=1)", "V-JEPA2\nAdapted (ID)", "V-JEPA2\nAdapted (OOD)"]
    all_m = [
        dp["camera_extrinsic_cv__ctx1"]["branch_match_l1_all"] * 100.0,
        dp["world_frame__ctx1"]["branch_match_l1_all"] * 100.0,
        s1d["branch_match_all"] * 100.0,
        s1d["branch_match_ood_all"] * 100.0,
    ]
    con_m = [
        dp["camera_extrinsic_cv__ctx1"]["branch_match_l1_contact"] * 100.0,
        dp["world_frame__ctx1"]["branch_match_l1_contact"] * 100.0,
        s1d["branch_match_contact"] * 100.0,
        s1d["branch_match_ood_contact"] * 100.0,
    ]
    x = np.arange(len(labels_b))
    b1 = ax.bar(x - w / 2, all_m, width=w, color="#0ea5e9", label=f"All Forks (n={s1d['n_val_forks']})")
    b2 = ax.bar(x + w / 2, con_m, width=w, color="#10b981", label=f"Active Contact (n={s1d['n_val_contact']})")
    ax.axhline(50.0, color="#ef4444", linestyle=":", linewidth=1.2, label="Random Chance (50%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Branch Match Accuracy (%)")
    ax.set_title("B. Zero-Shot DROID Predictor vs 9-Bug Adapted-v3 (Held-out Forks)")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # ---- Panel C: Exp 3B-2b Equal-SNR Flow Closed-Loop SR (Blind 8000..8047, n=48) ----
    ax = axes[1, 0]
    b1r = rep["exp_3b2_b1_closed_loop"]
    labels_c = ["V-JEPA2-Adapted-v3\n(192d Adapted)", "V-JEPA2-Raw\n(1408d Frozen)", "JEPA-v2 Scratch\nFork (Ref)"]
    id_sr = [
        b1r["flow_vjepa2_adapted_v3__id"]["success_rate"] * 100.0,
        b1r["flow_vjepa2_raw__id"]["success_rate"] * 100.0,
        85.42,
    ]
    ood_sr = [
        b1r["flow_vjepa2_adapted_v3__ood"]["success_rate"] * 100.0,
        b1r["flow_vjepa2_raw__ood"]["success_rate"] * 100.0,
        2.08,
    ]
    x = np.arange(len(labels_c))
    b1 = ax.bar(x - w / 2, id_sr, width=w, color="#4f46e5", label="Clean ID SR (n=48)")
    b2 = ax.bar(x + w / 2, ood_sr, width=w, color="#f59e0b", label="Shared Visual OOD SR (n=48)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    p_id = rep["exp_3b2_b1_paired_stats"]["adapted_vs_raw__id"]["mcnemar_exact_p_2sided"]
    p_ood = rep["exp_3b2_b1_paired_stats"]["adapted_vs_raw__ood"]["mcnemar_exact_p_2sided"]
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Closed-Loop PushCube Success (%)")
    ax.set_title(f"C. 3B-2b Equal-SNR Flow (8000..8047) | McNemar p: ID={p_id:.3f}, OOD={p_ood:.3f}")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # ---- Panel D: Exp 3B-2c H=4 Horizon-Matched Subgoal Planning ----
    ax = axes[1, 1]
    if b2_aligned is not None:
        b2r = b2_aligned["b2_horizon_matched_aligned"]
        panel_d_title = "D. 3B-2c H=4 Subgoal (Phase 3A/B2 Basis: c+0.5t, <=2.5/6.0cm)"
    else:
        b2r = rep["exp_3b2_b2_horizon_matched"]
        panel_d_title = "D. 3B-2c Horizon-Matched H=4 Subgoal Planning (Hit% & Mean Err cm)"
    keys_d = [
        ("hm_flow_n1__vjepa2_adapted_v3", "Adapted\nFlow N=1"),
        ("hm_rerank16__vjepa2_adapted_v3", "Adapted\nRerank-16"),
        ("hm_cem__vjepa2_adapted_v3", "Adapted\nCEM H=4"),
        ("hm_flow_n1__vjepa2_raw", "Raw\nFlow N=1"),
        ("hm_rerank16_droid__vjepa2_raw", "Raw+DROID\nRerank-16"),
    ]
    hits_d = [b2r[k]["subgoal_hit_rate"] * 100.0 for k, _ in keys_d]
    errs_d = [b2r[k]["mean_combined_err_m"] * 100.0 for k, _ in keys_d]  # cm
    x = np.arange(len(keys_d))
    bars = ax.bar(x, hits_d, width=0.52, color=["#2563eb", "#0284c7", "#7c3aed", "#64748b", "#0d9488"])
    for idx_b, bar in enumerate(bars):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%\n({errs_d[idx_b]:.1f}cm)", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys_d], fontsize=8.5)
    ax.set_ylim(0, max(hits_d + [30.0]) + 22.0)
    ax.set_ylabel("H=4 Subgoal Hit Rate (%)")
    ax.set_title(panel_d_title)

    cl4 = colab["colab_l4_verify"]
    cu = colab["cu_accounting"]
    fig.suptitle(
        f"Phase 3B: Real MIT V-JEPA 2-AC ({cl4['total_params']/1e9:.2f}B params, SHA {cl4['ckpt_sha256'][:10]}) | "
        f"Colab L4 Verified ({cu['cu_consumed']:.2f} CU, 0 Orphans) + RTX 4090 Blind Eval (8000..8047, n=48)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_png), dpi=135)
    plt.close(fig)
    print(f"[make_phase3b_preview] Saved {args.out_png} ({args.out_png.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
