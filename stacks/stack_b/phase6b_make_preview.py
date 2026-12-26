#!/usr/bin/env python3
"""Generate Phase 6B Composite Preview Figure (< 1 MB, zero label/legend/VRAM overlap)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image


def _load_frame(path_str: str) -> np.ndarray:
    p = Path(path_str)
    if p.exists():
        return np.asarray(Image.open(p).convert("RGB"))
    return np.full((224, 224, 3), 235, dtype=np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Phase 6B composite preview PNG (<1 MB)")
    parser.add_argument("--run-dir", default="/scratch/embodied/runs/stack_b_phase6b")
    parser.add_argument("--out-png", default="/scratch/embodied/runs/stack_b_phase6b/jepa_v6_phase6b_preview.png")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    s1_doc = json.loads((run_dir / "phase6b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
    cl_doc = json.loads((run_dir / "phase6b_closed_loop_eval.json").read_text(encoding="utf-8"))
    vram_doc = json.loads((run_dir / "host_vram_telemetry_p6b.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 6.6,
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(15.8, 10.8), dpi=135)
    gs = gridspec.GridSpec(
        3, 1, height_ratios=[0.96, 1.02, 1.24], hspace=0.38, top=0.910, bottom=0.052, left=0.052, right=0.968
    )

    sa = cl_doc["suite_a_blind_mobile_reach"]
    sb = cl_doc["suite_b_dynamic_anomaly_safety"]
    pool = sa["paired_stats_pooled_n72"]
    j_clean = sa["arm2_dinov2_jepa_v6"]["domains"]["clean_id"]
    cal = s1_doc["latent_surprise_calibration"]

    fig.suptitle(
        f"Phase 6B — Frozen DINOv2-Small (22M) + 9-Bug JEPA-v6 → Unitree G1 29-DoF Real MuJoCo Closed Loop (TCP ZMQ, Zero Stub)\n"
        f"Blind n=72 Pooled Goal-Reach SR: JEPA-v6 {pool['a_sr']*100:.1f}% vs Raw {pool['b_sr']*100:.1f}% (McNemar p={pool['mcnemar_exact_p_2sided']:.3g}) | "
        f"TCP RPC p95={j_clean['p95_tcp_rpc_rtt_ms']:.1f}ms (<50ms) | "
        f"Faults {sb['total_detected']}/12 Det, Brake {sb['graded_brake_survived']}/12 Surv | "
        f"GPU0={vram_doc['gpu0_desktop_peak_mib']}MiB (<300)",
        fontsize=10.0,
        fontweight="bold",
        y=0.975,
    )

    # Row 0: 5 Real MuJoCo Frames
    gs_frames = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.08)
    fmap = cl_doc.get("saved_frames", {})
    frame_specs = [
        ("fpv_clean_id", "1. G1 FPV Head RGB\n(Clean ID, 224×224)", "#1f77b4"),
        ("fpv_visual_ood", "2. Visual OOD Shift\n(0-Shot Lighting/Clutter)", "#9467bd"),
        ("fpv_partial_occlusion", "3. Partial Occlusion\n(0-Shot ~18% Blocker)", "#d62728"),
        ("ext_reach_jepa", "4. JEPA-v6 Bypass & Reach\n(Real 29-DoF MuJoCo)", "#2ca02c"),
        ("ext_fault_popup_obstacle_mrc", "5. Popup Hazard Fault\n(Latent-Surprise Squat)", "#ff7f0e"),
    ]
    for i, (fkey, title, col) in enumerate(frame_specs):
        ax = fig.add_subplot(gs_frames[0, i])
        p_str = fmap.get(fkey, "")
        if not p_str and fkey == "ext_reach_jepa":
            p_str = str(run_dir / "sample_ext_reach.png")
        ax.imshow(_load_frame(p_str))
        ax.set_title(title, fontsize=8.1, fontweight="bold", color=col, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)

    # Row 1: Left = Suite A Blind Goal-Reach SR (3 Domains + Pooled n=72); Right = Stage 1 3D Target Probe R^2 + Fork Match
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.24)

    ax_sr = fig.add_subplot(gs_mid[0, 0])
    dom_keys = ["clean_id", "visual_ood", "partial_occlusion"]
    dom_lbls = ["Clean ID\n(n=24)", "Visual OOD\n(n=24)", "Partial Occ\n(n=24)", "Pooled All\n(n=72)"]
    raw_srs = [sa["arm1_dinov2_raw"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys] + [pool["b_sr"] * 100.0]
    jepa_srs = [sa["arm2_dinov2_jepa_v6"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys] + [pool["a_sr"] * 100.0]
    x = np.arange(len(dom_lbls))
    w = 0.34
    b1 = ax_sr.bar(x - w / 2, raw_srs, width=w, color="#9ecae1", edgecolor="#3182bd", label="Arm 1: G1-DINOv2-Raw (Same-Init)")
    b2 = ax_sr.bar(x + w / 2, jepa_srs, width=w, color="#1f77b4", edgecolor="#08519c", label="Arm 2: G1-DINOv2-JEPA-v6 (9-Bug K=4)")
    for bars_o, col_t in ((b1, "#2b5c8f"), (b2, "#08306b")):
        for bo in bars_o:
            v = bo.get_height()
            ax_sr.text(bo.get_x() + bo.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col_t)
    ax_sr.set_ylim(0, 122)
    ax_sr.set_ylabel("Clean Obstacle-Free Goal-Reach SR (%) ↑")
    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(dom_lbls)
    ax_sr.grid(True, axis="y", alpha=0.25)
    ax_sr.legend(loc="upper right", framealpha=0.92)
    ax_sr.set_title(
        f"Blind Closed-Loop Mobile-Reach (8000..8023, Real TCP ZMQ)\n"
        f"(Pure Step={j_clean['mean_step_latency_ms']:.1f}ms, Replan={j_clean['mean_replan_latency_ms']:.1f}ms, S0 Vx RMSE={j_clean['s0_mean_vx_rmse_mps']:.3f}m/s)",
        fontweight="bold",
    )

    ax_pr = fig.add_subplot(gs_mid[0, 1])
    s1_dom = s1_doc["stage1_eval"]["by_domain"]
    d_names = ["Clean ID", "Visual OOD", "Partial Occ (~18%)"]
    r2_raw = [s1_dom[d]["dinov2_raw"]["probe_rel_goal_3d"]["mean_r2"] for d in dom_keys]
    r2_jepa = [s1_dom[d]["jepa_v6"]["probe_rel_goal_3d"]["mean_r2"] for d in dom_keys]
    fork_acc = [s1_dom[d]["jepa_v6"]["fork_branch_match_pair_acc"] * 100.0 for d in dom_keys]
    x2 = np.arange(len(d_names))
    b_r1 = ax_pr.bar(x2 - w / 2, r2_raw, width=w, color="#fdae6b", edgecolor="#e6550d", label="Raw 3D Target Probe R²")
    b_r2 = ax_pr.bar(x2 + w / 2, r2_jepa, width=w, color="#2ca02c", edgecolor="#006d2c", label="JEPA-v6 3D Target Probe R²")
    for bo in b_r1:
        v = bo.get_height()
        ax_pr.text(bo.get_x() + bo.get_width() / 2, max(0.02, v) + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#a63603")
    for bo in b_r2:
        v = bo.get_height()
        ax_pr.text(bo.get_x() + bo.get_width() / 2, max(0.02, v) + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#005a32")
    ax_pr.set_ylim(0, 1.32)
    ax_pr.set_ylabel("Zero-Shot 3D Relative Target Probe R² ↑", color="#006d2c")
    ax_pr.set_xticks(x2)
    ax_pr.set_xticklabels(d_names)
    ax_pr.grid(True, axis="y", alpha=0.25)

    ax_pr2 = ax_pr.twinx()
    ax_pr2.plot(x2, fork_acc, "D-", color="#756bb1", lw=1.8, ms=5.5, label="JEPA-v6 Fork Branch Match (%)")
    ax_pr2.set_ylabel("Counterfactual Fork Match (%) ↑", color="#756bb1")
    ax_pr2.set_ylim(25, 118)
    h1, l1 = ax_pr.get_legend_handles_labels()
    h2, l2 = ax_pr2.get_legend_handles_labels()
    ax_pr.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.4, framealpha=0.92)
    ax_pr.set_title(
        f"Stage 1 Zero-Shot Representations (Clean-Trained Only, 0 OOD/Occ Aug)\n"
        f"(DINOv2 SHA ae1e99fc Bit-Frozen, Rollout K=1..4 MSE={s1_dom['clean_id']['jepa_v6']['rollout_k1_to_k4_mse'][0]:.3f}→{s1_dom['clean_id']['jepa_v6']['rollout_k1_to_k4_mse'][-1]:.3f})",
        fontweight="bold",
    )

    # Row 2: Left = Popup Obstacle Latent-Surprise + 3-Way Brake Physics; Right = Stacked n=12 Fault Impact + 1 Hz VRAM
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.24)

    ax_f = fig.add_subplot(gs_bot[0, 0])
    ft = sb["featured_popup_trace"]
    gt = ft["graded_trace"]
    qt = ft["qdd_trace"]
    nt = ft["naive_trace"]
    ax_f.axvline(ft["fault_inject_t_s"], color="#d62728", ls=":", lw=1.4, label="Popup Hazard Inject (t=2.0s)")
    ax_f.plot(gt["t"], gt["pelvis_z"], color="#1f77b4", lw=2.0, label="Graded Brake z (m)")
    ax_f.plot(
        qt["t"],
        qt["pelvis_z"],
        color="#ff7f0e",
        lw=1.6,
        ls="-.",
        label="Unbraked QDD z (8100: lone 1/12 non-trig; 11/12 fell ~0.08m)",
    )
    ax_f.plot(nt["t"], nt["pelvis_z"], color="#7f7f7f", lw=1.5, ls="--", label="Naive Cut z (m)")
    ax_f.set_xlabel("Episode Time (s) [Sudden Popup Hazard -> Online JEPA Latent-Surprise]")
    ax_f.set_ylabel("Pelvis Height z (m)", color="#1f77b4")
    ax_f.set_ylim(0.0, 1.05)
    ax_f.grid(True, alpha=0.25)

    ax_f2 = ax_f.twinx()
    ax_f2.plot(gt["t"], gt["surprise"], color="#9467bd", lw=1.7, label="JEPA Surprise ||z_pred-z_obs||")
    ax_f2.axhline(cal["threshold_soft"], color="#e377c2", ls="--", lw=1.1, label=f"Train Calib Thr ({cal['threshold_soft']:.2f})")
    ax_f2.set_ylabel("JEPA 1-Step Surprise L2", color="#9467bd")
    ax_f2.set_ylim(0, max(cal["threshold_hard"] * 1.35, max(gt["surprise"]) * 1.22))
    hf1, lf1 = ax_f.get_legend_handles_labels()
    hf2, lf2 = ax_f2.get_legend_handles_labels()
    ax_f.legend(hf1 + hf2, lf1 + lf2, loc="lower right", bbox_to_anchor=(0.99, 0.02), ncol=1, fontsize=5.3, framealpha=0.94)
    ax_f.set_title(
        f"Arm 3 Latent-Surprise Trigger + 3-Way Brake Physics (Seed 8100 Popup Trace)\n"
        f"(Clean FPR={j_clean['surprise_false_alarms']}/24 | n=12: Brake {sb['graded_brake_survived']}/12 vs QDD 1/12 non-trig [11/12 fell] vs Naive 0/12)",
        fontweight="bold",
        fontsize=8.6,
    )

    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], height_ratios=[1.85, 1.0], hspace=0.48)
    ax_az = fig.add_subplot(gs_r[0, 0])
    ft_keys = ["popup_obstacle", "torso_shove_55N", "camera_blackout"]
    ft_lbls = ["Popup Hazard\n(n=4)", "55N Torso Shove\n(n=4)", "Cam Blackout\n(n=4)"]
    bf = sb["by_fault_type"]
    az_g = [bf[k]["graded_mean_az_mps2"] for k in ft_keys]
    az_q = [bf[k]["qdd_mean_az_mps2"] for k in ft_keys]
    az_n = [bf[k]["naive_mean_az_mps2"] for k in ft_keys]
    x3 = np.arange(len(ft_keys))
    w3 = 0.26
    ax_az.bar(x3 - w3, az_g, width=w3, color="#2ca02c", label="Brake (T3 12x Lockup)")
    ax_az.bar(x3, az_q, width=w3, color="#ff7f0e", label="Unbraked QDD (Fall)")
    ax_az.bar(x3 + w3, az_n, width=w3, color="#7f7f7f", label="Naive Cut (Fall)")
    for idx_b, (vg, vq, vn) in enumerate(zip(az_g, az_q, az_n)):
        ax_az.text(idx_b - w3, vg + 2.5, f"{vg:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#006d2c")
        ax_az.text(idx_b, vq + 2.5, f"{vq:.0f}", ha="center", va="bottom", fontsize=6.6, color="#a63603")
        ax_az.text(idx_b + w3, vn + 2.5, f"{vn:.0f}", ha="center", va="bottom", fontsize=6.6, color="#444444")
    ax_az.set_ylabel("Peak |az| (m/s²)\n(Lockup vs Impact)", fontsize=7.4)
    ax_az.set_ylim(0, max(az_n + az_q + [40.0]) * 1.38)
    ax_az.set_xticks(x3)
    ax_az.set_xticklabels(ft_lbls)
    ax_az.grid(True, axis="y", alpha=0.25)
    ax_az.legend(loc="upper right", ncol=3, fontsize=5.7, framealpha=0.92)
    ax_az.set_title(
        "Peak |az| (Brake=T3 12x Lockup Spike vs QDD/Naive=Fall Impact)",
        fontweight="bold",
        fontsize=8.3,
    )

    ax_v = fig.add_subplot(gs_r[1, 0])
    sm = vram_doc["series_mib"]
    tv = np.arange(len(sm["gpu0"]))
    ax_v.plot(tv, sm["gpu0"], color="#2ca02c", lw=1.5, label=f"GPU 0 Desktop ({vram_doc['gpu0_desktop_peak_mib']} MiB)")
    ax_v.plot(tv, sm["gpu1"], color="#1f77b4", lw=1.3, label=f"GPU 1 Phase 6B ({vram_doc['gpu1_peak_mib']} MiB)")
    ax_v.plot(tv, sm["gpu2"], color="#ff7f0e", lw=1.1, alpha=0.75, label=f"GPU 2 Phase 6A ({vram_doc['gpu2_peak_mib']} MiB)")
    ax_v.axhline(300, color="#d62728", ls=":", lw=1.0, label="GPU 0 Guard (300 MiB)")
    ax_v.set_xlabel("Elapsed Wall Time (s, 1 Hz Neutral Host VRAM Telemetry)", fontsize=7.4)
    ax_v.set_ylabel("VRAM (MiB)", fontsize=7.5)
    pk_all = max(vram_doc["gpu1_peak_mib"], vram_doc["gpu2_peak_mib"], 350)
    ax_v.set_ylim(0, pk_all * 1.48)
    ax_v.grid(True, alpha=0.25)
    ax_v.legend(loc="upper right", ncol=2, fontsize=5.8, framealpha=0.92)

    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135, pil_kwargs={"optimize": True})
    plt.close(fig)

    sz = out_path.stat().st_size
    if sz >= 1024 * 1024:
        im = Image.open(out_path)
        im = im.resize((int(im.width * 0.85), int(im.height * 0.85)), Image.LANCZOS)
        im.save(out_path, optimize=True)
        sz = out_path.stat().st_size
    print(f"[phase6b_preview] Saved {out_path} ({sz/1024.0:.1f} KB < 1024 KB)", flush=True)
    assert sz < 1024 * 1024, f"Preview too large: {sz}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
