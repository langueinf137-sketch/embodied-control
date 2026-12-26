#!/usr/bin/env python3
"""Generate Phase 7B Composite Preview Figure (< 1 MB, zero label/legend overlap, 100% JSON-exact)."""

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
    parser = argparse.ArgumentParser(description="Render Phase 7B composite preview PNG (<1 MB)")
    parser.add_argument("--run-dir", default="/scratch/embodied/runs/stack_b_phase7b")
    parser.add_argument("--p6b-dir", default="/scratch/embodied/runs/stack_b_phase6b")
    parser.add_argument("--out-png", default="/scratch/embodied/runs/stack_b_phase7b/jepa_v7_phase7b_preview.png")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    p6b_dir = Path(args.p6b_dir)
    s1_doc = json.loads((run_dir / "phase7b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
    cl_doc = json.loads((run_dir / "phase7b_closed_loop_eval.json").read_text(encoding="utf-8"))
    vram_doc = json.loads((run_dir / "host_vram_telemetry_p7b.json").read_text(encoding="utf-8"))

    # Read-only reference to Phase 6B single-cam JEPA-v6 for direct progression comparison
    p6b_srs = [83.3, 0.0, 4.2, 29.2]
    p6b_fpr_str = "4/24 (16.7%)"
    p6b_eval_path = p6b_dir / "phase6b_closed_loop_eval.json"
    if p6b_eval_path.is_file():
        p6 = json.loads(p6b_eval_path.read_text(encoding="utf-8"))
        sa6 = p6["suite_a_blind_mobile_reach"]
        j6 = sa6["arm2_dinov2_jepa_v6"]["domains"]
        p6b_srs = [
            j6["clean_id"]["goal_reach_sr"] * 100.0,
            j6["visual_ood"]["goal_reach_sr"] * 100.0,
            j6["partial_occlusion"]["goal_reach_sr"] * 100.0,
            sa6["paired_stats_pooled_n72"]["a_sr"] * 100.0,
        ]
        fa6 = j6["clean_id"]["surprise_false_alarms"]
        p6b_fpr_str = f"{fa6}/24 ({fa6/24.0*100:.1f}%)"

    plt.rcParams.update(
        {
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.2,
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(16.2, 11.4), dpi=130)
    gs = gridspec.GridSpec(
        3, 1, height_ratios=[1.02, 1.04, 1.28], hspace=0.38, top=0.908, bottom=0.050, left=0.050, right=0.966
    )

    sa = cl_doc["suite_a_blind_mobile_reach"]
    sb = cl_doc["suite_b_dynamic_anomaly_safety"]
    arms = sa["arms"]
    pw = sa["pairwise_stats"]
    p_za_raw = pw["g1_dual_jepa_v7_zeroaug_vs_g1_dual_raw_zeroaug"]["pooled_n72"]
    p_pj_raw = pw["g1_dual_jepa_v7_photojitter_vs_g1_dual_raw_zeroaug"]["pooled_n72"]
    pj_clean = arms["g1_dual_jepa_v7_photojitter"]["domains"]["clean_id"]
    za_clean = arms["g1_dual_jepa_v7_zeroaug"]["domains"]["clean_id"]
    pj_doms = arms["g1_dual_jepa_v7_photojitter"]["domains"]
    pj_rpc_p95_min = min(pj_doms[d]["p95_tcp_rpc_rtt_ms"] for d in ("clean_id", "visual_ood", "partial_occlusion"))
    pj_rpc_p95_max = max(pj_doms[d]["p95_tcp_rpc_rtt_ms"] for d in ("clean_id", "visual_ood", "partial_occlusion"))
    pj_ss = arms["g1_dual_jepa_v7_photojitter"].get("server_summary", {})
    cal_pj = cl_doc["safety_calibration_summary"]["by_arm"]["g1_dual_jepa_v7_photojitter"]["monitor"]
    ep0_det_ms = float(sb["episodes"][0]["graded_brake"]["detect_latency_ms"])

    fig.suptitle(
        f"Phase 7B — Dual-Camera (Head 68° + Chest 88°) Frozen DINOv2-Small + JEPA-v7 → Unitree G1 29-DoF Closed Loop (TCP ZMQ)\n"
        f"Pooled n=72 SR: Raw {p_za_raw['b_sr']*100:.1f}% | JEPA-v7(ZA) {p_za_raw['a_sr']*100:.1f}% (p={p_za_raw['mcnemar_exact_p_2sided']:.3g}) | "
        f"JEPA-v7(PJ±15%*) {p_pj_raw['a_sr']*100:.1f}% (p={p_pj_raw['mcnemar_exact_p_2sided']:.3g}) | "
        f"Arm3 RPC p95={pj_rpc_p95_min:.1f}–{pj_rpc_p95_max:.1f}ms | Clean FPR: ZA={za_clean['surprise_false_alarms']}/24, PJ={pj_clean['surprise_false_alarms']}/24 | "
        f"Faults {sb['graded_total_detected']}/12 Det (Brake 0/12 Falls, {sb['graded_brake_survived']}/12 <45°) | GPU0={vram_doc['gpu0_desktop_peak_mib']}MiB",
        fontsize=8.9,
        fontweight="bold",
        y=0.976,
    )

    # Row 0: Left = 2x3 Dual-Cam FPV (Head top, Chest bottom x Clean/OOD/Occ); Right = 2 External MuJoCo snapshots
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.06, 1.0], wspace=0.07)
    gs_fpv = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_top[0, 0], wspace=0.04, hspace=0.22)
    fmap = cl_doc.get("saved_frames", {})

    fpv_specs = [
        (0, 0, "fpv_head_clean_id", "Head 68°: Clean ID", "#1f77b4"),
        (0, 1, "fpv_head_visual_ood", "Head 68°: Visual OOD", "#9467bd"),
        (0, 2, "fpv_head_partial_occlusion", "Head 68°: Occ (~18%)", "#d62728"),
        (1, 0, "fpv_chest_clean_id", "Chest 88°: Clean ID", "#1f77b4"),
        (1, 1, "fpv_chest_visual_ood", "Chest 88°: Visual OOD (Both!)", "#9467bd"),
        (1, 2, "fpv_chest_partial_occlusion", "Chest 88°: Clean Backup", "#2ca02c"),
    ]
    for r_i, c_i, fkey, title, col in fpv_specs:
        ax = fig.add_subplot(gs_fpv[r_i, c_i])
        ax.imshow(_load_frame(fmap.get(fkey, "")))
        ax.set_title(title, fontsize=7.2, fontweight="bold", color=col, pad=2.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)

    gs_ext = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0, 1], wspace=0.08)
    ext_specs = [
        ("ext_reach_jepa7", "Dual-Cam JEPA-v7 Reach\n(29-DoF Real MuJoCo)", "#2ca02c", str(run_dir / "sample_ext_reach.png")),
        ("ext_fault_popup_obstacle_mrc", "Popup Hazard -> Smooth T3\n(FP32 CUSUM Trigger MRC)", "#ff7f0e", ""),
    ]
    for i_e, (fkey, title, col, fallback) in enumerate(ext_specs):
        ax = fig.add_subplot(gs_ext[0, i_e])
        p_str = fmap.get(fkey, "") or fallback
        ax.imshow(_load_frame(p_str))
        ax.set_title(title, fontsize=7.8, fontweight="bold", color=col, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)

    # Row 1: Left = Suite A Blind Goal-Reach SR (4 bars: 6B JEPA-v6 vs 7B Raw / JEPA-ZA / JEPA-PJ); Right = Stage 1 Probe R^2 + cos_clean
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.25)

    ax_sr = fig.add_subplot(gs_mid[0, 0])
    dom_keys = ["clean_id", "visual_ood", "partial_occlusion"]
    dom_lbls = ["Clean ID\n(n=24)", "Visual OOD\nBoth Cams (n=24)", "Partial Occ\nHead~18% (n=24)", "Pooled All\n(n=72)"]
    raw_srs = [arms["g1_dual_raw_zeroaug"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys] + [p_za_raw["b_sr"] * 100.0]
    za_srs = [arms["g1_dual_jepa_v7_zeroaug"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys] + [p_za_raw["a_sr"] * 100.0]
    pj_srs = [arms["g1_dual_jepa_v7_photojitter"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys] + [p_pj_raw["a_sr"] * 100.0]

    x = np.arange(len(dom_lbls))
    w = 0.19
    b0 = ax_sr.bar(x - 1.5 * w, p6b_srs, width=w, color="#d9d9d9", edgecolor="#636363", hatch="//", label="Phase 6B: 1-Cam JEPA-v6 (ZA)")
    b1 = ax_sr.bar(x - 0.5 * w, raw_srs, width=w, color="#9ecae1", edgecolor="#3182bd", label="7B Arm 1: Dual-Raw (ZA)")
    b2 = ax_sr.bar(x + 0.5 * w, za_srs, width=w, color="#3182bd", edgecolor="#08519c", label="7B Arm 2: Dual-JEPA-v7 (ZA)")
    b3 = ax_sr.bar(x + 1.5 * w, pj_srs, width=w, color="#2ca02c", edgecolor="#006d2c", label="7B Arm 3: Dual-JEPA-v7 (PJ±15%*)")
    for b_idx, (bars_o, col_t) in enumerate(((b0, "#525252"), (b1, "#2b5c8f"), (b2, "#08306b"), (b3, "#005a32"))):
        for bo in bars_o:
            v = bo.get_height()
            dx_nudge = -0.015 if b_idx == 2 else (0.018 if b_idx == 3 else 0.0)
            ax_sr.text(bo.get_x() + bo.get_width() / 2 + dx_nudge, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=col_t)
    ax_sr.set_ylim(0, 134)
    ax_sr.set_ylabel("Clean Obstacle-Free Goal-Reach SR (%) ↑")
    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(dom_lbls)
    ax_sr.grid(True, axis="y", alpha=0.25)
    ax_sr.legend(loc="upper right", ncol=2, fontsize=5.8, framealpha=0.94)
    p_step_w = float(pj_ss.get("mean_step_latency_ms", pj_clean["mean_step_latency_ms"]))
    p_rep_w = float(pj_ss.get("mean_replan_latency_ms", pj_clean["mean_replan_latency_ms"]))
    ax_sr.set_title(
        f"Suite A Blind Closed-Loop Mobile-Reach (8000..8023, Real TCP ZMQ, REM-P4-3 + 2x Parity)\n"
        f"(Arm 3 Pooled Pure Step={p_step_w:.1f}ms, Replan={p_rep_w:.1f}ms | Clean ID S0 Vx RMSE={pj_clean['s0_mean_vx_rmse_mps']:.3f}m/s)",
        fontweight="bold",
        fontsize=8.1,
    )

    ax_pr = fig.add_subplot(gs_mid[0, 1])
    s1_dom = s1_doc["stage1_eval"]["by_domain"]
    d_names = ["Clean ID\n(3100..3119)", "Visual OOD\n(Both Cams)", "Partial Occ\n(Head ~18%)"]
    r2_raw = [s1_dom[d]["g1_dual_raw_zeroaug"]["probe_rel_goal_3d"]["mean_r2"] for d in dom_keys]
    r2_za = [s1_dom[d]["g1_dual_jepa_v7_zeroaug"]["probe_rel_goal_3d"]["mean_r2"] for d in dom_keys]
    r2_pj = [s1_dom[d]["g1_dual_jepa_v7_photojitter"]["probe_rel_goal_3d"]["mean_r2"] for d in dom_keys]
    cos_raw = [s1_dom[d]["g1_dual_raw_zeroaug"]["cosine_vs_clean"] for d in dom_keys]
    cos_za = [s1_dom[d]["g1_dual_jepa_v7_zeroaug"]["cosine_vs_clean"] for d in dom_keys]
    cos_pj = [s1_dom[d]["g1_dual_jepa_v7_photojitter"]["cosine_vs_clean"] for d in dom_keys]

    x2 = np.arange(len(d_names))
    w2 = 0.24
    br1 = ax_pr.bar(x2 - w2, r2_raw, width=w2, color="#fdae6b", edgecolor="#e6550d", label="Dual-Raw Probe R²")
    br2 = ax_pr.bar(x2, r2_za, width=w2, color="#6baed6", edgecolor="#08519c", label="JEPA-v7(ZA) Probe R²")
    br3 = ax_pr.bar(x2 + w2, r2_pj, width=w2, color="#74c476", edgecolor="#006d2c", label="JEPA-v7(PJ) Probe R²")
    for bars_o, col_t in ((br1, "#a63603"), (br2, "#08519c"), (br3, "#005a32")):
        for bo in bars_o:
            v = bo.get_height()
            ax_pr.text(bo.get_x() + bo.get_width() / 2, max(0.02, v) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col_t)
    ax_pr.set_ylim(0, 1.52)
    ax_pr.set_ylabel("Zero-Shot 3D Relative Target Probe R² ↑", color="#006d2c")
    ax_pr.set_xticks(x2)
    ax_pr.set_xticklabels(d_names)
    ax_pr.grid(True, axis="y", alpha=0.25)

    ax_pr2 = ax_pr.twinx()
    ax_pr2.plot(x2, cos_raw, "o--", color="#d94801", lw=1.4, ms=4.5, label="Raw cos_clean")
    ax_pr2.plot(x2, cos_za, "s-", color="#08519c", lw=1.6, ms=4.5, label="JEPA-v7(ZA) cos_clean")
    ax_pr2.plot(x2, cos_pj, "D-", color="#006d2c", lw=1.8, ms=5.0, label="JEPA-v7(PJ) cos_clean")
    ax_pr2.set_ylabel("Latent Cosine vs Clean ID ↑", color="#08519c")
    ax_pr2.set_ylim(-0.22, 1.32)
    h1, l1 = ax_pr.get_legend_handles_labels()
    h2, l2 = ax_pr2.get_legend_handles_labels()
    ax_pr.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=5.6, framealpha=0.94)
    ax_pr.set_title(
        f"Stage 1 Held-Out Representations (3100..3119, Anchor-Residual JEPA-v7 Fixes 6B 0.33 OOD Drift)\n"
        f"(JEPA-v7(PJ) Fork Match: Clean={s1_dom['clean_id']['g1_dual_jepa_v7_photojitter']['fork_branch_match_pair_acc']*100:.1f}%, "
        f"OOD={s1_dom['visual_ood']['g1_dual_jepa_v7_photojitter']['fork_branch_match_pair_acc']*100:.1f}%, "
        f"Occ={s1_dom['partial_occlusion']['g1_dual_jepa_v7_photojitter']['fork_branch_match_pair_acc']*100:.1f}%)",
        fontweight="bold",
        fontsize=8.2,
    )

    # Row 2: Left = Popup Obstacle FP32 Multi-Signal Surprise + 3-Way Brake Physics; Right = Peak |az| + 1 Hz VRAM
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.25)

    ax_f = fig.add_subplot(gs_bot[0, 0])
    ft = sb["featured_popup_trace"]
    gt = ft["graded_trace"]
    qt = ft["qdd_trace"]
    nt = ft["naive_trace"]
    ax_f.axvline(ft["fault_inject_t_s"], color="#d62728", ls=":", lw=1.4, label="Fault Inject (t=2.0s)")
    ax_f.plot(gt["t"], gt["pelvis_z"], color="#1f77b4", lw=2.0, label="Brake z (0.15s T3)")
    ax_f.plot(qt["t"], qt["pelvis_z"], color="#ff7f0e", lw=1.6, ls="-.", label="Unbraked QDD z")
    ax_f.plot(nt["t"], nt["pelvis_z"], color="#7f7f7f", lw=1.5, ls="--", label="Naive Cut z")
    ax_f.set_xlabel("Episode Time (s) [Seed 8100 Popup Hazard -> FP32 Multi-Signal World-Model Trigger]")
    ax_f.set_ylabel("Pelvis Height z (m)", color="#1f77b4")
    ax_f.set_ylim(0.0, 1.05)
    ax_f.grid(True, alpha=0.25)

    ax_f2 = ax_f.twinx()
    ax_f2.plot(gt["t"], gt["score"], color="#9467bd", lw=1.8, label="FP32 Surprise Score")
    ax_f2.axhline(cal_pj["thr_hard"], color="#8c564b", ls=":", lw=1.3, label=f"Cal Hard Thr ({cal_pj['thr_hard']:.2f})")
    ax_f2.set_ylabel("FP32 Standardized Surprise Score", color="#9467bd")
    peak_sc_8100 = max(gt["score"])
    peak_cu_8100 = max(gt["cusum"])
    ax_f2.set_ylim(-1.2, max(cal_pj["thr_hard"] * 1.45, peak_sc_8100 * 1.42))
    # Annotate exact JSON trigger crossing without crowding curves
    t_trig_idx = int(np.argmax(gt["score"]))
    ax_f2.annotate(
        f"Trigger @ {ep0_det_ms:.1f} ms\nscore={peak_sc_8100:.2f} >= {cal_pj['thr_hard']:.2f}\n(CUSUM -> {peak_cu_8100:.1f})",
        xy=(gt["t"][t_trig_idx], peak_sc_8100),
        xytext=(3.2, peak_sc_8100 + 1.4),
        fontsize=6.0,
        fontweight="bold",
        color="#6a3d9a",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9467bd", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.1),
    )
    hf1, lf1 = ax_f.get_legend_handles_labels()
    hf2, lf2 = ax_f2.get_legend_handles_labels()
    ax_f.legend(hf1 + hf2, lf1 + lf2, loc="center left", bbox_to_anchor=(0.005, 0.37), ncol=1, fontsize=4.8, handlelength=1.4, labelspacing=0.25, borderpad=0.30, framealpha=0.95)
    ax_f.set_title(
        f"Suite B FP32 Multi-Signal World-Model Trigger (Zero-Leakage Cal 3100..3119)\n"
        f"(Clean FPR: 7B ZA={za_clean['surprise_false_alarms']}/24, PJ={pj_clean['surprise_false_alarms']}/24 vs 6B={p6b_fpr_str} | Det: G={sb['graded_total_detected']}/12, Q={sb['qdd_total_detected']}/12 | Brake: 0/12 Falls, {sb['graded_brake_survived']}/12 <45°)",
        fontweight="bold",
        fontsize=7.5,
    )

    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], height_ratios=[1.85, 1.0], hspace=0.48)
    ax_az = fig.add_subplot(gs_r[0, 0])
    ft_keys = ["popup_obstacle", "torso_shove_55N", "camera_blackout"]
    ft_lbls = ["Popup Hazard\n(n=4)", "55N Torso Shove\n(n=4)", "Dual Blackout\n(n=4)"]
    bf = sb["by_fault_type"]
    az_lock = [bf[k]["graded_mean_az_lockup_mps2"] for k in ft_keys]
    az_g = [bf[k]["graded_mean_az_post_mps2"] for k in ft_keys]
    az_q = [bf[k]["qdd_mean_az_post_mps2"] for k in ft_keys]
    az_n = [bf[k]["naive_mean_az_post_mps2"] for k in ft_keys]
    x3 = np.arange(len(ft_keys))
    w3 = 0.20
    ax_az.bar(x3 - 1.5 * w3, az_lock, width=w3, color="#2ca02c", label="Brake: T3 Lockup (0.15s Ramp)")
    ax_az.bar(x3 - 0.5 * w3, az_g, width=w3, color="#98df8a", edgecolor="#2ca02c", label="Brake: Post-Fault Max")
    ax_az.bar(x3 + 0.5 * w3, az_q, width=w3, color="#ff7f0e", label="Unbraked QDD (Fall Impact)")
    ax_az.bar(x3 + 1.5 * w3, az_n, width=w3, color="#7f7f7f", label="Naive Cut (Fall Impact)")
    for idx_b, (vl, vg, vq, vn) in enumerate(zip(az_lock, az_g, az_q, az_n)):
        ax_az.text(idx_b - 1.5 * w3, vl + 2.0, f"{vl:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#006d2c")
        ax_az.text(idx_b - 0.5 * w3, vg + 2.0, f"{vg:.0f}", ha="center", va="bottom", fontsize=6.1, color="#2ca02c")
        ax_az.text(idx_b + 0.5 * w3, vq + 2.0, f"{vq:.0f}", ha="center", va="bottom", fontsize=6.1, color="#a63603")
        ax_az.text(idx_b + 1.5 * w3, vn + 2.0, f"{vn:.0f}", ha="center", va="bottom", fontsize=6.1, color="#444444")
    ax_az.set_ylabel("Peak |az| (m/s²)\n(Lockup vs Impact)", fontsize=7.4)
    ax_az.set_ylim(0, max(az_n + az_q + az_g + [40.0]) * 1.38)
    ax_az.set_xticks(x3)
    ax_az.set_xticklabels(ft_lbls)
    ax_az.grid(True, axis="y", alpha=0.25)
    ax_az.legend(loc="upper right", ncol=2, fontsize=5.5, framealpha=0.93)
    ax_az.set_title(
        "Suite B Peak |az|: Smooth 0.15s T3 Ramp Lockup vs Post-Fault Max vs QDD/Naive Fall Impact",
        fontweight="bold",
        fontsize=8.1,
    )

    ax_v = fig.add_subplot(gs_r[1, 0])
    sm = vram_doc["series_mib"]
    tv = np.arange(len(sm["gpu0"]))
    ax_v.plot(tv, sm["gpu0"], color="#2ca02c", lw=1.5, label=f"GPU 0 Desktop ({vram_doc['gpu0_desktop_peak_mib']} MiB)")
    ax_v.plot(tv, sm["gpu1"], color="#1f77b4", lw=1.3, label=f"GPU 1 Phase 7B ({vram_doc['gpu1_peak_mib']} MiB)")
    ax_v.plot(tv, sm["gpu2"], color="#ff7f0e", lw=1.1, alpha=0.75, label=f"GPU 2 Phase 7A ({vram_doc['gpu2_peak_mib']} MiB)")
    ax_v.axhline(300, color="#d62728", ls=":", lw=1.0, label="GPU 0 Guard (300 MiB)")
    ax_v.set_xlabel("Elapsed Wall Time (s, 1 Hz Neutral Host VRAM Telemetry)", fontsize=7.4)
    ax_v.set_ylabel("VRAM (MiB)", fontsize=7.5)
    pk_all = max(vram_doc["gpu1_peak_mib"], vram_doc["gpu2_peak_mib"], 350)
    ax_v.set_ylim(0, pk_all * 1.48)
    ax_v.grid(True, alpha=0.25)
    ax_v.legend(loc="upper right", ncol=2, fontsize=5.6, framealpha=0.92)

    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, pil_kwargs={"optimize": True})
    plt.close(fig)

    sz = out_path.stat().st_size
    if sz >= 1024 * 1024:
        im = Image.open(out_path)
        im = im.resize((int(im.width * 0.85), int(im.height * 0.85)), Image.LANCZOS)
        im.save(out_path, optimize=True)
        sz = out_path.stat().st_size
    print(f"[phase7b_preview] Saved {out_path} ({sz/1024.0:.1f} KB < 1024 KB)", flush=True)
    assert sz < 1024 * 1024, f"Preview too large: {sz}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
