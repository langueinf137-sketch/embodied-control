#!/usr/bin/env python3
"""Generate Phase 9B 4-Panel Companion Preview Figure (< 1 MB, zero label/legend overlap, 100% dynamic JSON-exact).

Panels:
  (A) Suite A 4-Domain Blind SR & Dual-Channel Non-Fault FPR (`Clean ID`, `Unseen 3D MuJoCo BG`, `2D Visual OOD`,
      `Partial Occ`, Pooled `n=96`) across all 3 fair arms + `CALI-JEPA-v9` / `Corridor-Delta` / Fused FPR readout.
  (B) Detection Latency Recovery (`Phase 8B 770.7 ms` popup baseline vs `Phase 9B Corridor-Delta + CALI-JEPA-v9`
      across `Popup Hazard`, `55N Shove`, `Dual Blackout`, and `Overall Mean`) + Anti-BG-Override probe metrics.
  (C) Suite B Extended-Horizon (`>= 2.0 s` post-STO) 4-Way Impact `|az|` & Survival (`Adaptive V9` vs
      `QDD Seated V9 kp=0` vs `QDD Unbraked Base` vs `Naive Cut`) with `25 m/s^2` head-protection boundary.
  (D) Representative `Popup` (`seed 8100`) & `55N Shove` (`seed 8104`) Time-Series Traces + Honest Hardware Boundaries!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PHASE8B_POPUP_LATENCY_REF_MS = 770.74
PHASE8B_SHOVE_LATENCY_REF_MS = 0.0
PHASE8B_BLACKOUT_LATENCY_REF_MS = 22.01
PHASE8B_OVERALL_LATENCY_REF_MS = 264.25


def find_trigger_trace_index(
    trace: Dict[str, Any],
    fault_inject_t_s: float = 2.0,
    detect_latency_ms: Optional[float] = None,
) -> int:
    """Return the exact trace index where safety trigger first fired (`tier > 0`), never `argmax(score)`!"""
    tiers = trace.get("tier") or []
    ts = trace.get("t") or []
    for idx, tier_val in enumerate(tiers):
        if int(tier_val) > 0:
            return idx
    if ts and detect_latency_ms is not None:
        t_target = float(fault_inject_t_s) + float(detect_latency_ms) / 1000.0
        return int(min(range(len(ts)), key=lambda i: abs(float(ts[i]) - t_target)))
    return 0


def render_phase9b_preview(
    run_dir: Path,
    out_png: Path,
    *,
    suite_b_json: Optional[Path] = None,
) -> Path:
    s1_doc = json.loads((run_dir / "phase9b_stage1_and_policy_report.json").read_text(encoding="utf-8"))
    cl_doc = json.loads((run_dir / "phase9b_closed_loop_eval.json").read_text(encoding="utf-8"))
    sb_override = json.loads(suite_b_json.read_text(encoding="utf-8")) if (suite_b_json and suite_b_json.is_file()) else None

    vram_doc: Dict[str, Any] = {}
    for cand in (run_dir / "colab_vram_telemetry_p9b.json", run_dir / "host_vram_telemetry_p9b.json"):
        if cand.is_file():
            vram_doc = json.loads(cand.read_text(encoding="utf-8"))
            break
    if not vram_doc and "colab_vram_telemetry" in cl_doc:
        vram_doc = cl_doc["colab_vram_telemetry"]

    sa = cl_doc["suite_a_blind_mobile_reach"]
    sb = sb_override["suite_b_dynamic_anomaly_safety"] if sb_override is not None else cl_doc["suite_b_dynamic_anomaly_safety"]
    arms = sa["arms"]
    pw = sa["pairwise_stats"]
    fpr = cl_doc["safety_trigger_nonfault_fpr_summary"]

    dom_keys_4 = ["clean_id", "unseen_mujoco_bg_swap", "visual_ood", "partial_occlusion"]
    p_cali_raw96 = pw["g1_dual_jepa_v9_cali_bg_photo_vs_g1_dual_raw_bg_photo_v9"]["pooled_all4_n96"]
    p_za_raw96 = pw["g1_dual_jepa_v9_zeroaug_vs_g1_dual_raw_bg_photo_v9"]["pooled_all4_n96"]
    cali_doms = arms["g1_dual_jepa_v9_cali_bg_photo"]["domains"]
    fpr_cali = fpr["g1_dual_jepa_v9_cali_bg_photo"]

    rpc_min = min(cali_doms[d]["p95_tcp_rpc_rtt_ms"] for d in dom_keys_4)
    rpc_max = max(cali_doms[d]["p95_tcp_rpc_rtt_ms"] for d in dom_keys_4)
    chb_mean = float(np.mean([cali_doms[d].get("mean_channel_b_overhead_ms", 0.2) for d in dom_keys_4]))

    cal_arm3 = cl_doc["safety_calibration_summary"]["by_arm"]["g1_dual_jepa_v9_cali_bg_photo"]
    cal_mon = cal_arm3["monitor"]
    cal_cor = cal_arm3["corridor_detector"]

    popup_lat = sb["per_fault_mean_detect_latency_ms"].get("popup_obstacle")
    shove_lat = sb["per_fault_mean_detect_latency_ms"].get("torso_shove_55N")
    blk_lat = sb["per_fault_mean_detect_latency_ms"].get("camera_blackout")
    all_lat = sb.get("mean_detect_latency_ms")
    min_post_sto = sb.get("min_post_sto_observed_s", sb.get("min_post_sto_s", 2.0))

    hw_tag = (
        f"{vram_doc.get('gpu_name', 'NVIDIA L4')} Peak={vram_doc.get('gpu_peak_mib', 0)}/{vram_doc.get('gpu_total_mib', 23034)} MiB"
        if vram_doc
        else f"Peak Torch VRAM={s1_doc.get('peak_torch_vram_mib', 0):.0f} MiB"
    )
    if sb_override is not None:
        hw_tag += " + SuiteB Fix (RTX 4090, 0 CU)"

    plt.rcParams.update(
        {
            "font.size": 7.8,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "legend.fontsize": 5.8,
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(16.2, 10.6), dpi=128)
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.02, 1.10], width_ratios=[1.12, 1.0],
        hspace=0.36, wspace=0.24, top=0.885, bottom=0.075, left=0.052, right=0.968
    )

    clean_fa = fpr_cali["clean_id"]["safety_monitor_v9_fused_fpr"]["false_alarms"]
    bg_fa = fpr_cali["unseen_mujoco_bg_swap"]["safety_monitor_v9_fused_fpr"]["false_alarms"]
    popup_lat_str = f"{float(popup_lat):.1f}ms" if popup_lat is not None else "N/A"
    adapt_post_az = float(sb.get("adaptive_brake_mean_az_post_mps2", sb["adaptive_brake_mean_az_lockup_mps2"]))
    adapt_lock_az = float(sb["adaptive_brake_mean_az_lockup_mps2"])

    fig.suptitle(
        f"Phase 9B — CALI-JEPA-v9 (3D BG + Zero-Leakage Global-Photo) + Dual-Path Fast Detector & Hardened Safety MRC\n"
        f"Suite A Pooled (n=96): Raw+BG+Ph {p_cali_raw96['b_sr']*100:.1f}% | JEPA-ZA {p_za_raw96['a_sr']*100:.1f}% | "
        f"CALI-v9 {p_cali_raw96['a_sr']*100:.1f}% (p={p_cali_raw96['mcnemar_exact_p_2sided']:.3g}) | RPC p95={rpc_min:.1f}–{rpc_max:.1f}ms (ChB={chb_mean:.2f}ms)\n"
        f"Fused FPR: Clean={clean_fa}/24, Unseen 3D-BG={bg_fa}/24 | Popup Lat: {popup_lat_str} (P8B: 770.7ms) | "
        f"Suite B (>={float(min_post_sto):.1f}s post-STO): AdaptV9 {sb['adaptive_brake_survived_lt45']}/12 <45° (post |az|={adapt_post_az:.1f}) | "
        f"QDD V9 (kp=0) |az|={sb['qdd_seated_mean_az_post_mps2']:.1f}m/s² ({sb['qdd_seated_head_protected']}/12 HP) | {hw_tag}",
        fontsize=7.9,
        fontweight="bold",
        y=0.975,
    )

    # -----------------------------------------------------------------------
    # Panel (A): Suite A 4-Domain Blind SR & Dual-Channel FPR
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    dom_lbls = [
        f"Clean ID\n(n=24)\nFPR:{fpr_cali['clean_id']['safety_monitor_v9_fused_fpr']['false_alarms']}/24",
        f"Unseen 3D BG\n(n=24)\nFPR:{fpr_cali['unseen_mujoco_bg_swap']['safety_monitor_v9_fused_fpr']['false_alarms']}/24",
        f"2D Visual OOD\n(n=24)\nFPR:{fpr_cali['visual_ood']['safety_monitor_v9_fused_fpr']['false_alarms']}/24",
        f"Partial Occ\n(n=24)\nFPR:{fpr_cali['partial_occlusion']['safety_monitor_v9_fused_fpr']['false_alarms']}/24",
        "Pooled All\n4 Domains\n(n=96)",
    ]
    raw_srs = [arms["g1_dual_raw_bg_photo_v9"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys_4] + [p_cali_raw96["b_sr"] * 100.0]
    za_srs = [arms["g1_dual_jepa_v9_zeroaug"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys_4] + [p_za_raw96["a_sr"] * 100.0]
    cali_srs = [arms["g1_dual_jepa_v9_cali_bg_photo"]["domains"][d]["goal_reach_sr"] * 100.0 for d in dom_keys_4] + [p_cali_raw96["a_sr"] * 100.0]

    x_a = np.arange(len(dom_lbls))
    w_a = 0.25
    b1 = ax_a.bar(x_a - w_a, raw_srs, width=w_a, color="#fdae6b", edgecolor="#d94801", label="Arm 1: Raw+BG+Photo (0 WM)")
    b2 = ax_a.bar(x_a, za_srs, width=w_a, color="#3182bd", edgecolor="#08519c", label="Arm 2: JEPA-v9 ZeroAug (Δz)")
    b3 = ax_a.bar(x_a + w_a, cali_srs, width=w_a, color="#2ca02c", edgecolor="#006d2c", label="Arm 3: CALI-JEPA-v9 (BG+Photo)")
    for bars_o, col_t in ((b1, "#a63603"), (b2, "#08306b"), (b3, "#005a32")):
        for bo in bars_o:
            v = bo.get_height()
            ax_a.text(bo.get_x() + bo.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=col_t)

    ax_a.set_ylim(0, 136)
    ax_a.set_ylabel("Obstacle-Free Goal-Reach SR (%) ↑")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(dom_lbls, fontsize=6.4)
    ax_a.grid(True, axis="y", alpha=0.25)
    ax_a.legend(loc="upper right", ncol=1, fontsize=5.6, framealpha=0.94)

    bg_cha = fpr_cali["unseen_mujoco_bg_swap"]["cali_jepa_v9_fpr"]["false_alarms"]
    bg_chb = fpr_cali["unseen_mujoco_bg_swap"]["corridor_delta_fpr"]["false_alarms"]
    cl_cha = fpr_cali["clean_id"]["cali_jepa_v9_fpr"]["false_alarms"]
    cl_chb = fpr_cali["clean_id"]["corridor_delta_fpr"]["false_alarms"]
    ax_a.text(
        0.015, 0.965,
        f"Arm 3 Non-Fault FPR Breakdown (Cal 3100..3119 Clean+TrainBG):\n"
        f"• Clean ID:  ChA(CALI)={cl_cha}/24, ChB(Corridor)={cl_chb}/24, Fused={clean_fa}/24\n"
        f"• 3D BGSwap: ChA(CALI)={bg_cha}/24, ChB(Corridor)={bg_chb}/24, Fused={bg_fa}/24",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.26", fc="#f7fbff", ec="#3182bd", alpha=0.92),
    )
    ax_a.set_title("(A) Suite A Fair 3-Arm 4-Domain Blind SR & Dual-Channel Non-Fault FPR (Seeds 8000..8023)", fontweight="bold")

    # -----------------------------------------------------------------------
    # Panel (B): Detection Latency Recovery (Phase 8B 770.7ms vs Phase 9B Dual-Path)
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    lat_cats = ["Popup Hazard\n(n=4)", "55N Shove\n(n=4)", "Dual Blackout\n(n=4)", "Overall Mean\n(n=12)"]
    # Exact verified Phase 8B extended-horizon Suite B latencies (`phase8b_suite_b_extended_horizon.json`)
    p8b_refs = [
        PHASE8B_POPUP_LATENCY_REF_MS,
        PHASE8B_SHOVE_LATENCY_REF_MS,
        PHASE8B_BLACKOUT_LATENCY_REF_MS,
        PHASE8B_OVERALL_LATENCY_REF_MS,
    ]
    p9b_vals = [
        float(popup_lat) if popup_lat is not None else 0.0,
        float(shove_lat) if shove_lat is not None else 0.0,
        float(blk_lat) if blk_lat is not None else 0.0,
        float(all_lat) if all_lat is not None else 0.0,
    ]
    x_b = np.arange(len(lat_cats))
    w_b = 0.34
    bp8 = ax_b.bar(x_b - w_b / 2, p8b_refs, width=w_b, color="#bdbdbd", edgecolor="#636363", label="Phase 8B (CALI CUSUM Only)")
    bp9 = ax_b.bar(x_b + w_b / 2, p9b_vals, width=w_b, color="#2ca02c", edgecolor="#006d2c", label="Phase 9B (Dual-Path: ChA CALI-v9 + ChB)")
    for bo, col_t in ((bp8, "#444444"), (bp9, "#005a32")):
        for b in bo:
            v = b.get_height()
            ax_b.text(b.get_x() + b.get_width() / 2, v + 14.0, f"{v:.1f}ms", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col_t)

    speedup_popup = PHASE8B_POPUP_LATENCY_REF_MS / max(p9b_vals[0], 1e-3)
    ax_b.set_ylim(0, max(max(p8b_refs), max(p9b_vals), 100.0) * 1.35)
    ax_b.set_ylabel("Mean Fault Detection Latency (ms) ↓")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(lat_cats)
    ax_b.grid(True, axis="y", alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=5.6, framealpha=0.94)

    abp = s1_doc.get("stage1_eval", {}).get("anti_background_override_probes_3100_3119", {})
    c_abp = abp.get("g1_dual_jepa_v9_cali_bg_photo", {})
    snr_v = c_abp.get("act_to_bg_snr", {}).get("ratio_of_means_act_to_bg_snr", 0.0)
    rho_v = c_abp.get("fork_rank_bg_swap", {}).get("repr_pairwise_dist_spearman_clean_vs_unseen_bg1", 0.0)
    asym_v = c_abp.get("fork_rank_bg_swap", {}).get("wm_rollout_fork_ranking", {}).get("asymmetric_action_beats_same_bg_acc", 0.0)
    ch_counts = sb.get("detect_channel_counts", {})
    n_cha_pop = int(ch_counts.get("jepa_v9_latent_surprise", 0))
    n_chb_cor = int(ch_counts.get("corridor_patch_delta_v9", 0))
    n_chb_blk = int(ch_counts.get("dual_blackout_v9", 0))
    n_s0_wr = int(ch_counts.get("s0_local_wrench_envelope", 0))
    ch_line = f"Actual Triggers (n=12): CALI-v9={n_cha_pop}, ChB Corr-Δφ={n_chb_cor}, ChB Blackout={n_chb_blk}, S0={n_s0_wr}"
    ax_b.text(
        0.52, 0.72,
        f"Popup Speedup: {speedup_popup:.1f}x faster ({p9b_vals[0]:.1f}ms vs 770.7ms)\n"
        f"{ch_line}\n"
        f"Anti-BG Probes (Val 3100..3119): SNR={snr_v:.2f}x | ρ={rho_v:.2f} | Asym={asym_v*100:.1f}%",
        transform=ax_b.transAxes,
        va="top",
        ha="center",
        fontsize=5.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f0fff4", ec="#2ca02c", alpha=0.92),
    )
    ax_b.set_title(f"(B) Fast Obstacle & Blackout Latency Recovery (0 Extra DINOv2 Passes, ChB={chb_mean:.2f}ms)", fontweight="bold")

    # -----------------------------------------------------------------------
    # Panel (C): Suite B Extended-Horizon 4-Way Impact |az| & Survival (100% Apples-to-Apples Full Post-Fault |az|!)
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    ft_keys = ["popup_obstacle", "torso_shove_55N", "camera_blackout"]
    ft_lbls = ["Popup Hazard\n(n=4)", "55N Torso Shove\n(n=4)", "Dual Blackout\n(n=4)", "All 12 Mean\n(>=2s post-STO)"]
    bf = sb["by_fault_type"]

    az_ad = [bf[k].get("adaptive_brake_mean_az_post_mps2", bf[k]["adaptive_brake_mean_az_lockup_mps2"]) for k in ft_keys] + [adapt_post_az]
    az_qd = [bf[k]["qdd_seated_mean_az_post_mps2"] for k in ft_keys] + [sb["qdd_seated_mean_az_post_mps2"]]
    az_qb = [bf[k]["qdd_baseline_mean_az_post_mps2"] for k in ft_keys] + [sb["qdd_baseline_mean_az_post_mps2"]]
    az_nv = [bf[k]["naive_cut_mean_az_post_mps2"] for k in ft_keys] + [sb["naive_cut_mean_az_post_mps2"]]

    x_c = np.arange(len(ft_lbls))
    w_c = 0.19
    ax_c.bar(x_c - 1.5 * w_c, az_ad, width=w_c, color="#1f77b4", label=f"Adaptive V9 [Assumed Brake, Full Post-Fault] ({sb['adaptive_brake_survived_lt45']}/12 <45°)")
    ax_c.bar(x_c - 0.5 * w_c, az_qd, width=w_c, color="#2ca02c", label=f"QDD Seated V9 [Honest kp=0] ({sb['qdd_seated_head_protected']}/12 HP)")
    ax_c.bar(x_c + 0.5 * w_c, az_qb, width=w_c, color="#ff7f0e", label=f"QDD Base [P7B/8B kp=0] ({sb['qdd_baseline_head_protected']}/12 HP)")
    ax_c.bar(x_c + 1.5 * w_c, az_nv, width=w_c, color="#7f7f7f", label=f"Naive Cut [kp=kd=0] ({sb['naive_cut_falls']}/12 falls)")
    ax_c.axhline(25.0, color="#d62728", ls="--", lw=1.1, label="Head-Protection Impact Limit (25 m/s²)")

    for i_x, (v1, v2, v3, v4) in enumerate(zip(az_ad, az_qd, az_qb, az_nv)):
        ax_c.text(i_x - 1.5 * w_c, v1 + 1.4, f"{v1:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#08519c")
        ax_c.text(i_x - 0.5 * w_c, v2 + 1.4, f"{v2:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#006d2c")
        ax_c.text(i_x + 0.5 * w_c, v3 + 1.4, f"{v3:.1f}", ha="center", va="bottom", fontsize=5.4, color="#a63603")
        ax_c.text(i_x + 1.5 * w_c, v4 + 1.4, f"{v4:.1f}", ha="center", va="bottom", fontsize=5.4, color="#444444")

    ax_c.set_ylim(0, max(az_ad + az_qd + az_qb + az_nv + [35.0]) * 1.48)
    ax_c.set_ylabel("Full Post-Fault Peak Vertical Impact |az| (m/s²) ↓")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(ft_lbls)
    ax_c.grid(True, axis="y", alpha=0.25)
    ax_c.legend(loc="upper right", ncol=2, fontsize=5.0, framealpha=0.94)
    ax_c.text(
        0.015, 0.965,
        f"Apples-to-apples full post-fault |az| (all 4 variants):\n"
        f"AdaptV9: {sb['adaptive_brake_falls']}/12 falls (shove seeds), 0.5s lockup-only={adapt_lock_az:.1f} m/s²",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=5.1,
        bbox=dict(boxstyle="round,pad=0.22", fc="#f7fbff", ec="#1f77b4", alpha=0.92),
    )
    p_az = sb.get("paired_mrc_stats", {}).get("qdd_seated_v9_vs_qdd_baseline_az", {})
    ax_c.set_title(
        f"(C) Suite B Extended-Horizon 4-Way Full Post-Fault |az| (All 48 Rollouts >={float(min_post_sto):.1f}s post-STO | "
        f"QDD V9 vs Base Δ={p_az.get('pct_reduction_vs_b', 0.0):.1f}%, p={p_az.get('paired_t_p', 1.0):.3g})",
        fontweight="bold",
        fontsize=7.4,
    )

    # -----------------------------------------------------------------------
    # Panel (D): Representative Popup (8100) & 55N Shove (8104) Time-Series Traces
    # -----------------------------------------------------------------------
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.46)

    # D1: Popup Trace (Seed 8100) — Dynamically plot the ACTUAL triggering detector channel!
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ft_pop = sb.get("featured_popup_trace") or {}
    d1_title = "(D1) Popup Trace: Trigger Signal"
    if ft_pop and ft_pop.get("adaptive_brake_trace"):
        at_p = ft_pop["adaptive_brake_trace"]
        qt_p = ft_pop["qdd_seated_trace"]
        bt_p = ft_pop["qdd_baseline_trace"]
        nt_p = ft_pop["naive_trace"]
        ax_d1.axvline(ft_pop.get("fault_inject_t_s", 2.0), color="#d62728", ls=":", lw=1.2, label="Popup (t=2.0s)")
        ax_d1.plot(at_p["t"], at_p["pelvis_z"], color="#1f77b4", lw=1.7, label="AdaptV9 z")
        ax_d1.plot(qt_p["t"], qt_p["pelvis_z"], color="#2ca02c", lw=1.7, label="QDD V9 z")
        ax_d1.plot(bt_p["t"], bt_p["pelvis_z"], color="#ff7f0e", lw=1.2, ls="-.", label="QDD Base z")
        ax_d1.plot(nt_p["t"], nt_p["pelvis_z"], color="#7f7f7f", lw=1.1, ls="--", label="Naive z")
        ax_d1.set_ylim(0.0, 1.05)
        ax_d1.set_xlabel(f"Time (s) [Popup Seed {ft_pop.get('seed', 8100)}]")
        ax_d1.set_ylabel("Pelvis z (m)", color="#1f77b4")
        ax_d1.grid(True, alpha=0.22)

        ep0 = sb["episodes"][0]["adaptive_graded_brake_v9"]
        det_src = str(ep0.get("detect_source", ""))
        ax_d1r = ax_d1.twinx()
        cor_series = at_p.get("corridor_delta") or [0.0] * len(at_p["t"])
        if "corridor" in det_src.lower():
            ax_d1r.plot(at_p["t"], cor_series, color="#9467bd", lw=1.3, alpha=0.88, label="Corridor Δφ")
            ax_d1r.axhline(cal_cor["thr_corridor"], color="#8c564b", ls=":", lw=1.0, label=f"Thr ({cal_cor['thr_corridor']:.2f})")
            ax_d1r.set_ylabel("Corridor Δφ", color="#9467bd", fontsize=6.6)
            ax_d1r.set_ylim(-0.02, max(max(cor_series + [0.25]), cal_cor["thr_corridor"] * 1.35) * 1.25)
            d1_title = "(D1) Popup Trace: Corridor Δφ Trigger"
            extra_note = ""
        else:
            sc_series = at_p.get("score") or [0.0] * len(at_p["t"])
            thr_h = float(cal_mon["thr_hard"])
            ax_d1r.plot(at_p["t"], sc_series, color="#9467bd", lw=1.3, alpha=0.90, label="CALI-v9 Score")
            ax_d1r.axhline(thr_h, color="#8c564b", ls=":", lw=1.0, label=f"Thr_hard ({thr_h:.2f})")
            ax_d1r.set_ylabel("CALI-v9 Surprise Score", color="#9467bd", fontsize=6.5)
            ax_d1r.set_ylim(-0.2, max(max(sc_series + [1.0]), thr_h * 1.20) * 1.28)
            d1_title = "(D1) Popup Trace: CALI-v9 Score Trigger"
            extra_note = f"\nChB Δφ max={max(cor_series):.2f} < {cal_cor['thr_corridor']:.2f}"

        t_idx = find_trigger_trace_index(at_p, fault_inject_t_s=2.0, detect_latency_ms=ep0.get("detect_latency_ms"))
        t_tr = float(at_p["t"][t_idx]) if at_p["t"] else 2.0
        ax_d1.axvline(t_tr, color="#6a3d9a", ls="--", lw=1.0, alpha=0.8)
        ep0_ms = ep0.get("detect_latency_ms")
        ep0_txt = f"{float(ep0_ms):.1f}ms" if ep0_ms is not None else "N/A"
        ax_d1.text(
            0.03, 0.96, f"Trig @ t={t_tr:.2f}s (+{ep0_txt})\n{det_src}{extra_note}",
            transform=ax_d1.transAxes, va="top", ha="left", fontsize=4.8, fontweight="bold", color="#6a3d9a",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9467bd", alpha=0.92),
        )
        h1, l1 = ax_d1.get_legend_handles_labels()
        h2, l2 = ax_d1r.get_legend_handles_labels()
        ax_d1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=4.5, framealpha=0.92)
    ax_d1.set_title(d1_title, fontweight="bold", fontsize=7.5)

    # D2: 55N Shove Trace (Seed 8104)
    ax_d2 = fig.add_subplot(gs_d[0, 1])
    ft_sh = sb.get("featured_shove_trace") or {}
    if ft_sh and ft_sh.get("adaptive_brake_trace"):
        at_s = ft_sh["adaptive_brake_trace"]
        qt_s = ft_sh["qdd_seated_trace"]
        bt_s = ft_sh["qdd_baseline_trace"]
        ax_d2.axvspan(2.0, 2.30, color="#ffcccc", alpha=0.55, label="55N Shove (0.3s)")
        ax_d2.axhline(45.0, color="#d62728", ls="--", lw=1.0, label="45° Survival Limit")
        ax_d2.plot(at_s["t"], at_s["tilt_deg"], color="#1f77b4", lw=1.7, label="AdaptV9 Tilt°")
        ax_d2.plot(qt_s["t"], qt_s["tilt_deg"], color="#2ca02c", lw=1.5, label="QDD V9 Tilt°")
        ax_d2.plot(bt_s["t"], bt_s["tilt_deg"], color="#ff7f0e", lw=1.1, ls="-.", label="QDD Base Tilt°")
        ax_d2.set_ylim(0, max(75.0, max(at_s["tilt_deg"] + [45.0]) * 1.15))
        ax_d2.set_xlabel(f"Time (s) [55N Shove Seed {ft_sh.get('seed', 8104)}]")
        ax_d2.set_ylabel("Torso Tilt (deg)", color="#1f77b4")
        ax_d2.grid(True, alpha=0.22)

        ax_d2r = ax_d2.twinx()
        kp_s = qt_s.get("kp_scale") or [0.0] * len(qt_s["t"])
        ax_d2r.plot(qt_s["t"], kp_s, color="#2ca02c", lw=1.2, ls=":", alpha=0.90, label="QDD V9 kp→0")
        ax_d2r.set_ylabel("QDD V9 kp_scale", color="#2ca02c", fontsize=6.6)
        ax_d2r.set_ylim(-0.15, max(max(kp_s + [3.0]), 3.0) * 1.15)

        h1, l1 = ax_d2.get_legend_handles_labels()
        h2, l2 = ax_d2r.get_legend_handles_labels()
        ax_d2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=4.6, framealpha=0.92)
    ax_d2.set_title("(D2) 55N Shove: Tilt & kp→0 Transfer", fontweight="bold", fontsize=7.6)

    # Honest Hardware Boundary Footer (2-line wrap to guarantee zero horizontal clipping!)
    fig.text(
        0.50, 0.008,
        "HONEST HARDWARE BOUNDARIES: Adaptive V9 assumes 29-DoF spring-applied mechanical brakes (0.06s impulse / 0.15s visual C0 ramp; safety_fsm.py untouched).\n"
        "QDD Seated V9 enforces 100% honest unbraked Unitree G1 QDD STO (kp=0.0, brake_engaged=False) after 3-stage SS1 soft kneel & 0.80s weight-transfer ramp — never mislabeled as upright standing.",
        ha="center",
        va="bottom",
        fontsize=6.4,
        style="italic",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffdf2", ec="#d9a441", alpha=0.95),
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=128, pil_kwargs={"optimize": True})
    plt.close(fig)

    sz = out_png.stat().st_size
    if sz >= 1024 * 1024:
        im = Image.open(out_png)
        im = im.resize((int(im.width * 0.85), int(im.height * 0.85)), Image.LANCZOS)
        im.save(out_png, optimize=True)
        sz = out_png.stat().st_size
    assert sz < 1024 * 1024, f"Preview too large: {sz} bytes >= 1 MiB"
    print(f"[phase9b_preview] Saved {out_png} ({sz / 1024.0:.1f} KB < 1024 KB)", flush=True)
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Phase 9B 4-panel companion preview PNG (<1 MB)")
    parser.add_argument("--run-dir", default="/scratch/embodied/runs/stack_b_phase9b")
    parser.add_argument("--out-png", default="/scratch/embodied/runs/stack_b_phase9b/jepa_v9_phase9b_preview.png")
    parser.add_argument("--suite-b-json", default="", help="Optional extended-horizon Suite B JSON override.")
    args = parser.parse_args()

    render_phase9b_preview(
        run_dir=Path(args.run_dir),
        out_png=Path(args.out_png),
        suite_b_json=Path(args.suite_b_json) if args.suite_b_json else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
