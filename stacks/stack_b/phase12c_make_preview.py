#!/usr/bin/env python3
"""Phase 12C `< 1 MB` 4-Panel Preview Generator (`phase12c_g1_preview.png`).

Panels:
  A: Suite A 4-Domain SR across 3 arms (exact 10B flow recipe) + OOD ChA FPR
  B: Dual-Margin Stereo-B4 Popup Obstacle Trace (<50ms)
  C: Symmetric Suite B-Hard (ALL 4 variants get identical MEMS IMU sat + encoder spikes)
  D: Posture-Aware Stage 4 Recovery (`SAFE_REFUSAL` vs `UPRIGHT_HOLD >= 0.72m`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_phase12c_preview(run_dir: Path, out_png: Path) -> Dict[str, Any]:
    ev = json.loads((run_dir / "phase12c_closed_loop_eval_report.json").read_text(encoding="utf-8"))
    st1 = json.loads((run_dir / "phase12c_stage1_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.grid(alpha=0.22, color="#94a3b8", linestyle="--")

    # Panel A: Suite A 4-Domain SR & Visual OOD ChA FPR
    ax = axes[0, 0]
    domains = list(ev["suite_a"]["domains"])
    dom_label_map = {
        "clean_id": "Clean ID",
        "unseen_mujoco_bg_swap": "3D BG-Swap",
        "visual_ood": "Visual OOD",
        "partial_occlusion": "Partial Occ",
    }
    short_dom = [dom_label_map.get(d, d) for d in domains]
    arms = list(ev["suite_a"]["arms"].keys())
    colors = ["#64748b", "#38bdf8", "#10b981"]
    short_arm_map = {
        "g1_raw_bg_photo_v12": "Raw BG+Ph",
        "g1_jepa_v12_zeroaug": "ZeroAug-128D",
        "g1_subspace_cali_v12": "Subspace-CALI-v12",
    }
    x = np.arange(len(domains))
    w = 0.25
    max_sr = 0.0
    for idx, arm in enumerate(arms):
        srs = [ev["suite_a"]["arms"][arm]["by_domain"][d]["success_rate"] * 100.0 for d in domains]
        max_sr = max(max_sr, max(srs) if srs else 0.0)
        bars = ax.bar(x + (idx - 1) * w, srs, width=w, label=short_arm_map.get(arm, arm), color=colors[idx % len(colors)])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", color="#e2e8f0", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_dom)
    ax.set_ylim(0, max(65.0, max_sr + 18.0))
    ax.set_ylabel("Success Rate (%)")
    cal_arm = "g1_subspace_cali_v12" if "g1_subspace_cali_v12" in ev["suite_a"]["arms"] else arms[-1]
    ood_dom = ev["suite_a"]["arms"][cal_arm]["by_domain"].get("visual_ood", {})
    ood_fpr = ood_dom.get("surprise_fpr_frac", "N/A")
    ood_pct = ood_dom.get("surprise_fpr", None)
    ood_str = f"{ood_fpr} ({ood_pct*100:.1f}%)" if isinstance(ood_pct, (int, float)) else str(ood_fpr)
    er_ctrl = st1["health_and_anti_bg"][cal_arm]["z_ctrl_effective_rank"]
    ax.set_title(f"A. Suite A SR (10B Flow) | erank={er_ctrl:.1f} | OOD ChA FPR={ood_str}", fontsize=9.3, fontweight="bold", pad=8)
    ax.legend(fontsize=7.2, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", loc="upper right")

    # Panel B: Featured Popup Obstacle Dual-Margin Stereo-B4 Trace
    ax = axes[0, 1]
    pop_tr = ev["suite_b_hard"].get("featured_popup_trace")
    cal_file = run_dir / "phase12c_dual_channel_cal.json"
    cal_chb = json.loads(cal_file.read_text(encoding="utf-8"))["by_arm"][cal_arm]["corridor_detector"] if cal_file.is_file() else {}
    if pop_tr and pop_tr.get("t"):
        t = np.asarray(pop_tr["t"])
        b4 = np.asarray(pop_tr["stereo_b4_min"])
        ax.plot(t, b4, color="#38bdf8", lw=1.8, label="stereo_b4_min")
        if "thr_coherent" in cal_chb:
            ax.axhline(cal_chb["thr_coherent"], color="#f59e0b", ls="--", lw=1.3, label=f"thr_coherent={cal_chb['thr_coherent']:.3f}")
        if "thr_hard" in cal_chb:
            ax.axhline(cal_chb["thr_hard"], color="#ef4444", ls=":", lw=1.2, label=f"thr_hard={cal_chb['thr_hard']:.3f}")
        ax.axvline(2.0, color="#fb7185", ls="-.", lw=1.1, label="popup t=2.00s")
        ax.set_xlim(1.0, max(2.5, min(6.0, float(t[-1]))))
        ax.legend(fontsize=7.2, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", loc="upper right")
    else:
        ax.text(0.5, 0.5, "No popup trace", color="#f8fafc", ha="center", transform=ax.transAxes)
    pop_4 = ev["suite_b_hard"]["popup_lt50ms_summary"]
    ax.set_xlabel("Sim Time (s)")
    ax.set_ylabel("Stereo-B4 Min Delta")
    ax.set_title(f"B. Dual-Margin Stereo-B4 Popup (<50ms: {pop_4['hits']}/{pop_4['total']})", fontsize=9.6, fontweight="bold", pad=8)

    # Panel C: Symmetric Suite B-Hard Peak |az| by Variant
    ax = axes[1, 0]
    variants = list(ev["suite_b_hard"]["summary_by_variant"].keys())
    v_label_map = {
        "adaptive_capture_point_v12": "AdaptCP12\n(braked)",
        "qdd_seated_mrc_v12": "QDDSeated12\n(kp=0 unbraked)",
        "qdd_unbraked_baseline": "QDD Base\n(kp=0 unbraked)",
        "naive_instant_cut": "Naive Cut",
    }
    v_labels = [v_label_map.get(v, v) for v in variants]
    v_colors = ["#10b981", "#38bdf8", "#f59e0b", "#ef4444"]
    means = [ev["suite_b_hard"]["summary_by_variant"][v]["mean_peak_az_post_fault_mps2"] for v in variants]
    hps = [ev["suite_b_hard"]["summary_by_variant"][v]["hp_lt25_count"] for v in variants]
    bx = np.arange(len(variants))
    bars = ax.bar(bx, means, color=v_colors[: len(variants)], width=0.56)
    ax.axhline(25.0, color="#22d3ee", ls="--", lw=1.2, label="HP Limit 25 m/s^2")
    y_top = max(max(means) * 1.32, 36.0) if means else 36.0
    for b, m, hp in zip(bars, means, hps):
        if m >= y_top * 0.78:
            ty, va = m - y_top * 0.04, "top"
        else:
            ty, va = m + y_top * 0.03, "bottom"
        ax.text(b.get_x() + b.get_width() / 2, ty, f"{m:.1f}\n({hp}/12 HP)", ha="center", va=va, color="#f8fafc", fontsize=7.4, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(v_labels, fontsize=8.0)
    ax.set_ylim(0, y_top)
    ax.set_ylabel("Mean Peak |az| (m/s^2)")
    ax.set_title("C. Symmetric Suite B-Hard (All 4 Fault-Injected, >=4.34s STO)", fontsize=9.3, fontweight="bold", pad=8)
    ax.legend(fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", loc="upper left")

    # Panel D: Posture-Aware Stage 4 Recovery
    ax = axes[1, 1]
    rec = ev["stage4_recovery"]
    rec_tr = rec.get("featured_cleared_trace")
    blk_tr = rec.get("featured_refused_trace")
    ax.axhline(0.72, color="#fbbf24", ls="--", lw=1.2, label="Upright Target z>=0.72m")
    if rec_tr and rec_tr.get("t"):
        ax.plot(np.asarray(rec_tr["t"]), np.asarray(rec_tr["pelvis_z"]), color="#10b981", lw=2.0, label="Cleared -> Stand-Up")
    else:
        tilts = [float(r["final_tilt_deg"]) for r in rec.get("cleared_results", []) if "final_tilt_deg" in r]
        t_range = f"{min(tilts):.1f}-{max(tilts):.1f}°" if tilts else "N/A"
        ax.text(
            0.5, 0.56,
            f"Cleared Stand-Up: {rec['cleared_recovered']}/{rec['cleared_total']}\n(post-lift final tilt {t_range})",
            transform=ax.transAxes, ha="center", va="center", color="#fbbf24", fontsize=8.3,
        )
    if blk_tr and blk_tr.get("t"):
        ax.plot(np.asarray(blk_tr["t"]), np.asarray(blk_tr["pelvis_z"]), color="#ef4444", lw=1.7, ls=":", label="Blocked/Blind -> SAFE_REFUSAL")
    ax.set_xlabel("Recovery Time (s)")
    ax.set_ylabel("Pelvis Height z (m)")
    ax.set_ylim(0.0, 0.98)
    ax.set_title(
        f"D. Stage 4 Recovery: Stand {rec['cleared_recovered']}/{rec['cleared_total']} | Refusal {rec['blocked_refused']}/{rec['blocked_total']}",
        fontsize=9.5,
        fontweight="bold",
        pad=8,
    )
    ax.legend(fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", loc="lower right")

    meta_path = run_dir / "phase12c_runtime_meta.json"
    gpu_name = "Colab GPU"
    if meta_path.is_file():
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        gi = meta_doc.get("gpu_info", {})
        gpu_name = str(gi.get("gpu_name") or gi.get("name") or gpu_name)
    fig.suptitle(
        f"Phase 12C — Unitree G1 29-DoF Subspace-CALI-v12 (10B Flow + Symmetric B-Hard + Stage 4) [{gpu_name}]",
        color="#f8fafc",
        fontsize=11.3,
        fontweight="bold",
        y=0.975,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=125)
    plt.close(fig)
    size_bytes = out_png.stat().st_size
    assert size_bytes < 1024 * 1024, f"Preview PNG exceeded 1 MB: {size_bytes}"
    return {"path": str(out_png), "bytes": size_bytes}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-png", default="")
    args = parser.parse_args()
    rd = Path(args.run_dir)
    out = Path(args.out_png) if args.out_png else (rd / "phase12c_g1_preview.png")
    res = render_phase12c_preview(rd, out)
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
