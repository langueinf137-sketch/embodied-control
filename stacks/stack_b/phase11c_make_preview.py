#!/usr/bin/env python3
"""Phase 11C `< 1 MB` 4-Panel Preview Generator (`phase11c_g1_preview.png`).

Panels:
  A: Suite A 4-Domain Success Rate (n=24/domain) across 3 arms + 2D Visual OOD ChA FPR comparison
  B: Dual-Margin Stereo-B4 v11 Popup Obstacle Trace (showing frame-0 `< 50 ms` trigger vs threshold)
  C: Suite B-Hard (MEMS IMU ±16g/±2000°/s Saturation + Encoder Spikes) Peak |az| across all 4 variants
  D: Stage 4 Autonomous Recovery (`SAFE_REFUSAL` when blocked/blind vs `UPRIGHT_HOLD >= 0.72m` when cleared)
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


def render_phase11c_preview(run_dir: Path, out_png: Path) -> Dict[str, Any]:
    ev = json.loads((run_dir / "phase11c_closed_loop_eval_report.json").read_text(encoding="utf-8"))
    st1 = json.loads((run_dir / "phase11c_stage1_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=130)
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

    # Panel A: Suite A 4-Domain SR & 2D Visual OOD ChA FPR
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
    short_arm = ["Raw BG+Ph", "ZeroAug-128D", "Subspace-CALI-v11"]
    x = np.arange(len(domains))
    w = 0.25
    for idx, arm in enumerate(arms):
        srs = [ev["suite_a"]["arms"][arm]["by_domain"][d]["success_rate"] * 100.0 for d in domains]
        bars = ax.bar(x + (idx - 1) * w, srs, width=w, label=short_arm[idx], color=colors[idx])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", color="#e2e8f0", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(short_dom)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Success Rate (%)")
    cal_arm = "g1_subspace_cali_v11"
    ood_fpr = ev["suite_a"]["arms"][cal_arm]["by_domain"].get("visual_ood", {}).get("surprise_fpr_frac", "N/A")
    ood_pct = ev["suite_a"]["arms"][cal_arm]["by_domain"].get("visual_ood", {}).get("surprise_fpr", None)
    ood_str = f"{ood_fpr} ({ood_pct*100:.1f}%)" if isinstance(ood_pct, (int, float)) else str(ood_fpr)
    er_ctrl = st1["health_and_anti_bg"][cal_arm]["z_ctrl_effective_rank"]
    ax.set_title(f"A. Suite A 4-Domain SR | z_ctrl erank={er_ctrl:.1f} | OOD ChA FPR={ood_str}", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", loc="upper right")

    # Panel B: Featured Popup Obstacle Dual-Margin Stereo-B4 Trace
    ax = axes[0, 1]
    pop_tr = ev["suite_b_hard"].get("featured_popup_trace")
    cal_chb = json.loads((run_dir / "phase11c_dual_channel_cal.json").read_text(encoding="utf-8"))["by_arm"][cal_arm]["corridor_detector"]
    if pop_tr and pop_tr.get("t"):
        t = np.asarray(pop_tr["t"])
        b4 = np.asarray(pop_tr["stereo_b4_min"])
        ax.plot(t, b4, color="#38bdf8", lw=1.8, label="stereo_b4_min")
        ax.axhline(cal_chb["thr_coherent"], color="#f59e0b", ls="--", lw=1.3, label=f"thr_coherent={cal_chb['thr_coherent']:.3f}")
        ax.axhline(cal_chb["thr_hard"], color="#ef4444", ls=":", lw=1.2, label=f"thr_hard={cal_chb['thr_hard']:.3f}")
        ax.axvline(2.0, color="#fb7185", ls="-.", lw=1.1, label="popup t=2.00s")
        ax.set_xlim(1.0, min(6.0, float(t[-1])))
        ax.legend(fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")
    else:
        ax.text(0.5, 0.5, "No popup trace", color="#f8fafc", ha="center")
    pop_4 = ev["suite_b_hard"]["popup_lt50ms_summary"]
    ax.set_xlabel("Sim Time (s)")
    ax.set_ylabel("Stereo-B4 Min Delta")
    ax.set_title(f"B. Dual-Margin Stereo-B4 Popup (<50ms: {pop_4['hits']}/{pop_4['total']})", fontsize=9.8, fontweight="bold")

    # Panel C: Suite B-Hard Peak |az| by Variant (all 12 scenarios)
    ax = axes[1, 0]
    variants = list(ev["suite_b_hard"]["summary_by_variant"].keys())
    v_labels = ["AdaptCP11\n(braked)", "QDDSeated11\n(kp=0 unbraked)", "QDD Base\n(kp=0 unbraked)", "Naive Cut"]
    v_colors = ["#10b981", "#38bdf8", "#f59e0b", "#ef4444"]
    means = [ev["suite_b_hard"]["summary_by_variant"][v]["mean_peak_az_post_fault_mps2"] for v in variants]
    hps = [ev["suite_b_hard"]["summary_by_variant"][v]["hp_lt25_count"] for v in variants]
    bx = np.arange(len(variants))
    bars = ax.bar(bx, means, color=v_colors, width=0.58)
    ax.axhline(25.0, color="#22d3ee", ls="--", lw=1.2, label="HP Limit 25 m/s^2")
    for b, m, hp in zip(bars, means, hps):
        ty = m - 1.5 if 12.0 <= m <= 24.5 else m + 1.8
        va = "top" if 12.0 <= m <= 24.5 else "bottom"
        ax.text(b.get_x() + b.get_width() / 2, ty, f"{m:.1f}\n({hp}/12 HP)", ha="center", va=va, color="#f8fafc", fontsize=7.5, fontweight="bold" if 12.0 <= m <= 24.5 else "normal")
    ax.set_xticks(bx)
    ax.set_xticklabels(v_labels[: len(variants)], fontsize=8)
    ax.set_ylim(0, max(max(means) * 1.28, 35.0))
    ax.set_ylabel("Mean Peak |az| (m/s^2)")
    ax.set_title("C. Suite B-Hard (MEMS IMU Sat + Enc Spikes, >=4.34s post-STO)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

    # Panel D: Stage 4 Autonomous Recovery Summary + Featured Pelvis Z Trace
    ax = axes[1, 1]
    rec = ev["stage4_recovery"]
    rec_tr = rec.get("featured_cleared_trace")
    if rec_tr and rec_tr.get("t"):
        rt = np.asarray(rec_tr["t"])
        rz = np.asarray(rec_tr["pelvis_z"])
        ax.plot(rt, rz, color="#10b981", lw=2.0, label="Cleared Corridor -> Stand-Up")
        ax.axhline(0.72, color="#fbbf24", ls="--", lw=1.2, label="Upright Target z>=0.72m")
    else:
        tilts = [float(r["final_tilt_deg"]) for r in rec.get("cleared_results", []) if "final_tilt_deg" in r]
        t_range = f"{min(tilts):.1f}-{max(tilts):.1f}°" if tilts else "N/A"
        ax.axhline(0.72, color="#fbbf24", ls="--", lw=1.1, alpha=0.6, label="Upright Target z>=0.72m")
        ax.text(
            0.5, 0.55,
            f"Cleared Stand-Up: {rec['cleared_recovered']}/{rec['cleared_total']}\n"
            f"(corridor_clear_pred=False 0/12, ref_sim<0.72;\n"
            f"seated tilt {t_range} -> safe_refusal)",
            transform=ax.transAxes, ha="center", va="center", color="#fbbf24", fontsize=8.3,
        )
    blk_tr = rec.get("featured_refused_trace")
    if blk_tr and blk_tr.get("t"):
        bt = np.asarray(blk_tr["t"])
        bz = np.asarray(blk_tr["pelvis_z"])
        ax.plot(bt, bz, color="#ef4444", lw=1.6, ls=":", label="Blocked/Blind -> SAFE_REFUSAL")
    ax.set_xlabel("Recovery Time (s)")
    ax.set_ylabel("Pelvis Height z (m)")
    ax.set_ylim(0.0, 0.95)
    ax.set_title(
        f"D. Stage 4 Recovery: Stand {rec['cleared_recovered']}/{rec['cleared_total']} | Safe Refusal {rec['blocked_refused']}/{rec['blocked_total']}",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.legend(fontsize=7.5, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", loc="lower right")

    meta_path = run_dir / "phase11c_runtime_meta.json"
    gpu_name = "Colab GPU"
    if meta_path.is_file():
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        gpu_name = str(meta_doc.get("gpu_info", {}).get("gpu_name") or gpu_name)
    fig.suptitle(
        f"Phase 11C — Unitree G1 29-DoF Subspace-CALI-JEPA-v11, Suite B-Hard & Stage 4 Recovery (Colab {gpu_name})",
        color="#f8fafc",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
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
    out = Path(args.out_png) if args.out_png else (rd / "phase11c_g1_preview.png")
    res = render_phase11c_preview(rd, out)
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
