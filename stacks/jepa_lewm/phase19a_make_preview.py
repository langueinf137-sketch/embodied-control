#!/usr/bin/env python3
"""Phase 19A 4-Panel Preview Renderer (Dynamic Spiral Radius Label — Fixes P18A Cosmetic P2!)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase16a_make_preview import (  # noqa: E402
    PANEL_C_INSET_BOUNDS_16A,
    PANEL_C_YLIM_SCALE_16A,
    _extract_wilson_err,
    _fmt_p_from_dict,
    _short_axis_label,
    format_cts_recovery_badge_16a,
    format_fault_symmetry_badge_16a,
)


def format_spiral_arm_label_19a(peg_rep: Dict[str, Any]) -> str:
    """Fix Phase 18A cosmetic P2: read executed spiral radius dynamically from report config."""
    r_mm = float(peg_rep.get("spiral_r_max_mm", 12.0))
    return f"Arm C\n+{r_mm:.0f}mm Feather"


def render_preview_19a(report: Dict[str, Any], out_png: Path, *, vram_data: Optional[Dict[str, Any]] = None) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.5), dpi=130)
    arm2_key = "arm2_vlm_cali_cts_gated_fsm"
    sym_badge, sym_flag = format_fault_symmetry_badge_16a(report)
    fig.suptitle(
        f"Phase 19A: Live Post-Grasp Dual-View Droop-Compensating IBVS + Feather Ratchet & 7-Axis CTS-FSM ({report.get('vlm_model_loaded', 'VLM')})",
        fontsize=10.4, fontweight="bold", y=0.985,
    )

    lp = report.get("libero_plus_7axis", {})
    axes_names = list(lp.keys())
    x = np.arange(len(axes_names))
    ax = axes[0, 0]
    if len(x) > 0:
        w = 0.25
        for shift, akey, lbl, col in ((-w, "arm0_flat", "Arm0: Flat", "#94a3b8"), (0.0, "arm1_vlm_cali_no_rec", "Arm1: No Rec", "#f59e0b"), (w, arm2_key, "Arm2: CTS-Gated FSM", "#2563eb")):
            vs, ls, hs = zip(*[_extract_wilson_err(lp[a].get(akey, {})) for a in axes_names])
            ax.bar(x + shift, vs, w, yerr=[ls, hs], capsize=2.5, error_kw=dict(lw=0.9), label=lbl, color=col)
        ax.set_xticks(x); ax.set_xticklabels([_short_axis_label(a) for a in axes_names], fontsize=7.5)
        ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
    ax.set_ylim(0, 128); ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)
    ax.set_title("A. 7-Axis OOD Paired SR Regression (95% Wilson CI)", fontsize=9.8, fontweight="bold")
    ax.text(0.02, 0.96, sym_badge, transform=ax.transAxes, va="top", ha="left", fontsize=7.0, fontweight="bold",
            color="#0f5132" if sym_flag else "#842029",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#d1e7dd" if sym_flag else "#f8d7da", edgecolor="#a3cfbb"))
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    pooled = report.get("pooled_7axis", {}); f_sub = pooled.get("faulted_subset_sr", {}); c_sub = pooled.get("clean_subset_sr", {})
    n_f, n_c, n_p = int((f_sub.get("arm0_flat") or {}).get("n", 0)), int((c_sub.get("arm0_flat") or {}).get("n", 0)), int((pooled.get("arm0_flat") or {}).get("n", 0))
    gx = np.arange(3); gw = 0.24
    for lbl, akey, col, shift in (("Arm0: Flat", "arm0_flat", "#94a3b8", -gw), ("Arm1: No Rec", "arm1_vlm_cali_no_rec", "#f59e0b", 0.0), ("Arm2: CTS-Gated", arm2_key, "#2563eb", gw)):
        vals, los, his = zip(*[_extract_wilson_err(e.get(akey, {})) for e in (f_sub, c_sub, pooled)])
        bars = ax.bar(gx + shift, vals, gw, yerr=[los, his], capsize=3.0, error_kw=dict(lw=0.9), label=lbl, color=col)
        for b, v, h in zip(bars, vals, his):
            ax.text(b.get_x() + b.get_width() / 2.0, min(v + h + 2.2, 112.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(gx); ax.set_xticklabels([f"Faulted (n={n_f})", f"Clean (n={n_c})", f"Pooled (n={n_p})"], fontsize=8.5)
    ax.set_ylim(0, 134); ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)
    ax.text(0.02, 0.96, format_cts_recovery_badge_16a(report), transform=ax.transAxes, va="top", ha="left", fontsize=6.2, fontweight="bold", color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.24", facecolor="#dbeafe", edgecolor="#93c5fd"))
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=6.8, framealpha=0.92)
    ax.set_title(f"B. Faulted-{n_f} / Clean-{n_c} / Pooled-{n_p} SR (Faulted A2 vs A1 p={_fmt_p_from_dict(f_sub.get('mcnemar_a2_vs_a1'))})", fontsize=9.3, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    vtel = report.get("vlm_telemetry", {})
    s50, s95 = float(vtel.get("sync_p50_s", 0.0)), float(vtel.get("sync_p95_s", 0.0))
    a50, a95 = float(vtel.get("async_p50_s", 0.0)), float(vtel.get("async_p95_s", 0.0))
    cx = np.arange(2); cw = 0.27
    ax.bar(cx - cw / 2, [s50, a50], cw, label="p50 Latency (s)", color="#3b82f6")
    ax.bar(cx + cw / 2, [s95, a95], cw, label="p95 Latency (s)", color="#1d4ed8")
    ax.set_ylim(0.0, max(s50, s95, a50, a95, 1.0) * PANEL_C_YLIM_SCALE_16A)
    ax.set_xticks(cx); ax.set_xticklabels(["Sync VLM", "Async RE_OBSERVE"], fontsize=8.4)
    ax.set_ylabel("Latency (s)", fontsize=8.8); ax.set_title("C. S2 VLM Sync/Async Latency & GPU VRAM Trace", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0); ax.grid(axis="y", alpha=0.25)
    if isinstance(vram_data, dict) and vram_data.get("vram_series_mib"):
        ins = ax.inset_axes(PANEL_C_INSET_BOUNDS_16A)
        ser = [float(v) / 1024.0 for v in vram_data["vram_series_mib"]]
        ins.plot(ser, color="#0d9488", lw=1.1); ins.set_title(f"Peak {max(ser):.1f} GiB", fontsize=6.6); ins.tick_params(labelsize=5.8)

    ax = axes[1, 1]
    peg = report.get("peg_insertion_paired", {}); arms = peg.get("arms", {})
    arm_keys = [
        ("Arm A\nP18 BaseCam", "p18_base_only_anchor", "#94a3b8"),
        ("Arm B\nLive Dual-IBVS", "p19_live_dual_ibvs_vision", "#0ea5e9"),
        (format_spiral_arm_label_19a(peg), "p19_live_dual_ibvs_feather_spiral", "#10b981"),
        ("Arm D\n+Disjoint RL", "p19_live_dual_ibvs_feather_spiral_rl", "#2563eb"),
    ]
    px = np.arange(len(arm_keys)); pw = 0.36
    sr_v, sr_lo, sr_hi, pf_v, fz_v = [], [], [], [], []
    for _, k, _ in arm_keys:
        ad = arms.get(k, {}); v, lo, hi = _extract_wilson_err(ad.get("sr_wilson95", {}))
        sr_v.append(v); sr_lo.append(lo); sr_hi.append(hi)
        pf_v.append(float(ad.get("mean_peak_force_n", 0.0))); fz_v.append(float(ad.get("mean_fin_z_mm", 0.0)))
    bars_sr = ax.bar(px - pw / 2, sr_v, pw, yerr=[sr_lo, sr_hi], capsize=3.0, color=[c for _, _, c in arm_keys], label="Blind SR (%)")
    ax.set_ylim(0, 128); ax.set_xticks(px); ax.set_xticklabels([l for l, _, _ in arm_keys], fontsize=7.6)
    ax.set_ylabel("Blind Success Rate (%, 95% Wilson CI)", fontsize=8.4); ax.grid(axis="y", alpha=0.25)
    for b, v, h in zip(bars_sr, sr_v, sr_hi):
        ax.text(b.get_x() + b.get_width() / 2.0, min(v + h + 2.5, 114.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2 = ax.twinx()
    bars_pf = ax2.bar(px + pw / 2, pf_v, pw, color="#f97316", alpha=0.72, label="Mean Peak Force (N)")
    ax2.set_ylim(0, max(60.0, (max(pf_v) if pf_v else 30.0) * 1.45)); ax2.set_ylabel("Mean Peak Force (N)", color="#c2410c", fontsize=8.4)
    for b, v in zip(bars_pf, pf_v):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}N", ha="center", va="bottom", fontsize=6.9, color="#9a3412", fontweight="bold")
    ax.set_title(f"D. PegInsertionSide-v1 4-Arm Blind (D vs A: McNemar p={_fmt_p_from_dict(peg.get('mcnemar_d_vs_a'))}, Wilcoxon p={_fmt_p_from_dict(peg.get('wilcoxon_pf_d_vs_a'))})", fontsize=8.4, fontweight="bold")
    lv = peg.get("live_val_metrics", {})
    cap = f"Live Val: YZ={lv.get('val_live_hole_yz_mm', 0.0):.1f}mm, Rot={lv.get('val_live_rot_deg', 0.0):.1f}° | Mean fin_z (mm): A={fz_v[0]:+.1f}, B={fz_v[1]:+.1f}, C={fz_v[2]:+.1f}, D={fz_v[3]:+.1f}"
    ax.text(0.02, 0.96, cap, transform=ax.transAxes, va="top", ha="left", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955)); fig.savefig(out_png, dpi=130); plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--vram", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    vd = json.loads(args.vram.read_text(encoding="utf-8")) if (args.vram and args.vram.is_file()) else None
    render_preview_19a(rep, args.out, vram_data=vd)
    print(json.dumps({"preview_png": str(args.out), "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
