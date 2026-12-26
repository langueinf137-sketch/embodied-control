#!/usr/bin/env python3
"""Phase 18A 4-Panel Preview Renderer (`< 1 MB` PNG, ZERO overlap, P2-1 Exact Pair Label Fix).

Pure additive Phase 18A module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes Phase 17A P2-1 permanently: Panel D title explicitly binds BOTH McNemar AND Wilcoxon p-values to
the exact same arm comparison (`D vs A`) via `format_panel_d_title_18a()`, enforced by unit test!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def format_panel_d_title_18a(peg_rep: Dict[str, Any]) -> str:
    """P2-1 Fix: strictly pair `mcnemar_d_vs_a` and `wilcoxon_pf_d_vs_a` under matching `D vs A` label."""
    p_mc = _fmt_p_from_dict(peg_rep.get("mcnemar_d_vs_a"))
    p_wx = _fmt_p_from_dict(peg_rep.get("wilcoxon_pf_d_vs_a"))
    return f"D. PegInsertionSide-v1 4-Arm Blind (D vs A: McNemar p={p_mc}, Wilcoxon p={p_wx})"


def render_preview_18a(
    report: Dict[str, Any],
    out_png: Path,
    *,
    vram_data: Optional[Dict[str, Any]] = None,
) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.5), dpi=130)

    arm2_key = "arm2_vlm_cali_cts_gated_fsm"
    sym_badge, sym_flag = format_fault_symmetry_badge_16a(report)
    fig.suptitle(
        f"Phase 18A: High-Res Dual-View SpatialSoftmax RGB-IBVS + Recoverable Spiral RL & 7-Axis CTS-FSM ({report.get('vlm_model_loaded', 'VLM')})",
        fontsize=10.6,
        fontweight="bold",
        y=0.985,
    )

    lp = report.get("libero_plus_7axis", {})
    axes_names = list(lp.keys())
    short = [_short_axis_label(a) for a in axes_names]
    x = np.arange(len(axes_names))

    # Panel A: 7-Axis OOD Paired SR
    ax = axes[0, 0]
    w = 0.25
    a0_v, a0_l, a0_h = [], [], []
    a1_v, a1_l, a1_h = [], [], []
    a2_v, a2_l, a2_h = [], [], []
    for a in axes_names:
        v0, l0, h0 = _extract_wilson_err(lp[a].get("arm0_flat", {}))
        v1, l1, h1 = _extract_wilson_err(lp[a].get("arm1_vlm_cali_no_rec", {}))
        v2, l2, h2 = _extract_wilson_err(lp[a].get(arm2_key, {}))
        a0_v.append(v0); a0_l.append(l0); a0_h.append(h0)
        a1_v.append(v1); a1_l.append(l1); a1_h.append(h1)
        a2_v.append(v2); a2_l.append(l2); a2_h.append(h2)
    if len(x) > 0:
        ax.bar(x - w, a0_v, w, yerr=[a0_l, a0_h], capsize=2.5, error_kw=dict(lw=0.9), label="Arm0: Flat", color="#94a3b8")
        ax.bar(x, a1_v, w, yerr=[a1_l, a1_h], capsize=2.5, error_kw=dict(lw=0.9), label="Arm1: VLM+CALI (no rec)", color="#f59e0b")
        ax.bar(x + w, a2_v, w, yerr=[a2_l, a2_h], capsize=2.5, error_kw=dict(lw=0.9), label="Arm2: CTS-Gated FSM", color="#2563eb")
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7.5)
        ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)
    ax.set_title("A. 7-Axis OOD Paired SR Regression (95% Wilson CI)", fontsize=9.8, fontweight="bold")
    ax.text(
        0.02, 0.96, sym_badge, transform=ax.transAxes, va="top", ha="left", fontsize=7.0, fontweight="bold",
        color="#0f5132" if sym_flag else "#842029",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#d1e7dd" if sym_flag else "#f8d7da", edgecolor="#a3cfbb"),
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Faulted / Clean / Pooled
    ax = axes[0, 1]
    pooled = report.get("pooled_7axis", {})
    f_sub = pooled.get("faulted_subset_sr", {})
    c_sub = pooled.get("clean_subset_sr", {})
    n_f = int((f_sub.get("arm0_flat") or {}).get("n", 0))
    n_c = int((c_sub.get("arm0_flat") or {}).get("n", 0))
    n_p = int((pooled.get("arm0_flat") or {}).get("n", 0))
    groups = [f"Faulted (n={n_f})", f"Clean (n={n_c})", f"Pooled (n={n_p})"]
    gx = np.arange(len(groups))
    gw = 0.24
    for label, akey, col, shift in [
        ("Arm0: Flat", "arm0_flat", "#94a3b8", -gw),
        ("Arm1: No Rec", "arm1_vlm_cali_no_rec", "#f59e0b", 0.0),
        ("Arm2: CTS-Gated", arm2_key, "#2563eb", gw),
    ]:
        entries = [f_sub.get(akey, {}), c_sub.get(akey, {}), pooled.get(akey, {})]
        vals, los, his = [], [], []
        for ent in entries:
            v, l, h = _extract_wilson_err(ent)
            vals.append(v); los.append(l); his.append(h)
        bars = ax.bar(gx + shift, vals, gw, yerr=[los, his], capsize=3.0, error_kw=dict(lw=0.9), label=label, color=col)
        for bar, v, hi_e in zip(bars, vals, his):
            ax.text(bar.get_x() + bar.get_width() / 2.0, min(v + hi_e + 2.2, 112.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)
    ax.text(
        0.02, 0.96, format_cts_recovery_badge_16a(report), transform=ax.transAxes, va="top", ha="left",
        fontsize=6.2, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#dbeafe", edgecolor="#93c5fd"),
    )
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=6.8, framealpha=0.92)
    f_p_str = _fmt_p_from_dict(f_sub.get("mcnemar_a2_vs_a1"))
    ax.set_title(f"B. Faulted-{n_f} / Clean-{n_c} / Pooled-{n_p} SR (Faulted A2 vs A1 p={f_p_str})", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: VLM Latency + VRAM Inset
    ax = axes[1, 0]
    vtel = report.get("vlm_telemetry", {})
    s50 = float(vtel.get("sync_p50_s", report.get("vlm_latency_p50_s", 0.0)))
    s95 = float(vtel.get("sync_p95_s", report.get("vlm_latency_p95_s", 0.0)))
    a50 = float(vtel.get("async_p50_s", report.get("async_vlm_latency_p50_s", 0.0)))
    a95 = float(vtel.get("async_p95_s", report.get("async_vlm_latency_p95_s", 0.0)))
    cx = np.arange(2)
    cw = 0.27
    ax.bar(cx - cw / 2, [s50, a50], cw, label="p50 Latency (s)", color="#3b82f6")
    ax.bar(cx + cw / 2, [s95, a95], cw, label="p95 Latency (s)", color="#1d4ed8")
    max_lat = max([s50, s95, a50, a95, 1.0])
    ax.set_ylim(0.0, max_lat * PANEL_C_YLIM_SCALE_16A)
    ax.set_xticks(cx)
    ax.set_xticklabels(["Sync VLM", "Async RE_OBSERVE"], fontsize=8.4)
    ax.set_ylabel("Latency (s)", fontsize=8.8)
    ax.set_title("C. S2 VLM Sync/Async Latency & GPU VRAM Trace", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)
    if isinstance(vram_data, dict) and vram_data.get("vram_series_mib"):
        ins = ax.inset_axes(PANEL_C_INSET_BOUNDS_16A)
        ser = [float(x) / 1024.0 for x in vram_data["vram_series_mib"]]
        ins.plot(ser, color="#0d9488", lw=1.1)
        ins.set_title(f"Peak {max(ser):.1f} GiB", fontsize=6.6)
        ins.tick_params(labelsize=5.8)

    # Panel D: 4-Arm PegInsertionSide-v1 (P2-1 Fixed Exact Pair Labels!)
    ax = axes[1, 1]
    peg = report.get("peg_insertion_paired", {})
    arms = peg.get("arms", {})
    arm_keys = [
        ("Arm A\nP17 Anchor", "dexprism_cowm_vision_p17_anchor", "#94a3b8"),
        ("Arm B\nIBVS Vision", "spatial_softmax_ibvs_vision", "#0ea5e9"),
        ("Arm C\nIBVS+8mm Spiral", "spatial_softmax_ibvs_ft_spiral", "#10b981"),
        ("Arm D\nIBVS+Spiral+RL", "spatial_softmax_ibvs_ft_spiral_rl", "#2563eb"),
    ]
    px = np.arange(len(arm_keys))
    sr_v, sr_lo, sr_hi, pf_v = [], [], [], []
    for _, k, _ in arm_keys:
        a_d = arms.get(k, {})
        v, lo, hi = _extract_wilson_err(a_d.get("sr_wilson95", {}))
        sr_v.append(v); sr_lo.append(lo); sr_hi.append(hi)
        pf_v.append(float(a_d.get("mean_peak_force_n", 0.0)))

    pw = 0.36
    bars_sr = ax.bar(px - pw / 2, sr_v, pw, yerr=[sr_lo, sr_hi], capsize=3.0, color=[c for _, _, c in arm_keys], label="Blind SR (%)")
    ax.set_ylim(0, 128)
    ax.set_xticks(px)
    ax.set_xticklabels([lbl for lbl, _, _ in arm_keys], fontsize=7.6)
    ax.set_ylabel("Blind Success Rate (%, 95% Wilson CI)", fontsize=8.4)
    ax.grid(axis="y", alpha=0.25)
    for b, v, hi_e in zip(bars_sr, sr_v, sr_hi):
        ax.text(b.get_x() + b.get_width() / 2.0, min(v + hi_e + 2.5, 114.0), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax2 = ax.twinx()
    bars_pf = ax2.bar(px + pw / 2, pf_v, pw, color="#f97316", alpha=0.72, label="Mean Peak Force (N)")
    ax2.set_ylim(0, max(125.0, (max(pf_v) if pf_v else 80.0) * 1.28))
    ax2.set_ylabel("Mean Peak Contact Force (N)", color="#c2410c", fontsize=8.4)
    for b, v in zip(bars_pf, pf_v):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.1f}N", ha="center", va="bottom", fontsize=6.9, color="#9a3412", fontweight="bold")

    ax.set_title(format_panel_d_title_18a(peg), fontsize=8.5, fontweight="bold")
    iv = peg.get("ibvs_val_metrics", {})
    c_d = arms.get("spatial_softmax_ibvs_ft_spiral", {})
    d_d = arms.get("spatial_softmax_ibvs_ft_spiral_rl", {})
    cap_txt = (
        f"IBVS Val (<8000): GraspNear={iv.get('val_grasp_near_mm', iv.get('val_grasp_err_mm', 0.0)):.1f}mm, "
        f"HoleYZNear={iv.get('val_hole_yz_near_mm', iv.get('val_hole_yz_err_mm', 0.0)):.1f}mm, Ang={iv.get('val_hole_ang_err_deg', 0.0):.1f}°\n"
        f"Arm C/D: spiral={c_d.get('spiral_triggers_total',0)}/{d_d.get('spiral_triggers_total',0)}, "
        f"latch={c_d.get('drop_in_latches_total',0)}/{d_d.get('drop_in_latches_total',0)}, "
        f"retract={c_d.get('retract_retries_total',0)}/{d_d.get('retract_retries_total',0)}"
    )
    ax.text(
        0.02, 0.96, cap_txt, transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--vram", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    vd = json.loads(args.vram.read_text(encoding="utf-8")) if (args.vram and args.vram.is_file()) else None
    render_preview_18a(rep, args.out, vram_data=vd)
    print(json.dumps({"preview_png": str(args.out), "bytes": args.out.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
