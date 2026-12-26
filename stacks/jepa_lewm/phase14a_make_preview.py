#!/usr/bin/env python3
"""Phase 14A 4-Panel Preview Renderer (`< 1 MB` PNG, P2 visual polish: all axes labeled, zero overlap).

Pure additive Phase 14A module (ZERO edits to Phase 0-13 files or `stacks/stack_b/safety_fsm.py`).
Panels:
  - Panel A: 7-Axis OOD Paired Success Rate (%) with 95% Wilson CI error bars & Symmetric Fault badge.
  - Panel B: Labeled x/y axes — Mean Peak Contact Force (N) across arms + Arm 2 Recovery Rate (%).
  - Panel C: S2 VLM Sync + Async Latency (p50/p95) & Co-Resident VRAM Trace / Telemetry summary.
  - Panel D: `PegInsertionSide-v1` (no-mplib) Vision-Only vs Noisy-7D-F/T Paired SR (95% Wilson CI,
             exact McNemar p) & Mean Peak Contact Force (N).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _short_axis_label(name: str) -> str:
    return (
        name.replace("bg_3d_texture", "3D BG")
        .replace("lighting_shift", "Light")
        .replace("language_ood", "Lang")
        .replace("sensor_occlusion", "Occ/Noise")
        .replace("camera_extrinsic", "Cam\n±3cm/4°")
        .replace("init_qpos_shift", "Init qpos\n±0.05")
        .replace("distractor_3d", "3D\nDistract")
    )


def _extract_wilson_err(entry: Dict[str, Any]) -> Tuple[float, float, float]:
    pct = float(entry.get("pct", 0.0))
    lo = float(entry.get("ci95_low_pct", pct))
    hi = float(entry.get("ci95_high_pct", pct))
    return pct, max(0.0, pct - lo), max(0.0, hi - pct)


def render_preview_14a(
    report: Dict[str, Any],
    out_png: Path,
    *,
    vram_data: Optional[Dict[str, Any]] = None,
) -> Path:
    """Render crisp 4-panel Phase 14A preview figure with all x/y axes explicitly labeled."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=130)

    sym_flag = bool(report.get("fault_injection_symmetric", False))
    f_counts = report.get("injected_fault_counts_by_arm", {})
    sym_badge = (
        f"100% Symmetric Faults (A0={f_counts.get('arm0_flat', '?')}, "
        f"A1={f_counts.get('arm1_vlm_cali_no_rec', '?')}, "
        f"A2={f_counts.get('arm2_vlm_cali_fsm', '?')})"
        if sym_flag
        else "Fault Symmetry: UNVERIFIED"
    )
    fig.suptitle(
        f"Phase 14A: Symmetric 3-Layer ({report.get('vlm_model_loaded', 'VLM')} + CALI-JEPA + FSM) & Non-mplib PegInsertionSide-v1",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    lp = report.get("libero_plus_7axis", {})
    axes_names = list(lp.keys())
    short = [_short_axis_label(a) for a in axes_names]
    x = np.arange(len(axes_names))

    # ------------------------------------------------------------------
    # Panel A: 7-Axis OOD Paired SR with 95% Wilson CI & Symmetric Badge
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    w = 0.25
    a0_vals, a0_lo, a0_hi = [], [], []
    a1_vals, a1_lo, a1_hi = [], [], []
    a2_vals, a2_lo, a2_hi = [], [], []
    for a in axes_names:
        v0, l0, h0 = _extract_wilson_err(lp[a].get("arm0_flat", {}))
        v1, l1, h1 = _extract_wilson_err(lp[a].get("arm1_vlm_cali_no_rec", {}))
        v2, l2, h2 = _extract_wilson_err(lp[a].get("arm2_vlm_cali_fsm", {}))
        a0_vals.append(v0); a0_lo.append(l0); a0_hi.append(h0)
        a1_vals.append(v1); a1_lo.append(l1); a1_hi.append(h1)
        a2_vals.append(v2); a2_lo.append(l2); a2_hi.append(h2)

    if len(x) > 0:
        ax.bar(x - w, a0_vals, w, yerr=[a0_lo, a0_hi], capsize=2.5, error_kw=dict(lw=0.9), label="Arm0: Flat", color="#94a3b8")
        ax.bar(x, a1_vals, w, yerr=[a1_lo, a1_hi], capsize=2.5, error_kw=dict(lw=0.9), label="Arm1: VLM+CALI (no rec)", color="#f59e0b")
        ax.bar(x + w, a2_vals, w, yerr=[a2_lo, a2_hi], capsize=2.5, error_kw=dict(lw=0.9), label="Arm2: VLM+CALI+FSM", color="#2563eb")
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7.5)
    ax.set_ylim(0, 122)
    ax.set_xlabel("LIBERO-Plus 7-Axis OOD Perturbations", fontsize=8.8)
    ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)
    ax.set_title("A. 7-Axis OOD Paired SR (95% Wilson CI)", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.9)
    ax.text(
        0.02,
        0.96,
        sym_badge,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        color="#0f5132" if sym_flag else "#842029",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#d1e7dd" if sym_flag else "#f8d7da", edgecolor="#a3cfbb"),
    )
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Peak Contact Force (N) & Arm 2 Recovery Rate (%) — ALL AXES LABELED!
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    if len(x) > 0:
        f0 = [float(lp[a].get("mean_peak_force_n", {}).get("arm0_flat", 0.0)) for a in axes_names]
        f1 = [float(lp[a].get("mean_peak_force_n", {}).get("arm1_vlm_cali_no_rec", 0.0)) for a in axes_names]
        f2 = [float(lp[a].get("mean_peak_force_n", {}).get("arm2_vlm_cali_fsm", 0.0)) for a in axes_names]
        rec_rates = []
        for a in axes_names:
            rs = lp[a].get("recovery_stats", {})
            att = float(rs.get("attempted", 0))
            suc = float(rs.get("succeeded", 0))
            rec_rates.append(100.0 * suc / att if att > 0 else 0.0)

        ax.bar(x - w, f0, w, label="Arm0 Peak F (N)", color="#94a3b8")
        ax.bar(x, f1, w, label="Arm1 Peak F (N)", color="#f59e0b")
        ax.bar(x + w, f2, w, label="Arm2 Peak F (N)", color="#0d9488")
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7.5)
        max_f = max(f0 + f1 + f2 + [10.0])
        ax.set_ylim(0, max_f * 1.30)

        ax2 = ax.twinx()
        ax2.plot(x, rec_rates, color="#dc2626", marker="o", linewidth=1.8, markersize=4.5, label="Arm2 Recovery (%)")
        ax2.set_ylim(0, 115)
        ax2.set_ylabel("Arm 2 Recovery Rate (%)", fontsize=8.5, color="#dc2626")
        ax2.tick_params(axis="y", labelcolor="#dc2626", labelsize=8.0)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, ncol=2, framealpha=0.9)
    ax.set_xlabel("LIBERO-Plus 7-Axis OOD Perturbations", fontsize=8.8)
    ax.set_ylabel("Mean Peak Contact Force (N)", fontsize=8.8)
    pooled_rec = report.get("pooled_7axis", {}).get("recovery_summary", {})
    rec_pct = pooled_rec.get("recovery_rate_pct", 0.0)
    ax.set_title(f"B. Peak Contact Force (N) & Recovery Rate ({rec_pct:.1f}%)", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: S2 VLM Sync + Async Latency (p50/p95) & Co-Resident VRAM Trace
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    vtel = report.get("vlm_telemetry", {})
    sync_p50 = float(vtel.get("sync_p50_s", report.get("vlm_latency_p50_s", 0.0)))
    sync_p95 = float(vtel.get("sync_p95_s", report.get("vlm_latency_p95_s", 0.0)))
    async_p50 = float(vtel.get("async_p50_s", report.get("async_vlm_latency_p50_s", 0.0)))
    async_p95 = float(vtel.get("async_p95_s", report.get("async_vlm_latency_p95_s", 0.0)))
    sync_n = int(vtel.get("sync_vlm_calls", 0))
    async_n = int(vtel.get("async_vlm_calls", 0))
    async_to = int(vtel.get("async_timeouts", 0))
    jv = report.get("vlm_json_valid_wilson95", {})
    to_rep = report.get("inject_timeout_2s_test", {})

    vram_series = []
    vram_peak_gib = float(report.get("smoke_test", {}).get("peak_vram_gib", 0.0))
    vram_total_gib = 0.0
    if isinstance(vram_data, dict):
        vram_series = list(vram_data.get("vram_series_mib", []))
        if vram_data.get("gpu_peak_mib"):
            vram_peak_gib = float(vram_data["gpu_peak_mib"]) / 1024.0
        if vram_data.get("gpu_total_mib"):
            vram_total_gib = float(vram_data["gpu_total_mib"]) / 1024.0

    # Grouped bars for Sync vs Async p50/p95 Latency on primary axis
    cx = np.arange(2)
    cw = 0.28
    b_p50 = ax.bar(cx - cw / 2, [sync_p50, async_p50], cw, label="p50 Latency (s)", color="#3b82f6")
    b_p95 = ax.bar(cx + cw / 2, [sync_p95, async_p95], cw, label="p95 Latency (s)", color="#1d4ed8")
    max_lat = max([sync_p50, sync_p95, async_p50, async_p95, 1.0])
    ax.set_ylim(0, max_lat * 1.85)
    ax.set_xticks(cx)
    ax.set_xticklabels([f"Sync VLM\n(n={sync_n})", f"Async RE_OBSERVE\n(n={async_n}, to={async_to})"], fontsize=8.5)
    ax.set_xlabel("S2 VLM Invocation Mode (Event-Driven, 0 Normal Interrupts)", fontsize=8.8)
    ax.set_ylabel("VLM Inference Latency (s)", fontsize=8.8)
    for bar, val in zip(list(b_p50) + list(b_p95), [sync_p50, async_p50, sync_p95, async_p95]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_lat * 0.03,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )

    # Overlay compact VRAM trace inset or secondary info box (raised cleanly above bars!)
    if len(vram_series) >= 3:
        ax_ins = ax.inset_axes([0.53, 0.63, 0.43, 0.32])
        v_gib = np.asarray(vram_series, dtype=np.float64) / 1024.0
        ax_ins.plot(np.arange(len(v_gib)), v_gib, color="#7c3aed", lw=1.2)
        ax_ins.fill_between(np.arange(len(v_gib)), 0, v_gib, color="#7c3aed", alpha=0.14)
        ax_ins.set_title(f"VRAM Trace (Peak {vram_peak_gib:.2f} GiB)", fontsize=7.0, pad=2)
        ax_ins.set_xlabel("Sample", fontsize=6.5)
        ax_ins.set_ylabel("GiB", fontsize=6.5)
        ax_ins.tick_params(labelsize=6.2)
        ax_ins.grid(alpha=0.2)
    else:
        vram_txt = (
            f"Peak VRAM: {vram_peak_gib:.2f}" + (f"/{vram_total_gib:.1f} GiB" if vram_total_gib > 0 else " GiB")
            + f"\nJSON Valid: {jv.get('k', 0)}/{jv.get('n', 0)} ({jv.get('pct', 0.0):.1f}%)"
            + f"\n2.0s Timeout Test: {to_rep.get('elapsed_s', 0.0):.2f}s ({to_rep.get('fsm_action_mode', 'N/A')})"
        )
        ax.text(
            0.97,
            0.95,
            vram_txt,
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=7.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )
    if len(vram_series) >= 3:
        tel_note = (
            f"JSON {jv.get('k', 0)}/{jv.get('n', 0)} ({jv.get('pct', 0.0):.1f}%) | "
            f"2s Timeout={to_rep.get('elapsed_s', 0.0):.2f}s"
        )
        ax.text(0.02, 0.96, tel_note, transform=ax.transAxes, va="top", ha="left", fontsize=7.4, fontweight="bold")
    ax.legend(loc="upper left" if len(vram_series) < 3 else "lower left", fontsize=7.3, framealpha=0.9)
    ax.set_title("C. S2 VLM Sync/Async Latency & VRAM Telemetry", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel D: PegInsertionSide-v1 Vision-Only vs Noisy-7D-F/T Paired SR & Contact Force
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    peg_block = report.get("peg_insertion_paired", {})
    peg_arms = peg_block.get("arms", {}) if isinstance(peg_block, dict) else {}
    ax.set_xlabel("PegInsertionSide-v1 Policy Arm (Non-mplib Jacobian Expert)", fontsize=8.8)
    ax.set_ylabel("Blind Success Rate (%, 95% Wilson CI)", fontsize=8.8)

    if peg_arms:
        pnames = ["vision_only", "noisy_7d_ft"]
        pnames = [k for k in pnames if k in peg_arms] or list(peg_arms.keys())
        pp, plo, phi, pforce = [], [], [], []
        for k in pnames:
            v, lo_e, hi_e = _extract_wilson_err(peg_arms[k].get("sr_wilson95", {}))
            pp.append(v); plo.append(lo_e); phi.append(hi_e)
            pforce.append(float(peg_arms[k].get("mean_peak_force_n", 0.0)))
        px = np.arange(len(pnames))
        pw = 0.34
        pb = ax.bar(
            px - pw / 2,
            pp,
            pw,
            yerr=[plo, phi],
            capsize=4,
            color=["#64748b", "#0d9488"][: len(pnames)],
            label="Blind SR (%)",
        )
        ax.set_xticks(px)
        ax.set_xticklabels([k.replace("_", "\n") for k in pnames], fontsize=8.8)
        ax.set_ylim(0, 122)
        for bar, v, hi_e in zip(pb, pp, phi):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(v + hi_e + 3.0, 112.0),
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

        ax_f = ax.twinx()
        bf = ax_f.bar(px + pw / 2, pforce, pw, color="#f97316", alpha=0.80, label="Peak Force (N)")
        max_pf = max(pforce + [10.0])
        ax_f.set_ylim(0, max_pf * 1.35)
        ax_f.set_ylabel("Mean Peak Contact Force (N)", fontsize=8.5, color="#c2410c")
        ax_f.tick_params(axis="y", labelcolor="#c2410c", labelsize=8.0)
        for bar, fv in zip(bf, pforce):
            ax_f.text(
                bar.get_x() + bar.get_width() / 2.0,
                fv + max_pf * 0.03,
                f"{fv:.1f}N",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#9a3412",
                fontweight="bold",
            )

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_f.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.3, framealpha=0.9)
        pv = peg_block.get("mcnemar_ft_vs_vis", {}).get("p_value", 1.0)
        ax.set_title(
            f"D. PegInsertionSide-v1 ({peg_block.get('status', 'OK')}, McNemar p={pv:.4g})",
            fontsize=10.0,
            fontweight="bold",
        )
    else:
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["vision\nonly", "noisy\n7d ft"], fontsize=8.8)
        ax.text(
            0.5,
            0.52,
            f"PegInsertionSide-v1\nstatus={peg_block.get('status', 'N/A')}\n"
            f"demo_sr={peg_block.get('demo_sr_train_only', 'N/A')}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )
        ax.set_title("D. PegInsertionSide-v1 Paired SR & Contact Force", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vram-json", type=Path, default=None)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    vram_data = None
    if args.vram_json is not None and args.vram_json.is_file():
        vram_data = json.loads(args.vram_json.read_text(encoding="utf-8"))
    render_preview_14a(rep, args.out, vram_data=vram_data)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
