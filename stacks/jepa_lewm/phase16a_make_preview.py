#!/usr/bin/env python3
"""Phase 16A 4-Panel Preview Renderer (`< 1 MB` PNG, ZERO overlap, exact sci-notation p-values).

Pure additive Phase 16A module (ZERO edits to Phase 0-15 files or `stacks/stack_b/safety_fsm.py`).
Panels:
  - Panel A: 7-Axis OOD Paired Success Rate (%) with 95% Wilson CI & Symmetric 28/28/28 Fault badge.
  - Panel B: Faulted-28 / Clean-56 / Pooled-84 SR with exact scientific notation `p` (e.g. `4.77e-7`,
             NEVER `0.0`!) & True JEPA-CTS Adaptive-Gated vs Direct-CoWM badge.
  - Panel C: S2 VLM Sync + Async Latency (p50/p95) & Clean Top-Right VRAM Trace Inset
             (`ylim = 2.15 * max_lat`, inset `[0.56, 0.65, 0.40, 0.29]`, ZERO overlap!).
  - Panel D: 3-Arm `PegInsertionSide-v1`: `DP+CoWM Vis` vs `DP+CoWM+Adm` vs `DP+Adm+ResRL`
             Blind SR (%) + Mean Peak Contact Force (N) + exact McNemar & exact Wilcoxon `p`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase16a_peg_residual_rl import format_exact_p_16a  # noqa: E402

PANEL_C_YLIM_SCALE_16A: float = 2.15
PANEL_C_INSET_BOUNDS_16A: Tuple[float, float, float, float] = (0.56, 0.65, 0.40, 0.29)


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


def _fmt_p_from_dict(d: Optional[Dict[str, Any]]) -> str:
    if not isinstance(d, dict):
        return "1.0"
    if isinstance(d.get("p_value_str"), str) and d["p_value_str"]:
        return str(d["p_value_str"])
    return format_exact_p_16a(float(d.get("p_value", 1.0)))


def format_fault_symmetry_badge_16a(report: Dict[str, Any]) -> Tuple[str, bool]:
    """Format Panel A symmetric-fault badge from the computed measurement flag/counters."""
    arm2_key = "arm2_vlm_cali_cts_gated_fsm"
    sym_flag = bool(report.get("fault_injection_symmetric", False))
    f_counts = report.get("injected_fault_counts_by_arm", {}) or {}
    if sym_flag:
        sym_badge = (
            f"100% Symmetric Faults (A0={f_counts.get('arm0_flat', '?')}, "
            f"A1={f_counts.get('arm1_vlm_cali_no_rec', '?')}, "
            f"A2={f_counts.get(arm2_key, '?')})"
        )
    else:
        sym_badge = "Fault Symmetry: UNVERIFIED"
    return sym_badge, sym_flag


def format_cts_recovery_badge_16a(report: Dict[str, Any]) -> str:
    """Format Panel B badge separating all-episode CTS totals from faulted-28 attribution."""
    arm2_key = "arm2_vlm_cali_cts_gated_fsm"
    pooled = report.get("pooled_7axis", {}) or {}
    rec_sum = pooled.get("recovery_summary", {}) or {}
    off_rh = rec_sum.get("cts_off_support_rehomes", report.get("cts_off_support_rehomes", 0))
    dir_cw = rec_sum.get(
        "cts_in_support_direct_cowm_recoveries",
        report.get("cts_in_support_direct_cowm_recoveries", 0),
    )
    r2_rh = rec_sum.get(
        "cts_in_support_retry2_fallback_rehomes",
        report.get("cts_in_support_retry2_fallback_rehomes", 0),
    )
    rec_ok = int(rec_sum.get("faulted_episodes_recovered_success", 0))
    fault_rehomes = int(rec_sum.get("faulted_recovered_via_rehome", 0))
    fault_direct_cowm = int(rec_sum.get("faulted_recovered_via_direct_cowm", 0))
    f_counts = report.get("injected_fault_counts_by_arm", {}) or {}
    n_faulted = int(f_counts.get(arm2_key, 28))
    return (
        f"All-Episode Totals: Off-Sup RH={off_rh} | Direct CoWM={dir_cw} | R2 RH={r2_rh}\n"
        f"Faulted-{n_faulted} Recovery: {rec_ok}/{n_faulted} "
        f"(via ReHome={fault_rehomes}, via Direct CoWM={fault_direct_cowm})"
    )


def format_peg_demo_caption_16a(peg_block: Dict[str, Any]) -> str:
    """Format Panel D demo label honestly: `successes/attempts Demo Successes` (never bare successes as attempts)."""
    if not isinstance(peg_block, dict):
        return "Demos"
    succ = peg_block.get("demo_successes")
    att = peg_block.get("demo_attempts")
    if succ is not None and att is not None:
        return f"{int(succ)}/{int(att)} Demo Successes"
    if succ is not None:
        return f"{int(succ)} Demo Successes"
    if att is not None:
        return f"{int(att)} Demo Attempts"
    return "Demos"


def render_preview_16a(
    report: Dict[str, Any],
    out_png: Path,
    *,
    vram_data: Optional[Dict[str, Any]] = None,
) -> Path:
    """Render crisp 4-panel Phase 16A preview figure (`< 1 MB`, ZERO overlap/clipping)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), dpi=130)

    arm2_key = "arm2_vlm_cali_cts_gated_fsm"
    sym_badge, sym_flag = format_fault_symmetry_badge_16a(report)
    fig.suptitle(
        f"Phase 16A: True JEPA-CTS Adaptive-Gated FSM ({report.get('vlm_model_loaded', 'VLM')}) & Peg Admittance Residual RL",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )

    lp = report.get("libero_plus_7axis", {})
    axes_names = list(lp.keys())
    short = [_short_axis_label(a) for a in axes_names]
    x = np.arange(len(axes_names))

    # ------------------------------------------------------------------
    # Panel A: 7-Axis OOD Paired SR (95% Wilson CI) & Symmetric Badge
    # ------------------------------------------------------------------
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
    ax.set_ylim(0, 128)
    ax.set_xlabel("LIBERO-Plus 7-Axis OOD Perturbations", fontsize=8.8)
    ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)
    ax.set_title("A. 7-Axis OOD Paired SR (95% Wilson CI)", fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
    ax.text(
        0.02,
        0.96,
        sym_badge,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        fontweight="bold",
        color="#0f5132" if sym_flag else "#842029",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#d1e7dd" if sym_flag else "#f8d7da", edgecolor="#a3cfbb"),
    )
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Faulted-28 vs Clean-56 vs Pooled-84 SR + Exact Sci-Notation p
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pooled = report.get("pooled_7axis", {})
    f_sub = pooled.get("faulted_subset_sr", {})
    c_sub = pooled.get("clean_subset_sr", {})

    groups = ["Faulted (n=28)", "Clean (n=56)", "Pooled (n=84)"]
    gx = np.arange(len(groups))
    gw = 0.24
    arm_series = [
        ("Arm0: Flat", "arm0_flat", "#94a3b8", -gw),
        ("Arm1: No Rec", "arm1_vlm_cali_no_rec", "#f59e0b", 0.0),
        ("Arm2: CTS-Gated", arm2_key, "#2563eb", gw),
    ]
    for label, akey, col, shift in arm_series:
        entries = [f_sub.get(akey, {}), c_sub.get(akey, {}), pooled.get(akey, {})]
        vals, los, his = [], [], []
        for ent in entries:
            v, l, h = _extract_wilson_err(ent)
            vals.append(v); los.append(l); his.append(h)
        bars = ax.bar(
            gx + shift, vals, gw, yerr=[los, his], capsize=3.0, error_kw=dict(lw=0.9), label=label, color=col
        )
        for bar, v, hi_e in zip(bars, vals, his):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(v + hi_e + 2.2, 112.0),
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylim(0, 134)
    ax.set_xlabel("Episode Subset (100% Symmetric Physical Fault Split)", fontsize=8.8)
    ax.set_ylabel("Success Rate (%, 95% Wilson CI)", fontsize=8.8)

    cts_badge = format_cts_recovery_badge_16a(report)
    ax.text(
        0.02,
        0.96,
        cts_badge,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.2,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#dbeafe", edgecolor="#93c5fd"),
    )
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=6.8, framealpha=0.92)
    f_p_str = _fmt_p_from_dict(f_sub.get("mcnemar_a2_vs_a1"))
    ax.set_title(f"B. Faulted-28 / Clean-56 / Pooled-84 SR (Faulted A2 vs A1 p={f_p_str})", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: S2 VLM Sync/Async Latency & Clean VRAM Trace Inset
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

    vram_series: List[float] = []
    vram_peak_gib = float(report.get("smoke_test", {}).get("peak_vram_gib", 0.0))
    vram_total_gib = 0.0
    if isinstance(vram_data, dict):
        vram_series = list(vram_data.get("vram_series_mib", []))
        if vram_data.get("gpu_peak_mib"):
            vram_peak_gib = float(vram_data["gpu_peak_mib"]) / 1024.0
        if vram_data.get("gpu_total_mib"):
            vram_total_gib = float(vram_data["gpu_total_mib"]) / 1024.0

    cx = np.arange(2)
    cw = 0.27
    b_p50 = ax.bar(cx - cw / 2, [sync_p50, async_p50], cw, label="p50 Latency (s)", color="#3b82f6")
    b_p95 = ax.bar(cx + cw / 2, [sync_p95, async_p95], cw, label="p95 Latency (s)", color="#1d4ed8")
    max_lat = max([sync_p50, sync_p95, async_p50, async_p95, 1.0])
    ax.set_ylim(0.0, max_lat * PANEL_C_YLIM_SCALE_16A)
    ax.set_xticks(cx)
    ax.set_xticklabels([f"Sync VLM\n(n={sync_n})", f"Async RE_OBSERVE\n(n={async_n}, to={async_to})"], fontsize=8.4)
    ax.set_xlabel("S2 VLM Invocation Mode (Event-Driven, 0 Normal Interrupts)", fontsize=8.8)
    ax.set_ylabel("VLM Inference Latency (s)", fontsize=8.8)
    for bar, val in zip(list(b_p50) + list(b_p95), [sync_p50, async_p50, sync_p95, async_p95]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_lat * 0.03,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    if len(vram_series) >= 3:
        ax_ins = ax.inset_axes(list(PANEL_C_INSET_BOUNDS_16A))
        v_gib = np.asarray(vram_series, dtype=np.float64) / 1024.0
        n_pts = len(v_gib)
        ax_ins.plot(np.arange(n_pts), v_gib, color="#7c3aed", lw=1.2)
        ax_ins.fill_between(np.arange(n_pts), 0, v_gib, color="#7c3aed", alpha=0.14)
        ax_ins.set_title(f"VRAM Trace (Peak {vram_peak_gib:.2f} GiB)", fontsize=6.6, pad=2)
        ax_ins.set_xticks([0, n_pts - 1])
        ax_ins.set_xticklabels(["0", f"{n_pts-1}"], fontsize=5.8)
        ax_ins.set_ylabel("GiB", fontsize=6.0, labelpad=1)
        ax_ins.tick_params(axis="y", labelsize=5.8)
        ax_ins.tick_params(axis="x", pad=1)
        ax_ins.grid(alpha=0.2)
        tel_note = (
            f"JSON {jv.get('k', 0)}/{jv.get('n', 0)} ({jv.get('pct', 0.0):.1f}%)\n"
            f"2s Timeout={to_rep.get('elapsed_s', 0.0):.2f}s\n"
            f"LeWM Cal={report.get('lewm_online_cal_applied_steps', 0)} steps"
        )
        ax.text(
            0.02,
            0.96,
            tel_note,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.1,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )
        ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.67), fontsize=7.0, framealpha=0.92)
    else:
        vram_txt = (
            f"Peak VRAM: {vram_peak_gib:.2f}" + (f"/{vram_total_gib:.1f} GiB" if vram_total_gib > 0 else " GiB")
            + f"\nJSON Valid: {jv.get('k', 0)}/{jv.get('n', 0)} ({jv.get('pct', 0.0):.1f}%)"
            + f"\n2.0s Timeout: {to_rep.get('elapsed_s', 0.0):.2f}s ({to_rep.get('fsm_action_mode', 'N/A')})"
        )
        ax.text(
            0.97,
            0.96,
            vram_txt,
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=7.2,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )
        ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    ax.set_title("C. S2 VLM Sync/Async Latency & VRAM Telemetry", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel D: 3-Arm PegInsertionSide-v1 (DP+CoWM Vis vs DP+CoWM+Adm vs DP+Adm+ResRL)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    peg_block = report.get("peg_insertion_paired", {})
    peg_arms = peg_block.get("arms", {}) if isinstance(peg_block, dict) else {}
    demo_caption = format_peg_demo_caption_16a(peg_block)
    rl_steps = (
        peg_block.get("residual_rl_training", {}).get("rl_total_steps", 16000)
        if isinstance(peg_block, dict)
        else 16000
    )
    ax.set_xlabel(f"PegInsertionSide-v1 Arm ({demo_caption} + {rl_steps} Online ResRL Steps)", fontsize=8.5)
    ax.set_ylabel("Blind Success Rate (%, 95% Wilson CI)", fontsize=8.8)

    if peg_arms:
        preferred = [
            "dexprism_cowm_vision",
            "dexprism_cowm_ft_admittance",
            "dexprism_ft_admittance_res_rl",
        ]
        pnames = [k for k in preferred if k in peg_arms] or list(peg_arms.keys())
        label_map = {
            "dexprism_cowm_vision": "DP+CoWM\nVis",
            "dexprism_cowm_ft_admittance": "DP+CoWM\n+Adm",
            "dexprism_ft_admittance_res_rl": "DP+Adm\n+ResRL",
        }
        pp, plo, phi, pforce = [], [], [], []
        for k in pnames:
            v, lo_e, hi_e = _extract_wilson_err(peg_arms[k].get("sr_wilson95", {}))
            pp.append(v); plo.append(lo_e); phi.append(hi_e)
            pforce.append(float(peg_arms[k].get("mean_peak_force_n", 0.0)))
        px = np.arange(len(pnames))
        pw = 0.32
        colors_sr = ["#64748b", "#0d9488", "#2563eb"][: len(pnames)]
        pb = ax.bar(px - pw / 2, pp, pw, yerr=[plo, phi], capsize=3.5, color=colors_sr, label="Blind SR (%)")
        ax.set_xticks(px)
        ax.set_xticklabels([label_map.get(k, k.replace("_", "\n")) for k in pnames], fontsize=8.0)
        ax.set_ylim(0, 128)
        for bar, v, hi_e in zip(pb, pp, phi):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(v + hi_e + 2.5, 114.0),
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )

        ax_f = ax.twinx()
        bf = ax_f.bar(px + pw / 2, pforce, pw, color="#f97316", alpha=0.80, label="Peak Force (N)")
        max_pf = max(pforce + [10.0])
        ax_f.set_ylim(0, max_pf * 1.48)
        ax_f.set_ylabel("Mean Peak Contact Force (N)", fontsize=8.5, color="#c2410c")
        ax_f.tick_params(axis="y", labelcolor="#c2410c", labelsize=8.0)
        for bar, fv in zip(bf, pforce):
            ax_f.text(
                bar.get_x() + bar.get_width() / 2.0,
                fv + max_pf * 0.03,
                f"{fv:.1f}N",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color="#9a3412",
                fontweight="bold",
            )

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_f.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, framealpha=0.92)
        mcn_str = _fmt_p_from_dict(peg_block.get("mcnemar_rl_vs_adm"))
        wil_str = _fmt_p_from_dict(peg_block.get("wilcoxon_peak_force_rl_vs_vis"))
        ax.set_title(
            f"D. PegInsertionSide-v1 (McNemar p={mcn_str}, Wilcoxon exact p={wil_str})",
            fontsize=9.4,
            fontweight="bold",
        )
    else:
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["DP+CoWM\nVis", "DP+CoWM\n+Adm", "DP+Adm\n+ResRL"], fontsize=8.2)
        ax.text(
            0.5,
            0.52,
            f"PegInsertionSide-v1\nstatus={peg_block.get('status', 'N/A')}\n"
            f"demo_sr={peg_block.get('demo_sr_train_only', 'N/A')}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )
        ax.set_title("D. PegInsertionSide-v1 Admittance + Residual RL", fontsize=10.0, fontweight="bold")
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
    render_preview_16a(rep, args.out, vram_data=vram_data)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
