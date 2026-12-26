#!/usr/bin/env python3
"""Phase 13A 4-Panel Preview Renderer (`< 1 MB` PNG, zero label overlap)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_preview_13a(report: Dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4), dpi=130)
    fig.suptitle(
        f"Phase 13A: 3-Layer Decoupled ({report.get('vlm_model_loaded', 'VLM')} + CALI-JEPA + Recoverable FSM) & Tier-1 Benchmarks",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: LIBERO-Plus 7-Axis OOD SR (Arm 0 vs Arm 1 vs Arm 2)
    ax = axes[0, 0]
    lp = report.get("libero_plus_7axis", {})
    axes_names = list(lp.keys())
    short = [a.replace("bg_3d_texture", "3D BG").replace("lighting_shift", "Light").replace("language_ood", "Lang").replace("sensor_occlusion", "Occ/Noise").replace("camera_extrinsic", "Cam\n±3cm/4°").replace("init_qpos_shift", "Init qpos\n±0.05").replace("distractor_3d", "3D\nDistract") for a in axes_names]
    x = np.arange(len(axes_names))
    w = 0.25
    a0 = [lp[a]["arm0_flat"]["pct"] for a in axes_names]
    a1 = [lp[a]["arm1_vlm_cali_no_rec"]["pct"] for a in axes_names]
    a2 = [lp[a]["arm2_vlm_cali_fsm"]["pct"] for a in axes_names]
    ax.bar(x - w, a0, w, label="Arm0: Flat", color="#94a3b8")
    ax.bar(x, a1, w, label="Arm1: VLM+CALI (no rec)", color="#f59e0b")
    ax.bar(x + w, a2, w, label="Arm2: VLM+CALI+FSM", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("A. LIBERO-Plus 7-Axis OOD (3-Arm Ablation)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: PegInsertionSide-v1 Paired Vision-Only vs Noisy-7D-F/T (95% Wilson CI)
    ax = axes[0, 1]
    peg_block = report.get("peg_insertion_paired", {})
    peg = peg_block.get("arms", {}) if isinstance(peg_block, dict) else {}
    if peg:
        pnames = list(peg.keys())
        pp = [peg[k]["sr_wilson95"]["pct"] for k in pnames]
        plo = [peg[k]["sr_wilson95"]["pct"] - peg[k]["sr_wilson95"]["ci95_low_pct"] for k in pnames]
        phi = [peg[k]["sr_wilson95"]["ci95_high_pct"] - peg[k]["sr_wilson95"]["pct"] for k in pnames]
        px = np.arange(len(pnames))
        pb = ax.bar(px, pp, yerr=[plo, phi], capsize=5, color=["#64748b", "#0d9488"][: len(pnames)], width=0.5)
        ax.set_xticks(px)
        ax.set_xticklabels([k.replace("_", "\n") for k in pnames], fontsize=9)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Success Rate (%)")
        pv = peg_block.get("mcnemar_ft_vs_vis", {}).get("p_value", 1.0)
        ax.set_title(f"B. PegInsertionSide-v1 (95% Wilson CI, McNemar p={pv:.4g})")
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(pb, pp):
            ax.text(b.get_x() + b.get_width() / 2, min(v + 12, 105), f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    else:
        ax.text(0.5, 0.5, f"PegInsertionSide-v1\nstatus={peg_block.get('status', 'N/A')}\ndemo_sr={peg_block.get('demo_sr', 'N/A')}", ha="center", va="center", fontsize=10)
        ax.set_title("B. PegInsertionSide-v1 (95% Wilson CI)")

    # Panel C: Mean Peak Contact Force (N) across 7 axes
    ax = axes[1, 0]
    f0 = [lp[a].get("mean_peak_force_n", {}).get("arm0_flat", 0.0) for a in axes_names]
    f2 = [lp[a].get("mean_peak_force_n", {}).get("arm2_vlm_cali_fsm", 0.0) for a in axes_names]
    ax.bar(x - 0.18, f0, 0.36, label="Arm0 Flat", color="#94a3b8")
    ax.bar(x + 0.18, f2, 0.36, label="Arm2 VLM+CALI+FSM", color="#0d9488")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.5)
    ax.set_ylabel("Mean Peak Contact Force (N)")
    ax.set_title("C. Contact Force Envelope Across 7 Axes")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: S2 VLM Health Summary (JSON Valid, p50/p95 Latency, 2s Fault Injection)
    ax = axes[1, 1]
    ax.axis("off")
    jv = report.get("vlm_json_valid_wilson95", {})
    to = report.get("inject_timeout_2s_test", {})
    sm = report.get("smoke_test", {})
    lines = [
        "D. Route A Self-Hosted VLM & Safety Telemetry",
        "─────────────────────────────────────────",
        f"• Model Loaded    : {report.get('vlm_model_loaded', 'N/A')} (fallback={report.get('vlm_fallback_used', False)})",
        f"• Smoke Peak VRAM : {sm.get('peak_vram_gib', 0.0):.2f} GiB",
        f"• JSON Valid Rate : {jv.get('k', 0)}/{jv.get('n', 0)} ({jv.get('pct', 0.0):.1f}%, CI [{jv.get('ci95_low_pct', 0):.1f}, {jv.get('ci95_high_pct', 0):.1f}]%)",
        f"• S2 Latency      : p50={report.get('vlm_latency_p50_s', 0.0):.2f}s | p95={report.get('vlm_latency_p95_s', 0.0):.2f}s",
        f"• 2.0s Fault Inj. : status={to.get('cmd_status', 'N/A')} -> FSM {to.get('fsm_state', 'N/A')} ({to.get('fsm_action_mode', 'N/A')})",
        f"• Frozen 10A Base : {str(report.get('frozen_p10a_base_sha256', ''))[:16]}...",
        f"• Env Note        : panda_wristcam / 10Hz (non-LIBERO leaderboard)",
    ]
    ax.text(0.04, 0.90, "\n".join(lines), va="top", ha="left", fontsize=9.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    render_preview_13a(rep, args.out)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
