#!/usr/bin/env python3
"""Phase 13B 4-Panel Preview Renderer (`< 1 MB` PNG, zero label overlap)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_preview_13b(report: Dict[str, Any], out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=130)
    fig.suptitle(
        f"Phase 13B: Unitree G1 29-DoF Dual-Gate AND Interlock, RL Stand-Up & Biomech HIC-15 ({report.get('vlm_model_loaded', 'VLM')})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Suite B-Hard HP rate with 95% Wilson CI
    ax = axes[0, 0]
    sb = report.get("suite_b_hard_summary", {})
    names = list(sb.keys())
    short = [n.replace("_v13", "").replace("qdd_unbraked_", "unbraked\n").replace("adaptive_capture_point", "adapt_cp") for n in names]
    pcts = [sb[n]["hp_wilson95"]["pct"] for n in names]
    err_lo = [sb[n]["hp_wilson95"]["pct"] - sb[n]["hp_wilson95"]["ci95_low_pct"] for n in names]
    err_hi = [sb[n]["hp_wilson95"]["ci95_high_pct"] - sb[n]["hp_wilson95"]["pct"] for n in names]
    x = np.arange(len(names))
    colors = ["#2563eb", "#0d9488", "#94a3b8", "#ef4444"][: len(names)]
    bars = ax.bar(x, pcts, yerr=[err_lo, err_hi], capsize=4, color=colors, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Head Protection Rate (%)")
    ax.set_title("A. Suite B-Hard HP (95% Wilson CI, All Faults Injected)")
    ax.grid(axis="y", alpha=0.25)
    for b, p in zip(bars, pcts):
        ax.text(b.get_x() + b.get_width() / 2, min(max(p + 12, 26), 108), f"{p:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Mean HIC-15 vs reference bands (700 conservative / 1000 limit)
    ax = axes[0, 1]
    hics = [sb[n]["mean_hic15"] for n in names]
    bars = ax.bar(x, hics, color=colors, width=0.58)
    ax.axhline(700.0, color="#d97706", linestyle="--", linewidth=1.2, label="HIC-15 = 700 (conservative)")
    ax.axhline(1000.0, color="#dc2626", linestyle=":", linewidth=1.2, label="HIC-15 = 1000 (ref limit)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Mean HIC-15 (physics substep)")
    ax.set_title(f"B. Head Injury Criterion HIC-15 (Wilcoxon p={report.get('wilcoxon_hic15_qdd_vs_baseline_p', 1.0):.4g})")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, hics):
        ax.text(b.get_x() + b.get_width() / 2, v + max(hics + [50]) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    # Panel C: Stage 4 Dual-Gate AND Specificity Matrix
    ax = axes[1, 0]
    s4 = report.get("stage4_specificity", {})
    if "upright_clear_accepted" in s4:
        cats = ["Blackout\nRefused", "Matte Wall\nRefused", "Textured\nClose Ref.", "Upright\nClear Acc.", "Prone STO\nAccepted", "RL Stand-Up\nRecovered"]
        keys = ["blackout_refused", "matte_wall_refused", "textured_close_refused", "upright_clear_accepted", "clear_free_space_accepted", "cleared_recovered_rl_standup"]
        c_colors = ["#dc2626", "#dc2626", "#d97706", "#16a34a", "#0d9488", "#2563eb"]
    else:
        cats = ["Blackout\nRefused", "Matte Wall\nRefused", "Textured\nClose Ref.", "Clear\nAccepted", "RL Stand-Up\nRecovered"]
        keys = ["blackout_refused", "matte_wall_refused", "textured_close_refused", "clear_free_space_accepted", "cleared_recovered_rl_standup"]
        c_colors = ["#dc2626", "#dc2626", "#d97706", "#16a34a", "#2563eb"]
    cp = [s4.get(k, {}).get("pct", 0.0) for k in keys]
    cx = np.arange(len(cats))
    cb = ax.bar(cx, cp, color=c_colors, width=0.58)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate (%)")
    ax.set_title("C. Dual-Gate AND Interlock Specificity & RL Recovery")
    ax.grid(axis="y", alpha=0.25)
    for b, k, p in zip(cb, keys, cp):
        kk = s4.get(k, {}).get("k", 0)
        nn = s4.get(k, {}).get("n", 0)
        ax.text(b.get_x() + b.get_width() / 2, min(p + 3, 108), f"{kk}/{nn}\n({p:.0f}%)", ha="center", va="bottom", fontsize=7.5)

    # Panel D: Closed-Loop RL Stand-Up Training Curve (pelvis_z climb) or Resumed Per-Episode Summary
    ax = axes[1, 1]
    ppo_meta = report.get("standup_ppo", {})
    hist = ppo_meta.get("history", [])
    if hist:
        st = [h["env_steps"] / 1000.0 for h in hist]
        mz = [h["mean_max_pelvis_z_m"] for h in hist]
        ax.plot(st, mz, color="#2563eb", linewidth=2.0, marker="o", markersize=3, label="Mean max pelvis_z")
        ax.axhline(0.72, color="#16a34a", linestyle="--", linewidth=1.2, label="Stand target (0.72 m)")
        ax.set_xlabel("Env Steps (k)")
        ax.set_ylabel("Pelvis Height (m)")
        ax.legend(loc="lower right", fontsize=8)
    else:
        clr_rows = report.get("stage4_specificity", {}).get("details", {}).get("clear_free_space", [])
        n_steps = int(ppo_meta.get("total_env_steps", 0))
        resumed = bool(ppo_meta.get("resumed_ckpt", False))
        if clr_rows:
            sx = np.arange(len(clr_rows))
            start_zs = [float(r.get("start_pelvis_z_m", 0.0)) for r in clr_rows]
            max_zs = [float(r.get("max_pelvis_z_m", 0.0)) for r in clr_rows]
            ax.bar(sx - 0.18, start_zs, width=0.36, color="#94a3b8", label="Post-STO start_z")
            ax.bar(sx + 0.18, max_zs, width=0.36, color="#2563eb", label="RL max_z (0 if vetoed)")
            ax.axhline(0.72, color="#16a34a", linestyle="--", linewidth=1.2, label="Stand target (0.72 m)")
            ax.set_xticks(sx)
            ax.set_xticklabels([str(r.get("seed", i))[-2:] for i, r in enumerate(clr_rows)], fontsize=7.5)
            ax.set_xlabel(f"Seed suffix (resumed={resumed}, {n_steps/1e6:.3f}M steps)")
            ax.set_ylabel("Pelvis Height (m)")
            ax.set_ylim(0, max(0.88, max(start_zs + max_zs + [0.72]) * 1.15))
            ax.legend(loc="upper right", fontsize=7.5)
        else:
            ax.text(0.5, 0.5, f"Resumed={resumed} ({n_steps/1e6:.3f}M steps)\n(no curve logged)", ha="center", va="center")
    ax.set_title("D. Closed-Loop RL Stand-Up PPO (DR: μ∈[0.35,1.0])", fontsize=10.5)
    ax.grid(alpha=0.25)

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
    render_preview_13b(rep, args.out)
    print(f"WROTE {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
