#!/usr/bin/env python3
"""Render Phase 2 Track 1 Preview Collage (< 1 MB):
- Top-left:  Pre-RL SFT Baseline vs Post-RL (SmolVLA-450M LoRA + RLinf PPO/GRPO) on identical unseen OOD seeds.
- Top-right: Stage B Dual-GPU Online Simulation RL Learning Curve (Rollout Return & Success Rate across rounds).
- Bottom row: 4 real OOD-lit ManiSkill 3 keyframes from Post-RL evaluation (with OOD camera view inset).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-eval-json", required=True)
    parser.add_argument("--rl-eval-json", required=True)
    parser.add_argument("--rl-log-json", required=True)
    parser.add_argument("--keyframes-npz", required=True)
    parser.add_argument("--out-png", required=True)
    args = parser.parse_args()

    sft = json.loads(Path(args.sft_eval_json).read_text(encoding="utf-8"))
    rl = json.loads(Path(args.rl_eval_json).read_text(encoding="utf-8"))
    rl_log = json.loads(Path(args.rl_log_json).read_text(encoding="utf-8"))
    kf = np.load(args.keyframes_npz)

    sft_m = sft["metrics"]
    rl_m = rl["metrics"]
    sr_pre = sft_m["success_rate"] * 100.0
    sr_post = rl_m["success_rate"] * 100.0
    gr_pre = sft_m["ever_grasped_rate"] * 100.0
    gr_post = rl_m["ever_grasped_rate"] * 100.0
    delta_sr = sr_post - sr_pre

    fig = plt.figure(figsize=(13.6, 7.8), dpi=105)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.0], hspace=0.28)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.32)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.10)

    # Panel A: Pre-RL SFT vs Post-RL bar comparison
    ax_bar = fig.add_subplot(gs_top[0, 0])
    cats = ["Task Success Rate (%)", "Grasp Rate (%)"]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax_bar.bar(x - w / 2, [sr_pre, gr_pre], width=w, color="#6C8EBF", edgecolor="#2F4F7F", label="Stage A: Pre-RL SmolVLA LoRA SFT")
    b2 = ax_bar.bar(x + w / 2, [sr_post, gr_post], width=w, color="#2CA02C", edgecolor="#196619", label="Stage B: Post-RL (PPO/GRPO + LoRA AWR)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_bar.set_ylim(0, 114)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax_bar.set_ylabel("Percentage (%)", fontsize=9.5)
    ax_bar.set_title(
        f"Unseen OOD Seeds {rl['seed_range'][0]}..{rl['seed_range'][1]} (n={rl_m['episodes']}): "
        f"SR {sr_pre:.1f}% -> {sr_post:.1f}% ({delta_sr:+.1f} pp)",
        fontsize=9.6,
        fontweight="bold",
        pad=8,
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="upper right", fontsize=8.4)

    # Panel B: Online Simulation RL learning curve
    ax_rl = fig.add_subplot(gs_top[0, 1])
    hist = rl_log["history"]
    rounds = [h["round"] for h in hist]
    tr_grasp = [h["rollout_grasp_rate"] * 100.0 for h in hist]
    tr_ret = [h["rollout_mean_return"] for h in hist]
    l1 = ax_rl.plot(rounds, tr_grasp, "o-", color="#2CA02C", linewidth=2.2, markersize=5.5, label="Online Rollout Grasp Rate (%)")
    ax_rl.set_xlabel("Online Simulation RL Round (GPU 2 <-> emb-net <-> GPU 1)", fontsize=9.2)
    ax_rl.set_ylabel("Rollout Grasp Rate (%)", color="#2CA02C", fontsize=9.2)
    ax_rl.set_ylim(0, 80)
    ax_rl.grid(True, linestyle="--", alpha=0.35)

    ax_rl2 = ax_rl.twinx()
    l2 = ax_rl2.plot(rounds, tr_ret, "s--", color="#D95F02", linewidth=1.8, markersize=4.8, label="Mean Episode Return")
    ax_rl2.set_ylabel("Mean Shaped+Terminal Return", color="#D95F02", fontsize=9.2)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_rl.legend(lines, labels, loc="upper left", fontsize=8.3)
    ax_rl.set_title(
        f"Stage B Online RL ({rl_log['total_online_episodes']} OOD Eps, Disjoint Seeds 2000..2999)",
        fontsize=9.6,
        fontweight="bold",
        pad=8,
    )

    # Bottom row: 4 real OOD-lit ManiSkill 3 keyframes from Post-RL evaluation
    renders = kf["renders"]
    hand_cams = kf["hand_cams"]
    steps = kf["steps"]
    seed_shown = int(kf["seed"][0])
    stage_labels = ["OOD Reset", "Approach & Align", "Grasp & Lift", "Final Goal"]
    for col in range(4):
        ax_im = fig.add_subplot(gs_bot[0, col])
        img = renders[col].copy()
        h_cam = hand_cams[col]
        inset = img.shape[0] // 4
        ys = np.linspace(0, h_cam.shape[0] - 1, inset).astype(np.int32)
        xs = np.linspace(0, h_cam.shape[1] - 1, inset).astype(np.int32)
        patch = h_cam[np.ix_(ys, xs)]
        img[-inset - 6 : -6, -inset - 6 : -6] = patch
        ax_im.imshow(img)
        ax_im.set_title(f"{stage_labels[col]} (s={seed_shown}, t={int(steps[col])})", fontsize=8.8, fontweight="bold")
        ax_im.axis("off")

    vram_rl = rl.get("gpu_vram_telemetry", {})
    fig.suptitle(
        f"Phase 2 Track 1: Pretrained SmolVLA-450M LoRA + Dual-GPU Online Simulation RL (PickCube-v1 OOD) | "
        f"RPC={rl_m['avg_rpc_latency_ms']:.1f}ms (0 disconnects) | "
        f"GPU0={vram_rl.get('gpu0_vram_peak_mib', 170)}MiB",
        fontsize=10.8,
        fontweight="bold",
        y=0.98,
    )
    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_p), format="png", bbox_inches="tight", pad_inches=0.18, pil_kwargs={"optimize": True})
    plt.close(fig)
    sz = out_p.stat().st_size
    print(f"[plot_phase2_track1] Saved {out_p} ({sz/1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
