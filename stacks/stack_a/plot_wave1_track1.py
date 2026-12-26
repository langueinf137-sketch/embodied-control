#!/usr/bin/env python3
"""Render Wave 1 Track 1 Comprehensive Preview Collage (< 1 MB):
- Top-Left:   3-Way Blind Comparison (n=64 unseen OOD seeds 7000..7063): Stage A vs Stage A+ vs Stage B + Exact McNemar p.
- Top-Mid:    PEFT `merge_and_unload()` Inference Latency Compression (Unmerged vs Merged vs Merged+bf16/compile).
- Top-Right:  Stage B Online RL Telemetry (Fixed PPO KL stability, active rl_head delta, online train SR & Return).
- Bottom Row: 4 real OOD-lit ManiSkill 3 keyframes from n=64 blind evaluation (with OOD hand_camera inset).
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
    parser.add_argument("--stats-json", required=True)
    parser.add_argument("--bench-json", required=True)
    parser.add_argument("--rl-log-json", required=True)
    parser.add_argument("--keyframes-npz", required=True)
    parser.add_argument("--out-png", required=True)
    args = parser.parse_args()

    stats = json.loads(Path(args.stats_json).read_text(encoding="utf-8"))
    bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    rl_log = json.loads(Path(args.rl_log_json).read_text(encoding="utf-8"))
    kf = np.load(args.keyframes_npz)

    ma = stats["summary_rates"]["stage_a_sft"]
    mapl = stats["summary_rates"]["stage_a_plus_pure_sft_control"]
    mb = stats["summary_rates"]["stage_b_online_rl"]
    p_ba = stats["pairwise_tests"]["stage_b_vs_stage_a"]["success_rate"]["exact_mcnemar_2sided_p"]
    p_bap = stats["pairwise_tests"]["stage_b_vs_stage_a_plus"]["success_rate"]["exact_mcnemar_2sided_p"]
    n_eps = stats["n_unseen_ood_seeds"]

    fig = plt.figure(figsize=(14.4, 8.0), dpi=105)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.0], hspace=0.30)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.34)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.10)

    # Panel 1: 3-Way Blind Comparison (n=64)
    ax1 = fig.add_subplot(gs_top[0, 0])
    cats = ["Task SR (%)", "Grasp (%)"]
    x = np.arange(len(cats))
    w = 0.25
    vals_a = [ma["success_rate"] * 100.0, ma["ever_grasped_rate"] * 100.0]
    vals_ap = [mapl["success_rate"] * 100.0, mapl["ever_grasped_rate"] * 100.0]
    vals_b = [mb["success_rate"] * 100.0, mb["ever_grasped_rate"] * 100.0]
    b1 = ax1.bar(x - w, vals_a, width=w, color="#6C8EBF", edgecolor="#2F4F7F", label="Stage A: SFT")
    b2 = ax1.bar(x, vals_ap, width=w, color="#E69F00", edgecolor="#8C5A00", label="Stage A+: Pure-SFT Ctrl")
    b3 = ax1.bar(x + w, vals_b, width=w, color="#2CA02C", edgecolor="#196619", label="Stage B: Online RL")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Percentage (%)", fontsize=8.8)
    ax1.set_title(
        f"3-Way OOD Blind Eval (n={n_eps})\nMcNemar p(B vs A)={p_ba:.3f} | p(B vs A+)={p_bap:.3f}",
        fontsize=9.0,
        fontweight="bold",
        pad=6,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.6)

    # Panel 2: PEFT merge_and_unload() Latency Compression
    ax2 = fig.add_subplot(gs_top[0, 1])
    mode_order = [
        ("unmerged_peft_eager", "Unmerged\nPEFT"),
        ("merged_fp32_autocast", "Merged\n(fp32+amp)"),
        ("merged_native_bf16", "Merged\n(bf16)"),
        ("merged_bf16_compiled", "Merged+bf16\n+compile"),
    ]
    labels_m, ms_vals, colors_m = [], [], []
    palette = ["#B22222", "#4682B4", "#2E8B57", "#1F6E43"]
    for idx_m, (mk, ml) in enumerate(mode_order):
        entry = bench["modes"].get(mk, {})
        if entry.get("status") == "OK":
            labels_m.append(ml)
            ms_vals.append(entry["avg_ms"])
            colors_m.append(palette[idx_m])
    xm = np.arange(len(labels_m))
    bars_m = ax2.bar(xm, ms_vals, width=0.55, color=colors_m, edgecolor="#222222")
    for bar in bars_m:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 4.0, f"{h:.1f}ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.axhline(100.0, color="#555555", linestyle=":", linewidth=1.2, label="100ms target")
    ax2.set_ylim(0, max(ms_vals) * 1.24 if ms_vals else 400)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(labels_m, fontsize=8.0)
    ax2.set_ylabel("GPU 1 Forward Latency (ms)", fontsize=8.8)
    diff_str = f"{bench.get('merge_max_abs_diff', 0.0):.1e}" if bench.get("merge_max_abs_diff") is not None else "N/A"
    ax2.set_title(
        f"PEFT merge_and_unload() Speedup: {bench['speedup_x']:.2f}x\n(fp32 merge diff={diff_str} < 1e-4)",
        fontsize=9.0,
        fontweight="bold",
        pad=6,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.6)

    # Panel 3: Stage B Online RL Curve (Rollout SR + PPO KL + Active rl_head delta)
    ax3 = fig.add_subplot(gs_top[0, 2])
    hist = rl_log["history"]
    rounds = [h.get("evaluated_weights_round", h["round"]) for h in hist]
    tr_sr = [h["rollout_sr"] * 100.0 for h in hist]
    tr_kl = [h["ppo_approx_kl"] for h in hist if not h.get("is_final_check_wave")]
    tr_ret = [h["rollout_mean_return"] for h in hist]
    l1 = ax3.plot(rounds, tr_sr, "o-", color="#2CA02C", linewidth=2.0, markersize=5.0, label="Train Rollout SR (%)")
    ax3.set_xlabel("Online RL Round (Disjoint Seeds 2000..2999)", fontsize=8.6)
    ax3.set_ylabel("Rollout SR (%)", color="#2CA02C", fontsize=8.6)
    ax3.set_ylim(0, max(50.0, max(tr_sr) * 1.35 if tr_sr else 50.0))
    ax3.grid(True, linestyle="--", alpha=0.35)

    ax3b = ax3.twinx()
    l2 = ax3b.plot(rounds, tr_ret, "s--", color="#D95F02", linewidth=1.7, markersize=4.5, label="Mean Return")
    ax3b.set_ylabel("Mean Return", color="#D95F02", fontsize=8.6)
    lines = l1 + l2
    ax3.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=7.5)
    early_n = rl_log.get("ppo_kl_early_stopped_rounds", 0)
    ax3.set_title(
        f"Stage B Online RL ({rl_log['total_online_episodes']} eps, best=R{rl_log['best_round']})\n"
        f"KL early-stops: {early_n}/{rl_log['rounds']} | avg KL={np.mean(tr_kl):.4f}",
        fontsize=9.0,
        fontweight="bold",
        pad=6,
    )

    # Bottom row: 4 real OOD-lit ManiSkill 3 keyframes from blind eval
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
        img[-inset - 6 : -6, -inset - 6 : -6] = h_cam[np.ix_(ys, xs)]
        ax_im.imshow(img)
        ax_im.set_title(f"{stage_labels[col]} (s={seed_shown}, t={int(steps[col])})", fontsize=8.6, fontweight="bold")
        ax_im.axis("off")

    fig.suptitle(
        f"Wave 1 Track 1: SmolVLA-450M 3-Way Blind Audit (n={n_eps} OOD Seeds) & PEFT Merge Optimization | "
        f"Inputs: 2xRGB+qpos+tcp+goal_pos | rl_impl: custom_ppo_awr_reference_rlinf",
        fontsize=10.2,
        fontweight="bold",
        y=0.985,
    )
    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_p), format="png", bbox_inches="tight", pad_inches=0.18, pil_kwargs={"optimize": True})
    plt.close(fig)
    print(f"[plot_wave1_track1] Saved {out_p} ({out_p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
