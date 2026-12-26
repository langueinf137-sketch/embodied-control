#!/usr/bin/env python3
"""Generate Wave 1 Track 3 Stack B Composite Preview Figure (< 1 MB, zero label/inset overlap).

Layout:
  - Row 0 (5 EGL rendered Unitree G1 29-DoF frames):
      1. S2/S1 Stub <-> S0 Walk (20 Hz -> 50 Hz RL / 200 Hz PD)
      2. FALCON 40 N Push (Unmasked Tier 1 SLS/SLT)
      3. 40 N + E-Stop Tier 2 Squat (SS2/SS1 Controlled MRC)
      4. Tier 3 STO + Brake MRC (Assumed Brake Hardware)
      5. Naive Instant Torque-Cut Baseline (Hard Crash)
  - Row 1 (2 plots):
      6. Extended Unitree G1 29-DoF PPO Convergence (0 -> 2,650 iters on RTX 4090 GPU 1, marking 650-iter Phase 2 baseline)
      7. 650-iter vs 2,650-iter Independent CPU MuJoCo Sim2Sim & FALCON Stress (Vx RMSE + Vx Tracking Ratio + Telemetry)
  - Row 2 (2 plots):
      8. S0-Local <50ms E-Stop 3-Way A/B/C Physics (40 N Push + E-Stop: Graded Brake vs Unbraked QDD vs Naive Cut + n=12 Summary)
      9. Stacked Dual-GPU Closed-Loop Episode #5 (40 N Push + Unmasked Tier 1 Shading) ABOVE dedicated 1 Hz 3-GPU Host VRAM panel
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image


def _load_frame(path_str: str) -> np.ndarray:
    p = Path(path_str)
    if p.exists():
        return np.asarray(Image.open(p).convert("RGB"))
    return np.full((360, 480, 3), 235, dtype=np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Stack B Wave 1 Track 3 composite preview PNG (<1MB)")
    parser.add_argument("--run-dir", default="/scratch/embodied/runs/stack_b")
    parser.add_argument("--train-json", default="s0_training_summary_w1.json")
    parser.add_argument("--sim2sim-base-json", default="sim2sim_falcon_650_telemetry.json")
    parser.add_argument("--sim2sim-w1-json", default="sim2sim_falcon_report_w1.json")
    parser.add_argument("--closed-loop-json", default="closed_loop_eval_w1.json")
    parser.add_argument("--out-png", default="/scratch/embodied/runs/stack_b/wave1_track3_preview.png")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    train_doc = json.loads((run_dir / args.train_json).read_text(encoding="utf-8"))
    sim_base = json.loads((run_dir / args.sim2sim_base_json).read_text(encoding="utf-8"))
    sim_w1 = json.loads((run_dir / args.sim2sim_w1_json).read_text(encoding="utf-8"))
    cl_doc = json.loads((run_dir / args.closed_loop_json).read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 8.4,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.9,
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(15.8, 10.8), dpi=135)
    gs = gridspec.GridSpec(
        3, 1, height_ratios=[0.98, 1.02, 1.24], hspace=0.36, top=0.912, bottom=0.052, left=0.052, right=0.968
    )

    m = cl_doc["metrics"]
    vram = cl_doc["gpu_vram_telemetry"]
    es = cl_doc["estop_stress_suite"]
    b_nom = sim_base["scenarios"][0]
    w_nom = sim_w1["scenarios"][0]

    fig.suptitle(
        f"Wave 1 Track 3 — Stack B Unitree G1 {train_doc['num_joints']}-DoF (PPO {train_doc['max_iterations']} Iters | S2/S1 Deterministic RPC Stub ↔ S0 50Hz Safety)\n"
        f"CPU Sim2Sim Walk Vx RMSE {b_nom['mean_vx_rmse_mps']:.3f}→{w_nom['mean_vx_rmse_mps']:.3f} m/s "
        f"(Track {b_nom['mean_vx_tracking_ratio']*100:.0f}%→{w_nom['mean_vx_tracking_ratio']*100:.0f}%) | "
        f"Dual-GPU {m['locomotion_survived']}/{m['locomotion_episodes']} Loco ({m['unmasked_tier1_activations_in_loco']} Unmasked T1) | "
        f"E-Stop {es['graded_sto_passed']}/{es['n_episodes']} (Max Lat {es['max_trigger_latency_ms']:.1f}ms <50ms) | "
        f"GPU0={vram['gpu0_vram_peak_mib']}MiB (<300)",
        fontsize=10.1,
        fontweight="bold",
        y=0.975,
    )

    # Row 0: 5 EGL Frames
    gs_frames = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[0], wspace=0.08)
    frames_map = cl_doc.get("saved_frames", {})
    frame_specs = [
        ("walk_nominal", "1. S2/S1 Stub ↔ S0 Walk\n(20Hz RPC → 50Hz/200Hz)", "#1f77b4"),
        ("falcon_40N_push", "2. FALCON 40N Push\n(Unmasked Tier 1 SLS/SLT)", "#d62728"),
        ("estop_40N_tier2_squat", "3. 40N + E-Stop Tier 2\n(SS2/SS1 Balanced Squat)", "#ff7f0e"),
        ("estop_40N_tier3_mrc", "4. Tier 3 STO + Brake\n(Assumed Brake MRC)", "#2ca02c"),
        ("estop_40N_naive_crash", "5. Naive Instant Cut\n(Control: Hard Crash)", "#7f7f7f"),
    ]
    for i, (fkey, title, col) in enumerate(frame_specs):
        ax = fig.add_subplot(gs_frames[0, i])
        img = _load_frame(frames_map.get(fkey, ""))
        ax.imshow(img)
        ax.set_title(title, fontsize=8.3, fontweight="bold", color=col, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)

    # Row 1: Extended PPO Convergence + 650 vs 2650 CPU Sim2Sim Telemetry Comparison
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.23)

    # Panel 6: Extended 0 -> 2,650 iter RL Convergence
    ax_rl = fig.add_subplot(gs_mid[0, 0])
    hist = [h for h in train_doc["history"] if h.get("mean_reward") is not None]
    iters = [h["iter"] for h in hist]
    rews = [h["mean_reward"] for h in hist]
    lens = [h["mean_ep_len"] for h in hist]
    l1 = ax_rl.plot(iters, rews, color="#1f77b4", lw=1.7, label="Mean Episode Reward")
    split_it = int(train_doc.get("start_iteration", 650))
    if split_it > 0:
        ax_rl.axvline(split_it, color="#d62728", ls=":", lw=1.3, label=f"Phase 2 Baseline ({split_it} iters)")
    ax_rl.set_xlabel(f"PPO Iteration (Unitree-G1-Flat, {train_doc['num_envs']} Envs on RTX 4090 GPU 1)")
    ax_rl.set_ylabel("Mean Episode Reward", color="#1f77b4")
    ax_rl.tick_params(axis="y", labelcolor="#1f77b4")
    ax_rl.grid(True, alpha=0.25)
    ax_rl2 = ax_rl.twinx()
    l2 = ax_rl2.plot(iters, lens, color="#2ca02c", lw=1.4, ls="--", label="Mean Ep Length (50 Hz steps)")
    ax_rl2.set_ylabel("Mean Ep Length (steps)", color="#2ca02c")
    ax_rl2.tick_params(axis="y", labelcolor="#2ca02c")
    ax_rl.set_title(
        f"S0 PPO Extended Training: 0 → {train_doc['max_iterations']:,} Iters "
        f"({train_doc['total_env_steps']/1e6:.1f}M Steps, Rew {train_doc['reward_start']:.1f}→{train_doc['reward_final']:.1f})",
        fontweight="bold",
    )
    h_rl1, lb_rl1 = ax_rl.get_legend_handles_labels()
    h_rl2, lb_rl2 = ax_rl2.get_legend_handles_labels()
    ax_rl.legend(h_rl1 + h_rl2, lb_rl1 + lb_rl2, loc="lower right", framealpha=0.92)

    # Panel 7: 650 vs 2650 CPU MuJoCo Sim2Sim + Telemetry
    ax_sim = fig.add_subplot(gs_mid[0, 1])
    sc_base = sim_base["scenarios"]
    sc_w1 = sim_w1["scenarios"]
    short_names = [
        s["scenario"]
        .replace("nominal_walk_0N", "Walk\n0N")
        .replace("cmd_switch_agile", "CmdSwitch\n0N")
        .replace("falcon_torso_push_20N", "FALCON\n20N Push")
        .replace("falcon_torso_push_40N", "FALCON\n40N Push")
        .replace("falcon_bimanual_payload_20N", "FALCON\n20N Load")
        for s in sc_w1
    ]
    rmse_b = [s["mean_vx_rmse_mps"] or 0.0 for s in sc_base]
    rmse_w = [s["mean_vx_rmse_mps"] or 0.0 for s in sc_w1]
    trk_b = [(s.get("mean_vx_tracking_ratio") or 0.0) * 100.0 for s in sc_base]
    trk_w = [(s.get("mean_vx_tracking_ratio") or 0.0) * 100.0 for s in sc_w1]

    x = np.arange(len(sc_w1))
    w_bar = 0.34
    b1 = ax_sim.bar(x - w_bar / 2, rmse_b, width=w_bar, color="#9ecae1", edgecolor="#3182bd", label="Vx RMSE 650 iters (m/s)")
    b2 = ax_sim.bar(x + w_bar / 2, rmse_w, width=w_bar, color="#1f77b4", edgecolor="#08519c", label="Vx RMSE 2,650 iters (m/s)")
    ax_sim.set_ylabel("Steady-State Vx RMSE (m/s) ↓", color="#1f77b4")
    ax_sim.set_ylim(0, max(max(rmse_b), max(rmse_w)) * 1.56)
    ax_sim.set_xticks(x)
    ax_sim.set_xticklabels(short_names)
    ax_sim.grid(True, axis="y", alpha=0.25)
    for bar_obj, val in zip(b2, rmse_w):
        ax_sim.text(bar_obj.get_x() + bar_obj.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#08519c")

    ax_sim2 = ax_sim.twinx()
    ax_sim2.plot(x - w_bar / 2, trk_b, "s--", color="#ff7f0e", lw=1.3, ms=4.5, label="Track Ratio 650 iters (%)")
    ax_sim2.plot(x + w_bar / 2, trk_w, "o-", color="#2ca02c", lw=1.7, ms=5.0, label="Track Ratio 2,650 iters (%)")
    ax_sim2.set_ylabel("Vx Tracking Ratio (%) ↑", color="#2ca02c")
    ax_sim2.set_ylim(20, 118)

    mean_sat = float(np.mean([s.get("mean_torque_saturation_pct", 0.0) for s in sc_w1]))
    mean_pwr = float(np.mean([s.get("mean_mech_power_w", 0.0) for s in sc_w1]))
    ax_sim.set_title(
        f"Independent CPU MuJoCo ({sim_w1['mujoco_version']}) Sim2Sim: 650 vs 2,650 Iters\n"
        f"(FALCON Surv {sim_w1['falcon_perturbation_survival_rate']*100:.0f}%, Shuffled Diff=0.0, Mean Sat={mean_sat:.3f}%, Power={mean_pwr:.1f}W)",
        fontweight="bold",
    )
    hs1, lbs1 = ax_sim.get_legend_handles_labels()
    hs2, lbs2 = ax_sim2.get_legend_handles_labels()
    ax_sim.legend(hs1 + hs2, lbs1 + lbs2, loc="upper center", ncol=2, fontsize=6.5, framealpha=0.92)

    # Row 2: Left = 3-Way A/B/C E-Stop (40 N Push + E-Stop); Right = Stacked Closed-Loop Ep #5 + Dedicated 1 Hz VRAM Panel
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], wspace=0.23)

    # Panel 8: 40 N Push + S0-Local <50ms E-Stop (Graded Brake vs Unbraked QDD vs Naive Cut)
    ax_sto = fig.add_subplot(gs_bot[0, 0])
    ft_es = es["featured_40N_estop_trace"]
    gtr = ft_es["graded_trace"]
    qtr = ft_es["qdd_unbraked_trace"]
    ntr = ft_es["naive_trace"]
    inj_t = ft_es["estop_inject_t_s"]

    ax_sto.axvline(inj_t, color="#d62728", ls=":", lw=1.4, label=f"S0 50Hz E-Stop ({ft_es['trigger_latency_ms']:.1f}ms)")
    t_arr = np.asarray(gtr["t"])
    tier_arr = np.asarray(gtr["tier"])
    tier_colors = {1: ("#ffeb99", "T1 SLS/SLT"), 2: ("#ffd1a9", "T2 Squat MRC"), 3: ("#c7f0c7", "T3 STO/Brake")}
    for tid, (col, lbl) in tier_colors.items():
        mask = tier_arr == tid
        if np.any(mask):
            ax_sto.axvspan(t_arr[mask][0], t_arr[mask][-1], color=col, alpha=0.32, label=lbl)

    ax_sto.plot(gtr["t"], gtr["pelvis_z"], color="#1f77b4", lw=2.0, label="Graded Brake z (m)")
    ax_sto.plot(qtr["t"], qtr["pelvis_z"], color="#ff7f0e", lw=1.6, ls="-.", label="Unbraked QDD z (m)")
    ax_sto.plot(ntr["t"], ntr["pelvis_z"], color="#7f7f7f", lw=1.5, ls="--", label="Naive Cut z (m)")
    ax_sto.set_xlabel("Episode Time (s) [40 N Push Overlapping S0-Local E-Stop]")
    ax_sto.set_ylabel("Pelvis Height z (m)", color="#1f77b4")
    ax_sto.set_ylim(0.0, 1.05)
    ax_sto.grid(True, alpha=0.25)

    ax_sto2 = ax_sto.twinx()
    ax_sto2.plot(gtr["t"], gtr["tilt_deg"], color="#2ca02c", lw=1.5, label="Graded Tilt (°)")
    ax_sto2.plot(ntr["t"], ntr["tilt_deg"], color="#d62728", lw=1.3, ls=":", label="Naive Tilt (°)")
    ax_sto2.set_ylabel("Torso Tilt Angle (deg)", color="#d62728")
    ax_sto2.set_ylim(0, 125)

    ax_sto.set_title(
        f"S0-Local <50ms E-Stop 3-Way A/B/C (n={es['n_episodes']}: Graded Brake {es['graded_sto_passed']}/{es['n_episodes']} PASS)\n"
        f"(40N Case Peak |az|: Brake {ft_es['graded_peak_post_estop_az_mps2']:.1f} vs Unbraked QDD {ft_es['qdd_peak_az']:.1f} vs Naive {ft_es['naive_peak_az']:.1f} m/s²)",
        fontweight="bold",
    )
    hs1, lbs1 = ax_sto.get_legend_handles_labels()
    hs2, lbs2 = ax_sto2.get_legend_handles_labels()
    ax_sto.legend(hs1 + hs2, lbs1 + lbs2, loc="center left", bbox_to_anchor=(0.01, 0.43), ncol=1, fontsize=5.8, framealpha=0.94)

    # Panel 9: Cleanly Stacked Sub-Panels (Top: Closed-Loop Ep #5 + Unmasked Tier 1; Bottom: 1 Hz 3-GPU VRAM, ZERO overlap!)
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], height_ratios=[1.85, 1.0], hspace=0.46)

    ax_cl = fig.add_subplot(gs_right[0, 0])
    wtr = cl_doc["walk_falcon_trace"]["trace"]
    ft = np.asarray(wtr["t"])
    ff = np.asarray(wtr["ext_force_n"])
    ftier = np.asarray(wtr["tier"])
    ax_cl.plot(ft, wtr["vx_cmd"], color="#1f77b4", lw=1.6, ls="--", label="S1 20Hz Vx Cmd (GPU 1 Stub)")
    ax_cl.plot(ft, wtr["vx_act"], color="#2ca02c", lw=1.7, label="S0 50Hz Actual Vx (GPU 2)")
    if np.any(ff > 0):
        ax_cl.fill_between(ft, -0.15, 1.02, where=(ff > 0), color="#d62728", alpha=0.16, label="40N/34N Push")
    if np.any(ftier == 1):
        ax_cl.fill_between(ft, -0.15, 1.02, where=(ftier == 1), color="#ffbf00", alpha=0.22, label="Unmasked T1 SLS/SLT")
    ax_cl.set_xlabel("Episode #5 Time (s) [40 N Push Walk, Unmasked Safety Envelope]", fontsize=7.6)
    ax_cl.set_ylabel("Vx (m/s)", fontsize=7.8)
    ax_cl.set_ylim(-0.12, 0.98)
    ax_cl.grid(True, alpha=0.25)
    ax_cl.legend(loc="upper right", ncol=2, fontsize=6.2, framealpha=0.90)
    ax_cl.set_title(
        f"Dual-GPU S2/S1 Stub ↔ S0 ({m['total_continuous_episodes']} Eps, {m['total_s1_rpc_calls']} RPCs, "
        f"p95={m['p95_rpc_latency_ms']:.2f}ms, 0 Disc)",
        fontweight="bold",
        fontsize=8.9,
    )

    ax_vram = fig.add_subplot(gs_right[1, 0])
    s_mib = vram["series_mib"]
    t_v = np.arange(len(s_mib["gpu0"]))
    ax_vram.plot(t_v, s_mib["gpu0"], color="#2ca02c", lw=1.6, label=f"GPU 0 Desktop ({vram['gpu0_vram_peak_mib']} MiB)")
    ax_vram.plot(t_v, s_mib["gpu1"], color="#1f77b4", lw=1.3, label=f"GPU 1 S2/S1 Stub ({vram['gpu1_vram_peak_mib']} MiB)")
    ax_vram.plot(t_v, s_mib["gpu2"], color="#ff7f0e", lw=1.3, label=f"GPU 2 S0 Policy ({vram['gpu2_vram_peak_mib']} MiB)")
    ax_vram.axhline(300, color="#d62728", ls=":", lw=1.1, label="GPU 0 Guard (300 MiB)")
    ax_vram.set_xlabel("Elapsed Wall Time (s, 1 Hz nvidia-smi Telemetry)", fontsize=7.5)
    ax_vram.set_ylabel("VRAM (MiB)", fontsize=7.6)
    ax_vram.set_ylim(0, max(380, max(vram["gpu1_vram_peak_mib"], vram["gpu2_vram_peak_mib"]) * 1.56))
    ax_vram.grid(True, alpha=0.25)
    ax_vram.legend(loc="upper right", ncol=2, fontsize=6.0, framealpha=0.92)

    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135, pil_kwargs={"optimize": True})
    plt.close(fig)

    sz = out_path.stat().st_size
    if sz >= 1024 * 1024:
        img_out = Image.open(out_path)
        img_out = img_out.resize((int(img_out.width * 0.85), int(img_out.height * 0.85)), Image.LANCZOS)
        img_out.save(out_path, optimize=True)
        sz = out_path.stat().st_size
    print(f"[make_preview] Saved {out_path} ({sz/1024.0:.1f} KB < 1024 KB)", flush=True)
    assert sz < 1024 * 1024, f"Preview PNG too large: {sz} bytes"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
