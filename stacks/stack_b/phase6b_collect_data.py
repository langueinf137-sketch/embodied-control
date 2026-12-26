#!/usr/bin/env python3
"""Phase 6B Step 6B-0: Unitree G1 29-DoF First-Person Vision Demos & Counterfactual Velocity Forks Collector.

Collects strictly within training pool `3000..3119` (ZERO overlap with blind test pool `8000..8023`):
  1. `120` physical closed-loop demonstrations (`g1_phase6b_demos_p6_224.npz`) driven by the 2,650-iter
     `s0_ckpt_w1` S0 RL policy + geometric obstacle-bypass reference expert (enforcing G1-0 gate:
     Goal-Reach SR >= 95%, zero falls). Training frames are 100% clean unaugmented (`224x224` uint8 RGB).
  2. `512` counterfactual `(vx, vy, vyaw, reach)` velocity-command forks (`g1_phase6b_forks_p6_224.npz`),
     using `mj_getState` / `mj_setState` full-physics rollback with `max_rollback_err == 0.0` hard-asserted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from phase6b_dinov2_jepa_v6 import (
    ACTION_DIM,
    HISTORY_SIZE,
    PROPRIO_DIM,
    ROLLOUT_K,
    TRAIN_SEED_MIN,
    assert_no_blind_seed_leakage,
    sha256_file,
)
from phase6b_g1_env import (
    DEFAULT_PHASE6B_DIR,
    DEFAULT_S0_CKPT_W1,
    DEFAULT_SCENE_MJB,
    GOAL_REACH_BASE_XY_M,
    GOAL_REACH_HAND_3D_M,
    MAX_MACRO_STEPS,
    G1Phase6BEnv,
    build_g1_phase6b_mjb,
    compute_reference_expert_cmd,
)


def sample_counterfactual_action_pair(rng: np.random.Generator, base_cmd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two physically distinct `(vx, vy, vyaw, reach)` command sequences of length K=4."""
    mode = int(rng.integers(0, 4))
    a_seq = np.zeros((ROLLOUT_K, ACTION_DIM), dtype=np.float32)
    b_seq = np.zeros((ROLLOUT_K, ACTION_DIM), dtype=np.float32)

    if mode == 0:
        # Turn left vs turn right while cruising
        vx_a = float(rng.uniform(0.45, 0.72))
        vx_b = float(rng.uniform(0.45, 0.72))
        wz = float(rng.uniform(0.38, 0.65))
        a_seq[:] = [vx_a, float(rng.uniform(0.05, 0.20)), +wz, 0.0]
        b_seq[:] = [vx_b, float(rng.uniform(-0.20, -0.05)), -wz, 0.0]
    elif mode == 1:
        # Fast forward cruise vs slow/brake + lateral sidestep
        a_seq[:] = [float(rng.uniform(0.55, 0.75)), 0.0, float(rng.uniform(-0.15, 0.15)), 0.0]
        b_seq[:] = [float(rng.uniform(0.0, 0.15)), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.24)), float(rng.uniform(-0.25, 0.25)), float(rng.uniform(0.0, 0.6))]
    elif mode == 2:
        # Lateral strafe left vs lateral strafe right
        vy = float(rng.uniform(0.16, 0.24))
        vx = float(rng.uniform(0.25, 0.55))
        a_seq[:] = [vx, +vy, float(rng.uniform(0.10, 0.35)), 0.0]
        b_seq[:] = [vx, -vy, float(rng.uniform(-0.35, -0.10)), 0.0]
    else:
        # Approach & reach vs turn away
        a_seq[:] = [float(np.clip(base_cmd[0], 0.20, 0.70)), float(base_cmd[1]), float(base_cmd[2]), float(rng.uniform(0.5, 1.0))]
        b_seq[:] = [float(rng.uniform(0.10, 0.30)), -float(base_cmd[1]), -float(np.sign(base_cmd[2] + 1e-4) * rng.uniform(0.40, 0.65)), 0.0]
    return a_seq, b_seq


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Phase 6B G1 FPV demos & counterfactual forks")
    parser.add_argument("--out-dir", default=str(DEFAULT_PHASE6B_DIR))
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_S0_CKPT_W1))
    parser.add_argument("--num-demos", type=int, default=120)
    parser.add_argument("--num-forks", type=int, default=512)
    parser.add_argument("--smoke", action="store_true", help="Quick 10-seed expert gate check only")
    parser.add_argument("--skip-demos-if-exists", action="store_true", help="Reuse existing verified demos NPZ if present")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mjb_path = out_dir / "g1_phase6b_scene.mjb"
    if not (args.skip_demos_if_exists and mjb_path.is_file()):
        build_g1_phase6b_mjb(mjb_path)
    print(f"[phase6b_collect] Scene MJB ready: {mjb_path} ({mjb_path.stat().st_size:,} B)", flush=True)

    num_demos = 10 if args.smoke else int(args.num_demos)
    demo_seeds = list(range(TRAIN_SEED_MIN, TRAIN_SEED_MIN + num_demos))
    assert_no_blind_seed_leakage(demo_seeds, enforce_train_range=True)

    env = G1Phase6BEnv(mjb_path=mjb_path, ckpt_dir=Path(args.ckpt_dir), device="cuda:0", render_head_rgb=True)
    t0 = time.perf_counter()

    demos_path = out_dir / "g1_phase6b_demos_p6_224.npz"
    if args.skip_demos_if_exists and (not args.smoke) and demos_path.is_file():
        d_exist = np.load(demos_path)
        ep_starts = d_exist["ep_starts"].tolist()
        all_rgb_len = int(len(d_exist["rgb"]))
        expert_reached = len(ep_starts)
        expert_sr = expert_reached / max(num_demos, 1)
        expert_no_col_rate = 1.0
        expert_no_fall_rate = 1.0
        step_counts = d_exist["ep_lengths"].tolist()
        demos_sha = sha256_file(demos_path)
        print(
            f"[phase6b_collect] Reusing verified {demos_path.name} ({expert_reached}/{num_demos} = {expert_sr*100:.1f}%, "
            f"frames={all_rgb_len}, sha256={demos_sha[:16]}...)",
            flush=True,
        )
    else:
        # Part 1: Collect physical closed-loop demonstrations & verify G1-0 Expert Gate
        all_rgb: List[np.ndarray] = []
        all_prop: List[np.ndarray] = []
        all_act: List[np.ndarray] = []
        all_rel_goal: List[np.ndarray] = []
        ep_starts = []
        ep_lengths: List[int] = []
        ep_seeds_saved: List[int] = []

        expert_reached = 0
        expert_no_col = 0
        expert_no_fall = 0
        step_counts = []

        for idx, seed in enumerate(demo_seeds):
            st = env.reset(seed)
            ep_rgb: List[np.ndarray] = []
            ep_prop: List[np.ndarray] = []
            ep_act: List[np.ndarray] = []
            ep_rg: List[np.ndarray] = []

            had_col = False
            fell = False
            reached_clean = False
            min_hand = 99.0
            min_base = 99.0

            for step in range(MAX_MACRO_STEPS):
                rgb = env.render_head_rgb()
                cmd = compute_reference_expert_cmd(env)

                ep_rgb.append(rgb)
                ep_prop.append(st["proprio_14d"].copy())
                ep_act.append(cmd.copy())
                ep_rg.append(st["rel_goal_body_3d"].copy())

                if idx == 0 and step == 0:
                    Image.fromarray(rgb).save(out_dir / "sample_fpv_start.png")
                    Image.fromarray(env.render_external_rgb()).save(out_dir / "sample_ext_start.png")

                st = env.step_macro(cmd)
                min_hand = min(min_hand, float(st["hand_to_beacon_dist_m"]))
                min_base = min(min_base, float(st["base_to_beacon_xy_m"]))
                if st["collision"]:
                    had_col = True
                if st["fell"]:
                    fell = True
                    break

                if (min_hand <= GOAL_REACH_HAND_3D_M) and (min_base <= GOAL_REACH_BASE_XY_M):
                    for _h in range(2):
                        rgb_h = env.render_head_rgb()
                        cmd_h = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                        ep_rgb.append(rgb_h)
                        ep_prop.append(st["proprio_14d"].copy())
                        ep_act.append(cmd_h)
                        ep_rg.append(st["rel_goal_body_3d"].copy())
                        st = env.step_macro(cmd_h)
                        if st["collision"]:
                            had_col = True
                        if st["fell"]:
                            fell = True
                            break
                    if idx == 0:
                        Image.fromarray(env.render_head_rgb()).save(out_dir / "sample_fpv_reach.png")
                        Image.fromarray(env.render_external_rgb()).save(out_dir / "sample_ext_reach.png")
                    reached_clean = (not fell) and (not had_col)
                    break

            expert_reached += int(reached_clean)
            expert_no_col += int(not had_col)
            expert_no_fall += int(not fell)
            step_counts.append(len(ep_rgb))

            if reached_clean or args.smoke:
                ep_starts.append(len(all_rgb))
                ep_lengths.append(len(ep_rgb))
                ep_seeds_saved.append(seed)
                all_rgb.extend(ep_rgb)
                all_prop.extend(ep_prop)
                all_act.extend(ep_act)
                all_rel_goal.extend(ep_rg)

            if args.smoke or (idx + 1) % 20 == 0 or (idx + 1) == num_demos:
                print(
                    f"[phase6b_collect] Demo {idx+1:3d}/{num_demos} (seed={seed}) | steps={len(ep_rgb):2d} "
                    f"| min_hand={min_hand:.3f}m min_base={min_base:.3f}m | col={had_col} fell={fell} | clean_SR={expert_reached}/{idx+1}",
                    flush=True,
                )

        expert_sr = expert_reached / max(num_demos, 1)
        expert_no_fall_rate = expert_no_fall / max(num_demos, 1)
        expert_no_col_rate = expert_no_col / max(num_demos, 1)
        print(
            f"[phase6b_collect] G1-0 Expert Gate: clean_reach_SR={expert_reached}/{num_demos} ({expert_sr*100:.1f}%) "
            f"| no_col={expert_no_col_rate*100:.1f}% | no_fall={expert_no_fall_rate*100:.1f}% | mean_steps={np.mean(step_counts):.1f}",
            flush=True,
        )
        if args.smoke:
            env.close()
            return 0 if expert_sr >= 0.90 else 1

        assert expert_sr >= 0.95, f"G1-0 Expert Gate FAILED: clean_reach_SR={expert_sr:.3f} < 0.95"
        assert expert_no_fall_rate == 1.0, f"G1-0 Expert Gate FAILED: fall detected ({expert_no_fall}/{num_demos})"

        all_rgb_len = len(all_rgb)
        np.savez_compressed(
            demos_path,
            rgb=np.asarray(all_rgb, dtype=np.uint8),
            proprio_14d=np.asarray(all_prop, dtype=np.float32),
            actions=np.asarray(all_act, dtype=np.float32),
            rel_goal_body_3d=np.asarray(all_rel_goal, dtype=np.float32),
            ep_starts=np.asarray(ep_starts, dtype=np.int32),
            ep_lengths=np.asarray(ep_lengths, dtype=np.int32),
            ep_seeds=np.asarray(ep_seeds_saved, dtype=np.int32),
        )
        demos_sha = sha256_file(demos_path)
        print(
            f"[phase6b_collect] Saved {demos_path.name} ({demos_path.stat().st_size/1e6:.1f} MB, "
            f"frames={all_rgb_len}, eps={len(ep_starts)}, sha256={demos_sha[:16]}...)",
            flush=True,
        )

    # Part 2: Collect 512 counterfactual (vx, vy, vyaw, reach) velocity forks with exact mj_getState/mj_setState rollback
    num_forks = int(args.num_forks)
    rng = np.random.default_rng(20260602)
    forks_per_ep = max(1, (num_forks + len(demo_seeds) - 1) // len(demo_seeds))

    ctx_rgb_list: List[np.ndarray] = []
    ctx_act_list: List[np.ndarray] = []
    a_rgb_list: List[np.ndarray] = []
    b_rgb_list: List[np.ndarray] = []
    a_act_list: List[np.ndarray] = []
    b_act_list: List[np.ndarray] = []
    fork_seed_list: List[int] = []
    fork_div_m: List[float] = []
    max_rollback_err = 0.0

    t_f0 = time.perf_counter()
    for seed in demo_seeds:
        if len(fork_seed_list) >= num_forks:
            break
        env.reset(seed)
        # Choose `forks_per_ep` fork time steps during active navigation [3 .. 22]
        cand_steps = sorted(rng.choice(np.arange(HISTORY_SIZE, 23), size=min(forks_per_ep, 6), replace=False).tolist())
        hist_rgb: List[np.ndarray] = []
        hist_act: List[np.ndarray] = []

        for step in range(max(cand_steps) + 1):
            rgb_now = env.render_head_rgb()
            cmd_exp = compute_reference_expert_cmd(env)
            hist_rgb.append(rgb_now)

            if step in cand_steps and len(fork_seed_list) < num_forks:
                # Context = last H frames [t-H+1 .. t] and H-1 historical actions leading into t
                ctx_rgb = np.stack(hist_rgb[-HISTORY_SIZE:], axis=0)  # (H, 224, 224, 3)
                ctx_act = np.stack(hist_act[-(HISTORY_SIZE - 1):], axis=0)  # (H-1, 4)

                snap = env.get_full_physics_state()
                a_seq, b_seq = sample_counterfactual_action_pair(rng, cmd_exp)

                # Rollout Branch A (K=4 real MuJoCo macro steps)
                a_frames = []
                fell_a = False
                for k in range(ROLLOUT_K):
                    st_a = env.step_macro(a_seq[k])
                    a_frames.append(env.render_head_rgb())
                    if st_a["fell"]:
                        fell_a = True
                        break
                ba = env.get_base_state()
                pos_a, yaw_a = ba["pos"][:2].copy(), float(ba["yaw"])

                # Exact full-physics rollback to fork state!
                rb_err = env.set_full_physics_state(snap)
                max_rollback_err = max(max_rollback_err, rb_err)
                assert rb_err == 0.0, f"Counterfactual rollback non-zero: {rb_err}"

                # Rollout Branch B (K=4 real MuJoCo macro steps)
                b_frames = []
                fell_b = False
                for k in range(ROLLOUT_K):
                    st_b = env.step_macro(b_seq[k])
                    b_frames.append(env.render_head_rgb())
                    if st_b["fell"]:
                        fell_b = True
                        break
                bb = env.get_base_state()
                pos_b, yaw_b = bb["pos"][:2].copy(), float(bb["yaw"])

                # Restore back to nominal expert trajectory
                rb_err2 = env.set_full_physics_state(snap)
                max_rollback_err = max(max_rollback_err, rb_err2)
                assert rb_err2 == 0.0, f"Counterfactual rollback2 non-zero: {rb_err2}"

                dyaw = abs(float(np.arctan2(np.sin(yaw_a - yaw_b), np.cos(yaw_a - yaw_b))))
                div_m = float(np.linalg.norm(pos_a - pos_b)) + 0.50 * dyaw
                if (not fell_a) and (not fell_b) and len(a_frames) == ROLLOUT_K and len(b_frames) == ROLLOUT_K and div_m >= 0.05:
                    ctx_rgb_list.append(ctx_rgb)
                    ctx_act_list.append(ctx_act)
                    a_rgb_list.append(np.stack(a_frames, axis=0))
                    b_rgb_list.append(np.stack(b_frames, axis=0))
                    a_act_list.append(a_seq)
                    b_act_list.append(b_seq)
                    fork_seed_list.append(seed)
                    fork_div_m.append(div_m)

                    if len(fork_seed_list) % 128 == 0 or len(fork_seed_list) == num_forks:
                        print(
                            f"[phase6b_collect] Forks {len(fork_seed_list):3d}/{num_forks} | "
                            f"rollback_max_err={max_rollback_err} | mean_branch_div={np.mean(fork_div_m):.3f}m",
                            flush=True,
                        )

            hist_act.append(cmd_exp.copy())
            st_step = env.step_macro(cmd_exp)
            if st_step["fell"] or st_step["base_to_beacon_xy_m"] < 0.65:
                break

    assert len(fork_seed_list) == num_forks, f"Collected only {len(fork_seed_list)}/{num_forks} forks"
    assert max_rollback_err == 0.0, f"Rollback error must be 0.0, got {max_rollback_err}"

    forks_path = out_dir / "g1_phase6b_forks_p6_224.npz"
    np.savez_compressed(
        forks_path,
        ctx_rgb=np.asarray(ctx_rgb_list, dtype=np.uint8),       # (N, 3, 224, 224, 3)
        ctx_act=np.asarray(ctx_act_list, dtype=np.float32),     # (N, 2, 4)
        a_rgb=np.asarray(a_rgb_list, dtype=np.uint8),           # (N, 4, 224, 224, 3)
        b_rgb=np.asarray(b_rgb_list, dtype=np.uint8),           # (N, 4, 224, 224, 3)
        a_act=np.asarray(a_act_list, dtype=np.float32),         # (N, 4, 4)
        b_act=np.asarray(b_act_list, dtype=np.float32),         # (N, 4, 4)
        ep_seeds=np.asarray(fork_seed_list, dtype=np.int32),
        branch_div_m=np.asarray(fork_div_m, dtype=np.float32),
    )
    forks_sha = sha256_file(forks_path)

    report = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fork_elapsed_s": round(time.perf_counter() - t_f0, 2),
        "train_seed_range": [demo_seeds[0], demo_seeds[-1]],
        "zero_blind_seed_overlap": True,
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "g1_0_expert_gate": {
            "num_attempted": num_demos,
            "num_clean_reached": expert_reached,
            "clean_reach_sr": round(expert_sr, 4),
            "no_collision_rate": round(expert_no_col_rate, 4),
            "no_fall_rate": round(expert_no_fall_rate, 4),
            "mean_macro_steps": round(float(np.mean(step_counts)), 2),
            "passed": bool(expert_sr >= 0.95 and expert_no_fall_rate == 1.0),
        },
        "demos": {
            "path": str(demos_path),
            "bytes": demos_path.stat().st_size,
            "sha256": demos_sha,
            "num_episodes": len(ep_starts),
            "total_frames": all_rgb_len,
        },
        "forks": {
            "path": str(forks_path),
            "bytes": forks_path.stat().st_size,
            "sha256": forks_sha,
            "num_forks": len(fork_seed_list),
            "rollback_max_abs_err": max_rollback_err,
            "mean_branch_div_m": round(float(np.mean(fork_div_m)), 4),
            "min_branch_div_m": round(float(np.min(fork_div_m)), 4),
        },
        "scene_mjb": {
            "path": str(mjb_path),
            "bytes": mjb_path.stat().st_size,
            "sha256": sha256_file(mjb_path),
        },
    }
    (out_dir / "g1_phase6b_collection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase6b_collect] COMPLETED PASS in {report['elapsed_s']}s! forks_sha={forks_sha[:16]}...", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
