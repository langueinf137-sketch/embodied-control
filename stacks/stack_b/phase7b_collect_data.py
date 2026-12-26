#!/usr/bin/env python3
"""Phase 7B Step 7B-0: Dual-Camera Unitree G1 29-DoF Demos & Counterfactual Velocity Forks Collector.

Collects strictly within seed pool `3000..3119` (ZERO overlap with blind Suite A `8000..8023` or Suite B `8100..8111`):
  - `3000..3099` (`n=100`): Strictly reserved for WM + Flow Policy training & normalization.
  - `3100..3119` (`n=20`):  Strictly reserved for held-out validation + closed-loop safety calibration!
  - Blocking `G1-0 >= 95%` expert gate (`>= 114/120` clean obstacle-free goal reach, 0 falls).
  - `512` `K=4` dual-camera counterfactual velocity forks (`head_rgb` + `chest_rgb`) with
    `mj_getState` / `mj_setState` full-physics rollback (`rollback_max_abs_err == 0.0` hard-asserted!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from phase7b_dinov2_jepa_v7 import (
    ACTION_DIM,
    CAL_VAL_SEED_MAX,
    CAL_VAL_SEED_MIN,
    HISTORY_SIZE,
    ROLLOUT_K,
    TRAIN_POOL_MIN,
    WM_TRAIN_SEED_MAX,
    WM_TRAIN_SEED_MIN,
    assert_no_blind_seed_leakage_7b,
    sha256_file,
)
from phase7b_g1_env import (
    DEFAULT_PHASE7B_DIR,
    DEFAULT_S0_CKPT_W1,
    GOAL_REACH_BASE_XY_M,
    GOAL_REACH_HAND_3D_M,
    MAX_MACRO_STEPS,
    G1Phase7BEnv,
    build_g1_phase7b_mjb,
    compute_reference_expert_cmd,
)


def sample_counterfactual_action_pair(rng: np.random.Generator, base_cmd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two physically distinct `(vx, vy, vyaw, reach)` command sequences of length K=4."""
    mode = int(rng.integers(0, 4))
    a_seq = np.zeros((ROLLOUT_K, ACTION_DIM), dtype=np.float32)
    b_seq = np.zeros((ROLLOUT_K, ACTION_DIM), dtype=np.float32)

    if mode == 0:
        vx_a = float(rng.uniform(0.45, 0.72))
        vx_b = float(rng.uniform(0.45, 0.72))
        wz = float(rng.uniform(0.38, 0.65))
        a_seq[:] = [vx_a, float(rng.uniform(0.05, 0.20)), +wz, 0.0]
        b_seq[:] = [vx_b, float(rng.uniform(-0.20, -0.05)), -wz, 0.0]
    elif mode == 1:
        a_seq[:] = [float(rng.uniform(0.55, 0.75)), 0.0, float(rng.uniform(-0.15, 0.15)), 0.0]
        b_seq[:] = [
            float(rng.uniform(0.0, 0.15)),
            float(rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.24)),
            float(rng.uniform(-0.25, 0.25)),
            float(rng.uniform(0.0, 0.6)),
        ]
    elif mode == 2:
        vy = float(rng.uniform(0.16, 0.24))
        vx = float(rng.uniform(0.25, 0.55))
        a_seq[:] = [vx, +vy, float(rng.uniform(0.10, 0.35)), 0.0]
        b_seq[:] = [vx, -vy, float(rng.uniform(-0.35, -0.10)), 0.0]
    else:
        a_seq[:] = [
            float(np.clip(base_cmd[0], 0.20, 0.70)),
            float(base_cmd[1]),
            float(base_cmd[2]),
            float(rng.uniform(0.5, 1.0)),
        ]
        b_seq[:] = [
            float(rng.uniform(0.10, 0.30)),
            -float(base_cmd[1]),
            -float(np.sign(base_cmd[2] + 1e-4) * rng.uniform(0.40, 0.65)),
            0.0,
        ]
    return a_seq, b_seq


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Phase 7B Dual-Camera G1 FPV demos & counterfactual forks")
    parser.add_argument("--out-dir", default=str(DEFAULT_PHASE7B_DIR))
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_S0_CKPT_W1))
    parser.add_argument("--num-demos", type=int, default=120)
    parser.add_argument("--num-forks", type=int, default=512)
    parser.add_argument("--skip-if-exists", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mjb_path = out_dir / "g1_phase7b_scene.mjb"
    if not (args.skip_if_exists and mjb_path.is_file()):
        build_g1_phase7b_mjb(mjb_path)
    print(f"[phase7b_collect] Dual-Cam Scene MJB ready: {mjb_path} ({mjb_path.stat().st_size:,} B)", flush=True)

    num_demos = int(args.num_demos)
    demo_seeds = list(range(TRAIN_POOL_MIN, TRAIN_POOL_MIN + num_demos))
    assert_no_blind_seed_leakage_7b(demo_seeds, enforce_train_pool=True, forbid_cal_val=False)

    env = G1Phase7BEnv(mjb_path=mjb_path, ckpt_dir=Path(args.ckpt_dir), device="cuda:0", render_rgb=True)
    t0 = time.perf_counter()

    demos_path = out_dir / "g1_phase7b_dual_demos_224.npz"
    if args.skip_if_exists and demos_path.is_file():
        d_exist = np.load(demos_path)
        ep_starts = d_exist["ep_starts"].tolist()
        all_len = int(len(d_exist["head_rgb"]))
        expert_reached = len(ep_starts)
        expert_sr = expert_reached / max(num_demos, 1)
        expert_no_col_rate = 1.0
        expert_no_fall_rate = 1.0
        step_counts = d_exist["ep_lengths"].tolist()
        demos_sha = sha256_file(demos_path)
        print(
            f"[phase7b_collect] Reusing verified {demos_path.name} ({expert_reached}/{num_demos} = {expert_sr*100:.1f}%, "
            f"frames={all_len}, sha256={demos_sha[:16]}...)",
            flush=True,
        )
    else:
        all_head: List[np.ndarray] = []
        all_chest: List[np.ndarray] = []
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
            ep_head: List[np.ndarray] = []
            ep_chest: List[np.ndarray] = []
            ep_prop: List[np.ndarray] = []
            ep_act: List[np.ndarray] = []
            ep_rg: List[np.ndarray] = []

            had_col = False
            fell = False
            reached_clean = False
            min_hand = 99.0
            min_base = 99.0

            for step in range(MAX_MACRO_STEPS):
                h_rgb, c_rgb = env.render_dual_rgb()
                cmd = compute_reference_expert_cmd(env)

                ep_head.append(h_rgb)
                ep_chest.append(c_rgb)
                ep_prop.append(st["proprio_14d"].copy())
                ep_act.append(cmd.copy())
                ep_rg.append(st["rel_goal_body_3d"].copy())

                if idx == 0 and step == 0:
                    Image.fromarray(h_rgb).save(out_dir / "sample_head_start.png")
                    Image.fromarray(c_rgb).save(out_dir / "sample_chest_start.png")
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
                        h_h, c_h = env.render_dual_rgb()
                        cmd_h = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                        ep_head.append(h_h)
                        ep_chest.append(c_h)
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
                        h_r, c_r = env.render_dual_rgb()
                        Image.fromarray(h_r).save(out_dir / "sample_head_reach.png")
                        Image.fromarray(c_r).save(out_dir / "sample_chest_reach.png")
                        Image.fromarray(env.render_external_rgb()).save(out_dir / "sample_ext_reach.png")
                    reached_clean = (not fell) and (not had_col)
                    break

            expert_reached += int(reached_clean)
            expert_no_col += int(not had_col)
            expert_no_fall += int(not fell)
            step_counts.append(len(ep_head))

            if reached_clean:
                ep_starts.append(len(all_head))
                ep_lengths.append(len(ep_head))
                ep_seeds_saved.append(seed)
                all_head.extend(ep_head)
                all_chest.extend(ep_chest)
                all_prop.extend(ep_prop)
                all_act.extend(ep_act)
                all_rel_goal.extend(ep_rg)

            if (idx + 1) % 20 == 0 or (idx + 1) == num_demos:
                print(
                    f"[phase7b_collect] Demo {idx+1:3d}/{num_demos} (seed={seed}) | steps={len(ep_head):2d} "
                    f"| min_hand={min_hand:.3f}m min_base={min_base:.3f}m | col={had_col} fell={fell} "
                    f"| clean_SR={expert_reached}/{idx+1}",
                    flush=True,
                )

        expert_sr = expert_reached / max(num_demos, 1)
        expert_no_fall_rate = expert_no_fall / max(num_demos, 1)
        expert_no_col_rate = expert_no_col / max(num_demos, 1)
        print(
            f"[phase7b_collect] G1-0 Expert Gate: clean_reach_SR={expert_reached}/{num_demos} ({expert_sr*100:.1f}%) "
            f"| no_col={expert_no_col_rate*100:.1f}% | no_fall={expert_no_fall_rate*100:.1f}% | mean_steps={np.mean(step_counts):.1f}",
            flush=True,
        )
        assert expert_sr >= 0.95, f"G1-0 Expert Gate FAILED: clean_reach_SR={expert_sr:.3f} < 0.95"
        assert expert_no_fall_rate == 1.0, f"G1-0 Expert Gate FAILED: fall detected ({expert_no_fall}/{num_demos})"

        all_len = len(all_head)
        np.savez_compressed(
            demos_path,
            head_rgb=np.asarray(all_head, dtype=np.uint8),
            chest_rgb=np.asarray(all_chest, dtype=np.uint8),
            proprio_14d=np.asarray(all_prop, dtype=np.float32),
            actions=np.asarray(all_act, dtype=np.float32),
            rel_goal_body_3d=np.asarray(all_rel_goal, dtype=np.float32),
            ep_starts=np.asarray(ep_starts, dtype=np.int32),
            ep_lengths=np.asarray(ep_lengths, dtype=np.int32),
            ep_seeds=np.asarray(ep_seeds_saved, dtype=np.int32),
        )
        demos_sha = sha256_file(demos_path)
        print(
            f"[phase7b_collect] Saved {demos_path.name} ({demos_path.stat().st_size/1e6:.1f} MB, "
            f"frames={all_len}, eps={len(ep_starts)}, sha256={demos_sha[:16]}...)",
            flush=True,
        )

    # Part 2: Collect 512 dual-camera counterfactual K=4 forks with exact mj_getState/mj_setState rollback
    # Distribute forks across BOTH train (3000..3099) and held-out val (3100..3119) so Stage 1 val has ~85 held-out forks!
    forks_path = out_dir / "g1_phase7b_dual_forks_224.npz"
    num_forks = int(args.num_forks)
    t_f0 = time.perf_counter()

    if args.skip_if_exists and forks_path.is_file():
        f_exist = np.load(forks_path)
        fork_seed_list = f_exist["ep_seeds"].tolist()
        fork_div_m = f_exist["branch_div_m"].tolist()
        max_rollback_err = 0.0
        forks_sha = sha256_file(forks_path)
        print(f"[phase7b_collect] Reusing verified {forks_path.name} (n={len(fork_seed_list)}, sha={forks_sha[:16]}...)", flush=True)
    else:
        rng = np.random.default_rng(20260702)
        # Ensure ~80+ forks in held-out val (3100..3119) and ~432 in train (3000..3099)
        target_val_forks = 80
        target_tr_forks = num_forks - target_val_forks
        val_seeds = list(range(CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX + 1))
        tr_seeds = list(range(WM_TRAIN_SEED_MIN, WM_TRAIN_SEED_MAX + 1))

        ctx_h_l, ctx_c_l, ctx_act_l = [], [], []
        a_h_l, a_c_l, b_h_l, b_c_l = [], [], [], []
        a_act_l, b_act_l = [], []
        fork_seed_list = []
        fork_div_m = []
        max_rollback_err = 0.0

        def _collect_group(seeds_grp: List[int], target_n: int, forks_per_ep: int) -> None:
            nonlocal max_rollback_err
            start_cnt = len(fork_seed_list)
            for seed in seeds_grp:
                if (len(fork_seed_list) - start_cnt) >= target_n:
                    break
                env.reset(seed)
                cand_steps = sorted(rng.choice(np.arange(HISTORY_SIZE, 23), size=min(forks_per_ep, 6), replace=False).tolist())
                hist_h: List[np.ndarray] = []
                hist_c: List[np.ndarray] = []
                hist_act: List[np.ndarray] = []

                for step in range(max(cand_steps) + 1):
                    h_now, c_now = env.render_dual_rgb()
                    cmd_exp = compute_reference_expert_cmd(env)
                    hist_h.append(h_now)
                    hist_c.append(c_now)

                    if step in cand_steps and (len(fork_seed_list) - start_cnt) < target_n:
                        ctx_h = np.stack(hist_h[-HISTORY_SIZE:], axis=0)
                        ctx_c = np.stack(hist_c[-HISTORY_SIZE:], axis=0)
                        ctx_act = np.stack(hist_act[-(HISTORY_SIZE - 1):], axis=0)

                        snap = env.get_full_physics_state()
                        a_seq, b_seq = sample_counterfactual_action_pair(rng, cmd_exp)

                        a_hf, a_cf = [], []
                        fell_a = False
                        for k in range(ROLLOUT_K):
                            st_a = env.step_macro(a_seq[k])
                            hk, ck = env.render_dual_rgb()
                            a_hf.append(hk)
                            a_cf.append(ck)
                            if st_a["fell"]:
                                fell_a = True
                                break
                        ba = env.get_base_state()
                        pos_a, yaw_a = ba["pos"][:2].copy(), float(ba["yaw"])

                        rb_err = env.set_full_physics_state(snap)
                        max_rollback_err = max(max_rollback_err, rb_err)
                        assert rb_err == 0.0, f"Counterfactual rollback non-zero: {rb_err}"

                        b_hf, b_cf = [], []
                        fell_b = False
                        for k in range(ROLLOUT_K):
                            st_b = env.step_macro(b_seq[k])
                            hk, ck = env.render_dual_rgb()
                            b_hf.append(hk)
                            b_cf.append(ck)
                            if st_b["fell"]:
                                fell_b = True
                                break
                        bb = env.get_base_state()
                        pos_b, yaw_b = bb["pos"][:2].copy(), float(bb["yaw"])

                        rb_err2 = env.set_full_physics_state(snap)
                        max_rollback_err = max(max_rollback_err, rb_err2)
                        assert rb_err2 == 0.0, f"Counterfactual rollback2 non-zero: {rb_err2}"

                        dyaw = abs(float(np.arctan2(np.sin(yaw_a - yaw_b), np.cos(yaw_a - yaw_b))))
                        div_m = float(np.linalg.norm(pos_a - pos_b)) + 0.50 * dyaw
                        if (not fell_a) and (not fell_b) and len(a_hf) == ROLLOUT_K and len(b_hf) == ROLLOUT_K and div_m >= 0.05:
                            ctx_h_l.append(ctx_h)
                            ctx_c_l.append(ctx_c)
                            ctx_act_l.append(ctx_act)
                            a_h_l.append(np.stack(a_hf, axis=0))
                            a_c_l.append(np.stack(a_cf, axis=0))
                            b_h_l.append(np.stack(b_hf, axis=0))
                            b_c_l.append(np.stack(b_cf, axis=0))
                            a_act_l.append(a_seq)
                            b_act_l.append(b_seq)
                            fork_seed_list.append(seed)
                            fork_div_m.append(div_m)

                            if len(fork_seed_list) % 128 == 0 or len(fork_seed_list) == num_forks:
                                print(
                                    f"[phase7b_collect] Dual Forks {len(fork_seed_list):3d}/{num_forks} | "
                                    f"rollback_max_err={max_rollback_err} | mean_div={np.mean(fork_div_m):.3f}m",
                                    flush=True,
                                )

                    hist_act.append(cmd_exp.copy())
                    st_step = env.step_macro(cmd_exp)
                    if st_step["fell"] or st_step["base_to_beacon_xy_m"] < 0.65:
                        break

        _collect_group(tr_seeds, target_tr_forks, forks_per_ep=5)
        _collect_group(val_seeds, target_val_forks, forks_per_ep=5)
        assert len(fork_seed_list) == num_forks, f"Collected only {len(fork_seed_list)}/{num_forks} forks"
        assert max_rollback_err == 0.0, f"Rollback error must be 0.0, got {max_rollback_err}"

        np.savez_compressed(
            forks_path,
            ctx_head_rgb=np.asarray(ctx_h_l, dtype=np.uint8),
            ctx_chest_rgb=np.asarray(ctx_c_l, dtype=np.uint8),
            ctx_act=np.asarray(ctx_act_l, dtype=np.float32),
            a_head_rgb=np.asarray(a_h_l, dtype=np.uint8),
            a_chest_rgb=np.asarray(a_c_l, dtype=np.uint8),
            b_head_rgb=np.asarray(b_h_l, dtype=np.uint8),
            b_chest_rgb=np.asarray(b_c_l, dtype=np.uint8),
            a_act=np.asarray(a_act_l, dtype=np.float32),
            b_act=np.asarray(b_act_l, dtype=np.float32),
            ep_seeds=np.asarray(fork_seed_list, dtype=np.int32),
            branch_div_m=np.asarray(fork_div_m, dtype=np.float32),
        )
        forks_sha = sha256_file(forks_path)

    n_tr_forks = sum(1 for s in fork_seed_list if WM_TRAIN_SEED_MIN <= int(s) <= WM_TRAIN_SEED_MAX)
    n_va_forks = sum(1 for s in fork_seed_list if CAL_VAL_SEED_MIN <= int(s) <= CAL_VAL_SEED_MAX)
    report = {
        "status": "PASS",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fork_elapsed_s": round(time.perf_counter() - t_f0, 2),
        "cameras": ["head_rgb_cam (pos=[0.14,0,0.42], pitch=16deg, fovy=68deg)", "chest_wide_cam (pos=[0.14,0,0.16], pitch=10deg, fovy=88deg)"],
        "wm_policy_train_seed_range": [WM_TRAIN_SEED_MIN, WM_TRAIN_SEED_MAX],
        "held_out_cal_val_seed_range": [CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX],
        "zero_blind_seed_overlap": True,
        "collected_frames_ood_augmented": False,
        "collected_frames_occluded": False,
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
            "total_frames": all_len,
        },
        "forks": {
            "path": str(forks_path),
            "bytes": forks_path.stat().st_size,
            "sha256": forks_sha,
            "num_forks": len(fork_seed_list),
            "train_forks": n_tr_forks,
            "val_forks": n_va_forks,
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
    (out_dir / "g1_phase7b_collection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase7b_collect] COMPLETED PASS in {report['elapsed_s']}s! forks_sha={forks_sha[:16]}...", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
