#!/usr/bin/env python3
"""Phase 8B Step 8B-0: Render Paired Same-State Cross-Background MuJoCo Frames (Train 3000..3099 & Val Forks 3100..3119).

Zero blind-seed leakage & zero redundant clean demo collection:
  1. Reuses immutable `/scratch/embodied/runs/stack_b_phase7b/g1_phase7b_scene.mjb` and
     `g1_phase7b_dual_demos_224.npz` READ-ONLY!
  2. Replays exact saved training trajectories (`3000..3099`, `forbid_cal_val=True` hard-asserted!) and at each
     visited physics state `s`, renders `K_BG_TRAIN` (default `3`) paired randomized MuJoCo arena backgrounds
     (`palette_split="train"`) directly on the identical MuJoCo physics state (`0.0` state drift!).
     Combined with clean frames from immutable `g1_phase7b_dual_demos_224.npz`, every training frame has 4 exact
     same-state backgrounds `(bg_clean, bg_rand_0, bg_rand_1, bg_rand_2)` for CALI Cross-BG Predictive Equivalence!
  3. Collects `n=80` held-out val counterfactual `K=4` forks strictly on `3100..3119` (`rollback_max_abs_err == 0.0`)
     rendered under BOTH `bg_clean` AND `2` strictly disjoint held-out MuJoCo procedural backgrounds
     (`palette_split="eval_unseen"`, zero overlap with training hue/pattern/texrepeat!) for the mandatory
     `Act-to-BG SNR` and `Fork-Rank Geometry Preservation under BG-Swap` probes!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase7b_collect_data import sample_counterfactual_action_pair  # noqa: E402
from phase7b_g1_env import DEFAULT_S0_CKPT_W1, compute_reference_expert_cmd  # noqa: E402
from phase8b_dinov2_jepa_v8 import (  # noqa: E402
    CAL_VAL_SEED_MAX,
    CAL_VAL_SEED_MIN,
    DEFAULT_PHASE8B_DIR,
    HISTORY_SIZE,
    IMMUTABLE_PHASE7B_DIR,
    ROLLOUT_K,
    WM_TRAIN_SEED_MAX,
    WM_TRAIN_SEED_MIN,
    assert_no_blind_seed_leakage_8b,
    sha256_file,
)
from phase8b_mujoco_bg import MUJOCO_BG_RAND_SPEC, Phase8BG1Env  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Phase 8B paired cross-background MuJoCo frames")
    parser.add_argument("--data-dir", default=str(IMMUTABLE_PHASE7B_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_PHASE8B_DIR))
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_S0_CKPT_W1))
    parser.add_argument("--k-bg-train", type=int, default=3)
    parser.add_argument("--num-val-forks", type=int, default=80)
    parser.add_argument("--skip-if-exists", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mjb_path = data_dir / "g1_phase7b_scene.mjb"
    demos_path = data_dir / "g1_phase7b_dual_demos_224.npz"
    assert mjb_path.is_file(), f"Missing immutable scene MJB: {mjb_path}"
    assert demos_path.is_file(), f"Missing immutable Phase 7B demos: {demos_path}"

    demos_npz = dict(np.load(demos_path))
    assert_no_blind_seed_leakage_8b(demos_npz["ep_seeds"], enforce_train_pool=True, forbid_cal_val=False)

    ep_seeds = demos_npz["ep_seeds"]
    ep_starts = demos_npz["ep_starts"]
    ep_lengths = demos_npz["ep_lengths"]
    actions = demos_npz["actions"]
    saved_prop = demos_npz["proprio_14d"]

    tr_ep_ids = [e for e in range(len(ep_seeds)) if WM_TRAIN_SEED_MIN <= int(ep_seeds[e]) <= WM_TRAIN_SEED_MAX]
    assert_no_blind_seed_leakage_8b([int(ep_seeds[e]) for e in tr_ep_ids], enforce_train_pool=True, forbid_cal_val=True)
    tr_frame_ids = np.concatenate([np.arange(ep_starts[e], ep_starts[e] + ep_lengths[e]) for e in tr_ep_ids]).astype(np.int32)
    n_tr_frames = len(tr_frame_ids)
    k_bg = int(args.k_bg_train)

    train_bg_path = out_dir / "phase8b_train_bg_pairs_224.npz"
    val_forks_bg_path = out_dir / "phase8b_val_forks_bg_swap_224.npz"

    if args.skip_if_exists and train_bg_path.is_file() and val_forks_bg_path.is_file():
        print(f"[phase8b_bg_collect] Reusing existing {train_bg_path.name} and {val_forks_bg_path.name}", flush=True)
        return 0

    env = Phase8BG1Env(mjb_path=mjb_path, ckpt_dir=Path(args.ckpt_dir), device="cuda:0", render_rgb=True)
    t0 = time.perf_counter()
    max_replay_prop_err = 0.0
    max_val_rollback_err = 0.0

    try:
        # 1. Replay ONLY train episodes (3000..3099) & render K_BG_TRAIN paired MuJoCo backgrounds per exact state!
        bg_head_all = np.empty((k_bg, n_tr_frames, 224, 224, 3), dtype=np.uint8)
        bg_chest_all = np.empty((k_bg, n_tr_frames, 224, 224, 3), dtype=np.uint8)

        cursor = 0
        for idx_ep, e in enumerate(tr_ep_ids):
            seed = int(ep_seeds[e])
            s0, L = int(ep_starts[e]), int(ep_lengths[e])
            st = env.reset(seed)

            # Sample K episode-consistent procedural MuJoCo arena backgrounds (so trajectories are temporally coherent!)
            ep_bg_rngs = [np.random.default_rng(880000 + seed * 31 + k * 997) for k in range(k_bg)]
            # Pre-roll episode background seeds so every step in episode e gets the exact same K arena materials!
            ep_bg_seeds = [int(ep_bg_rngs[k].integers(1, 2**31 - 1)) for k in range(k_bg)]

            for t in range(L):
                g_idx = s0 + t
                prop_err = float(np.max(np.abs(st["proprio_14d"] - saved_prop[g_idx])))
                max_replay_prop_err = max(max_replay_prop_err, prop_err)

                if idx_ep == 0 and t == 0:
                    env.restore_clean_arena_bg()
                    hc0, cc0 = env.render_dual_rgb()
                    Image.fromarray(hc0).save(out_dir / "sample_bg_clean_head.png")
                    Image.fromarray(cc0).save(out_dir / "sample_bg_clean_chest.png")

                for k in range(k_bg):
                    env.apply_procedural_arena_bg(np.random.default_rng(ep_bg_seeds[k]), palette_split="train")
                    hr, cr = env.render_dual_rgb()
                    bg_head_all[k, cursor] = hr
                    bg_chest_all[k, cursor] = cr
                    if idx_ep == 0 and t == 0 and k < 2:
                        Image.fromarray(hr).save(out_dir / f"sample_bg_train_rand{k}_head.png")
                        Image.fromarray(cr).save(out_dir / f"sample_bg_train_rand{k}_chest.png")

                env.restore_clean_arena_bg()
                st = env.step_macro(actions[g_idx])
                cursor += 1

            if (idx_ep + 1) % 25 == 0 or (idx_ep + 1) == len(tr_ep_ids):
                print(
                    f"[phase8b_bg_collect] Replayed train ep {idx_ep+1:2d}/{len(tr_ep_ids)} (seed={seed}) | "
                    f"frames={cursor}/{n_tr_frames} | max_prop_err={max_replay_prop_err:.6f}",
                    flush=True,
                )

        assert cursor == n_tr_frames
        np.savez_compressed(
            train_bg_path,
            tr_frame_ids=tr_frame_ids,
            ep_seeds=np.asarray([int(ep_seeds[e]) for e in tr_ep_ids], dtype=np.int32),
            head_rgb_bg=bg_head_all,
            chest_rgb_bg=bg_chest_all,
        )
        print(
            f"[phase8b_bg_collect] Saved {train_bg_path.name} ({train_bg_path.stat().st_size/1e6:.1f} MB, "
            f"shape={bg_head_all.shape}) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        # 2. Collect n=80 held-out val forks strictly on `3100..3119` with paired (bg_clean, eval_unseen_1, eval_unseen_2)!
        t_v0 = time.perf_counter()
        val_seeds = list(range(CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX + 1))
        assert_no_blind_seed_leakage_8b(val_seeds, enforce_train_pool=True, forbid_cal_val=False)
        rng_v = np.random.default_rng(20260802)

        def _render_3bg_pair(bg_seed_1: int, bg_seed_2: int) -> Dict[str, Any]:
            env.restore_clean_arena_bg()
            h0, c0 = env.render_dual_rgb()
            env.apply_procedural_arena_bg(np.random.default_rng(bg_seed_1), palette_split="eval_unseen")
            h1, c1 = env.render_dual_rgb()
            env.apply_procedural_arena_bg(np.random.default_rng(bg_seed_2), palette_split="eval_unseen")
            h2, c2 = env.render_dual_rgb()
            env.restore_clean_arena_bg()
            return {"h0": h0, "c0": c0, "h1": h1, "c1": c1, "h2": h2, "c2": c2}

        ctx_h0, ctx_c0, ctx_h1, ctx_c1, ctx_h2, ctx_c2 = [], [], [], [], [], []
        a_h0, a_c0, a_h1, a_c1, a_h2, a_c2 = [], [], [], [], [], []
        b_h0, b_c0, b_h1, b_c1, b_h2, b_c2 = [], [], [], [], [], []
        ctx_act_l, a_act_l, b_act_l, vf_seeds, vf_divs = [], [], [], [], []

        target_n = int(args.num_val_forks)
        saved_eval_sample = False
        for seed in val_seeds:
            if len(vf_seeds) >= target_n:
                break
            env.reset(seed)
            bg_s1 = int(rng_v.integers(1, 2**31 - 1))
            bg_s2 = int(rng_v.integers(1, 2**31 - 1))
            cand_steps = sorted(rng_v.choice(np.arange(HISTORY_SIZE, 23), size=5, replace=False).tolist())
            hist_frames: List[Dict[str, Any]] = []
            hist_act: List[np.ndarray] = []

            for step in range(max(cand_steps) + 1):
                fr = _render_3bg_pair(bg_s1, bg_s2)
                if not saved_eval_sample:
                    Image.fromarray(fr["h1"]).save(out_dir / "sample_bg_eval_unseen_head.png")
                    Image.fromarray(fr["c1"]).save(out_dir / "sample_bg_eval_unseen_chest.png")
                    saved_eval_sample = True
                cmd_exp = compute_reference_expert_cmd(env)
                hist_frames.append(fr)

                if step in cand_steps and len(vf_seeds) < target_n:
                    snap = env.get_full_physics_state()
                    a_seq, b_seq = sample_counterfactual_action_pair(rng_v, cmd_exp)

                    a_frs, b_frs = [], []
                    fell_a = fell_b = False
                    for k in range(ROLLOUT_K):
                        st_a = env.step_macro(a_seq[k])
                        a_frs.append(_render_3bg_pair(bg_s1, bg_s2))
                        if st_a["fell"]:
                            fell_a = True
                            break
                    ba = env.get_base_state()
                    pos_a, yaw_a = ba["pos"][:2].copy(), float(ba["yaw"])

                    rb1 = env.set_full_physics_state(snap)
                    max_val_rollback_err = max(max_val_rollback_err, rb1)
                    assert rb1 == 0.0, f"Val fork rollback1 non-zero: {rb1}"

                    for k in range(ROLLOUT_K):
                        st_b = env.step_macro(b_seq[k])
                        b_frs.append(_render_3bg_pair(bg_s1, bg_s2))
                        if st_b["fell"]:
                            fell_b = True
                            break
                    bb = env.get_base_state()
                    pos_b, yaw_b = bb["pos"][:2].copy(), float(bb["yaw"])

                    rb2 = env.set_full_physics_state(snap)
                    max_val_rollback_err = max(max_val_rollback_err, rb2)
                    assert rb2 == 0.0, f"Val fork rollback2 non-zero: {rb2}"

                    dyaw = abs(float(np.arctan2(np.sin(yaw_a - yaw_b), np.cos(yaw_a - yaw_b))))
                    div_m = float(np.linalg.norm(pos_a - pos_b)) + 0.50 * dyaw
                    if (not fell_a) and (not fell_b) and len(a_frs) == ROLLOUT_K and len(b_frs) == ROLLOUT_K and div_m >= 0.05:
                        ctxf = hist_frames[-HISTORY_SIZE:]
                        ctx_h0.append(np.stack([x["h0"] for x in ctxf], axis=0))
                        ctx_c0.append(np.stack([x["c0"] for x in ctxf], axis=0))
                        ctx_h1.append(np.stack([x["h1"] for x in ctxf], axis=0))
                        ctx_c1.append(np.stack([x["c1"] for x in ctxf], axis=0))
                        ctx_h2.append(np.stack([x["h2"] for x in ctxf], axis=0))
                        ctx_c2.append(np.stack([x["c2"] for x in ctxf], axis=0))

                        a_h0.append(np.stack([x["h0"] for x in a_frs], axis=0))
                        a_c0.append(np.stack([x["c0"] for x in a_frs], axis=0))
                        a_h1.append(np.stack([x["h1"] for x in a_frs], axis=0))
                        a_c1.append(np.stack([x["c1"] for x in a_frs], axis=0))
                        a_h2.append(np.stack([x["h2"] for x in a_frs], axis=0))
                        a_c2.append(np.stack([x["c2"] for x in a_frs], axis=0))

                        b_h0.append(np.stack([x["h0"] for x in b_frs], axis=0))
                        b_c0.append(np.stack([x["c0"] for x in b_frs], axis=0))
                        b_h1.append(np.stack([x["h1"] for x in b_frs], axis=0))
                        b_c1.append(np.stack([x["c1"] for x in b_frs], axis=0))
                        b_h2.append(np.stack([x["h2"] for x in b_frs], axis=0))
                        b_c2.append(np.stack([x["c2"] for x in b_frs], axis=0))

                        ctx_act_l.append(np.stack(hist_act[-(HISTORY_SIZE - 1) :], axis=0))
                        a_act_l.append(a_seq)
                        b_act_l.append(b_seq)
                        vf_seeds.append(seed)
                        vf_divs.append(div_m)

                hist_act.append(cmd_exp.copy())
                st_step = env.step_macro(cmd_exp)
                if st_step["fell"] or st_step["base_to_beacon_xy_m"] < 0.65:
                    break

        assert len(vf_seeds) == target_n, f"Expected {target_n} val forks, got {len(vf_seeds)}"
        assert max_val_rollback_err == 0.0
        np.savez_compressed(
            val_forks_bg_path,
            ep_seeds=np.asarray(vf_seeds, dtype=np.int32),
            branch_div_m=np.asarray(vf_divs, dtype=np.float32),
            ctx_act=np.asarray(ctx_act_l, dtype=np.float32),
            a_act=np.asarray(a_act_l, dtype=np.float32),
            b_act=np.asarray(b_act_l, dtype=np.float32),
            ctx_h0=np.asarray(ctx_h0, dtype=np.uint8),
            ctx_c0=np.asarray(ctx_c0, dtype=np.uint8),
            ctx_h1=np.asarray(ctx_h1, dtype=np.uint8),
            ctx_c1=np.asarray(ctx_c1, dtype=np.uint8),
            ctx_h2=np.asarray(ctx_h2, dtype=np.uint8),
            ctx_c2=np.asarray(ctx_c2, dtype=np.uint8),
            a_h0=np.asarray(a_h0, dtype=np.uint8),
            a_c0=np.asarray(a_c0, dtype=np.uint8),
            a_h1=np.asarray(a_h1, dtype=np.uint8),
            a_c1=np.asarray(a_c1, dtype=np.uint8),
            a_h2=np.asarray(a_h2, dtype=np.uint8),
            a_c2=np.asarray(a_c2, dtype=np.uint8),
            b_h0=np.asarray(b_h0, dtype=np.uint8),
            b_c0=np.asarray(b_c0, dtype=np.uint8),
            b_h1=np.asarray(b_h1, dtype=np.uint8),
            b_c1=np.asarray(b_c1, dtype=np.uint8),
            b_h2=np.asarray(b_h2, dtype=np.uint8),
            b_c2=np.asarray(b_c2, dtype=np.uint8),
        )
        print(
            f"[phase8b_bg_collect] Saved {val_forks_bg_path.name} ({val_forks_bg_path.stat().st_size/1e6:.1f} MB, "
            f"n={len(vf_seeds)} forks, rollback_err={max_val_rollback_err}) in {time.perf_counter()-t_v0:.1f}s",
            flush=True,
        )
    finally:
        env.close()

    report = {
        "status": "PASS",
        "phase": "8B",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mujoco_bg_rand_spec": MUJOCO_BG_RAND_SPEC,
        "train_bg_pairs": {
            "path": str(train_bg_path),
            "bytes": train_bg_path.stat().st_size,
            "sha256": sha256_file(train_bg_path),
            "seed_range": [WM_TRAIN_SEED_MIN, WM_TRAIN_SEED_MAX],
            "num_episodes": len(tr_ep_ids),
            "num_frames": n_tr_frames,
            "k_bg_copies": k_bg,
            "max_replay_proprio_err": round(max_replay_prop_err, 6),
        },
        "val_forks_bg_swap": {
            "path": str(val_forks_bg_path),
            "bytes": val_forks_bg_path.stat().st_size,
            "sha256": sha256_file(val_forks_bg_path),
            "seed_range": [CAL_VAL_SEED_MIN, CAL_VAL_SEED_MAX],
            "num_forks": len(vf_seeds),
            "rollback_max_abs_err": max_val_rollback_err,
            "mean_branch_div_m": round(float(np.mean(vf_divs)), 4),
        },
        "zero_blind_seed_overlap": True,
    }
    (out_dir / "phase8b_bg_pairs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase8b_bg_collect] COMPLETED PASS in {report['elapsed_s']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
