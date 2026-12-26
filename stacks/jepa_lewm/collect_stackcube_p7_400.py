#!/usr/bin/env python3
"""Phase 7A-2 Dataset Collector: 400 Procedural Apache-2.0 StackCube-v1 Dual-View Demos.

Strictly enforces:
  - HC-6 commercial-safe procedural task firewall (`verify_stackcube_procedural_apache2`:
    100% procedural primitives, ZERO YCB / CC BY-NC meshes, ZERO `_hidden_objects`).
  - Zero blind-test seed leakage: strictly within training seed pool `3000..3699`,
    hard-asserted disjoint from blind evaluation pool `8000..8047` (and `8000..8999`).
  - Blocking `G1-0 >= 95%` open-loop replay sanity gate on `50` collected demos BEFORE saving.
  - 100% clean unaugmented frames (`training_frames_ood_augmented = False`,
    `training_frames_occluded = False`).
  - Saves ONLY to `/scratch/embodied/datasets/jepa_ms3_stackcube_demos_p7_400_224.h5`
    (never modifies any Phase 1–6 datasets).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

import h5py
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    THIS_DIR,
    Path(__file__).resolve().parents[2] / "stacks" / "jepa_lewm",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from collect_4task_dualview_phase6 import (  # noqa: E402
    DualViewTabletopEnvWrapper,
    verify_stackcube_procedural_apache2,
)
from phase4_eval_contract import (  # noqa: E402
    ACTION_REPEAT,
    BLIND_EVAL_SEEDS,
    CONTROL_MODE,
    IMG_SIZE,
    ROBOT_UID,
    assert_no_blind_seed_leakage,
    sha256_file,
)

STACKCUBE_P7_SEED_MIN = 3000
STACKCUBE_P7_SEED_MAX = 3699
STACKCUBE_P7_G10_MIN_SR = 0.95


def assert_no_blind_seed_leakage_p7(
    train_seeds: Iterable[int],
    min_seed: int = STACKCUBE_P7_SEED_MIN,
    max_seed: int = STACKCUBE_P7_SEED_MAX,
) -> None:
    """Hard-assert zero overlap with blind pool 8000..8047 (and 8000..8999) + train range [3000, 3699]."""
    s_set = {int(s) for s in train_seeds}
    assert_no_blind_seed_leakage(s_set, enforce_train_range=False)
    blind_band = [s for s in s_set if 8000 <= s <= 8999]
    assert not blind_band, f"CRITICAL DATA LEAKAGE: seeds in reserved blind band 8000..8999: {sorted(blind_band)[:10]}"
    out_of_range = [s for s in s_set if not (min_seed <= s <= max_seed)]
    assert not out_of_range, f"Training seeds outside [{min_seed}, {max_seed}]: {sorted(out_of_range)[:10]}"


def verify_g10_replay_gate(hits: int, total: int, min_sr: float = STACKCUBE_P7_G10_MIN_SR) -> float:
    assert total > 0, "G1-0 check total must be positive"
    sr = float(hits) / float(total)
    assert sr >= min_sr, f"BLOCKING G1-0 GATE FAILED on StackCube-v1: {hits}/{total} ({sr*100:.1f}%) < {min_sr*100:.1f}%!"
    return sr


def collect_stackcube_400_demos(
    demos_h5: Path,
    num_demos: int = 400,
    g10_check_n: int = 50,
    seed_start: int = STACKCUBE_P7_SEED_MIN,
    seed_max: int = STACKCUBE_P7_SEED_MAX,
    skip_if_exists: bool = False,
) -> Dict[str, Any]:
    hc6_audit = verify_stackcube_procedural_apache2()
    if skip_if_exists and demos_h5.is_file():
        with h5py.File(demos_h5, "r") as fd:
            ep_seeds = fd["ep_seeds"][:].astype(np.int64)
            assert_no_blind_seed_leakage_p7(ep_seeds, min_seed=seed_start, max_seed=seed_max)
            assert "base_pixels" in fd and "hand_pixels" in fd
            n_ep = int(len(fd["ep_starts"]))
            assert n_ep == num_demos, f"Existing {demos_h5} has {n_ep} demos != requested {num_demos}"
            return {
                "task_id": "StackCube-v1",
                "reused_existing": True,
                "hc6_stackcube_audit": hc6_audit,
                "num_demos": n_ep,
                "total_frames": int(len(fd["actions"])),
                "mean_ep_len": round(float(np.mean(fd["ep_lengths"][:])), 2),
                "seed_range": [int(ep_seeds.min()), int(ep_seeds.max())],
                "zero_blind_leakage": True,
                "demos_h5": str(demos_h5),
                "demos_sha256": sha256_file(demos_h5),
            }

    t0 = time.perf_counter()
    wrapper = DualViewTabletopEnvWrapper("StackCube-v1", img_size=IMG_SIZE, max_episode_steps=260)
    try:
        all_base: List[np.ndarray] = []
        all_hand: List[np.ndarray] = []
        all_qpos: List[np.ndarray] = []
        all_tcp: List[np.ndarray] = []
        all_prop: List[np.ndarray] = []
        all_phys: List[np.ndarray] = []
        all_act: List[np.ndarray] = []
        all_grasp: List[int] = []
        all_stage: List[int] = []
        ep_starts: List[int] = []
        ep_lengths: List[int] = []
        ep_seeds: List[int] = []

        attempts = 0
        seed = int(seed_start)
        while len(ep_starts) < num_demos:
            assert seed <= seed_max, (
                f"[StackCube-v1] Exceeded training seed pool {seed_start}..{seed_max} "
                f"(collected {len(ep_starts)}/{num_demos})!"
            )
            ok, recs = wrapper.rollout_expert_episode(seed=seed)
            attempts += 1
            if ok and len(recs) >= 8:
                ep_starts.append(len(all_act))
                ep_lengths.append(len(recs))
                ep_seeds.append(seed)
                for r in recs:
                    all_base.append(r["base_rgb"])
                    all_hand.append(r["hand_rgb"])
                    all_qpos.append(r["qpos"])
                    all_tcp.append(r["tcp_pose"])
                    all_prop.append(r["proprio_16d"])
                    all_phys.append(r["phys_9d"])
                    all_act.append(r["action"])
                    all_grasp.append(r["is_grasped"])
                    all_stage.append(r["stage_id"])
                if len(ep_starts) % 100 == 0:
                    print(
                        f"[collect_sc_p7] Collected {len(ep_starts)}/{num_demos} demos "
                        f"(attempts={attempts}, frames={len(all_act)}, last_seed={seed}, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            seed += 1

        assert_no_blind_seed_leakage_p7(ep_seeds, min_seed=seed_start, max_seed=seed_max)
        assert not set(ep_seeds).intersection(BLIND_EVAL_SEEDS)

        # Blocking G1-0 Open-Loop Replay Gate across 50 evenly spaced demos spanning the full 400-demo pool
        check_indices = np.linspace(0, len(ep_starts) - 1, num=min(g10_check_n, len(ep_starts)), dtype=int).tolist()
        g10_hits = 0
        for i in check_indices:
            s0, L, es = ep_starts[i], ep_lengths[i], ep_seeds[i]
            st = wrapper.reset(seed=es)
            ok_r = False
            for k in range(L):
                st = wrapper.step_action(all_act[s0 + k], repeat=ACTION_REPEAT)
                if st["is_success"]:
                    ok_r = True
                    break
            g10_hits += int(ok_r)

        g10_sr = verify_g10_replay_gate(g10_hits, len(check_indices), min_sr=STACKCUBE_P7_G10_MIN_SR)
        print(
            f"[collect_sc_p7] Demos={len(ep_starts)}/{attempts} ({len(ep_starts)/attempts*100:.2f}%) "
            f"frames={len(all_act)} | G1-0 open-loop replay={g10_hits}/{len(check_indices)} ({g10_sr*100:.1f}%)",
            flush=True,
        )

        demos_h5.parent.mkdir(parents=True, exist_ok=True)
        cam_ext = wrapper.get_base_extrinsic_cv()
        tmp_h5 = demos_h5.with_suffix(".h5.tmp")
        with h5py.File(tmp_h5, "w") as f:
            f.create_dataset("base_pixels", data=np.asarray(all_base, dtype=np.uint8))
            f.create_dataset("hand_pixels", data=np.asarray(all_hand, dtype=np.uint8))
            f.create_dataset("qpos", data=np.asarray(all_qpos, dtype=np.float32))
            f.create_dataset("tcp_pose", data=np.asarray(all_tcp, dtype=np.float32))
            f.create_dataset("proprio_16d", data=np.asarray(all_prop, dtype=np.float32))
            f.create_dataset("phys_9d", data=np.asarray(all_phys, dtype=np.float32))
            f.create_dataset("actions", data=np.asarray(all_act, dtype=np.float32))
            f.create_dataset("is_grasped", data=np.asarray(all_grasp, dtype=np.uint8))
            f.create_dataset("stage_ids", data=np.asarray(all_stage, dtype=np.int32))
            f.create_dataset("ep_starts", data=np.asarray(ep_starts, dtype=np.int32))
            f.create_dataset("ep_lengths", data=np.asarray(ep_lengths, dtype=np.int32))
            f.create_dataset("ep_seeds", data=np.asarray(ep_seeds, dtype=np.int32))
            f.create_dataset("cam_extrinsics_base", data=cam_ext)
        tmp_h5.replace(demos_h5)

        elapsed = time.perf_counter() - t0
        sha = sha256_file(demos_h5)
        print(f"[collect_sc_p7] Saved {demos_h5} sha256={sha[:16]} ({elapsed:.1f}s)", flush=True)
        return {
            "task_id": "StackCube-v1",
            "reused_existing": False,
            "hc6_stackcube_audit": hc6_audit,
            "num_demos": int(len(ep_starts)),
            "expert_attempts": int(attempts),
            "expert_success_rate": round(len(ep_starts) / float(attempts), 4),
            "total_frames": int(len(all_act)),
            "mean_ep_len": round(float(np.mean(ep_lengths)), 2),
            "g10_replay_hits": int(g10_hits),
            "g10_replay_total": int(len(check_indices)),
            "g10_replay_sr": round(g10_sr, 4),
            "seed_range": [int(min(ep_seeds)), int(max(ep_seeds))],
            "zero_blind_leakage": True,
            "elapsed_s": round(elapsed, 2),
            "demos_h5": str(demos_h5),
            "demos_sha256": sha,
        }
    finally:
        wrapper.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7A-2: Collect 400 Procedural Apache-2.0 StackCube-v1 Dual-View Demos")
    ap.add_argument(
        "--out-h5",
        type=Path,
        default=Path("/scratch/embodied/datasets/jepa_ms3_stackcube_demos_p7_400_224.h5"),
    )
    ap.add_argument(
        "--out-report",
        type=Path,
        default=Path("/scratch/embodied/runs/jepa_v7_4task/collect_stackcube_p7_400_report.json"),
    )
    ap.add_argument("--num-demos", type=int, default=400)
    ap.add_argument("--g10-check-n", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=STACKCUBE_P7_SEED_MIN)
    ap.add_argument("--seed-max", type=int, default=STACKCUBE_P7_SEED_MAX)
    ap.add_argument("--skip-if-exists", action="store_true")
    args = ap.parse_args()

    res = collect_stackcube_400_demos(
        demos_h5=args.out_h5,
        num_demos=args.num_demos,
        g10_check_n=args.g10_check_n,
        seed_start=args.seed_start,
        seed_max=args.seed_max,
        skip_if_exists=args.skip_if_exists,
    )
    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "license_tier": "commercial_safe",
        "robot_uid": ROBOT_UID,
        "control_mode": CONTROL_MODE,
        "img_size": IMG_SIZE,
        "action_repeat": ACTION_REPEAT,
        "training_frames_ood_augmented": False,
        "training_frames_occluded": False,
        "blind_eval_pool_excluded": [BLIND_EVAL_SEEDS[0], BLIND_EVAL_SEEDS[-1]],
        "collection": res,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[collect_sc_p7] Report saved -> {args.out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
