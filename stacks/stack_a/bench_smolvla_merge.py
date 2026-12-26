#!/usr/bin/env python3
"""Benchmark SmolVLA-450M PEFT LoRA inference latency before vs after `merge_and_unload()` (P2 fix).

Measures exact GPU 1 forward latency (avg & p95 over 40 runs after warmup) across:
  1. unmerged_peft_eager     (baseline Phase 2 mode: 260 PEFT LoRA hooks + fp32 autocast bf16)
  2. merged_fp32_autocast    (PEFT merge_and_unload() + fp32 autocast bf16)
  3. merged_native_bf16      (PEFT merge_and_unload() + native bf16 parameters)
  4. merged_bf16_compiled    (PEFT merge_and_unload() + native bf16 + torch.compile denoise_step)
Hard-asserts fp32 numerical equivalence `merge_max_abs_diff < 1e-4`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from contract import save_json
from smolvla_wrapper import LoadedSmolVLABundle


def time_bundle(bundle: LoadedSmolVLABundle, imgs: Dict[str, np.ndarray], state: np.ndarray, n_iters: int = 40) -> Dict[str, Any]:
    prompt = "Pick up the red cube and move it to the green target position."
    for _ in range(5):
        _ = bundle.predict_action_chunk(imgs, state, prompt=prompt, deterministic=True)
    torch.cuda.synchronize()
    times = []
    out_sample = None
    for _ in range(n_iters):
        t0 = time.perf_counter()
        out_sample = bundle.predict_action_chunk(imgs, state, prompt=prompt, deterministic=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "n_iters": n_iters,
        "avg_ms": round(float(np.mean(times)), 2),
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "min_ms": round(float(np.min(times)), 2),
        "vram_allocated_mib": round(torch.cuda.memory_allocated() / (1024.0 ** 2), 1),
        "merge_max_abs_diff": bundle.merge_max_abs_diff,
        "bf16_max_abs_diff": bundle.bf16_max_abs_diff,
        "compiled_max_abs_diff": bundle.compiled_max_abs_diff,
        "sample_output_norm": round(float(np.linalg.norm(out_sample)), 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SmolVLA-450M merge_and_unload() latency speedup")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--num-flow-steps", type=int, default=5)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--out-json", default="/scratch/embodied/runs/stack_a/wave1_merge_bench.json")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    imgs = {
        "base_camera": rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8),
        "hand_camera": rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8),
    }
    state = np.linspace(-0.25, 0.25, 19, dtype=np.float32)

    modes = [
        ("unmerged_peft_eager", dict(merge_lora=False, fast_bf16=False, compile_denoise=False)),
        ("merged_fp32_autocast", dict(merge_lora=True, fast_bf16=False, compile_denoise=False)),
        ("merged_native_bf16", dict(merge_lora=True, fast_bf16=True, compile_denoise=False)),
        ("merged_bf16_compiled", dict(merge_lora=True, fast_bf16=True, compile_denoise=True)),
    ]

    results: Dict[str, Any] = {}
    for name, kw in modes:
        print(f"[bench_merge] Benchmarking {name}...", flush=True)
        try:
            bundle = LoadedSmolVLABundle(
                args.checkpoint_dir,
                device="cuda",
                num_flow_steps_override=args.num_flow_steps,
                **kw,
            )
            res = time_bundle(bundle, imgs, state, n_iters=args.iters)
            res["status"] = "OK"
            results[name] = res
            print(f"[bench_merge] {name}: avg={res['avg_ms']}ms p95={res['p95_ms']}ms vram={res['vram_allocated_mib']}MiB", flush=True)
            del bundle
        except Exception as exc:
            print(f"[bench_merge] {name} FAILED: {exc!r}", flush=True)
            results[name] = {"status": "ERROR", "error": repr(exc)}
        gc.collect()
        torch.cuda.empty_cache()

    base_ms = results["unmerged_peft_eager"]["avg_ms"]
    best_mode = min(
        (k for k, v in results.items() if v.get("status") == "OK"),
        key=lambda k: results[k]["avg_ms"],
    )
    best_ms = results[best_mode]["avg_ms"]
    merge_diff = results.get("merged_fp32_autocast", {}).get("merge_max_abs_diff")
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "num_flow_steps": args.num_flow_steps,
        "gpu_name": torch.cuda.get_device_name(0),
        "unmerged_avg_ms": base_ms,
        "best_mode": best_mode,
        "best_avg_ms": best_ms,
        "speedup_x": round(base_ms / max(1e-6, best_ms), 2),
        "merge_max_abs_diff": merge_diff,
        "merge_diff_under_1e4": (merge_diff is not None and merge_diff < 1e-4),
        "under_100ms_achieved": best_ms < 100.0,
        "modes": results,
    }
    save_json(args.out_json, summary)
    print(f"[bench_merge] SUMMARY: {json.dumps({k: v for k, v in summary.items() if k != 'modes'})}", flush=True)
    return 0 if summary["merge_diff_under_1e4"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
