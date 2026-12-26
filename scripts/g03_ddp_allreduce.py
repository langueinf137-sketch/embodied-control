#!/usr/bin/env python3
"""G0-3 Dual-GPU PCIe NODE NCCL DDP all_reduce 100-step verification script."""

import argparse
import json
import os
import time
import torch
import torch.distributed as dist


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--numel", type=int, default=4 * 1024 * 1024, help="Float32 elements (default 16 MiB)")
    parser.add_argument("--out-json", default="", help="Optional path to write JSON metrics")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if world_size < 2:
        raise RuntimeError(f"G0-3 requires WORLD_SIZE >= 2 (got {world_size}). Launch with torchrun --nproc_per_node=2.")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    try:
        dev_name = torch.cuda.get_device_name(local_rank)
        dev_count = torch.cuda.device_count()
        print(
            f"[G0-3 rank={rank}/{world_size}] local_rank={local_rank} visible_gpus={dev_count} "
            f"device='{dev_name}' host_indices={os.environ.get('GPU_EXEC_HOST_INDICES')} "
            f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE')} "
            f"NCCL_IB_DISABLE={os.environ.get('NCCL_IB_DISABLE')}",
            flush=True,
        )

        # Warmup (5 steps)
        buf = torch.full((args.numel,), float(rank + 1), dtype=torch.float32, device=f"cuda:{local_rank}")
        for _ in range(5):
            buf.fill_(float(rank + 1))
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()

        expected_sum = sum(range(1, world_size + 1))
        step_ms = []
        t_start = time.perf_counter()
        for step in range(args.steps):
            buf.fill_(float(rank + 1))
            t0 = time.perf_counter()
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_ms.append(dt_ms)
            if step in (0, args.steps // 2, args.steps - 1):
                val = float(buf[0].item())
                if abs(val - expected_sum) > 1e-4:
                    raise AssertionError(f"all_reduce mismatch at step {step}: got {val}, expected {expected_sum}")
        total_s = time.perf_counter() - t_start
        dist.barrier()

        if rank == 0:
            step_ms_sorted = sorted(step_ms)
            avg_ms = sum(step_ms) / len(step_ms)
            p95_ms = step_ms_sorted[int(0.95 * (len(step_ms_sorted) - 1))]
            payload_bytes = args.numel * 4
            # Ring all_reduce bus bandwidth formula: 2*(N-1)/N * bytes / time
            algbw_gbps = (payload_bytes / (avg_ms / 1000.0)) / 1e9
            busbw_gbps = algbw_gbps * (2.0 * (world_size - 1) / world_size)
            summary = {
                "status": "PASS",
                "world_size": world_size,
                "steps": args.steps,
                "payload_mib": round(payload_bytes / (1024 ** 2), 2),
                "host_indices": os.environ.get("GPU_EXEC_HOST_INDICES"),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "nccl_version": ".".join(str(x) for x in torch.cuda.nccl.version()),
                "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
                "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
                "total_s": round(total_s, 4),
                "avg_step_ms": round(avg_ms, 3),
                "p95_step_ms": round(p95_ms, 3),
                "algbw_gb_s": round(algbw_gbps, 3),
                "busbw_gb_s": round(busbw_gbps, 3),
            }
            print("[G0-3 SUMMARY]", json.dumps(summary, indent=2), flush=True)
            if args.out_json:
                os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
                with open(args.out_json, "w") as f:
                    json.dump(summary, f, indent=2)
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
