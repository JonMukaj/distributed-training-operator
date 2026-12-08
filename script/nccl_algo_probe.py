"""Report which NCCL all-reduce algorithm is used for a given message size.

NCCL does not print its choice unless asked, so run with NCCL_DEBUG=INFO and
grep the log (see the usage below). This script only drives one all-reduce per
iteration of the chosen size; the algorithm line comes from NCCL itself.

Usage (one process per GPU, one GPU per rank):
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,COLL \\
    torchrun --nproc_per_node=2 script/nccl_algo_probe.py --mib 1546 2>&1 | tee nccl_algo.log
  grep -iE "algorithm|ring|tree" nccl_algo.log | sort | uniq -c | head -20

To compare algorithms, force one and rerun:
  NCCL_ALGO=Ring ...   or   NCCL_ALGO=Tree ...

The profile's gradient was 1621336064 bytes (~1546 MiB).
"""
import argparse
import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mib", type=float, default=1546.0, help="all-reduce message size in MiB")
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local % torch.cuda.device_count())

    n = int(args.mib * 2**20) // 4  # float32 elements
    x = torch.empty(n, dtype=torch.float32, device="cuda")

    dist.all_reduce(x.fill_(1.0))  # warmup: connection setup, algorithm selection
    torch.cuda.synchronize()
    dist.barrier()

    times = []
    for _ in range(args.iters):
        x.fill_(1.0)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        dist.all_reduce(x)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    if rank == 0:
        nbytes = n * 4
        best = min(times)
        wire = 2 * (world - 1) / world * nbytes  # same convention as finetune.py
        print(f"NCCL_ALGO={os.environ.get('NCCL_ALGO', '(unset: NCCL chooses)')} "
              f"world={world} size={nbytes / 2**20:.0f} MiB")
        print(f"all-reduce best {best:.3f}s, median {sorted(times)[len(times) // 2]:.3f}s, "
              f"wire-estimate bandwidth {wire / best / 1e6:.1f} MB/s")

    # Which algorithm ran: NCCL names each AllReduce kernel after its algorithm and protocol
    # (e.g. ..._RING_... or ..._TREE_...). NCCL chooses by message size, and training sends DDP buckets
    # (not the full gradient), so the profiled call uses a bucket-sized tensor. 32 MiB is the measured bucket
    # size for Pythia-410M (36 of 38 buckets are 32.0-32.05 MiB, measured 2026-12-08): the cap
    # (bucket_cap_mb, torch default 25 MiB) is overshot because a bucket closes only after it passes the cap.
    from torch.profiler import profile, ProfilerActivity
    bucket = torch.empty(32 * 2**20 // 4, dtype=torch.float32, device="cuda")
    dist.all_reduce(bucket)                       # warm up this size before profiling
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        dist.all_reduce(bucket)
        torch.cuda.synchronize()
    if rank == 0:
        kernels = sorted({e.name for e in prof.events() if "AllReduce" in e.name})
        print("kernels:", *kernels, sep="\n  ", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
