#!/usr/bin/env python3
"""Does an AllReduce of the training gradient cost more per byte as nodes are added, outside training?

Run on N nodes (one rank per node). For fp32 and for bf16 it times the same reduced bytes three ways:

  whole     one buffer the size of the whole gradient, blocking
  buckets   the DDP bucket layout of Pythia-410M, one blocking all-reduce per bucket
  burst     the same buckets, all enqueued without waiting (as DDP does), then one wait

and prints seconds per GB of reduced bytes for each. Compare across node counts with the two candidates:

  ring cost model          s/GB = 2(n-1)/n / B                (levels off at twice the 2-node value)
  solver's "bytes" model   s/GB = a + b (n-2)                 (keeps rising; fitted on the training runs)

If `buckets` or `burst` rise like the second line while `whole` follows the first, the growth seen in training
comes from exchanging many bucket-sized messages. If all three follow the first line, it comes from the
interaction with training (the probe has no backward pass running). Reduced bytes, not wire bytes: no ring
factor is applied, so the numbers compare directly with StepAllReduceSeconds / gradient GB.

    torchrun --nproc_per_node=1 --nnodes=$N ... nccl_scale_probe.py --iters 10
    torchrun --nproc_per_node=2 nccl_scale_probe.py --backend gloo --scale 0.01     # local smoke test
"""
import argparse
import os
import time

import torch
import torch.distributed as dist

MIB = 2**20
# Pythia-410M, torch 2.4.1 DDP, measured 2026-12-08 (docs/PROJECT.md finding 11): 36 buckets of about 32 MiB
# and two of about 196.5 MiB (the embeddings); the sum is the 1546.2 MiB fp32 gradient.
BUCKETS_MIB = [32.03] * 36 + [196.55] * 2


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--backend", default="nccl")
    p.add_argument("--scale", type=float, default=1.0, help="shrink every size (local smoke test)")
    args = p.parse_args()

    dist.init_process_group(args.backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    cuda = args.backend == "nccl"
    dev = "cuda" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)) % torch.cuda.device_count())
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    def timed(fn):
        ts = []
        for _ in range(args.iters + 1):          # first pass is the warm-up
            sync()
            dist.barrier()
            t0 = time.perf_counter()
            fn()
            sync()
            ts.append(time.perf_counter() - t0)
        ts = sorted(ts[1:])
        return ts[0], ts[len(ts) // 2], ts[-1]

    if rank == 0:
        print(f"SCALEPROBE world={world} backend={args.backend} iters={args.iters} "
              f"NCCL_ALGO={os.environ.get('NCCL_ALGO', 'unset')} NCCL_PROTO={os.environ.get('NCCL_PROTO', 'unset')}",
              flush=True)
    for name, dtype, width in (("fp32", torch.float32, 4), ("bf16", torch.bfloat16, 2)):
        sizes = [max(1, int(m * args.scale * MIB) // 4) for m in BUCKETS_MIB]      # elements per bucket
        try:
            whole = torch.ones(sum(sizes), dtype=dtype, device=dev)
            buckets = [torch.ones(s, dtype=dtype, device=dev) for s in sizes]
            gb = sum(sizes) * width / 1e9

            def run_whole():
                dist.all_reduce(whole)

            def run_buckets():
                for b in buckets:
                    dist.all_reduce(b)
                    sync()

            def run_burst():
                works = [dist.all_reduce(b, async_op=True) for b in buckets]
                for w in works:
                    w.wait()

            for case, fn in (("whole", run_whole), ("buckets", run_buckets), ("burst", run_burst)):
                best, med, worst = timed(fn)
                if rank == 0:
                    print(f"SCALEPROBE world={world} dtype={name} case={case} reduced_gb={gb:.4f} "
                          f"best_s={best:.4f} median_s={med:.4f} max_s={worst:.4f} "
                          f"median_s_per_gb={med / gb:.3f}", flush=True)
                whole.fill_(1)
                for b in buckets:
                    b.fill_(1)
            del whole, buckets
        except RuntimeError as err:                 # e.g. a backend without bf16 support
            if rank == 0:
                print(f"SCALEPROBE world={world} dtype={name} skipped: {str(err).splitlines()[0]}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
