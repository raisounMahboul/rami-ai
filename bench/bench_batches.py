"""Phase 4: how much faster does the learning step get with bigger batches, and what does a bigger network cost?

Every configuration learns from the same decisions once (1 epoch). The configurations take turns inside each run,
warm-up excluded, CUDA synchronised. Saves bench/results/phase4.json for the chart.

Speed only: a bigger batch also means fewer learning steps per decision, so faster is not automatically better.

Usage:  python -m bench.bench_batches          (with nothing else running on the computer)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from bench.bench_gpu_usage import MODEL_ARGS, collect
from rami.model import RamiNet
from rami.train import ppo_update

RESULTS = Path(__file__).parent / "results" / "phase4.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+", default=[128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--widths", type=int, nargs="+", default=[128, 256], help="bigger networks (today: 64)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    configs = [("bf16", b, 64) for b in args.batches]
    configs += [("fp32", b, 64) for b in args.batches if b in (512, 2048)]
    configs += [("bf16", 512, w) for w in args.widths]
    configs += [("cpu", 512, 64)]                          # the processor, 32-bit: where the project started
    device = torch.device("cuda")
    torch.manual_seed(0)
    samples = collect(32)
    distinct = len(samples)
    samples = (samples * (args.samples // distinct + 1))[:args.samples]      # repeats do not change the speed
    print(f"{torch.cuda.get_device_name()}: {args.samples} decisions ({distinct} different)", flush=True)

    learners = {}
    for config in configs:
        model = RamiNet(**{**MODEL_ARGS, "width": config[2]}).to("cpu" if config[0] == "cpu" else device)
        learners[config] = model, torch.optim.Adam(model.parameters(), lr=3e-4)

    def step(config) -> float:
        precision, batch, _ = config
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if precision == "cpu":
            ppo_update(*learners[config], samples, "cpu", 1, batch)
        else:
            ppo_update(*learners[config], samples, device, 1, batch, precision=precision)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    speeds, memory = {c: [] for c in configs}, {}
    for config in configs:                                   # warm-up, and the memory each one needs
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step(config)
        memory[config] = torch.cuda.max_memory_allocated() / 2**20
    for run in range(args.runs):
        for i in range(len(configs)):
            config = configs[(i + run * 3) % len(configs)]   # another one goes first in each run
            speeds[config].append(args.samples / step(config))

    rows = []
    for config in configs:
        precision, batch, width = config
        row = {"precision": precision, "batch": batch, "width": width,
               "params": sum(p.numel() for p in learners[config][0].parameters()),
               "samples_per_s": statistics.mean(speeds[config]), "stdev": statistics.stdev(speeds[config]),
               "memory_mib": memory[config]}
        rows.append(row)
        print(f"{precision} batch {batch:5d} width {width:4d} ({row['params']:9,} numbers): "
              f"{row['samples_per_s']:6.0f} ± {row['stdev']:4.0f} samples/s | memory {row['memory_mib']:5.0f} MiB", flush=True)
    if not args.no_save:
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "samples": args.samples,
                                       "runs": args.runs, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
    os._exit(0)                                              # Python 3.15 + PyTorch crash at exit (LOG.md)
