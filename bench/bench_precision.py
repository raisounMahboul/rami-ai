"""Mixed precision: speed and accuracy of the learning step per number format.

Same decisions and same starting weights for every format. The formats take turns inside each run,
so heat or background load does not favour one of them. Warm-up excluded, CUDA synchronised.
Accuracy = largest change in any move's probability against fp32, for the same weights.

Usage:  python -m bench.bench_precision --minibatch 512
"""

from __future__ import annotations

import argparse
import copy
import os
import statistics
import time

import torch

from bench.bench_gpu_usage import MODEL_ARGS, collect
from rami.model import RamiNet, to_batch
from rami.train import ppo_update

FORMATS = ["fp32", "tf32", "bf16", "bf16+tf32"]


@torch.no_grad()
def probabilities(model, batch, fmt: str):
    torch.set_float32_matmul_precision("high" if "tf32" in fmt else "highest")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled="bf16" in fmt):
        logits, _ = model(**batch)
    return torch.softmax(logits.float(), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--updates", type=int, default=3, help="updates per format and run")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    print(f"{torch.cuda.get_device_name()}, compute capability {torch.cuda.get_device_capability()}, "
          f"bf16 supported: {torch.cuda.is_bf16_supported(including_emulation=False)}", flush=True)
    torch.manual_seed(0)
    device = torch.device("cuda")
    samples = collect(96)
    start = RamiNet(**MODEL_ARGS).to(device)
    print(f"{len(samples)} decisions, minibatch {args.minibatch}, 4 epochs", flush=True)

    batch = to_batch(samples[:args.minibatch], device)
    exact = probabilities(start, batch, "fp32")
    drift = {f: float((probabilities(start, batch, f) - exact).abs().max()) for f in FORMATS}

    models = {f: copy.deepcopy(start) for f in FORMATS}
    optimizers = {f: torch.optim.Adam(models[f].parameters(), lr=3e-4) for f in FORMATS}
    times = {f: [] for f in FORMATS}
    stats = {}

    def updates(fmt: str, n: int) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            stats[fmt] = ppo_update(models[fmt], optimizers[fmt], samples, device, 4, args.minibatch, precision=fmt)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    for fmt in FORMATS:
        updates(fmt, 1)                                   # warm-up
    for run in range(args.runs):
        for i in range(len(FORMATS)):
            fmt = FORMATS[(i + run) % len(FORMATS)]       # a different format goes first each run
            times[fmt].append(updates(fmt, args.updates))
    base = statistics.mean(times["fp32"])
    for fmt in FORMATS:
        mean = statistics.mean(times[fmt])
        print(f"{fmt:10s} update {mean:.3f} ± {statistics.stdev(times[fmt]):.3f} s | {base / mean:.2f}x | "
              f"max probability change {drift[fmt]:.5f} | value loss {stats[fmt]['value_loss']:.4f} | "
              f"skipped {stats[fmt]['skipped_batches']}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)                                           # Python 3.15 + PyTorch crash at exit (LOG.md)
