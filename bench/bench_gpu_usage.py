"""How busy is the GPU during the learning step, and what does it wait for?

Plays one iteration's worth of rounds once, then repeats the PPO update on the same decisions:
1. plain updates while nvidia-smi samples "GPU busy" (share of time at least one kernel runs);
2. timed updates, split into: prepare the batch (CPU) / copy to the GPU / the rest (network and optimiser).
The split needs extra synchronisation, so its total is compared with the plain updates.

Usage:  python -m bench.bench_gpu_usage --minibatch 512
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import time

import torch

import rami.train as train
from rami.model import RamiNet, to_batch

MODEL_ARGS = {"width": 64, "heads": 4, "layers": 2, "grid_channels": 16}
split = {"prepare": 0.0, "copy": 0.0}


def timed_to_batch(chunk, device):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    batch = to_batch(chunk, "cpu")
    t1 = time.perf_counter()
    batch = {k: v.to(device) for k, v in batch.items()}
    torch.cuda.synchronize()
    split["prepare"] += t1 - t0
    split["copy"] += time.perf_counter() - t1
    return batch


def collect(rounds: int) -> list[dict]:
    weights = RamiNet(**MODEL_ARGS).state_dict()
    job = (MODEL_ARGS, weights, [["heuristic"] * 3] * rounds, list(range(rounds)), 16)
    samples = []
    for steps, score, _ in train._play(job):
        if score is None or not steps:
            continue
        for s, a, r in zip(steps, *train.advantages(steps, score, 0.0)):
            s["adv"], s["ret"] = a, r
        samples.extend(steps)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--updates", type=int, default=5, help="updates per run")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda")
    samples = collect(args.rounds)
    model = RamiNet(**MODEL_ARGS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    def updates(n: int) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            train.ppo_update(model, optimizer, samples, device, 4, args.minibatch)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    updates(2)                                            # warm-up
    torch.cuda.reset_peak_memory_stats()
    print(f"{len(samples)} decisions, minibatch {args.minibatch}, 4 epochs", flush=True)
    plain, busy, watts, prepare, copy, total = [], [], [], [], [], []
    for run in range(args.runs):
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                                "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)
        plain.append(updates(args.updates))
        smi.terminate()
        rows = [line.split(",") for line in smi.communicate()[0].splitlines()]
        rows = [r for r in rows if len(r) == 2][3:]       # the first readings are from before the load
        busy.append(statistics.mean(float(r[0]) for r in rows))
        watts.append(statistics.mean(float(r[1]) for r in rows))

        split.update(prepare=0.0, copy=0.0)
        train.to_batch = timed_to_batch
        total.append(updates(args.updates))
        train.to_batch = to_batch
        prepare.append(split["prepare"] / args.updates)
        copy.append(split["copy"] / args.updates)
        print(f"run {run + 1}: update {plain[-1]:.2f} s, GPU busy {busy[-1]:.0f} %, {watts[-1]:.0f} W | timed "
              f"{total[-1]:.2f} s: prepare {prepare[-1]:.2f}, copy {copy[-1]:.2f}, "
              f"rest {total[-1] - prepare[-1] - copy[-1]:.2f}", flush=True)

    ms = lambda xs: f"{statistics.mean(xs):.2f} ± {statistics.stdev(xs):.2f}"
    rest = [t - p - c for t, p, c in zip(total, prepare, copy)]
    print(f"== update {ms(plain)} s | GPU busy {ms(busy)} % | {ms(watts)} W | "
          f"peak memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"== timed update {ms(total)} s = prepare on CPU {ms(prepare)} + copy {ms(copy)} + rest {ms(rest)}",
          flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)                                           # Python 3.15 + PyTorch crash at exit (LOG.md)
