"""Training speed: same settings, same seed, 3 runs per configuration, first iteration = warm-up (not counted).

A configuration = a device for the learning step (cpu / cuda) x games per worker while playing
(1 = one move at a time, the old way; 16 = batched, rami/batchplay.py).
A frozen copy joins the league every 3 iterations, so network opponents are part of the timing,
as in a real run.

Usage:  python -m bench.bench_training --runs 3 --iterations 10 --devices cuda --games 1,16
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path


def one_run(device: str, games: int, iterations: int, run: int) -> list[dict]:
    out = Path(f"runs/bench_{device}_g{games}_{run}")
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "rami.train", "--device", device, "--iterations", str(iterations),
                    "--games-per-worker", str(games), "--snapshot-every", "3",
                    "--precision", "fp32",               # same format on both devices, as in BENCHMARKS.md
                    "--eval-every", "0", "--seed", "0", "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
    rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    shutil.rmtree(out, ignore_errors=True)
    return rows[1:]                                   # iteration 1 is warm-up


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--devices", default="cuda")
    parser.add_argument("--games", default="1,16", help="games per worker to compare")
    args = parser.parse_args()
    sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else 0.0
    for device in args.devices.split(","):
        for games in map(int, args.games.split(",")):
            learn, play, play_s, it_time = [], [], [], []
            for run in range(args.runs):
                rows = one_run(device, games, args.iterations, run)
                learn.append(statistics.mean(r["samples_per_s_learn"] for r in rows))
                play.append(statistics.mean(r["decisions_per_s_play"] for r in rows))
                play_s.append(statistics.mean(r["play_s"] for r in rows))
                it_time.append(statistics.mean(r["play_s"] + r["learn_s"] for r in rows))
                print(f"{device} games={games} run {run + 1}: play {play[-1]:.0f} decisions/s ({play_s[-1]:.1f} s), "
                      f"learn {learn[-1]:.0f} samples/s, {it_time[-1]:.1f} s/iteration", flush=True)
            print(f"== {device} games={games}: play {statistics.mean(play):.0f} ± {sd(play):.0f} decisions/s "
                  f"({statistics.mean(play_s):.1f} s) | learn {statistics.mean(learn):.0f} ± {sd(learn):.0f} "
                  f"samples/s | {statistics.mean(it_time):.1f} ± {sd(it_time):.1f} s/iteration", flush=True)


if __name__ == "__main__":
    main()
