"""Benchmark: random legal play, the same seeded games every time.

Usage:  python -m bench.bench_random_play --games 50 --runs 3 [--workers 1]

Prints moves per second for each run, then the mean and spread.
Not timed: starting the worker processes and Numba's compilation (a warm-up game per process).
Also prints a "trace" fingerprint of every move played: if an optimisation changes the
fingerprint, it changed the games, not just the speed.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

from rami.engine import OVER, GameState

MOVE_CAP = 3000          # random players can stall forever (see DECISIONS.md), so cut games off here
PLAYERS = 4


def play_game(seed: int) -> tuple[int, str]:
    """Play one seeded random game. Returns (moves played, fingerprint of the moves)."""
    state, rng = GameState(PLAYERS, seed=seed), random.Random(seed)
    trace = hashlib.sha256()
    moves = 0
    while moves < MOVE_CAP and state.phase != OVER:
        move = rng.choice(state.legal_moves())
        trace.update(repr(move).encode())
        state.apply(move)
        moves += 1
    return moves, trace.hexdigest()


def warm_up(_=None) -> None:
    """Play one game so Numba compiles before timing starts (warm-up is never timed)."""
    play_game(10_000)


def run(games: int, pool: ProcessPoolExecutor | None) -> tuple[int, float, str]:
    start = time.perf_counter()
    if pool is None:
        results = [play_game(seed) for seed in range(games)]
    else:
        results = list(pool.map(play_game, range(games)))
    elapsed = time.perf_counter() - start
    fingerprint = hashlib.sha256("".join(t for _, t in results).encode()).hexdigest()[:16]
    return sum(m for m, _ in results), elapsed, fingerprint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pcores", action="store_true", help="run only on performance cores (Windows)")
    args = parser.parse_args()
    if args.pcores:
        from bench.cpu_cores import performance_cpus, pin_to
        pin_to(performance_cpus())       # worker processes started later inherit this

    # Warm-up, not timed: start the worker processes and let each one compile Numba once.
    pool = None
    if args.workers > 1:
        pool = ProcessPoolExecutor(max_workers=args.workers, initializer=warm_up)
        list(pool.map(warm_up, range(args.workers * 2)))
    else:
        warm_up()

    speeds = []
    for r in range(args.runs):
        moves, elapsed, fingerprint = run(args.games, pool)
        speeds.append(moves / elapsed)
        print(f"run {r + 1}: {moves} moves in {elapsed:.1f}s = {moves / elapsed:.0f} moves/s  trace {fingerprint}")
    if pool is not None:
        pool.shutdown()
    spread = statistics.stdev(speeds) if len(speeds) > 1 else 0.0
    cores = "P-cores only" if args.pcores else "all cores"
    print(f"mean {statistics.mean(speeds):.0f} moves/s, stdev {spread:.0f} "
          f"({args.games} games, {args.workers} worker(s), {cores}, {args.runs} runs)")


if __name__ == "__main__":
    main()
