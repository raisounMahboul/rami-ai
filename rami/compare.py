"""Paired comparison: is player A really better than player B? (same deals, same seat)

Each test round is played twice: once with A in seat 0, once with B in seat 0, against the same
3 heuristics and the same seeded deal. The difference per round (A - B) removes most of the luck
of the cards, so its confidence interval is much narrower than comparing two averages.

Usage:  python -m rami.compare --model runs/run3/model_0200.pt --rounds 1000 --workers 12
"""

from __future__ import annotations

import argparse
import math
import statistics
from concurrent.futures import ProcessPoolExecutor

from .evaluate import play_round
from .players import HeuristicPlayer


def _scores(job):
    model_path, round_ids = job
    import torch
    torch.set_num_threads(1)
    from .model import load_player
    from .players import PLAYERS
    if model_path is None:
        ai = HeuristicPlayer()
    elif model_path.startswith("player:"):                # a hand-written player, e.g. player:heuristic+
        ai = PLAYERS[model_path.split(":", 1)[1]]()
    else:
        ai = load_player(model_path)
    out = []
    for i in round_ids:
        r = play_round([ai, HeuristicPlayer(), HeuristicPlayer(), HeuristicPlayer()], i)
        out.append(None if r.scores is None else r.scores[0])
    return out


def seat0_scores(model_path, rounds, workers, start=0):
    size = -(-rounds // workers)
    jobs = [(model_path, range(start + i, start + min(i + size, rounds))) for i in range(0, rounds, size)]
    with ProcessPoolExecutor(workers) as pool:
        return [s for part in pool.map(_scores, jobs) for s in part]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="a model file, or player:<name> (e.g. player:heuristic+)")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--start", type=int, default=0,
                        help="first test round; use fresh rounds (e.g. 1000) to check a model picked on rounds 0-199")
    args = parser.parse_args()
    ai = seat0_scores(args.model, args.rounds, args.workers, args.start)
    heuristic = seat0_scores(None, args.rounds, args.workers, args.start)
    pairs = [(a, h) for a, h in zip(ai, heuristic) if a is not None and h is not None]
    diffs = [a - h for a, h in pairs]
    n = len(diffs)
    mean = statistics.mean(diffs)
    ci = 1.96 * statistics.stdev(diffs) / math.sqrt(n)
    print(f"{n} rounds scored by both (seat 0 vs 3 heuristics)")
    print(f"AI        {statistics.mean(a for a, _ in pairs):6.1f}")
    print(f"heuristic {statistics.mean(h for _, h in pairs):6.1f}")
    print(f"AI - heuristic: {mean:+.1f} ± {ci:.1f}  (negative = AI better)")
    verdict = ("AI is better" if mean + ci < 0 else "heuristic is better" if mean - ci > 0
               else "no clear difference (the interval contains 0)")
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
    import os
    import sys
    sys.stdout.flush()
    os._exit(0)                                          # PyTorch shutdown crash, see LOG.md 2026-12-10
