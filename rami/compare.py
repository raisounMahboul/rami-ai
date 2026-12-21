"""Paired comparison: is player A really better than player B? (same deals, same seat)

Each test round is played twice: once with A in seat 0, once with B in seat 0, against the same
3 opponents and the same seeded deal. The difference per round (A - B) removes most of the luck
of the cards, so its confidence interval is much narrower than comparing two averages.

Usage:  python -m rami.compare --model runs/run3/model_0200.pt --rounds 1000 --workers 12
        (B and the opponents are heuristics)
        python -m rami.compare --model runs/run8/model_0350.pt --baseline runs/run6/model_0350.pt
                               --opponents runs/run6/model_0350.pt          (new AI against its older self)
A player is a model file, or player:<name> (player:heuristic, player:patient, player:heuristic+), spare:<model file>
(the AI with Rayen's throwing rule, rami/spare.py), spare+doubles:<model file>,
or spare+doubles+first:<model file> (a useless double is always thrown first);
add +long to also keep cards for runs of 4 or more until somebody opens, +longer until it opens itself;
+hand: throw what keeps the whole hand closest to finishing (shape.py) until it opens itself, +hands: always.
"""

from __future__ import annotations

import argparse
import math
import statistics
from concurrent.futures import ProcessPoolExecutor

from .evaluate import play_round

HEURISTIC = "player:heuristic"


def make_player(spec: str):
    if spec == "player:patient":
        from .patient import PatientPlayer
        return PatientPlayer()
    if spec.startswith(("spare:", "spare+doubles:", "spare+doubles+first:", "spare+doubles+first+long:",
                        "spare+doubles+first+longer:", "spare+doubles+first+hand:", "spare+doubles+first+hands:")):
        from .spare import load_spare
        kind, path = spec.split(":", 1)
        return load_spare(path, doubles="doubles" in kind, doubles_first="first" in kind,
                          long_melds="me" if "longer" in kind else "anyone" if "long" in kind else "",
                          whole_hand="always" if "hands" in kind else "me" if "hand" in kind else "")
    if spec.startswith("player:"):
        from .players import PLAYERS
        return PLAYERS[spec.split(":", 1)[1]]()
    from .model import load_player
    return load_player(spec)


def label(spec: str) -> str:
    return spec.split(":", 1)[1] if spec.startswith("player:") else "AI"


def _scores(job):
    seat0, opponent, round_ids = job
    import torch
    torch.set_num_threads(1)
    players = [make_player(seat0)] + [make_player(opponent) for _ in range(3)]
    out = []
    for i in round_ids:
        r = play_round(players, i)
        out.append(None if r.scores is None else r.scores[0])
    return out


def seat0_scores(seat0, opponent, rounds, workers, start=0):
    size = -(-rounds // workers)
    jobs = [(seat0, opponent, range(start + i, start + min(i + size, rounds))) for i in range(0, rounds, size)]
    with ProcessPoolExecutor(workers) as pool:
        return [s for part in pool.map(_scores, jobs) for s in part]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="player A: a model file, or player:<name>")
    parser.add_argument("--baseline", default=HEURISTIC, help="player B, in the same seat on the same deals")
    parser.add_argument("--opponents", default=HEURISTIC, help="the 3 other players")
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--start", type=int, default=0,
                        help="first test round; use fresh rounds (e.g. 1000) to check a model picked on rounds 0-199")
    args = parser.parse_args()
    a_scores = seat0_scores(args.model, args.opponents, args.rounds, args.workers, args.start)
    b_scores = seat0_scores(args.baseline, args.opponents, args.rounds, args.workers, args.start)
    pairs = [(a, b) for a, b in zip(a_scores, b_scores) if a is not None and b is not None]
    diffs = [a - b for a, b in pairs]
    n = len(diffs)
    mean = statistics.mean(diffs)
    ci = 1.96 * statistics.stdev(diffs) / math.sqrt(n)
    a_name, b_name = label(args.model), label(args.baseline)
    if a_name == b_name:                                  # two AIs: show which files
        a_name, b_name = args.model, args.baseline
    print(f"{n} rounds scored by both (seat 0 vs 3 x {args.opponents})")
    width = max(len(a_name), len(b_name), 9)
    print(f"{a_name:{width}} {statistics.mean(a for a, _ in pairs):6.1f}")
    print(f"{b_name:{width}} {statistics.mean(b for _, b in pairs):6.1f}")
    print(f"{a_name} - {b_name}: {mean:+.1f} ± {ci:.1f}  (negative = {a_name} better)")
    wins = [(a < 0) - (b < 0) for a, b in pairs]           # only the winner of a round has a score below 0
    print(f"rounds won: {statistics.mean(a < 0 for a, _ in pairs):.1%} and {statistics.mean(b < 0 for _, b in pairs):.1%}, "
          f"difference {100 * statistics.mean(wins):+.1f} ± {196 * statistics.stdev(wins) / math.sqrt(n):.1f} points of %")
    verdict = (f"{a_name} is better" if mean + ci < 0 else f"{b_name} is better" if mean - ci > 0
               else "no clear difference (the interval contains 0)")
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
    import os
    import sys
    sys.stdout.flush()
    os._exit(0)                                          # PyTorch shutdown crash, see LOG.md 2026-12-10
