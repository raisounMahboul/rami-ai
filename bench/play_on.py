"""Which first throw is really best? Play one hand on thousands of times, once per throw, on the same deals.

    python bench/play_on.py 900002 4♣ J♥ 3♦ 8♥            (deal number of the hand, then the throws)

The dealer keeps the 15 cards of that deal; all other cards are dealt again each time. The dealer is run 9 with Rayen's rules,
the 3 others are heuristics. These are the test results on the portfolio page (site/make_hands.py).
"""
import math
import os
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from rami.cards import make_deck
from rami.engine import OVER, Discard, GameState
from rami.evaluate import MOVE_CAP
from rami.players import HeuristicPlayer

MODEL = "runs/run9/model_0350.pt"


def play(job):
    import torch

    from rami.spare import load_spare
    torch.set_num_threads(1)
    deal, throws, ids = job
    players = [load_spare(MODEL, True, True, whole_hand="always")] + [HeuristicPlayer() for _ in range(3)]
    hand = list(GameState(4, seed=deal, dealer=0).hands[0])
    others = [c for c in make_deck() if c not in hand]
    rows = []
    for i in ids:
        row = []
        for throw in throws:
            state, rest = GameState(4, seed=deal, dealer=0), others[:]
            random.Random(7_000_000 + i).shuffle(rest)
            state.hands = [list(hand)] + [[rest.pop() for _ in range(14)] for _ in range(3)]
            state.stock = rest
            for seat, player in enumerate(players):
                player.start_round((7_000_000 + i) * 16 + seat)
            state.apply(Discard(next(c for c in hand if str(c) == throw)))
            moves = 0
            while state.phase != OVER and moves < MOVE_CAP and (legal := state.legal_moves()):
                state.apply(players[state.current].choose(state.observe(state.current), legal))
                moves += 1
            row.append(state.round_scores()[0] if state.phase == OVER else None)
        rows.append(row)
    return rows


def main() -> None:
    deal, throws, deals = int(sys.argv[1]), sys.argv[2:], int(os.environ.get("DEALS", 4000))
    jobs = [(deal, throws, range(i, min(i + 50, deals))) for i in range(0, deals, 50)]
    with ProcessPoolExecutor(12) as pool:
        rows = [r for part in pool.map(play, jobs) for r in part if None not in r]
    print(f"{len(rows)} of {deals} deals finished for every throw")
    for j, throw in enumerate(throws):
        print(f"{throw}: {statistics.mean(r[j] for r in rows):.1f} points, won {statistics.mean(r[j] < 0 for r in rows):.0%}")
    for j, throw in enumerate(throws[1:], 1):
        d = [r[j] - r[0] for r in rows]
        print(f"{throw} - {throws[0]}: {statistics.mean(d):+.1f} ± {1.96 * statistics.stdev(d) / math.sqrt(len(d)):.1f}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                              # PyTorch shutdown crash, see LOG.md 2026-12-10
