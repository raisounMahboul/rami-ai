"""Watch a player's decisions and count its typical choices (DECISIONS.md, 2026-12-12: option D).

Plays the fixed test rounds with the player in seat 0 against 3 heuristics, and counts for seat 0:
- opening:  when an Open is legal, how often it opens; on which turn it opens
- going out: when going out is possible, how often it does it
- drawing:  how often it takes the discard card (before / after opening)
- discards: how often it throws a card that has partners in its hand (breaks a pair or a near-run),
            and how often it keeps a lone high card while throwing a useful one
- agreement: how often it picks the same move as the heuristic would, in the same position
Run it for the AI and for a heuristic in the same seat, then compare the two columns.

Usage:  python -m rami.diagnose --model runs/latest/model_0100.pt --rounds 200
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter

from .cards import hand_value
from .engine import Discard, DrawDiscard, Open
from .evaluate import play_round
from .players import HeuristicPlayer, Player, usefulness


class NextPlayerWatcher(Player):
    """Wraps the player who sits after seat 0: counts how often it takes seat 0's discard card,
    and how often it opens in that same turn (seat 0 fed it the card it needed)."""

    def __init__(self, inner: Player, counter: Counter):
        self.inner, self.name, self.c = inner, inner.name, counter
        self._took = False

    def start_round(self, seed):
        self.inner.start_round(seed)

    def choose(self, obs, legal):
        move = self.inner.choose(obs, legal)
        if obs.phase == "draw":
            self._took = isinstance(move, DrawDiscard)
            self.c["next_took_my_discard"] += self._took
        elif self._took and isinstance(move, Open):
            self.c["next_opened_with_my_discard"] += 1
            self._took = False
        return move


class Watcher(Player):
    """Wraps a player; records what it saw and chose."""

    def __init__(self, inner: Player):
        self.inner, self.name = inner, inner.name
        self.reference = HeuristicPlayer()
        self.c = Counter()
        self.open_turns: list[int] = []
        self._turn = 0
        self._opened = False

    def start_round(self, seed):
        self.inner.start_round(seed)
        self._turn, self._opened = 0, False

    def choose(self, obs, legal):
        move = self.inner.choose(obs, legal)
        c = self.c
        if len(legal) > 1:
            c["decisions"] += 1
            c["same_as_heuristic"] += move == self.reference.choose(obs, legal)
        if obs.phase == "draw":
            self._turn += 1
            if any(isinstance(m, DrawDiscard) for m in legal):
                key = "after" if obs.opened[obs.player] else "before"
                c[f"discard_takeable_{key}"] += 1
                c[f"took_discard_{key}"] += isinstance(move, DrawDiscard)
            return move
        opens = [m for m in legal if isinstance(m, Open)]
        if opens:
            c["could_open"] += 1
            c["opened_when_could"] += isinstance(move, Open)
            hand_size = len(obs.hand)
            outs = [m for m in opens if hand_size - sum(map(len, m.melds)) - len(m.adds) == 1]
            if outs:
                c["could_go_out"] += 1
                c["went_out_when_could"] += move in outs
            if isinstance(move, Open) and not self._opened:
                self._opened = True
                self.open_turns.append(self._turn)
        if isinstance(move, Discard) and len(obs.hand) > 1:
            discards = [m for m in legal if isinstance(m, Discard)]
            c["discards"] += 1
            useful = usefulness(move.card, obs.hand)
            c["threw_card_with_partners"] += useful >= 2
            lone_high = [m for m in discards if usefulness(m.card, obs.hand) == 0 and hand_value(m.card) >= 10]
            c["threw_useful_kept_lone_high"] += useful >= 2 and bool(lone_high)
        return move


def watch(player: Player, rounds: int):
    watcher = Watcher(player)
    next_player = NextPlayerWatcher(HeuristicPlayer(), watcher.c)       # seat 1 plays right after seat 0
    results = [play_round([watcher, next_player, HeuristicPlayer(), HeuristicPlayer()], i)
               for i in range(rounds)]
    scored = [r for r in results if r.scores is not None]
    return watcher, scored


def rate(c, part, whole):
    return f"{c[part] / c[whole]:.0%} ({c[part]}/{c[whole]})" if c[whole] else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/latest/model_0100.pt")
    parser.add_argument("--rounds", type=int, default=200)
    args = parser.parse_args()
    from .model import load_player                       # imports torch only when needed
    columns = {"AI": watch(load_player(args.model), args.rounds),
               "heuristic": watch(HeuristicPlayer(), args.rounds)}
    rows = [
        ("avg round score (lower = better)", lambda w, s: f"{statistics.mean(r.scores[0] for r in s):.1f}"),
        ("wins", lambda w, s: f"{sum(r.winner == 0 for r in s) / len(s):.0%}"),
        ("never opened", lambda w, s: f"{sum(not r.opened[0] for r in s) / len(s):.0%}"),
        ("opens when it can", lambda w, s: rate(w.c, "opened_when_could", "could_open")),
        ("turn of opening (median)", lambda w, s: f"{statistics.median(w.open_turns):.0f}" if w.open_turns else "-"),
        ("goes out when it can", lambda w, s: rate(w.c, "went_out_when_could", "could_go_out")),
        ("takes discard card, before opening", lambda w, s: rate(w.c, "took_discard_before", "discard_takeable_before")),
        ("takes discard card, after opening", lambda w, s: rate(w.c, "took_discard_after", "discard_takeable_after")),
        ("throws a card with partners", lambda w, s: rate(w.c, "threw_card_with_partners", "discards")),
        ("...while holding a lone high card", lambda w, s: rate(w.c, "threw_useful_kept_lone_high", "discards")),
        ("next player takes my discard", lambda w, s: rate(w.c, "next_took_my_discard", "discards")),
        ("...and opens with it that turn", lambda w, s: rate(w.c, "next_opened_with_my_discard", "discards")),
        ("same move as the heuristic", lambda w, s: rate(w.c, "same_as_heuristic", "decisions")),
    ]
    print(f"{args.rounds} test rounds, seat 0 vs 3 heuristics\n")
    print(f"{'':<38}{'AI':>20}{'heuristic':>20}")
    for label, fn in rows:
        print(f"{label:<38}" + "".join(f"{fn(*columns[k]):>20}" for k in columns))


if __name__ == "__main__":
    main()
    import os
    import sys
    sys.stdout.flush()
    os._exit(0)                                          # PyTorch shutdown crash, see LOG.md 2026-12-10
