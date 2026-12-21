"""Rayen's throwing rule as a test player (DECISIONS.md 2026-12-21, "spare cards").

The trained AI plays as usual, with one change. When it wants to throw a card that still waits for a meld
(2♦ next to 2♠), but it holds a spare card, it throws the spare card it likes best instead.

A spare card: throwing it loses no meld points, and no card still in the game would complete a meld with it and
another card that is not already used in a meld. So with 3♠ 4♠ 5♠ 5♠ the second 5♠ is spare.
hints.live_outs, which the network sees, does not know that: it counts the partners inside finished melds too.

    python -m rami.compare --model spare:runs/run9/model_0350.pt --baseline runs/run9/model_0350.pt
"""

from __future__ import annotations

from .encoding import unseen_counts
from .engine import Discard
from .hints import meld_points, waiting_cards


def spare_flags(obs, discards: list, doubles: bool = False) -> list[bool]:
    """For each discard: is it a spare card? doubles: the second of two identical cards is always spare
    (9♣ 9♥ 9♥ waits for a 9 with one 9♥ as well as with two)."""
    lost = meld_points(obs, discards)[1]
    waiting = waiting_cards([m.card for m in discards], obs.hand, unseen_counts(obs))
    return [points == 0 and (live == 0 or doubles and double) for points, (live, double) in zip(lost, waiting)]

class SpareRule:
    """Put it before a network player: class X(SpareRule, NetPlayer), or class X(SpareRule, OnnxPlayer)."""

    name = "spare"
    throws = changed = 0
    doubles = False
    overruled = False                                        # the last throw was the rule's, not the network's

    def choose(self, obs, legal_moves):
        self.overruled = False
        return super().choose(obs, legal_moves)

    def _pick(self, obs, legal):
        move = super()._pick(obs, legal)
        if not isinstance(move, Discard):
            return move
        self.throws += 1
        chances = [(p, m) for m, p in zip(legal, self.thought[1]) if isinstance(m, Discard)]
        discards = [m for _, m in chances]
        spare = spare_flags(obs, discards, self.doubles)
        if spare[discards.index(move)] or not any(spare):
            return move
        self.changed += 1
        self.overruled = True
        return max((c for c, s in zip(chances, spare) if s), key=lambda c: c[0])[1]


def load_spare(path: str, doubles: bool = False):
    from .model import NetPlayer, load_player              # PyTorch: only when this player is used

    class SparePlayer(SpareRule, NetPlayer):
        pass

    SparePlayer.doubles = doubles
    return SparePlayer(load_player(path).model)
