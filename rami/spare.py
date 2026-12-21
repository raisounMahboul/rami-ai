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
from .hints import long_run_cards, meld_points, waiting_cards
from .shape import missing_after


def spare_flags(obs, discards: list, doubles: bool = False) -> list[bool]:
    """For each discard: is it a spare card? doubles: the second of two identical cards is always spare
    (9♣ 9♥ 9♥ waits for a 9 with one 9♥ as well as with two)."""
    lost = meld_points(obs, discards)[1]
    waiting = waiting_cards([m.card for m in discards], obs.hand, unseen_counts(obs))
    return [points == 0 and (live == 0 or doubles and double) for points, (live, double) in zip(lost, waiting)]


def useless_doubles(obs, discards: list) -> list[bool]:
    """For each discard: is it one of two identical cards that both wait for the same thing (7♥ 7♥ 7♦)?
    With 8♣ 9♣ 10♣ 10♣ 10♥ the answer is no for 10♣: one is in the run, the other waits with 10♥."""
    lost = meld_points(obs, discards)[1]
    waiting = waiting_cards([m.card for m in discards], obs.hand, unseen_counts(obs))
    return [points == 0 and double for points, (_, double) in zip(lost, waiting)]


def allowed_throws(obs, discards: list) -> list[bool]:
    """The rule used in the game: which throws does it leave to the network? A useless double must go first. If there is none:
    the throws that keep the hand closest to finishing (shape.py), and of those the spare cards if there are any."""
    double = useless_doubles(obs, discards)
    return double if any(double) else _closest(obs, discards, spare_flags(obs, discards, doubles=True))


def _closest(obs, discards: list, spare: list[bool]) -> list[bool]:
    missing = missing_after(obs.hand, obs.table, unseen_counts(obs))
    count = [missing.get((m.card.rank, m.card.suit), 99) for m in discards]
    closest = [n == min(count) for n in count]
    both = [a and b for a, b in zip(closest, spare)]
    return both if any(both) else closest


class SpareRule:
    """Put it before a network player: class X(SpareRule, NetPlayer), or class X(SpareRule, OnnxPlayer)."""

    name = "spare"
    throws = changed = 0
    doubles = False
    doubles_first = False                                    # a useless double goes before anything else (used in the game)
    long_melds = ""                                          # test versions: keep cards for runs of 4 or more until "anyone" or "me" opened
    whole_hand = ""                                          # keep the hand closest to finishing (shape.py): "always" (used in the game), or "me" until I opened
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
        if self.doubles_first:
            double = useless_doubles(obs, discards)
            if any(double):
                best = max((c for c, d in zip(chances, double) if d), key=lambda c: c[0])[1]
                self.overruled = best != move
                self.changed += self.overruled
                return best
        spare = spare_flags(obs, discards, self.doubles)
        if self.whole_hand == "always" or self.whole_hand and not obs.opened[obs.player]:
            good = _closest(obs, discards, spare)
            pick = move if good[discards.index(move)] else max((c for c, g in zip(chances, good) if g), key=lambda c: c[0])[1]
            self.overruled = pick != move
            self.changed += self.overruled
            return pick
        opened = obs.opened[obs.player] if self.long_melds == "me" else any(obs.opened)
        if self.long_melds and not opened:
            long = long_run_cards([m.card for m in discards], obs.hand, unseen_counts(obs))
            free = [points == 0 and not keep for points, keep in zip(meld_points(obs, discards)[1], long)]
            spare = [a and b for a, b in zip(spare, free)]
            if long[discards.index(move)] and not any(spare):
                spare = free                                 # nothing useless: at least keep the long run
        if spare[discards.index(move)] or not any(spare):
            return move
        self.changed += 1
        self.overruled = True
        return max((c for c, s in zip(chances, spare) if s), key=lambda c: c[0])[1]


def load_spare(path: str, doubles: bool = False, doubles_first: bool = False, long_melds: str = "",
               whole_hand: str = ""):
    from .model import NetPlayer, load_player              # PyTorch: only when this player is used

    class SparePlayer(SpareRule, NetPlayer):
        pass

    SparePlayer.doubles, SparePlayer.doubles_first = doubles, doubles_first
    SparePlayer.long_melds, SparePlayer.whole_hand = long_melds, whole_hand
    return SparePlayer(load_player(path).model)
