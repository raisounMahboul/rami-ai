"""A player that sometimes waits instead of opening (Rayen's rules, DECISIONS.md 2026-12-21).

It plays like the heuristic, but when it could open it WAITS if all of these are true:
1. it is 1 or 2 cards away from putting down its whole hand;
2. a card that brings it closer is still in the game (not dead);
3. it has waited fewer than MAX_WAIT turns this round;
4. no other player is close to finishing (DANGER cards or fewer in hand).
Otherwise it opens at once, and if it can go out it always does.
"""

from __future__ import annotations

from .cards import SUITS, Card
from .encoding import unseen_counts
from .engine import Discard, DrawDiscard, DrawStock, Observation, Open, _meld_search
from .guide import MAX_WAIT, connectors, goes_out
from .hints import meld_points
from .players import HeuristicPlayer, _fits_meld

DANGER = 3


class PatientPlayer(HeuristicPlayer):
    name = "patient"

    def __init__(self):
        self.waited = 0
        self.waiting = False

    def start_round(self, seed: int) -> None:
        self.waited, self.waiting = 0, False

    def choose(self, obs: Observation, legal: list):
        if obs.phase == "draw" and self.waiting:
            # Taking the discard card before opening means opening now: only do it to go out.
            if any(isinstance(m, DrawDiscard) for m in legal) and not obs.first_lap:
                if _meld_search([*obs.hand, obs.discard_top]).can_go_out():
                    return next(m for m in legal if isinstance(m, DrawDiscard))
            return next((m for m in legal if isinstance(m, DrawStock)), legal[0])
        opens = [m for m in legal if isinstance(m, Open)]
        discards = [m for m in legal if isinstance(m, Discard)]
        if opens and discards and not any(goes_out(m, len(obs.hand)) for m in opens) and self._should_wait(obs):
            self.waited += 1
            self.waiting = True
            lost = meld_points(obs, discards)[1]                      # throw a card that breaks no meld
            best = min(range(len(discards)), key=lambda i: (lost[i], *self._discard_key(obs, discards[i].card)))
            return discards[best]
        self.waiting = False
        return super().choose(obs, legal)

    def _should_wait(self, obs: Observation) -> bool:
        if self.waited >= MAX_WAIT:
            return False
        if any(n <= DANGER for p, n in enumerate(obs.hand_sizes) if p != obs.player):
            return False
        # 15 cards in hand; going out = 1 left. 3 left = 2 more cards to place.
        return close_to_going_out(obs)


def close_to_going_out(obs: Observation) -> bool:
    """1 or 2 cards away, with a live card that brings the hand closer."""
    hand = list(obs.hand)
    now = cards_left(hand, obs)
    if now > 5:                                                       # cheap test: one card places at most a pair
        return False
    unseen = unseen_counts(obs)
    kinds = {k for c in hand for k in connectors(c)}
    kinds |= {k for r, s in list(kinds) for k in connectors(Card(r, s))}   # also two steps away (7 . 9)
    for rank, suit in sorted(kinds):
        if unseen[SUITS.index(suit) * 13 + rank - 1] < 1:
            continue                                                  # dead card
        # The card must find a place itself (no more left than now), and at most 3 of the 16 may be left:
        # one to throw now, one to throw at the end, one still to place.
        if cards_left(hand + [Card(rank, suit)], obs) <= min(3, now):
            return True
    return False


def cards_left(cards: list[Card], obs: Observation) -> int:
    """Fewest cards that stay in hand after putting down melds (cards that fit a meld on the table leave too)."""
    search = _meld_search(cards)
    fits_table = [any(_fits_meld(Card(*k), list(m), kind_) for _, _, kind_, m in obs.table) if k[1] else False
                  for k in search.kinds]
    memo: dict = {}

    def fewest(left: tuple) -> int:
        slot = next((i for i, n in enumerate(left) if n), None)
        if slot is None:
            return 0
        if left not in memo:
            rest = left[:slot] + (left[slot] - 1,) + left[slot + 1:]
            result = fewest(rest) + (not fits_table[slot])
            for j in search.melds_with[slot]:
                vector = search.melds[j][0]
                if result and all(v <= n for v, n in zip(vector, left)):
                    result = min(result, fewest(tuple(n - v for n, v in zip(left, vector))))
            memo[left] = result
        return memo[left]

    return fewest(search.start)
