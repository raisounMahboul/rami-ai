"""Going out and waiting (DECISIONS.md, 2026-12-12: B + Rayen's version of C).

Fixed rules for the network players (not game rules: the heuristic and the engine are unchanged):
- If a move lets me go out (it leaves exactly 1 card, which I then discard), I must take one of those moves.
- Waiting: before opening, if I could open but chose not to (hoping to go out all at once later),
  that is one turn waited. After MAX_WAIT turns waited, I must open when I can.

Learned, not fixed: WHEN to wait. The network gets hints for that (encoding.py):
- per Open move: how many cards that opening leaves in my hand, and how many live copies
  (not on the table, not in the discard pile, not in my hand) of cards that could join them;
- in the state: the best such opening, whether I can open, and how many turns I already waited.
"""

from __future__ import annotations

from collections import Counter

from .cards import SUITS, Card
from .engine import AddToMeld, Discard, Observation, Open, PutMeld

MAX_WAIT = 3


def cards_out(move) -> int:
    """How many cards a move takes out of my hand (a discard counts too)."""
    if isinstance(move, Open):
        return sum(len(m) for m in move.melds) + len(move.adds)
    if isinstance(move, PutMeld):
        return len(move.cards)
    if isinstance(move, (AddToMeld, Discard)):
        return 1
    return 0


def goes_out(move, hand_size: int) -> bool:
    """True if after this move I hold exactly 1 card (then I discard it and win), or it is that last discard."""
    if isinstance(move, Discard):
        return hand_size == 1
    return cards_out(move) > 0 and hand_size - cards_out(move) == 1


def leftovers(move: Open, hand: list[Card]) -> list[Card]:
    """Cards still in my hand after this opening."""
    left = Counter(hand)
    for meld in move.melds:
        left.subtract(meld)
    left.subtract(card for _, card, _ in move.adds)
    return list(left.elements())


def connectors(card: Card) -> list[tuple[int, str]]:
    """(rank, suit) of cards that could join this one: same rank in another suit, or next to it in its suit."""
    if card.is_joker:
        return []
    same_rank = [(card.rank, s) for s in SUITS if s != card.suit]
    below = 13 if card.rank == 1 else card.rank - 1
    above = 1 if card.rank == 13 else card.rank + 1
    return same_rank + [(below, card.suit), (above, card.suit)]


class WaitTracker:
    """Per seat and round: counts turns waited, applies the two fixed rules."""

    def __init__(self):
        self.waited = 0

    def reset(self) -> None:
        self.waited = 0

    def filter(self, obs: Observation, legal: list) -> list:
        if obs.phase != "play":
            return legal
        out = [m for m in legal if goes_out(m, len(obs.hand))]
        if out:
            return out                                   # fixed: always go out when possible
        if self.waited >= MAX_WAIT and not obs.opened[obs.player]:
            opens = [m for m in legal if isinstance(m, Open)]
            if opens:
                return opens                             # fixed: waited long enough, open now
        return legal

    def record(self, obs: Observation, legal: list, move) -> None:
        """Call after choosing: a non-Open choice while an Open was legal = one turn waited."""
        if (obs.phase == "play" and not obs.opened[obs.player] and not isinstance(move, Open)
                and any(isinstance(m, Open) for m in legal)):
            self.waited += 1
