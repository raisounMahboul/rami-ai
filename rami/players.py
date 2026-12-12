"""Players: anything that picks a move from what it can see.

A player only ever gets `observe(seat)` and the list of legal moves, never the full GameState
(DECISIONS.md: "Hiding opponents' hands" = A).
"""

from __future__ import annotations

import random

from .cards import Card, hand_value
from .engine import AddToMeld, Discard, DrawDiscard, DrawStock, Observation, Open, PutMeld, TakeJoker
from .melds import check_run, check_set


class Player:
    """Base class. Subclasses implement choose()."""

    name = "player"

    def start_round(self, seed: int) -> None:
        """Called before every round, so a player's own randomness is reproducible per round."""

    def choose(self, obs: Observation, legal_moves: list):
        raise NotImplementedError


class RandomPlayer(Player):
    """Picks any legal move, uniformly at random. The weakest baseline."""

    name = "random"

    def __init__(self) -> None:
        self.rng = random.Random(0)

    def start_round(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def choose(self, obs: Observation, legal_moves: list):
        return self.rng.choice(legal_moves)


class HeuristicPlayer(Player):
    """Simple hand-written rules, like a careful beginner. It does not learn.

    Draw:    take the discard card if it is allowed before opening (it lets us open), or, after
             opening, if it fits a meld on the table or helps our hand; otherwise draw from the stock.
    Play:    open as soon as possible, choosing the opening that goes out, else melds the most cards;
             after opening: take jokers back, put down the biggest meld, add cards to the table.
    Discard: the least useful card (fewest neighbours for a run or a set); on a tie, the one worth
             the most points, so a lost round costs less.
    """

    name = "heuristic"

    def choose(self, obs: Observation, legal_moves: list):
        by_type: dict = {}
        for move in legal_moves:
            by_type.setdefault(type(move), []).append(move)

        if obs.phase == "draw":
            if DrawDiscard in by_type and self._wants_discard_top(obs):
                return by_type[DrawDiscard][0]
            return by_type.get(DrawStock, legal_moves)[0]

        if Open in by_type:
            hand_size = len(obs.hand)
            def cards_out(m):                                          # own melds + plus cards
                return sum(len(meld) for meld in m.melds) + len(m.adds)
            return max(by_type[Open], key=lambda m: (
                hand_size - cards_out(m) == 1,                         # goes out
                cards_out(m),                                          # gets rid of the most cards
            ))
        if TakeJoker in by_type:
            return by_type[TakeJoker][0]
        if PutMeld in by_type:
            return max(by_type[PutMeld], key=lambda m: len(m.cards))
        if AddToMeld in by_type:
            return by_type[AddToMeld][0]
        return min(by_type[Discard], key=lambda m: (usefulness(m.card, obs.hand), -hand_value(m.card)))

    def _wants_discard_top(self, obs: Observation) -> bool:
        top = obs.discard_top
        if not obs.opened[obs.player]:
            return True          # only legal before opening if it lets us open: always worth it
        fits_table = any(_fits_meld(top, list(cards), kind_) for _, _, kind_, cards in obs.table)
        return fits_table or usefulness(top, obs.hand) >= 2


def usefulness(card: Card, hand) -> int:
    """How much `card` helps the hand: neighbours for a set (same rank) or a run (same suit, close rank)."""
    if card.is_joker:
        return 100                                  # jokers fit anywhere (and cannot be discarded anyway)
    score = 0
    for other in hand:
        if other is card or other.is_joker:
            continue
        if other.rank == card.rank and other.suit != card.suit:
            score += 2                              # a set partner
        elif other.suit == card.suit and other.rank != card.rank:
            gap = _rank_gap(card.rank, other.rank)
            if gap == 1:
                score += 2                          # next to it in a run
            elif gap == 2:
                score += 1                          # one card missing in between
    return score


def _rank_gap(a: int, b: int) -> int:
    """Distance in a run; the Ace counts as 1 or as 14 (after the King)."""
    gaps = [abs(a - b)]
    if a == 1:
        gaps.append(abs(14 - b))
    if b == 1:
        gaps.append(abs(a - 14))
    return min(gaps)


def _fits_meld(card: Card, cards: list, kind_: str) -> bool:
    if kind_ == "set":
        return check_set(cards + [card]) is not None
    return check_run([card] + cards) is not None or check_run(cards + [card]) is not None


PLAYERS = {"random": RandomPlayer, "heuristic": HeuristicPlayer}
