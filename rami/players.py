"""Players: anything that picks a move from what it can see.

A player only ever gets `observe(seat)` and the list of legal moves, never the full GameState
(DECISIONS.md: "Hiding opponents' hands" = A).
"""

from __future__ import annotations

import random
from collections import Counter

from .cards import SUITS, Card, hand_value
from .engine import (MOVE_TYPES, AddToMeld, Discard, DrawDiscard, DrawStock, Observation, Open, PutMeld,
                     TakeJoker)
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
        return min(by_type[Discard], key=lambda m: self._discard_key(obs, m.card))

    def _discard_key(self, obs: Observation, card: Card) -> tuple:
        """Lowest key is thrown: fewest neighbours, then the most points."""
        return (usefulness(card, obs.hand), -hand_value(card))

    def _wants_discard_top(self, obs: Observation) -> bool:
        top = obs.discard_top
        if not obs.opened[obs.player]:
            return True          # only legal before opening if it lets us open: always worth it
        fits_table = any(_fits_meld(top, list(cards), kind_) for _, _, kind_, cards in obs.table)
        return fits_table or usefulness(top, obs.hand) >= 2


class EasyPlayer(HeuristicPlayer):
    """The Easy level of the web app: the heuristic with the mistakes of a beginner.

    - It often does not notice that it could go down for the first time.
    - It often throws a card without thinking.
    """

    name = "easy"
    overlooks = 0.6          # chance to miss an opening, each turn
    careless = 0.4           # chance to throw any allowed card

    def __init__(self) -> None:
        self.rng = random.Random(0)

    def start_round(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def choose(self, obs: Observation, legal_moves: list):
        discards = [m for m in legal_moves if isinstance(m, Discard)]
        if discards and any(isinstance(m, Open) for m in legal_moves) and self.rng.random() < self.overlooks:
            legal_moves = discards
        move = super().choose(obs, legal_moves)
        if isinstance(move, Discard) and len(obs.hand) > 1 and self.rng.random() < self.careless:
            return self.rng.choice(discards)
        return move


class StrongHeuristicPlayer(HeuristicPlayer):
    """Heuristic+ (DECISIONS.md, 2026-12-12): the heuristic plus two habits of a careful player.

    - Dead cards: a neighbour only counts if the meld can still be completed: the missing card is
      in my hand or still unseen (not all copies in the discard pile or on the table).
    - Don't feed the next player: avoid throwing a card close to (same rank, or same suit within 2)
      a card the next player took from the discard pile this round.
    Everything else is the heuristic.
    """

    name = "heuristic+"
    dead_cards = True        # count only neighbours whose meld can still be completed
    feed_weight = 3          # how strongly to avoid feeding the next player (0 = ignore)

    def _discard_key(self, obs: Observation, card: Card) -> tuple:
        score = live_usefulness(card, obs.hand, _unseen(obs)) if self.dead_cards else usefulness(card, obs.hand)
        if self.feed_weight:
            score += self.feed_weight * _close_to_next_players_takes(card, obs)
        return (score, -hand_value(card))


class _DeadCardsOnly(StrongHeuristicPlayer):
    name, feed_weight = "h+dead", 0


class _FeedOnly(StrongHeuristicPlayer):
    name, dead_cards, feed_weight = "h+feed", False, 3


class _FeedLight(StrongHeuristicPlayer):
    name, dead_cards, feed_weight = "h+feed1", False, 1


def _unseen(obs: Observation) -> Counter:
    """Copies of each (rank, suit) I cannot see: 2 minus my hand, the table, the discard pile."""
    seen = Counter((c.rank, c.suit) for c in obs.hand if not c.is_joker)
    seen.update((c.rank, c.suit) for _, _, _, cards in obs.table for c in cards if not c.is_joker)
    seen.update((c.rank, c.suit) for c in obs.discard_pile if not c.is_joker)
    return Counter({(r, s): 2 - seen[(r, s)] for r in range(1, 14) for s in SUITS})


def live_usefulness(card: Card, hand, unseen: Counter) -> int:
    """Like usefulness, but a neighbour only counts if the meld can still be completed."""
    if card.is_joker:
        return 100
    have = Counter((c.rank, c.suit) for c in hand if not c.is_joker)
    available = lambda rank, suit: have[(rank, suit)] > 0 or unseen[(rank, suit)] > 0
    score = 0
    for other in hand:
        if other is card or other.is_joker:
            continue
        if other.rank == card.rank and other.suit != card.suit:
            # a set needs a third suit of this rank
            if any(available(card.rank, s) for s in SUITS if s not in (card.suit, other.suit)):
                score += 2
        elif other.suit == card.suit and other.rank != card.rank:
            gap = _rank_gap(card.rank, other.rank)
            low, high = sorted((card.rank, other.rank))
            if gap == 1:                                # needs the card below or above the pair
                ends = [r for r in (low - 1, high + 1) if 1 <= r <= 13] + ([1] if high == 13 else [])
                if any(available(r, card.suit) for r in ends):
                    score += 2
            elif gap == 2:                              # needs the card in between
                middle = 13 if {low, high} == {1, 12} else low + 1
                if available(middle, card.suit):
                    score += 1
    return score


def _close_to_next_players_takes(card: Card, obs: Observation) -> bool:
    if card.is_joker:
        return False
    nxt = (obs.player + 1) % len(obs.hand_sizes)
    took = [c for player, move_type, cards in obs.history
            if player == nxt and move_type == MOVE_TYPES.index(DrawDiscard) for c in cards]
    return any(not t.is_joker and (t.rank == card.rank or (t.suit == card.suit and _rank_gap(t.rank, card.rank) <= 2))
               for t in took)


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


PLAYERS = {"random": RandomPlayer, "easy": EasyPlayer, "heuristic": HeuristicPlayer, "heuristic+": StrongHeuristicPlayer,
           "h+dead": _DeadCardsOnly, "h+feed": _FeedOnly, "h+feed1": _FeedLight}
