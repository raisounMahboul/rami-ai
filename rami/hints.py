"""Hints for opening (DECISIONS.md, 2026-12-21: points hints + live cards, for run 8).

What a player works out in their head: "my combos are worth 45, I need 26 more, so I keep this card".
- meld_points:  the best total my melds can reach, now and after each possible discard;
- live_outs:    how many copies still in the game (not in my hand, on the table or in the discard pile)
                would complete a meld with this card and one other card of my hand. 0 = dead combo.
The network decides what to do with them; nothing here forces a move.
"""

from __future__ import annotations

from collections import Counter

from .cards import SUITS, Card
from .engine import OPENING_MINIMUM, Discard, Observation, _meld_search


def points_needed(obs: Observation) -> int:
    """What an opening must be worth now (71, or more than the latest opening)."""
    return OPENING_MINIMUM if obs.latest_opening is None else obs.latest_opening + 1


def meld_points(obs: Observation, moves: list) -> tuple[int, list[int]]:
    """(best meld points I can hold, points lost by each move). Only discards can lose points.
    While I hold a card to throw (15 cards), "best" is what remains after the best discard."""
    search = _meld_search(list(obs.hand))
    everything = search.fast.code(search.start)
    after = {}
    for i, move in enumerate(moves):
        if isinstance(move, Discard):
            slot = search.kinds.index((move.card.rank, move.card.suit))
            after[i] = search.fast.best(everything - int(search.fast.strides[slot]), False)
    best = max(after.values()) if after else search.fast.best(everything, False)
    return best, [best - after[i] if i in after else 0 for i in range(len(moves))]


def live_outs(card: Card, hand, unseen) -> int:
    """Live copies of cards that would complete a meld with `card` and one other card of the hand.
    unseen: copies I cannot see, per card index (encoding.unseen_counts)."""
    if card.is_joker:
        return 0
    needed = set()                                          # (rank, suit) that would complete a meld
    for other in hand:
        if other.is_joker or (other.rank, other.suit) == (card.rank, card.suit):
            continue
        if other.rank == card.rank:                         # a pair: any third suit
            needed.update((card.rank, s) for s in SUITS if s not in (card.suit, other.suit))
        elif other.suit == card.suit:
            for p in _positions(card.rank):
                for q in _positions(other.rank):
                    low, high = min(p, q), max(p, q)
                    if high - low == 1:                     # neighbours: the card before or after them
                        needed.update((_rank(r), card.suit) for r in (low - 1, high + 1) if 1 <= r <= 14)
                    elif high - low == 2:                   # one missing in the middle
                        needed.add((_rank(low + 1), card.suit))
    held = {(c.rank, c.suit) for c in hand}
    return int(sum(unseen[SUITS.index(s) * 13 + r - 1] for r, s in needed - held))


def long_run_cards(cards: list, hand, unseen) -> list[bool]:
    """Per card: is it needed for a run of 4 that misses at most one card, and that card is still in the game?
    Finishing takes 14 cards in melds, e.g. 4+4+3+3, so four melds of 3 are not enough (Rayen, 2026-12-21).
    A second identical card is not needed. Jokers in the hand are not counted."""
    held = Counter((c.rank, c.suit) for c in hand if not c.is_joker)
    needed = set()
    for suit in SUITS:
        for low in range(1, 12):                            # A 2 3 4 ... J Q K A
            run = [(_rank(p), suit) for p in range(low, low + 4)]
            missing = [k for k in run if not held[k]]
            if len(missing) <= 1 and all(unseen[SUITS.index(suit) * 13 + r - 1] > 0 for r, _ in missing):
                needed.update(run)
    return [held[(c.rank, c.suit)] == 1 and (c.rank, c.suit) in needed for c in cards]


def _positions(rank: int) -> tuple:
    return (1, 14) if rank == 1 else (rank,)                # the Ace is before the 2 and after the King


def _rank(position: int) -> int:
    return 1 if position == 14 else position


def outside_melds(hand) -> list[Card]:
    """The cards left when the melds worth the most points are set aside."""
    search = _meld_search(list(hand))
    fast, code = search.fast, search.fast.code(search.start)
    while fast.best(code, False) > 0:
        # take any meld that belongs to a best arrangement
        for j, (meld_code, value) in enumerate(zip(fast.meld_codes, fast.meld_values)):
            if _holds(fast, code, j) and int(value) + fast.best(code - int(meld_code), False) == fast.best(code, False):
                code -= int(meld_code)
                break
    left = Counter({k: _count(fast, code, i) for i, k in enumerate(search.kinds)})
    rest = []
    for card in hand:
        k = (card.rank, card.suit)
        if left[k] > 0:
            left[k] -= 1
            rest.append(card)
    return rest


def _count(fast, code: int, slot: int) -> int:
    return code // int(fast.strides[slot]) % int(fast.bases[slot])


def _holds(fast, code: int, j: int) -> bool:
    return all(_count(fast, code, int(fast.meld_slots[u])) >= fast.meld_need[u]
               for u in range(fast.meld_ptr[j], fast.meld_ptr[j + 1]))


def waiting_cards(cards: list, hand, unseen) -> list[tuple[int, bool]]:
    """Per card: (live cards that would complete a meld with it once my finished melds are set aside,
    True if I hold a second identical card that waits for the same thing)."""
    rest = outside_melds(hand)
    copies = Counter((c.rank, c.suit) for c in rest)
    return [(live_outs(c, rest, unseen), copies[(c.rank, c.suit)] > 1) for c in cards]
