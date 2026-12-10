"""Finding melds in a hand: every valid meld (for legal_moves), and "can this hand open / go out?".

Two physical copies of the same card (the two 7♥) are interchangeable here: we work with the
card's "kind" (rank, suit) and pick real Card objects from the hand at the end.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from .cards import SUITS, Card
from .fastsearch import FastTables
from .melds import MAX_JOKERS_IN_A_ROW, check_meld

JOKER_KIND = (0, None)


def kind(card: Card) -> tuple:
    return (card.rank, card.suit)


def all_melds(hand: list[Card]) -> list[tuple[Card, ...]]:
    """Every valid meld that can be made from `hand`, in table order, without duplicates.

    "Valid" only means a valid run or set; game rules (opening, keeping a card) are checked by the engine.
    """
    return [m for m, _ in melds_with_values(hand)]


def melds_with_values(hand: list[Card]) -> list[tuple[tuple[Card, ...], int]]:
    """Like all_melds, with each meld's value (checked once, so callers don't check it again)."""
    cards_of = {}                                   # kind -> list of real Card objects in the hand
    for c in hand:
        cards_of.setdefault(kind(c), []).append(c)
    jokers = cards_of.get(JOKER_KIND, [])
    melds: list[tuple[Card, ...]] = []

    # Sets: a choice of distinct suits for one rank, plus 0..n jokers.
    for rank in range(1, 14):
        suits = [s for s in SUITS if (rank, s) in cards_of]
        for k in range(1, len(suits) + 1):
            for chosen in combinations(suits, k):
                reals = [cards_of[(rank, s)][0] for s in chosen]
                for j in range(len(jokers) + 1):
                    if k + j >= 3:
                        melds.append(tuple(reals + jokers[:j]))

    # Runs: walk positions 1..14 (Ace = 1 or 14); each position is a real card or a joker.
    for suit in SUITS:
        for start in range(1, 13):
            _runs_from(suit, start, [], Counter(), 0, 0, 0, cards_of, jokers, melds)

    # A meld with 1 real card and 2 jokers can come from both loops: keep each table order once.
    unique = {tuple(kind(c) for c in m): m for m in melds}
    result = []
    for m in unique.values():
        meld = check_meld(list(m))
        if meld is not None:
            result.append((m, meld.value))
    return result


def _runs_from(suit, pos, cards, used, jokers_used, streak, reals, cards_of, jokers, out):
    if pos > 14:
        return
    rank = 1 if pos == 14 else pos
    real_kind = (rank, suit)
    # Option 1: the real card for this position.
    if used[real_kind] < len(cards_of.get(real_kind, [])):
        card = cards_of[real_kind][used[real_kind]]
        used[real_kind] += 1
        _emit_and_continue(suit, pos, cards + [card], used, jokers_used, 0, reals + 1, cards_of, jokers, out)
        used[real_kind] -= 1
    # Option 2: a joker for this position.
    if jokers_used < len(jokers) and streak < MAX_JOKERS_IN_A_ROW:
        card = jokers[jokers_used]
        _emit_and_continue(suit, pos, cards + [card], used, jokers_used + 1, streak + 1, reals, cards_of,
                           jokers, out)


def _emit_and_continue(suit, pos, cards, used, jokers_used, streak, reals, cards_of, jokers, out):
    if len(cards) >= 3 and reals >= 1:
        out.append(tuple(cards))
    _runs_from(suit, pos + 1, cards, used, jokers_used, streak, reals, cards_of, jokers, out)


# ---------- search: can these cards open, or go out? ----------

class MeldSearch:
    """Answers questions about one set of cards. Results are cached, so ask many questions of one search.

    Speed (DECISIONS.md, BENCHMARKS.md): the cards are stored as a tuple of counts, one slot per kind
    in the hand (e.g. (1, 2, 0, 1) = one joker, two 5♥, no 6♥, one 7♥). A meld is a tuple of the same
    shape, so "does it fit?" and "what is left?" are cheap tuple operations, and the tuples are
    the keys of the caches.
    """

    def __init__(self, cards: list[Card]):
        self.cards = list(cards)
        counts = Counter(kind(c) for c in self.cards)
        self.kinds = sorted(counts, key=_sort_key)            # jokers first, then by rank and suit
        index = {k: i for i, k in enumerate(self.kinds)}
        self.start = tuple(counts[k] for k in self.kinds)
        self.joker_slot = index.get(JOKER_KIND)

        self.melds = []                                       # (count vector, value)
        self.sequences = []                                   # the kinds of each meld, in table order
        for m, value in melds_with_values(self.cards):
            vector = [0] * len(self.kinds)
            for c in m:
                vector[index[kind(c)]] += 1
            self.melds.append((tuple(vector), value))
            self.sequences.append(tuple(kind(c) for c in m))
        # For each kind: the melds that use it (the searches always decide about the first card left).
        self.melds_with = [[j for j, (v, _) in enumerate(self.melds) if v[i]] for i in range(len(self.kinds))]
        self._best_memo: dict = {}
        self._cover_memo: dict = {}
        # The same two searches, compiled with Numba (rami/fastsearch.py). The Python versions below
        # (_best, _cover) stay as the reference the tests compare against.
        self.fast = FastTables(self.start, [v for v, _ in self.melds], [value for _, value in self.melds])
        self.meld_codes = [int(c) for c in self.fast.meld_codes]

    # ----- questions -----

    def openings(self, needed: int, first_lap: bool):
        """Yield every way to open: a tuple of melds (each a tuple of Cards from the hand) that either
        - is worth `needed` or more and keeps a card to discard (2 cards on the first lap), or
        - leaves exactly one card, so the player goes out (not on the first lap).
        """
        yield from self._openings_from(0, self.start, self.fast.code(self.start), [], 0, needed, first_lap)

    def can_open(self, needed: int, first_lap: bool) -> bool:
        """Can disjoint melds worth `needed` or more be put down, keeping a card to discard?"""
        for slot, k in enumerate(self.kinds):
            if k != JOKER_KIND:
                # On the first lap the player may not go out, so one more card must stay in hand.
                rest = self.fast.code(self.start) - int(self.fast.strides[slot])
                if self.fast.best(rest, first_lap) >= needed:
                    return True
        return False

    def can_go_out(self) -> bool:
        """Can every card but one be melded (going out with the whole hand; the last card may be a joker)?"""
        return self.fast.cover(self.fast.code(self.start), 1)

    # ----- searches -----

    def _openings_from(self, i, left, code, chosen, total, needed, first_lap):
        cards_left = sum(left)
        jokers_left = left[self.joker_slot] if self.joker_slot is not None else 0
        # We need a card to discard: a non-joker, or any single last card (going out, even a joker).
        if chosen and (cards_left > jokers_left or cards_left == 1):
            opens = total >= needed and (cards_left >= 2 or not first_lap)
            goes_out = cards_left == 1 and not first_lap
            if opens or goes_out:
                yield self._cards_for(chosen)
        # Prune: stop if no extra melds can reach `needed`, and going out is impossible too.
        if total + self.fast.best(code, False) < needed and (first_lap or not self.fast.cover(code, 1)):
            return
        for j in range(i, len(self.melds)):
            vector, value = self.melds[j]
            if _fits(vector, left):
                yield from self._openings_from(j + 1, _minus(left, vector), code - self.meld_codes[j],
                                               chosen + [j], total + value, needed, first_lap)

    # ----- reference versions in plain Python (tests compare the Numba versions against these) -----

    def _best(self, left: tuple, must_leave_one: bool) -> int:
        """Highest total value of disjoint melds from `left` (-1 if impossible because a card must stay)."""
        key = (left, must_leave_one)
        if key in self._best_memo:
            return self._best_memo[key]
        first = _first_slot(left)
        if first is None:
            result = -1 if must_leave_one else 0
        else:
            # Either the first card stays in hand ...
            result = self._best(_minus_one(left, first), False)
            # ... or it goes into a meld.
            for j in self.melds_with[first]:
                vector, value = self.melds[j]
                if _fits(vector, left):
                    sub = self._best(_minus(left, vector), must_leave_one)
                    if sub >= 0 and value + sub > result:
                        result = value + sub
        self._best_memo[key] = result
        return result

    def _cover(self, left: tuple, leave: int) -> bool:
        """Can melds take every card of `left` except exactly `leave` cards (0 or 1)?"""
        key = (left, leave)
        if key in self._cover_memo:
            return self._cover_memo[key]
        first = _first_slot(left)
        if first is None:
            result = leave == 0
        else:
            # The first card is either the one left over, or part of a meld.
            result = (leave == 1 and self._cover(_minus_one(left, first), 0)) or any(
                _fits(self.melds[j][0], left) and self._cover(_minus(left, self.melds[j][0]), leave)
                for j in self.melds_with[first])
        self._cover_memo[key] = result
        return result

    def _cards_for(self, chosen: list[int]) -> tuple:
        """Turn meld indexes into real Cards, using each physical card only once."""
        pools = {}
        for c in self.cards:
            pools.setdefault(kind(c), []).append(c)
        return tuple(tuple(pools[k].pop(0) for k in self.sequences[j]) for j in chosen)


# ---------- count-vector helpers ----------

def _sort_key(k: tuple) -> tuple:
    return (k[0], k[1] or "")


def _fits(vector: tuple, left: tuple) -> bool:
    return all(v <= n for v, n in zip(vector, left))


def _minus(left: tuple, vector: tuple) -> tuple:
    return tuple(n - v for n, v in zip(left, vector))


def _minus_one(left: tuple, slot: int) -> tuple:
    return left[:slot] + (left[slot] - 1,) + left[slot + 1:]


def _first_slot(left: tuple) -> int | None:
    for i, n in enumerate(left):
        if n:
            return i
    return None
