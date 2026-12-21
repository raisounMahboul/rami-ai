"""How many cards does the whole hand still miss to finish? (Rayen's idea, 2026-12-21; Mahjong players call it shanten)

After the throw, all the cards that are left must fit into melds: 14 cards before opening, so 4+4+3+3, 5+3+3+3 or 5+5+4,
but not 3+3+3+3 or 4+4+4. A plus card has its place on the table, so it needs no meld: 3+3+3+3 and 2 plus cards is fine.

missing_after(hand, table, unseen) tries the ways to arrange the hand and says, for each card that can be thrown,
how many cards are still missing. The best throws have the smallest number.

Simplified: a joker counts as one missing card found; a single card counts as the start of some meld; a card can only be
waited for if a copy is still unseen, but two melds may wait for the same copy.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np
from numba import njit

from .cards import SUITS
from .hints import _positions, _rank
from .players import _fits_meld


def missing_after(hand, table_melds, unseen) -> dict:
    """table_melds: as in Observation.table. Returns {(rank, suit): cards missing after throwing it}. Jokers are not in the answer (they cannot be thrown)."""
    held = Counter((c.rank, c.suit) for c in hand if not c.is_joker)
    kinds = list(held)
    bit = {k: 1 << i for i, k in enumerate(kinds)}
    alive = lambda r, s: unseen[SUITS.index(s) * 13 + r - 1] > 0
    groups = {}                                             # cards used -> (smallest size, how far it can still grow)

    def add(mask: int, size: int, grow: int) -> None:
        old = groups.get(mask)
        if old is None or size < old[0] or size == old[0] and grow > old[1]:
            groups[mask] = (size, grow)

    for suit in SUITS:
        for size in (3, 4, 5):
            for low in range(1, 16 - size):
                run = [(_rank(p), suit) for p in range(low, low + size)]
                mine = [k for k in run if k in held]
                if len(mine) < 2 or not all(k in held or alive(*k) for k in run):
                    continue
                # a card I hold may be used elsewhere, while this run waits for its other copy
                for n in range(2, len(mine) + 1):
                    for chosen in combinations(mine, n):
                        if all(k in chosen or alive(*k) for k in mine):
                            add(sum(bit[k] for k in chosen), size, 2)
    for rank in range(1, 14):
        mine = [(rank, s) for s in SUITS if (rank, s) in held]
        for n in range(2, len(mine) + 1):
            for chosen in combinations(mine, n):
                others = sum((rank, s) not in chosen and alive(rank, s) for s in SUITS)
                if n + others >= 3:
                    add(sum(bit[k] for k in chosen), max(3, n), min(n + others, 4) - max(3, n))
    singles = {(c.rank, c.suit): c for c in hand if not c.is_joker}
    for k, card in singles.items():
        if any(_fits_meld(card, list(cards), kind) for _, _, kind, cards in table_melds):
            add(bit[k], 1, 0)

    target, jokers = len(hand) - 1, sum(c.is_joker for c in hand)
    order = sorted(groups.items(), key=lambda g: -bin(g[0]).count("1"))
    best = _best_used(np.array([m for m, _ in order], dtype=np.int64), np.array([s for _, (s, _) in order], dtype=np.int64),
                      np.array([g for _, (_, g) in order], dtype=np.int64), sum(bit.values()),
                      sum(b for k, b in bit.items() if held[k] > 1), len(kinds), target)
    return {k: target - min(target, int(best[i]) + jokers) for i, k in enumerate(kinds)}


@njit
def _count_bits(x):
    n = 0
    while x:
        x &= x - 1
        n += 1
    return n


@njit
def _best_used(masks, sizes, grows, one, two, kinds, target):
    """Tries every choice of groups that do not share a card. best[k] = most cards with a place when k is thrown.
    `one` has a bit for each card held at least once, `two` for each card held twice."""
    best = np.zeros(kinds, dtype=np.int64)
    n = len(masks)
    ones, twos = np.zeros(20, np.int64), np.zeros(20, np.int64)
    total, grow, used, nxt = np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64)
    ones[0], twos[0] = one, two
    depth, fresh = 0, True
    while depth >= 0:
        if fresh:
            room = target - total[depth]
            if room == 0 or room >= 3 or grow[depth] >= room:
                left = _count_bits(ones[depth]) + _count_bits(twos[depth]) - 1      # without the thrown card
                value = used[depth] + (min(room // 3, left) if room >= 3 else 0)    # single cards start the missing melds
                for k in range(kinds):
                    if ones[depth] >> k & 1 and value > best[k]:
                        best[k] = value
        g = nxt[depth]
        while g < n and (masks[g] & ~ones[depth] or total[depth] + sizes[g] > target):
            g += 1
        if g == n:
            depth -= 1
            fresh = False
            continue
        nxt[depth] = g + 1
        m = masks[g]
        ones[depth + 1] = (ones[depth] & ~m) | (twos[depth] & m)
        twos[depth + 1] = twos[depth] & ~m
        total[depth + 1], grow[depth + 1] = total[depth] + sizes[g], grow[depth] + grows[g]
        used[depth + 1] = used[depth] + _count_bits(m)
        nxt[depth + 1] = g if twos[depth] & m == m else g + 1                       # the same group again only with doubles
        depth += 1
        fresh = True
    return best
