"""The numeric core of the meld search, compiled to machine code with Numba (DECISIONS.md: D = Numba).

Numba only understands numbers and arrays, so a hand is one integer, its "code":
the counts of each kind written in a mixed-radix number. Example with 3 kinds whose counts are
at most (1, 2, 1): strides are (1, 2, 6) and the code of counts (1, 2, 0) is 1*1 + 2*2 + 0*6 = 5.
Taking a meld out of the hand is a subtraction of the meld's code.

No disk cache (cache=True): with Numba 0.68.1 on Python 3.15, loading these recursive functions
from the cache crashed the process with an access violation (LOG.md). Each process compiles once instead.

A meld is described by "CSR" arrays (compressed rows): slots[ptr[j]:ptr[j+1]] are the kinds
meld j uses, need[...] how many of each.
"""

from __future__ import annotations

import numpy as np
from numba import njit

UNKNOWN = -2


@njit
def _count(code, strides, bases, slot):
    return (code // strides[slot]) % bases[slot]


@njit
def _first_slot(code, strides, bases):
    for i in range(strides.shape[0]):
        if _count(code, strides, bases, i) > 0:
            return i
    return -1


@njit
def _fits(code, j, strides, bases, meld_ptr, meld_slots, meld_need):
    for u in range(meld_ptr[j], meld_ptr[j + 1]):
        if _count(code, strides, bases, meld_slots[u]) < meld_need[u]:
            return False
    return True


@njit
def best(code, leave, memo, strides, bases, meld_codes, meld_values, meld_ptr, meld_slots, meld_need,
         with_ptr, with_list):
    """Highest value of disjoint melds in `code`; -1 if impossible when one card must stay (leave=1)."""
    known = memo[code, leave]
    if known != UNKNOWN:
        return known
    first = _first_slot(code, strides, bases)
    if first == -1:
        result = -1 if leave == 1 else 0
    else:
        # Either the first card stays in hand ...
        result = best(code - strides[first], 0, memo, strides, bases, meld_codes, meld_values, meld_ptr,
                      meld_slots, meld_need, with_ptr, with_list)
        # ... or it goes into a meld.
        for t in range(with_ptr[first], with_ptr[first + 1]):
            j = with_list[t]
            if _fits(code, j, strides, bases, meld_ptr, meld_slots, meld_need):
                sub = best(code - meld_codes[j], leave, memo, strides, bases, meld_codes, meld_values,
                           meld_ptr, meld_slots, meld_need, with_ptr, with_list)
                if sub >= 0 and meld_values[j] + sub > result:
                    result = meld_values[j] + sub
    memo[code, leave] = result
    return result


@njit
def cover(code, leave, memo, strides, bases, meld_codes, meld_ptr, meld_slots, meld_need, with_ptr, with_list):
    """1 if melds can take every card of `code` except exactly `leave` cards (0 or 1), else 0."""
    known = memo[code, leave]
    if known != UNKNOWN:
        return known
    first = _first_slot(code, strides, bases)
    result = 0
    if first == -1:
        result = 1 if leave == 0 else 0
    else:
        # The first card is either the one left over ...
        if leave == 1 and cover(code - strides[first], 0, memo, strides, bases, meld_codes, meld_ptr,
                                meld_slots, meld_need, with_ptr, with_list) == 1:
            result = 1
        else:
            # ... or part of a meld.
            for t in range(with_ptr[first], with_ptr[first + 1]):
                j = with_list[t]
                if _fits(code, j, strides, bases, meld_ptr, meld_slots, meld_need):
                    if cover(code - meld_codes[j], leave, memo, strides, bases, meld_codes, meld_ptr,
                             meld_slots, meld_need, with_ptr, with_list) == 1:
                        result = 1
                        break
    memo[code, leave] = result
    return result


class FastTables:
    """The arrays Numba needs for one hand, plus the two caches (memo tables)."""

    def __init__(self, start: tuple, meld_vectors: list[tuple], meld_values: list[int]):
        bases = np.array([n + 1 for n in start], dtype=np.int64)
        strides = np.ones(len(start), dtype=np.int64)
        for i in range(1, len(start)):
            strides[i] = strides[i - 1] * bases[i - 1]
        self.strides, self.bases = strides, bases
        size = int(strides[-1] * bases[-1]) if len(start) else 1

        ptr, slots, need, codes = [0], [], [], []
        with_kind = [[] for _ in start]
        for j, vector in enumerate(meld_vectors):
            for i, n in enumerate(vector):
                if n:
                    slots.append(i)
                    need.append(n)
                    with_kind[i].append(j)
            ptr.append(len(slots))
            codes.append(sum(n * int(s) for n, s in zip(vector, strides)))
        with_ptr, with_list = [0], []
        for js in with_kind:
            with_list += js
            with_ptr.append(len(with_list))

        as_array = lambda xs: np.array(xs, dtype=np.int64)  # noqa: E731
        self.meld_codes, self.meld_values = as_array(codes), as_array(meld_values)
        self.meld_ptr, self.meld_slots, self.meld_need = as_array(ptr), as_array(slots), as_array(need)
        self.with_ptr, self.with_list = as_array(with_ptr), as_array(with_list)
        # Small integer types: values are at most 16 cards x 10 points, so int16 is enough and
        # filling the tables is faster than with int64.
        self.best_memo = np.full((size, 2), UNKNOWN, dtype=np.int16)
        self.cover_memo = np.full((size, 2), UNKNOWN, dtype=np.int8)

    def code(self, counts: tuple) -> int:
        return sum(n * int(s) for n, s in zip(counts, self.strides))

    def best(self, code: int, must_leave_one: bool) -> int:
        return int(best(code, int(must_leave_one), self.best_memo, self.strides, self.bases, self.meld_codes,
                        self.meld_values, self.meld_ptr, self.meld_slots, self.meld_need,
                        self.with_ptr, self.with_list))

    def cover(self, code: int, leave: int) -> bool:
        return cover(code, leave, self.cover_memo, self.strides, self.bases, self.meld_codes, self.meld_ptr,
                     self.meld_slots, self.meld_need, self.with_ptr, self.with_list) == 1
