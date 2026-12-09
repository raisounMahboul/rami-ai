"""Checking melds (runs and sets) and counting their points. Rules: see RULES.md, sections 4-6."""

from dataclasses import dataclass

from .cards import Card

OPENING_MINIMUM = 71
MAX_JOKERS_IN_A_ROW = 2


@dataclass(frozen=True)
class Meld:
    kind: str           # "run" or "set"
    cards: tuple        # the cards, in the order they lie on the table
    value: int          # points this meld counts toward an opening


def position_value(position: int) -> int:
    """Points for a position in a run: 1 = low Ace, 2-10 = face value, 11-13 = J/Q/K, 14 = high Ace."""
    if position == 1:
        return 1
    if position <= 10:
        return position
    return 10


def check_run(cards: list[Card]) -> Meld | None:
    """A run: 3+ cards of one suit in order. Jokers fill gaps. Returns None if not valid.

    The cards must be given in table order, so we know which card each joker replaces.
    Positions go from 1 (low Ace) to 14 (high Ace): K A 2 is impossible.
    """
    if len(cards) < 3:
        return None
    real = [(i, c) for i, c in enumerate(cards) if not c.is_joker]
    if not real:
        return None                                   # needs at least 1 real card
    if len({c.suit for _, c in real}) != 1:
        return None                                   # one suit only
    if _longest_joker_streak(cards) > MAX_JOKERS_IN_A_ROW:
        return None

    first_index, first_card = real[0]
    # An Ace can be low (1) or high (14), so it gives two possible starting points.
    rank_options = [1, 14] if first_card.rank == 1 else [first_card.rank]
    for first_position in rank_options:
        start = first_position - first_index          # position of cards[0]
        end = start + len(cards) - 1
        if start < 1 or end > 14:
            continue
        if all(_fits(c, start + i) for i, c in real):
            value = sum(position_value(start + i) for i in range(len(cards)))
            return Meld("run", tuple(cards), value)
    return None


def check_set(cards: list[Card]) -> Meld | None:
    """A set: 3+ cards of the same rank, each suit at most once, plus any number of jokers."""
    if len(cards) < 3:
        return None
    real = [c for c in cards if not c.is_joker]
    if not real:
        return None
    if len({c.rank for c in real}) != 1:
        return None                                   # all the same rank
    if len({c.suit for c in real}) != len(real):
        return None                                   # no duplicate suits (no 7♥ 7♥)
    rank = real[0].rank
    per_card = 10 if rank == 1 or rank >= 11 else rank   # Ace in a set = 10
    return Meld("set", tuple(cards), per_card * len(cards))


def check_meld(cards: list[Card]) -> Meld | None:
    """Returns the meld if the cards form a valid run or set, otherwise None."""
    return check_run(cards) or check_set(cards)


def can_open(melds: list[Meld], latest_opening: int | None) -> bool:
    """Opening rule: at least 71 points, or 1 more than the latest opening on the table."""
    total = sum(m.value for m in melds)
    needed = OPENING_MINIMUM if latest_opening is None else latest_opening + 1
    return total >= needed


def _fits(card: Card, position: int) -> bool:
    if card.rank == 1:
        return position in (1, 14)
    return card.rank == position


def _longest_joker_streak(cards: list[Card]) -> int:
    longest = current = 0
    for c in cards:
        current = current + 1 if c.is_joker else 0
        longest = max(longest, current)
    return longest
