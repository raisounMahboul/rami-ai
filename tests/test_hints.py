from types import SimpleNamespace

import numpy as np

from rami.cards import SUITS, parse
from rami.engine import Discard
from rami.hints import live_outs, meld_points, points_needed


def _unseen(**changes):
    counts = np.full(53, 2.0)
    for name, n in changes.items():
        card = parse(name[1:])[0]                          # keyword names cannot start with a digit: _9H
        counts[SUITS.index(card.suit) * 13 + card.rank - 1] = n
    return counts


def _outs(card, hand, unseen):
    cards = parse(hand)
    return live_outs(next(c for c in cards if (c.rank, c.suit) == (parse(card)[0].rank, parse(card)[0].suit)),
                     cards, unseen)


def test_live_outs_for_runs_and_dead_cards():
    assert _outs("7H", "7H 8H KS", _unseen()) == 4                     # 6H and 9H, two copies each
    assert _outs("7H", "7H 8H KS", _unseen(_6H=0, _9H=1)) == 1         # one live copy left
    assert _outs("7H", "7H 9H KS", _unseen(_8H=0)) == 0                # the middle card is dead
    assert _outs("KS", "7H 8H KS", _unseen()) == 0                     # no partner at all


def test_live_outs_for_sets_and_the_ace():
    assert _outs("7H", "7H 7S", _unseen()) == 4                        # 7D and 7C
    assert _outs("AH", "AH KH", _unseen()) == 2                        # only QH: nothing after the Ace
    assert _outs("AH", "AH 2H", _unseen()) == 2                        # only 3H: nothing before the Ace


def test_meld_points_lost_by_each_discard():
    hand = parse("10H JH QH 2C 5D")
    moves = [Discard(c) for c in hand]
    best, lost = meld_points(SimpleNamespace(hand=tuple(hand)), moves)
    assert best == 30
    assert lost == [30, 30, 30, 0, 0]                                  # breaking the run costs it all
    best, lost = meld_points(SimpleNamespace(hand=tuple(hand)), [])
    assert (best, lost) == (30, [])


def test_points_needed_follows_the_latest_opening():
    assert points_needed(SimpleNamespace(latest_opening=None)) == 71
    assert points_needed(SimpleNamespace(latest_opening=80)) == 81
