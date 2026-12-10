from hypothesis import given, settings, strategies as st

from rami.cards import make_deck, parse
from rami.meldgen import MeldSearch, all_melds, kind
from rami.melds import check_meld


def kinds(meld):
    return tuple(kind(c) for c in meld)


def test_finds_runs_and_sets():
    found = {kinds(m) for m in all_melds(parse("5H 6H 7H 8H 7D 7C"))}
    assert kinds(parse("5H 6H 7H")) in found
    assert kinds(parse("5H 6H 7H 8H")) in found
    assert kinds(parse("6H 7H 8H")) in found
    assert kinds(parse("7H 7D 7C")) in found
    assert len(found) == 4


def test_jokers_fill_gaps_and_ends():
    assert {kinds(m) for m in all_melds(parse("5H 7H JK"))} == {kinds(parse("5H JK 7H"))}
    found = {kinds(m) for m in all_melds(parse("5H 6H JK"))}
    assert {kinds(parse("JK 5H 6H")), kinds(parse("5H 6H JK"))} <= found


def test_high_and_low_ace():
    found = {kinds(m) for m in all_melds(parse("AH 2H 3H QH KH AH"))}
    assert kinds(parse("AH 2H 3H")) in found
    assert kinds(parse("QH KH AH")) in found


def test_can_open():
    search = MeldSearch(parse("KH KD KC QH QD QC 9S 9D 9H 2C 4D"))   # 30 + 30 + 27 = 87
    assert search.can_open(71, first_lap=False)
    assert search.can_open(87, first_lap=False)
    assert not search.can_open(88, first_lap=False)


def test_can_go_out():
    assert MeldSearch(parse("5H 6H 7H 8H 9C")).can_go_out()
    assert not MeldSearch(parse("5H 6H 7H 8H 9C 2D")).can_go_out()


DECK = make_deck()


@settings(max_examples=150, deadline=None)
@given(st.lists(st.sampled_from(DECK), min_size=1, max_size=16, unique=True))
def test_numba_search_agrees_with_python(hand):
    search = MeldSearch(hand)
    left = search.start
    for leave in (False, True):
        assert search.fast.best(search.fast.code(left), leave) == search._best(left, leave)
    for leave in (0, 1):
        assert search.fast.cover(search.fast.code(left), leave) == search._cover(left, leave)


@settings(max_examples=50, deadline=None)
@given(st.lists(st.sampled_from(DECK), min_size=0, max_size=15, unique=True))
def test_every_generated_meld_is_valid_and_from_the_hand(hand):
    for meld in all_melds(hand):
        assert check_meld(list(meld)) is not None
        assert all(c in hand for c in meld)
        assert len(set(meld)) == len(meld)            # no physical card used twice
