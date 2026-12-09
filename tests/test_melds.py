from hypothesis import given, strategies as st

from rami.cards import make_deck, parse
from rami.melds import can_open, check_meld, check_run, check_set


# ---------- runs ----------

def test_simple_run():
    meld = check_run(parse("7H 8H 9H 10H"))
    assert meld is not None and meld.value == 34


def test_run_needs_three_cards():
    assert check_run(parse("7H 8H")) is None


def test_run_needs_one_suit():
    assert check_run(parse("7H 8D 9H")) is None


def test_run_needs_order():
    assert check_run(parse("7H 9H 8H")) is None


def test_joker_counts_as_the_card_it_replaces():
    meld = check_run(parse("5H 6H JK"))                # joker = 7♥
    assert meld.value == 5 + 6 + 7


def test_joker_in_the_middle():
    assert check_run(parse("5H JK 7H")).value == 18


def test_two_jokers_in_a_row_allowed_three_not():
    assert check_run(parse("5H JK JK 8H")) is not None
    assert check_run(parse("5H JK JK JK 9H")) is None


def test_one_real_card_is_enough():
    assert check_run(parse("JK JK 7H")) is not None


def test_low_ace():
    assert check_run(parse("AH 2H 3H")).value == 1 + 2 + 3


def test_high_ace():
    assert check_run(parse("QH KH AH")).value == 10 + 10 + 10


def test_ace_cannot_be_in_the_middle():
    assert check_run(parse("KH AH 2H")) is None
    assert check_run(parse("JK AH 2H")) is None        # the joker would have to be a K


# ---------- sets ----------

def test_simple_set():
    assert check_set(parse("7H 7D 7C")).value == 21


def test_set_no_duplicate_suits():
    assert check_set(parse("7H 7D 7H")) is None        # two 7♥ from the two decks


def test_set_same_rank_only():
    assert check_set(parse("7H 8D 7C")) is None


def test_set_with_jokers():
    assert check_set(parse("7H 7D 7C 7S JK")).value == 35


def test_aces_in_a_set_are_worth_10():
    assert check_set(parse("AH AD AC")).value == 30


# ---------- opening ----------

def test_first_opening_needs_71():
    seventy = [check_meld(parse("10H JH QH KH")), check_meld(parse("10D 10C 10S"))]   # 40 + 30 = 70
    assert not can_open(seventy, latest_opening=None)
    seventy_six = seventy + [check_meld(parse("AD 2D 3D"))]                           # + 6 = 76
    assert can_open(seventy_six, latest_opening=None)


def test_later_opening_must_beat_the_latest_by_one():
    melds = [check_meld(parse("10H JH QH KH AH")), check_meld(parse("9D 9C 9S 9H JK"))]  # 50 + 45 = 95
    assert can_open(melds, latest_opening=94)
    assert not can_open(melds, latest_opening=95)


# ---------- property test: never crashes, values are sane ----------

DECK = make_deck()


@given(st.lists(st.sampled_from(DECK), min_size=0, max_size=14, unique=True))
def test_any_cards_give_a_valid_meld_or_none(cards):
    meld = check_meld(cards)
    if meld is not None:
        assert len(meld.cards) >= 3
        assert any(not c.is_joker for c in meld.cards)
        assert 3 <= meld.value <= 14 * 10
