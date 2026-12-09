import pytest

from rami.cards import Card, hand_value, make_deck, parse


def test_deck_has_108_cards():
    deck = make_deck()
    assert len(deck) == 108
    assert len(set(deck)) == 108                       # every physical card is unique
    assert sum(c.is_joker for c in deck) == 4


def test_two_copies_of_each_normal_card():
    deck = make_deck()
    sevens_of_hearts = [c for c in deck if c.rank == 7 and c.suit == "H"]
    assert len(sevens_of_hearts) == 2


def test_invalid_cards_are_rejected():
    with pytest.raises(ValueError):
        Card(14, "H")
    with pytest.raises(ValueError):
        Card(5, "X")
    with pytest.raises(ValueError):
        Card(0, "H")                                   # a joker has no suit


def test_hand_values():
    cards = parse("AH 7H 10S JC QD KS JK")
    assert [hand_value(c) for c in cards] == [10, 7, 10, 10, 10, 10, 10]


def test_printing():
    assert [str(c) for c in parse("AH 10S QD JK")] == ["A♥", "10♠", "Q♦", "🃏"]
