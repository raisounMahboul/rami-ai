from types import SimpleNamespace

import pytest

from rami.cards import parse
from rami.engine import Discard, DrawDiscard, DrawStock, Open
from rami.evaluate import play_round
from rami.guide import MAX_WAIT
from rami.patient import PatientPlayer
from rami.players import HeuristicPlayer

# 13 cards in melds (7-8-9 of hearts, 10-J-Q-K of spades, 5 5 5, K K K) + two useless cards
CLOSE = "7H 8H 9H 10S JS QS KS 5H 5D 5C KH KD KC 2D 3C"


def _obs(hand=CLOSE, discard_pile="", sizes=(15, 14, 14, 14), phase="play", **extra):
    cards, pile = tuple(parse(hand)), tuple(parse(discard_pile))
    return SimpleNamespace(player=0, hand=cards, hand_sizes=sizes, table=(), opened=(False,) * 4, first_lap=False,
                           discard_pile=pile, discard_top=pile[-1] if pile else None, history=(), phase=phase,
                           latest_opening=None, **extra)


def _moves(obs):
    melds = (parse("7H 8H 9H"), parse("10S JS QS KS"), parse("5H 5D 5C"), parse("KH KD KC"))
    return [Open(tuple(map(tuple, melds)))] + [Discard(c) for c in obs.hand]


def _choice(obs):
    return PatientPlayer().choose(obs, _moves(obs))


def test_waits_when_one_card_away_and_throws_a_useless_card():
    move = _choice(_obs())
    assert isinstance(move, Discard) and move.card in parse("2D 3C")


def test_opens_when_the_cards_it_needs_are_dead():
    # every card that could join a meld or a leftover card is in the discard pile
    dead = "6H 6H 10H 10H 9S 9S AS AS 5S 5S KS AD AD 3D 3D 2H 2H 2S 2S 2C 2C 3H 3H 3S 3S 4C 4C 4D 4D AC AC"
    assert isinstance(_choice(_obs(discard_pile=dead)), Open)


def test_opens_when_another_player_is_almost_finished():
    assert isinstance(_choice(_obs(sizes=(15, 14, 3, 14))), Open)


def test_opens_when_the_hand_is_not_close_to_finishing():
    hand = "10H JH QH KH 10S JS QS KS 2D 4C 6D 8C 5S 3H AC"
    obs = _obs(hand)
    opening = Open((tuple(parse("10H JH QH KH")), tuple(parse("10S JS QS KS"))))
    assert PatientPlayer().choose(obs, [opening] + [Discard(c) for c in obs.hand]) == opening


def test_waits_at_most_three_turns():
    player = PatientPlayer()
    kinds = [type(player.choose(o, _moves(o))) for o in [_obs()] * (MAX_WAIT + 1)]
    assert kinds == [Discard] * MAX_WAIT + [Open]
    player.start_round(1)
    assert isinstance(player.choose(_obs(), _moves(_obs())), Discard)      # a new round starts from zero


@pytest.mark.parametrize("top, expected", [("10H", DrawDiscard), ("2S", DrawStock)])
def test_while_waiting_takes_the_discard_card_only_to_go_out(top, expected):
    player = PatientPlayer()
    player.choose(_obs(), _moves(_obs()))
    obs = _obs(CLOSE.replace(" 3C", ""), discard_pile=top, sizes=(14,) * 4, phase="draw")
    assert isinstance(player.choose(obs, [DrawStock(), DrawDiscard()]), expected)


def test_plays_only_legal_full_rounds():
    for i in range(4):
        result = play_round([PatientPlayer(), HeuristicPlayer(), PatientPlayer(), HeuristicPlayer()], i)
        assert not result.stuck
