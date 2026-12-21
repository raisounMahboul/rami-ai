from rami.cards import SUITS
from rami.encoding import unseen_counts
from rami.engine import Discard
from rami.hints import long_run_cards, outside_melds
from rami.spare import spare_flags, useless_doubles, useless_doubles
from tests.test_patient import _obs

AI_1 = "7C 9C JC 3D 4H 9H QH 3S 4S 5S 5S 8S 10S QS AD"          # Rayen's examples, round 8 of 2026-12-21
AI_3 = "5C 7C 8C 10C 9D QD KD 5H 10H JH QH KH 2S 6S 2D"


def _spare(text):
    obs = _obs(text)
    discards = [Discard(c) for c in obs.hand]
    return {str(m.card) for m, spare in zip(discards, spare_flags(obs, discards)) if spare}


def test_cards_outside_the_best_melds():
    assert [str(c) for c in outside_melds(_obs("3S 4S 5S 5S 8S KD").hand)] in (["5♠", "8♠", "K♦"],)
    assert outside_melds(_obs("3S 4S 5S 7H 7D JK").hand) == []


def test_rayens_two_examples():
    assert "5♠" in _spare(AI_1) and "A♦" not in _spare(AI_1)     # the second 5♠ is spare, A♦ waits for 2♦
    assert "6♠" in _spare(AI_3) and "2♦" not in _spare(AI_3)


def test_the_second_of_two_identical_cards_is_spare():
    obs = _obs("7C 9C JC 3D 4H 9H 9H QH 3S 4S 5S 5S 8S 10S QS")      # Rayen: "forgot about the double 5 and the double 9"
    discards = [Discard(c) for c in obs.hand]
    plain, doubles = ({str(m.card) for m, s in zip(discards, spare_flags(obs, discards, d)) if s} for d in (False, True))
    assert doubles == plain | {"9♥"} and {"5♠", "4♥"} <= plain and "8♠" not in doubles


def test_a_double_is_kept_when_it_waits_for_its_own_meld():
    # Rayen: 4 5 6 uses one 5♠, the other 5♠ waits with 5♥ for a third 5
    obs = _obs("4S 5S 6S 5S 5H 9D KC")
    discards = [Discard(c) for c in obs.hand]
    spare = {str(m.card) for m, s in zip(discards, spare_flags(obs, discards, doubles=True)) if s}
    assert spare == {"9♦", "K♣"}


def test_a_useless_double_is_one_that_waits_twice_for_the_same_card():
    # Rayen, hand 3 of the portfolio page: throw the second 7♥, keep the second 10♣ (it waits with 10♥)
    obs = _obs("9S 2H 7H 7H 10H QH 4C 8C 9C 10C 10C QC 2D 7D 8D")
    discards = [Discard(c) for c in obs.hand]
    assert {str(m.card) for m, d in zip(discards, useless_doubles(obs, discards)) if d} == {"7♥"}


def test_cards_for_a_run_of_four_are_found():
    # Rayen, hand 2 of the portfolio page: J♥ fits 8♥ 9♥ 10♥ J♥, 3♦ and K♥ need two more cards for a run of 4
    obs = _obs("AS 2S 5S 5H 8H 9H JH KH 4C 9C 3D 5D 9D 10D KD")
    cards = list(obs.hand)
    assert {str(c) for c, keep in zip(cards, long_run_cards(cards, cards, unseen_counts(obs))) if keep} == {"8♥", "9♥", "J♥"}
    gone = unseen_counts(obs)
    gone[SUITS.index("H") * 13 + 9] = 0                                         # both 10♥ are gone
    assert not any(long_run_cards(cards, cards, gone))


def test_the_new_hints_reach_the_network():
    from rami.encoding import MOVE_DIM, encode_moves
    obs = _obs("7C 9C JC 3D 4H 9H 9H QH 3S 4S 5S 5S 8S 10S QS")
    discards = [Discard(c) for c in obs.hand]
    rows = {str(m.card): row for m, row in zip(discards, encode_moves(obs, discards)[0])}
    assert rows["5♠"][MOVE_DIM - 3] > 0 and rows["5♠"][MOVE_DIM - 2] == 0       # old hint: useful; new hint: not
    assert rows["8♠"][MOVE_DIM - 2] > 0 and rows["8♠"][MOVE_DIM - 1] == 0
    assert rows["9♥"][MOVE_DIM - 1] == 1                                        # a waiting double


def test_the_page_says_when_the_rule_chose():
    from rami.explain import explain
    obs = _obs("7C 9C 2S 2D 6S KD")
    legal = [Discard(c) for c in obs.hand]
    thought = explain(obs, legal, legal, [0, 0, 0.1, 0.7, 0.2, 0], legal[4], overruled=True)
    assert thought["rule"] == "spare" and [str(o["move"].card) for o in thought["options"]] == ["6♠", "2♦", "2♠"]
