import random

import pytest

from rami.cards import Card, parse
from rami.engine import (DRAW, OVER, PLAY, AddToMeld, Discard, DrawDiscard, DrawStock, GameState,
                         JOKER_SPOT, IllegalMove, Open, PutMeld, TableMeld, TakeJoker)
from rami.meldgen import kind


def play_random(state: GameState, moves: int, seed: int) -> None:
    """Play random legal moves (draws and discards only, for now)."""
    rng = random.Random(seed)
    for _ in range(moves):
        legal = state.legal_moves()
        if not legal:
            break
        state.apply(rng.choice(legal))


def after_dealer_discard(num_players: int = 2, seed: int = 1) -> GameState:
    """A game where the dealer (player 0) has done their discard-only first turn."""
    state = GameState(num_players, seed=seed)
    state.apply(state.legal_moves()[0])
    assert state.current == 1 and state.phase == DRAW
    return state


def skip_to_second_lap(state: GameState) -> None:
    """Everyone draws and discards until the first lap is over."""
    while state.turn_number < state.num_players:
        state.apply(DrawStock())
        state.apply(next(m for m in state.legal_moves() if isinstance(m, Discard)))


# ---------- deal ----------

@pytest.mark.parametrize("players", [2, 3, 4])
def test_deal(players):
    state = GameState(players, seed=0)
    sizes = [len(h) for h in state.hands]
    assert sizes[0] == 15 and all(s == 14 for s in sizes[1:])
    assert len(state.stock) == 108 - 15 - 14 * (players - 1)
    assert state.discard_pile == []


def test_dealer_first_turn_is_discard_only():
    state = GameState(4, seed=0)
    assert state.phase == PLAY
    assert all(isinstance(m, Discard) for m in state.legal_moves())
    with pytest.raises(IllegalMove):
        state.apply(DrawStock())


# ---------- determinism ----------

def test_same_seed_same_game():
    a, b = GameState(4, seed=42), GameState(4, seed=42)
    play_random(a, 300, seed=7)
    play_random(b, 300, seed=7)
    assert a.hands == b.hands and a.stock == b.stock and a.discard_pile == b.discard_pile


def test_different_seed_different_deal():
    assert GameState(4, seed=1).hands != GameState(4, seed=2).hands


# ---------- illegal moves ----------

def test_illegal_moves_are_rejected():
    state = GameState(2, seed=3)
    joker = Card(0, None, 0)
    state.hands[0][0] = joker                         # make sure the dealer holds a joker
    not_in_hand = next(c for c in state.stock if not c.is_joker)
    for move in (Discard(joker), Discard(not_in_hand), DrawStock(), PutMeld(tuple(state.hands[0][:3]))):
        with pytest.raises(IllegalMove):
            state.apply(move)
    state.apply(state.legal_moves()[0])               # now player 1 must draw
    with pytest.raises(IllegalMove):
        state.apply(Discard(state.hands[1][0]))


def test_invalid_meld_is_rejected():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    state.hands[state.current][:3] = parse("7H 9H 8H")   # wrong order
    state.opened[state.current] = True
    state.apply(DrawStock())
    with pytest.raises(IllegalMove, match="not a valid"):
        state.apply(PutMeld(tuple(state.hands[state.current][:3])))


def test_plus_rule():
    state = after_dealer_discard()
    state.table.append(TableMeld(99, 0, "run", parse("5H 6H 7H")))
    eight = Card(8, "H", 1)
    state.hands[1][0] = eight
    state.apply(DrawStock())
    assert "plus rule" in state.why_illegal(Discard(eight))


# ---------- card count ----------

@pytest.mark.parametrize("seed", range(5))
def test_always_108_cards(seed):
    state, rng = GameState(4, seed=seed), random.Random(seed)
    for _ in range(400):
        assert state.card_count() == 108
        legal = state.legal_moves()
        if not legal:
            break
        state.apply(rng.choice(legal))
    assert state.card_count() == 108


# ---------- hidden information ----------

def test_observe_never_shows_other_hands():
    state = GameState(4, seed=5)
    play_random(state, 50, seed=5)
    for p in range(4):
        obs = state.observe(p)
        assert list(obs.hand) == state.hands[p]
        visible = set(obs.hand) | {obs.discard_top} | {c for m in obs.table for c in m[3]}
        others = {c for q in range(4) if q != p for c in state.hands[q]}
        assert not visible & others
        assert not hasattr(obs, "stock") and not hasattr(obs, "hands")


# ---------- going out (RULES.md section 11) ----------

def test_no_going_out_on_the_first_lap():
    state = after_dealer_discard()                    # player 1, still on the first lap
    state.hands[1] = parse("5H 6H 7H 8H")
    state.stock.append(Card(9, "C", 1))
    state.apply(DrawStock())
    assert state.legal_moves() and not any(isinstance(m, Open) for m in state.legal_moves())
    with pytest.raises(IllegalMove, match="first round"):
        state.apply(Open((tuple(parse("5H 6H 7H 8H")),)))


def test_going_out_with_the_whole_hand_needs_no_71():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.hands[p] = parse("5H 6H 7H 8H")             # worth 26, far below 71
    state.stock.append(Card(9, "C", 1))
    state.apply(DrawStock())
    going_out = Open((tuple(parse("5H 6H 7H 8H")),))
    assert going_out in state.legal_moves()
    state.apply(going_out)
    state.apply(Discard(Card(9, "C", 1)))
    assert state.phase == OVER and state.winner == p
    assert state.latest_opening is None               # going out below 71 is not an opening value


def test_round_scores():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p, other = state.current, 1 - state.current
    state.hands[p] = parse("5H 6H 7H 8H")
    state.stock.append(Card(9, "C", 1))
    state.apply(DrawStock())
    state.apply(Open((tuple(parse("5H 6H 7H 8H")),)))
    state.apply(Discard(Card(9, "C", 1)))
    assert state.round_scores()[p] == -10
    assert state.round_scores()[other] == 100         # never opened
    state.opened[other] = True
    state.hands[other] = parse("AH KD 7C JK 2S")      # 10 + 10 + 7 + 10 + 2
    assert state.round_scores()[other] == 39


def test_no_scores_before_the_round_ends():
    with pytest.raises(ValueError):
        GameState(2, seed=0).round_scores()


def test_last_card_can_be_a_joker_or_a_plus_card():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.opened[p] = True
    state.table.append(TableMeld(99, 1 - p, "run", parse("5H 6H 7H")))
    state.hands[p] = parse("JK")
    state.stock.append(Card(8, "H", 1))               # fits the run: the plus rule would block it
    state.apply(DrawStock())
    assert "plus rule" in state.why_illegal(Discard(Card(8, "H", 1)))
    assert "jokers can never" in state.why_illegal(Discard(parse("JK")[0]))
    state.apply(AddToMeld(99, Card(8, "H", 1)))       # now the joker is the last card
    state.apply(Discard(parse("JK")[0]))
    assert state.phase == OVER and state.winner == p


def test_plus_rule_forces_you_to_add_until_you_go_out():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.opened[p] = True
    state.table.append(TableMeld(98, 1 - p, "run", parse("5H 6H 7H")))
    state.table.append(TableMeld(99, 1 - p, "set", parse("9C 9D 9S")))
    state.hands[p] = parse("8H 4H")
    state.stock.append(Card(9, "H", 1))
    state.apply(DrawStock())
    assert not any(isinstance(m, Discard) for m in state.legal_moves())   # every card is blocked
    assert any(isinstance(m, AddToMeld) for m in state.legal_moves())


def test_opening_below_71_is_illegal():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.hands[p] = parse("5H 6H 7H 2C 3D")
    state.apply(DrawStock())
    assert "need 71" in state.why_illegal(Open((tuple(parse("5H 6H 7H")),)))
    assert not any(isinstance(m, Open) for m in state.legal_moves())


def test_single_melds_only_after_opening():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.hands[p] = parse("5H 6H 7H 2C 3D")
    state.apply(DrawStock())
    assert "before opening" in state.why_illegal(PutMeld(tuple(parse("5H 6H 7H"))))


# ---------- discard pile before opening ----------

def test_cannot_take_the_discard_if_it_does_not_let_you_open():
    state = after_dealer_discard()
    state.hands[1] = parse("2C 4D 6H 8S 10C QD 3H 5S 7C 9D JH KS AH 2D")   # nothing to meld
    state.discard_pile = [Card(9, "C")]
    assert DrawDiscard() not in state.legal_moves()
    assert "only if it lets you open" in state.why_illegal(DrawDiscard())


def test_taking_the_discard_means_you_must_open():
    state = after_dealer_discard()
    state.hands[1] = parse("KH KD KC QH QD QC 9S 9D 2C 4D")
    state.discard_pile = [Card(9, "H")]
    assert DrawDiscard() in state.legal_moves()
    state.apply(DrawDiscard())
    assert "must open" in state.why_illegal(Discard(parse("2C")[0]))


def test_taking_the_discard_to_open():
    state = after_dealer_discard()
    state.hands[1] = parse("KH KD KC QH QD QC 9S 9D 2C 4D")
    state.discard_pile = [Card(9, "H")]
    state.apply(DrawDiscard())
    opening = Open(tuple(tuple(parse(m)) for m in ("KH KD KC", "QH QD QC", "9S 9D 9H")))  # 30 + 30 + 27
    same_cards = {frozenset(map(frozenset, opening.melds))}
    assert same_cards <= {frozenset(map(frozenset, m.melds)) for m in state.legal_moves() if isinstance(m, Open)}
    state.apply(opening)
    state.apply(Discard(parse("2C")[0]))
    assert state.opened[1] and state.latest_opening == 87


def test_legal_moves_list_melds_adds_and_joker_takes():
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.opened[p] = True
    state.table.append(TableMeld(99, 1 - p, "run", parse("5H JK 7H")))
    state.hands[p] = parse("10S JS QS 8H 6H 2C")
    state.apply(DrawStock())
    moves = state.legal_moves()
    assert PutMeld(tuple(parse("10S JS QS"))) in moves
    assert AddToMeld(99, parse("8H")[0], at_start=False) in moves
    assert TakeJoker(99, 1, parse("6H")[0]) in moves
    assert all(state.is_legal(m) for m in moves)


def test_adding_needs_an_opening():
    state = after_dealer_discard()
    state.table.append(TableMeld(99, 0, "run", parse("5H 6H 7H")))
    state.hands[1][0] = Card(8, "H", 1)
    state.apply(DrawStock())
    assert "before opening" in state.why_illegal(AddToMeld(99, Card(8, "H", 1)))


# ---------- going out with plus cards before opening (RULES.md section 11) ----------

def _second_lap_with_table(hand: str, drawn: Card):
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.table.append(TableMeld(98, 1 - p, "run", parse("5H 6H 7H")))
    state.table.append(TableMeld(99, 1 - p, "run", parse("4D 5D 6D")))
    state.hands[p] = parse(hand)
    state.stock.append(drawn)
    state.apply(DrawStock())
    return state, p


def _go_out(state, move):
    state.apply(move)
    hand = state.hands[state.current]
    assert len(hand) == 1
    state.apply(Discard(hand[0]))


def test_going_out_with_plus_cards_only():
    state, p = _second_lap_with_table("4H 8H", Card(3, "D", 0))       # every card fits the table
    move = next(m for m in state.legal_moves() if isinstance(m, Open) and m.adds)
    assert not move.melds
    _go_out(state, move)
    assert state.phase == OVER and state.winner == p


def test_going_out_with_melds_and_plus_cards():
    state, p = _second_lap_with_table("2C 3C 4C 8H", Card(13, "S", 0))  # meld 2-3-4♣, add 8♥, discard K♠
    move = next(m for m in state.legal_moves() if isinstance(m, Open) and m.adds and m.melds)
    _go_out(state, move)
    assert state.winner == p


def test_plus_cards_before_opening_only_to_go_out():
    state, p = _second_lap_with_table("8H 13S 12D", Card(2, "C", 0))
    assert "only be used to go out" in state.why_illegal(Open((), ((98, Card(8, "H", 0), False),)))
    assert not any(isinstance(m, Open) and m.adds for m in state.legal_moves())


def test_doubles_rule_extra_copy_is_not_a_plus_card():
    # 8♥ 8♥: only one fits the 5-6-7♥ run; 3♦ 3♦: only one fits 4-5-6♦. Two cards always stay.
    state, p = _second_lap_with_table("8H 8H 3D", Card(3, "D", 1))
    assert not any(isinstance(m, Open) and m.adds for m in state.legal_moves())
    assert state.is_legal(Discard(Card(8, "H", 0)))                    # the extra 8♥ may go


def test_doubles_rule_with_room_for_both_copies():
    state, p = _second_lap_with_table("8H 8H 13S", Card(12, "D", 0))
    state.table.append(TableMeld(97, 1 - p, "run", parse("9H 10H JH")))   # second spot for 8♥ (before 9♥)
    assert "plus rule" in state.why_illegal(Discard(Card(8, "H", 0)))


def test_single_plus_card_still_blocked_before_opening():
    state, p = _second_lap_with_table("8H 13S 12D", Card(2, "C", 0))
    assert "plus rule" in state.why_illegal(Discard(Card(8, "H", 0)))


# ---------- no dead ends ----------

@pytest.mark.parametrize("seed", list(range(10)) + [1000897, 1000908, 1001050])   # the last 3 froze in training
def test_random_play_never_gets_stuck(seed):
    state, rng = GameState(4, seed=seed, dealer=seed % 4), random.Random(seed)
    for _ in range(3000):
        if state.phase == OVER:
            break
        legal = state.legal_moves()
        assert legal, "no legal move: dead end"
        state.apply(rng.choice(legal))
    assert state.card_count() == 108


# ---------- joker rule: a card that could replace a joker (RULES.md section 3) ----------

def _with_joker_meld(hand: str, kind_: str, meld: str):
    state = after_dealer_discard()
    skip_to_second_lap(state)
    p = state.current
    state.table = [TableMeld(98, 0, kind_, parse(meld))]
    state.hands[p] = parse(hand)
    state.phase = PLAY
    return state, p


def _reason(state, text):
    return state.why_illegal(Discard(parse(text)[0]))


def test_card_that_replaces_a_joker_cannot_be_thrown():
    state, p = _with_joker_meld("QC JC 10C QD 2D", "run", "JK KC AC")       # the joker is Q♣
    assert "joker rule" in _reason(state, "QC")
    assert "plus rule" in _reason(state, "JC")
    assert _reason(state, "10C") is None and _reason(state, "QD") is None
    state.opened[p] = True                                                  # opened: still not thrown, but swapped
    assert "joker rule" in _reason(state, "QC")
    state.apply(TakeJoker(98, 0, Card(12, "C", 0)))
    assert any(c.is_joker for c in state.hands[p])


def test_joker_rule_exceptions_doubles_and_last_card():
    state, _ = _with_joker_meld("QC QC 2D", "run", "JK KC AC")
    assert _reason(state, "QC") is None                                     # one place, two copies
    state, p = _with_joker_meld("QC", "run", "JK KC AC")
    state.opened[p] = True
    assert _reason(state, "QC") is None                                     # going out


def test_joker_rule_in_a_set_counts_one_place():
    state, _ = _with_joker_meld("7C 7C 2D", "set", "7H 7D JK")
    assert _reason(state, "7C") is None
    state, _ = _with_joker_meld("7C 9C 2D", "set", "7H 7D JK")
    assert _reason(state, "7C") is not None


def test_joker_rule_never_leaves_a_player_without_a_move():
    state, _ = _with_joker_meld("QC 9H", "run", "JK KC AC")
    state.turn_number = 1                                                   # first lap: nobody may go out
    assert state.legal_moves() == [Discard(Card(9, "H", 0))]                # another card is free: Q♣ stays forbidden
    state.table.append(TableMeld(99, 0, "run", parse("JK 10H JH")))         # now 9♥ has a joker's place too
    assert set(state.legal_moves()) == {Discard(Card(12, "C", 0)), Discard(Card(9, "H", 0))}


# ---------- going out with a card in a joker's place (RULES.md section 11) ----------

RAYENS_HAND = "2S 2C 2D 5H 5D 5S 6D 7D 8D QS KS AS 9S JH 9C"              # his game of 2026-12-21


def _rayens_table(hand):
    state, p = _with_joker_meld(hand, "run", "10H JK QH KH")
    state.table += [TableMeld(97, 2, "set", parse("KH KC KS")), TableMeld(99, 2, "run", parse("10S JS QS"))]
    state.latest_opening = 100
    return state, p


def test_going_out_with_a_card_in_the_jokers_place():
    state, p = _rayens_table(RAYENS_HAND)
    before = sum(map(len, state.hands)) + sum(len(m.cards) for m in state.table) + len(state.discard_pile)
    move = next(m for m in state.legal_moves() if isinstance(m, Open))
    state.apply(move)
    assert len(state.hands[p]) == 1 and not state.hands[p][0].is_joker       # the joker never comes to the hand
    assert sum(map(len, state.hands)) + sum(len(m.cards) for m in state.table) + len(state.discard_pile) == before
    state.apply(Discard(state.hands[p][0]))
    assert state.winner == p


def test_the_exact_way_rayen_played_it():
    state, p = _rayens_table(RAYENS_HAND)
    c = {str(k): k for k in state.hands[p]}
    melds = tuple(tuple(c[n] for n in names.split()) for names in ("2♠ 2♣ 2♦", "5♥ 5♦ 5♠", "6♦ 7♦ 8♦", "Q♠ K♠ A♠"))
    state.apply(Open(melds, ((99, c["9♠"], True), (98, c["J♥"], JOKER_SPOT))))
    assert [str(k) for k in state._meld(98).cards] == ["10♥", "J♥", "Q♥", "K♥"]
    assert state.hands[p] == [c["9♣"]]


def test_the_jokers_place_only_when_going_out_and_the_joker_never_helps():
    state, p = _rayens_table(RAYENS_HAND.replace("9C", "9C 4C"))              # one card too many to finish
    jack = Card(11, "H", 0)
    assert "only be used to go out" in state.why_illegal(Open((), ((98, jack, JOKER_SPOT),)))
    assert not any(isinstance(m, Open) for m in state.legal_moves())
    # 5 5 needs the joker of the table to become a meld: that would be the joker helping
    state, p = _rayens_table(RAYENS_HAND.replace("5S", "4C"))
    assert not any(isinstance(m, Open) for m in state.legal_moves())


# ---------- first round: a move that leaves nothing to throw is refused (Rayen, 2026-12-23) ----------

LUCKY = "9H 9C 9S 5S 6S 7S 8S QS KS AS"


def _lucky_hand(first_lap):
    """4♣ 5♣ 7♣, two jokers and three ready melds, right after drawing."""
    state = GameState(4, seed=1, dealer=0)
    state.current, state.turn_number, state.discard_only = 1, 1 if first_lap else 5, False
    state.hands[1] = parse("4C 5C 7C JK JK " + LUCKY)
    return state


def _open(state, *melds):
    left, chosen = list(state.hands[1]), []
    for meld in melds:
        cards = []
        for wanted in parse(meld):
            card = next(c for c in left if kind(c) == kind(wanted))
            left.remove(card)
            cards.append(card)
        chosen.append(tuple(cards))
    return Open(tuple(chosen))


THREE = ("9H 9C 9S", "5S 6S 7S 8S", "QS KS AS")


def test_first_round_refuses_an_opening_that_traps_the_player():
    state = _lucky_hand(first_lap=True)
    move = _open(state, "4C 5C JK", *THREE)
    reason = state.why_illegal(move)
    assert "stuck" in reason and "7♣ is a plus card" in reason and "joker" in reason and "Take cards back" in reason
    before = (list(state.hands[1]), len(state.table), list(state.opened), state.phase)
    with pytest.raises(IllegalMove):
        state.apply(move)
    assert before == (list(state.hands[1]), len(state.table), list(state.opened), state.phase)
    assert move not in state.legal_moves()


def test_first_round_the_joker_before_the_4_is_fine():
    state = _lucky_hand(first_lap=True)
    state.apply(_open(state, "JK 4C 5C", *THREE))
    seven = next(c for c in state.hands[1] if not c.is_joker)
    state.apply(Discard(seven))
    assert state.winner is None and [c.is_joker for c in state.hands[1]] == [True]


def test_first_round_finishing_says_wait():
    state = _lucky_hand(first_lap=True)
    assert "can't finish in the first round" in state.why_illegal(_open(state, "4C 5C JK 7C", *THREE))


def test_first_round_a_card_with_a_jokers_place_is_like_a_plus_card():
    """4♣ Joker Joker on the table would leave 5♣ (the first joker) and 7♣ (plus): nothing to throw."""
    state = _lucky_hand(first_lap=True)
    move = _open(state, "4C JK JK", *THREE)
    reason = state.why_illegal(move)
    assert "5♣ has a joker's place and 7♣ is a plus card" in reason
    assert move not in state.legal_moves()


def _opened_with_two_jokers(first_lap):
    state = _lucky_hand(first_lap=False)
    state.apply(_open(state, "4C JK JK", *THREE))
    state.turn_number = 1 if first_lap else 5
    return state


def test_first_round_refuses_the_swap_that_traps_the_player():
    state = _opened_with_two_jokers(first_lap=True)
    five = next(c for c in state.hands[1] if c.rank == 5)
    swap = TakeJoker(state.table[0].id, 1, five)
    assert "stuck" in state.why_illegal(swap) and "Take cards back" not in state.why_illegal(swap)


def test_from_the_second_round_nothing_changes():
    state = _lucky_hand(first_lap=False)
    state.apply(_open(state, "4C JK JK", *THREE))
    five, seven = sorted(state.hands[1], key=lambda c: c.rank)
    state.apply(TakeJoker(state.table[0].id, 1, five))
    state.apply(AddToMeld(state.table[0].id, seven))
    state.apply(Discard(state.hands[1][0]))
    assert state.winner == 1
    state = _lucky_hand(first_lap=False)
    assert state.why_illegal(_open(state, "4C 5C JK", *THREE)) is None


def test_the_page_says_why_a_swap_is_refused_in_the_first_round():
    from rami.players import RandomPlayer
    from rami.table import Table

    table = Table([RandomPlayer() for _ in range(3)], seed=1)
    for first_lap in (True, False):
        table.state = state = _opened_with_two_jokers(first_lap)
        state.current, state.opened[0], state.hands[0] = 0, True, state.hands[1]
        refused = table.view()["can"]["refused"]
        if first_lap:
            assert "stuck" in refused["5C0"] and "can't finish in the first round" in refused["7C0"]
        else:
            assert refused == {}
