import json
import random
import time

import pytest

from rami.cards import make_deck, parse
from rami.engine import (AddToMeld, Discard, DrawDiscard, DrawStock, Open, PutMeld, TableMeld, TakeJoker)
from rami.players import HeuristicPlayer
from rami.table import HUMAN, LIMIT, BadRequest, Table, card_id, parse_card


def _table(seed=0, n=3):
    return Table([HeuristicPlayer() for _ in range(n)], seed=seed)


def _my_turn(hand, phase="play"):
    """A table where it is the person's turn with exactly this hand."""
    t = _table()
    s = t.state
    s.current, s.turn_number, s.phase, s.discard_only = t.seats.index(HUMAN), 8, phase, False
    s.hands[s.current] = parse(hand)
    return t


def _ids(text):
    return [card_id(c) for c in parse(text)]


def _to_action(move):
    if isinstance(move, DrawStock):
        return {"type": "draw_stock"}
    if isinstance(move, DrawDiscard):
        return {"type": "draw_discard"}
    if isinstance(move, Discard):
        return {"type": "discard", "card": card_id(move.card)}
    if isinstance(move, Open):
        return {"type": "open", "melds": [[card_id(c) for c in m] for m in move.melds],
                "adds": [{"meld": i, "card": card_id(c), "at_start": s} for i, c, s in move.adds]}
    if isinstance(move, PutMeld):
        return {"type": "meld", "cards": [card_id(c) for c in move.cards]}
    if isinstance(move, AddToMeld):
        return {"type": "add", "meld": move.meld_id, "card": card_id(move.card), "at_start": move.at_start}
    if isinstance(move, TakeJoker):
        return {"type": "take_joker", "meld": move.meld_id, "card": card_id(move.card)}


def test_every_card_survives_the_trip_to_the_page():
    deck = make_deck()
    assert [parse_card(card_id(c)) for c in deck] == deck
    assert len({card_id(c) for c in deck}) == 108


@pytest.mark.parametrize("seed", range(3))
def test_full_game_through_the_page_and_hidden_cards_stay_hidden(seed):
    t, me = _table(seed), HeuristicPlayer()
    for _ in range(20_000):
        if t.winners is not None:
            break
        if t.round_over:
            assert t.state.card_count() == 108
            t.next_round()
            continue
        view = json.loads(json.dumps(t.view()))                   # must be plain JSON
        hidden = {card_id(c) for p, h in enumerate(t.state.hands) if t.seats[p] != HUMAN for c in h}
        hidden |= {card_id(c) for c in t.state.stock}
        text = json.dumps(view)
        assert not [c for c in hidden if f'"{c}"' in text]
        if view["my_turn"]:
            legal = t.state.legal_moves()
            events = t.act(_to_action(me.choose(t.state.observe(t.state.current), legal)))
        else:
            drew = t.state.phase == "draw"
            events = t.ai_step()
            if drew and events[0]["move"] == "DrawStock":
                assert events[0]["cards"] == []                   # a card from the stock is secret
    assert t.winners is not None
    assert all(t.totals[s] < LIMIT for s in t.winners)
    assert sum(t.eliminated) >= 2 or t.eliminated[HUMAN]


def test_illegal_moves_are_refused_with_a_reason_and_change_nothing():
    t = _my_turn("7H 8H 9H 2D 3C KS")
    for action, reason in [
        ({"type": "draw_stock"}, "start of your turn"),
        ({"type": "discard", "card": "KD0"}, "not in your hand"),
        ({"type": "discard", "card": "banana"}, "unknown card"),
        ({"type": "open", "melds": [["7H0", "8H0", "9H0"]]}, "you need 71"),
        ({"type": "open", "melds": [["7H0", "2D0", "3C0"]]}, "not a valid run or set"),
        ({"type": "open", "melds": [["7H0", "7H0", "8H0"]]}, "used twice"),
        ({"type": "open", "melds": "all"}, "not a move"),
        ({"type": "meld", "cards": ["7H0", "8H0", "9H0"]}, "before opening"),
        ({"type": "win"}, "unknown move"),
        (None, "not a move"),
    ]:
        before = t.view()
        with pytest.raises(BadRequest, match=reason):
            t.act(action)
        assert t.view() == before


def test_cannot_play_for_the_ai():
    t = _my_turn("7H 8H 9H 2D")
    t.state.current = t.seats.index(1)
    with pytest.raises(BadRequest, match="not your turn"):
        t.act({"type": "discard", "card": "2D0"})


def test_cards_are_put_in_order_and_my_joker_choice_is_kept():
    t = _my_turn("9H 7H 8H JK KS KD KC 10S JS QS 2D 3C")
    assert [card_id(c) for c in t._arrange(["9H0", "7H0", "8H0"])] == ["7H0", "8H0", "9H0"]
    assert t._arrange(["JK0", "7H0", "8H0"])[0].is_joker           # 6 7 8, as the person placed it
    assert [card_id(c) for c in t._arrange(["8H0", "7H0", "JK0"])] == ["7H0", "8H0", "JK0"]   # worth the most


def test_add_finds_the_right_side_and_joker_is_taken_back():
    t = _my_turn("6H 9H 2D 3C")
    s = t.state
    s.opened[s.current] = True
    s.table.append(TableMeld(50, 1, "run", parse("7H 8H JK")))
    with pytest.raises(BadRequest):
        t.act({"type": "add", "meld": 50, "card": "2D0"})
    t.act({"type": "add", "meld": 50, "card": "6H0"})
    assert t.view()["table"][0]["cards"] == ["6H0", "7H0", "8H0", "JK0"]
    t.act({"type": "take_joker", "meld": 50, "card": "9H0"})
    assert "JK0" in t.view()["hand"]


def test_check_gives_the_order_and_points_without_playing():
    t = _my_turn("9H 7H 8H 2D 3C")
    assert t.check(["9H0", "7H0", "8H0"]) == [{"cards": ["7H0", "8H0", "9H0"], "value": 24}]
    assert len(t.view()["hand"]) == 5
    with pytest.raises(BadRequest):
        t.check(["9H0", "2D0", "3C0"])


def test_several_melds_selected_at_once_are_split():
    t = _my_turn("8D 8H 8S 3S 9H 10H JH AH AD JK 2D")
    melds = t.check(_ids("9H 10H JH 8D 8H 8S AH AD JK"))            # Rayen's hand of 2026-12-21
    assert sum(m["value"] for m in melds) == 83 and len(melds) == 3
    assert sorted(c for m in melds for c in m["cards"]) == sorted(_ids("9H 10H JH 8D 8H 8S AH AD JK"))
    with pytest.raises(BadRequest, match="not a valid"):
        t.check(_ids("9H 10H JH 8D 8H 8S 3S"))                      # one card too many


def test_splitting_the_hardest_hand_is_fast():
    t = _my_turn("5H 6H 7H 5D 6D 7D 5C 6C 7C 5S JK JK JK JK 6S")
    start = time.perf_counter()
    assert t.check(_ids("5H 6H 7H 5D 6D 7D 5C 6C 7C 5S JK JK JK JK 6S"))
    assert time.perf_counter() - start < 3


def test_page_offers_add_only_where_the_card_fits():
    t = _my_turn("6H 2D 9C")
    s = t.state
    s.opened[s.current] = True
    s.table = [TableMeld(50, 1, "run", parse("7H 8H 9H")), TableMeld(51, 1, "set", parse("9H 9D 9S"))]
    assert t.view()["can"]["add"] == {"6H0": [50], "2D0": [], "9C0": [51]}


def test_before_opening_only_places_that_really_fit_are_offered():
    t = _my_turn("8S 7S 6S JH 2D")
    t.state.table = [TableMeld(50, 1, "run", parse("2S 3S 4S 5S")), TableMeld(51, 1, "run", parse("9H 10H JK"))]
    assert t.view()["can"]["add"] == {"8S0": [], "7S0": [], "6S0": [50], "JH0": [], "2D0": []}
    after = t.places([{"meld": 50, "card": "6S0"}])                 # 6 prepared: now 7 fits, 8 not yet
    assert after["add"] == {"8S0": [], "7S0": [50], "JH0": [], "2D0": []}
    assert after["melds"][50] == ["2S0", "3S0", "4S0", "5S0", "6S0"]
    with pytest.raises(BadRequest, match="does not fit"):
        t.places([{"meld": 50, "card": "8S0"}])
    assert len(t.view()["hand"]) == 5


def test_going_out_before_opening_finds_the_side_of_plus_cards():
    t = _my_turn("6H 5H 10H KS KD KC 2D")
    t.state.table.append(TableMeld(50, 1, "run", parse("7H 8H 9H")))
    t.act({"type": "open", "melds": [["KS0", "KD0", "KC0"]],
           "adds": [{"meld": 50, "card": "6H0"}, {"meld": 50, "card": "5H0"}, {"meld": 50, "card": "10H0"}]})
    assert t.view()["table"][0]["cards"] == ["5H0", "6H0", "7H0", "8H0", "9H0", "10H0"]
    t.act({"type": "discard", "card": "2D0"})
    assert t.result["winner"] == HUMAN


def test_eliminated_player_leaves_and_the_dealer_moves_on():
    t = _table(seed=1)
    t.dealer, t.totals = 1, [0, 0, 650, 0]
    t.state.winner, t.state.phase = t.seats.index(HUMAN), "over"
    t.state.hands[HUMAN] = []
    t._finish(t.state.round_scores())
    assert t.totals == [-10, 100, 750, 100] and t.winners is None
    t.next_round()
    assert t.seats == [0, 1, 3] and t.dealer == 3                  # seat 2 is out, so 1 -> 3
    assert t.view()["players"][2] == {"seat": 2, "name": "AI 2", "total": 750, "eliminated": True,
                                      "dealer": False, "cards": 0, "opened": False}


def test_random_junk_never_crashes_the_table():
    rng, t = random.Random(0), _my_turn("7H 8H 9H JK 2D 3C KS")
    junk = [None, 3, -1, True, "", "JK", "JK0", "7H0", "0H0", "ZZ9", [], {}, ["7H0"], [["7H0", 5]], [None], 1.5]
    for _ in range(2000):
        action = {k: rng.choice(junk) for k in ("card", "cards", "meld", "melds", "adds", "at_start")}
        action["type"] = rng.choice(["open", "meld", "add", "take_joker"])
        try:
            t.act(action)
        except BadRequest:
            pass


def test_page_knows_when_the_whole_hand_can_go_out():
    t = _my_turn("6S 7S KH KD KC 2D")
    assert t.view()["can"]["go_out"] is False                       # nothing on the table yet
    t.state.table = [TableMeld(50, 1, "run", parse("2S 3S 4S 5S"))]
    assert t.view()["can"]["go_out"] is True                        # add 6 and 7, put down K K K, throw 2
    t.state.hands[t.state.current] = parse("6S 7S KH KD 9C 2D")
    assert t.view()["can"]["go_out"] is False


def test_finishing_with_a_card_in_the_jokers_place():
    t = _my_turn("2S 2C 2D 5H 5D 5S 6D 7D 8D QS KS AS 9S JH 9C")        # Rayen's hand of 2026-12-21
    t.state.latest_opening = 100
    t.state.table = [TableMeld(50, 1, "run", parse("10H JK QH KH")), TableMeld(51, 1, "run", parse("10S JS QS"))]
    can = t.view()["can"]
    assert can["go_out"] and can["joker"]["JH0"] == [50] and can["add"]["JH0"] == []
    adds = [{"meld": 51, "card": "9S0"}, {"meld": 50, "card": "JH0"}]
    assert t.places(adds)["melds"][50] == ["10H0", "JH0", "QH0", "KH0"]
    t.act({"type": "open", "adds": adds, "melds": [["2S0", "2C0", "2D0"], ["5H0", "5D0", "5S0"], ["6D0", "7D0", "8D0"],
                                                   ["QS0", "KS0", "AS0"]]})
    assert t.view()["hand"] == ["9C0"]
    t.act({"type": "discard", "card": "9C0"})
    assert t.result["scores"][HUMAN] == -10


def test_a_set_never_offers_a_suit_it_already_has():
    t = _my_turn("7C 7S 4D 4S JK 2D")                               # Rayen's table of 2026-12-21
    t.state.table = [TableMeld(50, 1, "set", parse("7H 7D 7C")), TableMeld(51, 1, "set", parse("4C 4S JK"))]
    assert t.view()["can"]["add"] == {"7C0": [], "7S0": [50], "4D0": [51], "4S0": [], "JK0": [50, 51], "2D0": []}
    with pytest.raises(BadRequest, match="does not fit"):
        t.places([{"meld": 50, "card": "7C0"}])
    assert t.view()["can"]["discard"]["7C0"] is None                # no place for it, so it may be thrown


def test_two_selected_cards_each_get_their_places():
    t = _my_turn("4D 4H 8D")                                             # Rayen, round 8 of 2026-12-21
    t.state.opened[t.state.current] = True
    t.state.table = [TableMeld(50, 1, "set", parse("4C 4S JK")), TableMeld(51, 1, "run", parse("3H JK JK 6H")),
                     TableMeld(52, 0, "run", parse("10D JD QD"))]
    can = t.view()["can"]
    assert can["add"]["4D0"] == [50] and can["add"]["4H0"] == [50] and 51 in can["joker"]["4H0"]
    t.act({"type": "add", "meld": 50, "card": "4D0"})
    t.act({"type": "take_joker", "meld": 51, "card": "4H0"})
    assert sorted(c[:2] for c in t.view()["hand"]) == ["8D", "JK"]
