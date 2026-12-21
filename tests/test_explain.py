import json

from rami.cards import parse
from rami.engine import Discard, Open
from rami.explain import explain
from rami.model import NetPlayer, RamiNet
from rami.table import HUMAN, Table
from tests.test_patient import _moves, _obs


def test_the_three_best_moves_with_their_own_facts():
    obs = _obs("5H 5D 5C 8S 9S KD 2C")
    legal = [Discard(c) for c in obs.hand]
    thought = explain(obs, legal, legal, [0.05, 0.0, 0.0, 0.1, 0.05, 0.2, 0.6], legal[6])
    assert [str(o["move"].card) for o in thought["options"]] == ["2♣", "K♦", "8♠"]
    assert [o["p"] for o in thought["options"]] == [0.6, 0.2, 0.1]
    assert thought["rule"] is None
    assert thought["options"][0]["facts"] == {"meld_points_lost": 0, "live_cards": 0}
    assert thought["options"][2]["facts"] == {"meld_points_lost": 0, "live_cards": 4}      # 7♠ 7♠ 10♠ 10♠
    five = explain(obs, legal, legal, [1, 0, 0, 0, 0, 0, 0], legal[0])["options"][0]
    assert five["facts"]["meld_points_lost"] == 15                                          # breaks 5 5 5


def test_no_thought_without_a_choice_and_fixed_rules_are_named():
    obs = _obs()
    legal = _moves(obs)
    assert explain(obs, legal[:1], legal[:1], None, legal[0]) is None
    opening = Open(tuple(tuple(parse(m)) for m in ("7H 8H 9H", "10S JS QS KS", "5H 5D 5C", "KH KD KC")))
    thought = explain(obs, legal, legal[:1], None, legal[0])                                # leaves 2 cards: not the end
    assert thought["rule"] == "waited" and thought["options"][0]["p"] is None
    assert thought["options"][0]["facts"] == {"points": 109, "cards_left": 2} and legal[0] == opening


def test_thoughts_stay_secret_until_the_round_is_over():
    network = RamiNet(width=16, heads=2, layers=1, grid_channels=4).eval()
    t = Table([NetPlayer(network) for _ in range(3)], seed=0)
    throws_seen = 0
    while not t.round_over:
        assert "thoughts" not in json.dumps(t.view()) and "throws" not in json.dumps(t.view())
        assert all("hand" not in p for p in t.view()["players"])
        for p in t.view(watch=True)["players"][1:]:                    # only when the person asks for it
            assert len(p["hand"]) == p["cards"] and len(p["throws"]) <= 3
            throws_seen += bool(p["throws"])
        if t.current_seat != HUMAN:
            t.ai_step()
        elif t.state.phase == "draw":
            t.act({"type": "draw_stock"})
        else:
            t.act({"type": "discard", "card": next(c for c, why in t.view()["can"]["discard"].items() if why is None)})
    thoughts = json.loads(json.dumps(t.view()))["result"]["thoughts"]
    assert {x["seat"] for x in thoughts} == {1, 2, 3} and throws_seen
    assert "hand" not in t.view(watch=True)["players"][0]
    for x in thoughts:
        chances = [o["p"] for o in x["options"] if o["p"] is not None]
        assert chances == sorted(chances, reverse=True) and sum(chances) <= 1.0001 and x["turn"] >= 1
