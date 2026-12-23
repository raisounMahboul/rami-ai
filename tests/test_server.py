import json

import pytest
from fastapi.testclient import TestClient

from rami import server
from rami.players import HeuristicPlayer


@pytest.fixture
def client():
    return TestClient(server.create_app(lambda level: [HeuristicPlayer() for _ in range(3)]))


def test_play_until_a_round_is_over(client):
    new = client.post("/api/games").json()
    url, view = f"/api/games/{new['id']}", new["view"]
    for _ in range(3000):
        if view["phase"] == "over":
            break
        if not view["my_turn"]:
            answer = client.post(f"{url}/ai")
        elif view["phase"] == "draw":
            answer = client.post(f"{url}/act", json={"type": "draw_stock"})
        else:
            card = next(c for c, problem in view["can"]["discard"].items() if problem is None)
            answer = client.post(f"{url}/act", json={"type": "discard", "card": card})
        assert answer.status_code == 200
        view = answer.json()["view"]
    assert view["result"]["scores"][0] == 100                      # I never opened
    assert client.post(f"{url}/next").json()["view"]["round"] == 2


def test_mistakes_get_a_clear_answer(client):
    url = f"/api/games/{client.post('/api/games').json()['id']}"
    assert client.post("/api/games/nope/ai").status_code == 404
    assert client.post(f"{url}/next").json() == {"detail": "the round is not over yet"}
    assert client.post(f"{url}/act", json={"type": "win"}).status_code == 400
    assert client.post(f"{url}/act", json=[1, 2]).status_code == 422


def test_games_are_separate_and_the_oldest_is_forgotten(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_GAMES", 2)
    ids = [client.post("/api/games").json()["id"] for _ in range(3)]
    assert len(set(ids)) == 3
    assert [client.get(f"/api/games/{i}").status_code for i in ids] == [404, 200, 200]


def test_scores_survive_a_restart(tmp_path):
    def start():
        return TestClient(server.create_app(lambda level: [HeuristicPlayer() for _ in range(3)], tmp_path / "games.json"))

    first = start()
    game_id = first.post("/api/games").json()["id"]
    (tmp_path / "games.json").write_text(json.dumps({game_id: {"totals": [2, 750, -10, 100], "round": 4, "dealer": 2}}))
    view = start().get(f"/api/games/{game_id}").json()["view"]
    assert [p["total"] for p in view["players"]] == [2, 750, -10, 100]
    assert (view["round"], view["players"][1]["eliminated"], view["players"][2]["dealer"]) == (4, True, True)
    assert view["phase"] == "play" and view["current"] == 2


def test_the_ai_always_runs_in_the_main_thread():
    import inspect

    from rami.server import create_app
    # PyTorch in a helper thread crashes the server (LOG.md 2026-12-21); FastAPI uses one for plain `def` endpoints
    api = [r for r in create_app(lambda level: []).routes if getattr(r, "path", "").startswith("/api/")]
    assert len(api) == 8 and all(inspect.iscoroutinefunction(r.endpoint) for r in api)


def test_levels(tmp_path):
    asked, file = [], tmp_path / "games.json"
    make = lambda level: asked.append(level) or [HeuristicPlayer() for _ in range(3)]
    client = TestClient(server.create_app(make, file))
    assert client.post("/api/games").json()["view"]["level"] == "hard"          # without a wish: the trained AI
    easy = client.post("/api/games", json={"level": "easy"}).json()
    assert easy["view"]["level"] == "easy" and asked == ["hard", "easy"]
    for bad in ({"level": "god"}, {"level": ["easy"]}, {"level": None}):
        assert client.post("/api/games", json=bad).status_code == 400
    again = TestClient(server.create_app(make, file))                           # a restart keeps the level
    assert again.get(f"/api/games/{easy['id']}").json()["view"]["level"] == "easy"
