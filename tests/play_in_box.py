"""Play one whole round against a running game server, over the network. Used on the Docker box.

    python tests/play_in_box.py http://localhost:8080
"""
import re
import sys
import time

import httpx


def main(address: str) -> None:
    web = httpx.Client(base_url=address, timeout=60)
    for _ in range(60):                                        # the box needs a moment to start
        try:
            page = web.get("/")
            break
        except httpx.TransportError:
            time.sleep(1)
    else:
        sys.exit("the box does not answer after 60 seconds")
    files = re.findall(r'(?:src|href)="(/[^"]+)"', page.raise_for_status().text)
    assert files, "the page has no script or style"
    for file in files:
        web.get(file).raise_for_status()

    new = web.post("/api/games").raise_for_status().json()
    url, view = f"/api/games/{new['id']}", new["view"]
    for _ in range(3000):
        if view["phase"] == "over":
            break
        if not view["my_turn"]:
            answer = web.post(f"{url}/ai")
        elif view["phase"] == "draw":
            answer = web.post(f"{url}/act", json={"type": "draw_stock"})
        else:
            card = next(c for c, problem in view["can"]["discard"].items() if problem is None)
            answer = web.post(f"{url}/act", json={"type": "discard", "card": card})
        view = answer.raise_for_status().json()["view"]
    assert view["phase"] == "over", "the round never ended"
    print("the page opens and a whole round was played, scores:", view["result"]["scores"])


if __name__ == "__main__":
    main(sys.argv[1])
