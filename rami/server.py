"""The web app's server: connects the page (web/) to the game table and the AI.

    python -m rami.server [--model runs/run9/model_0350.pt] [--port 8000]

POST /api/games                 new game            -> {id, view}     may send {"level": "easy" | "medium" | "hard", "pin": ...}
GET  /api/games/{id}            the game now        -> {view}
POST /api/games/{id}/act        my move             -> {view, events}
POST /api/games/{id}/check      split into melds    -> {melds: [{cards, value}]}
POST /api/games/{id}/places     where do cards fit? -> {add, melds}
POST /api/games/{id}/ai       one AI move         -> {view, events}
POST /api/games/{id}/next       next round          -> {view}
POST /api/tester                {pin}: is it right? -> {ok}
POST /api/ask                   the portfolio page's assistant (rami/assistant.py) -> {answer}

A game started with the right PIN is a tester game: its views show the AIs' cards. No other game ever does (tester.py).
The scores are saved in runs/games.json, so a game continues after a restart (the round is dealt again). It listens on this computer only (127.0.0.1).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import threading
from collections import OrderedDict
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .assistant import Assistant, AssistantError, clean
from .players import EasyPlayer, HeuristicPlayer
from .table import LEVELS, BadRequest, Table
from .tester import Pin, PinError

MAX_GAMES = 100             # the oldest game is forgotten when there are more
SAVE_FILE = Path(__file__).parent.parent / "runs" / "games.json"
PAGE = Path(__file__).parent.parent / "web" / "dist"
KEY_FILE = Path(__file__).parent.parent / ".env"        # only on our own computer; Git ignores it


def create_app(make_ais, save_file: Path | None = None, assistant: Assistant | None = None,
               pin: Pin | None = None) -> FastAPI:
    """`make_ais(level)` returns the 3 AI players of a new game (each game needs its own: they remember things)."""
    # Every endpoint is `async def` on purpose: FastAPI runs those in the main thread, plain `def` ones in helper
    # threads, where PyTorch 2.14 on Python 3.15 (Windows) crashed the whole server (LOG.md 2026-12-21).
    app = FastAPI(title="Rami")
    # The portfolio page has another address: browsers let it ask only if it is on this list.
    app.add_middleware(CORSMiddleware, allow_methods=["POST"], allow_headers=["Content-Type"],
                       allow_origins=os.environ.get("PORTFOLIO_URL", "http://127.0.0.1:5174 http://localhost:5174").split())
    pin = pin or Pin(None)
    games: OrderedDict[str, tuple[Table, threading.Lock]] = OrderedDict()
    games_lock = threading.Lock()
    saves: dict[str, dict] = json.loads(save_file.read_text()) if save_file and save_file.exists() else {}
    for game_id, saved in saves.items():
        level = saved.get("level", "hard")                  # games saved before there were levels
        games[game_id] = (Table(make_ais(level), saved=saved, level=level, tester=saved.get("tester", False)),
                          threading.Lock())

    def save(game_id: str, table: Table) -> None:
        """Write the scores to disk, only when they changed (once per round)."""
        with games_lock:
            now = table.saved()
            if save_file is None or saves.get(game_id) == now:
                return
            saves[game_id] = now
            for old in [i for i, s in saves.items() if s is None or i not in games]:
                del saves[old]
            part = save_file.with_suffix(".part")           # never leave a half-written file
            part.write_text(json.dumps(saves))
            part.replace(save_file)

    def find(game_id: str):
        with games_lock:
            if game_id not in games:
                raise HTTPException(404, "this game no longer exists")
            games.move_to_end(game_id)
            return games[game_id]

    def play(game_id: str, change) -> dict:
        table, lock = find(game_id)
        with lock:                                          # two clicks at once: one after the other
            try:
                events = change(table)
            except BadRequest as problem:
                raise HTTPException(400, str(problem)) from None
            save(game_id, table)
            return {"view": table.view(), "events": events or []}

    @app.post("/api/games")
    async def new_game(request: Request, wish: dict | None = Body(None)) -> dict:
        wish = wish or {}
        level = wish.get("level", "hard")
        if level not in LEVELS:
            raise HTTPException(400, "unknown level")
        if "pin" in wish:
            check_pin(request, wish["pin"])
        # an id nobody can guess
        game_id, table = secrets.token_urlsafe(16), Table(make_ais(level), level=level, tester="pin" in wish)
        with games_lock:
            games[game_id] = (table, threading.Lock())
            while len(games) > MAX_GAMES:
                games.popitem(last=False)
        save(game_id, table)
        return {"id": game_id, "view": table.view()}

    def visitor(request: Request) -> str:
        # Behind Render the visitor's address is in this header. It can be faked, so the limits per day are the real guard.
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        return forwarded or (request.client.host if request.client else "?")

    def check_pin(request: Request, given) -> None:
        try:
            pin.check(given, visitor(request))
        except PinError as problem:
            raise HTTPException(problem.status, str(problem)) from None

    @app.post("/api/tester")
    async def tester(request: Request, body: dict = Body()) -> dict:
        check_pin(request, body.get("pin"))
        return {"ok": True}

    @app.get("/api/games/{game_id}")
    async def look(game_id: str) -> dict:
        return play(game_id, lambda table: None)

    @app.post("/api/games/{game_id}/act")
    async def act(game_id: str, action: dict = Body()) -> dict:
        return play(game_id, lambda table: table.act(action))

    def ask(game_id: str, question) -> dict:                # like play, but nothing changes
        table, lock = find(game_id)
        with lock:
            try:
                return question(table)
            except BadRequest as problem:
                raise HTTPException(400, str(problem)) from None

    @app.post("/api/games/{game_id}/check")
    async def check(game_id: str, cards: list = Body()) -> dict:
        return ask(game_id, lambda table: {"melds": table.check(cards)})

    @app.post("/api/games/{game_id}/places")
    async def places(game_id: str, prepared: list = Body()) -> dict:
        return ask(game_id, lambda table: table.places(prepared))

    @app.post("/api/games/{game_id}/ai")
    async def ai(game_id: str) -> dict:
        return play(game_id, lambda table: table.ai_step())

    @app.post("/api/games/{game_id}/next")
    async def next_round(game_id: str) -> dict:
        return play(game_id, lambda table: table.next_round())

    @app.post("/api/ask")
    async def ask_assistant(request: Request, body: dict = Body()) -> dict:
        try:
            question, before = clean(body)
            if assistant is None:
                raise AssistantError("The assistant is not switched on yet.", 503)
            assistant.count(visitor(request))
            # In a helper thread, so that the games go on while Cloudflare thinks (no PyTorch in there).
            return {"answer": await asyncio.to_thread(assistant.answer, question, before)}
        except AssistantError as problem:
            raise HTTPException(problem.status, str(problem)) from None

    if PAGE.exists():                                       # after `npm run build`; in development Vite serves it
        app.mount("/", StaticFiles(directory=PAGE, html=True))
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/run9/model_0350.pt")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside the Docker box, so the box can be reached")
    args = parser.parse_args()

    import uvicorn
    SAVE_FILE.parent.mkdir(exist_ok=True)
    read_keys(KEY_FILE)
    uvicorn.run(create_app(ai_maker(args.model), SAVE_FILE, Assistant.from_environment(), Pin.from_environment()),
                host=args.host, port=args.port)


def read_keys(file: Path) -> None:
    """Lines like NAME=value become environment variables. Online, Render sets them instead."""
    if file.exists():
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            name, equals, value = line.partition("=")
            if equals and not name.lstrip().startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def ai_maker(model_file: str):
    """Returns make_ais. Hard: 3 AI players with Rayen's throwing rule (DECISIONS.md 2026-12-21), sharing one network."""
    from .spare import SpareRule
    if model_file.endswith(".onnx"):                        # the Docker box: no PyTorch
        from .netplay import OnnxPlayer, open_session
        base, network = OnnxPlayer, open_session(model_file)
    else:
        import torch

        from .model import NetPlayer, load_player
        torch.set_num_threads(2)
        base, network = NetPlayer, load_player(model_file).model

    class SparePlayer(SpareRule, base):
        doubles = doubles_first = True
        whole_hand = "always"

    players = {"easy": EasyPlayer, "medium": HeuristicPlayer, "hard": lambda: SparePlayer(network)}
    return lambda level="hard": [players[level]() for _ in range(3)]

if __name__ == "__main__":
    main()
