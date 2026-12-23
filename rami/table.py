"""A full game for the web app: one person against AI players, round after round until 701 (RULES.md).

The web page never sees the GameState. It gets `view()`, which holds only what the person may know
(built from `observe`, like the AI's input), and sends `act({...})`. Every rule is checked here by the
engine, never in the page: a page can be changed by its visitor.

Cards travel as short texts: rank + suit + copy, e.g. "7H0" (first 7♥), "10S1", "JK2" (a joker).
"""

from __future__ import annotations

import random

from .cards import JOKER, RANK_NAMES, Card
from .engine import (DRAW, FINISH_RULE, JOKER_SPOT, MOVE_TYPES, OVER, STUCK_RULE, AddToMeld, Discard, DrawDiscard, DrawStock,
                     GameState, IllegalMove, Open, PutMeld, TakeJoker, _accepts, _joker_places)
from .explain import explain
from .meldgen import kind, melds_with_values
from .melds import check_meld

LIMIT = 701                 # this many points = eliminated
HUMAN = 0                   # the person's seat
LEVELS = ("easy", "medium", "hard")     # who the AIs are: players.EasyPlayer, the heuristic, the trained AI
_RANKS = {name: rank for rank, name in RANK_NAMES.items()}


class BadRequest(ValueError):
    """The page sent something that is not a legal move; the text is shown to the person."""


def card_id(card: Card) -> str:
    return f"JK{card.copy}" if card.is_joker else f"{RANK_NAMES.get(card.rank, card.rank)}{card.suit}{card.copy}"


def parse_card(text) -> Card:
    try:
        name, copy = text[:-1], int(text[-1])
        if name == "JK":
            return Card(JOKER, None, copy)
        rank = _RANKS.get(name[:-1]) or int(name[:-1])
        return Card(rank, name[-1], copy)
    except (TypeError, ValueError, IndexError, KeyError):
        raise BadRequest(f"unknown card: {str(text)[:20]}") from None


class Table:
    """Seat 0 is the person, the other seats are `ais` (Player objects, one per seat)."""

    def __init__(self, ais: list, seed: int | None = None, saved: dict | None = None, level: str = "hard",
                 tester: bool = False):
        if not 1 <= len(ais) <= 3:
            raise ValueError("1 to 3 AI players")
        self.ais = dict(enumerate(ais, start=1))
        self.level = level
        self.tester = tester                                # the AIs' cards are visible; fixed for the whole game
        self.rng = random.Random(seed)
        self.totals = [0] * (len(ais) + 1)
        self.eliminated = [False] * (len(ais) + 1)
        self.round_number = 0
        self.dealer = self.rng.randrange(len(ais) + 1)
        self.winners: list[int] | None = None               # set when the game is over
        if saved:                                           # continue a game from saved()
            self.totals = list(saved["totals"])
            self.eliminated = [total >= LIMIT for total in self.totals]
            self.round_number, self.dealer = saved["round"] - 1, saved["dealer"]
        self._start_round()

    def saved(self) -> dict | None:
        """What is needed to continue later: the scores. A round in progress is dealt again. None = game over."""
        if self.winners is not None:
            return None
        if self.round_over:
            return {"totals": self.totals[:], "round": self.round_number + 1, "dealer": self._next_active(self.dealer),
                    "level": self.level, "tester": self.tester}
        return {"totals": self.totals[:], "round": self.round_number, "dealer": self.dealer, "level": self.level,
                "tester": self.tester}

    # ----- what the page calls -----

    def act(self, action: dict) -> list[dict]:
        """Play the person's move. Returns the public events it caused. Raises BadRequest if illegal."""
        if self.round_over:
            raise BadRequest("the round is over")
        if self.current_seat != HUMAN:
            raise BadRequest("it is not your turn")
        move = self._to_move(action)
        try:
            return self._apply(move)
        except IllegalMove:
            raise BadRequest(self.state.why_illegal(move)) from None

    def check(self, cards) -> list[dict]:
        """Split these cards of mine into melds, in table order, with their points (nothing is played)."""
        if self.round_over or self.current_seat != HUMAN:
            raise BadRequest("it is not your turn")
        try:
            melds = [self._arrange(cards)]
        except BadRequest:
            melds = split_into_melds([self._mine(t) for t in _list(cards)])
            if not melds:
                raise
        return [{"cards": [card_id(c) for c in m], "value": check_meld(list(m)).value} for m in melds]

    def places(self, prepared) -> dict:
        """Before opening, plus cards are prepared one by one and played together (going out). With these
        cards prepared: how the table melds look, and where each other card of mine fits (nothing is played)."""
        if self.round_over or self.current_seat != HUMAN:
            raise BadRequest("it is not your turn")
        state, adds = self.state, self._adds(prepared)
        melds = state._simulate_adds(adds)
        if melds is None:
            raise BadRequest("that card does not fit there")
        used = [card for _, card, _ in adds]
        fits, joker_places = {}, {}
        for card in (c for c in state.hands[state.current] if c not in used):
            if state.opened[state.current]:
                fits[card_id(card)] = [m.id for m in state.table
                                       if any(state.is_legal(AddToMeld(m.id, card, side)) for side in (False, True))]
                # the melds with a joker I can swap for this card
                joker_places[card_id(card)] = [m.id for m in state.table if any(
                    c.is_joker and state.is_legal(TakeJoker(m.id, i, card)) for i, c in enumerate(m.cards))]
            else:
                fits[card_id(card)] = [i for i, m in melds.items() if any(kind(card) in side for side in _accepts(m))]
                # only to go out: the card takes the joker's place, the joker is out of the round (RULES.md section 11)
                joker_places[card_id(card)] = [i for i, m in melds.items() if kind(card) in _joker_places(m)]
        return {"add": fits, "joker": joker_places, "melds": {i: [card_id(c) for c in m.cards] for i, m in melds.items()}}

    def ai_step(self) -> list[dict]:
        """Play ONE move of the AI whose turn it is (the page can show the moves one by one)."""
        if self.round_over or self.current_seat == HUMAN:
            return []
        seat, ai = self.current_seat, self.ais[self.current_seat]
        obs, legal = self.state.observe(self.state.current), self.state.legal_moves()
        turn = self.state.turn_number // len(self.seats) + 1
        move = ai.choose(obs, legal)
        thought = getattr(ai, "thought", None)               # only the network players have thoughts
        overruled = getattr(ai, "overruled", False)          # Rayen's throwing rule changed the choice (spare.py)
        if thought and isinstance(move, Discard):
            self.throws[seat] = _best_throws(*thought, move)
            self.throws[seat][0]["rule"] = overruled
        thought = explain(obs, legal, *thought, move, overruled) if thought else None
        if thought:
            options = [{**o, "move": type(o["move"]).__name__, "cards": _cards_of(o["move"], obs)}
                       for o in thought["options"]]
            self.thoughts.append({"seat": seat, "turn": turn, "rule": thought["rule"], "options": options,
                                  "hand": [card_id(c) for c in obs.hand]})
        return self._apply(move)

    def next_round(self) -> None:
        if not self.round_over:
            raise BadRequest("the round is not over yet")
        if self.winners is not None:
            raise BadRequest("the game is over")
        self.dealer = self._next_active(self.dealer)
        self._start_round()

    def view(self) -> dict:
        """Everything the person may see, ready for JSON. In a tester game also the AIs' cards and
        their best throws (DECISIONS.md 2026-12-23)."""
        me = self.seats.index(HUMAN)
        obs = self.state.observe(me)
        my_turn = not self.round_over and self.current_seat == HUMAN
        view = {
            "round": self.round_number,
            "level": self.level,
            "tester": self.tester,
            "phase": "over" if self.round_over else obs.phase,
            "current": None if self.round_over else self.current_seat,
            "my_turn": my_turn,
            "hand": [card_id(c) for c in obs.hand],
            "players": [self._player_view(seat, obs) for seat in range(len(self.totals))],
            "stock": obs.stock_size,
            # the winner's last card is placed face down (RULES.md section 8)
            "discard_top": card_id(obs.discard_top) if obs.discard_top and obs.phase != OVER else None,
            "table": [{"id": i, "owner": self.seats[owner], "kind": k, "cards": [card_id(c) for c in cards]}
                      for i, owner, k, cards in obs.table],
            "needed": self.state._needed(),
            "can": self._allowed() if my_turn else None,
            "result": self.result,
            "winners": self.winners,
        }
        if self.tester:
            for player in view["players"]:
                seat = player["seat"]
                if seat != HUMAN and seat in self.seats:
                    player["hand"] = [card_id(c) for c in self.state.hands[self.seats.index(seat)]]
                    player["throws"] = self.throws.get(seat, [])
        return view

    # ----- the round -----

    @property
    def current_seat(self) -> int:
        return self.seats[self.state.current]

    @property
    def round_over(self) -> bool:
        return self.result is not None

    def _start_round(self) -> None:
        self.round_number += 1
        self.seats = [s for s, out in enumerate(self.eliminated) if not out]    # engine player -> seat
        self.state = GameState(len(self.seats), seed=self.rng.getrandbits(48), dealer=self.seats.index(self.dealer))
        self.result: dict | None = None
        self.throws: dict[int, list] = {}                    # per AI: its best 3 throws the last time it threw
        self.thoughts: list[dict] = []                       # what the AIs were thinking: secret until the round is over
        for seat in self.seats:
            if seat != HUMAN:
                self.ais[seat].start_round(self.rng.getrandbits(32))

    def _apply(self, move) -> list[dict]:
        seat = self.current_seat
        self.state.apply(move)
        _, move_type, cards = self.state.history[-1]
        went_out = self.state.phase == OVER
        event = {"seat": seat, "move": MOVE_TYPES[move_type].__name__,
                 "cards": [] if went_out else [card_id(c) for c in cards]}
        if went_out:
            self._finish(self.state.round_scores())
        elif not self.state.legal_moves():
            self._finish(None)                               # rules gap (LOG.md): the round does not count
        return [event]

    def _finish(self, scores: list[int] | None) -> None:
        by_seat = [None] * len(self.totals)
        if scores is not None:
            for player, score in enumerate(scores):
                by_seat[self.seats[player]] = score
                self.totals[self.seats[player]] += score
        for seat, total in enumerate(self.totals):
            self.eliminated[seat] = total >= LIMIT
        hands = [None] * len(self.totals)
        for player, hand in enumerate(self.state.hands):
            hands[self.seats[player]] = [card_id(c) for c in hand]
        self.result = {"winner": None if scores is None else self.seats[self.state.winner],
                       "scores": by_seat, "hands": hands, "cancelled": scores is None, "thoughts": self.thoughts}
        # RULES.md section 10: the game ends when 2 players are eliminated (1 in a game of two).
        needed_out = min(2, len(self.totals) - 1)
        if sum(self.eliminated) >= needed_out:
            self.winners = [s for s, out in enumerate(self.eliminated) if not out]
        elif self.eliminated[HUMAN]:
            self.winners = [s for s, out in enumerate(self.eliminated) if not out]    # nobody left to watch it

    def _next_active(self, seat: int) -> int:
        n = len(self.totals)
        return next((seat + i) % n for i in range(1, n + 1) if not self.eliminated[(seat + i) % n])

    # ----- view helpers -----

    def _player_view(self, seat: int, obs) -> dict:
        playing = seat in self.seats
        player = self.seats.index(seat) if playing else None
        return {"seat": seat, "name": "You" if seat == HUMAN else f"AI {seat}", "total": self.totals[seat],
                "eliminated": self.eliminated[seat], "dealer": seat == self.dealer,
                "cards": obs.hand_sizes[player] if playing else 0, "opened": bool(playing and obs.opened[player])}

    def _allowed(self) -> dict:
        """What the person can do now, and why not (the page greys out the rest)."""
        state, hand = self.state, self.state.hands[self.state.current]
        if state.phase == DRAW:
            return {"draw_stock": state.why_illegal(DrawStock()), "draw_discard": state.why_illegal(DrawDiscard())}
        places = self.places([])
        return {"meld": not state.discard_only,
                "opened": state.opened[state.current],
                # before opening: can I finish my whole hand now with cards added to the table?
                "go_out": (not state.opened[state.current] and not state.discard_only
                           and bool(state._going_out_with_plus(hand))),
                "discard": {card_id(c): state.why_illegal(Discard(c)) for c in hand},
                "add": places["add"], "joker": places["joker"], "refused": self._refused()}

    def _refused(self) -> dict:
        """First round, after opening: why a card that fits on the table may not go there now (the page says it)."""
        state, reasons = self.state, {}
        if not state.opened[state.current] or not state._first_lap():
            return reasons
        for card in state.hands[state.current]:
            for meld in state.table:
                moves = [AddToMeld(meld.id, card, side) for side in (False, True)]
                moves += [TakeJoker(meld.id, i, card) for i, c in enumerate(meld.cards) if c.is_joker]
                for move in moves:
                    problem = state.why_illegal(move) or ""
                    if problem == FINISH_RULE or problem.startswith(STUCK_RULE):
                        reasons.setdefault(card_id(card), problem)
        return reasons

    # ----- from the page's words to an engine move -----

    def _to_move(self, action: dict):
        if not isinstance(action, dict):
            raise BadRequest("not a move")
        kind = action.get("type")
        if kind == "draw_stock":
            return DrawStock()
        if kind == "draw_discard":
            return DrawDiscard()
        if kind == "discard":
            return Discard(self._mine(action.get("card")))
        if kind == "open":
            melds = tuple(self._arrange(cards) for cards in _list(action.get("melds")))
            return Open(melds, self._adds(action.get("adds", [])))
        if kind == "meld":
            return PutMeld(self._arrange(action.get("cards")))
        if kind == "add":
            return self._add(_number(action.get("meld")), self._mine(action.get("card")), action.get("at_start"))
        if kind == "take_joker":
            return self._take_joker(_number(action.get("meld")), self._mine(action.get("card")))
        raise BadRequest("unknown move")

    def _adds(self, items) -> tuple:
        adds = []
        for add in _list(items):
            if not isinstance(add, dict):
                raise BadRequest("not a move")
            meld_id, card, at_start = _number(add.get("meld")), self._mine(add.get("card")), add.get("at_start")
            if at_start is None:                             # where it fits, after the adds before it
                places = (False, True, JOKER_SPOT)
                at_start = next((p for p in places if self.state._simulate_adds((*adds, (meld_id, card, p)))
                                 is not None), False)
            adds.append((meld_id, card, JOKER_SPOT if at_start == JOKER_SPOT else bool(at_start)))
        return tuple(adds)

    def _mine(self, text) -> Card:
        card = parse_card(text)
        if card not in self.state.hands[self.state.current]:
            raise BadRequest("that card is not in your hand")
        return card

    def _arrange(self, texts) -> tuple:
        """The chosen cards as a meld in table order. The person's own order is kept if it is valid (it says
        what a joker stands for); otherwise the arrangement worth the most points."""
        cards = [self._mine(t) for t in _list(texts)]
        if len(set(cards)) != len(cards):
            raise BadRequest("a card is used twice")
        if check_meld(cards):
            return tuple(cards)
        options = [(value, m) for m, value in melds_with_values(cards) if len(m) == len(cards)]
        if not options:
            raise BadRequest(f"not a valid run or set: {' '.join(map(str, cards))}")
        return max(options, key=lambda o: o[0])[1]

    def _add(self, meld_id: int, card: Card, at_start) -> AddToMeld:
        """Without `at_start`, use the side where the card fits (the end first)."""
        if at_start is not None:
            return AddToMeld(meld_id, card, bool(at_start))
        sides = [AddToMeld(meld_id, card, False), AddToMeld(meld_id, card, True)]
        return next((m for m in sides if self.state.is_legal(m)), sides[0])

    def _take_joker(self, meld_id: int, card: Card) -> TakeJoker:
        meld = self.state._meld(meld_id)
        spots = [TakeJoker(meld_id, i, card) for i, c in enumerate(meld.cards) if c.is_joker] if meld else []
        if not spots:
            raise BadRequest("there is no joker in that meld")
        return next((m for m in spots if self.state.is_legal(m)), spots[0])


def _best_throws(allowed: list, probabilities, move) -> list[dict]:
    """The 3 cards an AI most wanted to throw, the thrown one first. p None: it had no choice."""
    if probabilities is None:
        return [{"card": card_id(move.card), "p": None}]
    options = [(m == move, p, m.card) for m, p in zip(allowed, probabilities) if isinstance(m, Discard)]
    options.sort(key=lambda o: (o[0], o[1]), reverse=True)
    return [{"card": card_id(card), "p": p} for _, p, card in options[:3]]


def _cards_of(move, obs) -> list[str]:
    """The cards a move plays, for the page (the first of them is the one that matters)."""
    if isinstance(move, DrawDiscard):
        return [card_id(obs.discard_top)]
    if isinstance(move, Open):
        return [card_id(c) for meld in move.melds for c in meld] + [card_id(c) for _, c, _ in move.adds]
    if isinstance(move, PutMeld):
        return [card_id(c) for c in move.cards]
    return [] if isinstance(move, DrawStock) else [card_id(move.card)]


def split_into_melds(cards: list[Card]) -> list[tuple] | None:
    """Use ALL these cards in melds; of the ways to do it, the one worth the most points. None if impossible."""
    memo: dict = {}

    def best(left: tuple):
        if not left:
            return 0, []
        if left[0].is_joker:                                # only jokers left (they are last): no meld
            return None
        if left not in memo:
            answer = None
            for meld, value in melds_with_values(list(left)):
                if left[0] in meld:                         # the first card must go somewhere
                    rest = best(tuple(c for c in left if c not in meld))
                    if rest and (answer is None or value + rest[0] > answer[0]):
                        answer = value + rest[0], [meld, *rest[1]]
            memo[left] = answer
        return memo[left]

    if len(set(cards)) != len(cards):
        return None
    found = best(tuple(sorted(cards, key=lambda c: (c.is_joker, c.suit or "", c.rank, c.copy))))
    return found[1] if found else None


def _list(value) -> list:
    if not isinstance(value, list) or len(value) > 20:
        raise BadRequest("not a move")
    return value


def _number(value) -> int:
    if not isinstance(value, int):
        raise BadRequest("not a move")
    return value
