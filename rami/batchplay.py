"""Batched playing (DECISIONS.md, 2026-12-12: option A): many games side by side in one worker.

Before: each game asked the network about one move at a time (a batch of 1).
Now: a game is a generator that PAUSES when a network player must choose. The worker runs
`games_at_once` games, collects the paused questions, asks each network once for all of them
(one batch per model), and resumes every game with its answer. Heuristic and random players
answer immediately and never pause.

The moves are the same as playing one by one: every network seat keeps its own random generator,
seeded per round, so batching changes the speed, not the games (up to tiny float rounding).
"""

from __future__ import annotations

import numpy as np
import torch

from .engine import OVER, GameState, Open
from .evaluate import MOVE_CAP, RoundResult
from .guide import WaitTracker
from .model import encode, to_batch
from .players import Player


class NetSeat(Player):
    """A seat played by a network, through the batch. `model_key` says which network."""

    name = "net"

    def __init__(self, model_key, greedy: bool = False, record: bool = False):
        self.model_key, self.greedy, self.record = model_key, greedy, record
        self.generator = torch.Generator()
        self.steps: list[dict] = []          # PPO data, only when record=True (the learner)
        self.tracker = WaitTracker()         # guide.py: go out when possible, wait max 3 turns

    def start_round(self, seed: int) -> None:
        self.generator.manual_seed(seed)
        self.steps = []
        self.tracker.reset()


def round_generator(players: list[Player], round_index: int, seed_start: int):
    """One round, like evaluate.play_round, but pauses with (seat, obs, legal) when a NetSeat must choose.
    Returns a RoundResult (as the generator's return value)."""
    n = len(players)
    seed = seed_start + round_index
    dealer = round_index % n
    state = GameState(n, seed=seed, dealer=dealer)
    for seat, player in enumerate(players):
        player.start_round(seed * 16 + seat)
    moves = 0
    while state.phase != OVER and moves < MOVE_CAP:
        legal = state.legal_moves()
        if not legal:
            return RoundResult(round_index, dealer, None, None, list(state.opened), moves, stuck=True)
        player = players[state.current]
        obs = state.observe(state.current)
        if isinstance(player, NetSeat):
            allowed = player.tracker.filter(obs, legal)
            move = allowed[0] if len(allowed) == 1 else (yield player, obs, allowed)
            player.tracker.record(obs, legal, move)
        else:
            move = player.choose(obs, legal)
        state.apply(move)
        moves += 1
    scores = state.round_scores() if state.phase == OVER else None
    return RoundResult(round_index, dealer, scores, state.winner, list(state.opened), moves)


@torch.inference_mode()
def _answer(model, questions):
    """questions: list of (seat, obs, legal) for one model. Returns one move per question."""
    samples = [encode(obs, legal, seat.tracker.waited) for seat, obs, legal in questions]
    logits, values = model(**to_batch(samples, "cpu"))
    log_probs = torch.log_softmax(logits, dim=1)
    moves = []
    for row, ((seat, obs, legal), sample) in enumerate(zip(questions, samples)):
        n = len(legal)
        if seat.greedy:
            index = int(logits[row, :n].argmax())
        else:
            index = int(torch.multinomial(log_probs[row, :n].exp(), 1, generator=seat.generator))
        if seat.record:
            sample["history"] = sample["history"].astype(np.uint8)   # whole counts only: 4x smaller to send
            seat.steps.append({**sample, "action": index, "logp": float(log_probs[row, index]),
                               "value": float(values[row]), "opened": isinstance(legal[index], Open)})
        moves.append(legal[index])
    return moves


def play_batched(games: list[tuple[list[Player], int, int]], models: dict, games_at_once: int = 16):
    """games: (players, round_index, seed_start) per round. models: model_key -> network.
    Returns one RoundResult per game, in the same order."""
    results = [None] * len(games)
    waiting = list(range(len(games)))[::-1]          # games not started yet (pop from the end)
    running = {}                                     # game index -> (generator, pending question)

    def start_next():
        while waiting and len(running) < games_at_once:
            i = waiting.pop()
            players, round_index, seed_start = games[i]
            gen = round_generator(players, round_index, seed_start)
            try:
                running[i] = (gen, next(gen))
            except StopIteration as done:            # a round with no network decision at all
                results[i] = done.value

    start_next()
    while running:
        by_model: dict = {}
        for i, (_, question) in running.items():
            by_model.setdefault(question[0].model_key, []).append(i)
        answers = {}
        for key, ids in by_model.items():
            for i, move in zip(ids, _answer(models[key], [running[i][1] for i in ids])):
                answers[i] = move
        for i, move in answers.items():
            gen = running[i][0]
            try:
                running[i] = (gen, gen.send(move))
            except StopIteration as done:
                results[i] = done.value
                del running[i]
        start_next()
    return results
