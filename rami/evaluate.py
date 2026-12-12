"""Evaluation harness: the project's ruler (Phase 1).

How it measures (DECISIONS.md):
- "Better" = a lower average round score (winner -10, never opened +100, else the cards left in hand).
- Seats are fixed for the whole test; the dealer moves one seat every round (RULES.md section 10).
- Test deals are seeded: round r uses seed TEST_SEED_START + r, so every version of a player
  is graded on exactly the same deals. Training must use other seeds (TRAIN_SEED_START and up),
  so a trained player has never seen the test deals.
- Each result has a 95% confidence interval: mean ± 1.96 x standard error.

Usage:  python -m rami.evaluate --rounds 1000 --workers 12 --players heuristic,random,random,random
"""

from __future__ import annotations

import argparse
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from .engine import OVER, GameState
from .players import PLAYERS, Player

TEST_SEED_START = 1
TRAIN_SEED_START = 1_000_000
MOVE_CAP = 3000      # a round that is not over after this many moves is "cut off" (see DECISIONS.md)


@dataclass
class RoundResult:
    round_index: int
    dealer: int
    scores: list | None     # one score per seat, None if the round was cut off
    winner: int | None
    opened: list
    moves: int
    stuck: bool = False     # stopped because no legal move existed (a rules gap), not scored


@dataclass
class SeatSummary:
    seat: int
    name: str
    rounds: int             # finished rounds (cut-off rounds are not scored)
    mean_score: float
    ci95: float             # half-width of the 95% confidence interval
    win_rate: float
    never_opened_rate: float
    rounds_as_dealer: int


def play_round(players: list[Player], round_index: int, seed_start: int = TEST_SEED_START) -> RoundResult:
    """Play one seeded round. Seat i is players[i]; the dealer is seat round_index % players."""
    n = len(players)
    seed = seed_start + round_index
    dealer = round_index % n
    state = GameState(n, seed=seed, dealer=dealer)
    for seat, player in enumerate(players):
        player.start_round(seed * 16 + seat)
    moves = 0
    while state.phase != OVER and moves < MOVE_CAP:
        seat = state.current
        legal = state.legal_moves()
        if not legal:
            # No legal move: a gap in the rules (DECISIONS.md, 2026-12-12). The round is stopped and
            # not scored, like a cut-off round; `stuck` counts them so new gaps are noticed.
            return RoundResult(round_index, dealer, None, None, list(state.opened), moves, stuck=True)
        state.apply(players[seat].choose(state.observe(seat), legal))
        moves += 1
    scores = state.round_scores() if state.phase == OVER else None
    return RoundResult(round_index, dealer, scores, state.winner, list(state.opened), moves)


def _play_rounds(args) -> list[RoundResult]:
    players, indexes, seed_start = args
    return [play_round(players, i, seed_start) for i in indexes]


def run_rounds(players: list[Player], rounds: int, workers: int = 1,
               seed_start: int = TEST_SEED_START) -> list[RoundResult]:
    """Play rounds 0..rounds-1. The results do not depend on the number of workers."""
    if workers <= 1:
        return _play_rounds((players, range(rounds), seed_start))
    chunk = 10
    jobs = [(players, range(i, min(i + chunk, rounds)), seed_start) for i in range(0, rounds, chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for part in pool.map(_play_rounds, jobs) for r in part]


def summarize(players: list[Player], results: list[RoundResult]) -> list[SeatSummary]:
    finished = [r for r in results if r.scores is not None]
    summaries = []
    for seat, player in enumerate(players):
        scores = [r.scores[seat] for r in finished]
        n = len(scores)
        mean = statistics.mean(scores) if scores else float("nan")
        ci95 = 1.96 * statistics.stdev(scores) / math.sqrt(n) if n > 1 else float("nan")
        summaries.append(SeatSummary(
            seat=seat,
            name=player.name,
            rounds=n,
            mean_score=mean,
            ci95=ci95,
            win_rate=sum(r.winner == seat for r in finished) / n if n else float("nan"),
            never_opened_rate=sum(not r.opened[seat] for r in finished) / n if n else float("nan"),
            rounds_as_dealer=sum(r.dealer == seat for r in results),
        ))
    return summaries


def report(players: list[Player], results: list[RoundResult]) -> str:
    stuck = sum(r.stuck for r in results)
    cut_off = sum(r.scores is None for r in results) - stuck
    lines = [f"{len(results)} rounds, {cut_off} cut off after {MOVE_CAP} moves, {stuck} stuck (no legal move); "
             f"neither is scored",
             f"{'seat':<5}{'player':<12}{'avg score':>16}{'win':>8}{'never opened':>14}{'dealt':>7}"]
    for s in summarize(players, results):
        lines.append(f"{s.seat:<5}{s.name:<12}{s.mean_score:>9.1f} ± {s.ci95:<4.1f}"
                     f"{s.win_rate:>8.1%}{s.never_opened_rate:>14.1%}{s.rounds_as_dealer:>7}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--players", default="random,random,random,random",
                        help="comma-separated, one per seat, e.g. heuristic,random,random,random")
    args = parser.parse_args()
    players: list[Player] = [PLAYERS[name]() for name in args.players.split(",")]
    print(report(players, run_rounds(players, args.rounds, args.workers)))


if __name__ == "__main__":
    main()
