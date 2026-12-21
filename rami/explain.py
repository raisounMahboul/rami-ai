"""What an AI player was thinking, for the web page (DECISIONS.md 2026-12-21: percentages + card facts).

Two different things, never mixed:
- options: the network's own numbers, the probability it gave to each move (its best 3);
- facts:   counted by our code from the cards that player could see. They help to understand the
           choice, but they are NOT the network's reasons: nobody can read those directly.
"""

from __future__ import annotations

from .encoding import unseen_counts
from .engine import Discard, Observation, Open
from .guide import goes_out, leftovers
from .hints import live_outs, meld_points
from .melds import check_meld

SHOWN = 3


def explain(obs: Observation, legal: list, allowed: list, probabilities, move, overruled=False) -> dict | None:
    """None if there was no choice at all (one legal move).
    allowed: the moves left after the fixed rules of guide.py; probabilities: one per allowed move, or None.
    overruled: Rayen's throwing rule (spare.py) chose this move, not the network; it is listed first."""
    if len(legal) == 1:
        return None
    if probabilities is None or len(allowed) == 1:
        rule = "finish" if goes_out(move, len(obs.hand)) else "waited"
        return {"rule": rule, "options": [_option(obs, legal, move, None)]}
    best = sorted(range(len(allowed)), key=lambda i: (overruled and allowed[i] != move, -probabilities[i]))[:SHOWN]
    fixed = len(allowed) < len(legal)                       # a rule removed the other moves
    rule = None if not fixed else "finish" if goes_out(move, len(obs.hand)) else "waited"
    if overruled:
        rule = "spare"
    return {"rule": rule, "options": [_option(obs, legal, allowed[i], float(probabilities[i])) for i in best]}


def _option(obs: Observation, legal: list, move, probability: float | None) -> dict:
    return {"move": move, "p": probability, "facts": _facts(obs, legal, move)}


def _facts(obs: Observation, legal: list, move) -> dict:
    if isinstance(move, Discard):
        discards = [m for m in legal if isinstance(m, Discard)]
        return {"meld_points_lost": meld_points(obs, discards)[1][discards.index(move)],
                "live_cards": live_outs(move.card, obs.hand, unseen_counts(obs))}
    if isinstance(move, Open):
        return {"points": sum(check_meld(list(m)).value for m in move.melds),
                "cards_left": len(leftovers(move, obs.hand))}
    return {}
