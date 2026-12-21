"""Turning what a player sees into numbers for the network.

DECISIONS.md: "What the AI sees" = C (full history), then 2026-12-12: B + some A + card tracking.

Inputs:
- state:   one vector about the present (own hand, top discard, table, hand sizes, who opened, ...).
- grid:    GRID_CHANNELS pictures of the cards, 4 rows (♥ ♦ ♣ ♠) x 14 columns (A 2 .. K A).
           The Ace is in the first AND the last column, so Q-K-A is a line too. Runs are rows,
           sets are columns, so a convolution can see them:
             0 my hand · 1 unseen copies (still in the stock or in other hands; 0 = dead card)
             2 cards on the table · 3 top of the discard pile
             4 cards the next player took from the discard pile · 5 cards the next player threw
- history: the last HISTORY_LEN public moves, one vector per move (who, what kind, which cards).
- moves:   one vector per legal move, plus hints for discards (partners in hand, points, unseen copies),
           and move_card: the grid position of the single card the move plays (-1 if none).

Players are written relative to the observer: 0 = me, 1 = the next player, and so on.
"""

from __future__ import annotations

import numpy as np

from .cards import SUITS, Card, hand_value
from .engine import MOVE_TYPES, AddToMeld, Discard, DrawDiscard, Observation, Open, PutMeld, TakeJoker
from .guide import MAX_WAIT, connectors, goes_out, leftovers
from .hints import live_outs, meld_points, points_needed, waiting_cards
from .players import _fits_meld, usefulness

KINDS = 53                      # 52 normal cards (by rank and suit) + the joker
JOKER_INDEX = 52
MAX_PLAYERS = 4
HISTORY_LEN = 128               # the network sees the last 128 public moves
GRID_CHANNELS = 6
GRID_COLUMNS = 14               # A 2 3 ... K A

EVENT_DIM = len(MOVE_TYPES) + MAX_PLAYERS + KINDS                       # 7 + 4 + 53 = 64
OLD_STATE_DIM = 3 * KINDS + 2 * MAX_PLAYERS + 2 + 2 + 1 + 2 + 1         # 175 (runs 3-5)
OLD_MOVE_DIM = len(MOVE_TYPES) + 2 * KINDS + 1 + 3                      # 117 (runs 3-5)
# 2026-12-12 (B + C): wait hints in the state, going-out / opening / take-discard hints on the moves.
# New columns go at the END of each part, so older models load with zero weights on them (model.py).
# 2026-12-21 (run 8): opening hints from hints.py, two more columns at the end of each part.
STATE_DIM = OLD_STATE_DIM + 6    # can open, best opening's leftovers, live joiners for them, turns waited,
                                 # my meld points, points still missing to open
MOVE_DIM = OLD_MOVE_DIM + 11     # goes out, this opening's leftovers, live joiners for them,
                                 # take-discard: fits the table, partners in my hand, points, unseen copies,
                                 # discard: meld points lost, live cards that would complete its combos,
                                 # (run 10) the same without my finished melds, a double waiting for the same thing


def kind_index(card: Card) -> int:
    return JOKER_INDEX if card.is_joker else SUITS.index(card.suit) * 13 + card.rank - 1


def card_counts(cards) -> np.ndarray:
    counts = np.zeros(KINDS, dtype=np.float32)
    for c in cards:
        counts[kind_index(c)] += 1
    return counts


def to_grid(counts: np.ndarray) -> np.ndarray:
    """53 counts -> 4 x 14 picture (the joker is not on the grid; the Ace is in columns 0 and 13)."""
    grid = np.zeros((4, GRID_COLUMNS), dtype=np.float32)
    grid[:, :13] = counts[:52].reshape(4, 13)
    grid[:, 13] = grid[:, 0]
    return grid


def unseen_counts(obs: Observation) -> np.ndarray:
    """Copies of each card not visible to me: 2 per card (4 jokers) minus my hand, the table, the discard pile."""
    total = np.full(KINDS, 2.0, dtype=np.float32)
    total[JOKER_INDEX] = 4.0
    table_cards = [c for _, _, _, cards in obs.table for c in cards]
    seen = card_counts(obs.hand) + card_counts(table_cards) + card_counts(obs.discard_pile)
    return np.maximum(total - seen, 0.0)


def _next_player_cards(obs: Observation) -> tuple[list, list]:
    """Cards the player after me took from the discard pile, and cards they threw (this round)."""
    nxt = (obs.player + 1) % len(obs.hand_sizes)
    took, threw = [], []
    for player, move_type, cards in obs.history:
        if player != nxt:
            continue
        if MOVE_TYPES[move_type] is DrawDiscard:
            took.extend(cards)
        elif MOVE_TYPES[move_type] is Discard:
            threw.extend(cards)
    return took, threw


def _relative(values: tuple, me: int) -> list:
    """Reorder per-seat values so index 0 is `me`, 1 the next player, ...; pad to MAX_PLAYERS."""
    n = len(values)
    rel = [values[(me + i) % n] for i in range(n)]
    return rel + [0] * (MAX_PLAYERS - n)


def live_joiners(cards: list[Card], unseen: np.ndarray) -> float:
    """Live copies of cards that could join these cards (guide.connectors). 0 = what I need is dead."""
    return float(sum(unseen[SUITS.index(s) * 13 + r - 1] for c in cards for r, s in connectors(c)))


def open_hints(obs: Observation, moves: list, unseen: np.ndarray | None = None) -> list:
    """Per move: None, or (cards left in hand after this opening, live joiners for those cards)."""
    if unseen is None:
        unseen = unseen_counts(obs)
    hints = []
    for move in moves:
        if isinstance(move, Open):
            left = leftovers(move, obs.hand)
            hints.append((len(left), live_joiners(left, unseen)))
        else:
            hints.append(None)
    return hints


def encode_state(obs: Observation, moves: list = (), waited: int = 0, hints: list | None = None) -> np.ndarray:
    me = obs.player
    if hints is None:
        hints = open_hints(obs, moves)
    options = [h for h in hints if h is not None]
    # best opening: fewest cards left, then the most live joiners
    best_left, best_live = min(options, key=lambda h: (h[0], -h[1])) if options else (0, 0.0)
    top = np.zeros(KINDS, dtype=np.float32)
    if obs.discard_top is not None:
        top[kind_index(obs.discard_top)] = 1
    table_cards = [c for _, _, _, cards in obs.table for c in cards]
    parts = [
        card_counts(obs.hand) / 2,
        top,
        card_counts(table_cards) / 2,
        np.array(_relative(obs.hand_sizes, me), dtype=np.float32) / 15,
        np.array(_relative(tuple(map(float, obs.opened)), me), dtype=np.float32),
        np.array([obs.latest_opening is not None, (obs.latest_opening or 0) / 150], dtype=np.float32),
        np.array([obs.stock_size / 108, obs.discard_size / 108], dtype=np.float32),
        np.array([obs.first_lap], dtype=np.float32),
        np.array([obs.phase == "draw", obs.phase == "play"], dtype=np.float32),
        np.array([unseen_counts(obs)[JOKER_INDEX] / 4], dtype=np.float32),
        np.array([bool(options), best_left / 14, min(best_live, 16) / 16, min(waited, MAX_WAIT) / MAX_WAIT],
                 dtype=np.float32),
        np.array(_points_to_open(obs, moves), dtype=np.float32) / 100,
    ]
    return np.concatenate(parts)


def _points_to_open(obs: Observation, moves: list) -> tuple[int, int]:
    """(my best meld points, how many are missing to open); zeros once I have opened."""
    if obs.opened[obs.player]:
        return 0, 0
    points = meld_points(obs, moves)[0]
    return points, max(points_needed(obs) - points, 0)


def encode_grid(obs: Observation) -> np.ndarray:
    top = np.zeros(KINDS, dtype=np.float32)
    if obs.discard_top is not None:
        top[kind_index(obs.discard_top)] = 1
    table_cards = [c for _, _, _, cards in obs.table for c in cards]
    took, threw = _next_player_cards(obs)
    channels = [card_counts(obs.hand), unseen_counts(obs), card_counts(table_cards), top,
                card_counts(took), card_counts(threw)]
    return np.stack([to_grid(c) for c in channels]) / 2


def encode_history(obs: Observation) -> tuple[np.ndarray, np.ndarray]:
    """(HISTORY_LEN x EVENT_DIM events, HISTORY_LEN padding mask: True = empty slot)."""
    events = np.zeros((HISTORY_LEN, EVENT_DIM), dtype=np.float32)
    padding = np.ones(HISTORY_LEN, dtype=bool)
    n_players = len(obs.hand_sizes)
    recent = obs.history[-HISTORY_LEN:]
    for i, (player, move_type, cards) in enumerate(recent):
        events[i, move_type] = 1
        events[i, len(MOVE_TYPES) + (player - obs.player) % n_players] = 1
        events[i, len(MOVE_TYPES) + MAX_PLAYERS:] = card_counts(cards)
        padding[i] = False
    return events, padding


def encode_moves(obs: Observation, moves: list, hints: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One row per legal move (its type, the cards it plays, the table meld it touches, card hints,
    going-out and opening hints), and the kind index (0..52) of the single card it plays, or -1."""
    melds = {meld_id: cards for meld_id, _, _, cards in obs.table}
    unseen = unseen_counts(obs)
    if hints is None:
        hints = open_hints(obs, moves, unseen)
    new_at = OLD_MOVE_DIM
    lost = None if obs.opened[obs.player] else meld_points(obs, moves)[1]
    rows = np.zeros((len(moves), MOVE_DIM), dtype=np.float32)
    thrown = [m.card for m in moves if isinstance(m, Discard)]
    waiting = iter(waiting_cards(thrown, obs.hand, unseen) if thrown else ())
    move_card = np.full(len(moves), -1, dtype=np.int64)
    played_at = len(MOVE_TYPES)
    target_at = played_at + KINDS
    hints_at = target_at + KINDS + 1
    for i, move in enumerate(moves):
        rows[i, MOVE_TYPES.index(type(move))] = 1
        if isinstance(move, Open):
            played = [c for cards in move.melds for c in cards] + [card for _, card, _ in move.adds]
        elif isinstance(move, PutMeld):
            played = list(move.cards)
        elif isinstance(move, DrawDiscard):
            played = [obs.discard_top]
        elif hasattr(move, "card"):
            played = [move.card]
        else:
            played = []                                     # DrawStock: the card is unknown
        rows[i, played_at:target_at] = card_counts(played)
        if len(played) == 1:
            move_card[i] = kind_index(played[0])
        if isinstance(move, (AddToMeld, TakeJoker)):
            rows[i, target_at:target_at + KINDS] = card_counts(melds[move.meld_id])
        if isinstance(move, AddToMeld) and move.at_start:
            rows[i, target_at + KINDS] = 1
        if isinstance(move, Discard):                       # hints (DECISIONS.md: "some A")
            rows[i, hints_at] = min(usefulness(move.card, obs.hand), 8) / 8
            rows[i, hints_at + 1] = hand_value(move.card) / 10
            rows[i, hints_at + 2] = unseen[kind_index(move.card)] / 2
            rows[i, new_at + 7] = min(lost[i], 40) / 40 if lost else 0
            rows[i, new_at + 8] = min(live_outs(move.card, obs.hand, unseen), 8) / 8
            live, double = next(waiting)
            rows[i, new_at + 9] = min(live, 8) / 8
            rows[i, new_at + 10] = double
        if isinstance(move, DrawDiscard):                  # B: own columns, so old weights don't misread them
            card = played[0]
            rows[i, new_at + 3] = any(_fits_meld(card, list(cards), kind_) for _, _, kind_, cards in obs.table)
            rows[i, new_at + 4] = min(usefulness(card, obs.hand), 8) / 8
            rows[i, new_at + 5] = hand_value(card) / 10
            rows[i, new_at + 6] = unseen[kind_index(card)] / 2
        rows[i, new_at] = goes_out(move, len(obs.hand))
        if hints[i] is not None:
            left, live = hints[i]
            rows[i, new_at + 1] = left / 14
            rows[i, new_at + 2] = min(live, 16) / 16
    return rows, move_card
