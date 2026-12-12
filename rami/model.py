"""The AI's network (DECISIONS.md: PPO + league, transformer memory, card grids with a convolution).

    grids (6 x 4 x 14) ─► convolution ─► per-card features ─┬─► summary ─► into the state token
    state  ──► [state token] ─┐                             │
    history ─► [event tokens] ┴─► transformer ─► context ─┬─┼─► value  ("how good is my situation?", the critic)
    each legal move ─► move vector + features at its card ┴─┴─► score per move ─► softmax ─► probabilities

The convolution looks along rows (runs: 7♥ 8♥ 9♥) and down columns (sets: 7♥ 7♦ 7♣), so the network
sees which cards belong together. For a move that plays one card (a discard), it also gets the
features at that card's place in the grid: "does this card have partners?".
Scoring each legal move (instead of one output per possible move) handles 2 moves or 719 alike.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .encoding import (EVENT_DIM, GRID_CHANNELS, HISTORY_LEN, MOVE_DIM, OLD_MOVE_DIM, OLD_STATE_DIM, STATE_DIM,
                       encode_grid, encode_history, encode_moves, encode_state, open_hints)
from .guide import WaitTracker
from .players import Player


class CardGrid(nn.Module):
    """Convolution over the 4 x 14 card grids: along rows (runs) and down columns (sets)."""

    def __init__(self, channels: int):
        super().__init__()
        self.rows = nn.Sequential(nn.Conv2d(GRID_CHANNELS, channels, (1, 3), padding=(0, 1)), nn.ReLU(),
                                  nn.Conv2d(channels, channels, (1, 3), padding=(0, 1)), nn.ReLU())
        self.columns = nn.Sequential(nn.Conv2d(GRID_CHANNELS, channels, (4, 1)), nn.ReLU())
        self.out_dim = 2 * channels

    def forward(self, grid):
        """grid [B, C, 4, 14] -> per-card features [B, 53, out_dim] (joker row = zeros)."""
        rows = self.rows(grid)                                          # [B, ch, 4, 14]
        cols = self.columns(grid).expand(-1, -1, 4, -1)                 # [B, ch, 4, 14]: same for a column
        feats = torch.cat([rows, cols], dim=1)                          # [B, 2ch, 4, 14]
        ace = torch.maximum(feats[..., 0], feats[..., 13])              # the Ace is in both end columns
        feats = torch.cat([ace.unsqueeze(-1), feats[..., 1:13]], dim=-1)  # [B, 2ch, 4, 13]
        per_card = feats.flatten(2).transpose(1, 2)                     # [B, 52, 2ch] in kind_index order
        joker = torch.zeros_like(per_card[:, :1])
        return torch.cat([per_card, joker], dim=1)                      # [B, 53, 2ch]


class RamiNet(nn.Module):
    def __init__(self, width: int = 64, heads: int = 4, layers: int = 2, grid_channels: int = 16):
        super().__init__()
        self.grid = CardGrid(grid_channels)
        g = self.grid.out_dim
        self.state_in = nn.Linear(STATE_DIM + g, width)
        self.event_in = nn.Linear(EVENT_DIM, width)
        self.position = nn.Parameter(torch.zeros(HISTORY_LEN + 1, width))
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.move_in = nn.Sequential(nn.Linear(MOVE_DIM + g, width), nn.ReLU(), nn.Linear(width, width))
        self.policy = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, state, grid, history, history_pad, moves, move_card, moves_pad):
        """state [B, STATE_DIM], grid [B, C, 4, 14], history [B, L, EVENT_DIM], history_pad [B, L],
        moves [B, M, MOVE_DIM], move_card [B, M] (kind index or -1), moves_pad [B, M]
        -> (logits [B, M], value [B])."""
        per_card = self.grid(grid)                                      # [B, 53, g]
        summary = per_card.mean(dim=1)                                  # [B, g]
        state_token = self.state_in(torch.cat([state, summary], dim=1)).unsqueeze(1)
        tokens = torch.cat([state_token, self.event_in(history)], dim=1) + self.position
        pad = torch.cat([torch.zeros_like(history_pad[:, :1]), history_pad], dim=1)
        ctx = self.encoder(tokens, src_key_padding_mask=pad)[:, 0]

        index = move_card.clamp(min=0)                                  # -1 -> 0, then zeroed below
        card_feats = torch.gather(per_card, 1, index.unsqueeze(-1).expand(-1, -1, per_card.shape[-1]))
        card_feats = card_feats * (move_card >= 0).unsqueeze(-1)
        move_vectors = self.move_in(torch.cat([moves, card_feats], dim=-1))
        pairs = torch.cat([ctx.unsqueeze(1).expand(-1, moves.shape[1], -1), move_vectors], dim=-1)
        logits = self.policy(pairs).squeeze(-1).masked_fill(moves_pad, float("-inf"))
        return logits, self.value(ctx).squeeze(-1)


def encode(obs, legal_moves, waited: int = 0) -> dict:
    """Everything the network needs for one decision, as numpy arrays."""
    history, history_pad = encode_history(obs)
    hints = open_hints(obs, legal_moves)
    moves, move_card = encode_moves(obs, legal_moves, hints)
    return {"state": encode_state(obs, legal_moves, waited, hints), "grid": encode_grid(obs), "history": history,
            "history_pad": history_pad, "moves": moves, "move_card": move_card}


def load_weights(model: RamiNet, weights: dict) -> None:
    """Load weights, also from models saved before the 2026-12-12 hints (smaller inputs):
    the old input columns are copied, the new hint columns start at zero, so the old model
    plays exactly as before until training teaches it to use the hints."""
    weights = dict(weights)
    for name, old_dim, new_dim in (("state_in.weight", OLD_STATE_DIM, STATE_DIM),
                                   ("move_in.0.weight", OLD_MOVE_DIM, MOVE_DIM)):
        w = weights[name]
        target = model.state_dict()[name]
        if w.shape != target.shape:
            grown = torch.zeros_like(target)
            grown[:, :old_dim] = w[:, :old_dim]                     # old hand/table/... columns
            grown[:, new_dim:] = w[:, old_dim:]                     # card-grid features (after the hints)
            weights[name] = grown
    model.load_state_dict(weights)


def to_batch(samples: list[dict], device) -> dict:
    """Stack decisions into tensors; pad the move lists to the longest one in the batch."""
    most = max(len(s["moves"]) for s in samples)
    moves = np.zeros((len(samples), most, MOVE_DIM), dtype=np.float32)
    move_card = np.full((len(samples), most), -1, dtype=np.int64)
    moves_pad = np.ones((len(samples), most), dtype=bool)
    for i, s in enumerate(samples):
        n = len(s["moves"])
        moves[i, :n] = s["moves"]
        move_card[i, :n] = s["move_card"]
        moves_pad[i, :n] = False
    batch = {
        "state": np.stack([s["state"] for s in samples]),
        "grid": np.stack([s["grid"] for s in samples]),
        "history": np.stack([s["history"] for s in samples]).astype(np.float32),   # may be stored as uint8
        "history_pad": np.stack([s["history_pad"] for s in samples]),
        "moves": moves,
        "move_card": move_card,
        "moves_pad": moves_pad,
    }
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


class NetPlayer(Player):
    """A trained network as a player (for the evaluation harness and as a league opponent)."""

    name = "net"

    def __init__(self, model: RamiNet, device="cpu", greedy: bool = True):
        self.model, self.device, self.greedy = model, torch.device(device), greedy
        self.generator = torch.Generator().manual_seed(0)
        self.tracker = WaitTracker()

    def start_round(self, seed: int) -> None:
        self.generator = torch.Generator().manual_seed(seed)
        self.tracker.reset()

    def choose(self, obs, legal_moves):
        legal = self.tracker.filter(obs, legal_moves)          # guide.py: go out when possible, wait max 3
        move = legal[0] if len(legal) == 1 else self._pick(obs, legal)
        self.tracker.record(obs, legal_moves, move)
        return move

    @torch.no_grad()
    def _pick(self, obs, legal):
        batch = to_batch([encode(obs, legal, self.tracker.waited)], self.device)
        logits, _ = self.model(**batch)
        if self.greedy:
            return legal[int(logits[0].argmax())]
        probs = torch.softmax(logits[0].float().cpu(), dim=0)
        return legal[int(torch.multinomial(probs, 1, generator=self.generator))]


def load_player(path: str, device="cpu") -> NetPlayer:
    checkpoint = torch.load(path, map_location=device)
    model = RamiNet(**checkpoint["model_args"]).to(device)
    load_weights(model, checkpoint["model"])
    model.eval()
    return NetPlayer(model, device)
