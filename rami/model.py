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

import torch
from torch import nn

from .encoding import EVENT_DIM, GRID_CHANNELS, HISTORY_LEN, MOVE_DIM, STATE_DIM
from .netplay import ThinkingPlayer, encode, to_arrays  # noqa: F401 (encode: used by train.py and batchplay.py)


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


def load_weights(model: RamiNet, weights: dict) -> None:
    """Load weights, also from models saved before some hints existed (smaller inputs): new hints
    always go at the end of the state and move vectors (encoding.py), so the old input columns are
    copied and the new hint columns start at zero. The old model plays exactly as before until
    training teaches it to use the hints."""
    weights = dict(weights)
    for name, new_dim in (("state_in.weight", STATE_DIM), ("move_in.0.weight", MOVE_DIM)):
        w = weights[name]
        target = model.state_dict()[name]
        old_dim = w.shape[1] - model.grid.out_dim                   # the rest are card-grid features
        if w.shape != target.shape:
            grown = torch.zeros_like(target)
            grown[:, :old_dim] = w[:, :old_dim]                     # old hand/table/... columns
            grown[:, new_dim:] = w[:, old_dim:]                     # card-grid features (after the hints)
            weights[name] = grown
    model.load_state_dict(weights)


def to_batch(samples: list[dict], device) -> dict:
    """Decisions as PyTorch tensors, padded to the longest move list."""
    return {k: torch.from_numpy(v).to(device) for k, v in to_arrays(samples).items()}


class NetPlayer(ThinkingPlayer):
    """A trained network as a player (for the evaluation harness and as a league opponent)."""

    name = "net"

    def __init__(self, model: RamiNet, device="cpu", greedy: bool = True):
        super().__init__()
        self.model, self.device, self.greedy = model, torch.device(device), greedy
        self.generator = torch.Generator().manual_seed(0)

    def start_round(self, seed: int) -> None:
        super().start_round(seed)
        self.generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def _pick(self, obs, legal):
        batch = to_batch([encode(obs, legal, self.tracker.waited)], self.device)
        logits, _ = self.model(**batch)
        probs = torch.softmax(logits[0].float().cpu(), dim=0)
        self.thought = (legal, probs.tolist())
        if self.greedy:
            return legal[int(logits[0].argmax())]
        return legal[int(torch.multinomial(probs, 1, generator=self.generator))]


def load_player(path: str, device="cpu") -> NetPlayer:
    checkpoint = torch.load(path, map_location=device)
    model = RamiNet(**checkpoint["model_args"]).to(device)
    load_weights(model, checkpoint["model"])
    model.eval()
    return NetPlayer(model, device)
