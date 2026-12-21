"""Playing with a trained network, WITHOUT PyTorch (it must stay importable in the Docker box).

- encode / to_arrays: a decision as numpy arrays, for PyTorch (model.py) and for ONNX;
- ThinkingPlayer: what every network player does around the network (fixed rules of guide.py, its last thought);
- OnnxPlayer: a player whose network is an ONNX file (export_onnx.py), read by onnxruntime.
"""

from __future__ import annotations

import numpy as np

from .encoding import MOVE_DIM, encode_grid, encode_history, encode_moves, encode_state, open_hints
from .guide import WaitTracker
from .players import Player


def encode(obs, legal_moves, waited: int = 0) -> dict:
    """Everything the network needs for one decision, as numpy arrays."""
    history, history_pad = encode_history(obs)
    hints = open_hints(obs, legal_moves)
    moves, move_card = encode_moves(obs, legal_moves, hints)
    return {"state": encode_state(obs, legal_moves, waited, hints), "grid": encode_grid(obs), "history": history,
            "history_pad": history_pad, "moves": moves, "move_card": move_card}


def to_arrays(samples: list[dict]) -> dict:
    """Stack decisions; pad the move lists to the longest one in the batch."""
    most = max(len(s["moves"]) for s in samples)
    moves = np.zeros((len(samples), most, MOVE_DIM), dtype=np.float32)
    move_card = np.full((len(samples), most), -1, dtype=np.int64)
    moves_pad = np.ones((len(samples), most), dtype=bool)
    for i, s in enumerate(samples):
        n = len(s["moves"])
        moves[i, :n] = s["moves"]
        move_card[i, :n] = s["move_card"]
        moves_pad[i, :n] = False
    return {
        "state": np.stack([s["state"] for s in samples]),
        "grid": np.stack([s["grid"] for s in samples]),
        "history": np.stack([s["history"] for s in samples]).astype(np.float32),   # may be stored as uint8
        "history_pad": np.stack([s["history_pad"] for s in samples]),
        "moves": moves,
        "move_card": move_card,
        "moves_pad": moves_pad,
    }


class ThinkingPlayer(Player):
    """A network player. Subclasses say how to ask the network: _pick(obs, legal) -> move, and set self.thought."""

    def __init__(self):
        self.tracker = WaitTracker()
        self.thought = None                                    # last choice: (allowed moves, probabilities or None)

    def start_round(self, seed: int) -> None:
        self.tracker.reset()

    def choose(self, obs, legal_moves):
        legal = self.tracker.filter(obs, legal_moves)          # guide.py: go out when possible, wait max 3
        self.thought = (legal, None)
        move = legal[0] if len(legal) == 1 else self._pick(obs, legal)
        self.tracker.record(obs, legal_moves, move)
        return move


class OnnxPlayer(ThinkingPlayer):
    """`session` answers run(["logits"], inputs): one onnxruntime session, shared by all the AI players."""

    name = "onnx"

    def __init__(self, session):
        super().__init__()
        self.session = session

    def _pick(self, obs, legal):
        logits = self.session.run(["logits"], to_arrays([encode(obs, legal, self.tracker.waited)]))[0][0]
        chances = np.exp(logits - logits.max())
        self.thought = (legal, (chances / chances.sum()).tolist())
        return legal[int(logits.argmax())]


def open_session(onnx_file: str, threads: int = 2):
    import onnxruntime                                          # no version for Python 3.15 yet (2026-12-21)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(onnx_file, options, providers=["CPUExecutionProvider"])
