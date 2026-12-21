"""Save a trained AI in the ONNX format, for playing without PyTorch (DECISIONS.md 2026-12-21).

    python -m rami.export_onnx runs/run10/model_0350.pt          -> runs/run10/model_0350.onnx

The file answers one decision at a time: any number of legal moves, batch of 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .encoding import EVENT_DIM, GRID_CHANNELS, GRID_COLUMNS, HISTORY_LEN, MOVE_DIM, STATE_DIM
from .model import load_player

INPUTS = ["state", "grid", "history", "history_pad", "moves", "move_card", "moves_pad"]


def export(model_file: str, onnx_file: str) -> None:
    network = load_player(model_file).model
    moves = 7                                               # only an example: the real number changes every time
    example = (torch.zeros(1, STATE_DIM), torch.zeros(1, GRID_CHANNELS, 4, GRID_COLUMNS),
               torch.zeros(1, HISTORY_LEN, EVENT_DIM), torch.zeros(1, HISTORY_LEN, dtype=torch.bool),
               torch.zeros(1, moves, MOVE_DIM), torch.zeros(1, moves, dtype=torch.int64),
               torch.zeros(1, moves, dtype=torch.bool))
    count = torch.export.Dim("move_count", min=1, max=100_000)
    shapes = {name: {1: count} if name.startswith("move") else None for name in INPUTS}
    # PyTorch's shortcut for transformers has no ONNX version; the normal way calculates the same.
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        torch.onnx.export(network, example, onnx_file, input_names=INPUTS, output_names=["logits", "value"],
                          dynamic_shapes=shapes, dynamo=True, external_data=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--out", default=None, help="default: next to the model, .onnx")
    args = parser.parse_args()
    out = Path(args.out or Path(args.model).with_suffix(".onnx"))
    export(args.model, str(out))
    print(f"saved {out} ({out.stat().st_size / 1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)                                              # PyTorch shutdown crash, see LOG.md 2026-12-10
