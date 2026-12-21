"""The ONNX copy must play like the PyTorch original, and the web app must start without PyTorch."""
import importlib.util
import subprocess
import sys

import numpy as np
import pytest
import torch

from rami.engine import OVER, GameState
from rami.export_onnx import export
from rami.model import NetPlayer, RamiNet
from rami.netplay import OnnxPlayer, open_session


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    folder = tmp_path_factory.mktemp("onnx")
    torch.manual_seed(3)
    args = {"width": 16, "heads": 2, "layers": 1, "grid_channels": 4}
    network = RamiNet(**args).eval()
    torch.save({"model": network.state_dict(), "model_args": args}, folder / "tiny.pt")
    export(str(folder / "tiny.pt"), str(folder / "tiny.onnx"))
    if importlib.util.find_spec("onnxruntime"):
        session = open_session(str(folder / "tiny.onnx"))
    else:                                                   # Python 3.15: ONNX's own slow, exact reader
        from onnx.reference import ReferenceEvaluator
        session = ReferenceEvaluator(str(folder / "tiny.onnx"))
    return NetPlayer(network), OnnxPlayer(session)


def test_same_probabilities_during_whole_rounds(both):
    original, copy = both
    decisions = 0
    for seed in range(2):
        state = GameState(4, seed=seed, dealer=seed)
        for p in both:
            p.start_round(seed)
        while state.phase != OVER and state.legal_moves():
            obs, legal = state.observe(state.current), state.legal_moves()
            move = original.choose(obs, legal)
            copy.choose(obs, legal)
            (_, a), (_, b) = original.thought, copy.thought
            assert (a is None) == (b is None)
            if a is not None:
                assert np.allclose(a, b, atol=1e-5)
                decisions += 1
            copy.tracker.waited = original.tracker.waited   # a tie may be broken differently
            state.apply(move)
    assert decisions > 50


def test_the_web_app_does_not_need_pytorch():
    code = ("import sys; sys.modules['torch'] = None\n"                  # importing torch now fails
            "import rami.server, rami.netplay, rami.spare, rami.table, rami.explain; print('ok')")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "ok", done.stderr
