"""Watch a training live in the terminal, like the trainer's own output. Ctrl+C stops watching only;
the training goes on.

Usage:  python -m rami.watch            (the newest run)
        python -m rami.watch runs/run7
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def line(row: dict) -> str:
    text = (f"it {row['iter']:4d} | train score {row['train_score'] or 0:6.1f} | play {row['play_s']:4.1f}s | "
            f"learn {row['learn_s']:4.1f}s")
    if row.get("eval_score") is not None:
        text += (f"\n         TEST vs 3 heuristics: {row['eval_score']:.1f} +- {row['eval_ci95']:.1f} "
                 f"(lower = better), win {row['eval_win']:.0%}")
    return text


def main() -> None:
    logs = [Path(sys.argv[1]) / "log.jsonl"] if len(sys.argv) > 1 else list(Path("runs").glob("*/log.jsonl"))
    if not logs or not logs[0].parent.exists():
        sys.exit("no training log found")
    path = max((p for p in logs if p.exists()), key=lambda p: p.stat().st_mtime, default=logs[0])
    print(f"watching {path.parent} (Ctrl+C stops watching, not the training)", flush=True)
    seen = 0
    try:
        while True:
            # the last piece is "" or a half-written line: leave it for the next round
            rows = path.read_text(encoding="utf-8-sig").split("\n")[:-1] if path.exists() else []
            for text in rows[seen:]:
                print(line(json.loads(text)), flush=True)
            seen = len(rows)
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
