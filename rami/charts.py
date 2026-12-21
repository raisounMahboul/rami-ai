"""Live training charts in the browser, read from runs/<name>/log.jsonl. Only this PC can open the page.

Usage:  python -m rami.charts        then open http://localhost:8765 (learning speed: /speed)
"""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8765
PAGE = Path(__file__).with_name("charts.html")
SPEED_PAGE = Path(__file__).with_name("speed.html")
SPEED_DATA = Path(__file__).parent.parent / "bench" / "results" / "phase4.json"     # bench/bench_batches.py
RUN_NAME = re.compile(r"run(\d+)|\d{8}_\d{4}")            # run7, or the default <date>_<time>
FIELDS = ["iter", "eval_score", "eval_ci95", "eval_win", "entropy", "value_loss", "play_s", "learn_s"]


def read_runs(folder: Path = Path("runs")) -> list[dict]:
    """Every run with a log, oldest first: {"name", "rows"}."""
    runs = []
    for log in folder.glob("*/log.jsonl"):
        if not RUN_NAME.fullmatch(log.parent.name):
            continue
        # utf-8-sig: logs copied with PowerShell start with a marker. The last piece is empty or half written.
        lines = log.read_text(encoding="utf-8-sig").split("\n")[:-1]
        rows = [json.loads(line) for line in lines if line]
        if rows:
            runs.append((log.stat().st_mtime, {"name": log.parent.name,
                                               "rows": [{k: r.get(k) for k in FIELDS} for r in rows]}))
    return [run for _, run in sorted(runs, key=lambda r: r[0])]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/data":
            body, kind = json.dumps(read_runs()).encode(), "application/json"
        elif self.path == "/":
            body, kind = PAGE.read_bytes(), "text/html; charset=utf-8"
        elif self.path == "/speed":
            body, kind = SPEED_PAGE.read_bytes(), "text/html; charset=utf-8"
        elif self.path == "/speed-data" and SPEED_DATA.exists():
            body, kind = SPEED_DATA.read_bytes(), "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass                                              # keep the terminal quiet


if __name__ == "__main__":
    print(f"charts: http://localhost:{PORT}  (Ctrl+C stops them)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
