import json

from rami.charts import read_runs


def test_read_runs_skips_half_written_lines_markers_and_other_folders(tmp_path):
    row = json.dumps({"iter": 1, "entropy": 0.5, "extra": 1})
    for name in ("run7", "20261221_1200", "bench_cpu_0"):
        (tmp_path / name).mkdir()
    (tmp_path / "run7" / "log.jsonl").write_text(row + "\n" + row[:9], encoding="utf-8-sig")   # marker + cut line
    (tmp_path / "20261221_1200" / "log.jsonl").write_text(row + "\n")
    (tmp_path / "bench_cpu_0" / "log.jsonl").write_text(row + "\n")
    runs = {r["name"]: r["rows"] for r in read_runs(tmp_path)}
    assert set(runs) == {"run7", "20261221_1200"}
    assert len(runs["run7"]) == 1 and runs["run7"][0]["entropy"] == 0.5
    assert "extra" not in runs["run7"][0]
