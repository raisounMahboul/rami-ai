# Benchmarks

## Machine
- Laptop, Intel Core 5 210H, 31.6 GB RAM, Windows 11 Pro.
  - 4 performance cores with 2 threads each (logical CPUs 0-7) + 4 efficient cores (CPUs 8-11).
    Found with `python -m bench.cpu_cores` (Windows "efficiency class" per CPU).
- Power: Balanced plan with the "Best performance" power mode on AC, charger plugged in
  (checked 2026-12-09 before the "P-cores" run; not recorded for the earlier runs).
- Python: the project's `.venv`.

## How we measure
`python -m bench.bench_random_play --games N --runs 3 --workers W`
- 4 random players, seeds 0..N-1, games cut off at 3000 moves.
- 3 runs, mean and standard deviation of moves per second.
- "trace" = fingerprint of every move played. Same trace = same games, so a speed-up did not change the rules.

## Engine speed (random play)

### C: faster opening search (2026-12-09), 50 games, 1 worker
| Version | moves/s (mean ± stdev) | trace | Speed-up |
|---|---|---|---|
| Before: search on Counters, sorted-tuple cache keys | 748 ± 7 | ffe6a842d1752126 | 1.0× |
| After: count vectors, "melds that use the first card" index, one-pass "leave one card" check | 3639 ± 77 | ffe6a842d1752126 | 4.9× |

Profile before: ~98% of the time in the opening search. After: ~40%, now spread over
building meld lists, plus-rule checks and legality checks (diminishing returns).

### B: several worker processes (2026-12-09), 200 games
| Workers | moves/s (mean ± stdev) | Speed-up vs 1 worker |
|---|---|---|
| 1 | 3017 ± 9 | 1.00× |
| 2 | 5813 ± 61 | 1.93× |
| 4 | 8693 ± 6 | 2.88× |
| 8 | 11216 ± 98 | 3.72× |
| 12 | 11663 ± 365 | 3.87× |

Same trace (e9d34934be49a250) for every worker count: the games are identical.
The gain flattens after 4 workers and almost stops between 8 and 12 (saturation). Cause not yet measured.

### P-cores only vs all cores (2026-12-09), 200 games, plugged in, Best performance
`--pcores` pins the benchmark and its workers to CPUs 0-7 (checked: workers inherit the mask).

| Workers | All 12 CPUs (moves/s) | P-cores only, CPUs 0-7 (moves/s) |
|---|---|---|
| 1 | 3041 ± 21 | 2768 ± 130 |
| 4 | 8294 ± 805 | 5927 ± 554 |
| 8 | **11177 ± 239** | 7407 ± 400 |
| 12 | 9869 ± 319 (earlier run: 11663 ± 365) | - |

Best setting measured: **all cores, 8 workers**. The E-cores add real work. "P-cores only" gives
8 logical CPUs but only 4 physical cores: two threads on one core share it.
12 workers is noisy between runs (9869 vs 11663) and never clearly better than 8.

### D: Numba + three obvious fixes (2026-12-09), plugged in, Best performance
Benchmark changed: worker processes now start, and Numba compiles, in an untimed warm-up
(before, every run started its own processes inside the timing).

50 games, 1 worker:
| Version | moves/s | trace |
|---|---|---|
| C only (pure Python) | 3639 ± 77 | ffe6a842d1752126 |
| + Numba for the `best` / `cover` searches | 3865 ± 47 (+6%) | ffe6a842d1752126 |
| + meld values computed once, plus-rule answers cached per table, smaller memo tables | **5472 ± 54** (+42%) | ffe6a842d1752126 |

Why Numba alone gave only +6%: after C, the searches were ~40% of the time, and after Numba
they took 0.18 s of 7.9 s. The rest was preparing them (building meld lists, checking melds twice,
filling tables) and the plus rule. Amdahl's law: speeding up one part never beats that part's share.

200 games, all cores, warm worker pool:
| Workers | moves/s | Speed-up vs 1 worker |
|---|---|---|
| 1 | 5583 ± 17 | 1.0× |
| 4 | 19657 ± 713 | 3.5× |
| 8 | 24210 ± 37 | 4.3× |
| 12 | **26534 ± 619** | 4.75× |

With the warm pool, 12 workers is now the best setting: the earlier flattening after 8 workers was
largely the cost of starting processes inside the timing.

**From the start of the day: 748 → 26,534 moves/s (about 35×) on the same games (same trace).**

## Player strength (evaluation harness)
`python -m rami.evaluate --rounds 1000 --workers 12`: test seeds 1..1000, fixed seats, dealer rotates.
Score = average round score, lower is better, ± 95% confidence interval.

### 2026-12-10: 4 random players (sanity check: equal players must score the same)
| Seat | Player | Avg score | Win | Never opened |
|---|---|---|---|---|
| 0 | random | 46.3 ± 3.0 | 23.8% | 43.1% |
| 1 | random | 46.7 ± 3.1 | 25.6% | 44.0% |
| 2 | random | 47.4 ± 3.0 | 23.7% | 44.4% |
| 3 | random | 47.1 ± 3.1 | 26.9% | 45.1% |

975 rounds scored, 25 cut off after 3000 moves. Each seat dealt 250 times. Time: 23.7 s with 12 workers.
All four intervals overlap: no seat advantage is visible, which is what a fair ruler must show.

### 2026-12-10: heuristic vs 3 random players
| Seat | Player | Avg score | Win | Never opened |
|---|---|---|---|---|
| 0 | heuristic | **4.7 ± 2.2** | 79.4% | 12.1% |
| 1 | random | 68.7 ± 2.6 | 6.6% | 62.2% |
| 2 | random | 69.0 ± 2.6 | 6.5% | 62.5% |
| 3 | random | 66.4 ± 2.7 | 7.6% | 60.3% |

990 rounds scored, 10 cut off. Time: 12.1 s with 12 workers. The heuristic is far better: the
intervals are nowhere near each other.

### 2026-12-10: 4 heuristic players (sanity check)
Scores 47.1, 49.2, 49.4, 47.4 (each ± 3.1); wins 23-27%. Overlapping again: no seat advantage.
999 rounds scored, 1 cut off.

**The bar for the trained AI:** in the seat of one heuristic, against 3 heuristics, score clearly
below ~48 (outside the ± margins).

## What did NOT help
- 8 → 12 workers: +4% in the first run, -12% in the second.
- Running only on the performance cores: -34% at 8 workers.
- Numba on its own: +6%, because the part it compiled was already small (see D).
- Numba's disk cache (`cache=True`): crashed the process (access violation) when loading the
  recursive functions. Turned off; each process compiles once (~3 s) in the warm-up.
