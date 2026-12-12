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

## Training speed: CPU vs GPU (2026-12-10)

Setup: PPO + league, transformer (width 64, 2 layers, 4 heads, 114,626 parameters, history 128 moves),
96 rounds per iteration, 4 epochs, minibatch 512, seed 0, 8 iterations per run, iteration 1 = warm-up
(not counted), 3 runs per device, CUDA synchronised before stopping the clock. Playing always runs on
12 CPU worker processes; only the learning step moves. `python -m bench.bench_training --runs 3 --iterations 8`

| Device | Learning (samples/s) | Playing (learner decisions/s) | Time per iteration |
|---|---|---|---|
| CPU (Core 5 210H, 8 threads) | 1019 ± 20 | 1030 ± 33 | 6.9 ± 0.2 s |
| GPU (RTX 3050 6GB Laptop, 37 W) | **3520 ± 14** | 1080 ± 34 | **3.2 ± 0.1 s** |
| Speed-up | **3.5×** | 1.0× (not moved) | **2.2×** |

Where the time goes per iteration (about 1,300 learner decisions):
- CPU: playing ~1.3 s + learning ~5.1 s → learning is ~80 %.
- GPU: playing ~1.3 s + learning ~1.5 s → playing is now ~40 %: the next limit (Amdahl).
- Playing is 1,000 decisions/s vs 26,000 engine moves/s without a network: the network call per
  decision (batch of 1, on CPU) is now the cost of playing, not the engine.

## Training run 2 (2026-12-12, final rules, from zero, 200 iterations, GPU)

EVAL = learner (greedy) vs 3 heuristics, 200 fixed test rounds. Heuristic level ≈ 48.

| Iteration | 10 | 30 | 50 | 60 | 100 | 140 | 170 | 200 |
|---|---|---|---|---|---|---|---|---|
| EVAL score | 74.5 ± 5.1 | 63.3 | 55.3 | 52.8 | **51.3 ± 6.7** | 51.4 | 54.6 | 54.5 ± 6.5 |
| Never opened | 67% | 50% | 50% | 49% | 48% | 48% | 50% | 51% |

- Learned fast until ~iteration 60 (75 → 53), then flat at 51-55: a plateau, still above 48.
- Training score (vs the league mix) in the last 50 iterations: 43.2, better than the EVAL score:
  the league includes random players and weak past copies, the test is 3 heuristics.
- Entropy 2.13 → 0.47: the policy became much more certain (less exploring).
- 0 stuck rounds, 0 skipped batches. 4.4 s per iteration on average (~15 min of compute per run).
- Run 1 (older rules, crashed at 160): best 50.8 ± 6.4 at iteration 130. Same plateau.

### Diagnosis of the run-2 AI (iteration 100), seat 0 vs 3 heuristics, 200 test rounds
`python -m rami.diagnose --model runs/latest/model_0100.pt --rounds 200`

| | AI | heuristic (same seat) |
|---|---|---|
| Avg round score | 51.3 | 44.8 |
| Wins | 18% | 26% |
| Never opened | 48% | 44% |
| Opens when it can | 100% | 100% |
| Takes the discard card after opening | 10% | 25% |
| **Throws a card that has partners in hand** | **52%** | 33% |
| **...while keeping a lone high card** | **22%** | 0% |
| Same move as the heuristic | 40% | 100% |

Main weakness: discards. It learned to open whenever it can, but it often breaks pairs and
near-runs and keeps lone high cards, so it opens less often and loses more points.

## Training run 3 (2026-12-12, new inputs: card grids + convolution, tracking, hints; 200 iterations, GPU)

| Iteration | 10 | 60 | 100 | 140 | 200 |
|---|---|---|---|---|---|
| EVAL (200 rounds) | 51.6 ± 5.9 | 47.7 | 47.2 | **44.3** | 46.9 ± 6.6 |
| Run 2 (old inputs) | 74.5 | 52.8 | 51.3 | 51.4 | 54.5 |

Learns much faster than run 2 and opens more often (never opened ~42% vs ~50%).

**Paired test** (`python -m rami.compare`): each round played with the AI and with a heuristic in seat 0,
same deal, same 3 heuristic opponents; difference per round, 95% interval.

| Model | Test rounds | AI | Heuristic | AI − heuristic | Verdict |
|---|---|---|---|---|---|
| iteration 200 | 1-1000 | 44.7 | 46.8 | −2.1 ± 2.7 | no clear difference |
| iteration 140 | 1-1000 | 43.6 | 46.8 | −3.1 ± 2.7 | better, but picked on rounds 1-200 (biased) |
| iteration 140 | 1001-2000 (fresh) | 46.5 | 48.8 | −2.3 ± 2.6 | no clear difference |

Honest summary: the new AI is at least as good as the heuristic and probably ~2 points better, but
not yet proven (each interval reaches just past 0). Still weaker on discards (throws a card with
partners 45% vs 35%) and almost never takes the discard card after opening (0-3% vs 23%).

## Run 6: new hints + go-out rule (2026-12-13)

From run 5 model 350, same opponents as run 5 (50 % self-play, 50 % tables with 3 heuristics), 350 iterations,
EVAL on 800 rounds. New: take-discard hints, going-out flag, wait hints, fixed go-out rule, max 3 turns waiting.

Paired tests (AI − heuristic, negative = AI better), final models (not the best EVAL line):

| Model | Deals 2000–3199 (1,200) | Deals 3200–7199 (4,000) |
|---|---|---|
| run 5, model 350 (before hints) | +0.0 ± 2.3 | **−3.5 ± 1.3 (AI better)** |
| run 6, model 350 (with hints) | −1.1 ± 2.3 | **−4.4 ± 1.3 (AI better)** |

Habits (diagnose, deals 0–999):
| | run 5 | run 6 | heuristic |
|---|---|---|---|
| takes discard after opening | 0 % | 14 % | 23 % |
| goes out when it can | 92 % | 100 % (fixed rule) | 100 % |
| opens when it can | 100 % | 99 % (waited 8 times) | 100 % |
| throws a card with partners | 40 % | 42 % | 35 % |

Lessons: (1) the AI beats the heuristic by about 3.5–4.5 points per round, proven on 4,000 fresh deals;
(2) the 1,200-deal test said "no difference" for run 5 because of deal luck (it lay ~1.5 margins away);
use 4,000+ deals for verdicts; (3) the hints changed habits (takes the discard 14 %) and moved the score
by ~0.9, which is not proven on its own.

## Runs 4 and 5: self-play (2026-12-12)

Run 4: from run 3 model 200, 70 % self-play tables, 30 % league (heuristic 15 / random 5 / copies 10), 350 iterations.
Run 5: from run 4 model 350, 50 % self-play, 50 % tables with 3 heuristics, 350 iterations, EVAL on 800 rounds (±3.4).

Paired tests (seat 0 vs 3 heuristics, AI − heuristic, negative = AI better):

| Model | Deals | Difference | Verdict |
|---|---|---|---|
| run 4, model 350 | fresh 2000–3199 | +1.2 ± 2.2 | no clear difference |
| run 5, model 350 | fresh 2000–3199 | +0.0 ± 2.3 | no clear difference |
| run 5, model 170 (best EVAL, 42.0) | EVAL deals 0–799 (used to pick it) | −5.4 ± 2.9 | "AI better" |
| run 5, model 170 | fresh 2000–3199 | −1.0 ± 2.4 | no clear difference |

Lessons: (1) self-play did not make the test worse (Rayen predicted worse) and did not make it better;
the AI is level with the heuristic. (2) Winner's curse: picking the best of 35 EVALs on the same deals
turns luck into a fake −5.4; on fresh deals it shrinks to −1.0. (3) Raw EVAL scores depend on the deals:
the heuristic itself scores 47.3 on deals 0–799 and 44.8 on 2000–3199, so "below 48" is not proof alone.

## Heuristic+ attempt (2026-12-12)

Paired test, seat 0 vs 3 heuristics, rounds 1–2000 (`python -m rami.compare --model player:<name>`).
Positive = worse than the plain heuristic.

| Player | Difference (points) | Verdict |
|---|---|---|
| heuristic+ (dead cards + don't feed, weight 3) | +1.0 ± 0.9 | slightly worse |
| dead cards only | +0.7 ± 0.7 | no clear difference |
| don't feed only (weight 3) | +0.7 ± 0.7 | no clear difference |
| don't feed only (weight 1) | +0.2 ± 0.5 | no clear difference |

Lesson: "obvious" discard habits don't help this heuristic; discard choice is not where it loses points.

## Faster playing: batching + engine (2026-12-12)

Training iteration, learning on GPU, 12 workers, 96 rounds, frozen copy joins every 3 iterations,
10 iterations per run (first = warm-up), 3 runs. `python -m bench.bench_training --devices cuda --games 1,16`

| Configuration | Playing (decisions/s) | Playing time | Learning (samples/s) | Iteration |
|---|---|---|---|---|
| 1 game per worker (old way) | 594 ± 36 | 3.9 s | 3233 ± 29 | 6.3 ± 0.4 s |
| 16 games per worker (batched) | 635 ± 52 | 3.4 s | 3242 ± 81 | 5.9 ± 0.3 s |
| batched + engine "accepts" sets | **703 ± 18** | **3.2 s** | 3291 ± 26 | **5.7 ± 0.1 s** |

Overall: **~1.1× faster per iteration** (prediction was 2×).

Why so little: a profile of one worker showed the network was only ~25 % of playing time; the
engine (legal moves, meld search, plus-card search) was ~70 %. Batching sped up the 25 %.
Each worker only has 8 rounds per iteration, so "16 at once" was really 8.

Engine alone (random players, 50 games, 1 worker, same trace 00228176f9f39230 before and after):
| Change | moves/s |
|---|---|
| before | 3298 ± 72 |
| cache the meld search per hand | 3150 ± 18 (no gain: the same hand rarely comes back) |
| "accepts" sets per meld (set lookup instead of a rule check) | **3845 ± 116 (+17 %)** |

Remaining engine cost: building the meld search for every new hand (~40 % of engine time), pure
Python object work → the Rust rewrite (DECISIONS.md: A then C).

**The bar for the trained AI:** in the seat of one heuristic, against 3 heuristics, score clearly
below ~48 (outside the ± margins).

## What did NOT help
- 8 → 12 workers: +4% in the first run, -12% in the second.
- Running only on the performance cores: -34% at 8 workers.
- Numba on its own: +6%, because the part it compiled was already small (see D).
- Numba's disk cache (`cache=True`): crashed the process (access violation) when loading the
  recursive functions. Turned off; each process compiles once (~3 s) in the warm-up.
