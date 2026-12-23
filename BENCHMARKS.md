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

## Run 7: more training in bf16 (2026-12-21)

From run 6 model 350, same opponents, 350 iterations, bf16, new training deals (runs 4-6 all started again from
the same 33,600 deals; `--first-round` fixes that). Paired tests on 4,000 fresh deals (7200-11199):

| Model | AI − heuristic (negative = AI better) |
|---|---|
| run 6, model 350 | −4.6 ± 1.3 |
| run 7, model 350 | −4.4 ± 1.3 |

More training alone changed nothing measurable. One training round got stuck (iteration 242, not scored): a rules
gap still exists.

### Why does the AI not open? (run 6, deals 12000-12799, seat 0 vs 3 heuristics)

| Rounds where it never opened | AI: 347 of 800 | Heuristic: 392 of 800 |
|---|---|---|
| One card thrown earlier would have let it open | 5 % | 8 % |
| Had 71+ points, but the bar was already higher | 14 % | 14 % |
| Never got past 70 points | 86 % | 87 % |
| Turns played (median) / best points (median) / bar at the end (median) | 7 / 50 / 85 | 7 / 50.5 / 85 |

So it is mostly a race against the others, not bad throws (Claude's guess was wrong).

## Run 8: points-to-open and live-card hints (2026-12-21)

From run 6 model 350, 350 iterations, new training deals. 4,000 fresh deals (11200-15199), paired:

| Model | Average points | AI − heuristic (negative = AI better) |
|---|---|---|
| run 8, model 350 | 43.1 | −4.8 ± 1.3 |
| run 6, model 350 | 43.2 | −4.6 ± 1.3 |

No measurable gain from the hints. Runs 6, 7 and 8 are all about 4.4 to 4.8 points better than the heuristic: a plateau.
Run 8 on deals 0-999: never opened 43 % (heuristic 46 %), opened every time but one when it could (574 of 575).

### Run 8 again, with the joker rule (2026-12-21): the new reference

New rule: a card that could replace a joker on the table may not be thrown. Everything above used the old rule.
4,000 fresh deals (18000-21999): run 8 43.5, heuristic 48.1, **AI − heuristic −4.5 ± 1.3** (old rule, other deals:
−4.8 ± 1.3). Compare run 9 with this row, on the same deals.

## Run 9: both joker rules + patient players at the tables (2026-12-21)

From run 8 model 350, 350 iterations, new training deals (300000+). 50 % self-play tables; elsewhere each opponent is
50 % heuristic, 50 % patient. 4,000 fresh deals (22000-25999), paired:

| Opponents | run 9 | run 8 | run 9 - run 8 |
|---|---|---|---|
| 3 heuristics | 41.6 | 42.4 | −0.8 ± 1.3 |
| 3 patient players | 41.9 | 42.8 | −0.9 ± 1.3 |

Run 9 - heuristic on the same deals: **−5.3 ± 1.3** (41.6 vs 46.9). Both differences with run 8 favour run 9, but the
intervals contain 0 and the two tests use the same deals: no proven gain. Next unused test deals: 26000+.
Run 9 on 1,000 test rounds: never opened 41 % (heuristic 46 %), opens when it can 594 of 600, wins 28 %.

## Rayen's throwing rule on top of run 9 (2026-12-21, no training)

rami/spare.py: when run 9 wants to throw a card that waits for a meld but holds a spare card, it throws the spare card.
It changed 1,080 of 3,446 throws (31 %). Paired, new deals each time (one stuck round not scored in the last test):

| Player | against | opponents | deals | difference |
|---|---|---|---|---|
| spare rule | run 9 | 3 heuristics | 26000-29999 | −1.3 ± 1.2 |
| spare rule | run 9 | 3 patient | 26000-29999 | −0.7 ± 1.1 (not proven) |
| spare rule | run 9 | 3 heuristics | 30000-37999 | **−1.2 ± 0.8** |
| spare rule + doubles | spare rule | 3 heuristics | 38000-45999 | **−1.0 ± 0.5** |

Both parts help. Together about 2 points per round, but that sum was not measured in one test. Next unused deals: 46000+.

## Run 10: corrected card hints (2026-12-21)

From run 9 model 350, 350 iterations, training deals 400000+. "rule" = Rayen's throwing rule with doubles (rami/spare.py).
Paired, deals 46000-53999 (patient: 46000-49999). 4 stuck training rounds, 8 skipped batches.

| A | B | opponents | A - B |
|---|---|---|---|
| run 10 | run 9 | heuristics | **−1.7 ± 0.9** |
| run 10 | run 9 + rule | heuristics | +1.2 ± 0.9 (B better) |
| run 10 + rule | run 9 + rule | heuristics | −0.2 ± 0.7 (no clear difference) |
| run 10 + rule | run 9 + rule | patient | −0.0 ± 1.0 (no clear difference) |

Average scores (heuristics): run 9 41.2, run 10 39.4, run 9 + rule 38.2, run 10 + rule 38.0. Next unused deals: 54000+.

## Run 11: more training with the corrected hints (2026-12-21)

From run 10 model 350, 350 iterations, training deals 500000+. 4 stuck training rounds, 0 skipped batches.
Paired, 7,999 rounds, deals 54000-61999, against 3 heuristics. "rule" = Rayen's throwing rule with doubles.

| A | B | A - B |
|---|---|---|
| run 11 | run 10 | −0.2 ± 0.8 (no clear difference) |
| run 11 | run 11 + rule | +0.8 ± 0.8 (B better, at the edge of the margin) |
| run 10 | run 10 + rule | +1.6 ± 0.8 (B better) |
| run 11 + rule | run 9 + rule | −0.1 ± 0.8 (no clear difference) |

More of the same training did not make the AI stronger. The game keeps run 9 + rule. Next unused deals: 62000+.

## "Double first" (2026-12-21, no training)

Rayen's change to his throwing rule: a useless double (7♥ 7♥ with 7♦) is always thrown before anything else, also when the
network prefers a lonely card. It changes 76 of 300 opening throws. Paired, 7,999 rounds, deals 62000-69999, 3 heuristics:
run 9 + rule + double first 39.0, run 9 + rule 39.2: **−0.1 ± 0.4** (no clear difference). Next unused deals: 70000+.
## "Long melds" (2026-12-21, no training)

Rayen's idea: finishing takes 14 cards in melds, so 4+4+3+3 or 5+3+3+3; four melds of 3 (or 6+3+3) are only 12. Rule: a card
one card away from a run of 4 is kept while nobody has opened. It changes 11 throws in 120 rounds. Paired, 7,999 rounds,
deals 70000-77999, 3 heuristics: with 38.6, without 38.4: **+0.2 ± 0.3** (no clear difference).
The same rule until the AI itself has opened, 7,998 rounds, deals 78000-85999: with 39.7, without 38.9: **+0.8 ± 0.5 (worse)**.
Not in the game. The rule looks at one card and only at runs, not at the whole hand.

**The whole-hand version** (`rami/shape.py`, `+hands`): before each throw, count how many cards the whole hand misses to finish
(4+4+3+3, 5+3+3+3, 5+5+4; a plus card needs no meld) and throw a card that keeps this number lowest; the network chooses
between equal throws. It changes 32 of 909 throws in 120 rounds. Paired, 7,999 rounds, deals 86000-93999, 3 heuristics:
points 38.9 against 39.2, **-0.3 ± 0.4** (no clear difference); rounds won 31.4 % against 30.5 %, **+1.0 ± 0.5 points of %** (better).
Not tested against other AIs.

**What is the training worth?** (Rayen's question: why train, if rules correct the AI?) 2,400 deals, 94000-96399, seat 0 against
3 heuristics: rules only (the heuristic) 45.5 points, 25.5 % won; the network alone 42.1, 26.3 %; the network with Rayen's rules
39.2, 30.8 %. Network - heuristic: **-3.4 ± 1.7** points, wins +0.8 ± 2.0 (no clear difference). Rules added to the network:
**-2.9 ± 1.5** points, wins **+4.5 ± 1.7**. The rules changed 5,855 of the 17,599 throws the network chose (33 %).
Not tested: the heuristic with Rayen's rules and no network. Next unused deals: 96400+.

## The patient player (2026-12-21)

Rayen's waiting rules (rami/patient.py), otherwise the heuristic. Seat 0 vs 3 heuristics, deals 16000-17999.
`python -m rami.compare --model player:patient --rounds 2000 --start 16000`

Patient 48.3, heuristic 47.9: **+0.4 ± 0.4** (slightly worse, at the edge of the margin).
It could open in 959 rounds and waited in 125 of them (13 %), 2.1 turns on average. In those 125 rounds:

| | Waiting | Opening at once (heuristic, same deals) |
|---|---|---|
| Won the round | 70 (56 %) | 54 (43 %) |
| Average points (lower = better) | 7.0 | 0.9 |
| Never opened | 12 | 0 |

(The heuristic could open in all 125, and it always opens when it can.)
Waiting wins more rounds but costs points: a win is worth −10, never opening costs +100.

## Phase 3: CPU vs GPU, today's network (2026-12-21)

121,170 parameters (card grids + hints), from zero, 96 rounds per iteration, seed 0, 10 iterations per run,
iteration 1 = warm-up (not counted), 3 runs, CUDA synchronised, 16 games per worker.
`python -m bench.bench_training --runs 3 --iterations 10 --devices cpu,cuda --games 16`

| Learning on | Learning (samples/s) | Playing (decisions/s) | Playing time | Iteration |
|---|---|---|---|---|
| CPU | 772 ± 42 | 629 ± 8 | 3.4 s | 13.3 ± 0.6 s |
| GPU | **3119 ± 151** | 782 ± 130 | 2.8 s | **5.2 ± 0.7 s** |
| Speed-up | **4.0×** | (stays on the CPU) | | **2.6×** |

Caveats: playing runs on the CPU in both cases, yet it was faster in GPU runs 1-2 (880, 832) and not in run 3
(634); cause not tested. With equal playing time (3.4 s) the iteration speed-up would be ~2.3×.
All CPU runs came first, then all GPU runs (not alternated).
Prediction (Rayen): GPU much faster for learning, but not the whole iteration, because the engine stays on the CPU. Right.

### How busy is the GPU while learning? (2026-12-21)

997 decisions from 96 rounds, minibatch 512, 4 epochs, 5 updates per run, 3 runs, warm-up excluded.
`python -m bench.bench_gpu_usage`

| Part of one learning step | Time | Share |
|---|---|---|
| Prepare the batch (CPU) | 0.06 s | 6 % |
| Copy it to the GPU | 0.08 s | 7 % |
| Network + optimiser (GPU) | 0.93 s | 87 % |
| **Total** | **1.07 ± 0.01 s** | |

GPU busy 87 % (nvidia-smi), 36 W of the 37 W limit, peak memory 662 MiB of 6 GB.
Claude's guess ("the GPU mostly waits for work") was wrong: feeding it is only ~13 %.
"Busy" means at least one calculation was running, not that all cores were used.

## The chart in the README: learning speed on three setups (2026-12-21)

`python -m bench.bench_batches`, 8,192 decisions, minibatch 512, same network (121,554 parameters), 3 runs, warm-up excluded.
All rows, also bigger batches and networks: `bench/results/phase4.json`.

| Setup | Decisions learned per second | Speed-up |
|---|---|---|
| Processor | 1,029 ± 93 | 1.0x |
| Graphics card, fp32 | 3,977 ± 75 | 3.9x |
| Graphics card, bf16 | 7,605 ± 189 | 7.4x |

## Phase 4: mixed precision (2026-12-21)

Learning step only, 997 decisions, minibatch 512, 4 epochs, 3 updates per run, 3 runs, formats taking turns,
warm-up excluded. RTX 3050 (compute capability 8.6, bf16 supported). `python -m bench.bench_precision`

| Format | One learning step | Speed-up |
|---|---|---|
| fp32 (before) | 1.102 ± 0.016 s | 1.00× |
| tf32 | 1.070 ± 0.025 s | 1.03× (within noise) |
| **bf16 autocast** | **0.596 ± 0.005 s** | **1.85×** |
| bf16 + tf32 | 0.607 ± 0.010 s | 1.82× (tf32 adds nothing) |

Accuracy with run 6's model, 507 decisions, bf16 vs fp32: move probability change 0.4 points on average
(per decision, the most changed move), 7.2 points at worst; same best move in 499 of 507 (98.4 %).
Not tested: whether an AI trained in bf16 becomes as strong as one trained in fp32 (comparison skipped, Rayen's call).
bf16 is now the default on the GPU; `--precision fp32` brings the old behaviour back.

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

**Headline number (corrected 2026-12-21): all 5,200 fresh deals pooled, run 6 = −3.6 ± 1.1, run 5 = −2.7 ± 1.1.**
The 4,000-deal test was run only because the 1,200-deal one was unclear, so quoting it alone (−4.4) flatters the AI.
Pooled = average of the two tests weighted by number of deals.

Lessons: (1) the AI beats the heuristic by about 3.6 points per round (pooled, 5,200 fresh deals);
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
- Batches above 512: +7 % (second measurement) to +12 % (first) at 4096, for 7 times the memory.
- `torch.compile`: refuses Python 3.15 (PyTorch 2.14.1).
- tf32 on top of bf16: nothing.
- 350 more training iterations of the same kind (run 11): no clear difference.
- 8 → 12 workers: +4% in the first run, -12% in the second.
- Running only on the performance cores: -34% at 8 workers.
- Numba on its own: +6%, because the part it compiled was already small (see D).
- Numba's disk cache (`cache=True`): crashed the process (access violation) when loading the
  recursive functions. Turned off; each process compiles once (~3 s) in the warm-up.

## One hand, played on (2026-12-21, `bench/play_on.py`)

The three hands of the portfolio page: the first throw is forced, then run 9 with Rayen's rules plays on against 3 heuristics.
4,000 deals of the other cards, the same ones for every throw. Average points of the dealer, difference to the AI's throw:

| Hand | Throws |
|---|---|
| 900000 | 9♦ 63.4; 8♠ 63.5 (+0.1 ± 1.1); K♠ 62.2 (-1.1 ± 1.3) |
| 900002 | 4♣ 39.9; 3♦ 40.1 (+0.2 ± 1.0); 8♥ 41.4 (+1.5 ± 1.2); J♥ 46.2 (+6.4 ± 1.4) |
| 900018 | 7♥ 41.4; 4♣ 41.4 (0.0 ± 1.0); 10♣ 47.4 (+6.0 ± 1.4); 8♦ 47.5 (+6.2 ± 1.3) |

The network alone wanted 8♦ (47 %) and 10♣ (36 %) in the last hand; Rayen had said 7♥, then 4♣, and never 10♣.

## The game on a weak computer (2026-12-23)

The Docker box on the laptop with limited power and 512 MB, whole rounds through the API; the test player only draws and throws.
A real host's processor may be slower than the laptop's.

| Processor | AI move, 1 player (median) | 3 players at once | Slowest (just after the start) | Memory at the end |
|---|---|---|---|---|
| 0.1 (Render free) | 0.09 s | 0.20 s | 8.2 s | 172 MB |
| 0.5 | under 0.01 s | 0.01 s | 3.9 s | 203 MB |
| 1 | under 0.01 s | 0.01 s | 0.8 s | 232 MB |

## The three levels of the game (2026-12-23)

The hand-written player sits in the person's seat, against three players of each level, on the same 1,342 new deals (99000+).
Margins are 95 %. Not measured with people.

| Level | Points of the person's seat | Rounds it wins | Points of each AI |
|---|---|---|---|
| Easy | 37.1 ± 2.7 | 35.6 % ± 2.6 % | 53.2 |
| Medium | 48.9 ± 2.7 | 25.2 % ± 2.3 % | 46.2 |
| Hard | 54.5 ± 2.6 | 17.9 % ± 2.1 % | 42.7 |

Are the deals fair? Four equal players (the online AI at every seat), 2,158 rounds (deals 96400+): each seat goes down first in 25 %
of the rounds. Somebody goes down in the first turn in 35 % of them.
