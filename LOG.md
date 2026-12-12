# Log

## 2026-12-09
- Built: cards + deck (108), run/set checking with jokers and Ace rules, opening rule (71 / latest + 1). 24 tests pass.
- Learned: writing rules down exactly (RULES.md) revealed ~10 hidden questions before any code.
- Next: game state (hands, stock, discard pile) and legal moves for one turn.

## 2026-12-09 (engine + speed)
- Broke: 200/200 random games got stuck (melds below 71 before opening); fixed by making the opening one `Open` move.
  Found by playing random games and counting dead ends, not by unit tests.
- Broke: Numba's disk cache crashed the process (0xC0000005) when loading recursive functions; tests passed
  only on the first, uncached run. Found by rerunning the tests once the cache existed. Fix: no disk cache.
- Faster next time: profile before optimising. 98% of the time was one search; after fixing it, the cost moved
  to preparing the search, so Numba alone gave +6% and plain Python fixes gave +42%. Engine: 748 → 26,534 moves/s.

## 2026-12-10 (training setup, CPU vs GPU)
- Broke: the first PPO update turned every weight into NaN. Cause: entropy computed 0 x (-inf) on padded moves; torch.where hides it in the forward pass but not in the gradient. Fix: zero the padded log-probabilities first.
- Broke: training hung at the first evaluation (a second process pool next to the training pool on Windows), and every process using PyTorch crashed with 0xC0000005 at exit. Found by shrinking the program step by step down to a 3-line torch script. Fix: evaluate in the training pool; os._exit after all work is saved (train.py, tests/conftest.py).
- Faster next time: when a crash has no Python stack, cut the program in half until a few lines reproduce it. GPU: learning 3.5x faster, whole iteration only 2.2x (playing on CPU is now ~40 %).

## 2026-12-12 (rules gap, plateau, new inputs)
- Broke: training froze when a not-opened player had only plus cards; random play with 4,000 rounds never hit it, the learner did. Rayen's rules fixed it (go out with plus cards; doubles rule). Found by replaying the crashing seeds and printing the table.
- Broke: NaN at iteration 160 (ratio overflow); two runs plateaued at ~52. Found the cause by diagnosis, not by guessing: the AI broke its own combos (52% vs 33%). Card grids + convolution: 44-47, about heuristic level.
- Faster next time: pick a "best" model on one set of deals, verify on fresh deals: the iteration-140 model looked significantly better (-3.1 ± 2.7) and was not on fresh deals (-2.3 ± 2.6). Give every run its own folder.
