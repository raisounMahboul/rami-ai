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
- Batching gave 1.1x, not the predicted 2x: the network was only ~25 % of playing time. Lesson: profile BEFORE choosing the speed-up; batching was the right tool for the wrong bottleneck. A cache keyed on the exact hand never hit (hands rarely repeat); precomputing what each table meld accepts did (+17 %).
- Runs 4-5 (self-play): best model looked clearly better (-5.4 +- 2.9) on the deals used to pick it, but only -1.0 +- 2.4 on fresh deals. Found out by re-testing on unused deals. Next time: always pick on one set of deals and report on another; never quote the best EVAL line as the result.
- New hints: first version reused the discard-hint columns for "take discard" moves; run 5's model dropped from 0.0 to +7.0 in the paired test. Found by testing the old model with the new code before training. Next time: new inputs always get new columns (zero weights), and check an old model is unchanged first.
- Run 6 verdict: the 1,200-deal paired test said "no difference" (run 5: 0.0 +- 2.3) while 4,000 other deals said "AI better" (-3.5 +- 1.3). Found by testing more deals before concluding. Next time: final verdicts on 4,000+ deals, and always test the previous model on the same deals to see what the new change added.
