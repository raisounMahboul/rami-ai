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
- GPU only 4x faster than the CPU: Claude guessed it was waiting for data. Measured: 87 % busy, 36 W of 37 W; preparing and copying batches is only ~13 %. Next time: measure before planning a data-loading fix; the calculation itself is the target (Phase 4).
- Run 8 (new hints): its test score looked 1-2 points better than run 6 during training, on the same 800 deals; on 4,000 fresh deals the two are equal (-4.8 vs -4.6 +- 1.3). Runs 6, 7 and 8 all end near 43: a plateau. Next time: do not promise anything from the training chart.
- Rules gap found by Rayen in the first game against the AI: RULES.md said 'a card that could be ADDED' and forgot cards that replace a joker. 100+ tests and hundreds of thousands of rounds could not find it, because the code did exactly what the rules file said. Next time: a person plays the game before long trainings.
- Same first game: selecting several melds at once was refused, and 'Add' was offered where the card did not fit (10 refused moves). Fixed: automatic splitting, buttons only where they work, scores saved across restarts.
- Broke: after 'Next round' the hand was empty (the page sorted the new cards, then cleared the list). Found by Rayen while playing; Claude had said this button was not tested. Fix: clear first, then show. Next time: click every button once before calling a page finished.
- Broke: before opening, the page let Rayen place 8♠ next to 2-3-4-5♠ (it offered every card of the right suit and only checked at the end). Never a legal move, but it looked like one. Fix: the server now says where each card fits, also after other cards are prepared.
- Broke: a page change ('throw while melds are prepared') blocked throwing the LAST card, so nobody could go out. Installed for part of round 6; found by Claude's browser test of the next change. Next time: every page test ends by finishing a round.
- Second rules gap found by playing: finishing with a card in a joker's place.
- Broke (2026-12-21): the web server's whole process died (access violation in torch.from_numpy) during an AI move, on every start with a prepared test hand; normal games did not trigger it. How we found out: python -X faulthandler showed the crash in one of FastAPI's helper threads. Ruled out: import order, warm-up, out-of-bounds Numba code (NUMBA_BOUNDSCHECK, 570 rounds). Fix: all endpoints are async def, so PyTorch only runs in the main thread (0 crashes). Not known: why only that hand triggered it. Next time: run a crashing server with faulthandler first.
- Run 9 (2026-12-21): real rules + patient opponents gave no proven gain over run 8 (-0.8 +- 1.3): fourth run in a row on the plateau. More of the same training is unlikely to help much; the next step should change something bigger.
- Weakness found by watching (2026-12-21): Rayen saw the AI throw useful cards and keep spare doubles. Cause we can prove: the live-card hint also counts partners inside finished melds, and does not notice doubles. A hand-written fix beat four trainings: -1.2 +- 0.8, then -1.0 +- 0.5 more for doubles. Next time: look at real games before starting another long training.
- Broke (2026-12-21): Rayen could not play ("It is not your turn"): the development tab (port 5173) still showed the cards from before a server restart. Fix: when a move is refused, the page asks the server for the game as it is now. Next time: close development tabs, keep one address for playing.
- torch.compile (2026-12-21): refused with "not supported on Python 3.15+" (PyTorch 2.14.1). The newest Python is not always the best choice for machine learning; an older one would also allow this test.
- ONNX (2026-12-21): onnxruntime has no version for Python 3.15, so the Docker box will use Python 3.14. The copy was checked with ONNX's own reference reader: 1,860 decisions, probabilities equal to 0.000004; 2 different moves, and the one looked at was an exact tie (24.995606 % each). Still to check inside the box: onnxruntime itself.
- Run 11 (2026-12-21): its curve looked better than run 10's in the chart, but it had started from the finished run 10. The paired test on 8,000 deals said no clear difference. Compare finished models on the same deals, not curves.
- Docker (2026-12-21): the installer needed Windows' Virtual Machine Platform (all-users installation) and then WSL (`wsl --install`). First box: 715 MB on disk, 176 MB compressed, about 130 MB of memory, no PyTorch. onnxruntime 1.32.0 inside it: 1,523 decisions, 1,522 same moves, the other one a tie, largest probability difference 0.0000046. llvmlite (needed by Numba) is the largest package: 173 MB.
- Phase 4 teach-back (2026-12-21): would a 100x faster GPU make training 100x faster? Rayen: no, because of the engine. Right: 1.7 s playing + 1.8 s learning becomes 1.7 + 0.02 s, about 2x (Amdahl's law).
