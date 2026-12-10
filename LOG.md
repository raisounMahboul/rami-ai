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
