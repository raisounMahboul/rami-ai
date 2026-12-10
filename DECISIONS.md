# Decisions

| Date | Decision | Options | Chosen | Why |
|---|---|---|---|---|
| 2026-12-09 | How to represent a card | A) string "7H" · B) class with rank/suit · C) number 0-107 | B, plus a `copy` field | Readable and validated; `copy` tells the two 7♥ apart. A number encoding for the AI can be added later. (Chosen by Claude at Rayen's request.) |
| 2026-12-09 | How a run is given | A) any order, engine sorts · B) table order | B) table order | Jokers are ambiguous otherwise: in table order we know exactly which card each joker replaces. |
| 2026-12-09 | Ace in a run | positions 1-14 | Ace = position 1 (value 1) or 14 (value 10) | Matches RULES.md section 5 and makes "K A 2" impossible automatically. |
| 2026-12-09 | How a turn is split into actions | A) whole turn = 1 action · B) small steps: DRAW → MELD/ADD/TAKE-JOKER* → DISCARD · C) hybrid with "meld plans" | B) small steps | Short legal-move lists, fits an RL action space, one rule testable at a time. |
| 2026-12-09 | Hiding opponents' hands | A) one GameState + observe(player) · B) per-player states · C) trust agents | A) observe(player) | One source of truth; one place to test that nothing leaks. |
| 2026-12-09 | Discard the card just taken from the discard pile? | yes / no | Yes, allowed | Rayen's family rule (RULES.md section 11). |
| 2026-12-09 | How legal_moves() lists meld moves | A) every valid meld · B) only maximal melds · C) fixed action catalogue + mask | A) every valid meld | Rayen's pick: exact and complete. Cost to watch: long move lists may slow RL. |
| 2026-12-09 | Stopping dead ends before opening (200/200 random games got stuck) | A) "take back" move · B) opening = one move listing every meld combination that opens or goes out · C) list a meld only if an opening stays reachable | B) one Open move | Rayen's pick. Dead ends become impossible by design. Cost to watch: number of combinations. |
| 2026-12-09 | Turn order; must the taken discard card be used in the opening? | - | Left to right (player + 1); no, it need not be used | Rayen's family rules (RULES.md section 3). |
| 2026-12-09 | Plus rule when every card is blocked; last card | a) lift the rule · b) add cards until you go out | b); the last card can always be discarded, even a joker or a plus card | Rayen's family rules (RULES.md section 3). 200 random games: 0 dead ends. |
| 2026-12-09 | Train on one round or the full game (to 701)? | one round · full game | One round | Rayen: the goal is to play any dealt round as well as possible; winning the full game follows from that. |
| 2026-12-09 | Freesh (reshuffle after the deal) | real choice · automatic · leave out | Removed from RULES.md | Rayen: the family does not play Freesh. |
| 2026-12-09 | A round that never ends (6/200 random games ran 1500 turns) | A) ask for a rule · B) turn limit with scores · C) training-only cut-off | No game rule (not B) | Rayen: with good play a round always ends: a player who cannot beat the opening melds all 14 cards and goes out. Random players don't do that, so a training cut-off (C) is decided in Phase 2. |
| 2026-12-09 | What to speed up first (profile: 98% in the opening search) | A) power plan · B) several workers · C) fix the search · D) faster language | C, then B, then D | Rayen's order. Outcome: C = 4.9×, B = 3.9× with 12 workers (flattens after 8). See BENCHMARKS.md. |
| 2026-12-09 | D: which tool for the slow parts | A) Numba · B) Cython · C) Rust · D) skip | A) Numba | Rayen's pick. Outcome: +6% alone (Amdahl), then +42% from obvious fixes; 26.5k moves/s with 12 workers. |
| 2026-12-09 | Go out in the same turn you open? | yes / no | Yes, and melding the whole hand to go out waives the 71 minimum; nobody goes out on their first turn | Rayen's family rule (RULES.md section 11). |
