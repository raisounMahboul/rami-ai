# Decisions

| Date | Decision | Options | Chosen | Why |
|---|---|---|---|---|
| 2026-12-09 | How to represent a card | A) string "7H" · B) class with rank/suit · C) number 0-107 | B, plus a `copy` field | Readable and validated; `copy` tells the two 7♥ apart. A number encoding for the AI can be added later. (Chosen by Claude at Rayen's request.) |
| 2026-12-09 | How a run is given | A) any order, engine sorts · B) table order | B) table order | Jokers are ambiguous otherwise: in table order we know exactly which card each joker replaces. |
| 2026-12-09 | Ace in a run | positions 1-14 | Ace = position 1 (value 1) or 14 (value 10) | Matches RULES.md section 5 and makes "K A 2" impossible automatically. |
