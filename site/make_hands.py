"""Real first throws of the trained AI for the portfolio page. Run it from the project folder:

    python site/make_hands.py

The dealer's first turn is only a throw: the hand is all there is to know, so a visitor can judge it too.
The throw and the percentages are the final ones, after Rayen's rules: a card the rules keep gets 0, and the network's
percentages for the other cards are softened (TEMPERATURE) and scaled up to 100 together. The order stays the same.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from rami.engine import GameState
from rami.spare import allowed_throws, load_spare

TEMPERATURE = 3                                              # 1 = the AI's own percentages; higher = closer together

DEALS = (900000, 900002, 900018)


def main() -> None:
    player, hands = load_spare("runs/run9/model_0350.pt", doubles=True, doubles_first=True, whole_hand="always"), []
    for deal in DEALS:
        state = GameState(4, seed=deal, dealer=0)
        player.start_round(deal)
        obs = state.observe(0)
        legal = state.legal_moves()
        move = player.choose(obs, legal)
        raw = {str(m.card): p for m, p in zip(*player.thought)}       # two identical cards are one choice
        free = {str(m.card) for m, ok in zip(legal, allowed_throws(obs, legal)) if ok}
        soft = {c: p ** (1 / TEMPERATURE) if c in free else 0.0 for c, p in raw.items()}
        chances = {c: p / sum(soft.values()) for c, p in soft.items()}
        assert max(chances, key=chances.get) == str(move.card)
        cards = sorted(obs.hand, key=lambda c: ("SHCD".index(c.suit), c.rank))
        hands.append({"deal": deal, "thrown": str(move.card),
                      "cards": [{"card": str(c), "chance": round(chances[str(c)], 4)} for c in cards]})
    out = Path(__file__).parent / "src" / "hands.json"
    out.write_text(json.dumps(hands, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for h in hands:
        print(h["deal"], "throws", h["thrown"], round(sum({c["card"]: c["chance"] for c in h["cards"]}.values()), 3))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                              # PyTorch shutdown crash, see LOG.md 2026-12-10
