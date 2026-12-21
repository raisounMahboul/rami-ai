import { useState } from "react";
import hands from "./hands.json";

const SUITS: Record<string, string> = { "♥": "hearts", "♦": "diamonds", "♣": "clubs", "♠": "spades" };
const isRed = (card: string) => card.endsWith("♥") || card.endsWith("♦");

const percent = (p: number) => (p > 0 && p < 0.005 ? "<1%" : `${Math.round(100 * p)}%`);

/** A real first throw of the trained AI: the visitor chooses first, then sees what the AI threw. */
export function Throw() {
  const [index, setIndex] = useState(0);
  const [mine, setMine] = useState<number | null>(null);
  const hand = hands[index]!;
  const thrown = hand.cards.findIndex((c) => c.card === hand.thrown);

  function show(next: number) {
    setIndex(next);
    setMine(null);
  }

  return (
    <div className="throw">
      <div className="throw-head">
        <h2>You must throw one card. Which one?</h2>
        <div className="pick-hand" role="group" aria-label="Choose a hand">
          {hands.map((h, i) => (
            <button key={h.deal} type="button" aria-pressed={i === index} onClick={() => show(i)}>
              Hand {i + 1}
            </button>
          ))}
        </div>
      </div>

      <div className="hand">
        {hand.cards.map((c, i) => (
          <button
            key={`${index}-${i}`}
            type="button"
            className={["card", isRed(c.card) && "red", i === mine && "mine", mine !== null && i === thrown && "thrown"]
              .filter(Boolean)
              .join(" ")}
            aria-label={
              `${c.card.slice(0, -1)} of ${SUITS[c.card.slice(-1)]}` + (mine === null ? "" : `, ${percent(c.chance)}${i === thrown ? ", the AI threw this one" : ""}`)
            }
            onClick={() => setMine(i)}
          >
            <span className="corner">
              {c.card.slice(0, -1)}
              <i>{c.card.slice(-1)}</i>
            </span>
            {mine !== null && !(c.card === hand.thrown && i !== thrown) && (
              <span className="chance" aria-hidden="true">
                <i style={{ height: `${Math.max(2, 44 * c.chance)}px` }} />
                {percent(c.chance)}
              </span>
            )}
          </button>
        ))}
      </div>

      <div className="verdict" aria-live="polite">
        {mine === null ? (
          <p>Look for cards that fit with nothing else. Runs (5♥ 6♥ 7♥) and sets (7♥ 7♠ 7♣) are worth keeping.</p>
        ) : (
          <h3>{hand.cards[mine]!.card === hand.thrown ? `You think like the AI: ${hand.thrown}` : `You threw ${hand.cards[mine]!.card}. The AI chose ${hand.thrown}.`}</h3>
        )}
      </div>
    </div>
  );
}
