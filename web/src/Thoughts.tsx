import { useState } from "react";
import type { PlayerView, Thought, ThoughtOption } from "./api";
import { Card } from "./Card";
import { sortCards } from "./cards";

const VERBS: Record<string, string> = {
  DrawStock: "Take from the stock",
  DrawDiscard: "Take from the pile",
  Open: "Open",
  PutMeld: "Put down",
  AddToMeld: "Add",
  TakeJoker: "Swap for a joker",
  Discard: "Throw",
};

const RULES = {
  finish: "Fixed rule: it always finishes when it can.",
  waited: "Fixed rule: after waiting 3 turns, it must open.",
  spare: "Your rule changed this throw: a useless double goes first, then the card that keeps the whole hand closest to finishing.",
};

/** After the round: what each AI was thinking, move by move. */
export function Thoughts({ thoughts, players }: { thoughts: Thought[]; players: PlayerView[] }) {
  const seats = players.map((p) => p.seat).filter((s) => thoughts.some((t) => t.seat === s));
  const [seat, setSeat] = useState(seats[0]);
  const mine = thoughts.filter((t) => t.seat === seat);
  return (
    <section className="thoughts" aria-label="What the AIs were thinking">
      <div className="tabs">
        {seats.map((s) => (
          <button key={s} className={s === seat ? "tab on" : "tab"} aria-pressed={s === seat} onClick={() => setSeat(s)}>
            {players[s]!.name}
          </button>
        ))}
      </div>
      <p className="hint">
        <b>Percentages</b> are the AI's own: how strongly it preferred each move. <b>Card facts</b> are counted by our
        program from the cards that AI could see. They help you judge the move, but they are not its reasons.
      </p>
      <ol>
        {mine.map((t, i) => (
          <li key={i}>
            <span className="turn-number">{mine[i - 1]?.turn === t.turn ? "" : `Turn ${t.turn}`}</span>
            <div className="options">
              {mine[i - 1]?.turn !== t.turn && (
                <span className="row held" aria-label="Its cards">
                  {sortCards(t.hand, "suit").map((c) => (
                    <Card key={c} id={c} small />
                  ))}
                </span>
              )}
              {t.rule && (
                <p className="rule">
                  {RULES[t.rule]}
                </p>
              )}
              {t.options.map((o, j) => (
                <Option key={j} option={o} chosen={j === 0} />
              ))}
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Option({ option, chosen }: { option: ThoughtOption; chosen: boolean }) {
  return (
    <div className={chosen ? "option chosen" : "option"}>
      <span className="what">
        {VERBS[option.move]}
        <span className="row">
          {option.cards.map((c) => (
            <Card key={c} id={c} small />
          ))}
        </span>
      </span>
      {option.p !== null && <Chance p={option.p} />}
      <span className="facts">{facts(option)}</span>
    </div>
  );
}

/** A probability as a bar and a number; null = there was only one possible move. */
export function Chance({ p }: { p: number | null }) {
  if (p === null) return <span className="only">only choice</span>;
  const percent = Math.round(p * 100);
  return (
    <span className="chance">
      <span className="bar">
        <span style={{ width: `${percent}%` }} />
      </span>
      {percent < 1 ? "<1" : percent}%
    </span>
  );
}

function facts({ facts: f }: ThoughtOption): string {
  if (f.points !== undefined) return `${f.points} points, ${count(f.cards_left!, "card")} left in hand`;
  if (f.live_cards === undefined) return "";
  const breaks = f.meld_points_lost ? `costs ${f.meld_points_lost} meld points` : "costs no meld points";
  const live = f.live_cards ? `${count(f.live_cards, "card")} could still make a meld with it` : "no card left to make a meld with it";
  return `${breaks}; ${live}`;
}

const count = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
