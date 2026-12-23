import { useEffect, useState } from "react";
import { Ask } from "./Ask";
import { GAME_URL } from "./config";
import { Throw } from "./Throw";

export function App() {
  // The free game server sleeps when nobody plays and needs about a minute to wake up: wake it while the visitor reads.
  useEffect(() => {
    fetch(GAME_URL, { mode: "no-cors" }).catch(() => {});
  }, []);

  return (
    <>
      <header className="top">
        <nav aria-label="Main">
          <a href="#top" className="name">
            Rayen Rais
          </a>
          <a href="#play">Play</a>
          <a href="#numbers">Numbers</a>
          <a href="#story">Story</a>
          <a href="#ask">Ask</a>
        </nav>
        <div className="intro" id="top">
          <h1>I taught an AI my family’s card game.</h1>
          <p>
            Rami Tunisien: 108 cards, four players, and you never see the other hands. The AI learned by playing hundreds of
            thousands of rounds. This is one of its real decisions.
          </p>
        </div>
        <Throw />
      </header>

      <main>
        <Play />
        <Numbers />
        <Story />
        <Ask />
      </main>

      <footer>
        <h2>Who did what</h2>
        <p>I wrote the rules, made the decisions, and found the mistakes by playing. Claude wrote most of the code.</p>
        <p>
          <a href="https://github.com/raisounMahboul/rami-ai">See the code on GitHub</a>
        </p>
        <p className="tools">Python, PyTorch, CUDA, ONNX, FastAPI, React, TypeScript, Docker, GitHub Actions</p>
      </footer>
    </>
  );
}

function Play() {
  const [state, setState] = useState<"closed" | "checking" | "open" | "missing">("closed");

  async function open() {
    setState("checking");
    try {
      await fetch(GAME_URL, { mode: "no-cors" });
      setState("open");
    } catch {
      setState("missing");
    }
  }

  return (
    <section id="play" className="play">
      <h2>Play a round against three of them</h2>
      <p>
        You sit at a table with three AI players. The lowest score wins. On Hard, they are copies of the trained AI, and after each round
        you can look at what they were thinking, card by card.
      </p>
      {state === "open" ? (
        <iframe src={GAME_URL} title="Rami Tunisien against the AI" />
      ) : (
        <div className="table-closed">
          <button type="button" onClick={open} disabled={state === "checking"}>
            {state === "checking" ? "Opening the table… this can take a minute" : "Sit down and play"}
          </button>
          {state === "missing" && <p role="alert">The game is not answering right now. Please try again in a minute.</p>}
        </div>
      )}
      <p className="aside">
        On a phone, it is easier to <a href={GAME_URL}>play on the full page</a>.
      </p>
    </section>
  );
}

const SPEED = [
  { name: "Processor", value: 1029, spread: 93 },
  { name: "Graphics card, 32-bit", value: 3977, spread: 75 },
  { name: "Graphics card, 16-bit", value: 7605, spread: 189 },
];

// Points per round compared with the hand-written player, on 4,000 new deals per run (BENCHMARKS.md).
const RUNS = [
  { name: "Run 5", change: "It plays against itself", better: 3.5, margin: 1.3 },
  { name: "Run 6", change: "It sees when waiting pays off", better: 4.4, margin: 1.3 },
  { name: "Run 7", change: "More training", better: 4.4, margin: 1.3 },
  { name: "Run 8", change: "It sees which cards are still out", better: 4.5, margin: 1.3 },
  { name: "Run 9", change: "Opponents who wait, like real people", better: 5.3, margin: 1.3 },
];

function Numbers() {
  const x = (points: number) => `${(100 * points) / 8}%`;
  return (
    <section id="numbers" className="numbers">
      <h2>Learning got 7.4 times faster</h2>
      <p>Decisions the AI learns from per second, on my laptop. Same network, average of 3 runs.</p>
      <ul className="bars">
        {SPEED.map((s) => (
          <li key={s.name}>
            <span>{s.name}</span>
            <span className="track">
              <i style={{ width: `${(100 * s.value) / 7605}%` }} />
            </span>
            <span className="value">
              {s.value.toLocaleString("en")} <small>± {s.spread}</small>
            </span>
          </li>
        ))}
      </ul>
      <p className="lesson">
        A graphics card 100 times faster would make the whole training only about twice as fast. Half of the time goes to playing the
        rounds, and that runs on the processor.
      </p>

      <h2>It beats a player I can explain</h2>
      <p>
        The ruler is a hand-written player with fixed rules. The dot shows how many points per round the AI does better, and the line
        is the margin of error. Each run was tested on 4,000 deals it had never seen.
      </p>
      <div className="sheet" role="table" aria-label="AI compared with the hand-written player">
        {RUNS.map((r) => (
          <div className="run" role="row" key={r.name}>
            <span role="cell">
              <b>{r.name}</b> {r.change}
            </span>
            <span className="plot" aria-hidden="true">
              <i className="margin" style={{ left: x(r.better - r.margin), width: x(2 * r.margin) }} />
              <i className="dot" style={{ left: x(r.better) }} />
            </span>
            <span className="value" role="cell">
              {r.better.toFixed(1)} <small>± {r.margin}</small>
            </span>
          </div>
        ))}
        <div className="run scale" aria-hidden="true">
          <span>Points better per round</span>
          <span className="plot">
            {[0, 2, 4, 6, 8].map((t) => (
              <i key={t} style={{ left: x(t) }}>
                {t}
              </i>
            ))}
          </span>
          <span />
        </div>
      </div>
      <p className="lesson">
        The lines overlap, so runs 6 to 9 are not proven to be better than each other. More training had stopped helping. That is why
        the next part happened.
      </p>
    </section>
  );
}

function Story() {
  return (
    <section id="story" className="story">
      <h2>My own rule did what three trainings could not</h2>
      <p>
        Runs 7, 8 and 9 brought no proven gain. So I stopped training and watched it play. It threw cards it still needed and kept
        spare ones, like the second of two identical cards.
      </p>
      <p>
        I explained the rule I use at the table: before you throw a card that can still become something, throw one that can’t. On
        8,000 new deals, that saved <strong>1.2 ± 0.8 points a round</strong>. Adding the rule for doubles saved another{" "}
        <strong>1.0 ± 0.5</strong>, with no training at all.
      </p>

      <h3>What went wrong on the way</h3>
      <dl>
        <div>
          <dt>All of the first 200 games got stuck</dt>
          <dd>
            Players put cards down too early and could never open. I decided that opening is one single move, and the dead ends
            disappeared.
          </dd>
        </div>
        <div>
          <dt>It broke its own combinations</dt>
          <dd>
            Early on, 52% of its throws were cards that fit with others in its hand. We gave it the hand as a grid of suits and values,
            so that runs and sets become shapes. Its average fell from about 54 points a round to about 47.
          </dd>
        </div>
        <div>
          <dt>Over 100 tests missed a hole in my rules</dt>
          <dd>
            In my first game against it, an AI threw a card that should have been forbidden. The code was right: I had forgotten to write
            that rule down. Now I play before a long training.
          </dd>
        </div>
        <div>
          <dt>The good-looking curve was luck</dt>
          <dd>
            One model looked 5.4 points better on the deals used to choose it. On new deals it was 1.0 ± 2.4. Since then, I choose on one
            set of deals and judge on another.
          </dd>
        </div>
      </dl>
    </section>
  );
}
