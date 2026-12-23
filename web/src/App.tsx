import { Fragment, useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { api, noAnswer, ServerError, type Action, type Answer, type CardId, type GameView, type Level, type MeldView, type Places } from "./api";
import { Card } from "./Card";
import { Hand } from "./Hand";
import { Chance, Thoughts } from "./Thoughts";
import { describe, keepOrder, label, moveCard, sortCards } from "./cards";
import { storage } from "./storage";

const AI_DELAY = 700; // ms between two AI moves, so you can follow them
const SAVED = "rami-game";
const LEVELS: { level: Level; name: string }[] = [
  { level: "easy", name: "Easy" },
  { level: "medium", name: "Medium" },
  { level: "hard", name: "Hard" },
];

interface Group {
  cards: CardId[];
  value: number;
}

export function App() {
  const [gameId, setGameId] = useState<string | null>(null);
  const [view, setView] = useState<GameView | null>(null);
  const [order, setOrder] = useState<CardId[]>([]); // my hand, in my own order
  const [fresh, setFresh] = useState<CardId | null>(null); // the card I just drew
  const [selected, setSelected] = useState<CardId[]>([]); // in the order I clicked them
  const [groups, setGroups] = useState<Group[]>([]); // melds prepared for my opening
  const [adds, setAdds] = useState<{ meld: number; card: CardId; joker?: boolean }[]>([]); // plus cards for going out
  const [places, setPlaces] = useState<Places | null>(null); // the table with those plus cards on it
  const [log, setLog] = useState<string[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [retry, setRetry] = useState(0);
  const [choosing, setChoosing] = useState(false); // the question which level to play
  const shown = useRef<GameView | null>(null); // the last view from the server
  const testerPin = useRef<string | undefined>(undefined); // only in memory: after a reload it is asked again
  const current = useRef<string | null>(null); // answers for an older game are ignored

  const show = useCallback((next: GameView, events: Answer["events"] = []) => {
    shown.current = next;
    setView((before) => {
      const drew = before && events.some((e) => e.seat === 0 && e.move.startsWith("Draw"));
      setFresh(drew ? (next.hand.find((c) => !before.hand.includes(c)) ?? null) : null);
      return next;
    });
    setOrder((o) => (o.length ? keepOrder(o, next.hand) : sortCards(next.hand, "suit")));
    if (events.length) setLog((l) => [...events.map(describe).reverse(), ...l].slice(0, 60));
    setSelected([]);
    setGroups([]);
    setAdds([]);
    setPlaces(null);
    setProblem(null);
  }, []);

  const newGame = useCallback(async (level: Level, pin?: string) => {
    setChoosing(false);
    testerPin.current = pin;
    try {
      const game = await api.create(level, pin);
      current.current = game.id;
      storage.set(SAVED, game.id);
      setGameId(game.id);
      setOrder([]);
      setLog([]);
      show(game.view);
    } catch (e) {
      setProblem((e as Error).message);
    }
  }, [show]);

  // On the first visit: continue the saved game, or ask which level to play.
  const started = useRef(false);
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const saved = storage.get(SAVED);
    if (!saved) {
      setChoosing(true);
      return;
    }
    api.look(saved).then(
      (answer) => {
        current.current = saved;
        setGameId(saved);
        show(answer.view);
      },
      (e: ServerError) => (e.status === 404 ? setChoosing(true) : setProblem(e.message)),
    );
  }, [show]);

  const send = useCallback(
    async (request: (id: string) => Promise<Answer>) => {
      const id = current.current;
      if (!id) return;
      setBusy(true);
      try {
        for (let tries = 1; ; tries++) {
          try {
            const answer = await request(id);
            if (current.current === id) show(answer.view, answer.events);
            return;
          } catch (e) {
            if (!noAnswer(e) || tries === 4) throw e;
            // Did the move arrive before the connection broke? Then show the game as it is now, else send it again.
            if (current.current === id) setProblem("The connection is weak. Trying again…");
            const now = await api.look(id);
            if (current.current !== id) return;
            if (!sameMoment(shown.current, now.view)) return show(now.view);
          }
        }
      } catch (e) {
        if (current.current !== id) return;
        if ((e as ServerError).status === 404) {
          // The free host fell asleep or restarted, and forgot this game.
          const last = shown.current;
          if (last?.tester && !testerPin.current) {
            setProblem("The game server restarted, so the last game is gone.");
            return setChoosing(true);
          }
          await newGame(last?.level ?? "hard", last?.tester ? testerPin.current : undefined);
          setProblem("The game server restarted, so the last game is gone. Here is a new one.");
          return;
        }
        setProblem((e as Error).message);
        if ((e as ServerError).status !== 400) return;
        // Refused: maybe this page is out of date (the server restarted, or the game is open in another tab).
        const now = await api.look(id).catch(() => null);
        if (now && current.current === id && !sameMoment(shown.current, now.view)) {
          setLog([]);
          show(now.view);
          setProblem("This page was out of date. Here is the game as it is now.");
        }
      } finally {
        setBusy(false);
      }
    },
    [show, newGame],
  );

  // The AIs play one move at a time.
  useEffect(() => {
    if (!view || view.my_turn || view.phase === "over") return;
    const timer = setTimeout(() => send(api.ai), AI_DELAY);
    return () => clearTimeout(timer);
  }, [view, send, retry]);

  if (!view || !gameId) {
    return (
      <main className="loading">
        {!choosing && <p>{problem ?? "Dealing the cards…"}</p>}
        {problem && !choosing && <button onClick={() => location.reload()}>Try again</button>}
        {choosing && <ChooseLevel onChoose={newGame} />}
      </main>
    );
  }

  // Several moves in a row stopped halfway: show the game as it is now.
  const failed = (e: unknown) => {
    setProblem((e as Error).message);
    if (noAnswer(e) || (e as ServerError).status === 404) send(api.look);
  };

  const can = view.can;
  const act = (action: Action) => send((id) => api.act(id, action));
  const prepared = new Set([...groups.flatMap((g) => g.cards), ...adds.map((a) => a.card)]);
  const hand = order.filter((c) => !prepared.has(c));
  const playing = view.my_turn && view.phase === "play" && !busy;
  const drawing = view.my_turn && view.phase === "draw" && !busy;
  const one = selected.length === 1 ? selected[0]! : null;
  const points = groups.reduce((sum, g) => sum + g.value, 0);
  const goingOut = prepared.size > 0 && view.hand.length - prepared.size === 1; // everything but the last card is prepared

  const toggle = (card: CardId) => {
    setSelected((s) => (s.includes(card) ? s.filter((c) => c !== card) : [...s, card]));
    if (view.my_turn) setProblem(null); // the old message was about other cards (in an AI's turn it holds "Try again")
  };

  const makeMeld = async () => {
    setBusy(true);
    try {
      const { melds } = await api.check(gameId, selected); // several melds may be selected at once
      if (can?.opened) {
        for (const meld of melds) {
          const answer = await api.act(gameId, { type: "meld", cards: meld.cards });
          show(answer.view, answer.events);
        }
      } else {
        setGroups((g) => [...g, ...melds]);
        setSelected([]);
        setProblem(null);
      }
    } catch (e) {
      failed(e);
    } finally {
      setBusy(false);
    }
  };

  // Finishing my whole hand before opening: the card takes the joker's place, nobody gets the joker.
  const finishOnJoker = (meld: MeldView, card: CardId | null) =>
    !can?.opened && can?.go_out && card && (places?.joker ?? can.joker)?.[card]?.includes(meld.id)
      ? () => keepOthers(card, prepareAdds([...adds, { meld: meld.id, card, joker: true }]))
      : undefined;

  // With several cards selected, playing one of them keeps the others selected.
  const keepOthers = async (card: CardId, played: Promise<void>) => {
    const others = selected.filter((c) => c !== card);
    await played;
    setSelected(others);
  };

  const touchMeld = (meld: MeldView, card: CardId, onJoker: boolean) => {
    if (onJoker && can?.opened) keepOthers(card, act({ type: "take_joker", meld: meld.id, card }));
    else if (can?.opened) keepOthers(card, act({ type: "add", meld: meld.id, card }));
    else if (points >= view.needed) keepOthers(card, openThenAdd([...adds, { meld: meld.id, card }]));
    else keepOthers(card, prepareAdds([...adds, { meld: meld.id, card }]));
  };

  // Enough points: open, then add the cards one by one (after opening this is always allowed).
  const openThenAdd = async (cards: typeof adds) => {
    setBusy(true);
    try {
      let answer = await api.act(gameId, { type: "open", melds: groups.map((g) => g.cards), adds: [] });
      show(answer.view, answer.events);
      for (const add of cards) {
        answer = await api.act(gameId, { type: add.joker ? "take_joker" : "add", meld: add.meld, card: add.card });
        show(answer.view, answer.events);
      }
    } catch (e) {
      failed(e);
    } finally {
      setBusy(false);
    }
  };

  // Before opening, plus cards only count if I go out: prepare them, the server says where the next ones fit.
  const prepareAdds = async (next: typeof adds) => {
    setBusy(true);
    try {
      const answer = await api.places(gameId, next);
      setAdds(next);
      setPlaces(answer);
      setSelected([]);
      setProblem(null);
    } catch (e) {
      failed(e);
    } finally {
      setBusy(false);
    }
  };

  // Taking one back also takes back the cards prepared after it on the same meld (6 leaves: 7 cannot stay).
  const takeBack = (card: CardId) => {
    const at = adds.findIndex((a) => a.card === card);
    prepareAdds(adds.filter((a, i) => i < at || a.meld !== adds[at]!.meld));
  };

  const nextRound = () =>
    send(async (id) => {
      const answer = await api.next(id);
      setOrder([]); // before the new cards are shown, so they get sorted
      setLog([]);
      return answer;
    });
  const canOpen = !can?.opened && (goingOut || points >= view.needed);
  const mayAdd = can?.opened || points >= view.needed || can?.go_out; // no "Add" button before that
  const throwProblem = !one
    ? null
    : (can?.discard?.[one] ?? (canOpen ? "your melds are ready: click Open first, or click them to take them back" : null));

  return (
    <main className="game">
      <header>
        <h1>Rami Tunisien</h1>
        <span>
          {view.tester && "Tester · "}
          {LEVELS.find((l) => l.level === view.level)?.name} · Round {view.round} · out at 701 points
        </span>
        <button className="quiet" onClick={() => setChoosing(true)}>
          New game
        </button>
      </header>

      <section className="players" aria-label="Players">
        {view.players.map((p) => (
          <div key={p.seat} className={`player ${view.current === p.seat ? "turn" : ""} ${p.eliminated ? "out" : ""}`}>
            <strong>{p.name}</strong>
            <span className="total">{p.total} pts</span>
            <span className="facts">
              {p.eliminated ? "eliminated" : `${p.cards} ${p.cards === 1 ? "card" : "cards"} · ${p.opened ? "opened" : "not opened"}${p.dealer ? " · dealer" : ""}`}
            </span>
            {p.hand && (
              <div className="peek">
                <span className="row" aria-label={`${p.name}'s cards`}>
                  {sortCards(p.hand, "suit").map((c) => (
                    <Card key={c} id={c} small />
                  ))}
                </span>
                {p.throws!.length > 0 && <span className="facts">Last throw: its top choices</span>}
                {p.throws!.map((t, i) => (
                  <span key={t.card} className={i === 0 ? "throw chosen" : "throw"}>
                    <Card id={t.card} small />
                    <Chance p={t.p} />
                  </span>
                ))}
                {p.throws![0]?.rule && <span className="facts">Your rule chose the first card, not the AI.</span>}
              </div>
            )}
          </div>
        ))}
      </section>

      <section className="felt">
        <div className="piles">
          <button className="pile" disabled={!drawing || !!can?.draw_stock} onClick={() => act({ type: "draw_stock" })}>
            <span className="card back" />
            Stock ({view.stock})
          </button>
          <button
            className="pile"
            disabled={!drawing || !!can?.draw_discard}
            title={(drawing && can?.draw_discard) || undefined}
            onClick={() => act({ type: "draw_discard" })}
          >
            {view.discard_top ? <Card id={view.discard_top} /> : <span className="card empty" />}
            Pile
          </button>
        </div>
        <div className="melds" aria-label="Melds on the table">
          {view.table.length === 0 && <p className="hint">No melds yet. {view.needed} points are needed to open.</p>}
          {view.table.map((m) => (
            <div key={m.id} className="meld">
              <div className="row">
                {(places?.melds[m.id] ?? m.cards).map((c) => prepared.has(c) ? (
                  <Card key={c} id={c} small selected title="Take back" onClick={() => takeBack(c)} />
                ) : (
                  <Card
                    key={c}
                    id={c}
                    small
                    title={c.startsWith("JK") && can?.opened && one ? `Take the joker with ${label(one)}` : undefined}
                    onClick={
                      c.startsWith("JK") && can?.opened && one && !one.startsWith("JK") && playing
                        ? () => touchMeld(m, one, true)
                        : c.startsWith("JK") && playing
                          ? finishOnJoker(m, one)
                          : undefined
                    }
                  />
                ))}
                {adds
                  .filter((a) => a.meld === m.id && !places?.melds[m.id]) // complete: the meld will leave the table
                  .map((a) => (
                    <Card key={a.card} id={a.card} small selected title="Take back" onClick={() => takeBack(a.card)} />
                  ))}
              </div>
              <span className="owner">{view.players[m.owner]!.name}</span>
              {playing && can?.meld && selected.map((c) => (
                <Fragment key={c}>
                  {mayAdd && (places?.add ?? can.add)?.[c]?.includes(m.id) && (
                    <button className="add" onClick={() => touchMeld(m, c, false)}>
                      Add {label(c)}
                    </button>
                  )}
                  {can.opened && can.joker?.[c]?.includes(m.id) && (
                    <button className="add" onClick={() => touchMeld(m, c, true)}>
                      Swap {label(c)} for the joker
                    </button>
                  )}
                  {finishOnJoker(m, c) && (
                    <button className="add" onClick={finishOnJoker(m, c)}>
                      {label(c)} in the joker's place
                    </button>
                  )}
                </Fragment>
              ))}
            </div>
          ))}
        </div>
        <ol className="log" aria-label="Last moves" aria-live="polite">
          {log.slice(0, 8).map((line, i) => (
            <li key={log.length - i}>{line}</li>
          ))}
        </ol>
      </section>

      <section className="mine" aria-label="Your cards">
        <p className={problem ? "message problem" : "message"} role="status">
          {problem ?? advice(view, busy)}
          {problem && !view.my_turn && view.phase !== "over" && (
            <button className="quiet" onClick={() => setRetry((r) => r + 1)}>
              Try again
            </button>
          )}
        </p>

        {(groups.length > 0 || adds.length > 0) && (
          <div className="opening">
            {groups.map((g, i) => (
              <button key={g.cards.join()} className="group" title="Take back" onClick={() => { setGroups((all) => all.filter((_, j) => j !== i)); setProblem(null); }}>
                {g.cards.map((c) => (
                  <Card key={c} id={c} small />
                ))}
                <span>{g.value}</span>
              </button>
            ))}
            <button
              className="main"
              disabled={!playing || !canOpen}
              onClick={() => (goingOut ? act({ type: "open", melds: groups.map((g) => g.cards), adds }) : openThenAdd(adds))}
            >
              {goingOut ? "Go out" : `Open: ${points} of ${view.needed}`}
            </button>
            {adds.length > 0 && !canOpen && (
              <span className="why">
                Before opening, adding cards only counts if you finish your whole hand this turn: {view.hand.length - prepared.size - 1} more to place.
              </span>
            )}
          </div>
        )}

        <Hand cards={hand} selected={selected} fresh={fresh} onTap={toggle} onMove={(card, to) => setOrder((o) => moveCard(o, card, to))} />

        <div className="actions">
          <button disabled={!playing || !can?.meld || selected.length < 3} onClick={makeMeld}>
            {can?.opened ? "Put down melds" : "Prepare melds"}
          </button>
          <button
            className="main"
            disabled={!playing || !one || !!throwProblem}
            onClick={() => one && act({ type: "discard", card: one })}
          >
            {one ? `Throw ${label(one)}` : "Throw a card"}
          </button>
          {throwProblem && playing && <span className="why">{throwProblem}</span>}
          {one && playing && can?.refused?.[one] && <span className="why">On the table: {can.refused[one]}</span>}
          <span className="sort">
            Sort by
            <button className="quiet" onClick={() => setOrder((o) => sortCards(o, "suit"))}>
              suit
            </button>
            <button className="quiet" onClick={() => setOrder((o) => sortCards(o, "rank"))}>
              number
            </button>
          </span>
        </div>
      </section>

      {view.result && !choosing && <RoundEnd view={view} busy={busy} onNext={nextRound} onNew={() => setChoosing(true)} />}
      {choosing && <ChooseLevel now={view.level} onChoose={newGame} onClose={() => setChoosing(false)} />}
    </main>
  );
}

interface ChooseLevelProps {
  now?: Level;
  onChoose: (level: Level, pin?: string) => void;
  onClose?: () => void;
}

/** A new game: how strong should the AIs be? Without `onClose` there is no game to go back to.
 *  "Tester" asks for the PIN first; the server checks it, here and again when the game starts. */
function ChooseLevel({ now, onChoose, onClose }: ChooseLevelProps) {
  const [asking, setAsking] = useState(false); // the PIN
  const [typed, setTyped] = useState("");
  const [pin, setPin] = useState<string | undefined>(undefined); // the right one
  const [wrong, setWrong] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const enter = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setWrong(null);
    try {
      await api.tester(typed);
      setPin(typed);
      setAsking(false);
    } catch (problem) {
      setWrong((problem as Error).message);
      setTyped("");
    } finally {
      setBusy(false);
    }
  };

  if (asking) {
    return (
      <div className="overlay">
        <form className="panel levels" role="dialog" aria-modal="true" aria-labelledby="level-title" onSubmit={enter}>
          <h2 id="level-title">Tester</h2>
          <input
            type="password"
            inputMode="numeric"
            autoComplete="off"
            placeholder="PIN"
            aria-label="PIN"
            maxLength={20}
            autoFocus
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
          />
          {wrong && <p role="alert">{wrong}</p>}
          <button className="main" disabled={busy || !typed}>
            Enter
          </button>
          <button type="button" className="quiet" onClick={() => setAsking(false)}>
            Back
          </button>
        </form>
      </div>
    );
  }
  return (
    <div className="overlay" onKeyDown={(e) => e.key === "Escape" && onClose?.()}>
      <div className="choice" role="dialog" aria-modal="true" aria-labelledby="level-title">
        <div className="panel levels">
          <h2 id="level-title">{pin ? "Tester game" : "New game"}</h2>
          {LEVELS.map((l) => (
            <button key={l.level} className="level" autoFocus={l.level === (now ?? "easy")} onClick={() => onChoose(l.level, pin)}>
              {l.name}
            </button>
          ))}
          {onClose && (
            <button className="quiet" onClick={onClose}>
              Back to my game
            </button>
          )}
        </div>
        {!pin && (
          <button className="quiet tester" onClick={() => setAsking(true)}>
            Tester
          </button>
        )}
      </div>
    </div>
  );
}

/** Do both views show the same moment of the game? */
function sameMoment(a: GameView | null, b: GameView): boolean {
  const key = (v: GameView) => [v.round, v.phase, v.current, v.stock, v.discard_top, [...v.hand].sort()].join();
  return a !== null && key(a) === key(b);
}

function advice(view: GameView, busy: boolean): string {
  if (view.phase === "over") return "The round is over.";
  if (!view.my_turn) return `${view.players[view.current!]!.name} is playing…`;
  if (busy) return "…";
  if (view.phase === "draw") {
    return view.can?.draw_discard ? "Your turn: take a card from the stock." : "Your turn: take a card from the stock or the pile.";
  }
  if (!view.can?.meld) return "You are the dealer: throw one card to start.";
  if (view.can.opened) return "Put down melds, add cards to the table, or throw a card to end your turn.";
  if (Object.values(view.can.discard ?? {}).some((why) => why?.startsWith("you took the discard card"))) {
    return `You took a card from the pile, so you must open this turn: prepare melds worth ${view.needed} points.`;
  }
  return `Throw a card, or prepare melds worth ${view.needed} points to open.`;
}

function RoundEnd({ view, busy, onNext, onNew }: { view: GameView; busy: boolean; onNext: () => void; onNew: () => void }) {
  const result = view.result!;
  const over = view.winners !== null;
  const [thinking, setThinking] = useState(false);
  const title = over
    ? view.winners!.includes(0)
      ? "You won the game!"
      : "Game over: you are out"
    : result.cancelled
      ? "Round cancelled: nobody could move"
      : `${view.players[result.winner!]!.name} won the round`;
  return (
    <div className="overlay">
      <div className="panel" role="dialog" aria-modal="true" aria-labelledby="end-title">
        <h2 id="end-title">{title}</h2>
        <table>
          <thead>
            <tr>
              <th>Player</th>
              <th>Round</th>
              <th>Total</th>
              <th>Cards left</th>
            </tr>
          </thead>
          <tbody>
            {view.players.map((p) => (
              <tr key={p.seat}>
                <th scope="row">{p.name}</th>
                <td>{result.scores[p.seat] ?? "–"}</td>
                <td>{p.total}</td>
                <td className="left">
                  {sortCards(result.hands[p.seat] ?? [], "suit").map((c) => (
                    <Card key={c} id={c} small />
                  ))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="actions">
          <button className="main" autoFocus disabled={busy} onClick={over ? onNew : onNext}>
            {over ? "New game" : "Next round"}
          </button>
          {result.thoughts.length > 0 && (
            <button aria-expanded={thinking} onClick={() => setThinking((t) => !t)}>
              {thinking ? "Hide the AIs' thinking" : "What were the AIs thinking?"}
            </button>
          )}
        </div>
        {thinking && <Thoughts thoughts={result.thoughts} players={view.players} />}
      </div>
    </div>
  );
}
