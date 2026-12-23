// The words the page and the Python server use to talk to each other (rami/server.py, rami/table.py).

export type Level = "easy" | "medium" | "hard";
export type CardId = string; // "7H0" = first 7 of hearts, "JK2" = a joker

export interface PlayerView {
  seat: number;
  name: string;
  total: number;
  eliminated: boolean;
  dealer: boolean;
  cards: number;
  opened: boolean;
  hand?: CardId[]; // only in a tester game
  throws?: { card: CardId; p: number | null; rule?: boolean }[]; // its best throws the last time it threw, the thrown card first
}

export interface MeldView {
  id: number;
  owner: number;
  kind: "run" | "set";
  cards: CardId[];
}

/** What I can do now. A text says why something is not allowed, null means it is allowed. */
export interface Allowed {
  draw_stock?: string | null;
  draw_discard?: string | null;
  meld?: boolean;
  opened?: boolean;
  go_out?: boolean; // before opening: my whole hand can leave this turn, with cards added to the table
  discard?: Record<CardId, string | null>;
  add?: Record<CardId, number[]>; // the melds where each card may be added
  joker?: Record<CardId, number[]>; // the melds where it can take a joker's place (before opening: only to finish my hand)
  refused?: Record<CardId, string>; // first round: why a card that fits on the table may not go there now
}

/** One move of an AI: its best options, the chosen one first. Only sent when the round is over. */
export interface Thought {
  seat: number;
  turn: number;
  rule: "finish" | "waited" | "spare" | null; // a fixed rule decided, not the network
  options: ThoughtOption[];
  hand: CardId[]; // what it held when it chose
}

export interface ThoughtOption {
  move: GameEvent["move"];
  cards: CardId[];
  p: number | null; // the probability the network gave to this move
  facts: { meld_points_lost?: number; live_cards?: number; points?: number; cards_left?: number };
}

export interface GameView {
  round: number;
  level: Level;
  tester: boolean; // started with the PIN: the AIs' cards are visible
  phase: "draw" | "play" | "over";
  current: number | null;
  my_turn: boolean;
  hand: CardId[];
  players: PlayerView[];
  stock: number;
  discard_top: CardId | null;
  table: MeldView[];
  needed: number;
  can: Allowed | null;
  result: {
    winner: number | null;
    scores: (number | null)[];
    hands: (CardId[] | null)[];
    cancelled: boolean;
    thoughts: Thought[];
  } | null;
  winners: number[] | null;
}

/** With some plus cards prepared: where my other cards fit, and how the melds look. */
export interface Places {
  add: Record<CardId, number[]>;
  joker: Record<CardId, number[]>;
  melds: Record<number, CardId[]>;
}

export interface GameEvent {
  seat: number;
  move: "DrawStock" | "DrawDiscard" | "Open" | "PutMeld" | "AddToMeld" | "TakeJoker" | "Discard";
  cards: CardId[];
}

export type Action =
  | { type: "draw_stock" }
  | { type: "draw_discard" }
  | { type: "discard"; card: CardId }
  | { type: "open"; melds: CardId[][]; adds: { meld: number; card: CardId }[] }
  | { type: "meld"; cards: CardId[] }
  | { type: "add"; meld: number; card: CardId }
  | { type: "take_joker"; meld: number; card: CardId };

export interface Answer {
  view: GameView;
  events: GameEvent[];
}

export class ServerError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function call<T>(path: string, method: "GET" | "POST", body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(70_000), // the free server needs up to a minute to wake up
    });
  } catch {
    throw new ServerError("The game server is not answering.", 0);
  }
  if (response.ok) return response.json();
  const detail = await response.json().then((d) => d.detail, () => null);
  const text = typeof detail === "string" ? detail : "The game server is not answering.";
  throw new ServerError(text, response.status);
}

/** No answer, or an answer from the host instead of the game (it is restarting): worth another try. */
export const noAnswer = (e: unknown) => e instanceof ServerError && (e.status === 0 || e.status >= 500);

/** Questions that change nothing may be asked again until there is an answer. */
async function steady<T>(question: () => Promise<T>): Promise<T> {
  const end = Date.now() + 60_000;
  for (;;) {
    try {
      return await question();
    } catch (e) {
      if (!noAnswer(e) || Date.now() > end) throw e;
      await new Promise((r) => setTimeout(r, 1500));
    }
  }
}

export const api = {
  create: (level: Level, pin?: string) => steady(() => call<{ id: string; view: GameView }>("/games", "POST", { level, pin })),
  /** Throws "Wrong PIN" if it is wrong. */
  tester: (pin: string) => steady(() => call<{ ok: true }>("/tester", "POST", { pin })),
  look: (id: string) => steady(() => call<Answer>(`/games/${id}`, "GET")),
  act: (id: string, action: Action) => call<Answer>(`/games/${id}/act`, "POST", action),
  check: (id: string, cards: CardId[]) => steady(() => call<{ melds: { cards: CardId[]; value: number }[] }>(`/games/${id}/check`, "POST", cards)),
  places: (id: string, adds: { meld: number; card: CardId }[]) => steady(() => call<Places>(`/games/${id}/places`, "POST", adds)),
  ai: (id: string) => call<Answer>(`/games/${id}/ai`, "POST"),
  next: (id: string) => call<Answer>(`/games/${id}/next`, "POST"),
};
