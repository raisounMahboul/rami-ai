import type { CardId, GameEvent } from "./api";

const RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
const SUITS: Record<string, { symbol: string; name: string; order: number }> = {
  S: { symbol: "♠", name: "spades", order: 0 },
  H: { symbol: "♥", name: "hearts", order: 1 },
  C: { symbol: "♣", name: "clubs", order: 2 },
  D: { symbol: "♦", name: "diamonds", order: 3 },
};

export interface CardFace {
  joker: boolean;
  rank: string;
  symbol: string;
  red: boolean;
  name: string; // for screen readers
}

export function face(id: CardId): CardFace {
  if (id.startsWith("JK")) return { joker: true, rank: "", symbol: "", red: false, name: "joker" };
  const rank = id.slice(0, -2);
  const letter = id.at(-2)!;
  const suit = SUITS[letter]!;
  return { joker: false, rank, symbol: suit.symbol, red: letter === "H" || letter === "D", name: `${rank} of ${suit.name}` };
}

export const label = (id: CardId) => {
  const f = face(id);
  return f.joker ? "Joker" : f.rank + f.symbol;
};

const rankOf = (id: CardId) => (id.startsWith("JK") ? 99 : RANKS.indexOf(id.slice(0, -2)));
const suitOf = (id: CardId) => (id.startsWith("JK") ? 99 : SUITS[id.at(-2)!]!.order);

export function sortCards(cards: CardId[], by: "suit" | "rank"): CardId[] {
  const keys = by === "suit" ? [suitOf, rankOf] : [rankOf, suitOf];
  return [...cards].sort((a, b) => keys[0]!(a) - keys[0]!(b) || keys[1]!(a) - keys[1]!(b));
}

/** Keep the order the person gave their cards; new cards go to the right. */
export function keepOrder(order: CardId[], hand: CardId[]): CardId[] {
  const kept = order.filter((c) => hand.includes(c));
  return [...kept, ...hand.filter((c) => !kept.includes(c))];
}

/** Move `card` to the place of `target`. */
export function moveCard(order: CardId[], card: CardId, target: CardId): CardId[] {
  const to = order.indexOf(target);
  if (card === target || to < 0 || !order.includes(card)) return order;
  const rest = order.filter((c) => c !== card);
  rest.splice(to, 0, card);
  return rest;
}

export function describe(event: GameEvent): string {
  const who = event.seat === 0 ? "You" : `AI ${event.seat}`;
  const cards = event.cards.map(label).join(" ");
  switch (event.move) {
    case "DrawStock":
      return `${who} drew from the stock`;
    case "DrawDiscard":
      return `${who} took ${cards} from the pile`;
    case "Open":
      return `${who} opened with ${cards}`;
    case "PutMeld":
      return `${who} put down ${cards}`;
    case "AddToMeld":
      return `${who} added ${cards}`;
    case "TakeJoker":
      return `${who} took a joker with ${cards.split(" ")[0]}`;
    case "Discard":
      return cards ? `${who} threw ${cards}` : `${who} went out!`;
  }
}
