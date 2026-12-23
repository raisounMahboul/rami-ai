import { useRef, useState, type PointerEvent } from "react";
import type { CardId } from "./api";
import { Card } from "./Card";

const START = 8; // px: from here the card follows the finger
const SHAKE = 20; // px: let go this close to the start, it was a tap, which selects the card
const FAR = 70; // px: further away from every card, letting go changes nothing

interface Props {
  cards: CardId[];
  selected: CardId[];
  fresh: CardId | null;
  onTap: (card: CardId) => void;
  onMove: (card: CardId, to: CardId) => void;
}

/** My cards. Moving a card works the same with a finger, a pen and a mouse, and starts at once.
 *  (The browser's own drag and drop needs a long press on phones.) */
export function Hand({ cards, selected, fresh, onTap, onMove }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const flying = useRef<HTMLDivElement>(null);
  const press = useRef<{ card: CardId; pointer: number; x: number; y: number } | null>(null);
  const moved = useRef(false);
  const done = useRef(false); // this touch did its work, so the browser's click after it must do nothing
  const [held, setHeld] = useState<{ card: CardId; x: number; y: number } | null>(null);
  const [target, setTarget] = useState<CardId | null>(null);

  const nearest = (x: number, y: number): CardId | null => {
    let best: CardId | null = null;
    let distance = FAR;
    for (const el of box.current!.querySelectorAll<HTMLElement>("[data-card]")) {
      const r = el.getBoundingClientRect();
      const d = Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
      if (d < distance) [best, distance] = [el.dataset.card!, d];
    }
    return best;
  };

  const down = (e: PointerEvent) => {
    if (press.current || e.button !== 0) return; // a second finger changes nothing
    moved.current = done.current = false;
    const card = (e.target as Element).closest<HTMLElement>("[data-card]")?.dataset.card;
    if (card) press.current = { card, pointer: e.pointerId, x: e.clientX, y: e.clientY };
  };

  const move = (e: PointerEvent) => {
    const p = press.current;
    if (!p || p.pointer !== e.pointerId) return;
    if (!moved.current) {
      if (Math.hypot(e.clientX - p.x, e.clientY - p.y) < START) return;
      moved.current = true;
      box.current!.setPointerCapture(e.pointerId); // also when the finger leaves the cards
      setHeld({ card: p.card, x: e.clientX, y: e.clientY });
    }
    if (flying.current) flying.current.style.translate = `${e.clientX}px ${e.clientY}px`;
    setTarget(nearest(e.clientX, e.clientY));
  };

  const end = (e: PointerEvent, drop: boolean) => {
    const p = press.current;
    if (!p || p.pointer !== e.pointerId) return;
    const to = drop && moved.current ? nearest(e.clientX, e.clientY) : null;
    press.current = null;
    setHeld(null);
    setTarget(null);
    done.current = true;
    // Taps are handled here too: right after a move, phones sometimes send no click.
    if (drop && Math.hypot(e.clientX - p.x, e.clientY - p.y) < SHAKE) onTap(p.card);
    else if (to && to !== p.card) onMove(p.card, to);
  };

  const place = (card: CardId) => {
    if (!held) return "";
    if (card === held.card) return "away";
    if (card !== target) return "";
    return cards.indexOf(held.card) < cards.indexOf(card) ? "drop-after" : "drop-before";
  };

  return (
    <div
      ref={box}
      className="hand"
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={(e) => end(e, true)}
      onPointerCancel={(e) => end(e, false)}
      onContextMenu={(e) => press.current && e.preventDefault()}
      onClickCapture={(e) => {
        if (done.current && e.detail > 0) e.stopPropagation(); // 0 = the keyboard
        done.current = false;
      }}
    >
      {cards.map((c) => (
        <span key={c} data-card={c} className={place(c)}>
          <Card id={c} selected={selected.includes(c)} isNew={c === fresh} onClick={() => onTap(c)} />
        </span>
      ))}
      {held && (
        <div ref={flying} className="flying" style={{ translate: `${held.x}px ${held.y}px` }} aria-hidden="true">
          <Card id={held.card} />
        </div>
      )}
    </div>
  );
}
