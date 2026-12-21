import type { DragEvent } from "react";
import type { CardId } from "./api";
import { face } from "./cards";

interface Props {
  id: CardId;
  small?: boolean;
  selected?: boolean;
  isNew?: boolean;
  title?: string;
  onClick?: () => void;
  onDropCard?: (moved: CardId) => void; // makes the card movable
}

export function Card({ id, small, selected, isNew, title, onClick, onDropCard }: Props) {
  const f = face(id);
  const className = ["card", small && "small", f.red && "red", f.joker && "joker", selected && "selected", isNew && "new"]
    .filter(Boolean)
    .join(" ");
  const content = f.joker ? (
    <span className="joker-face">
      <b>★</b>
      Joker
    </span>
  ) : (
    <>
      <span className="corner">
        {f.rank}
        <i>{f.symbol}</i>
      </span>
      {!small && <span className="pip">{f.symbol}</span>}
    </>
  );
  if (!onClick) {
    return (
      <span className={className} role="img" aria-label={f.name} title={title}>
        {content}
      </span>
    );
  }
  const drag = onDropCard && {
    draggable: true,
    onDragStart: (e: DragEvent) => e.dataTransfer.setData("text/plain", id),
    onDragOver: (e: DragEvent) => e.preventDefault(),
    onDrop: (e: DragEvent) => {
      e.preventDefault();
      onDropCard(e.dataTransfer.getData("text/plain"));
    },
  };
  return (
    <button type="button" className={className} aria-label={f.name} aria-pressed={selected} title={title} onClick={onClick} {...drag}>
      {content}
    </button>
  );
}
