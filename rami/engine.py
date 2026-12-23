"""Game state and legal moves for one round of Rami. Rules: RULES.md. Design: DECISIONS.md.

A turn is split into small steps (DECISIONS.md: "How a turn is split into actions" = B):
    DRAW  ->  before opening: at most one Open (all opening melds at once)
              after opening:  any number of PutMeld / AddToMeld / TakeJoker
          ->  Discard (ends the turn)

GameState holds everything, including hidden cards. Agents must only ever get
`state.observe(player)` (DECISIONS.md: "Hiding opponents' hands" = A).
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import dataclass

from .cards import JOKER, SUITS, Card, hand_value, make_deck
from .meldgen import MeldSearch, all_melds, kind
from .melds import OPENING_MINIMUM, check_meld, check_run, check_set

DEALER_CARDS = 15
PLAYER_CARDS = 14
MAX_JOKERS_PER_MELD = 4

# Phases of a turn
DRAW = "draw"      # the player must draw
PLAY = "play"      # meld / add / take a joker, then discard
OVER = "over"      # the round has ended

JOKER_RULE = "joker rule: this card could replace a joker on the table"
FINISH_RULE = "you can't finish in the first round. Wait for your next turn."
STUCK_RULE = "you would be stuck"
JOKER_SPOT = "joker"   # in Open.adds, instead of at_start: the card takes the place of a joker of that meld


# ---------- moves ----------

@dataclass(frozen=True)
class DrawStock:
    """Take the top card of the face-down stock."""


@dataclass(frozen=True)
class DrawDiscard:
    """Take the top card of the discard pile."""


@dataclass(frozen=True)
class Open:
    """Open: put down all the opening melds at once (DECISIONS.md: "Stopping dead ends" = B).

    Worth at least 71 (or the latest opening + 1), or melds the whole hand but one card (going out).
    Going out may also use plus cards (RULES.md section 11): `adds` are cards added to melds already
    on the table, as (meld_id, card, at_start), applied in order after the melds. Only when going out.
    With JOKER_SPOT as at_start, the card takes a joker's place; that joker is out of the round (nobody gets it).
    """
    melds: tuple        # tuple of melds, each a tuple of Cards in table order
    adds: tuple = ()    # ((meld_id, card, at_start), ...)


@dataclass(frozen=True)
class PutMeld:
    """After opening: put a new meld on the table. Cards in table order (see DECISIONS.md)."""
    cards: tuple


@dataclass(frozen=True)
class AddToMeld:
    """Add one card to a meld on the table: at the start or the end of a run, at the end of a set."""
    meld_id: int
    card: Card
    at_start: bool = False


@dataclass(frozen=True)
class TakeJoker:
    """Replace the joker at `index` of a table meld with `card` from the hand; the joker goes to the hand."""
    meld_id: int
    index: int
    card: Card


@dataclass(frozen=True)
class Discard:
    """Discard one card. Ends the turn; discarding the last card ends the round."""
    card: Card


class IllegalMove(Exception):
    pass


@dataclass
class TableMeld:
    id: int
    owner: int
    kind: str           # "run" or "set"
    cards: list


@dataclass(frozen=True)
class Observation:
    """What one player is allowed to see. Never contains other players' cards or the stock order."""
    player: int
    hand: tuple
    hand_sizes: tuple
    discard_top: Card | None
    discard_size: int
    stock_size: int
    table: tuple            # (meld_id, owner, kind, cards) for every meld on the table
    opened: tuple
    latest_opening: int | None
    current_player: int
    phase: str
    first_lap: bool
    history: tuple = ()     # public moves so far: (player, MOVE_TYPES index, visible cards); stock draws hide the card
    discard_pile: tuple = ()  # every card in the discard pile (all were seen face up when they went there)


MOVE_TYPES = (DrawStock, DrawDiscard, Open, PutMeld, AddToMeld, TakeJoker, Discard)


# ---------- the game ----------

class GameState:
    def __init__(self, num_players: int = 4, seed: int | None = None, dealer: int = 0):
        if not 2 <= num_players <= 4:
            raise ValueError("Rami is played by 2 to 4 players")
        self.num_players = num_players
        self.rng = random.Random(seed)

        deck = make_deck()
        self.rng.shuffle(deck)
        self.hands: list[list[Card]] = []
        for p in range(num_players):
            n = DEALER_CARDS if p == dealer else PLAYER_CARDS
            self.hands.append([deck.pop() for _ in range(n)])
        self.stock: list[Card] = deck            # top of the stock = last element
        self.discard_pile: list[Card] = []       # top of the pile = last element
        self.table: list[TableMeld] = []
        self._next_meld_id = 0

        self.opened = [False] * num_players
        self.latest_opening: int | None = None
        self.dealer = dealer
        self.current = dealer
        self.turn_number = 0                     # counts turns since the deal; first lap = 0 .. players-1
        self.winner: int | None = None
        self._lets_open_cache = (None, False)
        self._addable_cache = (None, {})
        self._plus_cache = (None, {})
        self._no_move_cache = (None, False)
        self._table_version = 0                  # goes up whenever the table changes (cache key)
        self.history: list[tuple] = []           # public record of every move (see Observation.history)

        # The dealer's first turn: discard only, no draw, no melds.
        self.phase = PLAY
        self.discard_only = True
        self._reset_turn_memory()

    # ----- public API -----

    def legal_moves(self) -> list:
        """Every legal move right now (DECISIONS.md: every valid meld is listed).

        Before opening: every Open (every combination of melds that opens or goes out).
        After opening: every PutMeld, AddToMeld and TakeJoker.
        The two physical copies of a card (the two 7♥) give the same move, so each is listed once.
        """
        if self.phase == OVER:
            return []
        if self.phase == DRAW:
            return [m for m in (DrawStock(), DrawDiscard()) if self.is_legal(m)]

        hand = self.hands[self.current]
        distinct = list({kind(c): c for c in hand}.values())
        moves = []
        if not self.discard_only and not self.opened[self.current]:
            search = _meld_search(hand)
            moves += [Open(o) for o in self._openings(search)]
            moves += self._going_out_with_plus(hand, search)
        elif not self.discard_only:
            moves += [PutMeld(m) for m in all_melds(hand) if self.is_legal(PutMeld(m))]
            for meld in self.table:
                for card in distinct:
                    for at_start in ((True, False) if meld.kind == "run" else (False,)):
                        move = AddToMeld(meld.id, card, at_start)
                        if self.is_legal(move):
                            moves.append(move)
                    for index, on_table in enumerate(meld.cards):
                        if on_table.is_joker:
                            move = TakeJoker(meld.id, index, card)
                            if self.is_legal(move):
                                moves.append(move)
        moves += [Discard(c) for c in distinct if self.is_legal(Discard(c))]
        return moves

    def is_legal(self, move) -> bool:
        return self.why_illegal(move) is None

    def why_illegal(self, move) -> str | None:
        """None if the move is legal, otherwise a short reason (useful in tests and in the web app)."""
        if self.phase == OVER:
            return "the round is over"
        if isinstance(move, (DrawStock, DrawDiscard)):
            return self._why_illegal_draw(move)
        if self.phase != PLAY:
            return "you must draw first"
        if isinstance(move, Discard):
            return self._why_illegal_discard(move.card)
        if self.discard_only:
            return "the dealer's first turn is discard only"
        if isinstance(move, Open):
            return self._why_illegal_open(move)
        if isinstance(move, (PutMeld, AddToMeld, TakeJoker)) and not self.opened[self.current]:
            return "before opening, put all your opening melds down together (Open)"
        if isinstance(move, PutMeld):
            return self._why_illegal_put(move)
        if isinstance(move, AddToMeld):
            return self._why_illegal_add(move)
        if isinstance(move, TakeJoker):
            return self._why_illegal_take_joker(move)
        return f"unknown move {move!r}"

    def apply(self, move) -> None:
        problem = self.why_illegal(move)
        if problem:
            raise IllegalMove(f"{move}: {problem}")
        self.history.append((self.current, MOVE_TYPES.index(type(move)), _visible_cards(move, self)))
        self._carry_out(move)

    def _carry_out(self, move) -> None:
        hand = self.hands[self.current]
        if isinstance(move, DrawStock):
            if not self.stock:
                self._reshuffle()
            hand.append(self.stock.pop())
            self.phase = PLAY
        elif isinstance(move, DrawDiscard):
            hand.append(self.discard_pile.pop())
            self.took_discard = True
            self.phase = PLAY
        elif isinstance(move, Open):
            total = sum(self._put_down(list(cards)) for cards in move.melds)
            for meld_id, card, at_start in move.adds:        # plus cards (only when going out)
                meld = self._meld(meld_id)
                hand.remove(card)
                if at_start == JOKER_SPOT:
                    index = _joker_index(meld, card)
                    self.discard_pile.insert(0, meld.cards[index])       # out of the round, under the pile
                    meld.cards[index] = card
                else:
                    meld.cards = _extend(meld, card, at_start)
                self._retire_if_complete(meld)
            self.opened[self.current] = True
            if total >= self._needed():          # going out below 71 does not set a new opening value
                self.latest_opening = total
        elif isinstance(move, PutMeld):
            self._put_down(list(move.cards))
        elif isinstance(move, AddToMeld):
            meld = self._meld(move.meld_id)
            hand.remove(move.card)
            meld.cards = _extend(meld, move.card, move.at_start)
            self._retire_if_complete(meld)
        elif isinstance(move, TakeJoker):
            meld = self._meld(move.meld_id)
            joker = meld.cards[move.index]
            hand.remove(move.card)
            meld.cards[move.index] = move.card
            hand.append(joker)
            self._retire_if_complete(meld)
        elif isinstance(move, Discard):
            self._discard(move.card)
        if isinstance(move, (Open, PutMeld, AddToMeld, TakeJoker)):
            self._table_version += 1

    def _table_key(self) -> tuple:
        """Identifies the table for caches: changes whenever a move changes it. len(table) also
        catches tests that append melds directly."""
        return (self._table_version, len(self.table))

    def observe(self, player: int) -> Observation:
        return Observation(
            player=player,
            hand=tuple(self.hands[player]),
            hand_sizes=tuple(len(h) for h in self.hands),
            discard_top=self.discard_pile[-1] if self.discard_pile else None,
            discard_size=len(self.discard_pile),
            stock_size=len(self.stock),
            table=tuple((m.id, m.owner, m.kind, tuple(m.cards)) for m in self.table),
            opened=tuple(self.opened),
            latest_opening=self.latest_opening,
            current_player=self.current,
            phase=self.phase,
            first_lap=self._first_lap(),
            history=tuple(self.history),
            discard_pile=tuple(self.discard_pile),
        )

    def round_scores(self) -> list[int]:
        """Points each player gets for this round (RULES.md section 9). Lower is better.

        Winner: -10. Never opened: +100. Others: the value of the cards left in hand.
        """
        if self.phase != OVER:
            raise ValueError("the round is not over yet")
        scores = []
        for p, hand in enumerate(self.hands):
            if p == self.winner:
                scores.append(-10)
            elif not self.opened[p]:
                scores.append(100)
            else:
                scores.append(sum(hand_value(c) for c in hand))
        return scores

    def card_count(self) -> int:
        """Cards in hands + stock + discard pile + table. Must always be 108."""
        return (sum(len(h) for h in self.hands) + len(self.stock) + len(self.discard_pile)
                + sum(len(m.cards) for m in self.table))

    # ----- rule checks -----

    def _why_illegal_draw(self, move) -> str | None:
        if self.phase != DRAW:
            return "you can only draw at the start of your turn"
        if isinstance(move, DrawStock):
            if not self.stock and len(self.discard_pile) <= 1:
                return "the stock is empty and there is nothing to reshuffle"
            return None
        if not self.discard_pile:
            return "the discard pile is empty"
        if not self.opened[self.current] and not self._discard_lets_open():
            return "before opening, you may take the discard card only if it lets you open or go out"
        return None

    def _discard_lets_open(self) -> bool:
        """Could the player open (or go out) this turn with their hand + the top discard card?

        The card does not have to be part of the opening (RULES.md section 3).
        """
        key = (self.turn_number, len(self.discard_pile))
        if self._lets_open_cache[0] != key:
            cards = self.hands[self.current] + [self.discard_pile[-1]]
            search = _meld_search(cards)
            # The same searches that list the Open moves, so a legal draw always leads to an Open.
            # (Same hand order as after DrawDiscard, so legal_moves reuses both answers from the caches.)
            after = self
            if self._first_lap():                    # look at the openings as they will be with the card in hand
                after = self._copy()
                after._carry_out(DrawDiscard())
            answer = (next(after._openings(search), None) is not None
                      or bool(self._going_out_with_plus(cards, search)))
            self._lets_open_cache = (key, answer)
        return self._lets_open_cache[1]

    def _why_illegal_discard(self, card: Card) -> str | None:
        problem = self._why_bad_discard(card)
        if problem == JOKER_RULE and self._no_other_move():
            return None                                      # never leave a player without any move
        return problem

    def _no_other_move(self) -> bool:
        """Would the joker rule leave the current player with nothing to do? (very rare)"""
        hand = self.hands[self.current]
        key = (tuple(hand), self._table_key(), self.turn_number)
        if self._no_move_cache[0] != key:
            self._no_move_cache = (key, self._search_no_other_move(hand))
        return self._no_move_cache[1]

    def _search_no_other_move(self, hand: list[Card]) -> bool:
        if any(self._why_bad_discard(c) is None for c in hand):
            return False
        if not self.opened[self.current]:
            search = _meld_search(hand)
            return (next(self._openings(search), None) is None
                    and not self._going_out_with_plus(hand, search))
        moves = [PutMeld(m) for m in all_melds(hand)]
        moves += [AddToMeld(m.id, c, s) for m in self.table for c in hand for s in (True, False)]
        moves += [TakeJoker(m.id, i, c) for m in self.table for i, j in enumerate(m.cards) if j.is_joker for c in hand]
        return not any(self.is_legal(m) for m in moves)

    def _why_bad_discard(self, card: Card) -> str | None:
        hand = self.hands[self.current]
        if card not in hand:
            return "that card is not in your hand"
        if len(hand) == 1:                       # going out: any last card, even a joker (RULES.md section 3)
            if self._first_lap():
                return FINISH_RULE
            return None   # going out with the whole hand needs no 71 (RULES.md section 11)
        if card.is_joker:
            return "jokers can never be discarded (except as your last card)"
        if self.took_discard and not self.opened[self.current]:
            return "you took the discard card before opening, so you must open this turn"
        if self._addable(card) and not self._extra_copy(card):
            return "plus rule: this card could be added to a meld on the table"
        if any(kind(card) in _joker_places(m) for m in self.table) and not self._extra_copy(card):
            return JOKER_RULE
        return None

    def _extra_copy(self, card: Card) -> bool:
        """Doubles rule (RULES.md section 3): holding both copies of a card when the table has a place
        for only one of them (to add it, or to replace a joker), the extra copy may be discarded."""
        copies = sum(kind(c) == kind(card) for c in self.hands[self.current])
        if copies < 2:
            return False
        k = kind(card)
        spots = 0
        for meld in self.table:
            start, end = _accepts(meld)
            adds, joker = (k in start) + (k in end), k in _joker_places(meld)
            # A set takes each suit once: adding the card and replacing a joker with it is the same place.
            spots += max(adds, joker) if meld.kind == "set" else adds + joker
        return copies > spots

    def _why_illegal_open(self, move: Open) -> str | None:
        if self.opened[self.current]:
            return "you have already opened"
        if not move.melds and not move.adds:
            return "an opening needs at least one meld"
        all_cards = [c for cards in move.melds for c in cards] + [card for _, card, _ in move.adds]
        if not _in_hand(all_cards, self.hands[self.current]):
            return "those cards are not all in your hand (or a card is used twice)"
        if move.adds:
            if len(self.hands[self.current]) - len(all_cards) == 1 and self._first_lap():
                return FINISH_RULE
            if len(self.hands[self.current]) - len(all_cards) != 1:
                return "before opening, plus cards may only be used to go out with the whole hand"
            if self._simulate_adds(move.adds) is None:
                return "a plus card does not fit where it is added"
        values = []
        for cards in move.melds:
            meld = check_meld(list(cards))
            if meld is None:
                return f"not a valid run or set: {' '.join(map(str, cards))}"
            values.append(meld.value)
        rest = list(self.hands[self.current])
        for c in all_cards:
            rest.remove(c)
        problem = self._why_bad_hand_after(rest)
        if problem:
            return problem
        going_out = len(rest) == 1
        if sum(values) < self._needed() and not going_out:
            return f"your melds are worth {sum(values)}, you need {self._needed()} to open (or meld all but one card)"
        return self._why_trapped(move)

    def _why_illegal_put(self, move: PutMeld) -> str | None:
        cards = list(move.cards)
        if not _in_hand(cards, self.hands[self.current]):
            return "those cards are not all in your hand"
        if check_meld(cards) is None:
            return "not a valid run or set"
        if sum(c.is_joker for c in cards) > MAX_JOKERS_PER_MELD:
            return "too many jokers"
        return (self._why_bad_hand_after([c for c in self.hands[self.current] if c not in cards])
                or self._why_trapped(move))

    def _why_illegal_add(self, move: AddToMeld) -> str | None:
        meld = self._meld(move.meld_id)
        if meld is None:
            return "no such meld"
        if move.card not in self.hands[self.current]:
            return "that card is not in your hand"
        if _extend(meld, move.card, move.at_start) is None:
            return "that card does not fit there"
        rest = list(self.hands[self.current])
        rest.remove(move.card)
        return self._why_bad_hand_after(rest) or self._why_trapped(move)

    def _why_illegal_take_joker(self, move: TakeJoker) -> str | None:
        meld = self._meld(move.meld_id)
        if meld is None:
            return "no such meld"
        if not 0 <= move.index < len(meld.cards) or not meld.cards[move.index].is_joker:
            return "there is no joker at that position"
        if move.card.is_joker or move.card not in self.hands[self.current]:
            return "you must replace the joker with a real card from your hand"
        new_cards = list(meld.cards)
        new_cards[move.index] = move.card
        if _check_kind(meld.kind, new_cards) is None:
            return "that card is not the one the joker stands for"
        rest = list(self.hands[self.current])
        rest.remove(move.card)
        return self._why_bad_hand_after(rest + [meld.cards[move.index]]) or self._why_trapped(move)

    def _why_bad_hand_after(self, rest: list[Card]) -> str | None:
        """After melding you must still be able to discard: keep one last card (any card, you go out with it)
        or a non-joker card. On the first lap keep 2 cards (you may not go out yet)."""
        if self._first_lap() and len(rest) < 2:
            return FINISH_RULE
        if len(rest) != 1 and not any(not c.is_joker for c in rest):
            return "you must keep a card you can discard"
        return None

    # First round only (RULES.md section 11): nobody may finish yet, so a player could be left with cards that may not
    # be thrown (7♣ and a joker, with 4♣ 5♣ Joker on the table). A move that does this is refused.

    def _why_trapped(self, move) -> str | None:
        """First round: would this (otherwise legal) move leave only cards that may not be thrown (plus cards, cards
        with a joker's place, jokers), with no other way on? Tried on a copy."""
        if not self._first_lap():
            return None
        after = self._copy()
        after._carry_out(move)
        hand = after.hands[after.current]
        if (any(after._why_bad_discard(c) is None for c in hand)
                or any(not isinstance(m, Discard) for m in after.legal_moves())):
            return None
        cards = [c for c in hand if not c.is_joker]
        reasons = [f"{c} is a plus card" if after._addable(c) else f"{c} has a joker's place" for c in cards]
        why = f"{' and '.join(reasons)}, so you can't throw {'it' if len(cards) == 1 else 'them'}"
        joker = ", and a joker can't be thrown" if len(cards) < len(hand) else ""
        again = "Take cards back and try another way." if isinstance(move, Open) else "Try another way."
        return f"{STUCK_RULE}: {why}{joker}. {again}"

    def _openings(self, search: MeldSearch):
        """The openings the player may choose from (in the first round without those that trap them)."""
        first_lap = self._first_lap()
        for opening in search.openings(self._needed(), first_lap):
            if not first_lap or self._why_trapped(Open(opening)) is None:
                yield opening

    def _copy(self) -> "GameState":
        """A copy to try a move on: this game does not change."""
        other = copy.copy(self)
        other.hands = [list(h) for h in self.hands]
        other.table = [TableMeld(m.id, m.owner, m.kind, list(m.cards)) for m in self.table]
        other.discard_pile = list(self.discard_pile)
        other.opened = list(self.opened)
        other._lets_open_cache, other._no_move_cache = (None, False), (None, False)
        other._addable_cache, other._plus_cache = (None, {}), (None, {})
        return other

    # ----- helpers -----

    def _needed(self) -> int:
        return OPENING_MINIMUM if self.latest_opening is None else self.latest_opening + 1

    def _put_down(self, cards: list[Card]) -> int:
        """Move a (checked) meld from the hand to the table. Returns its value."""
        hand = self.hands[self.current]
        for c in cards:
            hand.remove(c)
        meld = check_meld(cards)
        table_meld = TableMeld(self._next_meld_id, self.current, meld.kind, cards)
        self._next_meld_id += 1
        self.table.append(table_meld)
        self._retire_if_complete(table_meld)
        return meld.value

    def _first_lap(self) -> bool:
        return self.turn_number < self.num_players

    def _addable(self, card: Card) -> bool:
        """Could `card` be added to a meld on the table? (the plus rule)

        Cached per table: the table changes rarely, but this is asked for every possible discard.
        The two copies of a card give the same answer, so the cache is per kind (rank, suit).
        """
        table_key = self._table_key()
        if self._addable_cache[0] != table_key:
            self._addable_cache = (table_key, {})
        answers = self._addable_cache[1]
        k = kind(card)
        if k not in answers:
            answers[k] = any(k in start or k in end for start, end in map(_accepts, self.table))
        return answers[k]

    def _has_place(self, card: Card) -> bool:
        """Can `card` leave the hand when going out: added to a meld, or in a joker's place?"""
        return self._addable(card) or any(kind(card) in _joker_places(m) for m in self.table)

    def _simulate_adds(self, adds, table=None):
        """Apply plus cards to copies of the table melds, in order. None if one does not fit.
        A meld that cannot grow any more leaves the table (as in the real game), so later adds miss it."""
        sim = {m.id: TableMeld(m.id, m.owner, m.kind, list(m.cards)) for m in (table or self.table)}
        for meld_id, card, at_start in adds:
            meld = sim.get(meld_id)
            new_cards = None if meld is None else _place(meld, card, at_start)
            if new_cards is None:
                return None
            meld.cards = new_cards
            if not _can_grow(meld):
                del sim[meld_id]
        return sim

    def _greedy_adds(self, cards: list[Card]):
        """Add as many of `cards` as possible to the table melds, one by one (real cards before jokers).
        Returns (adds, cards left)."""
        sim = self._simulate_adds(())
        accepts = {meld_id: _accepts(m) for meld_id, m in sim.items()}   # (start kinds, end kinds) per meld
        left = sorted(cards, key=lambda c: c.is_joker)
        adds = []
        progress = True
        while progress and len(left) > 1:                # passes: repeat only while something was added
            progress = False
            for card in list(left):
                if len(left) == 1:
                    break
                k = kind(card)
                for meld_id, (start, end) in list(accepts.items()):
                    meld = sim[meld_id]
                    at_start = k in start
                    if not at_start and k not in end:
                        if k not in _joker_places(meld):
                            continue
                        at_start = JOKER_SPOT
                    adds.append((meld_id, card, at_start))
                    meld.cards = _place(meld, card, at_start)
                    accepts[meld_id] = _accepts(meld)
                    if not any(accepts[meld_id]):           # the meld cannot grow: it leaves the table
                        del sim[meld_id], accepts[meld_id]
                    left.remove(card)
                    progress = True
                    break
        return adds, left

    def _going_out_with_plus(self, hand: list[Card], search: MeldSearch | None = None, limit: int = 4) -> list:
        """Going-out moves before opening that use plus cards (RULES.md section 11). A few are enough:
        two ways to try (plus cards first, then melds; or melds first, then plus cards)."""
        key = (tuple(hand), self._table_key(), self._first_lap(), limit)
        if self._plus_cache[0] != key[1]:
            self._plus_cache = (key[1], {})
        cache = self._plus_cache[1]
        if key not in cache:
            cache[key] = self._search_going_out_with_plus(hand, search, limit)
        return cache[key]

    def _search_going_out_with_plus(self, hand: list[Card], search: MeldSearch | None, limit: int) -> list:
        if self._first_lap() or not self.table or not any(self._has_place(c) for c in hand):
            return []
        search = search or _meld_search(hand)
        if self._two_cards_must_stay(hand, search):
            return []
        found = {}
        # 1. Plus cards first, then melds from what is left.
        adds, left = self._greedy_adds(hand)
        if not adds:
            return []
        if len(left) == 1:
            return [Open((), tuple(adds))]
        # Cards that can neither be added (even after other adds) nor used in any meld must stay.
        meldable = {k for k, uses in zip(search.kinds, search.melds_with) if uses}
        if sum(kind(c) not in meldable for c in left) > 1:
            return []
        opening = next(_meld_search(left).openings(10**6, False), None)      # only going-out openings
        if opening is not None:
            return [Open(opening, tuple(adds))]
        # 2. Only if that failed: melds first (a few ways), then plus cards for the rest.
        for count, opening in enumerate(search.openings(0, False)):
            if count >= 5 or len(found) >= limit:
                break
            rest = list(hand)
            for cards in opening:
                for c in cards:
                    rest.remove(c)
            adds, left = self._greedy_adds(rest)
            if adds and len(left) == 1:
                found[Open(opening, tuple(adds))] = None
        return list(found)[:limit]

    def _two_cards_must_stay(self, hand: list[Card], search: MeldSearch) -> bool:
        """Cheap test before the plus-card search: do 2+ cards have no way at all to leave the hand?
        A card can leave if it fits a meld on the table now, is part of some meld in the hand, or is
        next to (same suit, rank ±1) a card that can be added (a chain: 8♥ added, then 9♥ fits).
        With a joker in hand, chains are harder to see, so the test is skipped (never wrongly says yes)."""
        if any(c.is_joker for c in hand):
            return False
        meldable = {k for k, uses in zip(search.kinds, search.melds_with) if uses}
        addable = {kind(c) for c in hand if self._has_place(c)}
        stuck = [c for c in hand if kind(c) not in meldable and kind(c) not in addable]
        if len(stuck) < 2:
            return False
        chain = set(addable)                             # cards that can reach the table by adds
        grew = True
        while grew:
            grew = False
            for c in stuck:
                k = kind(c)
                if k not in chain and any(s == c.suit and _rank_gap(r, c.rank) == 1 for r, s in chain):
                    chain.add(k)
                    grew = True
        return sum(kind(c) not in chain for c in stuck) >= 2

    def _meld(self, meld_id: int) -> TableMeld | None:
        return next((m for m in self.table if m.id == meld_id), None)

    def _retire_if_complete(self, meld: TableMeld) -> None:
        """A meld that cannot grow goes to the discard pile, under the top card (RULES.md section 4)."""
        if _can_grow(meld):
            return
        self.table.remove(meld)
        if self.discard_pile:
            top = self.discard_pile.pop()
            self.discard_pile += meld.cards + [top]
        else:
            self.discard_pile += meld.cards

    def _discard(self, card: Card) -> None:
        hand = self.hands[self.current]
        hand.remove(card)
        self.discard_pile.append(card)
        if not hand:
            self.winner = self.current
            self.phase = OVER
            return
        self._next_turn()

    def _next_turn(self) -> None:
        # Left to right (RULES.md section 3).
        self.current = (self.current + 1) % self.num_players
        self.turn_number += 1
        self.phase = DRAW
        self.discard_only = False
        self._reset_turn_memory()

    def _reset_turn_memory(self) -> None:
        self.took_discard = False

    def _reshuffle(self) -> None:
        """Stock is empty: shuffle the discard pile, except its top card, into a new stock (RULES.md section 8)."""
        top = self.discard_pile.pop()
        self.stock = self.discard_pile
        self.rng.shuffle(self.stock)
        self.discard_pile = [top]


# ---------- meld helpers (no game state) ----------

def _visible_cards(move, state: "GameState") -> tuple:
    """The cards every player sees when `move` is played (a card drawn from the stock stays hidden)."""
    if isinstance(move, DrawStock):
        return ()
    if isinstance(move, DrawDiscard):
        return (state.discard_pile[-1],)
    if isinstance(move, Open):
        return tuple(c for cards in move.melds for c in cards) + tuple(card for _, card, _ in move.adds)
    if isinstance(move, PutMeld):
        return tuple(move.cards)
    if isinstance(move, TakeJoker):
        return (move.card, state._meld(move.meld_id).cards[move.index])
    return (move.card,)                          # AddToMeld, Discard


_ONE_OF_EACH =[Card(rank, suit) for suit in SUITS for rank in range(1, 14)] + [Card(JOKER, None)]


def _check_kind(kind: str, cards: list[Card]):
    return check_run(cards) if kind == "run" else check_set(cards)


# Whether a card fits a meld depends only on the kinds (rank, suit), not on which physical copy.
# The same questions come back millions of times (plus rule, plus-card search), so the answers are kept.
_FITS: dict = {}
_CACHE_LIMIT = 1_000_000


def _extend(meld: TableMeld, card: Card, at_start: bool) -> list[Card] | None:
    """The meld's new card list if `card` fits, otherwise None. Sets only grow at the end."""
    if meld.kind == "set" and at_start:
        return None
    key = (meld.kind, tuple(map(kind, meld.cards)), kind(card), at_start)
    fits = _FITS.get(key)
    if fits is None:
        if card.is_joker and sum(c.is_joker for c in meld.cards) >= MAX_JOKERS_PER_MELD:
            fits = False
        else:
            trial = [card] + meld.cards if at_start else meld.cards + [card]
            fits = _check_kind(meld.kind, trial) is not None
        if len(_FITS) > _CACHE_LIMIT:
            _FITS.clear()
        _FITS[key] = fits
    if not fits:
        return None
    return [card] + meld.cards if at_start else meld.cards + [card]


_ACCEPTS: dict = {}


def _accepts(meld: TableMeld) -> tuple[frozenset, frozenset]:
    """The card kinds that fit at the start and at the end of this meld, computed once per meld shape.
    Then "does this card fit?" is a set lookup instead of a full rule check."""
    key = (meld.kind, tuple(map(kind, meld.cards)))
    answer = _ACCEPTS.get(key)
    if answer is None:
        start = frozenset(kind(c) for c in _ONE_OF_EACH if _extend(meld, c, True) is not None)
        end = frozenset(kind(c) for c in _ONE_OF_EACH if _extend(meld, c, False) is not None)
        if len(_ACCEPTS) > _CACHE_LIMIT:
            _ACCEPTS.clear()
        answer = _ACCEPTS[key] = (start, end)
    return answer


_JOKER_PLACES: dict = {}


def _joker_places(meld: TableMeld) -> frozenset:
    """The card kinds that could replace a joker of this meld, computed once per meld shape."""
    if not any(c.is_joker for c in meld.cards):
        return frozenset()
    key = (meld.kind, tuple(map(kind, meld.cards)))
    places = _JOKER_PLACES.get(key)
    if places is None:
        places = frozenset(
            kind(card) for i, joker in enumerate(meld.cards) if joker.is_joker for card in _ONE_OF_EACH[:-1]
            if _check_kind(meld.kind, meld.cards[:i] + [card] + meld.cards[i + 1:]) is not None)
        if len(_JOKER_PLACES) > _CACHE_LIMIT:
            _JOKER_PLACES.clear()
        _JOKER_PLACES[key] = places
    return places


def _joker_index(meld: TableMeld, card: Card) -> int | None:
    """Which joker of the meld `card` stands for (None if there is none)."""
    if kind(card) not in _joker_places(meld):
        return None
    return next(i for i, joker in enumerate(meld.cards) if joker.is_joker
                and _check_kind(meld.kind, meld.cards[:i] + [card] + meld.cards[i + 1:]) is not None)


def _place(meld: TableMeld, card: Card, where) -> list[Card] | None:
    """The meld's new cards with `card` at the start (True), the end (False) or in a joker's place."""
    if where != JOKER_SPOT:
        return _extend(meld, card, where)
    index = _joker_index(meld, card)
    return None if index is None else meld.cards[:index] + [card] + meld.cards[index + 1:]


def _can_grow(meld: TableMeld) -> bool:
    return any(_accepts(meld))


_SEARCHES: dict = {}
_SEARCH_LIMIT = 256


def _meld_search(cards: list[Card]) -> MeldSearch:
    """MeldSearch for exactly these cards in this order, reused if seen recently (same hand twice in a turn:
    "may I take the discard card?" and the move list after taking it)."""
    key = tuple(cards)
    search = _SEARCHES.get(key)
    if search is None:
        if len(_SEARCHES) >= _SEARCH_LIMIT:
            _SEARCHES.pop(next(iter(_SEARCHES)))          # forget the oldest
        search = _SEARCHES[key] = MeldSearch(cards)
    return search


def _rank_gap(a: int, b: int) -> int:
    """Distance in a run; the Ace counts as 1 or as 14 (after the King)."""
    gaps = [abs(a - b)]
    if a == 1:
        gaps.append(abs(14 - b))
    if b == 1:
        gaps.append(abs(a - 14))
    return min(gaps)


def _in_hand(cards: list[Card], hand: list[Card]) -> bool:
    need, have = Counter(cards), Counter(hand)
    return all(have[c] >= n for c, n in need.items())
