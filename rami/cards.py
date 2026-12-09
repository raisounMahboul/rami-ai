"""Cards and the 108-card Rami deck (2 standard decks + 4 jokers)."""

from dataclasses import dataclass

SUITS = ("H", "D", "C", "S")            # Hearts, Diamonds, Clubs, Spades
SUIT_SYMBOLS = {"H": "♥", "D": "♦", "C": "♣", "S": "♠"}
RANK_NAMES = {1: "A", 11: "J", 12: "Q", 13: "K"}
JOKER = 0                               # rank 0 means "joker"


@dataclass(frozen=True)
class Card:
    """One physical card.

    rank: 1 (Ace) to 13 (King), or 0 for a joker.
    suit: "H", "D", "C", "S", or None for a joker.
    copy: which physical copy (0 or 1 for normal cards, 0-3 for jokers),
          so the two 7♥ in the game are different objects.
    """

    rank: int
    suit: str | None
    copy: int = 0

    def __post_init__(self):
        if self.rank == JOKER:
            if self.suit is not None:
                raise ValueError("a joker has no suit")
        else:
            if not 1 <= self.rank <= 13:
                raise ValueError(f"invalid rank: {self.rank}")
            if self.suit not in SUITS:
                raise ValueError(f"invalid suit: {self.suit}")

    @property
    def is_joker(self) -> bool:
        return self.rank == JOKER

    def __str__(self) -> str:
        if self.is_joker:
            return "🃏"
        return f"{RANK_NAMES.get(self.rank, str(self.rank))}{SUIT_SYMBOLS[self.suit]}"


def hand_value(card: Card) -> int:
    """Points a card is worth when it is still in a player's hand at the end of a round."""
    if card.is_joker or card.rank == 1 or card.rank >= 11:
        return 10
    return card.rank


def make_deck() -> list[Card]:
    """All 108 cards: 2 x 52 normal cards + 4 jokers (not shuffled)."""
    deck = [Card(rank, suit, copy) for copy in (0, 1) for suit in SUITS for rank in range(1, 14)]
    deck += [Card(JOKER, None, copy) for copy in range(4)]
    return deck


def parse(text: str) -> list[Card]:
    """Helper for tests: "5H 6H JK" -> [Card(5, 'H'), Card(6, 'H'), joker].

    Ranks: A, 2-10, J, Q, K. Joker: JK. Copies are numbered automatically.
    """
    names = {"A": 1, "J": 11, "Q": 12, "K": 13}
    cards, seen = [], {}
    for token in text.split():
        if token == "JK":
            rank, suit = JOKER, None
        else:
            rank_text, suit = token[:-1], token[-1]
            rank = names.get(rank_text) or int(rank_text)
        copy = seen.get((rank, suit), 0)
        seen[(rank, suit)] = copy + 1
        cards.append(Card(rank, suit, copy))
    return cards
