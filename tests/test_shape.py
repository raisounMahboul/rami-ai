import random
from collections import Counter

from rami.cards import SUITS, Card, make_deck, parse
from rami.encoding import unseen_counts
from rami.shape import missing_after
from tests.test_patient import _obs


def _missing(text, table=()):
    obs = _obs(text)
    names = {(c.rank, c.suit): str(c) for c in obs.hand}
    return {names[k]: v for k, v in missing_after(obs.hand, table, unseen_counts(obs)).items()}


def _all_melds():
    runs = [[((p - 1) % 13 + 1, s) for p in range(low, low + n)] for s in SUITS for n in (3, 4, 5) for low in range(1, 16 - n)]
    sets = [[(r, s) for s in SUITS if s != out] for r in range(1, 14) for out in (*SUITS, None)]
    return [Counter(m) for m in runs + sets]


MELDS = _all_melds()
STARTS = {k: [m for m in MELDS if k in m] for m in MELDS for k in m}


def _all_in_melds(cards: Counter) -> bool:
    """Slow and simple: can all these cards be put into melds, with nothing left?"""
    first = min(cards, default=None)
    if first is None:
        return True
    return any(_all_in_melds(cards - m) for m in STARTS[first] if all(cards[k] >= n for k, n in m.items()))


def test_same_answer_as_trying_everything():
    rng = random.Random(1)
    seen = Counter()
    for _ in range(60):
        hand = Counter()                                    # a finished hand of 14 cards, then spoiled a little
        while sum(hand.values()) != 14:
            hand = sum((rng.choice(MELDS) for _ in range(rng.choice((3, 4)))), Counter())
            if hand and max(hand.values()) > 2:
                hand = Counter()
        kinds = list(hand.elements())
        for _ in range(rng.choice((0, 1, 1, 2))):
            kinds.pop(rng.randrange(len(kinds)))
        while len(kinds) < 15:
            c = rng.choice([c for c in make_deck() if not c.is_joker])
            if kinds.count((c.rank, c.suit)) < 2:
                kinds.append((c.rank, c.suit))
        counts = Counter(kinds)
        cards = tuple(Card(r, s, i) for (r, s), n in counts.items() for i in range(n))
        alive = [(r, s) for r in range(1, 14) for s in SUITS if counts[(r, s)] < 2]
        obs = _obs("AS")
        obs.hand = cards
        for thrown, missing in missing_after(cards, (), unseen_counts(obs)).items():
            rest = counts - Counter([thrown])
            exact = 0 if _all_in_melds(rest) else 1 if any(
                _all_in_melds(rest - Counter([out]) + Counter([new])) for out in rest for new in alive) else 2
            assert min(missing, 2) == exact, (sorted(kinds), thrown)
            seen[exact] += 1
    assert min(seen[0], seen[1], seen[2]) > 10              # all three answers really happened


def test_four_melds_of_three_are_not_enough():
    assert _missing("4H 5H 6H 9S 9D 9C JC QC KC 2D 3D 4D 7S 2S KH")["K♥"] == 2        # 3+3+3+3 = 12
    assert _missing("5H 6H 7H 8H 9S 9D 9C JC QC KC AD 2D 3D 4D 7S")["7♠"] == 0        # 4+4+3+3 = 14


def test_plus_cards_need_no_meld():
    hand = "4H 5H 6H 9S 9D 9C JC QC KC 2D 3D 4D 7S 2S KH"
    table = [(0, 1, "run", tuple(parse("4S 5S 6S"))), (1, 2, "set", tuple(parse("2H 2D 2C")))]
    assert _missing(hand)["K♥"] == 2 and _missing(hand, table[:1])["K♥"] == 1
    assert _missing(hand, table)["K♥"] == 0                 # 3+3+3+3 and the plus cards 7♠ and 2♠


def test_a_joker_finds_one_missing_card():
    assert _missing("4H 5H 6H 9S 9D 9C JC QC KC 2D 3D 4D 7S JK KH")["K♥"] == 1
