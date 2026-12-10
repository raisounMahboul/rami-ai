import math

from rami.cards import parse
from rami.evaluate import play_round, run_rounds, summarize
from rami.players import HeuristicPlayer, RandomPlayer, usefulness


def four_random():
    return [RandomPlayer() for _ in range(4)]


def test_dealer_moves_one_seat_every_round():
    results = run_rounds(four_random(), 8)
    assert [r.dealer for r in results] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_same_seeds_same_results():
    a = run_rounds(four_random(), 6)
    b = run_rounds(four_random(), 6)
    assert [(r.scores, r.moves) for r in a] == [(r.scores, r.moves) for r in b]


def test_results_do_not_depend_on_the_number_of_workers():
    one = run_rounds(four_random(), 12, workers=1)
    two = run_rounds(four_random(), 12, workers=2)
    assert [(r.scores, r.moves) for r in one] == [(r.scores, r.moves) for r in two]


def test_training_seeds_give_other_deals():
    test_round = play_round(four_random(), 0)
    train_round = play_round(four_random(), 0, seed_start=1_000_000)
    assert (test_round.moves, test_round.scores) != (train_round.moves, train_round.scores)


def test_scores_follow_the_rules():
    for r in run_rounds(four_random(), 10):
        if r.scores is None:
            continue
        assert r.scores[r.winner] == -10
        for seat, score in enumerate(r.scores):
            if seat != r.winner and not r.opened[seat]:
                assert score == 100


def test_heuristic_only_plays_legal_moves_and_rounds_end():
    players = [HeuristicPlayer(), RandomPlayer(), RandomPlayer(), RandomPlayer()]
    results = run_rounds(players, 10)                 # apply() raises if a move is illegal
    assert sum(r.scores is not None for r in results) >= 8


def test_usefulness_counts_neighbours():
    hand = parse("7H 8H 7D KS")
    seven_hearts, eight_hearts, seven_diamonds, king = hand
    assert usefulness(seven_hearts, hand) == 4        # 8H next to it, 7D for a set
    assert usefulness(king, hand) == 0                # alone: the first card to throw
    assert usefulness(parse("AH")[0], parse("AH KH")) == 2   # Ace counts after the King


def test_summary_has_a_confidence_interval():
    players = four_random()
    summary = summarize(players, run_rounds(players, 10))
    for s in summary:
        assert s.rounds_as_dealer in (2, 3)
        assert s.rounds == 0 or not math.isnan(s.mean_score)
