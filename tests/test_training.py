import numpy as np
import torch

from rami.batchplay import NetSeat, play_batched
from rami.cards import parse
from rami.encoding import OLD_MOVE_DIM
from rami.encoding import (EVENT_DIM, GRID_CHANNELS, HISTORY_LEN, MOVE_DIM, STATE_DIM, card_counts, encode_grid,
                           encode_history, encode_moves, encode_state, kind_index, to_grid, unseen_counts)
from rami.engine import MOVE_TYPES, Discard, DrawStock, GameState
from rami.players import usefulness
from rami.evaluate import play_round
from rami.model import NetPlayer, RamiNet, encode, to_batch
from rami.players import HeuristicPlayer, RandomPlayer
from rami.train import Learner, advantages, ppo_update


def _played_state(moves=30, seed=3):
    state, rng = GameState(4, seed=seed), np.random.default_rng(seed)
    for _ in range(moves):
        legal = state.legal_moves()
        state.apply(legal[rng.integers(len(legal))])
    return state


def test_history_records_public_moves_and_hides_stock_draws():
    state = _played_state()
    assert len(state.history) == 30
    for player, move_type, cards in state.history:
        if MOVE_TYPES[move_type] is DrawStock:
            assert cards == ()                        # nobody sees the card drawn from the stock


def test_encodings_have_fixed_sizes():
    state = _played_state()
    obs, legal = state.observe(state.current), state.legal_moves()
    assert encode_state(obs).shape == (STATE_DIM,)
    assert encode_grid(obs).shape == (GRID_CHANNELS, 4, 14)
    events, pad = encode_history(obs)
    assert events.shape == (HISTORY_LEN, EVENT_DIM) and pad.sum() == HISTORY_LEN - 30
    rows, move_card = encode_moves(obs, legal)
    assert rows.shape == (len(legal), MOVE_DIM) and move_card.shape == (len(legal),)


def test_grid_rows_are_runs_and_the_ace_is_at_both_ends():
    grid = to_grid(card_counts(parse("AH 7H 8H 7D")))
    assert grid[0, 6] == grid[0, 7] == 1             # 7♥ 8♥ side by side in the hearts row
    assert grid[1, 6] == 1                           # 7♦ under 7♥: same column (a set)
    assert grid[0, 0] == grid[0, 13] == 1            # A♥ before 2♥ and after K♥


def test_unseen_copies_and_dead_cards():
    state = _played_state(moves=60, seed=5)
    obs = state.observe(state.current)
    unseen = unseen_counts(obs)
    visible = card_counts(obs.hand) + card_counts(obs.discard_pile) + card_counts(
        [c for _, _, _, cards in obs.table for c in cards])
    assert np.all(unseen + visible <= np.array([2] * 52 + [4]))
    hidden = [c for p, h in enumerate(state.hands) if p != obs.player for c in h] + state.stock
    assert np.array_equal(unseen, card_counts(hidden))   # unseen = exactly the cards I cannot see


def test_next_player_grids_show_their_takes_and_throws():
    state = _played_state(moves=80, seed=7)
    obs = state.observe(state.current)
    nxt = (obs.player + 1) % 4
    threw = [cs[0] for p, t, cs in obs.history if p == nxt and MOVE_TYPES[t] is Discard]
    assert np.allclose(encode_grid(obs)[5], to_grid(card_counts(threw)) / 2)


def test_discard_hints_count_partners():
    state = _played_state()
    obs = state.observe(state.current)
    legal = state.legal_moves()
    rows, move_card = encode_moves(obs, legal)
    for row, move, card_index in zip(rows, legal, move_card):
        if isinstance(move, Discard):
            assert card_index == kind_index(move.card)
            assert row[OLD_MOVE_DIM - 3] == min(usefulness(move.card, obs.hand), 8) / 8


def test_network_scores_every_legal_move_and_masks_padding():
    state = _played_state()
    a = encode(state.observe(state.current), state.legal_moves())
    b = encode(state.observe(state.current), state.legal_moves()[:1])
    logits, value = RamiNet()(**to_batch([a, b], "cpu"))
    assert logits.shape == (2, len(a["moves"])) and value.shape == (2,)
    assert torch.isinf(logits[1, 1:]).all()           # the shorter list is padded with -inf (probability 0)


def test_untrained_net_plays_only_legal_moves():
    players = [NetPlayer(RamiNet(), greedy=False), HeuristicPlayer(), RandomPlayer(), RandomPlayer()]
    play_round(players, 0)                            # apply() would raise on an illegal move


def test_batched_games_equal_one_by_one_games():
    torch.manual_seed(1)
    model = RamiNet().eval()
    one_by_one = [play_round([NetPlayer(model, greedy=True), HeuristicPlayer(), HeuristicPlayer(),
                              HeuristicPlayer()], i) for i in range(6)]
    games = [([NetSeat("m", greedy=True), HeuristicPlayer(), HeuristicPlayer(), HeuristicPlayer()], i, 1)
             for i in range(6)]
    batched = play_batched(games, {"m": model}, games_at_once=6)
    assert [(r.scores, r.moves) for r in batched] == [(r.scores, r.moves) for r in one_by_one]


def test_batched_learner_records_its_own_decisions():
    torch.manual_seed(2)
    model = RamiNet().eval()
    seats = [NetSeat("m", record=True) for _ in range(4)]
    games = [([seat, HeuristicPlayer(), RandomPlayer(), HeuristicPlayer()], i, 1_000_000)
             for i, seat in enumerate(seats)]
    results = play_batched(games, {"m": model}, games_at_once=4)
    for seat, result in zip(seats, results):
        assert seat.steps                                  # each round has its own list of decisions
        assert all(0 <= s["action"] < len(s["moves"]) for s in seat.steps)
        assert result.moves > len(seat.steps)              # other seats moved too


def test_reward_goes_to_the_last_decision_and_bonus_to_opening():
    steps = [{"value": 0.0, "opened": False}, {"value": 0.0, "opened": True}, {"value": 0.0, "opened": False}]
    adv, ret = advantages(steps, final_score=-10, bonus=0.2, lam=1.0)
    assert np.allclose(ret, [0.3, 0.3, 0.1])          # +0.2 bonus at opening, +0.1 for winning (-10 points)


def test_one_ppo_update_runs_and_changes_the_model():
    torch.manual_seed(0)
    model = RamiNet()
    learner = Learner(model)
    result = play_round([learner, HeuristicPlayer(), HeuristicPlayer(), HeuristicPlayer()], 0, 1_000_000)
    steps = learner.steps
    adv, ret = advantages(steps, result.scores[0] if result.scores else 50, 0.2)
    for s, a, r in zip(steps, adv, ret):
        s["adv"], s["ret"] = a, r
    before = [p.clone() for p in model.parameters()]
    stats = ppo_update(model, torch.optim.Adam(model.parameters(), 1e-3), steps, "cpu", epochs=1, minibatch=64)
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_self_play_table_gives_four_learner_seats():
    from rami.train import _play
    model_args = {"width": 16, "heads": 2, "layers": 1, "grid_channels": 4}
    weights = RamiNet(**model_args).state_dict()
    out = _play((model_args, weights, ["self", ["heuristic", "random", "heuristic"]], [0, 1], 4))
    assert len(out) == 5                      # 4 seats from the self-play round + 1 learner from the league round
    assert all(steps for steps, _, _ in out[:4])
    scored = [score for _, score, _ in out[:4] if score is not None]
    assert len(scored) in (0, 4)              # either the round was scored for every seat or for none


def test_opponent_mix_weights():
    import random
    from rami.train import _pick_opponent
    rng = random.Random(0)
    picks = [_pick_opponent(rng, [], (15, 5, 10)) for _ in range(2000)]
    assert set(picks) == {"heuristic", "random"}          # no past copies yet -> heuristic instead
    assert 0.1 < picks.count("random") / 2000 < 0.25


def test_guide_go_out_rule_and_wait_cap():
    from types import SimpleNamespace
    from rami.engine import Open
    from rami.guide import MAX_WAIT, WaitTracker, goes_out
    hand = parse("7H 8H 9H 2C 3C 4C KS")
    go_out = Open((tuple(parse("7H 8H 9H")), tuple(parse("2C 3C 4C"))))   # leaves KS: goes out
    open_part = Open((tuple(parse("7H 8H 9H")),))                          # leaves 4 cards
    throw = Discard(parse("KS")[0])
    assert goes_out(go_out, len(hand)) and not goes_out(open_part, len(hand))
    assert goes_out(throw, 1) and not goes_out(throw, 2)
    obs = SimpleNamespace(phase="play", hand=hand, opened=(False,) * 4, player=0)
    tracker = WaitTracker()
    assert tracker.filter(obs, [go_out, open_part, throw]) == [go_out]          # must go out
    for _ in range(MAX_WAIT):                                                  # waits 3 turns
        assert tracker.filter(obs, [open_part, throw]) == [open_part, throw]
        tracker.record(obs, [open_part, throw], throw)
    assert tracker.filter(obs, [open_part, throw]) == [open_part]              # then must open


def test_old_models_load_with_zero_hint_weights():
    from rami.encoding import OLD_MOVE_DIM, OLD_STATE_DIM
    from rami.model import load_weights
    model = RamiNet(width=16, heads=2, layers=1, grid_channels=4)
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    g = model.grid.out_dim
    for name, old, new in (("state_in.weight", OLD_STATE_DIM, STATE_DIM), ("move_in.0.weight", OLD_MOVE_DIM, MOVE_DIM)):
        full = weights[name]
        weights[name] = torch.cat([full[:, :old], full[:, new:]], dim=1)       # the shape an old model had
        assert weights[name].shape[1] == old + g
    load_weights(model, weights)
    assert (model.state_dict()["state_in.weight"][:, OLD_STATE_DIM:STATE_DIM] == 0).all()
    assert (model.state_dict()["move_in.0.weight"][:, OLD_MOVE_DIM:MOVE_DIM] == 0).all()


def test_take_discard_and_opening_hints():
    from rami.engine import Open
    state = GameState(4, seed=3)
    for _ in range(200):                         # play until someone may open or the round ends
        legal = state.legal_moves()
        obs = state.observe(state.current)
        if any(isinstance(m, Open) for m in legal) or state.phase == "over":
            break
        state.apply(legal[-1])
    rows, _ = encode_moves(obs, legal)
    assert rows.shape == (len(legal), MOVE_DIM)
    assert ((rows[:, OLD_MOVE_DIM:] >= 0) & (rows[:, OLD_MOVE_DIM:] <= 1)).all()


def test_patient_players_join_the_mix():
    import random

    from rami.train import _pick_opponent
    rng = random.Random(0)
    picks = [_pick_opponent(rng, [], (1, 0, 0, 1)) for _ in range(2000)]
    assert set(picks) == {"heuristic", "patient"} and 900 < picks.count("patient") < 1100
