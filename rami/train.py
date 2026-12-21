"""PPO training with a league of opponents (DECISIONS.md: B + C, reward C, transformer).

One iteration:
1. Play  (CPU workers): many training rounds. One seat is the learner, sampling moves from its
   probabilities; the other seats come from the league (heuristic, random, frozen past copies).
2. Score: reward = -(round score)/100 at the end, plus an opening bonus that fades to 0.
   The critic's value estimates give each move its own "advantage" (GAE), so one bad move
   among 100 can still be found (the credit problem).
3. Learn (--device cpu or cuda): a few PPO epochs over the collected moves, small clipped steps.
Every --eval-every iterations: greedy learner vs 3 heuristics on the fixed test deals.

Usage:  python -m rami.train --device cuda --iterations 200 --workers 12
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .batchplay import NetSeat, play_batched
from .engine import Open
from .evaluate import TRAIN_SEED_START, summarize
from .model import NetPlayer, RamiNet, encode, load_weights, to_batch
from .patient import PatientPlayer
from .players import HeuristicPlayer, Player, RandomPlayer

SCORE_SCALE = 100.0      # rewards are round scores / 100, so they sit around -1 .. +0.1


# ---------- playing (runs in worker processes, always on CPU) ----------

class Learner(Player):
    """The model being trained: samples a move and remembers what it needs for PPO."""

    name = "learner"

    def __init__(self, model: RamiNet):
        self.model = model
        self.steps: list[dict] = []
        self.generator = torch.Generator()

    def start_round(self, seed: int) -> None:
        self.steps = []
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def choose(self, obs, legal_moves):
        if len(legal_moves) == 1:
            return legal_moves[0]                       # no choice, nothing to learn
        sample = encode(obs, legal_moves)
        logits, value = self.model(**to_batch([sample], "cpu"))
        log_probs = torch.log_softmax(logits[0], dim=0)
        index = int(torch.multinomial(log_probs.exp(), 1, generator=self.generator))
        sample["history"] = sample["history"].astype(np.uint8)   # whole counts only: 4x smaller to send
        # (moves stay float32: the discard hints are fractions)
        self.steps.append({**sample, "action": index, "logp": float(log_probs[index]),
                           "value": float(value[0]), "opened": isinstance(legal_moves[index], Open)})
        return legal_moves[index]


_WORKER: dict = {}


def _init_worker() -> None:
    torch.set_num_threads(1)                            # one core per worker; the workers are the parallelism


def _make_model(model_args: dict, weights: dict) -> RamiNet:
    model = RamiNet(**model_args)
    model.load_state_dict(weights)
    model.eval()
    return model


def _play(job) -> list[tuple[list[dict], float | None, bool]]:
    """Play training rounds, `games_at_once` side by side (rami/batchplay.py).
    Returns (learner steps, learner's final score or None if not scored, stuck) per learner seat:
    one per league round, four per self-play round (specs == "self": 4 x current network, all learning)."""
    model_args, weights, opponent_specs, round_ids, games_at_once = job
    models = {"learner": _make_model(model_args, weights)}
    games, learner_seats = [], []
    for round_id, specs in zip(round_ids, opponent_specs):
        if specs == "self":
            seats = [NetSeat("learner", record=True) for _ in range(4)]
            games.append((seats, round_id, TRAIN_SEED_START))
            learner_seats.append(list(enumerate(seats)))
            continue
        players = []
        for spec in specs:
            if spec == "heuristic":
                players.append(HeuristicPlayer())
            elif spec == "patient":                      # sometimes waits instead of opening (rami/patient.py)
                players.append(PatientPlayer())
            elif spec == "random":
                players.append(RandomPlayer())
            else:                                        # a frozen past copy: build each network once
                if id(spec) not in models:
                    models[id(spec)] = _make_model(model_args, spec)
                players.append(NetSeat(id(spec)))
        learner = NetSeat("learner", record=True)
        seat = random.Random(round_id).randrange(4)      # learner's seat varies, independently of the dealer
        players.insert(seat, learner)
        games.append((players, round_id, TRAIN_SEED_START))
        learner_seats.append([(seat, learner)])
    results = play_batched(games, models, games_at_once)
    return [(learner.steps, None if r.scores is None else r.scores[seat], r.stuck)
            for r, seats in zip(results, learner_seats) for seat, learner in seats]


# ---------- learning ----------

def advantages(steps: list[dict], final_score: float, bonus: float, gamma=1.0, lam=0.95):
    """Rewards and GAE for one round. Reward: opening bonus when the learner opens, -score/100 at the end."""
    rewards = [bonus if s["opened"] else 0.0 for s in steps]
    rewards[-1] += -final_score / SCORE_SCALE
    values = [s["value"] for s in steps] + [0.0]       # the round is over after the last step
    adv, running = [0.0] * len(steps), 0.0
    for t in reversed(range(len(steps))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    returns = [a + v for a, v in zip(adv, values)]
    return adv, returns


def ppo_update(model, optimizer, samples, device, epochs=4, minibatch=512, clip=0.2,
               value_coef=0.5, entropy_coef=0.01, precision="fp32") -> dict:
    """precision: fp32 | tf32 (faster 32-bit matrix products) | bf16 (16-bit autocast) | bf16+tf32."""
    torch.set_float32_matmul_precision("high" if "tf32" in precision else "highest")
    device = torch.device(device)
    model.train()
    n = len(samples)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "batches": 0}
    for _ in range(epochs):
        order = np.random.permutation(n)
        for start in range(0, n, minibatch):
            chunk = [samples[i] for i in order[start:start + minibatch]]
            batch = to_batch(chunk, device)
            action = torch.tensor([s["action"] for s in chunk], device=device)
            old_logp = torch.tensor([s["logp"] for s in chunk], device=device)
            adv = torch.tensor([s["adv"] for s in chunk], device=device)
            ret = torch.tensor([s["ret"] for s in chunk], device=device)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled="bf16" in precision):
                logits, value = model(**batch)
            logits, value = logits.float(), value.float()   # the loss is always computed in 32-bit
            log_probs = torch.log_softmax(logits, dim=1)
            logp = log_probs.gather(1, action[:, None]).squeeze(1)
            # Clamp before exp: a rarely sampled move can make the ratio overflow to inf (then NaN).
            ratio = torch.exp((logp - old_logp).clamp(-20.0, 20.0))
            policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            value_loss = F.mse_loss(value, ret)
            # padded moves have log-probability -inf; zero them first (0 * -inf = NaN, even inside torch.where's gradient)
            safe_log_probs = log_probs.masked_fill(batch["moves_pad"], 0.0)
            entropy = -(safe_log_probs.exp() * safe_log_probs).masked_fill(batch["moves_pad"], 0.0).sum(1).mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
                stats["skipped"] = stats.get("skipped", 0) + 1   # never let one bad batch poison the weights
                continue
            optimizer.step()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.item()
            stats["batches"] += 1
    model.eval()
    skipped = stats.pop("skipped", 0)
    batches = max(stats.pop("batches"), 1)
    return {**{k: v / batches for k, v in stats.items()}, "skipped_batches": skipped}


def _evaluate(job):
    """Worker: greedy learner in seat 0 vs 3 heuristics on fixed test deals (seeds 1..N)."""
    model_args, weights, round_ids, games_at_once = job
    games = [([NetSeat("ai", greedy=True), HeuristicPlayer(), HeuristicPlayer(), HeuristicPlayer()], i, 1)
             for i in round_ids]                         # seed_start 1 = evaluate.TEST_SEED_START
    return play_batched(games, {"ai": _make_model(model_args, weights)}, games_at_once)


def evaluate_vs_heuristics(pool, model_args: dict, weights: dict, rounds: int, workers: int, games_at_once=16):
    """Uses the training pool (a second process pool next to it hangs on Windows)."""
    size = -(-rounds // workers)
    jobs = [(model_args, weights, range(i, min(i + size, rounds)), games_at_once) for i in range(0, rounds, size)]
    results = [r for part in pool.map(_evaluate, jobs) for r in part]
    players = [NetPlayer(None), HeuristicPlayer(), HeuristicPlayer(), HeuristicPlayer()]
    return summarize(players, results)[0]


# ---------- the loop ----------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rounds-per-iter", type=int, default=96)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--games-per-worker", type=int, default=16,
                        help="games each worker plays side by side (1 = one move at a time, the old way)")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--precision", default=None, choices=["fp32", "tf32", "bf16", "bf16+tf32"],
                        help="number format for the learning step; default: bf16 on the GPU, fp32 on the CPU "
                             "(DECISIONS.md 2026-12-21)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--open-bonus", type=float, default=0.2, help="opening bonus at the start (0.2 = 20 points)")
    parser.add_argument("--bonus-fade", type=int, default=100, help="iterations until the bonus reaches 0")
    parser.add_argument("--snapshot-every", type=int, default=10, help="freeze a copy into the league")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-rounds", type=int, default=200)
    parser.add_argument("--self-play", type=float, default=0.0,
                        help="share of tables with 4 x the current AI, all learning (DECISIONS.md 2026-12-12)")
    parser.add_argument("--mix", default="50,10,40",
                        help="other tables' opponents: heuristic,random,old copies[,patient] (relative weights)")
    parser.add_argument("--init", default=None, help="continue from this model file (e.g. runs/run3/model_0200.pt)")
    parser.add_argument("--first-round", type=int, default=0,
                        help="skip this many training deals; use it with --init, or the run repeats the old deals")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default: runs/<date>_<time>, a new folder per run")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    precision = args.precision or ("bf16" if device.type == "cuda" else "fp32")
    model_args = {"width": 64, "heads": 4, "layers": 2, "grid_channels": 16}
    model = RamiNet(**model_args)
    if args.init:                                        # continue training a saved model
        saved = torch.load(args.init, map_location="cpu")
        model_args = saved["model_args"]
        model = RamiNet(**model_args)
        load_weights(model, saved["model"])               # also grows older models' inputs (model.py)
        print(f"continuing from {args.init} (iteration {saved.get('iter')})", flush=True)
    model = model.to(device)
    model.args = model_args
    mix = [float(x) for x in args.mix.split(",")]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    league: list[dict] = []                              # frozen past copies (CPU weights)
    out = Path(args.out or time.strftime("runs/%Y%m%d_%H%M"))
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")
    print(f"device={device} precision={precision} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    next_round = args.first_round
    with ProcessPoolExecutor(args.workers, initializer=_init_worker) as pool:
        for it in range(1, args.iterations + 1):
            # 1. play
            t0 = time.perf_counter()
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            jobs, per_worker = [], -(-args.rounds_per_iter // args.workers)
            for w in range(0, args.rounds_per_iter, per_worker):
                ids = list(range(next_round + w, next_round + min(w + per_worker, args.rounds_per_iter)))
                specs = ["self" if rng.random() < args.self_play
                         else [_pick_opponent(rng, league, mix) for _ in range(3)] for _ in ids]
                jobs.append((model_args, weights, specs, ids, args.games_per_worker))
            next_round += args.rounds_per_iter
            rounds = [r for part in pool.map(_play, jobs) for r in part]
            t_play = time.perf_counter() - t0

            # 2. score
            bonus = args.open_bonus * max(0.0, 1 - (it - 1) / args.bonus_fade)
            samples, scores = [], []
            stuck = sum(r[2] for r in rounds)
            for steps, score, _ in rounds:
                if score is None or not steps:
                    continue                             # cut-off rounds are not scored (DECISIONS.md)
                scores.append(score)
                adv, ret = advantages(steps, score, bonus)
                for s, a, r in zip(steps, adv, ret):
                    s["adv"], s["ret"] = a, r
                samples.extend(steps)

            # 3. learn
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            stats = ppo_update(model, optimizer, samples, device, args.epochs, args.minibatch,
                               precision=precision)
            if device.type == "cuda":
                torch.cuda.synchronize()                 # GPU calls are asynchronous: wait before stopping the clock
            t_learn = time.perf_counter() - t1

            row = {"iter": it, "rounds": len(scores), "stuck": stuck, "decisions": len(samples),
                   "train_score": float(np.mean(scores)) if scores else None, "bonus": bonus,
                   "play_s": t_play, "learn_s": t_learn,
                   "decisions_per_s_play": len(samples) / t_play,
                   "samples_per_s_learn": args.epochs * len(samples) / t_learn, **stats}

            if it % args.snapshot_every == 0:
                league.append({k: v.clone() for k, v in weights.items()})
                league[:] = league[-10:]                 # keep the 10 most recent copies
            if args.eval_every and (it % args.eval_every == 0 or it == args.iterations):
                current = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                ev = evaluate_vs_heuristics(pool, model_args, current, args.eval_rounds, args.workers,
                                            args.games_per_worker)
                row.update(eval_score=ev.mean_score, eval_ci95=ev.ci95, eval_win=ev.win_rate,
                           eval_never_opened=ev.never_opened_rate)
                torch.save({"model": model.state_dict(), "model_args": model_args, "iter": it},
                           out / f"model_{it:04d}.pt")
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(_line(row), flush=True)
    log.close()
    print("done", flush=True)


def _pick_opponent(rng: random.Random, league: list[dict], mix=(50, 10, 40)):
    """League mix (heuristic, random, frozen past copies, patient), as relative weights. Default: half
    heuristic, a few random, the rest past copies. Past copies become heuristic until there are any."""
    h, r_, c, p = (*mix, 0)[:4]
    r = rng.random() * (h + r_ + c + p)
    if r >= h + r_ + c and p:
        return "patient"
    if r < h or (r >= h + r_ and not league):
        return "heuristic"
    if r < h + r_:
        return "random"
    return rng.choice(league)


def _line(row: dict) -> str:
    text = (f"it {row['iter']:4d} | train score {row['train_score']:6.1f} | play {row['play_s']:5.1f}s "
            f"({row['decisions_per_s_play']:6.0f} dec/s) | learn {row['learn_s']:5.1f}s "
            f"({row['samples_per_s_learn']:6.0f} samples/s) | entropy {row['entropy']:.2f}")
    if row["stuck"]:
        text += f" | STUCK rounds: {row['stuck']} (rules gap, not scored)"
    if "eval_score" in row:
        text += (f"\n         EVAL vs 3 heuristics: {row['eval_score']:.1f} ± {row['eval_ci95']:.1f}"
                 f"  win {row['eval_win']:.0%}  never opened {row['eval_never_opened']:.0%}")
    return text


if __name__ == "__main__":
    main()
    # PyTorch 2.14 on Python 3.15 (Windows) crashes with an access violation during interpreter
    # shutdown after any backward pass. All work is saved and flushed by now, so skip the shutdown.
    import os
    import sys
    sys.stdout.flush()
    os._exit(0)
