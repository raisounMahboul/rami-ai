# An AI that plays Rami Tunisien

I taught an AI my family's card game with reinforcement learning, and measured how fast it learns on a processor and on a
graphics card.

**[See the page](https://rami-ai.onrender.com)** · **[Play against it](https://rami-game.onrender.com)** (the free server sleeps: the
first visit can take a minute)

![Learning speed: processor 1,029, graphics card in 32-bit 3,977, in 16-bit 7,605 decisions per second](docs/speed.svg)

A graphics card 100 times faster would make the whole training only about twice as fast. About half of the time goes to playing the
rounds, and that runs on the processor. All measurements are in [BENCHMARKS.md](BENCHMARKS.md), also the ones that did not help.

![The portfolio page: a real hand, and the question which card to throw](docs/page.png)

## The game

108 cards, four players, 15 cards in the dealer's hand. You collect runs and sets, and your first ones must be worth 71 points or
more. The lowest score wins. The hard part for an AI: it never sees the other hands, so the same table can need different moves.
The full rules of my family's version are in [RULES.md](RULES.md).

You choose who sits at the table with you:

| Level | The three other players | Rounds won by a simple player in your seat |
|---|---|---|
| Easy | Hand-written rules, with a beginner's mistakes on purpose | 36 % |
| Medium | Hand-written rules | 25 % |
| Hard | The trained AI with my throwing rules | 18 % |

Measured on the same 1,342 deals per level (± 2 to 3 %), with the hand-written player in your seat, not with people.

## Does it play well?

The ruler is a player with fixed rules, written by hand. Points per round against three of them, on 2,400 deals the AI had never
seen (fewer is better):

| Player | Points | Rounds won |
|---|---|---|
| Hand-written rules only | 45.5 | 25.5 % |
| The trained network only | 42.1 | 26.3 % |
| **The network with my throwing rules (online, level Hard)** | **39.2** | **30.8 %** |

- The network is 3.4 ± 1.7 points better than the hand-written player. My rules save another 2.9 ± 1.5 points.
- With four equal players, each would win about 25 % of the rounds.
- I never measured it against people, so I don't claim that it beats them.

**What my rules do:** three trainings in a row (runs 7, 8 and 9) brought no proven gain. So I stopped training and watched it play. It
threw cards it still needed and kept spare ones, like the second of two identical cards. Telling it to throw the spare card first
brought a proven gain, with no training.

## How it works

```mermaid
flowchart TB
  subgraph laptop["My laptop: training"]
    engine["Game engine<br/>12 processes, processor"] -->|"rounds played"| learn["PyTorch learns (PPO)<br/>graphics card, 16-bit"]
    learn -->|"better network"| engine
    learn --> onnx["ONNX file, 0.5 MB"]
  end
  subgraph online["Online: Render"]
    page["Portfolio page<br/>React, static"]
    game["Docker box<br/>FastAPI, engine, network, my rules"]
  end
  onnx -->|"GitHub: tests, then deploy"| game
  visitor(["Visitor"]) --> page
  page -->|"play, ask"| game
  game -->|"question and facts"| cf["Language model<br/>Cloudflare Workers AI"]
```

- **Learning:** the AI plays against itself, older copies, hand-written players and random players, and learns from the results.
- **Network:** a small transformer reads the last moves, and a convolution sees the hand as a grid of suits and values. About 121,000
  parameters.
- **Online:** the box plays with ONNX and does not need PyTorch. An AI move takes about 0.1 seconds on the free server.
- **Fair play:** the server deals the cards and checks every move. The page on the visitor's device can be changed, so it never gets
  the other hands during a round.
- **Assistant:** the page can answer questions about the project. It only gets [one page of facts](rami/facts.md), and the key stays on
  the server.

## What went wrong

| Problem | What I learned |
|---|---|
| All of the first 200 games got stuck: players put cards down too early and could never open. | Opening became one single move. Playing random games found it, not the unit tests. |
| Over 100 tests missed a hole in the rules. | The code was right, my rule file was not. I found it in my first game against the AI. |
| One model looked 5.4 points better. On new deals it was 1.0 ± 2.4. | Choose a model on one set of deals, judge it on another. |
| Playing many games at once should have doubled the speed. It gave 1.1 times. | Measure first: the network was only 25 % of the playing time. |
| A button for testing went online: every player could look at the AIs' cards. | Hiding a button is not enough, the server must refuse. Now only a tester game with a PIN shows them. |
| The assistant printed its instructions when somebody asked for it. | A model can be tricked, so it must never know a secret. |

More in [LOG.md](LOG.md). Every choice, with the other options and the reason, is in [DECISIONS.md](DECISIONS.md).

## Who did what

I wrote the rules, made the decisions, and found the mistakes by playing. [Claude Code](https://claude.com/claude-code) wrote most of
the code, following the contract in [CLAUDE.md](CLAUDE.md).

## Run it

Play on your own computer (needs Docker), then open http://localhost:8080:

```
docker compose up -d --build
```

Tests and training (Python 3.15, for training an NVIDIA graphics card helps). [requirements.txt](requirements.txt) says how to install
PyTorch for the graphics card first:

```
python -m pip install -r requirements.txt
python -m pytest
python -m rami.train
```

| Folder | What is inside |
|---|---|
| `rami/` | Game engine, players, network, training, server |
| `bench/` | The speed measurements |
| `tests/` | Tests for the rules, the training, the server and the assistant |
| `web/` | The game page |
| `site/` | The portfolio page |
