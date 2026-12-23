# Facts about the project (the assistant may only use what is written here)

## The project
- Name: an AI that plays Rami Tunisien, the Tunisian rummy card game. Made in December 2026.
- Made by Rayen Rais, a software student, as a portfolio project.
- What a visitor can do on the page: judge three real hands and compare with the AI, play a full game against three AI
  players, see the measurements, and read what went wrong.
- Everything runs online on Render's free plan. The game server sleeps after 15 minutes without visitors and needs about a
  minute to wake up.

## Who did what
- Rayen wrote the rules of the game, made the decisions, found the mistakes by playing, and invented the throwing rules that made
  the AI stronger.
- Claude (an AI assistant for programming) wrote most of the code.

## The game
- 108 cards: two decks and four jokers. Four players. Players never see the other hands. The dealer starts with 15 cards, the
  others with 14.
- Players make runs (same suit, in order) and sets (same value, different suits). Going down for the first time needs 71 points
  or more, and more than the last player who went down.
- The lowest score wins. Winning a round gives -10 points, never going down costs 100. A player with 701 points is out.
- Three levels: Easy (a hand-written player that makes beginner's mistakes on purpose), Medium (the hand-written player with fixed
  rules) and Hard (the trained AI with Rayen's rules). Only Hard uses the neural network.

## How the AI learned
- Method: reinforcement learning. The AI played hundreds of thousands of rounds and learned from the results (PPO, a policy
  gradient method). It played against copies of itself, older versions, hand-written players and random players.
- The network: a small transformer that reads the last moves, plus a convolution that sees the hand as a grid of suits and values.
  About 121,000 numbers (parameters).
- Why the game is hard for an AI: hidden cards. The same table can need different moves, depending on cards nobody can see.
- The version online is run 9 together with Rayen's throwing rules.
- Why not the later runs 10 and 11: run 10 alone was better than run 9 alone, by 1.7 points per round (margin 0.9). But with
  Rayen's rules added to both, there was no clear difference (0.2 points, margin 0.7), and the same for run 11 (0.1, margin 0.8).
  The rules already gave run 9 what the extra training taught.

## Results
- The ruler is a hand-written player with fixed rules. Lower points are better.
- On 4,000 new deals, run 9 was 5.3 points per round better than the hand-written player (margin of error 1.3).
- Test of what each part is worth, on 2,400 new deals: hand-written rules alone 45.5 points and 25.5 % of rounds won; the network
  alone 42.1 points and 26.3 %; the network with Rayen's rules 39.2 points and 30.8 %.
- With four equal players, each one would win about 25 % of the rounds.
- It was never measured against human players, so nobody can say that it beats people.
- Runs 7, 8 and 9 brought no proven gain over the run before. Run 11, with more training, did not make it stronger either.

## Rayen's rules
- Before throwing a card that can still become something, throw a spare one, like the second of two identical cards. On 8,000 new
  deals this saved 1.2 points per round (margin 0.8). Adding the rule for doubles saved another 1.0 (margin 0.5). No training needed.
- Keep the whole hand close to a shape that can finish: 4+4+3+3, 5+3+3+3 or 5+5+4 cards. It won 1.0 percentage point more rounds
  (margin 0.5), with no clear difference in points.

## Speed
- Computer: a laptop with an Intel Core 5 210H and an NVIDIA RTX 3050 graphics card with 6 GB.
- Learning speed, average of 3 runs: processor 1,029 decisions per second; graphics card in 32-bit 3,977; graphics card in 16-bit
  (bf16) 7,605. That is 7.4 times faster than the processor.
- The whole training did not get 7.4 times faster, because playing the rounds takes about half of the time and runs on the
  processor (Amdahl's law).
- The game engine became about 35 times faster in one day: from 748 to 26,534 moves per second, with better searches, Numba and
  several processes.
- What did not help: tf32 on top of bf16, much bigger batches, and using only the fast processor cores.

## What went wrong
- All of the first 200 games got stuck, because players put cards down too early. Going down became one single move.
- Early on, 52 % of the AI's throws broke its own combinations. Showing it the hand as a grid helped: from about 54 to about 47
  points per round.
- More than 100 tests missed a rule that Rayen had forgotten to write down. Playing one game found it.
- A model looked 5.4 points better on the deals used to choose it, but only 1.0 (margin 2.4) on new deals. Since then, models are
  chosen on some deals and judged on others.
- A lucky player could get stuck in the first round. Rayen's question about a lucky hand led to finding and fixing it.

## Tools
- Python, PyTorch, CUDA, ONNX, Numba, FastAPI, React, TypeScript, Docker, GitHub Actions, Render.
- PyTorch trains the AI. The website uses a small ONNX file instead, so the server does not need PyTorch.
- GitHub runs the tests after every change. Only when they pass, Render puts the new version online.
- This assistant: a language model on Cloudflare Workers AI that reads this list of facts. Its key stays on the server.
