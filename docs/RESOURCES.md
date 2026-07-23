# Resources — a curated, in-depth reading path

Pointers, mapped to the milestones in `docs/CURRICULUM.md`. The goal is *depth*:
derive the equations yourself, then implement, then measure against the oracle.

## Primary spine

- **Sutton & Barto, _Reinforcement Learning: An Introduction_ (2nd ed.)** — the
  canonical text, free online (incompleteideas.net/book/the-book.html).
  - Ch. 3 — MDPs, returns, the Bellman equations → *Milestone 1*
  - Ch. 4 — dynamic programming (policy/value iteration) → *background for 1*
  - Ch. 5–6 — Monte-Carlo and **TD learning**, Q-learning, Sarsa → *Milestone 1–2*
  - Ch. 9–11 — **function approximation** and the deadly triad → *Milestone 2*
  - Ch. 13 — **policy-gradient** methods, the theorem, actor-critic → *Milestone 3*
- **OpenAI Spinning Up in Deep RL** (spinningup.openai.com) — clean derivations and
  reference implementations for VPG/DQN/A2C; read its "Intro to Policy Optimization"
  alongside Ch. 13 → *Milestones 2–3*.

## Search and self-play

- **Minimax / alpha-beta** — any AI textbook (Russell & Norvig, ch. on adversarial
  search) or the chessprogramming.org wiki (alpha-beta, transposition tables, move
  ordering) → *Milestone 4*.
- **Browne et al., "A Survey of MCTS Methods" (2012)** — the reference for MCTS and
  UCT → *Milestone 5*.
- **Silver et al., "Mastering the game of Go without human knowledge" (AlphaGo
  Zero, 2017)** and **"A general reinforcement learning algorithm…" (AlphaZero,
  2018)** — read *after* you've built alpha-beta and MCTS, so the pieces click →
  *Milestone 6*.
- **Surag Nair, "A Simple Alpha(Go) Zero Tutorial"** and the `alpha-zero-general`
  repo — a minimal AlphaZero framing to compare your design against (read for
  *ideas*, then write your own) → *Milestone 6*.

## The oracle (Connect 4 specifically)

- **Pascal Pons, "Solving Connect 4" tutorial** (blog.gamesolver.org) — the
  step-by-step behind `third_party/connect4`: the bitboard encoding (which
  `mnk/bitboard.py` generalizes), negamax + alpha-beta, transposition tables, and
  the opening book. Read it to understand the tool you're scoring yourself against.
- **Opening book (recommended):** the solver is slow on balanced/opening positions
  without a `7x6.book` (measured: >8 min for the first move; unusable interactively).
  With it, a full game is sub-second. Download the official book once (~33 MB,
  gitignored) into the solver directory, where `c4solver` auto-loads it:

  ```bash
  gh release download book -R PascalPons/connect4 --pattern "7x6.book" --dir third_party/connect4
  # or: curl -L -o third_party/connect4/7x6.book \
  #       https://github.com/PascalPons/connect4/releases/download/book/7x6.book
  ```

  A 6 MB `7x6_small.book` also exists. To point the oracle at a book elsewhere,
  pass `Connect4Oracle(book="path/to/7x6.book")`. Without any book the oracle is
  still exact — use it for the move-match metric on non-opening positions, or
  `weak=True` for faster coarse solves.

## On the generalization question (be honest)

Framing to keep in mind (see `docs/CURRICULUM.md`, Milestone 7): "generalize from
(7,6,4) to (9,8,5)" changes **two** things at once. Study them separately.

- **Board size** `(m,n)`: a fully-convolutional value/policy net is *translation-
  and size-agnostic* by construction, so local tactics (threats, forks) plausibly
  transfer. This is the clean, positive experiment.
- **Win length** `k`: changing `k` changes the game's strategy, not just its size;
  expect poor transfer. Reporting *how much* it degrades — and reasoning about why —
  is a real result, not a failure. Background: the theory of **m,n,k-games** (which
  are drawn/won under perfect play for which parameters) is a nice rabbit hole.

## Project #1 of N — what gets harder next

This project was the *easiest* case on purpose: a **solved**, two-player,
perfect-information game with a **ground-truth oracle**. Real RL loses those
crutches one at a time. Natural next projects:

- **No oracle / unsolved game** — you can no longer measure optimality directly;
  you lean entirely on self-play Elo and held-out opponents.
- **Single-agent control (MDPs)** — classic Gymnasium environments (CartPole →
  LunarLander → MuJoCo): the DQN/PPO ladder in its native habitat, with reward
  shaping and continuous action spaces.
- **Imperfect information** — poker-like games; MCTS assumptions break, and you meet
  regret minimization (CFR) and information sets.
- **Larger/continuous action & observation spaces** — where representation learning
  and sample efficiency start to dominate.

Carry forward the habits this project builds: a trusted environment, deterministic
runs, a scoreboard before you train, and decoupled debugging.
