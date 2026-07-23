# Curriculum — RL from scratch, in depth

You write **all** of the learning and search code. This scaffolding gives you a
correct environment, a perfect oracle, deterministic running, and a scoreboard —
so at every step you can *measure* whether the thing you built actually learned.

Each milestone is an independent win. For each you'll find: the **concept**, the
**equation to derive yourself** (don't just copy it — derive it), **what to build**
(always as a `Policy` subclass), and **how to test it** with the tools here.

A recurring discipline: **decouple**. Before blaming your RL loop, prove the
plumbing works — a net that can *supervised-fit* the oracle validates your
encoding, network, and training loop, so any later failure is isolated to RL.

> Notation: `s` state, `a` action, `r` reward, `γ` discount (use `γ=1` — games are
> short and episodic), `π` policy, `V`/`Q` value functions, `θ` parameters.

---

## Milestone 0 — Orientation (already built; run it)

Before writing anything, get calibrated on the scoreboard:

```bash
uv run play.py --p1 random --p2 random --games 500     # baseline: ~50/50
uv run play.py --p1 human  --p2 oracle                  # feel perfect play
uv run pytest -q -m "not slow"                          # the env is trusted
```

Read `docs/ENV_API.md`. Understand `arena`, `move_match_rate`, and `encode`.
Everything below is measured with these.

---

## Milestone 1 — Tabular self-play on tic-tac-toe (3,3,3)

**Why first:** tic-tac-toe has ~5,478 states, so you can use an exact table — **no
function approximation**. That isolates the pure RL logic and lets you *feel* the
one lesson that shapes the whole project: **self-play is non-stationary** (your
opponent, being you, keeps changing).

**Concept:** temporal-difference learning. Derive the **Bellman expectation
equation** and the **TD(0) update**:

```
V(s)  = E[ r + γ V(s') ]                         (Bellman)
V(s) <- V(s) + α [ r + γ V(s') − V(s) ]           (TD(0))
Q(s,a) <- Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]   (Q-learning)
```

Work out *why* the bracket (the TD error) is a sample of "how surprised I was."

**Build:** `MNKGame(3,3,3, gravity=False)`. A `TabularPolicy(Policy)` backed by a
`dict` keyed by `state` (it's hashable!) — remember to handle the two-player sign
(value is from the mover's perspective; the opponent's good state is your bad one).
Train by self-play with ε-greedy exploration. Key subtlety to reason about: whose
value do you back up, and with what sign, across the turn boundary.

**Test:**
- `arena(ttt, your_agent, RandomPolicy(), 1000, seed=0)` → should crush random.
- A perfect tic-tac-toe player **never loses**: `arena` vs itself and vs a shallow
  search should show 0 losses once converged.
- Plot the value of the empty board over training — it should approach a draw.

**Gotchas:** exploration schedule; learning both sides; sign conventions at the
turn boundary. If it won't converge, shrink α and lengthen exploration.

---

## Milestone 2 — DQN on Connect 4

**Concept:** replace the table with a neural net `Q_θ(s,·)` because Connect 4 has
~4.5×10¹² states. Derive the **DQN loss** from the Bellman optimality target:

```
L(θ) = E_(s,a,r,s') [ ( y − Q_θ(s,a) )² ],   y = r + γ max_a' Q_θ⁻(s',a')
```

Understand *why* you need the two stabilizers — a **replay buffer** (breaks
correlation) and a **target network** `θ⁻` (stops the target chasing itself) — and
read about the **deadly triad** (bootstrapping + off-policy + function
approximation).

**Build:** a fully-convolutional `Q_θ` fed by `game.encode(s)` (keep it conv-only —
see Milestone 7). A `DQNPolicy` that argmaxes Q over `legal_actions` (mask illegal
moves!). Train by self-play into a replay buffer. For a two-player game, be
explicit about opponent handling (self-play vs frozen-opponent) and the value sign.

**Test:**
- **Decouple first:** can the net *supervised-fit* the oracle? Build a dataset of
  `(encode(s), oracle.scores(game, s))` on positions that solve fast and regress to
  it. High fit ⇒ your net + pipeline are correct.
- `arena` vs random and vs your tabular/search baselines; track **Elo over
  training** and `move_match_rate(orc, game, agent, states, rng)` vs the oracle.

**Honest expectation:** DQN on a two-player game is finicky and tends to plateau
below search-based self-play. That's the point — it motivates Milestones 5–6.

---

## Milestone 3 — Policy gradient → A2C

**Concept:** optimize a parameterized **policy** `π_θ(a|s)` directly. Derive the
**policy-gradient theorem** (the log-derivative trick):

```
∇_θ J(θ) = E_π [ ∇_θ log π_θ(a|s) · G_t ]        (REINFORCE)
         = E_π [ ∇_θ log π_θ(a|s) · ( G_t − b(s) ) ]   (with a baseline)
         ≈ E_π [ ∇_θ log π_θ(a|s) · A(s,a) ]     (actor-critic, A = advantage)
```

Derive *why* subtracting a state-dependent baseline `b(s)` (e.g. `V(s)`) leaves the
gradient unbiased but slashes its variance — the crux of why A2C beats REINFORCE.

**Build:** a conv policy head + a value head (shared trunk) → `A2CPolicy`. Sample
actions from `π_θ` over legal moves during training; act greedily at eval. Self-play.

**Test:** same battery — vs random, vs baselines, Elo curve, move-match vs oracle.
Compare REINFORCE vs +baseline vs A2C on **learning-curve variance**; you should
*see* the variance reduction you derived.

---

## Milestone 4 — Alpha-beta search (your first strong player)

**Concept:** exact game-tree search. This is *not* learning, but it (a) gives a
strong, tunable baseline you built yourself, and (b) is the **mental model MCTS
extends**. Derive **minimax** and the **alpha-beta pruning** bound (why a branch
with value ≤ α or ≥ β can be cut). Add a depth limit + a heuristic evaluation for
non-terminal leaves.

**Build:** `AlphaBetaPolicy(depth, eval_fn)`. Reuse `State` immutability (no undo)
and its hashability for a **transposition table**. Move ordering (center-first)
dramatically improves pruning — the same idea Pons's solver uses.

**Test:**
- Depth ladder: `arena(depth=d1, depth=d2)` should climb monotonically with depth.
- `move_match_rate` vs the oracle at increasing depth — a great sanity curve.
- Deep alpha-beta on standard Connect 4 approaches the solver on fast positions.

---

## Milestone 5 & 6 — MCTS, then AlphaZero-lite (the payoff)

**Concept (MCTS):** build a search tree by repeatedly **select → expand → evaluate
→ backup**. Derive the **UCT / PUCT** selection rule and why it balances
exploration and exploitation:

```
a* = argmax_a [ Q(s,a) + c_puct · P(s,a) · √(Σ_b N(s,b)) / (1 + N(s,a)) ]
```

**Concept (AlphaZero-lite):** replace random rollouts with a **net** that outputs a
policy prior `P(s,·)` and a value `V(s)`; train that net on its **own** search.
Targets: policy = normalized visit counts `π(a) ∝ N(s,a)^{1/τ}`, value = the game
outcome `z`. Loss:

```
L = (z − V_θ(s))²  −  π · log P_θ(s)  +  λ‖θ‖²
```

Understand **Dirichlet root noise** (forces exploration in self-play) and the
**temperature** schedule (explore early in a game, exploit late).

**Build:** `MCTSPolicy` (net-guided PUCT) and a self-play loop: generate games
(parallelize across CPU cores) → replay buffer → train net → **evaluate the
candidate vs the current best in `arena`, promote if it wins by a margin**. The
immutable `State` + fast bitboard `step` make the tree cheap.

**Test:** the **sims-per-move vs strength** curve (more search ⇒ stronger — the
signature AlphaZero result); rising Elo and `move_match_rate` vs the oracle over
generations; eventually a strong-amateur bot on CPU alone.

**CPU-realistic:** a small net (a few residual blocks, 32–64 channels) with modest
sims/move reaches strong play over hours-to-days of self-play. Keep it small.

---

## Milestone 7 — Generalization study (the interesting question)

Your original question: does a Connect-4 agent generalize to other dimensions?
Because the fully-conv net (Milestones 2–6, fed by `encode`) accepts any board
size, you can actually run the experiment — **but split it into two axes and vary
one at a time**:

- **Board size `(m,n)`, same `k=4`:** train on `(7,6,4)`, evaluate **zero-shot** on
  `(9,8,4)`, `(8,7,4)`, `(6,5,4)` — both directions (small→big and big→small).
  Metric: Elo / win-rate vs baselines *on that board* (no oracle exists off the
  standard game). **Expectation:** transfers reasonably — same local tactics.
- **Win length `k` (4→5):** evaluate the `k=4` net on `(7,6,5)`, etc.
  **Expectation:** degrades clearly — `k=5` is a genuinely different game with
  different strategy. **This negative result is a headline finding, not a bug.**
- **Optional:** fine-tune on the target dimension and measure the sample-efficiency
  gain from transfer vs training from scratch (transfer learning, quantified).

**Deliver:** a table + plots separating "board size generalizes / win length
doesn't." That is the honest answer to the question you started with.

---

## After this project

This was **project #1** — deliberately the easiest case (solved, two-player,
perfect information, oracle available). See `docs/RESOURCES.md` for where the RL
track gets harder next.
