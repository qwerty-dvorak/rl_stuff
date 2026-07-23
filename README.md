# c4 — an (m,n,k) game environment for learning RL from scratch

**Project #1 of a multi-project RL learning track.** The deliberately-easiest
case: a *solved*, two-player, perfect-information game (Connect 4 = the `(7,6,4)`
m,n,k-game) with a ground-truth **perfect-play oracle**.

This repository is **scaffolding only**. You write every learning and search
algorithm yourself — that's the whole point. What's here:

- a fast, correct **(m,n,k) game** (Connect 4 *and* tic-tac-toe / gomoku),
- a shared **`Policy`** interface so humans, agents, and the oracle interchange,
- the **Pascal Pons perfect oracle** wired in as ground truth,
- **deterministic/reproducible** running (seeds, run manifests, `uv.lock`),
- environment **tests**, and a **learning resource pack** in `docs/`.

What's **not** here (yours to build): tabular TD, DQN, policy gradient, alpha-beta,
MCTS, AlphaZero. Start with [`docs/CURRICULUM.md`](docs/CURRICULUM.md).

---

## Setup

Requires [`uv`](https://docs.astral.sh/uv/), plus `g++`/`make` for the oracle.

```bash
git clone --recurse-submodules <this-repo> && cd c4
# (if you already cloned without submodules:)
git submodule update --init --recursive

uv sync                          # create the venv from uv.lock
make -C third_party/connect4     # build the perfect-play oracle (c4solver)
uv run pytest -q -m "not slow"   # verify the environment

# Recommended: the opening book (~33 MB, gitignored) makes the oracle instant.
# Without it, solving an opening position takes minutes; with it, a whole game
# is sub-second. c4solver auto-loads third_party/connect4/7x6.book.
gh release download book -R PascalPons/connect4 --pattern "7x6.book" --dir third_party/connect4
# no gh? -> curl -L -o third_party/connect4/7x6.book \
#             https://github.com/PascalPons/connect4/releases/download/book/7x6.book
```

## Play

```bash
uv run play.py --p1 human  --p2 oracle             # you vs perfect play (you lose)
uv run play.py --p1 random --p2 oracle --seed 0    # watch one game
uv run play.py --p1 random --p2 random --games 200 # tournament summary
uv run play.py --m 9 --n 8 --k 5 --p1 human --p2 random   # a different (m,n,k)
```

The oracle supports **standard Connect 4 only** (`7,6,4`, the solved game). For
interactive play, install the opening book (see Setup) — without it, the first
move alone takes minutes. With the book a full game is sub-second, and the oracle
opens in the center and never loses. See [`docs/ENV_API.md`](docs/ENV_API.md) for
the oracle's other role: a ground-truth move-match metric for the agents you build.

## Where to go

- [`docs/CURRICULUM.md`](docs/CURRICULUM.md) — the ordered milestones you implement,
  each with the theory to derive and how to test it against this scaffolding.
- [`docs/ENV_API.md`](docs/ENV_API.md) — the API reference and where your code plugs in.
- [`docs/RESOURCES.md`](docs/RESOURCES.md) — curated reading, mapped to milestones.

## Layout

```
mnk/     game.py (MNKGame + State), bitboard.py, render.py
agents/  base.py (Policy), random_policy.py, human_policy.py   # + YOUR agents
eval/    oracle.py (perfect oracle + move-match), referee.py (play/arena), manifest.py
play.py  human/agent CLI
docs/    CURRICULUM · ENV_API · RESOURCES
tests/   env correctness + determinism (+ 'slow' oracle checks)
third_party/connect4/   Pascal Pons's solver (git submodule, pinned)
```

Reproducibility: the env is deterministic given actions; all randomness comes from
one seeded `numpy` Generator threaded through the referee. `uv.lock` pins exact
dependency versions and the submodule pins the solver commit, so a run reproduces
down to its dependencies. Write a manifest (`eval.manifest`) per experiment.
