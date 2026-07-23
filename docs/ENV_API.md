# Environment API — where your code plugs in

This is the reference for the scaffolding. The one thing to internalize: **every
mover is a `Policy`**. Humans, the random baseline, the perfect oracle, and every
agent you write are the same interface, so they are freely interchangeable in
games, arenas, and evaluation.

---

## 1. The game: `mnk.game.MNKGame`

```python
from mnk.game import MNKGame, State
game = MNKGame(width=7, height=6, k=4, gravity=True)   # standard Connect 4
```

One class covers two families:

| `gravity` | Game family        | An *action* is …                                  |
|-----------|--------------------|---------------------------------------------------|
| `True`    | Connect 4          | a **column** `0..width-1`; the stone falls        |
| `False`   | tic-tac-toe/gomoku | a **cell index** `0..width*height-1` (`row*width+col`, row 0 = bottom) |

### State

`State` is a **frozen** dataclass `(cur, opp, moves)`:

- `cur` — bitboard of the player **to move**
- `opp` — bitboard of the other player
- `moves` — plies played (player 0 moves first, so the mover is `moves & 1`)

It is immutable and hashable, so it works directly as a **transposition-table
key**, and `step` returns a brand-new state — no cloning or undo needed in search.

### Methods (the seam)

```python
s = game.reset()                       # empty starting State
game.legal_actions(s)   -> list[int]   # columns or cell indices
game.step(s, action)    -> (next_state, reward, done, info)
game.current_player(s)  -> 0 | 1
game.winner(s)          -> 0 | 1 | None
game.is_terminal(s)     -> bool
game.clone(s)           -> State       # immutable → returns s
game.encode(s)          -> np.ndarray  # (3, height, width) float32
game.physical_boards(s) -> (p0, p1)    # bitboards by fixed player id
```

**Reward** (zero-sum, mover's perspective): `+1` if the move just played wins,
else `0`. You never lose on your own move here, so `step` never returns `-1`. The
loser's `-1` is something **your training loop** derives from `game.winner(s)` at
the end of the game — the referee only reports the winner, it does not emit rewards.

**`encode`** returns 3 planes — *your stones*, *opponent's stones*, *side-to-move* —
shaped `(3, height, width)` with **no flattening**. That is deliberate: a fully
convolutional net trained on `(7,6)` can then also run on `(9,8)`. Don't add a
`Flatten → Linear` head if you want board-size generalization to be testable.

---

## 2. The mover interface: `agents.base.Policy`

```python
from agents.base import Policy

class MyAgent(Policy):
    name = "my-agent"
    def select(self, game, state, rng) -> int:
        # rng is a numpy Generator — the ONLY source of randomness you may use
        return some_legal_action
```

Determinism rule: draw **all** randomness from the passed `rng`. Never call the
global `random`/`np.random` functions — that breaks reproducible runs.

Provided plugs: `RandomPolicy`, `HumanPolicy` (in `agents/`), and `OraclePolicy`
(in `eval/oracle.py`). Register your own in `play.py`'s `make_policy` to play it
from the CLI.

---

## 3. The oracle: `eval.oracle`

Perfect play for **standard Connect 4 only** (`7,6,4`, gravity), via Pascal Pons's
solver. Build it once: `make -C third_party/connect4`.

```python
from eval.oracle import Connect4Oracle, OraclePolicy, move_match_rate

orc = Connect4Oracle(weak=False)     # weak=True is faster, still perfect outcome
orc.scores(game, state)  -> list[int]   # per-column game-theoretic value
orc.best_move(game, state) -> int

# Ground-truth metric for YOUR agent:
rate = move_match_rate(orc, game, my_agent, states, rng, mode="value")
```

`mode="value"` counts a move correct if it preserves the outcome (win stays win,
draw a draw); `mode="strict"` requires the exact best move. This is your headline
number: *"what fraction of positions does my agent play optimally?"*

> **Get the opening book for interactive play.** Without it, solving a *balanced /
> opening* position takes minutes (measured: >8 min for the first move) — so
> `human vs oracle` from move 1 is unusable. With the book, a whole game is
> instant (measured: an oracle-vs-random game in ~0.5 s). Download it once into the
> solver directory (it is gitignored, ~33 MB):
>
> ```bash
> gh release download book -R PascalPons/connect4 --pattern "7x6.book" \
>    --dir third_party/connect4        # or: curl -L -o third_party/connect4/7x6.book \
>    #   https://github.com/PascalPons/connect4/releases/download/book/7x6.book
> ```
>
> `c4solver` auto-loads `third_party/connect4/7x6.book`. **Without the book**, the
> oracle is still exact — use it for the `move_match_rate` metric on non-opening
> positions (fast), or pass `weak=True` for coarser-but-faster solves.

---

## 4. Running games: `eval.referee`

```python
from eval.referee import play_game, arena
import numpy as np

result = play_game(game, p0, p1, np.random.default_rng(0))   # one game
result.winner, result.moves

summary = arena(game, my_agent, RandomPolicy(), n_games=200, seed=0)  # W/D/L
summary.win_rate(), summary.score()
```

`arena` alternates who moves first and threads one seeded `rng` through
everything, so `(game, policies, seed)` fully determines the match.

---

## 5. Reproducibility: `eval.manifest`

```python
from eval.manifest import seed_everything, make_manifest, write_manifest
rng = seed_everything(123)                       # returns the Generator to thread
m = make_manifest(seed=123, config={"lr": 1e-3}) # + git hash + uv.lock hash + time
write_manifest("runs/exp1/manifest.json", m)
```

Same seed + same config + same commit (+ same `uv.lock`, + pinned Pons submodule)
→ identical results. Write a manifest for every experiment you run.

---

## 6. The CLI: `play.py`

```bash
uv run play.py --p1 human  --p2 oracle             # you vs perfect play
uv run play.py --p1 random --p2 oracle --seed 0    # watch one game
uv run play.py --p1 random --p2 random --games 200 # tournament summary
uv run play.py --m 9 --n 8 --k 5 --p1 human --p2 random   # a different (m,n,k)
```

To pit an agent you wrote, import it in `make_policy` and pass `--p1 my-agent`.
