"""Perfect-play oracle for standard Connect 4, via Pascal Pons's solver.

Connect 4 (7 wide, 6 tall, 4-in-a-row) is *solved*, so we can wrap Pons's C++
solver (``third_party/connect4``) to get, for any position, the exact
game-theoretic value of every move. That gives us two things nothing else can:

* an ``OraclePolicy`` that plays perfectly, and
* a **ground-truth move-match metric** to score any agent you write.

Only the solved game is supported: ``width=7, height=6, k=4, gravity=True``.

Solver protocol (see ``third_party/connect4/main.cpp``)
------------------------------------------------------
The ``c4solver -a`` binary reads one position per line from stdin, where a
position is the string of played columns using **1-indexed** digits (e.g.
``"4453"``), and prints ``<line> s0 s1 ... s6``: one score per column (0-indexed).
``INVALID_MOVE = -1000`` marks a full/unplayable column. A positive score means
the side to move wins (larger = faster win); 0 = draw; negative = loss. The best
move is therefore ``argmax`` over playable columns.

Build the solver first: ``make -C third_party/connect4`` (produces ``c4solver``).
An optional ``7x6.book`` opening book speeds up early positions; without it the
solver is still exact, just slower near the opening.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from agents.base import Policy

_ROOT = Path(__file__).resolve().parent.parent
_SOLVER_DIR = _ROOT / "third_party" / "connect4"
_SOLVER_BIN = _SOLVER_DIR / "c4solver"

INVALID_MOVE = -1000


class OracleUnavailable(RuntimeError):
    """Raised when the solver binary is missing or the board is non-standard."""


def solver_built(solver_bin: Path = _SOLVER_BIN) -> bool:
    return Path(solver_bin).exists()


class Connect4Oracle:
    """Persistent wrapper around a ``c4solver -a`` subprocess.

    Args:
        weak: use the weak solver (``-w``). It still plays perfectly (win/draw/
            loss) and is much faster, but its scores are only signs, so it is a
            coarser target for the strict move-match metric. Default False.
        book: path to an opening book; None to run without one.
    """

    def __init__(self, weak: bool = False, book=None,
                 solver_bin: Path = _SOLVER_BIN, solver_dir: Path = _SOLVER_DIR):
        self.solver_bin = Path(solver_bin)
        self.solver_dir = Path(solver_dir)
        self.weak = weak
        self.book = book
        self._proc = None
        if not self.solver_bin.exists():
            raise OracleUnavailable(
                f"solver binary not found at {self.solver_bin}; "
                f"build it with `make -C {self.solver_dir}`"
            )

    # --------------------------------------------------------------- process
    def _ensure(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        args = [str(self.solver_bin), "-a"]
        if self.weak:
            args.append("-w")
        if self.book:
            args += ["-b", str(self.book)]
        self._proc = subprocess.Popen(
            args,
            cwd=str(self.solver_dir),  # so a default "7x6.book" is found if present
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def analyze_sequence(self, move_seq: str) -> list[int]:
        """Per-column scores for a position given as a 1-indexed move string."""
        self._ensure()
        self._proc.stdin.write(move_seq + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise OracleUnavailable("solver produced no output (crashed?)")
        toks = line.split()
        # The line echoes the input (absent for the empty position) then 7 scores;
        # taking the last 7 tokens is robust to that leading echo.
        if len(toks) < 7:
            raise ValueError(f"unexpected solver output: {line!r}")
        return [int(t) for t in toks[-7:]]

    # ----------------------------------------------------------- state-based
    def scores(self, game, state) -> list[int]:
        """Per-column scores for a ``State`` (standard Connect 4 only)."""
        _check_standard(game)
        return self.analyze_sequence(_reconstruct_sequence(game, state))

    def best_move(self, game, state) -> int:
        """Optimal column for ``state`` (center-preferring deterministic tie-break)."""
        return _argmax_center(self.scores(game, state), game.width)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None

    def __del__(self):
        self.close()


class OraclePolicy(Policy):
    """A ``Policy`` that plays perfect Connect 4 by querying ``Connect4Oracle``."""

    name = "oracle"

    def __init__(self, oracle: Connect4Oracle | None = None, **kwargs):
        self.oracle = oracle if oracle is not None else Connect4Oracle(**kwargs)

    def select(self, game, state, rng) -> int:
        return self.oracle.best_move(game, state)


# --------------------------------------------------------------------- metric
def move_match_rate(oracle: Connect4Oracle, game, policy, states, rng,
                    mode: str = "value") -> float:
    """Fraction of ``states`` where ``policy`` picks an optimal move.

    mode="value" (default): a move is correct if it preserves the game-theoretic
    outcome (a win stays a win, a draw a draw, a loss a loss). This is the
    forgiving, meaningful target for RL agents.

    mode="strict": correct only if the move ties the maximal score (the exact
    best move, e.g. the *fastest* win). Requires the strong solver.
    """
    correct = 0
    total = 0
    for s in states:
        if game.is_terminal(s):
            continue
        scores = oracle.scores(game, s)
        action = policy.select(game, s, rng)
        best = max(scores)
        chosen = scores[action]
        if mode == "strict":
            good = chosen == best
        else:
            good = _sign(chosen) == _sign(best)
        correct += int(good)
        total += 1
    return correct / total if total else float("nan")


# --------------------------------------------------------------------- helpers
def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def _check_standard(game) -> None:
    if not (game.width == 7 and game.height == 6 and game.k == 4 and game.gravity):
        raise OracleUnavailable(
            "oracle only supports standard Connect 4 (width=7, height=6, k=4, gravity=True); "
            f"got {game!r}"
        )


def _argmax_center(scores: list[int], width: int) -> int:
    """Argmax over columns; ties broken toward the center, then lowest index."""
    best = max(scores)
    center = (width - 1) / 2
    candidates = [c for c, sc in enumerate(scores) if sc == best]
    return min(candidates, key=lambda c: (abs(c - center), c))


def _reconstruct_sequence(game, state) -> str:
    """Build a legal 1-indexed move string that reproduces ``state``.

    ``State`` stores only the board (not the move history), so we reconstruct
    *some* legal play order that yields it. Any order works as the solver input
    as long as moves alternate correctly; since a queried (non-terminal)
    position contains no 4-in-a-row, no intermediate order can create a
    premature win. A short backtracking search finds a valid order.
    """
    p0, p1 = game.physical_boards(state)
    H1 = game.H1
    stacks: list[list[int]] = [[] for _ in range(game.width)]
    for c in range(game.width):
        base = c * H1
        for r in range(game.height):
            b = 1 << (base + r)
            if p0 & b:
                stacks[c].append(0)
            elif p1 & b:
                stacks[c].append(1)
            else:
                break  # gravity: nothing above an empty cell
    total = sum(len(s) for s in stacks)
    ptr = [0] * game.width
    seq: list[int] = []

    def backtrack(turn: int) -> bool:
        if turn == total:
            return True
        want = turn & 1  # player 0 plays on even plies
        for c in range(game.width):
            if ptr[c] < len(stacks[c]) and stacks[c][ptr[c]] == want:
                ptr[c] += 1
                seq.append(c)
                if backtrack(turn + 1):
                    return True
                ptr[c] -= 1
                seq.pop()
        return False

    if not backtrack(0):
        raise ValueError("state is not reachable by legal alternating play")
    return "".join(chr(ord("1") + c) for c in seq)
