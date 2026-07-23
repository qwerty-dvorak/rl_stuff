"""The (m,n,k) game environment.

``MNKGame`` is a single class that plays both:

* **gravity on**  -> Connect-4-style games; an *action* is a **column** in
  ``[0, width)`` and the stone falls to the lowest empty row.
* **gravity off** -> tic-tac-toe / gomoku; an *action* is a **cell index** in
  ``[0, width*height)`` where ``index = row * width + col`` (row 0 = bottom).

The environment is a pure function of (state, action): ``step`` returns a brand
new immutable ``State``, so search agents can hold references to many states
without any cloning or undo bookkeeping.

Reward convention (zero-sum, from the mover's perspective): ``+1`` if the move
just played wins, else ``0``. You never lose on your *own* move in these games,
so ``step`` never returns ``-1``; the loser's ``-1`` is something your training
loop assigns from the final outcome (``game.winner``). The referee only *reports*
the winner -- it does not hand out rewards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bitboard import (
    bit,
    board_mask,
    bottom_bit,
    column_mask,
    is_win,
    top_playable_bit,
)


@dataclass(frozen=True)
class State:
    """Immutable game state.

    Attributes:
        cur: bitboard of the player **to move**.
        opp: bitboard of the other player.
        moves: number of plies played so far (0 at the start).

    The state is board-defined and hashable, so it works directly as a
    transposition-table key. The physical player to move is ``moves & 1``
    (player 0 moves first).
    """

    cur: int
    opp: int
    moves: int


class MNKGame:
    """An (m,n,k) game. Defaults are standard Connect 4: (7, 6, 4), gravity on."""

    def __init__(self, width: int = 7, height: int = 6, k: int = 4, gravity: bool = True):
        if width < 1 or height < 1 or k < 1:
            raise ValueError("width, height, k must all be >= 1")
        self.width = width
        self.height = height
        self.k = k
        self.gravity = gravity
        self.H1 = height + 1
        self.n_cells = width * height

        # Precomputed masks (per game, reused across states).
        self._bottom = [bottom_bit(c, self.H1) for c in range(width)]
        self._top = [top_playable_bit(c, height, self.H1) for c in range(width)]
        self._colmask = [column_mask(c, height, self.H1) for c in range(width)]
        self._board_mask = board_mask(width, height, self.H1)
        # For gravity-off games: bit for each flat cell action a = row*width + col.
        self._cellbit = [bit(a % width, a // width, self.H1) for a in range(self.n_cells)]

    # ------------------------------------------------------------------ core
    def reset(self) -> State:
        """Return the empty starting state (player 0 to move)."""
        return State(cur=0, opp=0, moves=0)

    def current_player(self, s: State) -> int:
        """Physical id (0 or 1) of the player to move; player 0 moves first."""
        return s.moves & 1

    def clone(self, s: State) -> State:
        """States are immutable, so a clone is the state itself."""
        return s

    def legal_actions(self, s: State) -> list[int]:
        """Legal actions: columns (gravity) or empty cell indices (no gravity)."""
        mask = s.cur | s.opp
        if self.gravity:
            return [c for c in range(self.width) if not (mask & self._top[c])]
        return [a for a in range(self.n_cells) if not (mask & self._cellbit[a])]

    def _move_bit(self, s: State, action: int) -> int:
        """Bitboard mask of the cell that playing ``action`` would occupy."""
        mask = s.cur | s.opp
        if self.gravity:
            if not (0 <= action < self.width):
                raise ValueError(f"column {action} out of range")
            # Adding the column's bottom bit carries up to the first empty cell;
            # masking with the column keeps exactly that bit (0 if column full).
            return (mask + self._bottom[action]) & self._colmask[action]
        if not (0 <= action < self.n_cells):
            raise ValueError(f"cell {action} out of range")
        return self._cellbit[action]

    def step(self, s: State, action: int):
        """Apply ``action``. Returns ``(next_state, reward, done, info)``.

        ``reward`` is +1 if this move wins else 0 (mover's perspective).
        ``info`` has keys ``winner`` (physical id or None), ``draw`` (bool) and
        ``move_bit`` (the placed cell mask).
        """
        mb = self._move_bit(s, action)
        if mb == 0 or (mb & (s.cur | s.opp)):
            raise ValueError(f"illegal action {action} in state with {s.moves} moves")

        mover_board = s.cur | mb
        won = is_win(mover_board, self.k, self.H1)
        n_moves = s.moves + 1
        done = won or n_moves == self.n_cells
        reward = 1.0 if won else 0.0
        # After the move it is the other player's turn: their board becomes `cur`.
        nxt = State(cur=s.opp, opp=mover_board, moves=n_moves)
        info = {
            "winner": (s.moves & 1) if won else None,
            "draw": done and not won,
            "move_bit": mb,
        }
        return nxt, reward, done, info

    # ------------------------------------------------------------- terminal
    def winner(self, s: State):
        """Physical id of the winner, or None (draw or non-terminal).

        Only the last mover (whose stones are ``s.opp``) can have just won.
        """
        if s.moves > 0 and is_win(s.opp, self.k, self.H1):
            return (s.moves - 1) & 1
        return None

    def is_terminal(self, s: State) -> bool:
        return self.winner(s) is not None or s.moves == self.n_cells

    # -------------------------------------------------------------- helpers
    def physical_boards(self, s: State) -> tuple[int, int]:
        """Return ``(p0_bitboard, p1_bitboard)`` regardless of whose turn it is."""
        if s.moves & 1:  # player 1 to move -> cur is p1
            return s.opp, s.cur
        return s.cur, s.opp

    def encode(self, s: State) -> np.ndarray:
        """Observation tensor of shape ``(3, height, width)`` (float32).

        Planes, always from the **current player's** perspective:
            0. current player's stones
            1. opponent's stones
            2. side-to-move constant (all 1.0 if player 0 is to move else 0.0)

        ``plane[r, c]`` is board cell ``(col=c, row=r)`` with **row 0 = bottom**.
        The shape follows ``(height, width)`` with no flattening, so a fully
        convolutional net trained here can also run on a different board size.
        """
        H, W = self.height, self.width
        own = np.zeros((H, W), dtype=np.float32)
        opp = np.zeros((H, W), dtype=np.float32)
        for c in range(W):
            base = c * self.H1
            for r in range(H):
                b = 1 << (base + r)
                if s.cur & b:
                    own[r, c] = 1.0
                elif s.opp & b:
                    opp[r, c] = 1.0
        side = np.full((H, W), 1.0 if self.current_player(s) == 0 else 0.0, dtype=np.float32)
        return np.stack([own, opp, side], axis=0)

    def __repr__(self) -> str:
        g = "gravity" if self.gravity else "flat"
        return f"MNKGame({self.width}x{self.height}, k={self.k}, {g})"
