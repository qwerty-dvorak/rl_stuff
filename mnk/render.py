"""Terminal rendering for (m,n,k) games.

Kept dependency-free (plain ANSI escapes) so it works anywhere and is easy to
test. Player 0 is red, player 1 is yellow. For gravity games a 1-indexed column
header is printed (matching human input and the Pons solver convention).
"""

from __future__ import annotations

import sys

RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[91m"
YELLOW = "\033[93m"
DIM = "\033[2m"

_PLAIN = {0: "X", 1: "O", None: "."}


def _disc(kind, color: bool) -> str:
    if not color:
        return _PLAIN[kind]
    return {
        0: RED + "●" + RESET,
        1: YELLOW + "●" + RESET,
        None: DIM + "·" + RESET,
    }[kind]


def board_string(game, state, last_action=None, color: bool = True) -> str:
    """Return a printable multi-line string for ``state``.

    ``last_action`` (a column, gravity games only) adds a ``^`` marker.
    """
    p0, p1 = game.physical_boards(state)
    rows = []
    for r in range(game.height - 1, -1, -1):  # top row first
        cells = []
        for c in range(game.width):
            b = 1 << (c * game.H1 + r)
            kind = 0 if (p0 & b) else (1 if (p1 & b) else None)
            cells.append(_disc(kind, color))
        rows.append(" ".join(cells))
    body = "\n".join(rows)

    if game.gravity:
        header = " ".join(str(c + 1) for c in range(game.width))  # 1-indexed
        parts = [body, (DIM + header + RESET) if color else header]
        if last_action is not None:
            parts.append(" ".join("^" if c == last_action else " " for c in range(game.width)))
        return "\n".join(parts)

    # gravity-off: show 0-indexed column header
    header = " ".join(str(c % 10) for c in range(game.width))
    return body + "\n" + ((DIM + header + RESET) if color else header)


def render(game, state, last_action=None, color: bool = True, stream=sys.stdout) -> None:
    """Print the board followed by a blank line."""
    stream.write(board_string(game, state, last_action, color) + "\n\n")
    stream.flush()
