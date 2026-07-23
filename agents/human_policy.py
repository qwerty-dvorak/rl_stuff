"""Interactive human policy: renders the board and reads a move from stdin."""

from __future__ import annotations

from mnk.render import render

from .base import Policy


class HumanPolicy(Policy):
    """Prompt a human for a move on the terminal.

    Gravity games: type a 1-indexed column (matching the printed header).
    Gravity-off games: type ``row col`` (0-indexed) or a single flat cell index.
    """

    name = "human"

    def __init__(self, input_fn=input, color: bool = True):
        self._input = input_fn
        self.color = color

    def select(self, game, state, rng) -> int:
        legal = game.legal_actions(state)
        render(game, state, color=self.color)
        player = game.current_player(state)
        if game.gravity:
            hint = f"column 1-{game.width}"
        else:
            hint = "'row col' (0-indexed) or a cell index"
        while True:
            try:
                raw = self._input(f"Player {player} ({'X' if player == 0 else 'O'}), move [{hint}]: ").strip()
            except EOFError:
                raise KeyboardInterrupt("input closed") from None
            action = self._parse(game, raw)
            if action is not None and action in legal:
                return action
            print(f"  invalid; legal actions: {self._pretty(game, legal)}")

    def _parse(self, game, raw: str):
        try:
            if game.gravity:
                return int(raw) - 1  # human types 1-indexed columns
            parts = raw.split()
            if len(parts) == 2:
                row, col = int(parts[0]), int(parts[1])
                return row * game.width + col
            return int(raw)
        except ValueError:
            return None

    def _pretty(self, game, legal):
        if game.gravity:
            return " ".join(str(a + 1) for a in legal)  # display 1-indexed
        return " ".join(str(a) for a in legal)
