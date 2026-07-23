"""Deterministic game loop and arena.

Running games between policies is environment infrastructure, not training. The
same ``rng`` is threaded through every policy, so ``(game, policies, seed)`` fully
determines the games played — the backbone of reproducible evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GameResult:
    winner: int | None            # physical id 0/1, or None for a draw
    moves: list[int] = field(default_factory=list)
    reason: str = "win"           # "win" or "draw"


def play_game(game, p0, p1, rng, on_move=None) -> GameResult:
    """Play one game. ``p0`` moves first. ``on_move(game, state, action, info)``
    is called after each move (e.g. to render)."""
    state = game.reset()
    policies = (p0, p1)
    moves: list[int] = []
    while not game.is_terminal(state):
        player = game.current_player(state)
        action = policies[player].select(game, state, rng)
        state, _reward, _done, info = game.step(state, action)
        moves.append(action)
        if on_move is not None:
            on_move(game, state, action, info)
    winner = game.winner(state)
    return GameResult(winner=winner, moves=moves, reason="draw" if winner is None else "win")


@dataclass
class ArenaResult:
    wins: int
    draws: int
    losses: int
    n: int

    def win_rate(self) -> float:
        return self.wins / self.n if self.n else float("nan")

    def score(self) -> float:
        """Match score for player A: win=1, draw=0.5, loss=0, averaged."""
        return (self.wins + 0.5 * self.draws) / self.n if self.n else float("nan")


def arena(game, a_policy, b_policy, n_games: int, seed: int, alternate: bool = True) -> ArenaResult:
    """Play ``n_games`` between A and B, reporting results from **A's** view.

    With ``alternate=True`` the players swap who moves first each game to cancel
    the first-move advantage. A single seed makes the whole match reproducible.
    """
    rng = np.random.default_rng(seed)
    wins = draws = losses = 0
    for i in range(n_games):
        a_is_p0 = (i % 2 == 0) if alternate else True
        p0, p1 = (a_policy, b_policy) if a_is_p0 else (b_policy, a_policy)
        result = play_game(game, p0, p1, rng)
        if result.winner is None:
            draws += 1
        else:
            a_player = 0 if a_is_p0 else 1
            if result.winner == a_player:
                wins += 1
            else:
                losses += 1
    return ArenaResult(wins=wins, draws=draws, losses=losses, n=n_games)


def collect_moves(game, p0, p1, seed: int) -> list[int]:
    """Play one seeded game and return its move list (used by determinism checks)."""
    rng = np.random.default_rng(seed)
    return play_game(game, p0, p1, rng).moves
