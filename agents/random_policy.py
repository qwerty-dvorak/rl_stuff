"""Uniform-random baseline policy."""

from __future__ import annotations

from .base import Policy


class RandomPolicy(Policy):
    """Pick a uniformly random legal action from ``rng``."""

    name = "random"

    def select(self, game, state, rng) -> int:
        actions = game.legal_actions(state)
        return int(rng.choice(actions))
