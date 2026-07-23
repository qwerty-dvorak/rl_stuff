"""The ``Policy`` interface.

A policy maps ``(game, state, rng) -> action``. That is the *only* contract in
this project: humans, the random baseline, the perfect oracle, and every agent
you write are all policies, so they are freely interchangeable in games,
arenas, and evaluation.

Determinism rule: a policy must draw **all** of its randomness from the passed
``rng`` (a ``numpy.random.Generator``). Do not call the global ``random`` /
``np.random`` module functions — that would break reproducible runs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Policy(ABC):
    """Base class for all move-selection policies."""

    #: Short human-readable name, used in logs and result printouts.
    name: str = "policy"

    @abstractmethod
    def select(self, game, state, rng) -> int:
        """Return a legal action for ``state``.

        Args:
            game: the ``MNKGame`` instance (for ``legal_actions``, ``step``, ...).
            state: the current ``State``.
            rng: a ``numpy.random.Generator`` — the sole source of randomness.
        """
        raise NotImplementedError

    def __call__(self, game, state, rng) -> int:
        return self.select(game, state, rng)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"
