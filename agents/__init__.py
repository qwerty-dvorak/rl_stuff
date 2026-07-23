"""Policies — the seam your learning/search agents plug into.

This package intentionally contains only the ``Policy`` interface and trivial
reference plugs (``RandomPolicy``, ``HumanPolicy``). Every agent that *learns or
searches* (tabular TD, DQN, policy gradient, alpha-beta, MCTS, AlphaZero, ...)
is yours to write — subclass ``Policy`` and it drops straight into the referee,
the arena, and ``play.py`` alongside humans and the oracle. See
``docs/CURRICULUM.md``.
"""

from .base import Policy
from .human_policy import HumanPolicy
from .random_policy import RandomPolicy

__all__ = ["Policy", "RandomPolicy", "HumanPolicy"]
