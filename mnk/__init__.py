"""(m,n,k)-game environment: a bitboard-backed board that covers Connect 4
(gravity on) and tic-tac-toe / gomoku (gravity off) with a single class.

Public API lives in :mod:`mnk.game` (``MNKGame``, ``State``) and
:mod:`mnk.render` (terminal rendering).
"""

from .game import MNKGame, State

__all__ = ["MNKGame", "State"]
