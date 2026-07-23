"""Bitboard primitives for (m,n,k) games.

Board geometry
--------------
The board has ``width`` columns and ``height`` rows. Following Pascal Pons's
Connect-4 encoding (generalised here to any width/height/k), each column is
stored in ``H1 = height + 1`` consecutive bits:

    * the bottom ``height`` bits are real cells, row 0 = bottom row;
    * the extra top bit is an always-zero **sentinel** that stops bit patterns
      from wrapping between columns.

The bit index of cell ``(col, row)`` (``0 <= col < width``, ``0 <= row < height``)
is::

    col * H1 + row

A player's stones are a single Python int (a bitboard). The whole occupancy is
``p0 | p1``. Python ints are arbitrary-precision, so shifts never overflow.

Win detection
-------------
Four directions are captured by four bit strides, all functions of ``H1`` only
(independent of width): vertical ``1``, horizontal ``H1``, diagonal "╲"
``H1 - 1`` (= ``height``), diagonal "╱" ``H1 + 1`` (= ``height + 2``). The
sentinel row guarantees a shift by one of these strides never links cells that
are not truly adjacent on the board.
"""

from __future__ import annotations


def bit(col: int, row: int, H1: int) -> int:
    """Single-bit mask for cell ``(col, row)``."""
    return 1 << (col * H1 + row)


def bottom_bit(col: int, H1: int) -> int:
    """Bit for the bottom cell (row 0) of ``col`` — used by the gravity drop trick."""
    return 1 << (col * H1)


def top_playable_bit(col: int, height: int, H1: int) -> int:
    """Bit for the topmost *real* cell (row height-1) of ``col``.

    If occupancy has this bit set, the column is full.
    """
    return 1 << (col * H1 + height - 1)


def column_mask(col: int, height: int, H1: int) -> int:
    """Mask of all real cells (rows 0..height-1) in ``col`` (excludes sentinel)."""
    return ((1 << height) - 1) << (col * H1)


def board_mask(width: int, height: int, H1: int) -> int:
    """Mask of every real cell on the board."""
    m = 0
    for c in range(width):
        m |= column_mask(c, height, H1)
    return m


def win_strides(H1: int) -> tuple[int, int, int, int]:
    """Bit strides for the four win directions: vertical, horizontal, ╲, ╱."""
    return (1, H1, H1 - 1, H1 + 1)


def is_win(bb: int, k: int, H1: int) -> bool:
    """True iff bitboard ``bb`` contains ``k`` stones in a row in any direction.

    Uses the classic shift-and-AND reduction: ``m &= m >> s`` applied ``k-1``
    times leaves a set bit only where a run of length ``>= k`` (stride ``s``)
    existed. Runs in O(k) integer operations per direction.
    """
    if k <= 1:
        return bb != 0
    for s in win_strides(H1):
        m = bb
        for _ in range(k - 1):
            m &= m >> s
            if m == 0:
                break
        if m:
            return True
    return False
