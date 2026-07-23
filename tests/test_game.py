"""Environment correctness: win detection, gravity, terminals, encoding."""

import numpy as np
import pytest

from mnk.bitboard import bit, is_win
from mnk.game import MNKGame


def _bb(cells, H1):
    b = 0
    for (c, r) in cells:
        b |= bit(c, r, H1)
    return b


def test_is_win_all_directions_connect4():
    g = MNKGame(7, 6, 4)
    H1 = g.H1
    assert is_win(_bb([(2, 0), (2, 1), (2, 2), (2, 3)], H1), 4, H1)        # vertical
    assert is_win(_bb([(0, 3), (1, 3), (2, 3), (3, 3)], H1), 4, H1)        # horizontal
    assert is_win(_bb([(0, 0), (1, 1), (2, 2), (3, 3)], H1), 4, H1)        # diagonal ╱
    assert is_win(_bb([(0, 3), (1, 2), (2, 1), (3, 0)], H1), 4, H1)        # diagonal ╲


def test_is_win_negatives():
    g = MNKGame(7, 6, 4)
    H1 = g.H1
    assert not is_win(_bb([(0, 0), (1, 1), (2, 2)], H1), 4, H1)            # only 3
    assert not is_win(_bb([(0, 0), (1, 0), (2, 0), (4, 0)], H1), 4, H1)    # gap at col 3
    # No false vertical wrap across the column boundary via the sentinel row:
    assert not is_win(_bb([(0, 4), (0, 5), (1, 0), (1, 1)], H1), 4, H1)


def test_is_win_varied_k():
    g = MNKGame(5, 5, 5)
    H1 = g.H1
    assert is_win(_bb([(i, i) for i in range(5)], H1), 5, H1)
    assert not is_win(_bb([(i, i) for i in range(4)], H1), 5, H1)


def test_vertical_win_via_play():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    reward = 0.0
    done = False
    for a in [0, 1, 0, 1, 0, 1, 0]:  # player 0 stacks column 0
        s, reward, done, _ = g.step(s, a)
    assert done and g.winner(s) == 0 and reward == 1.0


def test_horizontal_win_via_play():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    for a in [0, 0, 1, 1, 2, 2, 3]:  # player 0 gets row 0, cols 0..3
        s, _, done, _ = g.step(s, a)
    assert done and g.winner(s) == 0


def test_gravity_stacks_bottom_up():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    s, *_ = g.step(s, 3)  # p0 -> (col 3, row 0)
    s, *_ = g.step(s, 3)  # p1 -> (col 3, row 1)
    p0, p1 = g.physical_boards(s)
    assert p0 & bit(3, 0, g.H1)
    assert p1 & bit(3, 1, g.H1)


def test_full_column_is_illegal():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    for _ in range(6):  # fill column 0
        s, *_ = g.step(s, 0)
    assert 0 not in g.legal_actions(s)
    with pytest.raises(ValueError):
        g.step(s, 0)


def test_draw_on_tiny_board():
    # 2 columns, 1 row, connect-2: the two cells go to different players -> draw.
    g = MNKGame(2, 1, 2)
    s = g.reset()
    s, _, done, _ = g.step(s, 0)
    assert not done
    s, _, done, info = g.step(s, 1)
    assert done and g.winner(s) is None and info["draw"]


def test_state_is_immutable():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    s2, *_ = g.step(s, 3)
    assert s.moves == 0 and s2.moves == 1
    assert g.clone(s) is s  # immutable -> clone returns the same object


def test_current_player_parity():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    assert g.current_player(s) == 0
    s, *_ = g.step(s, 0)
    assert g.current_player(s) == 1


def test_encode_shape_follows_dimensions():
    g = MNKGame(9, 8, 5)  # a different (m,n,k) than Connect 4
    s = g.reset()
    enc = g.encode(s)
    assert enc.shape == (3, 8, 9)  # (channels, height, width)
    assert enc.dtype == np.float32


def test_encode_is_from_movers_perspective():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    s, *_ = g.step(s, 0)  # p0 plays col 0; now it is p1's turn
    enc = g.encode(s)
    assert enc[0].sum() == 0   # current player's (p1) plane empty
    assert enc[1].sum() == 1   # opponent's (p0) plane has one stone
    assert enc[1][0, 0] == 1   # at (row 0, col 0)


def test_non_gravity_cell_actions():
    g = MNKGame(3, 3, 3, gravity=False)  # tic-tac-toe
    s = g.reset()
    assert g.legal_actions(s) == list(range(9))
    s, *_ = g.step(s, 4)  # center cell (row 1, col 1)
    assert 4 not in g.legal_actions(s)
    p0, _ = g.physical_boards(s)
    assert p0 & bit(1, 1, g.H1)
