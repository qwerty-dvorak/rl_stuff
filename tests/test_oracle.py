"""Oracle wrapper tests. Skipped automatically if the solver isn't built."""

import numpy as np
import pytest

from eval.oracle import (
    Connect4Oracle,
    OraclePolicy,
    _reconstruct_sequence,
    move_match_rate,
    solver_built,
)
from mnk.game import MNKGame

pytestmark = pytest.mark.skipif(
    not solver_built(), reason="c4solver not built (run `make -C third_party/connect4`)"
)


def test_analyze_immediate_win_is_argmax():
    orc = Connect4Oracle(weak=False)
    try:
        # Player to move has three stones stacked in column 1 (0-indexed col 0).
        scores = orc.analyze_sequence("414141")
        assert scores[0] != -1000            # column 0 is playable
        assert scores[3] == max(scores)      # center completes an immediate win
    finally:
        orc.close()


def test_full_column_reports_invalid():
    orc = Connect4Oracle(weak=False)
    try:
        scores = orc.analyze_sequence("111111")  # column 1 filled
        assert scores[0] == -1000
    finally:
        orc.close()


def test_reconstruct_sequence_roundtrip():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    for a in [3, 3, 2, 4, 2]:
        s, *_ = g.step(s, a)
    seq = _reconstruct_sequence(g, s)
    assert len(seq) == 5
    # Replaying the reconstructed order must reproduce the exact same board.
    s2 = g.reset()
    for ch in seq:
        s2, *_ = g.step(s2, int(ch) - 1)
    assert g.physical_boards(s) == g.physical_boards(s2)


def test_oracle_policy_takes_the_win():
    g = MNKGame(7, 6, 4)
    s = g.reset()
    for a in [0, 1, 0, 1, 0, 1]:  # p0 has three in column 0 and is to move
        s, *_ = g.step(s, a)
    pol = OraclePolicy(weak=False)
    try:
        assert pol.select(g, s, np.random.default_rng(0)) == 0  # complete the four
    finally:
        pol.oracle.close()


def test_move_match_rate_perfect_agent():
    # The oracle policy trivially matches the oracle. Use forced-win positions,
    # which the strong solver evaluates near-instantly (balanced/opening
    # positions are slow without an opening book -- see the `slow` test below).
    g = MNKGame(7, 6, 4)
    orc = Connect4Oracle(weak=False)
    agent = OraclePolicy(oracle=orc)
    try:
        states = []
        for seq in ([3, 0, 3, 0, 3, 0], [0, 1, 0, 1, 0, 1]):
            s = g.reset()
            for a in seq:
                s, *_ = g.step(s, a)
            assert not g.is_terminal(s)
            states.append(s)
        rng = np.random.default_rng(0)
        rate = move_match_rate(orc, g, agent, states, rng, mode="strict")
        assert rate == 1.0
    finally:
        orc.close()


@pytest.mark.slow
def test_center_is_best_opening():
    # On the empty board the game-theoretically best first move is the center.
    g = MNKGame(7, 6, 4)
    pol = OraclePolicy(weak=True)  # weak solver: fast, still perfect outcome
    try:
        assert pol.select(g, g.reset(), np.random.default_rng(0)) == 3
    finally:
        pol.oracle.close()
