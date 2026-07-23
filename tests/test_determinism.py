"""Determinism / reproducibility of the running infrastructure."""

import numpy as np

from agents.random_policy import RandomPolicy
from eval.referee import arena, collect_moves, play_game
from mnk.game import MNKGame


def test_same_seed_same_game():
    g = MNKGame(7, 6, 4)
    m1 = collect_moves(g, RandomPolicy(), RandomPolicy(), seed=123)
    m2 = collect_moves(g, RandomPolicy(), RandomPolicy(), seed=123)
    assert m1 == m2
    assert len(m1) > 0


def test_arena_reproducible():
    g = MNKGame(7, 6, 4)
    r1 = arena(g, RandomPolicy(), RandomPolicy(), n_games=20, seed=7)
    r2 = arena(g, RandomPolicy(), RandomPolicy(), n_games=20, seed=7)
    assert (r1.wins, r1.draws, r1.losses) == (r2.wins, r2.draws, r2.losses)


def test_different_seeds_usually_differ():
    g = MNKGame(7, 6, 4)
    a = collect_moves(g, RandomPolicy(), RandomPolicy(), seed=1)
    b = collect_moves(g, RandomPolicy(), RandomPolicy(), seed=2)
    assert a != b  # astronomically unlikely to match


def test_explicit_rng_threading():
    # Two games sharing one generator differ; re-seeding reproduces the pair.
    g = MNKGame(7, 6, 4)

    def two_games(seed):
        rng = np.random.default_rng(seed)
        first = play_game(g, RandomPolicy(), RandomPolicy(), rng).moves
        second = play_game(g, RandomPolicy(), RandomPolicy(), rng).moves
        return first, second

    assert two_games(42) == two_games(42)
