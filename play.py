#!/usr/bin/env python3
"""Play an (m,n,k) game between humans and/or agents.

Examples:
    uv run play.py --p1 human  --p2 oracle           # you vs perfect play
    uv run play.py --p1 random --p2 oracle --seed 0  # watch one game
    uv run play.py --p1 random --p2 random --games 100   # tournament summary
    uv run play.py --m 9 --n 8 --k 5 --p1 human --p2 random   # a different (m,n,k)

Any policy you write (subclass of ``agents.base.Policy``) can be registered in
``make_policy`` and used here exactly like the built-ins.
"""

from __future__ import annotations

import argparse

from agents.human_policy import HumanPolicy
from agents.random_policy import RandomPolicy
from eval.manifest import seed_everything
from eval.referee import arena, play_game
from mnk.game import MNKGame
from mnk.render import render


def make_policy(kind: str, weak_oracle: bool = True, color: bool = True):
    if kind == "human":
        return HumanPolicy(color=color)
    if kind == "random":
        return RandomPolicy()
    if kind == "oracle":
        from eval.oracle import OraclePolicy  # imported lazily; needs the built solver

        return OraclePolicy(weak=weak_oracle)
    raise SystemExit(f"unknown policy {kind!r} (choose: human, random, oracle)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p1", default="human", help="policy for player 0 (moves first)")
    ap.add_argument("--p2", default="random", help="policy for player 1")
    ap.add_argument("--m", type=int, default=7, help="board width / columns (default 7)")
    ap.add_argument("--n", type=int, default=6, help="board height / rows (default 6)")
    ap.add_argument("--k", type=int, default=4, help="stones in a row to win (default 4)")
    ap.add_argument("--no-gravity", dest="gravity", action="store_false",
                    help="disable gravity (tic-tac-toe / gomoku style)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--no-color", dest="color", action="store_false")
    ap.add_argument("--strong-oracle", dest="weak_oracle", action="store_false",
                    help="use the strong (slower, exact-distance) solver for the oracle")
    args = ap.parse_args()

    game = MNKGame(width=args.m, height=args.n, k=args.k, gravity=args.gravity)

    if "oracle" in (args.p1, args.p2) and not (args.m == 7 and args.n == 6 and args.k == 4 and args.gravity):
        raise SystemExit("the oracle only supports standard Connect 4 (default --m 7 --n 6 --k 4, gravity on)")

    p0 = make_policy(args.p1, args.weak_oracle, args.color)
    p1 = make_policy(args.p2, args.weak_oracle, args.color)
    rng = seed_everything(args.seed)
    names = [p0.name, p1.name]

    human_in_game = "human" in (args.p1, args.p2)

    if human_in_game or args.games == 1:
        # Play interactively / watch a single game move by move.
        # When no human is playing, render every move; HumanPolicy renders on its
        # own turn, so for human games we only draw the final board at the end.
        hook = None
        if not human_in_game:
            hook = lambda gm, st, a, info: render(gm, st, last_action=a if gm.gravity else None, color=args.color)
        for _ in range(args.games):
            result = play_game(game, p0, p1, rng, on_move=hook)
            if human_in_game:
                render(game, _final_state(game, result), color=args.color)
            _announce(result, names)
    else:
        result = arena(game, p0, p1, args.games, args.seed)
        print(f"{names[0]} (P0) vs {names[1]} (P1) over {args.games} games: "
              f"{result.wins}W / {result.draws}D / {result.losses}L  "
              f"(P0 score {result.score():.3f})")


def _announce(result, names) -> None:
    if result.winner is None:
        print(f"Result: draw after {len(result.moves)} moves.\n")
    else:
        w = result.winner
        print(f"Result: player {w} ({names[w]}) wins in {len(result.moves)} moves.\n")


def _final_state(game, result):
    # Replay the recorded moves to get the terminal board for a final render.
    state = game.reset()
    for a in result.moves:
        state, *_ = game.step(state, a)
    return state


if __name__ == "__main__":
    main()
