"""Evaluation & running infrastructure (no learning code).

* ``oracle``   — perfect-play Connect-4 oracle (wraps Pascal Pons's solver) plus
  a ground-truth move-match metric.
* ``referee``  — deterministic game loop and arena (round-robin W/D/L).
* ``manifest`` — seeding and per-run manifests for reproducibility.
"""
