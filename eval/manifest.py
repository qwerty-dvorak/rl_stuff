"""Seeding and per-run manifests for reproducible experiments.

A *run manifest* records everything needed to reproduce a result: the seed, the
config, the git commit, and a hash of ``uv.lock`` (exact dependency versions).
Together with the pinned Pons submodule, this pins a run down to its
dependencies.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int) -> np.random.Generator:
    """Seed the global RNGs (belt and suspenders) and return a fresh Generator.

    The returned ``Generator`` is what policies should actually use — thread it
    explicitly through the referee. Global seeding only guards stray library
    randomness.
    """
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def git_hash(default: str = "unknown") -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return default


def _lock_sha256():
    lock = _ROOT / "uv.lock"
    if lock.exists():
        return hashlib.sha256(lock.read_bytes()).hexdigest()
    return None


def make_manifest(seed: int, config: dict, timestamp: str | None = None) -> dict:
    """Build a manifest dict describing a run."""
    return {
        "seed": seed,
        "config": config,
        "git_hash": git_hash(),
        "uv_lock_sha256": _lock_sha256(),
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
    }


def write_manifest(path, manifest: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return path
