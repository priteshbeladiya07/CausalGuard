"""Bootstrap intervals over logged rounds.

Rounds are resampled with replacement and every estimator is recomputed on the
resample, as in obp's ``estimate_interval``. The resampling is expressed as a
matrix of draw counts so one matrix product updates all estimators at once.

When the rounds come in blocks (the refit rounds of a closed loop), the resampling
can respect them. Four schemes are provided so that they can be compared:

    rows           every round is exchangeable with every other (the standard bootstrap)
    within_blocks  rounds are resampled inside their own block; block sizes never change
    whole_blocks   blocks are resampled whole (a cluster bootstrap)
    two_stage      blocks are resampled, then rounds inside each drawn block

Within one refit round the logging policy is fixed and known, so its rounds are
independent draws and ``rows`` is right. Across refit rounds the logging policy and the
contexts differ, which is a design fact and not sampling noise: ``within_blocks`` keeps it
fixed. ``whole_blocks`` and ``two_stage`` treat the rounds themselves as a random sample,
which they are not when there are five of them and the truth drifts between them.
"""
from __future__ import annotations

from typing import Dict, Iterator, Optional

import numpy as np

_MAX_CELLS = 3_000_000  # rows x replicates held in memory at once

BLOCK_SCHEMES = ("rows", "within_blocks", "whole_blocks", "two_stage")


def _draw_counts(b: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """(b, m) matrix: how often each of m units appears in b resamples of size m."""
    idx = rng.integers(0, m, size=(b, m))
    counts = np.empty((b, m), dtype=np.float64)
    for j in range(b):
        counts[j] = np.bincount(idx[j], minlength=m)
    return counts


def count_chunks(n: int, n_boot: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Yield (b, n) matrices; entry [j, i] is how often round i appears in replicate j."""
    chunk = max(1, min(n_boot, _MAX_CELLS // max(n, 1)))
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        done += b
        yield _draw_counts(b, n, rng)


def block_count_chunks(blocks: np.ndarray, n_boot: int, rng: np.random.Generator,
                       scheme: str = "within_blocks") -> Iterator[np.ndarray]:
    """``count_chunks`` for rounds that come in blocks. ``blocks`` gives each round's block."""
    if scheme not in BLOCK_SCHEMES:
        raise ValueError(f"Unknown resampling scheme {scheme!r}; expected one of {BLOCK_SCHEMES}.")
    blocks = np.asarray(blocks)
    n = len(blocks)
    if scheme == "rows":
        yield from count_chunks(n, n_boot, rng)
        return
    labels, code = np.unique(blocks, return_inverse=True)
    members = [np.nonzero(code == g)[0] for g in range(len(labels))]
    n_blocks = len(labels)
    chunk = max(1, min(n_boot, _MAX_CELLS // max(n, 1)))
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        done += b
        if scheme == "within_blocks":
            counts = np.empty((b, n), dtype=np.float64)
            for rows in members:
                counts[:, rows] = _draw_counts(b, len(rows), rng)
        elif scheme == "whole_blocks":
            counts = _draw_counts(b, n_blocks, rng)[:, code]
        else:  # two_stage: each of the n_blocks slots draws a block, then resamples that block's rounds
            counts = np.zeros((b, n), dtype=np.float64)
            picks = rng.integers(0, n_blocks, size=(b, n_blocks))
            for slot in range(n_blocks):
                for g, rows in enumerate(members):
                    chosen = np.nonzero(picks[:, slot] == g)[0]
                    if chosen.size:
                        counts[np.ix_(chosen, rows)] += _draw_counts(chosen.size, len(rows), rng)
        yield counts


def bootstrap_means(columns: np.ndarray, n_boot: int, rng: np.random.Generator,
                    blocks: Optional[np.ndarray] = None, scheme: str = "rows") -> np.ndarray:
    """Bootstrap replicates of the column means of an (n, m) matrix. Returns (n_boot, m)."""
    n, m = columns.shape
    if scheme not in BLOCK_SCHEMES:
        raise ValueError(f"Unknown resampling scheme {scheme!r}; expected one of {BLOCK_SCHEMES}.")
    if blocks is None and scheme != "rows":
        raise ValueError(f"The {scheme!r} scheme resamples by block: pass blocks, one label per round.")
    out = np.empty((n_boot, m))
    done = 0
    plain = scheme == "rows"
    chunks = count_chunks(n, n_boot, rng) if plain else block_count_chunks(blocks, n_boot, rng, scheme)
    for counts in chunks:
        b = counts.shape[0]
        # Resampling whole blocks of unequal size changes how many rounds a replicate holds.
        size = n if plain or scheme == "within_blocks" else counts.sum(axis=1, keepdims=True)
        out[done:done + b] = counts @ columns / size
        done += b
    return out


def bootstrap_estimators(terms: Dict[str, np.ndarray], n_boot: int, rng: np.random.Generator,
                         blocks: Optional[np.ndarray] = None, scheme: str = "rows") -> Dict[str, np.ndarray]:
    """Replicates of every estimator's value, sharing one set of resamples."""
    keys = ["logged", "dm", "ipw", "dr", "dros", "snipw_num", "snipw_den"]
    means = bootstrap_means(np.column_stack([terms[k] for k in keys]), n_boot, rng, blocks=blocks, scheme=scheme)
    col = {k: means[:, i] for i, k in enumerate(keys)}
    den = np.where(col["snipw_den"] > 0, col["snipw_den"], np.nan)
    return {
        "logged": col["logged"], "dm": col["dm"], "ipw": col["ipw"],
        "snipw": col["snipw_num"] / den, "dr": col["dr"], "dros": col["dros"],
    }


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> Optional[dict]:
    samples = samples[np.isfinite(samples)]
    if samples.size < 2:
        return None
    alpha = 1.0 - level
    low, high = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"low": float(low), "high": float(high), "se": float(samples.std(ddof=1))}
