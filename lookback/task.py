"""Multi-query associative recall (MQAR), after Zoology (Arora et al., 2024).

A sequence of length T starts with N key-value pairs. The rest is filler, with each key
queried exactly once at a random later position; the target at a query position is the
value paired with that key. Loss and accuracy are measured at query positions only.

Token ids:   keys 0..K-1,  values K..K+V-1,  filler K+V..K+V+F-1.
"""
from __future__ import annotations

import numpy as np

N_KEYS, N_VALUES, N_FILLER = 256, 256, 64
VOCAB = N_KEYS + N_VALUES + N_FILLER
IGNORE = -1


def batch(rng: np.random.Generator, size: int, T: int, n_pairs: int):
    """Return (tokens, targets), both int32 arrays of shape (size, T); targets are IGNORE except at queries."""
    if 2 * n_pairs + n_pairs > T:
        raise ValueError("sequence too short for the number of pairs")
    tokens = N_KEYS + N_VALUES + rng.integers(0, N_FILLER, size=(size, T))
    targets = np.full((size, T), IGNORE)
    rows = np.arange(size)[:, None]
    keys = np.argsort(rng.random((size, N_KEYS)), axis=1)[:, :n_pairs]          # distinct keys
    values = N_KEYS + rng.integers(0, N_VALUES, size=(size, n_pairs))
    tokens[rows, 2 * np.arange(n_pairs)] = keys
    tokens[rows, 2 * np.arange(n_pairs) + 1] = values
    # query positions: n_pairs distinct positions after the prefix, in random order of keys
    free = 2 * n_pairs + np.argsort(rng.random((size, T - 2 * n_pairs)), axis=1)[:, :n_pairs]
    order = np.argsort(rng.random((size, n_pairs)), axis=1)
    tokens[rows, free] = keys[rows, order]
    targets[rows, free] = values[rows, order]
    return tokens.astype(np.int32), targets.astype(np.int32)


def fixed_set(seed: int, size: int, T: int, n_pairs: int):
    """A reproducible evaluation set (never generated from a training seed)."""
    return batch(np.random.default_rng(seed), size, T, n_pairs)
