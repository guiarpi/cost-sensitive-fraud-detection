"""Train/test splits. All functions return positional index arrays."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from sklearn.model_selection import train_test_split

from . import SEED


def random_split(y, test_size: float = 0.2, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Shuffled, stratified split (the optimistic regime)."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=np.asarray(y))
    return np.sort(tr), np.sort(te)


def temporal_split(times, train_frac: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Oldest ``train_frac`` of rows for training, the rest for testing."""
    order = np.argsort(np.asarray(times), kind="stable")
    cut = int(len(order) * train_frac)
    return order[:cut], order[cut:]


def time_val_split(train_idx_sorted: np.ndarray, val_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Split an already time-ordered index array into (fit, validation) — the
    validation block is the most recent ``val_frac`` of it."""
    cut = int(len(train_idx_sorted) * (1 - val_frac))
    return train_idx_sorted[:cut], train_idx_sorted[cut:]


def walk_forward(times, n_folds: int = 4, min_train_frac: float = 0.4) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds: train on everything before block k, test on block k.

    The first ``min_train_frac`` of the timeline is always training; the remainder is
    cut into ``n_folds`` equal consecutive test blocks.
    """
    order = np.argsort(np.asarray(times), kind="stable")
    n = len(order)
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    for k in range(n_folds):
        yield order[: edges[k]], order[edges[k] : edges[k + 1]]
