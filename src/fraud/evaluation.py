"""Evaluation helpers: threshold metrics, precision@k, bootstrap intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from . import SEED


def precision_at_k(y, scores, amounts, ks) -> pd.DataFrame:
    """Review the top-k scored transactions; what share of fraud (count, value) is caught?

    Ties in score are broken by original order, so with a coarse model (e.g. a
    100-tree forest scores in steps of 0.01) the exact rows at the boundary are arbitrary.
    """
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=float)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    cum_caught = np.cumsum(y[order] == 1)
    cum_value = np.cumsum(np.where(y[order] == 1, amounts[order], 0.0))
    n_fraud = int((y == 1).sum())
    total_value = float(amounts[y == 1].sum())
    rows = []
    for k in ks:
        if k > len(y):
            continue
        rows.append(
            {
                "review_budget": k,
                "frauds_caught": int(cum_caught[k - 1]),
                "pct_frauds": 100 * cum_caught[k - 1] / n_fraud,
                "precision_at_k": cum_caught[k - 1] / k,
                "value_recovered": float(cum_value[k - 1]),
                "pct_value": 100 * cum_value[k - 1] / total_value,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(stat: Callable, arrays: tuple, n_boot: int = 1000, alpha: float = 0.05, seed: int = SEED, stratify=None) -> dict:
    """Percentile bootstrap CI for ``stat(*arrays)``.

    ``stat`` may return a float or a dict of floats; the result mirrors that shape as
    ``{"point", "lo", "hi"}`` (per key when dict). Resampling is stratified on
    ``stratify`` (e.g. the labels) when given, so every replicate keeps the same fraud
    count — with ~100 frauds an unstratified resample swings the base rate itself.
    """
    arrays = tuple(np.asarray(a) for a in arrays)
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    point = stat(*arrays)

    if stratify is not None:
        strat = np.asarray(stratify)
        groups = [np.flatnonzero(strat == g) for g in np.unique(strat)]

        def draw():
            return np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
    else:

        def draw():
            return rng.integers(0, n, n)

    reps = [stat(*(a[idx] for a in arrays)) for idx in (draw() for _ in range(n_boot))]
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)

    def interval(values) -> tuple[float, float]:
        return float(np.percentile(values, lo_q)), float(np.percentile(values, hi_q))

    if isinstance(point, dict):
        out = {}
        for k in point:
            lo, hi = interval([r[k] for r in reps])
            out[k] = {"point": point[k], "lo": lo, "hi": hi}
        return out
    lo, hi = interval(reps)
    return {"point": point, "lo": lo, "hi": hi}


def fmt_ci(ci: dict, fmt: str = "{:,.0f}") -> str:
    """'2,151 [1,600 – 2,900]' style string for a {'point','lo','hi'} dict."""
    return f"{fmt.format(ci['point'])} [{fmt.format(ci['lo'])} – {fmt.format(ci['hi'])}]"
