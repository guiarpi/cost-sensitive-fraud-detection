"""The hand-built rules, as boolean masks over a DataFrame / arrays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import REVIEW_COST
from .costs import cost_of_mask

ORIGINAL_ANOMALY_CUTOFFS = {"V14": -5.0, "V4": 5.0, "V12": -5.0}
ANOMALY_DIRECTIONS = {"V14": "lt", "V4": "gt", "V12": "lt"}


def component_mask(values, cutoff: float, direction: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if direction == "lt":
        return values < cutoff
    if direction == "gt":
        return values > cutoff
    raise ValueError("direction must be 'lt' or 'gt'")


def anomaly_mask(df: pd.DataFrame, cutoffs: dict | None = None, directions: dict | None = None) -> np.ndarray:
    """OR of per-feature extreme-value conditions (default: V14<-5 | V4>5 | V12<-5)."""
    cutoffs = cutoffs or ORIGINAL_ANOMALY_CUTOFFS
    directions = directions or ANOMALY_DIRECTIONS
    mask = np.zeros(len(df), dtype=bool)
    for col, c in cutoffs.items():
        mask |= component_mask(df[col].to_numpy(), c, directions[col])
    return mask


def high_value_mask(amounts, threshold: float) -> np.ndarray:
    return np.asarray(amounts, dtype=float) > threshold


def velocity_mask(times, window: float = 60) -> np.ndarray:
    """True where *any other* transaction falls within ``window`` seconds.

    With no customer identifier this is a property of the clock, not of a customer —
    which is exactly why it carries no information on this dataset.
    """
    times = np.asarray(times, dtype=float)
    t_sorted = np.sort(times)
    left = np.searchsorted(t_sorted, times - window, side="left")
    right = np.searchsorted(t_sorted, times + window, side="right")
    return (right - left - 1) > 0


def tune_cutoff(values, y, amounts, grid, direction: str, review_cost: float = REVIEW_COST) -> tuple[float, pd.DataFrame]:
    """Sweep one rule component's cutoff and return (best cutoff, sweep table)."""
    rows = []
    for c in grid:
        rows.append({"cutoff": float(c), **cost_of_mask(component_mask(values, c, direction), y, amounts, review_cost)})
    sweep = pd.DataFrame(rows)
    return float(sweep.loc[sweep["total_cost"].idxmin(), "cutoff"]), sweep


def greedy_select(candidates: dict, y, amounts, review_cost: float = REVIEW_COST) -> tuple[list, np.ndarray, list]:
    """Greedy forward selection of OR-combined rules on *marginal* cost reduction.

    Returns (selected names, combined mask, log of steps).
    """
    n = len(np.asarray(y))
    current = np.zeros(n, dtype=bool)
    current_cost = cost_of_mask(current, y, amounts, review_cost)["total_cost"]
    remaining = dict(candidates)
    selected, log = [], [{"step": "start (do nothing)", "total_cost": current_cost}]
    while remaining:
        trials = {name: cost_of_mask(current | m, y, amounts, review_cost)["total_cost"] for name, m in remaining.items()}
        name = min(trials, key=trials.get)
        if trials[name] >= current_cost:
            for rej, c in trials.items():
                log.append({"step": f"reject {rej}", "total_cost": c, "delta": c - current_cost})
            break
        log.append({"step": f"add {name}", "total_cost": trials[name], "delta": trials[name] - current_cost})
        current = current | remaining.pop(name)
        current_cost = trials[name]
        selected.append(name)
    return selected, current, log
