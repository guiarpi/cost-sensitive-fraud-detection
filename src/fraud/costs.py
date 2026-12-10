"""The cost model.

    total cost = review_cost x (transactions flagged) + (value of frauds not flagged)

A flagged fraud is assumed stopped (costs one review); a missed fraud costs its own
transaction amount; a false alarm costs one review; a true negative costs nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import REVIEW_COST


def cost_of_mask(mask, y, amounts, review_cost: float = REVIEW_COST) -> dict:
    """Cost and counts for any boolean flagging decision (rule or model)."""
    mask = np.asarray(mask, dtype=bool)
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=float)
    fraud = y == 1
    n_flagged = int(mask.sum())
    caught = int((mask & fraud).sum())
    fraud_loss = float(amounts[(~mask) & fraud].sum())
    review_spend = n_flagged * review_cost
    n_fraud = int(fraud.sum())
    return {
        "n_flagged": n_flagged,
        "frauds_caught": caught,
        "frauds_missed": n_fraud - caught,
        "precision": caught / n_flagged if n_flagged else 0.0,
        "recall": caught / n_fraud if n_fraud else 0.0,
        "fraud_loss": fraud_loss,
        "review_spend": review_spend,
        "total_cost": fraud_loss + review_spend,
    }


def cost_breakdown(proba, y, amounts, threshold: float, review_cost: float = REVIEW_COST) -> dict:
    """Cost of flagging every transaction with ``proba >= threshold``."""
    out = cost_of_mask(np.asarray(proba) >= threshold, y, amounts, review_cost)
    return {"threshold": float(threshold), **out}


def candidate_thresholds(proba) -> np.ndarray:
    """Every threshold that produces a distinct flagging set, ascending.

    Flagging is ``proba >= t``, so the distinct decisions are exactly the unique score
    values, plus "flag nothing" (``inf``). A fixed linspace grid can miss the optimum
    or pin it to the grid edge.
    """
    return np.append(np.unique(np.asarray(proba, dtype=float)), np.inf)


def cost_curve(proba, y, amounts, thresholds=None, review_cost: float = REVIEW_COST) -> pd.DataFrame:
    """Vectorised total cost at each threshold (``proba >= t`` is flagged)."""
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=float)
    if thresholds is None:
        thresholds = candidate_thresholds(proba)
    thresholds = np.asarray(thresholds, dtype=float)

    order = np.argsort(proba)
    p_sorted = proba[order]
    fraud_amt_sorted = np.where(y[order] == 1, amounts[order], 0.0)
    fraud_cnt_sorted = (y[order] == 1).astype(int)
    # suffix sums: totals over rows with proba >= p_sorted[i]
    fraud_amt_suffix = np.append(np.cumsum(fraud_amt_sorted[::-1])[::-1], 0.0)
    fraud_cnt_suffix = np.append(np.cumsum(fraud_cnt_sorted[::-1])[::-1], 0)

    first = np.searchsorted(p_sorted, thresholds, side="left")  # first row flagged
    n_flagged = len(proba) - first
    caught_value = fraud_amt_suffix[first]
    caught = fraud_cnt_suffix[first]
    total_fraud_value = fraud_amt_sorted.sum()
    n_fraud = int(fraud_cnt_sorted.sum())

    fraud_loss = total_fraud_value - caught_value
    review_spend = n_flagged * review_cost
    precision = np.divide(caught, n_flagged, out=np.zeros(len(thresholds)), where=n_flagged > 0)
    recall = caught / n_fraud if n_fraud else np.zeros(len(thresholds))
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(len(thresholds)), where=denom > 0)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "n_flagged": n_flagged,
            "frauds_caught": caught,
            "fraud_loss": fraud_loss,
            "review_spend": review_spend,
            "total_cost": fraud_loss + review_spend,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )


def _midpoint_below(proba, t: float) -> float:
    """Place a chosen threshold halfway between score value ``t`` and the next lower
    distinct score, so it is not sitting exactly on a training-set value."""
    if not np.isfinite(t):
        return float(t)
    below = np.unique(np.asarray(proba, dtype=float))
    below = below[below < t]
    return float((t + below.max()) / 2) if len(below) else float(t / 2)


def optimal_threshold(proba, y, amounts, review_cost: float = REVIEW_COST, objective: str = "cost") -> tuple[float, float]:
    """Threshold minimising cost (or maximising F1) on the given scores.

    Returns ``(threshold, objective_value)``. Ties resolve to the highest threshold
    (fewest reviews). Use on **validation or out-of-fold** scores — choosing the
    threshold on the test set and then reporting test cost is optimistic.
    """
    curve = cost_curve(proba, y, amounts, review_cost=review_cost)
    if objective == "cost":
        vals = curve["total_cost"].to_numpy()
        best = np.flatnonzero(vals == vals.min())[-1]
    elif objective == "f1":
        vals = curve["f1"].to_numpy()
        best = np.flatnonzero(vals == vals.max())[-1]
    else:
        raise ValueError("objective must be 'cost' or 'f1'")
    t = curve["threshold"].iloc[best]
    return _midpoint_below(proba, t), float(vals[best])
