"""Shared logic for the cost-sensitive fraud detection notebooks.

The notebooks are the narrative; this package is the single implementation of
everything they have in common — data loading, splits, the cost model, the rules,
evaluation helpers and the database connection — so a fix lands everywhere at once.
"""

REVIEW_COST = 3.00  # EUR per transaction sent to an analyst — the one invented input
SEED = 42
