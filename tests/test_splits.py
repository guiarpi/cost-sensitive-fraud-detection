import numpy as np
import pandas as pd

from fraud.data import RAW_COLUMNS, duplicate_summary
from fraud.splits import random_split, temporal_split, time_val_split, walk_forward


def test_temporal_split_is_time_ordered():
    t = np.random.default_rng(1).permutation(1000).astype(float)
    tr, te = temporal_split(t, 0.7)
    assert t[tr].max() < t[te].min() and len(tr) == 700


def test_time_val_split_keeps_order():
    tr, _ = temporal_split(np.arange(100.0), 0.8)
    fit, val = time_val_split(tr, 0.25)
    assert fit.max() < val.min() and len(val) == 20


def test_walk_forward_expanding_and_disjoint():
    t = np.arange(1000.0)
    folds = list(walk_forward(t, n_folds=4, min_train_frac=0.4))
    assert len(folds) == 4
    for tr, te in folds:
        assert t[tr].max() < t[te].min()
    assert sum(len(te) for _, te in folds) == 600


def test_random_split_stratified_and_disjoint():
    y = np.array([1] * 20 + [0] * 980)
    tr, te = random_split(y, 0.2)
    assert not set(tr) & set(te) and y[te].sum() == 4


def test_duplicate_summary_counts_exact_copies():
    row = {c: 0.0 for c in RAW_COLUMNS}
    df = pd.DataFrame([row, row, {**row, "Class": 1}, {**row, "Class": 1}, {**row, "Amount": 9}])
    s = duplicate_summary(df)
    assert s["duplicate_rows"] == 2 and s["duplicate_fraud_rows"] == 1
