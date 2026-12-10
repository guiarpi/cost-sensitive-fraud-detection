import numpy as np
import pytest

from fraud.costs import candidate_thresholds, cost_breakdown, cost_curve, cost_of_mask, optimal_threshold

# 6 transactions: two frauds worth 100 and 10
Y = np.array([1, 0, 1, 0, 0, 0])
AMT = np.array([100.0, 50.0, 10.0, 5.0, 1.0, 2.0])
P = np.array([0.9, 0.8, 0.4, 0.4, 0.1, 0.0])


def test_flag_nothing_costs_all_fraud_value():
    r = cost_of_mask(np.zeros(6, bool), Y, AMT, review_cost=3)
    assert r["total_cost"] == 110 and r["n_flagged"] == 0 and r["precision"] == 0


def test_flag_everything_costs_only_reviews():
    r = cost_of_mask(np.ones(6, bool), Y, AMT, review_cost=3)
    assert r["total_cost"] == 18 and r["recall"] == 1


def test_threshold_is_inclusive():
    # proba >= 0.4 flags four rows, including the tie at 0.4
    r = cost_breakdown(P, Y, AMT, 0.4, review_cost=3)
    assert r["n_flagged"] == 4 and r["frauds_caught"] == 2 and r["total_cost"] == 12


def test_cost_curve_matches_scalar_version():
    curve = cost_curve(P, Y, AMT, review_cost=3)
    for _, row in curve.iterrows():
        ref = cost_breakdown(P, Y, AMT, row["threshold"], review_cost=3)
        assert row["total_cost"] == pytest.approx(ref["total_cost"])
        assert row["n_flagged"] == ref["n_flagged"]
        assert row["f1"] >= 0


def test_candidate_thresholds_include_flag_nothing():
    t = candidate_thresholds(P)
    assert np.isinf(t[-1]) and list(t[:-1]) == sorted(set(P))


def test_optimal_threshold_lies_between_scores():
    t, c = optimal_threshold(P, Y, AMT, review_cost=3)
    # flagging the top 4 (>=0.4) costs 12; the best here; midpoint between 0.4 and 0.1
    assert c == 12 and t == pytest.approx(0.25)
    assert cost_breakdown(P, Y, AMT, t, review_cost=3)["total_cost"] == 12


def test_expensive_reviews_push_threshold_up():
    t_cheap, _ = optimal_threshold(P, Y, AMT, review_cost=1)
    t_dear, _ = optimal_threshold(P, Y, AMT, review_cost=200)
    assert t_dear > t_cheap
