import numpy as np
import pandas as pd

from fraud.rules import anomaly_mask, greedy_select, high_value_mask, tune_cutoff, velocity_mask


def brute_velocity(times, w):
    n = len(times)
    return np.array([any(abs(times[i] - times[j]) <= w for j in range(n) if j != i) for i in range(n)])


def test_velocity_matches_brute_force():
    rng = np.random.default_rng(0)
    times = np.sort(rng.integers(0, 500, 200)).astype(float)
    for w in [0, 1, 5, 30]:
        assert (velocity_mask(times, w) == brute_velocity(times, w)).all()


def test_velocity_isolated_points_not_flagged():
    assert velocity_mask([0, 100, 200], 60).tolist() == [False, False, False]


def test_anomaly_mask_boundaries_are_strict():
    df = pd.DataFrame({"V14": [-5.0, -5.01, 0], "V4": [0, 0, 5.0], "V12": [0, 0, 0]})
    assert anomaly_mask(df).tolist() == [False, True, False]


def test_high_value_strict():
    assert high_value_mask([10, 10.01], 10).tolist() == [False, True]


def test_tune_cutoff_finds_separating_value():
    v = np.array([-9, -8, -1, 0, 1, 2.0])
    y = np.array([1, 1, 0, 0, 0, 0])
    amt = np.array([100, 100, 5, 5, 5, 5.0])
    best, sweep = tune_cutoff(v, y, amt, grid=np.arange(-10, 3, 1.0), direction="lt", review_cost=3)
    assert -8 < best <= -1
    assert sweep["total_cost"].min() == 6


def test_greedy_rejects_rule_with_no_marginal_value():
    y = np.array([1, 1, 0, 0, 0, 0])
    amt = np.array([100, 100, 1, 1, 1, 1.0])
    good = np.array([1, 1, 0, 0, 0, 0], bool)
    redundant = np.array([1, 0, 1, 1, 0, 0], bool)  # profitable alone, adds only reviews
    selected, mask, _ = greedy_select({"good": good, "redundant": redundant}, y, amt, review_cost=3)
    assert selected == ["good"] and (mask == good).all()
