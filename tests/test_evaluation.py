import numpy as np

from fraud.evaluation import bootstrap_ci, fmt_ci, precision_at_k


def test_precision_at_k():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    amt = np.array([10, 1, 30, 1.0])
    t = precision_at_k(y, s, amt, [1, 3, 10]).set_index("review_budget")
    assert t.loc[1, "frauds_caught"] == 1 and t.loc[3, "precision_at_k"] == 2 / 3
    assert t.loc[3, "pct_value"] == 100 and 10 not in t.index


def test_bootstrap_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, 500)
    a = bootstrap_ci(np.mean, (x,), n_boot=200, seed=3)
    b = bootstrap_ci(np.mean, (x,), n_boot=200, seed=3)
    assert a == b and a["lo"] < a["point"] < a["hi"]


def test_stratified_bootstrap_keeps_class_counts():
    y = np.array([1] * 5 + [0] * 95)
    ci = bootstrap_ci(lambda yy: yy.sum(), (y,), n_boot=50, stratify=y)
    assert ci["lo"] == ci["hi"] == 5


def test_dict_statistic_and_formatting():
    x = np.arange(10.0)
    ci = bootstrap_ci(lambda v: {"m": v.mean(), "s": v.sum()}, (x,), n_boot=50)
    assert set(ci) == {"m", "s"}
    assert fmt_ci({"point": 2151, "lo": 1600, "hi": 2900}) == "2,151 [1,600 – 2,900]"
