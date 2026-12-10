import numpy as np
import pytest

from fraud.models import make_lgbm, make_lr, make_rf, oof_proba


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = (X[:, 0] + 0.5 * rng.normal(size=400) > 1.5).astype(int)
    return X, y


@pytest.mark.parametrize("factory", [make_rf, make_lr, make_lgbm])
def test_factories_rank_better_than_chance(toy, factory):
    X, y = toy
    proba = factory().fit(X, y).predict_proba(X)[:, 1]
    assert proba[y == 1].mean() > proba[y == 0].mean()


def test_oof_proba_covers_every_row(toy):
    X, y = toy
    p = oof_proba(make_lr(), X, y, n_splits=3)
    assert p.shape == (len(y),) and ((p >= 0) & (p <= 1)).all()
