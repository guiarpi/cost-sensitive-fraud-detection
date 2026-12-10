"""Model factories and out-of-fold scoring."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import SEED

# scikit-learn 1.6 passes an option newer SciPy no longer recognises; harmless noise
warnings.filterwarnings("ignore", message="Unknown solver options")


def make_rf(seed: int = SEED) -> RandomForestClassifier:
    """The project's Random Forest. Trees are scale-invariant, so no scaler."""
    return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed, n_jobs=-1)


def make_lr(seed: int = SEED):
    """Logistic Regression with the scaler *inside* the pipeline, so it is fitted on
    the training fold only (fitting it on the full data before splitting leaks test
    statistics into training)."""
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed))


def make_lgbm(seed: int = SEED):
    """Gradient-boosted trees (LightGBM). No class weighting: boosting ranks well on the
    raw labels, and the decision threshold — chosen on out-of-fold scores — absorbs the
    imbalance instead. Imported lazily so the rest of the package works without it."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def make_calibrated_rf(seed: int = SEED, cv: int = 3) -> CalibratedClassifierCV:
    """The project's Random Forest with isotonic calibration fitted inside cross-validation.

    ``class_weight="balanced"`` distorts the forest's scores as probabilities; isotonic
    regression remaps them without changing their order. Use the raw scores for ranking and
    thresholds, and these wherever a person reads a score as "probability of fraud".
    """
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    return CalibratedClassifierCV(make_rf(seed), method="isotonic", cv=folds)


def oof_proba(model, X, y, n_splits: int = 5, seed: int = SEED) -> np.ndarray:
    """Out-of-fold fraud probabilities for every training row.

    These are the scores to tune a decision threshold on. In-sample scores from a
    Random Forest are near-perfectly separated (it has memorised the training rows),
    so a threshold tuned on them is an artifact of overfitting, not a decision.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
