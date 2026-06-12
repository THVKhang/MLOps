"""
Ensemble voting classifier for AG News text classification.

Combines multiple base classifiers via soft voting (probability averaging)
to achieve higher accuracy than any individual model.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.svm import LinearSVC

logger = logging.getLogger("ag_news.ensemble")


def build_ensemble(
    feature_family: str = "tfidf",
    C: float = 1.0,
    max_iter: int = 500,
    random_state: int = 42,
) -> VotingClassifier:
    """
    Build a soft-voting ensemble of 3 classifiers.

    For TF-IDF features: LogisticRegression + CalibratedSVM + MultinomialNB
    For SBERT features:  LogisticRegression + CalibratedSVM + GaussianNB

    Args:
        feature_family: "tfidf" or "sbert" — determines NB variant.
        C: Regularisation strength for LR and SVM.
        max_iter: Max iterations for iterative solvers.
        random_state: Random seed for reproducibility.

    Returns:
        A scikit-learn VotingClassifier (soft voting).
    """
    lr = LogisticRegression(
        C=C, max_iter=max_iter, random_state=random_state, solver="lbfgs"
    )

    # LinearSVC doesn't support predict_proba natively — wrap with calibration
    svm_base = LinearSVC(
        C=C, max_iter=max_iter, dual=False, random_state=random_state
    )
    svm_calibrated = CalibratedClassifierCV(svm_base, cv=3)

    if feature_family == "tfidf":
        nb = MultinomialNB(alpha=0.1)
    else:
        nb = GaussianNB()

    ensemble = VotingClassifier(
        estimators=[
            ("logistic_regression", lr),
            ("svm", svm_calibrated),
            ("naive_bayes", nb),
        ],
        voting="soft",
        n_jobs=-1,
    )

    return ensemble


def train_ensemble(
    ensemble: VotingClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> VotingClassifier:
    """Fit the ensemble on training data."""
    logger.info("Training ensemble (soft voting with 3 base classifiers)...")
    ensemble.fit(X_train, y_train)
    logger.info("Ensemble training complete")
    return ensemble
