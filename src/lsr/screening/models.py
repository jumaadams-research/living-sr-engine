"""Classifiers used inside the active-learning loop.

Every model exposes ``fit(X, y)`` and ``score(X) -> np.ndarray`` (higher = more likely
relevant). Scores only need to rank, not be calibrated.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


class _Base:
    name = "base"

    def fit(self, X, y):
        raise NotImplementedError

    def score(self, X) -> np.ndarray:
        raise NotImplementedError


class NaiveBayes(_Base):
    """Multinomial NB with uniform class priors (ASReview's default model).

    ``fit_prior=False`` removes the prevalence term, which otherwise swamps the evidence
    when only a handful of relevant records are labelled.
    """

    name = "nb"

    def __init__(self, alpha: float = 3.822):  # ASReview's tuned default
        self.m = MultinomialNB(alpha=alpha, fit_prior=False)

    def fit(self, X, y):
        if not sparse.issparse(X) and (X < 0).any():
            raise ValueError("NB needs non-negative features; use tfidf")
        y = np.asarray(y)
        # balance the classes so the few relevant records are not swamped
        w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
        self.m.fit(X, y, sample_weight=w)
        return self

    def score(self, X):
        w = self.m.feature_log_prob_[1] - self.m.feature_log_prob_[0]
        return np.asarray(X @ w).ravel()


class Logistic(_Base):
    name = "logistic"

    def __init__(self, C: float = 1.0, seed: int = 0):
        self.m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                    solver="liblinear", random_state=seed)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.decision_function(X)


class SVM(_Base):
    name = "svm"

    def __init__(self, C: float = 0.5, seed: int = 0):
        self.m = LinearSVC(C=C, class_weight="balanced", random_state=seed)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.decision_function(X)


MODELS = {"nb": NaiveBayes, "logistic": Logistic, "svm": SVM}


def make(name: str, seed: int = 0) -> _Base:
    if name == "nb":
        return NaiveBayes()
    return MODELS[name](seed=seed)
