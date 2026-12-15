"""Continuous active learning (CAL) for title/abstract screening.

The loop follows the BMI/AutoTAL schedule of Cormack & Grossman (2015): train on
everything labelled so far, show the reviewer the top-``b`` unlabelled records, then
grow ``b`` by ``ceil(b/10)``. Retraining therefore happens O(log N) times, which keeps a
full 11k-record simulation to seconds while staying close to one-at-a-time CAL.

``simulate`` replays a completed review with known labels and returns the order in
which an oracle-driven reviewer would have screened the records. Every downstream
metric and stopping rule is computed from that order alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import models as M


@dataclass
class SimResult:
    order: np.ndarray        # record indices, in screening order (length N)
    labels: np.ndarray       # y[order]
    n_trainings: int
    prior: tuple[int, ...]   # indices given as prior knowledge


def _pick_prior(y: np.ndarray, rng: np.random.Generator, n_rel: int, n_irr: int):
    rel = rng.choice(np.flatnonzero(y == 1), size=n_rel, replace=False)
    irr = rng.choice(np.flatnonzero(y == 0), size=n_irr, replace=False)
    return list(rel) + list(irr)


def rank_unlabelled(X, labelled: np.ndarray, y_labelled: np.ndarray, model: str = "logistic",
                    seed: int = 0) -> np.ndarray:
    """Live use: return indices of all unlabelled rows, best candidates first."""
    mask = np.ones(X.shape[0], dtype=bool)
    mask[labelled] = False
    pool = np.flatnonzero(mask)
    if len(pool) == 0 or len(np.unique(y_labelled)) < 2:  # cold start: no signal yet, keep input order
        return pool
    clf = M.make(model, seed).fit(X[labelled], y_labelled)
    s = clf.score(X[pool])
    return pool[np.argsort(-s, kind="stable")]


def simulate(X, y: np.ndarray, model: str = "logistic", seed: int = 0,
             n_prior_rel: int = 1, n_prior_irr: int = 1, max_batch: int | None = None,
             prior_scores: np.ndarray | None = None) -> SimResult:
    """Replay screening of a labelled corpus.

    ``prior_scores`` (optional) lets an external ranker - e.g. a zero-shot LLM - order the
    records before the classifier has labels; it is blended in as a tie-breaker.
    """
    y = np.asarray(y).astype(int)
    N = len(y)
    n_rel_total = int(y.sum())
    rng = np.random.default_rng(seed)
    prior = _pick_prior(y, rng, n_prior_rel, n_prior_irr)

    screened = np.zeros(N, dtype=bool)
    order: list[int] = []
    for i in prior:
        screened[i] = True
        order.append(int(i))
    found = int(y[prior].sum())

    b, n_train = 1, 0
    while found < n_rel_total and not screened.all():
        lab = np.flatnonzero(screened)
        pool = np.flatnonzero(~screened)
        clf = M.make(model, seed).fit(X[lab], y[lab])
        n_train += 1
        s = clf.score(X[pool])
        if prior_scores is not None:
            s = s + 1e-6 * prior_scores[pool]
        # random tie-breaking keeps runs comparable across seeds
        tie = rng.random(len(pool)) * 1e-9
        top = pool[np.argsort(-(s + tie), kind="stable")[:b]]
        screened[top] = True
        order.extend(int(t) for t in top)
        found += int(y[top].sum())
        b += math.ceil(b / 10)
        if max_batch:
            b = min(b, max_batch)

    # All relevant records found: the rest of the label sequence is all zeros, so the
    # remaining order cannot change any metric. Append it without retraining.
    rest = np.flatnonzero(~screened)
    order.extend(int(r) for r in rng.permutation(rest))
    order_arr = np.asarray(order)
    return SimResult(order=order_arr, labels=y[order_arr], n_trainings=n_train,
                     prior=tuple(int(p) for p in prior))


def random_order(y: np.ndarray, seed: int = 0) -> SimResult:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    return SimResult(order=order, labels=np.asarray(y)[order], n_trainings=0, prior=())
