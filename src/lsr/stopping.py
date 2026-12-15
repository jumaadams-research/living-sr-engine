"""Stopping rules for prioritised screening.

Every rule sees only what a reviewer would see at that moment: the labels of the records
screened so far, in order, and the pool size ``N``. Rules return the number of records
screened when they fire (``N`` if they never fire).

Implemented
-----------
heuristic_k     Stop after ``k`` consecutive irrelevant records.
safe            SAFE-style heuristic (Boetje & van de Schoot, 2024): screen at least
                ``min_frac`` of the pool, then stop after max(k, frac*N) consecutive
                irrelevant records.
knee            Knee method (Cormack & Grossman, 2016): stop when the slope ratio of the
                gain curve at its knee reaches 156 - min(relret, 150), after >=150 records.
buscar          Statistical rule (Callaghan & Mueller-Hansen, 2020): treat recently
                screened records as a sample and stop once the hypergeometric test rejects
                H0 "recall < target" at level alpha.
target          Target method (Cormack & Grossman, 2016): draw a random target set until
                ``T`` relevant records are found, then screen the ranking until every
                target is found. Costs extra random screening but carries a recall
                guarantee.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import hypergeom


@dataclass
class StopOutcome:
    rule: str
    n_screened: int
    recall: float
    pct_screened: float

    @property
    def reached_95(self) -> bool:
        return self.recall >= 0.95 - 1e-12


def _checkpoints(N: int, step: int | None = None) -> np.ndarray:
    step = step or max(1, N // 1000)
    return np.arange(step, N + 1, step)


def heuristic_k(labels: np.ndarray, k: int = 100, min_screened: int = 0) -> int:
    labels = np.asarray(labels)
    run = 0
    for i, lab in enumerate(labels, start=1):
        run = 0 if lab else run + 1
        if run >= k and i >= min_screened:
            return i
    return len(labels)


def safe(labels: np.ndarray, min_frac: float = 0.10, frac: float = 0.05, k_min: int = 50) -> int:
    N = len(labels)
    k = max(k_min, math.ceil(frac * N))
    return heuristic_k(labels, k=k, min_screened=math.ceil(min_frac * N))


def knee(labels: np.ndarray, min_screened: int = 150, step: int | None = None) -> int:
    labels = np.asarray(labels)
    N = len(labels)
    cum = np.concatenate([[0], np.cumsum(labels)])
    for s in _checkpoints(N, step):
        if s < min_screened:
            continue
        rs = cum[s]
        if rs == 0:
            continue
        i = np.arange(1, s)
        # point on the gain curve farthest above the chord (0,0)-(s, rs)
        dist = cum[1:s] * s - i * rs
        kpt = int(i[np.argmax(dist)])
        rk = cum[kpt]
        if rk == 0:
            continue
        ratio = (rk / kpt) / ((rs - rk + 1) / (s - kpt))
        if ratio >= 156 - min(rs, 150):
            return int(s)
    return N


def buscar_p(labels_seen: np.ndarray, N: int, target: float = 0.95,
             max_starts: int = 500) -> float:
    """Lowest p-value for H0: recall < target, over candidate sample start points.

    Start points are taken on a grid of at most ``max_starts`` positions (always
    including the most recent 50 individually), which keeps the check O(1) per call
    for large pools with negligible effect on the stopping point.
    """
    labels_seen = np.asarray(labels_seen)
    s = len(labels_seen)
    if s == 0:
        return 1.0
    cum = np.concatenate([[0], np.cumsum(labels_seen)])
    step = max(1, s // max_starts)
    j = np.unique(np.concatenate([np.arange(0, s, step), np.arange(max(0, s - 50), s)]))
    n = s - j
    k = cum[s] - cum[j]                 # relevant in sample
    r_al = cum[j]                       # relevant before sample
    n_urn = N - j                       # sample + everything not yet screened
    k_tar = np.floor((r_al + k) / target - r_al).astype(int) + 1
    p = np.ones(len(j))
    impossible = k_tar > n_urn
    p[impossible] = 0.0
    ok = ~impossible
    p[ok] = hypergeom.cdf(k[ok], n_urn[ok], k_tar[ok], n[ok])
    return float(p.min())


def buscar(labels: np.ndarray, target: float = 0.95, alpha: float = 0.05,
           step: int | None = None, min_screened: int = 0) -> int:
    labels = np.asarray(labels)
    N = len(labels)
    for s in _checkpoints(N, step or max(1, N // 500)):
        if s < min_screened or labels[:s].sum() == 0:
            continue
        if buscar_p(labels[:s], N, target) < alpha:
            return int(s)
    return N


def target_method(order: np.ndarray, y: np.ndarray, T: int = 10, seed: int = 0) -> tuple[int, float]:
    """Return (records screened, recall) for the target method.

    Cost counts the random target sample plus the ranking prefix, without double counting.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed + 10_007)
    rand = rng.permutation(len(y))
    cum = np.cumsum(y[rand])
    T_eff = min(T, int(y.sum()))
    cut = int(np.searchsorted(cum, T_eff) + 1)
    sample = rand[:cut]
    targets = set(int(t) for t in sample[y[sample] == 1])
    pos = {int(r): i for i, r in enumerate(order)}
    stop = max(pos[t] for t in targets) + 1 if targets else len(order)
    screened = set(int(r) for r in order[:stop]) | set(int(r) for r in sample)
    found = sum(int(y[r]) for r in screened)
    return len(screened), found / max(1, int(y.sum()))


RULES = {
    "heuristic_50": lambda lab: heuristic_k(lab, 50),
    "heuristic_100": lambda lab: heuristic_k(lab, 100),
    "heuristic_200": lambda lab: heuristic_k(lab, 200),
    "safe": safe,
    "knee": knee,
    "buscar_95": lambda lab: buscar(lab, target=0.95, alpha=0.05),
}


def evaluate_all(order: np.ndarray, y: np.ndarray, seed: int = 0) -> list[StopOutcome]:
    labels = np.asarray(y)[order]
    N, R = len(labels), max(1, int(labels.sum()))
    out = []
    for name, rule in RULES.items():
        n = rule(labels)
        out.append(StopOutcome(name, n, labels[:n].sum() / R, n / N))
    n, rec = target_method(order, y, T=10, seed=seed)
    out.append(StopOutcome("target_10", n, rec, n / N))
    return out
