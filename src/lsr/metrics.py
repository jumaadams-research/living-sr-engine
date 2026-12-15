"""Screening performance metrics computed from a label sequence in screening order."""
from __future__ import annotations

import math

import numpy as np


def recall_curve(labels: np.ndarray) -> np.ndarray:
    """Recall after screening 1..N records."""
    labels = np.asarray(labels)
    return np.cumsum(labels) / max(1, labels.sum())


def n_to_recall(labels: np.ndarray, r: float) -> int:
    """Records screened until at least a fraction ``r`` of relevant records was found."""
    labels = np.asarray(labels)
    need = math.ceil(r * labels.sum() - 1e-9)
    if need <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(labels), need) + 1)


def wss(labels: np.ndarray, r: float = 0.95) -> float:
    """Work saved over sampling at recall r (Cohen et al. 2006): (N - n_r)/N - (1 - r)."""
    N = len(labels)
    return (N - n_to_recall(labels, r)) / N - (1 - r)


def rrf(labels: np.ndarray, pct: float = 0.10) -> float:
    """Recall after screening ``pct`` of the records."""
    n = int(round(pct * len(labels)))
    return float(recall_curve(labels)[max(n - 1, 0)])


def atd(labels: np.ndarray) -> float:
    """Average time to discovery, as a fraction of N (lower is better)."""
    pos = np.flatnonzero(np.asarray(labels) == 1) + 1
    return float(pos.mean() / len(labels))


def summary(labels: np.ndarray) -> dict:
    N, R = len(labels), int(np.sum(labels))
    return {
        "n_records": N,
        "n_relevant": R,
        "prevalence": R / N,
        "wss95": wss(labels, 0.95),
        "wss100": wss(labels, 1.0),
        "rrf10": rrf(labels, 0.10),
        "atd": atd(labels),
        "n_to_95": n_to_recall(labels, 0.95),
        "n_to_100": n_to_recall(labels, 1.0),
        "pct_screened_95": n_to_recall(labels, 0.95) / N,
    }
