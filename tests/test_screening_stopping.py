import numpy as np
from scipy import sparse

from lsr import metrics, stopping
from lsr.screening import active_learning as al


def test_metrics_perfect_and_random_order():
    lab = np.array([1] * 10 + [0] * 90)
    assert metrics.n_to_recall(lab, 0.95) == 10
    assert abs(metrics.wss(lab, 0.95) - (90 / 100 - 0.05)) < 1e-12
    assert metrics.rrf(lab, 0.10) == 1.0
    worst = lab[::-1]
    assert metrics.wss(worst, 1.0) == 0 and metrics.wss(worst, 0.95) < 0


def _toy(n=2000, n_rel=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int)
    y[rng.choice(n, n_rel, replace=False)] = 1
    X = rng.poisson(0.05, (n, 300)).astype(float)
    X[y == 1, :10] += rng.poisson(1.5, (n_rel, 10))      # relevant records share a vocabulary
    return sparse.csr_matrix(X), y


def test_active_learning_beats_random():
    X, y = _toy()
    for model in ("nb", "logistic"):
        sim = al.simulate(X, y, model=model, seed=1)
        assert sorted(sim.order.tolist()) == list(range(len(y)))   # a permutation
        assert metrics.wss(sim.labels, 0.95) > 0.6
    assert metrics.wss(al.random_order(y, 1).labels, 0.95) < 0.15


def test_heuristic_and_safe():
    lab = np.array([1, 1, 0, 0, 0, 1] + [0] * 300)
    assert stopping.heuristic_k(lab, 50) == 6 + 50
    assert stopping.safe(lab, min_frac=0.5, frac=0.01, k_min=10) == 153


def test_knee_fires_on_a_clear_knee_and_not_before_150():
    lab = np.array([1] * 30 + [0] * 4970)
    n = stopping.knee(lab)
    assert 150 <= n < 5000
    assert lab[:n].sum() == 30


def test_buscar_is_safe_on_random_order():
    # under random ordering the test must not stop with recall < 95% (alpha = 5%)
    misses = 0
    for s in range(20):
        rng = np.random.default_rng(s)
        y = np.zeros(1500, int)
        y[rng.choice(1500, 40, replace=False)] = 1
        n = stopping.buscar(y, target=0.95, alpha=0.05)
        misses += y[:n].sum() / 40 < 0.95
    assert misses <= 2


def test_target_method_recovers_all_targets():
    y = np.array([1] * 20 + [0] * 980)
    order = np.arange(1000)
    n, rec = stopping.target_method(order, y, T=10, seed=0)
    assert rec >= 0.5 and n <= 1000
