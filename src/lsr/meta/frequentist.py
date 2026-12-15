"""Frequentist random-effects meta-analysis (inverse variance).

Implements DerSimonian-Laird and REML estimators of tau^2, the Hartung-Knapp-Sidik-Jonkman
(HKSJ) adjustment, prediction intervals (Higgins, Thompson & Spiegelhalter 2009),
Egger's regression test, leave-one-out and cumulative meta-analysis. Results are
cross-checked against ``statsmodels`` and, in CI, against R ``metafor`` (r/metafor.R).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class MAResult:
    k: int
    mu: float
    se: float
    lower: float
    upper: float
    p: float
    tau2: float
    tau: float
    i2: float
    q: float
    q_p: float
    pi_lower: float
    pi_upper: float
    method: str

    def dict(self) -> dict:
        return asdict(self)


def _tau2_dl(y, v):
    w = 1 / v
    mu_fe = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - mu_fe) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    return max(0.0, (q - (len(y) - 1)) / c) if c > 0 else 0.0


def _tau2_reml(y, v, tol=1e-10, max_iter=1000):
    """REML via the fixed-point iteration of Viechtbauer (2005), started at DL."""
    t2 = _tau2_dl(y, v)
    for _ in range(max_iter):
        w = 1 / (v + t2)
        mu = np.sum(w * y) / np.sum(w)
        new = max(0.0, np.sum(w ** 2 * ((y - mu) ** 2 - v)) / np.sum(w ** 2) + 1 / np.sum(w))
        if abs(new - t2) < tol:
            return float(new)
        t2 = new
    return float(t2)


def random_effects(y, se, method: str = "REML", hksj: bool = True, level: float = 0.95) -> MAResult:
    y, se = np.asarray(y, float), np.asarray(se, float)
    v = se ** 2
    k = len(y)
    t2 = _tau2_reml(y, v) if method.upper() == "REML" else _tau2_dl(y, v)
    w = 1 / (v + t2)
    mu = float(np.sum(w * y) / np.sum(w))
    se_mu = float(np.sqrt(1 / np.sum(w)))

    w_fe = 1 / v
    mu_fe = np.sum(w_fe * y) / np.sum(w_fe)
    q = float(np.sum(w_fe * (y - mu_fe) ** 2))
    q_p = float(stats.chi2.sf(q, k - 1)) if k > 1 else float("nan")
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0

    a = 1 - level
    if hksj and k > 1:
        qh = float(np.sum(w * (y - mu) ** 2) / (k - 1))
        se_mu = se_mu * np.sqrt(max(1.0, qh))  # "modified" HKSJ: never narrower than standard
        crit = stats.t.ppf(1 - a / 2, k - 1)
        p = float(2 * stats.t.sf(abs(mu / se_mu), k - 1))
    else:
        crit = stats.norm.ppf(1 - a / 2)
        p = float(2 * stats.norm.sf(abs(mu / se_mu)))
    lo, hi = mu - crit * se_mu, mu + crit * se_mu
    if k > 2:
        tp = stats.t.ppf(1 - a / 2, k - 2)
        half = tp * np.sqrt(t2 + se_mu ** 2)
        pi = (mu - half, mu + half)
    else:
        pi = (float("nan"), float("nan"))
    return MAResult(k, mu, se_mu, float(lo), float(hi), p, float(t2), float(np.sqrt(t2)), float(i2),
                    q, q_p, float(pi[0]), float(pi[1]),
                    f"{method.upper()}{' + HKSJ' if hksj and k > 1 else ''}")


def egger(y, se) -> dict:
    """Egger's regression test for small-study effects (meaningful only for k >= 10)."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    if k < 3:
        return {"k": k, "intercept": float("nan"), "p": float("nan"), "assessable": False}
    z, prec = y / se, 1 / se
    X = np.column_stack([np.ones(k), prec])
    beta, *_ = np.linalg.lstsq(X, z, rcond=None)
    resid = z - X @ beta
    s2 = resid @ resid / (k - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    t = beta[0] / np.sqrt(cov[0, 0])
    return {"k": k, "intercept": float(beta[0]), "p": float(2 * stats.t.sf(abs(t), k - 2)),
            "assessable": k >= 10}


def leave_one_out(y, se, labels, **kw) -> list[dict]:
    out = []
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        r = random_effects(np.asarray(y)[m], np.asarray(se)[m], **kw)
        out.append({"omitted": labels[i], "mu": r.mu, "lower": r.lower, "upper": r.upper,
                    "tau2": r.tau2})
    return out


def cumulative(y, se, labels, order, **kw) -> list[dict]:
    """Cumulative meta-analysis in the given order (e.g. publication year)."""
    idx = np.argsort(order, kind="stable")
    out = []
    for j in range(1, len(idx) + 1):
        sel = idx[:j]
        r = random_effects(np.asarray(y)[sel], np.asarray(se)[sel], **kw)
        out.append({"added": labels[idx[j - 1]], "order": float(np.asarray(order)[idx[j - 1]]),
                    "k": j, "mu": r.mu, "lower": r.lower, "upper": r.upper})
    return out
