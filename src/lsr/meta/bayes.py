"""Bayesian random-effects meta-analysis (PyMC; R/brms twin in r/brms.R).

Model (normal-normal hierarchical, non-centred):
    y_i ~ Normal(theta_i, se_i)
    theta_i = mu + tau * z_i,  z_i ~ Normal(0, 1)
    mu  ~ Normal(prior_mu_mean, prior_mu_sd)
    tau ~ HalfNormal(prior_tau_sd)

Default priors are on the HbA1c percentage-point scale and are justified in
docs/decision_log.md (D-07): mu ~ N(0, 1) puts 95 % of prior mass within +/-2 pp, wider
than any plausible behavioural-intervention effect; tau ~ HalfNormal(0.5) gives a prior
median of ~0.34 pp, matching the between-trial SDs seen in nurse-led and
self-management HbA1c meta-analyses (0.2-0.6 pp) while allowing larger values.
"""
from __future__ import annotations

import numpy as np


def fit(y, se, labels=None, prior_mu_mean: float = 0.0, prior_mu_sd: float = 1.0,
        prior_tau_sd: float = 0.5, draws: int = 2000, tune: int = 2000, chains: int = 4,
        seed: int = 2026, thresholds=(0.0, -0.3, -0.5)) -> dict:
    import arviz as az
    import pymc as pm

    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    with pm.Model():
        mu = pm.Normal("mu", prior_mu_mean, prior_mu_sd)
        tau = pm.HalfNormal("tau", prior_tau_sd)
        z = pm.Normal("z", 0, 1, shape=k)
        theta = pm.Deterministic("theta", mu + tau * z)
        pm.Normal("y", theta, se, observed=y)
        pm.Deterministic("y_new", mu + tau * pm.Normal("z_new", 0, 1))
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1, random_seed=seed,
                          target_accept=0.95, progressbar=False)
    post = idata.posterior
    mu_s = post["mu"].values.ravel()
    tau_s = post["tau"].values.ravel()
    new_s = post["y_new"].values.ravel()
    summ = az.summary(idata, var_names=["mu", "tau"])
    n_div = int(idata.sample_stats["diverging"].values.sum())

    def ci(a):
        return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]

    shrunk = post["theta"].values.reshape(-1, k)
    return {
        "k": k,
        "mu_mean": float(mu_s.mean()), "mu_median": float(np.median(mu_s)), "mu_ci": ci(mu_s),
        "tau_median": float(np.median(tau_s)), "tau_ci": ci(tau_s),
        "pred_ci": ci(new_s),
        "prob_below": {str(t): float((mu_s < t).mean()) for t in thresholds},
        "rhat_max": float(summ["r_hat"].max()), "ess_bulk_min": float(summ["ess_bulk"].min()),
        "divergences": n_div,
        "priors": {"mu": f"Normal({prior_mu_mean}, {prior_mu_sd})", "tau": f"HalfNormal({prior_tau_sd})"},
        "theta": [{"study": (labels[i] if labels is not None else str(i)),
                   "mean": float(shrunk[:, i].mean()), "ci": ci(shrunk[:, i])} for i in range(k)],
        "_mu_draws": mu_s, "_tau_draws": tau_s,
    }


def prior_sensitivity(y, se, grid=((1.0, 0.5), (1.0, 1.0), (0.5, 0.25), (2.0, 0.5)), **kw) -> list[dict]:
    """Refit under alternative (mu_sd, tau_sd) priors."""
    out = []
    for mu_sd, tau_sd in grid:
        r = fit(y, se, prior_mu_sd=mu_sd, prior_tau_sd=tau_sd, draws=1000, tune=1000, **kw)
        out.append({"prior_mu_sd": mu_sd, "prior_tau_sd": tau_sd, "mu_median": r["mu_median"],
                    "mu_ci": r["mu_ci"], "tau_median": r["tau_median"],
                    "p_below_0": r["prob_below"]["0.0"]})
    return out
