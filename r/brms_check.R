# Bayesian twin of src/lsr/meta/bayes.py using brms (Stan). Same priors as config/review.yaml:
#   mu ~ Normal(0, 1), tau ~ HalfNormal(0.5)  (brms puts the half-normal on the sd class).
suppressPackageStartupMessages({library(jsonlite); library(brms)})
res <- fromJSON("report/data/latest.json")
st <- res$analysis$studies
d <- data.frame(yi = st$estimate, sei = st$se, study = st$study_id)
priors <- c(prior(normal(0, 1), class = Intercept), prior(normal(0, 0.5), class = sd))
fit <- brm(yi | se(sei) ~ 1 + (1 | study), data = d, prior = priors, chains = 4, iter = 4000,
           warmup = 2000, seed = 2026, control = list(adapt_delta = 0.99), refresh = 0)
dr <- as_draws_df(fit)
mu <- dr$b_Intercept; tau <- dr$sd_study__Intercept
out <- list(mu_median = median(mu), mu_ci = unname(quantile(mu, c(.025, .975))),
            tau_median = median(tau), p_below_0 = mean(mu < 0),
            python_mu_median = res$analysis$bayes$mu_median,
            rhat_max = max(rhat(fit), na.rm = TRUE))
write_json(out, "report/data/r_brms.json", auto_unbox = TRUE, digits = 6)
print(summary(fit))
