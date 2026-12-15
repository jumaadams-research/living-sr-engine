# Frequentist cross-check of the Python engine with metafor (run in GitHub Actions).
# Reads report/data/latest.json, fits REML + Knapp-Hartung, writes report/data/r_metafor.json.
suppressPackageStartupMessages({library(jsonlite); library(metafor)})
res <- fromJSON("report/data/latest.json")
st <- res$analysis$studies
fit <- rma(yi = st$estimate, sei = st$se, method = "REML", test = "knha", slab = st$study_id)
pred <- predict(fit)
egg <- if (nrow(st) >= 3) regtest(fit, model = "lm") else NULL
out <- list(
  k = fit$k, mu = as.numeric(fit$b), lower = fit$ci.lb, upper = fit$ci.ub,
  tau2 = fit$tau2, i2 = fit$I2 / 100, pi_lower = pred$pi.lb, pi_upper = pred$pi.ub,
  egger_p = if (is.null(egg)) NA else egg$pval,
  python_mu = res$analysis$main$mu,
  abs_diff_mu = abs(as.numeric(fit$b) - res$analysis$main$mu)
)
write_json(out, "report/data/r_metafor.json", auto_unbox = TRUE, digits = 8)
print(fit)
if (out$abs_diff_mu > 1e-3) stop("Python and metafor pooled estimates differ by > 0.001")
