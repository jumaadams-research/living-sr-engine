# Decision log

Every choice that can move a result is recorded here with its reason. Change a decision by
adding a new entry (never by editing an old one), then reference its ID in the commit.

## Question and protocol

**D-01 · Clinical question (2026-12-06).** Nurse-led care vs usual care, adults with type 2
diabetes, HbA1c at ≥ 6 months. Chosen because a recent, transparent meta-analysis exists to
check against (Zhang et al., BMJ Open 2022, 13 RCTs, HbA1c MD −0.68 [−0.85, −0.52]), the
question sits in nursing practice, and new trials keep appearing (13 of the 61 snapshot
records were published after the reference search date).

**D-02 · Eligibility mirrors the reference review.** RCTs, nurse-led intervention, usual-care
comparator, ≥ 6 months follow-up, English. Mirroring its criteria makes disagreements
attributable to extraction and analysis, not to a different question.

**D-03 · Outcome scale.** HbA1c difference in percentage points, intervention minus control.
IFCC values (mmol/mol) are converted with the master-equation slope (÷ 10.929), which is valid
for differences. The reference review labels its estimate "mmol/L"; the magnitudes show it is
percentage points, and it is compared on that basis.

**D-04 · Longest follow-up ≥ 6 months.** When an abstract reports several time points, the
longest is used (Tang 2013: 12 not 6 months; Odnoletkova 2016: 18 not 6 months). This is the
conservative choice for a question about sustained control.

## Retrieval

**D-05 · Strategy versions.** Search strategies live in `config/search_strategies/` and are
never edited in place. v1.0 mirrors the reference review's concepts; v1.1 adds nurse-role
free-text synonyms and an HbA1c block after the audit found eligible trials (Blackberry 2013,
Ismail 2018) that MeSH-led searching misses. Monthly runs search a 35-day window ending on
the run date; the 5-day overlap absorbs indexing lag and duplicates are removed downstream.

**D-06 · Offline snapshot for this build.** The build environment had no network route to
NCBI or Europe PMC, so the replay uses a 61-record snapshot pulled through the PubMed
connector on 2026-12-06 (`data/live/snapshot_manifest.json`). The production path
(`--mode live`) calls E-utilities and Europe PMC directly from GitHub Actions.

## Screening

**D-07 · Model.** TF-IDF (1–2-grams, sublinear) + multinomial naive Bayes with class-balanced
sample weights, retrained on the BMI schedule. Chosen on the benchmark: highest median WSS@95
of the offline models and the cheapest to retrain. Logistic regression and LSA are kept for
comparison; SPECTER2/PubMedBERT embeddings run on Kaggle.

**D-08 · Stopping rule.** `buscar_95` (α = 0.05). It was the only rule that reached ≥ 95%
recall in every benchmark run. It is conservative on small pools; the cost is accepted
because the review's tolerance is "miss ≤ 5%". Records below the stopping point go to the LLM
second screener, never straight to exclusion.

**D-09 · Reference-review labels.** For records up to the reference search date, inclusion
labels come from the reference review (13 included trials, companion reports linked by
`study_id`). Five trials it did not include but that appear to meet its criteria are flagged
for adjudication and analysed only in a sensitivity analysis, so the main analysis stays
comparable to the published one.

**D-10 · Provisional decisions on new records.** Decisions on records published after 2021
were proposed by the build assistant against the written criteria and are marked
`provisional` in `labels.csv`. They must be confirmed by the reviewer; the next run picks up
any change automatically.

## Extraction

**D-11 · Abstract-first extraction with logged human check.** Rule-based extraction from
abstracts with verbatim evidence spans, validated by a schema (CI must contain the estimate,
|MD| ≤ 5 points, a CI or p-value must exist). Every human correction is a row in
`data/live/corrections.csv`. Trials without an analysable abstract contrast are listed as
"awaiting full text", never imputed.

**D-12 · Standard errors from p-values.** When only a p-value is reported, SE = |MD| / z(p/2)
(Altman & Bland 2011). For "p < x", x is used, which can only widen the interval. A
sensitivity analysis restricted to CI-reported trials is always shown.

## Synthesis

**D-13 · Frequentist model.** Random effects, REML τ², Hartung–Knapp–Sidik–Jonkman CI (never
narrower than the Wald CI), t-based prediction interval (k − 2 df). DerSimonian–Laird and REML
Wald are reported alongside. Verified against metafor's BCG example to 4 dp and against
statsmodels on every run; `r/metafor_check.R` repeats the fit in R in CI and fails the job if
the pooled estimates differ by > 0.001.

**D-14 · Bayesian priors.** μ ~ Normal(0, 1): 95% prior mass within ±2 points, wider than any
plausible behavioural effect, so the data dominate. τ ~ HalfNormal(0.5): prior median 0.34
points, matching the between-trial SDs reported in nurse-led and self-management HbA1c
meta-analyses (≈ 0.2–0.6) while leaving room for larger values. `bayes.prior_sensitivity`
refits under alternatives; `r/brms_check.R` is the Stan twin.

**D-15 · GRADE rules.** Applied mechanically by `src/lsr/meta/grade.py` (rules in the module
docstring). Trials without a risk-of-bias assessment count as "some concerns", so
abstract-only evidence is downgraded once for risk of bias until RoB 2 judgements are entered.
MID = 0.3 points; optimal information size = 400 participants.

## Benchmark

**D-16 · Datasets.** The ASReview systematic-review-datasets collection (27 reviews, 80,203
records) runs offline from GitHub CSVs. The SYNERGY set (26 reviews) needs OpenAlex for its
abstracts and runs in the `synergy-benchmark` workflow with the same code.

**D-17 · Simulation protocol.** One random relevant + one random irrelevant record as prior
knowledge (counted as screened), 5 seeds per review and model, BMI batch growth. Once every
relevant record is found, the remaining order cannot change any metric, so it is appended
without retraining.
