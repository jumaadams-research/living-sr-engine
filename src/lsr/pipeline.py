"""End-to-end living update.

``run_update`` is what the monthly GitHub Actions job calls. One call:

1. retrieves records (live APIs, or an offline snapshot when replaying),
2. deduplicates them against everything already in the store,
3. ranks unscreened records with the active-learning model and writes the screening
   queue, plus an audit list of excluded records the model still rates highly,
4. applies the human decisions in ``labels.csv``,
5. proposes and validates effect sizes (human corrections are applied from
   ``corrections.csv``),
6. re-runs the frequentist and Bayesian meta-analyses, sensitivity analyses and GRADE,
7. writes the PRISMA counts, report data and a dated changelog entry.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import dedup, prisma
from .extraction import review
from .meta import frequentist as F
from .meta import grade
from .screening import active_learning as al
from .screening import features
from .store import Store

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | str = ROOT / "config/review.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    v = cfg["search"]["active_strategy"]
    cfg["strategy"] = yaml.safe_load((Path(path).parent / "search_strategies" / f"{v}.yaml").read_text())
    return cfg


# ------------------------------------------------------------------ retrieval
def retrieve_live(cfg: dict, since: str | None, until: str | None) -> pd.DataFrame:  # pragma: no cover
    from .retrieval.europepmc import EuropePMC
    from .retrieval.pubmed import PubMed

    st = cfg["strategy"]
    rows = PubMed().run(" ".join(st["pubmed"].split()), mindate=since and since.replace("-", "/"),
                        maxdate=until and until.replace("-", "/"))
    if "europepmc" in cfg["search"]["sources"]:
        rows += EuropePMC().run(" ".join(st["europepmc"].split()), since=since, until=until)
    return pd.DataFrame(rows)


def retrieve_snapshot(snapshot: Path, max_year: int | None, min_year: int | None = None) -> pd.DataFrame:
    df = pd.read_json(snapshot, lines=True, dtype={"pmid": str})
    if max_year is not None:
        df = df[df.year <= max_year]
    if min_year is not None:
        df = df[df.year >= min_year]
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ screening
def screening_step(records: pd.DataFrame, decisions: pd.DataFrame, model: str, feat: str,
                   out: Path) -> dict:
    texts = features.record_text(records)
    X = features.build(texts, feat)
    dec = decisions.set_index("pmid")["decision"]
    lab_mask = records.pmid.isin(dec.index).to_numpy()
    labelled = np.flatnonzero(lab_mask)
    y_lab = (records.pmid[lab_mask].map(dec) == "include").astype(int).to_numpy()

    # 1) rank everything that has no decision yet -> screening queue
    queue = al.rank_unlabelled(X, labelled, y_lab, model=model)
    q = records.iloc[queue][["pmid", "year", "title"]].copy()
    q["rank"] = range(1, len(q) + 1)
    q.to_csv(out / "screening_queue.csv", index=False)

    # 2) out-of-fold scores for every labelled record (audit + plots): a record is never
    #    scored by a model that saw its own label, so includes do not trivially rank top.
    from sklearn.model_selection import StratifiedKFold

    from .screening import models as M
    score = np.zeros(len(records))
    if len(set(y_lab)) == 2 and min(np.bincount(y_lab)) >= 2:
        k = int(min(5, min(np.bincount(y_lab))))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(labelled, y_lab):
            clf = M.make(model).fit(X[labelled[tr]], y_lab[tr])
            score[labelled[te]] = clf.score(X[labelled[te]])
        unl = np.setdiff1d(np.arange(len(records)), labelled)
        if len(unl):
            score[unl] = M.make(model).fit(X[labelled], y_lab).score(X[unl])
    rec = records.assign(score=score, decision=records.pmid.map(dec))
    # audit: excluded records that look like includes (possible errors in either direction)
    thr = np.quantile(score[rec.decision == "include"], 0.25) if (rec.decision == "include").any() else np.inf
    audit = rec[(rec.decision == "exclude") & (rec.score >= thr)].sort_values("score", ascending=False)
    audit[["pmid", "year", "title", "score"]].to_csv(out / "screening_audit.csv", index=False)
    return {"n_queue": int(len(q)), "n_audit": int(len(audit)), "scores": rec[["pmid", "score", "decision"]]}


def rank_new_with_baseline(records: pd.DataFrame, baseline_pmids: set, decisions: pd.DataFrame,
                           model: str, feat: str) -> pd.DataFrame:
    """Train on baseline decisions only, rank the update batch (what the reviewer would see)."""
    X = features.build(features.record_text(records), feat)
    dec = decisions.set_index("pmid")["decision"]
    base = records.pmid.isin(baseline_pmids).to_numpy()
    lab = np.flatnonzero(base)
    y = (records.pmid[base].map(dec) == "include").astype(int).to_numpy()
    order = al.rank_unlabelled(X, lab, y, model=model)
    new = records.iloc[order][["pmid", "year", "title"]].copy()
    new["rank"] = range(1, len(new) + 1)
    new["decision"] = new.pmid.map(dec)
    return new


# ------------------------------------------------------------------ analysis
def analyse(est: list, studies: pd.DataFrame, cfg: dict, years: dict, run_bayes: bool = True) -> dict:
    y = np.array([e.estimate for e in est])
    se = np.array([e.se for e in est])
    lab = [e.study_id for e in est]
    fcfg = cfg["analysis"]["frequentist"]
    res = {"studies": [{"study_id": e.study_id, "pmid": e.pmid, "estimate": e.estimate,
                        "se": e.se, "se_method": e.se_method, "lower": e.estimate - 1.96 * e.se,
                        "upper": e.estimate + 1.96 * e.se, "timepoint_months": e.timepoint_months,
                        "method": e.method, "flags": e.flags, "evidence": e.evidence,
                        "year": years.get(e.study_id)} for e in est]}
    main = F.random_effects(y, se, method=fcfg["tau2"], hksj=fcfg["hksj"])
    res["main"] = main.dict()
    res["dl"] = F.random_effects(y, se, method="DL", hksj=False).dict()
    res["reml_wald"] = F.random_effects(y, se, method="REML", hksj=False).dict()
    w = 1 / (se ** 2 + main.tau2)
    for s, wi in zip(res["studies"], w / w.sum()):
        s["weight"] = float(wi)
    res["egger"] = F.egger(y, se)
    res["leave_one_out"] = F.leave_one_out(y, se, lab, method=fcfg["tau2"], hksj=fcfg["hksj"])
    res["cumulative"] = F.cumulative(y, se, lab, [years.get(s, 0) for s in lab],
                                     method=fcfg["tau2"], hksj=fcfg["hksj"])
    try:
        from statsmodels.stats.meta_analysis import combine_effects
        ce = combine_effects(y, se ** 2, method_re="dl")
        sf = ce.summary_frame().loc["random effect"]
        res["statsmodels_dl_check"] = {"mu": float(sf["eff"]), "lower": float(sf["ci_low"]),
                                       "upper": float(sf["ci_upp"])}
    except Exception as e:  # pragma: no cover
        res["statsmodels_dl_check"] = {"error": str(e)}
    if run_bayes:
        from .meta import bayes
        b = cfg["analysis"]["bayes"]
        out = bayes.fit(y, se, labels=lab, prior_mu_mean=b["prior_mu"][0], prior_mu_sd=b["prior_mu"][1],
                        prior_tau_sd=b["prior_tau_sd"], draws=b["draws"], chains=b["chains"])
        res["bayes_draws"] = {"mu": out.pop("_mu_draws").tolist(), "tau": out.pop("_tau_draws").tolist()}
        res["bayes"] = out
    n_map = studies.groupby("study_id")["n_randomised"].first().to_dict()
    gstud = [{"weight": s["weight"], "rob": "not assessed", "n": _int(n_map.get(s["study_id"]))}
             for s in res["studies"]]
    res["grade"] = grade.rate(res["main"], gstud, res["egger"], mid=cfg["analysis"]["mid"],
                              ois=cfg["analysis"]["optimal_information_size"],
                              indirectness=cfg["analysis"]["indirectness"])
    return res


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ orchestration
def run_update(run_date: str, mode: str = "replay", snapshot: Path | None = None,
               max_year: int | None = None, min_year: int | None = None,
               data_dir: Path = ROOT / "data/live", out_dir: Path = ROOT / "report/data",
               db: Path = ROOT / "data/live/lsr.duckdb", since: str | None = None,
               run_bayes: bool = True) -> dict:
    cfg = load_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"run-{run_date}"
    store = Store(db)
    version = cfg["search"]["active_strategy"]

    # 1. retrieve
    if mode == "live":
        batch = retrieve_live(cfg, since, run_date)
    else:
        batch = retrieve_snapshot(snapshot, max_year, min_year)
    n_retrieved = len(batch)
    by_source = batch.source.value_counts().to_dict() if n_retrieved else {}

    # 2. dedup within batch, then against the store
    batch, n_dup_within = dedup.deduplicate(batch) if n_retrieved else (batch, 0)
    known = store.known_ids()
    if len(known):
        both = pd.concat([known.assign(_known=True), batch.assign(_known=False)], ignore_index=True)
        cl = dedup.cluster(both)
        known_clusters = set(cl[both._known.to_numpy()])
        is_new = ~cl[~both._known.to_numpy()].isin(known_clusters).to_numpy()
        n_dup_store = int((~is_new).sum())
        batch = batch[is_new].reset_index(drop=True)
    else:
        n_dup_store = 0
    n_new = store.add_records(batch.drop(columns=[c for c in ("cluster", "n_sources") if c in batch]),
                              run_id, run_date, version)
    store.log_run(run_id=run_id, run_date=run_date, mode=mode, search_version=version,
                  n_retrieved=n_retrieved, n_duplicates=n_dup_within + n_dup_store, n_new=n_new,
                  notes=json.dumps(by_source))

    # 3-4. screening + decisions
    baseline_pmids = set(known.pmid) if len(known) else set()
    records = store.records()
    labels = pd.read_csv(data_dir / "labels.csv", dtype={"pmid": str}).fillna("")
    labels = labels[labels.pmid.isin(records.pmid)]
    store.set_decisions(labels, run_id)
    sc = screening_step(records, labels, cfg["screening"]["model"], cfg["screening"]["features"], out_dir)
    sc["scores"].to_csv(out_dir / "screening_scores.csv", index=False)
    if baseline_pmids and n_new:
        upd = rank_new_with_baseline(records, baseline_pmids, labels, cfg["screening"]["model"],
                                     cfg["screening"]["features"])
        upd.to_csv(out_dir / "update_ranking.csv", index=False)
        sc["update_ranking"] = upd.drop(columns=["title"]).to_dict("records")

    # 5. extraction
    studies = pd.read_csv(data_dir / "studies.csv", dtype={"pmid": str})
    inc_pmids = set(labels.loc[labels.decision == "include", "pmid"])
    inc_studies = list(dict.fromkeys(studies.loc[studies.pmid.isin(inc_pmids), "study_id"]))
    props = review.propose(records, studies, inc_studies)
    props.to_csv(out_dir / "extraction_proposals.csv", index=False)
    corr = pd.read_csv(data_dir / "corrections.csv", dtype={"pmid": str})
    est_raw, _, log_raw = review.finalise(props, corr.iloc[0:0])          # before human check
    est, awaiting, log = review.finalise(props, corr)                    # after human check
    log.to_csv(out_dir / "extraction_log.csv", index=False)
    awaiting.to_csv(out_dir / "awaiting_full_text.csv", index=False)
    caught = log_raw[log_raw.event.str.startswith("validation failed")] if len(log_raw) else log_raw

    # 6. analysis
    rec_year = records.set_index("pmid")["year"].to_dict()
    prim = studies[studies.primary_report == 1].set_index("study_id")["pmid"]
    years = {s: int(rec_year.get(prim.get(s), 0) or 0) for s in studies.study_id.unique()}
    result = {"run_id": run_id, "run_date": run_date}
    if len(est) >= 2:
        result["analysis"] = analyse(est, studies, cfg, years, run_bayes=run_bayes)
        m, g = result["analysis"]["main"], result["analysis"]["grade"]
        store.log_estimate({"run_id": run_id, "run_date": run_date, "analysis": "main", **{
            k: m[k] for k in ("k", "mu", "lower", "upper", "tau", "i2", "pi_lower", "pi_upper")},
            "certainty": g["certainty"]})
        # sensitivity 1: CI-derived SEs only
        ci_only = [e for e in est if e.se_method == "from 95% CI"]
        if len(ci_only) >= 2:
            r = F.random_effects([e.estimate for e in ci_only], [e.se for e in ci_only],
                                 method="REML", hksj=True)
            result["analysis"]["sens_ci_only"] = r.dict() | {"studies": [e.study_id for e in ci_only]}
        # sensitivity 2: add eligible-looking trials the reference review did not include
        flagged = set(labels.loc[(labels.flag != "") & (labels.decision == "exclude"), "pmid"])
        fl_studies = list(dict.fromkeys(studies.loc[studies.pmid.isin(flagged), "study_id"]))
        props2 = review.propose(records, studies, fl_studies)
        est2, _, _ = review.finalise(props2, corr)
        if est2:
            allest = est + est2
            r = F.random_effects([e.estimate for e in allest], [e.se for e in allest],
                                 method="REML", hksj=True)
            result["analysis"]["sens_plus_flagged"] = r.dict() | {
                "added": [{"study_id": e.study_id, "estimate": e.estimate, "se": e.se} for e in est2]}

    # 7. PRISMA
    dec = labels.set_index("pmid")["decision"]
    n_inc_reports = int((dec == "include").sum())
    runs = store.runs()
    ident: dict[str, int] = {}
    for note in runs.notes:
        for k, v in (json.loads(note) if note else {}).items():
            ident[k] = ident.get(k, 0) + int(v)
    result["prisma"] = {
        "identified": ident or {"pubmed": 0},
        "duplicates": int(runs.n_duplicates.sum()),
        "screened": int(len(records)), "excluded_ta": int(len(records) - n_inc_reports),
        "sought": n_inc_reports, "not_retrieved": 0, "assessed": n_inc_reports, "excluded_ft": {},
        "included": len(inc_studies), "included_ma": len(est), "awaiting": len(awaiting)}
    (out_dir / "prisma.svg").write_text(prisma.svg(result["prisma"]))
    result["screening"] = {k: v for k, v in sc.items() if k != "scores"}
    result["extraction"] = {"n_included_studies": len(inc_studies), "n_estimates": len(est),
                            "n_awaiting": len(awaiting), "caught_by_validation": caught.to_dict("records"),
                            "n_corrections": int(len(corr))}
    result["runs"] = store.runs().astype(str).to_dict("records")
    (out_dir / f"{run_id}.json").write_text(json.dumps(result, indent=1, default=_json))
    (out_dir / "latest.json").write_text(json.dumps(result, indent=1, default=_json))
    return result


def _json(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, (dt.date, pd.Timestamp)):
        return str(o)
    raise TypeError(type(o))
