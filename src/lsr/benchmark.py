"""Benchmark the screening engine on completed, fully labelled systematic reviews.

Two dataset sources are supported:

``synergy``   The SYNERGY collection (De Bruin et al., 2023) via the ``synergy-dataset``
              package. Building it pulls titles/abstracts from OpenAlex, so it needs open
              internet (GitHub Actions, Kaggle, a laptop).
``asreview``  The ASReview systematic-review-datasets collection (27 reviews, titles,
              abstracts and inclusion labels as CSV on GitHub). Used when OpenAlex is
              unreachable; six of its reviews are also in SYNERGY.

Each (dataset, model, seed) run is written to its own JSON file, so the benchmark is
resumable and trivially parallel.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, stopping
from .screening import active_learning as al
from .screening import features

ASREVIEW_INDEX = ("https://raw.githubusercontent.com/asreview/synergy-dataset/master/index.csv")

CONFIGS = {
    "tfidf+nb": ("tfidf", "nb"),
    "tfidf+logistic": ("tfidf", "logistic"),
    "lsa+logistic": ("lsa", "logistic"),
    "specter2+logistic": ("sbert:specter2", "logistic"),
    "pubmedbert+logistic": ("sbert:pubmedbert", "logistic"),
    "random": (None, None),
}


# ---------------------------------------------------------------- datasets
def load_asreview_dir(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(Path(raw_dir).glob("*.csv")):
        df = pd.read_csv(f)
        df = df[df["label_included"].isin([0, 1])].reset_index(drop=True)
        out[f.stem] = df[["title", "abstract", "label_included"]]
    return out


def load_synergy(names: list[str] | None = None, which: str = "synergy") -> dict[str, pd.DataFrame]:  # pragma: no cover - needs internet
    """Load SYNERGY (``which="synergy"``, the 26 reviews of De Bruin et al. 2023) or
    SYNERGY+ (``which="synergy_plus"``, 114 reviews). Downloads from Dataverse on first use."""
    import os

    os.environ["SYNERGY_SET"] = which
    from synergy_dataset import Dataset, iter_datasets

    out = {}
    for d in iter_datasets():
        if names and d.name not in names:
            continue
        df = Dataset(d.name).to_frame()
        out[d.name] = df[["title", "abstract", "label_included"]].reset_index(drop=True)
    return out


# ---------------------------------------------------------------- one run
def _curve(labels: np.ndarray, points: int = 101) -> list[float]:
    rc = metrics.recall_curve(labels)
    idx = np.clip(np.round(np.linspace(0, 1, points) * len(rc)).astype(int) - 1, 0, len(rc) - 1)
    return [round(float(v), 4) for v in rc[idx]]


def run_one(name: str, df: pd.DataFrame, config: str, seed: int, X=None) -> dict:
    y = df["label_included"].to_numpy().astype(int)
    t0 = time.time()
    feat, model = CONFIGS[config]
    if config == "random":
        sim = al.random_order(y, seed)
    else:
        if X is None:
            X = features.build(features.record_text(df), feat)
        sim = al.simulate(X, y, model=model, seed=seed)
    row = {"dataset": name, "config": config, "seed": seed,
           **metrics.summary(sim.labels), "n_trainings": sim.n_trainings,
           "seconds": round(time.time() - t0, 2), "curve": _curve(sim.labels)}
    row["stopping"] = [{"rule": o.rule, "n_screened": int(o.n_screened),
                        "recall": float(o.recall), "pct_screened": float(o.pct_screened),
                        "reached_95": bool(o.reached_95)}
                       for o in stopping.evaluate_all(sim.order, y, seed)]
    return row


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def run(datasets: dict[str, pd.DataFrame], configs: list[str], seeds: list[int],
        out_dir: str | Path, n_jobs: int = 1) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, df in datasets.items():
        for cfg in configs:
            todo = [s for s in seeds if not (out_dir / f"{name}__{cfg}__{s}.json").exists()]
            if todo:
                jobs.append((name, df, cfg, todo))

    def work(name, df, cfg, todo):
        feat = CONFIGS[cfg][0]
        X = features.build(features.record_text(df), feat) if feat else None
        for s in todo:
            row = run_one(name, df, cfg, s, X=X)
            (out_dir / f"{name}__{cfg}__{s}.json").write_text(json.dumps(row, default=_jsonable))
            print(f"{name:40s} {cfg:16s} seed={s} wss95={row['wss95']:.3f} "
                  f"({row['seconds']}s)", flush=True)

    if n_jobs == 1:
        for j in jobs:
            work(*j)
    else:
        from joblib import Parallel, delayed
        # biggest datasets first for better load balancing
        jobs.sort(key=lambda j: -len(j[1]))
        Parallel(n_jobs=n_jobs, backend="loky")(delayed(work)(*j) for j in jobs)


def ensure_runs(out_dir: str | Path) -> Path:
    """Unpack ``runs.tar.gz`` (how run files are stored in git) if the folder is absent."""
    out_dir = Path(out_dir)
    tar = out_dir.parent / "runs.tar.gz"
    if not any(out_dir.glob("*.json")) and tar.exists():
        import tarfile
        with tarfile.open(tar) as t:
            t.extractall(out_dir.parent, filter="data")
    return out_dir


def collect(out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-run metrics, per-run stopping outcomes)."""
    out_dir = ensure_runs(out_dir)
    runs, stops = [], []
    for f in sorted(Path(out_dir).glob("*.json")):
        r = json.loads(f.read_text())
        st = r.pop("stopping")
        r.pop("curve")
        runs.append(r)
        for s in st:
            stops.append({"dataset": r["dataset"], "config": r["config"], "seed": r["seed"],
                          "n_records": r["n_records"], "n_relevant": r["n_relevant"], **s})
    return pd.DataFrame(runs), pd.DataFrame(stops)


def curves(out_dir: str | Path) -> pd.DataFrame:
    out_dir = ensure_runs(out_dir)
    rows = []
    for f in sorted(Path(out_dir).glob("*.json")):
        r = json.loads(f.read_text())
        for i, v in enumerate(r["curve"]):
            rows.append({"dataset": r["dataset"], "config": r["config"], "seed": r["seed"],
                         "pct_screened": i / (len(r["curve"]) - 1), "recall": v})
    return pd.DataFrame(rows)
