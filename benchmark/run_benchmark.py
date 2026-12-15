"""Run the screening benchmark.

Examples
--------
Offline collection (27 reviews, CSV on GitHub):
    python benchmark/run_benchmark.py --source asreview --raw data/benchmark/raw

Full SYNERGY (26 reviews, needs OpenAlex access, e.g. in GitHub Actions):
    python benchmark/run_benchmark.py --source synergy --configs tfidf+nb tfidf+logistic

Biomedical embeddings on a Kaggle GPU:
    python benchmark/run_benchmark.py --source synergy --configs specter2+logistic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lsr import benchmark as B  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["asreview", "synergy"], default="asreview")
    ap.add_argument("--which", choices=["synergy", "synergy_plus"], default="synergy")
    ap.add_argument("--raw", default="data/benchmark/raw")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--configs", nargs="*",
                    default=["tfidf+nb", "tfidf+logistic", "lsa+logistic", "random"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    if a.source == "asreview":
        data = B.load_asreview_dir(a.raw)
    else:
        data = B.load_synergy(a.datasets, which=a.which)
    if a.datasets:
        data = {k: v for k, v in data.items() if k in a.datasets}
    out = a.out or f"benchmark/results/{a.which if a.source == 'synergy' else a.source}/runs"
    B.run(data, a.configs, list(range(a.seeds)), out, n_jobs=a.jobs)


if __name__ == "__main__":
    main()
