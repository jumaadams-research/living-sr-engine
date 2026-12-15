"""Replay the living review from the offline PubMed snapshot.

Run 1 (2021-12-23) reproduces the reference review's evidence base (records up to 2021).
Run 2 (2026-12-06) is the first living update: records published 2022 onwards.
In production the same `run_update` is called monthly with mode="live".
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lsr import pipeline  # noqa: E402

snap = ROOT / "data/live/snapshot_pubmed_2026-12-06.jsonl"
db = ROOT / "data/live/lsr.duckdb"
out = ROOT / "report/data"
if db.exists():
    db.unlink()
if out.exists():
    shutil.rmtree(out)
r1 = pipeline.run_update("2021-12-23", snapshot=snap, max_year=2021, db=db, out_dir=out)
r2 = pipeline.run_update("2026-12-06", snapshot=snap, min_year=2022, db=db, out_dir=out)
for r in (r1, r2):
    m = r["analysis"]["main"]
    print(r["run_id"], "k =", m["k"], f"mu = {m['mu']:.3f} [{m['lower']:.3f}, {m['upper']:.3f}]",
          "GRADE:", r["analysis"]["grade"]["certainty"])
