"""Download the 27 labelled reviews of the ASReview benchmark collection (~116 MB of CSV)."""
import csv
import io
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data/benchmark/asreview_index.csv"
OUT = ROOT / "data/benchmark/raw"
OUT.mkdir(parents=True, exist_ok=True)
for row in csv.DictReader(io.StringIO(INDEX.read_text())):
    dest = OUT / f"{row['dataset_id']}.csv"
    if not dest.exists():
        print("downloading", row["dataset_id"])
        urllib.request.urlretrieve(row["url"], dest)
print("done:", len(list(OUT.glob("*.csv"))), "datasets in", OUT)
