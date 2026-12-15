"""Regenerate report/changelog.md from the run history in the store (newest first)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


from lsr.store import Store  # noqa: E402

store = Store(ROOT / "data/live/lsr.duckdb")
runs = store.runs()
est = store.estimates()
dec = store.decisions()
recs = store.records()
lines = ["# Changelog", "",
         "Every scheduled or manual update adds an entry. Estimates are REML + HKSJ "
         "random-effects pooled HbA1c differences (percentage points).", ""]
prev = None
for _, r in runs.iterrows():
    e = est[(est.run_id == r.run_id) & (est.analysis == "main")]
    new = recs[recs.run_id == r.run_id]
    inc = dec[(dec.pmid.isin(new.pmid)) & (dec.decision == "include")]
    entry = [f"## {str(r.run_date)[:10]} — {r.run_id}",
             f"- Search strategy {r.search_version} ({r['mode']}); retrieved {r.n_retrieved}, "
             f"duplicates removed {r.n_duplicates}, new records {r.n_new}.",
             f"- New records judged eligible: {len(inc)}"
             + (f" ({', '.join(inc.pmid)})" if len(inc) else "") + "."]
    if len(e):
        x = e.iloc[0]
        txt = f"- Pooled estimate: {x.mu:.2f} [{x['lower']:.2f}, {x['upper']:.2f}], k = {x.k}, GRADE {x.certainty}."
        if prev is not None:
            delta = x.mu - prev.mu
            txt += (f" Change since previous run: {delta:+.2f} pp." if abs(delta) > 1e-9 else
                    " Unchanged: new eligible trials await full-text extraction." if len(inc) else " Unchanged.")
        entry.append(txt)
        prev = x
    lines = lines[:4] + entry + [""] + lines[4:]
(ROOT / "report/changelog.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
