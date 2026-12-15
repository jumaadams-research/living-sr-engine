"""Open a GitHub issue listing newly retrieved records that need a human decision."""
import os
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
q = pd.read_csv(ROOT / "report/data/screening_queue.csv", dtype={"pmid": str})
if q.empty or not os.getenv("GH_TOKEN"):
    print("no new candidates or no token; skipping")
    raise SystemExit(0)
rows = "\n".join(f"- [ ] #{r['rank']} [{r.pmid}](https://pubmed.ncbi.nlm.nih.gov/{r.pmid}/) "
                 f"({r.year}) {str(r.title)[:120]}" for _, r in q.head(50).iterrows())
body = (f"{len(q)} new records need title/abstract decisions, ordered by the active-learning "
        f"model (most likely eligible first).\n\nRecord each decision in `data/live/labels.csv` "
        f"and push; the next run re-pools automatically.\n\n{rows}")
subprocess.run(["gh", "issue", "create", "--title", f"Screening queue: {len(q)} new records",
                "--body", body, "--label", "screening"], check=False)
