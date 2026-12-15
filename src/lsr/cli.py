"""Command line: ``lsr update | benchmark | report | status``."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import typer

from . import pipeline

app = typer.Typer(add_completion=False, help="Living systematic review engine")
ROOT = pipeline.ROOT


@app.command()
def update(mode: str = typer.Option("live", help="live | replay"),
           date: str = typer.Option(None, help="run date (default today, UTC)"),
           since: str = typer.Option(None, help="retrieve records indexed since (YYYY-MM-DD); "
                                                "default = last run date minus the overlap window"),
           snapshot: Path = typer.Option(None), no_bayes: bool = False):
    """Retrieve, deduplicate, rank, extract and re-pool. Writes report/data/*.json."""
    date = date or dt.date.today().isoformat()
    if mode == "live" and since is None:
        from .store import Store
        runs = Store(ROOT / "data/live/lsr.duckdb").runs()
        cfg = pipeline.load_config()
        last = runs.run_date.max() if len(runs) else dt.date(2021, 12, 23)
        since = (dt.date.fromisoformat(str(last)[:10]) -
                 dt.timedelta(days=cfg["search"]["monthly_window_days"])).isoformat()
    r = pipeline.run_update(date, mode=mode, snapshot=snapshot, since=since, run_bayes=not no_bayes)
    a = r.get("analysis", {}).get("main")
    typer.echo(json.dumps({"run": r["run_id"], "new_queue": r["screening"]["n_queue"],
                           "pooled": a and {k: round(a[k], 3) for k in ("mu", "lower", "upper")}}))


@app.command()
def benchmark(source: str = "asreview", seeds: int = 5, jobs: int = 2):
    """Run the screening benchmark (see benchmark/run_benchmark.py for all options)."""
    subprocess.run([sys.executable, str(ROOT / "benchmark/run_benchmark.py"), "--source", source,
                    "--seeds", str(seeds), "--jobs", str(jobs)], check=True)


@app.command()
def report(render: bool = True):
    """Build figures/tables and (optionally) render the Quarto site to _site/."""
    subprocess.run([sys.executable, str(ROOT / "report/build.py")], check=True)
    if render:
        subprocess.run(["quarto", "render", str(ROOT / "report")], check=True)


@app.command()
def status():
    """Print the run history and the current pooled estimate."""
    from .store import Store
    s = Store(ROOT / "data/live/lsr.duckdb")
    typer.echo(s.runs().to_string(index=False))
    typer.echo(s.estimates().to_string(index=False))


if __name__ == "__main__":
    app()
