"""DuckDB store: the single source of truth for records, runs, decisions and estimates."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    record_id INTEGER PRIMARY KEY, pmid VARCHAR, doi VARCHAR, title VARCHAR, abstract VARCHAR,
    year INTEGER, journal VARCHAR, authors VARCHAR, pub_types VARCHAR, source VARCHAR,
    first_seen DATE, run_id VARCHAR, search_version VARCHAR);
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY, run_date DATE, mode VARCHAR, search_version VARCHAR,
    n_retrieved INTEGER, n_duplicates INTEGER, n_new INTEGER, notes VARCHAR);
CREATE TABLE IF NOT EXISTS decisions (
    pmid VARCHAR, decision VARCHAR, reason VARCHAR, label_source VARCHAR, reviewer VARCHAR,
    flag VARCHAR, run_id VARCHAR);
CREATE TABLE IF NOT EXISTS estimates (
    run_id VARCHAR, run_date DATE, analysis VARCHAR, k INTEGER, mu DOUBLE, lower DOUBLE,
    upper DOUBLE, tau DOUBLE, i2 DOUBLE, pi_lower DOUBLE, pi_upper DOUBLE, certainty VARCHAR);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        for stmt in SCHEMA.strip().split(";"):
            if stmt.strip():
                self.con.execute(stmt)

    def records(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM records ORDER BY record_id").df()

    def add_records(self, df: pd.DataFrame, run_id: str, run_date: str, version: str) -> int:
        if df.empty:
            return 0
        start = self.con.execute("SELECT coalesce(max(record_id), 0) FROM records").fetchone()[0]
        df = df.copy()
        df["record_id"] = range(start + 1, start + 1 + len(df))
        df["first_seen"] = pd.to_datetime(run_date).date()
        df["run_id"], df["search_version"] = run_id, version
        cols = ["record_id", "pmid", "doi", "title", "abstract", "year", "journal", "authors",
                "pub_types", "source", "first_seen", "run_id", "search_version"]
        for c in cols:
            if c not in df:
                df[c] = None
        tmp_new = df[cols]  # noqa: F841 - referenced by name in SQL
        self.con.execute("INSERT INTO records SELECT * FROM tmp_new")
        return len(df)

    def log_run(self, **kw):
        self.con.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         [kw["run_id"], kw["run_date"], kw["mode"], kw["search_version"],
                          kw["n_retrieved"], kw["n_duplicates"], kw["n_new"], kw.get("notes", "")])

    def runs(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM runs ORDER BY run_date").df()

    def set_decisions(self, df: pd.DataFrame, run_id: str):
        df = df.copy()
        df["run_id"] = run_id
        self.con.execute("DELETE FROM decisions WHERE pmid IN (SELECT pmid FROM df)")
        self.con.execute("INSERT INTO decisions SELECT pmid, decision, reason, label_source, "
                         "reviewer, flag, run_id FROM df")

    def decisions(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM decisions").df()

    def log_estimate(self, row: dict):
        self.con.execute("DELETE FROM estimates WHERE run_id = ? AND analysis = ?",
                         [row["run_id"], row["analysis"]])
        self.con.execute("INSERT INTO estimates VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         [row[k] for k in ("run_id", "run_date", "analysis", "k", "mu", "lower",
                                           "upper", "tau", "i2", "pi_lower", "pi_upper",
                                           "certainty")])

    def estimates(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM estimates ORDER BY run_date").df()

    def known_ids(self) -> pd.DataFrame:
        return self.con.execute("SELECT pmid, doi, title, year FROM records").df()
