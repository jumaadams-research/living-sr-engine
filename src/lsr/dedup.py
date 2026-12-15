"""Record deduplication.

Two records are the same study report when any of these hold:

1. identical DOI (case-insensitive, prefix-stripped),
2. identical PMID,
3. normalised titles with token-set similarity >= ``title_threshold`` AND publication
   years within one year of each other (or one missing).

Blocking on the first 4 characters of the normalised title keeps fuzzy matching
near-linear on large pools. Matching is transitive (union-find), so A~B and B~C merge.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

_DOI_PREFIX = re.compile(r"^(https?://)?(dx\.)?doi\.org/|^doi:\s*", re.I)
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def norm_doi(doi: str | None) -> str:
    if not isinstance(doi, str):
        return ""
    return _DOI_PREFIX.sub("", doi.strip()).lower().rstrip(".")


def norm_title(t: str | None) -> str:
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = _NON_ALNUM.sub(" ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def cluster(df: pd.DataFrame, title_threshold: float = 95.0) -> pd.Series:
    """Return a cluster id per row (the index position of the cluster's first record)."""
    df = df.reset_index(drop=True)
    n = len(df)
    uf = _UF(n)
    doi = df.get("doi", pd.Series([""] * n)).map(norm_doi)
    pmid = df.get("pmid", pd.Series([""] * n)).fillna("").astype(str).str.strip()
    title = df.get("title", pd.Series([""] * n)).map(norm_title)
    year = pd.to_numeric(df.get("year", pd.Series([None] * n)), errors="coerce")

    for key in (doi, pmid):
        first: dict[str, int] = {}
        for i, k in enumerate(key):
            if k and k not in ("nan", "none"):
                if k in first:
                    uf.union(first[k], i)
                else:
                    first[k] = i

    blocks: dict[str, list[int]] = {}
    for i, t in enumerate(title):
        if len(t) >= 20:
            blocks.setdefault(t[:4], []).append(i)
    for idx in blocks.values():
        for a_pos, a in enumerate(idx):
            for b in idx[a_pos + 1:]:
                if uf.find(a) == uf.find(b):
                    continue
                ya, yb = year[a], year[b]
                if pd.notna(ya) and pd.notna(yb) and abs(ya - yb) > 1:
                    continue
                if fuzz.token_set_ratio(title[a], title[b]) >= title_threshold and \
                        fuzz.ratio(title[a], title[b]) >= title_threshold - 10:
                    uf.union(a, b)
    return pd.Series([uf.find(i) for i in range(n)], index=df.index, name="cluster")


def deduplicate(df: pd.DataFrame, prefer: tuple[str, ...] = ("pubmed", "europepmc"),
                title_threshold: float = 95.0) -> tuple[pd.DataFrame, int]:
    """Keep one record per cluster (preferring sources in ``prefer`` order, then the
    record with the longest abstract). Returns (deduplicated frame, n removed)."""
    df = df.reset_index(drop=True).copy()
    df["cluster"] = cluster(df, title_threshold)
    rank = {s: i for i, s in enumerate(prefer)}
    df["_src_rank"] = df.get("source", pd.Series([""] * len(df))).map(rank).fillna(len(rank))
    df["_abs_len"] = df.get("abstract", pd.Series([""] * len(df))).fillna("").str.len()
    df = df.sort_values(["cluster", "_src_rank", "_abs_len"], ascending=[True, True, False])
    # merge identifiers from duplicates into the kept record
    agg = df.groupby("cluster").agg(
        pmid_all=("pmid", lambda s: next((x for x in s if isinstance(x, str) and x), "")),
        doi_all=("doi", lambda s: next((norm_doi(x) for x in s if norm_doi(x)), "")),
        n_sources=("source", "nunique"))
    kept = df.drop_duplicates("cluster", keep="first").set_index("cluster")
    kept["pmid"] = agg["pmid_all"]
    kept["doi"] = agg["doi_all"]
    kept["n_sources"] = agg["n_sources"]
    kept = kept.drop(columns=["_src_rank", "_abs_len"]).reset_index(drop=True)
    return kept, len(df) - len(kept)
