"""PubMed E-utilities client (esearch + efetch with the history server).

Rate limits: 3 requests/s without an API key, 10/s with one. Set ``NCBI_API_KEY`` and
``NCBI_EMAIL`` in the environment (GitHub Actions secrets in production).
"""
from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from typing import Iterator

import requests

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "living-sr-engine"


class PubMed:
    def __init__(self, api_key: str | None = None, email: str | None = None,
                 session: requests.Session | None = None):
        self.api_key = api_key or os.getenv("NCBI_API_KEY")
        self.email = email or os.getenv("NCBI_EMAIL")
        self.s = session or requests.Session()
        self._min_gap = 0.11 if self.api_key else 0.34
        self._last = 0.0

    # ------------------------------------------------------------------ http
    def _get(self, endpoint: str, **params) -> requests.Response:
        params |= {"tool": TOOL}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        for attempt in range(5):
            wait = self._min_gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            r = self.s.get(f"{BASE}/{endpoint}", params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()
        return r

    # ------------------------------------------------------------------ api
    def search(self, query: str, mindate: str | None = None, maxdate: str | None = None,
               datetype: str = "edat") -> tuple[int, str, str]:
        """Run esearch; returns (count, WebEnv, query_key)."""
        p = {"db": "pubmed", "term": query, "usehistory": "y", "retmode": "json", "retmax": 0}
        if mindate or maxdate:
            p |= {"datetype": datetype, "mindate": mindate or "1900/01/01",
                  "maxdate": maxdate or "3000/12/31"}
        j = self._get("esearch.fcgi", **p).json()["esearchresult"]
        return int(j["count"]), j["webenv"], j["querykey"]

    def fetch(self, webenv: str, query_key: str, count: int, batch: int = 200) -> Iterator[dict]:
        for start in range(0, count, batch):
            xml = self._get("efetch.fcgi", db="pubmed", WebEnv=webenv, query_key=query_key,
                            retstart=start, retmax=batch, retmode="xml").text
            yield from parse_pubmed_xml(xml)

    def run(self, query: str, **kw) -> list[dict]:
        n, webenv, qk = self.search(query, **kw)
        return list(self.fetch(webenv, qk, n))


def _text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_pubmed_xml(xml: str) -> Iterator[dict]:
    root = ET.fromstring(xml)
    for art in root.iter("PubmedArticle"):
        mc = art.find("MedlineCitation")
        a = mc.find("Article")
        pmid = _text(mc.find("PMID"))
        parts = []
        for ab in a.findall("Abstract/AbstractText"):
            label = ab.get("Label")
            parts.append(f"{label}: {_text(ab)}" if label else _text(ab))
        doi = ""
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = _text(aid)
        year = _text(a.find("Journal/JournalIssue/PubDate/Year")) or \
            _text(a.find("Journal/JournalIssue/PubDate/MedlineDate"))[:4]
        authors = []
        for au in a.findall("AuthorList/Author"):
            last, ini = _text(au.find("LastName")), _text(au.find("Initials"))
            if last:
                authors.append(f"{last} {ini}".strip())
        yield {
            "source": "pubmed",
            "pmid": pmid,
            "doi": doi.lower(),
            "title": _text(a.find("ArticleTitle")),
            "abstract": " ".join(parts),
            "year": int(year) if year.isdigit() else None,
            "journal": _text(a.find("Journal/Title")),
            "authors": "; ".join(authors),
            "pub_types": "; ".join(_text(p) for p in a.findall("PublicationTypeList/PublicationType")),
        }
