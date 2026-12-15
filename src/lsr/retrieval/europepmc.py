"""Europe PMC REST client (cursorMark pagination, core result type for abstracts)."""
from __future__ import annotations

import time
from typing import Iterator

import requests

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


class EuropePMC:
    def __init__(self, session: requests.Session | None = None, page_size: int = 1000):
        self.s = session or requests.Session()
        self.page_size = page_size

    def _get(self, **params) -> dict:
        for attempt in range(5):
            r = self.s.get(BASE, params=params, timeout=90)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return {}

    def iter(self, query: str, since: str | None = None, until: str | None = None,
             exclude_pubmed: bool = True) -> Iterator[dict]:
        """Yield records. Records already indexed in PubMed (SRC:MED) can be excluded so
        Europe PMC contributes preprints, Agricola, patents and other non-MEDLINE sources;
        cross-source duplicates are still removed by the dedup stage."""
        q = f"({query})"
        if since or until:
            q += f" AND FIRST_PDATE:[{since or '1900-01-01'} TO {until or '3000-12-31'}]"
        if exclude_pubmed:
            q += " NOT SRC:MED"
        cursor = "*"
        while True:
            j = self._get(query=q, format="json", resultType="core", pageSize=self.page_size,
                          cursorMark=cursor)
            for r in j.get("resultList", {}).get("result", []):
                yield normalise(r)
            nxt = j.get("nextCursorMark")
            if not nxt or nxt == cursor or not j.get("resultList", {}).get("result"):
                break
            cursor = nxt

    def run(self, query: str, **kw) -> list[dict]:
        return list(self.iter(query, **kw))


def normalise(r: dict) -> dict:
    year = r.get("pubYear")
    return {
        "source": "europepmc",
        "pmid": r.get("pmid", "") or "",
        "doi": (r.get("doi") or "").lower(),
        "title": r.get("title", "") or "",
        "abstract": r.get("abstractText", "") or "",
        "year": int(year) if str(year).isdigit() else None,
        "journal": (r.get("journalInfo", {}) or {}).get("journal", {}).get("title", "")
        or r.get("bookOrReportDetails", {}).get("publisher", ""),
        "authors": r.get("authorString", "") or "",
        "pub_types": "; ".join((r.get("pubTypeList") or {}).get("pubType", [])),
        "epmc_id": f"{r.get('source', '')}:{r.get('id', '')}",
    }
