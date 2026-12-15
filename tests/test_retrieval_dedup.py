from pathlib import Path

import pandas as pd

from lsr import dedup
from lsr.retrieval.europepmc import normalise
from lsr.retrieval.pubmed import parse_pubmed_xml


def test_pubmed_xml_parse():
    rec = list(parse_pubmed_xml((Path(__file__).parent / "fixtures/pubmed_sample.xml").read_text()))[0]
    assert rec["pmid"] == "21342243"
    assert rec["doi"] == "10.1089/dia.2010.0151"
    assert rec["year"] == 2011
    assert rec["abstract"].startswith("METHODS: Randomised trial.")
    assert "RESULTS: Mean difference" in rec["abstract"]
    assert rec["pub_types"] == "Randomized Controlled Trial"


def test_europepmc_normalise():
    r = normalise({"id": "PPR1", "source": "PPR", "title": "T", "abstractText": "A",
                   "pubYear": "2024", "doi": "10.1/ABC", "pubTypeList": {"pubType": ["Preprint"]}})
    assert r["doi"] == "10.1/abc" and r["year"] == 2024 and r["epmc_id"] == "PPR:PPR1"


def test_doi_and_title_normalisation():
    assert dedup.norm_doi("https://doi.org/10.1000/XYZ.") == "10.1000/xyz"
    assert dedup.norm_title("Nurse-led   Care: an RCT!") == "nurse led care an rct"


def test_dedup_matches_doi_pmid_and_fuzzy_title():
    df = pd.DataFrame([
        {"source": "pubmed", "pmid": "1", "doi": "10.1/a", "title": "Nurse-led telecoaching in type 2 diabetes: a randomised trial", "abstract": "long abstract", "year": 2016},
        {"source": "europepmc", "pmid": "", "doi": "https://doi.org/10.1/A", "title": "something else", "abstract": "", "year": 2016},
        {"source": "europepmc", "pmid": "1", "doi": "", "title": "x", "abstract": "", "year": 2016},
        {"source": "europepmc", "pmid": "", "doi": "", "title": "Nurse led telecoaching in type 2 diabetes - a randomised trial.", "abstract": "", "year": 2017},
        {"source": "pubmed", "pmid": "2", "doi": "10.1/b", "title": "Nurse-led telecoaching in type 2 diabetes: a randomised trial", "abstract": "", "year": 2009},
    ])
    out, removed = dedup.deduplicate(df)
    assert removed == 3                      # rows 1,2 (ids) and 3 (fuzzy title) merge into row 0
    assert len(out) == 2                     # same title but 7 years apart stays separate
    kept = out[out.pmid == "1"].iloc[0]
    assert kept.source == "pubmed" and kept.n_sources == 2
