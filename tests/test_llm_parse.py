import numpy as np

from lsr.screening import llm


def test_parse_and_score():
    d = llm.parse('Sure: {"decision": "Exclude", "confidence": 0.9, "criterion": "follow-up < 6 months"}')
    assert d.decision == "exclude" and d.score < 0.2
    assert llm.parse("garbage").decision == "unsure"


def test_prompt_and_evaluate():
    p = llm.build_prompt("Q?", ["RCT"], ["< 6 months"], "Title", "Abstract")
    assert "- RCT" in p and "Title: Title" in p
    ds = [llm.LLMDecision("include", .9, "", ""), llm.LLMDecision("exclude", .9, "", ""),
          llm.LLMDecision("unsure", .5, "", "")]
    ev = llm.evaluate(ds, np.array([1, 0, 1]))
    assert ev["sensitivity"] == 1.0 and ev["specificity"] == 1.0
