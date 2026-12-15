import pytest

from lsr.extraction import rules
from lsr.extraction.schema import EffectEstimate


def test_md_with_ci():
    c = rules.choose(rules.extract(
        "RESULTS: After 6 months, mean HbA(1c) reduction was larger, with an absolute mean difference "
        "between groups of -0.5% (95% CI -0.9 to -0.0%; P = 0.04)."))
    assert (c.estimate, c.lower, c.upper, c.p_value, c.method) == (-0.5, -0.9, -0.0, 0.04, "md_ci")


def test_mmol_conversion_and_longest_timepoint():
    txt = ("At 6 months, the between-group differences in favour of telecoaching were: HbA1c -2 (95% CI -4; -1) "
           "mmol/mol overall. At 18 months, the difference in HbA1c was: -2 (95% CI -3;-0) mmol/mol overall.")
    c = rules.choose(rules.extract(txt))
    assert c.timepoint_months == 18
    assert abs(c.estimate - (-2 / 10.929)) < 1e-3
    assert "converted mmol/mol -> % (difference scale)" in c.flags


def test_arm_change_with_p_and_continuation_sentence():
    txt = ("Patients had significantly reduced A1C at 6 months (-1.32% INT vs -0.66% UC; p<0.001). "
           "At 12 months, the differences were not significant (-1.14% INT vs -0.95% UC; p=0.133).")
    c = rules.choose(rules.extract(txt))
    assert c.method == "change_means_p" and c.timepoint_months == 12
    assert abs(c.estimate - (-0.19)) < 1e-9 and c.p_value == 0.133


def test_other_outcomes_are_not_taken_as_hba1c():
    txt = ("No effect after 14 months, as shown by HbA1c levels (difference between groups = 0.13; CI -0.08-0.35) "
           "and diet (fat (difference between groups = 0.19; CI -0.82-1.21)).")
    cs = rules.extract(txt)
    assert len(cs) == 1 and cs[0].estimate == 0.13


def test_schema_rejects_garbled_ci_and_derives_se():
    with pytest.raises(ValueError):
        EffectEstimate(study_id="J", pmid="1", estimate=0.13, lower=0.35, upper=20.8, method="md_ci", evidence="x")
    e = EffectEstimate(study_id="F", pmid="2", estimate=-0.5, lower=-0.9, upper=-0.1, method="md_ci", evidence="x")
    assert abs(e.se - 0.8 / (2 * 1.959964)) < 1e-9
    p = EffectEstimate(study_id="A", pmid="3", estimate=-0.55, p_value=0.012, method="md_p", evidence="x")
    assert abs(p.se - 0.55 / 2.512) < 1e-3
    with pytest.raises(ValueError):
        EffectEstimate(study_id="B", pmid="4", estimate=-0.5, method="md_p", evidence="x")
