import numpy as np

from lsr import prisma
from lsr.meta import frequentist as F
from lsr.meta import grade

# BCG vaccine data (log risk ratios), metafor::dat.bcg via escalc(measure="RR")
YI = [-0.8893, -1.5854, -1.3481, -1.4416, -0.2175, -0.7861, -1.6209, 0.0120, -0.4694, -1.3713, -0.3394, 0.4459, -0.0173]
VI = [0.3256, 0.1946, 0.4154, 0.0200, 0.0512, 0.0069, 0.2230, 0.0040, 0.0564, 0.0730, 0.0124, 0.5325, 0.0714]


def test_reml_matches_metafor_bcg():
    r = F.random_effects(YI, np.sqrt(VI), method="REML", hksj=False)
    assert abs(r.mu - (-0.7145)) < 5e-4      # metafor: -0.7145
    assert abs(r.se - 0.1798) < 5e-4         # metafor: 0.1798
    assert abs(r.tau2 - 0.3132) < 5e-4       # metafor: 0.3132


def test_dl_matches_statsmodels():
    from statsmodels.stats.meta_analysis import combine_effects
    r = F.random_effects(YI, np.sqrt(VI), method="DL", hksj=False)
    sf = combine_effects(np.array(YI), np.array(VI), method_re="dl").summary_frame().loc["random effect"]
    assert abs(r.mu - sf["eff"]) < 1e-9 and abs(r.lower - sf["ci_low"]) < 1e-9


def test_hksj_never_narrower_and_pi_wider():
    w = F.random_effects(YI, np.sqrt(VI), hksj=False)
    h = F.random_effects(YI, np.sqrt(VI), hksj=True)
    assert (h.upper - h.lower) >= (w.upper - w.lower)
    assert h.pi_lower < h.lower and h.pi_upper > h.upper


def test_cumulative_and_loo_shapes():
    lab = [f"s{i}" for i in range(len(YI))]
    assert len(F.cumulative(YI, np.sqrt(VI), lab, list(range(len(YI))))) == len(YI)
    assert len(F.leave_one_out(YI, np.sqrt(VI), lab)) == len(YI)


def test_grade_rules():
    ma = {"k": 7, "mu": -0.33, "lower": -0.65, "upper": -0.02, "i2": 0.72, "pi_lower": -1.1, "pi_upper": 0.47}
    g = grade.rate(ma, [{"weight": 1, "rob": "not assessed", "n": 500}], {"assessable": False}, mid=0.3)
    assert g["domains"]["risk_of_bias"]["downgrade"] == -1
    assert g["domains"]["inconsistency"]["downgrade"] == -1
    assert g["domains"]["imprecision"]["downgrade"] == -1
    assert g["certainty"] == "Very low"
    ma2 = {"k": 12, "mu": -0.6, "lower": -0.8, "upper": -0.45, "i2": 0.1, "pi_lower": -0.9, "pi_upper": -0.3}
    g2 = grade.rate(ma2, [{"weight": 1, "rob": "low", "n": 3000}], {"assessable": True, "p": 0.5})
    assert g2["certainty"] == "High"


def test_prisma_svg():
    s = prisma.svg({"identified": {"pubmed": 10}, "duplicates": 1, "screened": 9, "excluded_ta": 6,
                    "sought": 3, "assessed": 3, "excluded_ft": {"short follow-up": 1},
                    "included": 2, "included_ma": 2})
    assert s.startswith("<svg") and "Records screened (n = 9)" in s and "short follow-up: 1" in s
