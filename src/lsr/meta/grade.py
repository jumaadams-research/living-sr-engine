"""GRADE certainty-of-evidence table generated from the analysis itself.

Each domain is decided by an explicit, logged rule so the rating is reproducible and
changes visibly when the evidence changes. Rules (decision_log.md D-09):

risk_of_bias     Weight-averaged RoB 2 judgements. >50 % of weight from high-risk trials -> -2,
                 >50 % from some-concerns-or-worse -> -1. Trials with no RoB assessment count
                 as "some concerns" (abstract-only extraction cannot rule bias out).
inconsistency    I^2 >= 75 % and prediction interval crossing 0 -> -2; I^2 >= 50 % or PI
                 crossing 0 with k >= 4 -> -1.
indirectness     Taken from config (population/intervention/comparator/outcome fit).
imprecision      95 % CI crosses 0 -> -1; additionally crossing the MID in the harmful or
                 beneficial direction on both sides -> -2; total N below the optimal
                 information size -> -1 (if not already downgraded).
publication_bias Egger p < 0.10 with k >= 10 -> -1. With k < 10 the test is not assessable
                 and no downgrade is applied (stated in the table).
"""
from __future__ import annotations

LEVELS = ["Very low", "Low", "Moderate", "High"]


def rate(ma: dict, studies: list[dict], egger: dict, mid: float = 0.3, ois: int = 400,
         indirectness: int = 0, indirectness_note: str = "") -> dict:
    weights = [s.get("weight", 1.0) for s in studies]
    W = sum(weights) or 1.0
    rob = [(s.get("rob") or "not assessed").lower() for s in studies]
    share_high = sum(w for w, r in zip(weights, rob) if r == "high") / W
    share_some = sum(w for w, r in zip(weights, rob) if r in ("high", "some concerns", "not assessed")) / W
    d = {}

    if share_high > 0.5:
        d["risk_of_bias"] = (-2, f"{share_high:.0%} of weight from high-risk trials")
    elif share_some > 0.5:
        d["risk_of_bias"] = (-1, f"{share_some:.0%} of weight from trials at some concerns, high risk "
                                 f"or not yet assessed")
    else:
        d["risk_of_bias"] = (0, "most weight from low-risk trials")

    i2, pil, piu, k = ma["i2"], ma["pi_lower"], ma["pi_upper"], ma["k"]
    pi_cross = pil == pil and pil < 0 < piu
    if i2 >= 0.75 and pi_cross:
        d["inconsistency"] = (-2, f"I2 = {i2:.0%}; prediction interval {pil:.2f} to {piu:.2f} crosses 0")
    elif i2 >= 0.5 or (pi_cross and k >= 4):
        d["inconsistency"] = (-1, f"I2 = {i2:.0%}; prediction interval {pil:.2f} to {piu:.2f}")
    else:
        d["inconsistency"] = (0, f"I2 = {i2:.0%}")

    d["indirectness"] = (indirectness, indirectness_note or "PICO matches the review question")

    lo, hi = ma["lower"], ma["upper"]
    n_total = sum((s.get("n") or 0) for s in studies)
    if lo < 0 < hi and lo < -mid and hi > mid:
        d["imprecision"] = (-2, f"95% CI {lo:.2f} to {hi:.2f} spans benefit and harm beyond MID {mid}")
    elif lo < 0 < hi or (lo < -mid < hi):
        d["imprecision"] = (-1, f"95% CI {lo:.2f} to {hi:.2f} crosses 0 or the MID (-{mid})")
    elif n_total and n_total < ois:
        d["imprecision"] = (-1, f"total N = {n_total} below optimal information size {ois}")
    else:
        d["imprecision"] = (0, f"95% CI {lo:.2f} to {hi:.2f}; N = {n_total or 'n/a'}")

    if egger.get("assessable") and egger["p"] < 0.10:
        d["publication_bias"] = (-1, f"Egger p = {egger['p']:.3f}")
    elif egger.get("assessable"):
        d["publication_bias"] = (0, f"Egger p = {egger['p']:.3f}")
    else:
        d["publication_bias"] = (0, f"not assessable (k = {k} < 10); not downgraded")

    total = sum(v[0] for v in d.values())
    level = LEVELS[max(0, 3 + total)]
    return {"start": "High (randomised trials)", "domains": {k_: {"downgrade": v[0], "reason": v[1]}
                                                          for k_, v in d.items()},
            "certainty": level, "total_downgrade": total}
