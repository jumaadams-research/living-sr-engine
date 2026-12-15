"""Human-check workflow for extracted effects.

1. ``propose`` runs the rule-based extractor over every report of every included study and
   writes the candidates (with their evidence spans) to a review sheet.
2. A reviewer edits ``corrections.csv``. Every change is a row: field, automatic value,
   corrected value, reason, reviewer, timestamp. Nothing is overwritten silently.
3. ``finalise`` applies the corrections, validates each estimate against the schema and
   returns accepted estimates plus a list of studies awaiting full text.
"""
from __future__ import annotations

import pandas as pd

from . import rules
from .schema import EffectEstimate

FIELDS = ("estimate", "lower", "upper", "p_value", "timepoint_months")


def propose(records: pd.DataFrame, studies: pd.DataFrame, included_ids: list[str]) -> pd.DataFrame:
    rows = []
    rec = records.set_index("pmid")
    for sid in included_ids:
        cands = []
        for pmid in studies.loc[studies.study_id == sid, "pmid"]:
            if pmid not in rec.index:
                continue
            for c in rules.extract(rec.loc[pmid, "abstract"] or ""):
                cands.append((pmid, c))
        if not cands:
            rows.append({"study_id": sid, "pmid": None, "status": "no candidate"})
            continue
        best = rules.choose([c for _, c in cands])
        for pmid, c in cands:
            rows.append({"study_id": sid, "pmid": pmid, "status": "chosen" if c is best else "alternative",
                         "method": c.method, "estimate": c.estimate, "lower": c.lower, "upper": c.upper,
                         "p_value": c.p_value, "p_operator": c.p_operator,
                         "timepoint_months": c.timepoint_months, "unit": c.unit,
                         "flags": "; ".join(c.flags), "evidence": c.evidence})
    return pd.DataFrame(rows)


def finalise(proposals: pd.DataFrame, corrections: pd.DataFrame,
             n_by_study: dict | None = None) -> tuple[list[EffectEstimate], pd.DataFrame, pd.DataFrame]:
    """Return (accepted estimates, awaiting-full-text table, validation log)."""
    accepted, awaiting, log = [], [], []
    corr = corrections.copy() if corrections is not None else pd.DataFrame(columns=["study_id"])
    for sid, g in proposals.groupby("study_id", sort=False):
        c_s = corr[corr.study_id == sid]
        status_fix = c_s[c_s.field == "status"]
        chosen = g[g.status == "chosen"]
        if chosen.empty or (not status_fix.empty and status_fix.iloc[-1].corrected_value != "accepted"):
            reason = status_fix.iloc[-1].reason if not status_fix.empty else "no extractable HbA1c contrast in abstract"
            awaiting.append({"study_id": sid, "reason": reason})
            continue
        row = chosen.iloc[0].to_dict()
        flags = [f for f in str(row.get("flags") or "").split("; ") if f and f != "nan"]
        for _, fx in c_s.iterrows():
            if fx.field in FIELDS:
                row[fx.field] = float(fx.corrected_value)
                log.append({"study_id": sid, "event": f"corrected {fx.field}: {fx.auto_value} -> "
                                                       f"{fx.corrected_value}", "by": fx.reviewer})
            elif fx.field == "flags":
                log.append({"study_id": sid, "event": f"flag resolved: {fx.auto_value} -> "
                                                       f"{fx.corrected_value}", "by": fx.reviewer})
                flags = [f for f in flags if f != fx.auto_value] + [f"reviewed: {fx.corrected_value}"]
        # if a correction fixed the CI, the parser's swap flag no longer applies
        if any(fx.field in ("lower", "upper") for _, fx in c_s.iterrows()):
            flags = [f for f in flags if f != "CI bounds swapped"]
        try:
            est = EffectEstimate(
                study_id=sid, pmid=row["pmid"], timepoint_months=row.get("timepoint_months"),
                estimate=row["estimate"],
                lower=None if pd.isna(row.get("lower")) else row["lower"],
                upper=None if pd.isna(row.get("upper")) else row["upper"],
                p_value=None if pd.isna(row.get("p_value")) else row["p_value"],
                p_operator=row.get("p_operator") or "=",
                unit_reported=row.get("unit") or "%", method=row["method"],
                evidence=row["evidence"], flags=flags,
                n_intervention=None, n_control=None)
            accepted.append(est)
            log.append({"study_id": sid, "event": "validated", "by": "schema"})
        except Exception as e:  # validation failure -> back to the reviewer
            awaiting.append({"study_id": sid, "reason": f"failed validation: {e}"})
            log.append({"study_id": sid, "event": f"validation failed: {e}", "by": "schema"})
    return accepted, pd.DataFrame(awaiting), pd.DataFrame(log)
