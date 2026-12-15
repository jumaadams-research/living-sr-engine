"""Rule-based extraction of between-group HbA1c effects from abstracts.

The extractor is deliberately conservative: it proposes candidates with the exact text
span, the parsing method and any warnings, and the validated schema rejects anything
internally inconsistent. Every candidate then passes through the human-check step
(``review.py``), which logs each accepted value and each correction.

Patterns handled (all observed in real trial abstracts):

1. ``mean difference -0.5% (95% CI -0.9 to -0.0%)`` / ``difference between groups =
   0.13; CI a-b`` / ``-0.2 (95% CI -0.3; -0.1)%`` - explicit between-group difference.
2. ``(-1.32% INT vs -0.66% UC; p<0.001)`` - change from baseline per arm with a p-value.
3. ``GHb (10.5% vs 11.1%, p = 0.046)`` - follow-up values per arm with a p-value.
4. ``lower HbA1c levels (mean difference 0.94%; P < 0.001)`` - unsigned difference whose
   direction is stated in words; the sign is inferred and flagged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import MMOL_PER_PCT

NUM = r"[-−–]?\s?\d+(?:\.\d+)?"
HBA1C = (r"(?:HbA\(?_?1\)?_?c_?|A1C|A1c|GHb|glycated h(?:a)?emoglobin|glycosylated h(?:a)?emoglobin|"
         r"glyc(?:a)?emic control)")
CI = (rf"(?:95\s?%\s?(?:CI|confidence interval)(?:\s*\[CI\])?[\s:,=]*|CI\s*|\[)(?P<lo>{NUM})\s*(?:%|mmol/mol)?\s*"
      rf"(?:to|;|,|-|–)\s*(?P<hi>{NUM})")
P = r"[Pp]\s*(?P<pop>[=<≤])\s*(?P<p>0?\.\d+)"
OTHER_OUTCOME = (r"\b(?:FBS|FPG|BMI|body mass|weight|cholesterol|LDL|HDL|triglycerid|blood pressure|"
                 r"SBP|DBP|mm ?Hg|diet|fat|vegetables|fruit|physical activity|self-efficacy|"
                 r"self-care|depress|quality of life|adheren)")
MONTHS = re.compile(r"(?:at|after)\s+(\d+)[\s-]*(months?|weeks?|year|years)", re.I)
WORDNUM = {"one": 1, "two": 2, "three": 3, "six": 6, "twelve": 12, "eighteen": 18}


@dataclass
class Candidate:
    estimate: float
    lower: float | None
    upper: float | None
    p_value: float | None
    p_operator: str
    unit: str
    method: str
    timepoint_months: float | None
    evidence: str
    flags: list[str] = field(default_factory=list)


def _span(s: str, a: int, b: int) -> str:
    """Slice s[a:b] but never start or end in the middle of a word."""
    a, b = max(0, a), min(len(s), b)
    if a > 0 and s[a - 1].isalnum():
        nxt = s.find(" ", a)
        a = nxt + 1 if 0 <= nxt < b else a
    if b < len(s) and s[b - 1].isalnum() and s[b].isalnum():
        prv = s.rfind(" ", a, b)
        b = prv if prv > a else b
    return s[a:b].strip()


def _f(s: str) -> float:
    return float(s.replace("−", "-").replace("–", "-").replace(" ", ""))


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    return re.split(r"(?<=[.])\s+(?=[A-Z])", text)


def _timepoint(text: str, default: float | None) -> float | None:
    m = list(MONTHS.finditer(text))
    if not m:
        m2 = re.search(r"\b(\d+|one|two|six|twelve|eighteen)[\s-]*(month|year)", text, re.I)
        if not m2:
            return default
        n = WORDNUM.get(m2.group(1).lower(), None) or float(m2.group(1))
        return n * (12 if m2.group(2).lower().startswith("year") else 1)
    n, u = float(m[-1].group(1)), m[-1].group(2).lower()
    return n * 12 if u.startswith("year") else n / 4.345 if u.startswith("week") else n


def _unit(span: str) -> str:
    return "mmol/mol" if "mmol/mol" in span and "%" not in span.split("mmol/mol")[0][-12:] else "%"


def extract(abstract: str) -> list[Candidate]:
    out: list[Candidate] = []
    study_default = _timepoint(abstract, None)
    sents = _sentences(abstract)
    for i, s in enumerate(sents):
        prev = sents[i - 1] if i else ""
        if not re.search(HBA1C, s, re.I):
            # allow a continuation sentence ("At 12 months, the differences were ...")
            if not (re.search(HBA1C, prev, re.I) and re.search(r"\bvs\b|difference", s)):
                continue
        tp = _timepoint(s, study_default)

        def near_hba1c(start: int) -> bool:
            """HbA1c is the most recent outcome named before the match."""
            left = s[: start]
            hits = list(re.finditer(HBA1C, left, re.I))
            if not hits:
                return not re.search(HBA1C, s, re.I)  # continuation sentence
            between = left[hits[-1].end():]
            return not re.search(OTHER_OUTCOME, between, re.I)

        # 1. explicit between-group difference with CI
        for m in re.finditer(
                rf"(?:(?:mean |absolute mean )?difference(?:s)?(?: between(?: the)? groups)?(?: in favour of \w+ were:)?"
                rf"(?: in {HBA1C} was:?)?(?: of)?[\s=:]*|{HBA1C}\s*\(?\s*)(?P<est>{NUM})\s*(?P<u1>%|mmol/mol)?\s*[\(\[;,]?\s*{CI}",
                s, re.I):
            if not near_hba1c(m.start("est")):
                continue
            span = _span(s, m.start() - 40, m.end() + 15)
            tail = s[m.end(): m.end() + 14]
            unit = "mmol/mol" if (m.group("u1") == "mmol/mol" or
                                  (re.match(r"\s*\)?\s*mmol/mol", tail) and m.group("u1") != "%")) else "%"
            c = Candidate(_f(m.group("est")), _f(m.group("lo")), _f(m.group("hi")), None, "=",
                          unit, "md_ci", tp, span.strip())
            pm = re.search(P, s[m.end(): m.end() + 30])
            if pm:
                c.p_value, c.p_operator = float(pm.group("p")), pm.group("pop").replace("≤", "<=")
            if re.search(r"whole study population|across all participants|from baseline in (?:the )?"
                         r"(?:intervention|control) group", s[: m.start("est")], re.I):
                c.flags.append("possibly within-group change")
            out.append(c)

        # 2./3. per-arm values with a p-value: "(-1.32% INT vs -0.66% UC; p<0.001)"
        for m in re.finditer(rf"\(?(?P<a>{NUM})\s*%?\s*(?:INT|intervention)?\s*vs\.?\s*(?P<b>{NUM})\s*%?"
                             rf"\s*(?:UC|control|usual care)?\s*[;,]\s*{P}", s, re.I):
            if not near_hba1c(m.start()):
                continue
            a, b = _f(m.group("a")), _f(m.group("b"))
            change = a < 0 or b < 0
            method = "change_means_p" if change else "post_means_p"
            c = Candidate(round(a - b, 4), None, None, float(m.group("p")),
                          m.group("pop").replace("≤", "<="), "%", method, tp,
                          _span(s, m.start() - 60, m.end()))
            if not change:
                c.flags.append("follow-up values, not baseline-adjusted")
            out.append(c)

        # 4. unsigned difference + direction words + p-value
        if not out or out[-1].evidence not in s:
            m = re.search(rf"(?P<dir>lower|higher|reduced|greater reduction)[^.;]*?{HBA1C}?[^.;]*?"
                          rf"mean difference\s*(?P<est>{NUM})\s*%?\s*;\s*{P}", s, re.I)
            if m and not re.search(CI, m.group(0)):
                est = abs(_f(m.group("est")))
                sign = -1 if m.group("dir").lower() in ("lower", "reduced", "greater reduction") else 1
                c = Candidate(sign * est, None, None, float(m.group("p")),
                              m.group("pop").replace("≤", "<="), "%", "md_p", tp,
                              _span(s, m.start() - 20, m.end()),
                              ["sign inferred from wording"])
                out.append(c)

        # 5. single signed difference with p: "improvements in HbA1c (-0.55 %, p = 0.012)"
        for m in re.finditer(rf"{HBA1C}\s*\(\s*(?P<est>{NUM})\s*%\s*,\s*{P}\s*\)", s, re.I):
            out.append(Candidate(_f(m.group("est")), None, None, float(m.group("p")),
                                 m.group("pop").replace("≤", "<="), "%", "md_p", tp,
                                 _span(s, m.start() - 60, m.end()),
                                 ["between-group status of difference unclear"]))

    for c in out:
        if c.unit == "mmol/mol":
            c.estimate = round(c.estimate / MMOL_PER_PCT, 4)
            c.lower = None if c.lower is None else round(c.lower / MMOL_PER_PCT, 4)
            c.upper = None if c.upper is None else round(c.upper / MMOL_PER_PCT, 4)
            c.flags.append("converted mmol/mol -> % (difference scale)")
        if c.lower is not None and c.upper is not None and c.lower > c.upper:
            c.lower, c.upper = c.upper, c.lower
            c.flags.append("CI bounds swapped")
    # de-duplicate the same numbers caught by two patterns
    seen, uniq = set(), []
    for c in out:
        k = (round(c.estimate, 3), c.lower, c.upper, c.timepoint_months)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


def choose(cands: list[Candidate]) -> Candidate | None:
    """Pick the primary candidate: CI-based beats p-based; then the longest follow-up."""
    if not cands:
        return None
    rank = {"md_ci": 0, "md_p": 1, "change_means_p": 2, "post_means_p": 3}
    return sorted(cands, key=lambda c: ("possibly within-group change" in c.flags,
                                        rank.get(c.method, 9),
                                        -(c.timepoint_months or 0)))[0]
