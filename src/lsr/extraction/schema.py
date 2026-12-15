"""Validated schema for extracted effect sizes.

Convention: ``estimate`` is intervention minus control on the HbA1c percentage-point
scale (negative = nurse-led care lowers HbA1c). Values reported in mmol/mol (IFCC) are
converted with the master equation slope (1 % = 10.929 mmol/mol) - valid for
*differences*, not for absolute levels.
"""
from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator
from scipy.stats import norm

MMOL_PER_PCT = 10.929

Method = Literal["md_ci", "md_p", "post_means_p", "change_means_p", "arm_mean_sd", "manual"]


class EffectEstimate(BaseModel):
    study_id: str = Field(description="One id per trial; companion reports share it")
    pmid: str
    outcome: str = "HbA1c"
    timepoint_months: Optional[float] = None
    estimate: float
    lower: Optional[float] = None
    upper: Optional[float] = None
    p_value: Optional[float] = None
    p_operator: Literal["=", "<", "<="] = "="
    n_intervention: Optional[int] = None
    n_control: Optional[int] = None
    unit_reported: Literal["%", "mmol/mol"] = "%"
    method: Method
    evidence: str = Field(description="Verbatim span the numbers came from")
    flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.lower is not None and self.upper is not None:
            if not (self.lower <= self.estimate <= self.upper):
                raise ValueError(f"estimate {self.estimate} outside CI [{self.lower}, {self.upper}]")
        if abs(self.estimate) > 5:
            raise ValueError(f"implausible HbA1c difference {self.estimate} percentage points")
        if self.lower is None and self.p_value is None:
            raise ValueError("need a CI or a p-value to derive a standard error")
        if self.p_value is not None and not (0 < self.p_value < 1):
            raise ValueError("p-value must lie in (0, 1)")
        return self

    @property
    def se(self) -> float:
        """Standard error from the CI, or from the p-value (Altman & Bland, BMJ 2011).

        For "p < x" the bound x is used, which overstates the SE (conservative)."""
        if self.lower is not None and self.upper is not None and self.upper > self.lower:
            return (self.upper - self.lower) / (2 * 1.959964)
        z = norm.isf(self.p_value / 2)
        return abs(self.estimate) / z if z > 0 else math.inf

    @property
    def se_method(self) -> str:
        if self.lower is not None and self.upper is not None and self.upper > self.lower:
            return "from 95% CI"
        return "from p-value" + (" (bound, conservative)" if self.p_operator != "=" else "")


class Correction(BaseModel):
    """One logged human correction to an automatic extraction."""

    study_id: str
    pmid: str
    field: str
    auto_value: Optional[str]
    corrected_value: Optional[str]
    reason: str
    reviewer: str
    timestamp: str
