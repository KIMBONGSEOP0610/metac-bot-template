from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

PERCENTILES = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95)


class SkipQuestion(Exception):
    """Raised when no usable forecast came out. Better to skip than to post junk."""


@dataclass
class Question:
    id: int
    title: str
    qtype: str  # "binary" | "numeric" | "multiple_choice" | "discrete"
    background: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    today: str = ""
    close_date: str = ""
    options: list[str] = field(default_factory=list)
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    open_lower_bound: bool = True
    open_upper_bound: bool = True
    unit: str = ""


@dataclass
class ForecastResult:
    question_id: int
    qtype: str
    # binary: float in (0,1); numeric: {percentile: value}; mc: {option: prob}
    value: object
    comment: str
    draft_values: list = field(default_factory=list)
