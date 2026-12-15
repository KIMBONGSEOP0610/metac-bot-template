"""Pull numbers out of model text. Every parser raises ValueError when unsure."""
from __future__ import annotations

import re

from .models import PERCENTILES

_NUM = r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?"


def _to_float(s: str) -> float:
    return float(s.replace(",", ""))


def parse_probability(text: str) -> float:
    """Last 'Probability: NN%' line wins (models often restate at the end)."""
    hits = re.findall(r"probability\s*[:=]\s*(" + _NUM + r")\s*%", text, flags=re.I)
    if not hits:
        raise ValueError("no 'Probability: NN%' found")
    p = _to_float(hits[-1]) / 100.0
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability out of range: {p}")
    return p


def parse_percentiles(text: str) -> dict[int, float]:
    """Lines like 'Percentile 10: 1,234'. Needs every percentile in PERCENTILES."""
    out: dict[int, float] = {}
    for m in re.finditer(r"percentile\s*(\d{1,2})\s*[:=]\s*(" + _NUM + r")", text, flags=re.I):
        out[int(m.group(1))] = _to_float(m.group(2))  # later lines overwrite earlier
    missing = [p for p in PERCENTILES if p not in out]
    if missing:
        raise ValueError(f"missing percentiles {missing}")
    return {p: out[p] for p in PERCENTILES}


def parse_option_probs(text: str, options: list[str]) -> dict[str, float]:
    """Lines like 'Option_A: 30%' where the label is the exact option text."""
    out: dict[str, float] = {}
    for opt in options:
        pat = re.escape(opt.strip()) + r"\s*[:=]\s*(" + _NUM + r")\s*%"
        hits = re.findall(pat, text, flags=re.I)
        if not hits:
            raise ValueError(f"no probability for option {opt!r}")
        out[opt] = _to_float(hits[-1]) / 100.0
    total = sum(out.values())
    if total <= 0:
        raise ValueError("option probabilities sum to 0")
    return {k: v / total for k, v in out.items()}
