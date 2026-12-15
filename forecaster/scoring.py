"""Score a forecast against how its question resolved (Metaculus-style baseline score).

Used to compare versions of the bot on resolved questions: the final forecast,
each single run, other ways of combining the runs, and backtest replays.

- binary:   100 * (log2(p_outcome) + 1)            50% scores 0, 100% right scores 100
- multiple: 100 * (ln(p_outcome) / ln(N) + 1)      uniform scores 0
- numeric / discrete: 100 * ln(pmf / uniform_pmf) / 2, where pmf is the mass our
  percentiles put on the 1/200-wide bucket holding the outcome (or on the
  out-of-range tail when the question resolved outside its range).

The numeric score is an approximation: the CDF the bot actually submits is built
by forecasting-tools from the same percentiles but with its own tails. It is good
for comparing variants with each other, not for predicting the official number.
Peer scores (the leaderboard) need everyone's forecasts, so they only come from
Metaculus itself.
"""
from __future__ import annotations

import math
from typing import Mapping

from .models import PERCENTILES

P_FLOOR = 1e-4
NUM_BUCKETS = 200
OUT_OF_RANGE_BASELINE = 0.05


def binary_score(p_yes: float, resolution: str) -> float:
    p_yes = min(1 - P_FLOOR, max(P_FLOOR, float(p_yes)))
    r = str(resolution).strip().lower()
    if r not in ("yes", "no"):
        raise ValueError(f"not a binary resolution: {resolution!r}")
    p = p_yes if r == "yes" else 1 - p_yes
    return 100 * (math.log2(p) + 1)


def mc_score(probs: Mapping[str, float], resolution: str) -> float:
    if resolution not in probs:
        raise ValueError(f"resolution {resolution!r} is not one of the options")
    total = sum(max(0.0, float(v)) for v in probs.values()) or 1.0
    p = max(P_FLOOR, float(probs[resolution]) / total)
    n = len(probs)
    if n < 2:
        raise ValueError("need at least two options")
    return 100 * (math.log(p) / math.log(n) + 1)


def _points(pcts: Mapping) -> list[tuple[float, float]]:
    pts = sorted((float(v), int(k) / 100) for k, v in pcts.items())
    # keep the CDF strictly increasing in x
    out: list[tuple[float, float]] = []
    for x, f in pts:
        if out and x <= out[-1][0]:
            x = out[-1][0] + 1e-9 * max(1.0, abs(out[-1][0]))
        out.append((x, f))
    return out


def cdf_at(pcts: Mapping, x: float) -> float:
    """Piecewise-linear CDF through the percentiles, extended past the ends with the end slopes."""
    pts = _points(pcts)
    if len(pts) < 2:
        raise ValueError("need at least two percentiles")
    if x <= pts[0][0]:
        (x0, f0), (x1, f1) = pts[0], pts[1]
    elif x >= pts[-1][0]:
        (x0, f0), (x1, f1) = pts[-2], pts[-1]
    else:
        for (x0, f0), (x1, f1) in zip(pts, pts[1:]):
            if x0 <= x <= x1:
                break
    slope = (f1 - f0) / (x1 - x0)
    return min(1.0, max(0.0, f0 + slope * (x - x0)))


def numeric_score(pcts: Mapping, resolution: str, lower: float, upper: float) -> float:
    if lower is None or upper is None or upper <= lower:
        raise ValueError("numeric scoring needs a range")
    r = str(resolution).strip().lower()
    if r == "below_lower_bound":
        pmf, base = cdf_at(pcts, lower), OUT_OF_RANGE_BASELINE
    elif r == "above_upper_bound":
        pmf, base = 1 - cdf_at(pcts, upper), OUT_OF_RANGE_BASELINE
    else:
        x = float(resolution)
        width = (upper - lower) / NUM_BUCKETS
        k = min(NUM_BUCKETS - 1, max(0, int((x - lower) // width)))
        lo_edge, hi_edge = lower + k * width, lower + (k + 1) * width
        pmf = cdf_at(pcts, hi_edge) - cdf_at(pcts, lo_edge)
        base = 1 / NUM_BUCKETS
    return 100 * math.log(max(P_FLOOR, pmf) / base) / 2


def score(qtype: str, value, resolution: str, question: Mapping | None = None) -> float:
    """Baseline score of one forecast. `question` needs lower/upper bounds for numeric."""
    if qtype == "binary":
        return binary_score(value, resolution)
    if qtype == "multiple_choice":
        return mc_score(value, resolution)
    if qtype in ("numeric", "discrete"):
        q = question or {}
        return numeric_score(value, resolution, q.get("lower_bound"), q.get("upper_bound"))
    raise ValueError(f"cannot score question type {qtype!r}")


def mean_combine(qtype: str, values: list):
    """Plain average of the runs: an alternative to the median the bot submits."""
    if not values:
        raise ValueError("no values")
    if qtype == "binary":
        return sum(float(v) for v in values) / len(values)
    if qtype == "multiple_choice":
        keys = list(values[0].keys())
        return {k: sum(float(v.get(k, 0.0)) for v in values) / len(values) for k in keys}
    values = [{str(k): v for k, v in d.items()} for d in values]
    keys = [str(p) for p in PERCENTILES]
    return {k: sum(float(v[k]) for v in values) / len(values) for k in keys if all(k in v for v in values)}
