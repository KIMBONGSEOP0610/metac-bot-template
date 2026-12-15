"""Combine several forecasts and make them safe to submit."""
from __future__ import annotations

import math
import statistics

from .models import PERCENTILES, Question

# Log scoring punishes confident misses hard; keep away from the edges.
P_MIN, P_MAX = 0.02, 0.98
MC_FLOOR = 0.01


def clamp(p: float, lo: float = P_MIN, hi: float = P_MAX) -> float:
    return max(lo, min(hi, p))


def combine_binary(ps: list[float]) -> float:
    if not ps:
        raise ValueError("no forecasts")
    logits = [math.log(clamp(p) / (1 - clamp(p))) for p in ps]
    z = statistics.median(logits)
    return clamp(1 / (1 + math.exp(-z)))


def combine_mc(dists: list[dict[str, float]], options: list[str]) -> dict[str, float]:
    if not dists:
        raise ValueError("no forecasts")
    avg = {o: statistics.fmean(d.get(o, 0.0) for d in dists) for o in options}
    floored = {o: max(MC_FLOOR, v) for o, v in avg.items()}
    total = sum(floored.values())
    return {o: v / total for o, v in floored.items()}


def fix_percentiles(pcts: dict[int, float], q: Question) -> dict[int, float]:
    """Clip to closed bounds and make values strictly increasing."""
    lo, hi = q.lower_bound, q.upper_bound
    span = (hi - lo) if (lo is not None and hi is not None) else max(1.0, abs(pcts[50]))
    eps = span * 1e-4
    vals = [pcts[p] for p in PERCENTILES]
    if lo is not None and not q.open_lower_bound:
        vals = [max(lo, v) for v in vals]
    if hi is not None and not q.open_upper_bound:
        vals = [min(hi, v) for v in vals]
    vals = sorted(vals)
    for i in range(1, len(vals)):
        if vals[i] <= vals[i - 1]:
            vals[i] = vals[i - 1] + eps
    if hi is not None and not q.open_upper_bound and vals[-1] > hi:
        # pushed past the top by the eps nudges: pull the tail back down
        vals[-1] = hi
        for i in range(len(vals) - 2, -1, -1):
            if vals[i] >= vals[i + 1]:
                vals[i] = vals[i + 1] - eps
    return dict(zip(PERCENTILES, vals))


def combine_numeric(sets: list[dict[int, float]], q: Question) -> dict[int, float]:
    if not sets:
        raise ValueError("no forecasts")
    med = {p: statistics.median(s[p] for s in sets) for p in PERCENTILES}
    return fix_percentiles(med, q)
