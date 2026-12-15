"""One question in, one forecast out: N independent draft->critic->revise runs, then combine."""
from __future__ import annotations

import logging
import re
from typing import Protocol

from . import aggregate, parse, prompts
from .models import ForecastResult, Question, SkipQuestion

log = logging.getLogger("forecaster")


class LLM(Protocol):
    def complete(self, prompt: str, temperature: float = 0.7, system: str | None = None) -> str: ...


def _parse(q: Question, text: str):
    if q.qtype == "binary":
        return parse.parse_probability(text)
    if q.qtype == "multiple_choice":
        return parse.parse_option_probs(text, q.options)
    if q.qtype in ("numeric", "discrete"):
        return parse.parse_percentiles(text)
    raise SkipQuestion(f"unsupported question type {q.qtype}")


def _ask(llm: LLM, q: Question, prompt: str, temperature: float, tries: int = 2):
    """Ask, parse; on a parse failure ask once more. Returns (text, value) or raises ValueError."""
    last_err: Exception | None = None
    for _ in range(tries):
        text = llm.complete(prompt, temperature=temperature, system=prompts.SYSTEM)
        try:
            return text, _parse(q, text)
        except ValueError as e:
            last_err = e
            prompt = prompt + "\n\nIMPORTANT: your last reply did not follow the required final format. " + prompts.answer_format(q)
    raise ValueError(f"unparseable after {tries} tries: {last_err}")


def _close(q: Question, a, b) -> bool:
    """Is the critic close enough that another round is pointless?"""
    if q.qtype == "binary":
        return abs(a - b) < 0.03
    if q.qtype == "multiple_choice":
        return max(abs(a[o] - b[o]) for o in q.options) < 0.03
    span = (q.upper_bound - q.lower_bound) if (q.lower_bound is not None and q.upper_bound is not None) else max(1.0, abs(a[50]))
    return abs(a[50] - b[50]) < 0.05 * span


def _one_run(llm: LLM, q: Question, research: str, rounds: int):
    text, value = _ask(llm, q, prompts.draft_prompt(q, research), temperature=0.8)
    for _ in range(rounds):
        crit_text, crit_value = _ask(llm, q, prompts.critic_prompt(q, research, text), temperature=0.7)
        if _close(q, value, crit_value):
            break
        text, value = _ask(llm, q, prompts.revise_prompt(q, research, text, crit_text), temperature=0.3)
    return text, value


def _combine(q: Question, values):
    if q.qtype == "binary":
        return aggregate.combine_binary(values)
    if q.qtype == "multiple_choice":
        return aggregate.combine_mc(values, q.options)
    return aggregate.combine_numeric(values, q)


_ANSWER_LINE = re.compile(r"^\s*(probability\s*[:=]|percentile\s*\d|[^:\n]{1,80}:\s*-?\d[\d,.]*\s*%\s*$)", re.I)


def _summary(text: str) -> str:
    """The 'Summary:' paragraph if there is one, else the reasoning; final answer lines removed."""
    m = re.search(r"summary\s*:\s*(.+?)(?:\n\s*\n|$)", text, flags=re.I | re.S)
    body = m.group(1) if m else text
    kept = [ln for ln in body.splitlines() if not _ANSWER_LINE.match(ln)]
    return "\n".join(kept).strip()[:1200]


def _fmt(q: Question, v) -> str:
    if q.qtype == "binary":
        return f"{v:.0%}"
    if q.qtype == "multiple_choice":
        return ", ".join(f"{o} {p:.0%}" for o, p in v.items())
    return f"median {v[50]:g} (10th {v[10]:g}, 90th {v[90]:g})"


def forecast_question(q: Question, research: str, llm: LLM, runs: int = 3, rounds: int = 2,
                      min_valid_runs: int = 2) -> ForecastResult:
    texts, values = [], []
    for i in range(runs):
        try:
            t, v = _one_run(llm, q, research, rounds)
            texts.append(t); values.append(v)
        except ValueError as e:
            log.warning("question %s run %d dropped: %s", q.id, i, e)
    if len(values) < min(min_valid_runs, runs):
        raise SkipQuestion(f"only {len(values)} usable runs for question {q.id}")
    final = _combine(q, values)
    comment = (
        f"Forecast: {_fmt(q, final)}\n\n"
        f"Method: {len(values)} independent analyses, each checked by a critic and revised, combined by median.\n"
        f"Individual results: " + "; ".join(_fmt(q, v) for v in values) + "\n\n"
        f"Reasoning (one analysis):\n{_summary(texts[0])}"
    )
    return ForecastResult(question_id=q.id, qtype=q.qtype, value=final, comment=comment, draft_values=values)
