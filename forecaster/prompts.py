"""Prompt text. English on purpose: the questions and news are in English."""
from __future__ import annotations

from .models import PERCENTILES, Question

SYSTEM = (
    "You are a careful superforecaster. You reason from base rates, the status quo, "
    "and the time left before resolution, then adjust for specific evidence. "
    "You avoid overconfidence: the world changes slowly and most things take longer than announced."
)


def question_block(q: Question, research: str) -> str:
    parts = [f"Question: {q.title}",
             f"Today's date: {q.today}. Your own memory of events may be out of date: "
             "use this date and the research notes, not your training data, to judge "
             "what has already happened and how much time is left."]
    if q.close_date:
        parts.append(f"Question closes / resolves around: {q.close_date}")
    if q.background:
        parts.append(f"Background:\n{q.background}")
    if q.resolution_criteria:
        parts.append(f"Resolution criteria:\n{q.resolution_criteria}")
    if q.fine_print:
        parts.append(f"Fine print:\n{q.fine_print}")
    if q.qtype == "multiple_choice":
        parts.append("Options: " + " | ".join(q.options))
    if q.qtype in ("numeric", "discrete"):
        lo = "open" if q.open_lower_bound else "closed"
        hi = "open" if q.open_upper_bound else "closed"
        parts.append(f"Range: lower {q.lower_bound} ({lo}), upper {q.upper_bound} ({hi}). Unit: {q.unit or 'n/a'}")
    parts.append(f"Research notes (may be incomplete or wrong):\n{research or '(none)'}")
    return "\n\n".join(parts)


def answer_format(q: Question) -> str:
    if q.qtype == "binary":
        return 'End with exactly one line: "Probability: NN%" (a number from 1 to 99).'
    if q.qtype == "multiple_choice":
        lines = "\n".join(f"{o}: NN%" for o in q.options)
        return "End with one line per option, using the option text exactly, summing to 100%:\n" + lines
    lines = "\n".join(f"Percentile {p}: X" for p in PERCENTILES)
    return ("End with these lines, values increasing, plain numbers in the question's unit "
            "(no commas inside scientific notation, no units):\n" + lines)


def draft_prompt(q: Question, research: str) -> str:
    return (question_block(q, research) + "\n\n"
            "Think step by step: (1) time left; (2) status quo outcome; (3) base rate from comparable cases; "
            "(4) evidence that moves you away from it; (5) what would make you wrong. Keep it under 400 words.\n\n"
            + answer_format(q))


def critic_prompt(q: Question, research: str, draft: str) -> str:
    return (question_block(q, research) + "\n\n"
            "Another forecaster wrote this analysis:\n---\n" + draft + "\n---\n\n"
            "Act as a tough critic. Find misread resolution criteria, missing base rates, ignored time limits, "
            "stale or misread news, and overconfidence. Then give YOUR OWN forecast. Under 300 words.\n\n"
            + answer_format(q))


def revise_prompt(q: Question, research: str, draft: str, critique: str) -> str:
    return (question_block(q, research) + "\n\n"
            "Your earlier analysis:\n---\n" + draft + "\n---\n\n"
            "A critic replied:\n---\n" + critique + "\n---\n\n"
            "Accept the critic's valid points and reject the weak ones, saying which. "
            "Start with a 2-3 sentence line 'Summary:' explaining your final view. Under 300 words.\n\n"
            + answer_format(q))
