"""Replay resolved questions with other settings and compare scores.

Reads the backtest set written by scripts/score_forecasts.py: every resolved
question the bot forecast, with the exact question text, date and research it saw
at the time. Each question is forecast again with the settings given here (model,
number of runs, debate rounds), using that same saved research, and the new
forecast is scored against the real resolution next to the bot's logged forecast.

The research is the one saved when the bot forecast live, never a new search,
so nothing that happened after the question closed can leak into the replay.
The model itself may still know the outcome if the question resolved before its
training cutoff; compare variants on questions that resolved after the cutoff of
every model involved.

This spends LLM credit (one call per run per round, plus the critic). Without
--confirm it only prints what it would do and what it would cost roughly.

Example:
  python scripts/backtest.py --set backtest_set.jsonl --model openai/gpt-6.2-sol \
      --runs 2 --rounds 2 --limit 20 --confirm --out bt.jsonl --summary bt.md
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecaster import scoring  # noqa: E402
from forecaster.models import Question, SkipQuestion  # noqa: E402
from forecaster.pipeline import forecast_question  # noqa: E402

QUESTION_FIELDS = {f.name for f in fields(Question)}


def load_set(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def to_question(d: dict) -> Question:
    q = Question(**{k: v for k, v in d.items() if k in QUESTION_FIELDS})
    return q


def calls_per_question(runs: int, rounds: int) -> int:
    # at most: one draft, then a critic and a revision per round, per run
    # (fewer when the critic agrees early or retries on a bad format are not needed)
    return runs * (1 + 2 * max(0, rounds))


def _count_calls(llm):
    calls = getattr(llm, "calls", None)
    if isinstance(calls, (list, tuple)):
        return len(calls)
    return calls if isinstance(calls, int) else None


def replay(items: list[dict], llm, runs: int, rounds: int) -> list[dict]:
    out = []
    for it in items:
        q = to_question(it["question"])
        row = {"question_id": it["question_id"], "url": it.get("url"), "title": it.get("title"),
               "qtype": q.qtype, "resolution": it["resolution"],
               "old_score": it.get("our_final_score"), "official_spot_peer": (it.get("official") or {}).get("spot_peer")}
        if row["old_score"] is None:
            try:
                row["old_score"] = scoring.score(q.qtype, it["final"], it["resolution"], it["question"])
            except (ValueError, KeyError, TypeError):
                row["old_score"] = None
        before = _count_calls(llm)
        try:
            res = forecast_question(q, it.get("research", ""), llm, runs=runs, rounds=rounds)
            new_value = res.value
            if q.qtype in ("numeric", "discrete") and isinstance(new_value, dict):
                new_value = {str(k): v for k, v in new_value.items()}
            row["new_value"] = new_value
            row["new_score"] = scoring.score(q.qtype, new_value, it["resolution"], it["question"])
        except SkipQuestion as e:
            row["error"] = f"skipped: {e}"
            row["new_score"] = None
        except Exception as e:  # keep going; one bad question shouldn't sink the run
            row["error"] = f"{type(e).__name__}: {e}"[:300]
            row["new_score"] = None
        after = _count_calls(llm)
        if before is not None and after is not None:
            row["llm_calls"] = after - before
        out.append(row)
    return out


def compare(rows: list[dict]) -> dict:
    pairs = [(r["new_score"], r["old_score"]) for r in rows
             if r.get("new_score") is not None and r.get("old_score") is not None]
    diffs = [n - o for n, o in pairs]
    res = {"replayed": len(rows), "paired": len(pairs),
           "failed": sum(1 for r in rows if r.get("new_score") is None),
           "wins": sum(1 for d in diffs if d > 0), "losses": sum(1 for d in diffs if d < 0)}
    if diffs:
        res["mean_new"] = statistics.fmean(n for n, _ in pairs)
        res["mean_old"] = statistics.fmean(o for _, o in pairs)
        res["mean_diff"] = statistics.fmean(diffs)
        res["stderr"] = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None
    calls = [r["llm_calls"] for r in rows if r.get("llm_calls") is not None]
    if calls:
        res["llm_calls"] = sum(calls)
    return res


def summary_markdown(args, res: dict) -> str:
    def f(x):
        return "–" if x is None else f"{x:+.1f}"
    lines = ["# Backtest", "",
             f"Settings: model {args.model}, {args.runs} runs, {args.rounds} rounds",
             f"Questions replayed: {res['replayed']} (scored against the logged forecast: {res['paired']}, failed: {res['failed']})",
             "", "Baseline score, higher is better:",
             f"- New settings: {f(res.get('mean_new'))}",
             f"- Logged forecast: {f(res.get('mean_old'))}",
             f"- Difference: {f(res.get('mean_diff'))} ± {f(res.get('stderr')) if res.get('stderr') is not None else '–'} (one standard error)",
             f"- Better on {res['wins']} questions, worse on {res['losses']}"]
    if res.get("llm_calls") is not None:
        lines.append(f"- LLM calls: {res['llm_calls']}")
    lines += ["", "A difference smaller than two standard errors is likely noise."]
    return "\n".join(lines) + "\n"


def main(argv=None, llm=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", required=True, help="backtest set (JSONL) from score_forecasts.py")
    ap.add_argument("--model", default="", help="OpenRouter model id (default: FORECAST_MODEL)")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=10, help="replay at most this many questions (newest first)")
    ap.add_argument("--qtype", default="", help="only this question type")
    ap.add_argument("--confirm", action="store_true", help="actually call the model (spends credit)")
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    args = ap.parse_args(argv)

    items = load_set(Path(args.set))
    if args.qtype:
        items = [i for i in items if i.get("qtype") == args.qtype]
    items.sort(key=lambda i: i.get("logged_at") or "", reverse=True)
    items = items[: max(0, args.limit)]
    calls = calls_per_question(args.runs, args.rounds) * len(items)
    print(f"Backtest plan: {len(items)} questions, model {args.model or '(FORECAST_MODEL)'}, "
          f"{args.runs} runs x {args.rounds} rounds = at most about {calls} LLM calls.")
    if not args.confirm:
        print("Dry run: add --confirm to call the model. Nothing was spent.")
        return 0
    if not items:
        print("No questions to replay.")
        return 0
    if llm is None:
        from forecaster.llm import ChatClient
        llm = ChatClient(model=args.model or None)
    rows = replay(items, llm, args.runs, args.rounds)
    res = compare(rows)
    report = summary_markdown(args, res)
    print(report)
    if args.out:
        Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if args.summary:
        Path(args.summary).write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
