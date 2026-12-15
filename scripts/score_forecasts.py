"""Score the bot's resolved forecasts and build the backtest set.

Inputs
  --review   the JSON table written by `bot-review review --output review.json`
             (official resolutions and Metaculus scores, one row per question)
  --logs     a folder of forecast records (forecaster/records.py), e.g. the
             `logs/` folder of the forecast-logs branch

Outputs
  --summary  a markdown report: official spot peer / baseline totals, and our own
             baseline scores for the submitted forecast, single runs and the
             average-of-runs alternative, by question type
  --backtest-out
             one JSON line per resolved question that has a record: the question as
             the bot saw it, the research it had, every run, and the resolution.
             scripts/backtest.py replays these with other settings.

Only resolved questions are used: looking at open-question output and then
changing the bot is against the tournament rules.

Standard library only (plus the forecaster package), so it runs anywhere.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecaster import scoring  # noqa: E402
from forecaster.records import read_records  # noqa: E402

SKIP_RESOLUTIONS = {None, "", "annulled", "ambiguous"}


def _when(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def pick_record(records: list[dict], spot_time: str | None) -> dict | None:
    """The record standing at spot-scoring time (the latest one logged before it)."""
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    ordered = sorted(records, key=lambda r: _when(r.get("logged_at")) or oldest)
    spot = _when(spot_time)
    if spot:
        standing = [r for r in ordered if (_when(r.get("logged_at")) or oldest) <= spot]
        if standing:
            return standing[-1]
    return ordered[-1] if ordered else None


def _safe_score(qtype, value, resolution, question):
    try:
        return scoring.score(qtype, value, resolution, question)
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _fmt(x, digits=1):
    return "–" if x is None else f"{x:+.{digits}f}"


def build_rows(review: dict, records: list[dict]) -> tuple[list[dict], dict]:
    by_qid: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("question_id") is not None:
            by_qid[int(r["question_id"])].append(r)

    counts = {"questions": 0, "resolved": 0, "skipped_resolution": 0, "no_record": 0}
    rows: list[dict] = []
    for o in review.get("questions", []):
        counts["questions"] += 1
        if o.get("status") != "resolved":
            continue
        counts["resolved"] += 1
        resolution = o.get("resolution")
        if resolution in SKIP_RESOLUTIONS:
            counts["skipped_resolution"] += 1
            continue
        rec = pick_record(by_qid.get(int(o["question_id"]), []), o.get("spot_scoring_time"))
        official = o.get("scores") or {}
        row = {
            "post_id": o.get("post_id"),
            "question_id": o.get("question_id"),
            "url": o.get("url"),
            "title": o.get("title"),
            "qtype": o.get("question_type"),
            "resolution": resolution,
            "project": o.get("project_slug"),
            "spot_peer": official.get("spot_peer_score"),
            "spot_baseline": official.get("spot_baseline_score"),
            "official_baseline": official.get("baseline_score"),
            "record": rec,
        }
        if rec is None:
            counts["no_record"] += 1
        else:
            qtype = rec["question"]["qtype"]
            q = rec["question"]
            row["qtype"] = qtype
            row["our_final"] = _safe_score(qtype, rec["final"], resolution, q)
            run_scores = [_safe_score(qtype, v, resolution, q) for v in rec.get("run_values", [])]
            row["our_runs"] = run_scores
            row["our_single_run_mean"] = _mean(run_scores)
            try:
                alt = scoring.mean_combine(qtype, rec.get("run_values", []))
                row["our_mean_of_runs"] = _safe_score(qtype, alt, resolution, q)
            except (ValueError, KeyError, TypeError):
                row["our_mean_of_runs"] = None
        rows.append(row)
    return rows, counts


def summary_markdown(review: dict, rows: list[dict], counts: dict) -> str:
    lines = ["# Forecast scores", ""]
    lb = review.get("leaderboard") or {}
    if review.get("project_name"):
        lines.append(f"Source: {review['project_name']}")
    lines += [
        f"- Questions in the review: {counts['questions']}",
        f"- Resolved: {counts['resolved']} (annulled/ambiguous skipped: {counts['skipped_resolution']})",
        f"- Resolved without a forecast record (made before records began): {counts['no_record']}",
        "",
        "## Official Metaculus scores (resolved questions)",
        "",
    ]
    peers = [r["spot_peer"] for r in rows if r.get("spot_peer") is not None]
    bases = [r["spot_baseline"] for r in rows if r.get("spot_baseline") is not None]
    lines.append(f"- Spot peer score: sum {_fmt(sum(peers) if peers else None)}, "
                 f"mean {_fmt(_mean(peers))} over {len(peers)} questions")
    lines.append(f"- Spot baseline score: mean {_fmt(_mean(bases))} over {len(bases)} questions")
    if lb.get("entries"):
        lines.append(f"- Leaderboard entries: {len(lb['entries'])} (score type {lb.get('score_type')})")
    lines += ["", "## Our own baseline scores (questions with a record)", "",
              "Higher is better. 'Single run' is one analysis on its own; 'average of runs' is "
              "the alternative to the median the bot submits. Numeric scores are approximate.", "",
              "| Type | n | Submitted | Single run (mean) | Average of runs | Official baseline |",
              "|---|---|---|---|---|---|"]
    with_rec = [r for r in rows if r.get("record") is not None]
    for qtype in ("binary", "multiple_choice", "numeric", "discrete", "all"):
        sub = with_rec if qtype == "all" else [r for r in with_rec if r.get("qtype") == qtype]
        if not sub:
            continue
        lines.append(
            f"| {qtype} | {len(sub)} | {_fmt(_mean(r.get('our_final') for r in sub))} | "
            f"{_fmt(_mean(r.get('our_single_run_mean') for r in sub))} | "
            f"{_fmt(_mean(r.get('our_mean_of_runs') for r in sub))} | "
            f"{_fmt(_mean(r.get('official_baseline') for r in sub))} |"
        )
    ranked = sorted((r for r in rows if r.get("spot_peer") is not None), key=lambda r: r["spot_peer"])
    if ranked:
        lines += ["", "## Biggest losses (spot peer score)", ""]
        for r in ranked[:5]:
            lines.append(f"- {_fmt(r['spot_peer'])} · {r.get('qtype')} · resolved {r.get('resolution')} · "
                         f"{(r.get('title') or '')[:90]} ({r.get('url')})")
    return "\n".join(lines) + "\n"


def backtest_items(rows: list[dict]) -> list[dict]:
    items = []
    for r in rows:
        rec = r.get("record")
        if rec is None:
            continue
        items.append({
            "post_id": r["post_id"],
            "question_id": r["question_id"],
            "url": r["url"],
            "title": r["title"],
            "qtype": rec["question"]["qtype"],
            "question": rec["question"],
            "research": rec.get("research", ""),
            "logged_at": rec.get("logged_at"),
            "model": rec.get("model"),
            "run_values": rec.get("run_values", []),
            "final": rec.get("final"),
            "resolution": r["resolution"],
            "official": {"spot_peer": r["spot_peer"], "spot_baseline": r["spot_baseline"],
                         "baseline": r["official_baseline"]},
            "our_final_score": r.get("our_final"),
        })
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--backtest-out", default="")
    args = ap.parse_args(argv)

    review = json.loads(Path(args.review).read_text(encoding="utf-8"))
    logs = Path(args.logs)
    records = read_records(logs) if logs.is_dir() else []
    rows, counts = build_rows(review, records)
    report = summary_markdown(review, rows, counts)
    print(report)
    if args.summary:
        Path(args.summary).write_text(report, encoding="utf-8")
    if args.backtest_out:
        items = backtest_items(rows)
        # merge with an existing set so questions that aged out of the review window stay
        out = Path(args.backtest_out)
        existing = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    it = json.loads(line)
                    existing[it["question_id"]] = it
        for it in items:
            existing[it["question_id"]] = it
        out.write_text("".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n"
                               for it in sorted(existing.values(), key=lambda i: i["question_id"])),
                       encoding="utf-8")
        print(f"backtest set: {len(existing)} questions -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
