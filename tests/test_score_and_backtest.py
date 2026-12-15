"""Offline checks for scripts/score_forecasts.py and scripts/backtest.py."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import backtest  # noqa: E402
import score_forecasts  # noqa: E402
from forecaster.models import PERCENTILES  # noqa: E402


def record(qid, qtype, final, runs, logged_at, **q):
    question = {"id": qid, "title": f"Q{qid}", "qtype": qtype, "today": logged_at[:10], **q}
    return {"version": 1, "logged_at": logged_at, "question_id": qid, "post_id": qid + 1000,
            "question": question, "research": f"research for {qid}", "model": "m",
            "runs": len(runs), "rounds": 2, "run_values": runs, "final": final}


def outcome(qid, qtype, resolution, status="resolved", spot="2026-12-10T00:00:00.120000Z", peer=5.0):
    return {"post_id": qid + 1000, "question_id": qid, "title": f"Q{qid}", "url": f"https://example.org/{qid}",
            "question_type": qtype, "status": status, "resolution": resolution,
            "spot_scoring_time": spot, "scores": {"spot_peer_score": peer, "spot_baseline_score": 10.0,
                                                  "baseline_score": 9.0}}


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def complete(self, prompt, temperature=0.7, system=None):
        self.calls += 1
        return "Summary: x.\n" + self.answer


class TestScoreAndBacktest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.logs = d / "logs"
        self.logs.mkdir()
        recs = [
            record(1, "binary", 0.7, [0.6, 0.8], "2026-12-01T00:00:00+00:00"),
            # a later forecast after spot time must be ignored in favour of the earlier one
            record(1, "binary", 0.1, [0.1, 0.1], "2026-12-20T00:00:00+00:00"),
            record(2, "multiple_choice", {"A": 0.5, "B": 0.5}, [{"A": 0.6, "B": 0.4}, {"A": 0.4, "B": 0.6}],
                   "2026-12-02T00:00:00+00:00", options=["A", "B"]),
            record(3, "numeric", {str(p): p for p in PERCENTILES}, [{str(p): p for p in PERCENTILES}] * 2,
                   "2026-12-03T00:00:00+00:00", lower_bound=0, upper_bound=100),
        ]
        (self.logs / "2026-12.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + "not json\n")
        self.review = d / "review.json"
        self.review.write_text(json.dumps({"questions": [
            outcome(1, "binary", "yes", peer=-3.0), outcome(2, "multiple_choice", "A"),
            outcome(3, "numeric", "50"), outcome(4, "binary", "no"),
            outcome(5, "binary", "annulled"), outcome(6, "binary", None, status="open"),
        ]}))
        self.dir = d

    def tearDown(self):
        self.tmp.cleanup()

    def run_score(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = score_forecasts.main(["--review", str(self.review), "--logs", str(self.logs), *extra])
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_scores_and_set(self):
        out_set = self.dir / "set.jsonl"
        summary = self.dir / "s.md"
        self.run_score("--summary", str(summary), "--backtest-out", str(out_set))
        text = summary.read_text()
        self.assertIn("Resolved without a forecast record (made before records began): 1", text)
        self.assertIn("annulled/ambiguous skipped: 1", text)
        items = [json.loads(line) for line in out_set.read_text().splitlines()]
        self.assertEqual([i["question_id"] for i in items], [1, 2, 3])
        q1 = items[0]
        self.assertAlmostEqual(q1["final"], 0.7)  # the record standing at spot-scoring time
        self.assertEqual(q1["research"], "research for 1")
        self.assertGreater(q1["our_final_score"], 0)
        # running again keeps the set the same size (merge, not append)
        self.run_score("--backtest-out", str(out_set))
        self.assertEqual(len(out_set.read_text().splitlines()), 3)

    def test_backtest_dry_run_spends_nothing(self):
        out_set = self.dir / "set.jsonl"
        self.run_score("--backtest-out", str(out_set))
        llm = FakeLLM("Probability: 90%")
        buf = io.StringIO()
        with redirect_stdout(buf):
            backtest.main(["--set", str(out_set), "--limit", "5"], llm=llm)
        self.assertEqual(llm.calls, 0)
        self.assertIn("Dry run", buf.getvalue())

    def test_backtest_replays_with_saved_research(self):
        out_set = self.dir / "set.jsonl"
        self.run_score("--backtest-out", str(out_set))
        llm = FakeLLM("Probability: 90%")
        res_path, md = self.dir / "bt.jsonl", self.dir / "bt.md"
        with redirect_stdout(io.StringIO()):
            backtest.main(["--set", str(out_set), "--qtype", "binary", "--runs", "2", "--rounds", "1",
                           "--confirm", "--out", str(res_path), "--summary", str(md)], llm=llm)
        rows = [json.loads(line) for line in res_path.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]["new_score"], rows[0]["old_score"])  # 90% beats 70% on a yes
        self.assertGreater(llm.calls, 0)
        self.assertIn("Better on 1 questions, worse on 0", md.read_text())

    def test_backtest_survives_a_bad_question(self):
        out_set = self.dir / "set.jsonl"
        self.run_score("--backtest-out", str(out_set))
        llm = FakeLLM("no number")
        with redirect_stdout(io.StringIO()):
            rows = backtest.replay(backtest.load_set(out_set), llm, runs=2, rounds=1)
        self.assertTrue(all(r["new_score"] is None for r in rows))
        self.assertEqual(backtest.compare(rows)["failed"], 3)


if __name__ == "__main__":
    unittest.main()
