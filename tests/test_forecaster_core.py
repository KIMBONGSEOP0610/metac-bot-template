import unittest

from forecaster import Question, SkipQuestion, forecast_question
from forecaster import aggregate, parse
from forecaster.models import PERCENTILES


class FakeLLM:
    """Answers by role, read from the prompt text. Scripts are lists consumed in order."""
    def __init__(self, draft, critic, revise):
        self.script = {"draft": list(draft), "critic": list(critic), "revise": list(revise)}
        self.calls = []

    def complete(self, prompt, temperature=0.7, system=None):
        if "A critic replied" in prompt:
            role = "revise"
        elif "Act as a tough critic" in prompt:
            role = "critic"
        else:
            role = "draft"
        self.calls.append(role)
        return self.script[role].pop(0)


def pct_text(vals):
    return "\n".join(f"Percentile {p}: {v}" for p, v in zip(PERCENTILES, vals))


BIN = Question(id=1, title="Will X happen by 2027?", qtype="binary", today="2026-12-15")


class TestParse(unittest.TestCase):
    def test_last_probability_wins(self):
        self.assertAlmostEqual(parse.parse_probability("Probability: 10%\n...\nProbability: 35%"), 0.35)

    def test_probability_missing(self):
        with self.assertRaises(ValueError):
            parse.parse_probability("I think it's likely")

    def test_percentiles_with_commas(self):
        got = parse.parse_percentiles(pct_text(["1,000", 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, "10,000", "12,500.5"]))
        self.assertEqual(got[5], 1000.0)
        self.assertEqual(got[95], 12500.5)

    def test_percentiles_missing_one(self):
        with self.assertRaises(ValueError):
            parse.parse_percentiles("Percentile 10: 1\nPercentile 50: 2")

    def test_mc_normalizes(self):
        got = parse.parse_option_probs("Yes: 60%\nNo: 60%", ["Yes", "No"])
        self.assertAlmostEqual(got["Yes"], 0.5)


class TestAggregate(unittest.TestCase):
    def test_binary_clamped(self):
        self.assertAlmostEqual(aggregate.combine_binary([0.0, 0.0, 0.0]), 0.02)
        self.assertAlmostEqual(aggregate.combine_binary([1.0]), 0.98)

    def test_binary_median(self):
        self.assertAlmostEqual(aggregate.combine_binary([0.2, 0.5, 0.9]), 0.5, places=6)

    def test_numeric_monotonic_and_bounds(self):
        q = Question(id=2, title="n", qtype="numeric", lower_bound=0, upper_bound=100,
                     open_lower_bound=False, open_upper_bound=False)
        raw = dict(zip(PERCENTILES, [-5, 10, 10, 10, 30, 50, 40, 70, 90, 120, 130]))
        out = aggregate.fix_percentiles(raw, q)
        vals = [out[p] for p in PERCENTILES]
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])), vals)
        self.assertGreaterEqual(vals[0], 0)
        self.assertLessEqual(vals[-1], 100)

    def test_mc_floor(self):
        out = aggregate.combine_mc([{"A": 1.0, "B": 0.0, "C": 0.0}], ["A", "B", "C"])
        self.assertGreaterEqual(min(out.values()), 0.009)
        self.assertAlmostEqual(sum(out.values()), 1.0)


class TestPipeline(unittest.TestCase):
    def test_binary_full_loop(self):
        llm = FakeLLM(
            draft=["Probability: 70%"] * 3,
            critic=["Probability: 40%", "Probability: 45%"] * 3,
            revise=["Summary: Base rate is low.\nProbability: 55%", "Summary: ok\nProbability: 50%"] * 3,
        )
        r = forecast_question(BIN, "", llm, runs=3, rounds=2)
        self.assertAlmostEqual(r.value, 0.5, places=6)
        self.assertIn("ok", r.comment)  # the last revision's summary is used
        self.assertNotIn("Probability: 50%", r.comment.split("Reasoning")[1])
        self.assertEqual(llm.calls.count("draft"), 3)

    def test_critic_agrees_stops_early(self):
        llm = FakeLLM(draft=["Probability: 30%"], critic=["Probability: 31%"], revise=[])
        r = forecast_question(BIN, "", llm, runs=1, rounds=2)
        self.assertAlmostEqual(r.value, 0.30)
        self.assertEqual(llm.calls, ["draft", "critic"])

    def test_retry_on_bad_format(self):
        llm = FakeLLM(draft=["no number here", "Probability: 20%"], critic=["Probability: 21%"], revise=[])
        r = forecast_question(BIN, "", llm, runs=1, rounds=1)
        self.assertAlmostEqual(r.value, 0.20)

    def test_skip_when_nothing_usable(self):
        llm = FakeLLM(draft=["junk"] * 6, critic=[], revise=[])
        with self.assertRaises(SkipQuestion):
            forecast_question(BIN, "", llm, runs=3, rounds=1)

    def test_drop_one_bad_run(self):
        llm = FakeLLM(draft=["junk", "junk", "Probability: 40%", "Probability: 60%"],
                      critic=["Probability: 41%", "Probability: 61%"], revise=[])
        r = forecast_question(BIN, "", llm, runs=3, rounds=1)
        self.assertEqual(len(r.draft_values), 2)

    def test_discrete_uses_numeric_path(self):
        q = Question(id=3, title="How many?", qtype="discrete", lower_bound=0, upper_bound=20,
                     open_lower_bound=False, open_upper_bound=False)
        vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        llm = FakeLLM(draft=[pct_text(vals)], critic=[pct_text(vals)], revise=[])
        r = forecast_question(q, "", llm, runs=1, rounds=1)
        self.assertEqual(r.value[50], 6)

    def test_mc_loop(self):
        q = Question(id=4, title="Who wins?", qtype="multiple_choice", options=["Alice", "Bob"])
        llm = FakeLLM(draft=["Alice: 80%\nBob: 20%"], critic=["Alice: 50%\nBob: 50%"],
                      revise=["Summary: closer race\nAlice: 60%\nBob: 40%"])
        r = forecast_question(q, "", llm, runs=1, rounds=1)
        self.assertAlmostEqual(r.value["Alice"], 0.6)


if __name__ == "__main__":
    unittest.main()
