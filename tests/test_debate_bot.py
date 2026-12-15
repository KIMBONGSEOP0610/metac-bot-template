"""Offline check that DebateBot turns forecaster results into template objects.
No network: the LLM is a fake that answers by role."""
import asyncio
import unittest
from datetime import datetime, timezone

from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

from debate_bot import DebateBot
from forecaster.models import PERCENTILES


class Fake:
    def __init__(self, answer):
        self.answer = answer

    def complete(self, prompt, temperature=0.7, system=None):
        return "Summary: test reasoning.\n" + self.answer


def make_bot(answer):
    bot = DebateBot(publish_reports_to_metaculus=False, predictions_per_research_report=1)
    bot._client = lambda: Fake(answer)
    return bot


CLOSE = datetime(2027, 1, 1, tzinfo=timezone.utc)


class TestDebateBot(unittest.TestCase):
    def test_binary(self):
        q = BinaryQuestion(question_text="Will X?", id_of_question=1, close_time=CLOSE)
        out = asyncio.run(make_bot("Probability: 30%")._run_forecast_on_binary(q, "news"))
        self.assertAlmostEqual(out.prediction_value, 0.30, places=2)
        self.assertIn("Forecast: 30%", out.reasoning)

    def test_multiple_choice(self):
        q = MultipleChoiceQuestion(question_text="Who?", id_of_question=2, options=["A", "B"], close_time=CLOSE)
        out = asyncio.run(make_bot("A: 70%\nB: 30%")._run_forecast_on_multiple_choice(q, ""))
        probs = {o.option_name: o.probability for o in out.prediction_value.predicted_options}
        self.assertAlmostEqual(probs["A"], 0.7, places=2)

    def test_numeric(self):
        vals = [10, 20, 30, 40, 45, 50, 55, 60, 70, 80, 90]
        text = "\n".join(f"Percentile {p}: {v}" for p, v in zip(PERCENTILES, vals))
        q = NumericQuestion(question_text="How many?", id_of_question=3, lower_bound=0, upper_bound=100,
                            open_lower_bound=False, open_upper_bound=True, unit_of_measure="units", close_time=CLOSE)
        out = asyncio.run(make_bot(text)._run_forecast_on_numeric(q, ""))
        cdf = out.prediction_value.get_cdf()
        self.assertEqual(len(cdf), 201)
        self.assertTrue(all(a.percentile <= b.percentile for a, b in zip(cdf, cdf[1:])))

    def test_bad_answers_raise(self):
        q = BinaryQuestion(question_text="Will X?", id_of_question=4, close_time=CLOSE)
        with self.assertRaises(RuntimeError):
            asyncio.run(make_bot("no number here")._run_forecast_on_binary(q, ""))


if __name__ == "__main__":
    unittest.main()
