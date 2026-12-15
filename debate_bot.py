"""
DebateBot: the template bot with a different forecasting step.

Research, question loading, numeric-CDF conversion and submission all stay in
the template (main.py / forecasting-tools). Only binary, multiple-choice and
numeric forecasts are replaced by the `forecaster` package:

  for each of N independent runs:
      draft forecast -> a critic writes its own forecast -> revise
      (stops early once draft and critic roughly agree)
  final = median of the runs (median of logits for binary)

Date questions fall back to the template's own method.

Every forecast is also saved as a record (forecaster/records.py) so it can be
scored after the question resolves. Saving never changes or blocks a forecast.

Settings (environment variables, all optional):
  FORECAST_MODEL   OpenRouter model id   (default anthropic/claude-sonnet-4.5)
  FORECAST_RUNS    independent runs      (default 3)
  FORECAST_ROUNDS  critic rounds per run (default 1)
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone

from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
)

from forecaster import Question, SkipQuestion, forecast_question
from forecaster.llm import ChatClient
from forecaster.records import build_record, write_record
from main import FallTemplateBot2026

logger = logging.getLogger(__name__)


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


class DebateBot(FallTemplateBot2026):
    runs = _int_env("FORECAST_RUNS", 3)
    rounds = _int_env("FORECAST_ROUNDS", 1)

    def _client(self) -> ChatClient:
        return ChatClient()

    def _base(self, question: MetaculusQuestion, qtype: str) -> Question:
        close = question.close_time.date().isoformat() if question.close_time else ""
        text = question.question_text
        if question.group_question_option:
            text = f"{text} (this forecast is only about: {question.group_question_option})"
        disclaimer = self._get_conditional_disclaimer_if_necessary(question)
        return Question(
            id=question.id_of_question or 0,
            title=text,
            qtype=qtype,
            background=question.background_info or "",
            resolution_criteria=question.resolution_criteria or "",
            fine_print=((question.fine_print or "") + "\n" + disclaimer).strip(),
            today=datetime.now(timezone.utc).date().isoformat(),
            close_date=close,
        )

    async def _run(self, q: Question, research: str, question: MetaculusQuestion | None = None):
        client = self._client()
        try:
            result = await asyncio.to_thread(
                forecast_question, q, research, client,
                runs=self.runs, rounds=self.rounds,
            )
        except SkipQuestion as e:
            # Raising makes the framework drop this prediction instead of posting junk.
            raise RuntimeError(f"No usable forecast: {e}") from e
        self._save_record(q, research, result, client, question)
        return result

    def _save_record(self, q: Question, research: str, result, client, question) -> None:
        """Bookkeeping only: write_record swallows its own errors, and so does this."""
        try:
            def iso(t):
                return t.isoformat() if t else ""
            record = build_record(
                q, research, result,
                post_id=getattr(question, "id_of_post", None),
                url=getattr(question, "page_url", "") or "",
                close_time=iso(getattr(question, "close_time", None)),
                scheduled_resolution_time=iso(getattr(question, "scheduled_resolution_time", None)),
                model=getattr(client, "model", ""),
                runs=self.runs, rounds=self.rounds,
                llm_calls=getattr(client, "calls", None),
            )
            write_record(record)
        except Exception as e:
            logger.warning(f"Could not save a forecast record: {e}")

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        q = self._base(question, "binary")
        result = await self._run(q, research, question)
        value = max(0.01, min(0.99, float(result.value)))
        logger.info(f"Forecasted URL {question.page_url} with prediction: {value}.")
        return ReasonedPrediction(prediction_value=value, reasoning=result.comment)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        q = self._base(question, "multiple_choice")
        q.options = list(question.options)
        result = await self._run(q, research, question)
        options = [
            PredictedOption(option_name=name, probability=float(p))
            for name, p in result.value.items()
        ]
        return ReasonedPrediction(
            prediction_value=PredictedOptionList(predicted_options=options),
            reasoning=result.comment,
        )

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        is_discrete = getattr(question, "question_type", "") == "discrete"
        q = self._base(question, "discrete" if is_discrete else "numeric")
        lower = question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
        upper = question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
        q.lower_bound, q.upper_bound = lower, upper
        q.open_lower_bound = question.open_lower_bound
        q.open_upper_bound = question.open_upper_bound
        q.unit = question.unit_of_measure or ""
        result = await self._run(q, research, question)
        percentiles = [
            Percentile(percentile=p / 100, value=float(v))
            for p, v in sorted(result.value.items())
        ]
        prediction = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=prediction, reasoning=result.comment)
