"""Forecasting core for the Metaculus FutureEval bot.

Draft -> critic -> revise loop, several independent runs, robust aggregation.
Plugs into the official template: the template fetches questions and posts
forecasts; this package turns one question (+ research text) into a forecast.
"""
from .models import Question, ForecastResult, SkipQuestion
from .pipeline import forecast_question

__all__ = ["Question", "ForecastResult", "SkipQuestion", "forecast_question"]
