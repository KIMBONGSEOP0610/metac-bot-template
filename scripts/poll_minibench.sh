#!/usr/bin/env bash
# Check MiniBench for new questions again and again for most of one job.
#
# Why: GitHub starts the "every 20 minutes" schedule only every few hours in
# practice (12 starts in 3 days in December 2026), while MiniBench questions can
# open and close in between. One job now keeps looking every POLL_INTERVAL_SECONDS
# for up to POLL_MINUTES (GitHub stops a job at 6 hours), and the next scheduled
# run, already waiting in the queue, starts as soon as this one ends.
#
# Each check asks Metaculus for open MiniBench questions and skips the ones the bot
# has already forecast on, so a check with nothing new costs no LLM credit.
# Records are saved to the forecast-logs branch after every check, so nothing is
# lost if the job is stopped early.
set -u

POLL_MINUTES="${POLL_MINUTES:-330}"
INTERVAL="${POLL_INTERVAL_SECONDS:-600}"
BOT_CMD="${BOT_CMD:-uv run python main.py --mode minibench}"
deadline=$(( $(date +%s) + POLL_MINUTES * 60 ))
n=0

while :; do
  n=$((n + 1))
  echo "::group::Check $n at $(date -u +%H:%M) UTC"
  if ! $BOT_CMD; then
    echo "::warning::Check $n ended with an error; the next check tries again."
  fi
  bash scripts/save_forecast_logs.sh forecast_logs logs \
    "Forecast records from run ${GITHUB_RUN_ID:-local}, check $n"
  echo "::endgroup::"
  if [ $(( $(date +%s) + INTERVAL )) -ge "$deadline" ]; then
    break
  fi
  sleep "$INTERVAL"
done
echo "Done after $n checks."
