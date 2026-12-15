"""Stop the run early when the OpenRouter balance is low.

Reading the account balance needs an OpenRouter *management* key
(secret OPENROUTER_MANAGEMENT_KEY). Without it the check is skipped and the run
goes on; main.py still fails the run with a clear message if OpenRouter
refuses calls for lack of credit (HTTP 402).

Exit code 1 (and a GitHub error annotation) means: balance too low, skip this run.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

MIN_BALANCE = float(os.environ.get("MIN_OPENROUTER_BALANCE", "1.5"))
LOW_BALANCE_TITLE = "OPENROUTER_BALANCE_LOW"


def main() -> int:
    key = os.environ.get("OPENROUTER_MANAGEMENT_KEY", "").strip()
    if not key:
        print("Balance check skipped: no OPENROUTER_MANAGEMENT_KEY secret.")
        return 0
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/credits",
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())["data"]
        balance = float(data["total_credits"]) - float(data["total_usage"])
    except Exception as e:  # never block a run because the check itself broke
        print(f"::warning::Balance check failed, running anyway: {type(e).__name__}")
        return 0
    print(f"OpenRouter balance: ${balance:.2f} (minimum ${MIN_BALANCE:.2f})")
    if balance < MIN_BALANCE:
        print(f"::error title={LOW_BALANCE_TITLE}::OpenRouter balance ${balance:.2f} is below "
              f"${MIN_BALANCE:.2f}. Run skipped. Top up OpenRouter credits.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
