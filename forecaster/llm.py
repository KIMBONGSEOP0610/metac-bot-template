"""Minimal OpenAI-compatible chat client (OpenRouter by default). Stdlib only."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


class ChatClient:
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None, timeout: float = 120.0, max_retries: int = 4):
        self.model = model or os.environ.get("FORECAST_MODEL", "anthropic/claude-sonnet-4.5")
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = int(os.environ.get("FORECAST_MAX_TOKENS", "2500"))
        self.calls = 0

    def complete(self, prompt: str, temperature: float = 0.7, system: str | None = None) -> str:
        if not self.api_key:
            raise LLMError("No API key set (OPENROUTER_API_KEY).")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = json.dumps({"model": self.model, "messages": messages, "temperature": temperature,
                           "max_tokens": self.max_tokens}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode())
                self.calls += 1
                return data["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(delay); delay *= 2; continue
                try:
                    detail = e.read().decode(errors="replace")[:300]
                except Exception:
                    detail = ""
                raise LLMError(f"HTTP {e.code} {detail}".strip()) from e
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                if attempt < self.max_retries:
                    time.sleep(delay); delay *= 2; continue
                raise LLMError(str(e)) from e
        raise LLMError("unreachable")
