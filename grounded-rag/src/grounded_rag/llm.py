"""Thin Groq client wrapper: explicit retry/backoff for transient failures, usage accounting,
and fault injection. SDK-internal retries are disabled so every retry is visible in traces.
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field

import groq


class TransientLLMError(Exception):
    """Raised for injected faults; treated exactly like a 429/5xx."""


class LLMUnavailable(Exception):
    """Retries exhausted. The agent turns this into a safe fallback response, not a crash."""


TRANSIENT = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.InternalServerError,
    TransientLLMError,
)


@dataclass
class CallStat:
    purpose: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    attempts: int


@dataclass
class LLMClient:
    model: str
    temperature: float = 0.0
    max_completion_tokens: int = 1500
    timeout_s: float = 30.0
    max_retries: int = 4
    faults: set[str] = field(default_factory=set)
    calls: list[CallStat] = field(default_factory=list)
    retry_log: list[str] = field(default_factory=list)

    def __post_init__(self):
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set (put it in grounded-rag/.env)")
        self._client = groq.Groq(api_key=key, timeout=self.timeout_s, max_retries=0)
        self._injected_rate_limit = "rate_limit" in self.faults

    def chat(self, messages: list[dict], *, purpose: str, tools: list | None = None,
             json_mode: bool = False):
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature,
                      max_completion_tokens=self.max_completion_tokens)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        attempt = 0
        while True:
            attempt += 1
            t0 = time.perf_counter()
            try:
                if self._injected_rate_limit:
                    self._injected_rate_limit = False           # fail once, then recover
                    raise TransientLLMError("injected fault: 429 rate limit")
                resp = self._client.chat.completions.create(**kwargs)
            except TRANSIENT as e:
                if attempt > self.max_retries:
                    raise LLMUnavailable(f"{type(e).__name__} after {attempt} attempts: {e}") from e
                delay = self._backoff(attempt, e)
                self.retry_log.append(f"{purpose}: {type(e).__name__} -> retry {attempt} in {delay:.2f}s")
                time.sleep(delay)
                continue
            except (groq.AuthenticationError, groq.PermissionDeniedError, groq.NotFoundError) as e:
                # Non-transient (bad key, decommissioned model): retrying won't help. Fail closed
                # into the agent's safe fallback instead of crashing the request.
                raise LLMUnavailable(f"{type(e).__name__} (not retried): {e}") from e
            usage = resp.usage
            self.calls.append(CallStat(purpose, int((time.perf_counter() - t0) * 1000),
                                       usage.prompt_tokens if usage else 0,
                                       usage.completion_tokens if usage else 0, attempt))
            return resp

    @staticmethod
    def _backoff(attempt: int, err: Exception) -> float:
        # Honor Retry-After when the server sends it; else exponential backoff with full jitter.
        resp = getattr(err, "response", None)
        if resp is not None:
            ra = resp.headers.get("retry-after")
            if ra:
                try:
                    return min(float(ra), 20.0)
                except ValueError:
                    pass
        return random.uniform(0, min(8.0, 0.5 * 2 ** attempt))

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)
