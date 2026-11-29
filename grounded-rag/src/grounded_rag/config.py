"""Central configuration. Everything tunable lives here so evals can sweep it."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


@dataclass
class Settings:
    # --- paths ---
    corpus_dir: Path = ROOT / "corpus"
    data_dir: Path = ROOT / "data"
    prompts_dir: Path = ROOT / "prompts"
    cache_dir: Path = ROOT / ".cache"
    trace_file: Path = ROOT / "logs" / "traces.jsonl"

    # --- LLM ---
    model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    temperature: float = 0.0
    max_completion_tokens: int = 1500
    prompt_version: str = os.getenv("PROMPT_VERSION", "v2")
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 4          # transient errors (429 / 5xx / connection)
    max_tool_rounds: int = 4          # hard cap on the agent loop
    max_repair_attempts: int = 2      # schema-repair retries before fallback
    max_grounding_repairs: int = 1    # citation/code-provenance repair retries

    # --- chunking (see NOTE.md for reasoning) ---
    chunk_max_tokens: int = 220
    chunk_overlap_tokens: int = 40

    # --- retrieval ---
    embedder: str = os.getenv("EMBEDDER", "fastembed")   # "fastembed" | "tfidf"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 6
    rrf_k: int = 60
    # relevance gate: below these the query is treated as "not in corpus"
    min_dense_score: float = float(os.getenv("MIN_DENSE_SCORE", "0.55"))
    min_dense_score_tfidf: float = 0.20
    keep_ratio: float = 0.80          # drop chunks whose dense score < top * ratio

    # --- tools ---
    tool_timeout_s: float = 3.0

    # --- fault injection (for demoing failure paths) ---
    # comma-separated: tool_timeout, tool_error, malformed_json, rate_limit, bad_citation
    faults: set[str] = field(
        default_factory=lambda: {f.strip() for f in os.getenv("FAULTS", "").split(",") if f.strip()}
    )

    # --- privacy ---
    redact_traces: bool = os.getenv("REDACT_TRACES", "1") == "1"


# Approximate Groq list prices, USD per 1M tokens (input, output).
# VERIFY at https://groq.com/pricing before quoting - prices change.
PRICING_PER_M = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "meta-llama/llama-4-maverick-17b-128e-instruct": (0.20, 0.60),
    "moonshotai/kimi-k2-instruct-0905": (1.00, 3.00),
    "qwen/qwen3-32b": (0.29, 0.59),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    price = PRICING_PER_M.get(model)
    if not price:
        return None
    return round(prompt_tokens / 1e6 * price[0] + completion_tokens / 1e6 * price[1], 6)


settings = Settings()
