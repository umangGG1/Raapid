# Grounded Clinical RAG: risk adjustment Q&A micro-service

This is a small service that answers questions about clinical notes and coding/payer policy. It answers **only from retrieved source text**. It gives inline citations that are verified by code, and it calls real tools (an ICD-10/HCC lookup and a member eligibility check). It returns a **schema-validated JSON** object that carries confidence and human-review routing.

> All documents, patients, member IDs and code tables are **synthetic**. The loader refuses any document not marked `synthetic: true`.

| Doc | What |
|---|---|
| [NOTE.md](NOTE.md) | Architecture note (Task 1 write-up) |
| [PROMPTS.md](PROMPTS.md) | Prompt iterations v1 → v2 → v3 and why |
| [TASK2.md](TASK2.md) | Task 2 written answers |
| [evals/results/latest.md](evals/results/latest.md) | Latest eval run |

## Quickstart

```bash
cd grounded-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your GROQ_API_KEY
```

The first run downloads the local embedding model (`BAAI/bge-small-en-v1.5`, ~130 MB, ONNX/CPU). If that download fails, the service falls back to TF-IDF.

## Run it

```bash
# Offline tests: no API key needed, a scripted fake LLM drives every failure path
pytest -q

# CLI (run from src/)
cd src
python -m grounded_rag.cli ask "Does Maria Delgado's chart support coding chronic kidney disease?"
python -m grounded_rag.cli ask "What was Maria Delgado's most recent LDL cholesterol value?"   # refusal
python -m grounded_rag.cli ask "What is the capital of France?"                                # gated, 0 LLM calls
python -m grounded_rag.cli ask "Can James Okafor's September 15, 2026 visit be submitted for risk adjustment?"
python -m grounded_rag.cli ask "..." --json                       # raw schema-validated JSON
python -m grounded_rag.cli ask "..." --prompt v1                  # compare prompt versions
python -m grounded_rag.cli ask "..." --faults tool_timeout,malformed_json   # inject failures
python -m grounded_rag.cli chunks                                 # inspect chunking
python -m grounded_rag.cli schema                                 # JSON Schema of the response

# HTTP API (Swagger UI at http://localhost:8000/docs)
uvicorn grounded_rag.api:app --app-dir src --port 8000
curl -s localhost:8000/query -H 'content-type: application/json' \
     -d '{"query": "Does Maria Delgado have CKD?"}' | jq

# Evals (v1 vs v2 vs v3). Use --sleep on Groq's free tier to stay under the tokens/minute limit
python evals/run_evals.py --sleep 20
python evals/run_evals.py --prompts v3 --only chf_ruled_out,injection_fax
```

Fault injection flags are `tool_timeout`, `tool_error`, `malformed_json`, `rate_limit` and `bad_citation`.

## Repo map

```
corpus/        7 synthetic docs: 5 patient records (3 patients, incl. a fax containing a prompt injection),
               1 internal coding guideline, 1 payer submission policy
data/          mock ICD-10 → HCC V28 table, mock member eligibility
prompts/       system_v1.md, system_v2.md, system_v3.md (default)
src/grounded_rag/
  corpus.py      load markdown + YAML front-matter (refuses non-synthetic docs)
  chunker.py     section-aware chunking with sentence-window overflow
  embeddings.py  local bge-small (fastembed) with on-disk cache, TF-IDF fallback
  retriever.py   hybrid dense + BM25 (RRF), patient scoping, relevance gate
  tools.py       lookup_icd10, check_member_eligibility (+ timeout/retry, fault injection)
  llm.py         Groq client: backoff on 429/5xx, fail-closed on 401/404, usage accounting
  agent.py       tool loop → parse/repair (fails closed on unknown fields) → verify/repair → sanitize
                 → confidence → review routing
  guards.py      deterministic citation/quote/scope/code-provenance/injection checks, and a symbolic
                 rule that rejects codes whose source text says ruled out / negated / history-of
  schema.py      GroundedAnswer (model-authored) and ServiceResponse (code-authored)
  tracing.py     JSONL traces with patient identifiers redacted
  api.py, cli.py
evals/         cases.yaml (11 trap-targeted cases) and run_evals.py
tests/         offline pipeline tests
```

Default model is `openai/gpt-oss-120b` on Groq. Override it with `GROQ_MODEL` or `--model`.
