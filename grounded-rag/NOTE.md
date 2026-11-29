# Architecture note: Grounded Clinical RAG

**Goal:** answer questions over chart notes and coding/payer policy without inventing facts. Every claim must trace to verbatim source text, every code must come from a reference lookup, and anything uncertain goes to a human. Everything here runs on synthetic data.

## 1. Architecture: "the model proposes, code verifies"

```
query ─► patient scope (name / ID / member ID) ─► hybrid retrieval: bge-small dense + BM25, RRF fusion,
                                                   hard-filtered to in-scope patient + reference docs
          └─ relevance gate fails ─► refuse with NO LLM call (status=insufficient_evidence)
     ─► LLM tool loop (Groq gpt-oss-120b, native function calling, ≤4 rounds)
           tools: lookup_icd10 (ICD-10 → HCC V28), check_member_eligibility   [timeout + 1 retry]
     ─► parse + Pydantic validate ─► fail ─► schema-repair turn (JSON mode, exact errors) ×2 ─► safe fallback
     ─► deterministic verification (guards.py)
           citation exists in retrieved set · quote is verbatim · same patient · code returned by lookup ·
           injection-like source text · SYMBOLIC RULE: code's source sentence says rule-out/negated/history-of
           └─ fail ─► grounding-repair turn with specific feedback ─► still fails ─► strip unverifiable claims
     ─► computed confidence + human-review routing ─► ServiceResponse (schema-validated JSON)
```

The output has two layers ([schema.py](src/grounded_rag/schema.py)). `GroundedAnswer` is what the LLM writes: status, an answer with inline `[chunk_id]` markers, citations with quotes, suggested codes with MEAT elements, `not_supported`, `missing_information`, and its self-rated confidence. `ServiceResponse` wraps that with fields **only code can write**: verification results, a computed confidence score with its signals, review priority and reasons, retrieval and tool provenance, token usage, cost, and `pipeline_path`, an ordered audit trail of every step taken. A reviewer can trust these fields because the model cannot author them.

**Mapping to RAAPID's neuro-symbolic approach.** The LLM is the neural layer that reads and drafts. `guards.py` plus the lookup tables act as a small symbolic layer that validates before anything reaches a reviewer. Codes live in a reference table, not in model weights, so a V28-style update is a data change, not a retrain. `not_supported` together with the `delete_unsupported` eval case covers the two-way (ADD *and* DELETE) integrity workflow.

## 2. Chunking

- **Structure first.** Documents are split on `##` sections (SOAP sections, policy clauses). Within a section, each paragraph is an atomic unit, so one numbered Assessment & Plan problem keeps its MEAT evidence together. "Assessment and Plan" is never merged with "Medications".
- **Size: max 220 tokens, 40-token overlap.** Clinical sections are short. This corpus yields 38 chunks (mean 64, max 142 tokens), so a whole A&P usually fits in one chunk, and top-6 retrieval costs about 1k context tokens. Overflowing sections fall back to sentence windows with about 2 sentences of overlap, so a fact that spans a boundary survives intact in at least one chunk.
- **Contextual header.** Title, section and patient are embedded with each chunk but are **not** part of the citable text, so quotes stay verbatim.
- **Documents beyond the context window** (for example, 1,000-page retrospective charts): split by encounter (date of service) and then by section; filter on metadata (patient, DOS, provider type) before any similarity search; and run map-reduce. A per-encounter extraction pass produces structured findings with citations, and a reduce pass reconciles them across encounters ("later note wins"). The whole chart is never stuffed into one prompt. OCR text carries a provenance flag, so fax and portal text cannot be the sole support for a code.

## 3. Grounding and guardrails

| Guardrail | Mechanism |
|---|---|
| No answer without evidence | Relevance gate (dense < 0.55, or borderline score with no lexical overlap) refuses before any LLM call. "Capital of France" costs $0. |
| No parametric facts | Prompt rule, plus every citation is checked as verbatim against a chunk retrieved *for this request*. If nothing verifiable survives, the answer is withheld. |
| No codes from memory | A code must appear in a successful `lookup_icd10` result in this request, otherwise it is removed. |
| No ruled-out or history-of codes | Prompt rule, **and** a deterministic check: if every sentence in the cited chunk that mentions the condition carries a rule-out, negation or history cue, the code is rejected. No false positives on 12 real model-suggested codes. |
| No cross-patient leakage | Hard filter at retrieval, plus a citation scope check (blocking review). |
| Prompt injection in source documents | Context is marked as data; instruction-like text in patient records is flagged for compliance; codes supported only by untrusted text are removed. |
| Failures are visible | Tool timeouts or errors, 429s (backoff with jitter, honouring Retry-After), 401/404 (fail closed), malformed or truncated JSON, and unknown fields (fail closed, then repair) all end in a valid response with a `human_review` reason, never a crash or a guess. |

**Confidence signal.** The score is `0.35·citation validity + 0.20·retrieval strength + 0.20·model self-report + 0.15·tool success + 0.10·evidence breadth`, capped at 0.3 for refusals and at 0.55 when verification failed. It is reported together with `missing_information` and `human_review.priority` (routine, elevated or blocking) and the reasons behind it.

**Human in the loop.** The system drafts; a person decides.
1. Every suggested code has `coder_attestation_required = true`. Per guideline §11, no AI-suggested code reaches a payer without a certified coder's attestation, because a wrong code is a false claim and leads to RADV recovery.
2. `elevated` and `blocking` responses (verifier removals, tool failures, low confidence, injection flags) go to second-level review.
3. Injection or "untrusted instruction" flags go to compliance, not to the coder (guideline §10).
4. Eligibility and submission decisions are recommendations. A person confirms enrollment and the deadlines before submitting.

**PHI if real data were used.** Use an LLM endpoint covered by a BAA with zero data retention (for example, Azure OpenAI inside the customer's tenant). The free Groq tier used here is for synthetic data only. Embeddings already run locally, so chart text never leaves the box for retrieval. Send only the retrieved minimum-necessary chunks. Traces already hash patient names and member IDs (`REDACT_TRACES=1`). In production, also encrypt at rest and in transit, use RBAC and SSO, keep immutable audit logs of who saw what, set retention limits, and run evals on de-identified data only. The loader refuses any document not marked synthetic.

## 4. Evaluation

The eval set has 11 cases, and each targets one failure mode: happy path, multi-document synthesis, MEAT, a missing fact, ruled-out CHF, history-of cancer, cross-patient AFib, the injection fax, a parametric-knowledge temptation, eligibility plus policy, and DELETE validation. All checks are deterministic (status, cited documents, required and forbidden codes, answer terms, tools called, citation validity). There are 16 offline tests using a scripted fake LLM that drive every failure path without an API key.

Run 1 (10 cases): **v1 9/10, v2 10/10**. v2 also produced 44% fewer tokens, needed 1 grounding repair instead of 4, and was schema-valid on the first try in 10/10 cases versus 8/10. v1 answered "K35.80" for appendicitis from memory. Reading v2's outputs exposed two issues that the checks then encoded; v3 fixes both in a spot check. The full v3 run is pending the free-tier daily token cap. Details are in [PROMPTS.md](PROMPTS.md) and [evals/results/latest.md](evals/results/latest.md).

## 5. Cost, latency and scale

Measured on `gpt-oss-120b`: about 4.5k tokens and **about $0.001 per query**, 1–2 LLM calls, and **1.0–2.6 s** end to end when uncontended. (Eval-run latencies of 27–68 s are free-tier 429 backoff.) 1,000 queries a day costs about $1 a day. For thousands of documents a day: ingestion is offline and incremental (content-hash embedding cache, CPU bge-small); the vector store moves to pgvector or Azure AI Search with metadata filters; LLM calls run in parallel behind a token-bucket rate limiter; retrospective work goes through a batch API (about 50% cheaper); the static prompt prefix is cached; and easy cases can be routed to a smaller model. Coder time, not tokens, is the real cost driver. See TASK2 §3 for a worked estimate.

## 6. Known limitations

- The corpus and code table are tiny (7 docs, 22 codes), and the eval set was written by us, so it can be overfit. It needs a coder-labelled gold set.
- Patient scope uses name and ID string matching, which breaks on nicknames, typos and shared surnames. Production needs an MPI or member ID from the calling system.
- Injection detection is a regex list, and the symbolic rule is lexical (sentence-level negation scope, no abbreviation handling). Both are floors, not ceilings.
- Confidence weights are hand-set and not calibrated against reviewer outcomes. Quote matching tolerates small deviations (0.92 ratio).
- Only one model has been evaluated, and evals are single runs at temperature 0. There is no variance estimate yet.

## 7. Productionizing inside RAAPID

1. **Shadow mode first.** Coders see suggestions next to their own work, and nothing is submitted. Track accept, edit and reject rates per code family and per trap category.
2. **Replace the mocks.** Connect the real ICD-10-CM and V28 tables (versioned) and the eligibility API. DocumentAI OCR output comes in as untrusted-provenance text.
3. **Gate releases.** CI runs the offline tests and the eval set. A prompt, model or table change ships only if it does not regress any trap category. Prompt version is a config flag, so rollback is a flag flip.
4. **Observability.** Track refusal rate, verifier-removal rate, repair rate, 429s, p95 latency and cost per chart, with alerts on drift.
5. **Grow the symbolic layer.** Port more coding guidelines (CKD staging from provider-stated stage only, BMI requiring a weight diagnosis, the hierarchy rule for ESRD over CKD) from prompt rules into deterministic checks, which is where RAAPID's knowledge graph would plug in.
