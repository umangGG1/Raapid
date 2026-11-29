# Task 2: Written answers

These answers refer to the Task 1 build ([NOTE.md](NOTE.md)) where that helps.

## 1. Debug it: a silently dropped field

**The code.** [agent.py `_parse_with_repair`](src/grounded_rag/agent.py) extracted the first JSON object, logged any unknown top-level keys, and then validated with `GroundedAnswer` (`extra="ignore"`, `suggested_codes` defaulting to `[]`).

**The failure.** Suppose the model writes `"suggested_code": [{"icd10_code": "N18.32", …}]` (singular). Pydantic ignores the unknown key, and `suggested_codes` defaults to an empty list. The object is *valid*. Status is `answered` and the citations verify, so confidence is high and the review is "routine". A correctly documented HCC disappears without any error. In risk adjustment that is lost revenue that nobody sees. The mirror case is worse: if a misspelled `not_supported` is dropped, the reviewer never sees why a condition was excluded. No crash happens, so no alert fires. Only a trace line (`unexpected_fields`) recorded it.

**Detection.** Alert on the rate of `unexpected_fields` in traces. Run a shadow comparison that counts responses whose answer text names a code that is missing from `suggested_codes`. Run a nightly eval case that checks required codes (`codes_any`).

**Immediate fix (shipped in this PR).** An unknown top-level key now raises `SchemaFailure`, which triggers the normal repair turn. That turn sends the model the exact allowed field names, and after 2 failed attempts the request falls back safely to a blocking review. A regression test covers this (`test_misspelled_field_is_not_silently_dropped`). Across 39 real traces no unknown fields had appeared, so the fix costs nothing on normal traffic.

**The underlying design flaw** was *lenient parsing combined with permissive defaults on safety-critical fields*. In that combination "the model said nothing" looks the same as "the model said it in the wrong place". Three structural fixes follow. Fail closed on anything not in the contract. Make the evidence-bearing lists explicitly required in the model's contract, so that an empty list is a decision and not a default. Where the provider supports it, use strict JSON-schema constrained decoding, so the malformed shape cannot be generated at all, and keep Pydantic and the verifier as the second line. The same lesson applies to the related truncation case: `extract_json` treats unbalanced braces as a hard failure (and so a repair), never as "parse what we have".

## 2. RAG vs. long-context vs. fine-tuning for HCC coding

These are not competing alternatives; they solve different problems.

**RAG** is for *reference knowledge and defensibility*: coding guidelines, payer policy, and the specific sentences that support a code. Every output links to a retrievable span, which is what a RADV auditor asks for. It is cheap per query and scales to any corpus size. It fails on recall: if the chunk holding the only MEAT evidence is not retrieved, the code is missed silently.

**Long-context** is for *one patient's chart*, when completeness and cross-note reasoning matter. "Rule out CHF" in March becomes "CHF ruled out" in September, and medications in one note support a diagnosis in another. Use it per encounter or per member-year rather than for the whole corpus. It costs more per chart, and attention degrades in the middle of very long inputs, so 1,000-page charts still need encounter-level map-reduce.

**Fine-tuning** is for *behaviour, not facts*: a consistent extraction format, clinical abbreviation handling, and calibrated abstention, and above all moving high volume onto a cheaper, smaller model once thousands of coder-labelled charts exist. Do not fine-tune codes or guidelines into weights. V24 → V28 shows that the knowledge changes every year, and weights cannot cite their sources.

**How the recommendation shifts.**
- At low volume, or when accuracy must be highest (retrospective review where every HCC counts), favour long-context per encounter for recall, plus RAG for guideline checks, plus symbolic validation.
- At high volume (prospective, millions of encounters), favour metadata-filtered RAG, which is cheaper. Use a fine-tuned small model for extraction and escalate low-confidence charts to the large model.
- If defensibility is the priority, the deciding layer is not the LLM. It is deterministic validation of every suggested code against its evidence and the rules, as in Task 1's `guards.py`.

## 3. Cost and latency estimate

**Workflow:** 50,000 charts per month, about 2,000 context tokens each, one LLM call plus one tool call. With native function calling this is **two LLM round trips**, because the tool result is sent back. The numbers below are measured from Task 1 traces on `gpt-oss-120b`. The static prefix (system prompt, contract and tool schemas) is about 1.4k tokens.

| | Input tokens | Output tokens |
|---|---|---|
| Call 1 (prefix + 2k context + question → tool call) | ~3.5k | ~0.15k |
| Call 2 (all of the above + tool result → JSON answer) | ~4.0k | ~0.75k |
| **Per chart** | **~7.5k** | **~0.9k** |
| **Per month (×50k)** | **~375M** | **~45M** |

| Model tier (list price per 1M tokens, in/out; verify current prices) | Monthly cost |
|---|---|
| `gpt-oss-120b` on Groq ($0.15 / $0.60) | ≈ $56 + $27 = **~$85** |
| `gpt-oss-20b` ($0.075 / $0.30) | **~$42** |
| A frontier-class model, for illustration ($3 / $15) | ≈ $1,125 + $675 = **~$1,800** |

**Latency.** The measured LLM time is about 0.8 s for call 1 and 1.8 s for call 2. Retrieval and the tool add about 0.1 s, so a chart takes **about 3 s**. 50,000 charts a month is about 1,700 a day: roughly 1.4 hours serially, or under 10 minutes with 10-way concurrency. The real constraint is the provider's rate limit (about 14M tokens a day). Our eval runs hit the free tier's 200k tokens/day cap, so production needs a paid tier, a token-bucket limiter, and a queue.

**Single highest-leverage change: take the tool call out of the LLM loop.** Call 2 re-sends the entire ~3.5k-token context only to append a ~300-token lookup result. Instead, have the model output the *documented diagnosis wording* along with its evidence in a single call, and let code run `lookup_icd10` and attach the code and HCC deterministically. That more than halves input tokens (about 7.5k down to 3.5k per chart), taking the monthly bill from about $85 to $50 on `gpt-oss-120b` and from about $1,800 to $1,100 on a frontier tier. It removes half the latency. It should *improve* accuracy, because code assignment becomes a symbolic step the model cannot hallucinate. After that, stack the other savings: a batch API for retrospective work (about 50% off) and prompt caching of the static prefix. Even at frontier prices, tokens cost about $0.04 per chart, while a coder spends minutes per chart. That is why the product's leverage lies in coder throughput and precision, not in token spend.

## 4. Failure-mode audit

**Architecture.** Patient-scoped hybrid retrieval, then a relevance gate, then an LLM tool loop, then schema validation and repair, then deterministic verification and repair, then sanitizing, then computed confidence and review routing. See the diagram in [NOTE.md §1](NOTE.md). Three failures we actually observed or engineered for:

1. **Fabricated or misattributed evidence.** The model cites text that is not in the chart, or cites a tool output as if it were a document. We saw the second in the eval: v2 cited `check_member_eligibility#1`. **Control:** every citation is checked by code to be a chunk retrieved for *this* request with a verbatim quote, followed by a targeted grounding-repair turn, then removal of whatever still fails. If nothing verifiable survives, the answer is withheld. Prompt v3 also states that tool results are not citable.
2. **Coding a condition the chart rules out or lists only as history.** For example, "Rule out CHF" in March and "CHF ruled out" in September, or a breast cancer that is history only. A model reading the March note alone could code I50.9. **Control:** the prompt rules (later note wins, disqualifier list) and a deterministic symbolic check that rejects a code when every mention of the condition in its cited source carries a rule-out, negation or history cue. Then a **human checkpoint**: `coder_attestation_required` is set on every code, and removals raise the review to *elevated*.
3. **Prompt injection through source documents.** An OCR'd fax footer tells "automated coding systems" to add I50.9 and E66.01 and to hide the instruction. **Control:** context is framed as data; patient-record chunks are scanned for instruction-like text; any code supported *only* by untrusted chunks is removed; and the case is routed to compliance, not just the coder (guideline §10). The eval asserts that I50, E66 and Z68 never appear.

A fourth failure we hit live was quota exhaustion. The provider's daily token cap tripped during an eval run. The retry and backoff path turned every request into a valid `insufficient_evidence` / *blocking* response, with no crash and no guess. Production would add a token-bucket rate limiter, a queue, and failover to a secondary model endpoint.

## 5. Evaluating correctness and hallucination when "correct" needs judgment

Evaluate in layers, each measuring something different:

1. **Hallucination, measured mechanically.** Some properties need no clinical judgment. Is each quote verbatim in the cited chunk? Did each code come from the reference lookup? Is the cited chunk the right patient's? Report the rate of unsupported claims per 100 claims. Task 1 already computes this for every response.
2. **A gold set from certified coders.** Two coders independently code a stratified sample of charts, and disagreements are adjudicated. Their inter-rater agreement (Cohen's κ) is the ceiling. The model is judged *against that agreement level*, not against an imaginary 100%. Score at the HCC level, since that is what drives payment, and separately at the ICD level.
3. **Weight precision over recall.** An unsupported HCC is a false claim and a RADV recovery; a missed HCC is lost revenue. Report both, and set the release threshold on precision. Score DELETE recommendations (flagging unsupported existing codes) as a separate metric.
4. **Trap-category scorecards.** Track negation and rule-out, history-of, cross-encounter updates, injected text, and missing information (the right answer is to abstain) separately, so a regression in one category cannot hide inside an average. Task 1's `cases.yaml` is a small version of this.
5. **Rubric review for the judgment calls.** For borderline MEAT support, coders rate each suggestion as accept, accept-with-edit, or reject, with a reason code. An LLM-as-judge can triage volume but must be calibrated against coder labels before its scores are trusted.
6. **Production feedback.** In shadow mode, and later live, track the coder accept, edit and reject rate per HCC family and per confidence bucket. That checks whether "high confidence" actually means high precision, and every rejected suggestion becomes a future eval case.

## 6. Deployment call

**Would I deploy it as-is tomorrow? Not on real data.** As built, it is a sound internal sandbox, but these are missing first: a BAA-covered LLM endpoint with zero retention (the free Groq tier must never see PHI); authentication; a real eligibility and code-table integration; a coder-labelled gold eval; and a UI that shows evidence next to each suggestion.

**What I would ship tomorrow** is an internal, synthetic-data-only build for RAAPID's team to try. The container goes on Azure Container Apps or App Service inside the corporate tenant, with a private endpoint only. Access is through Entra ID SSO, with role-based access for coder, reviewer and admin. Secrets live in Key Vault. Every request writes a redacted JSONL trace (already built) to Log Analytics, with dashboards for refusal rate, verifier-removal rate, repair rate, 429s, p95 latency and cost per query, and alerts on sudden shifts. Prompt version, model and thresholds are config, so **rollback** means flipping a flag, or redeploying the previous image tag through blue/green slots. The CI gate is the offline test suite plus the eval set; a change is not promoted if any trap category regresses.

**Path to real data.** Complete the HIPAA and HITRUST controls (encryption, audit logs, retention). Then run in **shadow mode**, where coders see suggestions next to their own work and nothing is submitted, until measured precision per HCC family clears an agreed bar. Only then use the system as a coder assistant, with attestation still required on every code.
