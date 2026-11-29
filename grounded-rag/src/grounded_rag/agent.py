"""The grounded RAG agent.

Pipeline (each step is recorded in `pipeline_path` for audit):

  query
    -> resolve patient scope -> hybrid retrieval (scoped) -> relevance gate
         |-- gate fails -> refuse WITHOUT calling the LLM (cheap, cannot hallucinate)
    -> tool loop (native function calling, <= max_tool_rounds)
    -> parse + Pydantic validate
         |-- fails -> schema repair turn(s) with the exact validation errors (JSON mode)
         |-- still fails -> safe fallback response (status=insufficient_evidence, review=blocking)
    -> deterministic verification (citations, quotes, patient scope, code provenance, injection)
         |-- fails -> grounding repair turn with specific feedback (tools re-enabled)
         |-- still fails -> sanitize (strip unverifiable claims) + escalate review
    -> computed confidence + human-review routing -> ServiceResponse (schema-validated)
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import groq
from pydantic import ValidationError

from .chunker import chunk_corpus
from .config import Settings, estimate_cost, settings as default_settings
from .corpus import load_corpus
from .embeddings import make_embedder
from .guards import VerificationReport, sanitize, verify
from .llm import LLMClient, LLMUnavailable
from .retriever import HybridRetriever, RetrievalResult
from .schema import (Confidence, GroundedAnswer, HumanReview, RetrievedRef, ServiceResponse,
                     ToolCallRef, Usage, Verification, output_contract)
from .tools import TOOL_SCHEMAS, MockEligibilityService, MockICD10Service, ToolCallRecord, ToolExecutor
from .tracing import Tracer

ANSWER_FIELDS = set(GroundedAnswer.model_fields)


class SchemaFailure(Exception):
    pass


def extract_json(content: str) -> dict:
    """Pull the first top-level JSON object out of a model reply (tolerates code fences / prose)."""
    if content is None:
        raise SchemaFailure("empty response")
    s = content.strip()
    start = s.find("{")
    if start < 0:
        raise SchemaFailure("no JSON object found in response")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(s[start:i + 1])
                except json.JSONDecodeError as e:
                    raise SchemaFailure(f"invalid JSON: {e}") from e
                if not isinstance(obj, dict):
                    raise SchemaFailure("top-level JSON value is not an object")
                return obj
    raise SchemaFailure("truncated JSON: unbalanced braces (response cut off?)")


class GroundedRAGService:
    def __init__(self, s: Settings | None = None, llm_factory=None):
        self.s = s or default_settings
        docs = load_corpus(self.s.corpus_dir)
        self.chunks = chunk_corpus(docs, self.s.chunk_max_tokens, self.s.chunk_overlap_tokens)
        self.embedder = make_embedder(self.s.embedder, self.s.embed_model, self.s.cache_dir)
        self.retriever = HybridRetriever(self.chunks, self.embedder, self.s)
        self.icd = MockICD10Service(self.s.data_dir / "icd10_mock.json")
        self.elig = MockEligibilityService(self.s.data_dir / "eligibility_mock.json")
        # condition wording per code, for the symbolic ruled-out/negation check in guards.verify
        self.code_terms = {c["code"]: [c["description"], *c["synonyms"]] for c in self.icd.codes}
        self.llm_factory = llm_factory or self._default_llm
        identifiers = [d.patient_name for d in docs] + [d.member_id for d in docs]
        identifiers += [n.split()[-1] for n in (d.patient_name for d in docs) if n]
        self.tracer = Tracer(self.s.trace_file, identifiers, self.s.redact_traces)

    def _default_llm(self, faults: set[str], model: str | None = None) -> LLMClient:
        return LLMClient(model=model or self.s.model, temperature=self.s.temperature,
                         max_completion_tokens=self.s.max_completion_tokens,
                         timeout_s=self.s.llm_timeout_s, max_retries=self.s.llm_max_retries, faults=faults)

    def system_prompt(self, version: str) -> str:
        tpl = (self.s.prompts_dir / f"system_{version}.md").read_text()
        return tpl.replace("{output_contract}", output_contract())

    # ------------------------------------------------------------------ public API
    def query(self, query: str, patient_id: str | None = None, prompt_version: str | None = None,
              faults: set[str] | None = None, model: str | None = None) -> ServiceResponse:
        t0 = time.perf_counter()
        rid = uuid.uuid4().hex[:12]
        version = prompt_version or self.s.prompt_version
        faults = set(self.s.faults if faults is None else faults)
        path: list[str] = []
        tool_records: list[ToolCallRecord] = []
        llm: LLMClient | None = None
        schema_repairs = grounding_repairs = 0
        removed_codes: list[str] = []
        unexpected_fields: list[str] = []
        fallback_reason: str | None = None
        rep = VerificationReport()

        ret = self.retriever.search(query, patient_id)
        path.append(f"retrieve: {len(ret.chunks)} chunks, scope={ret.scope_patient_ids}, top_dense={ret.top_dense:.3f}")

        if ret.gated or not ret.chunks:
            path.append("refuse: relevance gate (no LLM call)")
            answer = GroundedAnswer(
                status="insufficient_evidence",
                answer="The indexed documents contain nothing relevant to this question, so no answer is given.",
                missing_information=["No document in the corpus is relevant to the question "
                                     f"(top similarity {ret.top_dense:.2f} below threshold)."],
                model_confidence="low",
            )
        else:
            llm = self.llm_factory(faults, model) if model else self.llm_factory(faults)
            tools = ToolExecutor(self.icd, self.elig, self.s.tool_timeout_s, faults)
            messages = [
                {"role": "system", "content": self.system_prompt(version)},
                {"role": "user", "content": self._user_message(query, ret)},
            ]
            try:
                content = self._agent_loop(llm, messages, tools, tool_records, path)
                answer, n, unexpected_fields = self._parse_with_repair(llm, messages, content, path, faults)
                schema_repairs += n
                if "bad_citation" in faults and answer.citations:
                    answer.citations[0].quote = "Patient requires dialysis three times weekly."
                    path.append("fault: corrupted first citation quote")
                rep = verify(answer, ret.chunks, tool_records, ret.scope_patient_ids, self.code_terms)
                path.append(f"verify: {'ok' if rep.ok else 'FAILED'}")
                while not rep.ok and grounding_repairs < self.s.max_grounding_repairs:
                    grounding_repairs += 1
                    path.append(f"grounding repair #{grounding_repairs}")
                    messages.append({"role": "user", "content": (
                        "Automated verification of your answer FAILED:\n" + rep.feedback() +
                        "\nFix these problems. Use only verbatim quotes from the cited chunk, only codes "
                        "returned by lookup_icd10, and only the in-scope patient. "
                        "Return the full corrected JSON object.")})
                    content = self._agent_loop(llm, messages, tools, tool_records, path)
                    answer, n, unexpected_fields = self._parse_with_repair(llm, messages, content, path, set())
                    schema_repairs += n
                    rep = verify(answer, ret.chunks, tool_records, ret.scope_patient_ids, self.code_terms)
                    path.append(f"verify: {'ok' if rep.ok else 'FAILED'}")
                if not rep.ok:
                    removed_codes = sanitize(answer, rep, ret.chunks)
                    path.append(f"sanitize: removed codes={removed_codes}, kept {len(answer.citations)} citations")
                    if answer.status != "insufficient_evidence" and not answer.citations:
                        # Nothing verifiable survived: withhold the unverified prose entirely.
                        path.append("withhold: no verifiable evidence left; downgraded to insufficient_evidence")
                        answer = GroundedAnswer(
                            status="insufficient_evidence",
                            answer="Answer withheld: none of the evidence cited by the model could be verified "
                                   "against the retrieved documents.",
                            not_supported=answer.not_supported,
                            missing_information=["verifiable supporting evidence"] + answer.missing_information,
                            model_confidence="low",
                        )
            except SchemaFailure as e:
                fallback_reason = f"model output failed schema validation after {self.s.max_repair_attempts} repairs: {e}"
            except LLMUnavailable as e:
                fallback_reason = f"LLM unavailable: {e}"
            if fallback_reason:
                path.append(f"fallback: {fallback_reason}")
                answer = GroundedAnswer(
                    status="insufficient_evidence",
                    answer="The system could not produce a verified answer. Route to manual review.",
                    missing_information=[fallback_reason],
                    model_confidence="low",
                )

        response = self._build_response(rid, query, version, ret, answer, rep, tool_records, llm,
                                        schema_repairs, grounding_repairs, removed_codes, fallback_reason,
                                        path, t0)
        self.tracer.write({"request_id": rid, "query": query, "prompt_version": version,
                           "faults": sorted(faults), "unexpected_fields": unexpected_fields,
                           "llm_calls": [c.__dict__ for c in (llm.calls if llm else [])],
                           "llm_retries": llm.retry_log if llm else [],
                           "response": response.model_dump()})
        return response

    # ------------------------------------------------------------------ steps
    def _user_message(self, query: str, ret: RetrievalResult) -> str:
        if ret.scope_patient_ids:
            scope = ", ".join(f"{pid} ({self.retriever.patients[pid]['name']})" for pid in ret.scope_patient_ids)
        else:
            scope = "none detected (question may be about policy; do not mix patients)"
        parts = []
        for rc in ret.chunks:
            c = rc.chunk
            who = f'patient="{c.patient_id} {c.patient_name}" member_id="{c.member_id}"' if c.patient_id else 'patient="none (reference document)"'
            parts.append(f'<chunk id="{c.chunk_id}" doc_type="{c.doc_type}" {who} '
                         f'date_of_service="{c.date_of_service}" section="{c.section}">\n{c.text}\n</chunk>')
        return (f"<patient_scope>{scope}</patient_scope>\n<context>\n" + "\n".join(parts) +
                f"\n</context>\n<question>{query}</question>")

    def _agent_loop(self, llm: LLMClient, messages: list[dict], tools: ToolExecutor,
                    records: list[ToolCallRecord], path: list[str]) -> str:
        """Native tool-calling loop. Returns the model's final (non-tool) content."""
        for rnd in range(self.s.max_tool_rounds + 1):
            allow_tools = rnd < self.s.max_tool_rounds
            if not allow_tools:
                messages.append({"role": "user", "content": "Tool budget exhausted. Give your final JSON answer now."})
                path.append("tool budget exhausted")
            try:
                resp = llm.chat(messages, purpose="agent", tools=TOOL_SCHEMAS if allow_tools else None)
            except groq.BadRequestError as e:
                # Groq returns 400 tool_use_failed when the model emits a malformed tool call.
                body = getattr(e, "body", None) or {}
                err = body.get("error", body) if isinstance(body, dict) else {}
                if isinstance(err, dict) and err.get("code") == "tool_use_failed":
                    path.append("tool_use_failed: model emitted malformed tool call; asking it to retry")
                    messages.append({"role": "user", "content": (
                        "Your last tool call was malformed and could not be executed. Use the function-calling "
                        "interface with valid JSON arguments, or give the final JSON answer.")})
                    continue
                raise
            msg = resp.choices[0].message
            if msg.tool_calls:
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [{"id": tc.id, "type": "function",
                                                 "function": {"name": tc.function.name,
                                                              "arguments": tc.function.arguments}}
                                                for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    rec = tools.execute(tc.id, tc.function.name, tc.function.arguments)
                    records.append(rec)
                    path.append(f"tool {rec.name}({json.dumps(rec.arguments)}) -> {rec.status} [{rec.latency_ms}ms]")
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": rec.to_model_payload()})
                continue
            content = msg.content or ""
            messages.append({"role": "assistant", "content": content})
            return content
        raise SchemaFailure("agent loop ended without a final answer")

    def _parse_with_repair(self, llm: LLMClient, messages: list[dict], content: str, path: list[str],
                           faults: set[str]) -> tuple[GroundedAnswer, int, list[str]]:
        repairs = 0
        if "malformed_json" in faults:
            content = content[: max(1, len(content) // 2)]
            messages[-1] = {"role": "assistant", "content": content}
            path.append("fault: truncated model JSON")
        while True:
            try:
                obj = extract_json(content)
                unexpected = sorted(set(obj) - ANSWER_FIELDS)
                if unexpected:
                    # Fail closed: an unknown top-level key is usually a misspelled known one
                    # ("suggested_code"), and ignoring it would silently empty a defaulted list.
                    raise SchemaFailure(f"unexpected top-level fields {unexpected}; allowed fields are "
                                        f"{sorted(ANSWER_FIELDS)}")
                ans = GroundedAnswer.model_validate(obj)
                path.append("parse: ok" + (f" after {repairs} repair(s)" if repairs else ""))
                return ans, repairs, unexpected
            except (SchemaFailure, ValidationError) as e:
                err = _format_error(e)
                if repairs >= self.s.max_repair_attempts:
                    raise SchemaFailure(err) from e
                repairs += 1
                path.append(f"schema repair #{repairs}: {err[:160]}")
                messages.append({"role": "user", "content": (
                    f"Your previous reply could not be accepted:\n{err}\n"
                    "Return ONLY the complete, corrected JSON object that follows the contract. No prose.")})
                resp = llm.chat(messages, purpose="schema_repair", json_mode=True)
                content = resp.choices[0].message.content or ""
                messages.append({"role": "assistant", "content": content})

    # ------------------------------------------------------------------ scoring & assembly
    def _confidence(self, answer: GroundedAnswer, ret: RetrievalResult, rep: VerificationReport,
                    tools: list[ToolCallRecord], fallback: bool) -> Confidence:
        floor = self.retriever.min_dense
        retrieval = max(0.0, min(1.0, (ret.top_dense - floor) / max(1e-6, 0.80 - floor)))
        checks = rep.citation_checks
        cit_valid = (sum(c.valid for c in checks) / len(checks)) if checks else 0.0
        n_valid_docs = len({c.chunk_id.split("#")[0] for c in checks if c.valid})
        breadth = min(1.0, n_valid_docs / 2)
        tool_ok = 1.0 if all(t.status == "ok" for t in tools) else 0.3
        model = {"high": 1.0, "medium": 0.6, "low": 0.3}[answer.model_confidence]
        signals = {"retrieval_strength": round(retrieval, 3), "citation_validity": round(cit_valid, 3),
                   "evidence_breadth": round(breadth, 3), "tool_success": tool_ok, "model_self_report": model}
        score = 0.20 * retrieval + 0.35 * cit_valid + 0.10 * breadth + 0.15 * tool_ok + 0.20 * model
        if answer.status == "insufficient_evidence" or fallback:
            score = min(score, 0.3)
        if not rep.ok:
            score = min(score, 0.55)
        level = "high" if score >= 0.80 else "medium" if score >= 0.60 else "low"
        return Confidence(level=level, score=round(score, 3), model_reported=answer.model_confidence, signals=signals)

    def _review(self, answer: GroundedAnswer, conf: Confidence, rep: VerificationReport,
                tools: list[ToolCallRecord], removed: list[str], fallback: str | None,
                ret: RetrievalResult) -> HumanReview:
        blocking, elevated = [], []
        if fallback:
            blocking.append(f"no verified answer produced: {fallback}")
        if rep.out_of_scope:
            blocking.append(f"citations to another patient's chart were removed: {rep.out_of_scope}")
        if rep.untrusted_chunks:
            elevated.append(f"untrusted instruction-like text in source {rep.untrusted_chunks}; "
                            "escalate to compliance (guideline section 10)")
        if rep.codes_contradicted:
            elevated.append("symbolic check: source documents these only as ruled out / uncertain / "
                            f"negated / history-of: {sorted(rep.codes_contradicted)}")
        if removed:
            elevated.append(f"verifier removed unsupported codes: {removed}")
        if rep.invalid_citations:
            elevated.append(f"{len(rep.invalid_citations)} citation(s) failed verification and were removed")
        if any(t.status != "ok" for t in tools):
            elevated.append("tool call failed: " + ", ".join(f"{t.name}={t.status}" for t in tools if t.status != "ok"))
        if conf.level == "low" and answer.status != "insufficient_evidence":
            elevated.append("low computed confidence")
        if answer.status == "partially_answered":
            elevated.append("partial answer: " + "; ".join(answer.missing_information))
        for sc in answer.suggested_codes:
            if not sc.meat_evidence:
                elevated.append(f"{sc.icd10_code} has no MEAT evidence listed")
        if answer.suggested_codes and answer.citations and answer.status == "answered" and not ret.scope_patient_ids:
            elevated.append("codes suggested without a resolved patient scope")
        reasons = blocking + elevated
        if answer.status == "insufficient_evidence" and not reasons:
            reasons = ["insufficient evidence in retrieved documents: " + "; ".join(answer.missing_information)]
        priority = "blocking" if blocking else "elevated" if elevated else "routine"
        return HumanReview(priority=priority, reasons=reasons or ["standard coder review"],
                           coder_attestation_required=bool(answer.suggested_codes))

    def _build_response(self, rid, query, version, ret, answer, rep, tools, llm, schema_repairs,
                        grounding_repairs, removed, fallback, path, t0) -> ServiceResponse:
        conf = self._confidence(answer, ret, rep, tools, bool(fallback))
        review = self._review(answer, conf, rep, tools, removed, fallback, ret)
        model = llm.model if llm else self.s.model
        pt, ct = (llm.prompt_tokens, llm.completion_tokens) if llm else (0, 0)
        checks = rep.citation_checks
        return ServiceResponse(
            request_id=rid, query=query, prompt_version=version, patient_scope=ret.scope_patient_ids,
            result=answer,
            verification=Verification(
                citations_checked=len(checks), citations_valid=sum(c.valid for c in checks),
                citation_issues=[c for c in checks if not c.valid],
                inline_markers_unknown=rep.inline_unknown, codes_ungrounded=rep.codes_ungrounded,
                codes_contradicted=sorted(rep.codes_contradicted),
                codes_removed=removed, out_of_scope_citations=rep.out_of_scope,
                untrusted_content_chunks=rep.untrusted_chunks, grounding_repairs=grounding_repairs),
            confidence=conf, human_review=review,
            retrieval=[RetrievedRef(chunk_id=rc.chunk.chunk_id, doc_id=rc.chunk.doc_id, section=rc.chunk.section,
                                    patient_id=rc.chunk.patient_id, date_of_service=rc.chunk.date_of_service,
                                    dense=round(rc.dense, 3), bm25=round(rc.bm25, 2)) for rc in ret.chunks],
            tool_calls=[ToolCallRef(name=t.name, arguments=t.arguments, status=t.status, latency_ms=t.latency_ms,
                                    attempts=t.attempts, error=t.error) for t in tools],
            usage=Usage(model=model, llm_calls=len(llm.calls) if llm else 0, prompt_tokens=pt,
                        completion_tokens=ct, schema_repairs=schema_repairs,
                        est_cost_usd=estimate_cost(model, pt, ct) if llm else 0.0,
                        latency_ms=int((time.perf_counter() - t0) * 1000)),
            pipeline_path=path,
        )


def _format_error(e: Exception) -> str:
    if isinstance(e, ValidationError):
        return "; ".join(f"{'.'.join(map(str, err['loc'])) or '<root>'}: {err['msg']}" for err in e.errors()[:8])
    return str(e)
