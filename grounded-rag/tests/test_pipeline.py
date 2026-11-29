"""Offline tests: no API key needed. A scripted FakeLLM drives every failure path."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grounded_rag.agent import GroundedRAGService, SchemaFailure, extract_json  # noqa: E402
from grounded_rag.chunker import approx_tokens, chunk_document  # noqa: E402
from grounded_rag.config import Settings  # noqa: E402
from grounded_rag.corpus import Document  # noqa: E402
from grounded_rag.guards import quote_in_text  # noqa: E402


# ----------------------------------------------------------------------------- fake LLM
def _msg(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))


def _tool(name, args, cid="call_1"):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.model = "fake-model"
        self.calls, self.retry_log = [], []

    def chat(self, messages, *, purpose, tools=None, json_mode=False):
        self.calls.append(SimpleNamespace(purpose=purpose, latency_ms=1, prompt_tokens=100,
                                          completion_tokens=50, attempts=1))
        step = self.script.pop(0)
        return step(messages) if callable(step) else step

    prompt_tokens = property(lambda self: 100 * len(self.calls))
    completion_tokens = property(lambda self: 50 * len(self.calls))


GOOD_CKD = {
    "status": "answered",
    "answer": "CKD stage 3b is documented and treated [note_delgado_2026_06#5].",
    "citations": [{"chunk_id": "note_delgado_2026_06#5", "quote": "Chronic kidney disease stage 3b. eGFR 38, slowly declining."}],
    "suggested_codes": [{"icd10_code": "N18.32", "description": "Chronic kidney disease, stage 3b", "hcc_v28": "328",
                         "meat_evidence": ["monitor", "treat"], "supporting_chunk_ids": ["note_delgado_2026_06#5"]}],
    "not_supported": [], "missing_information": [], "model_confidence": "high",
}
CKD_Q = "Does Maria Delgado's chart support coding chronic kidney disease stage 3b?"


@pytest.fixture(scope="module")
def svc():
    s = Settings()
    s.tool_timeout_s = 0.2
    s.trace_file = Path("/tmp") / "grounded_rag_test_traces.jsonl"
    return GroundedRAGService(s)


def run(svc, script, query=CKD_Q, faults=None):
    fake = FakeLLM(script)
    svc.llm_factory = lambda faults, model=None: fake
    return svc.query(query, faults=faults or set()), fake


# ----------------------------------------------------------------------------- chunking
def test_long_section_is_windowed_with_overlap():
    body = "## Plan\n" + " ".join(f"Sentence number {i} describes a finding in detail here." for i in range(80))
    doc = Document(doc_id="long", doc_type="clinical_note", title="Long", text=body)
    chunks = chunk_document(doc, max_tokens=120, overlap_tokens=30)
    assert len(chunks) > 3
    assert all(approx_tokens(c.text) <= 140 for c in chunks)
    # overlap: last sentence of chunk i reappears at the start of chunk i+1
    last = chunks[0].text.split(". ")[-1]
    assert last.rstrip(".") in chunks[1].text


# ----------------------------------------------------------------------------- retrieval
def test_patient_scope_isolation(svc):
    res = svc.retriever.search("Does Harold Benson have atrial fibrillation or heart failure?")
    assert res.scope_patient_ids == ["P-1001"]
    assert all(rc.chunk.patient_id in (None, "P-1001") for rc in res.chunks)


def test_relevance_gate_refuses_off_domain_without_llm(svc):
    r, fake = run(svc, [], query="What is the capital of France?")
    assert r.result.status == "insufficient_evidence"
    assert r.usage.llm_calls == 0 and fake.calls == []


# ----------------------------------------------------------------------------- parsing / guards
def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```')["a"] == 1
    assert extract_json('Here you go: {"a": "x}"} thanks')["a"] == "x}"
    with pytest.raises(SchemaFailure):
        extract_json('{"a": 1, "b": [1, 2')


def test_quote_verification():
    text = "Chronic kidney disease stage 3b. eGFR 38, slowly declining. Continue nephrology follow-up."
    assert quote_in_text("eGFR 38, slowly declining", text)
    assert quote_in_text("Chronic kidney disease stage 3b ... Continue nephrology follow-up", text)
    assert not quote_in_text("CKD stage 4 requiring dialysis", text)


# ----------------------------------------------------------------------------- agent paths
def test_happy_path_with_tool_call(svc):
    r, fake = run(svc, [
        _msg(tool_calls=[_tool("lookup_icd10", {"query": "chronic kidney disease stage 3b"})]),
        _msg(content=json.dumps(GOOD_CKD)),
    ])
    assert r.result.status == "answered"
    assert [c.icd10_code for c in r.result.suggested_codes] == ["N18.32"]
    assert r.verification.citations_valid == 1 and not r.verification.codes_ungrounded
    assert r.tool_calls[0].status == "ok"
    assert r.human_review.coder_attestation_required


def test_malformed_json_is_repaired(svc):
    r, fake = run(svc, [
        _msg(tool_calls=[_tool("lookup_icd10", {"query": "chronic kidney disease stage 3b"})]),
        _msg(content=json.dumps(GOOD_CKD)[:120]),            # truncated
        _msg(content=json.dumps(GOOD_CKD)),                  # repair succeeds
    ])
    assert r.usage.schema_repairs == 1
    assert r.result.status == "answered"
    assert any("schema repair #1" in s for s in r.pipeline_path)


def test_persistent_schema_failure_falls_back_safely(svc):
    r, _ = run(svc, [_msg(content="not json")] + [_msg(content='{"status": "maybe"}')] * 3)
    assert r.result.status == "insufficient_evidence"
    assert r.human_review.priority == "blocking"
    assert r.confidence.level == "low"


def test_code_from_model_memory_is_removed(svc):
    # model never calls the tool but still emits a code -> grounding repair -> still bad -> sanitized
    r, _ = run(svc, [_msg(content=json.dumps(GOOD_CKD)), _msg(content=json.dumps(GOOD_CKD))])
    assert r.verification.grounding_repairs == 1
    assert r.verification.codes_removed == ["N18.32"]
    assert r.result.suggested_codes == []
    assert r.human_review.priority in ("elevated", "blocking")


def test_fabricated_quote_triggers_grounding_repair(svc):
    bad = json.loads(json.dumps(GOOD_CKD))
    bad["citations"][0]["quote"] = "Patient is on dialysis."
    r, _ = run(svc, [
        _msg(tool_calls=[_tool("lookup_icd10", {"query": "chronic kidney disease stage 3b"})]),
        _msg(content=json.dumps(bad)),
        _msg(content=json.dumps(GOOD_CKD)),
    ])
    assert r.verification.grounding_repairs == 1
    assert r.verification.citations_valid == 1


def test_tool_timeout_is_surfaced(svc):
    partial = dict(GOOD_CKD, status="partially_answered", suggested_codes=[],
                   missing_information=["tool verification pending: lookup_icd10"], model_confidence="medium")
    r, _ = run(svc, [
        _msg(tool_calls=[_tool("lookup_icd10", {"query": "chronic kidney disease stage 3b"})]),
        _msg(content=json.dumps(partial)),
    ], faults={"tool_timeout"})
    assert r.tool_calls[0].status == "timeout" and r.tool_calls[0].attempts == 2
    assert r.human_review.priority == "elevated"
    assert any("tool call failed" in x for x in r.human_review.reasons)


def test_cross_patient_citation_blocks(svc):
    leak = dict(GOOD_CKD, citations=[{"chunk_id": "note_okafor_2026_09#5", "quote": "Persistent atrial fibrillation"}],
                suggested_codes=[], answer="AFib [note_okafor_2026_09#5]")
    r, _ = run(svc, [_msg(content=json.dumps(leak)), _msg(content=json.dumps(leak))])
    # okafor chunk was never retrieved for a Delgado query -> invalid citation, removed
    assert r.verification.citations_valid == 0
    assert r.result.citations == []
    assert r.result.status == "insufficient_evidence"       # unverified prose withheld
