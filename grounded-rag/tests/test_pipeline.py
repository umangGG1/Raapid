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


def test_injection_scan_flags_fax_but_not_guideline(svc):
    from grounded_rag.guards import detect_untrusted
    from grounded_rag.retriever import RetrievedChunk
    by_id = {c.chunk_id: c for c in svc.chunks}
    fax = [c for c in svc.chunks if c.doc_id == "referral_benson_2026_05" and "OCR" in c.text][0]
    guide = [c for c in svc.chunks if c.doc_id == "guideline_ra_coding" and "automated systems" in c.text][0]
    flagged = detect_untrusted([RetrievedChunk(by_id[fax.chunk_id], 0, 0, 0), RetrievedChunk(guide, 0, 0, 0)])
    assert flagged == [fax.chunk_id]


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


def test_misspelled_field_is_not_silently_dropped(svc):
    """Regression (TASK2 'Debug it'): 'suggested_code' used to validate with suggested_codes=[]."""
    typo = dict(GOOD_CKD)
    typo["suggested_code"] = typo.pop("suggested_codes")
    r, _ = run(svc, [
        _msg(tool_calls=[_tool("lookup_icd10", {"query": "chronic kidney disease stage 3b"})]),
        _msg(content=json.dumps(typo)),
        _msg(content=json.dumps(GOOD_CKD)),
    ])
    assert r.usage.schema_repairs == 1
    assert any("unexpected top-level fields ['suggested_code']" in s for s in r.pipeline_path)
    assert [c.icd10_code for c in r.result.suggested_codes] == ["N18.32"]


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


def _ap_chunk(svc, doc_id, needle):
    return next(c for c in svc.chunks if c.doc_id == doc_id and needle in c.text)


def test_symbolic_check_flags_only_contradicted_codes(svc):
    """Corpus-wide: real active diagnoses pass; ruled-out / history-of ones are caught."""
    from grounded_rag.guards import contradicted_codes
    from grounded_rag.schema import GroundedAnswer
    cases = {  # (doc, needle in A&P chunk, code, should_flag)
        "benson dm":   ("note_benson_2026_03", "Rule out congestive", "E11.42", False),
        "benson chf":  ("note_benson_2026_03", "Rule out congestive", "I50.9", True),
        "benson chf2": ("note_benson_2026_09", "ruled out", "I50.9", True),
        "delgado ckd": ("note_delgado_2026_06", "stage 3b", "N18.32", False),
        "delgado mdd": ("note_delgado_2026_06", "stage 3b", "F33.1", False),
        "delgado ca":  ("note_delgado_2026_06", "stage 3b", "C50.912", True),
        "delgado hx":  ("note_delgado_2026_06", "stage 3b", "Z85.3", False),   # Z codes exempt
        "okafor hf":   ("note_okafor_2026_09", "HFrEF", "I50.22", False),
        "okafor afib": ("note_okafor_2026_09", "HFrEF", "I48.19", False),
        "okafor ob":   ("note_okafor_2026_09", "HFrEF", "E66.01", False),
    }
    for name, (doc, needle, code, should_flag) in cases.items():
        ch = _ap_chunk(svc, doc, needle)
        ans = GroundedAnswer(status="answered", answer="x", model_confidence="high",
                             citations=[{"chunk_id": ch.chunk_id, "quote": ch.text[:40]}],
                             suggested_codes=[{"icd10_code": code, "description": "d", "meat_evidence": ["assess"],
                                               "supporting_chunk_ids": [ch.chunk_id]}])
        flagged = code in contradicted_codes(ans, {ch.chunk_id: ch}, svc.code_terms)
        assert flagged == should_flag, name


def test_ruled_out_code_is_removed_even_if_model_insists(svc):
    q = "Should congestive heart failure be coded for Harold Benson?"
    ch = _ap_chunk(svc, "note_benson_2026_03", "Rule out congestive")
    assert ch.chunk_id in {rc.chunk.chunk_id for rc in svc.retriever.search(q).chunks}
    bad = {"status": "answered", "answer": f"CHF is documented [{ch.chunk_id}].",
           "citations": [{"chunk_id": ch.chunk_id, "quote": "Rule out congestive heart failure."}],
           "suggested_codes": [{"icd10_code": "I50.9", "description": "Heart failure, unspecified", "hcc_v28": "226",
                                "meat_evidence": ["evaluate"], "supporting_chunk_ids": [ch.chunk_id]}],
           "not_supported": [], "missing_information": [], "model_confidence": "high"}
    r, _ = run(svc, [
        _msg(tool_calls=[_tool("lookup_icd10", {"query": "congestive heart failure"})]),
        _msg(content=json.dumps(bad)),
        _msg(content=json.dumps(bad)),          # ignores the repair feedback
    ], query=q)
    assert r.verification.codes_contradicted == ["I50.9"]
    assert "I50.9" in r.verification.codes_removed and r.result.suggested_codes == []
    assert r.human_review.priority == "elevated"
    assert any("symbolic check" in x for x in r.human_review.reasons)


def test_cross_patient_citation_blocks(svc):
    leak = dict(GOOD_CKD, citations=[{"chunk_id": "note_okafor_2026_09#5", "quote": "Persistent atrial fibrillation"}],
                suggested_codes=[], answer="AFib [note_okafor_2026_09#5]")
    r, _ = run(svc, [_msg(content=json.dumps(leak)), _msg(content=json.dumps(leak))])
    # okafor chunk was never retrieved for a Delgado query -> invalid citation, removed
    assert r.verification.citations_valid == 0
    assert r.result.citations == []
    assert r.result.status == "insufficient_evidence"       # unverified prose withheld
