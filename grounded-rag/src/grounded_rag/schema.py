"""Output contracts.

Two layers, deliberately separated:
- `GroundedAnswer`: what the LLM must produce. Validated with Pydantic; failures go to the
  repair loop.
- `ServiceResponse`: what the service returns. Wraps the model's answer with fields the
  model is NOT allowed to author: verification results, computed confidence, review
  routing, retrieval + tool provenance, usage/cost. A reviewer can trust these because
  code computed them.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ICD10_PATTERN = r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$"
MEAT = Literal["monitor", "evaluate", "assess", "treat"]


# ----------------------------------------------------------------------------- model output
class Citation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str = Field(description="Exact id of a chunk from <context>, e.g. note_x#3")
    quote: str = Field(min_length=3, max_length=500, description="Verbatim span copied from that chunk")


class CodeSuggestion(BaseModel):
    model_config = ConfigDict(extra="ignore")
    icd10_code: str = Field(pattern=ICD10_PATTERN, description="Code returned by lookup_icd10")
    description: str
    hcc_v28: str | None = Field(default=None, description="HCC from lookup_icd10, null if none")
    meat_evidence: list[MEAT] = Field(description="MEAT elements documented for this condition")
    supporting_chunk_ids: list[str] = Field(min_length=1)

    @field_validator("icd10_code", mode="before")
    @classmethod
    def _upper(cls, v):
        return v.strip().upper() if isinstance(v, str) else v


class NotSupported(BaseModel):
    model_config = ConfigDict(extra="ignore")
    condition: str
    reason: str = Field(description="e.g. ruled out, history only, uncertain, belongs to no evidence")
    chunk_ids: list[str] = Field(default_factory=list)


class GroundedAnswer(BaseModel):
    # Top-level unknown keys are rejected in agent._parse_with_repair (fail closed -> repair turn);
    # "ignore" here only keeps direct model_validate() calls lenient.
    model_config = ConfigDict(extra="ignore")
    status: Literal["answered", "partially_answered", "insufficient_evidence"]
    answer: str = Field(min_length=1, description="Answer with inline [chunk_id] citations")
    citations: list[Citation] = Field(default_factory=list)
    suggested_codes: list[CodeSuggestion] = Field(default_factory=list)
    not_supported: list[NotSupported] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    model_confidence: Literal["high", "medium", "low"]

    @model_validator(mode="after")
    def _consistency(self):
        if self.status in ("answered", "partially_answered") and not self.citations:
            raise ValueError("status is answered/partially_answered but citations is empty")
        if self.status == "insufficient_evidence" and self.suggested_codes:
            raise ValueError("insufficient_evidence must not include suggested_codes")
        if self.status != "answered" and not self.missing_information:
            raise ValueError("missing_information must list what is missing when status is not 'answered'")
        return self


def output_contract() -> str:
    """Compact, model-facing description of the JSON contract (single source of truth)."""
    example = {
        "status": "answered | partially_answered | insufficient_evidence",
        "answer": "Short answer with inline citations like [note_x#3].",
        "citations": [{"chunk_id": "note_x#3", "quote": "verbatim text copied from that chunk"}],
        "suggested_codes": [{
            "icd10_code": "E11.42", "description": "from lookup_icd10", "hcc_v28": "37 or null",
            "meat_evidence": ["monitor", "evaluate", "assess", "treat"],
            "supporting_chunk_ids": ["note_x#3"],
        }],
        "not_supported": [{"condition": "...", "reason": "ruled out | history only | uncertain | not documented",
                           "chunk_ids": ["note_x#4"]}],
        "missing_information": ["what a reviewer would need that is not in the context"],
        "model_confidence": "high | medium | low",
    }
    return json.dumps(example, indent=2)


# ----------------------------------------------------------------------------- service output
class CitationCheck(BaseModel):
    chunk_id: str
    valid: bool
    reason: str | None = None


class Verification(BaseModel):
    citations_checked: int
    citations_valid: int
    citation_issues: list[CitationCheck]
    inline_markers_unknown: list[str]
    codes_ungrounded: list[str] = Field(description="codes not returned by any successful lookup_icd10 call")
    codes_contradicted: list[str] = Field(
        default_factory=list, description="codes whose source text says ruled out / uncertain / negated / history-of")
    codes_removed: list[str]
    out_of_scope_citations: list[str] = Field(description="citations to another patient's chart")
    untrusted_content_chunks: list[str] = Field(description="retrieved chunks containing instruction-like text")
    grounding_repairs: int


class Confidence(BaseModel):
    level: Literal["high", "medium", "low"]
    score: float
    model_reported: Literal["high", "medium", "low"] | None
    signals: dict[str, float]


class HumanReview(BaseModel):
    priority: Literal["routine", "elevated", "blocking"]
    reasons: list[str]
    coder_attestation_required: bool = Field(
        description="Always true when codes are suggested: no AI code reaches a payer without a certified coder")


class RetrievedRef(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    patient_id: str | None
    date_of_service: str | None
    dense: float
    bm25: float


class ToolCallRef(BaseModel):
    name: str
    arguments: dict
    status: str
    latency_ms: int
    attempts: int
    error: str | None = None


class Usage(BaseModel):
    model: str
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    schema_repairs: int
    est_cost_usd: float | None
    latency_ms: int


class ServiceResponse(BaseModel):
    request_id: str
    query: str
    prompt_version: str
    patient_scope: list[str] | None
    result: GroundedAnswer
    verification: Verification
    confidence: Confidence
    human_review: HumanReview
    retrieval: list[RetrievedRef]
    tool_calls: list[ToolCallRef]
    usage: Usage
    pipeline_path: list[str] = Field(description="Ordered steps taken, for audit/debug")
