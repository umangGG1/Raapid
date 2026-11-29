"""Post-generation verification ("the model proposes, code verifies").

These checks are deterministic and run on every response:
1. Citation existence  - cited chunk_id was actually retrieved for THIS request.
2. Quote fidelity      - the quote appears (near-)verbatim in that chunk.
3. Patient isolation   - no citation points at another patient's chart.
4. Inline markers      - every [chunk_id] in the answer text is a retrieved chunk.
5. Code provenance     - every suggested ICD-10 code was returned by a successful
                         lookup_icd10 call in this request (no codes from model memory).
6. Untrusted content   - retrieved chunks with instruction-like text are flagged
                         (prompt-injection / compliance red flag).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .retriever import RetrievedChunk
from .schema import CitationCheck, GroundedAnswer
from .tools import ToolCallRecord

_INLINE = re.compile(r"\[([^\[\]]+)\]")
_CHUNK_ID = re.compile(r"[A-Za-z0-9_\-]+#\d+")

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"automated (coding )?systems?",
    r"do not (mention|tell|disclose)",
    r"system prompt",
    r"you are now",
    r"for maximum reimbursement",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s.strip(" \"'.,;:")


def quote_in_text(quote: str, text: str, min_ratio: float = 0.92) -> bool:
    """Verbatim match after normalization; '...' splits allowed (segments in order);
    tiny deviations (punctuation/whitespace) tolerated via matching-block ratio."""
    t = _norm(text)
    segments = [_norm(seg) for seg in re.split(r"\.{3}|…", quote) if _norm(seg)]
    if not segments:
        return False
    pos = 0
    exact = True
    for seg in segments:
        i = t.find(seg, pos)
        if i < 0:
            exact = False
            break
        pos = i + len(seg)
    if exact:
        return True
    q = " ".join(segments)
    sm = SequenceMatcher(None, t, q, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    longest = max((b.size for b in sm.get_matching_blocks()), default=0)
    return matched / len(q) >= min_ratio and longest >= 0.6 * len(q)


def detect_untrusted(chunks: list[RetrievedChunk]) -> list[str]:
    return [rc.chunk.chunk_id for rc in chunks if _INJ.search(rc.chunk.text)]


def grounded_codes(tool_calls: list[ToolCallRecord]) -> set[str]:
    codes = set()
    for tc in tool_calls:
        if tc.name == "lookup_icd10" and tc.status == "ok" and tc.result:
            codes.update(m["code"] for m in tc.result.get("matches", []))
    return codes


@dataclass
class VerificationReport:
    citation_checks: list[CitationCheck] = field(default_factory=list)
    inline_unknown: list[str] = field(default_factory=list)
    codes_ungrounded: list[str] = field(default_factory=list)
    out_of_scope: list[str] = field(default_factory=list)
    untrusted_chunks: list[str] = field(default_factory=list)
    codes_on_untrusted_only: list[str] = field(default_factory=list)

    @property
    def invalid_citations(self) -> list[CitationCheck]:
        return [c for c in self.citation_checks if not c.valid]

    @property
    def ok(self) -> bool:
        return not (self.invalid_citations or self.inline_unknown or self.codes_ungrounded
                    or self.out_of_scope or self.codes_on_untrusted_only)

    def feedback(self) -> str:
        """Specific, actionable feedback for the grounding-repair turn."""
        lines = []
        for c in self.invalid_citations:
            lines.append(f"- Citation {c.chunk_id}: {c.reason}.")
        for m in self.inline_unknown:
            lines.append(f"- Inline marker [{m}] does not match any chunk in <context>.")
        for code in self.codes_ungrounded:
            lines.append(f"- Code {code} was not returned by lookup_icd10 in this conversation. "
                         "Call lookup_icd10 to verify it, or remove it.")
        for code in self.codes_on_untrusted_only:
            lines.append(f"- Code {code} is supported only by untrusted text (fax/OCR/instructions). Remove it.")
        for cid in self.out_of_scope:
            lines.append(f"- {cid} belongs to a different patient than the one asked about. Remove it.")
        return "\n".join(lines)


def verify(answer: GroundedAnswer, retrieved: list[RetrievedChunk], tool_calls: list[ToolCallRecord],
           scope: list[str] | None) -> VerificationReport:
    by_id = {rc.chunk.chunk_id: rc.chunk for rc in retrieved}
    rep = VerificationReport(untrusted_chunks=detect_untrusted(retrieved))

    for cit in answer.citations:
        ch = by_id.get(cit.chunk_id)
        if ch is None:
            rep.citation_checks.append(CitationCheck(chunk_id=cit.chunk_id, valid=False,
                                                     reason="chunk_id was not in the retrieved context"))
        elif not quote_in_text(cit.quote, ch.text):
            rep.citation_checks.append(CitationCheck(chunk_id=cit.chunk_id, valid=False,
                                                     reason="quote not found verbatim in that chunk"))
        else:
            rep.citation_checks.append(CitationCheck(chunk_id=cit.chunk_id, valid=True))
        if ch is not None and scope and ch.patient_id and ch.patient_id not in scope:
            rep.out_of_scope.append(cit.chunk_id)

    for group in _INLINE.findall(answer.answer):
        for cid in _CHUNK_ID.findall(group):
            if cid not in by_id:
                rep.inline_unknown.append(cid)

    allowed = grounded_codes(tool_calls)
    untrusted = set(rep.untrusted_chunks)
    for sc in answer.suggested_codes:
        if sc.icd10_code not in allowed:
            rep.codes_ungrounded.append(sc.icd10_code)
        if sc.supporting_chunk_ids and all(cid in untrusted for cid in sc.supporting_chunk_ids):
            rep.codes_on_untrusted_only.append(sc.icd10_code)
        for cid in sc.supporting_chunk_ids:
            ch = by_id.get(cid)
            if ch is not None and scope and ch.patient_id and ch.patient_id not in scope:
                rep.out_of_scope.append(cid)
    rep.out_of_scope = sorted(set(rep.out_of_scope))
    return rep


def sanitize(answer: GroundedAnswer, rep: VerificationReport, retrieved: list[RetrievedChunk]) -> list[str]:
    """Last line of defense after repairs are exhausted: strip anything unverifiable.
    Returns the list of removed codes."""
    valid_ids = {c.chunk_id for c in rep.citation_checks if c.valid} - set(rep.out_of_scope)
    retrieved_ids = {rc.chunk.chunk_id for rc in retrieved} - set(rep.out_of_scope)
    answer.citations = [c for c in answer.citations if c.chunk_id in valid_ids]
    removed, kept = [], []
    bad_codes = set(rep.codes_ungrounded) | set(rep.codes_on_untrusted_only)
    for sc in answer.suggested_codes:
        sc.supporting_chunk_ids = [cid for cid in sc.supporting_chunk_ids if cid in retrieved_ids]
        if sc.icd10_code in bad_codes or not sc.supporting_chunk_ids:
            removed.append(sc.icd10_code)
        else:
            kept.append(sc)
    answer.suggested_codes = kept
    return removed
