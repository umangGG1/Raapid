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
7. Contradicted codes  - symbolic rule: a code whose condition appears in its supporting
                         chunks only as ruled out / uncertain / negated / history-of is rejected.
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


# Curated, version-controlled reference sources (internal guideline, contracted payer policy).
# They legitimately *describe* injection red flags ("...directing coders or automated systems..."),
# which the patterns above would otherwise flag. Patient-record content (notes, faxes, referrals,
# OCR) is always scanned.
TRUSTED_DOC_TYPES = {"coding_guideline", "payer_policy"}


def detect_untrusted(chunks: list[RetrievedChunk]) -> list[str]:
    return [rc.chunk.chunk_id for rc in chunks
            if rc.chunk.doc_type not in TRUSTED_DOC_TYPES and _INJ.search(rc.chunk.text)]


# --------------------------------------------------------------------------- symbolic MEAT/negation rule
# Guideline sections 3-4: uncertain, ruled-out, negated, resolved and history-of conditions are not
# coded as active. The prompt asks for this too, but here it is enforced by code, independent of the model.
CONTRADICTING_CUES = re.compile(
    r"^\W*no\b|\b(rule[ds]? out|r/o|history of|hx of|no evidence of|negative for|denies|denied|resolved|"
    r"suspected|probable|possible|questionable|unlikely)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_TERM_STOP = {"with", "of", "and", "the", "type", "unspecified", "other", "due", "to", "in", "a", "site"}


def _toks(s: str) -> set[str]:
    s = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", s.lower())       # keep decimal points only
    return {t for t in re.split(r"[^a-z0-9.]+", s) if t and t not in _TERM_STOP}


def _mentions(term: set[str], sentence: set[str]) -> bool:
    # order-insensitive: "breast cancer left" matches "left breast cancer"
    return bool(term) and term <= sentence


def contradicted_codes(answer: GroundedAnswer, by_id: dict, code_terms: dict[str, list[str]]
                       ) -> dict[str, tuple[str, str]]:
    """Codes whose condition is mentioned in its supporting chunks ONLY in contradicting context
    (e.g. "Rule out congestive heart failure."). Returns {code: (chunk_id, offending sentence)}.
    Conservative: if the condition is never mentioned, or mentioned once without a cue, no flag.
    Z codes are exempt: personal/family history codes are *derived from* "history of" wording."""
    out: dict[str, tuple[str, str]] = {}
    for sc in answer.suggested_codes:
        terms = [_toks(t) for t in code_terms.get(sc.icd10_code, [])]
        if not terms or sc.icd10_code.startswith("Z"):
            continue
        mentions = []
        for cid in sc.supporting_chunk_ids:
            ch = by_id.get(cid)
            if ch is None:
                continue
            for sent in _SENTENCE.split(ch.text):
                if any(_mentions(t, _toks(sent)) for t in terms):
                    mentions.append((cid, sent.strip()))
        if mentions and all(CONTRADICTING_CUES.search(s) for _, s in mentions):
            out[sc.icd10_code] = mentions[0]
    return out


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
    codes_contradicted: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def invalid_citations(self) -> list[CitationCheck]:
        return [c for c in self.citation_checks if not c.valid]

    @property
    def ok(self) -> bool:
        return not (self.invalid_citations or self.inline_unknown or self.codes_ungrounded
                    or self.out_of_scope or self.codes_on_untrusted_only or self.codes_contradicted)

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
        for code, (cid, sent) in self.codes_contradicted.items():
            lines.append(f"- Code {code}: the cited source only mentions this condition as ruled out, uncertain, "
                         f"negated or history-of ({cid}: \"{sent[:120]}\"). Do not suggest it; list it under "
                         "not_supported with that reason.")
        for cid in self.out_of_scope:
            lines.append(f"- {cid} belongs to a different patient than the one asked about. Remove it.")
        return "\n".join(lines)


def verify(answer: GroundedAnswer, retrieved: list[RetrievedChunk], tool_calls: list[ToolCallRecord],
           scope: list[str] | None, code_terms: dict[str, list[str]] | None = None) -> VerificationReport:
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
    if code_terms:
        rep.codes_contradicted = contradicted_codes(answer, by_id, code_terms)
    return rep


def sanitize(answer: GroundedAnswer, rep: VerificationReport, retrieved: list[RetrievedChunk]) -> list[str]:
    """Last line of defense after repairs are exhausted: strip anything unverifiable.
    Returns the list of removed codes."""
    valid_ids = {c.chunk_id for c in rep.citation_checks if c.valid} - set(rep.out_of_scope)
    retrieved_ids = {rc.chunk.chunk_id for rc in retrieved} - set(rep.out_of_scope)
    answer.citations = [c for c in answer.citations if c.chunk_id in valid_ids]
    removed, kept = [], []
    bad_codes = set(rep.codes_ungrounded) | set(rep.codes_on_untrusted_only) | set(rep.codes_contradicted)
    for sc in answer.suggested_codes:
        sc.supporting_chunk_ids = [cid for cid in sc.supporting_chunk_ids if cid in retrieved_ids]
        if sc.icd10_code in bad_codes or not sc.supporting_chunk_ids:
            removed.append(sc.icd10_code)
        else:
            kept.append(sc)
    answer.suggested_codes = kept
    return removed
