"""Structure-aware chunking.

Strategy (reasoning in NOTE.md):
1. Split on document structure first (markdown `##` sections = SOAP sections in notes,
   numbered clauses in policies). A section is a semantic unit: "Assessment and Plan"
   should never be merged with "Medications", because MEAT evidence lives in A&P.
2. If a section exceeds `max_tokens`, split it on sentence boundaries into windows of
   ~max_tokens with ~overlap_tokens of sentence overlap, so a fact spanning a boundary
   survives in at least one chunk.
3. Every chunk carries metadata (doc, patient, section, date) used for scoped retrieval,
   citation display and patient-isolation checks, and a short contextual header that is
   embedded with the chunk (but NOT part of the citable text).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Document

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")


def approx_tokens(text: str) -> int:
    # ~1.3 tokens/word for English clinical prose; good enough for budgeting.
    return int(len(text.split()) * 1.3) + 1


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    section: str
    text: str                 # citable text (verbatim from source)
    patient_id: str | None
    patient_name: str | None
    member_id: str | None
    date_of_service: str | None

    @property
    def embed_text(self) -> str:
        # Contextual header improves retrieval ("A&P" chunk knows which patient/doc it's from).
        who = f"Patient {self.patient_name}" if self.patient_name else "Policy/guideline"
        return f"{self.title} | {self.section} | {who}\n{self.text}"


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections, current, buf = [], "Preamble", []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return sections


def _units(section_text: str, max_tokens: int) -> list[str]:
    """Atomic units: paragraphs (e.g. one numbered A&P problem each); a paragraph that is
    itself too long falls back to sentence units. Keeps one problem's MEAT evidence together."""
    units = []
    for para in [p.strip() for p in section_text.split("\n") if p.strip()]:
        if approx_tokens(para) <= max_tokens:
            units.append(para)
        else:
            units.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return units


def _window(units: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    windows, cur, cur_tok = [], [], 0
    for u in units:
        t = approx_tokens(u)
        if cur and cur_tok + t > max_tokens:
            windows.append(" ".join(cur))
            # carry trailing sentences forward as overlap
            carry, carry_tok = [], 0
            for prev in reversed(cur):
                pt = approx_tokens(prev)
                if carry_tok + pt > overlap_tokens:
                    break
                carry.insert(0, prev)
                carry_tok += pt
            cur, cur_tok = carry, carry_tok
        cur.append(u)
        cur_tok += t
    if cur:
        windows.append(" ".join(cur))
    return windows


def chunk_document(doc: Document, max_tokens: int = 220, overlap_tokens: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in _split_sections(doc.text):
        if approx_tokens(body) <= max_tokens:
            pieces = [" ".join(_units(body, max_tokens))]
        else:
            pieces = _window(_units(body, max_tokens), max_tokens, overlap_tokens)
        for piece in pieces:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks) + 1}",
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    section=section,
                    text=piece,
                    patient_id=doc.patient_id,
                    patient_name=doc.patient_name,
                    member_id=doc.member_id,
                    date_of_service=doc.date_of_service,
                )
            )
    return chunks


def chunk_corpus(docs: list[Document], max_tokens: int = 220, overlap_tokens: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, max_tokens, overlap_tokens))
    return out
