"""Hybrid retrieval: dense (bge-small) + lexical (BM25), fused with Reciprocal Rank Fusion,
restricted to a patient scope, gated by an absolute relevance threshold.

Why hybrid: clinical text is full of abbreviations and exact tokens (T2DM, CKD 3b, eGFR,
HbA1c, I50.22) where embeddings are fuzzy and BM25 is exact; embeddings handle paraphrase
("kidney function" ~ "eGFR"). RRF avoids having to calibrate the two score scales.

Why patient scoping: retrieving Patient B's chart when answering about Patient A is the
most harmful failure a clinical RAG can make. Scope is enforced here (hard filter) AND
re-checked on citations in guards.py (defense in depth).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import Chunk
from .embeddings import tokenize

# Small clinical abbreviation map, applied to queries AND documents for BM25.
ABBREVIATIONS = {
    "t2dm": "type 2 diabetes mellitus",
    "dm": "diabetes mellitus",
    "chf": "congestive heart failure",
    "hf": "heart failure",
    "hfref": "heart failure reduced ejection fraction",
    "ckd": "chronic kidney disease",
    "copd": "chronic obstructive pulmonary disease",
    "afib": "atrial fibrillation",
    "mdd": "major depressive disorder",
    "htn": "hypertension",
    "ef": "ejection fraction",
    "a1c": "hba1c",
    "bmi": "body mass index",
}

STOPWORDS = set(
    "a an the of for and or to in on with is was are does did do has have what which who how "
    "this that these those be been it its as at by from any all can should patient patients".split()
)


def expand(text: str) -> list[str]:
    toks = tokenize(text)
    out = []
    for t in toks:
        out.append(t)
        if t in ABBREVIATIONS:
            out.extend(tokenize(ABBREVIATIONS[t]))
    return [t for t in out if t not in STOPWORDS]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense: float
    bm25: float
    rrf: float


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    scope_patient_ids: list[str] | None
    gated: bool                      # True => nothing relevant enough; caller should refuse
    top_dense: float
    candidates_considered: int
    notes: list[str] = field(default_factory=list)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder, settings):
        self.chunks = chunks
        self.embedder = embedder
        self.s = settings
        self.matrix = embedder.embed_documents([c.embed_text for c in chunks])
        self.bm25 = BM25Okapi([expand(c.embed_text) for c in chunks])
        # patient name/ID index for scope resolution
        self.patients: dict[str, dict] = {}
        for c in chunks:
            if c.patient_id:
                self.patients[c.patient_id] = {"name": c.patient_name, "member_id": c.member_id}

    @property
    def min_dense(self) -> float:
        return self.s.min_dense_score_tfidf if self.embedder.name == "tfidf" else self.s.min_dense_score

    # ---------- scope ----------
    def resolve_scope(self, query: str, patient_id: str | None = None) -> list[str] | None:
        """Explicit patient_id wins; otherwise detect patient names / IDs / member IDs in the query."""
        if patient_id:
            if patient_id not in self.patients:
                raise ValueError(f"Unknown patient_id {patient_id!r}")
            return [patient_id]
        q = query.lower()
        found = []
        for pid, info in self.patients.items():
            name = (info["name"] or "").lower()
            last = name.split()[-1] if name else None
            if pid.lower() in q or (info["member_id"] or "").lower() in q or (name and name in q) or (
                last and re.search(rf"\b{re.escape(last)}\b", q)
            ):
                found.append(pid)
        return found or None

    # ---------- search ----------
    def search(self, query: str, patient_id: str | None = None, top_k: int | None = None) -> RetrievalResult:
        top_k = top_k or self.s.top_k
        scope = self.resolve_scope(query, patient_id)

        # Hard filter: in-scope patient charts + non-patient reference docs (policies/guidelines).
        idx = [
            i for i, c in enumerate(self.chunks)
            if c.patient_id is None or scope is None or c.patient_id in scope
        ]
        notes = []
        if scope is None:
            notes.append("no patient detected in query; searching all charts + reference docs")

        qv = self.embedder.embed_query(query)
        dense_all = self.matrix @ qv
        bm25_all = self.bm25.get_scores(expand(query))

        dense = {i: float(dense_all[i]) for i in idx}
        lex = {i: float(bm25_all[i]) for i in idx}
        dense_rank = {i: r for r, i in enumerate(sorted(idx, key=lambda i: -dense[i]))}
        lex_rank = {i: r for r, i in enumerate(sorted(idx, key=lambda i: -lex[i]))}
        rrf = {i: 1 / (self.s.rrf_k + dense_rank[i]) + 1 / (self.s.rrf_k + lex_rank[i]) for i in idx}

        top_dense = max(dense.values()) if dense else 0.0
        max_lex = max(lex.values()) if lex else 0.0
        # Gate 1: semantic similarity too low. Gate 2: borderline similarity AND zero
        # content-word overlap (typical of off-domain questions).
        if top_dense < self.min_dense:
            notes.append(f"relevance gate: top dense score {top_dense:.3f} < {self.min_dense}")
            return RetrievalResult([], scope, True, top_dense, len(idx), notes)
        if max_lex == 0.0 and top_dense < self.min_dense + 0.10:
            notes.append(f"relevance gate: no lexical overlap and borderline dense score {top_dense:.3f}")
            return RetrievalResult([], scope, True, top_dense, len(idx), notes)

        # keep strong candidates only: dense above floor and within ratio of the best, OR strong lexical hit
        max_lex = max_lex or 1.0
        floor = max(self.min_dense, top_dense * self.s.keep_ratio)
        keep = [i for i in idx if dense[i] >= floor or lex[i] >= 0.5 * max_lex]
        ranked = sorted(keep, key=lambda i: -rrf[i])[:top_k]
        out = [RetrievedChunk(self.chunks[i], dense[i], lex[i], rrf[i]) for i in ranked]
        return RetrievalResult(out, scope, False, top_dense, len(idx), notes)
