"""Load the mock corpus: markdown files with YAML front-matter metadata."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Document:
    doc_id: str
    doc_type: str
    title: str
    text: str
    patient_id: str | None = None
    patient_name: str | None = None
    member_id: str | None = None
    date_of_service: str | None = None
    provider: str | None = None


def load_corpus(corpus_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        if not raw.startswith("---"):
            raise ValueError(f"{path.name}: missing front-matter")
        _, fm, body = raw.split("---", 2)
        meta = yaml.safe_load(fm) or {}
        if not meta.get("synthetic"):
            # Guardrail: this demo refuses to ingest anything not marked synthetic.
            raise ValueError(f"{path.name}: refusing to ingest a document not marked synthetic: true")
        docs.append(
            Document(
                doc_id=meta["doc_id"],
                doc_type=meta["doc_type"],
                title=meta["title"],
                text=body.strip(),
                patient_id=meta.get("patient_id"),
                patient_name=meta.get("patient_name"),
                member_id=meta.get("member_id"),
                date_of_service=str(meta.get("date_of_service")) if meta.get("date_of_service") else None,
                provider=meta.get("provider"),
            )
        )
    return docs
