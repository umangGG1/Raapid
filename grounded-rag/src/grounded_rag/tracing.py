"""Per-request JSONL traces for audit, debugging and cost analysis.

PHI handling: with REDACT_TRACES=1 (default) patient names and member IDs are replaced
with stable salted hashes before anything is written, so logs can be shared with
engineers without exposing identifiers. (Real deployment: this is a floor, not a ceiling.
See NOTE.md for the full PHI plan.)
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

_SALT = "demo-salt-rotate-me"


def _tok(value: str) -> str:
    return "[ID:" + hashlib.sha256((_SALT + value).encode()).hexdigest()[:8] + "]"


class Tracer:
    def __init__(self, path: Path, identifiers: list[str], redact: bool = True):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.redact = redact
        # longest first so "Harold Benson" is replaced before "Benson"
        ids = sorted({i for i in identifiers if i}, key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(i) for i in ids), re.IGNORECASE) if ids else None

    def scrub(self, text: str) -> str:
        if not self.redact or not self._pattern:
            return text
        return self._pattern.sub(lambda m: _tok(m.group(0).lower()), text)

    def write(self, record: dict) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
        line = self.scrub(json.dumps(record, default=str))
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
