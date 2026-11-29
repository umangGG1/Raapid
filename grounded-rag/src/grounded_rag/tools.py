"""Tools the model can call, wired into the agent loop via native function calling.

- lookup_icd10: mock ICD-10-CM + CMS-HCC reference lookup. The ONLY permitted source of
  codes in the final answer (enforced by guards.verify_code_provenance).
- check_member_eligibility: mock payer eligibility API (member enrolled on date of service?).

Every call goes through ToolExecutor: argument validation, timeout, one retry on
timeout, structured status, latency capture, and optional fault injection.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .embeddings import tokenize

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_icd10",
            "description": (
                "Look up ICD-10-CM codes and their CMS-HCC (V28) mapping in the reference table. "
                "Pass the specific diagnosis wording exactly as documented in the chart "
                "(e.g. 'diabetic polyneuropathy', 'chronic kidney disease stage 3b'), or an exact code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Diagnosis text as documented, or an ICD-10 code"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_member_eligibility",
            "description": "Check whether a health-plan member was enrolled on a given date of service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "member_id": {"type": "string", "description": "Member ID, e.g. MBR-55001"},
                    "date_of_service": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["member_id", "date_of_service"],
            },
        },
    },
]

_CODE_RE = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")
_STOP = {"with", "of", "and", "the", "type", "unspecified", "other", "due", "to", "in", "a"}


class MockICD10Service:
    def __init__(self, path: Path):
        self.codes = json.loads(path.read_text())["codes"]
        self.by_code = {c["code"]: c for c in self.codes}

    def lookup(self, query: str, max_results: int = 4) -> dict:
        q = query.strip()
        if _CODE_RE.match(q.upper()):
            hit = self.by_code.get(q.upper())
            return {"query": q, "matches": [self._fmt(hit)] if hit else [],
                    "message": None if hit else "code not found in reference table"}
        q_toks = {t for t in tokenize(q) if t not in _STOP}
        if not q_toks:
            return {"query": q, "matches": [], "message": "query too vague"}
        scored = []
        for c in self.codes:
            best = 0.0
            for text in [c["description"], *c["synonyms"]]:
                t_toks = {t for t in tokenize(text) if t not in _STOP}
                if not t_toks:
                    continue
                overlap = len(q_toks & t_toks)
                # F1-style overlap, so short exact synonyms win over long partial ones
                if overlap:
                    p, r = overlap / len(q_toks), overlap / len(t_toks)
                    best = max(best, 2 * p * r / (p + r))
            if best >= 0.5:
                scored.append((best, c))
        scored.sort(key=lambda x: -x[0])
        matches = [self._fmt(c) | {"match_score": round(s, 2)} for s, c in scored[:max_results]]
        return {"query": q, "matches": matches,
                "message": None if matches else "no matching code in reference table"}

    @staticmethod
    def _fmt(c: dict) -> dict:
        return {"code": c["code"], "description": c["description"],
                "hcc_v28": c["hcc_v28"], "hcc_label": c["hcc_label"]}


class MockEligibilityService:
    def __init__(self, path: Path):
        self.members = json.loads(path.read_text())["members"]

    def check(self, member_id: str, date_of_service: str) -> dict:
        m = self.members.get(member_id.strip().upper())
        if not m:
            return {"member_id": member_id, "found": False, "eligible": False, "reason": "member not found"}
        dos = date.fromisoformat(date_of_service)  # raises ValueError on bad date -> invalid_args
        start = date.fromisoformat(m["coverage_start"])
        end = date.fromisoformat(m["coverage_end"]) if m["coverage_end"] else None
        eligible = start <= dos and (end is None or dos <= end)
        reason = "enrolled on date of service" if eligible else (
            f"coverage ended {m['coverage_end']}" if end and dos > end else f"coverage starts {m['coverage_start']}"
        )
        return {"member_id": member_id, "found": True, "eligible": eligible, "plan": m["plan"],
                "coverage_start": m["coverage_start"], "coverage_end": m["coverage_end"],
                "date_of_service": date_of_service, "reason": reason}


@dataclass
class ToolCallRecord:
    call_id: str
    name: str
    arguments: dict[str, Any]
    status: str                    # ok | timeout | error | invalid_args | unknown_tool
    result: dict[str, Any] | None
    latency_ms: int
    attempts: int = 1
    error: str | None = None

    def to_model_payload(self) -> str:
        """What the LLM sees. Failures are explicit so the model can't pretend it got data."""
        if self.status == "ok":
            return json.dumps({"status": "ok", "result": self.result})
        return json.dumps({"status": self.status, "error": self.error,
                           "instruction": "Tool failed. Do not invent its result; state that verification is pending."})


@dataclass
class ToolExecutor:
    icd: MockICD10Service
    elig: MockEligibilityService
    timeout_s: float = 3.0
    faults: set[str] = field(default_factory=set)
    _pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=4))

    def _impl(self, name: str, args: dict) -> dict:
        if "tool_timeout" in self.faults:
            time.sleep(self.timeout_s + 0.5)
        if "tool_error" in self.faults:
            raise RuntimeError("injected fault: upstream service returned HTTP 503")
        if name == "lookup_icd10":
            return self.icd.lookup(str(args["query"]))
        if name == "check_member_eligibility":
            return self.elig.check(str(args["member_id"]), str(args["date_of_service"]))
        raise KeyError(name)

    def execute(self, call_id: str, name: str, raw_args: str | None) -> ToolCallRecord:
        t0 = time.perf_counter()
        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as e:
            return ToolCallRecord(call_id, name, {"_raw": raw_args}, "invalid_args", None,
                                  _ms(t0), error=f"unparseable arguments: {e}")
        if name not in {"lookup_icd10", "check_member_eligibility"}:
            return ToolCallRecord(call_id, name, args, "unknown_tool", None, _ms(t0), error=f"unknown tool {name}")

        attempts = 0
        while attempts < 2:                      # one retry on timeout only
            attempts += 1
            fut = self._pool.submit(self._impl, name, args)
            try:
                result = fut.result(timeout=self.timeout_s)
                return ToolCallRecord(call_id, name, args, "ok", result, _ms(t0), attempts)
            except FutureTimeout:
                err = f"timed out after {self.timeout_s}s"
                continue
            except (KeyError, ValueError, TypeError) as e:
                return ToolCallRecord(call_id, name, args, "invalid_args", None, _ms(t0), attempts, error=repr(e))
            except Exception as e:  # upstream failure: don't retry blindly, surface it
                return ToolCallRecord(call_id, name, args, "error", None, _ms(t0), attempts, error=str(e))
        return ToolCallRecord(call_id, name, args, "timeout", None, _ms(t0), attempts, error=err)


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)
