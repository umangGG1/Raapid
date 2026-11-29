"""CLI.

  python -m grounded_rag.cli ask "Does Maria Delgado's chart support coding CKD?"
  python -m grounded_rag.cli ask "..." --prompt v1 --faults tool_timeout,malformed_json --json
  python -m grounded_rag.cli chunks            # inspect chunking
  python -m grounded_rag.cli schema            # export JSON Schema of the response
"""
from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

STATUS_STYLE = {"answered": "green", "partially_answered": "yellow", "insufficient_evidence": "red"}
PRIORITY_STYLE = {"routine": "green", "elevated": "yellow", "blocking": "bold red"}


def render(r) -> None:
    res = r.result
    console.print(Panel(res.answer, title=f"[{STATUS_STYLE[res.status]}]{res.status}[/]  ·  prompt {r.prompt_version}"
                        f"  ·  scope {r.patient_scope}", subtitle=r.request_id))
    if res.citations or r.verification.citation_issues:
        t = Table(title="Citations (verified by code)", show_lines=False)
        t.add_column("chunk"); t.add_column("quote"); t.add_column("check")
        issues = {c.chunk_id: c.reason for c in r.verification.citation_issues}
        for c in res.citations:
            t.add_row(c.chunk_id, c.quote[:90], "[green]verified[/]")
        for cid, why in issues.items():
            t.add_row(cid, "[dim](removed)[/]", f"[red]{why}[/]")
        console.print(t)
    if res.suggested_codes:
        t = Table(title="Suggested codes (from lookup_icd10 only)")
        for col in ("ICD-10", "description", "HCC", "MEAT", "evidence"):
            t.add_column(col)
        for c in res.suggested_codes:
            t.add_row(c.icd10_code, c.description, c.hcc_v28 or "-", ",".join(c.meat_evidence),
                      ", ".join(c.supporting_chunk_ids))
        console.print(t)
    if res.not_supported:
        t = Table(title="Considered but NOT supported")
        t.add_column("condition"); t.add_column("reason"); t.add_column("evidence")
        for n in res.not_supported:
            t.add_row(n.condition, n.reason, ", ".join(n.chunk_ids))
        console.print(t)
    if res.missing_information:
        console.print("[bold]Missing information:[/] " + "; ".join(res.missing_information))
    if r.tool_calls:
        t = Table(title="Tool calls")
        for col in ("tool", "args", "status", "ms", "tries"):
            t.add_column(col)
        for tc in r.tool_calls:
            st = "green" if tc.status == "ok" else "red"
            t.add_row(tc.name, json.dumps(tc.arguments), f"[{st}]{tc.status}[/]", str(tc.latency_ms), str(tc.attempts))
        console.print(t)
    c, h = r.confidence, r.human_review
    console.print(f"[bold]Confidence:[/] {c.level} ({c.score})  signals={c.signals}")
    console.print(f"[bold]Human review:[/] [{PRIORITY_STYLE[h.priority]}]{h.priority}[/]  "
                  f"coder attestation required={h.coder_attestation_required}")
    for reason in h.reasons:
        console.print(f"   - {reason}")
    v = r.verification
    console.print(f"[bold]Verification:[/] citations {v.citations_valid}/{v.citations_checked} valid, "
                  f"ungrounded codes={v.codes_ungrounded}, contradicted={v.codes_contradicted}, removed={v.codes_removed}, "
                  f"out-of-scope={v.out_of_scope_citations}, untrusted chunks={v.untrusted_content_chunks}")
    console.print("[bold]Pipeline:[/]")
    for step in r.pipeline_path:
        console.print(f"   → {step}")
    u = r.usage
    console.print(f"[dim]{u.model} · {u.llm_calls} LLM calls · {u.prompt_tokens}+{u.completion_tokens} tokens · "
                  f"repairs={u.schema_repairs} · ~${u.est_cost_usd} · {u.latency_ms} ms[/]")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="grounded_rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("query")
    a.add_argument("--patient", help="explicit patient_id scope, e.g. P-1001")
    a.add_argument("--prompt", default=None, help="v1 | v2")
    a.add_argument("--model", default=None)
    a.add_argument("--faults", default=None,
                   help="comma list: tool_timeout,tool_error,malformed_json,rate_limit,bad_citation")
    a.add_argument("--json", action="store_true", help="print raw schema-validated JSON")
    sub.add_parser("chunks")
    sub.add_parser("schema")
    args = p.parse_args(argv)

    if args.cmd == "schema":
        from .schema import ServiceResponse
        print(json.dumps(ServiceResponse.model_json_schema(), indent=2))
        return 0

    from .agent import GroundedRAGService
    svc = GroundedRAGService()
    if args.cmd == "chunks":
        t = Table(title=f"{len(svc.chunks)} chunks")
        for col in ("chunk_id", "section", "patient", "tokens≈", "text"):
            t.add_column(col)
        from .chunker import approx_tokens
        for c in svc.chunks:
            t.add_row(c.chunk_id, c.section, c.patient_id or "-", str(approx_tokens(c.text)), c.text[:70])
        console.print(t)
        return 0

    faults = {f.strip() for f in args.faults.split(",") if f.strip()} if args.faults is not None else None
    r = svc.query(args.query, patient_id=args.patient, prompt_version=args.prompt, faults=faults, model=args.model)
    if args.json:
        print(r.model_dump_json(indent=2))
    else:
        render(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
