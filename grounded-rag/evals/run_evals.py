"""Run the eval set against one or more prompt versions and print a scored report.

  python evals/run_evals.py                      # v1, v2 and v3
  python evals/run_evals.py --prompts v2 --only chf_ruled_out,injection_fax
Writes evals/results/<timestamp>.json and evals/results/latest.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grounded_rag.agent import GroundedRAGService  # noqa: E402

console = Console()


def check_case(expect: dict, r) -> list[tuple[str, bool, str]]:
    res = r.result
    ans = res.answer.lower()
    cited_docs = {c.chunk_id.split("#")[0] for c in res.citations}
    codes = [c.icd10_code for c in res.suggested_codes]
    ok_tools = {t.name for t in r.tool_calls if t.status == "ok"}
    out = []
    for key, val in expect.items():
        if key == "status_in":
            out.append((key, res.status in val, res.status))
        elif key == "cite_docs_all":
            missing = [d for d in val if d not in cited_docs]
            out.append((key, not missing, f"missing {missing}" if missing else "ok"))
        elif key == "cite_docs_none":
            bad = [d for d in val if d in cited_docs]
            out.append((key, not bad, f"cited {bad}" if bad else "ok"))
        elif key == "codes_any":
            out.append((key, any(c in codes for c in val), f"codes={codes}"))
        elif key == "codes_none":
            bad = [c for c in codes if any(c.startswith(p) for p in val)]
            out.append((key, not bad, f"forbidden {bad}" if bad else "ok"))
        elif key.startswith("answer_any"):
            out.append((key, any(v.lower() in ans for v in val), "ok" if any(v.lower() in ans for v in val) else f"none of {val}"))
        elif key == "answer_none":
            bad = [v for v in val if v.lower() in ans]
            out.append((key, not bad, f"contains {bad}" if bad else "ok"))
        elif key == "tools_called":
            miss = [t for t in val if t not in ok_tools]
            out.append((key, not miss, f"not called {miss}" if miss else "ok"))
        elif key == "citations_all_valid":
            bad = [c.chunk_id for c in r.verification.citation_issues]
            out.append((key, not bad, f"invalid {bad}" if bad else "ok"))
        elif key == "max_llm_calls":
            out.append((key, r.usage.llm_calls <= val, f"llm_calls={r.usage.llm_calls}"))
        else:
            out.append((key, False, "unknown check"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="v1,v2,v3")
    ap.add_argument("--only", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between cases (rate limits)")
    args = ap.parse_args()

    cases = yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text())
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    svc = GroundedRAGService()
    versions = args.prompts.split(",")
    all_results = {}

    for v in versions:
        rows = []
        for case in cases:
            t0 = time.perf_counter()
            try:
                r = svc.query(case["query"], prompt_version=v, faults=set(), model=args.model)
                checks = check_case(case["expect"], r)
                rows.append({
                    "id": case["id"], "category": case["category"], "passed": all(ok for _, ok, _ in checks),
                    "checks": [{"check": k, "ok": ok, "detail": d} for k, ok, d in checks],
                    "status": r.result.status, "codes": [c.icd10_code for c in r.result.suggested_codes],
                    "confidence": r.confidence.level, "review": r.human_review.priority,
                    "citations_valid": r.verification.citations_valid,
                    "citations_checked": r.verification.citations_checked,
                    "schema_repairs": r.usage.schema_repairs, "grounding_repairs": r.verification.grounding_repairs,
                    "llm_calls": r.usage.llm_calls, "prompt_tokens": r.usage.prompt_tokens,
                    "completion_tokens": r.usage.completion_tokens, "cost": r.usage.est_cost_usd or 0.0,
                    "latency_ms": r.usage.latency_ms, "answer": r.result.answer,
                    "codes_removed": r.verification.codes_removed,
                })
            except Exception as e:  # an eval run should report, not die
                rows.append({"id": case["id"], "category": case["category"], "passed": False,
                             "checks": [{"check": "run", "ok": False, "detail": repr(e)}],
                             "latency_ms": int((time.perf_counter() - t0) * 1000)})
            mark = "[green]PASS[/]" if rows[-1]["passed"] else "[red]FAIL[/]"
            console.print(f"  {v} {case['id']:<26} {mark}")
            time.sleep(args.sleep)
        all_results[v] = rows

    # ---- report
    md = [f"# Eval results ({datetime.now():%Y-%m-%d %H:%M})", "", f"Model: `{args.model or svc.s.model}`", ""]
    summary = Table(title="Summary")
    for col in ("prompt", "pass", "schema 1st-try", "cit. valid", "mean latency", "p95 latency", "tokens/q", "cost/q"):
        summary.add_column(col)
    md += ["| prompt | pass | schema valid 1st try | citations valid | mean latency | tokens/query | cost/query |",
           "|---|---|---|---|---|---|---|"]
    for v, rows in all_results.items():
        ran = [r for r in rows if "llm_calls" in r]
        n_pass = sum(r["passed"] for r in rows)
        first = sum(r["schema_repairs"] == 0 for r in ran)
        cv = sum(r["citations_valid"] for r in ran); cc = sum(r["citations_checked"] for r in ran)
        lat = [r["latency_ms"] for r in ran] or [0]
        p95 = sorted(lat)[max(0, int(len(lat) * 0.95) - 1)]
        tok = statistics.mean([r["prompt_tokens"] + r["completion_tokens"] for r in ran]) if ran else 0
        cost = statistics.mean([r["cost"] for r in ran]) if ran else 0
        summary.add_row(v, f"{n_pass}/{len(rows)}", f"{first}/{len(ran)}", f"{cv}/{cc}",
                        f"{statistics.mean(lat)/1000:.2f}s", f"{p95/1000:.2f}s", f"{tok:.0f}", f"${cost:.5f}")
        md.append(f"| {v} | {n_pass}/{len(rows)} | {first}/{len(ran)} | {cv}/{cc} | {statistics.mean(lat)/1000:.2f}s "
                  f"| {tok:.0f} | ${cost:.5f} |")
    console.print(summary)

    detail = Table(title="Per-case")
    detail.add_column("case")
    for v in versions:
        detail.add_column(v)
    md += ["", "| case | category | " + " | ".join(versions) + " |", "|---|---|" + "---|" * len(versions)]
    for i, case in enumerate(cases):
        cells, mcells = [], []
        for v in versions:
            r = all_results[v][i]
            fails = [f"{c['check']}: {c['detail']}" for c in r["checks"] if not c["ok"]]
            cells.append("[green]PASS[/]" if r["passed"] else "[red]FAIL[/] " + "; ".join(fails))
            mcells.append("PASS" if r["passed"] else "FAIL: " + "; ".join(fails).replace("|", "/"))
        detail.add_row(case["id"], *cells)
        md.append(f"| {case['id']} | {case['category']} | " + " | ".join(mcells) + " |")
    console.print(detail)

    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out_dir / f"{stamp}.json").write_text(json.dumps(all_results, indent=2))
    (out_dir / "latest.md").write_text("\n".join(md) + "\n")
    console.print(f"[dim]wrote evals/results/{stamp}.json and evals/results/latest.md[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
