"""Run a small live benchmark against a running API and emit reproducible metrics.

Start the API and a worker first:
    python -m uvicorn deep_research.api.app:app --port 8010
    python -m deep_research.worker --lane all

Then:
    python scripts/benchmark.py --base-url http://127.0.0.1:8010 \
        --questions 0,1,2 --max-searches 8 --max-elapsed 300
"""
import argparse
import csv
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

QUESTIONS = [
    "2026年宁德时代固态电池量产进展",
    "2026年中国低空经济政策进展",
    "2026年AI编程工具市场格局",
    "2026年预制菜行业监管与市场变化",
]
TERMINAL = {"completed", "partial", "failed", "cancelled"}


def call(base, path, method="GET", body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def citation_metrics(markdown):
    if not markdown:
        return 0, 0, 0.0
    body, marker, refs = markdown.partition("## 引用与原文")
    if not marker:
        body, marker, refs = markdown.partition("## References")
    labels = set(re.findall(r"E(\d+)", body))
    defined = set(re.findall(r"^- \*\*E(\d+)\*\*", refs, re.M))
    valid = len(labels & defined)
    return len(labels), len(defined), round(valid / len(labels) * 100, 1) if labels else 100.0


def run_one(base, question, args):
    started = time.monotonic()
    status, created = call(base, "/api/runs", "POST", {
        "question": question,
        "depth": "quick",
        "review_plan": False,
        "budget": {
            "max_search_calls": args.max_searches,
            "max_elapsed_seconds": args.max_elapsed,
            "max_parallel_tasks": args.max_parallel,
            "max_replans": 0,
            "max_model_calls": args.max_model_calls,
        },
    })
    if status not in (200, 202):
        return {"question": question, "status": f"submit-{status}", "error": str(created)[:200]}

    run_id = created["id"]
    detail = None
    while time.monotonic() - started <= args.timeout:
        status, detail = call(base, "/api/runs/" + run_id)
        if status == 200 and detail["run"]["status"] in TERMINAL:
            break
        time.sleep(args.interval)
    wall = round(time.monotonic() - started, 1)
    if detail is None or detail.get("run", {}).get("status") not in TERMINAL:
        return {"question": question, "run_id": run_id, "status": "timeout", "wall_seconds": wall}

    status, report_payload = call(base, "/api/runs/" + run_id + "/report")
    call_status, calls_payload = call(base, "/api/runs/" + run_id + "/calls")
    report = report_payload.get("report") if status == 200 and isinstance(report_payload, dict) else None
    claims = report_payload.get("claims", {}) if status == 200 and isinstance(report_payload, dict) else {}
    report_error = report_payload.get("detail", "") if isinstance(report_payload, dict) else str(report_payload)[:200]
    supported = [claim for claim in claims.values() if claim.get("verdict") == "supported"]
    narrative = (report or {}).get("narrative") or {}
    usage = detail.get("usage") or {}
    markdown = report_payload.get("markdown") or "" if status == 200 and isinstance(report_payload, dict) else ""
    citation_labels, citation_refs, citation_validity = citation_metrics(markdown)
    return {
        "run_id": run_id,
        "question": question,
        "status": detail["run"]["status"],
        "wall_seconds": wall,
        "active_seconds": round((detail.get("scheduling") or {}).get("active_seconds", 0), 1),
        "tokens": usage.get("tokens", 0),
        "searches": usage.get("searches", 0),
        "model_calls": len(calls_payload.get("calls", [])) if call_status == 200 else "",
        "supported": len(supported),
        "analysis": sum(claim.get("kind") == "inference" for claim in supported),
        "insufficient": sum(claim.get("verdict") == "insufficient" for claim in claims.values()),
        "citations": len(report_payload.get("citations", {})) if status == 200 else 0,
        "citation_labels": citation_labels,
        "citation_refs": citation_refs,
        "citation_validity": citation_validity,
        "report_chars": len(markdown),
        "sections": len(narrative.get("sections", [])) if narrative else len((report or {}).get("sections", [])),
        "unanswered": len((report or {}).get("unanswered_required_questions", [])),
        "error": report_error if status != 200 else "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--questions", default="0,1,2", help="comma-separated indexes into QUESTIONS")
    parser.add_argument("--max-searches", type=int, default=8)
    parser.add_argument("--max-elapsed", type=int, default=300)
    parser.add_argument("--max-model-calls", type=int, default=40)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--output", default="benchmark-results")
    args = parser.parse_args()

    indexes = [int(value) for value in args.questions.split(",") if value.strip()]
    rows = []
    for index in indexes:
        print(f"[{index}] {QUESTIONS[index]}", flush=True)
        row = run_one(args.base_url, QUESTIONS[index], args)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    output = Path(args.output)
    output.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {output.with_suffix('.json')} and {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
