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
    "人形机器人产业链有哪些关键技术和投资趋势？",
    "基于官方文档比较 PostgreSQL 和 Elasticsearch 的全文检索能力与运维成本",
    "近三年联邦持续学习有哪些代表性研究？比较实验设计与局限。",
    "分析 Attention Is All You Need 论文的实验、贡献和局限",
    "对比三款主流编程工具的公开套餐、功能和适用场景",
    "核查说法：首届现代奥运会于1900年在巴黎举行。请追溯原始资料。",
    "远程办公如何影响团队协作？请提供可核查来源。",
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
        "research_mode": args.mode,
        "research_skill": "auto",
        "review_plan": False,
        "budget": {
            "max_search_calls": args.max_searches,
            "max_elapsed_seconds": args.max_elapsed,
            "max_parallel_tasks": args.max_parallel,
            "max_replans": args.max_replans,
            "max_model_calls": args.max_model_calls,
        },
    })
    if status not in (200, 202):
        return {"question": question, "status": f"submit-{status}", "error": str(created)[:200]}

    run_id = created["id"]
    detail = None
    while time.monotonic() - started <= args.timeout:
        status, detail = call(base, "/api/runs/" + run_id)
        if status != 200:
            detail = None
        elif detail["run"]["status"] in TERMINAL:
            break
        time.sleep(args.interval)
    wall = round(time.monotonic() - started, 1)
    if detail is None or detail.get("run", {}).get("status") not in TERMINAL:
        return {"question": question, "run_id": run_id, "status": "timeout", "wall_seconds": wall}

    status, report_payload = call(base, "/api/runs/" + run_id + "/report")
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
        "model_calls": detail.get("diagnostics", {}).get("model_calls"),
        "mode": detail.get("mode_selected"),
        "skill": detail.get("skill_selected"),
        "plan_seconds": usage.get("stages", {}).get("plan", {}).get("seconds"),
        "model_wait_sum": sum(s["wait_seconds"] for s in usage.get("stages", {}).values()),
        "http_seconds_sum": sum(s["http_seconds"] for s in usage.get("stages", {}).values()),
        "covered": detail.get("question_coverage", {}).get("covered"),
        "required": detail.get("question_coverage", {}).get("total"),
        "narrative": bool(narrative),
        "verification": (report or {}).get("verification"),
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
    parser.add_argument("--mode", choices=["quick","standard","deep","auto"], default="quick")
    parser.add_argument("--max-replans", type=int, default=1)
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
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {output.with_suffix('.json')} and {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
