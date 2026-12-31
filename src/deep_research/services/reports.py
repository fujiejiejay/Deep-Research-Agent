"""从已经核验的结论组装报告，并渲染可下载的 Markdown。"""

import re
from html import escape
from uuid import uuid5

from ..domain.evidence import ClaimKind, ClaimVerdict
from ..domain.report import (ReportBlock, ReportCoverage, ReportSection, ReportSectionKind, ResearchReport)
from ..persistence.records import RunRecord
from ..persistence.runs import now
from .evidence import gaps_for


def report_claim_ids(report: ResearchReport) -> list:
    """All claim IDs referenced by either the narrative or the legacy sections."""
    ids = []
    for section in report.sections:
        ids.extend(section.claim_ids)
    if report.narrative:
        for block in report.narrative.summary:
            ids.extend(block.claim_ids)
        for section in report.narrative.sections:
            for block in section.blocks:
                ids.extend(block.claim_ids)
        for block in report.narrative.conclusion:
            ids.extend(block.claim_ids)
    return list(dict.fromkeys(ids))


def _requirement_question(description: str) -> str:
    marker = "；必答事项："
    return description.rsplit(marker, 1)[-1].rsplit("；父任务要求：", 1)[-1].strip()


def _claim_label(claim) -> str:
    if claim.verdict == ClaimVerdict.DISPUTED:
        return "有争议 · "
    if claim.verdict == ClaimVerdict.INSUFFICIENT:
        return "未达取证要求 · " if claim.evidence else "证据不足 · "
    return ""


def coverage_rows(record):
    """Group parent and child checks by question. All required checks must pass."""
    rows = {}
    for task in record.tasks.values():
        if not task.required or record.task_dispositions.get(task.id) == "removed":
            continue
        gaps = {g.requirement_key for g in gaps_for(record, task.id, verified=True)}
        for requirement in task.requirements:
            if not requirement.required:
                continue
            question = _requirement_question(requirement.description)
            rows[question] = rows.get(question, True) and requirement.key not in gaps
    return rows


def research_stage(record):
    status = record.run.status.value
    if status != "running":
        return {"queued": "等待开始", "awaiting_plan": "确认计划", "awaiting_clarification": "等待补充信息",
                "completed": "已完成", "partial": "部分完成", "failed": "未完成", "cancelled": "已取消"}.get(status, "")
    if not record.run.brief:
        return "理解问题"
    if not record.plans:
        return "制定计划"
    purpose = next((c.purpose for c in reversed(record.model_calls) if c.status == "in_flight"), "")
    return {"verify": "核对证据", "synthesize": "综合分析", "replan": "安排补查",
            "compose": "撰写报告", "grounding": "复核引用", "final_review": "复核结论"}.get(
                purpose, "整理报告" if record.report else "收集资料")


def build_report(record: RunRecord) -> ResearchReport | None:
    if not record.plans:
        return None
    facts = tuple(claim.id for claim in record.claims.values()
                  if claim.kind == ClaimKind.FACT and claim.verdict == ClaimVerdict.SUPPORTED)
    analysis = tuple(claim.id for claim in record.claims.values()
                     if claim.kind == ClaimKind.INFERENCE and claim.verdict == ClaimVerdict.SUPPORTED)
    if not facts and not analysis:return None
    limitations = tuple(claim.id for claim in record.claims.values()
                        if claim.verdict != ClaimVerdict.SUPPORTED)
    unanswered = tuple(q for q, covered in coverage_rows(record).items() if not covered)
    disputed = any(record.claims[key].verdict == ClaimVerdict.DISPUTED for key in limitations)
    plan = record.plans[-1]
    coverage = ReportCoverage.PARTIAL if unanswered or disputed or not (facts or analysis) else ReportCoverage.COMPLETE
    language = record.run.brief.report_language or "zh"
    chinese = language.lower().startswith("zh") or "中文" in language
    titles = ("结论摘要", "分项发现", "分析判断", "冲突与局限") if chinese else (
        "Summary", "Findings", "Analysis", "Conflicts and limitations"
    )
    return ResearchReport(
        id=uuid5(record.run.id, f"report:{record.cycle}"), run_id=record.run.id, plan_version_id=plan.id,
        title=(record.run.brief.question if len(record.run.brief.question) <= 48 else record.run.user_question[:72]), created_at=now(), coverage=coverage,
        unanswered_required_questions=unanswered,
        sections=(
            ReportSection(kind=ReportSectionKind.SUMMARY, title=titles[0], claim_ids=(facts + analysis)[:4]),
            ReportSection(kind=ReportSectionKind.COMPARISON, title=titles[1], claim_ids=facts),
            ReportSection(kind=ReportSectionKind.ANALYSIS, title=titles[2], claim_ids=analysis),
            ReportSection(kind=ReportSectionKind.LIMITATIONS, title=titles[3], claim_ids=limitations),
        ),
    )


def report_has_results(record: RunRecord) -> bool:
    return bool(record.report and any(record.claims.get(key) and record.claims[key].verdict==ClaimVerdict.SUPPORTED
                for section in record.report.sections for key in section.claim_ids))


def research_diagnostics(record: RunRecord) -> dict:
    findings={f.id:f for note in record.notebooks.values() for f in note.findings}
    return {'has_results':report_has_results(record),'source_snapshots':len(record.snapshots),'candidate_findings':len(findings),
            'verified_claims':sum(c.verdict==ClaimVerdict.SUPPORTED for c in record.claims.values()),
            'model_calls':len(record.model_calls),'rate_limit_failures':sum('HTTP 429' in (c.error or '') for c in record.model_calls),
            'schema_failures':sum(c.status=='invalid' for c in record.model_calls),
            'failed_attempts':sum(a.status.value=='failed' for a in record.attempts.values()),
            'sources':[{'title':s.title,'url':str(s.url)} for s in list(record.snapshots.values())[:6]]}


def _text(value: str) -> str:
    cleaned = escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\\[\]*_\x60|!])", r"\\\1", cleaned)


def _citation_labels(record: RunRecord, claim_ids, displayed: dict) -> list[str]:
    labels = []
    for claim_id in claim_ids:
        claim = record.claims.get(claim_id)
        if claim is None:
            continue
        for link in claim.evidence:
            if link.evidence_id not in displayed:
                displayed[link.evidence_id] = len(displayed) + 1
            label = f"E{displayed[link.evidence_id]}"
            if link.relation.value == "contradicts":
                label += "（反驳）"
            if label not in labels:
                labels.append(label)
    return labels


def _block_lines(record: RunRecord, blocks: tuple[ReportBlock, ...], displayed: dict) -> list[str]:
    lines = []
    for block in blocks:
        labels = _citation_labels(record, block.claim_ids, displayed)
        suffix = f" **[{', '.join(labels)}]**" if labels else ""
        lines.extend([f"{_text(block.text)}{suffix}", ""])
    return lines


def _method_lines(record: RunRecord, report: ResearchReport) -> list[str]:
    brief = record.run.brief
    scope = brief.scope if brief else None
    if scope and (scope.from_date or scope.through_date):
        period = f"{scope.from_date or '不限'} 至 {scope.through_date or '不限'}"
    else:
        period = "不限"
    regions = "、".join(scope.regions) if scope and scope.regions else "不限"
    facts = sum(claim.kind == ClaimKind.FACT and claim.verdict == ClaimVerdict.SUPPORTED
                for claim in record.claims.values())
    analysis = sum(claim.kind == ClaimKind.INFERENCE and claim.verdict == ClaimVerdict.SUPPORTED
                   for claim in record.claims.values())
    tasks = len(record.plans[-1].task_ids) if record.plans else 0
    question = brief.question if brief else report.title
    return [
        "## 研究范围与方法", "",
        f"- 研究问题：{_text(question)}",
        f"- 时间范围：{_text(period)}",
        f"- 地区范围：{_text(regions)}",
        f"- 计划任务：{tasks} 个；来源快照：{len(record.snapshots)} 个；已核验结论：{facts + analysis} 条（事实 {facts}、分析 {analysis}）",
        "- 生成方式：正文只使用通过核验的结论；引用编号对应文末原文摘录，未核验的候选发现不进入报告。",
        "",
    ]


def render_markdown(record: RunRecord, report: ResearchReport) -> str:
    lines = [f"# {_text(report.title)}", "", f"**覆盖状态** {'完整' if report.coverage == ReportCoverage.COMPLETE else '部分完成'}", ""]
    quality = {"verified": "正文已复核", "rejected": "正文未通过复核，仅保留已核验结论",
               "unavailable": "正文复核不可用，仅保留已核验结论", "facts_only": "仅展示已核验结论"}
    if report.verification in quality:
        lines.extend(["**复核状态** " + quality[report.verification], ""])
    if record.skill_selected:
        from ..skills import label
        prefix = "自动 → " if record.research_skill == "auto" else ""
        lines.extend(["**研究方法** " + prefix + label(record.skill_selected), ""])
    if record.research_mode:
        from .research_modes import NAMES
        label = NAMES[record.research_mode]
        if record.research_mode == "auto":
            label += " → " + NAMES.get(record.mode_selected, "判断中")
        lines.extend(["**研究模式** " + label, ""])
        if record.deep_review:
            statuses = {"passed":"已通过", "incomplete":"仍有缺口", "unavailable":"未完成",
                        "supplement_verified":"补查已核验", "supplementing":"正在补查"}
            lines.extend(["**独立复核** " + statuses.get(record.deep_review.get("status"), "待完成"), ""])
    # 同一个证据在所有章节里共用一个引用编号。
    displayed = {}
    assumptions = [f"- {_text(item)}" for item in record.run.brief.assumptions] if record.run.brief else []
    if report.narrative:
        lines.extend(["## 摘要", "", *_block_lines(record, report.narrative.summary, displayed)])
        lines.extend(_method_lines(record, report))
        if assumptions:
            lines.extend(["## 调研假设", "", *assumptions, ""])
        for section in report.narrative.sections:
            lines.extend([f"## {_text(section.title)}", "", *_block_lines(record, section.blocks, displayed)])
        if report.narrative.conclusion:
            lines.extend(["## 结论", "", *_block_lines(record, report.narrative.conclusion, displayed)])
        limitations = next((section for section in report.sections
                            if section.kind == ReportSectionKind.LIMITATIONS), None)
        if limitations and limitations.claim_ids:
            lines.extend(["## 冲突与局限", ""])
            for claim_id in limitations.claim_ids:
                claim = record.claims.get(claim_id)
                if claim is None:
                    continue
                labels = _citation_labels(record, (claim.id,), displayed)
                prefix = _claim_label(claim)
                suffix = f" **[{', '.join(labels)}]**" if labels else ""
                lines.append(f"- {prefix}{_text(claim.text)}{suffix}")
            lines.append("")
    else:
        if assumptions:
            lines.extend(["## 调研假设", "", *assumptions, ""])
        topics = {
            finding.id: record.tasks[record.attempts[attempt_id].task_id].question
            for attempt_id, note in record.notebooks.items() for finding in note.findings
        }
        for section in report.sections:
            if not section.claim_ids:
                continue
            lines.extend([f"## {section.title}", ""])
            compare = section.kind == ReportSectionKind.COMPARISON and bool(section.claim_ids)
            if compare:
                lines.extend(["| 调研维度 | 已核验发现 | 引用 |", "| --- | --- | --- |"])
            for claim_id in section.claim_ids:
                claim = record.claims[claim_id]
                references = _citation_labels(record, (claim.id,), displayed)
                label = _claim_label(claim)
                if compare:
                    topic = next((topics[key] for key in claim.finding_ids if key in topics), "调研发现")
                    lines.append(f"| {_text(topic)} | {_text(claim.text)} | {', '.join(references)} |")
                else:
                    lines.append(f"- {label}{_text(claim.text)}" + (f" **[{', '.join(references)}]**" if references else ""))
            lines.append("")
    if report.unanswered_required_questions:
        lines.extend(["## 尚未充分回答的内容", "", *[f"- {_text(gap)}" for gap in report.unanswered_required_questions], ""])
    if record.issue:
        lines.extend(["## 执行说明", "", _text(record.issue), ""])
    lines.extend(["## 引用与原文", ""])
    for key, number in displayed.items():
        evidence = record.evidence[key]
        snapshot = record.snapshots[evidence.snapshot_id]
        lines.append(f"- **E{number}** [{_text(snapshot.title)}](<{snapshot.url}>) · 查阅 {snapshot.retrieved_at.date()}")
        lines.append(f"  - 原文：{_text(evidence.quote)}")
    return "\n".join(lines)

