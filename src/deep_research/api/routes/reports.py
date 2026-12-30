"""返回已发布报告、原文引用详情和 Markdown 附件。"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse, Response

from ...bootstrap import Application
from ..dependencies import application, owner
from ...services.reports import report_claim_ids, report_has_results


router = APIRouter(prefix="/api/runs", tags=["reports"])
App = Annotated[Application, Depends(application)]
Owner = Annotated[UUID, Depends(owner)]


@router.get("/{run_id}/report")
def report(run_id: UUID, app: App, owner_id: Owner):
    record = app.runs.get(run_id, owner_id)
    if not record.report or not record.report.published_at:
        raise HTTPException(status_code=404, detail="报告尚未发布")
    if not report_has_results(record):raise HTTPException(status_code=409,detail='尚无通过核验的调研结论；已保存来源和候选发现，请恢复服务后续跑')
    claims = {}
    # 按报告的结论收集实际引用过的来源，供网页按需打开；叙述正文的段落同样计入。
    citations = {}
    for key in report_claim_ids(record.report):
        claim = record.claims.get(key)
        if claim is None:
            continue
        claims[key] = claim
        for link in claim.evidence:
            evidence = record.evidence[link.evidence_id]
            citations[evidence.id] = {
                "evidence": evidence,
                "source": record.snapshots[evidence.snapshot_id],
            }
    with app.database.transaction() as tx:
        versions = tx.run("SELECT cycle,published_at,verification FROM research_publications "
                          "WHERE run_id=? ORDER BY cycle DESC", (str(run_id),)).fetchall()
    quality = {"claims": len(claims), "sources": len({str(c["source"].url) for c in citations.values()}),
               "disputed": sum(c.verdict.value == "disputed" for c in claims.values()),
               "unanswered": len(record.report.unanswered_required_questions)}
    return {"research_skill": record.research_skill, "skill_selected": record.skill_selected,
            "research_mode": record.research_mode, "mode_selected": record.mode_selected,
            "deep_review": record.deep_review, "versions": [dict(v) for v in versions], "quality": quality, "report": record.report, "claims": claims, "citations": citations, "markdown": record.markdown}


@router.get("/{run_id}/report.md")
def download(run_id: UUID, app: App, owner_id: Owner):
    record = app.runs.get(run_id, owner_id)
    if not record.report or not record.report.published_at:
        raise HTTPException(status_code=404, detail="报告尚未发布")
    if not report_has_results(record):raise HTTPException(status_code=409,detail='尚无通过核验的调研结论，暂不能导出调研报告')
    return PlainTextResponse(record.markdown or "", media_type="text/markdown", headers={
        "Content-Disposition": f'attachment; filename="research-{run_id}.md"',
    })


@router.get("/{run_id}/versions/{cycle}")
def version(run_id: UUID, cycle: int, app: App, owner_id: Owner):
    with app.database.transaction() as tx:
        row = tx.run("SELECT p.markdown FROM research_publications p JOIN research_runs r ON r.id=p.run_id "
                     "WHERE r.owner_id=? AND r.id=? AND r.deleted_at IS NULL AND p.cycle=?",
                     (str(owner_id), str(run_id), cycle)).fetchone()
    if not row:
        raise HTTPException(404, "版本不存在")
    return PlainTextResponse(row["markdown"])


@router.get("/{run_id}/report.docx")
def word(run_id: UUID, app: App, owner_id: Owner):
    import re
    from io import BytesIO
    from docx import Document
    content = download(run_id, app, owner_id).body.decode("utf-8")
    document = Document()
    for line in content.splitlines():
        line = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", line).replace("**", "")
        if line.startswith("# "):
            document.add_heading(line[2:], 0)
        elif line.startswith("## "):
            document.add_heading(line[3:], 1)
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        elif line.strip():
            document.add_paragraph(line)
    stream = BytesIO()
    document.save(stream)
    return Response(stream.getvalue(),
                    media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="research-{run_id}.docx"'})
