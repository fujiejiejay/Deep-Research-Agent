"""返回已发布报告、原文引用详情和 Markdown 附件。"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse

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
    return {"report": record.report, "claims": claims, "citations": citations, "markdown": record.markdown}


@router.get("/{run_id}/report.md")
def download(run_id: UUID, app: App, owner_id: Owner):
    record = app.runs.get(run_id, owner_id)
    if not record.report or not record.report.published_at:
        raise HTTPException(status_code=404, detail="报告尚未发布")
    if not report_has_results(record):raise HTTPException(status_code=409,detail='尚无通过核验的调研结论，暂不能导出调研报告')
    return PlainTextResponse(record.markdown or "", media_type="text/markdown", headers={
        "Content-Disposition": f'attachment; filename="research-{run_id}.md"',
    })
