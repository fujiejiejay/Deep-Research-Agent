"""发布报告、更新运行终态，并归档可复用的证据。"""

from datetime import timedelta
from uuid import uuid5

from langgraph.runtime import Runtime

from ...adapters.providers import ProviderError
from ...domain.evidence import ClaimVerdict, EvidenceRelation
from ...domain.memory import EvidenceMemory
from ...domain.report import ReportCoverage
from ...domain.run import RunStatus
from ...persistence.records import ArchivedEvidence
from ...persistence.runs import now, replace
from ...services.execution import Execution, StopResearch
from ...services.reports import render_markdown
from ..state import GraphState


def publish_report(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    if ctx.defer_rate_limits and ctx._model_failure is not None:
        return {}  # The worker decides durable recovery before emitting a terminal event.
    record = ctx.read()
    # 只有核验通过且仍能定位原文的支持证据进入长期记忆。
    pending = []
    if record.report and not record.cancel_requested and record.source_mode == "web":
        archived_ids = set()
        texts = record.texts
        for claim in record.claims.values():
            if claim.verdict != ClaimVerdict.SUPPORTED:
                continue
            for link in claim.evidence:
                if link.relation != EvidenceRelation.SUPPORTS or link.evidence_id in archived_ids:
                    continue
                evidence = record.evidence[link.evidence_id]
                snapshot = record.snapshots[evidence.snapshot_id]
                if texts.get(str(snapshot.id), '')[evidence.start_offset:evidence.end_offset] != evidence.quote:
                    continue
                archived_ids.add(evidence.id)
                if snapshot.kind.value == 'user_provided' or snapshot.url.host == 'kb.local':
                    continue
                moment = now()
                memory = EvidenceMemory(
                    id=uuid5(ctx.owner_id, str(evidence.id)), owner_id=ctx.owner_id, claim_id=claim.id,
                    evidence_id=evidence.id, scope=record.run.brief.scope, verified_at=moment,
                    run_id=ctx.run_id, conversation_id=record.conversation_id or ctx.run_id,
                    review_after=moment + timedelta(days=30),
                )
                try:
                    vector = ctx.embedding(claim.text + " " + evidence.quote)
                except (ProviderError, StopResearch):
                    vector = None
                pending.append((ArchivedEvidence(memory=memory, snapshot=snapshot, quote=evidence.quote, claim=claim.text), vector))

    def finish(current):
        if current.cancel_requested:
            current.run = replace(current.run, status=RunStatus.CANCELLED)
            return
        if current.report:
            current.report = replace(current.report, published_at=now(), markdown_ref=f"run:{ctx.run_id}:markdown")
            current.markdown = render_markdown(current, current.report)
        if current.report and current.report.coverage == ReportCoverage.COMPLETE:
            status = RunStatus.COMPLETED
        elif current.report:
            status = RunStatus.PARTIAL
        else:
            status = RunStatus.FAILED
        current.run = replace(current.run, status=status)

    event = {"message": "已保存调研结果" if record.report else "未形成有效调研结果，资料和失败进度已保存"}

    def archive(tx, current):
        if current.cancel_requested:
            event["message"] = "任务已取消，未发布新报告"
            return
        for item, vector in pending:
            ctx.memory.archive(item, vector, transaction=tx)

    ctx.runs.change(ctx.run_id, ctx.owner_id, finish, lease=ctx.lease,
                    event=("finished", event), commit_effect=archive)
    return {}
