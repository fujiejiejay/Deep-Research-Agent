"""把偏好和历史证据线索补充到调研简报。"""

from langgraph.runtime import Runtime

from ...adapters.providers import ProviderError
from ...persistence.runs import now, replace
from ...services.execution import Execution, StopResearch
from ..state import GraphState


def recall_memory(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    record = ctx.read()
    brief = record.run.brief
    preferences = ctx.memory.get_preferences(ctx.owner_id)
    # 已在执行的计划继续沿用本轮开始时确认的范围。
    if preferences and not record.plans:
        scope = brief.scope
        if not scope.regions and preferences.preferred_regions:
            scope = replace(scope, regions=preferences.preferred_regions)
        brief = replace(brief, scope=scope, report_language=brief.report_language or preferences.report_language)
    if record.source_mode in {"kb", "library"}:
        def clear(current):
            current.recall = []
            current.run = replace(current.run, brief=brief)
        ctx.change(clear, "memory", message="仅知识库模式不召回联网线索", count=0)
        return {}
    try:
        embedding = ctx.embedding(brief.question)
    except (ProviderError, StopResearch):
        embedding = None
    # Historical web evidence is a discovery lead, not an uploaded-document knowledge base.
    remembered = ctx.memory.search(ctx.owner_id, brief.question, embedding)
    leads = []
    for item in remembered:
        if item.snapshot.url.host == 'kb.local' or item.snapshot.kind.value == 'user_provided':
            continue
        if item.memory.review_after and item.memory.review_after <= now():
            continue
        if brief.scope.regions and item.memory.scope.regions and not set(brief.scope.regions).intersection(item.memory.scope.regions):
            continue
        expired = item.memory.review_after is not None and item.memory.review_after <= now()
        leads.append(
            f"{item.snapshot.title} | {item.snapshot.url} | "
            f"查阅 {item.snapshot.retrieved_at.date()} | {'已到复核期' if expired else '可重新核对'} | {item.claim}"
        )

    def store(record):
        record.recall = leads
        record.run = replace(record.run, brief=brief)

    # A recalled source is a lead. The current run takes its own evidence snapshot.
    ctx.change(store, "memory", message="已召回历史调研线索", count=len(leads))
    return {}
