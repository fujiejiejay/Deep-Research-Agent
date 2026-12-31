"""调用搜索服务并保存当前尝试的查询记录；搜索原文暂存到来源正文表，不进入 payload。"""

from uuid import UUID

from langgraph.runtime import Runtime

from .....persistence.records import SearchHit
from .....services.agent_context import saved_hit
from .....services.execution import Execution
from .....services.sources import normalized_query, source_snapshot_id
from ..state import ResearchState


def search_sources(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    attempt_id = UUID(state["attempt_id"])
    query = state["query"]
    current = ctx.read()
    existing = current.notebooks[attempt_id]
    # A resumed graph step can reuse search hits already committed for this round.
    if len(existing.queries) >= state["round"]:
        return {}
    # 重复查询直接交由后面的停止判断处理。
    strategy = current.follow_up_strategies.get(UUID(state['task_id']), 'new_sources')
    if strategy == 'read_more' and state['round'] == 1:
        ids = list(dict.fromkeys(sid for aid, note in current.notebooks.items()
                   if current.attempts[aid].task_id == UUID(state['task_id']) for sid in note.snapshot_ids))
        ids = ids[-4:]
        query = f'[阅读正文第{state["round"]}轮] {query}'
    else:
        ids = current.search_cache.get(normalized_query(query), [])
    staged = {}
    if ids:
        hits = [saved_hit(current, key) for key in ids]
    else:
        hits = [] if normalized_query(query) in {normalized_query(q) for q in existing.queries} else ctx.search(attempt_id, query)
        # 搜索返回的正文按快照 ID 暂存，由 read_sources 生成快照后继续引用同一份正文。
        for hit in hits:
            if hit.text.strip():
                staged[source_snapshot_id(current.run.id, hit.url, hit.text)] = hit.text.strip()
    metadata = []
    for hit in hits:
        snapshot_id = hit.snapshot_id
        if snapshot_id is None and hit.text.strip():
            snapshot_id = source_snapshot_id(current.run.id, hit.url, hit.text)
        metadata.append(SearchHit(url=hit.url, title=hit.title, published_on=hit.published_on, snapshot_id=snapshot_id))

    def record_hits(record):
        if ids: record.retrieval_reuses += 1
        note = record.notebooks[attempt_id]
        note.queries.append(query)
        note.hits = metadata
        if staged: record.texts.update(staged)

    ctx.change(record_hits, "search", message="研究 Agent 已完成一轮检索",
               task_id=state["task_id"], query=query, count=len(hits))
    return {}
