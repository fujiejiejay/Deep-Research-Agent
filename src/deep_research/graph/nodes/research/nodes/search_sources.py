"""调用搜索服务并保存当前尝试的查询记录。"""

from uuid import UUID

from langgraph.runtime import Runtime

from .....services.execution import Execution
from .....services.sources import normalized_query
from .....persistence.records import SearchHit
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
    if strategy == 'read_more':
        ids = list(dict.fromkeys(sid for aid, note in current.notebooks.items()
                   if current.attempts[aid].task_id == UUID(state['task_id']) for sid in note.snapshot_ids))
        ids = ids[-4:]
        query = f'[阅读正文第{state["round"]}轮] {query}'
    else:
        ids = current.search_cache.get(normalized_query(query), [])
    if ids:
        hits = [SearchHit.from_snapshot(current.snapshots[key],current.texts[key]) for key in ids]
    else:
        hits = [] if normalized_query(query) in {normalized_query(q) for q in existing.queries} else ctx.search(attempt_id, query)

    def record_hits(record):
        if ids: record.retrieval_reuses += 1
        note = record.notebooks[attempt_id]
        note.queries.append(query)
        note.hits = hits

    ctx.change(record_hits, "search", message="研究 Agent 已完成一轮检索",
               task_id=state["task_id"], query=query, count=len(hits))
    return {}
