"""Expose only a bounded catalogue of available run-local sources to a subagent."""
from uuid import UUID
from ..domain.task import ResearchTask
from ..persistence.records import RunRecord, SearchHit
from ..persistence.memory import terms
from .sources import select_passages


def source_options(record: RunRecord, task: ResearchTask, limit: int = 12) -> list[dict]:
    read = {key for aid, note in record.notebooks.items() if record.attempts[aid].task_id == task.id for key in note.passages_read}
    query = task.question + ' ' + task.responsibility
    words = terms(query)
    texts = record.texts.previews()
    rows = []
    for source in record.snapshots.values():
        text = texts.get(str(source.id), '')
        if not text: continue
        unread = True
        rows.append({'id': str(source.id), 'title': source.title, 'unread': unread,
                     'published_on':str(source.published_on or ''),
                     'score': len(words & terms(source.title + ' ' + text[:1200]))})
    rows.sort(key=lambda row: (-row['score'], row['id']))
    rows = rows[:limit * 2]
    for row in rows:
        text = record.texts.get(row['id'], '')
        row['unread'] = bool(select_passages(text, query, read, row['id'], limit=1))
    rows.sort(key=lambda row: (-row['score'], not row['unread'], row['id']))
    return [{key: value for key, value in row.items() if key != 'score'} for row in rows[:limit]]


def saved_hit(record: RunRecord, source_id: UUID) -> SearchHit:
    """笔记只保存指向快照的轻量元数据；正文由来源正文表按 snapshot_id 提供。"""
    source = record.snapshots[source_id]
    return SearchHit(url=str(source.url), title=source.title, published_on=source.published_on, snapshot_id=source_id)
