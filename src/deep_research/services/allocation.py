"""Task boundaries and bounded sharing of run-local research, without classifier calls."""
from uuid import UUID
from ..persistence.records import RunRecord
from ..domain.task import ResearchTask
from ..persistence.memory import terms
from .sources import normalized_query


def contract(task: ResearchTask) -> dict:
    return {'responsibility': task.responsibility or task.question, 'exclusions': task.exclusions,
            'deliverable': task.deliverable or task.completion_condition}


def peer_findings(record: RunRecord, task: ResearchTask, source_ids: set[UUID] | None = None, limit: int = 6) -> list[dict]:
    """Candidates remain candidates; sharing never promotes them to verified claims."""
    query = terms(task.question + ' ' + task.responsibility)
    candidates = {}
    texts = {}
    for aid, note in record.notebooks.items():
        other = record.attempts[aid].task_id
        if other == task.id or record.task_dispositions.get(other) == 'removed': continue
        for finding in note.findings:
            if len(finding.text) > 1200 or len(finding.evidence_ids) > 3: continue
            evidence = [record.evidence[key] for key in finding.evidence_ids]
            if source_ids is not None and not any(e.snapshot_id in source_ids for e in evidence): continue
            if not _quotes_match(record, evidence, texts): continue
            candidates[finding.id] = {'id': str(finding.id), 'task_id': str(other), 'text': finding.text,
                'evidence_ids': list(map(str, finding.evidence_ids)),
                'quotes': [e.quote for e in evidence], 'status': 'candidate',
                'score': len(query & terms(finding.text + ' ' + record.tasks[other].question))}
    selected = sorted(candidates.values(), key=lambda item: (-item['score'], item['id']))[:limit]
    return [{key: value for key, value in row.items() if key != 'score'} for row in selected]


def _quotes_match(record: RunRecord, evidence, texts: dict) -> bool:
    for item in evidence:
        if item.snapshot_id not in texts:
            texts[item.snapshot_id] = record.texts.get(item.snapshot_id, '')
        if texts[item.snapshot_id][item.start_offset:item.end_offset] != item.quote:
            return False
    return True


def allocation_notes(tasks: list[ResearchTask]) -> tuple[str, ...]:
    notes = []
    for index, first in enumerate(tasks):
        for second in tasks[index + 1:]:
            if normalized_query(first.question) == normalized_query(second.question):
                notes.append(f'研究问题相同但任务边界不同，请核对：{first.question}；{second.question}')
            elif {normalized_query(q) for q in first.initial_queries} & {normalized_query(q) for q in second.initial_queries}:
                notes.append(f'两个任务共享检索词，检索结果会复用；请确认研究边界：{first.question}；{second.question}')
    return tuple(notes[:8])
