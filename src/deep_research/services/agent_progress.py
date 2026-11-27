"""Measure evidence and requirement deltas rather than repeated finding identifiers."""
from hashlib import sha256
from uuid import UUID
from ..domain.task import AgentProgress
from ..persistence.records import RunRecord
from .evidence import gaps_for
from .sources import document_identity


def evidence_key(record: RunRecord, evidence_id: UUID) -> str:
    evidence = record.evidence[evidence_id]
    source = record.snapshots[evidence.snapshot_id]
    document = source.document_id or document_identity(str(source.url), source.title)
    quote = ' '.join(evidence.quote.split())
    return sha256((document + '\n' + quote).encode()).hexdigest()


def initialize_progress(record: RunRecord, task_id: UUID, attempt_id: UUID) -> None:
    note = record.notebooks[attempt_id]
    if note.progress_initialized: return
    previous = [n for aid, n in record.notebooks.items() if aid != attempt_id]
    note.baseline_evidence = sorted({evidence_key(record, eid) for n in previous for f in n.findings for eid in f.evidence_ids})
    note.baseline_documents = sorted({s.document_id or document_identity(str(s.url), s.title) for s in record.snapshots.values()})
    missing = {gap.requirement_key for gap in gaps_for(record, task_id, verified=False)}
    note.baseline_covered = [r.key for r in record.tasks[task_id].requirements if r.key not in missing]
    note.progress_initialized = True


def record_progress(record: RunRecord, task_id: UUID, attempt_id: UUID, step: int) -> AgentProgress:
    initialize_progress(record, task_id, attempt_id)
    note = record.notebooks[attempt_id]
    existing = next((row for row in note.progress if row.step == step), None)
    if existing: return existing
    keys = {evidence_key(record, eid) for finding in note.findings for eid in finding.evidence_ids}
    documents = {record.snapshots[sid].document_id or document_identity(str(record.snapshots[sid].url), record.snapshots[sid].title)
                 for sid in note.snapshot_ids}
    missing = {gap.requirement_key for gap in gaps_for(record, task_id, verified=False)}
    covered = {r.key for r in record.tasks[task_id].requirements if r.key not in missing}
    new_evidence = len(keys - set(note.baseline_evidence))
    resolved = len(covered - set(note.baseline_covered))
    row = AgentProgress(step=step, new_sources=len(documents - set(note.baseline_documents)),
                        new_evidence=new_evidence, resolved_requirements=resolved, gain=new_evidence + resolved)
    note.progress.append(row)
    note.baseline_evidence = sorted(set(note.baseline_evidence) | keys)
    note.baseline_documents = sorted(set(note.baseline_documents) | documents)
    note.baseline_covered = sorted(covered)
    return row


def verified_signature(record: RunRecord) -> str:
    accepted = sorted({evidence_key(record, link.evidence_id) for claim in record.claims.values()
                       if claim.verdict.value == 'supported' for link in claim.evidence if link.relation.value == 'supports'})
    coverage = []
    for task in record.tasks.values():
        if not task.required or task.parent_task_id or record.task_dispositions.get(task.id)=='removed': continue
        missing = {g.requirement_key for g in gaps_for(record,task.id,verified=True)}
        coverage.extend((str(task.id),r.key) for r in task.requirements if r.required and r.key not in missing)
    coverage.sort()
    return sha256(repr((accepted, coverage)).encode()).hexdigest()
