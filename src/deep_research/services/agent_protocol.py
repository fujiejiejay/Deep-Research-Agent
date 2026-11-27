"""Typed, idempotent Agent handoffs and help requests on the durable run ledger."""
from uuid import UUID, uuid5
from ..domain.task import AgentHandoff, AgentMessage
from ..persistence.records import RunRecord
from ..persistence.runs import now, replace
from .evidence import gaps_for


def post_message(record: RunRecord, message: AgentMessage) -> None:
    if any(item.id == message.id for item in record.agent_messages): return
    record.agent_messages.append(message)
    if len(record.agent_messages) > 256:
        handled = [item for item in record.agent_messages if item.handled]
        pending = [item for item in record.agent_messages if not item.handled]
        record.agent_messages = (handled[-max(0, 256-len(pending)):] if len(pending) < 256 else []) + pending[-256:]


def make_handoff(record: RunRecord, attempt_id: UUID, *, reviewed: bool = False) -> AgentHandoff:
    attempt = record.attempts[attempt_id]
    note = record.notebooks[attempt_id]
    findings = {f.id:f for aid, notebook in record.notebooks.items()
                if record.attempts[aid].task_id == attempt.task_id for f in notebook.findings}
    gaps = gaps_for(record, attempt.task_id, verified=reviewed)
    result = record.results.get(attempt_id)
    state = 'partial'
    if record.cancel_requested or record.task_dispositions.get(attempt.task_id) == 'stopped': state = 'cancelled'
    elif attempt.status.value == 'failed': state = 'failed'
    elif note.help_request or (result and result.stop_reason.value == 'needs_help'): state = 'needs_help'
    elif reviewed and not gaps and findings: state = 'accepted'
    summary = '\n'.join(f.text for f in list(findings.values())[:4])[:2000]
    if not summary: summary = '本次尝试未取得可交付的候选发现'
    return AgentHandoff(state=state, summary=summary, missing_requirements=tuple(g.description for g in gaps),
        evidence_ids=tuple(dict.fromkeys(eid for f in findings.values() for eid in f.evidence_ids))[:64],
        recommendation=(note.help_request or (attempt.error.message if attempt.error else '')
                        or ('交付已验收，可用于后续任务' if state == 'accepted' else '根据缺口补充资料、调整策略或由总控处理'))[:1200],
        reviewed_at=now() if reviewed else None)


def accept_handoff(record: RunRecord, attempt_id: UUID) -> None:
    result = record.results.get(attempt_id)
    if result is None: return
    handoff = make_handoff(record, attempt_id, reviewed=True)
    record.results[attempt_id] = replace(result, handoff=handoff)
    attempt = record.attempts[attempt_id]
    post_message(record, AgentMessage(id=uuid5(attempt_id, 'handoff'), sender_task_id=attempt.task_id,
        attempt_id=attempt_id, kind='handoff', content=(handoff.state + '：' + handoff.summary)[:2000], created_at=now(), handled=True))
    if handoff.state == 'accepted':
        incoming = [m for m in record.agent_messages if m.receiver_task_id == attempt.task_id and m.kind == 'help' and not m.handled]
        for request in incoming:
            post_message(record, AgentMessage(id=uuid5(request.id,'response:'+str(attempt_id)),sender_task_id=attempt.task_id,
                receiver_task_id=request.sender_task_id,attempt_id=attempt_id,kind='handoff',
                content=('协助结果：'+handoff.summary)[:2000],created_at=now()))
        ids = {m.id for m in incoming}
        record.agent_messages = [replace(m,handled=True) if m.id in ids else m for m in record.agent_messages]
