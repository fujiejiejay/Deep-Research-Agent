"""Execute bounded local read/reuse/help/finish decisions from a research Agent."""
from uuid import UUID, uuid5
from langgraph.runtime import Runtime
from .....domain.task import AgentMessage, StopReason
from .....persistence.runs import now
from .....services.agent_context import saved_hit
from .....services.agent_protocol import post_message
from .....services.evidence import gaps_for
from .....services.execution import Execution
from ..state import ResearchState


def resume_agent(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    allowed = {'plan_query', 'search_sources', 'read_sources', 'extract_evidence', 'assess_progress',
               'prepare_read', 'prepare_reuse', 'request_help', 'finish_agent'}
    target = state.get('resume_node')
    return {'entry_node': target if target in allowed else 'plan_query', 'resume_node': None}


def prepare_read(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context; aid = UUID(state['attempt_id']); record = ctx.read()
    keys = [UUID(value) for value in state.get('source_ids', []) if UUID(value) in record.snapshots]
    def prepare(current):
        note = current.notebooks[aid]
        old = set(note.snapshot_ids)
        note.snapshot_ids = [key for key in note.snapshot_ids if key not in keys] + list(dict.fromkeys(keys))
        note.hits = [saved_hit(current, key) for key in keys]
        from .....persistence.runs import replace
        attempt = current.attempts[aid]
        current.attempts[aid] = replace(attempt, usage=replace(attempt.usage, pages_read=attempt.usage.pages_read + len(set(keys)-old)))
        current.retrieval_reuses += 1
    ctx.change(prepare, 'agent_read', message='研究 Agent 选择继续阅读已有正文', task_id=state['task_id'])
    return {}


def prepare_reuse(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    prepare_read(state, runtime)
    return {}


def request_help(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context; aid = UUID(state['attempt_id']); task_id = UUID(state['task_id'])
    reason = (state.get('decision_reason') or '现有资料不足，需要总控协调补充')[:1200]
    def send(record):
        record.notebooks[aid].help_request = reason
        decision = next((d for d in record.notebooks[aid].decisions if d.step == state.get('round',1)), None)
        receiver = decision.recipient_task_id if decision else None
        post_message(record, AgentMessage(id=uuid5(aid, 'help:' + str(state.get('round',1))), sender_task_id=task_id,
            receiver_task_id=receiver, attempt_id=aid, kind='help', content=reason, created_at=now()))
    ctx.change(send, 'agent_help', message='子任务请求协助，交由总控协调', task_id=str(task_id), reason=reason)
    return {'stop_reason': StopReason.NEEDS_HELP.value}


def finish_agent(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    record = runtime.context.read()
    task_id = UUID(state['task_id'])
    if record.cancel_requested or record.task_dispositions.get(task_id) == 'stopped': reason = StopReason.CANCELLED
    elif not gaps_for(record, task_id, verified=False): reason = StopReason.REQUIREMENTS_MET
    elif record.charged_searches >= record.run.budget.max_search_calls: reason = StopReason.BUDGET_EXHAUSTED
    else: reason = StopReason.NO_NEW_EVIDENCE
    return {'stop_reason': reason.value}
