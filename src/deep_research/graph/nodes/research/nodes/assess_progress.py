"""Converge on evidence/requirement gains while keeping every Agent step bounded."""
from uuid import UUID
from langgraph.runtime import Runtime
from .....domain.task import StopReason
from .....services.evidence import gaps_for
from .....services.execution import Execution
from .....services.agent_progress import record_progress
from ..state import ResearchState


def assess_progress(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context; task_id = UUID(state['task_id']); aid = UUID(state['attempt_id'])
    step = state.get('round',1)
    ctx.change(lambda r:record_progress(r,task_id,aid,step))
    record = ctx.read(); task = record.tasks[task_id]; note = record.notebooks[aid]
    missing = gaps_for(record,task_id,verified=False)
    if record.cancel_requested or record.task_dispositions.get(task_id) == 'stopped': reason = StopReason.CANCELLED
    elif not missing: reason = StopReason.REQUIREMENTS_MET
    elif step >= task.budget.max_retrieval_rounds: reason = StopReason.BUDGET_EXHAUSTED
    elif len(note.progress) >= 2 and not any(row.gain for row in note.progress[-2:]): reason = StopReason.NO_NEW_EVIDENCE
    else:return {'action':'continue','round':step+1}
    return {'action':'finish','stop_reason':reason.value}
