"""Stop the durable graph at human approval, without holding a worker lease."""
from langgraph.runtime import Runtime
from ...domain.run import RunStatus
from ...persistence.runs import replace
from ...services.control import pause_clock
from ...services.execution import Execution
from ..state import GraphState


def review_plan(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    record = ctx.read()
    if record.cancel_requested:
        return {'action': 'report'}
    if record.require_plan_review and record.plans and record.approved_plan_version < record.plans[-1].version:
        def pause(current):
            pause_clock(current)
            current.run = replace(current.run, status=RunStatus.AWAITING_PLAN)
        ctx.change(pause, 'plan_review', message='计划已就绪，审阅并批准后开始执行', version=record.plans[-1].version)
        return {'action': 'pause'}
    return {'action': 'schedule'}
