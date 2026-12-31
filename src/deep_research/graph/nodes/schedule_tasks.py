"""检查可派发任务；执行节点负责按槽位滚动调度。"""

from langgraph.runtime import Runtime

from ...services.execution import Execution
from ...services.scheduling import ready_tasks, run_has_budget
from ..state import GraphState


def schedule_tasks(state: GraphState, runtime: Runtime[Execution]) -> dict:
    record = runtime.context.read()
    if runtime.context._model_failure is not None:return {'action':'report','ready_task_ids':[]}
    if record.cancel_requested:
        return {"action": "report", "ready_task_ids": []}
    if not run_has_budget(record):
        return {'action':'report','ready_task_ids':[]}
    from ...services.budget_policy import closing
    if closing(record):
        return {"action": "verify", "ready_task_ids": []}
    # 正在补查的依赖重新进入待执行队列。
    ready = list(map(str, ready_tasks(record)[:record.run.budget.max_parallel_tasks]))
    return {"action": "research" if ready else "verify", "ready_task_ids": ready}
