"""Durable handoff and bounded delayed recovery, independent of graph checkpoints."""
import random
import time
from ..domain.run import RunStatus
from ..persistence.runs import replace
from .evidence import gaps_for
from .control import elapsed


def handoff_research(ctx) -> None:
    def move(record):
        record.scheduler.lane='research';record.scheduler.enqueued_at=time.time()
        record.scheduler.available_at=0
        record.run=replace(record.run,status=RunStatus.QUEUED)
    ctx.change(move,'queue_handoff',message='消息需要新资料，已交给调研队列')


def defer_model(ctx, error) -> bool:
    epoch=time.time();record=ctx.read();state=record.scheduler
    if record.cancel_requested or error.status_code!=429:return False
    if state.deferred_retries>=ctx.settings.deferred_retry_limit:return False
    if len(record.model_calls)>=record.run.budget.max_model_calls:return False
    if record.run.budget.max_elapsed_seconds is not None and elapsed(record)>=record.run.budget.max_elapsed_seconds:return False
    deadline=state.retry_deadline or epoch+ctx.settings.deferred_retry_window_seconds
    due=epoch+max(1,error.retry_after or 30)+random.uniform(0,2)
    if due>deadline:return False
    def defer(current):
        if current.cancel_requested:return
        current.scheduler.deferred_retries+=1
        current.scheduler.retry_deadline=deadline
        current.scheduler.available_at=due
        current.scheduler.enqueued_at=epoch
        current.scheduler.last_retry_reason=str(error)
        current.issue='模型接口冷却，已保存进度并安排有限自动恢复'
        current.error=None
        # Reuse successful collection and failed subgraph cursors; do not reset usage/retry budgets.
        current.pending_tasks=[t.id for t in current.tasks.values() if current.task_dispositions.get(t.id,'active')=='active' and gaps_for(current,t.id,verified=True)]
        if current.plans:current.cycle+=1
        current.run=replace(current.run,status=RunStatus.QUEUED)
    saved=ctx.change(defer,'retry_scheduled',message='模型接口冷却，已释放任务，等待自动恢复',retry_at=due)
    return saved.run.status==RunStatus.QUEUED and not saved.cancel_requested


def scheduling_summary(record) -> dict:
    value=record.scheduler.model_dump()
    value['pending_wait_seconds']=max(0,time.time()-value['enqueued_at']) if record.run.status==RunStatus.QUEUED and value['enqueued_at'] else 0
    value['retry_in_seconds']=max(0,value['available_at']-time.time())
    value['model_calls_remaining']=max(0,record.run.budget.max_model_calls-len(record.model_calls))
    value['active_seconds']=round(elapsed(record),3)
    return value
