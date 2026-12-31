"""Rolling coordinator: accept each handoff, unlock dependents, isolate and recover tasks."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from uuid import UUID,uuid4,uuid5
from langgraph.runtime import Runtime
from ...adapters.providers import ProviderError
from ...domain.task import AttemptError,AttemptStatus,StopReason,TaskAttempt,TaskResult,AgentMessage
from ...persistence.records import ResearchNotes
from ...persistence.runs import now,replace,LeaseLost
from ...services.evidence import gaps_for
from ...services.execution import Execution,StopResearch,AttemptSuperseded
from ...services.agent_progress import initialize_progress
from ...services.agent_protocol import make_handoff,accept_handoff,post_message
from ...services.scheduling import ready_tasks, run_has_budget as within_limits
from ...services.budget_policy import closing
from ...services.control import attempt_elapsed, execution_done
from .verify_evidence import _review_task
from ..state import GraphState

log=logging.getLogger(__name__)


def run_has_budget(record):
    return within_limits(record) and not closing(record)


def _begin(ctx:Execution,task_id:UUID)->TaskAttempt|None:
    attempt_id=uuid4()
    def begin(record):
        if record.cancel_requested or task_id not in record.pending_tasks or record.task_dispositions.get(task_id,'active')!='active':return
        attempts=sorted((a for a in record.attempts.values() if a.task_id==task_id),key=lambda a:a.number)
        if any(a.status==AttemptStatus.RUNNING for a in attempts):return
        previous=attempts[-1] if attempts and attempts[-1].status==AttemptStatus.FAILED else None
        record.attempts[attempt_id]=TaskAttempt(id=attempt_id,task_id=task_id,number=len(attempts)+1,
            status=AttemptStatus.RUNNING,started_at=now(),resumed_from_attempt=previous.id if previous else None)
        note=record.notebooks[previous.id].model_copy(deep=True) if previous and previous.id in record.notebooks else ResearchNotes()
        note.progress=[];note.progress_initialized=False;note.help_request=None
        record.notebooks[attempt_id]=note
        initialize_progress(record,task_id,attempt_id)
        record.retry_not_before.pop(task_id,None)
        record.task_reasons.pop(task_id,None)
    current=ctx.change(begin,'task',message='研究Agent开始或恢复子任务',task_id=str(task_id))
    if current.cancel_requested or task_id not in current.pending_tasks:return None
    return next((a for a in current.attempts.values() if a.task_id==task_id and a.status==AttemptStatus.RUNNING),None)


def _thread(attempt_id:UUID)->dict:
    return {'configurable':{'thread_id':f'task:{attempt_id}'},'recursion_limit':100}


def _cursor(ctx:Execution,attempt_id:UUID)->str|None:
    try:
        snapshot=ctx.research_graph.get_state(_thread(attempt_id))
        return snapshot.next[0] if snapshot.next else None
    except Exception:
        log.debug('Could not inspect failed subgraph cursor',exc_info=True)
        return None


def _research_task(ctx:Execution,task_id:UUID)->UUID|None:
    attempt=_begin(ctx,task_id)
    if not attempt:return None
    status,error,reason=AttemptStatus.SUCCEEDED,None,StopReason.NO_NEW_EVIDENCE
    retry_delay=0.0
    try:
        with ctx.bind_attempt(attempt.id):
            ctx.admit(attempt.id)
            config=_thread(attempt.id);snapshot=ctx.research_graph.get_state(config)
            if snapshot.values and not snapshot.next and snapshot.values.get('stop_reason'):result=snapshot.values
            else:
                initial=None if snapshot.next else {'task_id':str(task_id),'attempt_id':str(attempt.id),'round':1}
                if not snapshot.next and attempt.resumed_from_attempt:
                    prior=ctx.research_graph.get_state(_thread(attempt.resumed_from_attempt))
                    if prior.values and prior.next:
                        initial={**prior.values,'task_id':str(task_id),'attempt_id':str(attempt.id),'resume_node':prior.next[0]}
                result=ctx.research_graph.invoke(initial,config,context=ctx,durability='sync')
            reason=StopReason(result['stop_reason'])
            if reason==StopReason.CANCELLED:status=AttemptStatus.CANCELLED
            budget=ctx.read().tasks[task_id].budget
            if attempt_elapsed(attempt)>=budget.max_elapsed_seconds:
                status,reason=AttemptStatus.FAILED,StopReason.BUDGET_EXHAUSTED
                error=AttemptError(code='task_timeout',message='子任务执行超时，已保留进度',retryable=True)
    except AttemptSuperseded:return attempt.id
    except LeaseLost:raise
    except StopResearch as problem:
        current=ctx.read();cancelled=current.cancel_requested or current.task_dispositions.get(task_id)=='stopped'
        status=AttemptStatus.CANCELLED if cancelled else AttemptStatus.SUCCEEDED
        reason=StopReason.CANCELLED if cancelled else StopReason.BUDGET_EXHAUSTED
        if not cancelled:
            if attempt_elapsed(current.attempts[attempt.id])>=current.tasks[task_id].budget.max_elapsed_seconds:
                status=AttemptStatus.FAILED;error=AttemptError(code='task_timeout',message=str(problem),retryable=True)
            ctx.change(lambda r, reason_text=str(problem): r.task_reasons.update({task_id: reason_text}),'budget_stop',message=str(problem),task_id=str(task_id))
    except ProviderError as problem:
        status,reason=AttemptStatus.FAILED,StopReason.PROVIDER_FAILURE
        error=AttemptError(code='provider_failure',message=str(problem),retryable=problem.retryable and (problem.retry_after or 0)<=30)
        retry_delay=min(30,max(0.25,problem.retry_after or 0.5))
    except Exception:
        log.exception('Subagent failed; isolating task %s',task_id)
        status,reason=AttemptStatus.FAILED,StopReason.PROVIDER_FAILURE
        error=AttemptError(code='agent_internal_error',message='子任务执行异常，其他任务继续；可在修复后续跑',retryable=False)
    last_node=_cursor(ctx,attempt.id) if status==AttemptStatus.FAILED else None
    def finish(record):
        current=record.attempts.get(attempt.id)
        if current is None or current.status!=AttemptStatus.RUNNING:return
        stopped=record.cancel_requested or record.task_dispositions.get(task_id)=='stopped'
        final_status=AttemptStatus.CANCELLED if stopped else status
        note=record.notebooks[attempt.id]
        record.attempts[attempt.id]=replace(current,status=final_status,finished_at=now(),
            error=error if final_status==AttemptStatus.FAILED else None,last_node=last_node,retry_delay_seconds=retry_delay)
        record.results[attempt.id]=TaskResult(id=attempt.id,task_id=task_id,attempt_id=attempt.id,
            stop_reason=StopReason.CANCELLED if stopped else reason,findings=tuple(note.findings),gaps=gaps_for(record,task_id,verified=False))
        record.results[attempt.id]=replace(record.results[attempt.id],handoff=make_handoff(record,attempt.id))
        if task_id in record.pending_tasks:record.pending_tasks.remove(task_id)
        if final_status==AttemptStatus.SUCCEEDED:
            record.no_progress_counts[task_id]=0 if any(p.gain for p in note.progress) else record.no_progress_counts.get(task_id,0)+1
    ctx.change(finish,'task_handoff',message='子任务已交回结构化结果，等待交付验收',task_id=str(task_id),attempt=attempt.number)
    # Review on the agent thread so independent verifications can overlap.
    # The coordinator still owns acceptance, retries and dependent admission.
    current = ctx.read()
    if (current.research_mode and not current.cancel_requested
            and current.task_dispositions.get(task_id) != "stopped"
            and current.attempts[attempt.id].status == AttemptStatus.SUCCEEDED):
        _review_task(ctx, task_id)
    return attempt.id


def _retry(ctx:Execution,attempt_id:UUID)->bool:
    admitted=[]
    def schedule(record):
        attempt=record.attempts[attempt_id];task=record.tasks[attempt.task_id]
        latest=max((a for a in record.attempts.values() if a.task_id==task.id),key=lambda a:a.number)
        limit=min(task.budget.max_attempt_retries,ctx.settings.task_retry_limit)
        if (latest.id!=attempt_id or attempt.status!=AttemptStatus.FAILED or not attempt.error or not attempt.error.retryable
            or record.task_retry_counts.get(task.id,0)>=limit or not run_has_budget(record)
            or record.task_dispositions.get(task.id,'active')!='active' or ctx._model_failure is not None):return
        record.task_retry_counts[task.id]=record.task_retry_counts.get(task.id,0)+1
        record.retry_not_before[task.id]=time.time()+max(0.25,attempt.retry_delay_seconds)
        record.pending_tasks=list(dict.fromkeys([task.id,*record.pending_tasks]))
        record.task_reasons[task.id]='暂时性失败，已安排有限重试并复用已完成步骤'
        admitted.append(True)
    ctx.change(schedule)
    if admitted:
        ctx.retrieval.clear_failures()
        ctx.notice('task_retry','已安排子任务局部重试',attempt_id=str(attempt_id))
    return bool(admitted)


def _close_running(ctx:Execution,attempt_id:UUID,*,cancelled:bool=False)->None:
    last_node=_cursor(ctx,attempt_id)
    def close(record):
        attempt=record.attempts[attempt_id]
        if attempt.status!=AttemptStatus.RUNNING:return
        record.attempts[attempt_id]=replace(attempt,status=AttemptStatus.CANCELLED if cancelled else AttemptStatus.FAILED,
            finished_at=now(),error=None if cancelled else AttemptError(code='task_timeout',message='子任务超时，旧尝试已隔离',retryable=True),last_node=last_node)
        note=record.notebooks[attempt_id]
        record.results[attempt_id]=TaskResult(id=attempt_id,task_id=attempt.task_id,attempt_id=attempt_id,
            stop_reason=StopReason.CANCELLED if cancelled else StopReason.BUDGET_EXHAUSTED,
            findings=tuple(note.findings),gaps=gaps_for(record,attempt.task_id,verified=False))
        record.results[attempt_id]=replace(record.results[attempt_id],handoff=make_handoff(record,attempt_id))
        record.pending_tasks=[key for key in record.pending_tasks if key!=attempt.task_id]
        record.task_reasons[attempt.task_id]='任务已停止，旧尝试不再写入' if cancelled else '子任务超时，已隔离旧尝试并保留已完成数据'
    ctx.change(close,'task_cancelled' if cancelled else 'task_timeout',message='已停止并隔离旧子任务尝试' if cancelled else '子任务超时，已保留进度并隔离旧尝试',attempt_id=str(attempt_id))


def _mark_blocked(ctx:Execution)->None:
    def mark(record):
        if record.cancel_requested:return
        for key in record.pending_tasks:
            missing=[dep for dep in record.tasks[key].depends_on if not execution_done(record,dep)]
            if not missing:continue
            reason='等待依赖任务交付验收：'+'；'.join(record.tasks[dep].question for dep in missing)
            record.task_reasons[key]=reason[:1200]
            post_message(record,AgentMessage(id=uuid5(record.run.id,f'blocked:{record.cycle}:{key}'),sender_task_id=key,
                kind='blocked',content=reason[:2000],created_at=now()))
    ctx.change(mark)


def run_research(state:GraphState,runtime:Runtime[Execution])->dict:
    ctx=runtime.context;parallel=ctx.read().run.budget.max_parallel_tasks
    # Existing candidates get verification before recovery spends calls on new collection.
    current=ctx.read()
    for key in dict.fromkeys(current.attempts[aid].task_id for aid,note in current.notebooks.items() if note.findings):
        if ctx._model_failure is not None:break
        _review_task(ctx,key)
    if current.results:
        ctx.change(lambda r:[accept_handoff(r,aid) for aid in list(r.results)])
    active={};retired=set();handled=set()
    def complete(attempt_id):
        if attempt_id is None or attempt_id in handled:return
        handled.add(attempt_id)
        current=ctx.read();attempt=current.attempts[attempt_id]
        if (not current.cancel_requested and current.task_dispositions.get(attempt.task_id) != 'stopped'
                and (not current.research_mode or attempt.status != AttemptStatus.SUCCEEDED)):
            _review_task(ctx,attempt.task_id)
        ctx.change(lambda r:accept_handoff(r,attempt_id),'handoff_review',message='总控已处理子任务交付',task_id=str(attempt.task_id))
        _retry(ctx,attempt_id)
    with ThreadPoolExecutor(max_workers=parallel,thread_name_prefix='research-agent') as pool:
        while True:
            record=ctx.read()
            if run_has_budget(record) and ctx._model_failure is None:
                for key in ready_tasks(record,set(active.values()))[:max(0,parallel-len(active))]:
                    active[pool.submit(_research_task,ctx,key)]=key
            # Close stale attempts before processing their late results. Physical HTTP calls remain bounded by the pool.
            for future,key in list(active.items()):
                attempts=sorted((a for a in record.attempts.values() if a.task_id==key),key=lambda a:a.number)
                attempt=attempts[-1] if attempts else None
                if not attempt or attempt.status!=AttemptStatus.RUNNING:continue
                cancelled=record.cancel_requested or record.task_dispositions.get(key)=='stopped'
                expired=attempt_elapsed(attempt)>=record.tasks[key].budget.max_elapsed_seconds
                if cancelled or expired:
                    _close_running(ctx,attempt.id,cancelled=cancelled)
                    active.pop(future);retired.add(future);complete(attempt.id)
            # Consume failures from retired attempts too; lease/storage failures must reach the worker.
            for future in [item for item in retired if item.done()]:
                future.result();retired.remove(future)
            if not active:
                if ctx._model_failure is not None and not retired:break
                current=ctx.read()
                # A completed handoff may have just unlocked a dependent task. Re-enter
                # the loop before deciding that there is no more work.
                if not retired and run_has_budget(current) and ready_tasks(current):
                    continue
                delayed=any(key in current.pending_tasks and due>time.time() for key,due in current.retry_not_before.items())
                if not retired and not delayed:break
                if not run_has_budget(current) and not retired:break
                if delayed and not retired:time.sleep(0.1);continue
            if not active and retired:
                wait(retired,timeout=0.25,return_when=FIRST_COMPLETED);continue
            done,_=wait(active,timeout=0.25,return_when=FIRST_COMPLETED)
            for future in done:
                active.pop(future);attempt_id=future.result()
                # Refill independent ready work immediately, then accept the finished handoff before unlocking dependents.
                current=ctx.read()
                if run_has_budget(current) and ctx._model_failure is None:
                    for key in ready_tasks(current,set(active.values()))[:max(0,parallel-len(active))]:active[pool.submit(_research_task,ctx,key)]=key
                complete(attempt_id)
    _mark_blocked(ctx)
    return {}
