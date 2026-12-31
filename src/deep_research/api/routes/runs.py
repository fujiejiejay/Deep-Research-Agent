"""提交调研、查询状态、澄清问题、取消、续跑并订阅 SSE。"""

import asyncio
import json
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict

from ...bootstrap import Application
from ...domain._base import NonEmptyText
from ...domain.run import ResearchBudget, ResearchRun, RunStatus
from ...domain.task import AttemptError, AttemptStatus
from ...persistence.runs import InvalidTransition, RunNotFound, now, replace
from ...services.evidence import gaps_for
from ...services.usage import usage_summary
from ...services.queueing import scheduling_summary
from ...services.reports import report_has_results, research_diagnostics
from ...services.control import ResearchOptions, resolve_budget, elapsed, pause_clock, tree, task_budget, PRESETS, TASK_LIMITS
from ...services.plans import EditPlan, ApprovePlan, edit_plan, approve_plan, stop_task
from ...services.research_modes import mode_presets
from ..dependencies import application, owner, request_identity


router = APIRouter(prefix="/api/runs", tags=["runs"])
App = Annotated[Application, Depends(application)]
Owner = Annotated[UUID, Depends(owner)]
TERMINAL = {RunStatus.COMPLETED, RunStatus.PARTIAL, RunStatus.FAILED, RunStatus.CANCELLED}


class CreateRun(ResearchOptions):
    project_id: UUID | None = None
    model_config = ConfigDict(extra='forbid')
    question: Annotated[NonEmptyText, Field(max_length=2400)]
    budget: ResearchBudget | None = None


class Clarification(BaseModel):
    answer: Annotated[NonEmptyText, Field(max_length=1400)]


class ResumeRun(BaseModel):
    budget: ResearchBudget | None = None
    additional_search_calls: int = Field(default=0, ge=0, le=100)
    additional_replans: int = Field(default=0, ge=0, le=8)


@router.get('/options')
def research_options(app: App, owner_id: Owner):
    return {'presets': {key: {'budget': resolve_budget(ResearchOptions(depth=key), app.settings.default_budget),
                              'tasks': TASK_LIMITS[key][0], 'rounds': TASK_LIMITS[key][1]} for key in PRESETS},
            'default_budget': app.settings.default_budget,
            'research_modes': mode_presets(app.settings)}


@router.post("", status_code=202)
def create_run(request: Request, body: CreateRun, app: App, owner_id: Owner,
               idempotency_key: str | None = Header(None, min_length=1, max_length=128, pattern=r"^[!-~]+$")):
    moment = now()
    run = ResearchRun(id=uuid4(), owner_id=owner_id, user_question=body.question,
                      budget=resolve_budget(body, app.settings.default_budget), status=RunStatus.QUEUED,
                      created_at=moment, updated_at=moment)
    return app.runs.create(run, actor=request.state.actor, project_id=body.project_id, request_kind="message",depth=body.depth, review_plan=body.review_plan,
                           source_mode=body.source_mode, research_mode=body.requested_mode, research_skill=body.research_skill, budget_overrides=body.explicit_budget(), request=request_identity(idempotency_key, body)).run


@router.get("")
def list_runs(app: App, owner_id: Owner):
    return app.runs.list_recent(owner_id)


@router.get("/{run_id}")
def get_run(run_id: UUID, app: App, owner_id: Owner):
    record = app.runs.get(run_id, owner_id)
    from ...services.reports import coverage_rows, research_stage
    coverage = coverage_rows(record)
    return {
        "stage": research_stage(record),
        "question_coverage": {"covered": sum(coverage.values()), "total": len(coverage),
                              "items": [{"question": q, "covered": ok} for q, ok in coverage.items()]},
        "run": record.run,
        "mode": record.mode,
        "context_usage": record.context_usage,
        "project_id": record.project_id,
        "conversation_id": record.conversation_id or record.run.id,
        "request_kind": record.request_kind,
        "assistant_answer": record.assistant_answer,
        "plan": record.plans[-1] if record.plans else None,
        "tasks": list(record.tasks.values()),
        "progress_by_task": {str(task): [step for key, note in record.notebooks.items()
                                         if key in record.attempts and record.attempts[key].task_id == task
                                         for step in note.progress] for task in record.tasks},
        "attempts": list(record.attempts.values()),
        "report": record.report if record.report and record.report.published_at and report_has_results(record) else None,
        'diagnostics':research_diagnostics(record), 'provider_pause':record.provider_pause,
        "clarification_question": record.clarification_question,
        "cancel_requested": record.cancel_requested,
        "error": record.error or record.issue,
        "usage": usage_summary(record),
        'scheduling':scheduling_summary(record),
        "replan_count": record.replan_count,
        "replan_notes": record.replan_notes,
         'research_mode': record.research_mode, 'mode_selected': record.mode_selected,
        'research_skill': record.research_skill, 'skill_selected': record.skill_selected,
        'mode_effective': record.mode_selected if record.research_mode else record.depth,
        'deep_review': record.deep_review, 'mode_budget_overrides': record.mode_budget_overrides,
        'depth': record.depth, 'source_mode': record.source_mode, 'review_plan': record.require_plan_review,
        'task_tree': tree(record),
        'planned_queries': record.follow_up_queries,
        'elapsed_seconds': round(elapsed(record), 2),
        'reuse': {'retrieval': record.retrieval_reuses, 'findings': record.finding_reuses},
        'agent_messages': record.agent_messages[-60:],
        'scheduler': {'active_attempts':sum(a.status==AttemptStatus.RUNNING for a in record.attempts.values()),
                      'pending_tasks':sum(not any(a.task_id==key and a.status==AttemptStatus.RUNNING for a in record.attempts.values()) for key in record.pending_tasks),'parallel_limit':record.run.budget.max_parallel_tasks,
                      'stagnant_cycles':record.stagnant_plan_cycles},
    }


@router.get('/{run_id}/plans')
def plan_history(run_id: UUID, app: App, owner_id: Owner):
    return app.runs.get(run_id, owner_id).plans


@router.put('/{run_id}/plan')
def update_plan(run_id: UUID, body: EditPlan, app: App, owner_id: Owner):
    return app.runs.change(run_id, owner_id, lambda r: edit_plan(r, body),
                           event=('plan_edited', {'message': '已保存修改后的计划，等待批准'})).plans[-1]


@router.post('/{run_id}/plan/approve', status_code=202)
def approve(run_id: UUID, body: ApprovePlan, app: App, owner_id: Owner):
    return app.runs.change(run_id, owner_id, lambda r: approve_plan(r, body), exclusive_conversation=True,
                           event=('queued', {'message': '研究计划已批准，继续执行'})).run


@router.post('/{run_id}/tasks/{task_id}/stop')
def stop(run_id: UUID, task_id: UUID, app: App, owner_id: Owner):
    app.runs.change(run_id, owner_id, lambda r: stop_task(r, task_id, '用户停止此任务'),
                    event=('task_stopped', {'message': '子任务已停止，保留已取得的证据', 'task_id': str(task_id)}))
    return {'stopped': True}


@router.get('/{run_id}/calls')
def model_calls(run_id: UUID, app: App, owner_id: Owner):
    record = app.runs.get(run_id, owner_id)
    return {'usage': usage_summary(record), 'calls': record.model_calls,'scheduling':scheduling_summary(record)}


@router.post("/{run_id}/clarify", status_code=202)
def clarify(run_id: UUID, body: Clarification, app: App, owner_id: Owner):
    def submit(record):
        if record.run.status != RunStatus.AWAITING_CLARIFICATION:
            raise InvalidTransition("当前调研没有待回答的澄清问题")
        record.clarification_answer = body.answer
        record.clarification_question = None
        pause_clock(record)
        record.cycle += 1
        record.run = replace(record.run, status=RunStatus.QUEUED)

    return app.runs.change(run_id, owner_id, submit, event=("queued", {"message": "已收到调研澄清"})).run


@router.post("/{run_id}/cancel", status_code=202)
def cancel(run_id: UUID, app: App, owner_id: Owner):
    def request_cancel(record):
        if record.run.status in TERMINAL:
            raise InvalidTransition("当前调研已经结束")
        record.cancel_requested = True
        if record.run.status != RunStatus.RUNNING:
            record.run = replace(record.run, status=RunStatus.CANCELLED)
            record.clarification_question = None

    event = ("cancel", {"message": "已收到取消请求"})
    return app.runs.change(run_id, owner_id, request_cancel, event=event).run


@router.post("/{run_id}/resume", status_code=202)
def resume(run_id: UUID, app: App, owner_id: Owner, body: ResumeRun = ResumeRun()):
    def requeue(record):
        if record.source_mode == 'library':
            raise InvalidTransition('旧知识库任务不再续跑，请新建知识库调研')
        if record.run.status not in {RunStatus.PARTIAL, RunStatus.FAILED, RunStatus.CANCELLED}:
            raise InvalidTransition("当前状态不能续跑")
        if record.mode != app.settings.mode:
            raise InvalidTransition("请切回这次调研使用的模式再续跑")
        budget = body.budget or record.run.budget
        if budget.max_model_calls<=len(record.model_calls):
            raise InvalidTransition('续跑需要增加 max_model_calls 请求次数预算')
        if body.additional_search_calls or body.additional_replans:
            replans = budget.max_replans + body.additional_replans
            if replans > 8:
                raise InvalidTransition('重规划总额度最多 8 次')
            budget = replace(budget, max_search_calls=budget.max_search_calls + body.additional_search_calls,
                             max_replans=replans)
        if body.budget is None and record.depth == 'custom' and app.settings.default_budget.max_model_tokens is None:
            budget = replace(budget, max_model_tokens=None)
        if ((budget.max_model_tokens is not None and budget.max_model_tokens <= record.charged_tokens)
                or budget.max_search_calls <= record.charged_searches
                or (budget.max_elapsed_seconds is not None and budget.max_elapsed_seconds <= elapsed(record))
                or (budget.max_model_cost_usd is not None and budget.max_model_cost_usd < record.charged_model_usd)):
            raise InvalidTransition("续跑需要剩余预算，请增加检索或模型额度后重试")
        moment = now()
        record.resume_elapsed = elapsed(record)
        record.resume_tokens = record.charged_tokens
        record.resume_cost = record.charged_model_usd
        record.resume_calls = len(record.model_calls)
        record.run = replace(record.run, budget=budget)
        if body.budget is not None and record.research_mode is not None:
            record.mode_budget_overrides = budget.model_dump(mode="json")
        for key, task in record.tasks.items():
            updated = task_budget(record)
            if budget.max_model_tokens is not None and task.budget.max_model_tokens is not None:
                updated = replace(updated, max_model_tokens=min(task.budget.max_model_tokens, budget.max_model_tokens))
            record.tasks[key] = replace(task, budget=updated)
        for key, attempt in record.attempts.items():
            if attempt.status == AttemptStatus.RUNNING:
                record.attempts[key] = replace(
                    attempt, status=AttemptStatus.FAILED, finished_at=moment,
                    error=AttemptError(code="interrupted", message="上一轮中断", retryable=True),
                )
        # Previously verified tasks stay available across explicit recovery runs.
        # 人工续跑只重新排队还存在证据缺口的任务。
        record.pending_tasks = [task.id for task in record.tasks.values()
                                if record.task_dispositions.get(task.id, 'active') == 'active' and gaps_for(record, task.id, verified=True)]
        if record.request_kind != "research" and not record.plans:
            record.follow_up_route = None
        record.assistant_answer = None
        record.answer_citation_ids = []
        record.cancel_requested = False
        record.started_epoch = None
        record.error = None
        record.issue = None
        record.provider_pause = None
        record.scheduler.available_at=0
        record.scheduler.enqueued_at=now().timestamp()
        record.scheduler.deferred_retries=0
        record.scheduler.retry_deadline=None
        record.scheduler.last_retry_reason=None
        record.scheduler.lane='research' if record.follow_up_route=='research' or record.plans or record.run.brief else 'interactive'
        record.task_retry_counts = {}
        record.retry_not_before = {}
        record.stagnant_plan_cycles = 0
        record.last_replan_signature = None
        record.last_assessed_plan_version = None
        record.report = None
        record.markdown = None
        for key in record.generated_analysis_ids:
            record.claims.pop(key, None)
        record.generated_analysis_ids = []
        record.deep_review_cycle = None
        record.deep_review = {}
        record.cycle += 1
        record.run = replace(record.run, status=RunStatus.QUEUED, budget=budget)

    return app.runs.change(run_id, owner_id, requeue, exclusive_conversation=True,
                           event=("queued", {"message": "已申请续跑未完成的调研"})).run


@router.get("/{run_id}/events")
async def events(
    run_id: UUID, request: Request, app: App, owner_id: Owner,
    after: int = Query(default=0, ge=0), last_event_id: str | None = Header(default=None),
):
    await run_in_threadpool(app.runs.status, run_id, owner_id)
    try:
        cursor = max(after, int(last_event_id or 0))
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Last-Event-ID 需要是事件序号") from error

    async def stream():
        nonlocal cursor
        quiet_polls = 0
        while not await request.is_disconnected():
            batch = await run_in_threadpool(app.runs.events, run_id, cursor)
            for event in batch:
                cursor = event["sequence"]
                yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            if batch:
                quiet_polls = 0
                continue
            try:
                status = await run_in_threadpool(app.runs.status, run_id, owner_id)
            except RunNotFound:
                return
            if status in TERMINAL | {RunStatus.AWAITING_CLARIFICATION, RunStatus.AWAITING_PLAN}:
                # Drain a final commit that may have arrived after the preceding fetch.
                final = await run_in_threadpool(app.runs.events, run_id, cursor)
                for event in final:
                    cursor = event["sequence"]
                    yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                return
            quiet_polls += 1
            if quiet_polls % 12 == 0:
                yield ": heartbeat\n\n"
            await asyncio.sleep(0.8)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no",
    })
