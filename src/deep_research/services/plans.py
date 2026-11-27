"""Version-checked human plan edits and approval; all updates use the run lock."""
from uuid import UUID, uuid5
from typing import Annotated
from pydantic import BaseModel, Field
from ..domain.plan import PlanVersion
from ..domain.run import RunStatus
from ..domain.task import EvidenceRequirement
from ..domain._base import NonEmptyText
from ..persistence.records import RunRecord
from ..persistence.runs import InvalidTransition, now, replace
from .control import descendants
from .allocation import allocation_notes


class TaskEdit(BaseModel):
    id: UUID
    question: str = Field(min_length=1, max_length=1200)
    query: str = Field(min_length=1, max_length=400)
    depends_on: list[UUID] = Field(default_factory=list, max_length=24)
    requirements: list[EvidenceRequirement] | None = Field(default=None, min_length=1, max_length=12)
    responsibility: str | None = Field(default=None, max_length=1000)
    exclusions: list[Annotated[NonEmptyText, Field(max_length=300)]] | None = Field(default=None, max_length=8)
    deliverable: str | None = Field(default=None, max_length=1000)


class EditPlan(BaseModel):
    version: int = Field(ge=1)
    tasks: list[TaskEdit] = Field(min_length=1, max_length=24)
    note: str = Field(default='', max_length=1000)
    allocation_basis: str | None = Field(default=None, min_length=1, max_length=1000)


class ApprovePlan(BaseModel):
    version: int = Field(ge=1)


def awaiting(record: RunRecord, version: int) -> None:
    if record.run.status != RunStatus.AWAITING_PLAN or record.cancel_requested:
        raise InvalidTransition('当前没有等待审阅的计划')
    if not record.plans or record.plans[-1].version != version:
        raise InvalidTransition('计划已更新，请刷新后再操作')


def edit_plan(record: RunRecord, body: EditPlan) -> None:
    awaiting(record, body.version)
    old = record.plans[-1]
    entries = {entry.id: entry for entry in body.tasks}
    if len(entries) != len(body.tasks) or not set(entries).issubset(record.tasks):
        raise InvalidTransition('任务 ID 重复或不属于当前计划')
    existing = {key for key in old.task_ids if record.task_dispositions.get(key) != 'removed'}
    if not set(entries).issubset(existing):
        raise InvalidTransition('不能重新加入已移除的任务')
    removed = existing - entries.keys()
    attempted = {a.task_id for a in record.attempts.values()}
    if removed & attempted or any(record.task_dispositions.get(key) == 'expanded' for key in removed):
        raise InvalidTransition('已执行或已拆分的任务保留历史，不能从计划删除')
    tasks = dict(record.tasks)
    for key, entry in entries.items():
        task = tasks[key]
        if not entry.question.strip() or not entry.query.strip():
            raise InvalidTransition('任务问题和检索词不能为空')
        if len(set(entry.depends_on)) != len(entry.depends_on) or key in entry.depends_on or not set(entry.depends_on).issubset(entries):
            raise InvalidTransition('任务依赖重复、自引用或指向已移除任务')
        if any(dep in descendants(record, key) for dep in entry.depends_on):
            raise InvalidTransition('父任务不能依赖自己的子任务')
        changed = (entry.question.strip() != task.question
                   or tuple(entry.depends_on) != task.depends_on
                   or (entry.requirements is not None and tuple(entry.requirements) != task.requirements)
                   or (entry.responsibility is not None and entry.responsibility.strip() != task.responsibility)
                   or (entry.exclusions is not None and tuple(entry.exclusions) != task.exclusions)
                   or (entry.deliverable is not None and entry.deliverable.strip() != task.deliverable))
        if changed and (key in attempted or record.task_dispositions.get(key) in {'expanded', 'stopped'}):
            raise InvalidTransition('已执行或停止的任务不可改写；请只编辑待执行任务')
        current_query = record.follow_up_queries.get(key) or next(iter(task.initial_queries), '')
        if entry.query.strip() != current_query and key not in record.pending_tasks:
            raise InvalidTransition('只能修改待执行任务的检索词')
        requirements = tuple(entry.requirements) if entry.requirements is not None else task.requirements
        if len({r.key for r in requirements}) != len(requirements) or {r.key for r in requirements} != {r.key for r in task.requirements}:
            raise InvalidTransition('请保留取证要求编号，只修改描述和来源数量')
        if task.parent_task_id and requirements != task.requirements:
            raise InvalidTransition('子任务需保留父任务传下来的取证要求')
        tasks[key] = replace(task, question=entry.question.strip(), initial_queries=(entry.query.strip(),),
                             depends_on=tuple(entry.depends_on), requirements=requirements,
                             responsibility=task.responsibility if entry.responsibility is None else entry.responsibility.strip(),
                             exclusions=task.exclusions if entry.exclusions is None else tuple(entry.exclusions),
                             deliverable=task.deliverable if entry.deliverable is None else entry.deliverable.strip())
        if key in record.follow_up_queries:
            record.follow_up_queries[key] = entry.query.strip()
    # Parent-to-child completion and explicit dependencies both form execution edges.
    def visit(key, trail, done):
        if key in trail: raise InvalidTransition('任务依赖存在环，请修改依赖关系')
        if key in done: return
        edges = list(tasks[key].depends_on)
        if record.task_dispositions.get(key) == 'expanded':
            edges += [t.id for t in tasks.values() if t.parent_task_id == key and t.id in entries]
        for dep in edges: visit(dep, trail | {key}, done)
        done.add(key)
    done = set()
    for key in entries: visit(key, set(), done)
    if not any(record.task_dispositions.get(key, 'active') == 'active' for key in entries):
        raise InvalidTransition('计划至少保留一个待执行的研究任务')
    record.tasks = tasks
    for key in removed:
        record.task_dispositions[key] = 'removed'
        record.task_reasons[key] = '用户在计划审阅时移除'
    record.pending_tasks = [key for key in record.pending_tasks if key not in removed]
    if not attempted:
        questions = tuple(dict.fromkeys(r.description for key in entries for r in tasks[key].requirements if tasks[key].required and r.required))
        record.run = replace(record.run, brief=replace(record.run.brief, required_questions=questions))
    version = old.version + 1
    record.plans.append(PlanVersion(id=uuid5(record.run.id, f'plan:{version}'), run_id=record.run.id,
        version=version, previous_plan_id=old.id, task_ids=tuple(key for key in old.task_ids if key in entries),
        reason='用户修改研究计划', created_at=now(), task_snapshots=tuple(tasks[key] for key in old.task_ids if key in entries),
        review_status='pending', review_note=body.note, allocation_basis=body.allocation_basis.strip() if body.allocation_basis is not None else old.allocation_basis,
        allocation_notes=allocation_notes([tasks[key] for key in entries])))


def approve_plan(record: RunRecord, body: ApprovePlan) -> None:
    awaiting(record, body.version)
    record.plans[-1] = replace(record.plans[-1], review_status='approved', approved_at=now())
    record.approved_plan_version = body.version
    record.cycle += 1
    record.run = replace(record.run, status=RunStatus.QUEUED)


def stop_task(record: RunRecord, task_id: UUID, reason: str) -> None:
    if task_id not in record.tasks: raise InvalidTransition('子任务不属于当前调研')
    if record.run.status not in {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.AWAITING_PLAN}:
        raise InvalidTransition('调研已结束，无法停止子任务')
    for key in descendants(record, task_id):
        if record.task_dispositions.get(key) != 'removed':
            record.task_dispositions[key] = 'stopped'
            record.task_reasons[key] = reason
    record.pending_tasks = [key for key in record.pending_tasks if record.task_dispositions.get(key) != 'stopped']
