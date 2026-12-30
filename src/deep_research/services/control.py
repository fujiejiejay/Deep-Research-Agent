"""Research presets, active-time accounting and durable task-tree semantics."""
import time
from uuid import UUID
from typing import Literal

from pydantic import BaseModel, model_validator

from ..skills import SkillRequest
from ..domain.run import ResearchBudget
from ..domain.research_mode import BudgetOverrides, ResearchMode
from ..domain.task import TaskBudget
from ..persistence.records import RunRecord
from ..persistence.runs import replace

Depth = Literal['quick', 'standard', 'deep', 'custom']
PRESETS = {
    'quick': dict(max_search_calls=8, max_elapsed_seconds=300, max_parallel_tasks=2, max_replans=1),
    'standard': dict(max_search_calls=30, max_elapsed_seconds=900, max_parallel_tasks=4, max_replans=2),
    'deep': dict(max_search_calls=60, max_elapsed_seconds=1800, max_parallel_tasks=6, max_replans=4),
}
TASK_LIMITS = {'quick': (3, 2), 'standard': (6, 3), 'deep': (8, 5), 'custom': (6, 3)}


class ResearchOptions(BaseModel):
    research_skill: SkillRequest = "auto"
    depth: Depth = 'standard'
    research_mode: ResearchMode | None = None
    budget_overrides: BudgetOverrides | None = None
    source_mode: Literal['web', 'kb', 'hybrid'] = 'web'
    review_plan: bool = True
    budget: ResearchBudget | None = None

    @model_validator(mode="after")
    def validate_mode_options(self):
        if "depth" in self.model_fields_set and self.research_mode is not None:
            raise ValueError("Use research_mode or legacy depth, not both")
        if self.budget is not None and self.budget_overrides is not None:
            raise ValueError("Use budget or budget_overrides, not both")
        if self.budget_overrides:
            self.budget_overrides.changes()
        return self

    @property
    def requested_mode(self):
        if self.research_mode is not None:
            return self.research_mode
        return None  # Existing API clients keep the legacy depth semantics.

    def explicit_budget(self):
        if self.budget is not None:
            return self.budget.model_dump(mode="json")
        return self.budget_overrides.model_dump(mode="json", exclude_unset=True) if self.budget_overrides else {}


def resolve_budget(options: ResearchOptions, default: ResearchBudget) -> ResearchBudget:
    if options.budget is not None:
        return options.budget
    if options.depth == 'custom' and options.requested_mode is None:
        return replace(default, **(options.budget_overrides.changes() if options.budget_overrides else {}))
    level = options.requested_mode or options.depth
    level = 'standard' if level == 'auto' else level
    from decimal import Decimal
    changes = dict(PRESETS[level])
    if default.max_model_cost_usd is not None:
        changes["max_model_cost_usd"] = default.max_model_cost_usd * {
            "quick": Decimal("0.5"), "standard": Decimal("1"), "deep": Decimal("2")}[level]
    if options.budget_overrides:
        changes.update(options.budget_overrides.changes())
    return replace(default, **changes)


def elapsed(record: RunRecord, epoch: float | None = None) -> float:
    current = time.time() if epoch is None else epoch
    return record.elapsed_seconds + (max(0, current - record.started_epoch) if record.started_epoch else 0)


def pause_clock(record: RunRecord) -> None:
    record.elapsed_seconds = elapsed(record)
    record.started_epoch = None


def attempt_elapsed(attempt, epoch: float | None = None) -> float:
    current = time.time() if epoch is None else epoch
    return attempt.active_seconds + (max(0, current - attempt.started_at.timestamp()) if attempt.started_at else 0)


def task_budget(record: RunRecord) -> TaskBudget:
    cap = record.run.budget
    return TaskBudget(max_model_tokens=None, max_search_calls=min(12, cap.max_search_calls),
                      max_elapsed_seconds=min(600, cap.max_elapsed_seconds or 600),
                      max_retrieval_rounds=TASK_LIMITS[record.depth][1])


def descendants(record: RunRecord, task_id: UUID) -> set[UUID]:
    found = {task_id}
    while True:
        new = {t.id for t in record.tasks.values() if t.parent_task_id in found} - found
        if not new:
            return found
        found.update(new)


def execution_done(record: RunRecord, task_id: UUID) -> bool:
    disposition = record.task_dispositions.get(task_id, 'active')
    if disposition in {'removed', 'stopped'} or task_id in record.pending_tasks:
        return False
    if disposition == 'expanded':
        children = [t.id for t in record.tasks.values() if t.parent_task_id == task_id
                    and record.task_dispositions.get(t.id) != 'removed']
        return bool(children) and all(execution_done(record, key) for key in children)
    attempts = sorted((a for a in record.attempts.values() if a.task_id == task_id), key=lambda a: a.number)
    if not attempts: return False
    result = record.results.get(attempts[-1].id)
    if result and result.handoff is not None: return result.handoff.state == 'accepted'
    return attempts[-1].status.value == 'succeeded'  # Historical records predate explicit acceptance.


def tree(record: RunRecord) -> list[dict]:
    from .evidence import gaps_for
    rows = []
    for task in record.tasks.values():
        disposition = record.task_dispositions.get(task.id, 'active')
        attempts = sorted((a for a in record.attempts.values() if a.task_id == task.id), key=lambda a: a.number)
        latest = attempts[-1] if attempts else None
        keys = descendants(record, task.id)
        findings = {f.id for aid, note in record.notebooks.items() if record.attempts[aid].task_id in keys for f in note.findings}
        gaps = gaps_for(record, task.id, verified=True)
        status = disposition if disposition != 'active' else 'pending'
        if disposition == 'active':
            if latest and latest.status.value == 'running': status = 'running'
            elif task.id in record.pending_tasks:
                status = 'blocked' if any(not execution_done(record, dep) for dep in task.depends_on) else 'pending'
            elif latest and latest.status.value == 'failed': status = 'failed'
            elif latest: status = 'verified' if not gaps else 'gaps'
        if task.id in record.pending_tasks and record.retry_not_before.get(task.id,0)>time.time(): status='retry_wait'
        if record.cancel_requested and status in {'pending','blocked','retry_wait'}: status='stopped'
        rows.append({'task': task, 'status': status, 'reason': record.task_reasons.get(task.id, ''),
                     'attempts': len(attempts), 'findings': len(findings), 'gaps': [g.description for g in gaps],
                     'stop_reason': record.results[latest.id].stop_reason if latest and latest.id in record.results else None,
                     'error':latest.error if latest else None,
                     'searches': sum(a.usage.search_calls for a in attempts),
                     'tokens': sum((a.usage.input_tokens or 0) + (a.usage.output_tokens or 0) for a in attempts),
                     'handoff': record.results[latest.id].handoff if latest and latest.id in record.results else None,
                     'decisions': record.notebooks[latest.id].decisions if latest and latest.id in record.notebooks else [],
                     'progress': record.notebooks[latest.id].progress if latest and latest.id in record.notebooks else [],
                     'retries': record.task_retry_counts.get(task.id,0),
                     'retry_at': record.retry_not_before.get(task.id)})
    return rows
