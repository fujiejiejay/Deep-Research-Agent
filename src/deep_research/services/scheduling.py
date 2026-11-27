"""Rolling, dependency-aware admission of ready work and bounded task retries."""
import time
from uuid import UUID
from ..persistence.records import RunRecord
from .control import execution_done, elapsed


def ready_tasks(record: RunRecord, excluded: set[UUID] | None = None) -> list[UUID]:
    if record.cancel_requested: return []
    excluded = excluded or set()
    ready = [key for key in record.pending_tasks if key not in excluded
        and record.task_dispositions.get(key,'active') == 'active'
        and record.retry_not_before.get(key,0) <= time.time()
        and all(execution_done(record,dep) for dep in record.tasks[key].depends_on)]
    # Prefer a ready prerequisite that unlocks more queued tasks; stable order breaks ties.
    rank = {key:index for index,key in enumerate(record.pending_tasks)}
    return sorted(ready,key=lambda key:(-sum(key in record.tasks[other].depends_on for other in record.pending_tasks),rank[key]))


def run_has_budget(record: RunRecord) -> bool:
    budget=record.run.budget
    return (not record.cancel_requested and (budget.max_elapsed_seconds is None or elapsed(record)<budget.max_elapsed_seconds)
            and len(record.model_calls)<budget.max_model_calls
            and (budget.max_model_tokens is None or record.charged_tokens<budget.max_model_tokens)
            and (budget.max_model_cost_usd is None or record.charged_model_usd<budget.max_model_cost_usd))
