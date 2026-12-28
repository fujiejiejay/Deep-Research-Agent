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
    # Maximise the remaining chain length, then fan-out. Stable order breaks ties.
    downstream = {key: [] for key in record.pending_tasks}
    for child in record.pending_tasks:
        for parent in record.tasks[child].depends_on:
            if parent in downstream:
                downstream[parent].append(child)
    lengths = {}

    def depth(key, visiting):
        if key in visiting:
            raise ValueError("Cyclic research dependencies")
        if key not in lengths:
            lengths[key] = 1 + max((depth(child, visiting | {key}) for child in downstream[key]), default=0)
        return lengths[key]

    return sorted(ready, key=lambda key: (-depth(key, set()), -len(downstream[key])))


def run_has_budget(record: RunRecord) -> bool:
    budget=record.run.budget
    return (not record.cancel_requested and (budget.max_elapsed_seconds is None or elapsed(record)<budget.max_elapsed_seconds)
            and len(record.model_calls)<budget.max_model_calls
            and (budget.max_model_tokens is None or record.charged_tokens<budget.max_model_tokens)
            and (budget.max_model_cost_usd is None or record.charged_model_usd<budget.max_model_cost_usd))
