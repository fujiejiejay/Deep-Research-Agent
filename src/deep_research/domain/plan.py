"""记录一版调研计划、任务成员和上一版计划的关联。"""

from typing import Annotated, Self
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, PositiveInt, model_validator

from ._base import DomainModel, NonEmptyText
from .task import ResearchTask


class PlanVersion(DomainModel):
    id: UUID
    run_id: UUID
    version: PositiveInt
    # 保留计划的版本链，补查不会覆盖之前的决策。
    previous_plan_id: UUID | None = None
    task_ids: Annotated[tuple[UUID, ...], Field(min_length=1)]
    reason: NonEmptyText
    created_at: AwareDatetime
    task_snapshots: tuple[ResearchTask, ...] = ()
    review_status: Literal['pending', 'approved', 'automatic'] = 'automatic'
    approved_at: AwareDatetime | None = None
    review_note: str = ''
    allocation_basis: str = Field(default='', max_length=1000)
    allocation_notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_version(self) -> Self:
        if self.version == 1 and self.previous_plan_id is not None:
            raise ValueError("the initial plan cannot have a previous version")
        if self.version > 1 and self.previous_plan_id is None:
            raise ValueError("a revised plan requires previous_plan_id")
        if self.previous_plan_id == self.id:
            raise ValueError("a plan cannot be its own previous version")
        if len(self.task_ids) != len(set(self.task_ids)):
            raise ValueError("task_ids must be unique")
        return self
