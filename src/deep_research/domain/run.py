"""定义调研范围、简报、整次运行的预算和生命周期。"""

from datetime import date
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from ._base import DomainModel, NonEmptyText, UsdAmount


class ResearchScope(DomainModel):
    regions: tuple[NonEmptyText, ...] = ()
    from_date: date | None = None
    through_date: date | None = None

    @model_validator(mode="after")
    def validate_date_range(self) -> Self:
        if self.from_date and self.through_date and self.from_date > self.through_date:
            raise ValueError("from_date must be on or before through_date")
        return self


class ResearchBrief(DomainModel):
    question: NonEmptyText
    scope: ResearchScope = Field(default_factory=ResearchScope)
    required_questions: tuple[NonEmptyText, ...] = ()
    assumptions: tuple[NonEmptyText, ...] = ()
    report_language: NonEmptyText | None = None


# 运行级预算由所有子任务共享，运行中按服务回执结算。
class ResearchBudget(DomainModel):
    # None means there is no application-level cumulative token limit.
    max_model_tokens: PositiveInt | None = None
    max_search_calls: NonNegativeInt
    max_elapsed_seconds: PositiveInt | None
    max_parallel_tasks: PositiveInt = Field(le=12)
    max_replans: NonNegativeInt = Field(le=8)
    max_model_cost_usd: UsdAmount | None = None
    max_model_calls: PositiveInt = Field(default=120, le=10000)


class RunStatus(StrEnum):
    QUEUED = "queued"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    AWAITING_PLAN = "awaiting_plan"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ResearchRun(DomainModel):
    id: UUID
    owner_id: UUID
    user_question: NonEmptyText
    budget: ResearchBudget
    status: RunStatus
    brief: ResearchBrief | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @model_validator(mode="after")
    def validate_timestamps(self) -> Self:
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must be on or after created_at")
        return self
