"""定义任务目标、尝试记录和研究 Agent 交回的候选结果。"""

from enum import StrEnum
from typing import Literal
from typing import Annotated, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from ._base import DomainModel, NonEmptyText, UsdAmount
from .run import ResearchScope


class EvidenceRequirement(DomainModel):
    key: NonEmptyText
    description: NonEmptyText
    min_independent_sources: PositiveInt = 1
    required: bool = True


class TaskBudget(DomainModel):
    max_model_tokens: PositiveInt | None = None
    max_search_calls: NonNegativeInt
    max_elapsed_seconds: PositiveInt
    max_retrieval_rounds: PositiveInt
    max_attempt_retries: int = Field(default=1, ge=0, le=2)


class ResearchTask(DomainModel):
    id: UUID
    run_id: UUID
    question: NonEmptyText
    scope: ResearchScope
    budget: TaskBudget
    depends_on: tuple[UUID, ...] = ()
    initial_queries: tuple[NonEmptyText, ...] = ()
    requirements: Annotated[tuple[EvidenceRequirement, ...], Field(min_length=1)]
    completion_condition: NonEmptyText
    required: bool = True
    parent_task_id: UUID | None = None
    origin: Literal['initial', 'split', 'supplement'] = 'initial'
    created_in_plan: PositiveInt = 1
    responsibility: str = Field(default='', max_length=1000)
    exclusions: tuple[Annotated[NonEmptyText, Field(max_length=300)], ...] = Field(default=(), max_length=8)
    deliverable: str = Field(default='', max_length=1000)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        if self.parent_task_id == self.id:
            raise ValueError('a task cannot be its own parent')
        if self.id in self.depends_on or len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError("dependencies must be unique and cannot include this task")
        if len(self.requirements) != len({requirement.key for requirement in self.requirements}):
            raise ValueError("requirement keys must be unique within a task")
        return self


class AttemptStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Token 或费用缺少回执时用 None，保留已知的检索计数。
class TaskUsage(DomainModel):
    search_calls: NonNegativeInt = 0
    pages_read: NonNegativeInt = 0
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    model_cost_usd: UsdAmount | None = None


class AttemptError(DomainModel):
    code: NonEmptyText
    message: NonEmptyText
    retryable: bool


class TaskAttempt(DomainModel):
    id: UUID
    task_id: UUID
    number: PositiveInt
    status: AttemptStatus
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    # Accumulated active time across worker restarts; excludes downtime.
    active_seconds: float = Field(default=0, ge=0)
    error: AttemptError | None = None
    usage: TaskUsage = Field(default_factory=TaskUsage)
    resumed_from_attempt: UUID | None = None
    last_node: str | None = None
    retry_delay_seconds: float = Field(default=0, ge=0, le=30)

    @model_validator(mode="after")
    def validate_execution(self) -> Self:
        terminal = self.status in {AttemptStatus.SUCCEEDED, AttemptStatus.FAILED, AttemptStatus.CANCELLED}
        if terminal and self.finished_at is None:
            raise ValueError("terminal attempts require finished_at")
        if not terminal and self.finished_at is not None:
            raise ValueError("an active attempt cannot have finished_at")
        if self.status in {AttemptStatus.RUNNING, AttemptStatus.SUCCEEDED} and self.started_at is None:
            raise ValueError("a running or successful attempt needs started_at")
        if self.started_at and self.finished_at and self.finished_at < self.started_at:
            raise ValueError("finished_at must be on or after started_at")
        if self.status == AttemptStatus.FAILED and self.error is None:
            raise ValueError("failed attempts require an error record")
        if self.status != AttemptStatus.FAILED and self.error is not None:
            raise ValueError("error records are reserved for failed attempts")
        return self


class Finding(DomainModel):
    id: UUID
    requirement_key: NonEmptyText
    text: NonEmptyText
    evidence_ids: Annotated[tuple[UUID, ...], Field(min_length=1)]


class EvidenceGap(DomainModel):
    requirement_key: NonEmptyText
    description: NonEmptyText


class EvidenceConflict(DomainModel):
    requirement_key: NonEmptyText
    description: NonEmptyText
    evidence_ids: Annotated[tuple[UUID, ...], Field(min_length=2)]


class StopReason(StrEnum):
    REQUIREMENTS_MET = "requirements_met"
    NO_NEW_EVIDENCE = "no_new_evidence"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PROVIDER_FAILURE = "provider_failure"
    CANCELLED = "cancelled"
    NEEDS_HELP = 'needs_help'


class AgentDecision(DomainModel):
    step: PositiveInt
    action: Literal['search', 'read', 'reuse', 'ask_help', 'finish']
    reason: str = Field(default='', max_length=1200)
    created_at: AwareDatetime
    query: str = Field(default='', max_length=400)
    source_ids: tuple[UUID, ...] = ()
    recipient_task_id: UUID | None = None


class AgentProgress(DomainModel):
    step: PositiveInt
    new_sources: NonNegativeInt = 0
    new_evidence: NonNegativeInt = 0
    resolved_requirements: NonNegativeInt = 0
    gain: NonNegativeInt = 0


class AgentHandoff(DomainModel):
    state: Literal['partial', 'accepted', 'needs_help', 'failed', 'cancelled'] = 'partial'
    summary: str = Field(default='', max_length=2000)
    missing_requirements: tuple[str, ...] = ()
    evidence_ids: tuple[UUID, ...] = ()
    recommendation: str = Field(default='', max_length=1200)
    reviewed_at: AwareDatetime | None = None


class AgentMessage(DomainModel):
    id: UUID
    sender_task_id: UUID
    receiver_task_id: UUID | None = None  # None means the coordinator.
    attempt_id: UUID | None = None
    kind: Literal['help', 'handoff', 'blocked']
    content: NonEmptyText = Field(max_length=2000)
    created_at: AwareDatetime
    handled: bool = False


class TaskResult(DomainModel):
    """The researcher's handoff to the verifier, with candidate findings."""

    id: UUID
    task_id: UUID
    attempt_id: UUID
    stop_reason: StopReason
    findings: tuple[Finding, ...] = ()
    gaps: tuple[EvidenceGap, ...] = ()
    conflicts: tuple[EvidenceConflict, ...] = ()
    handoff: AgentHandoff | None = None
