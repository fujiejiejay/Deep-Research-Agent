"""定义数据库保存的调研台账、子任务工作记录和归档快照。"""

from datetime import date, datetime
from decimal import Decimal
from uuid import UUID
from typing import Literal

from pydantic import BaseModel, Field

from ..domain.evidence import Claim, Evidence, SourceSnapshot
from ..domain.memory import EvidenceMemory
from ..domain.plan import PlanVersion
from ..domain.report import ResearchReport
from ..domain.run import ResearchRun, ResearchBudget
from ..skills import Skill, SkillRequest
from ..domain.research_mode import ModeLevel, ResearchMode
from ..domain.task import Finding, ResearchTask, TaskAttempt, TaskResult, AgentDecision, AgentProgress, AgentMessage


class SearchHit(BaseModel):
    url: str
    title: str
    text: str = ""
    published_on: date | None = None
    # 正文单独存放在来源正文表；笔记里的命中元数据只带快照引用，不再重复保存正文。
    snapshot_id: UUID | None = None

    @classmethod
    def from_snapshot(cls, source: SourceSnapshot, text: str):
        return cls(url=str(source.url), title=source.title, text=text, published_on=source.published_on,
                   snapshot_id=source.id)


class ResearchNotes(BaseModel):
    queries: list[str] = Field(default_factory=list)
    hits: list[SearchHit] = Field(default_factory=list)
    snapshot_ids: list[UUID] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    passages_read: list[str] = Field(default_factory=list)
    new_findings_per_round: list[int] = Field(default_factory=list)
    decisions: list[AgentDecision] = Field(default_factory=list)
    progress: list[AgentProgress] = Field(default_factory=list)
    baseline_evidence: list[str] = Field(default_factory=list)
    baseline_documents: list[str] = Field(default_factory=list)
    baseline_covered: list[str] = Field(default_factory=list)
    help_request: str | None = None
    progress_initialized: bool = False


class ModelCall(BaseModel):
    research_mode: ModeLevel | None = None
    thinking_control: str | None = None
    reasoning_effort: str | None = None
    prices: tuple[float, float] | None = None
    id: UUID
    purpose: str
    model: str
    attempt_id: UUID | None = None
    try_number: int = 1
    started_at: datetime
    status: Literal['in_flight', 'succeeded', 'failed', 'invalid', 'unknown'] = 'in_flight'
    reserved_tokens: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_seconds: float = 0
    error: str | None = None
    logical_request_id: UUID | None = None
    retry_kind: Literal['initial', 'provider', 'schema'] = 'initial'
    wait_seconds: float = 0
    http_seconds: float = 0
    validation_seconds: float = 0


class SchedulerState(BaseModel):
    lane: Literal['interactive', 'research'] = 'research'
    enqueued_at: float | None = None
    available_at: float = 0
    queue_wait_seconds: float = 0
    model_wait_seconds: float = 0
    deferred_retries: int = 0
    retry_deadline: float | None = None
    last_retry_reason: str | None = None
    claims: int = 0


class RunRecord(BaseModel):
    research_skill: SkillRequest = "general"
    skill_selected: Skill | None = None
    research_mode: ResearchMode | None = None
    mode_selected: ModeLevel | None = None
    mode_base_budget: ResearchBudget | None = None
    mode_budget_overrides: dict = Field(default_factory=dict)
    mode_cost_ceiling: Decimal | None = None
    deep_review_cycle: int | None = None
    deep_review: dict = Field(default_factory=dict)
    deep_supplement_used: bool = False
    deep_supplement_task: UUID | None = None
    """The database owns durable business state. Checkpoints hold graph cursors."""

    run: ResearchRun
    scheduler: SchedulerState = Field(default_factory=SchedulerState)
    mode: str = "live"
    conversation_id: UUID | None = None
    parent_run_id: UUID | None = None
    request_kind: Literal["research", "message", "follow_up"] = "research"
    follow_up_route: Literal["answer", "research"] | None = None
    force_research: bool = False
    conversation_context: str = ""
    actor: str | None = None
    project_id: UUID | None = None
    context_usage: dict = Field(default_factory=dict)
    assistant_answer: str | None = None
    answer_citation_ids: list[str] = Field(default_factory=list)
    # web = live search; kb = user knowledge base; hybrid = both. 'library' is a legacy alias.
    source_mode: Literal['web', 'kb', 'hybrid', 'library'] = 'web'
    cycle: int = 1
    started_epoch: float | None = None
    elapsed_seconds: float = 0
    # Checkpoints for calculating soft reserves after an explicit resume.
    resume_elapsed: float = 0
    resume_tokens: int = 0
    resume_cost: Decimal = Decimal("0")
    resume_calls: int = 0
    depth: Literal['quick', 'standard', 'deep', 'custom'] = 'custom'
    require_plan_review: bool = False
    approved_plan_version: int = 0
    task_dispositions: dict[UUID, Literal['active', 'expanded', 'stopped', 'removed']] = Field(default_factory=dict)
    task_reasons: dict[UUID, str] = Field(default_factory=dict)
    cancel_requested: bool = False
    clarification_question: str | None = None
    clarification_answer: str | None = None
    error: str | None = None
    plans: list[PlanVersion] = Field(default_factory=list)
    tasks: dict[UUID, ResearchTask] = Field(default_factory=dict)
    attempts: dict[UUID, TaskAttempt] = Field(default_factory=dict)
    results: dict[UUID, TaskResult] = Field(default_factory=dict)
    # 工作记录按尝试 ID 保存，避免一次重跑覆盖另一次。
    notebooks: dict[UUID, ResearchNotes] = Field(default_factory=dict)
    snapshots: dict[UUID, SourceSnapshot] = Field(default_factory=dict)
    # 来源正文不写入 payload；仓库读取时把该字段替换为按需访问 research_source_texts 的视图。
    texts: dict[UUID, str] = Field(default_factory=dict, exclude=True)
    search_cache: dict[str, list[UUID]] = Field(default_factory=dict)
    empty_search_queries: list[str] = Field(default_factory=list)
    retrieval_reuses: int = 0
    finding_reuses: int = 0
    evidence: dict[UUID, Evidence] = Field(default_factory=dict)
    claims: dict[UUID, Claim] = Field(default_factory=dict)
    reviewed_tasks: dict[UUID, str] = Field(default_factory=dict)
    reviewed_findings: dict[UUID, str] = Field(default_factory=dict)
    analysis_cycle: int | None = None
    generated_analysis_ids: list[UUID] = Field(default_factory=list)
    report: ResearchReport | None = None
    markdown: str | None = None
    recall: list[str] = Field(default_factory=list)
    follow_up_queries: dict[UUID, str] = Field(default_factory=dict)
    follow_up_strategies: dict[UUID, str] = Field(default_factory=dict)
    replan_notes: list[dict] = Field(default_factory=list)
    no_progress_counts: dict[UUID, int] = Field(default_factory=dict)
    agent_messages: list[AgentMessage] = Field(default_factory=list)
    task_retry_counts: dict[UUID, int] = Field(default_factory=dict)
    retry_not_before: dict[UUID, float] = Field(default_factory=dict)
    last_replan_signature: str | None = None
    stagnant_plan_cycles: int = 0
    last_assessed_plan_version: int | None = None
    pending_tasks: list[UUID] = Field(default_factory=list)
    replan_count: int = 0
    charged_tokens: int = 0
    usage_version: int = 1
    confirmed_input_tokens: int = 0
    confirmed_output_tokens: int = 0
    active_reserved_tokens: int = 0
    unknown_tokens: int = 0
    cost_configured: bool = False
    model_calls: list[ModelCall] = Field(default_factory=list)
    charged_searches: int = 0
    charged_model_usd: Decimal = Decimal(0)
    attempt_token_reservations: dict[UUID, int] = Field(default_factory=dict)
    token_usage_complete: bool = True
    issue: str | None = None
    provider_pause: dict | None = None


class ArchivedEvidence(BaseModel):
    memory: EvidenceMemory
    snapshot: SourceSnapshot
    quote: str
    claim: str
