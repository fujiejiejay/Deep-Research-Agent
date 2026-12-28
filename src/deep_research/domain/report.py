"""定义报告章节、结论引用和报告发布时的完整性约束。"""

from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, model_validator

from ._base import DomainModel, NonEmptyText


class ReportCoverage(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"


class ReportSectionKind(StrEnum):
    SUMMARY = "summary"
    COMPARISON = "comparison"
    ANALYSIS = "analysis"
    LIMITATIONS = "limitations"


class ReportSection(DomainModel):
    kind: ReportSectionKind
    title: NonEmptyText
    # 正文内容沿结论 ID 回查，报告章节只保留引用关系。
    claim_ids: tuple[UUID, ...] = ()


class ReportBlock(DomainModel):
    """A readable paragraph that must be traceable to verified claims."""

    text: NonEmptyText
    claim_ids: Annotated[tuple[UUID, ...], Field(min_length=1, max_length=8)]


class ReportNarrativeSection(DomainModel):
    title: NonEmptyText
    blocks: Annotated[tuple[ReportBlock, ...], Field(min_length=1)]


class ReportNarrative(DomainModel):
    """Model-written prose composed only from verified claims."""

    summary: Annotated[tuple[ReportBlock, ...], Field(min_length=1)]
    sections: Annotated[tuple[ReportNarrativeSection, ...], Field(min_length=1)]
    conclusion: tuple[ReportBlock, ...] = ()


class ResearchReport(DomainModel):
    id: UUID
    run_id: UUID
    plan_version_id: UUID
    title: NonEmptyText
    coverage: ReportCoverage
    sections: Annotated[tuple[ReportSection, ...], Field(min_length=1)]
    # 旧记录没有叙述正文时保持为空，继续按结论清单渲染。
    verification: str = "legacy"
    narrative: ReportNarrative | None = None
    unanswered_required_questions: tuple[NonEmptyText, ...] = ()
    created_at: AwareDatetime
    published_at: AwareDatetime | None = None
    markdown_ref: NonEmptyText | None = None

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        if self.coverage == ReportCoverage.COMPLETE and self.unanswered_required_questions:
            raise ValueError("a complete report cannot have unanswered required questions")
        if self.published_at is not None and self.published_at < self.created_at:
            raise ValueError("published_at must be on or after created_at")
        if self.published_at is not None and self.markdown_ref is None:
            raise ValueError("a published report needs a Markdown reference")
        return self
