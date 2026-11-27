"""定义工作区偏好和可在后续调研中引用的历史证据记录。"""

from typing import Self
from uuid import UUID

from pydantic import AwareDatetime, model_validator

from ._base import DomainModel, NonEmptyText
from .run import ResearchScope


class UserPreferences(DomainModel):
    owner_id: UUID
    report_language: NonEmptyText | None = None
    preferred_regions: tuple[NonEmptyText, ...] = ()
    focus_areas: tuple[NonEmptyText, ...] = ()
    updated_at: AwareDatetime


class EvidenceMemory(DomainModel):
    """An owner-scoped reference to evidence admitted by the verifier."""

    id: UUID
    owner_id: UUID
    evidence_id: UUID
    claim_id: UUID
    run_id: UUID | None = None
    conversation_id: UUID | None = None
    scope: ResearchScope
    topics: tuple[NonEmptyText, ...] = ()
    verified_at: AwareDatetime
    # 到期后优先把历史证据当作重新核对的线索。
    review_after: AwareDatetime | None = None

    @model_validator(mode="after")
    def validate_review_date(self) -> Self:
        if self.review_after is not None and self.review_after < self.verified_at:
            raise ValueError("review_after must be on or after verified_at")
        return self
