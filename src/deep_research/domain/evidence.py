"""定义网页快照、精确引文以及证据支持或反驳的结论。"""

from datetime import date
from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, HttpUrl, NonNegativeInt, PositiveInt, StringConstraints, model_validator

from ._base import DomainModel, NonEmptyText


class SourceKind(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    UNKNOWN = "unknown"
    USER_PROVIDED = 'user_provided'


class SourceSnapshot(DomainModel):
    id: UUID
    url: HttpUrl
    title: NonEmptyText
    canonical_url: HttpUrl | None = None
    kind: SourceKind = SourceKind.UNKNOWN
    retrieved_at: AwareDatetime
    published_on: date | None = None
    document_id: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    text_ref: NonEmptyText
    text_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="before")
    @classmethod
    def drop_legacy_library_fields(cls, data):
        # Old payloads still carry the removed document-library fields.
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if not key.startswith("library_")}
        return data


class Evidence(DomainModel):
    """An exact excerpt from the snapshot text, with an exclusive end offset."""

    id: UUID
    snapshot_id: UUID
    quote: Annotated[str, Field(min_length=1)]
    # 偏移按已存正文的字符计算，结束位置采用半开区间。
    start_offset: NonNegativeInt
    end_offset: PositiveInt

    @model_validator(mode="after")
    def validate_span(self) -> Self:
        if not self.quote.strip() or self.end_offset - self.start_offset != len(self.quote):
            raise ValueError("the excerpt must be nonblank and match the character span")
        return self


class EvidenceRelation(StrEnum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"


class ClaimEvidence(DomainModel):
    evidence_id: UUID
    relation: EvidenceRelation


class ClaimKind(StrEnum):
    FACT = "fact"
    INFERENCE = "inference"


class ClaimVerdict(StrEnum):
    SUPPORTED = "supported"
    DISPUTED = "disputed"
    INSUFFICIENT = "insufficient"


class Claim(DomainModel):
    id: UUID
    run_id: UUID
    text: NonEmptyText
    kind: ClaimKind
    verdict: ClaimVerdict
    verification_note: NonEmptyText
    finding_ids: tuple[UUID, ...] = ()
    evidence: tuple[ClaimEvidence, ...] = ()

    @model_validator(mode="after")
    def validate_verdict(self) -> Self:
        if len(self.evidence) != len({item.evidence_id for item in self.evidence}):
            raise ValueError("each evidence item may be linked to a claim once")
        relations = {item.relation for item in self.evidence}
        if self.verdict == ClaimVerdict.SUPPORTED and EvidenceRelation.SUPPORTS not in relations:
            raise ValueError("supported claims require supporting evidence")
        if self.verdict == ClaimVerdict.DISPUTED and not {
            EvidenceRelation.SUPPORTS, EvidenceRelation.CONTRADICTS,
        }.issubset(relations):
            raise ValueError("disputed claims require evidence on both sides")
        return self
