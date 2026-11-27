"""按取证要求汇总可信来源，计算子任务还缺哪些证据。"""

from urllib.parse import urlsplit
from uuid import UUID

from ..domain.evidence import ClaimVerdict, EvidenceRelation
from ..domain.task import EvidenceGap
from ..persistence.records import RunRecord
from .sources import document_identity


def gaps_for(record: RunRecord, task_id: UUID, *, verified: bool) -> tuple[EvidenceGap, ...]:
    from .control import descendants
    task = record.tasks[task_id]
    findings = {}
    family = descendants(record, task_id)
    notebooks = (note for attempt_id, note in record.notebooks.items() if record.attempts[attempt_id].task_id in family)
    for note in notebooks:
        for finding in note.findings:
            findings[finding.id] = finding

    # 子图可用候选证据判断何时停止，报告覆盖率使用核验后的结果。
    disputed_requirements: set[str] = set()
    evidence_by_requirement: dict[str, set[UUID]] = {}
    if verified:
        for claim in record.claims.values():
            for finding_id in claim.finding_ids:
                finding = findings.get(finding_id)
                if finding is None:
                    continue
                if claim.verdict == ClaimVerdict.DISPUTED:
                    disputed_requirements.add(finding.requirement_key)
                elif claim.verdict == ClaimVerdict.SUPPORTED:
                    evidence_by_requirement.setdefault(finding.requirement_key, set()).update(
                        link.evidence_id for link in claim.evidence if link.relation is EvidenceRelation.SUPPORTS
                    )
    else:
        for finding in findings.values():
            evidence_by_requirement.setdefault(finding.requirement_key, set()).update(finding.evidence_ids)

    gaps = []
    for requirement in task.requirements:
        if not requirement.required:
            continue
        domains = set()
        for evidence_id in evidence_by_requirement.get(requirement.key, ()):
            evidence = record.evidence[evidence_id]
            snapshot = record.snapshots[evidence.snapshot_id]
            identity = snapshot.document_id or document_identity(str(snapshot.canonical_url or snapshot.url), snapshot.title)
            domains.add(identity)
        if len(domains) < requirement.min_independent_sources or requirement.key in disputed_requirements:
            gaps.append(EvidenceGap(requirement_key=requirement.key, description=requirement.description))
    return tuple(gaps)
