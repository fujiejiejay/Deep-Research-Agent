"""核对引用能否在原文定位，并评估结论和证据的语义关系。"""

from hashlib import sha256
from typing import Annotated
from uuid import UUID, uuid5

from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, ValidationError

from ...adapters.providers import ProviderError
from ...domain._base import NonEmptyText
from ...domain.evidence import Claim, ClaimEvidence, ClaimKind, ClaimVerdict, EvidenceRelation
from ...services.execution import Execution, StopResearch
from ...persistence.runs import replace
from ...services.allocation import contract
from ...services.sources import source_authority
from ..state import GraphState


class ReviewedFinding(BaseModel):
    finding_id: UUID
    text: NonEmptyText
    verdict: ClaimVerdict
    kind: ClaimKind = ClaimKind.FACT
    supports: list[UUID] = Field(default_factory=list)
    contradicts: list[UUID] = Field(default_factory=list)
    note: NonEmptyText


class Review(BaseModel):
    claims: Annotated[list[ReviewedFinding], Field(max_length=18)]


def _review_batch(ctx: Execution, task_id: UUID, findings, *, split=True) -> bool:
    batch_key=str(task_id)+':'+','.join(sorted(_signature(f) for f in findings))
    if batch_key in ctx._failed_verifications:return False
    record = ctx.read()
    task = record.tasks[task_id]
    evidence_rows = {}
    texts = {}
    for finding in findings:
        for key in finding.evidence_ids:
            evidence = record.evidence[key]
            source = record.snapshots[evidence.snapshot_id]
            if evidence.snapshot_id not in texts:
                texts[evidence.snapshot_id] = record.texts.get(evidence.snapshot_id, '')
            if texts[evidence.snapshot_id][evidence.start_offset:evidence.end_offset] == evidence.quote:
                evidence_rows[key] = {"id": str(key), "quote": evidence.quote, "url": str(source.url),
                                      "title": source.title, "retrieved_on": source.retrieved_at.date().isoformat(),
                                      "published_on": source.published_on.isoformat() if source.published_on else None,
                                      "authority": source_authority(str(source.url))}
    try:
        decision = ctx.ask("verify", (
            "每条发现只返回一条判断，text精炼，note仅写简短核验依据。逐条核对发现与原文是否匹配，结合地区、版本和发布日期。查阅日期只表示何时取得正文。"
            "同一问题的来源冲突时给 disputed 并给出支持与反驳编号，依据不足给 insufficient。"
            "来源未提供发布日期时，若标题或正文明确指向研究时间范围（如‘2026年’‘2024—2026年’），可视为在范围内并在note说明；不要仅因缺发布日期就一律判 insufficient。"
            "authority 为 official/media/web；关键或争议性结论优先采信 official，其次 media，web（自媒体/聚合站）来源需更审慎并在note说明。"
            "按照报告语言表达结论，保持事实原意。给出的记录必须引用已有的 finding_id 和证据编号。"
            "同时检查发现是否实际回答task_contract负责范围及取证要求，排除项和无关事实不能算作已完成，依据不足给insufficient。"
        ), {"question": task.question, "scope": task.scope.model_dump(mode="json"),
            "report_language": record.run.brief.report_language or "zh-CN",
            'task_contract': contract(task), 'requirements': [r.model_dump(mode='json') for r in task.requirements],
            "findings": [finding.model_dump(mode="json") for finding in findings],
            "evidence": list(evidence_rows.values())}, Review)
    except (ProviderError, StopResearch) as error:
        ctx._failed_verifications.add(batch_key)
        if (split and isinstance(error, ProviderError) and error.provider_code == "output_length"
                and len(findings) > 1 and record.research_mode):
            mid = len(findings) // 2
            ctx.notice("verify_split", "核验内容过长，分成两批核对", task_id=str(task_id))
            first = _review_batch(ctx, task_id, findings[:mid], split=False)
            second = _review_batch(ctx, task_id, findings[mid:], split=False)
            return first and second
        if isinstance(error, ProviderError) and error.provider_code == "output_length":
            ctx.notice("verify_incomplete", "部分证据尚未完成核验，将按实际覆盖情况交付", task_id=str(task_id))
            return False
        def note_failure(current, message=str(error)):
            current.issue = message
        ctx.change(note_failure, "verify", message="部分结论待核验", task_id=str(task_id))
        return False

    claims = {}
    known_findings = {finding.id for finding in findings}
    for item in decision.claims:
        if item.finding_id not in known_findings:
            continue
        links = {}
        for relation, keys in ((EvidenceRelation.SUPPORTS, item.supports), (EvidenceRelation.CONTRADICTS, item.contradicts)):
            for key in keys:
                if key in evidence_rows:
                    links.setdefault(key, ClaimEvidence(evidence_id=key, relation=relation))
        key = uuid5(ctx.run_id, f"claim:{item.finding_id}")
        try:
            claims[key] = Claim(id=key, run_id=ctx.run_id, text=item.text, kind=item.kind, verdict=item.verdict,
                                verification_note=item.note, finding_ids=(item.finding_id,), evidence=tuple(links.values()))
        except ValidationError:
            # An invalid verdict remains a coverage gap and can trigger replanning.
            continue

    def store(current):
        decided_ids = {fid for claim in claims.values() for fid in claim.finding_ids}
        retained = {}
        for key, claim in current.claims.items():
            if not decided_ids.intersection(claim.finding_ids): retained[key] = claim
            else:
                remaining = tuple(fid for fid in claim.finding_ids if fid not in decided_ids)
                if remaining:
                    retained_id = uuid5(ctx.run_id, 'retained:' + str(key) + ':' + ','.join(map(str, remaining))) if key in claims else key
                    retained[retained_id] = replace(claim, id=retained_id, finding_ids=remaining)
        current.claims = retained
        scopes = {f.id: current.tasks[current.attempts[aid].task_id].scope for aid, note in current.notebooks.items() for f in note.findings}
        for key, claim in claims.items():
            matching = next((prior for prior in current.claims.values()
                if prior.kind == claim.kind == ClaimKind.FACT and prior.verdict == claim.verdict == ClaimVerdict.SUPPORTED
                and prior.text == claim.text and set(prior.evidence) == set(claim.evidence)
                and all(scopes.get(fid) == task.scope for fid in (*prior.finding_ids, *claim.finding_ids))), None)
            if matching:
                current.claims[matching.id] = replace(matching, finding_ids=tuple(dict.fromkeys([*matching.finding_ids, *claim.finding_ids])))
            else: current.claims[key] = claim
        for finding in findings:
            if finding.id in decided_ids:
                current.reviewed_findings[finding.id] = _signature(finding)

    ctx.change(store, "verify", message="已核验子任务的发现", count=len(claims), task_id=str(task_id))
    return True


def _signature(finding) -> str:
    return sha256(finding.model_dump_json().encode()).hexdigest()


def _review_task(ctx: Execution, task_id: UUID) -> None:
    record = ctx.read()
    findings = {}
    for aid, note in record.notebooks.items():
        if record.attempts[aid].task_id == task_id:
            for finding in note.findings:
                findings.setdefault(finding.id, finding)
    # Same statement with the exact same evidence can share an earlier verdict.
    # Different quotations, dates, or regional scopes still require their own review.
    known = {f.id: (record.tasks[record.attempts[aid].task_id], f)
             for aid, note in record.notebooks.items() for f in note.findings}
    reused = {}
    for finding in findings.values():
        if record.reviewed_findings.get(finding.id) == _signature(finding): continue
        for claim in record.claims.values():
            for fid in claim.finding_ids:
                if fid not in known or fid == finding.id: continue
                other, original = known[fid]
                own_requirement = next((r.description for r in record.tasks[task_id].requirements if r.key == finding.requirement_key), None)
                other_requirement = next((r.description for r in other.requirements if r.key == original.requirement_key), None)
                if (other.scope == record.tasks[task_id].scope and original.text == finding.text
                        and own_requirement is not None and own_requirement == other_requirement
                        and set(original.evidence_ids) == set(finding.evidence_ids)
                        and record.reviewed_findings.get(fid) == _signature(original)):
                    reused[finding.id] = claim.id
                    break
            if finding.id in reused: break
    if reused:
        def share(current):
            for fid, claim_id in reused.items():
                claim = current.claims.get(claim_id)
                if claim:
                    current.claims[claim_id] = replace(claim, finding_ids=tuple(dict.fromkeys([*claim.finding_ids, fid])))
                    current.reviewed_findings[fid] = _signature(findings[fid])
        ctx.change(share, 'verify_reused', message='已复用相同发现及原文的核验记录', count=len(reused))
        record = ctx.read()
    pending = [f for f in findings.values() if record.reviewed_findings.get(f.id) != _signature(f)]
    batch_size = 5 if record.research_mode else 12
    for offset in range(0, len(pending), batch_size):
        if ctx.read().cancel_requested or ctx._model_failure is not None:
            break
        succeeded = _review_batch(ctx, task_id, pending[offset:offset + batch_size])
        if not succeeded and not record.research_mode:
            break


def verify_evidence(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    if not ctx.read().cancel_requested:
        for task_id in ctx.read().tasks:
            _review_task(ctx, task_id)
        from ...services.agent_protocol import accept_handoff
        def accept(current):
            for result in list(current.results.values()):
                if result.handoff is not None: accept_handoff(current,result.attempt_id)
        ctx.change(accept)
    return {}
