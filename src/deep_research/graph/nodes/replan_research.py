"""Choose bounded retries, real child tasks, or stop with an auditable reason."""
from uuid import uuid5
from typing import Literal, Annotated
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, NonNegativeInt
from ...adapters.providers import ProviderError
from ...domain._base import NonEmptyText
from ...domain.plan import PlanVersion
from ...domain.task import ResearchTask
from ...persistence.runs import now, replace
from ...services.evidence import gaps_for
from ...services.execution import Execution, StopResearch
from ...services.control import elapsed, task_budget
from ...services.sources import normalized_query, select_passages
from ...services.allocation import contract, allocation_notes
from ...services.agent_progress import verified_signature
from ...services.control import execution_done
from ..state import GraphState


class ChildTask(BaseModel):
    question: NonEmptyText = Field(max_length=1200)
    query: NonEmptyText = Field(max_length=400)
    covers: list[NonNegativeInt] = Field(min_length=1, max_length=12)
    responsibility: str = Field(default='', max_length=1000)
    exclusions: list[Annotated[NonEmptyText, Field(max_length=300)]] = Field(default_factory=list, max_length=8)
    deliverable: str = Field(default='', max_length=1000)


class FollowUpQuery(BaseModel):
    query: NonEmptyText
    strategy: Literal['new_sources', 'read_more', 'resolve_conflict', 'stop'] = 'new_sources'
    reason: str = Field(default='', max_length=1000)
    task_action: Literal['retry', 'split', 'supplement', 'stop'] = 'retry'
    children: list[ChildTask] = Field(default_factory=list, max_length=3)


def replan_research(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    record = ctx.read()
    if ctx._model_failure is not None:return {'action':'report'}
    budget = record.run.budget
    if (record.cancel_requested or record.replan_count >= budget.max_replans or not record.plans
            or (budget.max_elapsed_seconds is not None and elapsed(record) >= budget.max_elapsed_seconds)):
        return {'action': 'report'}
    from ...services.budget_policy import closing
    if closing(record):
        return {"action": "report"}
    old = record.plans[-1]
    if record.last_assessed_plan_version != old.version:
        signature = verified_signature(record)
        def assess(current):
            if current.last_assessed_plan_version == old.version: return
            current.stagnant_plan_cycles = current.stagnant_plan_cycles + 1 if current.last_replan_signature == signature else 0
            current.last_replan_signature = signature
            current.last_assessed_plan_version = old.version
        ctx.change(assess)
        record = ctx.read()
    if record.stagnant_plan_cycles >= 2:
        ctx.change(lambda r:setattr(r,'issue','连续两轮计划未新增有效证据或解决要求，停止自动扩展'),
                   'converged',message='连续补查没有有效收益，已停止自动扩展并保留结果')
        return {'action':'report'}
    changes, strategies, children, dispositions, reasons, decisions = {}, {}, {}, {}, {}, []
    for task in record.tasks.values():
        if task.id == record.deep_supplement_task:
            continue  # The independent review can dispatch this focused follow-up only once.
        if record.task_dispositions.get(task.id, 'active') != 'active': continue
        if any(not execution_done(record,dep) for dep in task.depends_on):
            ctx.notice('dependency_blocked','依赖尚未通过交付验收，交由总控处理，不重复启动下游任务',task_id=str(task.id))
            continue
        gaps = gaps_for(record, task.id, verified=True)
        if not task.required or not gaps: continue
        attempts = sorted((a for a in record.attempts.values() if a.task_id == task.id), key=lambda a: a.number)
        if attempts and attempts[-1].error:
            ctx.change(lambda r: setattr(r, 'issue', attempts[-1].error.message), 'replan',
                       message='子任务服务调用失败，保留已有结果，待恢复服务后续跑')
            continue
        if record.no_progress_counts.get(task.id, 0) >= 2:
            dispositions[task.id] = 'stopped'; reasons[task.id] = '连续两次尝试未取得新证据，停止自动补查'
            continue
        notes = [n for aid, n in record.notebooks.items() if record.attempts[aid].task_id == task.id]
        from .verify_evidence import _signature
        if any(record.reviewed_findings.get(f.id)!=_signature(f) for note in notes for f in note.findings):
            ctx.change(lambda r:r.task_reasons.update({task.id:'已有候选发现等待核验，服务恢复后优先核验，不重复拆分检索'}))
            continue
        previous = [q for n in notes for q in n.queries]
        sources = list(dict.fromkeys(sid for n in notes for sid in n.snapshot_ids))
        read = {key for n in notes for key in n.passages_read}
        unread = [sid for sid in sources if select_passages(record.texts.get(sid, ''), task.question, read, str(sid), limit=1)]
        if record.charged_searches >= budget.max_search_calls and not unread:
            continue  # A manual budget increase can resume this task; do not mark it stopped.
        try:
            proposal = ctx.ask('replan', (
                '根据核验缺口选择 task_action：retry 原任务定向补查；split 将过宽任务拆成2至3个更窄子任务；'
                'supplement 新增1至2个针对缺口的子任务；stop 无有效新路径时停止。children.covers引用gaps的零基索引，'
                '所有缺口必须由至少一个子任务覆盖。保留原问题范围和取证要求，不能编造已解决状态。'
                'strategy：new_sources 查新来源；read_more 深读已有正文；resolve_conflict 核对冲突；stop 停止。'
                '只补查影响用户核心问题的缺口。已有正文确实包含缺失信息时才read_more，否则定向检索新来源。'
                '优先retry，只有范围无法一次覆盖才拆分。没有新路径时停止，禁止重复搜索。reason简述依据。'
                '参考当前任务边界和同伴职责，不重新建立相同任务。children必须写清负责范围、排除范围与交付物；'
                '不要为同一批资料的方法、实验和局限各创建一个完整精读任务。按本次问题选择具体划分依据。'
            ), {'question': task.question, 'scope': task.scope.model_dump(mode='json'),
                'gaps': [g.description for g in gaps], 'previous_queries': previous[-8:],
                'unread_source_count': len(unread), 'source_count': len(sources),
                'candidate_count': sum(len(n.findings) for n in notes), 'depth': record.depth,
                'contract': contract(task),
                'peer_tasks': [{'id': str(t.id), 'question': t.question, **contract(t)} for t in record.tasks.values()
                               if t.id != task.id and record.task_dispositions.get(t.id, 'active') == 'active'],
                'remaining_searches': max(0, budget.max_search_calls - record.charged_searches),
                'remaining_task_slots': max(0, 24 - len(record.tasks) - len(children)),
                'latest_handoff': record.results[attempts[-1].id].handoff.model_dump(mode='json') if attempts and attempts[-1].id in record.results and record.results[attempts[-1].id].handoff else None,
                'assistance_messages': [m.model_dump(mode='json') for m in record.agent_messages
                    if not m.handled and (m.sender_task_id==task.id or m.receiver_task_id==task.id)][-6:],
                'consecutive_no_progress': record.no_progress_counts.get(task.id, 0)}, FollowUpQuery)
        except (ProviderError, StopResearch): break
        action = 'stop' if proposal.strategy == 'stop' else proposal.task_action
        reason = proposal.reason or '规划器按证据缺口调整任务'
        decision = {'task_id': str(task.id), 'strategy': proposal.strategy, 'task_action': action,
                    'reason': reason, 'query': proposal.query[:400], 'cycle': record.cycle}
        if action == 'stop':
            dispositions[task.id] = 'stopped'; reasons[task.id] = reason; decisions.append(decision)
            continue
        if action in {'split', 'supplement'}:
            count = len(proposal.children)
            count_ok = 2 <= count <= 3 if action == 'split' else 1 <= count <= 2
            depth = 0; parent = task
            while parent.parent_task_id is not None:
                depth += 1; parent = record.tasks[parent.parent_task_id]
            covered = {index for child in proposal.children for index in child.covers}
            if (not count_ok or covered != set(range(len(gaps))) or depth >= 2
                    or len(record.tasks) + len(children) + count > 24):
                ctx.notice('replan_rejected', '拆分不符合覆盖或任务规模限制，保留原任务', task_id=str(task.id))
                continue
            requirements = {r.key: r for r in task.requirements}
            child_goals = [normalized_query(child.question) for child in proposal.children]
            active_goals = {normalized_query(t.question) for t in record.tasks.values()
                            if record.task_dispositions.get(t.id, 'active') == 'active'}
            if len(set(child_goals)) != len(child_goals) or set(child_goals) & active_goals:
                ctx.notice('replan_rejected', '拆分产生重复研究目标，保留原任务', task_id=str(task.id))
                continue
            for index, child in enumerate(proposal.children):
                key = uuid5(ctx.run_id, f'plan:{old.version + 1}:child:{task.id}:{index}')
                children[key] = ResearchTask(id=key, run_id=ctx.run_id, question=child.question,
                    scope=task.scope, budget=task_budget(record), depends_on=task.depends_on,
                    initial_queries=(child.query,), requirements=tuple(replace(requirements[gaps[i].requirement_key],
                        description=f'{child.responsibility or child.question}；父任务要求：{requirements[gaps[i].requirement_key].description}')
                        for i in dict.fromkeys(child.covers)),
                    completion_condition=task.completion_condition, required=task.required,
                    parent_task_id=task.id, origin=action, created_in_plan=old.version + 1)
                children[key] = replace(children[key], responsibility=child.responsibility or child.question,
                    exclusions=tuple(dict.fromkeys([*task.exclusions, *child.exclusions]))[:8],
                    deliverable=child.deliverable or task.deliverable or task.completion_condition)
            dispositions[task.id] = 'expanded'; reasons[task.id] = reason
            decisions.append(decision)
            continue
        if proposal.strategy == 'read_more' and not unread: continue
        if proposal.strategy != 'read_more' and record.charged_searches >= budget.max_search_calls: continue
        if proposal.strategy == 'read_more' or normalized_query(proposal.query[:400]) not in {normalized_query(q) for q in previous}:
            changes[task.id] = proposal.query[:400]; strategies[task.id] = proposal.strategy
            decisions.append(decision)
    if not (changes or children or dispositions): return {'action': 'report'}
    def revise(current):
        if current.plans[-1].id != old.id or current.cancel_requested: return
        current.tasks.update(children)
        # A concurrent user stop wins over the planner's stale proposal.
        accepted = {key: value for key, value in dispositions.items() if current.task_dispositions.get(key) != 'stopped'}
        for key, child in children.items():
            if current.task_dispositions.get(child.parent_task_id) == 'stopped':
                current.tasks.pop(key, None)
        current.task_dispositions.update(accepted)
        current.task_reasons.update({key: value for key, value in reasons.items() if key in accepted})
        current.follow_up_queries.update(changes); current.follow_up_strategies.update(strategies)
        current.replan_notes.extend(decisions)
        addressed = set(changes) | set(accepted)
        current.agent_messages = [replace(m,handled=True) if m.kind=='help' and m.sender_task_id in addressed else m for m in current.agent_messages]
        pending = [*changes, *[key for key in children if key in current.tasks], *current.pending_tasks]
        current.pending_tasks = [key for key in dict.fromkeys(pending) if current.task_dispositions.get(key, 'active') == 'active']
        version = old.version + 1
        current.plans.append(PlanVersion(id=uuid5(ctx.run_id, f'plan:{version}'), run_id=ctx.run_id,
            version=version, previous_plan_id=old.id, task_ids=tuple(key for key in current.tasks if current.task_dispositions.get(key) != 'removed'),
            created_at=now(), reason='按核验缺口调整任务结构与补查路径', task_snapshots=tuple(current.tasks.values()),
            review_status='pending' if current.require_plan_review else 'automatic', allocation_basis=old.allocation_basis,
            allocation_notes=allocation_notes([t for t in current.tasks.values() if current.task_dispositions.get(t.id, 'active') == 'active'])))
        current.replan_count += 1
    ctx.change(revise, 'replan', message='按核验结果调整计划和任务树', version=old.version + 1, count=len(changes) + len(children))
    return {'action': 'resume'} if ctx.read().pending_tasks else {'action': 'report'}
