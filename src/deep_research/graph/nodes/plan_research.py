"""生成初始计划，建立任务和必答问题之间的对应关系。"""

from typing import Annotated
from uuid import uuid5

from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, NonNegativeInt, create_model, model_validator

from ...adapters.providers import ProviderError
from ...domain._base import NonEmptyText
from ...domain.plan import PlanVersion
from ...domain.task import EvidenceRequirement, ResearchTask, TaskBudget
from ...persistence.runs import now
from ...services.execution import Execution
from ...services.control import TASK_LIMITS, task_budget
from ...services.allocation import allocation_notes
from ...services.sources import normalized_query
from ..state import GraphState


class ProposedTask(BaseModel):
    question: NonEmptyText
    query: NonEmptyText
    depends_on: list[NonNegativeInt] = Field(default_factory=list)
    covers: list[NonNegativeInt] = Field(default_factory=list)
    min_sources: int = Field(default=1, ge=1, le=3)
    responsibility: str = Field(default='', max_length=1000)
    exclusions: list[Annotated[NonEmptyText, Field(max_length=300)]] = Field(default_factory=list, max_length=8)
    deliverable: str = Field(default='', max_length=1000)


class ProposedPlan(BaseModel):
    tasks: Annotated[list[ProposedTask], Field(min_length=1, max_length=12)]
    allocation_basis: str = Field(default='', max_length=1000)


def scoped_plan(required_count: int) -> type[ProposedPlan]:
    """Validate references inside Execution.ask so its existing bounded correction applies."""
    key = Annotated[int, Field(ge=0, lt=max(1, required_count))]
    task_type = create_model('ScopedTask', __base__=ProposedTask,
        covers=(list[key], Field(default_factory=list, max_length=12 if required_count else 0)))
    class ScopedPlan(ProposedPlan):
        tasks: Annotated[list[task_type], Field(min_length=1, max_length=12)]

        @model_validator(mode='after')
        def check_dependencies(self):
            for index, task in enumerate(self.tasks):
                if any(dep >= index for dep in task.depends_on):
                    raise ValueError('depends_on必须引用当前任务之前的零基编号')
            return self
    return ScopedPlan


def normalize_proposals(proposals: list[ProposedTask]) -> tuple[list[ProposedTask], list[list[str]], int]:
    """Only merge equivalent explicit contracts; never infer semantic equivalence from similarity."""
    groups, aliases, seeds, normalized = {}, {}, [], []
    for index, item in enumerate(proposals):
        if any(dep >= index for dep in item.depends_on):
            raise ProviderError('任务依赖必须指向排在它之前的任务')
        key = (normalized_query(item.question), normalized_query(item.responsibility or item.question),
               tuple(sorted(normalized_query(value) for value in item.exclusions)), normalized_query(item.deliverable))
        if key not in groups:
            groups[key] = len(normalized);normalized.append(item.model_copy(deep=True));seeds.append([])
        target = groups[key];aliases[index] = target
        current = normalized[target]
        current.covers = list(dict.fromkeys([*current.covers, *item.covers]))
        current.min_sources = max(current.min_sources, item.min_sources)
        current.depends_on = list(dict.fromkeys([*current.depends_on, *item.depends_on]))
        if item.query not in seeds[target]: seeds[target].append(item.query)
    for index, item in enumerate(normalized):
        item.depends_on = list(dict.fromkeys(aliases[dep] for dep in item.depends_on if aliases[dep] != index))
    # Merging duplicate goals can introduce a cycle (A->B->duplicateA). Refuse it.
    def visit(index, trail, done):
        if index in trail: raise ProviderError('合并重复任务后依赖存在环，需要重新规划')
        if index in done: return
        for dep in normalized[index].depends_on: visit(dep, trail | {index}, done)
        done.add(index)
    done = set()
    for index in range(len(normalized)): visit(index, set(), done)
    return normalized, seeds, len(proposals) - len(normalized)


def apply_depth_constraints(proposals: list[ProposedTask], depth: str) -> list[ProposedTask]:
    if depth == 'quick':
        for proposal in proposals:
            proposal.min_sources = 1
    return proposals


def plan_research(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    record = ctx.read()
    if record.plans or record.cancel_requested:
        return {}
    brief = record.run.brief
    preferences = ctx.memory.get_preferences(ctx.owner_id)
    draft = ctx.ask("plan", (
        "按 task_limit 和 depth 拆分可独立取证的子问题；快速调研优先关键结论，深入调研增加交叉核对和冲突检查。每个任务含一个初始查询。"
        "depends_on 是先于当前任务的零基序号。covers 是这个任务负责的必答问题的零基序号。"
        "历史材料仅用于生成搜索线索。若有对话上下文，只研究本次追问新增的内容，不要重做此前的完整调研。"
        "根据问题选择一条主要分工依据并写入allocation_basis：可按技术路线、作用环节、对象或独立子问题，不能机械固定分类。"
        "每个任务写清responsibility负责范围、exclusions排除范围、deliverable交付物。不同分类维度不应混成互斥类别。"
        "允许资料跨类别，任务必须有不同的研究目标；同源资料的复用应围绕不同目标，不重复完整分析。"
        "类别未知时保留探索任务，后续按证据调整。简单问题只需一个任务，task_limit是上限，不是必须凑满的数量。"
        "min_sources按depth控制：quick 1–2，standard 2–3，deep 3；每个任务covers最多3个必答问题，quick优先合并关键问题。"
        "检索预算有限时降低min_sources，不要把每个必答问题都设成3个独立来源。"
    ), {"brief": brief.model_dump(mode="json"), "memory_leads": record.recall,
        'depth': record.depth, 'task_limit': TASK_LIMITS[record.depth][0],
        'max_search_calls': record.run.budget.max_search_calls,
        'required_question_indices': [{'index': i, 'question': question} for i, question in enumerate(brief.required_questions)],
        "preferred_focus": preferences.focus_areas if preferences else ()}, scoped_plan(len(brief.required_questions)))
    proposals = list(draft.tasks[:TASK_LIMITS[record.depth][0]])
    covered = {index for item in proposals for index in item.covers}
    known = set(range(len(brief.required_questions)))
    if covered - known:
        raise ProviderError("规划引用了不存在的必答问题")
    # 为模型遗漏的必答事项补上对应任务。
    for index in sorted(known - covered):
        question = brief.required_questions[index]
        if len(proposals) < TASK_LIMITS[record.depth][0]:
            proposals.append(ProposedTask(question=question, query=f"{brief.question} {question}", covers=[index]))
        else:
            # Preserve every requirement without breaking the selected depth's task bound.
            min(proposals, key=lambda item: len(item.covers)).covers.append(index)

    proposals, seeds, merged = normalize_proposals(proposals)
    # Quick is a preliminary scan: one verified source may support a claim.
    # Standard/deep keep the planner's multi-source requirement.
    proposals = apply_depth_constraints(proposals, record.depth)
    task_ids = tuple(uuid5(ctx.run_id, f"task:{index}") for index in range(len(proposals)))
    tasks = {}
    for index, proposal in enumerate(proposals):
        task_id = task_ids[index]
        prompts = [brief.required_questions[key] for key in dict.fromkeys(proposal.covers)] or [proposal.question]
        responsibility = proposal.responsibility or proposal.question
        prompts = [question if normalized_query(question) == normalized_query(responsibility)
                   else f'{responsibility}；必答事项：{question}' for question in prompts]
        tasks[task_id] = ResearchTask(
            id=task_id, run_id=ctx.run_id, question=proposal.question, scope=brief.scope,
            budget=task_budget(record),
            initial_queries=tuple(seeds[index]), depends_on=tuple(task_ids[dep] for dep in proposal.depends_on),
            requirements=tuple(EvidenceRequirement(key=f"q-{n}", description=question, min_independent_sources=proposal.min_sources)
                               for n, question in enumerate(prompts, 1)),
            completion_condition="取得满足取证要求的可引用原文",
            required=bool(proposal.covers) or not known,
            responsibility=proposal.responsibility or proposal.question, exclusions=tuple(proposal.exclusions),
            deliverable=proposal.deliverable or '针对负责范围给出结论、原文证据、适用条件和仍待核实的问题',
        )
    plan = PlanVersion(id=uuid5(ctx.run_id, "plan:1"), run_id=ctx.run_id, version=1, task_ids=task_ids,
                       reason="根据调研简报和历史线索建立计划", created_at=now(), task_snapshots=tuple(tasks.values()),
                       review_status='pending' if record.require_plan_review else 'automatic',
                       allocation_basis=draft.allocation_basis or '按可独立回答的研究子问题分工',
                       allocation_notes=((f'已合并 {merged} 个研究问题及边界相同的重复任务',) if merged else ()) + allocation_notes(list(tasks.values())))

    def save(current):
        if not current.plans:
            current.plans.append(plan)
            current.tasks.update(tasks)
            current.pending_tasks.extend(task_ids)

    ctx.change(save, "plan", message="已生成并保存调研计划", count=len(task_ids), version=1)
    return {}
