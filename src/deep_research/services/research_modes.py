"""Versioned per-run mode selection, resource presets and provider capability mapping."""
from decimal import Decimal
from pydantic import BaseModel, ConfigDict, TypeAdapter

from ..domain.research_mode import ModeLevel, ResearchMode
from ..domain.run import ResearchBudget
from ..persistence.runs import replace

NAMES = {"auto": "自动", "quick": "快速", "standard": "标准", "deep": "深度"}
KEY_PURPOSES = {"follow_up", "plan", "replan", "verify", "synthesize", "grounding", "compose", "final_review"}
PLANNING = {
    "quick": "围绕用户核心问题制定直接计划，合并可共同回答的问题。必须保留用户明确要求。",
    "standard": "覆盖主要分析维度，明确任务依赖、职责与交付标准，检查是否遗漏必答问题。",
    "deep": "覆盖主要维度和任务依赖，明确影响结论的关键假设与风险，把确有必要的验证纳入原计划，禁止无关扩展。",
}
ANALYSIS = {
    "quick": "聚焦核心问题，直接整理有依据的结论，资料不足须明确说明。",
    "standard": "核对主要约束，比较主要方案并综合多来源证据，检查问题覆盖情况。",
    "deep": "重点检查关键假设、冲突证据、反例和方案权衡，明确结论成立的条件，不得编造证据。",
}
SELECT_INSTRUCTION = (
    "根据用户本轮问题和必要上下文选择研究模式research_mode。"
    "quick适合问候、简单解释、单一事实；standard适合一般调研、常规比较和总结；"
    "deep适合多重约束、复杂论证、方案权衡或矛盾证据调查。"
    "按问题实际复杂度判断，不按字数或关键词机械分类。只输出档位，不输出内部推理过程。"
)


class ModeChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    research_mode: ModeLevel


def budget_for(level, base, overrides, ceiling=None):
    from .control import PRESETS
    values = {**PRESETS[level], **overrides}
    if "max_model_cost_usd" not in overrides and base.max_model_cost_usd is not None:
        values["max_model_cost_usd"] = base.max_model_cost_usd * {
            "quick": Decimal("0.5"), "standard": Decimal("1"), "deep": Decimal("2")}[level]
    budget = replace(base, **values)
    if ceiling is not None:
        cost = min(budget.max_model_cost_usd, ceiling) if budget.max_model_cost_usd is not None else ceiling
        budget = replace(budget, max_model_cost_usd=cost)
    return budget


def initialise(record, settings, mode: ResearchMode | None, overrides):
    if mode is None:
        return
    # Validate even when the repository is called without the HTTP schema.
    mode = TypeAdapter(ResearchMode).validate_python(mode)
    record.research_mode = mode
    record.mode_base_budget = settings.default_budget
    record.mode_budget_overrides = overrides or {}
    if settings.research_max_cost_usd is not None:
        record.mode_cost_ceiling = Decimal(str(settings.research_max_cost_usd))
    apply(record, "standard" if mode == "auto" else mode, selected=mode != "auto")


def apply(record, level: ModeLevel, *, selected=True):
    record.depth = level
    record.run = replace(record.run, budget=budget_for(
        level, record.mode_base_budget, record.mode_budget_overrides, record.mode_cost_ceiling))
    if selected:
        record.mode_selected = level


def select(ctx, level):
    def save(current):
        from .execution import StopResearch
        if current.cancel_requested:
            raise StopResearch("任务已取消")
        if current.research_mode == "auto" and current.mode_selected is None:
            apply(current, level)
    ctx.change(save, "research_mode", message="自动选择研究模式 · " + NAMES[level], selected=level)


def resolve(ctx):
    record = ctx.read()
    if record.research_mode is None:
        return None
    if record.mode_selected:
        return record.mode_selected
    with ctx._mode_lock:
        record = ctx.read()
        if record.mode_selected:
            return record.mode_selected
        questions = []
        if record.parent_run_id:
            questions.append(ctx.runs.get(record.parent_run_id, ctx.owner_id).run.user_question)
        choice = ctx.ask("mode_select", SELECT_INSTRUCTION,
                         {"question": record.run.user_question, "previous_questions": questions}, ModeChoice)
        select(ctx, choice.research_mode)
        return ctx.read().mode_selected


def call_level(level, purpose):
    if level is None:
        return None
    return level if purpose in KEY_PURPOSES else "quick"


def parameters(settings, level, purpose=None, *, recovery=False):
    if level is None:
        return {}, "legacy"
    from urllib.parse import urlsplit
    api = settings.thinking_api
    if api == "auto":
        host = urlsplit(settings.model_base_url).hostname
        model = settings.model or ""
        if host == "api.deepseek.com" and (model == "deepseek-flash" or model.startswith("deepseek-v4")):
            api = "deepseek"
        elif host == "open.bigmodel.cn":
            api = "toggle"
        else:
            api = "none"
    structured = purpose in {"brief", "query", "extract"} or (
        level != "deep" and purpose in {"plan", "replan", "verify"})
    if api in {"deepseek", "toggle"} and (structured or recovery):
        # These endpoints count hidden reasoning against the JSON output cap.
        return {"thinking": {"type": "disabled"}}, "toggle"
    if api == "deepseek":
        return {"thinking": {"type": "enabled"}, "reasoning_effort": {
            "quick": "low", "standard": "high", "deep": "max"}[level]}, "native"
    if api == "effort":
        return {"reasoning_effort": {"quick": "low", "standard": "medium", "deep": "high"}[level]}, "native"
    if api == "toggle":
        return {"thinking": {"type": "disabled" if level == "quick" else "enabled"}}, "toggle"
    return {}, "instructions"


def mode_presets(settings):
    ceiling = Decimal(str(settings.research_max_cost_usd)) if settings.research_max_cost_usd is not None else None
    return {level: {"label": NAMES[level], "budget": budget_for(level, settings.default_budget, {}, ceiling),
                    "independent_review": level == "deep",
                    "description": PLANNING[level],
                    "thinking_control": parameters(settings, level)[1]} for level in ("quick", "standard", "deep")}
