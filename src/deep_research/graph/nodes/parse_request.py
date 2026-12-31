"""将用户原始问题和澄清回答整理成结构化的调研简报。"""

from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from ...domain.run import ResearchBrief, ResearchScope, RunStatus
from ...persistence.runs import replace
from ...services.execution import Execution
from ..state import GraphState


class ParsedRequest(BaseModel):
    question: str
    scope: ResearchScope = ResearchScope()
    required_questions: list[str] = Field(default_factory=list, max_length=12)
    assumptions: list[str] = Field(default_factory=list)
    report_language: str | None = None
    clarification_question: str | None = None


def parse_request(state: GraphState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    record = ctx.read()
    if record.cancel_requested:
        return {"action": "report"}
    if record.run.brief:
        return {"action": "recall"}
    target = {"quick": 3, "standard": 5, "deep": 8}.get(record.depth, 5)
    parsed = ctx.ask("brief", (
        "你是通用深度调研系统，研究对象可以是技术、行业、政策、产品或学术问题，不预设领域或固定体裁。"
        "根据目标明确需要核实的事实、比较维度和来源类型；政策核实适用地区/生效时间，数据核实统计口径/年份，技术核实版本/条件。"
        "解析研究目标、适用的时间和地区。只有对象或范围不确定会显著改变结论时才提出一个澄清问题。"
        "用户给过澄清时结合答案继续推进。保留时效要求和用户指定的报告语言。"
        "以用户原话为准，question保留原始目标，不改写成详尽调研清单。"
        "required_questions按用户明确提出的目标拆分，每个目标一个问题。两个目标只列两项。"
        f"通常不超过{target}项，"
        "用户明确列出更多要求时保留全部要求，超过12项合并同类项。每项简短、可独立回答，不列子清单。"
        "不得把方法建议、补充背景、假定的国家、年份、指标或对比维度升为必答项。不要为了全面扩大研究范围。"
        "例如询问人形机器人关键技术与投资趋势，只列关键技术、投资趋势两个问题。禁止添加未要求的政策、产能、厂商、风险或良率等必答项。"
        "根据提供的_current_time_utc解释今年、最近等相对时间。检索已发表资料的截止日期不得晚于当前日期；未来预测需明确列为假设。"
    ), {"question": record.run.user_question, "clarification": record.clarification_answer,
        "conversation_context": record.conversation_context}, ParsedRequest)
    # 暂停和等待用户回答由持久化的运行状态表达。
    if parsed.clarification_question and not record.clarification_answer:
        def pause(current):
            current.clarification_question = parsed.clarification_question
            current.run = replace(current.run, status=RunStatus.AWAITING_CLARIFICATION)
        ctx.change(pause, "clarification", message=parsed.clarification_question)
        return {"action": "pause"}

    payload = parsed.model_dump(exclude={"clarification_question"})
    payload['required_questions'] = list(dict.fromkeys(q.strip() for q in parsed.required_questions if q.strip())) or [parsed.question]
    brief = ResearchBrief.model_validate(payload)

    def store(current):
        current.run = replace(current.run, brief=brief)
        current.clarification_question = None

    ctx.change(store, "brief", message="已确定调研范围")
    return {"action": "recall"}
