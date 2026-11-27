"""定义每个研究 Agent 单独保存的检查点字段。"""

from typing import TypedDict


class ResearchState(TypedDict, total=False):
    task_id: str
    attempt_id: str
    # 这里记录循环位置，检索历史留在持久化工作记录中。
    round: int
    query: str
    action: str
    stop_reason: str
    agent_action: str
    decision_reason: str
    source_ids: list[str]
    resume_node: str | None
    entry_node: str
