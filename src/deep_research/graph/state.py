"""定义主图检查点里传递的标识与下一步路由。"""

from typing import TypedDict


class GraphState(TypedDict, total=False):
    run_id: str
    action: str
    # 任务正文和证据在数据库中，通过 ID 读取。
    ready_task_ids: list[str]
