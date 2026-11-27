<!-- 记录核心节点的输入、输出以及副作用。 -->
# 节点接口

主图节点保持每个文件一个节点函数。函数接收 GraphState 和 Runtime，返回需要写回主图的小型状态更新。数据库写入通过共享 Execution 依赖完成。

| 节点 | 读取 | 产出 |
|---|---|---|
| parse_request | 用户问题、澄清回答 | ResearchBrief，或者进入等待澄清状态 |
| recall_memory | ResearchBrief、用户偏好 | 调整后的简报与历史检索线索 |
| plan_research | 简报和线索 | PlanVersion、ResearchTask 和待执行队列 |
| schedule_tasks | 待执行任务、依赖验收及共享预算 | 可派发检查或转入核验/报告 |
| run_research | 就绪队列、并发槽位、重试与超时 | 滚动派发、逐项核验验收、TaskAttempt、TaskResult、协作消息和子图检查点 |
| verify_evidence | Finding、Evidence、SourceSnapshot | 核验后的 Claim |
| replan_research | 核验缺口和剩余预算 | 补查查询和新的计划版本 |
| write_report | 核验后的 Claim | 摘要、分主题正文、综合判断、ResearchReport 草稿及 Markdown；撰写失败时回退为结论清单 |
| publish_report | 草稿和引用数据 | 已发布报告、运行终态、长期记忆 |

研究子图先恢复检查点，再由 plan_query 选择 search/read/reuse/ask_help/finish。
search 经搜索和正文读取进入取证，read/reuse 从系统已有来源进入取证，ask_help 保存消息后交回，finish 交回当前结果。
assess_progress 按原文证据与取证要求增量决定继续或结束。结果引用数据库证据对象，节点返回值只保留路由信息和标识。
交回不代表验收通过；只有核验满足交付要求后，新的依赖任务才能运行。失败尝试的新重试从失败步骤恢复，旧尝试的业务写入被隔离。
