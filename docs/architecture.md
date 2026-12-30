<!-- 本文说明 LangGraph 节点与数据库之间的架构契约。 -->
# 通用深度调研：架构与节点约定

## 执行链

```mermaid
flowchart TD
    start[需求解析] --> recall[记忆召回]
    start -->|需要澄清| pause[暂停并等待回答]
    recall --> plan[规划]
    plan --> approval[按设置审阅计划]
    approval --> schedule[检查可派发任务]
    schedule --> agents[按空闲槽位滚动运行研究子图]
    agents --> accept[逐项核验与交接验收]
    accept -->|解锁依赖或有限重试| agents
    agents --> schedule
    schedule -->|当前无就绪任务| verify[核验证据]
    verify --> decide[评估重规划]
    decide -->|新计划| approval
    decide -->|交付| report[写报告并发布]
```

顶层图保存工作流位置。数据库运行记录保存计划、任务、尝试、快照、证据和报告。研究子图以尝试 ID 建立独立检查点，工作记录保留查询和候选证据。新建尝试与提交结果分别在事务里完成。
来源正文单独保存在 `research_source_texts` 表；`RunRecord.texts` 是仓库读取时挂上的按需视图，不进入运行 payload，`notebooks.hits` 只保留快照引用。`010_source_texts.sql` 在启动时把旧 payload 的 `texts` 搬到该表，正文与引用它的快照/证据仍在同一事务提交。

图中逐项验收发生在 run_research 滚动控制器内部，主图原有节点标识不改名，以保留旧检查点兼容性。
子图通过 resume_agent 恢复失败步骤，plan_query 在原有查询调用内选择有界动作。
运行台账还保存 AgentDecision、AgentProgress、AgentHandoff 和 AgentMessage；这些是操作理由和协作结果，不保存模型隐式思维过程。
attempt 状态与主运行租约共同约束写入。超时后旧请求可结算用量，但不能继续修改任务业务状态；线程池限制实际同时执行的线程数。

## 稳定的业务语义

- 想让研究 Agent 补查的原因写在 `TaskResult.gaps`，失败原因写在 `TaskAttempt.error`。一次成功执行仍可能留下取证缺口。
- 任务运行前检查依赖和共享预算。外部调用前预留额度，收到回执后结算。预算耗尽时可以交付已核验的部分。
- `Evidence` 的偏移在保存的纯文本上计算，结束偏移使用排他位置。核验和归档时再比对原文。`Claim` 用带方向的证据边记录支持与反驳。
- `PlanVersion` 保留重规划历史。补查沿用任务 ID 并产生新尝试。人工续跑创建新的顶层图运行周期，成功结果仍保存在同一个运行记录中。
- 历史偏好由工作区显式保存，当前调研指定的语言和地区优先。向量不可用时按关键词召回。

## 服务边界

FastAPI 验证请求并向持久化队列提交任务。后台进程用租约保护写入，SSE 通过递增事件序号恢复订阅。运行记录内的短事务避免并发任务覆盖状态。应用采用单工作区令牌，数据库记录按工作区隔离。PostgreSQL 业务表由随包 SQL 创建，LangGraph 检查点表由其持久化组件维护。SSE 轮询和历史/对话列表只读取状态列或 JSON 摘要，不反序列化完整 payload；共享检索等待期间只做只读检查，不写运行记录。


## 通用调研与功能范围

研究目标不限于单一领域；技术、政策、行业及学术问题使用同一工作流，任务边界和取证要求按问题生成。移除资料知识库与上传/收藏入口，所有新增调研均使用联网资料。既有对话、来源快照、存档引用和历史证据记忆保留；009 迁移删除空的知识库表和库字段，旧 payload 中的 `library_*` 读取时忽略。

交互与research两个Worker通道、共享模型额度、延迟恢复和调用追踪沿用现有实现。新建/追问不接受旧source_mode/document_ids，旧知识库运行不自动转换成联网研究。本轮代码及上一轮调度升级尚未经过运行验证。


## MCP 检索适配

Execution/SharedRetrieval仍负责预算、去重和缓存，LiveProvider将搜索/提取代理给MCPSearch，MCPClient管理Streamable HTTP会话和工具发现。默认逐URL提取，由协调器逐次记账；结构化服务可配置较大批次。适配器不把搜索摘要当正文，模型API和MCP服务错误分别处理。共享ProviderError位于adapters/errors.py，providers.py重导出以兼容旧导入，避免MCP适配器与Provider实现循环依赖。本轮尚未运行联调或回归验证。


## 研究模式

新增研究模式策略层，保存每轮模式选择与预算快照。自动选择并入意图识别，关键分析调用按档位映射原生参数，简单调用使用低投入策略。深度报告在 write_report 后进入 final_review，通过则发布，有定向缺口且预算允许时生成一个需要遵循原审批配置的新计划。复核无法完成则标记部分报告。详见 [研究模式](research-modes.md)。
