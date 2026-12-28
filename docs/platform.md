# 平台升级与验收

## 升级已有项目

1. 等待在途任务结束，停止 API、交互和研究 Worker。保留原代码快照、配置、模型缓存、Chroma 及数据库备份。PostgreSQL 使用 pg_dump 自定义格式并在独立库试恢复。SQLite 需备份主库和检查点，运行中不要直接复制单个数据库文件。
2. 在项目根目录激活 datapilot，执行 `python -m pip install -e ".[local-embeddings,telemetry]"`。不用本地模型或追踪时可只安装基础包。现有模型必须提前缓存。
3. 使用备份恢复出的测试库先启动新代码。API 和 Worker 组装时自动执行迁移。010 建立正文表，011 校验并分批转移旧正文，同时建立幂等和审计表。已应用 010 的库也会复查。非法正文类型、JSON 或内容冲突会回滚整个迁移事务，请按运行 ID 排查原记录。012 建立文档和分块表，013 仅 PostgreSQL 执行，需要支持 HNSW 的 pgvector。014 保存新发布的 Markdown 版本，015 开始累计月度用量。升级前历史费用和报告版本不会自动回填。
4. 比对历史任务数量、抽查引用原文与偏移，再统一启动新 API 和 Worker。使用 `启动调研.bat` 或 `docker compose up --build`。Compose 自带口令用于本机开发。发布前替换数据库凭据，限制端口，并使用 HTTPS。
5. 回滚时先停新进程，恢复同一时间点的数据库、文档、检查点和旧代码。旧程序无法直接读取新正文布局。恢复备份会覆盖之后的写入，切换前请先保留增量。

## 身份与授权

默认保持单工作区本地体验。生产设置 `RESEARCH_PRODUCTION=true`，未配置有效令牌会拒绝启动。单工作区使用 `RESEARCH_API_TOKEN`，多成员改用 `RESEARCH_MEMBERS`，二者互斥。下列 JSON 为结构示意，必须替换令牌，使用至少 24 个随机可打印字符。

```json
[{"name":"analyst","workspace":"09cb67d9-a7cc-42b8-b181-bfd8bc916460","role":"researcher","token":"<替换为随机令牌>"}]
```

成员经 Authorization Bearer 认证。所有同工作区成员共享报告、历史、偏好和文档。viewer 只读，researcher 可写，admin 另可读 /api/audit 和 /metrics。审计是通过鉴权的写请求记录，包含时间、成员、方法、资源路径，不表示请求一定成功。成员管理使用配置文件，变更后同步重启各进程。保留旧 workspace UUID 才能继续访问原记录。移除工作区前先处理积压任务。

## 共享知识库

直接启动默认继续使用本机 Chroma。共享部署设置以下环境变量，API、交互和研究 Worker 及入库进程必须一致。

```dotenv
RESEARCH_KNOWLEDGE_BACKEND=sql
RESEARCH_LOCAL_EMBEDDINGS_ENABLED=true
RESEARCH_ALLOW_HYBRID=false
RESEARCH_PRIVATE_MODEL_HOSTS=["models.example.org"]
```

私有模型主机白名单按域名精确匹配主备模型，示例只允许 models.example.org。未配置时不限制。仅知识库模式仍调用配置的模型进行推理。禁用混合检索可以阻止该模式向联网工具发送查询。检索范围不会代替网络层的数据防泄漏策略。

手动运行 `python -m deep_research.worker --lane ingestion`。Compose 设置 RESEARCH_MODEL_CACHE 指向包含 hub 子目录的 Hugging Face 缓存根目录，挂载在 /models。RESEARCH_RERANKER_MODEL 可选，指定本地已有的 CrossEncoder。Compose 构建时需同时启用本地依赖。

SQL 上传返回 202，同工作区相同文件内容复用记录。入库 Worker 按批生成 512 维向量。处理中断后等待租约过期重新处理，最多三次。索引和可见状态同事务提交。成功后清除上传字节，失败时可在界面重试。PostgreSQL 用全文索引与向量索引分别召回，再用 RRF 融合。SQLite 仅适用于小规模验证。Chroma 与 SQL 之间没有自动搬迁，切换前请保留原文并重新上传。模型变更需重新索引。

删除文档会级联删除 SQL 分块，已发布的历史报告与快照仍保留。知识库追问只复用同范围问题，重新检索原文。网页历史记忆只接收纯联网任务，超过复核期的线索不再自动复用。模型可能接触提交的内部文本，请按数据分级决定模型部署地点。

## 模型、额度与故障

```dotenv
RESEARCH_PRICES={"model-a":{"input":2,"output":4}}
RESEARCH_RUN_TOKEN_LIMIT=100000
RESEARCH_MONTHLY_TOKEN_LIMITS={"09cb67d9-a7cc-42b8-b181-bfd8bc916460":2000000}
RESEARCH_CIRCUIT_THRESHOLD=3
RESEARCH_CIRCUIT_SECONDS=30
```

价格按每百万 Token 美元配置，名称匹配实际调用模型。缺省回退到原全局单价。月度额度按 UTC 月和工作区累计对话模型请求，预留后按回执修正。没有回执时保持保守估计，远程向量调用不计入该月度表。单次预留大于余额时拒绝调用。

可设 RESEARCH_FALLBACK_MODEL，在同供应商使用备用模型。切换供应商时还需同时配置 RESEARCH_FALLBACK_BASE_URL 和 RESEARCH_FALLBACK_API_KEY。只对可重试的 500、502、503、504 尝试切换。进程内熔断器与原有共享 429 冷却独立。备用调用也使用预算与回执。

## 运维与验收

- GET /health/live 只检查进程。GET /health/ready 在数据库异常或缺少交互、研究 Worker 心跳时返回 503。此探针不代表模型、文档入库或外部搜索可用。
- 管理员 GET /metrics 导出队列、任务状态、Worker 数量、月度 Token 等 Prometheus 指标。可选 RESEARCH_TRACE_ENDPOINT 为 OTLP HTTP traces 完整接收地址。Worker 记录研究图和模型调用 span，不采集输入和原文。
- 创建研究和追问可发送 Idempotency-Key。同工作区相同键和请求返回同一运行记录，键冲突或任务已删除返回 409。幂等记录没有自动过期。
- 报告页提供历史版本、Word、Markdown、浏览器打印与另存 PDF。Word 按标题、段落和列表转换，复杂表格仍是文本。复核失败时丢弃生成正文，保留已核验结论。
- 运行 `python -m unittest discover -s tests -v`。真实集成测试需独立 TEST_POSTGRES_URL、public 中的 vector 扩展与本机 6379 Redis。CI 使用隔离的服务及固定嵌入向量，实际模型测试需本地缓存。数据库集成测试会创建和清理独立 schema，禁止指向业务库。
- 真实评测使用 `python scripts/eval.py --run --base-url http://127.0.0.1:8000`。需要鉴权时将 EVAL_API_TOKEN 提供给该进程。真实请求会消耗模型额度。编号可回查、结论关联引用和语义支持度是三个不同指标。
