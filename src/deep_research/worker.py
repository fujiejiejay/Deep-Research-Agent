"""领取调研任务、续租并从检查点恢复主图。"""

import argparse
import logging
import signal
import threading
from uuid import uuid4
from contextlib import contextmanager

from .adapters.providers import ProviderError
from .bootstrap import Application, assemble, provider_for
from .domain.run import RunStatus
from .graph.build import build_graph
from .graph.nodes.research.build import build_research_graph
from .persistence.checkpoints import open_checkpointer
from .persistence.runs import LeaseLost, now, replace, validate_mode, InvalidTransition
from .persistence import workers
from .services.execution import Execution, StopResearch
from .services.conversations import handle_follow_up
from .settings import Settings
from .services.reports import build_report, render_markdown
from .services.control import pause_clock
from .services.queueing import handoff_research, defer_model
import time


log = logging.getLogger(__name__)


@contextmanager
def worker_runtime(application: Application, lane: str = 'all'):
    provider = provider_for(application.settings)
    attach=getattr(type(provider),'attach_database',None)
    if attach:attach(provider,application.database)
    worker_id = str(uuid4())
    stop_health = threading.Event()
    def keep_ready():
        while not stop_health.wait(10):
            try:
                workers.touch(application.database, worker_id,lane)
            except Exception:
                log.exception('Failed to publish worker heartbeat')
    health_thread = threading.Thread(target=keep_ready, daemon=True, name='worker-readiness')
    try:
        with open_checkpointer(application.settings) as checkpointer:
            graph, research_graph = build_graph(checkpointer), build_research_graph(checkpointer)
            workers.touch(application.database, worker_id,lane)
            health_thread.start()
            yield provider, graph, research_graph
    finally:
        stop_health.set()
        if health_thread.is_alive():
            health_thread.join()
        try:
            workers.remove(application.database, worker_id)
        except Exception:
            log.exception('Failed to clear worker heartbeat')
        provider.close()


def _finish_interrupted(ctx: Execution, message: str) -> None:
    def finish(record):
        record.issue = message
        report = None if record.cancel_requested else build_report(record)
        if report:
            record.report = replace(report, verification="facts_only", published_at=now(), markdown_ref=f"run:{ctx.run_id}:markdown")
            record.markdown = render_markdown(record, record.report)
        else:
            record.report=None;record.markdown=None
        status = RunStatus.FAILED
        if record.cancel_requested:
            status = RunStatus.CANCELLED
        elif report:
            status = RunStatus.PARTIAL
        record.error = message
        record.run = replace(record.run, status=status)

    try:
        ctx.change(finish, "finished", message=message)
    except LeaseLost:
        log.warning("Job changed owners before failure could be saved", extra={"run_id": str(ctx.run_id)})


def process_next(application: Application, provider, graph, research_graph, lane: str = 'all') -> bool:
    owners = application.settings.workspaces
    for _ in owners:
        index = getattr(application, "_next_owner", 0)
        application._next_owner = (index + 1) % len(owners)
        claimed = application.runs.claim(owners[index], lane)
        if claimed is not None:
            break
    if claimed is None:
        return False
    record, lease = claimed
    ctx = Execution(application.settings, application.runs, application.memory,
                    provider, research_graph, record.run.owner_id, record.run.id, lease)
    ctx.defer_rate_limits=True
    stop_renewal = threading.Event()

    def heartbeat():
        while not stop_renewal.wait(15):
            try:
                if not application.runs.renew(ctx.run_id, lease):
                    return
            except Exception:
                log.exception("Failed to renew run lease")

    renewal = threading.Thread(target=heartbeat, name="research-lease", daemon=True)
    renewal.start()
    try:
        ctx.recover_unfinished_calls()
        if record.source_mode == 'library':
            _finish_interrupted(ctx, '旧知识库任务不再续跑，请新建知识库调研')
            return True
        try:
            validate_mode(application.settings, record.source_mode)
        except InvalidTransition as error:
            _finish_interrupted(ctx, str(error))
            return True
        if record.scheduler.deferred_retries and record.scheduler.retry_deadline and time.time()>record.scheduler.retry_deadline:
            _finish_interrupted(ctx,'自动恢复期限已到，已保留进度，可调整预算后手动续跑')
            return True
        if not record.plans and not record.run.brief and handle_follow_up(ctx):
            return True
        if ctx._model_failure is not None:raise ctx._model_failure
        if lane=='interactive':
            handoff_research(ctx)
            return True
        # 显式续跑开启新周期，进程中断则继续原周期。
        cfg = {"configurable": {"thread_id": f"run:{ctx.run_id}:{record.cycle}"}, "recursion_limit": 512}
        snapshot = graph.get_state(cfg)
        initial = None if snapshot.next else {"run_id": str(ctx.run_id)}
        # Each worker restart uses the existing checkpoint for this run cycle.
        from .services.telemetry import span
        with span("research.graph", run_id=str(ctx.run_id), lane=lane, cycle=record.cycle):
            graph.invoke(initial, cfg, context=ctx, durability="sync")
        if ctx._model_failure is not None:
            if not defer_model(ctx,ctx._model_failure):
                _finish_interrupted(ctx,str(ctx._model_failure)+'；未安排后续自动恢复，已保留进度')
    except LeaseLost:
        log.info("Worker ownership expired for run %s", ctx.run_id)
    except (ProviderError, StopResearch) as error:
        if not isinstance(error,ProviderError) or not defer_model(ctx,error):
            _finish_interrupted(ctx, str(error))
    except Exception:
        log.exception("Graph execution failed for run %s", ctx.run_id)
        _finish_interrupted(ctx, "调研运行异常，可在当前记录上继续")
    finally:
        stop_renewal.set()
        renewal.join()
        try:
            ctx.change(pause_clock)
        except LeaseLost:
            pass
        application.runs.release(ctx.run_id, lease)
    return True


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Deep Research worker")
    parser.add_argument("--check", action="store_true", help="验证配置后退出，不领取任务、不调用接口")
    parser.add_argument('--lane',choices=['all','interactive','research','ingestion'],default='all',help='交互意图判断与长调研分离；all兼容单进程运行')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.check:
        settings = Settings()
        provider = provider_for(settings)
        provider.close()
        if not settings.mcp_server_url:
            log.warning("未配置 MCP 搜索服务：普通聊天可用，联网调研暂不可用")
        if settings.queue_backend == "redis":
            from .persistence.redis_queue import RedisQueue
            import redis
            try:
                queue = RedisQueue(settings)
                try:
                    queue.ping()
                    log.info("Redis 队列连接正常")
                finally:
                    queue.client.close()
            except (redis.RedisError, ValueError):
                log.warning("Redis 不可用，将通过 PostgreSQL 领取任务")
        log.info("Worker 配置检查通过，模型账户最大并发 %s", settings.model_max_parallel_requests)
        return
    stopping = threading.Event()
    for action in (signal.SIGTERM, signal.SIGINT):
        signal.signal(action, lambda *_: stopping.set())
    if args.lane == "ingestion":
        settings = Settings()
        if not settings.local_embeddings_enabled or settings.knowledge_backend != "sql":
            return
        from .services.documents import DocumentIndex
        application = assemble(settings)
        index = DocumentIndex(application.database)
        try:
            while not stopping.is_set():
                if not index.process_next():
                    stopping.wait(1)
        finally:
            application.database.close()
        return
    application = assemble()
    from .services.telemetry import configure
    configure(application.settings)
    next_memory_check = 0.0
    with worker_runtime(application,args.lane) as (provider, graph, research_graph):
        while not stopping.is_set():
            try:
                if time.monotonic() >= next_memory_check and args.lane in ('all', 'research'):
                    next_memory_check = time.monotonic() + 30
                    from .services.preferences import consolidate
                    consolidate(application.database)
                if not process_next(application, provider, graph, research_graph,args.lane):
                    stopping.wait(0.7)
            except Exception:
                log.exception('Worker polling failed; retrying')
                stopping.wait(2)


if __name__ == "__main__":
    main()
