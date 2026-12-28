"""启动 FastAPI，注册路由、错误处理和网页工作台。"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from .dependencies import owner
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ..bootstrap import assemble
from ..persistence.runs import InvalidTransition, RunNotFound
from ..persistence.queue import QueueFull
from .routes import conversations, knowledge, memory, reports, runs
from ..persistence.workers import readiness


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.application = await run_in_threadpool(assemble)
    try:
        yield
    finally:
        app.state.application.database.close()


app = FastAPI(title="General Deep Research", version="0.1.0", lifespan=lifespan)
for router in (conversations.router, runs.router, reports.router, memory.router, knowledge.router):
    app.include_router(router)


@app.exception_handler(RunNotFound)
async def run_not_found(request: Request, error: RunNotFound):
    return JSONResponse(status_code=404, content={"detail": "找不到这次调研"})


@app.exception_handler(QueueFull)
async def queue_full(request: Request, error: QueueFull):
    return JSONResponse(status_code=429,content={'detail':str(error),'code':'queue_full'},headers={'Retry-After':'5'})


@app.exception_handler(InvalidTransition)
async def wrong_status(request: Request, error: InvalidTransition):
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.get("/health")
def health(request: Request, workspace=Depends(owner)):
    application = request.app.state.application
    return {"status": "ok", "mode": application.settings.mode,
            'storage': 'postgresql+pgvector' if application.database.postgres else 'sqlite',
            'local_embeddings': application.settings.local_embeddings_enabled,
            'worker': readiness(application.database, workspace)}


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def ready(request: Request):
    application = request.app.state.application
    try:
        ok = all(readiness(application.database, w)["ready"] for w in application.settings.workspaces)
    except Exception:
        ok = False
    return JSONResponse({"ready": ok}, status_code=200 if ok else 503)


@app.get("/api/audit")
def audit(request: Request, workspace=Depends(owner)):
    if request.state.role != "admin":
        raise HTTPException(403, "需要管理员权限")
    with request.app.state.application.database.transaction() as tx:
        return [dict(row) for row in tx.run(
            "SELECT actor,action,resource,created_at FROM research_audit WHERE owner_id=? "
            "ORDER BY created_at DESC LIMIT 100", (str(workspace),)).fetchall()]


@app.get("/metrics", response_class=PlainTextResponse)
def metrics(request: Request, workspace=Depends(owner)):
    if request.state.role != "admin":
        raise HTTPException(403, "需要管理员权限")
    database = request.app.state.application.database
    state = readiness(database, workspace)
    lines = [f"research_{k} {int(state[k])}" for k in ("queued", "delayed", "ready", "capacity")]
    lines.append(f"research_workers {state['count']}")
    with database.transaction() as tx:
        from ..persistence.runs import now
        monthly = tx.run("SELECT tokens FROM research_monthly_usage WHERE owner_id=? AND period=?",
                         (str(workspace), now().strftime("%Y-%m"))).fetchone()
        lines.append("research_monthly_tokens " + str(monthly["tokens"] if monthly else 0))
        for row in tx.run("SELECT status, COUNT(*) AS n FROM research_runs WHERE owner_id=? "
                          "AND deleted_at IS NULL GROUP BY status", (str(workspace),)).fetchall():
            lines.append('research_runs{status="%s"} %s' % (row['status'], row['n']))
    return "\n".join(lines) + "\n"


# Register the frontend last so it cannot shadow the API and health routes.
web = Path(__file__).resolve().parents[1] / "web"
# 静态页面路由排在 API 之后。
app.mount("/", StaticFiles(directory=web, html=True), name="web")
