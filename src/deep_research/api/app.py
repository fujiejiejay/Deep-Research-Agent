"""启动 FastAPI，注册路由、错误处理和网页工作台。"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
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
def health(request: Request):
    application = request.app.state.application
    return {"status": "ok", "mode": application.settings.mode,
            'storage': 'postgresql+pgvector' if application.database.postgres else 'sqlite',
            'local_embeddings': application.settings.local_embeddings_enabled,
            'worker': readiness(application.database, application.settings.workspace_owner)}


# Register the frontend last so it cannot shadow the API and health routes.
web = Path(__file__).resolve().parents[1] / "web"
# 静态页面路由排在 API 之后。
app.mount("/", StaticFiles(directory=web, html=True), name="web")
