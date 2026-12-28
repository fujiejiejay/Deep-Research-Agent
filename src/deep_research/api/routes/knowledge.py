"""User knowledge base upload, listing and deletion."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, Body
from fastapi.concurrency import run_in_threadpool

from ...bootstrap import Application
from ...services.knowledge import KnowledgeError, knowledge_for
from ..dependencies import application, owner


router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])
App = Annotated[Application, Depends(application)]
Owner = Annotated[UUID, Depends(owner)]
MAX_BYTES = 20 * 1024 * 1024


def knowledge(app: Application):
    try:
        return knowledge_for(app.settings, app.database)
    except KnowledgeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/documents")
def list_documents(app: App, owner_id: Owner):
    return {"documents": knowledge(app).list_documents(owner_id)}


@router.get("/stats")
def stats(app: App, owner_id: Owner):
    return knowledge(app).stats(owner_id)


@router.post("/documents", status_code=201)
async def upload_document(file: UploadFile, app: App, owner_id: Owner, response: Response):
    content = await file.read(MAX_BYTES + 1)
    if app.settings.knowledge_backend == "sql":
        response.status_code = 202
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="单个文档不能超过 20 MB")
    if not content:
        raise HTTPException(status_code=400, detail="文档为空")
    try:
        document = await run_in_threadpool(
            knowledge(app).add_document, owner_id, file.filename or "document.txt", content,
        )
    except KnowledgeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return document


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, app: App, owner_id: Owner):
    removed = knowledge(app).delete_document(owner_id, document_id)
    if not removed:
        raise HTTPException(status_code=404, detail="找不到这个知识库文档")
    return None


@router.post("/documents/{document_id}/retry")
def retry(document_id: str, app: App, owner_id: Owner):
    if app.settings.knowledge_backend != "sql" or not knowledge(app).retry(owner_id, document_id):
        raise HTTPException(409, "只能重试失败的入库任务")
    return {"status": "queued"}


@router.post("/search")
def preview(app: App, owner_id: Owner, q: str = Body(embed=True, min_length=1, max_length=300)):
    return {"hits": knowledge(app).search(owner_id, q, limit=5)}
