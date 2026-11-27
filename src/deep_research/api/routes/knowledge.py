"""User knowledge base upload, listing and deletion."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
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
        return knowledge_for(app.settings)
    except KnowledgeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/documents")
def list_documents(app: App, owner_id: Owner):
    return {"documents": knowledge(app).list_documents(owner_id)}


@router.get("/stats")
def stats(app: App, owner_id: Owner):
    return knowledge(app).stats(owner_id)


@router.post("/documents", status_code=201)
async def upload_document(file: UploadFile, app: App, owner_id: Owner):
    content = await file.read()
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
