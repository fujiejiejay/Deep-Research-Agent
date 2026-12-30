"""读取和保存用户显式设置的调研偏好。"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response, HTTPException
from ...services.preferences import OPTIONS, update_slot
from pydantic import BaseModel

from ...bootstrap import Application
from ...domain._base import NonEmptyText
from ...domain.memory import UserPreferences
from ...persistence.runs import now
from ..dependencies import application, owner


router = APIRouter(prefix="/api/memory", tags=["memory"])
App = Annotated[Application, Depends(application)]
Owner = Annotated[UUID, Depends(owner)]


class Preferences(BaseModel):
    report_language: NonEmptyText | None = None
    preferred_regions: tuple[NonEmptyText, ...] = ()
    focus_areas: tuple[NonEmptyText, ...] = ()


@router.get("/preferences")
def get_preferences(app: App, owner_id: Owner):
    return app.memory.get_preferences(owner_id)


@router.put("/preferences")
def set_preferences(body: Preferences, app: App, owner_id: Owner):
    # 工作区 ID 由认证依赖提供。
    preferences = UserPreferences(owner_id=owner_id, updated_at=now(), **body.model_dump())
    app.memory.save_preferences(preferences)
    return preferences


@router.get("/personal")
def get_personal(request: Request, app: App, owner_id: Owner, project_id: UUID | None = None):
    """Return the current member's effective personal and optional project defaults."""
    from ...services.preferences import visible

    return visible(app.database, owner_id, request.state.actor, project_id)


class PersonalEdit(BaseModel):
    slot: str
    value: str


@router.put("/personal", status_code=204)
def edit_personal(
    body: PersonalEdit, request: Request, app: App, owner_id: Owner, project_id: UUID | None = None
):
    if body.value not in OPTIONS.get(body.slot, ()):
        raise HTTPException(422, "不支持的偏好选项")
    scope = (str(owner_id), request.state.actor, str(project_id or ""), body.slot)
    with app.database.transaction(write=True) as tx:
        update_slot(tx, scope, now().isoformat(), body.value)
    return Response(status_code=204)


@router.delete("/personal", status_code=204)
def clear_personal(
    request: Request, app: App, owner_id: Owner, project_id: UUID | None = None, slot: str | None = None
):
    if slot is not None and slot not in OPTIONS:
        raise HTTPException(422, "不支持的偏好类型")
    with app.database.transaction(write=True) as tx:
        stamp = now().isoformat()
        for key in [slot] if slot is not None else sorted(OPTIONS):
            update_slot(tx, (str(owner_id), request.state.actor, str(project_id or ""), key), stamp, "")
    return Response(status_code=204)
