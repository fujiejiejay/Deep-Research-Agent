"""读取和保存用户显式设置的调研偏好。"""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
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
