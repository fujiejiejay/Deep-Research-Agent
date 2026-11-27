"""定义领域模型统一使用的校验规则和可复用字段。"""

from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


# 文本字段按需去掉首尾空白，证据原文由专用字段保留。
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
UsdAmount = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
