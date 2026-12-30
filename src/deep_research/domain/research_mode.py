"""Research modes and explicit resource overrides."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from ._base import UsdAmount

ModeLevel = Literal["quick", "standard", "deep"]
ResearchMode = Literal["auto", "quick", "standard", "deep"]


class BudgetOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_search_calls: int | None = Field(default=None, ge=0)
    max_elapsed_seconds: int | None = Field(default=None, gt=0)
    max_model_tokens: int | None = Field(default=None, gt=0)
    max_model_cost_usd: UsdAmount | None = None
    max_parallel_tasks: int | None = Field(default=None, ge=1, le=12)
    max_replans: int | None = Field(default=None, ge=0, le=8)
    max_model_calls: int | None = Field(default=None, gt=0, le=10000)

    def changes(self):
        values = self.model_dump(exclude_unset=True)
        for key in ("max_search_calls", "max_parallel_tasks", "max_replans", "max_model_calls"):
            if key in values and values[key] is None:
                raise ValueError(f"{key} cannot be null")
        return values
