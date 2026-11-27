"""读取 API 和后台 worker 共用的环境配置。"""

from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .domain.run import ResearchBudget


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RESEARCH_", env_file=".env", env_ignore_empty=True, extra="ignore",hide_input_in_errors=True
    )

    mode: Literal["live"] = "live"
    data_dir: Path = Path(".research-data")
    database_url: str | None = None
    database_pool_size: int = Field(default=8, ge=1, le=32)
    local_embeddings_enabled: bool = False
    local_embeddings_model: str = 'BAAI/bge-small-zh-v1.5'
    api_token: SecretStr | None = None
    workspace_owner: UUID = UUID("09cb67d9-a7cc-42b8-b181-bfd8bc916460")

    model_api_key: SecretStr | None = None
    model_base_url: str = "https://api.openai.com/v1"
    model: str | None = None
    # Optional per-purpose model tiers. Empty values fall back to `model`.
    model_low: str | None = None
    model_medium: str | None = None
    model_high: str | None = None
    model_low_thinking: Literal["auto", "enabled", "disabled"] | None = None
    model_medium_thinking: Literal["auto", "enabled", "disabled"] | None = None
    model_high_thinking: Literal["auto", "enabled", "disabled"] | None = None
    model_token_parameter: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    # DeepSeek supports this switch. Auto omits it for other compatible services.
    model_thinking: Literal["auto", "enabled", "disabled"] = "auto"
    # Set this to the chosen provider's supported maximum to remove low node caps.
    model_max_output_tokens: int = Field(default=16_384, gt=0)
    embeddings_model: str | None = None
    tavily_api_key: SecretStr | None = None
    mcp_server_url: SecretStr | None = None
    mcp_api_key: SecretStr | None = None
    mcp_timeout: float = Field(default=60,gt=0,le=300,allow_inf_nan=False)
    mcp_extract_enabled: bool = True
    mcp_search_tool: str = Field(default='tavily_search',min_length=1,max_length=120)
    mcp_extract_tool: str = Field(default='tavily_extract',min_length=1,max_length=120)
    # Text-formatted results cannot reliably delimit several untrusted page bodies.
    mcp_extract_batch_size: int = Field(default=1,ge=1,le=8)
    provider_timeout: float = Field(default=35, gt=0, le=120)
    model_max_parallel_requests: int = Field(default=1, ge=1, le=12)
    model_min_interval_seconds: float | None = Field(default=None, ge=0, le=120)
    model_rate_limit_cooldown_seconds: float | None = Field(default=None, ge=0, le=300)
    task_retry_limit: int = Field(default=1, ge=0, le=2)
    queue_capacity: int = Field(default=80, ge=1, le=10000)
    # Redis is the primary claim index; PostgreSQL remains the durable source of truth
    # and the fallback when Redis is unavailable.
    queue_backend: Literal["postgres", "redis"] = "postgres"
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_prefix: str = "deep-research"
    redis_timeout: float = Field(default=2.0, gt=0, le=30)
    interactive_concurrency: int = Field(default=1, ge=1, le=12)
    research_concurrency: int = Field(default=1, ge=1, le=12)
    deferred_retry_limit: int = Field(default=2, ge=0, le=5)
    deferred_retry_window_seconds: int = Field(default=900, ge=30, le=86400)
    input_price_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_price_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    default_budget: ResearchBudget = Field(default_factory=lambda: ResearchBudget(
        max_model_tokens=None,
        max_search_calls=30,
        max_elapsed_seconds=900,
        max_parallel_tasks=4,
        max_replans=2,
    ))

    # 本地数据使用绝对路径，两个进程可以明确指向同一目录。
    @field_validator('mcp_server_url')
    @classmethod
    def valid_mcp_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:return value
        from urllib.parse import urlsplit
        try:
            url=urlsplit(value.get_secret_value());_ = url.port
            valid=url.scheme in {'http','https'} and bool(url.hostname) and not (url.username or url.password or url.fragment)
        except ValueError:valid=False
        if not valid:raise ValueError('MCP 地址必须是无用户信息和片段的 HTTP/HTTPS 服务地址')
        return value

    @property
    def data_path(self) -> Path:
        return self.data_dir.resolve()

    def tier_model(self, tier: str) -> str | None:
        return getattr(self, f"model_{tier}") or self.model

    def tier_thinking(self, tier: str) -> str:
        return getattr(self, f"model_{tier}_thinking") or self.model_thinking
