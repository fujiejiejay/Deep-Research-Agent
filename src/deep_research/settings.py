"""读取 API 和后台 worker 共用的环境配置。"""

from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .domain.run import ResearchBudget


class Member(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    workspace: UUID
    role: Literal["admin", "researcher", "viewer"]
    token: SecretStr = Field(min_length=24)


class Price(BaseModel):
    input: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)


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
    members: list[Member] = Field(default_factory=list, repr=False)
    production: bool = False
    fallback_model: str | None = None
    fallback_base_url: str | None = None
    fallback_api_key: SecretStr | None = None
    circuit_threshold: int = Field(default=3, ge=1)
    circuit_seconds: float = Field(default=30, gt=0)
    allow_hybrid: bool = True
    private_model_hosts: list[str] = Field(default_factory=list)
    trace_endpoint: str | None = None
    prices: dict[str, Price] = Field(default_factory=dict)
    monthly_token_limits: dict[UUID, int] = Field(default_factory=dict)
    run_token_limit: int | None = Field(default=None, gt=0)
    knowledge_backend: Literal["chroma", "sql"] = "chroma"
    reranker_model: str | None = None

    @model_validator(mode="after")
    def validate_members(self):
        if bool(self.fallback_api_key) != bool(self.fallback_base_url) or (
                self.fallback_base_url and not self.fallback_model):
            raise ValueError("Configure fallback model, endpoint and credential together")
        if any(n < 0 for n in self.monthly_token_limits.values()):
            raise ValueError("Monthly token budgets must be nonnegative")
        credentials = [m.token.get_secret_value() for m in self.members]
        if self.api_token is not None:
            if self.members:
                raise ValueError("Choose members or a single API token")
            credentials.append(self.api_token.get_secret_value())
        if self.production and (not credentials or any(len(v) < 24 for v in credentials)):
            raise ValueError("Production requires configured access tokens of at least 24 characters")
        if len(credentials) != len(set(credentials)) or any(not v.strip() for v in credentials):
            raise ValueError("Duplicate or empty access token")
        if len({(m.workspace, m.name) for m in self.members}) != len(self.members):
            raise ValueError("Member names must be unique within each workspace")
        return self

    @property
    def workspaces(self):
        return tuple(dict.fromkeys(m.workspace for m in self.members)) or (self.workspace_owner,)

    workspace_owner: UUID = UUID("09cb67d9-a7cc-42b8-b181-bfd8bc916460")

    context_window: int = Field(default=128_000, ge=4096)
    provider_context_window: int = Field(default=1_000_000, ge=4096)
    context_recent: int = Field(default=10, ge=1, le=100)
    context_interval: int = Field(default=20, ge=1)
    context_trigger: float = 0.75
    context_force: float = 0.90
    context_floor: float = 0.35
    context_target: float = 0.50
    memory_idle_seconds: int = Field(default=1800, ge=0)
    memory_auto_preferences: bool = False

    @model_validator(mode="after")
    def validate_context(self):
        if not (0 < self.context_floor < self.context_trigger < self.context_force <= 1
                and 0 < self.context_target < self.context_trigger):
            raise ValueError("Invalid context compaction thresholds")
        return self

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
    research_max_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    thinking_api: Literal["auto", "deepseek", "effort", "toggle", "none"] = "auto"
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
    flash_max_parallel_requests: int = Field(default=3, ge=1, le=12)
    pro_max_parallel_requests: int = Field(default=2, ge=1, le=12)

    @model_validator(mode="after")
    def tiered_parallelism(self):
        # Keep serial admission for single-model deployments and explicit limits.
        if (self.model_low and self.model_high and self.model_low != self.model_high
                and "model_max_parallel_requests" not in self.model_fields_set):
            self.model_max_parallel_requests = 4
        return self

    def model_pool(self):
        if self.model_low and self.model_high and self.model_low != self.model_high:
            if self.model == self.model_low:
                return "low", min(self.model_max_parallel_requests, self.flash_max_parallel_requests)
            return "pro", min(self.model_max_parallel_requests, self.pro_max_parallel_requests)
        return "single", self.model_max_parallel_requests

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
