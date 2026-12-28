"""组装 API 和 worker 共用的存储、仓库和第三方服务。"""

from dataclasses import dataclass

from .adapters.providers import LiveProvider
from .persistence.database import Database
from .persistence.memory import MemoryRepository
from .persistence.runs import RunRepository
from .settings import Settings


@dataclass
class Application:
    settings: Settings
    database: Database
    runs: RunRepository
    memory: MemoryRepository


def assemble(settings: Settings | None = None) -> Application:
    settings = settings or Settings()
    database = Database(settings)
    # 两种进程都可以安全地执行幂等初始化。
    database.setup()
    return Application(settings, database, RunRepository(database), MemoryRepository(database))


def provider_for(settings: Settings):
    # The API process never needs provider credentials to serve stored reports.
    if any((settings.model_low, settings.model_medium, settings.model_high)):
        from .adapters.tiered import TieredProvider
        provider = TieredProvider(settings)
        targets = list(provider.tiers.values())
    else:
        provider = LiveProvider(settings)
        targets = [provider]
    from .services.gateway import Circuit
    for target in targets:
        target.circuit = Circuit(settings.circuit_threshold, settings.circuit_seconds)
        if settings.fallback_model:
            backup = settings.model_copy(update={
                "model": settings.fallback_model,
                "model_base_url": settings.fallback_base_url or settings.model_base_url,
                "model_api_key": settings.fallback_api_key or settings.model_api_key,
                "mcp_server_url": None,
            })
            target.fallback = LiveProvider(backup)
    return provider
