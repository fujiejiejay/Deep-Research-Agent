"""Shared provider failures; adapters must not import one another's implementation."""


class ProviderError(Exception):
    def __init__(self, message: str, *, retryable: bool = False,
                 usage: tuple[int, int] | None = None, status_code: int | None = None,
                 retry_after: float | None = None, provider_code: str | None = None):
        super().__init__(message)
        self.retryable=retryable;self.usage=usage;self.status_code=status_code
        self.retry_after=retry_after;self.provider_code=provider_code
