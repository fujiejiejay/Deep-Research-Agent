"""Worker-local circuit breaker. Never change providers on auth, quota or schema errors."""
from threading import Lock
from time import monotonic

from ..adapters.errors import ProviderError


class Circuit:
    def __init__(self, threshold, cooldown):
        self.threshold = threshold
        self.cooldown = cooldown
        self.failures = 0
        self.until = 0.0
        self.probing = False
        self.lock = Lock()

    def acquire(self):
        with self.lock:
            if self.probing or monotonic() < self.until:
                return False
            self.probing = bool(self.until)
            return True

    def finish(self, failed):
        with self.lock:
            if self.until and not self.probing:
                return
            self.probing = False
            self.failures = self.failures + 1 if failed else 0
            self.until = monotonic() + self.cooldown if self.failures >= self.threshold else 0.0


def invoke(provider, call):
    circuit = vars(provider).get("circuit") if hasattr(provider, "__dict__") else None
    if circuit is None:
        return call(provider)
    fallback = getattr(provider, "fallback", None)
    if circuit.acquire():
        failed = False
        try:
            return call(provider)
        except ProviderError as error:
            failed = error.retryable and error.status_code in (500, 502, 503, 504)
            if not failed or fallback is None:
                raise
        finally:
            circuit.finish(failed)
    elif fallback is None:
        raise ProviderError("模型服务故障，熔断冷却中", retryable=True, usage=(0, 0), status_code=503)
    return call(fallback)
