"""Redis claim index for the durable PostgreSQL run table.

PostgreSQL remains the source of truth for task payloads and status. Redis owns
the hot path: ready queues, per-lane concurrency, leases and delayed retries.
If Redis is unavailable the repository falls back to the existing PostgreSQL
claim query, so queued work is never lost.
"""
import time
from uuid import uuid4

import redis


# Move expired leases back to the ready queue, then claim one due item.
CLAIM_LUA = """
local expired = redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', ARGV[1])
for _, run in ipairs(expired) do
  redis.call('ZREM', KEYS[2], run)
  redis.call('HDEL', KEYS[3], run)
  redis.call('ZADD', KEYS[1], 'NX', ARGV[1], run)
end
if redis.call('ZCARD', KEYS[2]) >= tonumber(ARGV[3]) then return nil end
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 1)
if #due == 0 then return nil end
local run = due[1]
redis.call('ZREM', KEYS[1], run)
redis.call('HSET', KEYS[3], run, ARGV[2])
redis.call('ZADD', KEYS[2], ARGV[4], run)
return run
"""

RENEW_LUA = """
if redis.call('HGET', KEYS[3], ARGV[1]) ~= ARGV[2] then return 0 end
redis.call('ZADD', KEYS[2], ARGV[3], ARGV[1])
return 1
"""

RELEASE_LUA = """
if redis.call('HGET', KEYS[3], ARGV[1]) ~= ARGV[2] then return 0 end
redis.call('HDEL', KEYS[3], ARGV[1])
redis.call('ZREM', KEYS[2], ARGV[1])
if ARGV[3] ~= '' then redis.call('ZADD', KEYS[1], ARGV[3], ARGV[1]) end
return 1
"""


class RedisQueue:
    def __init__(self, settings):
        from redis.backoff import NoBackoff
        from redis.retry import Retry
        self.client = redis.Redis.from_url(
            settings.redis_url, socket_timeout=settings.redis_timeout, retry=Retry(NoBackoff(), 0),
            socket_connect_timeout=min(1.0, settings.redis_timeout), decode_responses=True,
        )
        self.prefix = f"{settings.redis_prefix}:{settings.mode}"
        self.lease_seconds = 60

    def _keys(self, owner, lane):
        base = f"{self.prefix}:{owner}:{lane}"
        return f"{base}:queue", f"{base}:active", f"{self.prefix}:{owner}:tokens"

    def ping(self) -> bool:
        return bool(self.client.ping())

    def enqueue(self, owner, run_id, lane: str, available_at: float = 0) -> None:
        # A run lives in exactly one lane; remove stale copies before adding.
        for other in ("interactive", "research"):
            queue, active, _ = self._keys(owner, other)
            self.client.zrem(queue, run_id)
            if other != lane:
                self.client.zrem(active, run_id)
        queue, _, _ = self._keys(owner, lane)
        self.client.zadd(queue, {run_id: max(0.0, available_at or time.time())})

    def remove(self, owner, run_id) -> None:
        for lane in ("interactive", "research"):
            queue, active, tokens = self._keys(owner, lane)
            self.client.zrem(queue, run_id)
            self.client.zrem(active, run_id)
            self.client.hdel(tokens, run_id)

    def claim(self, owner, lanes, now: float, concurrency: dict[str, int]):
        for lane in lanes:
            maximum = concurrency.get(lane, 1)
            if maximum <= 0:
                continue
            queue, active, tokens = self._keys(owner, lane)
            token = uuid4().hex
            run_id = self.client.eval(
                CLAIM_LUA, 3, queue, active, tokens,
                now, token, maximum, now + self.lease_seconds,
            )
            if run_id:
                return str(run_id), token, lane
        return None

    def renew(self, owner, run_id, lane: str, token: str) -> bool:
        queue, active, tokens = self._keys(owner, lane)
        return bool(self.client.eval(
            RENEW_LUA, 3, queue, active, tokens,
            run_id, token, time.time() + self.lease_seconds,
        ))

    def release(self, owner, run_id, lane: str, token: str, requeue_at: float | None = None) -> bool:
        queue, active, tokens = self._keys(owner, lane)
        return bool(self.client.eval(
            RELEASE_LUA, 3, queue, active, tokens,
            run_id, token, "" if requeue_at is None else requeue_at,
        ))
