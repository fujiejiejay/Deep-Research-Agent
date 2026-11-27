"""Redis queue semantics: claim, concurrency, delayed retry, lease recovery."""
import time
from unittest import TestCase
from uuid import uuid4

import redis

from deep_research.persistence.redis_queue import RedisQueue


class RedisQueueTests(TestCase):
    def setUp(self):
        self.settings = type("S", (), {
            "redis_url": "redis://127.0.0.1:6379/0",
            "redis_timeout": 2,
            "redis_prefix": "test-drq-" + uuid4().hex,
            "mode": "live",
        })()
        self.queue = RedisQueue(self.settings)
        try:
            self.queue.ping()
        except redis.RedisError:
            self.skipTest("Redis is not available")
        self.owner = str(uuid4())
        self.now = time.time()

    def tearDown(self):
        if hasattr(self, "queue"):
            for lane in ("interactive", "research"):
                for key in self.queue._keys(self.owner, lane):
                    self.queue.client.delete(key)

    def test_claim_and_concurrency(self):
        self.queue.enqueue(self.owner, "r1", "research", self.now)
        claimed = self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        self.assertEqual(claimed[:1], ("r1",))
        self.assertEqual(claimed[2], "research")
        self.assertIsNone(self.queue.claim(self.owner, ["research"], self.now, {"research": 1}))
        self.assertTrue(self.queue.release(self.owner, "r1", "research", claimed[1], self.now))
        again = self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        self.assertEqual(again[:1], ("r1",))

    def test_delayed_retry_is_not_claimable_early(self):
        self.queue.enqueue(self.owner, "r1", "research", self.now + 60)
        self.assertIsNone(self.queue.claim(self.owner, ["research"], self.now, {"research": 1}))
        claimed = self.queue.claim(self.owner, ["research"], self.now + 61, {"research": 1})
        self.assertEqual(claimed[:1], ("r1",))

    def test_expired_lease_is_reclaimed(self):
        self.queue.enqueue(self.owner, "r1", "research", self.now)
        first = self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        queue, active, _ = self.queue._keys(self.owner, "research")
        self.queue.client.zadd(active, {"r1": self.now - 1})
        second = self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        self.assertEqual(second[:1], ("r1",))
        self.assertNotEqual(first[1], second[1])

    def test_old_token_cannot_release_new_lease(self):
        self.queue.enqueue(self.owner, "r1", "research", self.now)
        first = self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        _, active, _ = self.queue._keys(self.owner, "research")
        self.queue.client.zadd(active, {"r1": self.now - 1})
        second = self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        self.assertFalse(self.queue.release(self.owner, "r1", "research", first[1], self.now))
        self.assertTrue(self.queue.release(self.owner, "r1", "research", second[1], self.now))

    def test_expired_active_does_not_override_a_delayed_retry(self):
        queue, active, _ = self.queue._keys(self.owner, "research")
        self.queue.enqueue(self.owner, "r1", "research", self.now)
        self.queue.claim(self.owner, ["research"], self.now, {"research": 1})
        future = self.now + 120
        self.queue.client.zadd(queue, {"r1": future})
        self.queue.client.zadd(active, {"r1": self.now - 1})
        self.assertIsNone(self.queue.claim(self.owner, ["research"], self.now, {"research": 1}))
        self.assertGreaterEqual(self.queue.client.zscore(queue, "r1"), future)
