"""RunRepository uses Redis as the claim index while PostgreSQL stores the run."""
import tempfile
import time
from pathlib import Path
from unittest import TestCase
from uuid import uuid4

import redis

from deep_research.bootstrap import assemble
from deep_research.domain.run import ResearchRun, RunStatus
from deep_research.persistence.runs import now, replace
from deep_research.settings import Settings


class RedisRunRepositoryTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(
            _env_file=None, mode="live", data_dir=Path(self.tmp.name),
            model="test", model_api_key="fake", tavily_api_key="fake",
            queue_backend="redis", redis_prefix="test-runs-" + uuid4().hex,
        )
        try:
            import redis as client
            client.Redis.from_url(self.settings.redis_url, socket_timeout=2).ping()
        except redis.RedisError:
            self.skipTest("Redis is not available")
        self.app = assemble(self.settings)
        self.addCleanup(self.app.database.close)
        self.addCleanup(self._clean_redis)

    def _clean_redis(self):
        queue = self.app.runs.queue
        if queue is None:
            return
        for lane in ("interactive", "research"):
            for key in queue._keys(str(self.settings.workspace_owner), lane):
                queue.client.delete(key)

    def make_run(self):
        moment = now()
        return ResearchRun(
            id=uuid4(), owner_id=self.settings.workspace_owner, user_question="redis queue",
            budget=self.settings.default_budget, status=RunStatus.QUEUED,
            created_at=moment, updated_at=moment,
        )

    def test_create_claim_release_reclaim(self):
        run = self.make_run()
        self.app.runs.create(run)
        first = self.app.runs.claim(self.settings.workspace_owner)
        self.assertIsNotNone(first)
        record, lease = first
        self.assertEqual(record.run.id, run.id)
        self.assertEqual(record.run.status, RunStatus.RUNNING)
        self.app.runs.release(run.id, lease)
        second = self.app.runs.claim(self.settings.workspace_owner)
        self.assertIsNotNone(second)
        self.assertEqual(second[0].run.id, run.id)
        self.assertNotEqual(second[1], lease)

    def test_release_preserves_delayed_retry_time(self):
        run = self.make_run()
        self.app.runs.create(run)
        record, lease = self.app.runs.claim(self.settings.workspace_owner)
        available_at = time.time() + 60

        def defer(current):
            current.scheduler.available_at = available_at
            current.run = replace(current.run, status=RunStatus.QUEUED)

        self.app.runs.change(run.id, self.settings.workspace_owner, defer, lease=lease)
        self.app.runs.release(run.id, lease)
        queue, _, _ = self.app.runs.queue._keys(str(self.settings.workspace_owner), "research")
        score = self.app.runs.queue.client.zscore(queue, str(run.id))
        self.assertGreaterEqual(score, available_at - 1)
