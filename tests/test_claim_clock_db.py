"""Repository-level proof that a crash gap is not charged to the run budget."""
import time
from unittest import TestCase

import test_provider_responses as execution


class ClaimClockDatabaseTests(TestCase):
    setUp = execution.ExecutionTests.setUp

    def test_claim_caps_downtime_at_the_lease_window(self):
        record = self.ctx.read()
        lease_until = time.time() - 3600
        started = lease_until - 120

        def age(current):
            current.started_epoch = started
            current.elapsed_seconds = 10.0

        self.ctx.change(age)
        with self.application.database.transaction(write=True) as tx:
            tx.run("UPDATE research_runs SET status='running', lease_until=? WHERE id=?",
                   (lease_until, str(record.run.id)))

        claimed = self.application.runs.claim(self.application.settings.workspace_owner, 'all')
        self.assertIsNotNone(claimed)
        updated, _ = claimed
        # 10s before the crash + one 60s lease window, not the hour-long outage.
        self.assertGreaterEqual(updated.elapsed_seconds, 69)
        self.assertLess(updated.elapsed_seconds, 80)
        self.assertAlmostEqual(updated.started_epoch, time.time(), delta=5)
