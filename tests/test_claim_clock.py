"""Active-time accounting must not charge worker downtime to the research budget."""
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest import TestCase
from uuid import uuid4

from deep_research.domain.task import AttemptStatus, TaskAttempt
from deep_research.persistence.runs import settle_attempt_clocks, settle_claim_clock


class ClaimClockTests(TestCase):
    def record(self, started_epoch, elapsed=10.0):
        return SimpleNamespace(elapsed_seconds=elapsed, started_epoch=started_epoch,
                               run=SimpleNamespace(updated_at=datetime.fromtimestamp(1100, UTC)))

    def test_crashed_run_only_charges_time_until_lease_expiry(self):
        record = self.record(started_epoch=1000.0)
        # Lease was last renewed at 1140; the worker died and now is 5000.
        settle_claim_clock(record, epoch=5000.0, lease_until=1200.0, lease_seconds=60.0)
        self.assertEqual(record.elapsed_seconds, 150.0)
        self.assertEqual(record.started_epoch, 5000.0)

    def test_queued_run_without_started_epoch_is_not_charged(self):
        record = self.record(started_epoch=None, elapsed=42.0)
        settle_claim_clock(record, epoch=5000.0, lease_until=None, lease_seconds=60.0)
        self.assertEqual(record.elapsed_seconds, 42.0)
        self.assertEqual(record.started_epoch, 5000.0)

    def test_missing_lease_falls_back_to_last_run_update(self):
        record = self.record(started_epoch=1000.0, elapsed=0.0)
        settle_claim_clock(record, epoch=5000.0, lease_until=None, lease_seconds=60.0)
        self.assertEqual(record.elapsed_seconds, 100.0)
        self.assertEqual(record.started_epoch, 5000.0)

    def test_running_attempt_keeps_active_time_but_not_downtime(self):
        attempt = TaskAttempt(id=uuid4(), task_id=uuid4(), number=1, status=AttemptStatus.RUNNING,
                              started_at=datetime.fromtimestamp(1000, UTC))
        record = SimpleNamespace(attempts={attempt.id: attempt})
        settle_attempt_clocks(record, epoch=5000.0, last_alive=1140.0)
        updated = record.attempts[attempt.id]
        self.assertEqual(updated.active_seconds, 140.0)
        self.assertEqual(updated.started_at.timestamp(), 5000.0)
