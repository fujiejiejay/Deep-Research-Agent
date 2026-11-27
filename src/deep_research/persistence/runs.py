"""原子更新调研台账和 SSE 事件，管理后台 worker 的所有权。"""

import json
import logging
import time
from datetime import UTC, datetime
from typing import Callable
from uuid import UUID, uuid4

import redis
from pydantic import BaseModel

from ..domain.run import ResearchRun, RunStatus
from ..domain.task import AttemptStatus
from .database import Database, Transaction
from .records import RunRecord
from .queue import admit, owner_lock
from .redis_queue import RedisQueue


log = logging.getLogger(__name__)


def now() -> datetime:
    return datetime.now(UTC)


def replace(model: BaseModel, **changes):
    # Revalidate updates so frozen domain models still enforce their rules.
    return type(model).model_validate({**model.model_dump(), **changes})


def settle_claim_clock(record: RunRecord, epoch: float, lease_until: float | None, lease_seconds: float) -> float:
    """Carry forward only time the previous owner could still have been alive.

    A crashed worker leaves started_epoch in the payload. Counting now-epoch would
    charge the whole outage to the research budget; the lease expiry bounds it.
    """
    if record.started_epoch is not None:
        last_alive = (lease_until - lease_seconds) if lease_until is not None else record.run.updated_at.timestamp()
        last_alive = min(epoch, last_alive)
        record.elapsed_seconds += max(0.0, last_alive - record.started_epoch)
    else:
        last_alive = min(epoch, record.run.updated_at.timestamp())
    record.started_epoch = epoch
    return last_alive


def settle_attempt_clocks(record: RunRecord, epoch: float, last_alive: float) -> None:
    """Resume running task attempts without charging the worker outage."""
    started = datetime.fromtimestamp(epoch, UTC)
    for attempt in list(record.attempts.values()):
        if attempt.status != AttemptStatus.RUNNING or attempt.started_at is None:
            continue
        active = attempt.active_seconds + max(0.0, last_alive - attempt.started_at.timestamp())
        record.attempts[attempt.id] = replace(attempt, active_seconds=active, started_at=started)


class RunNotFound(Exception):
    pass


class LeaseLost(Exception):
    pass


class InvalidTransition(Exception):
    pass


class RunRepository:
    lease_seconds = 60

    def __init__(self, database: Database):
        self.database = database
        self.queue = None
        if database.settings.queue_backend == "redis":
            try:
                self.queue = RedisQueue(database.settings)
            except Exception:
                log.exception("Redis queue unavailable; falling back to PostgreSQL claim")

    def create(self, run: ResearchRun, *, request_kind: str = "research", source_mode: str = 'web',
               depth: str = 'custom', review_plan: bool = False) -> RunRecord:
        if source_mode not in {'web', 'kb', 'hybrid', 'library'}:
            raise InvalidTransition('未知的检索范围')
        source_mode = 'kb' if source_mode == 'library' else source_mode
        if source_mode in {'kb', 'hybrid'} and not self.database.settings.local_embeddings_enabled:
            raise InvalidTransition('知识库检索需要启用本地嵌入 RESEARCH_LOCAL_EMBEDDINGS_ENABLED=true')
        record = RunRecord(run=run, mode=self.database.settings.mode, conversation_id=run.id, request_kind=request_kind,
                           usage_version=2, source_mode=source_mode,
                           depth=depth, require_plan_review=review_plan)
        with self.database.transaction(write=True) as tx:
            admit(tx,run.owner_id,self.database.settings.queue_capacity)
            record.scheduler.lane='interactive' if request_kind in {'message','follow_up'} else 'research'
            record.scheduler.enqueued_at=time.time()
            tx.run(
                "INSERT INTO research_runs (id, owner_id, mode, status, changed_at, payload, conversation_id,queue_lane) VALUES (?, ?, ?, ?, ?, ?, ?,?)",
                (str(run.id), str(run.owner_id), record.mode, run.status.value, run.updated_at.isoformat(), record.model_dump_json(), str(run.id),record.scheduler.lane),
            )
            self._event(tx, run.id, "queued", {"message": "消息已加入队列"})
        self._sync_queue(record)
        return record

    def get(self, run_id: UUID, owner_id: UUID) -> RunRecord:
        with self.database.transaction() as tx:
            row = tx.run(
                "SELECT payload FROM research_runs WHERE id=? AND owner_id=? AND mode='live' AND deleted_at IS NULL",
                (str(run_id), str(owner_id)),
            ).fetchone()
        if row is None:
            raise RunNotFound
        return RunRecord.model_validate_json(row["payload"])

    def list_recent(self, owner_id: UUID, limit: int = 30) -> list[ResearchRun]:
        with self.database.transaction() as tx:
            rows = tx.run(
                "SELECT payload FROM research_runs WHERE owner_id=? AND mode='live' AND deleted_at IS NULL ORDER BY changed_at DESC LIMIT ?",
                (str(owner_id), limit),
            ).fetchall()
        return [RunRecord.model_validate_json(row["payload"]).run for row in rows]

    def change(
        self, run_id: UUID, owner_id: UUID, apply: Callable[[RunRecord], None],
        *, lease: str | None = None, event: tuple[str, dict] | None = None,
        exclusive_conversation: bool = False,
    ) -> RunRecord:
        with self.database.transaction(write=True) as tx:
            if exclusive_conversation:
                admit(tx,owner_id,self.database.settings.queue_capacity,run_id)
                target = tx.run('SELECT conversation_id FROM research_runs WHERE id=? AND owner_id=? AND deleted_at IS NULL',
                                (str(run_id), str(owner_id))).fetchone()
                if target is None:
                    raise RunNotFound
                tx.run('SELECT id FROM research_runs WHERE id=? AND owner_id=? AND deleted_at IS NULL' + tx.row_lock,
                       (target['conversation_id'], str(owner_id))).fetchone()
                other = tx.run("SELECT id FROM research_runs WHERE conversation_id=? AND owner_id=? AND id<>? "
                               "AND deleted_at IS NULL AND status IN ('queued','running','awaiting_clarification','awaiting_plan')",
                               (target['conversation_id'], str(owner_id), str(run_id))).fetchone()
                if other:
                    raise InvalidTransition('这段对话已有任务正在处理，请等待或取消后再续跑')
            row = tx.run(
                "SELECT payload, lease, lease_until FROM research_runs WHERE id=? AND owner_id=? AND mode='live' AND deleted_at IS NULL" + tx.row_lock,
                (str(run_id), str(owner_id)),
            ).fetchone()
            if row is None:
                if lease is not None:
                    raise LeaseLost
                raise RunNotFound
            if lease is not None and (row["lease"] != lease or (row["lease_until"] or 0) < time.time()):
                raise LeaseLost
            record = RunRecord.model_validate_json(row["payload"])
            prior_status=record.run.status
            apply(record)
            if record.run.status==RunStatus.QUEUED and prior_status!=RunStatus.QUEUED and record.scheduler.enqueued_at is None:
                record.scheduler.enqueued_at=time.time()
            record.run = replace(record.run, updated_at=now())
            tx.run(
                "UPDATE research_runs SET payload=?, status=?, changed_at=?,queue_lane=?,available_at=? WHERE id=?",
                (record.model_dump_json(), record.run.status.value, record.run.updated_at.isoformat(),record.scheduler.lane,record.scheduler.available_at, str(run_id)),
            )
            if event is not None:
                self._event(tx, run_id, *event)
        self._sync_queue(record, lease)
        return record

    def claim(self, owner_id: UUID, lane: str = 'all') -> tuple[RunRecord, str] | None:
        if lane not in {'all','interactive','research'}:raise ValueError('Unknown queue lane')
        if self.queue is not None:
            try:
                claimed = self._claim_redis(owner_id, lane)
                if claimed is not None:
                    return claimed
            except redis.RedisError:
                log.exception("Redis claim failed; falling back to PostgreSQL")
        claimed = self._claim_postgres(owner_id, lane)
        if claimed is not None and self.queue is not None:
            self._queue_remove(owner_id, claimed[0].run.id)
        return claimed

    def _claim_postgres(self, owner_id: UUID, lane: str):
        epoch = time.time()
        with self.database.transaction(write=True) as tx:
            owner_lock(tx,owner_id)
            lock = " FOR UPDATE SKIP LOCKED" if tx.postgres else ""
            lanes=['interactive','research'] if lane=='all' else [lane]
            eligible=[]
            for candidate in lanes:
                active=tx.run("SELECT COUNT(*) AS n FROM research_runs WHERE owner_id=? AND mode=? AND deleted_at IS NULL AND status='running' AND queue_lane=? AND lease_until>?",
                              (str(owner_id),self.database.settings.mode,candidate,epoch)).fetchone()['n']
                maximum=getattr(self.database.settings,candidate+'_concurrency')
                if active<maximum:eligible.append(candidate)
            if not eligible:return None
            lane_filter=' AND queue_lane IN ('+','.join('?' for _ in eligible)+') '
            row = tx.run(
                "SELECT id, payload, lease_until FROM research_runs WHERE owner_id=? AND mode=? AND deleted_at IS NULL AND "
                "((status='queued' AND (lease IS NULL OR lease_until < ?)) "
                "OR (status='running' AND (lease_until IS NULL OR lease_until < ?))) AND available_at<=?"+lane_filter+" ORDER BY changed_at,id LIMIT 1" + lock,
                (str(owner_id), self.database.settings.mode, epoch, epoch,epoch,*eligible),
            ).fetchone()
            if row is None:
                return None
            lease = str(uuid4())
            record = self._activate(tx, row, lease, epoch)
        return record, lease

    def _claim_redis(self, owner_id: UUID, lane: str):
        epoch = time.time()
        lanes = ['interactive','research'] if lane == 'all' else [lane]
        concurrency = {candidate: getattr(self.database.settings, candidate + '_concurrency') for candidate in lanes}
        for _ in range(5):
            claimed = self.queue.claim(str(owner_id), lanes, epoch, concurrency)
            if claimed is None:
                return None
            run_id, lease, claimed_lane = claimed
            with self.database.transaction(write=True) as tx:
                lock = " FOR UPDATE SKIP LOCKED" if tx.postgres else ""
                row = tx.run(
                    "SELECT id, payload, lease_until FROM research_runs WHERE id=? AND owner_id=? AND mode=? AND deleted_at IS NULL" + lock,
                    (run_id, str(owner_id), self.database.settings.mode),
                ).fetchone()
                if row is None:
                    self._queue_remove(owner_id, UUID(run_id))
                    continue
                record = RunRecord.model_validate_json(row["payload"])
                if record.run.status not in {RunStatus.QUEUED, RunStatus.RUNNING} or record.scheduler.lane != claimed_lane:
                    self._queue_remove(owner_id, UUID(run_id))
                    continue
                record = self._activate(tx, row, lease, epoch)
            return record, lease
        return None

    def _activate(self, tx: Transaction, row, lease: str, epoch: float):
        record = RunRecord.model_validate_json(row["payload"])
        if record.run.status==RunStatus.QUEUED:
            record.scheduler.queue_wait_seconds+=max(0,epoch-(record.scheduler.enqueued_at or record.run.updated_at.timestamp()))
        record.scheduler.enqueued_at=None
        record.scheduler.claims+=1
        record.scheduler.available_at=0
        if record.scheduler.deferred_retries:
            record.error=None;record.issue=None;record.provider_pause=None
        last_alive = settle_claim_clock(record, epoch, row["lease_until"], self.lease_seconds)
        settle_attempt_clocks(record, epoch, last_alive)
        record.run = replace(record.run, status=RunStatus.RUNNING, updated_at=now())
        tx.run(
            "UPDATE research_runs SET status=?, payload=?, changed_at=?, lease=?, lease_until=?,available_at=0 WHERE id=?",
            ("running", record.model_dump_json(), record.run.updated_at.isoformat(), lease, epoch + self.lease_seconds, row["id"]),
        )
        self._event(tx, record.run.id, "running", {"message": "正在处理消息"})
        return record

    def _sync_queue(self, record: RunRecord, lease: str | None = None) -> None:
        if self.queue is None:
            return
        owner, run_id = record.run.owner_id, record.run.id
        try:
            if record.run.status == RunStatus.QUEUED:
                self.queue.enqueue(str(owner), str(run_id), record.scheduler.lane,
                                   record.scheduler.available_at or time.time())
            elif record.run.status == RunStatus.RUNNING:
                if lease is not None:
                    self.queue.renew(str(owner), str(run_id), record.scheduler.lane, lease)
            else:
                self.queue.remove(str(owner), str(run_id))
        except redis.RedisError:
            log.exception("Redis queue sync failed; PostgreSQL remains authoritative")

    def _queue_remove(self, owner_id: UUID, run_id: UUID) -> None:
        if self.queue is None:
            return
        try:
            self.queue.remove(str(owner_id), str(run_id))
        except redis.RedisError:
            log.exception("Redis queue remove failed")

    def renew(self, run_id: UUID, lease: str) -> bool:
        with self.database.transaction(write=True) as tx:
            finished = tx.run(
                "UPDATE research_runs SET lease_until=? WHERE id=? AND lease=? AND deleted_at IS NULL AND lease_until>=?",
                (time.time() + self.lease_seconds, str(run_id), lease, time.time()),
            )
            if finished.rowcount != 1:
                return False
            row = tx.run("SELECT owner_id, queue_lane FROM research_runs WHERE id=?", (str(run_id),)).fetchone()
        if row is not None and self.queue is not None:
            try:
                if not self.queue.renew(str(row["owner_id"]), str(run_id), row["queue_lane"], lease):
                    log.warning("Redis lease token was not found; PostgreSQL lease remains authoritative")
            except redis.RedisError:
                log.exception("Redis lease renewal failed; PostgreSQL lease remains valid")
        return True

    def release(self, run_id: UUID, lease: str) -> None:
        with self.database.transaction(write=True) as tx:
            row = tx.run("SELECT owner_id, queue_lane, status, payload FROM research_runs WHERE id=? AND lease=?",
                         (str(run_id), lease)).fetchone()
            tx.run("UPDATE research_runs SET lease=NULL, lease_until=NULL WHERE id=? AND lease=?",
                   (str(run_id), lease))
        if row is not None and self.queue is not None:
            requeue = None
            if row["status"] == "queued":
                try:
                    available_at = float(json.loads(row["payload"]).get("scheduler", {}).get("available_at") or 0)
                except (ValueError, TypeError, AttributeError):
                    available_at = 0
                requeue = max(time.time(), available_at)
            elif row["status"] == "running":
                requeue = time.time()
            try:
                self.queue.release(str(row["owner_id"]), str(run_id), row["queue_lane"], lease, requeue)
            except redis.RedisError:
                log.exception("Redis lease release failed; PostgreSQL fallback will reclaim")

    def events(self, run_id: UUID, after: int) -> list[dict]:
        with self.database.transaction() as tx:
            rows = tx.run(
                "SELECT sequence, kind, created_at, payload FROM research_events "
                "WHERE run_id=? AND sequence>? ORDER BY sequence LIMIT 100", (str(run_id), after),
            ).fetchall()
        return [
            {"sequence": row["sequence"], "kind": row["kind"], "at": row["created_at"], **json.loads(row["payload"])}
            for row in rows
        ]

    @staticmethod
    def _event(tx: Transaction, run_id: UUID, kind: str, payload: dict) -> None:
        # All writers acquire the run row first, so event order follows commit order.
        row = tx.run(
            "SELECT COALESCE(MAX(sequence), 0) AS tail FROM research_events WHERE run_id=?",
            (str(run_id),),
        ).fetchone()
        tx.run(
            "INSERT INTO research_events (run_id, sequence, created_at, kind, payload) VALUES (?, ?, ?, ?, ?)",
            (str(run_id), row["tail"] + 1, now().isoformat(), kind, json.dumps(payload, ensure_ascii=False)),
        )
