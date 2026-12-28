"""Database-backed worker readiness shared by API and background processes."""
import time
from uuid import UUID
from .database import Database


def touch(database: Database, worker_id: str, lane: str = 'all') -> None:
    with database.transaction(write=True) as tx:
        for index, workspace in enumerate(database.settings.workspaces):
            key = worker_id if not index else f"{worker_id}:{index}"
            tx.run("INSERT INTO research_workers(id,owner_id,mode,last_seen,lane) VALUES(?,?,?,?,?) "
                   "ON CONFLICT(id) DO UPDATE SET last_seen=excluded.last_seen,lane=excluded.lane,"
                   "owner_id=excluded.owner_id", (key, str(workspace), database.settings.mode, time.time(), lane))
        tx.run('DELETE FROM research_workers WHERE last_seen<?', (time.time() - 86400,))


def remove(database: Database, worker_id: str) -> None:
    with database.transaction(write=True) as tx:
        for index, _ in enumerate(database.settings.workspaces):
            key = worker_id if not index else f"{worker_id}:{index}"
            tx.run('DELETE FROM research_workers WHERE id=?', (key,))


def readiness(database: Database, owner_id: UUID) -> dict:
    with database.transaction() as tx:
        row = tx.run('SELECT COUNT(*) AS workers, MAX(last_seen) AS last_seen FROM research_workers '
                     'WHERE owner_id=? AND mode=? AND last_seen>=?',
                     (str(owner_id), database.settings.mode, time.time() - 45)).fetchone()
        queue = tx.run("SELECT COUNT(*) AS queued FROM research_runs WHERE owner_id=? AND mode=? AND deleted_at IS NULL AND status='queued'",
                       (str(owner_id), database.settings.mode)).fetchone()
        lanes={r['lane']:r['n'] for r in tx.run('SELECT lane,COUNT(*) AS n FROM research_workers WHERE owner_id=? AND mode=? AND last_seen>=? GROUP BY lane',
                  (str(owner_id),database.settings.mode,time.time()-45)).fetchall()}
        delayed=tx.run("SELECT COUNT(*) AS n FROM research_runs WHERE owner_id=? AND mode=? AND deleted_at IS NULL AND status='queued' AND available_at>?",
                       (str(owner_id),database.settings.mode,time.time())).fetchone()['n']
    return {'ready':bool(lanes.get('all') or (lanes.get('interactive') and lanes.get('research'))), 'count': row['workers'],
            'last_seen': row['last_seen'], 'queued': queue['queued'],'delayed':delayed,'lanes':lanes,'capacity':database.settings.queue_capacity}
