"""Transactional admission shared by API and workers; no external message broker."""
from uuid import UUID


class QueueFull(Exception):
    pass


def owner_lock(tx, owner_id: UUID) -> None:
    tx.run('INSERT INTO research_queue_owners(owner_id) VALUES(?) ON CONFLICT(owner_id) DO NOTHING',(str(owner_id),))
    tx.run('SELECT owner_id FROM research_queue_owners WHERE owner_id=?'+tx.row_lock,(str(owner_id),)).fetchone()


def admit(tx, owner_id: UUID, capacity: int, exclude: UUID | None = None) -> None:
    owner_lock(tx,owner_id)
    query="SELECT COUNT(*) AS n FROM research_runs WHERE owner_id=? AND mode='live' AND deleted_at IS NULL AND status IN ('queued','running','awaiting_plan','awaiting_clarification')"
    values=(str(owner_id),)
    if exclude is not None:query+=' AND id<>?';values+=(str(exclude),)
    if tx.run(query,values).fetchone()['n']>=capacity:
        raise QueueFull('待处理任务已达工作区上限，请等待任务完成或取消后再提交')
