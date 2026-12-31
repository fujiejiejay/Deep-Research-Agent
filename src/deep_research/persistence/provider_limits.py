"""Account-scoped request slots and cooldown shared by worker processes."""
import time
from contextlib import contextmanager
from hashlib import sha256
from threading import Event, Thread
from uuid import uuid4
from ..adapters.providers import ProviderError


class ProviderLimits:
    def __init__(self, database, settings, interval: float):
        self.database=database;self.parallel=settings.model_max_parallel_requests;self.interval=interval
        self.pool, self.pool_limit = settings.model_pool()
        self.ttl=max(90,settings.provider_timeout+60)
        # Never persist a credential or URL; workers using the same endpoint/account share this key.
        self.key=sha256((settings.model_base_url.rstrip('/')+'\0'+settings.model_api_key.get_secret_value()).encode()).hexdigest()

    @contextmanager
    def locked(self):
        with self.database.transaction(write=True) as tx:
            tx.run('INSERT INTO research_provider_limits(resource_key) VALUES(?) ON CONFLICT(resource_key) DO NOTHING',(self.key,))
            row=tx.run('SELECT next_start,blocked_until FROM research_provider_limits WHERE resource_key=?'+tx.row_lock,(self.key,)).fetchone()
            yield tx,row

    def acquire(self, token: str) -> bool:
        epoch=time.time()
        with self.locked() as (tx,row):
            if row['blocked_until']>epoch+5:
                raise ProviderError('共享模型接口正在冷却，任务已保留等待恢复',retryable=True,usage=(0,0),status_code=429,retry_after=row['blocked_until']-epoch)
            tx.run('DELETE FROM research_provider_slots WHERE resource_key=? AND expires_at<=?',(self.key,epoch))
            count=tx.run('SELECT COUNT(*) AS n FROM research_provider_slots WHERE resource_key=?',(self.key,)).fetchone()['n']
            if count>=self.parallel:return False
            if self.pool_limit < self.parallel:
                used = tx.run("SELECT COUNT(*) AS n FROM research_provider_slots WHERE resource_key=? AND id LIKE ?",
                              (self.key, self.pool + ":%")).fetchone()["n"]
                if used >= self.pool_limit:
                    return False
            tx.run('INSERT INTO research_provider_slots(id,resource_key,expires_at) VALUES(?,?,?)',(token,self.key,epoch+self.ttl))
            return True

    @contextmanager
    def slot(self, check):
        token=self.pool + ":" + str(uuid4())
        while True:
            check()
            if self.acquire(token):break
            time.sleep(.2)
        stop=Event();lost=Event()
        def renew():
            while not stop.wait(10):
                try:
                    with self.database.transaction(write=True) as tx:
                        updated=tx.run('UPDATE research_provider_slots SET expires_at=? WHERE id=? AND expires_at>?',(time.time()+self.ttl,token,time.time()))
                        if updated.rowcount!=1:lost.set();return
                except Exception:lost.set();return
        thread=Thread(target=renew,daemon=True,name='model-slot-lease');thread.start()
        try:
            check()
            yield lambda: not lost.is_set()
        finally:
            stop.set();thread.join()
            with self.database.transaction(write=True) as tx:tx.run('DELETE FROM research_provider_slots WHERE id=?',(token,))

    def prepare(self) -> float:
        epoch=time.time()
        with self.locked() as (tx,row):
            delay=max(row['next_start'],row['blocked_until'])-epoch
            if row['blocked_until']>epoch+5:
                raise ProviderError('共享模型接口正在冷却，任务已保留等待恢复',retryable=True,usage=(0,0),status_code=429,retry_after=delay)
            if delay>0:return delay
            tx.run('UPDATE research_provider_limits SET next_start=? WHERE resource_key=?',(epoch+self.interval,self.key))
            return 0

    def defer(self, seconds: float) -> None:
        with self.locked() as (tx,row):
            tx.run('UPDATE research_provider_limits SET blocked_until=? WHERE resource_key=?',(max(row['blocked_until'],time.time()+seconds),self.key))
