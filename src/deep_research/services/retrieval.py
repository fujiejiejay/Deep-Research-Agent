"""Run-local coordination of actual provider calls, with independent task cancellation."""
from __future__ import annotations
from concurrent.futures import Future, TimeoutError
from threading import Lock
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urldefrag
from uuid import UUID
from .sources import normalized_query
from ..persistence.records import SearchHit

if TYPE_CHECKING:
    from .execution import Execution

T = TypeVar('T')


class SharedRetrieval:
    def __init__(self) -> None:
        self.lock = Lock()
        self.queries: dict[str, Future[list[SearchHit]]] = {}
        self.bodies: dict[str, Future[SearchHit | None]] = {}

    def clear_failures(self) -> None:
        """An explicitly admitted task retry can retry failures, retaining successful and in-flight work."""
        with self.lock:
            for slots in (self.queries,self.bodies):
                for key,future in list(slots.items()):
                    if future.done() and future.exception() is not None: slots.pop(key,None)

    def slot(self, slots: dict[str, Future[T]], key: str) -> tuple[Future[T], bool]:
        with self.lock:
            owner = key not in slots
            if owner: slots[key] = Future()
            return slots[key], owner

    @staticmethod
    def reused(ctx: Execution, attempt_id: UUID) -> None:
        ctx.admit(attempt_id)
        ctx.change(lambda r: setattr(r, 'retrieval_reuses', r.retrieval_reuses + 1),
                   'reuse', message='已复用本轮已有或同伴取得的检索资料', attempt_id=str(attempt_id))

    @staticmethod
    def wait(ctx: Execution, attempt_id: UUID, future: Future[T]) -> T:
        while True:
            # 等待期间只做只读检查，不写运行记录；真正发请求时才 admit 扣减预算。
            ctx.check_wait(attempt_id)
            try: return future.result(timeout=1)
            except TimeoutError:
                if future.done(): return future.result()  # A provider TimeoutError is an actual failure.

    def search(self, ctx: Execution, attempt_id: UUID, query: str) -> list[SearchHit]:
        key = normalized_query(query)
        if key in ctx.read().empty_search_queries:
            self.reused(ctx, attempt_id); return []
        future, owner = self.slot(self.queries, key)
        if not owner:
            try: hits = self.wait(ctx, attempt_id, future)
            except Exception as error:
                # A stopped/limited producer must not poison a different active task.
                from .execution import StopResearch
                if not isinstance(error, StopResearch): raise
                ctx.admit(attempt_id)
                with self.lock:
                    if self.queries.get(key) is future: self.queries.pop(key)
                return self.search(ctx, attempt_id, query)
            self.reused(ctx, attempt_id)
            return [hit.model_copy(deep=True) for hit in hits]
        try:
            hits = ctx._search_call(attempt_id, ctx.provider.search, query)
            if not hits:
                ctx.change(lambda r: setattr(r, 'empty_search_queries', list(dict.fromkeys([*r.empty_search_queries, key]))))
            with self.lock:
                for hit in hits:
                    url = urldefrag(hit.url)[0]
                    if hit.text.strip() and url not in self.bodies:
                        cached = Future(); cached.set_result(hit.model_copy(deep=True)); self.bodies[url] = cached
            future.set_result(hits)
            return [hit.model_copy(deep=True) for hit in hits]
        except BaseException as error:
            future.set_exception(error); raise

    def extract(self, ctx: Execution, attempt_id: UUID, hits: list[SearchHit]) -> list[SearchHit]:
        ctx.admit(attempt_id)
        current = ctx.read()
        wanted = {urldefrag(hit.url)[0] for hit in hits}
        stored = current.texts
        persisted = {urldefrag(str(source.url))[0]:SearchHit.from_snapshot(source,stored[str(source.id)])
                     for source in current.snapshots.values() if urldefrag(str(source.url))[0] in wanted
                     and stored.get(str(source.id),'').strip()}
        pending, owned, reused = {}, [], False
        for hit in hits:
            url = urldefrag(hit.url)[0]
            if url in pending: continue
            future, owner = self.slot(self.bodies, url)
            if owner and url in persisted:
                future.set_result(persisted[url]); owner = False
            pending[url] = future
            if owner: owned.append(hit)
            else: reused = True
        if owned:
            unmatched=[]
            try:
                configured=getattr(ctx.provider,'extract_batch_size',len(owned))
                size=configured if type(configured) is int and configured>0 else len(owned)
                for start in range(0,len(owned),size):
                    batch=owned[start:start+size]
                    pages=ctx._search_call(attempt_id,ctx.provider.extract,batch)
                    by_url={urldefrag(page.url)[0]:page for page in pages}
                    unexpected=[page for page in pages if urldefrag(page.url)[0] not in pending]
                    missing=[hit for hit in batch if urldefrag(hit.url)[0] not in by_url]
                    if len(missing)==len(unexpected)==1:
                        by_url[urldefrag(missing[0].url)[0]]=unexpected[0];unexpected=[]
                    unmatched.extend(unexpected)
                    for hit in batch:
                        pending[urldefrag(hit.url)[0]].set_result(by_url.get(urldefrag(hit.url)[0]))
            except BaseException as error:
                for hit in owned:
                    future=pending[urldefrag(hit.url)[0]]
                    if not future.done():future.set_exception(error)
                raise
        result = unmatched if owned else []  # Preserve legitimate redirected pages in a batch response.
        originals = {urldefrag(hit.url)[0]: hit for hit in hits}
        for url, future in pending.items():
            try: result.append(self.wait(ctx, attempt_id, future))
            except Exception as error:
                from .execution import StopResearch
                if not isinstance(error, StopResearch): raise
                ctx.admit(attempt_id)
                with self.lock:
                    if self.bodies.get(url) is future: self.bodies.pop(url)
                result.extend(self.extract(ctx, attempt_id, [originals[url]]))
        if reused: self.reused(ctx, attempt_id)
        return [page.model_copy(deep=True) for page in result if page is not None]
