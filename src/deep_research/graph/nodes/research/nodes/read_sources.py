"""取得可供引用的正文（单独存表），保存带内容哈希的来源快照。"""

from hashlib import sha256
from urllib.parse import urlsplit
from uuid import UUID

from langgraph.runtime import Runtime

from .....domain.evidence import SourceKind, SourceSnapshot
from .....services.sources import document_identity, normalized_query, source_snapshot_id
from .....persistence.runs import now, replace
from .....services.execution import Execution
from ..state import ResearchState


def read_sources(state: ResearchState, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    attempt_id = UUID(state["attempt_id"])
    record = ctx.read()
    note = record.notebooks[attempt_id]
    bodies, missing = [], []
    for hit in note.hits:
        text = hit.text
        if hit.snapshot_id is not None:
            text = record.texts.get(hit.snapshot_id, '') or hit.text
        if text.strip():
            bodies.append((hit, text))
        else:
            missing.append(hit)
    if missing:
        bodies.extend((page, page.text) for page in ctx.extract(attempt_id, missing))

    snapshots = {}
    for hit, raw in bodies:
        text = raw.strip()
        if not text:
            continue
        digest = sha256(text.encode()).hexdigest()
        # 同 URL 同正文在一次调研中复用同一个快照。
        snapshot_id = source_snapshot_id(ctx.run_id, hit.url, text)
        identity = document_identity(hit.url, hit.title)
        host = urlsplit(hit.url).hostname or ''
        primary = any(host == domain or host.endswith('.' + domain)
                      for domain in ('arxiv.org', 'doi.org', 'openreview.net', 'aclanthology.org', 'pubmed.ncbi.nlm.nih.gov'))
        kind = (SourceKind.USER_PROVIDED if host == 'kb.local'
                else SourceKind.PRIMARY if primary else SourceKind.UNKNOWN)
        snapshots[snapshot_id] = (
            SourceSnapshot(id=snapshot_id, url=hit.url, title=hit.title, retrieved_at=now(),
                           text_ref=f"source:{snapshot_id}", text_sha256=digest, published_on=hit.published_on,
                           doi=identity[4:] if identity.startswith('doi:') else None,
                           arxiv_id=identity[6:] if identity.startswith('arxiv:') else None,
                           document_id=identity, kind=kind),
            text,
        )

    def store(record):
        note = record.notebooks[attempt_id]
        new_pages = 0
        for key, (snapshot, text) in snapshots.items():
            record.snapshots.setdefault(key, snapshot)
            record.texts.setdefault(key, text)
            if key not in note.snapshot_ids:
                note.snapshot_ids.append(key)
                new_pages += 1
        # Keep source accounting independent of repeated checkpoint writes.
        attempt = record.attempts[attempt_id]
        record.attempts[attempt_id] = replace(
            attempt, usage=replace(attempt.usage, pages_read=attempt.usage.pages_read + new_pages)
        )
        if note.queries and snapshots:
            record.search_cache[normalized_query(note.queries[-1])] = list(snapshots)

    ctx.change(store)
    return {}
