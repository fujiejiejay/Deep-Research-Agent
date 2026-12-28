"""保存工作区偏好，进行关键词和向量混合召回。"""

import json
import re
from uuid import UUID

from ..domain.memory import UserPreferences
from .database import Database
from .records import ArchivedEvidence


def terms(text: str) -> set[str]:
    # CJK chunks add lexical recall even when the database uses the simple dictionary.
    words = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower())
    return {token for word in words for token in (
        [word[index:index + 2] for index in range(len(word) - 1)]
        if len(word) > 1 and "\u3400" <= word[0] <= "\u9fff" else [word]
    )}


class MemoryRepository:
    def __init__(self, database: Database):
        self.database = database

    def get_preferences(self, owner_id: UUID) -> UserPreferences | None:
        with self.database.transaction() as tx:
            row = tx.run("SELECT payload FROM research_preferences WHERE owner_id=?", (str(owner_id),)).fetchone()
        return UserPreferences.model_validate_json(row["payload"]) if row else None

    def save_preferences(self, preferences: UserPreferences) -> None:
        with self.database.transaction(write=True) as tx:
            tx.run(
                "INSERT INTO research_preferences (owner_id, payload) VALUES (?, ?) "
                "ON CONFLICT (owner_id) DO UPDATE SET payload=excluded.payload",
                (str(preferences.owner_id), preferences.model_dump_json()),
            )

    def archive(self, evidence: ArchivedEvidence, embedding: list[float] | None, *, transaction=None) -> None:
        document = " ".join(sorted(terms(" ".join((evidence.claim, evidence.quote, evidence.snapshot.title)))))
        values = (self._namespace(evidence.memory.owner_id), str(evidence.memory.evidence_id), document, evidence.model_dump_json(),
                  str(evidence.memory.run_id) if evidence.memory.run_id else None,
                  str(evidence.memory.conversation_id) if evidence.memory.conversation_id else None)
        from contextlib import nullcontext
        with (nullcontext(transaction) if transaction else self.database.transaction(write=True)) as tx:
            if evidence.memory.conversation_id:
                # Same root lock order as deletion/forgetting prevents late re-archiving.
                root = tx.run('SELECT deleted_at FROM research_runs WHERE id=? AND owner_id=?' + tx.row_lock,
                              (str(evidence.memory.conversation_id), str(evidence.memory.owner_id))).fetchone()
                blocked = tx.run('SELECT memory_enabled FROM research_conversation_context WHERE conversation_id=? AND owner_id=?',
                                 (str(evidence.memory.conversation_id), str(evidence.memory.owner_id))).fetchone()
                if not root or root['deleted_at'] is not None or (blocked and not blocked['memory_enabled']):
                    return
            if tx.postgres and embedding is not None:
                column = 'embedding_local' if len(embedding) == 512 else 'embedding'
                tx.run(
                    "INSERT INTO research_memory (owner_id, evidence_id, document, payload, run_id, conversation_id, " + column + ") "
                    "VALUES (?, ?, ?, ?, ?, ?, ?::vector) ON CONFLICT (owner_id, evidence_id) DO UPDATE "
                    "SET document=excluded.document, payload=excluded.payload, " + column + "=excluded." + column + ", run_id=excluded.run_id, conversation_id=excluded.conversation_id",
                    (*values, json.dumps(embedding)),
                )
            else:
                tx.run(
                    "INSERT INTO research_memory (owner_id, evidence_id, document, payload, run_id, conversation_id) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (owner_id, evidence_id) DO UPDATE SET document=excluded.document, payload=excluded.payload, run_id=excluded.run_id, conversation_id=excluded.conversation_id",
                    values,
                )

    def search(self, owner_id: UUID, question: str, embedding: list[float] | None, limit: int = 8) -> list[ArchivedEvidence]:
        query = set(sorted(terms(question))[:64])
        if not query:
            return []
        owner = self._namespace(owner_id)
        visible = (" NOT EXISTS (SELECT 1 FROM research_runs r WHERE r.id=m.run_id AND r.owner_id=? AND r.deleted_at IS NOT NULL) "
                   "AND NOT EXISTS (SELECT 1 FROM research_conversation_context c WHERE c.conversation_id=m.conversation_id AND c.owner_id=? AND c.memory_enabled=0) ")
        visibility_params = (str(owner_id), str(owner_id))
        with self.database.transaction() as tx:
            if tx.postgres:
                # Retrieve the two rankings independently, then fuse their ranks.
                lex = tx.run(
                    "SELECT evidence_id, payload FROM research_memory m WHERE owner_id=? AND " + visible + " "
                    "AND to_tsvector('simple', document) @@ to_tsquery('simple', ?) "
                    "ORDER BY ts_rank(to_tsvector('simple', document), to_tsquery('simple', ?)) DESC "
                    "LIMIT ?", (owner, *visibility_params, " | ".join(sorted(query)), " | ".join(sorted(query)), limit * 2),
                ).fetchall()
                column = 'embedding_local' if embedding is not None and len(embedding) == 512 else 'embedding'
                semantic = tx.run(
                    "SELECT evidence_id, payload FROM research_memory m WHERE owner_id=? AND " + visible + " AND " + column + " IS NOT NULL "
                    "ORDER BY " + column + " <=> ?::vector LIMIT ?", (owner, *visibility_params, json.dumps(embedding), limit * 2),
                ).fetchall() if embedding else []
                scores, payloads = {}, {}
                for ranking in (lex, semantic):
                    for index, row in enumerate(ranking, 1):
                        key = row["evidence_id"]
                        scores[key] = scores.get(key, 0.0) + 1 / (60 + index)
                        payloads[key] = row["payload"]
                winners = [payloads[key] for key in sorted(scores, key=scores.get, reverse=True)[:limit]]
            else:
                # Match and rank across the entire owner namespace before applying LIMIT.
                expression = ' + '.join("CASE WHEN (' ' || document || ' ') LIKE ? THEN 1 ELSE 0 END" for _ in query)
                patterns = tuple('% ' + term + ' %' for term in sorted(query))
                rows = tx.run('SELECT payload FROM (SELECT payload, (' + expression + ') AS relevance '
                              'FROM research_memory m WHERE owner_id=? AND ' + visible + ') ranked '
                              'WHERE relevance>0 ORDER BY relevance DESC, payload LIMIT ?',
                              (*patterns, owner, *visibility_params, limit)).fetchall()
                winners = [row['payload'] for row in rows]
        return [ArchivedEvidence.model_validate_json(payload) for payload in winners]

    def _namespace(self, owner_id: UUID) -> str:
        return f"live:{owner_id}"
