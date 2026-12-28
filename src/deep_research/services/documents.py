"""Shared document jobs. A lease fences late workers and all chunks become visible atomically."""
import hashlib
import json
import logging
import time
from pathlib import Path
from uuid import uuid4

from ..persistence.records import SearchHit
from ..persistence.runs import now
from .embeddings import encode_batch, local_embedding, rerank
from .knowledge import KnowledgeError, _parse, _tokens, bm25_rank, chunk_text, rrf_fuse

FIELDS = "id,filename,status,chunks,pages,uploaded_at,error,attempts"
LOG = logging.getLogger(__name__)


class DocumentIndex:
    def __init__(self, database):
        self.db = database
        self.settings = database.settings

    def add_document(self, owner_id, filename, content):
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".docx", ".md", ".markdown", ".txt"}:
            raise KnowledgeError("文档格式不支持")
        digest = hashlib.sha256(content).hexdigest()
        with self.db.transaction(write=True) as tx:
            tx.run("INSERT INTO knowledge_documents(id,owner_id,filename,digest,uploaded_at,status,content,model) "
                   "VALUES(?,?,?,?,?,'queued',?,?) ON CONFLICT(owner_id,digest) DO NOTHING",
                   (uuid4().hex, str(owner_id), Path(filename).name[:250], digest, now().isoformat(),
                    content, self.settings.local_embeddings_model))
            return dict(tx.run(f"SELECT {FIELDS} FROM knowledge_documents WHERE owner_id=? AND digest=?",
                               (str(owner_id), digest)).fetchone())

    def list_documents(self, owner_id):
        with self.db.transaction() as tx:
            rows = tx.run(f"SELECT {FIELDS} FROM knowledge_documents WHERE owner_id=? ORDER BY uploaded_at DESC",
                          (str(owner_id),)).fetchall()
        return [dict(row) for row in rows]

    def stats(self, owner_id):
        docs = self.list_documents(owner_id)
        return {"documents": len(docs), "chunks": sum(row["chunks"] for row in docs)}

    def delete_document(self, owner_id, document_id):
        with self.db.transaction(write=True) as tx:
            return tx.run("DELETE FROM knowledge_documents WHERE owner_id=? AND id=?",
                          (str(owner_id), document_id)).rowcount

    def retry(self, owner_id, document_id):
        with self.db.transaction(write=True) as tx:
            return tx.run("UPDATE knowledge_documents SET status='queued', attempts=0, error=NULL, available_at=0 "
                          "WHERE owner_id=? AND id=? AND status='failed'", (str(owner_id), document_id)).rowcount

    def process_next(self):
        token = uuid4().hex
        owners = tuple(map(str, self.settings.workspaces))
        with self.db.transaction(write=True) as tx:
            lock = " FOR UPDATE SKIP LOCKED" if tx.postgres else ""
            row = tx.run("SELECT * FROM knowledge_documents WHERE status IN ('queued','processing') "
                         "AND available_at<=? AND model=? AND owner_id IN (" + ",".join("?" for _ in owners) +
                         ") ORDER BY uploaded_at LIMIT 1" + lock,
                         (time.time(), self.settings.local_embeddings_model, *owners)).fetchone()
            if not row:
                return False
            key = row["id"]
            if row["attempts"] >= 3:
                tx.run("UPDATE knowledge_documents SET status='failed',lease=NULL,error='处理超时' WHERE id=?", (key,))
                return True
            tx.run("UPDATE knowledge_documents SET lease=?,status='processing',attempts=attempts+1,"
                   "available_at=? WHERE id=?", (token, time.time()+300, key))
        try:
            sections = _parse(row["filename"], bytes(row["content"]))
            if sum(len(text) for _, text in sections) > 3000000:
                raise KnowledgeError("正文超过 300 万字符")
            pieces = [(page or 0, part) for page, text in sections for part in chunk_text(text)]
            if not pieces or len(pieces) > 5000:
                raise KnowledgeError("无法提取正文或分块超过 5000 段")
            vectors = []
            for start in range(0, len(pieces), 64):
                vectors.extend(encode_batch(self.settings, [p[1] for p in pieces[start:start+64]]))
                with self.db.transaction(write=True) as tx:
                    if not tx.run("UPDATE knowledge_documents SET available_at=? WHERE id=? AND lease=?",
                                  (time.time()+300, key, token)).rowcount:
                        return True
            with self.db.transaction(write=True) as tx:
                if not tx.run("UPDATE knowledge_documents SET status='ready',chunks=?,pages=?,content=NULL,"
                              "lease=NULL,error=NULL WHERE id=? AND lease=?",
                              (len(pieces), max(p[0] for p in pieces), key, token)).rowcount:
                    return True
                field = "embedding" if tx.postgres else "vector_json"
                value = "?::vector" if tx.postgres else "?"
                for index, ((page, body), vector) in enumerate(zip(pieces, vectors, strict=True)):
                    tx.run(f"INSERT INTO knowledge_chunks(id,document_id,chunk_index,page,body,keywords,{field}) "
                           f"VALUES(?,?,?,?,?,?,{value})", (f"{key}:{index}", key, index, page, body,
                                                         " ".join(_tokens(body)), json.dumps(vector)))
        except Exception as error:
            LOG.warning("Document %s ingestion error %s", key, type(error).__name__)
            retry = row["attempts"] < 2 and not isinstance(error, KnowledgeError)
            with self.db.transaction(write=True) as tx:
                tx.run("UPDATE knowledge_documents SET status=?,lease=NULL,error=?,available_at=? WHERE id=? AND lease=?",
                       ("queued" if retry else "failed", str(error) if isinstance(error, KnowledgeError)
                        else "解析或索引失败，请检查文档和模型配置", time.time()+10, key, token))
        return True

    def search(self, owner_id, query, limit=8):
        if not query.strip():
            return []
        vector = local_embedding(self.settings, query, query=True)
        params = (str(owner_id), self.settings.local_embeddings_model)
        select = ("SELECT c.id,c.document_id,c.chunk_index,c.body,c.page,d.filename,c.vector_json "
                  "FROM knowledge_chunks c JOIN knowledge_documents d ON c.document_id=d.id "
                  "WHERE d.owner_id=? AND d.model=? AND d.status='ready' ")
        with self.db.transaction() as tx:
            if tx.postgres:
                semantic = tx.run(select + "ORDER BY c.embedding <=> ?::vector LIMIT 50",
                                  (*params, json.dumps(vector))).fetchall()
                tokens = " | ".join(dict.fromkeys(_tokens(query)[:96]))
                expr = "to_tsvector('simple',c.keywords)"
                lexical = tx.run(select + f"AND {expr} @@ to_tsquery('simple',?) "
                                 f"ORDER BY ts_rank_cd({expr},to_tsquery('simple',?)) DESC LIMIT 50",
                                 (*params, tokens, tokens)).fetchall() if tokens else []
            else:
                rows = tx.run(select, params).fetchall()
                semantic = sorted(rows, key=lambda row: -sum(a*b for a,b in zip(
                    vector, json.loads(row["vector_json"]))))[:50]
                lexical = [rows[i] for i in bm25_rank(query, [r["body"] for r in rows])[:50]]
        pool = {r["id"]: r for r in [*semantic, *lexical]}
        keys = rrf_fuse([[r["id"] for r in group] for group in (semantic, lexical)])
        candidates = [pool[k] for k in keys[:max(24, limit)]]
        if candidates and self.settings.reranker_model:
            candidates = rerank(self.settings.reranker_model, query, candidates)
        return [SearchHit(url="https://kb.local/{}/{}".format(r["document_id"], r["chunk_index"]),
                          title=r["filename"] + (f" · 第{r['page']}页" if r["page"] else ""),
                          text=r["body"]) for r in candidates[:limit]]
