"""User document knowledge base: Chroma vectors + in-process BM25, fused with RRF."""
from __future__ import annotations

import math
import re
import threading
from collections import Counter, defaultdict
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from ..persistence.records import SearchHit
from ..settings import Settings
from .embeddings import local_embedding


class KnowledgeError(Exception):
    pass


def _tokens(text: str) -> list[str]:
    text = text.casefold()
    latin = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = [a + b for a, b in zip(cjk, cjk[1:])]
    return latin + cjk + bigrams


def bm25_rank(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Small-corpus BM25; the knowledge base is per workspace, so an in-memory pass is cheap."""
    query_tokens = _tokens(query)
    if not query_tokens or not documents:
        return []
    tokenized = [_tokens(document) for document in documents]
    lengths = [len(tokens) for tokens in tokenized]
    average = sum(lengths) / len(lengths) if lengths else 0
    document_frequency = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    scores = []
    for index, tokens in enumerate(tokenized):
        frequency = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            tf = frequency.get(token, 0)
            if not tf:
                continue
            df = document_frequency[token]
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            denominator = tf + k1 * (1 - b + b * lengths[index] / average) if average else tf
            score += idf * tf * (k1 + 1) / denominator
        scores.append(score)
    return sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] += 1.0 / (k + rank + 1)
    return [key for key, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]


def chunk_text(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("。"), window.rfind("！"), window.rfind("？"), window.rfind(". "))
            if cut >= max_chars // 2:
                end = start + cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return [chunk for chunk in chunks if chunk]


def _parse(filename: str, content: bytes) -> list[tuple[int | None, str]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(content))
        if len(reader.pages) > 500:
            raise KnowledgeError("PDF 超过 500 页")
        return [(index + 1, page.extract_text() or "") for index, page in enumerate(reader.pages)]
    if suffix == ".docx":
        from docx import Document
        from zipfile import ZipFile
        with ZipFile(BytesIO(content)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 80 * 1024 * 1024:
                raise KnowledgeError("DOCX 解压后容量超过限制")
        document = Document(BytesIO(content))
        return [(None, "\n".join(paragraph.text for paragraph in document.paragraphs))]
    if suffix in {".md", ".markdown", ".txt"}:
        return [(None, content.decode("utf-8-sig", errors="ignore"))]
    raise KnowledgeError("只支持 PDF、DOCX、Markdown 和 TXT 文档")


class KnowledgeBase:
    def __init__(self, settings: Settings):
        if not settings.local_embeddings_enabled:
            raise KnowledgeError("知识库需要启用本地嵌入模型 RESEARCH_LOCAL_EMBEDDINGS_ENABLED=true")
        import chromadb
        self.settings = settings
        self.path = settings.data_path / "chroma"
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            "knowledge_bge512", embedding_function=None, metadata={"hnsw:space": "cosine"},
        )

    def add_document(self, owner_id, filename: str, content: bytes) -> dict:
        sections = _parse(filename, content)
        pieces: list[tuple[int | None, str]] = []
        for page, text in sections:
            pieces.extend((page, chunk) for chunk in chunk_text(text))
        if not pieces:
            raise KnowledgeError("文档没有可提取的文本；扫描版 PDF 请先做 OCR")
        document_id = uuid4().hex
        uploaded_at = datetime.now(UTC).isoformat()
        vectors = []
        for _, chunk in pieces:
            vector = local_embedding(self.settings, chunk)
            if vector is None:
                raise KnowledgeError("无法生成文档向量，请检查本地嵌入配置")
            vectors.append(vector)
        for start in range(0, len(pieces), 64):
            batch = pieces[start:start + 64]
            self.collection.add(
                ids=[f"{document_id}:{start + index}" for index in range(len(batch))],
                documents=[chunk for _, chunk in batch],
                embeddings=vectors[start:start + 64],
                metadatas=[{
                    "owner_id": str(owner_id), "document_id": document_id, "filename": filename,
                    "page": page or 0, "chunk_index": start + index, "uploaded_at": uploaded_at,
                } for index, (page, _) in enumerate(batch)],
            )
        return {"id": document_id, "filename": filename, "chunks": len(pieces),
                "pages": max((page or 0 for page, _ in sections), default=0)}

    def list_documents(self, owner_id) -> list[dict]:
        rows = self.collection.get(where={"owner_id": str(owner_id)}, include=["metadatas"])
        grouped: dict[str, dict] = {}
        for metadata in rows.get("metadatas") or []:
            if not metadata:
                continue
            key = metadata["document_id"]
            entry = grouped.setdefault(key, {
                "id": key, "filename": metadata["filename"], "chunks": 0,
                "pages": 0, "uploaded_at": metadata.get("uploaded_at", ""),
            })
            entry["chunks"] += 1
            entry["pages"] = max(entry["pages"], int(metadata.get("page") or 0))
        return sorted(grouped.values(), key=lambda item: item["uploaded_at"], reverse=True)

    def delete_document(self, owner_id, document_id: str) -> int:
        rows = self.collection.get(where={"$and": [
            {"owner_id": str(owner_id)}, {"document_id": document_id},
        ]}, include=["metadatas"])
        ids = rows.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def stats(self, owner_id) -> dict:
        documents = self.list_documents(owner_id)
        return {"documents": len(documents), "chunks": sum(item["chunks"] for item in documents)}

    def search(self, owner_id, query: str, limit: int = 8) -> list[SearchHit]:
        rows = self.collection.get(where={"owner_id": str(owner_id)}, include=["documents", "metadatas"])
        ids = rows.get("ids") or []
        documents = rows.get("documents") or []
        metadatas = rows.get("metadatas") or []
        if not ids or not query.strip():
            return []
        vector = local_embedding(self.settings, query, query=True)
        if vector is None:
            raise KnowledgeError("无法生成查询向量，请检查本地嵌入配置")
        count = min(max(limit * 3, 1), len(ids))
        result = self.collection.query(
            query_embeddings=[vector], n_results=count,
            where={"owner_id": str(owner_id)}, include=["documents", "metadatas"],
        )
        vector_ids = (result.get("ids") or [[]])[0]
        lexical = [ids[index] for index in bm25_rank(query, documents)]
        fused = rrf_fuse([vector_ids, lexical])[:limit]
        by_id = {key: (documents[index], metadatas[index]) for index, key in enumerate(ids)}
        hits = []
        for key in fused:
            text, metadata = by_id[key]
            hits.append(SearchHit(
                url=f"https://kb.local/{metadata['document_id']}/{metadata['chunk_index']}",
                title=metadata["filename"], text=text,
            ))
        return hits


_instances: dict[tuple[str, str], KnowledgeBase] = {}
_lock = threading.Lock()


def knowledge_for(settings: Settings, database=None):
    if not settings.local_embeddings_enabled:
        raise KnowledgeError("知识库需要启用本地嵌入模型")
    if settings.knowledge_backend == "sql":
        from .documents import DocumentIndex
        if database is None:
            raise KnowledgeError("共享知识库需要数据库连接")
        return DocumentIndex(database)
    key = (str(settings.data_path), settings.local_embeddings_model)
    with _lock:
        if key not in _instances:
            _instances[key] = KnowledgeBase(settings)
        return _instances[key]
