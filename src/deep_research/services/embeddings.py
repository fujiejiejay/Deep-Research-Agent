"""Optional CPU embeddings from an already downloaded model; no private text leaves the host."""
from functools import lru_cache
from threading import Lock

_load_lock = Lock()


@lru_cache(maxsize=1)
def _model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device='cpu', local_files_only=True)


def local_embedding(settings, text: str, *, query: bool = False) -> list[float] | None:
    if not settings.local_embeddings_enabled:
        return None
    with _load_lock:
        model = _model(settings.local_embeddings_model)
        content = ('为这个句子生成表示以用于检索相关文章：' if query else '') + text[:6000]
        vector = model.encode(content, normalize_embeddings=True, show_progress_bar=False).tolist()
    if len(vector) != 512:
        raise ValueError('历史证据语义检索需要 512 维向量模型')
    return vector


def encode_batch(settings, texts):
    with _load_lock:
        vectors = _model(settings.local_embeddings_model).encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).tolist()
    if len(vectors) != len(texts) or any(len(row) != 512 for row in vectors):
        raise ValueError("Expected one 512-dimensional vector per chunk")
    return vectors


@lru_cache(maxsize=1)
def _reranker(name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device="cpu", local_files_only=True)


def rerank(name, query, candidates):
    with _load_lock:
        scores = _reranker(name).predict([(query, row["body"]) for row in candidates])
    return [row for _, row in sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)]
