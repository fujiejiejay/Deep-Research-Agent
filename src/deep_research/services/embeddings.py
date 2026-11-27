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
