"""Lazy singletons: dense embedder (384-d, L2-normalised) and cross-encoder reranker."""
import numpy as np

from core.config import cfg

_emb = None
_ce = None


def _get_emb():
    global _emb
    if _emb is None:
        from sentence_transformers import SentenceTransformer
        _emb = SentenceTransformer(cfg.embed_model)
        # Default max_seq_length is 256 tokens (~1k chars); raise to the model's 512 positional limit.
        _emb.max_seq_length = cfg.embed_max_seq_len
    return _emb


def _get_ce():
    global _ce
    if _ce is None:
        from sentence_transformers import CrossEncoder
        _ce = CrossEncoder(cfg.rerank_model, max_length=512)
    return _ce


def embed_texts(texts: list[str]) -> np.ndarray:
    v = _get_emb().encode(texts, batch_size=cfg.embed_batch, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)
    return v.astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def rerank(query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    s = _get_ce().predict([(query, p) for p in passages], batch_size=32, show_progress_bar=False)
    return [float(x) for x in s]