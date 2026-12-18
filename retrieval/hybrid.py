"""Step 2: dense (pgvector) + sparse (tsvector) search, RRF fusion, cross-encoder rerank."""
import logging
from concurrent.futures import ThreadPoolExecutor

from core import db, embedder
from core.config import cfg
from core.text_utils import build_tsquery

log = logging.getLogger("hybrid")
_COLS = "c.chunk_uid, c.doc_id, c.section_label, c.page_range, c.content, m.metadata AS doc_metadata"


def dense_search(conn, qvec, k: int) -> list[dict]:
    conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(min(1000, max(cfg.hnsw_ef_search, k))),))
    sql = f"""
    WITH top AS (
        SELECT chunk_uid, (embedding <#> %s::vector) * -1 AS score
        FROM chunks ORDER BY embedding <#> %s::vector LIMIT %s)
    SELECT {_COLS}, t.score
    FROM top t JOIN chunks c ON c.chunk_uid = t.chunk_uid JOIN manifest m ON m.doc_id = c.doc_id
    ORDER BY t.score DESC"""
    return conn.execute(sql, (qvec, qvec, k)).fetchall()


def sparse_search(conn, query_text: str, k: int) -> list[dict]:
    tsq = build_tsquery(query_text)
    if not tsq:
        return []
    sql = f"""
    WITH q AS (SELECT to_tsquery('simple', %s) AS q),
    top AS (
        SELECT c.chunk_uid, ts_rank_cd(c.content_tsv, q.q, 32) AS score
        FROM chunks c, q WHERE c.content_tsv @@ q.q ORDER BY score DESC LIMIT %s)
    SELECT {_COLS}, t.score
    FROM top t JOIN chunks c ON c.chunk_uid = t.chunk_uid JOIN manifest m ON m.doc_id = c.doc_id
    ORDER BY t.score DESC"""
    try:
        return conn.execute(sql, (tsq, k)).fetchall()
    except Exception as e:  # noqa: BLE001
        log.warning("sparse search failed: %s", e)
        return []


def rrf_fuse(lists: dict[str, list[dict]], k: int = 60, limit: int = 50) -> list[dict]:
    fused: dict[str, dict] = {}
    for name, rows in lists.items():
        for rank, row in enumerate(rows, 1):
            e = fused.get(row["chunk_uid"])
            if e is None:
                e = {kk: v for kk, v in row.items() if kk != "score"}
                e["rrf_score"] = 0.0
                fused[row["chunk_uid"]] = e
            e["rrf_score"] += 1.0 / (k + rank)
            e[f"{name}_rank"] = rank
            e[f"{name}_score"] = row["score"]
            e.setdefault("provenance", "VECTOR")
    return sorted(fused.values(), key=lambda r: -r["rrf_score"])[:limit]


def _in_conn(fn, *args):
    with db.connect() as conn:
        return fn(conn, *args)


def search(query_text: str, mode: str = "hybrid", k: int | None = None) -> list[dict]:
    """mode: 'sparse' | 'dense' | 'hybrid'. Dense and sparse run concurrently on separate connections."""
    kd, ks = (k or cfg.k_dense), (k or cfg.k_sparse)
    if mode == "sparse":
        return [dict(r, sparse_rank=i + 1, provenance="VECTOR") for i, r in enumerate(_in_conn(sparse_search, query_text, ks))]
    qvec = embedder.embed_query(query_text)
    if mode == "dense":
        return [dict(r, dense_rank=i + 1, provenance="VECTOR") for i, r in enumerate(_in_conn(dense_search, qvec, kd))]
    with ThreadPoolExecutor(max_workers=2) as ex:
        fd = ex.submit(_in_conn, dense_search, qvec, kd)
        fs = ex.submit(_in_conn, sparse_search, query_text, ks)
        dense, sparse = fd.result(), fs.result()
    return rrf_fuse({"dense": dense, "sparse": sparse}, cfg.rrf_k, cfg.rrf_pool)


def rerank(query: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    pool = chunks[:cfg.rerank_pool]
    scores = embedder.rerank(query, [c["content"] for c in pool])
    out = [dict(c, ce_score=s) for c, s in zip(pool, scores)]
    out.sort(key=lambda c: -c["ce_score"])
    return out[:top_n] if top_n else out


def hybrid_rerank(search_query: str, rerank_query: str) -> list[dict]:
    """Retrieve with `search_query` (rewrite), judge relevance against the user's own question."""
    return rerank(rerank_query, search(search_query, "hybrid"))