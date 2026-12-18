"""Optional graph/metadata layer: LLM entity extraction, IDF weights, citation links, retrieval expansion."""
import logging

from psycopg.types.json import Jsonb

from core import db, embedder
from core.config import cfg

log = logging.getLogger("graph")
SYSTEM = ("You extract bibliographic and technical metadata from research-paper excerpts. Return ONLY JSON with keys: "
          "title (str), authors (list[str]), year (int|null), topics (list[str], max 8), methods (list[str], max 8), "
          "metrics (list[str], max 8), keywords (list[str]), cited_titles (list[str], max 10). "
          "Use short canonical noun phrases; lowercase except acronyms.")


def extract_metadata(llm, chunks: list[dict]) -> dict:
    """Priority sections: first chunk, then abstract/introduction/conclusion, within a 6,000-char budget."""
    order = [chunks[0]] + [c for c in chunks[1:] if (c["section_label"] or "").lower() in {"abstract", "introduction", "conclusion"}]
    text, used = [], 0
    for c in order:
        take = c["content"][: max(0, 6000 - used)]
        if not take:
            break
        text.append(take); used += len(take)
    return llm.chat_json(SYSTEM, "\n\n".join(text), stage="graph_extract", max_tokens=700)


def _names(meta, key):
    out, seen = [], set()
    for x in meta.get(key) or []:
        n = str(x).strip().lower()[:80]
        if n and n not in seen:
            seen.add(n); out.append(n)
    return out


def write_metadata(conn, doc_id: str, meta: dict):
    authors = [str(a) for a in (meta.get("authors") or [])][:30]
    year = meta.get("year") if isinstance(meta.get("year"), int) else None
    conn.execute(
        """INSERT INTO paper_metadata (doc_id, title, authors, year, keywords) VALUES (%s,%s,%s,%s,%s)
           ON CONFLICT (doc_id) DO UPDATE SET title=EXCLUDED.title, authors=EXCLUDED.authors,
           year=EXCLUDED.year, keywords=EXCLUDED.keywords""",
        (doc_id, meta.get("title"), authors, year, [str(k) for k in (meta.get("keywords") or [])][:15]))
    patch = {k: v for k, v in {"title": meta.get("title"), "year": year, "authors": authors}.items() if v}
    conn.execute("UPDATE manifest SET metadata = metadata || %s WHERE doc_id = %s", (Jsonb(patch), doc_id))
    for etype, key in (("topic", "topics"), ("method", "methods"), ("metric", "metrics")):
        for name in _names(meta, key):
            eid = conn.execute(
                """INSERT INTO entities (entity_type, name) VALUES (%s,%s)
                   ON CONFLICT (entity_type, name) DO UPDATE SET name = EXCLUDED.name RETURNING entity_id""",
                (etype, name)).fetchone()["entity_id"]
            conn.execute("INSERT INTO doc_entities (doc_id, entity_id) VALUES (%s,%s) ON CONFLICT DO NOTHING", (doc_id, eid))
    for t in _names({"c": [x for x in (meta.get("cited_titles") or [])]}, "c"):
        conn.execute("INSERT INTO doc_citations (citing_doc_id, cited_title) VALUES (%s,%s) ON CONFLICT DO NOTHING", (doc_id, t))


def refresh_idf(conn):
    conn.execute("""UPDATE entities e SET idf_weight =
        ln(((SELECT count(*) FROM manifest) + 1.0) /
           ((SELECT count(*) FROM doc_entities de WHERE de.entity_id = e.entity_id) + 1.0)) + 1.0""")


def resolve_citations(conn):
    conn.execute("""UPDATE doc_citations dc SET cited_doc_id = pm.doc_id FROM paper_metadata pm
        WHERE dc.cited_doc_id IS NULL AND pm.doc_id <> dc.citing_doc_id AND length(coalesce(pm.title,'')) > 12
          AND (lower(pm.title) = dc.cited_title OR position(lower(pm.title) in dc.cited_title) > 0)""")


def finalize(conn):
    refresh_idf(conn)
    resolve_citations(conn)


def cleanup_after_delete(conn):
    if not db.table_exists(conn, "entities"):
        return
    conn.execute("DELETE FROM entities e WHERE NOT EXISTS (SELECT 1 FROM doc_entities d WHERE d.entity_id = e.entity_id)")
    refresh_idf(conn)


_SECTION_PRIORITY = ["abstract", "introduction", "methods", "results"]


def expand(seed_chunks: list[dict], query: str, top_docs: int = 5, per_doc: int = 6) -> list[dict]:
    """Find papers sharing rare Method/Topic entities (IDF-weighted) with the retrieved set; keep chunks with CE >= 0.0."""
    seed_docs = list({c["doc_id"] for c in seed_chunks[:10]})
    if not seed_docs:
        return []
    with db.connect() as conn:
        if not db.table_exists(conn, "entities"):
            return []
        docs = conn.execute(
            """WITH seed_ent AS (
                   SELECT DISTINCT de.entity_id FROM doc_entities de JOIN entities e ON e.entity_id = de.entity_id
                   WHERE de.doc_id = ANY(%s::text[]) AND e.entity_type IN ('method','topic'))
               SELECT de.doc_id, SUM(e.idf_weight) AS score
               FROM doc_entities de JOIN seed_ent s ON s.entity_id = de.entity_id JOIN entities e ON e.entity_id = de.entity_id
               WHERE de.doc_id <> ALL(%s::text[]) GROUP BY de.doc_id ORDER BY score DESC LIMIT %s""",
            (seed_docs, seed_docs, top_docs)).fetchall()
        if not docs:
            return []
        rows = conn.execute(
            """SELECT * FROM (
                   SELECT c.chunk_uid, c.doc_id, c.section_label, c.page_range, c.content, m.metadata AS doc_metadata,
                          row_number() OVER (PARTITION BY c.doc_id
                              ORDER BY array_position(%s::text[], lower(c.section_label)), c.chunk_uid) AS rn
                   FROM chunks c JOIN manifest m ON m.doc_id = c.doc_id WHERE c.doc_id = ANY(%s::text[])) t
               WHERE rn <= %s""", (_SECTION_PRIORITY, [d["doc_id"] for d in docs], per_doc)).fetchall()
    scores = embedder.rerank(query, [r["content"] for r in rows])
    return [dict(r, ce_score=s, provenance="GRAPH") for r, s in zip(rows, scores) if s >= 0.0]