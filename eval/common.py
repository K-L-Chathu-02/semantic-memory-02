"""Dataset loading and ranking metrics."""
import json
import math
from pathlib import Path

from core.text_utils import query_terms


def _list(x):
    return [] if x is None else x if isinstance(x, list) else [x]


def load_qa(path, limit=None):
    text = Path(path).read_text(encoding="utf-8").strip()
    data = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    items = [{"id": d.get("id", i), "question": d.get("question") or d.get("query"),
              "answer": d.get("answer") or d.get("reference_answer") or "",
              "doc_ids": _list(d.get("doc_ids") or d.get("doc_id")),
              "chunk_uids": _list(d.get("chunk_uids") or d.get("chunk_uid")),
              "passages": _list(d.get("passages") or d.get("passage")),
              "route": d.get("route")} for i, d in enumerate(data)]
    return items[:limit] if limit else items


def _gt(item):
    """Use the finest granularity available: chunk_uid > passage > doc_id."""
    if item["chunk_uids"]: return "chunk", item["chunk_uids"]
    if item["passages"]: return "passage", item["passages"]
    if item["doc_ids"]: return "doc", item["doc_ids"]
    return None, []


def _match(level, elems, c) -> set[int]:
    if level == "chunk": return {i for i, u in enumerate(elems) if c["chunk_uid"] == u}
    if level == "doc": return {i for i, d in enumerate(elems) if c["doc_id"] == d}
    ct = set(query_terms(c["content"]))
    out = set()
    for i, p in enumerate(elems):
        pt = set(query_terms(p))
        if pt and len(pt & ct) / len(pt) >= 0.6:
            out.add(i)
    return out


def score_ranking(ranked: list[dict], item: dict, k: int = 5) -> dict | None:
    level, elems = _gt(item)
    if not elems:
        return None
    if level == "doc":                                            # rank documents, not chunks
        seen, docs = set(), []
        for c in ranked:
            if c["doc_id"] not in seen:
                seen.add(c["doc_id"]); docs.append(c)
        ranked = docs
    rel, matched = [], set()
    for c in ranked[:k]:
        m = _match(level, elems, c)
        rel.append(1 if m else 0); matched |= m
    rel += [0] * (k - len(rel))
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(elems), k)))
    mrr = next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
    return {"P@5": sum(rel) / k, "R@5": len(matched) / len(elems), "NDCG@5": dcg / idcg, "MRR": mrr}