"""Step 5: evidence merge + working-set curation into a [SOURCE n] package."""
import re

from core.config import cfg
from core.text_utils import query_terms, split_sentences, text_hash


def curate(query: str, chunks: list[dict], per_doc: int | None = None, sent_per_doc: int | None = None,
           max_docs: int | None = None, max_sources: int | None = None) -> tuple[list[dict], list[dict]]:
    per_doc, sent_per_doc = per_doc or cfg.per_doc_chunks, sent_per_doc or cfg.per_doc_sentences
    max_docs, max_sources = max_docs or cfg.max_docs, max_sources or cfg.max_sources
    pool = [c for c in chunks if c["ce_score"] >= cfg.min_ce_keep]

    best: dict[str, float] = {}
    for c in pool:                                                   # rank PDFs by best chunk score
        best[c["doc_id"]] = max(best.get(c["doc_id"], -1e9), c["ce_score"])
    docs = sorted(best, key=best.get, reverse=True)[:max_docs]

    seen_chunks, picked = set(), []
    for d in docs:
        n = 0
        for c in sorted((c for c in pool if c["doc_id"] == d), key=lambda c: -c["ce_score"]):
            h = text_hash(c["content"], 1800)                        # 1,800-char dedup
            if h in seen_chunks:
                continue
            seen_chunks.add(h); picked.append(c); n += 1
            if n >= per_doc:
                break
    picked = sorted(picked, key=lambda c: -c["ce_score"])[:max_sources]
    rank = {d: i for i, d in enumerate(docs)}
    picked.sort(key=lambda c: (rank[c["doc_id"]], -c["ce_score"]))
    sources = [dict(c, source_n=i + 1) for i, c in enumerate(picked)]

    terms, seen_sents, key_sents = set(query_terms(query)), set(), []
    for d in docs:
        cands = []
        for s in (s for s in sources if s["doc_id"] == d):
            for sent in split_sentences(s["content"]):
                if not 40 <= len(sent) <= 500:
                    continue
                st = set(query_terms(sent))
                score = len(terms & st) / max(1, len(terms)) + (0.1 if re.search(r"\d", sent) else 0.0)
                cands.append((score, sent, s["source_n"], d))
        n = 0
        for score, sent, sn, dd in sorted(cands, key=lambda x: -x[0]):
            h = text_hash(sent, 400)                                 # 400-char dedup
            if score <= 0 or h in seen_sents:
                continue
            seen_sents.add(h); key_sents.append({"doc_id": dd, "source_n": sn, "sentence": sent, "score": round(score, 3)}); n += 1
            if n >= sent_per_doc:
                break
    return sources, key_sents


def format_evidence(sources, key_sents, external=None, visual=None) -> str:
    parts = []
    for s in sources:
        parts.append(f"[SOURCE {s['source_n']}] doc_id={s['doc_id']} | section={s['section_label']} | "
                     f"pages={s['page_range']} | via={s.get('provenance','VECTOR')} | rerank={s['ce_score']:.2f}\n{s['content']}")
    if key_sents:
        parts.append("KEY SENTENCES:\n" + "\n".join(f"- (SOURCE {k['source_n']}) {k['sentence']}" for k in key_sents))
    for i, e in enumerate(external or [], 1):
        parts.append(f"[EXTERNAL {i}] {e['title']} ({e.get('year')}) {', '.join(e.get('authors', []))}\n{(e.get('abstract') or '')[:900]}")
    for i, v in enumerate(visual or [], 1):
        parts.append(f"[VISUAL {i}] doc_id={v['doc_id']} page={v['page_number']} maxsim={v['maxsim']:.2f}")
    return "\n\n".join(parts)