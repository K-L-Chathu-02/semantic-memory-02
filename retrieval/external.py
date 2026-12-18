"""Optional targeted external search (Crossref / OpenAlex / Semantic Scholar) with optimize -> search -> vet loop."""
import json
import logging
import re

import requests

from core.config import cfg

log = logging.getLogger("external")
UA = {"User-Agent": f"semantic-memory/0.1 (mailto:{cfg.contact_email})"}


def _crossref(q, n=5):
    r = requests.get("https://api.crossref.org/works", headers=UA, timeout=15,
                     params={"query": q, "rows": n, "select": "title,abstract,author,issued,DOI", "mailto": cfg.contact_email})
    out = []
    for it in r.json().get("message", {}).get("items", []):
        out.append({"title": (it.get("title") or [""])[0], "abstract": re.sub(r"<[^>]+>", " ", it.get("abstract", "") or ""),
                    "year": ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0],
                    "authors": [f"{a.get('given','')} {a.get('family','')}".strip() for a in it.get("author", [])[:5]],
                    "doi": it.get("DOI"), "source": "crossref"})
    return out


def _openalex(q, n=5):
    r = requests.get("https://api.openalex.org/works", headers=UA, timeout=15,
                     params={"search": q, "per-page": n, "mailto": cfg.contact_email,
                             "select": "title,abstract_inverted_index,authorships,publication_year,doi"})
    out = []
    for it in r.json().get("results", []):
        inv = it.get("abstract_inverted_index") or {}
        words = sorted(((p, w) for w, ps in inv.items() for p in ps))
        out.append({"title": it.get("title") or "", "abstract": " ".join(w for _, w in words),
                    "year": it.get("publication_year"),
                    "authors": [a["author"]["display_name"] for a in it.get("authorships", [])[:5]],
                    "doi": it.get("doi"), "source": "openalex"})
    return out


def _semantic_scholar(q, n=5):
    h = dict(UA); 
    if cfg.ss_api_key:
        h["x-api-key"] = cfg.ss_api_key
    r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search", headers=h, timeout=15,
                     params={"query": q, "limit": n, "fields": "title,abstract,year,authors,externalIds"})
    return [{"title": it.get("title") or "", "abstract": it.get("abstract") or "", "year": it.get("year"),
             "authors": [a["name"] for a in it.get("authors", [])[:5]],
             "doi": (it.get("externalIds") or {}).get("DOI"), "source": "semantic_scholar"}
            for it in r.json().get("data", [])]


def _safe(fn, q):
    try:
        return fn(q)
    except Exception as e:  # noqa: BLE001
        log.warning("%s failed: %s", fn.__name__, e)
        return []


OPT_SYS = "Rewrite the question as a concise academic-database keyword query (<= 12 words). Return ONLY the query text."
VET_SYS = """Select ONLY papers that directly help answer the question. Return ONLY JSON: {"keep": [indices]}"""


def search_external(llm, query: str, route: str = "content") -> list[dict]:
    biblio = route == "bibliometric"
    attempts = cfg.external_attempts_biblio if biblio else cfg.external_attempts_content
    fns = [_openalex] if biblio else [_crossref, _openalex, _semantic_scholar]
    best, q = [], llm.chat(OPT_SYS, query, stage="ext_optimize", max_tokens=40).strip() or query
    for attempt in range(1, attempts + 1):
        seen, pool = set(), []
        for fn in fns:
            for p in _safe(fn, q):
                k = (p["title"] or "").lower()
                if k and k not in seen:
                    seen.add(k); pool.append(p)
        if pool:
            listing = "\n".join(f"[{i}] {p['title']} ({p['year']}): {(p['abstract'] or '')[:300]}" for i, p in enumerate(pool))
            keep = llm.chat_json(VET_SYS, f"QUESTION: {query}\n\n{listing}", stage="ext_vet", max_tokens=100).get("keep", [])
            vetted = [pool[i] for i in keep if isinstance(i, int) and 0 <= i < len(pool)]
            if len(vetted) > len(best):
                best = vetted
            if len(vetted) >= 2:
                break
        q = llm.chat("Previous academic search returned too few relevant papers. Write a broader or differently-worded "
                     "keyword query (<= 12 words). Return ONLY the query.", f"QUESTION: {query}\nPREVIOUS: {q}",
                     stage="ext_reformulate", max_tokens=40).strip() or q
    return best