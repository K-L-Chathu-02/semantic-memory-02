"""Reusable ingestion engine: PDF -> structure-aware chunks -> dense + sparse rows (+ optional Phase 2)."""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from psycopg.types.json import Jsonb
from tqdm import tqdm

from core import db, embedder
from core.config import cfg
from core.text_utils import clean_text, normalize_for_tsv, sha1_file, slugify, text_hash

log = logging.getLogger("ingest")

# ---------------------------------------------------------------- section detection
_KNOWN = (r"abstract|introduction|background|related work|literature review|preliminaries|methods?|methodology|"
          r"materials and methods|experimental setup|experiments?|evaluation|results(?: and discussion)?|"
          r"discussion|limitations|conclusions?|conclusion and future work|future work|acknowledg(?:e)?ments?|"
          r"appendix(?:\s+[A-Z0-9])?|supplementary(?: material)?")
HEAD = re.compile(rf"^(?:(?:\d+(?:\.\d+)*|[IVXLC]+)[.)]?\s+)?({_KNOWN})\s*[:.]?$", re.I)
REFS = re.compile(r"^(?:(?:\d+|[IVXLC]+)[.)]?\s+)?(references|bibliography|works cited|literature cited)\s*:?$", re.I)
NUMBERED = re.compile(r"^\d+(?:\.\d+){0,2}\.?\s+[A-Z][A-Za-z0-9 ,:&'\-/()]{2,70}$")
INLINE_ABS = re.compile(r"^abstract\s*[—–:\-]\s*(.+)$", re.I | re.S)
CANON = {"method": "Methods", "methods": "Methods", "methodology": "Methods", "materials and methods": "Methods",
         "results and discussion": "Results", "conclusions": "Conclusion", "conclusion and future work": "Conclusion",
         "acknowledgement": "Acknowledgments", "acknowledgements": "Acknowledgments",
         "acknowledgment": "Acknowledgments", "acknowledgments": "Acknowledgments", "experiment": "Experiments"}


def _canon(raw: str) -> str:
    k = raw.strip().lower()
    return CANON.get(k, k.title())


@dataclass
class ParsedPDF:
    sections: list[tuple[str, list[tuple[int, str]]]]
    page_count: int
    title: str
    year: int | None


def _clean_block(t: str) -> str:
    t = re.sub(r"-\n(?=[a-z])", "", t).replace("\n", " ")
    return clean_text(t)


def _drop_running_headers(raw, page_count):
    if page_count < 4:
        return raw
    pages_by_key = defaultdict(set)
    for p, t in raw:
        if len(t) <= 100:
            pages_by_key[re.sub(r"\d+", "#", t.lower())].add(p)
    bad = {k for k, v in pages_by_key.items() if len(v) >= max(3, 0.4 * page_count)}
    return [(p, t) for p, t in raw if not (len(t) <= 100 and re.sub(r"\d+", "#", t.lower()) in bad)]


def _flush(sections, label, cur):
    if cur:
        sections.append((label, cur))


def parse_pdf(path: Path) -> ParsedPDF:
    doc = fitz.open(path)
    page_count = doc.page_count
    raw: list[tuple[int, str]] = []
    for i, page in enumerate(doc, 1):
        for b in page.get_text("blocks"):          # stream order keeps two-column papers readable
            if b[6] != 0:                          # skip image blocks
                continue
            t = _clean_block(b[4])
            if len(t) < 3 or re.fullmatch(r"[\d\s.\-–—]+", t):
                continue
            raw.append((i, t))
    meta_title = (doc.metadata or {}).get("title") or ""
    doc.close()
    raw = _drop_running_headers(raw, page_count)

    first_text = " ".join(t for p, t in raw if p <= 2)
    years = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-4]\d)\b", first_text)]
    years = [y for y in years if y <= datetime.now().year + 1]
    title = meta_title if len(meta_title) > 8 else next((t for p, t in raw if p == 1 and 15 <= len(t) <= 200), path.stem)

    sections, label, cur, in_refs = [], "Front Matter", [], False
    for page, text in raw:
        if in_refs:                                 # exclude Reference/Bibliography until an appendix starts
            m = HEAD.match(text) if len(text) <= 90 else None
            if m and re.match(r"appendix|supplementary", m.group(1), re.I):
                in_refs, label, cur = False, _canon(m.group(1)), []
            continue
        if len(text) <= 90:
            if REFS.match(text):
                _flush(sections, label, cur); cur = []; in_refs = True
                continue
            m = HEAD.match(text)
            if m:
                _flush(sections, label, cur); label, cur = _canon(m.group(1)), []
                continue
            if NUMBERED.match(text):
                _flush(sections, label, cur)
                label, cur = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", text).strip(), []
                continue
        ma = INLINE_ABS.match(text)
        if ma:
            _flush(sections, label, cur); label, cur = "Abstract", [(page, ma.group(1).strip())]
            continue
        cur.append((page, text))
    _flush(sections, label, cur)
    return ParsedPDF(sections, page_count, title.strip(), max(years) if years else None)


# ---------------------------------------------------------------- chunking
@dataclass
class _P:
    page: int
    text: str
    new: bool = True


def _len(ps): return sum(len(p.text) for p in ps)


def _carry(ps, overlap):
    out, total = [], 0
    for p in reversed(ps):
        if total + len(p.text) > overlap:
            break
        out.insert(0, _P(p.page, p.text, False)); total += len(p.text)
    return out


def chunk_section(paras: list[tuple[int, str]]) -> list[list[_P]]:
    """Whole paragraphs only, strictly inside one section, ~target size with paragraph-level overlap."""
    tgt, mn, mx, ov = cfg.chunk_target, cfg.chunk_min, cfg.chunk_max, cfg.chunk_overlap
    chunks, cur = [], []
    for page, text in paras:
        if any(p.new for p in cur) and _len(cur) + len(text) > mx:
            chunks.append(cur); cur = _carry(cur, ov)
        cur.append(_P(page, text))
        if _len(cur) >= tgt:
            chunks.append(cur); cur = _carry(cur, ov)
    new_only = [p for p in cur if p.new]
    if new_only:
        if _len(new_only) < mn and chunks:
            chunks[-1] = chunks[-1] + new_only                  # fold a tiny tail into the previous chunk
        elif _len(new_only) >= 150:
            chunks.append(cur)
    return chunks


def _render(ps: list[_P]) -> tuple[str, str]:
    pages = [p.page for p in ps]
    lo, hi = min(pages), max(pages)
    return "\n\n".join(p.text for p in ps), (str(lo) if lo == hi else f"{lo}-{hi}")


# ---------------------------------------------------------------- prepare / commit
class IngestError(Exception):
    pass


@dataclass
class PreparedDoc:
    doc_id: str
    file_path: str
    sha1: str
    page_count: int
    metadata: dict
    chunks: list[dict]
    embeddings: np.ndarray
    graph_meta: dict | None = None
    visual_pages: list | None = None


@dataclass
class IngestStats:
    papers_added: int = 0
    chunks_added: int = 0
    skipped_duplicates: int = 0
    failed: list = field(default_factory=list)


def prepare_document(pdf_path, known_hashes: set[str]) -> PreparedDoc | None:
    """CPU/LLM-heavy work happens here, OUTSIDE any DB transaction. Returns None for duplicates."""
    path = Path(pdf_path).resolve()
    sha1 = sha1_file(path)
    if sha1 in known_hashes:
        return None
    parsed = parse_pdf(path)
    doc_id = f"{slugify(path.stem)[:60]}-{sha1[:8]}"

    chunks, seen = [], set()
    for label, paras in parsed.sections:
        for ps in chunk_section(paras):
            content, prange = _render(ps)
            h = text_hash(content)
            if h in seen:
                continue
            seen.add(h)
            chunks.append({"section_label": label, "page_range": prange, "content": content, "text_hash": h})
    if not chunks:
        raise IngestError("no extractable text (scanned PDF? run OCR first)")
    for i, c in enumerate(chunks):
        c["chunk_uid"] = f"{doc_id}::{i:04d}"
        c["tsv_text"] = normalize_for_tsv(c["content"])
    emb = embedder.embed_texts([c["content"] for c in chunks])

    prep = PreparedDoc(doc_id, path.as_posix(), sha1, parsed.page_count,
                       {"title": parsed.title, "year": parsed.year, "filename": path.name}, chunks, emb)

    # ---- optional Phase 2 hooks (non-fatal) ----
    if cfg.enable_graph_metadata:
        try:
            from core.llm_client import get_llm
            from phase2 import graph
            prep.graph_meta = graph.extract_metadata(get_llm(), chunks)
        except Exception as e:  # noqa: BLE001
            log.warning("graph metadata skipped for %s: %s", path.name, e)
    if cfg.enable_visual_index:
        try:
            from phase2 import visual
            prep.visual_pages = visual.prepare_visual(path, doc_id)
        except Exception as e:  # noqa: BLE001
            log.warning("visual indexing skipped for %s: %s", path.name, e)
    return prep


def commit_document(conn, prep: PreparedDoc) -> bool:
    """Call inside a transaction. Returns False if another process already inserted this hash."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO manifest (doc_id, file_path, sha1_hash, page_count, metadata)
               VALUES (%s, %s, %s, %s, %s) ON CONFLICT (sha1_hash) DO NOTHING RETURNING doc_id""",
            (prep.doc_id, prep.file_path, prep.sha1, prep.page_count, Jsonb(prep.metadata)))
        if cur.fetchone() is None:
            return False
        rows = [(c["chunk_uid"], prep.doc_id, c["section_label"], c["page_range"], c["content"],
                 c["text_hash"], prep.embeddings[i], c["tsv_text"]) for i, c in enumerate(prep.chunks)]
        cur.executemany(
            """INSERT INTO chunks (chunk_uid, doc_id, section_label, page_range, content, text_hash,
                                   embedding, content_tsv)
               VALUES (%s, %s, %s, %s, %s, %s, %s, to_tsvector('simple', %s))
               ON CONFLICT (doc_id, text_hash) DO NOTHING""", rows)
    if prep.graph_meta:
        from phase2 import graph
        graph.write_metadata(conn, prep.doc_id, prep.graph_meta)
    if prep.visual_pages:
        from phase2 import visual
        visual.write_visual(conn, prep.doc_id, prep.visual_pages)
    return True


def ingest_files(pdf_paths: list, *, atomic: bool = False) -> IngestStats:
    """atomic=True  -> the whole batch commits in ONE transaction (add_paper.py).
       atomic=False -> one transaction per PDF, so a bad file never loses the batch (preingest_corpus.py)."""
    stats = IngestStats()
    with db.connect() as conn:
        if cfg.enable_graph_metadata or cfg.enable_visual_index:
            for flag, tbl in ((cfg.enable_visual_index, "visual_pages"), (cfg.enable_graph_metadata, "entities")):
                if flag and not db.table_exists(conn, tbl):
                    raise RuntimeError(f"Phase 2 flag enabled but table '{tbl}' is missing. Run sql/02_phase2_optional_schema.sql")
        known = {r["sha1_hash"].strip() for r in conn.execute("SELECT sha1_hash FROM manifest")}
        with (conn.transaction() if atomic else nullcontext()):
            for p in tqdm(pdf_paths, desc="ingest", unit="pdf"):
                try:
                    prep = prepare_document(p, known)
                    if prep is None:
                        stats.skipped_duplicates += 1
                        continue
                    if atomic:
                        ok = commit_document(conn, prep)
                    else:
                        with conn.transaction():
                            ok = commit_document(conn, prep)
                except (IngestError, fitz.FileDataError, RuntimeError) as e:
                    if isinstance(e, RuntimeError) and atomic:
                        raise
                    stats.failed.append((str(p), str(e))); log.error("FAILED %s: %s", p, e)
                    continue
                except Exception as e:  # noqa: BLE001  (non-atomic mode isolates per-file DB errors)
                    if atomic:
                        raise
                    stats.failed.append((str(p), str(e))); log.error("FAILED %s: %s", p, e)
                    continue
                if ok:
                    known.add(prep.sha1)
                    stats.papers_added += 1
                    stats.chunks_added += len(prep.chunks)
                else:
                    stats.skipped_duplicates += 1
            if cfg.enable_graph_metadata and stats.papers_added:
                from phase2 import graph
                graph.finalize(conn)
        stats_db = db.corpus_stats(conn)
    log.info("added=%d chunks=%d skipped_dupes=%d failed=%d | corpus: %d papers, %d chunks",
             stats.papers_added, stats.chunks_added, stats.skipped_duplicates, len(stats.failed),
             stats_db["papers"], stats_db["chunks"])
    return stats