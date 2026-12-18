"""Optional visual retrieval: ColSmol-500M page embeddings -> MUVERA FDE -> exact scan -> MaxSim rerank."""
import base64
import logging
from dataclasses import dataclass
from pathlib import Path

import fitz
import numpy as np

from core import db
from core.config import cfg
from phase2.muvera import MuveraEncoder

log = logging.getLogger("visual")
_model = _proc = _enc = None


def _load():
    global _model, _proc, _enc
    if _model is None:
        import torch
        from colpali_engine.models import ColIdefics3, ColIdefics3Processor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dt = torch.bfloat16 if dev == "cuda" else torch.float32
        _model = ColIdefics3.from_pretrained(cfg.colsmol_model, torch_dtype=dt, device_map=dev).eval()
        _proc = ColIdefics3Processor.from_pretrained(cfg.colsmol_model)
        _enc = MuveraEncoder(out_dim=cfg.fde_out_dim)
    return _model, _proc, _enc


@dataclass
class VisualPage:
    page_number: int
    fde: np.ndarray
    pt_path: str


def prepare_visual(pdf_path: Path, doc_id: str) -> list[VisualPage]:
    import torch
    from PIL import Image
    model, proc, enc = _load()
    out_dir = Path(cfg.visual_embed_dir) / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=cfg.visual_dpi)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        batch = proc.process_images([img]).to(model.device)
        with torch.no_grad():
            emb = model(**batch)[0].float().cpu()                       # (~1031, 128)
        p = out_dir / f"p{i:04d}.pt"
        torch.save(emb.half(), p)
        pages.append(VisualPage(i, enc.encode(emb.numpy(), is_query=False), p.as_posix()))
    doc.close()
    return pages


def write_visual(conn, doc_id: str, pages: list[VisualPage]):
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO visual_pages (doc_id, page_number, fde_embedding, patch_pt_path) VALUES (%s,%s,%s,%s)
               ON CONFLICT (doc_id, page_number) DO UPDATE
               SET fde_embedding = EXCLUDED.fde_embedding, patch_pt_path = EXCLUDED.patch_pt_path""",
            [(doc_id, p.page_number, p.fde, p.pt_path) for p in pages])


def delete_pt_files(conn, doc_id: str):
    if not db.table_exists(conn, "visual_pages"):
        return
    for r in conn.execute("SELECT patch_pt_path FROM visual_pages WHERE doc_id=%s", (doc_id,)):
        Path(r["patch_pt_path"]).unlink(missing_ok=True)


def visual_search(visual_query: str, top_k: int | None = None) -> list[dict]:
    """Stage 1: exact FDE scan -> top-100. Stage 2: load .pt on demand, MaxSim rerank. Render top-K at 144 DPI."""
    import torch
    model, proc, enc = _load()
    top_k = top_k or cfg.visual_top_k
    with torch.no_grad():
        q = model(**proc.process_queries([visual_query]).to(model.device))[0].float().cpu()   # (nq, 128)
    qfde = enc.encode(q.numpy(), is_query=True)
    with db.connect() as conn:
        rows = conn.execute(
            """SELECT v.doc_id, v.page_number, v.patch_pt_path, m.file_path
               FROM visual_pages v JOIN manifest m ON m.doc_id = v.doc_id
               ORDER BY v.fde_embedding <#> %s::vector LIMIT %s""", (qfde, cfg.visual_ann_k)).fetchall()
    scored = []
    for r in rows:
        patches = torch.load(r["patch_pt_path"]).float()                 # (n_patches, 128)
        scored.append((float((q @ patches.T).max(dim=1).values.sum()), r))
    scored.sort(key=lambda x: -x[0])
    out = []
    for s, r in scored[:top_k]:
        d = fitz.open(r["file_path"])
        jpeg = d[r["page_number"] - 1].get_pixmap(dpi=cfg.visual_dpi).tobytes("jpeg")
        d.close()
        out.append({"doc_id": r["doc_id"], "page_number": r["page_number"], "maxsim": s,
                    "jpeg_b64": base64.b64encode(jpeg).decode()})
    return out