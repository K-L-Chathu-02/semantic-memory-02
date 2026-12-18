"""Delete a document; FK cascades remove chunks and Phase 2 rows."""
import argparse
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core import db  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc_id")
    ap.add_argument("--list", action="store_true", help="list doc_ids and exit")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    with db.connect() as conn:
        if a.list or not a.doc_id:
            for r in conn.execute("SELECT doc_id, page_count, metadata->>'title' AS title FROM manifest ORDER BY doc_id"):
                print(f"{r['doc_id']}\t{r['page_count']}p\t{r['title']}")
            return
        n_chunks = conn.execute("SELECT count(*) AS n FROM chunks WHERE doc_id=%s", (a.doc_id,)).fetchone()["n"]
        with conn.transaction():
            from phase2 import visual, graph
            visual.delete_pt_files(conn, a.doc_id)       # no-op if Phase 2 tables are absent
            row = conn.execute("DELETE FROM manifest WHERE doc_id=%s RETURNING doc_id", (a.doc_id,)).fetchone()
            if row:
                graph.cleanup_after_delete(conn)         # orphan entities + IDF refresh (no-op without Phase 2)
        if row:
            print(f"Removed {a.doc_id} (cascaded {n_chunks} chunks and any Phase 2 rows).")
        else:
            print(f"doc_id not found: {a.doc_id}")


if __name__ == "__main__":
    main()