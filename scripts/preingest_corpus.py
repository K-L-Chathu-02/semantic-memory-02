"""Batch pre-ingestion of an initial PDF folder (offline)."""
import argparse
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core import db  # noqa: E402
from ingest_core import ingest_files  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--no_recursive", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = pathlib.Path(a.input_dir)
    pdfs = sorted(root.glob("*.pdf" if a.no_recursive else "**/*.pdf"))
    print(f"Found {len(pdfs)} PDFs in {root}")
    st = ingest_files(pdfs, atomic=False)
    with db.connect() as conn:
        tot = db.corpus_stats(conn)
    print(f"\nPapers added: {st.papers_added} | Chunks added: {st.chunks_added} | "
          f"Skipped duplicates: {st.skipped_duplicates} | Failed: {len(st.failed)}")
    print(f"Corpus totals -> papers: {tot['papers']}, chunks: {tot['chunks']}")
    for f, err in st.failed:
        print(f"  FAILED {f}: {err}")


if __name__ == "__main__":
    main()