"""Incrementally add one PDF or a folder; only NEW files are processed; one atomic transaction."""
import argparse
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ingest_core import ingest_files  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, help="path to a PDF or a directory of PDFs")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = pathlib.Path(a.pdf)
    pdfs = sorted(p.glob("**/*.pdf")) if p.is_dir() else [p]
    st = ingest_files(pdfs, atomic=True)   # manifest + chunks (+Phase 2) commit together or not at all
    print(f"Added {st.papers_added} paper(s), {st.chunks_added} chunk(s); "
          f"skipped {st.skipped_duplicates} duplicate(s); failed {len(st.failed)}")
    for f, err in st.failed:
        print(f"  FAILED {f}: {err}")


if __name__ == "__main__":
    main()