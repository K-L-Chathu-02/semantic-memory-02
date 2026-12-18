# Semantic Memory & Data Retrieval Pipeline (TechRAG-adapted, PostgreSQL + pgvector)

A modular retrieval backend: ingest PDFs, search them with hybrid (meaning + keyword) retrieval,
check whether the evidence is good enough before answering, and measure quality with your own Q&A pairs.

**Phase 1 (default, fully enabled):** hybrid text search with reranking and evidence gating.
**Phase 2 (optional, off by default):** page-image search and a lightweight topic/method graph.

## 1. Set up the database (pgAdmin)
1. Make sure the `pgvector` extension is installed on your PostgreSQL server (>= 0.5.0).
   Easiest: the Docker image `pgvector/pgvector:pg16`.
2. In pgAdmin: right-click **Databases > Create > Database** -> `semantic_memory`.
3. Right-click that database > **Query Tool**, open `sql/01_phase1_schema.sql`, press **F5**.
4. (Optional, Phase 2 only) run `sql/02_phase2_optional_schema.sql` the same way.
5. You can now browse `manifest` and `chunks` under *Schemas > public > Tables* (right-click > View/Edit Data).

## 2. Install
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # set DATABASE_URL, LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
```

## 3. Load papers
```bash
python scripts/preingest_corpus.py --input_dir ./initial_papers/   # batch load + corpus stats
python scripts/add_paper.py --pdf ./new_paper.pdf                  # add later (file or folder), atomic
python scripts/remove_paper.py --list
python scripts/remove_paper.py --doc_id <doc_id>                   # removes the paper and all its chunks
```
Files already in the database (matched by SHA-1) are skipped automatically.

## 4. Ask a question
```bash
python -m retrieval.run_query "How does X affect Y?" --answer
```
You get the cited `[SOURCE n]` evidence package, the sufficiency verdict (STRONG / MODERATE / WEAK),
whether a retry fired, and per-stage latency and token cost.

## 5. Evaluate
Dataset: JSON or JSONL, one object per Q&A pair:
`{"id": 1, "question": "...", "answer": "...", "doc_ids": ["..."], "chunk_uids": [], "passages": [], "route": "content"}`
Provide at least one of `doc_ids`, `chunk_uids` or `passages` for retrieval scoring. `passages` is the most robust
if you re-chunk later.
```bash
python eval/eval_retrieval.py --dataset qa.jsonl     # P@5, R@5, NDCG@5, MRR across 5 configurations
python eval/eval_e2e_qa.py   --dataset qa.jsonl --human_fraction 0.15
```
Outputs land in `eval/results/` (Markdown, CSV, JSON, plus `human_review.csv` for manual spot checks).

## 6. Turning on Phase 2
Run `sql/02_...`, `pip install torch Pillow colpali-engine`, then set any of `ENABLE_GRAPH_METADATA`,
`ENABLE_VISUAL_INDEX` (applies to newly ingested papers), `ENABLE_GRAPH_EXPANSION`, `ENABLE_VISUAL_RETRIEVAL`.
Papers ingested before a flag was enabled are not back-filled; remove and re-add them.