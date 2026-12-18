"""Central configuration (.env driven)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _s(k, d=""): return os.getenv(k, d)
def _i(k, d): return int(os.getenv(k, d))
def _f(k, d): return float(os.getenv(k, d))
def _b(k, d): return os.getenv(k, str(d)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    database_url: str = _s("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/semantic_memory")
    embed_model: str = _s("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    rerank_model: str = _s("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    embed_max_seq_len: int = _i("EMBED_MAX_SEQ_LEN", 512)
    embed_batch: int = _i("EMBED_BATCH", 64)

    chunk_target: int = _i("CHUNK_TARGET_CHARS", 3500)
    chunk_min: int = _i("CHUNK_MIN_CHARS", 300)
    chunk_max: int = _i("CHUNK_MAX_CHARS", 6000)
    chunk_overlap: int = _i("CHUNK_OVERLAP_CHARS", 400)

    llm_provider: str = _s("LLM_PROVIDER", "openai")
    llm_model: str = _s("LLM_MODEL", "gpt-4o-mini")
    llm_api_key: str = _s("LLM_API_KEY")
    llm_base_url: str = _s("LLM_BASE_URL")
    llm_price_in: float = _f("LLM_PRICE_IN_PER_M", 0.15)
    llm_price_out: float = _f("LLM_PRICE_OUT_PER_M", 0.60)
    llm_retries: int = _i("LLM_RETRIES", 3)
    llm_json_mode: bool = _b("LLM_JSON_MODE", True)

    hnsw_ef_search: int = _i("HNSW_EF_SEARCH", 100)
    k_dense: int = _i("K_DENSE", 50)
    k_sparse: int = _i("K_SPARSE", 50)
    rrf_k: int = _i("RRF_K", 60)
    rrf_pool: int = _i("RRF_POOL", 50)
    rerank_pool: int = _i("RERANK_POOL", 40)

    per_doc_chunks: int = _i("PER_DOC_CHUNKS", 6)
    per_doc_sentences: int = _i("PER_DOC_SENTENCES", 5)
    max_docs: int = _i("MAX_DOCS", 5)
    max_sources: int = _i("MAX_SOURCES", 12)
    min_ce_keep: float = _f("MIN_CE_KEEP", -4.0)

    strong_min: float = _f("STRONG_MIN", 80)
    moderate_min: float = _f("MODERATE_MIN", 50)
    drift_min_overlap: float = _f("DRIFT_MIN_OVERLAP", 0.30)
    ce_low: float = _f("CE_LOW", -4.0)      # cross-encoder logit mapped to 0% confidence
    ce_high: float = _f("CE_HIGH", 8.0)     # cross-encoder logit mapped to 100% confidence
    ce_relevant: float = _f("CE_RELEVANT", 0.0)

    enable_llm_reviewer: bool = _b("ENABLE_LLM_REVIEWER", True)
    enable_agentic_retry: bool = _b("ENABLE_AGENTIC_RETRY", True)
    enable_external_search: bool = _b("ENABLE_EXTERNAL_SEARCH", False)
    contact_email: str = _s("CONTACT_EMAIL", "")
    ss_api_key: str = _s("SEMANTIC_SCHOLAR_API_KEY")
    external_attempts_content: int = _i("EXTERNAL_ATTEMPTS_CONTENT", 3)
    external_attempts_biblio: int = _i("EXTERNAL_ATTEMPTS_BIBLIO", 5)

    # Phase 2 flags
    enable_visual_index: bool = _b("ENABLE_VISUAL_INDEX", False)
    enable_graph_metadata: bool = _b("ENABLE_GRAPH_METADATA", False)
    enable_visual_retrieval: bool = _b("ENABLE_VISUAL_RETRIEVAL", False)
    enable_graph_expansion: bool = _b("ENABLE_GRAPH_EXPANSION", False)
    visual_embed_dir: str = _s("VISUAL_EMBED_DIR", "./data/visual_embeddings")
    colsmol_model: str = _s("COLSMOL_MODEL", "vidore/colSmol-500M")
    visual_ann_k: int = _i("VISUAL_ANN_K", 100)
    visual_top_k: int = _i("VISUAL_TOP_K", 5)
    visual_dpi: int = _i("VISUAL_DPI", 144)
    fde_out_dim: int = _i("FDE_OUT_DIM", 4096)


cfg = Config()