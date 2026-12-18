"""PostgreSQL connection helper (psycopg3 + pgvector)."""
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from core.config import cfg


def connect() -> psycopg.Connection:
    """Autocommit connection; use `with conn.transaction():` for atomic blocks."""
    conn = psycopg.connect(cfg.database_url, autocommit=True, row_factory=dict_row)
    register_vector(conn)  # requires CREATE EXTENSION vector to have been run (sql/01)
    return conn


def table_exists(conn, name: str) -> bool:
    return conn.execute("SELECT to_regclass(%s) AS t", (f"public.{name}",)).fetchone()["t"] is not None


def corpus_stats(conn) -> dict:
    r = conn.execute(
        "SELECT (SELECT count(*) FROM manifest) AS papers, (SELECT count(*) FROM chunks) AS chunks"
    ).fetchone()
    return dict(r)