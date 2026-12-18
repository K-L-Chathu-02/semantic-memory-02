"""Text normalisation, hashing and query-term helpers."""
import hashlib
import re
import unicodedata
from pathlib import Path

_SYMBOLS = {
    "α": " alpha ", "β": " beta ", "γ": " gamma ", "δ": " delta ", "ε": " epsilon ",
    "θ": " theta ", "λ": " lambda ", "μ": " mu ", "π": " pi ", "ρ": " rho ", "σ": " sigma ",
    "τ": " tau ", "φ": " phi ", "ω": " omega ", "Δ": " delta ", "Σ": " sigma ",
    "±": " plusminus ", "≈": " approx ", "≥": " gte ", "≤": " lte ", "°": " deg ", "→": " to ",
}
# Keeps acronyms, alphanumeric IDs (A1B2, CVE-2024-1234), dotted/slashed/underscored compounds
# (tcp/ip, v1.2.3, snake_case) and trailing +/# (C++, C#).
_TOKEN = re.compile(r"[^\W_]+(?:[-_./][^\W_]+)*(?:\+\+|\+|#)?", re.UNICODE)

STOPWORDS = set("""a an the of in on at to for from by with without and or not is are was were be been being this
that these those it its as into than then so such can could should would may might do does did how what which who
whom why when where about over under between among via per using use used we our their there here also""".split())


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).replace("\u00ad", "")
    return re.sub(r"[ \t]+", " ", t).strip()


def normalize_for_tsv(text: str) -> str:
    """Domain-aware normalisation fed to to_tsvector('simple', ...). No stemming, no stop-word loss."""
    t = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    for k, v in _SYMBOLS.items():
        t = t.replace(k, v)
    return " ".join(m.group(0).lower() for m in _TOKEN.finditer(t))


def query_terms(text: str) -> list[str]:
    seen, out = set(), []
    for m in _TOKEN.finditer(unicodedata.normalize("NFKC", text)):
        w = m.group(0).lower().replace("'", "")
        if w in STOPWORDS or w in seen or (len(w) == 1 and not w.isalpha()):
            continue
        seen.add(w)
        out.append(w)
    return out


def build_tsquery(text: str, max_terms: int = 40) -> str:
    """OR-query of quoted lexemes for to_tsquery('simple', ...)."""
    return " | ".join(f"'{t}'" for t in query_terms(text)[:max_terms])


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text.replace("\n", " ")) if s.strip()]


def text_hash(text: str, n: int | None = None) -> str:
    t = re.sub(r"\s+", " ", text).strip().lower()
    if n:
        t = t[:n]
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def sha1_file(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "doc"