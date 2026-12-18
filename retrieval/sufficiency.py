"""Step 4 / Guardrail 1: 100-point evidence rubric, damping, LLM reviewer (downgrade only), retry helpers."""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime

from core.config import cfg
from core.text_utils import query_terms

RANK = {"WEAK": 0, "MODERATE": 1, "STRONG": 2}
INV = {v: k for k, v in RANK.items()}
SPECIFIC = re.compile(
    r"\d+(?:\.\d+)?\s?(?:%|ms|s|hz|khz|mhz|kg|mg|g|ml|mm|cm|km|m|°|db|x)\b|\d+\.\d+|[=<>≤≥±]|"
    r"\b(?:algorithm|protocol|procedure|equation|theorem|accuracy|precision|recall|f1|auc|rmse|error|dataset|"
    r"baseline|threshold|we (?:propose|use|show|find|measure|observe)|results? (?:show|indicate|suggest))\b", re.I)
RECENCY_Q = re.compile(r"\b(recent|latest|current|newest|state[- ]of[- ]the[- ]art|202\d)\b", re.I)
NOISE_SECTIONS = {"front matter", "acknowledgments"}
INTRO_SECTIONS = {"abstract", "introduction", "front matter"}


@dataclass
class Report:
    dims: dict
    damping: float
    total: float
    rule_verdict: str
    verdict: str
    reviewer: dict | None = None

    def as_dict(self):
        return {"dims": self.dims, "damping": round(self.damping, 3), "total": self.total,
                "rule_verdict": self.rule_verdict, "verdict": self.verdict, "reviewer": self.reviewer}


def verdict_for(total: float) -> str:
    return "STRONG" if total >= cfg.strong_min else "MODERATE" if total >= cfg.moderate_min else "WEAK"


def _year(c) -> int | None:
    y = (c.get("doc_metadata") or {}).get("year")
    return int(y) if y else None


def score_evidence(chunks: list[dict], route: str, query: str, top_k: int = 8) -> Report:
    top = chunks[:top_k]
    if not top:
        return Report({k: 0.0 for k in ("retrieval", "specificity", "diversity", "metadata", "intent_fit")}, 0.2, 0.0, "WEAK", "WEAK")
    # 1) Retrieval confidence (40): mean of top-3 cross-encoder logits mapped to [0,1]
    m = sum(c["ce_score"] for c in top[:3]) / min(3, len(top))
    retrieval = 40.0 * min(max((m - cfg.ce_low) / (cfg.ce_high - cfg.ce_low), 0.0), 1.0)
    damping = max(min(retrieval / 25.0, 1.0), 0.2)           # relevance damping (Eq. 1)
    # 2) Answer specificity (25)
    spec = sum(min(1.0, len(SPECIFIC.findall(c["content"])) / 5.0) for c in top) / len(top) * 25.0 * damping
    # 3) Source diversity (15): distinct papers with relevant chunks
    n_docs = len({c["doc_id"] for c in top if c["ce_score"] >= cfg.ce_relevant})
    diversity = 15.0 * min(n_docs / 4.0, 1.0) * damping
    # 4) Metadata completeness (10)
    def meta(c):
        return ((1 if c.get("section_label") else 0) + (1 if c.get("page_range") else 0)
                + (1 if _year(c) else 0)) / 3.0
    metadata = 10.0 * sum(meta(c) for c in top) / len(top) * damping
    # 5) Recency / intent fit (10)
    if route == "bibliometric":
        intent = sum(1 for c in top if (c.get("section_label") or "").lower() in INTRO_SECTIONS) / len(top)
    else:
        intent = sum(1 for c in top if (c.get("section_label") or "").lower() not in NOISE_SECTIONS) / len(top)
    if RECENCY_Q.search(query):
        cutoff = datetime.now().year - 5
        rec = sum(1.0 if (_year(c) and _year(c) >= cutoff) else 0.5 if not _year(c) else 0.0 for c in top) / len(top)
    else:
        rec = 1.0
    fit = 10.0 * (0.5 * intent + 0.5 * rec) * damping
    dims = {"retrieval": round(retrieval, 1), "specificity": round(spec, 1), "diversity": round(diversity, 1),
            "metadata": round(metadata, 1), "intent_fit": round(fit, 1)}
    total = round(sum(dims.values()), 1)
    v = verdict_for(total)
    return Report(dims, damping, total, v, v)


REVIEW_SYS = """You review retrieved evidence for a question. Decide if the snippets actually address it.
Return ONLY JSON: {"verdict": "STRONG|MODERATE|WEAK", "reason": "<one sentence>"}.
STRONG = directly answers; MODERATE = partially/indirectly; WEAK = off-topic or insufficient."""


def assess(llm, query: str, chunks: list[dict], route: str, use_llm: bool | None = None) -> Report:
    rep = score_evidence(chunks, route, query)
    use_llm = cfg.enable_llm_reviewer if use_llm is None else use_llm
    if use_llm and chunks and rep.verdict != "WEAK":
        snippets = "\n".join(f"[{i+1}] ({c['section_label']}) {c['content'][:400]}" for i, c in enumerate(chunks[:5]))
        out = llm.chat_json(REVIEW_SYS, f"QUESTION: {query}\n\nSNIPPETS:\n{snippets}", stage="evidence_review", max_tokens=150)
        v = str(out.get("verdict", "")).upper()
        if v in RANK and RANK[v] < RANK[rep.verdict]:          # may ONLY downgrade
            rep.verdict = v
        rep.reviewer = {"verdict": v or None, "reason": out.get("reason")}
    return rep


REFORM_SYS = """The first retrieval for a question returned weak evidence. Identify which concepts seem missing and write
ONE alternative search query (<= 30 words) that keeps the question's key terms but adds synonyms/related technical
terms. Return ONLY JSON: {"missing_concepts": [..], "query": "..."}"""


def reformulate(llm, query: str, chunks: list[dict]) -> str:
    snippets = "\n".join(f"- {c['content'][:200]}" for c in chunks[:3]) or "(none)"
    out = llm.chat_json(REFORM_SYS, f"QUESTION: {query}\n\nWEAK RESULTS:\n{snippets}", stage="retry_reformulate", max_tokens=200)
    return (out.get("query") or "").strip()


def drift_ok(original: str, reformulated: str) -> tuple[bool, float]:
    """Deterministic drift guard: >= 30% of the original question's terms must survive."""
    o, n = set(query_terms(original)), set(query_terms(reformulated))
    if not o:
        return True, 1.0
    ov = len(o & n) / len(o)
    return ov >= cfg.drift_min_overlap, round(ov, 3)