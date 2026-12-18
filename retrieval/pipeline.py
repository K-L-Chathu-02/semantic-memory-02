"""Orchestrator for the 5-step evidence-gated retrieval pipeline."""
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from core.config import cfg
from core.llm_client import get_llm
from retrieval import classify, hybrid, merge, sufficiency


@dataclass
class RetrievalResult:
    query: str
    route: str
    text_query: str
    visual_query: str | None = None
    ranked_chunks: list = field(default_factory=list)   # post-rerank/expansion, before curation
    selected: list = field(default_factory=list)        # curated [SOURCE n] working set
    key_sentences: list = field(default_factory=list)
    external: list = field(default_factory=list)
    visual: list = field(default_factory=list)
    evidence_text: str = ""
    sufficiency: dict | None = None
    verdict: str = "N/A"
    retry: dict = field(default_factory=lambda: {"triggered": False, "accepted": False,
                                                 "drift_rejected": False, "query": None, "overlap": None})
    telemetry: dict = field(default_factory=dict)


@contextmanager
def _t(lat: dict, name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        lat[name] = round(lat.get(name, 0.0) + time.perf_counter() - t0, 4)


def _gather(search_q: str, query: str, route: str, lat: dict) -> list[dict]:
    with _t(lat, "hybrid_retrieval"):
        ranked = hybrid.hybrid_rerank(search_q, query)
    if cfg.enable_graph_expansion and route == "content":                 # Phase 2
        with _t(lat, "graph_expansion"):
            from phase2 import graph
            extra = graph.expand(ranked, query)
            ranked = sorted(ranked + extra, key=lambda c: -c["ce_score"])
    return ranked


def run(query: str, *, llm=None, use_rewrite: bool = True, use_gating: bool = True,
        use_retry: bool | None = None, use_llm_review: bool | None = None) -> RetrievalResult:
    llm = llm or get_llm()
    mark, lat, t_all = llm.mark(), {}, time.perf_counter()
    use_retry = cfg.enable_agentic_retry if use_retry is None else use_retry

    with _t(lat, "classify"):
        if use_rewrite:
            info = classify.classify_query(llm, query, want_visual=cfg.enable_visual_retrieval)
        else:
            info = classify.RouteInfo("content", query)
    rr = RetrievalResult(query, info.route, info.text_query, info.visual_query)

    if info.route == "external":              # current-world questions bypass the academic corpus
        rr.telemetry = {"latency": lat, "llm": llm.usage_since(mark), "total_s": round(time.perf_counter() - t_all, 3)}
        return rr

    ranked = _gather(info.text_query, query, info.route, lat)

    if cfg.enable_visual_retrieval and info.route == "content" and info.visual_query:   # Phase 2
        with _t(lat, "visual_retrieval"):
            try:
                from phase2 import visual
                rr.visual = visual.visual_search(info.visual_query)
            except Exception as e:  # noqa: BLE001
                rr.telemetry["visual_error"] = str(e)

    if info.route == "content" and use_gating:
        with _t(lat, "sufficiency"):
            rep = sufficiency.assess(llm, query, ranked, info.route, use_llm_review)
        if rep.verdict == "WEAK" and use_retry:
            rr.retry["triggered"] = True
            with _t(lat, "agentic_retry"):
                new_q = sufficiency.reformulate(llm, query, ranked)
                rr.retry["query"] = new_q
                ok, ov = sufficiency.drift_ok(query, new_q) if new_q else (False, 0.0)
                rr.retry["overlap"] = ov
                if not ok:
                    rr.retry["drift_rejected"] = True
                else:
                    ranked2 = _gather(new_q, query, info.route, lat)
                    rep2 = sufficiency.assess(llm, query, ranked2, info.route, use_llm_review)
                    if rep2.total > rep.total:                      # accept only if strictly better
                        ranked, rep = ranked2, rep2
                        rr.retry["accepted"] = True
        rr.sufficiency, rr.verdict = rep.as_dict(), rep.verdict

    if cfg.enable_external_search and (info.route == "bibliometric" or rr.verdict in ("MODERATE", "WEAK")):
        with _t(lat, "external_search"):
            from retrieval import external
            rr.external = external.search_external(llm, query, info.route)

    with _t(lat, "merge"):
        rr.ranked_chunks = ranked
        rr.selected, rr.key_sentences = merge.curate(query, ranked)
        rr.evidence_text = merge.format_evidence(rr.selected, rr.key_sentences, rr.external, rr.visual)

    rr.telemetry.update({"latency": lat, "llm": llm.usage_since(mark), "total_s": round(time.perf_counter() - t_all, 3)})
    return rr