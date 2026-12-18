"""Step 1: route classification + text (and optional visual) query rewrite."""
from dataclasses import dataclass, field

import json

SYSTEM = """You are a query router for a scientific/technical literature retrieval system.
Return ONLY JSON: {"route": "content|bibliometric|external", "text_query": str, "visual_query": str|null}
- content: technical, methodological, protocol or factual questions answerable from papers.
- bibliometric: asks for papers on a topic, latest publications, authors, publication trends.
- external: company strategy, market data, regulations, news (not answerable from academic papers).
- text_query: semantically equivalent, technically explicit rewrite: expand abbreviations, add technical
  synonyms, literature-style phrasing. Max 40 words. Never drop key terms from the question.
- visual_query: only if need_visual_query is true AND route is content: rewrite as
  "figure or chart showing ..." suited to matching document page imagery; else null."""


@dataclass
class RouteInfo:
    route: str
    text_query: str
    visual_query: str | None = None
    raw: dict = field(default_factory=dict)


def classify_query(llm, query: str, want_visual: bool = False) -> RouteInfo:
    out = llm.chat_json(SYSTEM, json.dumps({"question": query, "need_visual_query": want_visual}),
                        stage="classify", max_tokens=300)
    route = str(out.get("route", "content")).lower()
    if route not in {"content", "bibliometric", "external"}:
        route = "content"
    tq = (out.get("text_query") or query).strip()
    if query.lower() not in tq.lower():        # keep the user's exact wording for lexical matching
        tq = f"{query} {tq}"
    vq = out.get("visual_query") if (want_visual and route == "content") else None
    return RouteInfo(route, tq, vq, out)