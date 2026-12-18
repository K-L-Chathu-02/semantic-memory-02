"""CLI: python -m retrieval.run_query "your question" [--answer] [--no_rewrite]"""
import argparse
import json
import logging

from core.llm_client import get_llm
from retrieval import answer, pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--answer", action="store_true", help="also run Guardrail 2/3 answer generation")
    ap.add_argument("--no_rewrite", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    rr = pipeline.run(a.query, use_rewrite=not a.no_rewrite)
    if a.json:
        print(json.dumps({k: v for k, v in rr.__dict__.items() if k not in ("ranked_chunks", "visual")}, default=str, indent=2))
    else:
        print(f"route={rr.route} verdict={rr.verdict} retry={rr.retry}")
        if rr.sufficiency:
            print("sufficiency:", rr.sufficiency["total"], rr.sufficiency["dims"])
        print("\n" + rr.evidence_text)
    if a.answer:
        ans = answer.generate(get_llm(), a.query, rr)
        print("\n=== ANSWER ===\n" + ans.text)
        print(f"\nquality={ans.quality_verdict} revised={ans.revised} citations={ans.citation_report}")
    print("\ntelemetry:", json.dumps(rr.telemetry, default=str))


if __name__ == "__main__":
    main()