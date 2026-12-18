"""End-to-end QA + guardrail + telemetry evaluation."""
import argparse
import csv
import json
import logging
import pathlib
import random
import statistics as st
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from core import embedder  # noqa: E402
from core.llm_client import get_llm  # noqa: E402
from eval.common import load_qa  # noqa: E402
from retrieval import answer, pipeline  # noqa: E402

JUDGE_SYS = """Compare a GENERATED answer to a REFERENCE answer for the QUESTION.
Return ONLY JSON: {"score": 1-5, "correct": true|false, "reason": "<one sentence>"}
5 = fully correct and complete; 3 = partially correct; 1 = wrong or irrelevant."""
GROUND_SYS = """List the factual claims in ANSWER and flag those NOT supported by EVIDENCE.
Return ONLY JSON: {"n_claims": int, "unsupported_claims": [strings]}"""


def _p95(xs):
    return round(float(np.percentile(xs, 95)), 3) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_dir", default="eval/results")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--human_fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    llm = get_llm()
    items = load_qa(a.dataset, a.limit)
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows = []
    for it in items:
        q = it["question"]
        mark = llm.mark()
        rr = pipeline.run(q, llm=llm)
        ans = answer.generate(llm, q, rr)
        row = {"id": it["id"], "question": q, "reference": it["answer"], "generated": ans.text,
               "route": rr.route, "route_expected": it["route"], "verdict": rr.verdict,
               "retry": rr.retry, "quality_verdict": ans.quality_verdict, "revised": ans.revised,
               "citation": ans.citation_report, "latency": rr.telemetry.get("latency", {})}
        if it["answer"]:
            e = embedder.embed_texts([ans.text, it["answer"]])
            row["semantic_sim"] = round(float(e[0] @ e[1]), 4)
            j = llm.chat_json(JUDGE_SYS, f"QUESTION: {q}\n\nREFERENCE: {it['answer']}\n\nGENERATED: {ans.text}",
                              stage="eval_judge", max_tokens=150)
            row["judge_score"], row["judge_correct"] = j.get("score"), bool(j.get("correct"))
        if rr.selected:
            g = llm.chat_json(GROUND_SYS, f"EVIDENCE:\n{rr.evidence_text}\n\nANSWER:\n{ans.text}", stage="eval_grounding", max_tokens=400)
            n, u = int(g.get("n_claims") or 0), len(g.get("unsupported_claims") or [])
            row["grounding"] = {"n_claims": n, "unsupported": u, "hallucination_rate": round(u / n, 3) if n else None}
        row["total_s"] = rr.telemetry.get("total_s")
        row["llm_cost"] = llm.usage_since(mark)["cost"]        # includes retrieval + answer + judging calls
        row["llm_tokens"] = {k: llm.usage_since(mark)[k] for k in ("in_tokens", "out_tokens")}
        rows.append(row)
        print(f"[{it['id']}] route={rr.route} verdict={rr.verdict} judge={row.get('judge_score')} cost=${row['llm_cost']:.4f}")

    # ---- aggregate ----
    def mean(xs): xs = [x for x in xs if x is not None]; return round(sum(xs) / len(xs), 4) if xs else None
    stages = sorted({s for r in rows for s in r["latency"]})
    summary = {
        "n": len(rows),
        "answer_correctness": {"mean_semantic_sim": mean([r.get("semantic_sim") for r in rows]),
                               "mean_judge_score": mean([r.get("judge_score") for r in rows]),
                               "judge_correct_rate": mean([1.0 if r.get("judge_correct") else 0.0 for r in rows if "judge_correct" in r])},
        "guardrails": {"mean_citation_validity": mean([r["citation"].get("citation_validity") for r in rows if r["citation"]]),
                       "mean_lexical_support": mean([r["citation"].get("lexical_support_ratio") for r in rows if r["citation"]]),
                       "mean_uncited_sentence_ratio": mean([r["citation"].get("uncited_sentence_ratio") for r in rows if r["citation"]]),
                       "mean_hallucination_rate": mean([r.get("grounding", {}).get("hallucination_rate") for r in rows]),
                       "critic_revision_rate": mean([1.0 if r["revised"] else 0.0 for r in rows]),
                       "issues_found_rate": mean([1.0 if r["quality_verdict"] == "issues_found" else 0.0 for r in rows])},
        "telemetry": {"route_accuracy": mean([1.0 if r["route"] == r["route_expected"] else 0.0 for r in rows if r["route_expected"]]),
                      "verdict_distribution": dict(Counter(r["verdict"] for r in rows)),
                      "retry_trigger_rate": mean([1.0 if r["retry"]["triggered"] else 0.0 for r in rows]),
                      "retry_accept_rate": mean([1.0 if r["retry"]["accepted"] else 0.0 for r in rows if r["retry"]["triggered"]]),
                      "latency_s": {s: {"mean": round(st.mean([r["latency"][s] for r in rows if s in r["latency"]]), 3),
                                        "p95": _p95([r["latency"][s] for r in rows if s in r["latency"]])} for s in stages},
                      "total_latency_mean_s": mean([r["total_s"] for r in rows]),
                      "mean_cost_per_query_usd": mean([r["llm_cost"] for r in rows]),
                      "total_cost_usd": round(sum(r["llm_cost"] for r in rows), 4)},
    }
    (out / "e2e_results.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows), encoding="utf-8")
    (out / "e2e_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # ---- human-validation subset (guards against LLM-judge bias) ----
    random.seed(a.seed)
    sub = random.sample(rows, min(len(rows), max(1, round(len(rows) * a.human_fraction)))) if rows else []
    with open(out / "human_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference", "generated", "llm_judge_score", "human_score_1_to_5",
                    "human_grounded_yes_no", "notes"])
        for r in sub:
            w.writerow([r["id"], r["question"], r["reference"], r["generated"], r.get("judge_score"), "", "", ""])
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote results to {out}/ (human review subset: {len(sub)} rows)")


if __name__ == "__main__":
    main()