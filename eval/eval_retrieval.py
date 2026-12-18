"""Retrieval ablation: sparse | dense | hybrid | hybrid+rerank | full pipeline."""
import argparse
import csv
import json
import logging
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from eval.common import load_qa, score_ranking  # noqa: E402
from retrieval import hybrid, pipeline  # noqa: E402

CONFIGS = {
    1: ("Sparse (tsvector) only", lambda q: hybrid.search(q, "sparse")),
    2: ("Dense (pgvector) only", lambda q: hybrid.search(q, "dense")),
    3: ("Hybrid (RRF)", lambda q: hybrid.search(q, "hybrid")),
    4: ("Hybrid + cross-encoder", lambda q: hybrid.hybrid_rerank(q, q)),
    5: ("Full pipeline (+rewrite +sufficiency retry)", lambda q: pipeline.run(q).selected),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--configs", default="1,2,3,4,5")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out_dir", default="eval/results")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    items = load_qa(a.dataset, a.limit)
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    table, skipped = [], 0
    for cid in [int(x) for x in a.configs.split(",")]:
        name, fn = CONFIGS[cid]
        agg = {"P@5": [], "R@5": [], "NDCG@5": [], "MRR": []}
        t0 = time.time()
        for it in items:
            sc = score_ranking(fn(it["question"]), it, a.k)
            if sc is None:
                skipped += 1; continue
            for k_, v in sc.items():
                agg[k_].append(v)
        n = len(agg["MRR"])
        table.append({"config": f"{cid}. {name}", "n": n, **{k_: round(sum(v) / max(1, n), 4) for k_, v in agg.items()},
                      "sec_per_query": round((time.time() - t0) / max(1, len(items)), 3)})
        print(table[-1])

    cols = ["config", "n", "P@5", "R@5", "NDCG@5", "MRR", "sec_per_query"]
    md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join(
        "| " + " | ".join(str(r[c]) for c in cols) + " |" for r in table)
    (out / "retrieval_ablation.md").write_text(md, encoding="utf-8")
    (out / "retrieval_ablation.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    with open(out / "retrieval_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(table)
    print("\n" + md)
    if skipped:
        print(f"(skipped {skipped} QA evaluations without ground-truth doc_id/chunk_uid/passage)")


if __name__ == "__main__":
    main()