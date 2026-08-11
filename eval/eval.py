"""Retrieval evaluation: hit-rate@k and MRR over a labeled QA set.

Usage: python -m eval.eval
Add cases to eval/qa_set.json as you ingest your own documents — an eval you
can speak to (`hit-rate went from X to Y when I tuned chunk overlap`) is the
part interviewers actually probe.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.pipeline import RagIndex

ROOT = Path(__file__).resolve().parent.parent


def evaluate(index: RagIndex, qa_path: Path, k: int = 4) -> dict:
    cases = json.loads(qa_path.read_text())
    hits, rr = 0, 0.0
    for case in cases:
        results = index.retrieve(case["question"], k=k)
        rank = next(
            (i + 1 for i, r in enumerate(results) if case["expected_source"] == r.source),
            None,
        )
        if rank:
            hits += 1
            rr += 1 / rank
    n = len(cases)
    return {"n": n, f"hit_rate@{k}": round(hits / n, 3), "mrr": round(rr / n, 3)}


if __name__ == "__main__":
    index = RagIndex()
    index.ingest_dir(ROOT / "data" / "sample_docs")
    metrics = evaluate(index, ROOT / "eval" / "qa_set.json")
    print(json.dumps(metrics, indent=2))
