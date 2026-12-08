"""Run the retrieval evaluation and print metrics plus every miss.

    python -m app.retrieval                 # build the index first
    python -m scripts.eval_retrieval        # k = 5
    python -m scripts.eval_retrieval --k 3

Free: embeddings run locally, no LLM is called. Results are also saved to
data/eval/results/ so later days (hybrid search, reranking) can be compared against them.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from app.embeddings import FastEmbedEmbedder
from app.retrieval import Retriever, VectorIndex
from app.retrieval_eval import evaluate, load_questions, summarize

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    embedder = FastEmbedEmbedder()
    retriever = Retriever(VectorIndex.load(ROOT / "data" / "processed", embedder.model_name), embedder)
    questions = load_questions(ROOT / "data" / "eval" / "retrieval_questions.jsonl")
    results = evaluate(retriever, questions, args.k)
    summary = summarize(results)

    print(f"\nSemantic retrieval, {embedder.model_name}, k={args.k}\n")
    print(f"{'category':16} {'n':>3} {'hit@k':>7} {'recall@k':>9} {'MRR':>6}")
    for name, m in summary.items():
        print(f"{name:16} {m['n']:3} {m['hit']:7.2f} {m['recall']:9.2f} {m['mrr']:6.2f}")

    print("\nMisses and partial recalls:")
    for r in results:
        if r.relevant and r.recall < 1:
            missing = [c for c in r.relevant if c not in r.retrieved]
            print(f"  {r.id} [{r.category}] {r.question}")
            print(f"      missing: {missing}")
            print(f"      got:     {r.retrieved[:3]}")

    print("\nTop score, answerable vs unanswerable (can the score alone tell 'no answer'?):")
    for label, rs in (("answerable", [r for r in results if r.relevant]), ("unanswerable", [r for r in results if not r.relevant])):
        scores = [r.top_score for r in rs]
        print(f"  {label:13} min {min(scores):.3f}  max {max(scores):.3f}")

    out_dir = ROOT / "data" / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"semantic_k{args.k}_{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"summary": summary, "results": [r.model_dump() for r in results]}, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
