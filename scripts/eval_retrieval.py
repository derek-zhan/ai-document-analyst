"""Run the retrieval evaluation and compare search modes on the same questions.

    python -m app.retrieval                          # build the index first
    python -m scripts.eval_retrieval                 # all modes, k = 5
    python -m scripts.eval_retrieval --mode hybrid --k 3 --show-misses

Free: embeddings run locally, no LLM is called. Results are saved to data/eval/results/
so later changes (reranking, query rewriting) can be compared against them.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from app.embeddings import FastEmbedEmbedder
from app.retrieval import MODES, VectorIndex, build_retrievers
from app.retrieval_eval import QuestionResult, evaluate, load_questions, summarize

ROOT = Path(__file__).resolve().parent.parent


def print_misses(mode: str, results: list[QuestionResult]) -> None:
    print(f"\nMisses and partial recalls ({mode}):")
    for r in results:
        if r.answerable and r.recall < 1:
            missing = [g for g in r.evidence if not set(g) & set(r.retrieved)]
            print(f"  {r.id} [{r.category}] {r.question}")
            print(f"      missing groups: {missing}")
            print(f"      got:     {r.retrieved[:3]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=(*MODES, "all"), default="all")
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    embedder = FastEmbedEmbedder()
    retrievers = build_retrievers(VectorIndex.load(ROOT / "data" / "processed", embedder.model_name), embedder)
    questions = load_questions(ROOT / "data" / "eval" / "retrieval_questions.jsonl")
    modes = MODES if args.mode == "all" else (args.mode,)

    all_results = {mode: evaluate(retrievers[mode], questions, args.k) for mode in modes}
    summaries = {mode: summarize(results) for mode, results in all_results.items()}

    print(f"\nRetrieval eval, k={args.k}, {embedder.model_name}")
    print("Each cell: hit@k / recall@k / MRR\n")
    categories = list(next(iter(summaries.values())))
    print(f"{'category':16} {'n':>3}  " + "".join(f"{m:^20}" for m in modes))
    for cat in categories:
        n = summaries[modes[0]][cat]["n"]
        cells = "".join(
            f"{s[cat]['hit']:5.2f} /{s[cat]['recall']:5.2f} /{s[cat]['mrr']:5.2f} " for s in summaries.values()
        )
        print(f"{cat:16} {n:3}  {cells}")

    if args.show_misses:
        for mode, results in all_results.items():
            print_misses(mode, results)

    out_dir = ROOT / "data" / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    for mode, results in all_results.items():
        out = out_dir / f"{mode}_k{args.k}_{stamp}.json"
        out.write_text(json.dumps({"summary": summaries[mode], "results": [r.model_dump() for r in results]}, indent=2))
    print(f"\nSaved {len(all_results)} result files to data/eval/results/")


if __name__ == "__main__":
    main()
