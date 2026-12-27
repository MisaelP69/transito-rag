"""Does the right evidence reach the top k? Needs no API key.

Run:  python -m evals.run_retrieval
"""
import argparse

from evals.common import load_questions, rate
from transito.retrieval import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--misses", action="store_true", help="list the questions BM25 misses")
    args = parser.parse_args()
    retriever = Retriever()
    questions = [q for q in load_questions(args.split) if q.evidence]
    missed = []
    print(f"Recall@{args.k} by question type, split={args.split} [95% Wilson interval]\n")
    print("| Search | Direct | Colloquial | MRR |\n| --- | --- | --- | --- |")
    for mode in Retriever.MODES:
        hits, ranks = {"direct": [], "colloquial": []}, []
        for q in questions:
            found = [q.supported_by(c) for c in retriever.search(q.question, args.k, mode)]
            hits[q.type].append(any(found))
            ranks.append(1 / (found.index(True) + 1) if any(found) else 0)
            if args.misses and mode == "bm25" and not any(found):
                missed.append(f"- {q.id}: {q.question}")
        print(f"| {mode} | {rate(hits['direct'])} | {rate(hits['colloquial'])} | {sum(ranks) / len(ranks):.2f} |")
    if missed:
        print("\nMissed by BM25:\n" + "\n".join(missed))


if __name__ == "__main__":
    main()
