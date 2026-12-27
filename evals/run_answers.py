"""End-to-end evaluation. Needs one of the models in transito/config.py; Gemini's free tier is enough.

Run:  python -m evals.run_answers --split dev --strategy agent

Every check is deterministic, so a score can be traced to a row in the CSV:
* cites_right    an in-scope answer cites an accepted article or infraction
* has_fact       it states the key fact and no known misreading (regular expressions per question)
* correct        both of the above
* abstained      an out-of-scope question got no answer
* false_abstain  an in-scope question got no answer
"""
import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

from evals.common import HERE, Question, load_questions, rate
from transito.answer import Answer, ModelError
from transito.config import make_assistant
from transito.retrieval import normalise


def grade(q: Question, a: Answer) -> dict:
    answered = a.status == "answered"
    cites = answered and any(q.supported_by(c.chunk) for c in a.citations)
    fact = answered and bool(q.fact) and bool(re.search(q.fact, normalise(a.text)))
    if q.wrong and re.search(q.wrong, normalise(a.text)):
        fact = False
    return {"id": q.id, "type": q.type, "question": q.question, "status": a.status,
            "cites_right": cites, "has_fact": fact, "correct": cites and fact,
            "cited": " ".join(c.chunk.id for c in a.citations), "searches": " | ".join(a.searches),
            "seconds": round(a.seconds, 2), "cost_usd": a.cost_usd, "answer": a.text}


def summarise(rows: list[dict]) -> str:
    inside = [r for r in rows if r["type"] != "out_of_scope"]
    outside = [r for r in rows if r["type"] == "out_of_scope"]
    lines = ["| Metric | Result [95% Wilson interval] |", "| --- | --- |"]
    for kind in ("direct", "colloquial"):
        lines.append(f"| Correct, {kind} | {rate([r['correct'] for r in inside if r['type'] == kind])} |")
    lines += [
        f"| Cites the right evidence | {rate([r['cites_right'] for r in inside])} |",
        f"| States the key fact | {rate([r['has_fact'] for r in inside])} |",
        f"| Abstains when out of scope | {rate([r['status'] != 'answered' for r in outside])} |",
        f"| Abstains by mistake | {rate([r['status'] != 'answered' for r in inside])} |"]
    seconds = sorted(r["seconds"] for r in rows)
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    lines.append(f"| Median latency, without quota waits | {seconds[len(seconds) // 2]:.1f} s |")
    if costs:
        lines.append(f"| Mean cost per question | US${sum(costs) / len(costs):.5f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--strategy", choices=["single", "agent"], default="agent")
    args = parser.parse_args()
    assistant, rows, questions = make_assistant(batch=True), [], load_questions(args.split)
    if assistant is None:
        parser.error("set GEMINI_API_KEY (free), OLLAMA_MODEL (local) or ANTHROPIC_API_KEY first")
    for q in questions:
        try:
            rows.append(grade(q, assistant.ask(q.question, args.strategy)))
        except ModelError as error:
            print(f"\nStopped at {q.id}: {error}")
            break
        print(f"{q.id} {rows[-1]['status']:<12} correct={rows[-1]['correct']}", flush=True)
    if not rows:
        return
    model = assistant.model.replace("/", "-").replace(":", "-")
    partial = "" if len(rows) == len(questions) else f" INCOMPLETE: {len(rows)} of {len(questions)}."
    summary = (f"{assistant.model}, {args.strategy}, {args.split} split, {len(rows)} questions.{partial}\n\n"
               f"{summarise(rows)}\n")
    out = Path(HERE / "results")
    out.mkdir(exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M}_{model}_{args.strategy}_{args.split}"
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{stem}.md").write_text(summary, encoding="utf-8")
    print(f"\n{summary}\nSaved to evals/results/{stem}.csv")


if __name__ == "__main__":
    main()
