"""Save real answers to the example questions, so a public app can show them without a model.

Run:  python -m transito.record
"""
import json
from datetime import date

from .config import make_assistant
from .ingest import DATA

EXAMPLES = ["¿Cuánto es la multa por usar el celular manejando?", "¿Puedo parquear encima del andén?",
            "¿Qué distancia debo dejar al adelantar a un ciclista?"]


def main() -> None:
    assistant = make_assistant(batch=True)
    if assistant is None:
        raise SystemExit("Configura GEMINI_API_KEY, OLLAMA_MODEL o ANTHROPIC_API_KEY primero.")
    saved = {}
    for question in EXAMPLES:
        a = assistant.ask(question)
        print(f"{a.status}: {question}\n  {a.text}\n")
        if a.status == "answered":
            saved[question] = {"text": a.text, "model": a.model, "date": date.today().isoformat(),
                               "searches": a.searches, "warnings": a.warnings,
                               "cited": list(dict.fromkeys(c.chunk.id for c in a.citations))}
    (DATA / "recorded.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(saved)} respuestas guardadas en data/recorded.json")


if __name__ == "__main__":
    main()
