"""Models reached through an OpenAI-compatible endpoint: Gemini's free tier or a local Ollama.

These endpoints have no citations feature, so the model writes chunk ids in brackets and the code
accepts only ids it really sent in this conversation.
"""
import json
import re
import time

import requests

from .answer import (MAX_SEARCHES, NOT_COVERED, SEARCH_HINT, SEARCH_TOOL, SYSTEM, Answer, Assistant, Citation,
                     ModelError)
from .ingest import Chunk
from .retrieval import Retriever

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OLLAMA_URL = "http://localhost:11434/v1"
CITE_HINT = """

Cada fragmento empieza con su identificador entre corchetes, como [art-106-1]. Al final de cada frase, escribe entre
corchetes el identificador del fragmento que la respalda, copiado tal cual. Una frase sin identificador no es válida."""
BRACKETS = re.compile(r"\s*\[((?:art-[\w.\-]+)(?:\s*[,;]\s*art-[\w.\-]+)*)\]")


def as_text(chunk: Chunk) -> str:
    return f"[{chunk.id}] {chunk.title}\n{chunk.text}"


def label(chunk: Chunk) -> str:
    infraction = chunk.id.removeprefix("art-131-") if chunk.article == "131" else ""
    return f"art. {chunk.article}" + (f", {infraction}" if infraction else "")


class CompatibleAssistant(Assistant):
    def __init__(self, base_url: str, model: str, api_key: str = "", retriever: Retriever | None = None,
                 k: int = 6, min_interval: float = 0.0, waits: tuple = (3,), session: requests.Session | None = None):
        self.retriever = retriever or Retriever()
        self.by_id = {c.id: c for c in self.retriever.chunks}
        self.url, self.model, self.k = f"{base_url.rstrip('/')}/chat/completions", model, k
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.min_interval, self.waits, self.last_call = min_interval, waits, float("-inf")

    def _run(self, question: str, strategy: str, usage: dict, searches: list[str]) -> Answer:
        sent: dict[str, Chunk] = {}

        def search(query: str) -> str:
            searches.append(query)
            new = [c for c in self.find(query, question, len(searches)) if c.id not in sent]
            sent.update({c.id: c for c in new})
            return "\n\n".join(map(as_text, new)) or "Sin resultados nuevos."

        if strategy == "single":
            messages = [{"role": "system", "content": SYSTEM + CITE_HINT},
                        {"role": "user", "content": f"Fragmentos:\n\n{search(question)}\n\nPregunta: {question}"}]
            return self._parse_text(self._post(usage, messages), sent)

        messages = [{"role": "system", "content": SYSTEM + SEARCH_HINT + CITE_HINT},
                    {"role": "user", "content": question}]
        tool = {"type": "function", "function": {"name": SEARCH_TOOL["name"], "description": SEARCH_TOOL["description"],
                                                 "parameters": SEARCH_TOOL["input_schema"]}}
        for _ in range(MAX_SEARCHES + 2):  # a model that ignores the search limit cannot loop forever
            choice = self._post(usage, messages, tools=[tool])
            calls = choice["message"].get("tool_calls") or []
            if not calls:
                return self._parse_text(choice, sent)
            messages.append(choice["message"])  # returned untouched: Gemini signs its tool calls
            for call in calls:
                if len(searches) >= MAX_SEARCHES:
                    result = "Límite de búsquedas alcanzado. Responde con lo que ya tienes."
                else:
                    try:
                        result = search(str(json.loads(call["function"]["arguments"])["consulta"]))
                    except (ValueError, KeyError, TypeError):
                        result = 'Llamada no válida. Envía {"consulta": "..."}.'
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        return Answer("unsupported", "")

    def _parse_text(self, choice: dict, sent: dict[str, Chunk]) -> Answer:
        raw = (choice["message"].get("content") or "").strip()
        if raw.startswith(NOT_COVERED):
            return Answer("not_covered", BRACKETS.sub("", raw.removeprefix(NOT_COVERED)).lstrip(" \n.:"))
        ids = [i for group in BRACKETS.findall(raw) for i in re.split(r"\s*[,;]\s*", group)]
        invented = [i for i in ids if i not in sent]
        citations = [Citation(sent[i], sent[i].text) for i in dict.fromkeys(ids) if i in sent]

        def readable(match: re.Match) -> str:
            known = [sent[i] for i in re.split(r"\s*[,;]\s*", match[1]) if i in sent]
            return f" ({'; '.join(dict.fromkeys(map(label, known)))})" if known else ""

        text = BRACKETS.sub(readable, raw)
        if not citations or invented or choice.get("finish_reason") != "stop":
            return Answer("unsupported", text)
        return Answer("answered", text, citations)

    @staticmethod
    def _sleep(seconds: float, usage: dict) -> None:
        """Wait for the free quota, and keep that time out of the reported latency."""
        if seconds > 0:
            time.sleep(seconds)
            usage["waited"] += seconds

    def _post(self, usage: dict, messages: list[dict], **extra) -> dict:
        for wait in (*self.waits, None):
            self._sleep(self.last_call + self.min_interval - time.monotonic(), usage)
            self.last_call = time.monotonic()
            try:
                response = self.session.post(self.url, headers=self.headers, timeout=180,
                                             json={"model": self.model, "messages": messages, **extra})
            except requests.RequestException as error:
                raise ModelError(f"No se pudo conectar con {self.url}: {type(error).__name__}") from error
            if response.status_code not in (429, 500, 502, 503) or wait is None:
                break
            self._sleep(wait, usage)
        if response.status_code == 429:
            raise ModelError("Se agotó la cuota gratuita. Espera un minuto o, si es la diaria, hasta mañana.")
        if response.status_code != 200:
            raise ModelError(f"El servicio respondió {response.status_code}: {response.text[:300]}")
        data = response.json()
        used = data.get("usage") or {}
        usage["input_tokens"] += used.get("prompt_tokens", 0)
        usage["output_tokens"] += used.get("completion_tokens", 0)
        return data["choices"][0]
