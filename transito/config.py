"""Choose the model from environment variables. Free options come first.

GEMINI_API_KEY      Gemini's free tier (no card needed)
OLLAMA_MODEL        a model already downloaded in a local Ollama, e.g. qwen3:8b
ANTHROPIC_API_KEY   Claude (paid)
"""
import os
from collections.abc import Mapping

from .answer import MODEL, Assistant
from .free_models import GEMINI_URL, OLLAMA_URL, CompatibleAssistant
from .retrieval import Retriever

GEMINI_MODEL = "gemini-3.5-flash-lite"
FREE_TIER_INTERVAL = 6.5  # seconds between calls: the free tier allows about 10 per minute


def make_assistant(env: Mapping[str, str] = os.environ, retriever: Retriever | None = None,
                   batch: bool = False) -> Assistant | None:
    """Return the assistant for the first option configured, or None for search-only mode."""
    if key := env.get("GEMINI_API_KEY"):
        return CompatibleAssistant(GEMINI_URL, env.get("GEMINI_MODEL", GEMINI_MODEL), key, retriever,
                                   min_interval=FREE_TIER_INTERVAL if batch else 0.0,
                                   waits=(10, 20, 40) if batch else (3,))
    if model := env.get("OLLAMA_MODEL"):
        return CompatibleAssistant(env.get("OLLAMA_URL", OLLAMA_URL), model, "", retriever)
    if key := env.get("ANTHROPIC_API_KEY"):
        import anthropic
        return Assistant(retriever, anthropic.Anthropic(api_key=key), env.get("TRANSITO_MODEL", MODEL))
    return None
