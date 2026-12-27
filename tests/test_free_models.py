"""Free models, tested offline: a fake session plays the OpenAI-compatible server."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from transito.answer import MAX_SEARCHES, Assistant, ModelError
from transito.config import make_assistant
from transito.free_models import CompatibleAssistant
from transito.retrieval import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def says(text, finish="stop"):
    return 200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def calls(query, **extra):
    call = {"id": "c1", "type": "function", **extra,
            "function": {"name": "buscar_en_la_ley", "arguments": json.dumps({"consulta": query})}}
    return 200, {"choices": [{"message": {"role": "assistant", "tool_calls": [call]}, "finish_reason": "tool_calls"}]}


class FakeSession:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, headers, json, timeout):
        self.sent.append(deepcopy(json))
        status, body = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(status_code=status, json=lambda: body, text=str(body))


def bot(retriever, *replies):
    session = FakeSession(*replies)
    return CompatibleAssistant("http://x/v1", "gemini-3.5-flash-lite", "key", retriever, waits=(0,),
                               session=session), session


def test_agent_searches_cites_and_costs_nothing(retriever):
    signature = {"google": {"thought_signature": "abc"}}
    assistant, session = bot(retriever, calls("teléfonos sistemas móviles conducir", extra_content=signature),
                             says("La multa es de 15 SMLDV [art-131-C.38]."))
    a = assistant.ask("¿Multa por celular?")
    assert (a.status, a.cost_usd) == ("answered", 0)
    assert a.text == "La multa es de 15 SMLDV (art. 131, C.38)."
    assert session.sent[1]["messages"][2]["tool_calls"][0]["extra_content"] == signature


@pytest.mark.parametrize("text,finish", [
    ("La multa es de 15 SMLDV.", "stop"),  # no citation
    ("La multa es de 15 SMLDV [art-131-Z.9].", "stop"),  # invented citation
    ("La multa es de 45 SMLDV [art-131-C.38].", "stop"),  # figure not in the cited article
    ("La multa es de 15 SMLDV [art-131-C.38].", "length"),  # cut short
])
def test_unreliable_answers_are_rejected(retriever, text, finish):
    assistant, _ = bot(retriever, calls("teléfonos sistemas móviles conducir"), says(text, finish))
    assert assistant.ask("¿Multa por celular?").status == "unsupported"


def test_single_strategy_and_not_covered(retriever):
    assistant, session = bot(retriever, says("SIN_RESPUESTA\nNo dice el precio."))
    a = assistant.ask("¿Cuánto vale el SOAT?", "single")
    assert (a.status, a.text) == ("not_covered", "No dice el precio.") and "tools" not in session.sent[0]


def test_a_model_that_never_stops_searching_is_stopped(retriever):
    assistant, session = bot(retriever, calls("licencia"))
    a = assistant.ask("pregunta")
    assert a.status == "unsupported" and len(a.searches) == MAX_SEARCHES
    assert len(session.sent) == MAX_SEARCHES + 2


def test_quota_errors_retry_then_explain(retriever):
    assistant, session = bot(retriever, (429, {}))
    with pytest.raises(ModelError, match="cuota gratuita"):
        assistant.ask("pregunta")
    assert len(session.sent) == 2
    assistant, _ = bot(retriever, (429, {}), says("SIN_RESPUESTA\nNo."))
    assert assistant.ask("pregunta").status == "not_covered"


def test_free_options_win_over_paid_ones(retriever):
    both = make_assistant({"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}, retriever)
    assert isinstance(both, CompatibleAssistant) and both.model == "gemini-3.5-flash-lite"
    assert "localhost" in make_assistant({"OLLAMA_MODEL": "qwen3:8b"}, retriever).url
    assert type(make_assistant({"ANTHROPIC_API_KEY": "a"}, retriever)) is Assistant
    assert make_assistant({}, retriever) is None
