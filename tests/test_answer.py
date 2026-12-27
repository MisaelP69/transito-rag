"""The model is replaced by a scripted HTTP server, so these tests are free and offline.
They still exercise the real SDK: request building, parsing and citation types."""
import json

import anthropic
import httpx2
import pytest

from evals.run_answers import grade, summarise
from evals.common import Question, load_questions
from transito.answer import MAX_SEARCHES, Assistant, figures
from transito.retrieval import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def message(content, stop="end_turn"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 100}}


def cited(text, source, quote="x"):
    return {"type": "text", "text": text, "citations": [{
        "type": "search_result_location", "source": source, "title": "t", "cited_text": quote,
        "search_result_index": 0, "start_block_index": 0, "end_block_index": 1}]}


def tool_use(query, n=1):
    return {"type": "tool_use", "id": f"toolu_{n}", "name": "buscar_en_la_ley", "input": {"consulta": query}}


def scripted(retriever, *replies):
    sent, queue = [], list(replies)

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=queue.pop(0) if len(queue) > 1 else queue[0])

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return Assistant(retriever, client), sent


def test_single_sends_citable_evidence_and_maps_citations(retriever):
    bot, sent = scripted(retriever, message([cited("Hasta 50 km/h.", "art-106-1")]))
    a = bot.ask("¿Cuál es la velocidad máxima en vías urbanas?", "single")
    blocks = sent[0]["messages"][0]["content"]
    assert all(b["citations"]["enabled"] for b in blocks if b["type"] == "search_result")
    assert "art-106-1" in [b.get("source") for b in blocks]
    assert (a.status, a.articles) == ("answered", ["106"])
    assert a.cost_usd == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)


def test_agent_can_rephrase_and_never_gets_the_same_chunk_twice(retriever):
    bot, sent = scripted(
        retriever,
        message([tool_use("celular")], "tool_use"),
        message([tool_use("sistemas móviles de comunicación teléfonos conducir", 2)], "tool_use"),
        message([cited("La multa es de 15 SMLDV.", "art-131-C.38")]))
    a = bot.ask("¿Multa por celular?")
    results = [m["content"][0]["content"] for m in sent[-1]["messages"] if m["role"] == "user" and
               isinstance(m["content"], list)]
    ids = [b["source"] for r in results if isinstance(r, list) for b in r]
    assert "art-131-C.38" in ids and len(ids) == len(set(ids))
    assert len(a.searches) == 2 and a.input_tokens == 3000


def test_agent_stops_at_the_search_budget(retriever):
    replies = [message([tool_use(f"licencia {n}", n)], "tool_use") for n in range(MAX_SEARCHES)]
    bot, sent = scripted(retriever, *replies, message([{"type": "text", "text": "SIN_RESPUESTA\nFalta el dato."}]))
    a = bot.ask("pregunta")
    assert sent[-1]["tool_choice"] == {"type": "none"} and len(a.searches) == MAX_SEARCHES
    assert (a.status, a.text) == ("not_covered", "Falta el dato.")


@pytest.mark.parametrize("reply", [
    message([{"type": "text", "text": "Son 15 SMLDV."}]),  # no citation
    message([cited("Son 15", "art-131-C.38")], "max_tokens"),  # cut short
    message([cited("Son 15 SMLDV.", "art-999")]),  # cites something we never sent
])
def test_answers_without_solid_evidence_are_not_shown_as_answers(retriever, reply):
    bot, _ = scripted(retriever, reply)
    assert bot.ask("¿Multa por celular?", "single").status == "unsupported"


def test_warning_about_the_source_reaches_the_answer(retriever):
    bot, _ = scripted(retriever, message([cited("Suspensión de la licencia.", "art-152")]))
    assert "1696" in bot.ask("¿Sanción por alcohol?", "single").warnings[0]


def test_grading_requires_the_exact_infraction(retriever):
    q = Question("c03", "colloquial", "¿Multa sin SOAT?", {"131-D.2"}, r"\b30\b")
    right, _ = scripted(retriever, message([cited("Son 30 SMLDV.", "art-131-D.2")]))
    wrong, _ = scripted(retriever, message([cited("Son 30 SMLDV.", "art-131-D.4")]))
    rows = [grade(q, bot.ask(q.question, "single")) for bot in (right, wrong)]
    assert [r["correct"] for r in rows] == [True, False]
    assert "1/2 = 50%" in summarise(rows)


def test_figures_reads_digits_and_words():
    assert {"75", "20", "5"} <= figures("el setenta y cinco por ciento dentro de los veinte días, 5 cuotas")


def test_first_search_also_uses_the_users_words(retriever):
    """Regression: 'prescripción' alone misses article 159, which says 'prescribirán'."""
    question = "¿En cuánto tiempo prescriben las sanciones por violación de las normas de tránsito?"
    bot, _ = scripted(retriever, message([]))
    query = "prescripcion sanciones transito"
    assert "159" not in [c.article for c in bot.find(query, question, 2)]
    assert "159" in [c.article for c in bot.find(query, question, 1)]


def test_grading_catches_a_discount_read_backwards(retriever):
    q = next(q for q in load_questions() if q.id == "c11")
    replies = ["La rebaja es del 50%. Si paga en 20 días, la rebaja será del setenta y cinco por ciento (75%).",
               "Paga el 50% en cinco días o el 75% en veinte días."]
    results = []
    for text in replies:
        bot, _ = scripted(retriever, message([cited(text, "art-136-4"), cited(" ", "art-136-5")]))
        results.append(grade(q, bot.ask(q.question, "single"))["correct"])
    assert results == [False, True]
