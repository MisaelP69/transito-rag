"""Streamlit interface. Without a model it still works as a search engine."""
import json
import os

import streamlit as st

from transito.answer import ModelError
from transito.config import make_assistant
from transito.ingest import DATA, SOURCE_URL
from transito.record import EXAMPLES
from transito.retrieval import Retriever

QUESTIONS_PER_SESSION = 15

st.set_page_config(page_title="Pregúntale al Código de Tránsito", page_icon="🚦")


def settings() -> dict[str, str]:
    try:
        return {**os.environ, **{k: v for k, v in st.secrets.items() if isinstance(v, str)}}
    except FileNotFoundError:
        return dict(os.environ)


@st.cache_resource
def get_retriever() -> Retriever:
    return Retriever()


@st.cache_resource
def get_assistant():
    return make_assistant(settings(), get_retriever())


def show_chunk(chunk, expanded: bool = False) -> None:
    with st.expander(chunk.title, expanded=expanded):
        for p in chunk.paragraphs:
            st.markdown(p)
        if chunk.notes:
            st.caption("Reformas que indica la fuente: " + "; ".join(chunk.notes))


def show_recorded(question: str) -> bool:
    """Show a real answer saved earlier with transito/record.py, if there is one."""
    path = DATA / "recorded.json"
    saved = json.loads(path.read_text(encoding="utf-8")).get(question) if path.exists() else None
    if not saved:
        return False
    st.markdown(saved["text"])
    st.caption(f"Respuesta grabada el {saved['date']} con {saved['model']}. "
               f"Búsquedas: {' → '.join(saved['searches'])}")
    for warning in saved["warnings"]:
        st.warning(warning)
    chunks = {c.id: c for c in get_retriever().chunks}
    for chunk_id in saved["cited"]:
        show_chunk(chunks[chunk_id])
    return True


def show_answer(question: str) -> None:
    with st.spinner("Buscando en la ley…"):
        answer = get_assistant().ask(question)
    if answer.status == "not_covered":
        st.info(f"El Código de Tránsito no responde esto. {answer.text}")
    elif answer.status == "unsupported":
        st.warning("No encontré un artículo que respalde una respuesta. Prueba a preguntarlo de otra forma.")
    else:
        st.markdown(answer.text)
        for warning in answer.warnings:
            st.warning(warning)
        st.subheader("Artículos citados")
        for chunk in {c.chunk.id: c.chunk for c in answer.citations}.values():
            show_chunk(chunk)
    cost = f" · US${answer.cost_usd:.5f}" if answer.cost_usd else ""
    st.caption(f"{answer.model} · Búsquedas: {' → '.join(answer.searches) or 'ninguna'} · {answer.seconds:.1f} s{cost}")


st.title("Pregúntale al Código de Tránsito")
st.write("Respuestas sobre la Ley 769 de 2002 de Colombia, con el artículo que las respalda.")

has_model = get_assistant() is not None
if not has_model:
    st.info("Modo sin modelo: los ejemplos muestran respuestas grabadas, si las hay. Tus preguntas "
            "devuelven los artículos más parecidos.")

example = st.pills("Ejemplos", EXAMPLES, label_visibility="collapsed")
question = st.chat_input("Escribe tu pregunta") or example

if question:
    st.markdown(f"**{question}**")
    st.session_state.count = st.session_state.get("count", 0) + 1
    if not has_model and show_recorded(question):
        pass
    elif not has_model:
        for i, chunk in enumerate(get_retriever().search(question, 5)):
            show_chunk(chunk, expanded=i == 0)
    elif st.session_state.count > QUESTIONS_PER_SESSION:
        st.warning("Llegaste al límite de preguntas de esta sesión.")
    else:
        try:
            show_answer(question)
        except ModelError as error:
            st.error(str(error))

if has_model:
    st.caption("No escribas datos personales: el servicio gratuito puede usar las preguntas para mejorar sus productos.")
st.caption(f"Proyecto académico: no es asesoría legal y puede contener errores. "
           f"Texto tomado del [Gestor Normativo de Función Pública]({SOURCE_URL}).")
