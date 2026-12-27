import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app(monkeypatch):
    for name in ("GEMINI_API_KEY", "OLLAMA_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return AppTest.from_file("../app.py", default_timeout=60).run()


def test_app_works_as_a_search_engine_without_a_key(app):
    assert not app.exception
    app.chat_input[0].set_value("velocidad máxima en vías urbanas").run()
    assert not app.exception
    assert any("106" in e.label for e in app.expander)
