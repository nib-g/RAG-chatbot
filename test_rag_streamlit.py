from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import rag_chat
from rag_streamlit import plain


APP = Path(__file__).with_name("rag_streamlit.py")
REQUIREMENTS_ARGS = ("requirements", "gemma4:e2b", 5, 4096, "hybrid")


@pytest.fixture(autouse=True)
def clear_chat_cache(monkeypatch):
    warmups = []
    monkeypatch.setattr(rag_chat, "ollama_post", lambda path, payload: warmups.append((path, payload)) or {})
    st.cache_resource.clear()
    yield warmups
    st.cache_resource.clear()


def markdown(app):
    return [element.value for element in app.markdown]


def test_example_and_free_text_show_sources_progress_and_preserve_session_history(monkeypatch, clear_chat_cache):
    initialized = []
    asked = []

    class FakeChat:
        def __init__(self, *args):
            initialized.append(args)

        def ask(self, question):
            # Fälten ska vara låsta medan frågan körs.
            assert st.session_state["pending"] is not None
            asked.append(question)
            self._retrieve(question)
            self._generate(question, [])
            self._review(question, [], {})
            return {
                "answer": "The response is *two* seconds.",
                "abstained": False,
                "citations": [
                    {
                        "citation_number": 1,
                        "source": "FR_NFR_Dataset2.pdf",
                        "page": 2,
                        "supporting_quote": "Maximum response time\nis 2 seconds.",
                        "text": "Maximum response time is 2 seconds. Context.",
                    },
                    {
                        "citation_number": 2,
                        "source": "FR_NFR_Dataset2.pdf",
                        "page": 3,
                        "supporting_quote": "Another relevant requirement.",
                        "text": "Another relevant requirement. Context.",
                    },
                    {
                        # Överlappande citat ur samma utdrag ska slås ihop till det kortare citatet.
                        "citation_number": 1,
                        "source": "FR_NFR_Dataset2.pdf",
                        "page": 2,
                        "supporting_quote": "Maximum response time is 2 seconds. Context.",
                        "text": "Maximum response time is 2 seconds. Context.",
                    },
                ],
                "retrieved": [{}, {}, {}],
                "total_seconds": 1.5,
                "generation_attempts": [{"citation_alignment": {
                    "declared": [1], "inline": [1, 2], "normalized": [1, 2],
                }}],
            }

        def _retrieve(self, question):
            pass

        def _generate(self, question, sources, revision=None):
            pass

        def _review(self, *args):
            pass

    monkeypatch.setattr(rag_chat, "RagChat", FakeChat)
    app = AppTest.from_file(str(APP)).run(timeout=20)
    assert not app.exception
    # Index och modell förladdas innan första frågan.
    assert initialized == [REQUIREMENTS_ARGS]
    assert [payload["model"] for _, payload in clear_chat_cache] == ["gemma4:e2b"]

    app.button(key="example-requirements-0").click().run(timeout=20)
    assert not app.exception
    assert app.session_state["pending"] is None
    assert asked == [
        "What does the requirement say about the number of concurrent users and maximum response time?"
    ]
    assert initialized == [REQUIREMENTS_ARGS]
    shown = markdown(app)
    assert [element.value for element in app.success] == [plain("The response is *two* seconds.")]
    assert "> " + plain("Maximum response time is 2 seconds.") in shown
    assert "> " + plain("Maximum response time is 2 seconds. Context.") not in shown
    assert plain("Maximum response time is 2 seconds. Context.") in shown
    headings = [value for value in shown if value.startswith("**Excerpt")]
    assert [heading.split(" · ")[0] for heading in headings] == ["**Excerpt 1 of 3", "**Excerpt 2 of 3"]
    assert any("2 sources" in value for value in shown)
    assert [expander.label for expander in app.expander if expander.label == "Show full excerpt"] == [
        "Show full excerpt", "Show full excerpt",
    ]
    captions = [caption.value for caption in app.caption]
    assert any("citation numbering was aligned" in caption for caption in captions)
    assert any(
        "Searching the document:" in caption and "The model is writing an answer:" in caption
        and "Checking the answer against the quotes:" in caption
        for caption in captions
    )

    app.chat_input[0].set_value("Min egen fråga?").run(timeout=20)
    assert not app.exception
    assert asked[-1] == "Min egen fråga?"
    assert len(asked) == 2
    assert len(initialized) == 1
    assert len(app.chat_message) == 4
    assert not app.chat_input[0].disabled

    app.button(key="clear-chat").click().run(timeout=20)
    assert not app.exception
    assert len(app.chat_message) == 0


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("numeric_support_failed", "A number in the answer does not appear in the quotes."),
        ("future_reason", "Unknown reason: future_reason."),
    ],
)
def test_abstention_explains_reason_and_distinguishes_retrieved_sources(monkeypatch, code, reason):
    class FakeChat:
        def __init__(self, *args):
            pass

        def ask(self, question):
            return {
                "answer": "I cannot answer from the retrieved excerpts.",
                "abstained": True,
                "abstention_reason": code,
                "citations": [],
                "retrieved": [{
                    "citation_number": 3,
                    "source": "FR_NFR_Dataset2.pdf",
                    "page": 7,
                    "text": "An excerpt that may not be relevant.",
                }],
                "total_seconds": 1.0,
            }

    monkeypatch.setattr(rag_chat, "RagChat", FakeChat)
    app = AppTest.from_file(str(APP)).run(timeout=20)
    app.chat_input[0].set_value("Vilket värde?").run(timeout=20)
    assert not app.exception
    assert any(reason in warning.value and "No answer" in warning.value for warning in app.warning)
    assert "Retrieved excerpts (no evidence for an answer)" in [expander.label for expander in app.expander]
    assert plain("An excerpt that may not be relevant.") in markdown(app)
    assert any("PDF page 7" in caption.value for caption in app.caption)


@pytest.mark.parametrize("fail_during", ["initialization", "question"])
def test_chat_error_is_visible_remains_in_history_and_unlocks_input(monkeypatch, fail_during):
    class FakeChat:
        def __init__(self, *args):
            if fail_during == "initialization":
                raise RuntimeError("Lokala modellen är inte tillgänglig")

        def ask(self, question):
            raise RuntimeError("Lokala modellen är inte tillgänglig")

    monkeypatch.setattr(rag_chat, "RagChat", FakeChat)
    app = AppTest.from_file(str(APP)).run(timeout=20)
    app.chat_input[0].set_value("En fråga").run(timeout=20)
    assert not app.exception
    assert any("The question could not be answered: Lokala modellen är inte tillgänglig" in error.value
               for error in app.error)
    assert not app.chat_input[0].disabled
    app.run(timeout=20)
    assert any("The question could not be answered" in error.value for error in app.error)


def test_language_control_switches_ui_and_history_to_swedish_and_back(monkeypatch):
    asked = []

    class FakeChat:
        def __init__(self, *args):
            pass

        def ask(self, question):
            asked.append(question)
            return {
                "answer": "I cannot answer.", "abstained": True, "abstention_reason": "model",
                "citations": [], "retrieved": [], "total_seconds": 1.0,
            }

    monkeypatch.setattr(rag_chat, "RagChat", FakeChat)
    app = AppTest.from_file(str(APP)).run(timeout=20)
    assert app.title[0].value == "RAG chatbot"
    app.button(key="example-requirements-0").click().run(timeout=20)
    assert any("No answer" in warning.value for warning in app.warning)

    app.segmented_control(key="language").set_value("sv").run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "RAG-chattbot"
    assert app.button(key="example-requirements-0").label == "Samtidiga användare och svarstid"
    assert app.button(key="clear-chat").label == "Rensa chatt"
    # Historiken ritas om på valt språk; frågan till modellen översätts inte.
    assert any("Inget svar" in warning.value for warning in app.warning)
    assert any("Kravspecifikation (engelska)" in caption.value for caption in app.caption)
    app.button(key="example-requirements-0").click().run(timeout=20)
    assert asked == [
        "What does the requirement say about the number of concurrent users and maximum response time?",
    ] * 2

    app.segmented_control(key="language").set_value("en").run(timeout=20)
    assert app.title[0].value == "RAG chatbot"
    assert len(app.chat_message) == 4


def test_plain_text_escapes_markdown_and_joins_pdf_line_breaks():
    assert plain("A *b* [c](d)\nnext") == "A \\*b\\* \\[c\\]\\(d\\) next"
