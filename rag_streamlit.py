"""Streamlit chat UI for the local RAG demo.

The app lets the user pick one of the indexed documents (``DOCUMENTS``), ask a
question by typing or by clicking an example question, and shows the answer
produced by ``rag_chat.RagChat`` together with its supporting citations, or an
explanation when the pipeline abstains. Each question is answered
independently; earlier questions are only kept for display in the chat history.

Session state keys used by the app:
    messages: List of chat history entries rendered by ``show_message``.
    pending: ``{"question": ..., "dataset": ...}`` for a question that is
        waiting to be answered on the next rerun, or ``None``.
    dataset: Key of the selected document. The sidebar radio widget has one
        key per language (``dataset-en``, ``dataset-sv``) and copies its value
        here, so the choice survives a language switch.
    language: UI language key (``"en"`` default or ``"sv"``) selected in the
        sidebar language control. All UI texts come from ``TEXTS``,
        ``STEP_LABELS``, ``ABSTENTION_REASONS`` and ``DOCUMENTS`` via ``t()``
        or ``language()``; the chat history is stored as data and is redrawn
        in the selected language. Questions sent to the model are not
        translated.

Run with ``streamlit run rag_streamlit.py``.
"""

import logging
import re
import time
from threading import Lock

import streamlit as st

import rag_chat
from rag_chat import RagChat


# Ollama model used for answering and how long Ollama keeps it loaded after the warm-up request.
MODEL = "gemma4:e2b"
KEEP_ALIVE = "30m"

# UI languages as (session_state value, label in the language selector). English is the default.
LANGUAGES = {"en": "English", "sv": "Svenska"}
DEFAULT_LANGUAGE = "en"

# Example questions for the requirements document as ({language: button label}, question sent to the model).
# The question text itself stays in English because the document is in English.
REQUIREMENT_QUESTIONS = (
    (
        {"en": "Concurrent users and response time", "sv": "Samtidiga användare och svarstid"},
        "What does the requirement say about the number of concurrent users and maximum response time?",
    ),
    (
        {"en": "Web API: accuracy calculation", "sv": "Web API: beräkning av noggrannhet"},
        "How is the Web API's overall accuracy calculated in the stated requirement?",
    ),
    (
        {"en": "TU/e: source of personal information", "sv": "TU/e: källa för personinformation"},
        "What is the stated source restriction for information about a person in the TU/e Encyclopedia requirement?",
    ),
    (
        {"en": "Storage limit and capacity", "sv": "Lagringsgräns och kapacitet"},
        "Give one stated application storage-space limit and one separate stated system data-storage capacity, without assuming the requirements describe the same system.",
    ),
    (
        {"en": "Kubernetes version: provisionally unanswerable", "sv": "Kubernetes-version: preliminärt obesvarbar"},
        "What Kubernetes version does the PDF require for deployment?",
    ),
    (
        {"en": "TLS version: provisionally unanswerable", "sv": "TLS-version: preliminärt obesvarbar"},
        "In the requirement that the connection between the Web API and programs uses HTTPS, what minimum TLS version is specified?",
    ),
)

# Selectable documents keyed by dataset name (as accepted by RagChat). "label", "placeholder" and
# "about" map each language in LANGUAGES to the sidebar label, chat input placeholder and description.
DOCUMENTS = {
    "requirements": {
        "label": {"en": "Requirements specification (English)", "sv": "Kravspecifikation (engelska)"},
        "placeholder": {
            "en": "Ask a question in English about the requirements document",
            "sv": "Ställ en fråga på engelska om kravdokumentet",
        },
        "about": {
            "en": (
                "English document with requirements from several different systems. This is the document "
                "the evaluation covers. Swedish questions have not been tested against this document."
            ),
            "sv": (
                "Engelskt dokument med krav från flera olika system. Det är detta dokument som "
                "utvärderingen gäller. Svenska frågor är inte testade mot detta dokument."
            ),
        },
        "questions": REQUIREMENT_QUESTIONS,
    },
}

# User-facing explanations for the result's "abstention_reason" codes, per language.
ABSTENTION_REASONS = {
    "en": {
        "no_retrieval": "The search found no excerpts in the document.",
        "model": "The retrieved excerpts do not contain what the question asks for.",
        "missing_citation": "The model could not point to any source for the answer.",
        "invalid_evidence": "The answer could not be linked to verbatim quotes.",
        "scope_not_supported": "The quotes do not mention the system the question is about.",
        "numeric_support_failed": "A number in the answer does not appear in the quotes.",
        "verification_failed": "The answer could not be fully supported by the quotes.",
    },
    "sv": {
        "no_retrieval": "Sökningen hittade inga utdrag i dokumentet.",
        "model": "De hittade utdragen innehåller inte det frågan efterfrågar.",
        "missing_citation": "Modellen kunde inte peka ut någon källa för svaret.",
        "invalid_evidence": "Svaret kunde inte kopplas till ordagranna citat.",
        "scope_not_supported": "Citaten nämner inte systemet som frågan gäller.",
        "numeric_support_failed": "Ett tal i svaret finns inte i citaten.",
        "verification_failed": "Svaret kunde inte beläggas fullt ut med citaten.",
    },
}

# Progress labels for the pipeline steps reported by ProgressRagChat, per language.
STEP_LABELS = {
    "en": {
        "retrieve": "Searching the document",
        "generate": "The model is writing an answer",
        "revise": "The answer was rejected; the model is trying again",
        "review": "Checking the answer against the quotes",
    },
    "sv": {
        "retrieve": "Söker i dokumentet",
        "generate": "Modellen formulerar ett svar",
        "revise": "Svaret underkändes; modellen gör ett nytt försök",
        "review": "Kontrollerar svaret mot citaten",
    },
}

# All other UI texts, per language. Placeholders in braces are filled in by t().
TEXTS = {
    "en": {
        "page_title": "RAG chatbot",
        "language": "Language",
        "document": "Document",
        "examples": "Example questions",
        "examples_help": "Click to send a question. Hover over a button to see the full question.",
        "examples_note": "The unanswerable labels and the selection are preliminary; the model may give a different result.",
        "about": "About the demo",
        "about_body": """
**Everything runs locally.** The language model (Ollama, `gemma4:e2b`), embeddings and search index are
on this computer; questions and documents are not sent anywhere else.

**How an answer is produced**
1. Relevant excerpts are retrieved with both semantic search and keyword search.
2. The model may answer only from the excerpts.
3. The answer is checked: claims must be backed by verbatim quotes, and numbers and system names
   are checked. If the answer is rejected, at most one new attempt is made; otherwise no answer is shown.

**Limitations.** A question often takes 30–90 seconds. Each question is answered separately; earlier questions are not sent along.
""",
        "clear_chat": "Clear chat",
        "loading": "Loading the document index and language model. The first time can take up to a minute.",
        "load_error": "The demo could not be loaded: {error}",
        "empty_question": "Enter a question.",
        "waiting": "Waiting for the model to become available …",
        "spinner": "This often takes 30–90 seconds.",
        "failed": "The question could not be answered",
        "answer_error": "The question could not be answered: {error}",
        "done": "Done in {seconds:.0f} s",
        "no_answer": "No answer",
        "answered": "Answered",
        "source_one": "{count} source",
        "source_many": "{count} sources",
        "alignment": "The model's duplicate citation numbering was aligned before the source check. "
                     "This does not guarantee factual support.",
        "unknown_reason": "Unknown reason: {code}.",
        "abstention": "**No answer:** {reason} The system only answers when the answer can be backed by quotes.",
        "retrieved": "Retrieved excerpts (no evidence for an answer)",
        "retrieved_source": "[{number}] {source}, PDF page {page}",
        "sources": "Sources: the retrieved search excerpts the quotes come from. The excerpt number shows "
                   "which of the search's excerpts it is, not a ranking of the answer.",
        "excerpt": "**Excerpt {number}{of_total} · PDF page {page}** · {source}",
        "of_total": " of {total}",
        "show_excerpt": "Show full excerpt",
        "time_note": "The time covers the question, excluding loading of the index and model.",
    },
    "sv": {
        "page_title": "RAG-chattbot",
        "language": "Språk",
        "document": "Dokument",
        "examples": "Exempelfrågor",
        "examples_help": "Klicka för att skicka en fråga. Håll muspekaren över knappen för hela frågan.",
        "examples_note": "Etiketten obesvarbar och urvalet är preliminära; modellen kan ge ett annat resultat.",
        "about": "Om demon",
        "about_body": """
**Allt körs lokalt.** Språkmodell (Ollama, `gemma4:e2b`), embeddings och sökindex finns på
den här datorn; frågor och dokument skickas inte vidare.

**Så tas ett svar fram**
1. Relevanta utdrag hämtas med både semantisk sökning och nyckelordssökning.
2. Modellen får svara enbart utifrån utdragen.
3. Svaret kontrolleras: påståenden måste stödjas av ordagranna citat, och tal och systemnamn
   kontrolleras. Underkänns svaret görs högst ett nytt försök; annars visas inget svar.

**Begränsningar.** En fråga tar ofta 30–90 sekunder.
Varje fråga besvaras separat; tidigare frågor skickas inte med.
""",
        "clear_chat": "Rensa chatt",
        "loading": "Laddar dokumentindex och språkmodell. Första gången kan ta upp till en minut.",
        "load_error": "Demon kunde inte laddas: {error}",
        "empty_question": "Ange en fråga.",
        "waiting": "Väntar på att modellen ska bli ledig …",
        "spinner": "Det tar ofta 30–90 sekunder.",
        "failed": "Frågan kunde inte besvaras",
        "answer_error": "Det gick inte att besvara frågan: {error}",
        "done": "Klart på {seconds:.0f} s",
        "no_answer": "Inget svar",
        "answered": "Besvarat",
        "source_one": "{count} källa",
        "source_many": "{count} källor",
        "alignment": "Modellens dubbla källnumrering samordnades före källkontrollen. "
                     "Detta är inte en garanti för sakstöd.",
        "unknown_reason": "Okänd orsak: {code}.",
        "abstention": "**Inget svar:** {reason} Systemet svarar bara när svaret kan beläggas med citat.",
        "retrieved": "Utdrag som söktes fram (utan belägg för svar)",
        "retrieved_source": "[{number}] {source}, PDF-sida {page}",
        "sources": "Källor: de hämtade sökutdrag som citaten kommer från. "
                   "Utdragsnumret anger vilket av sökningens utdrag det är, inte en rangordning av svaret.",
        "excerpt": "**Utdrag {number}{of_total} · PDF-sida {page}** · {source}",
        "of_total": " av {total}",
        "show_excerpt": "Visa hela utdraget",
        "time_note": "Tiden avser frågan, exklusive inläsning av index och modell.",
    },
}

# Characters that Streamlit markdown could interpret; plain() escapes them with a backslash.
MARKDOWN_SPECIAL = re.compile(r"[\\`*_{}\[\]()#+\-.!|<>~$:]")


def language():
    """Return the selected UI language key (``"en"`` or ``"sv"``) from session state.

    Returns:
        str: The value of the ``language`` widget, or ``DEFAULT_LANGUAGE``
        before the widget has been rendered.
    """
    return st.session_state.get("language", DEFAULT_LANGUAGE)


def t(key, **values):
    """Return the UI text ``key`` in the selected language.

    Args:
        key: Key in ``TEXTS[language]``.
        **values: Values for ``str.format`` placeholders; formatting is only
            applied when values are given.

    Returns:
        str: The translated, formatted text.
    """
    text = TEXTS[language()][key]
    return text.format(**values) if values else text


def plain(text):
    """Show text literally in markdown; PDF line breaks are joined for readability.

    All whitespace runs (including line breaks) are collapsed to single spaces
    and every character in ``MARKDOWN_SPECIAL`` is backslash-escaped.

    Args:
        text: Value to display; converted with ``str()`` first.

    Returns:
        str: Escaped single-line text safe to pass to ``st.markdown``.
    """
    return MARKDOWN_SPECIAL.sub(r"\\\g<0>", " ".join(str(text).split()))


def group_citations(citations):
    """One entry per retrieved excerpt, in excerpt order, without quotes that repeat another quote.

    Citations are grouped by ``citation_number``. Within a group, quotes are
    whitespace-normalised, exact duplicates are removed (keeping first
    occurrence order), and a quote that contains another selected quote from
    the same excerpt is dropped.

    Args:
        citations: Iterable of citation dicts with at least the keys
            ``citation_number`` and ``supporting_quote``.

    Returns:
        list[tuple[dict, list[str]]]: ``(source, quotes)`` pairs sorted by
        citation number, where ``source`` is the first citation dict seen for
        that number and ``quotes`` are the remaining unique quotes.
    """
    groups = {}
    for citation in citations:
        groups.setdefault(citation["citation_number"], (citation, []))[1].append(
            " ".join(citation["supporting_quote"].split())
        )
    grouped = []
    for number in sorted(groups):
        source, quotes = groups[number]
        unique = list(dict.fromkeys(quotes))
        # Ett citat som innehåller ett annat valt citat ur samma utdrag tillför bara omgivande text,
        # som ändå visas under "Visa hela utdraget".
        unique = [quote for quote in unique if not any(other != quote and other in quote for other in unique)]
        grouped.append((source, unique))
    return grouped


class ProgressRagChat(RagChat):
    """Report pipeline steps to the UI without changing the answer logic.

    Wraps ``RagChat._retrieve``, ``_generate`` and ``_review`` so that each call
    first notifies ``report`` with a step key from ``STEP_LABELS``
    (``"retrieve"``, ``"generate"``, ``"revise"`` or ``"review"``) and then
    delegates unchanged to the parent implementation.

    Attributes:
        report: Optional callable taking the step key, or ``None`` to disable
            reporting. Set temporarily by ``answer`` while a question runs.
    """

    report = None

    def _notify(self, step):
        """Call ``report(step)`` if a reporter is set."""
        if self.report is not None:
            self.report(step)

    def _retrieve(self, question):
        """Report ``"retrieve"`` and delegate to ``RagChat._retrieve``."""
        self._notify("retrieve")
        return super()._retrieve(question)

    def _generate(self, question, sources, revision=None):
        """Report ``"generate"`` (or ``"revise"`` when ``revision`` is given) and delegate."""
        self._notify("generate" if revision is None else "revise")
        return super()._generate(question, sources, revision)

    def _review(self, *args, **kwargs):
        """Report ``"review"`` and delegate to ``RagChat._review``."""
        self._notify("review")
        return super()._review(*args, **kwargs)


@st.cache_resource(show_spinner=False)
def model_lock():
    """Return the process-wide lock that serialises questions to the local model.

    Cached with ``st.cache_resource``, so all sessions share the same lock.

    Returns:
        threading.Lock: The shared lock.
    """
    # Den lokala modellen delas av alla sessioner; frågor körs därför en i taget.
    return Lock()


@st.cache_resource(show_spinner=False)
def load_chat(dataset):
    """Create the cached chat pipeline for a dataset and warm up the language model.

    Cached with ``st.cache_resource``, so one ``ProgressRagChat`` instance per
    dataset is shared by all sessions. The instance uses ``MODEL``, top-k 5, a
    4096-token context window and hybrid retrieval. A warm-up request asks
    Ollama to load ``MODEL`` with ``KEEP_ALIVE``; if it fails with
    ``ValueError``, ``RuntimeError`` or ``OSError`` a warning is logged and the
    chat is still returned.

    Args:
        dataset: Dataset key, ``"requirements"`` or ``"rag"``.

    Returns:
        ProgressRagChat: The ready chat instance.

    Raises:
        Any exception raised by ``ProgressRagChat`` construction, e.g.
        ``ValueError`` for invalid settings or errors while opening the index
        (``main`` and ``answer`` handle ``ImportError``, ``ValueError``,
        ``RuntimeError`` and ``OSError``).
    """
    chat = ProgressRagChat(dataset, MODEL, 5, 4096, "hybrid")
    try:
        # Laddar språkmodellen i förväg så att första frågan inte även väntar på modellinläsning.
        rag_chat.ollama_post("/api/generate", {"model": MODEL, "prompt": "", "stream": False, "keep_alive": KEEP_ALIVE})
    except (ValueError, RuntimeError, OSError):
        logging.warning("Kunde inte förvärma språkmodellen", exc_info=True)
    return chat


def show_result(result, steps=()):
    """Render one answer or abstention inside the current chat message.

    Shows status badges (answered with source count, or "No answer", plus
    total time), a note when citation numbering was aligned in any generation
    attempt, and then either:

    * for an abstention: a warning with the reason from ``ABSTENTION_REASONS``
      and an expander listing the retrieved excerpts, if any; or
    * for an answer: the answer text and one bordered card per cited excerpt
      (from ``group_citations``) with its quotes and an expander showing the
      full excerpt.

    Finally shows per-step timings (if ``steps`` is non-empty) and a note on
    what the time covers. All texts are in the selected UI language; only the
    ``language`` key of ``st.session_state`` is read.

    Args:
        result: Result dict from ``RagChat.ask``; uses ``abstained``,
            ``citations``, ``total_seconds``, ``abstention_reason``,
            ``retrieved``, ``answer`` and optionally ``generation_attempts``.
        steps: Sequence of ``(step_key, seconds)`` pairs; keys must be in
            ``STEP_LABELS[language]``.
    """
    abstained = result["abstained"]
    grouped = group_citations(result["citations"])
    with st.container(horizontal=True):
        # Märkenas färger matchar svarsrutan nedan: grönt för svar, gult för avstående.
        if abstained:
            st.badge(t("no_answer"), icon=":material/block:", color="yellow")
        else:
            st.badge(t("answered"), icon=":material/check_circle:", color="green")
            count = len(grouped)
            st.badge(t("source_one" if count == 1 else "source_many", count=count),
                     icon=":material/description:", color="blue")
        st.badge(f"{result['total_seconds']:.0f} s", icon=":material/timer:", color="gray")

    if any(attempt.get("citation_alignment") for attempt in result.get("generation_attempts", [])):
        st.caption(t("alignment"))
    if abstained:
        code = result["abstention_reason"]
        reason = ABSTENTION_REASONS[language()].get(code) or t("unknown_reason", code=code)
        st.warning(t("abstention", reason=reason))
        if result["retrieved"]:
            with st.expander(t("retrieved")):
                for source in result["retrieved"]:
                    st.caption(t("retrieved_source", number=source["citation_number"],
                                 source=source["source"], page=source["page"]))
                    st.markdown(plain(source["text"]))
    else:
        st.success(plain(result["answer"]))
        retrieved = len(result.get("retrieved") or ())
        st.caption(t("sources"))
        for source, quotes in grouped:
            of_total = t("of_total", total=retrieved) if retrieved else ""
            with st.container(border=True):
                st.markdown(t("excerpt", number=source["citation_number"], of_total=of_total,
                              page=source["page"], source=plain(source["source"])))
                for quote in quotes:
                    st.markdown("> " + plain(quote))
                with st.expander(t("show_excerpt")):
                    st.markdown(plain(source["text"]))
    if steps:
        labels = STEP_LABELS[language()]
        st.caption(" · ".join(f"{labels[step]}: {seconds:.1f} s" for step, seconds in steps))
    st.caption(t("time_note"))


def show_message(message):
    """Render one chat history entry as a chat message.

    User messages show the escaped question and the label of the document it
    was asked about. Assistant messages show either the stored error or the
    result via ``show_result``. Does not read or write ``st.session_state``.

    Args:
        message: Entry from ``st.session_state.messages``. User entries have
            ``role``, ``content`` and ``dataset``; assistant entries have
            ``role`` and either ``error`` (the raw error text, shown with a
            translated prefix) or ``result`` (and optionally ``steps``).
    """
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(plain(message["content"]))
            st.caption(DOCUMENTS[message["dataset"]]["label"][language()])
        elif "error" in message:
            st.error(t("answer_error", error=message["error"]))
        else:
            show_result(message["result"], message.get("steps", ()))


def answer(question, dataset):
    """Run one question with visible progress and store the outcome in the history.

    Shows an assistant chat message with a status box and spinner, loads the
    chat via ``load_chat``, acquires ``model_lock`` and runs ``chat.ask``
    while recording the duration of each reported pipeline step. On success,
    appends ``{"role": "assistant", "result": ..., "steps": ...}`` to
    ``st.session_state.messages``; on ``ImportError``, ``ValueError``,
    ``RuntimeError`` or ``OSError`` the error is logged and
    ``{"role": "assistant", "error": str(error)}`` is appended instead. The result
    itself is rendered later by ``show_message`` after a rerun.

    Args:
        question: Question text to answer.
        dataset: Dataset key in ``DOCUMENTS``.
    """
    steps = []
    current = {"step": None, "started": time.perf_counter()}
    with st.chat_message("assistant"):
        status = st.status(t("waiting"), expanded=True)
        labels = STEP_LABELS[language()]

        def report(step):
            """Close the previous step's timing in the status box and start ``step``."""
            now = time.perf_counter()
            if current["step"] is not None:
                steps.append((current["step"], now - current["started"]))
                status.write(f":material/check: {labels[current['step']]} ({now - current['started']:.1f} s)")
            current.update(step=step, started=now)
            status.update(label=f"{labels[step]} …", expanded=True)

        try:
            with status, st.spinner(t("spinner"), show_time=True):
                chat = load_chat(dataset)
                with model_lock():
                    chat.report = report
                    try:
                        result = chat.ask(question)
                    finally:
                        chat.report = None
        except (ImportError, ValueError, RuntimeError, OSError) as error:
            logging.exception("RAG-demon kunde inte besvara frågan")
            status.update(label=t("failed"), state="error", expanded=False)
            # Bara feltexten sparas, så att meddelandet visas på det språk som är valt när historiken ritas.
            st.session_state.messages.append({"role": "assistant", "error": str(error)})
            return
        if current["step"] is not None:
            steps.append((current["step"], time.perf_counter() - current["started"]))
        status.update(label=t("done", seconds=result["total_seconds"]), state="complete", expanded=False)
    st.session_state.messages.append({"role": "assistant", "result": result, "steps": steps})


def main():
    """Render the whole app for one Streamlit run.

    Sidebar: language control (session_state key ``language``, English by
    default), document selector (copied to session_state key ``dataset``), document
    description, example-question buttons, an "About the demo" expander and a
    button that clears ``st.session_state.messages``. Main area: title,
    index/model loading via ``load_chat``, the chat history
    and a chat input. Widgets are disabled while a question is pending.

    Questions are handled in two runs: a submitted question is appended to
    ``messages`` and stored in ``pending``, followed by ``st.rerun()``; on the
    next run ``answer`` is called with ``pending``, which is then reset to
    ``None`` before another rerun. Empty questions show a warning.

    Session state:
        Reads and initialises ``messages`` (default ``[]``), ``pending``
        (default ``None``) and ``dataset`` (default: first document); writes
        all three. ``language`` and ``dataset-<language>`` are managed by the
        sidebar widgets.
    """
    st.set_page_config(page_title=t("page_title"), page_icon=":material/plagiarism:")
    state = st.session_state
    state.setdefault("messages", [])
    state.setdefault("pending", None)
    state.setdefault("dataset", next(iter(DOCUMENTS)))
    busy = state.pending is not None

    selected_question = None
    with st.sidebar:
        # Språket väljs först så att resten av sidan ritas på det valda språket i samma körning.
        lang = st.segmented_control(
            ":material/translate: " + t("language"), list(LANGUAGES), format_func=LANGUAGES.get,
            key="language", default=DEFAULT_LANGUAGE, required=True, disabled=busy,
        )
        # Varje språk har en egen radioknapp (nyckel per språk). Om samma nyckel får nya etiketter visar
        # Streamlit inget markerat alternativ; valet sparas därför separat i "dataset" och används som förval.
        dataset = st.radio(
            t("document"), list(DOCUMENTS), format_func=lambda key: DOCUMENTS[key]["label"][lang],
            index=list(DOCUMENTS).index(state.dataset), key=f"dataset-{lang}", disabled=busy,
        )
        state.dataset = dataset
        document = DOCUMENTS[dataset]
        st.caption(document["about"][lang])
        st.subheader(t("examples"))
        st.caption(t("examples_help"))
        for index, (labels, question) in enumerate(document["questions"]):
            if st.button(labels[lang], key=f"example-{dataset}-{index}", help=question, width="stretch",
                         disabled=busy):
                selected_question = question
        st.caption(t("examples_note"))
        with st.expander(t("about")):
            st.markdown(t("about_body"))
        if st.button(t("clear_chat"), key="clear-chat", icon=":material/delete:", disabled=busy):
            state.messages.clear()

    st.title(t("page_title"))

    try:
        with st.spinner(t("loading"), show_time=True):
            load_chat(dataset)
    except (ImportError, ValueError, RuntimeError, OSError) as error:
        logging.exception("RAG-demon kunde inte laddas")
        st.error(t("load_error", error=error))

    for message in state.messages:
        show_message(message)

    typed_question = st.chat_input(document["placeholder"][lang], max_chars=4000, disabled=busy)
    if busy:
        # Fält och knappar är låsta under körningen så att inga frågor köas upp.
        try:
            answer(**state.pending)
        finally:
            state.pending = None
        st.rerun()

    question = selected_question if selected_question is not None else typed_question
    if question is None:
        return
    question = question.strip()
    if not question:
        st.warning(t("empty_question"))
        return
    state.messages.append({"role": "user", "content": question, "dataset": dataset})
    state.pending = {"question": question, "dataset": dataset}
    st.rerun()


if __name__ == "__main__":
    main()
