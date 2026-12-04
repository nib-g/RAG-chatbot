import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from types import SimpleNamespace

import pytest

from rag_chat import (
    ABSTAIN, LexicalIndex, RagChat, evidence_choices, extend_excerpt, interleave, named_identifiers,
    numbers_supported, parse_response, preserve_ideal_qualifiers, scope_supported, search_queries,
    verified_sources,
)
from rag_web import handler_for


def test_response_requires_real_citations():
    sources = [{"page": 2}]
    assert parse_response('{"answer":"HTTPS","abstain":false,"citations":[1,1]}', sources)["citations"] == sources
    assert parse_response('{"answer":["First.","Second."],"abstain":false,"citations":[1]}', sources)["answer"] == "First. Second."
    with pytest.raises(ValueError, match="svarsdelar"):
        parse_response('{"answer":["First.",null],"abstain":false,"citations":[1]}', sources)
    with pytest.raises(ValueError, match="ogiltig källhänvisning"):
        parse_response('{"answer":"HTTPS","abstain":false,"citations":[2]}', sources)
    with pytest.raises(ValueError, match="källnummer matchar inte"):
        parse_response('{"answer":"HTTPS [2]","abstain":false,"citations":[1]}', sources)
    with pytest.raises(ValueError, match="källnummer matchar inte"):
        parse_response('{"answer":"HTTPS [1, 2]","abstain":false,"citations":[1]}', sources)
    uncited = parse_response('{"answer":"HTTPS","abstain":false,"citations":[]}', sources)
    assert uncited["abstained"] and uncited["abstention_reason"] == "missing_citation"
    assert "HTTPS" not in uncited["answer"]
    with pytest.raises(ValueError, match="giltig JSON"):
        parse_response("not json", sources)


def test_abstention_does_not_present_citations_as_support():
    result = parse_response('{"answer":"guess","abstain":true,"citations":[1]}', [{"page": 1}])
    assert result == {"answer": ABSTAIN, "abstained": True, "abstention_reason": "model", "citations": []}


def test_existing_inline_sources_are_reconciled_without_dropping_either_list():
    sources = [{"page": page} for page in (1, 2, 3)]
    result = parse_response(
        '{"answer":"First [1, 3]. Second [2].","abstain":false,"citations":[1,2]}', sources
    )
    assert result["citations"] == sources
    assert result["citation_alignment"] == {
        "declared": [1, 2], "inline": [1, 3, 2], "normalized": [1, 2, 3],
    }


def test_reconciled_source_numbers_do_not_bypass_evidence_review(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 2, 4096, None, None
    docs = [
        SimpleNamespace(id="1", page_content="HTTPS is used.", metadata={"source": "doc.pdf", "page": 0}),
        SimpleNamespace(id="2", page_content="A map is required.", metadata={"source": "doc.pdf", "page": 1}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1) for doc in docs])
    answers = iter([
        {"answer": "QUIC [2]", "abstain": False, "citations": [1]},
        {"evidence": []},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": json.dumps(next(answers)),
    })
    result = chat.ask("Which protocol?")
    assert result["abstained"] and result["abstention_reason"] == "invalid_evidence"
    assert result["citations"] == []
    assert result["generation_attempts"][0]["citation_alignment"]["normalized"] == [1, 2]


def test_rag_answer_uses_physical_page_and_model_citations(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx = "local", 2, 4096
    chat.lexical_index = chat.page_reader = None
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    doc = SimpleNamespace(id="chunk-1", page_content="HTTPS is used.", metadata={"source": "doc.pdf", "page": 1})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.3)])
    def generate(path, payload):
        if "Select numbered sentences" in payload["prompt"]:
            assert "HTTPS is used." in payload["prompt"]
            return {"done": True, "response": '{"evidence":[1]}'}
        if "For every distinct statement" in payload["prompt"]:
            return {"done": True, "response": '{"aspects":[{"requested":"HTTPS","satisfied":true,"reason":"Quoted"}]}'}
        if "strict reviewer" in payload["prompt"]:
            return {"done": True, "response": '{"aspects":[{"requested":"protocol","satisfied":true,"reason":"HTTPS"}]}'}
        return {"done": True, "response": '{"answer":"HTTPS","abstain":false,"citations":[1]}'}
    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result = chat.ask("Which protocol?")
    assert result["answer"] == "HTTPS"
    assert result["citations"][0]["page"] == 2
    assert result["citations"][0]["citation_number"] == 1
    assert result["citations"][0]["text"] == "HTTPS is used."
    assert result["retrieval_seconds"] >= 0


def test_empty_retrieval_abstains_without_calling_model(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.top_k = 1
    chat.lexical_index = chat.page_reader = None
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [])
    def fail(*args):
        raise AssertionError("Model should not be called")
    monkeypatch.setattr("rag_chat.ollama_post", fail)
    assert chat.ask("Question?")["abstained"]


def test_lexical_retrieval_and_interleaving():
    store = SimpleNamespace(get=lambda **kwargs: {
        "ids": ["a", "b"], "documents": ["common system response", "10 users and response time"],
        "metadatas": [{"page": 0}, {"page": 1}],
    })
    hits = LexicalIndex(store).search("users response time", 2)
    assert hits[0][0].id == "b"
    assert LexicalIndex(store).search("nothingmatches", 2) == []
    assert [doc.id for doc, _ in interleave(hits, [hits[1], hits[0]], 2)] == ["b", "a"]


def test_stemming_finds_accessibility_from_accessible():
    store = SimpleNamespace(get=lambda **kwargs: {
        "ids": ["a", "b"], "documents": ["The system is accessible.", "The system runs."],
        "metadatas": [{}, {}],
    })
    index = LexicalIndex(store)
    assert index.search("accessibility", 2) == []
    assert index.search("accessibility", 2, stemmed=True)[0][0].id == "a"


def test_additional_query_results_are_interleaved_and_deduplicated():
    a, b, c = [SimpleNamespace(id=identifier) for identifier in ("a", "b", "c")]
    results = interleave([(a, None)], [(a, None), (b, None)], 3, additional=([(c, None), (b, None)],))
    assert [doc.id for doc, _ in results] == ["a", "c", "b"]


def test_search_queries_are_validated(monkeypatch):
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": '{"queries":["first", "second", "first"]}'
    })
    assert search_queries("question", "local", 4096) == ["first", "second"]
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": '{"queries":[]}'
    })
    with pytest.raises(ValueError, match="ogiltiga delfrågor"):
        search_queries("question", "local", 4096)


def test_verification_rejects_unsupported_citation(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index = "local", 1, 4096, None
    chat.page_reader = None
    doc = SimpleNamespace(id="1", page_content="A map is required.", metadata={"source": "doc.pdf", "page": 1})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.3)])
    answers = iter([
        {"done": True, "response": '{"answer":"Yes","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[2]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("Must the map cover the station?")
    assert result["abstained"] and result["abstention_reason"] == "invalid_evidence"
    assert result["citations"] == []


def test_evidence_quotes_must_match_a_retrieved_excerpt():
    sources = [{"text": "The campus map\nshall cover Eindhoven.", "page": 1}]
    choices = evidence_choices(sources)
    assert verified_sources({"evidence": [1]}, choices)[0]["page"] == 1
    assert not verified_sources({"evidence": [2]}, choices)
    assert not verified_sources({"evidence": [True]}, choices)


def test_excerpt_and_quote_include_complete_sentence_without_correcting_spelling():
    page = "Earlier. The memory limit is 20 MB during \noperation. The measurements use 1,000 measurments."
    chunk = "Earlier. The memory limit is 20 MB during"
    text = extend_excerpt(chunk, page)
    assert text.endswith("during \noperation.")
    source = {"text": text, "page": 1}
    evidence = {"evidence": [2]}
    assert verified_sources(evidence, evidence_choices([source]))[0]["supporting_quote"] == (
        "The memory limit is 20 MB during \noperation."
    )
    assert not verified_sources(evidence, evidence_choices([{"text": chunk}]))
    choices = evidence_choices([{"text": "The target is 80%\nA different requirement follows."}])
    assert [choice["supporting_quote"] for choice in choices] == [
        "The target is 80%", "A different requirement follows.",
        "The target is 80%\nA different requirement follows.",
    ]
    with pytest.raises(ValueError, match="entydigt"):
        extend_excerpt(chunk, page + page)


def test_evidence_choices_can_keep_adjacent_system_context_with_the_answer():
    text = (
        "The overall accuracy of the Web API's response will be measured using a developer-made testing set.\n"
        "The overall accuracy is calculated by dividing total number of correct answers by the number of questions asked."
    )
    choices = evidence_choices([{"text": text, "page": 2}])
    linked_quote = next(
        choice["supporting_quote"] for choice in choices
        if "Web API" in choice["supporting_quote"]
        and "dividing total number of correct answers" in choice["supporting_quote"]
    )
    assert linked_quote == text


def test_scope_identifiers_must_appear_in_question_and_every_citation(monkeypatch):
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": '{"identifiers":["Atlas service"]}'
    })
    identifiers = named_identifiers("What is the Atlas service limit?", "local", 4096)
    assert identifiers == ["Atlas service"]
    assert scope_supported(identifiers, [{"supporting_quote": "Atlas service uses 2 seconds."}])
    assert not scope_supported(identifiers, [{"supporting_quote": "Another system uses 2 seconds."}])
    assert not scope_supported(identifiers, [
        {"supporting_quote": "Atlas service exists."},
        {"supporting_quote": "Another system uses 2 seconds."},
    ])
    with pytest.raises(ValueError, match="ogiltiga namn"):
        named_identifiers("What is the limit?", "local", 4096)


def test_answer_numbers_must_appear_in_selected_evidence():
    citations = [{"supporting_quote": "The system holds 20 MB and uses 1,000 searches."}]
    assert numbers_supported("20 MB and 1000 searches", citations)
    assert not numbers_supported("20 MB and 300 GB", citations)
    assert not numbers_supported("2 MB", citations)


def test_ideal_qualifier_is_preserved_for_the_matching_number_only():
    citations = [{
        "supporting_quote": "The application should ideally use less than 10 MB of storage space, "
                           "with a hard limit of 20 MB."
    }]
    assert preserve_ideal_qualifiers(
        "Less than 10 MB of storage space, with a hard limit of 20 MB.", citations
    ) == "Less than 10 MB (ideal) of storage space, with a hard limit of 20 MB."
    assert preserve_ideal_qualifiers(
        "Ideally less than 10 MB; maximum 20 MB.", citations
    ) == "Ideally less than 10 MB; maximum 20 MB."


@pytest.mark.parametrize(
    ("quote", "answer", "expected"),
    [
        (
            "The required time is two seconds, with an ideal goal of one second, "
            "based on measurements from 1000 searches.",
            "The required time is two seconds; the ideal goal is one second based on measurements from 1000 searches.",
            "The required time is two seconds; the ideal goal is one second based on measurements from 1000 searches.",
        ),
        (
            "The hard limit is 20 MB, ideally less than 10 MB.",
            "Hard limit 20 MB. Less than 10 MB.",
            "Hard limit 20 MB. Less than 10 MB (ideal).",
        ),
        (
            "The ideal target is 1000 searches.",
            "1000 searches.",
            "1000 searches (ideal).",
        ),
        (
            "10 MB is ideal; the hard limit is 20 MB.",
            "10 MB (ideal); maximum 20 MB.",
            "10 MB (ideal); maximum 20 MB.",
        ),
    ],
)
def test_ideal_qualifier_does_not_skip_values_or_split_words(quote, answer, expected):
    assert preserve_ideal_qualifiers(answer, [{"supporting_quote": quote}]) == expected


def test_answer_generation_prompt_prohibits_related_unrequested_requirements(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.num_ctx = "local", 4096
    source = {"citation_number": 1, "text": "The system supports 10,000 users in 2 seconds."}
    prompts = []

    def generate(path, payload):
        prompts.append(payload["prompt"])
        return {
            "done": True,
            "response": '{"answer":"10,000 users and 2 seconds","abstain":false,"citations":[1]}',
        }

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    chat._generate("What user count and response time are stated?", [source])
    assert "Do not add another retrieved requirement just because it discusses a similar topic" in prompts[0]


def test_failed_claim_is_revised_then_fully_reviewed(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 2, 4096, None, None
    docs = [
        SimpleNamespace(id="1", page_content="Another service processes peak transactions.",
                        metadata={"source": "doc.pdf", "page": 1}),
        SimpleNamespace(id="2", page_content="A service supports 100 users in 2 seconds. It keeps logs.",
                        metadata={"source": "doc.pdf", "page": 0}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1) for doc in docs])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"answer": "100 users in 2 seconds. It also processes peak transactions.", "abstain": False, "citations": [1, 2]},
        {"evidence": [2]},
        {"aspects": [{"requested": "peak transactions", "satisfied": False, "reason": "Not supported"}]},
        {"aspects": [{"requested": "user count and response", "satisfied": True, "reason": "Both stated"}]},
        {"answer": "100 users in 2 seconds [1].", "abstain": False, "citations": [1]},
        {"evidence": [1]},
        {"aspects": [{"requested": "user count and response", "satisfied": True, "reason": "Quoted"}]},
        {"aspects": [{"requested": "user count and response", "satisfied": True, "reason": "Quoted"}]},
    ])
    prompts = []

    def generate(path, payload):
        prompts.append(payload["prompt"])
        return {"done": True, "response": json.dumps(next(answers))}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result = chat.ask("What are the user count and response time?")
    assert result["answer"] == "100 users in 2 seconds."
    assert [citation["page"] for citation in result["citations"]] == [1]
    assert result["citations"][0]["citation_number"] == result["retrieved"][1]["citation_number"] == 2
    assert result["citations"][0]["text"] == docs[1].page_content
    assert result["review_retry"]["initial_claim_support"]["aspects"][0]["satisfied"] is False
    assert result["review_retry"]["evidence_only"] is True
    assert "A service supports 100 users in 2 seconds." in prompts[4]
    assert "peak transactions" not in prompts[4]
    assert "It keeps logs." not in prompts[4]


def test_evidence_only_retry_keeps_selected_lowercase_sentence(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="The service works. lower-case detail is available.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"answer": "lower-case detail is available, and the service is free.", "abstain": False, "citations": [1]},
        {"evidence": [2]},
        {"aspects": [{"requested": "free service", "satisfied": False, "reason": "Not quoted"}]},
        {"aspects": [{"requested": "detail", "satisfied": True, "reason": "Quoted"}]},
        {"answer": "lower-case detail is available.", "abstain": False, "citations": [1]},
        {"evidence": [1]},
        {"aspects": [{"requested": "detail", "satisfied": True, "reason": "Quoted"}]},
        {"aspects": [{"requested": "detail", "satisfied": True, "reason": "Quoted"}]},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": json.dumps(next(answers))
    })
    result = chat.ask("What detail is available?")
    assert not result["abstained"]
    assert result["review_retry"]["evidence_only"] is True
    assert result["citations"][0]["supporting_quote"] == "lower-case detail is available."
    assert result["citations"][0]["text"] == doc.page_content


def test_repeated_failed_review_abstains_after_only_one_revision(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="Offline access is possible.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    calls = []

    def generate(path, payload):
        prompt = payload["prompt"]
        calls.append(prompt)
        if "Select numbered sentences" in prompt:
            answer = {"evidence": [1]}
        elif "For every distinct statement" in prompt:
            answer = {"aspects": [{"requested": "offline", "satisfied": True, "reason": "Quoted"}]}
        elif "strict reviewer" in prompt:
            answer = {"aspects": [{"requested": "online requirement", "satisfied": False, "reason": "Missing"}]}
        else:
            answer = {"answer": "Offline access is possible.", "abstain": False, "citations": [1]}
        return {"done": True, "response": json.dumps(answer)}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result = chat.ask("Compare the separate online and offline requirements.")
    assert result["abstained"] and result["abstention_reason"] == "verification_failed"
    assert result["citations"] == []
    assert result["review_retry"]["initial_question_coverage"]["aspects"][0]["satisfied"] is False
    assert len(calls) == 8


def test_evidence_only_revision_still_rejects_unsupported_claims(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="Offline access is possible.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"answer": "Offline access is possible; synchronization is automatic.", "abstain": False, "citations": [1]},
        {"evidence": [1]},
        {"aspects": [{"requested": "automatic synchronization", "satisfied": False, "reason": "Not quoted"}]},
        {"aspects": [{"requested": "offline access", "satisfied": True, "reason": "Quoted"}]},
    ] * 2)
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": json.dumps(next(answers))
    })
    result = chat.ask("Is offline access possible?")
    assert result["review_retry"]["evidence_only"] is True
    assert result["abstained"] and result["abstention_reason"] == "verification_failed"
    assert result["citations"] == []


def test_revision_must_pass_numeric_support_check(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="The service supports 100 users.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"answer": "100 users and peak processing.", "abstain": False, "citations": [1]},
        {"evidence": [1]},
        {"aspects": [{"requested": "peak processing", "satisfied": False, "reason": "Not quoted"}]},
        {"aspects": [{"requested": "user count", "satisfied": True, "reason": "Quoted"}]},
        {"answer": "999 users.", "abstain": False, "citations": [1]},
        {"evidence": [1]},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: {
        "done": True, "response": json.dumps(next(answers))
    })
    result = chat.ask("How many users?")
    assert result["abstained"] and result["abstention_reason"] == "numeric_support_failed"
    assert result["citations"] == [] and result["review_retry"] is not None


def test_failed_coverage_retry_can_use_previously_unselected_evidence(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 2, 4096, None, None
    docs = [
        SimpleNamespace(id="1", page_content="One application requires Internet.", metadata={"source": "doc.pdf", "page": 0}),
        SimpleNamespace(id="2", page_content="Another application works offline.", metadata={"source": "doc.pdf", "page": 2}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1) for doc in docs])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"answer": "One application requires Internet.", "abstain": False, "citations": [1]},
        {"evidence": [1]},
        {"aspects": [{"requested": "Internet", "satisfied": True, "reason": "Quoted"}]},
        {"aspects": [{"requested": "offline", "satisfied": False, "reason": "Missing"}]},
        {"answer": "One application requires Internet; another works offline.", "abstain": False, "citations": [1, 2]},
        {"evidence": [1, 2]},
        {"aspects": [{"requested": "both claims", "satisfied": True, "reason": "Quoted"}]},
        {"aspects": [{"requested": "both requirements", "satisfied": True, "reason": "Quoted"}]},
    ])
    prompts = []

    def generate(path, payload):
        prompts.append(payload["prompt"])
        return {"done": True, "response": json.dumps(next(answers))}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result = chat.ask("Compare the Internet and offline requirements.")
    assert not result["abstained"]
    assert result["review_retry"]["evidence_only"] is False
    assert "Another application works offline." in prompts[4]
    assert [citation["page"] for citation in result["citations"]] == [1, 3]


def test_negative_yes_no_comparison_can_pass_after_reconsideration(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 2, 4096, None, None
    docs = [
        SimpleNamespace(id="1", page_content="One application requires Internet.", metadata={"source": "doc.pdf", "page": 0}),
        SimpleNamespace(id="2", page_content="Another application works offline.", metadata={"source": "doc.pdf", "page": 2}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1) for doc in docs])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answer = {"answer": "No. One application requires Internet; another works offline.", "abstain": False, "citations": [1, 2]}
    yes = {"aspects": [{"requested": "comparison", "satisfied": True, "reason": "Both are quoted."}]}
    contradictory = {"aspects": [{"requested": "yes/no", "satisfied": False, "reason": "No directly answers the question."}]}
    answers = iter([answer, {"evidence": [1, 2]}, yes, contradictory, answer, {"evidence": [1, 2]}, yes, yes])
    coverage_prompts = []

    def generate(path, payload):
        if "strict reviewer" in payload["prompt"]:
            coverage_prompts.append(payload["prompt"])
        return {"done": True, "response": json.dumps(next(answers))}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result = chat.ask("Does every application require Internet? Compare both requirements.")
    assert not result["abstained"]
    assert [citation["page"] for citation in result["citations"]] == [1, 3]
    assert result["review_retry"]["initial_question_coverage"] == contradictory
    assert result["review_retry"]["evidence_only"] is False
    assert len(coverage_prompts) == 2 and "No directly answers" in coverage_prompts[1]


def test_source_check_corrects_wrong_citation(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index = "local", 2, 4096, None
    chat.page_reader = None
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    docs = [
        SimpleNamespace(id="1", page_content="The map covers Eindhoven station.", metadata={"source": "doc.pdf", "page": 0}),
        SimpleNamespace(id="2", page_content="The map shows historical sites.", metadata={"source": "doc.pdf", "page": 13}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(d, 0.1) for d in docs])
    answers = iter([
        {"done": True, "response": '{"answer":"Yes [2, 1]","abstain":false,"citations":[2,1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
        {"done": True, "response": '{"aspects":[{"requested":"station","satisfied":true,"reason":"Covered"}]}'},
        {"done": True, "response": '{"aspects":[{"requested":"station","satisfied":true,"reason":"Covered"}]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("Does the map cover Eindhoven station?")
    assert result["answer"] == "Yes"
    assert result["citations"][0]["page"] == 1
    assert result["citations"][0]["supporting_quote"] == "The map covers Eindhoven station."


def test_rejects_incomplete_comparison_even_if_verifier_claims_complete(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index = "local", 1, 4096, None
    chat.page_reader = None
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    doc = SimpleNamespace(id="1", page_content="Offline access is possible.", metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    answers = iter([
        {"done": True, "response": '{"answer":"Offline access is possible.","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
        {"done": True, "response": '{"aspects":[{"requested":"offline","satisfied":true,"reason":"Covered"}]}'},
        {"done": True, "response": '{"aspects":[{"requested":"offline","satisfied":true,"reason":"Covered"},{"requested":"online requirement","satisfied":false,"reason":"Missing"}]}'},
        {"done": True, "response": '{"answer":"Offline access is possible.","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
        {"done": True, "response": '{"aspects":[{"requested":"offline","satisfied":true,"reason":"Covered"}]}'},
        {"done": True, "response": '{"aspects":[{"requested":"offline","satisfied":true,"reason":"Covered"},{"requested":"online requirement","satisfied":false,"reason":"Missing"}]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("Compare offline and online requirements.")
    assert result["abstained"] and result["abstention_reason"] == "verification_failed"


def test_coverage_cannot_use_uncited_or_unquoted_evidence(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index = "local", 2, 4096, None
    chat.page_reader = None
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    docs = [
        SimpleNamespace(id="1", page_content="Offline access is possible. Internet is required.",
                        metadata={"source": "doc.pdf", "page": 0}),
        SimpleNamespace(id="2", page_content="A network connection is mandatory.",
                        metadata={"source": "doc.pdf", "page": 1}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(d, 0.1) for d in docs])

    def generate(path, payload):
        prompt = payload["prompt"]
        if "Select numbered sentences" in prompt:
            return {"done": True, "response": '{"evidence":[1]}'}
        if "For every distinct statement" in prompt:
            return {"done": True, "response": '{"aspects":[{"requested":"offline","satisfied":true,"reason":"Covered"}]}'}
        if "strict reviewer" in prompt:
            evidence = prompt.split("EXCERPTS:\n", 1)[1]
            assert "[1] Offline access is possible." in evidence
            assert "Internet is required." not in evidence
            assert "A network connection is mandatory." not in evidence
            return {"done": True, "response": '{"aspects":[{"requested":"offline","satisfied":true,"reason":"Covered"},{"requested":"online","satisfied":false,"reason":"Not quoted"}]}'}
        return {"done": True, "response": '{"answer":"Offline access is possible; internet is required.","abstain":false,"citations":[1,2]}'}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result = chat.ask("Compare offline and online requirements.")
    assert result["abstained"] and result["abstention_reason"] == "verification_failed"
    assert result["citations"] == []


def test_unrelated_system_cannot_satisfy_named_question(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="Another service has a 2 second limit.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: ["Atlas service"])
    answers = iter([
        {"done": True, "response": '{"answer":"2 seconds","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("What is the Atlas service limit?")
    assert result["abstained"] and result["abstention_reason"] == "scope_not_supported"
    assert result["citations"] == []


def test_unquoted_number_cannot_pass_model_check(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="The first system allows 20 MB.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"done": True, "response": '{"answer":"20 MB and 300 GB","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("What are the two limits?")
    assert result["abstained"] and result["abstention_reason"] == "numeric_support_failed"
    assert result["citations"] == []


def test_complete_comparison_is_published_with_both_quotes(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 2, 4096, None, None
    docs = [
        SimpleNamespace(id="1", page_content="One application requires Internet.", metadata={"source": "doc.pdf", "page": 0}),
        SimpleNamespace(id="2", page_content="Another application works offline.", metadata={"source": "doc.pdf", "page": 2}),
    ]
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1) for doc in docs])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"done": True, "response": '{"answer":"One requires Internet; another works offline.","abstain":false,"citations":[1,2]}'},
        {"done": True, "response": '{"evidence":[1,2]}'},
        {"done": True, "response": '{"aspects":[{"requested":"both requirements","satisfied":true,"reason":"Both quoted"}]}'},
        {"done": True, "response": '{"aspects":[{"requested":"both sides","satisfied":true,"reason":"Both compared"}]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("Compare the separate online and offline requirements.")
    assert not result["abstained"]
    assert [citation["page"] for citation in result["citations"]] == [1, 3]


def test_mismatched_inline_citations_are_retried_once(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="HTTPS is used.", metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"done": True, "response": '{"answer":"HTTPS [2]","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"answer":"HTTPS","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
        {"done": True, "response": '{"aspects":[{"requested":"protocol","satisfied":true,"reason":"Quoted"}]}'},
        {"done": True, "response": '{"aspects":[{"requested":"protocol","satisfied":true,"reason":"Quoted"}]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("Which protocol?")
    assert result["generation_retried"] and result["answer"] == "HTTPS"


def test_citation_retry_receives_candidate_and_retains_attempt_diagnostics(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.num_ctx = "local", 4096
    raw = '{"answer":"HTTPS [2]","abstain":false,"citations":[1]}'
    calls = []

    def generate(path, payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"done": True, "response": raw}
        assert "HTTPS [2]" in payload["prompt"]
        assert "CitationMismatch" in payload["prompt"]
        assert payload["format"]["properties"]["citations"]["items"]["enum"] == [1]
        return {"done": True, "response": '{"answer":"HTTPS","abstain":false,"citations":[1]}'}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    result, _, retried, _ = chat._generate("Which protocol?", [{"text": "HTTPS is used."}])
    assert retried and result["answer"] == "HTTPS"
    attempts = result["generation_attempts"]
    assert len(attempts) == 2
    assert attempts[0]["raw_response"] == raw
    assert "CitationMismatch" in attempts[0]["error"]
    assert attempts[1]["error"] is None


def test_repeated_citation_mismatch_remains_an_error_with_both_attempts(monkeypatch):
    from rag_chat import GenerationError

    chat = RagChat.__new__(RagChat)
    chat.model, chat.num_ctx = "local", 4096
    raw = '{"answer":"HTTPS [2]","abstain":false,"citations":[1]}'
    calls = []

    def generate(path, payload):
        calls.append(payload)
        return {"done": True, "response": raw}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    with pytest.raises(GenerationError, match="CitationMismatch") as error:
        chat._generate("Which protocol?", [{"text": "HTTPS is used."}])
    assert len(calls) == 2
    assert [attempt["raw_response"] for attempt in error.value.attempts] == [raw, raw]
    assert all("CitationMismatch" in attempt["error"] for attempt in error.value.attempts)


def test_failed_revision_keeps_initial_and_revision_generation_diagnostics(monkeypatch):
    from rag_chat import GenerationError

    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="Offline access is possible.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])

    def generate(path, payload):
        prompt = payload["prompt"]
        if "Select numbered sentences" in prompt:
            answer = {"evidence": [1]}
        elif "For every distinct statement" in prompt:
            answer = {"aspects": [{"requested": "offline", "satisfied": True, "reason": "Quoted"}]}
        elif "strict reviewer" in prompt:
            answer = {"aspects": [{"requested": "online", "satisfied": False, "reason": "Missing"}]}
        elif "A previous answer failed review." in prompt:
            answer = {"answer": "Offline [2]", "abstain": False, "citations": [1]}
        else:
            answer = {"answer": "Offline access is possible.", "abstain": False, "citations": [1]}
        return {"done": True, "response": json.dumps(answer)}

    monkeypatch.setattr("rag_chat.ollama_post", generate)
    with pytest.raises(GenerationError) as error:
        chat.ask("Compare the separate online and offline requirements.")
    assert [attempt["phase"] for attempt in error.value.attempts] == ["initial", "revision", "revision"]
    assert error.value.attempts[0]["error"] is None
    assert all("CitationMismatch" in attempt["error"] for attempt in error.value.attempts[1:])


def test_selected_sentence_preserves_original_misspelling(monkeypatch):
    chat = RagChat.__new__(RagChat)
    chat.model, chat.top_k, chat.num_ctx, chat.lexical_index, chat.page_reader = "local", 1, 4096, None, None
    doc = SimpleNamespace(id="1", page_content="Testing uses 1,000 measurments.",
                          metadata={"source": "doc.pdf", "page": 0})
    chat.store = SimpleNamespace(similarity_search_with_score=lambda q, k: [(doc, 0.1)])
    monkeypatch.setattr("rag_chat.named_identifiers", lambda *args: [])
    answers = iter([
        {"done": True, "response": '{"answer":"1,000","abstain":false,"citations":[1]}'},
        {"done": True, "response": '{"evidence":[1]}'},
        {"done": True, "response": '{"aspects":[{"requested":"count","satisfied":true,"reason":"Quoted"}]}'},
        {"done": True, "response": '{"aspects":[{"requested":"count","satisfied":true,"reason":"Quoted"}]}'},
    ])
    monkeypatch.setattr("rag_chat.ollama_post", lambda *args: next(answers))
    result = chat.ask("How many measurements?")
    assert result["citations"][0]["supporting_quote"] == "Testing uses 1,000 measurments."


def test_local_web_chat_and_origin_rejection():
    chat = SimpleNamespace(ask=lambda question: {"answer": question, "abstained": False, "citations": []})
    server = HTTPServer(("127.0.0.1", 0), handler_for(chat, 0))
    port = server.server_address[1]
    server.RequestHandlerClass = handler_for(chat, port)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(url + "/") as response:
            assert "Lokal RAG-chatt" in response.read().decode("utf-8")
        def request(origin):
            return urllib.request.Request(
                url + "/api/chat", data=b'{"question":"hello"}',
                headers={"Content-Type": "application/json", "Origin": origin},
            )
        with urllib.request.urlopen(request(url)) as response:
            assert json.load(response)["answer"] == "hello"
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request("http://example.com"))
        assert error.value.code == 403
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
