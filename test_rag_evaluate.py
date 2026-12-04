import json
from types import SimpleNamespace

import pytest

import rag_evaluate


def test_evaluation_records_individual_errors_and_keeps_other_results(tmp_path, monkeypatch, capsys):
    from rag_chat import GenerationError

    questions = [
        {"question": "bad", "answerable": True, "reference_answer": "x", "sources": [{"page": 1}]},
        {"question": "good", "answerable": False, "reference_answer": "unknown", "sources": []},
    ]
    test_file = tmp_path / "test.json"
    test_file.write_text(json.dumps({"dataset": "requirements", "source_sha256": "hash", "questions": questions}), encoding="utf-8")
    output = tmp_path / "result.json"
    monkeypatch.setattr(rag_evaluate, "validate_set", lambda data: data["questions"])
    monkeypatch.setattr(rag_evaluate, "ollama_get", lambda path: {"models": [{"name": "local"}]} if path == "/api/tags" else {"models": []})

    class FakeChat:
        def __init__(self, *args):
            self.index = SimpleNamespace(name="index")

        def ask(self, question):
            if question == "bad":
                raise GenerationError("CitationMismatch: invalid citation", [
                    {"attempt": 1, "phase": "initial", "raw_response": "bad first", "error": "CitationMismatch"},
                    {"attempt": 2, "phase": "initial", "raw_response": "bad retry", "error": "CitationMismatch"},
                ])
            return {"answer": "unknown", "abstained": True, "abstention_reason": "model",
                    "citations": [], "total_seconds": 1.0, "review_retry": {"initial_answer": "guess"}}

    monkeypatch.setattr(rag_evaluate, "RagChat", FakeChat)
    rag_evaluate.run(test_file, output, "local", 5, 4096)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["results"][0]["response"] is None
    assert "invalid citation" in report["results"][0]["error"]
    details = report["results"][0]["error_details"]
    assert details["generation_retried"] is True
    assert [attempt["raw_response"] for attempt in details["generation_attempts"]] == ["bad first", "bad retry"]
    assert report["results"][1]["response"]["abstained"]
    printed = capsys.readouterr().out
    assert "genomförda: 1; fel: 1" in printed
    assert "Omförsök efter underkänd svarskontroll: 1." in printed
    assert "Genereringen gjordes om efter felaktiga källnummer: 1." in printed
    with pytest.raises(FileExistsError):
        rag_evaluate.run(test_file, output, "local", 5, 4096)


def test_review_export_and_import_round_trip(tmp_path, capsys):
    import csv

    def result(question, answerable, response):
        return {"question": question, "expected_answerable": answerable, "reference_answer": "ref",
                "reference_sources": [{"page": 1}] if answerable else [], "response": response,
                "error": None, "error_details": None, "reference_page_hit": True if answerable else None,
                "human_review": {"answer_correct": None, "citations_support_answer": None, "notes": ""}}

    answered = {"answer": "A", "abstained": False, "abstention_reason": None, "total_seconds": 1.0,
                "citations": [{"citation_number": 2, "page": 1, "text": "full", "supporting_quote": "quote"}]}
    abstained = {"answer": "", "abstained": True, "abstention_reason": "model", "total_seconds": 1.0, "citations": []}
    result_file = tmp_path / "result.json"
    result_file.write_text(json.dumps({"results": [result("q1", True, answered), result("q2", False, abstained)]}), encoding="utf-8")
    csv_file = tmp_path / "review.csv"
    rag_evaluate.export_review(result_file, csv_file)
    with csv_file.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["citations"] == "Utdrag 2, PDF-sida 1: quote"
    assert rows[1]["chat_status"] == "Inget svar (model)"

    rows[0].update(answer_correct="ja", citations_support_answer="osäker", notes="n", reviewer="E1", review_date="2026-12-02")
    rows[1].update(answer_correct="Nej", citations_support_answer="")
    with csv_file.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "reviewed.json"
    rag_evaluate.import_review(result_file, csv_file, output)
    reviewed = json.loads(output.read_text(encoding="utf-8"))
    assert reviewed["results"][0]["human_review"] == {
        "answer_correct": True, "citations_support_answer": None, "uncertain": ["citations_support_answer"],
        "notes": "n", "reviewer": "E1", "review_date": "2026-12-02"}
    assert reviewed["results"][1]["human_review"]["answer_correct"] is False
    assert json.loads(result_file.read_text(encoding="utf-8"))["results"][0]["human_review"]["answer_correct"] is None
    assert "Manuellt bedömda svar: 2/2; korrekta: 1/2." in capsys.readouterr().out

    rows[1]["citations_support_answer"] = "ja"
    with csv_file.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="ska vara tomt"):
        rag_evaluate.import_review(result_file, csv_file, tmp_path / "bad.json")
