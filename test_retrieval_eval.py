import pytest

from retrieval_eval import compare_rankings, prepare, summarize


def snapshot(*question_labels):
    return {
        "questions": [
            {
                "question": f"Question {i}",
                "candidates": [
                    {"rank": rank, "relevant": label}
                    for rank, label in enumerate(labels, 1)
                ],
            }
            for i, labels in enumerate(question_labels, 1)
        ]
    }


def test_reports_precision_reciprocal_rank_and_candidate_pool_recall():
    result = summarize(snapshot([0, 1, 0, 1], [1, 0, 0, 0]), k=3)
    assert result["mean_precision_at_k"] == pytest.approx(1 / 3)
    assert result["mrr_within_pool"] == pytest.approx(0.75)
    assert result["mean_pool_recall_at_k"] == pytest.approx(0.75)
    assert result["questions_without_labeled_evidence"] == 0


def test_excludes_empty_pools_from_conditional_mrr_and_recall():
    result = summarize(snapshot([0, 0, 0], [0, 1, 0]), k=3)
    assert result["questions_without_labeled_evidence"] == 1
    assert result["mrr_within_pool"] == 0.5
    assert result["mean_pool_recall_at_k"] == 1
    assert result["mean_precision_at_k"] == pytest.approx(1 / 6)


@pytest.mark.parametrize("label", [None, True, "1", 2])
def test_rejects_missing_or_invalid_labels(label):
    with pytest.raises(ValueError, match="0 eller 1"):
        summarize(snapshot([1, 0, label]), k=3)


def test_rejects_modified_rank_order():
    data = snapshot([1, 0, 0])
    data["questions"][0]["candidates"][0]["rank"] = 2
    with pytest.raises(ValueError, match="rangordning"):
        summarize(data, k=3)


def test_prepare_refuses_to_overwrite_a_snapshot(tmp_path):
    path = tmp_path / "candidates.json"
    path.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare("rag", path, 10)
    assert path.read_text(encoding="utf-8") == "existing"


def test_compare_uses_same_candidates_and_preserves_input():
    data = snapshot([0, 1, 0, 1])
    for candidate in data["questions"][0]["candidates"]:
        candidate.update(id=f"chunk-{candidate['rank']}", source="test.pdf", page=1)
    result = compare_rankings(data, [0.1, 0.9, 0.8, 0.9], k=3)
    assert result["baseline"]["mean_precision_at_k"] == pytest.approx(1 / 3)
    assert result["reranked"]["mean_precision_at_k"] == pytest.approx(2 / 3)
    assert [c["retrieval_rank"] for c in result["rankings"][0]["candidates"]] == [2, 4, 3, 1]
    assert [c["rank"] for c in data["questions"][0]["candidates"]] == [1, 2, 3, 4]
    assert "reranker_score" not in data["questions"][0]["candidates"][0]


@pytest.mark.parametrize("scores", [[0.1, 0.2], [0.1, float("nan"), 0.2]])
def test_compare_rejects_bad_scores(scores):
    with pytest.raises(ValueError, match="poäng"):
        compare_rankings(snapshot([1, 0, 0]), scores, k=3)


def test_compare_rejects_unlabelled_candidates():
    with pytest.raises(ValueError, match="0 eller 1"):
        compare_rankings(snapshot([1, None, 0]), [0.1, 0.2, 0.3], k=3)


def test_label_export_is_blind_and_import_keeps_ai_labels(tmp_path):
    import csv
    import json

    from retrieval_eval import export_labels, import_labels

    source = {"labeling": "AI", "questions": [{"question": "Q", "candidates": [
        {"rank": r, "id": f"c{r}", "page": r, "text": f"t{r}", "relevant": label}
        for r, label in enumerate((1, 0, 1), 1)
    ]}]}
    snapshot_path = tmp_path / "s.json"
    snapshot_path.write_text(json.dumps(source), encoding="utf-8")
    csv_path = tmp_path / "labels.csv"
    export_labels(snapshot_path, csv_path)
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    assert "relevant" not in rows[0] and all(row["expert_relevant"] == "" for row in rows)

    for row, label in zip(rows, ("1", "1", "0")):
        row["expert_relevant"] = label
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        file.write(",,,,,,,,,\r\n,,,,,,,,,\r\n")  # trailing empty rows as saved by Excel

    output = tmp_path / "out.json"
    agreement = import_labels(snapshot_path, csv_path, output)
    assert (agreement["agree"], agreement["compared"]) == (1, 3)
    result = json.loads(output.read_text(encoding="utf-8"))
    assert [c["relevant"] for c in result["questions"][0]["candidates"]] == [1, 1, 0]
    assert [c["ai_relevant"] for c in result["questions"][0]["candidates"]] == [1, 0, 1]
    assert summarize(result, 2)["mean_precision_at_k"] == 1.0

    rows[0]["expert_relevant"] = ""
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="0 eller 1"):
        import_labels(snapshot_path, csv_path, tmp_path / "out2.json")
