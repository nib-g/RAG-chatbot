"""Freeze and evaluate local Chroma retrieval with manual relevance labels.

Workflow: ``prepare`` stores the top-k Chroma candidates for fixed questions
in a snapshot JSON with unlabeled ``relevant`` fields; the candidates are then
labeled (directly in the JSON or via ``export-labels``/``import-labels`` CSV
round trip); ``report`` computes precision, recall and MRR within the labeled
candidate pool; ``compare`` reranks the same pool with a local GTE reranker
and compares the metrics. Output files are never overwritten.
"""
import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parent
# Fixed evaluation questions per dataset; keys are the valid --dataset choices.
QUESTIONS = {
    "rag": [
        "Vad innebär chunking i RAG?",
        "Vad är embeddings?",
        "Hur fungerar Chroma?",
        "Vad är skillnaden mellan fixed-length chunking och sentence-based chunking?",
    ],
    "requirements": [
        "What storage limit is specified for the application?",
        "What does the requirement say about the number of concurrent users and maximum response time?",
        "Which protocol is required for the connection between the Web API and the programs?",
        "Must the campus map cover the central train station of Eindhoven?",
    ],
}


def prepare(dataset: str, output: Path, top_k: int) -> None:
    """Retrieve candidates for each question in ``QUESTIONS`` and save a snapshot.

    Opens the existing persistent Chroma index for the dataset (the
    requirements index from ``requirements_index_path`` or ``chroma_db``) with
    the local embedding model in offline mode and runs
    ``similarity_search_with_score`` per question.

    The snapshot JSON contains ``dataset``, ``database``, ``embedding_model``,
    ``retriever``, ``requested_candidates``, ``created_utc``,
    ``label_instructions`` and ``questions``: a list of ``{"question",
    "candidates"}`` where each candidate has ``rank`` (1-based), ``id``,
    ``source``, ``page`` (1-based), ``distance``, ``text`` and
    ``relevant`` (``None``, to be labeled 0 or 1).

    Args:
        dataset: Dataset key in ``QUESTIONS`` and ``rag_datasets.DATASETS``.
        output: Path of the snapshot JSON to create.
        top_k: Number of candidates per question; at least 3.

    Raises:
        ValueError: If ``top_k`` < 3, fewer than three candidates are found,
            or a candidate lacks ID, source or page metadata.
        FileExistsError: If ``output`` already exists.
        FileNotFoundError: If the PDF, the completed requirements index or
            the Chroma database is missing.
    """
    if top_k < 3:
        raise ValueError("Antalet kandidater måste vara minst 3.")
    if output.exists():
        raise FileExistsError(f"Filen finns redan och skrivs inte över: {output}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    from chromadb.config import Settings
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    from rag_datasets import DATASETS, EMBEDDING_MODEL, requirements_index_path

    pdf = WORKSPACE / DATASETS[dataset]["pdf"]
    if not pdf.is_file():
        raise FileNotFoundError(f"Dataset saknas: {pdf}")
    if dataset == "requirements":
        db_path = requirements_index_path(WORKSPACE, pdf)
        if not (db_path / "index-complete").is_file():
            raise FileNotFoundError(f"Ett färdigt requirements-index saknas: {db_path}")
    else:
        db_path = WORKSPACE / "chroma_db"
    if not (db_path / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"Chroma-databasen saknas: {db_path}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, model_kwargs={"local_files_only": True}
    )
    store = Chroma(
        persist_directory=str(db_path),
        embedding_function=embeddings,
        client_settings=Settings(anonymized_telemetry=False),
    )

    results = []
    for question in QUESTIONS[dataset]:
        documents = store.similarity_search_with_score(question, k=top_k)
        if len(documents) < 3:
            raise ValueError(f"Färre än tre kandidater hittades för: {question}")
        candidates = []
        for rank, (doc, distance) in enumerate(documents, 1):
            source, page = doc.metadata.get("source"), doc.metadata.get("page")
            if not doc.id or not isinstance(source, str) or not isinstance(page, int):
                raise ValueError(f"Kandidaten saknar ID, källa eller sidnummer: {question}")
            candidates.append({
                "rank": rank,
                "id": doc.id,
                "source": source,
                "page": page + 1,
                "distance": float(distance),
                "text": doc.page_content,
                "relevant": None,
            })
        results.append({"question": question, "candidates": candidates})

    snapshot = {
        "dataset": dataset,
        "database": db_path.name,
        "embedding_model": EMBEDDING_MODEL,
        "retriever": "Chroma similarity_search_with_score",
        "requested_candidates": top_k,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "label_instructions": (
            "Ange 1 om texten innehåller användbar evidens för frågan, även delvis; "
            "annars 0. Lämna inte null. Granska varje fråga självständigt."
        ),
        "questions": results,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(snapshot, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Skapade {output}: {len(results)} frågor med omärkta kandidater.")


def summarize(snapshot: dict, k: int) -> dict:
    """Score only the labeled candidate pool; missing positives are tracked separately.

    Every candidate must be labeled ``relevant`` 0 or 1 and ranks must be
    1..n in list order. Recall and reciprocal rank are relative to the
    labeled candidates, not the whole database; questions without any
    relevant candidate are excluded from the recall and MRR means and counted
    in ``questions_without_labeled_evidence``.

    Args:
        snapshot: A snapshot dict as written by ``prepare`` with all labels set.
        k: Cutoff rank; every question needs at least ``k`` candidates.

    Returns:
        A dict with ``k``, ``questions``,
        ``questions_without_labeled_evidence``, ``mean_precision_at_k``,
        ``mean_pool_recall_at_k`` and ``mrr_within_pool`` (``None`` when no
        question has a relevant candidate) and ``per_question`` rows with
        ``question``, ``precision_at_k``, ``pool_recall_at_k``,
        ``reciprocal_rank`` and ``relevant_in_pool``.

    Raises:
        ValueError: If questions are missing, ``k`` < 1, a question has too
            few candidates, ranks are invalid or a label is not 0/1.
    """
    questions = snapshot.get("questions")
    if not isinstance(questions, list) or not questions or k < 1:
        raise ValueError("Rapporten behöver frågor och ett positivt k.")
    per_question = []
    for item in questions:
        question = item.get("question")
        candidates = item.get("candidates")
        if not isinstance(question, str) or not isinstance(candidates, list) or len(candidates) < k:
            raise ValueError("Ogiltig fråga eller för få kandidater för valt k.")
        if any(c.get("rank") != rank for rank, c in enumerate(candidates, 1)):
            raise ValueError(f"Ogiltig eller ändrad rangordning för: {question}")
        labels = [candidate.get("relevant") for candidate in candidates]
        if any(type(label) is not int or label not in (0, 1) for label in labels):
            raise ValueError(f"Alla kandidater måste märkas med 0 eller 1: {question}")

        relevant_total = sum(labels)
        first = next((rank for rank, label in enumerate(labels, 1) if label), None)
        per_question.append({
            "question": question,
            "precision_at_k": sum(labels[:k]) / k,
            "pool_recall_at_k": sum(labels[:k]) / relevant_total if relevant_total else None,
            "reciprocal_rank": 1 / first if first is not None else None,
            "relevant_in_pool": relevant_total,
        })

    with_positives = [row for row in per_question if row["relevant_in_pool"]]
    return {
        "k": k,
        "questions": len(per_question),
        "questions_without_labeled_evidence": len(per_question) - len(with_positives),
        "mean_precision_at_k": sum(row["precision_at_k"] for row in per_question) / len(per_question),
        "mean_pool_recall_at_k": (
            sum(row["pool_recall_at_k"] for row in with_positives) / len(with_positives)
            if with_positives else None
        ),
        "mrr_within_pool": (
            sum(row["reciprocal_rank"] for row in with_positives) / len(with_positives)
            if with_positives else None
        ),
        "per_question": per_question,
    }


# Column order of the blind labeling CSV (export_labels / import_labels).
LABEL_FIELDS = (
    "question_no", "question", "rank", "page", "candidate_id", "text",
    "expert_relevant", "notes", "reviewer", "review_date",
)


def export_labels(snapshot_path: Path, output: Path) -> None:
    """Write a blind labeling CSV: existing (AI) labels are deliberately left out.

    One UTF-8 (with BOM) row per candidate with the columns ``LABEL_FIELDS``;
    ``question_no``, ``question``, ``rank``, ``page``, ``candidate_id`` and
    ``text`` are filled, while ``expert_relevant``, ``notes``, ``reviewer``
    and ``review_date`` are left for the expert.

    Args:
        snapshot_path: Path to a snapshot JSON written by ``prepare``.
        output: Path of the CSV to create.

    Raises:
        FileExistsError: If ``output`` already exists.
    """
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    rows = 0
    with output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, LABEL_FIELDS)
        writer.writeheader()
        for no, item in enumerate(snapshot["questions"], 1):
            for candidate in item["candidates"]:
                writer.writerow({
                    "question_no": no, "question": item["question"],
                    "rank": candidate["rank"], "page": candidate["page"],
                    "candidate_id": candidate["id"], "text": candidate["text"],
                })
                rows += 1
    print(f"Sparade {output} ({rows} utdrag, utan tidigare etiketter).")


def import_labels(
    snapshot_path: Path, labels_path: Path, output: Path, reviewer_role: str = "developer"
) -> dict:
    """Copy the snapshot with reviewer labels in `relevant`; earlier labels move to `ai_relevant`.

    CSV rows are matched to candidates by position and checked by
    ``candidate_id`` and question text. For each candidate the previous
    ``relevant`` value is stored in ``ai_relevant``, ``relevant`` becomes the
    reviewer's ``expert_relevant`` (0/1) and ``expert_notes`` the CSV notes.
    A top-level ``labeling`` dict records ``labeled_by`` (``reviewer_role``),
    ``reviewers``, paths and SHA-256 hashes of the CSV and input snapshot,
    ``previous_labels`` (the earlier ``labeling`` value) and
    ``agreement_with_previous``. Disagreements are also printed.

    Args:
        snapshot_path: Path to the snapshot JSON (labeled or not).
        labels_path: Path to the completed labeling CSV (``LABEL_FIELDS``).
        output: Path of the labeled snapshot JSON to create.
        reviewer_role: Who labeled, recorded as ``labeled_by``; for example
            ``"developer"`` or ``"independent domain expert"``.

    Returns:
        The agreement dict: ``compared`` (candidates with a previous 0/1
        label), ``agree``, ``rate`` (``None`` if nothing was compared) and
        ``disagreements`` (``question_no``, ``rank``, ``page``, ``ai``,
        ``expert``).

    Raises:
        ValueError: If the row count, a candidate ID or a question does not
            match, or ``expert_relevant`` is not ``"0"`` or ``"1"``.
        FileExistsError: If ``output`` already exists.
    """
    snapshot_bytes = snapshot_path.read_bytes()
    snapshot = json.loads(snapshot_bytes)
    labels_bytes = labels_path.read_bytes()
    # Excel often appends fully empty rows (",,,,") when saving; ignore them.
    rows = [
        row for row in csv.DictReader(io.StringIO(labels_bytes.decode("utf-8-sig")))
        if any((value or "").strip() for value in row.values() if isinstance(value, str))
    ]
    candidates = [
        (no, item, candidate)
        for no, item in enumerate(snapshot["questions"], 1)
        for candidate in item["candidates"]
    ]
    if len(rows) != len(candidates):
        raise ValueError(f"CSV har {len(rows)} rader men underlaget {len(candidates)} utdrag.")

    agree = compared = 0
    disagreements = []
    for row, (no, item, candidate) in zip(rows, candidates):
        where = f"Fråga {no}, rang {candidate['rank']}"
        if row["candidate_id"].strip() != candidate["id"] or row["question"].strip() != item["question"].strip():
            raise ValueError(f"{where}: raden matchar inte underlaget (ändrad ordning?).")
        raw = row["expert_relevant"].strip()
        if raw not in ("0", "1"):
            raise ValueError(f"{where}: expert_relevant måste vara 0 eller 1, inte {raw!r}.")
        expert = int(raw)
        previous = candidate.get("relevant")
        candidate["ai_relevant"] = previous
        candidate["relevant"] = expert
        candidate["expert_notes"] = row["notes"].strip()
        if previous in (0, 1):
            compared += 1
            if previous == expert:
                agree += 1
            else:
                disagreements.append({
                    "question_no": no, "rank": candidate["rank"], "page": candidate["page"],
                    "ai": previous, "expert": expert,
                })

    reviewers = sorted({row["reviewer"].strip() for row in rows if row["reviewer"].strip()})
    agreement = {
        "compared": compared, "agree": agree,
        "rate": agree / compared if compared else None,
        "disagreements": disagreements,
    }
    snapshot["labeling"] = {
        "labeled_by": reviewer_role, "reviewers": reviewers,
        "labels_file": str(labels_path.resolve()),
        "labels_sha256": hashlib.sha256(labels_bytes).hexdigest(),
        "snapshot_file": str(snapshot_path.resolve()),
        "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "previous_labels": snapshot.get("labeling"),
        "agreement_with_previous": agreement,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(snapshot, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Sparade {output}")
    if compared:
        print(f"Överensstämmelse med tidigare etiketter: {agree}/{compared}.")
        for d in disagreements:
            print(f"  Fråga {d['question_no']}, rang {d['rank']} (s. {d['page']}): AI {d['ai']}, expert {d['expert']}")
    return agreement


def compare_rankings(snapshot: dict, scores: list[float], k: int) -> dict:
    """Rerank each question's candidate pool by reranker score and compare metrics.

    The snapshot is not modified; a deep copy is sorted per question by
    descending score and re-ranked, keeping the original rank in
    ``retrieval_rank``. Both orders are scored with ``summarize``.

    Args:
        snapshot: A fully labeled snapshot dict.
        scores: One reranker score per candidate, in snapshot order
            (questions, then candidates).
        k: Cutoff rank passed to ``summarize``.

    Returns:
        A dict with ``baseline`` and ``reranked`` (``summarize`` results) and
        ``rankings``: per question, the candidates in reranked order with
        ``id``, ``source``, ``page``, ``retrieval_rank``, ``reranker_rank``,
        ``reranker_score`` and ``relevant``.

    Raises:
        ValueError: If the number of scores does not match the candidates,
            a score is not finite, or ``summarize`` rejects the snapshot.
    """
    baseline = summarize(snapshot, k)
    reranked = copy.deepcopy(snapshot)
    candidate_count = sum(len(item["candidates"]) for item in reranked["questions"])
    if len(scores) != candidate_count or not all(math.isfinite(score) for score in scores):
        raise ValueError("Rerankerns poäng måste vara ändliga och matcha alla kandidater.")

    offset = 0
    rankings = []
    for item in reranked["questions"]:
        candidates = item["candidates"]
        count = len(candidates)
        for candidate, score in zip(candidates, scores[offset:offset + count]):
            candidate["retrieval_rank"] = candidate["rank"]
            candidate["reranker_score"] = score
        offset += count
        candidates.sort(key=lambda candidate: candidate["reranker_score"], reverse=True)
        for rank, candidate in enumerate(candidates, 1):
            candidate["rank"] = rank
        rankings.append({
            "question": item["question"],
            "candidates": [
                {
                    "id": candidate["id"],
                    "source": candidate["source"],
                    "page": candidate["page"],
                    "retrieval_rank": candidate["retrieval_rank"],
                    "reranker_rank": candidate["rank"],
                    "reranker_score": candidate["reranker_score"],
                    "relevant": candidate["relevant"],
                }
                for candidate in candidates
            ],
        })

    return {
        "baseline": baseline,
        "reranked": summarize(reranked, k),
        "rankings": rankings,
    }


def main() -> None:
    """Command line entry point.

    Subcommands:
        prepare --dataset {rag,requirements} --output OUT [--top-k N]: Write
            an unlabeled snapshot JSON ``OUT`` (see ``prepare``; default 10
            candidates).
        report FILE [--k K]: Read a labeled snapshot JSON and print the
            ``summarize`` metrics as JSON (default k 3); no file is written.
        compare FILE --output OUT [--k K]: Read a labeled snapshot JSON, score
            every (question, candidate text) pair offline with
            ``Alibaba-NLP/gte-multilingual-reranker-base`` via
            ``test_gte.score_pairs`` and write ``OUT`` with the
            ``compare_rankings`` result plus ``dataset``, ``snapshot``,
            ``snapshot_sha256``, ``labeling``, ``reranker``,
            ``torch_version``, ``transformers_version``,
            ``candidate_pool_only`` and ``created_utc``.
        export-labels FILE --output CSV: Write a blind labeling CSV (see
            ``export_labels``).
        import-labels FILE LABELS --output OUT: Write a snapshot JSON with
            the expert labels from the CSV ``LABELS`` (see ``import_labels``).

    Raises:
        FileExistsError: If an output file already exists.
        ValueError: If a snapshot or label file is invalid.
    """
    parser = argparse.ArgumentParser(description="Frys och utvärdera lokala Chroma-sökningar.")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare", help="Hämta kandidater för manuell märkning.")
    create.add_argument("--dataset", choices=tuple(QUESTIONS), required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--top-k", type=int, default=10)
    report = commands.add_parser("report", help="Beräkna mått från manuellt märkta kandidater.")
    report.add_argument("file", type=Path)
    report.add_argument("--k", type=int, default=3)
    compare = commands.add_parser("compare", help="Jämför retrieval med lokal GTE-reranking.")
    compare.add_argument("file", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--k", type=int, default=3)
    export = commands.add_parser("export-labels", help="Skapa en blind CSV för manuell relevansmärkning.")
    export.add_argument("file", type=Path)
    export.add_argument("--output", type=Path, required=True)
    load = commands.add_parser("import-labels", help="Läs in expertens relevansmärkning till en ny JSON.")
    load.add_argument("file", type=Path)
    load.add_argument("labels", type=Path)
    load.add_argument("--output", type=Path, required=True)
    load.add_argument(
        "--reviewer-role", default="developer",
        help='Vem som märkte, t.ex. "developer" eller "independent domain expert".',
    )
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.dataset, args.output, args.top_k)
    elif args.command == "export-labels":
        export_labels(args.file, args.output)
    elif args.command == "import-labels":
        import_labels(args.file, args.labels, args.output, args.reviewer_role)
    elif args.command == "report":
        with args.file.open(encoding="utf-8") as file:
            snapshot = json.load(file)
        print(json.dumps(summarize(snapshot, args.k), ensure_ascii=False, indent=2))
        print(
            "\nRecall och MRR gäller endast den märkta kandidatpoolen, "
            "inte hela databasen. Frågor utan märkt evidens redovisas separat."
        )
    else:
        if args.output.exists():
            raise FileExistsError(f"Filen finns redan och skrivs inte över: {args.output}")
        source = args.file.read_bytes()
        snapshot = json.loads(source)
        summarize(snapshot, args.k)
        pairs = [
            (item["question"], candidate["text"])
            for item in snapshot["questions"]
            for candidate in item["candidates"]
        ]
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        import transformers
        from test_gte import score_pairs

        model = "Alibaba-NLP/gte-multilingual-reranker-base"
        scores = score_pairs(model, pairs, custom_model=True)
        result = compare_rankings(snapshot, scores, args.k)
        result.update({
            "dataset": snapshot.get("dataset"),
            "snapshot": args.file.name,
            "snapshot_sha256": hashlib.sha256(source).hexdigest(),
            "labeling": snapshot.get("labeling"),
            "reranker": model,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "candidate_pool_only": True,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        })
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
            file.write("\n")
        print(f"Jämförelsen sparades i {args.output}")
        print(json.dumps(
            {"baseline": result["baseline"], "reranked": result["reranked"]},
            ensure_ascii=False, indent=2,
        ))


if __name__ == "__main__":
    main()
