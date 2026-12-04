"""End-to-end evaluation of the local RAG chat against a separate test set.

The module runs every question of a JSON test set through ``RagChat`` (which
uses a local Ollama model), records answers, citations, errors, timings and
resource usage in a result JSON file, and supports a manual review round trip:
the result can be exported to a CSV for a domain expert reviewer and the completed CSV
can be imported back into a new result JSON. Output files are never
overwritten; they are opened in exclusive-create mode.

Run ``python rag_evaluate.py --help`` for the command line interface; see
``main`` for the subcommands.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import statistics
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import psutil

from rag_chat import GenerationError, OLLAMA_URL, RagChat, WORKSPACE


def sha256(path):
    """Return the hex SHA-256 digest of the file at ``path`` (a ``Path``)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ollama_get(path):
    """Send a GET request to the local Ollama HTTP API and decode the JSON reply.

    Args:
        path: API path appended to ``OLLAMA_URL``, e.g. ``"/api/tags"``.

    Returns:
        The decoded JSON response.

    Raises:
        urllib.error.URLError: If Ollama cannot be reached (10 second timeout).
        json.JSONDecodeError: If the response is not valid JSON.
    """
    with urllib.request.urlopen(OLLAMA_URL + path, timeout=10) as response:
        return json.load(response)


class ResourceSampler:
    """Sample host and Python process usage; Ollama is a separate process.

    Used as a context manager: entering starts a daemon thread that every
    0.5 seconds records host-wide CPU percent and used memory as well as the
    CPU percent and RSS of the current Python process; exiting stops the
    thread. Ollama runs in its own process, so its usage is only included in
    the host-wide figures.

    Attributes:
        samples: List of sample dicts with the keys ``system_cpu_percent``,
            ``system_memory_used_bytes``, ``python_cpu_percent`` and
            ``python_rss_bytes``.
        stop_event: Event that tells the sampling thread to stop.
        thread: The background sampling thread.
    """
    def __init__(self):
        """Prepare an empty sample list and an unstarted sampling thread."""
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        """Append one sample every 0.5 seconds until ``stop_event`` is set.

        The first CPU percent calls only prime psutil's counters; they are not
        stored.
        """
        process = psutil.Process()
        psutil.cpu_percent(interval=None)
        process.cpu_percent(interval=None)
        while not self.stop_event.wait(0.5):
            self.samples.append({
                "system_cpu_percent": psutil.cpu_percent(interval=None),
                "system_memory_used_bytes": psutil.virtual_memory().used,
                "python_cpu_percent": process.cpu_percent(interval=None),
                "python_rss_bytes": process.memory_info().rss,
            })

    def __enter__(self):
        """Start the sampling thread and return the sampler."""
        self.thread.start()
        return self

    def __exit__(self, *args):
        """Stop the sampling thread and wait for it; exceptions are not suppressed."""
        self.stop_event.set()
        self.thread.join()

    def summary(self):
        """Aggregate the collected samples.

        Returns:
            ``{"sample_count": 0}`` if nothing was sampled; otherwise a dict
            with ``sample_count``, ``system_cpu_percent_mean``,
            ``system_cpu_percent_peak``, ``system_memory_used_bytes_peak``,
            ``python_cpu_percent_peak`` and ``python_rss_bytes_peak``.
        """
        if not self.samples:
            return {"sample_count": 0}
        return {
            "sample_count": len(self.samples),
            "system_cpu_percent_mean": statistics.mean(s["system_cpu_percent"] for s in self.samples),
            "system_cpu_percent_peak": max(s["system_cpu_percent"] for s in self.samples),
            "system_memory_used_bytes_peak": max(s["system_memory_used_bytes"] for s in self.samples),
            "python_cpu_percent_peak": max(s["python_cpu_percent"] for s in self.samples),
            "python_rss_bytes_peak": max(s["python_rss_bytes"] for s in self.samples),
        }


def validate_set(data):
    """Reject testsets that do not match the currently configured PDF.

    The test set must name a known dataset (``"requirements"`` or ``"rag"``)
    whose configured PDF in ``rag_datasets.DATASETS`` equals ``source_file``
    and whose SHA-256 equals ``source_sha256``. Each question entry must have
    a non-empty, unique ``question`` string, a boolean ``answerable``, a string
    ``reference_answer`` and a ``sources`` list that is non-empty exactly when
    the question is answerable; every source needs an integer ``page`` >= 1.

    Args:
        data: The parsed test set JSON (dict).

    Returns:
        The list of question dicts from ``data["questions"]``.

    Raises:
        ValueError: If any of the checks above fails.
        FileNotFoundError: If the configured PDF does not exist.
    """
    if data.get("dataset") not in ("requirements", "rag"):
        raise ValueError("Testsetet saknar ett giltigt dataset.")
    from rag_datasets import DATASETS
    expected_pdf = DATASETS[data["dataset"]]["pdf"]
    if data.get("source_file") != expected_pdf or sha256(WORKSPACE / expected_pdf) != data.get("source_sha256"):
        raise ValueError("Testsetets PDF eller SHA-256 matchar inte aktuellt dataset.")
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Testsetet saknar frågor.")
    seen = set()
    for item in questions:
        question = item.get("question")
        sources = item.get("sources")
        if not isinstance(question, str) or not question.strip() or question in seen:
            raise ValueError("Tom eller upprepad fråga i testsetet.")
        seen.add(question)
        if type(item.get("answerable")) is not bool or not isinstance(item.get("reference_answer"), str):
            raise ValueError(f"Ogiltigt referenssvar eller answerable: {question}")
        if not isinstance(sources, list) or bool(sources) != item["answerable"]:
            raise ValueError(f"Ogiltiga referenskällor: {question}")
        if any(type(s.get("page")) is not int or s["page"] < 1 for s in sources):
            raise ValueError(f"Ogiltigt referenssidnummer: {question}")
    return questions


def run(test_path, output, model, top_k, num_ctx, retrieval="hybrid"):
    """Answer every test question with ``RagChat`` and save a result JSON.

    The test set is validated with ``validate_set`` and the model must be
    installed in Ollama (``/api/tags``). Each question is passed to
    ``RagChat.ask`` while ``ResourceSampler`` records resource usage.
    ``ValueError``, ``RuntimeError`` and ``OSError`` raised by a single
    question are recorded as that question's ``error`` and the run continues.
    Afterwards the report is written and summarized with ``show_report``.

    The output JSON contains run metadata (``created_utc``, ``test_file``,
    ``test_sha256``, ``test_status``, ``dataset``, ``source_sha256``,
    ``index``, ``model``, ``model_digest``, ``ollama_running_models_before``,
    ``top_k``, ``num_ctx``, ``retrieval``, ``answer_verification``,
    ``query_planning``, ``temperature``, ``think``, ``chat_code_sha256``,
    platform/CPU/memory information, ``package_versions``,
    ``initialization_seconds``, ``resources``, ``resource_notes``) and a
    ``results`` list with one entry per question: ``question``,
    ``expected_answerable``, ``reference_answer``, ``reference_sources``,
    ``response`` (the ``RagChat.ask`` result or ``None``), ``error``,
    ``error_details`` (generation attempts for ``GenerationError``),
    ``elapsed_seconds``, ``reference_page_hit`` (whether any cited page equals
    a reference page; ``None`` for unanswerable questions or failures),
    ``ollama_running_models`` and an empty ``human_review``
    (``answer_correct``, ``citations_support_answer``, ``notes``).

    Args:
        test_path: Path to the test set JSON.
        output: Path of the result JSON to create.
        model: Ollama model name, e.g. ``"gemma4:e2b"``.
        top_k: Number of excerpts retrieved per question.
        num_ctx: Ollama context window size.
        retrieval: ``"hybrid"`` (with LLM query planning) or ``"dense"``.

    Raises:
        FileExistsError: If ``output`` already exists.
        ValueError: If the test set is invalid or the model is not installed.
        urllib.error.URLError: If Ollama cannot be reached.
    """
    if output.exists():
        raise FileExistsError(f"Utfilen finns redan: {output}")
    test_bytes = test_path.read_bytes()
    test_sha256 = hashlib.sha256(test_bytes).hexdigest()
    chat_code_sha256 = sha256(WORKSPACE / "rag_chat.py")
    data = json.loads(test_bytes)
    questions = validate_set(data)
    models = ollama_get("/api/tags").get("models", [])
    matching = [m for m in models if m.get("name") == model or m.get("model") == model]
    if not matching:
        raise ValueError(f"Modellen finns inte lokalt i Ollama: {model}")
    running_before = ollama_get("/api/ps").get("models", [])
    results = []
    with ResourceSampler() as sampler:
        start = time.perf_counter()
        chat = RagChat(data["dataset"], model, top_k, num_ctx, retrieval)
        initialization_seconds = time.perf_counter() - start
        for i, item in enumerate(questions, 1):
            print(f"Fråga {i}/{len(questions)}", flush=True)
            question_started = time.perf_counter()
            error_details = None
            try:
                answer = chat.ask(item["question"])
                error = None
            except (ValueError, RuntimeError, OSError) as exc:
                answer = None
                error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, GenerationError):
                    error_details = {
                        "generation_attempts": exc.attempts,
                        "generation_retried": any(attempt["attempt"] == 2 for attempt in exc.attempts),
                    }
                print(f"Fel vid fråga {i}: {error}", flush=True)
            running = ollama_get("/api/ps").get("models", [])
            results.append({
                "question": item["question"],
                "expected_answerable": item["answerable"],
                "reference_answer": item["reference_answer"],
                "reference_sources": item["sources"],
                "response": answer,
                "error": error,
                "error_details": error_details,
                "elapsed_seconds": time.perf_counter() - question_started,
                "reference_page_hit": any(
                    source["page"] == ref["page"]
                    for source in answer["citations"] for ref in item["sources"]
                ) if item["answerable"] and answer else None,
                "ollama_running_models": running,
                "human_review": {"answer_correct": None, "citations_support_answer": None, "notes": ""},
            })
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_file": str(test_path.resolve()), "test_sha256": test_sha256,
        "test_status": data.get("status", "unspecified"),
        "dataset": data["dataset"], "source_sha256": data["source_sha256"],
        "index": chat.index.name, "model": model, "model_digest": matching[0].get("digest"),
        "ollama_running_models_before": running_before,
        "top_k": top_k, "num_ctx": num_ctx, "retrieval": retrieval,
        "answer_verification": (
            "same Ollama model selects numbered source sentences and checks answer claims and "
            "question aspects; named-scope and numeric literal checks against selected quotes"
        ),
        "query_planning": "same Ollama model" if retrieval == "hybrid" else None,
        "temperature": 0, "think": False,
        "chat_code_sha256": chat_code_sha256,
        "platform": platform.platform(), "python": platform.python_version(),
        "processor": platform.processor(), "logical_cpus": psutil.cpu_count(),
        "system_memory_total_bytes": psutil.virtual_memory().total,
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in (
                "psutil", "chromadb", "langchain-chroma", "langchain-huggingface", "sentence-transformers",
                *(("nltk",) if retrieval == "hybrid" else ()),
            )
        },
        "initialization_seconds": initialization_seconds,
        "resources": sampler.summary(),
        "resource_notes": (
            "System metrics are host-wide, not exclusive to this run; Python RSS excludes Ollama. "
            "Ollama size and size_vram are reported model allocations, not measured peak GPU utilization. "
            "Initialization is included in sampled peaks. First-question latency may include model loading."
        ),
        "results": results,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Sparade {output}")
    show_report(report)


def show_report(report):
    """Separate errors and unreviewed answers from the measured review ratios.

    Prints (in Swedish) the number of questions, completed answers and errors,
    median and p95 response time, abstention counts per expected answerability
    and per ``abstention_reason``, generation and review retries, reference
    page hits, and the human review results. Ratios only count completed or
    actually reviewed entries, so errors and unreviewed answers are not
    counted as failures.

    Args:
        report: A result dict as written by ``run`` or ``import_review``.
    """
    results = report["results"]
    completed = [r for r in results if r["response"] is not None]
    times = sorted(r["response"]["total_seconds"] for r in completed)
    positives = [r for r in completed if r["expected_answerable"]]
    negatives = [r for r in completed if not r["expected_answerable"]]
    reviewed = [r for r in results if type(r["human_review"]["answer_correct"]) is bool]
    answered = [r for r in completed if not r["response"]["abstained"]]
    supported = [r for r in answered if type(r["human_review"]["citations_support_answer"]) is bool]
    print(f"Frågor: {len(results)}; genomförda: {len(completed)}; fel: {len(results) - len(completed)}.")
    if times:
        print(f"Svarstid median: {statistics.median(times):.2f}s; p95: {times[math.ceil(0.95 * len(times)) - 1]:.2f}s.")
    print(f"Avstod på preliminärt obesvarbara: {sum(r['response']['abstained'] for r in negatives)}/{len(negatives)}.")
    print(f"Avstod på preliminärt besvarbara: {sum(r['response']['abstained'] for r in positives)}/{len(positives)}.")
    print(f"Avstod eftersom hänvisning saknades: {sum(r['response']['abstention_reason'] == 'missing_citation' for r in completed)}.")
    print(f"Avstod efter källkontroll: {sum(r['response']['abstention_reason'] == 'verification_failed' for r in completed)}.")
    print(f"Avstod på grund av ogiltigt evidenscitat: {sum(r['response']['abstention_reason'] == 'invalid_evidence' for r in completed)}.")
    print(f"Avstod för ostyrkt systemnamn: {sum(r['response']['abstention_reason'] == 'scope_not_supported' for r in completed)}.")
    print(f"Avstod för ostyrkt tal: {sum(r['response']['abstention_reason'] == 'numeric_support_failed' for r in completed)}.")
    failed_retries = sum(
        bool(r.get("error_details") and r["error_details"]["generation_retried"])
        for r in results if r["response"] is None
    )
    print(f"Genereringen gjordes om efter felaktiga källnummer: {sum(r['response'].get('generation_retried', False) for r in completed) + failed_retries}.")
    print(f"Omförsök efter underkänd svarskontroll: {sum(r['response'].get('review_retry') is not None for r in completed)}.")
    print(f"Angiven källa på referenssida: {sum(r['reference_page_hit'] for r in positives)}/{len(positives)} (bevisar inte sakstöd).")
    print(f"Manuellt bedömda svar: {len(reviewed)}/{len(results)}; korrekta: {sum(r['human_review']['answer_correct'] for r in reviewed)}/{len(reviewed)}.")
    print(f"Manuellt bedömda källstöd för genererade svar: {len(supported)}/{len(answered)}; stöds: {sum(r['human_review']['citations_support_answer'] for r in supported)}/{len(supported)}.")
    print("Mätningar och individuella svar finns i JSON-filen; referenser och etiketter kan vara preliminära.")


# Column order of the manual review CSV (export_review / import_review).
REVIEW_FIELDS = (
    "no", "question", "expected_answerable", "reference_answer", "reference_pages",
    "chat_status", "chat_answer", "citations",
    "answer_correct", "citations_support_answer", "notes", "reviewer", "review_date",
)
# Accepted (lower-cased) review answers; "osäker" and empty mean not decided.
REVIEW_VALUES = {"ja": True, "yes": True, "nej": False, "no": False, "osäker": None, "": None}


def export_review(result_path, output):
    """Write one CSV row per result for a domain expert reviewer; the result JSON is not changed.

    The UTF-8 (with BOM) CSV has the columns ``REVIEW_FIELDS``. Filled
    columns: ``no`` (1-based), ``question``, ``expected_answerable``
    (``ja``/``nej``), ``reference_answer``, ``reference_pages`` (``"; "``
    separated), ``chat_status`` (``Besvarat``, ``Inget svar (<reason>)`` or
    ``Fel``), ``chat_answer`` (the answer or the error text) and
    ``citations`` (one line per citation with excerpt number, PDF page and
    supporting quote or text; empty when the chat abstained or failed). The
    reviewer columns ``answer_correct``, ``citations_support_answer``,
    ``notes``, ``reviewer`` and ``review_date`` are left empty.

    Args:
        result_path: Path to a result JSON written by ``run``.
        output: Path of the CSV to create.

    Raises:
        FileExistsError: If ``output`` already exists.
    """
    report = json.loads(result_path.read_text(encoding="utf-8"))
    with output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, REVIEW_FIELDS)
        writer.writeheader()
        for no, r in enumerate(report["results"], 1):
            response = r["response"]
            if response is None:
                status, answer, citations = "Fel", r["error"], ""
            else:
                status = f"Inget svar ({response['abstention_reason']})" if response["abstained"] else "Besvarat"
                answer = response["answer"]
                citations = "\n".join(
                    f"Utdrag {c['citation_number']}, PDF-sida {c['page']}: {c.get('supporting_quote') or c['text']}"
                    for c in response["citations"]
                ) if not response["abstained"] else ""
            writer.writerow({
                "no": no, "question": r["question"],
                "expected_answerable": "ja" if r["expected_answerable"] else "nej",
                "reference_answer": r["reference_answer"],
                "reference_pages": "; ".join(str(s["page"]) for s in r["reference_sources"]),
                "chat_status": status, "chat_answer": answer, "citations": citations,
            })
    print(f"Sparade {output} ({len(report['results'])} rader).")


def import_review(result_path, review_path, output):
    """Copy a result file and fill human_review from a domain expert's completed review CSV.

    The JSON key stays ``human_review`` for compatibility with existing
    result files; its content is the domain expert reviewer's assessment.
    CSV rows are matched to results by position and checked by question
    text. ``answer_correct`` and ``citations_support_answer`` are mapped via
    ``REVIEW_VALUES`` (``ja``/``yes`` -> True, ``nej``/``no`` -> False,
    ``osäker``/empty -> None). Each result's ``human_review`` becomes a dict
    with these two values, ``uncertain`` (fields marked ``osäker``),
    ``notes``, ``reviewer`` and ``review_date``. A top-level
    ``domain_expert_review_source`` records paths and SHA-256 hashes of the
    review CSV and the input result file. The new report is written to
    ``output`` and summarized with ``show_report``; the input result file is
    not changed.

    Args:
        result_path: Path to a result JSON written by ``run``.
        review_path: Path to the completed review CSV (``REVIEW_FIELDS``).
        output: Path of the result JSON to create.

    Raises:
        ValueError: If the row count or a question does not match, a review
            value is not in ``REVIEW_VALUES``, or ``citations_support_answer``
            is set for a result without a generated answer.
        FileExistsError: If ``output`` already exists.
    """
    result_bytes = result_path.read_bytes()
    report = json.loads(result_bytes)
    review_bytes = review_path.read_bytes()
    # Excel often appends fully empty rows (",,,,") when saving; ignore them.
    rows = [
        row for row in csv.DictReader(io.StringIO(review_bytes.decode("utf-8-sig")))
        if any((value or "").strip() for value in row.values() if isinstance(value, str))
    ]
    if len(rows) != len(report["results"]):
        raise ValueError(f"CSV har {len(rows)} rader men resultatet {len(report['results'])}.")
    for row, r in zip(rows, report["results"]):
        if row["question"].strip() != r["question"].strip():
            raise ValueError(f"Rad {row['no']}: frågan matchar inte resultatfilen.")
        values = {}
        for field in ("answer_correct", "citations_support_answer"):
            raw = row[field].strip().lower()
            if raw not in REVIEW_VALUES:
                raise ValueError(f"Rad {row['no']}: ogiltigt värde i {field}: {row[field]!r}.")
            values[field] = REVIEW_VALUES[raw]
        answered = r["response"] is not None and not r["response"]["abstained"]
        if not answered and values["citations_support_answer"] is not None:
            raise ValueError(f"Rad {row['no']}: citations_support_answer ska vara tomt när inget svar gavs.")
        r["human_review"] = {
            **values,
            "uncertain": [f for f in values if row[f].strip().lower() == "osäker"],
            "notes": row["notes"].strip(),
            "reviewer": row["reviewer"].strip(),
            "review_date": row["review_date"].strip(),
        }
    report["domain_expert_review_source"] = {
        "review_file": str(review_path.resolve()), "review_sha256": hashlib.sha256(review_bytes).hexdigest(),
        "result_file": str(result_path.resolve()), "result_sha256": hashlib.sha256(result_bytes).hexdigest(),
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Sparade {output}")
    show_report(report)


def main():
    """Command line entry point.

    Subcommands:
        run TEST --output OUT [--model M] [--top-k N] [--num-ctx N]
            [--retrieval {hybrid,dense}]: Read the test set JSON ``TEST`` and
            write the result JSON ``OUT`` (see ``run``). Defaults:
            ``gemma4:e2b``, top-k 5, num-ctx 4096, hybrid retrieval.
        report RESULT: Read the result JSON ``RESULT`` and print the summary
            (see ``show_report``); no file is written.
        export-review RESULT --output CSV: Read the result JSON and write a
            review CSV (see ``export_review``).
        import-review RESULT REVIEW --output OUT: Read the result JSON and the
            completed review CSV and write a new result JSON with
            ``human_review`` filled in (see ``import_review``).

    Output files must not already exist.
    """
    parser = argparse.ArgumentParser(description="Lokal RAG-utvärdering med separat testset och manuell granskning.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("test", type=Path)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--model", default="gemma4:e2b")
    run_parser.add_argument("--top-k", type=int, default=5)
    run_parser.add_argument("--num-ctx", type=int, default=4096)
    run_parser.add_argument("--retrieval", choices=("hybrid", "dense"), default="hybrid")
    report_parser = sub.add_parser("report")
    report_parser.add_argument("result", type=Path)
    export_parser = sub.add_parser("export-review")
    export_parser.add_argument("result", type=Path)
    export_parser.add_argument("--output", type=Path, required=True)
    import_parser = sub.add_parser("import-review")
    import_parser.add_argument("result", type=Path)
    import_parser.add_argument("review", type=Path)
    import_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.test, args.output, args.model, args.top_k, args.num_ctx, args.retrieval)
    elif args.command == "export-review":
        export_review(args.result, args.output)
    elif args.command == "import-review":
        import_review(args.result, args.review, args.output)
    else:
        show_report(json.loads(args.result.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
