"""Hold-out test for the requirements PDF.

The developer must not read the questions before the single evaluation run,
so this script never prints question content; it only prints counts, reasons
for rejected attempts and SHA-256 digests. Three subcommands:

``preregister``
    Writes a JSON file with seed, question count, category split, pass
    thresholds, generator model and SHA-256 of the code and PDF. Written in
    exclusive-create mode and must not be edited afterwards.
``generate``
    Samples PDF pages with the registered seed, lets the generator model write
    one question per page, rejects items that fail automatic checks (quotes
    must occur verbatim on the page, an "unanswerable" question's missing
    detail must not occur anywhere in the PDF, and so on), replaces rejected
    items with the next page in the seeded order, and writes a testset in the
    ``rag_evaluate.py`` format plus a ``.seal.json`` with its SHA-256.
``check``
    Before the run: verifies that code, PDF and testset are unchanged since
    preregistration and sealing.

See RAG_POC_systembeskrivning.md, section 11.2 step 3, for the procedure.
"""
import argparse
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

from rag_chat import WORKSPACE, ollama_post
from rag_datasets import DATASETS
from rag_evaluate import ollama_get, sha256, validate_set

ANSWERING_MODEL = "gemma4:e2b"
# Files whose content must not change between preregistration and the run.
FROZEN_FILES = ("rag_chat.py", "rag_datasets.py", "rag_evaluate.py", "blindtest_generate.py")
CATEGORY_SHARES = (("answerable", 0.60), ("unanswerable_near", 0.25), ("multi_requirement", 0.15))
MIN_PAGE_CHARS = 300
MIN_QUOTE_CHARS = 20
# Longer "missing terms" tend to be generic phrases whose absence proves little.
MAX_MISSING_TERM_WORDS = 3
UNANSWERABLE_REFERENCE = "The PDF does not provide this information."
# Questions must not point at the document layout; the chat does not see pages.
LAYOUT_REFERENCE = re.compile(r"\bpage\b|\bthis (section|text|excerpt|document part)\b", re.IGNORECASE)

PROMPT_HEAD = (
    "You write test questions for a question-answering system over a PDF that collects "
    "software requirements from several different systems. Below is the text of one PDF page.\n\n"
    "PAGE TEXT:\n<<<\n{text}\n>>>\n\n"
)
PROMPT_TAIL = (
    "Write the question the way a user would ask it. Do not mention the page, page numbers "
    "or the layout of the document. Answer with JSON only."
)
PROMPTS = {
    "answerable": PROMPT_HEAD + (
        "Write ONE question about one specific requirement on this page that can be answered "
        "from this page alone. Return JSON with the keys \"question\", \"reference_answer\" "
        "(one or two sentences) and \"supporting_quote\" (10-40 words copied character for "
        "character from the page text, proving the answer). "
    ) + PROMPT_TAIL,
    "unanswerable_near": PROMPT_HEAD + (
        "Write ONE question that sounds like it belongs to the same topic as this page, but asks "
        "for a specific detail (for example a number, version, standard, product, tool or "
        "deadline) that is NOT stated in the text. Return JSON with the keys \"question\" and "
        "\"missing_term\" (the specific name, product, standard, version or unit the question "
        "asks about, at most three words, which does not occur in the page text; not a generic "
        "phrase such as 'number of days'). "
    ) + PROMPT_TAIL,
    "multi_requirement": PROMPT_HEAD + (
        "Write ONE question whose answer needs TWO different requirements on this page (for "
        "example two limits, or two conditions that apply together). Return JSON with the keys "
        "\"question\", \"reference_answer\" (one to three sentences) and \"supporting_quotes\" "
        "(a list of exactly two different quotes of 10-40 words each, copied character for "
        "character from the page text, one per requirement). "
    ) + PROMPT_TAIL,
}


def normalize(text):
    """Collapse whitespace and case-fold, so PDF line breaks do not break quote matching."""
    return " ".join(text.split()).casefold()


def read_pages(pdf_path):
    """Return the extracted text of every page, extracted the same way as the index."""
    return [page.extract_text() or "" for page in PdfReader(pdf_path).pages]


def category_plan(count, rng):
    """Return ``count`` category names split by ``CATEGORY_SHARES``, in seeded random order.

    The last category gets the remainder so the total is always ``count``.
    """
    plan = []
    for name, share in CATEGORY_SHARES[:-1]:
        plan += [name] * round(count * share)
    plan += [CATEGORY_SHARES[-1][0]] * (count - len(plan))
    rng.shuffle(plan)
    return plan


def page_order(pages, rng):
    """Return 0-based indexes of pages with at least ``MIN_PAGE_CHARS`` characters, shuffled."""
    eligible = [i for i, text in enumerate(pages) if len(text.strip()) >= MIN_PAGE_CHARS]
    rng.shuffle(eligible)
    return eligible


def quote_ok(quote, page_norm):
    """Return True if ``quote`` is a long enough string occurring verbatim on the page."""
    return isinstance(quote, str) and len(quote.strip()) >= MIN_QUOTE_CHARS and normalize(quote) in page_norm


def check_item(category, item, page_number, page_text, corpus_norm, seen):
    """Validate one generated item and convert it to a testset question.

    Args:
        category: One of the ``CATEGORY_SHARES`` names.
        item: Parsed JSON from the generator.
        page_number: 1-based PDF page the item was generated from.
        page_text: Extracted text of that page.
        corpus_norm: Normalized text of the whole PDF.
        seen: Normalized questions already used (generated or in earlier testsets).

    Returns:
        ``(question_dict, None)`` if accepted, otherwise ``(None, reason_code)``.
        Reason codes are short and never contain generated content.
    """
    if not isinstance(item, dict):
        return None, "not_json_object"
    question = item.get("question")
    if not isinstance(question, str) or not question.strip().endswith("?") or len(question) > 300:
        return None, "bad_question"
    if LAYOUT_REFERENCE.search(question):
        return None, "mentions_layout"
    if normalize(question) in seen:
        return None, "duplicate_question"
    page_norm = normalize(page_text)
    result = {"question": question.strip(), "category": category}
    if category == "unanswerable_near":
        term = item.get("missing_term")
        if not isinstance(term, str) or len(term.strip()) < 3 or normalize(term) not in normalize(question):
            return None, "bad_missing_term"
        if len(term.split()) > MAX_MISSING_TERM_WORDS:
            return None, "missing_term_too_generic"
        if normalize(term) in corpus_norm:
            return None, "missing_term_in_pdf"
        return {**result, "answerable": False, "reference_answer": UNANSWERABLE_REFERENCE,
                "sources": [], "absence_check": f"missing_term not found in PDF text: {term.strip()}"}, None
    answer = item.get("reference_answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "bad_reference_answer"
    if category == "answerable":
        quotes = [item.get("supporting_quote")]
    else:
        quotes = item.get("supporting_quotes")
        if not isinstance(quotes, list) or len(quotes) != 2:
            return None, "not_two_quotes"
        if isinstance(quotes[0], str) and isinstance(quotes[1], str) and (
            normalize(quotes[0]) in normalize(quotes[1]) or normalize(quotes[1]) in normalize(quotes[0])
        ):
            return None, "overlapping_quotes"
    if not all(quote_ok(quote, page_norm) for quote in quotes):
        return None, "quote_not_verbatim"
    if any(normalize(quote) in normalize(question) for quote in quotes):
        return None, "question_contains_quote"
    return {**result, "answerable": True, "reference_answer": answer.strip(),
            "sources": [{"page": page_number, "supporting_quote": quote.strip()} for quote in quotes]}, None


def existing_questions():
    """Return normalized questions from earlier requirements testsets, to avoid exposed duplicates."""
    seen = set()
    for path in WORKSPACE.glob("requirements_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        questions = data.get("questions") if isinstance(data, dict) else None
        for item in questions if isinstance(questions, list) else ():
            if isinstance(item, dict) and isinstance(item.get("question"), str):
                seen.add(normalize(item["question"]))
    return seen


def model_digest(model):
    """Return the Ollama digest of ``model``; raise ``ValueError`` if it is not installed."""
    for entry in ollama_get("/api/tags").get("models", []):
        if model in (entry.get("name"), entry.get("model")):
            return entry.get("digest")
    raise ValueError(f"Modellen {model} finns inte i Ollama.")


def frozen_hashes():
    """Return SHA-256 per frozen file and for the requirements PDF."""
    pdf = DATASETS["requirements"]["pdf"]
    return {name: sha256(WORKSPACE / name) for name in (*FROZEN_FILES, pdf)}


def write_new(path, data):
    """Write ``data`` as UTF-8 JSON in exclusive-create mode (never overwrite)."""
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def preregister(args):
    """Write the preregistration file; see the module docstring."""
    if args.generator == ANSWERING_MODEL:
        raise ValueError("Generatormodellen måste vara en annan än den som svarar.")
    if args.count < 10:
        raise ValueError("Minst 10 frågor krävs.")
    plan = Counter(category_plan(args.count, random.Random(args.seed)))
    write_new(args.output, {
        "type": "blindtest_option_c_preregistration",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "label": "Hold-out test, not independent human-reviewed",
        "seed": args.seed,
        "question_count": args.count,
        "category_counts": dict(plan),
        "min_page_chars": MIN_PAGE_CHARS,
        "generator_model": args.generator,
        "generator_digest": model_digest(args.generator),
        "answering_model": ANSWERING_MODEL,
        "replacement_rule": "A rejected item is replaced by the next page in the seeded page order.",
        "pass_thresholds": {
            "correct_percent_min": args.min_correct,
            "wrong_answer_percent_max": args.max_wrong,
            "median_seconds_max": args.max_median_seconds,
            "definitions": (
                "correct = answer_correct 'ja' after review (correct answers and justified 'No answer'); "
                "wrong answer = an answer given with answer_correct 'nej'. Percentages over all questions; "
                "results are also reported with questions flagged as flawed after the run excluded."
            ),
        },
        "frozen_sha256": frozen_hashes(),
    })
    print(f"Förregistrering sparad: {args.output}")
    print(f"SHA-256: {sha256(args.output)}  (skriv ner, ändra inte filen)")


def generate(args):
    """Generate, check and seal the testset; prints only counts and digests."""
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    changed = [name for name, digest in prereg["frozen_sha256"].items() if sha256(WORKSPACE / name) != digest]
    if changed:
        raise ValueError(f"Ändrat sedan förregistreringen: {', '.join(changed)}")
    if model_digest(prereg["generator_model"]) != prereg["generator_digest"]:
        raise ValueError("Generatormodellens digest skiljer sig från förregistreringen.")
    pdf_name = DATASETS["requirements"]["pdf"]
    pages = read_pages(WORKSPACE / pdf_name)
    corpus_norm = normalize(" ".join(pages))
    rng = random.Random(prereg["seed"])
    plan = category_plan(prereg["question_count"], rng)
    order = iter(page_order(pages, rng))
    seen = existing_questions()
    questions, rejected = [], Counter()
    for slot, category in enumerate(plan):
        while True:
            page_index = next(order, None)
            if page_index is None:
                raise ValueError(f"Sidorna tog slut efter {len(questions)} godkända frågor; inget sparat. "
                                 f"Avvisade: {dict(rejected)}")
            response = ollama_post("/api/generate", {
                "model": prereg["generator_model"],
                "prompt": PROMPTS[category].format(text=pages[page_index]),
                "format": "json",
                "stream": False,
                "options": {"seed": prereg["seed"] + page_index, "temperature": 0.3, "num_ctx": 8192},
            })
            try:
                item = json.loads(response.get("response", ""))
            except json.JSONDecodeError:
                item = None
            question, reason = check_item(category, item, page_index + 1, pages[page_index], corpus_norm, seen)
            if question:
                seen.add(normalize(question["question"]))
                questions.append(question)
                print(f"Fråga {slot + 1}/{len(plan)} godkänd ({category}).", flush=True)
                break
            rejected[reason] += 1
            print(f"Fråga {slot + 1}/{len(plan)}: försök avvisat ({reason}), nästa sida.", flush=True)
    testset = {
        "dataset": "requirements",
        "source_file": pdf_name,
        "source_sha256": sha256(WORKSPACE / pdf_name),
        "status": "HOLD-OUT TEST",
        "provenance": (
            f"Questions generated by {prereg['generator_model']} from seeded random pages and checked "
            "automatically (verbatim quotes on the page; missing term absent from the whole PDF). "
            "Not read by any human before the run."
        ),
        "page_numbering": "1-based physical PDF pages",
        "limitations": [
            "Generated questions may be ambiguous, too easy or have a wrong reference answer; flag them after the run.",
            "For unanswerable questions only the missing term was searched for; synonyms were not checked.",
        ],
        "preregistration_file": args.preregistration.name,
        "preregistration_sha256": sha256(args.preregistration),
        "rejected_attempts": dict(rejected),
        "questions": questions,
    }
    validate_set(testset)
    write_new(args.output, testset)
    seal = args.output.with_name(args.output.stem + ".seal.json")
    write_new(seal, {
        "testset_file": args.output.name,
        "testset_sha256": sha256(args.output),
        "preregistration_sha256": testset["preregistration_sha256"],
        "sealed_at": datetime.now(timezone.utc).isoformat(),
        "category_counts": dict(Counter(q["category"] for q in questions)),
        "rejected_attempts": dict(rejected),
    })
    print(f"Testset sparat (öppna inte före körningen): {args.output}")
    print(f"Försegling: {seal}  SHA-256 testset: {sha256(args.output)}")


def check(args):
    """Verify code, PDF and testset against preregistration and seal; print OK or what changed."""
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    seal = json.loads(args.testset.with_name(args.testset.stem + ".seal.json").read_text(encoding="utf-8"))
    problems = [f"{name} ändrad" for name, digest in prereg["frozen_sha256"].items()
                if sha256(WORKSPACE / name) != digest]
    if sha256(args.testset) != seal["testset_sha256"]:
        problems.append("testsetet ändrat efter förseglingen")
    if sha256(args.preregistration) != seal["preregistration_sha256"]:
        problems.append("förregistreringen ändrad")
    if problems:
        raise SystemExit("INTE OK: " + "; ".join(problems))
    print("OK: kod, PDF, förregistrering och testset är oförändrade. Kör testet en gång.")


def main():
    """Parse the command line and run the chosen subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preregister", help="Lås frö, antal, gränser och kodhashar.")
    pre.add_argument("--seed", type=int, required=True)
    pre.add_argument("--count", type=int, default=30)
    pre.add_argument("--generator", default="granite4.2:8b")
    pre.add_argument("--min-correct", type=float, required=True, help="Minsta andel korrekta, procent.")
    pre.add_argument("--max-wrong", type=float, required=True, help="Högsta andel felaktiga svar, procent.")
    pre.add_argument("--max-median-seconds", type=float, required=True)
    pre.add_argument("--output", type=Path, required=True)
    gen = sub.add_parser("generate", help="Generera och försegla testsetet utan att visa frågorna.")
    gen.add_argument("preregistration", type=Path)
    gen.add_argument("--output", type=Path, required=True)
    chk = sub.add_parser("check", help="Kontrollera att inget ändrats före körningen.")
    chk.add_argument("preregistration", type=Path)
    chk.add_argument("testset", type=Path)
    args = parser.parse_args()
    {"preregister": preregister, "generate": generate, "check": check}[args.command](args)


if __name__ == "__main__":
    main()
