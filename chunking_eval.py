# The module docstring is also the argparse description in main(); it is kept
# short so the CLI help text stays unchanged. See main() for details.
"""Compare chunk settings by retrieval only; no language model is called."""
import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
# Chunking strategies: name -> (chunk_size, chunk_overlap) in characters for
# RecursiveCharacterTextSplitter, or None for sentence_chunks.
STRATEGIES = {
    "chars-300-30": (300, 30),
    "chars-500-50": (500, 50),
    "chars-800-80": (800, 80),
    "chars-1000-100": (1000, 100),
    "sentences": None,
}


def normalized(text):
    """Return ``text`` case-folded with all whitespace runs collapsed to single spaces."""
    return " ".join(text.casefold().split())


def sentence_chunks(page_text, minimum=40):
    """Split at sentence boundaries; very short fragments are joined to the next sentence.

    Uses ``rag_chat.SENTENCE_BOUNDARY``. Pieces are accumulated until they
    reach ``minimum`` characters; a shorter remainder at the end of the page
    becomes its own chunk.

    Args:
        page_text: Text of one PDF page.
        minimum: Minimum chunk length in characters (except the last chunk).

    Returns:
        List of chunk strings.
    """
    from rag_chat import SENTENCE_BOUNDARY

    chunks, pending, start = [], "", 0
    for boundary in [*SENTENCE_BOUNDARY.finditer(page_text), None]:
        end = boundary.start() if boundary else len(page_text)
        piece = page_text[start:end].strip()
        start = end
        if not piece:
            continue
        pending = f"{pending} {piece}".strip() if pending else piece
        if len(pending) >= minimum:
            chunks.append(pending)
            pending = ""
    if pending:
        chunks.append(pending)
    return chunks


def build_chunks(pages, strategy, source):
    """Split PDF pages into LangChain documents according to a strategy.

    Args:
        pages: List of page texts; the list index is stored as the 0-based
            ``page`` metadata.
        strategy: Key in ``STRATEGIES``.
        source: Value for the ``source`` metadata (the PDF file name).

    Returns:
        List of ``Document`` chunks with ids ``chunk-0``, ``chunk-1``, ...
    """
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    documents = [Document(page_content=text, metadata={"source": source, "page": i}) for i, text in enumerate(pages)]
    if STRATEGIES[strategy] is None:
        chunks = [
            Document(page_content=chunk, metadata=document.metadata)
            for document in documents for chunk in sentence_chunks(document.page_content)
        ]
    else:
        size, overlap = STRATEGIES[strategy]
        chunks = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_documents(documents)
    for number, chunk in enumerate(chunks):
        chunk.id = f"chunk-{number}"
    return chunks


def quote_found(quote, text):
    """A reference quote is found when a chunk contains it or a substantial part of it.

    Both strings are compared after ``normalized``. The quote matches if it
    is contained in the chunk text, or if the chunk text (at least 40
    characters) is contained in the quote.

    Args:
        quote: Reference supporting quote.
        text: Retrieved chunk text.

    Returns:
        True if the quote counts as found.
    """
    quote, text = normalized(quote), normalized(text)
    return quote in text or (len(text) >= 40 and text in quote)


def evaluate(strategy, pages, source, questions, embeddings, top_k):
    """Index one chunking strategy in memory and measure retrieval per mode.

    Builds an in-memory Chroma collection (added in batches of 256) and a
    ``rag_chat.LexicalIndex``, then retrieves ``top_k`` chunks per question in
    three modes: ``dense`` (Chroma similarity), ``lexical`` (plain and stemmed
    lexical search interleaved) and ``hybrid_no_query_planning`` (lexical
    results interleaved with dense results, without LLM extra queries).

    Args:
        strategy: Key in ``STRATEGIES``.
        pages: List of page texts.
        source: PDF file name stored as chunk metadata.
        questions: Answerable test questions; each needs ``question`` and
            ``sources`` entries with ``page`` (1-based) and
            ``supporting_quote``.
        embeddings: Embedding function used for the Chroma collection.
        top_k: Number of chunks retrieved per question and mode.

    Returns:
        A dict with ``chunks``, ``median_chunk_characters``,
        ``index_seconds`` and ``modes``. Each mode has the counts
        ``all_quotes_found``, ``any_quote_found``, ``reference_page_found``,
        ``mrr_first_quote``, ``median_retrieved_characters`` and per-question
        ``questions`` rows (``question``, ``quote_ranks``,
        ``all_quotes_found``, ``any_quote_found``, ``reference_page_found``,
        ``retrieved_characters``).
    """
    from chromadb.config import Settings
    from langchain_chroma import Chroma
    from rag_chat import LexicalIndex, interleave

    chunks = build_chunks(pages, strategy, source)
    started = time.perf_counter()
    store = Chroma(
        collection_name=f"chunking-eval-{strategy}",
        embedding_function=embeddings,
        client_settings=Settings(anonymized_telemetry=False, is_persistent=False),
    )
    for start in range(0, len(chunks), 256):
        store.add_documents(chunks[start:start + 256], ids=[c.id for c in chunks[start:start + 256]])
    index_seconds = time.perf_counter() - started
    lexical = LexicalIndex(store)

    modes = {}
    for mode in ("dense", "lexical", "hybrid_no_query_planning"):
        rows = []
        for item in questions:
            question = item["question"]
            dense = store.similarity_search_with_score(question, k=top_k)
            if mode == "dense":
                docs = dense
            elif mode == "lexical":
                docs = interleave(lexical.search(question, top_k), lexical.search(question, top_k, stemmed=True), top_k)
            else:
                # Same merge order as RagChat._retrieve, without the generated extra queries.
                docs = interleave(
                    lexical.search(question, top_k), lexical.search(question, top_k, stemmed=True), top_k,
                    additional=(dense,),
                )
            texts = [doc.page_content for doc, _ in docs]
            pages_found = {doc.metadata["page"] + 1 for doc, _ in docs}
            ranks = []
            for source_item in item["sources"]:
                rank = next((r for r, text in enumerate(texts, 1) if quote_found(source_item["supporting_quote"], text)), None)
                ranks.append(rank)
            rows.append({
                "question": question,
                "quote_ranks": ranks,
                "all_quotes_found": all(rank is not None for rank in ranks),
                "any_quote_found": any(rank is not None for rank in ranks),
                "reference_page_found": bool(pages_found & {s["page"] for s in item["sources"]}),
                "retrieved_characters": sum(len(text) for text in texts),
            })
        first_ranks = [min((r for r in row["quote_ranks"] if r), default=None) for row in rows]
        modes[mode] = {
            "all_quotes_found": sum(row["all_quotes_found"] for row in rows),
            "any_quote_found": sum(row["any_quote_found"] for row in rows),
            "reference_page_found": sum(row["reference_page_found"] for row in rows),
            "mrr_first_quote": sum(1 / r for r in first_ranks if r) / len(rows),
            "median_retrieved_characters": sorted(row["retrieved_characters"] for row in rows)[len(rows) // 2],
            "questions": rows,
        }
    lengths = sorted(len(chunk.page_content) for chunk in chunks)
    return {
        "chunks": len(chunks),
        "median_chunk_characters": lengths[len(lengths) // 2],
        "index_seconds": index_seconds,
        "modes": modes,
    }


def main():
    """Command line entry point (no subcommands).

    Usage: ``chunking_eval.py TEST_FILE --output OUT [--top-k N]
    [--strategies NAME ...]`` (defaults: top-k 5, all ``STRATEGIES``).

    Reads the test set JSON ``TEST_FILE`` (must have ``dataset`` equal to
    ``"requirements"``; only questions with ``answerable`` true and non-empty
    ``sources`` are used) and the requirements PDF from
    ``rag_datasets.DATASETS``, runs ``evaluate`` for each strategy with the
    local embedding model in offline mode, and writes the JSON ``OUT`` with
    ``created_utc``, ``test_file``, ``test_sha256``, ``source_sha256``,
    ``embedding_model``, ``top_k``, ``answerable_questions``, ``notes`` and
    ``strategies`` (strategy -> ``evaluate`` result). A summary table is
    printed afterwards.

    Raises:
        SystemExit: If ``OUT`` already exists or the test file is not for the
            requirements dataset.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Resultatfilen finns redan: {args.output}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    from langchain_huggingface import HuggingFaceEmbeddings
    from pypdf import PdfReader
    from rag_datasets import DATASETS, EMBEDDING_MODEL

    test = json.loads(args.test_file.read_text(encoding="utf-8"))
    if test.get("dataset") != "requirements":
        raise SystemExit("Testfilen måste gälla kravdokumentet.")
    questions = [q for q in test["questions"] if q["answerable"] and q["sources"]]
    pdf = WORKSPACE / DATASETS["requirements"]["pdf"]
    pages = [page.extract_text() for page in PdfReader(str(pdf)).pages]
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"local_files_only": True})

    results = {}
    for strategy in args.strategies:
        print(f"Utvärderar {strategy} …", flush=True)
        results[strategy] = evaluate(strategy, pages, pdf.name, questions, embeddings, args.top_k)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_file": str(args.test_file.resolve()),
        "test_sha256": hashlib.sha256(args.test_file.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "embedding_model": EMBEDDING_MODEL,
        "top_k": args.top_k,
        "answerable_questions": len(questions),
        "notes": (
            "Retrieval only; no language model is called. Hybrid omits RagChat's LLM-generated extra "
            "queries and PDF excerpt extension. Quote matching is whitespace/case-normalized text "
            "containment; it does not prove relevance or answer quality."
        ),
        "strategies": results,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")

    count = len(questions)
    print(f"\n{'Strategi':<16}{'Chunks':>7}{'Median':>7}  {'Läge':<26}{'Alla citat':>11}{'Något':>7}{'Sida':>6}{'MRR':>6}{'Tecken':>8}")
    for strategy, result in results.items():
        for mode, values in result["modes"].items():
            print(
                f"{strategy:<16}{result['chunks']:>7}{result['median_chunk_characters']:>7}  {mode:<26}"
                f"{values['all_quotes_found']:>8}/{count}{values['any_quote_found']:>4}/{count}"
                f"{values['reference_page_found']:>3}/{count}{values['mrr_first_quote']:>6.2f}"
                f"{values['median_retrieved_characters']:>8}"
            )
    print(f"Sparade {args.output}")


if __name__ == "__main__":
    main()
