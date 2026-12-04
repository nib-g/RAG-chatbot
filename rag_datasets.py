"""Dataset definitions and Chroma vector-store creation for the RAG demo.

Each dataset is a PDF in the workspace that is split into overlapping text
chunks and indexed with Chroma. Existing indexes are reused when possible.
"""

import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# Embedding model and character-based chunk settings; all three are part of the
# requirements index fingerprint in requirements_index_path().
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Available datasets: source PDF, default/example questions and prompt template
# ({context} and {question} placeholders) per dataset key.
DATASETS = {
    "rag": {
        "pdf": "chattbot.pdf",
        "question": "Hur fungerar chunking i RAG?",
        "answer_question": "Förklara hur RAG fungerar",
        "test_questions": [
            "Vad är embeddings?",
            "Hur fungerar Chroma?",
            "Förklara chunking",
        ],
        "prompt": (
            "Du är en hjälpsam assistent. Svara endast baserat på dokumentet. "
            "Om svaret saknas, säg det.\n\n{context}\n\n"
            "Fråga: {question}\nSvar på svenska:"
        ),
    },
    "requirements": {
        "pdf": "FR_NFR_Dataset2.pdf",
        "question": "What requirements specify response times and concurrent users?",
        "answer_question": "What requirements specify response times and concurrent users?",
        "test_questions": [
            "What requirements specify response times and concurrent users?",
            "What requirements address security and unauthorized access?",
            "What requirements describe storage limits and system availability?",
        ],
        "prompt": (
            "You are a helpful assistant. Answer only from the provided requirements. "
            "If the answer is not present, say so. Do not treat requirements from "
            "different systems as necessarily belonging to the same system.\n\n"
            "{context}\n\nQuestion: {question}\nAnswer in English:"
        ),
    },
}


def requirements_index_path(workspace: Path, pdf_path: Path) -> Path:
    """Separate indexes when PDF contents, embedding model or chunk settings change.

    The directory name contains the first 20 hex characters of a SHA-256
    digest over the PDF bytes, ``EMBEDDING_MODEL``, ``CHUNK_SIZE`` and
    ``CHUNK_OVERLAP``.

    Args:
        workspace: Directory in which index directories are stored.
        pdf_path: Requirements PDF to fingerprint.

    Returns:
        Path: ``workspace / "chroma_db_requirements_<digest>"``.

    Raises:
        OSError: If the PDF cannot be read.
    """
    digest = hashlib.sha256()
    with pdf_path.open("rb") as pdf:
        for block in iter(lambda: pdf.read(1024 * 1024), b""):
            digest.update(block)
    digest.update(
        json.dumps(
            [EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP],
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return workspace / f"chroma_db_requirements_{digest.hexdigest()[:20]}"


def open_dataset(workspace: Path, dataset: str, embeddings) -> Chroma:
    """Reuse a completed index or build it without deleting existing indexes.

    The ``rag`` dataset uses ``workspace / "chroma_db"`` and is reused if it
    contains any documents. The ``requirements`` dataset uses the directory
    from ``requirements_index_path`` and is reused only if its
    ``index-complete`` marker file exists. Otherwise the PDF is read page by
    page (metadata ``source`` = file name, ``page`` = 0-based page index),
    split with ``RecursiveCharacterTextSplitter`` and added to the store; the
    requirements index is written in batches of 128 with stable IDs
    (``chunk-<n>``) and then gets its marker file.

    Args:
        workspace: Directory containing the PDFs and index directories.
        dataset: Key in ``DATASETS`` (``"rag"`` or ``"requirements"``).
        embeddings: LangChain embedding function used by Chroma.

    Returns:
        Chroma: The opened or newly built vector store.

    Raises:
        ValueError: If ``dataset`` is unknown or no chunks could be produced
            from the PDF.
        FileNotFoundError: If the requirements PDF is missing.
        RuntimeError: If the requirements index marker exists but the
            collection is empty.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Okänt dataset: {dataset}")
    pdf_path = workspace / DATASETS[dataset]["pdf"]

    if dataset == "rag":
        db_path = workspace / "chroma_db"
    else:
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Dataset saknas: {pdf_path}")
        db_path = requirements_index_path(workspace, pdf_path)

    store = Chroma(persist_directory=str(db_path), embedding_function=embeddings)
    if dataset == "rag" and store.get(limit=1)["ids"]:
        print(f"Återanvänder befintlig vector store: {db_path}")
        return store

    marker = db_path / "index-complete"
    if dataset == "requirements" and marker.is_file():
        if not store.get(limit=1)["ids"]:
            raise RuntimeError(f"Indexmarkeringen finns men samlingen är tom: {db_path}")
        print(f"Återanvänder befintlig vector store: {db_path}")
        return store

    reader = PdfReader(str(pdf_path))
    documents = [
        Document(
            page_content=page.extract_text(),
            metadata={"source": pdf_path.name, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError(f"Ingen text kunde indexeras från {pdf_path}")

    if dataset == "rag":
        store.add_documents(chunks)
    else:
        # Stable IDs let an interrupted requirements build safely overwrite its own batches.
        for start in range(0, len(chunks), 128):
            batch = chunks[start:start + 128]
            ids = [f"chunk-{i}" for i in range(start, start + len(batch))]
            store.add_documents(batch, ids=ids)
        marker.write_text(f"{len(chunks)}\n", encoding="utf-8")

    print(f"Indexerade {len(chunks)} chunks från {pdf_path.name} i {db_path}.")
    return store
