from unittest.mock import patch

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from rag_datasets import open_dataset, requirements_index_path


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class Page:
    def extract_text(self):
        return "A requirement. " * 120


class Reader:
    def __init__(self, path):
        self.pages = [Page()]


def test_requirements_isolation_reuse_and_changed_pdf(tmp_path):
    pdf = tmp_path / "FR_NFR_Dataset2.pdf"
    pdf.write_bytes(b"first version")
    legacy = tmp_path / "chroma_db"
    legacy.mkdir()
    (legacy / "original").write_text("unchanged")

    with patch("rag_datasets.PdfReader", Reader):
        first = open_dataset(tmp_path, "requirements", FakeEmbeddings())
        first_ids = first.get()["ids"]
        second = open_dataset(tmp_path, "requirements", FakeEmbeddings())
        assert second.get()["ids"] == first_ids
        assert len(first_ids) > 1
        old_path = requirements_index_path(tmp_path, pdf)
        pdf.write_bytes(b"second version")
        assert requirements_index_path(tmp_path, pdf) != old_path
        changed = open_dataset(tmp_path, "requirements", FakeEmbeddings())
        assert len(changed.get()["ids"]) == len(first_ids)

    assert (legacy / "original").read_text() == "unchanged"


def test_retry_incomplete_index_without_duplicates(tmp_path):
    pdf = tmp_path / "FR_NFR_Dataset2.pdf"
    pdf.write_bytes(b"requirements")
    add_documents = Chroma.add_documents

    def interrupt_after_write(store, documents, **kwargs):
        add_documents(store, documents, **kwargs)
        raise RuntimeError("interrupted")

    with patch("rag_datasets.PdfReader", Reader):
        marker = requirements_index_path(tmp_path, pdf) / "index-complete"
        with patch.object(Chroma, "add_documents", interrupt_after_write):
            with pytest.raises(RuntimeError, match="interrupted"):
                open_dataset(tmp_path, "requirements", FakeEmbeddings())
        assert not marker.exists()
        partial = Chroma(
            persist_directory=str(marker.parent), embedding_function=FakeEmbeddings()
        )
        expected = set(partial.get()["ids"])
        assert expected
        resumed = open_dataset(tmp_path, "requirements", FakeEmbeddings())
        assert set(resumed.get()["ids"]) == expected


def test_missing_requirements_file_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_dataset(tmp_path, "requirements", FakeEmbeddings())
