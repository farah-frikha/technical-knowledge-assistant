
from pathlib import Path

import pytest

from technical_knowledge_assistant.ingestion.loader import load_document


def test_load_pdf():
    text = load_document("documents/sample.pdf")

    assert isinstance(text, str)
    assert len(text) > 0


def test_load_markdown(tmp_path):
    file_path = tmp_path / "sample.md"
    file_path.write_text("# Docker\nDocker is a containerization platform.", encoding="utf-8")

    text = load_document(str(file_path))

    assert "# Docker" in text


def test_load_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Python is a programming language.", encoding="utf-8")

    text = load_document(str(file_path))

    assert "Python" in text


def test_unsupported_format(tmp_path):
    file_path = tmp_path / "sample.docx"
    file_path.write_text("Example", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(str(file_path))
