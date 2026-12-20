
import pytest

from technical_knowledge_assistant.ingestion.chunker import split_text


def test_split_text_with_overlap():
    text = "A B C D E F G H I J"

    chunks = split_text(
        text,
        chunk_size=5,
        overlap=2
    )

    assert chunks == [
        "A B C D E",
        "D E F G H",
        "G H I J"
    ]


def test_empty_text():
    assert split_text("") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text("A B C", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("A B C", chunk_size=5, overlap=5)
