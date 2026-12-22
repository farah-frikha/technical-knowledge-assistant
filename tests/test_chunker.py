
import pytest

from technical_knowledge_assistant.ingestion.chunker import split_text

from technical_knowledge_assistant.ingestion.chunker import (
    split_text,
    get_tokenizer
)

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
def test_chunks_respect_token_limit():
    text = "Docker containers isolate applications. " * 100

    chunks = split_text(text)

    tokenizer = get_tokenizer()

    for chunk in chunks:
        token_count = len(
            tokenizer.encode(
                chunk,
                add_special_tokens=False
            )
        )

        assert token_count <= 200
def test_split_pages_preserves_page_numbers():
    from technical_knowledge_assistant.ingestion.chunker import split_pages

    pages = [
        ("Docker introduction. " * 100, 1),
        ("Docker networking. " * 100, 2)
    ]

    chunks = split_pages(pages, chunk_size=50, overlap=10)

    assert len(chunks) > 2

    for content, page_number in chunks:
        assert isinstance(content, str)
        assert page_number in [1, 2]

    assert any(page_number == 1 for _, page_number in chunks)
    assert any(page_number == 2 for _, page_number in chunks)