from technical_knowledge_assistant.ingestion.loader import load_document
from technical_knowledge_assistant.ingestion.chunker import split_text
from technical_knowledge_assistant.embeddings.embedder import Embedder
import pytest
from unittest.mock import Mock
import technical_knowledge_assistant.ingestion.pipeline as pipeline
def test_document_pipeline():
    # Load document
    text = load_document("documents/sample.pdf")

    # Split into chunks
    chunks = split_text(text, chunk_size=500, overlap=50)

    # Generate embeddings
    embedder = Embedder()

    embeddings = [
        embedder.generate_embedding(chunk)
        for chunk in chunks
    ]

    # Verify the complete pipeline
    assert len(chunks) > 0
    assert len(embeddings) == len(chunks)
    assert all(len(embedding) == 384 for embedding in embeddings)
def test_empty_document_is_not_ingested(monkeypatch):
    # Simulate an empty document
    monkeypatch.setattr(
        pipeline,
        "load_document_with_pages",
        lambda file_path: [("", 1)]
    )

    # These operations should never be executed
    monkeypatch.setattr(
        pipeline,
        "Embedder",
        Mock(side_effect=AssertionError("Embedder should not be called"))
    )
    monkeypatch.setattr(
        pipeline,
        "get_connection",
        Mock(side_effect=AssertionError("Database should not be accessed"))
    )

    result = pipeline.ingest_document("empty.pdf")

    assert result == 0
def test_database_connection_failure(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "load_document_with_pages",
        lambda file_path: [("Docker is a container platform.", 1)]
    )

    monkeypatch.setattr(
        pipeline,
        "get_connection",
        Mock(side_effect=Exception("Database unavailable"))
    )

    with pytest.raises(Exception, match="Database unavailable"):
        pipeline.ingest_document("sample.pdf")